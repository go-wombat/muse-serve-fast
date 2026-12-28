//! Native Blackwell/Ampere (`sm_120a` / `sm_86`) TP=2 & Single-GPU Muse-Glimmer-1.5-30B runtime.
//!
//! Modularized into:
//! - `kv`: hybrid SWA-2048 + Global INT8 KV cache, per-rank scratch, and host-RAM prefix snapshots
//! - `step`: single-step TP=2/single-GPU CUDA Graph forward pass (`M=1..64` & chunked prefill)
//! - `batch`: continuous batching (`B=1..4`), multimodal prefill, and DFlash-2 tree orchestration
//! - `pp2`: dual-resident PP=2 prefill pipeline & bidirectional KV sync
//! - `profile`: per-stage CUDA-event timing breakdown

mod batch;
mod kv;
mod pp2;
mod postnorm;
mod profile;
mod step;

pub use kv::KvPrefixSnapshot;
pub(self) use kv::{RankKv, RankScratch};

use anyhow::{bail, Result};
use foldhash::{HashMap, HashMapExt};
use mgx_core::{GgufFile, HostEmbedTable, MgxFile, MuseGlimmerConfig};

use crate::config::RuntimeConfig;
use crate::dflash2::{DFlash2Engine, DraftBlockResult, DFLASH_NUM_SLOTS, DFLASH_TAPS, GGML_LM_TYPES};
use crate::gpu::{Arg, Buf, Event, Gpu, GraphExec, HostBuf, Kernel};
use crate::handoff::{
    Topology, Tp2Exchange, MAX_EXCHANGE_TOKENS, SLOT_SC_OFFSET, SYNC_SLOT_LM_HEAD,
    SYNC_SLOT_PP_FINAL_XQ, SYNC_SLOT_PP_MB0, TOPK_EXCHANGE,
};
use crate::weights::{GgufMatrix, QuantMatrix, RankWeights, WeightKind, Q2_SCREEN_CTAS};
const GGML_LINEAR_TYPES: &[(u32, &str)] = &[
    (2, "q4_0"),
    (8, "q8_0"),
    (10, "q2_k"),
    (11, "q3_k"),
    (12, "q4_k"),
    (13, "q5_k"),
    (14, "q6_k"),
    (16, "iq2_xxs"),
    (17, "iq2_xs"),
    (18, "iq3_xxs"),
    (19, "iq1_s"),
    (20, "iq4_nl"),
    (21, "iq3_s"),
    (22, "iq2_s"),
    (23, "iq4_xs"),
    (29, "iq1_m"),
    (42, "q2_0"),
];

#[derive(Clone, Copy)]
struct GgmlLinearKernels {
    gemv: Kernel,
    m16: Kernel,
    m32: Kernel,
    deq: Kernel,
}

#[derive(Clone, Copy)]
struct GgmlLmKernels {
    f32_gemv: Kernel,
    m16_topk: Kernel,
    m32_topk: Kernel,
}

pub const SWA_RING_CAP: usize = 2592;
pub const MAX_CHUNK_M: usize = 512;
pub const MAX_ATTN_SPLITS: usize = 16;

struct RankKernels {
    embed_norm_bf16: Kernel,
    rmsnorm_quant_i8_g256: Kernel,
    swiglu_quant_i8_g256: Kernel,
    gemv_fq4_i8: Kernel,
    gemm_fq4_i8_mma: Kernel,
    gemm_fq4_i8_mma_bn64: Kernel,
    gemm_fq4_i8_mma_bn64_q8: Kernel,
    gemm_fq4_i8_mma_prefill: Kernel,
    gemm_fq4_i8_mma_prefill_q8: Kernel,
    gemm_fq4_i8_mma_prefill64: Kernel,
    lm_head_fq4_i8_f32: Kernel,
    lm_head_fq4_i8_mma_bn64_topk: Kernel,
    lm_head_fq4_i8_mma_bm32_bn64_topk: Kernel,
    topk64_stage1: Kernel,
    topk64_stage2: Kernel,
    q2_prep_x_gsum32: Kernel,
    q2_prep_nvfp4_to_i8_gsum32: Kernel,
    lm_head_q2_screen_i8_mma: Kernel,
    lm_head_fq4_rescore_top128: Kernel,
    lm_head_nvfp4_rescore_top128: Kernel,
    qk_norm_rope_kv_write: Kernel,
    qk_norm_rope_kv_write_b2: Kernel,
    attn_gqa16_tc_stage1: Kernel,
    attn_gqa16_tc_prefill2: Kernel,
    attn_gqa16_tc_tree4: Kernel,
    attn_gqa16_tc_tree4_b2: Kernel,
    attn_merge_gate_quant_i8_g256: Kernel,
    compact_tree_kv: Kernel,
    compact_tree_taps: Kernel,
    tp2_publish_bf16_wc: Kernel,
    tp2_publish_q8_wc: Kernel,
    tp2_publish_q6_wc: Kernel,
    tp2_publish_q4_wc: Kernel,
    tp2_reduce_postnorm_res_fused: Kernel,
    tp2_pull_bf16_rmsnorm_quant: Kernel,
    tp2_publish_df_xq_wc: Kernel,
    tp2_pull_df_xq_to_vram: Kernel,
    capture_tap_bf16: Kernel,
    capture_tap_compact2_bf16: Kernel,
    scatter_taps_34_bf16: Kernel,
    // Native Blackwell sm_120a NVFP4 kernels
    rmsnorm_quant_nvfp4: Kernel,
    swiglu_quant_nvfp4: Kernel,
    attn_merge_gate_quant_nvfp4: Kernel,
    tp2_reduce_postnorm_res_fused_nvfp4: Kernel,
    tp2_pull_bf16_rmsnorm_quant_nvfp4: Kernel,
    tp2_pull_bf16_to_vram: Kernel,
    gemv_nvfp4_bf16: Kernel,
    gemm_nvfp4_mma_m16_bn64: Kernel,
    gemm_nvfp4_mma_m16_bn64_q8: Kernel,
    gemm_nvfp4_mma_m16_bn64_q6: Kernel,
    gemm_nvfp4_mma_m32_bn64: Kernel,
    gemm_nvfp4_mma_m32_bn64_q8: Kernel,
    gemm_nvfp4_mma_m32_bn64_q6: Kernel,
    gemm_nvfp4_mma_m64_bn64: Kernel,
    lm_head_nvfp4_f32: Kernel,
    lm_head_nvfp4_mma_bn64_topk: Kernel,
    lm_head_nvfp4_mma_bm32_bn64_topk: Kernel,
    lm_head_nvfp4_mma_bm64_bn64_topk: Kernel,
    // Native Blackwell sm_120a Mixed-Precision GGML kernels
    rmsnorm_bf16: Kernel,
    swiglu_bf16: Kernel,
    attn_merge_gate_bf16: Kernel,
    tp2_reduce_postnorm_res_fused_bf16: Kernel,
    tp2_pull_bf16_rmsnorm_bf16: Kernel,
    ggml_lin: HashMap<u32, GgmlLinearKernels>,
    ggml_lm: HashMap<u32, GgmlLmKernels>,
}

impl RankKernels {
    fn load(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            embed_norm_bf16: gpu.kernel("embed_norm_bf16")?,
            rmsnorm_quant_i8_g256: gpu.kernel("rmsnorm_quant_i8_g256")?,
            swiglu_quant_i8_g256: gpu.kernel("swiglu_quant_i8_g256")?,
            gemv_fq4_i8: gpu.kernel("gemv_fq4_i8")?,
            gemm_fq4_i8_mma: gpu.kernel("gemm_fq4_i8_mma")?,
            gemm_fq4_i8_mma_bn64: gpu.kernel("gemm_fq4_i8_mma_bn64")?,
            gemm_fq4_i8_mma_bn64_q8: gpu.kernel("gemm_fq4_i8_mma_bn64_q8")?,
            gemm_fq4_i8_mma_prefill: gpu.kernel("gemm_fq4_i8_mma_prefill")?,
            gemm_fq4_i8_mma_prefill_q8: gpu.kernel("gemm_fq4_i8_mma_prefill_q8")?,
            gemm_fq4_i8_mma_prefill64: gpu.kernel("gemm_fq4_i8_mma_prefill64")?,
            lm_head_fq4_i8_f32: gpu.kernel("lm_head_fq4_i8_f32")?,
            lm_head_fq4_i8_mma_bn64_topk: gpu.kernel("lm_head_fq4_i8_mma_bn64_topk")?,
            lm_head_fq4_i8_mma_bm32_bn64_topk: gpu.kernel("lm_head_fq4_i8_mma_bm32_bn64_topk")?,
            topk64_stage1: gpu.kernel("topk64_stage1")?,
            topk64_stage2: gpu.kernel("topk64_stage2")?,
            q2_prep_x_gsum32: gpu.kernel("q2_prep_x_gsum32")?,
            q2_prep_nvfp4_to_i8_gsum32: gpu.kernel("q2_prep_nvfp4_to_i8_gsum32")?,
            lm_head_q2_screen_i8_mma: gpu.kernel("lm_head_q2_screen_i8_mma")?,
            lm_head_fq4_rescore_top128: gpu.kernel("lm_head_fq4_rescore_top128")?,
            lm_head_nvfp4_rescore_top128: gpu.kernel("lm_head_nvfp4_rescore_top128")?,
            qk_norm_rope_kv_write: gpu.kernel("qk_norm_rope_kv_write")?,
            qk_norm_rope_kv_write_b2: gpu.kernel("qk_norm_rope_kv_write_b2")?,
            attn_gqa16_tc_stage1: gpu.kernel("attn_gqa16_tc_stage1")?,
            attn_gqa16_tc_prefill2: gpu.kernel("attn_gqa16_tc_prefill2")?,
            attn_gqa16_tc_tree4: gpu.kernel("attn_gqa16_tc_tree4")?,
            attn_gqa16_tc_tree4_b2: gpu.kernel("attn_gqa16_tc_tree4_b2")?,
            attn_merge_gate_quant_i8_g256: gpu.kernel("attn_merge_gate_quant_i8_g256")?,
            compact_tree_kv: gpu.kernel("compact_tree_kv")?,
            compact_tree_taps: gpu.kernel("compact_tree_taps")?,
            tp2_publish_bf16_wc: gpu.kernel("tp2_publish_bf16_wc")?,
            tp2_publish_q8_wc: gpu.kernel("tp2_publish_q8_wc")?,
            tp2_publish_q6_wc: gpu.kernel("tp2_publish_q6_wc")?,
            tp2_publish_q4_wc: gpu.kernel("tp2_publish_q4_wc")?,
            tp2_reduce_postnorm_res_fused: gpu.kernel("tp2_reduce_postnorm_res_fused")?,
            tp2_pull_bf16_rmsnorm_quant: gpu.kernel("tp2_pull_bf16_rmsnorm_quant")?,
            tp2_publish_df_xq_wc: gpu.kernel("tp2_publish_df_xq_wc")?,
            tp2_pull_df_xq_to_vram: gpu.kernel("tp2_pull_df_xq_to_vram")?,
            capture_tap_bf16: gpu.kernel("capture_tap_bf16")?,
            capture_tap_compact2_bf16: gpu.kernel("capture_tap_compact2_bf16")?,
            scatter_taps_34_bf16: gpu.kernel("scatter_taps_34_bf16")?,
            rmsnorm_quant_nvfp4: gpu.kernel("rmsnorm_quant_nvfp4")?,
            swiglu_quant_nvfp4: gpu.kernel("swiglu_quant_nvfp4")?,
            attn_merge_gate_quant_nvfp4: gpu.kernel("attn_merge_gate_quant_nvfp4")?,
            tp2_reduce_postnorm_res_fused_nvfp4: gpu.kernel("tp2_reduce_postnorm_res_fused_nvfp4")?,
            tp2_pull_bf16_rmsnorm_quant_nvfp4: gpu.kernel("tp2_pull_bf16_rmsnorm_quant_nvfp4")?,
            tp2_pull_bf16_to_vram: gpu.kernel("tp2_pull_bf16_to_vram")?,
            gemv_nvfp4_bf16: gpu.kernel("gemv_nvfp4_bf16")?,
            gemm_nvfp4_mma_m16_bn64: gpu.kernel("gemm_nvfp4_mma_m16_bn64")?,
            gemm_nvfp4_mma_m16_bn64_q8: gpu.kernel("gemm_nvfp4_mma_m16_bn64_q8")?,
            gemm_nvfp4_mma_m16_bn64_q6: gpu.kernel("gemm_nvfp4_mma_m16_bn64_q6")?,
            gemm_nvfp4_mma_m32_bn64: gpu.kernel("gemm_nvfp4_mma_m32_bn64")?,
            gemm_nvfp4_mma_m32_bn64_q8: gpu.kernel("gemm_nvfp4_mma_m32_bn64_q8")?,
            gemm_nvfp4_mma_m32_bn64_q6: gpu.kernel("gemm_nvfp4_mma_m32_bn64_q6")?,
            gemm_nvfp4_mma_m64_bn64: gpu.kernel("gemm_nvfp4_mma_m64_bn64")?,
            lm_head_nvfp4_f32: gpu.kernel("lm_head_nvfp4_f32")?,
            lm_head_nvfp4_mma_bn64_topk: gpu.kernel("lm_head_nvfp4_mma_bn64_topk")?,
            lm_head_nvfp4_mma_bm32_bn64_topk: gpu.kernel("lm_head_nvfp4_mma_bm32_bn64_topk")?,
            lm_head_nvfp4_mma_bm64_bn64_topk: gpu.kernel("lm_head_nvfp4_mma_bm64_bn64_topk")?,
            rmsnorm_bf16: gpu.kernel("rmsnorm_bf16")?,
            swiglu_bf16: gpu.kernel("swiglu_bf16")?,
            attn_merge_gate_bf16: gpu.kernel("attn_merge_gate_bf16")?,
            tp2_reduce_postnorm_res_fused_bf16: gpu.kernel("tp2_reduce_postnorm_res_fused_bf16")?,
            tp2_pull_bf16_rmsnorm_bf16: gpu.kernel("tp2_pull_bf16_rmsnorm_bf16")?,
            ggml_lin: {
                let mut m = HashMap::new();
                for &(tid, sfx) in GGML_LINEAR_TYPES {
                    let gemv = gpu.kernel(&format!("ggml_gemv_bf16_{sfx}"))?;
                    let m16 = gpu.kernel(&format!("ggml_gemm_m16_bf16_{sfx}"))?;
                    let m32 = gpu.kernel(&format!("ggml_gemm_m32_bf16_{sfx}"))?;
                    let deq = gpu.kernel(&format!("ggml_dequant_rows_bf16_{sfx}"))?;
                    gpu.set_smem_carveout(m16, 75);
                    gpu.set_smem_carveout(m32, 75);
                    m.insert(tid, GgmlLinearKernels { gemv, m16, m32, deq });
                }
                m
            },
            ggml_lm: {
                let mut m = HashMap::new();
                for &(tid, sfx) in GGML_LM_TYPES {
                    let f32_gemv = gpu.kernel(&format!("lm_head_ggml_f32_{sfx}"))?;
                    let m16_topk = gpu.kernel(&format!("lm_head_ggml_m16_topk_{sfx}"))?;
                    let m32_topk = gpu.kernel(&format!("lm_head_ggml_m32_topk_{sfx}"))?;
                    gpu.set_smem_carveout(m16_topk, 75);
                    gpu.set_smem_carveout(m32_topk, 75);
                    m.insert(tid, GgmlLmKernels { f32_gemv, m16_topk, m32_topk });
                }
                m
            },
        })
    }
}


struct RankState {
    gpu: Gpu,
    k: RankKernels,
    w: RankWeights,
    kv: RankKv,
    pp_peer_kv: Option<RankKv>,
    s: RankScratch,
    // Graphs retain this device pointer. Each GPU owns a copy for the engine lifetime.
    abliteration: postnorm::Abliteration,
    attn_rx: Option<(Event, Event)>,
}

impl Drop for RankState {
    fn drop(&mut self) {
        if let Some((start, done)) = self.attn_rx {
            self.gpu.destroy_event(start);
            self.gpu.destroy_event(done);
        }
    }
}

enum Projection {
    Local,
    Published(usize),
    Receiving(Event),
    PublishedAndReceiving(Event),
}

pub struct MgxEngine {
    pub cfg: MuseGlimmerConfig,
    pub topology: Topology,
    pub max_ctx: usize,
    pub pos: usize,
    pub use_graphs: bool,
    embed: HostEmbedTable,
    host_stage: HostBuf,
    // Exclusive end of the prefix shared by the TP and PP KV caches.
    pp_synced: usize,
    ranks: Vec<RankState>,
    exchange: Option<Tp2Exchange>,
    graphs: HashMap<(usize, usize, bool, usize, bool), Vec<GraphExec>>,
    pub dflash: Option<DFlash2Engine>,
    vision: Option<crate::vision::CudaVisionTower>,
    spec_committed_block_start: Option<usize>,
}

impl MgxEngine {
    pub fn load(mgx: &MgxFile, topology: Topology, max_ctx: usize) -> Result<Self> {
        let cfg: MuseGlimmerConfig = serde_json::from_value(mgx.header.config.clone())?;
        let alpha = RuntimeConfig::global().target_alpha(false, cfg.hidden_size, cfg.num_hidden_layers)?;
        let embed = HostEmbedTable::from_mgx(mgx)?;
        let tp_size = match topology {
            Topology::Tp2 => 2,
            Topology::SingleGpu => 1,
        };
        let n_gpus = Gpu::count()? as usize;
        if n_gpus < tp_size {
            bail!("topology {:?} requires {} GPUs, found {}", topology, tp_size, n_gpus);
        }

        let mut ranks = Vec::with_capacity(tp_size);
        let mut any_pp = false;
        for r in 0..tp_size {
            let gpu = Gpu::new(r as i32)?;
            let k = RankKernels::load(&gpu)?;
            let w = RankWeights::load(&gpu, mgx, &cfg, r, tp_size)?;
            let kv = RankKv::alloc(&gpu, &cfg, max_ctx, tp_size, 1)?;
            let has_pp = !w.pp_peer.is_empty();
            any_pp |= has_pp;
            let pp_peer_kv = if has_pp {
                let (l0, l1) = if r == 0 { (0, w.pp_split) } else { (w.pp_split, cfg.num_hidden_layers) };
                let n_swa_own = (l0..l1).filter(|&l| cfg.is_sliding(l)).count();
                let n_glob_own = (l1 - l0) - n_swa_own;
                Some(RankKv::alloc_counts(&gpu, &cfg, max_ctx, tp_size, n_swa_own, n_glob_own)?)
            } else {
                None
            };
            let s = RankScratch::alloc(&gpu, &cfg, r, tp_size, has_pp, w.kind)?;
            if w.kind == WeightKind::Gguf {
                // Warm up cuBLAS handle & workspace once BEFORE any CUDA Graph capture!
                gpu.gemm_bf16_out(s.x_bf16.ptr, s.ggml_deq_bf16.ptr, s.partial_h.ptr, 32, 256, 128, 128)?;
                gpu.sync()?;
            }
            let kv_tot = kv.vram_bytes + pp_peer_kv.as_ref().map(|x| x.vram_bytes).unwrap_or(0);
            eprintln!(
                "[mgx] GPU{} ({}): weights {:.2} GB{} + KV(ctx={}) {:.2} GB = {:.2} GB",
                r,
                gpu.name,
                w.vram_bytes as f64 / 1e9,
                if has_pp { " (TP=2+PP=2)" } else { "" },
                max_ctx,
                kv_tot as f64 / 1e9,
                (w.vram_bytes + kv_tot) as f64 / 1e9
            );
            let attn_rx = if tp_size == 2 { Some((gpu.event()?, gpu.event()?)) } else { None };
            let abliteration = postnorm::Abliteration::new(&gpu, alpha)?;
            ranks.push(RankState { gpu, k, w, kv, pp_peer_kv, s, attn_rx, abliteration });
        }

        ranks[0].gpu.bind();
        // Embedding upload, KV transfer and DFlash tap transfer are separated
        // by stream syncs. Reuse the same pinned space for all three phases.
        let emb_bytes = MAX_EXCHANGE_TOKENS * cfg.hidden_size * 2;
        let stage_bytes = if any_pp { (2 * emb_bytes).max(32 * 1024 * 1024) } else { emb_bytes };
        let host_stage = HostBuf::new(stage_bytes, false)?;
        let exchange = if tp_size == 2 {
            Some(Tp2Exchange::new()?)
        } else {
            None
        };

        Ok(Self {
            cfg,
            topology,
            max_ctx,
            pos: 0,
            pp_synced: 0,
            use_graphs: true,
            embed,
            host_stage,
            ranks,
            exchange,
            graphs: HashMap::new(),
            dflash: None,
            vision: None,
            spec_committed_block_start: None,
        })
    }

    /// Load native Blackwell `sm_120a` W4A4 NVFP4 `Muse-Glimmer-1.5-30B-NVFP4.gguf` (TP=2 + PP=2)!
    pub fn load_gguf(gf: &GgufFile, topology: Topology, max_ctx: usize) -> Result<Self> {
        let cfg = gf.muse_config()?;
        let alpha = RuntimeConfig::global().target_alpha(
            gf.is_nvfp4_model(), cfg.hidden_size, cfg.num_hidden_layers,
        )?;
        let embed = HostEmbedTable::from_gguf(gf)?;
        let tp_size = match topology {
            Topology::Tp2 => 2,
            Topology::SingleGpu => 1,
        };
        let n_gpus = Gpu::count()? as usize;
        if n_gpus < tp_size {
            bail!("topology {:?} requires {} GPUs, found {}", topology, tp_size, n_gpus);
        }

        let mut ranks = Vec::with_capacity(tp_size);
        let mut any_pp = false;
        for r in 0..tp_size {
            let gpu = Gpu::new(r as i32)?;
            let k = RankKernels::load(&gpu)?;
            let w = RankWeights::load_gguf(&gpu, gf, &cfg, r, tp_size)?;
            let batch_slots: usize = if w.is_nvfp4 {
                RuntimeConfig::global().resolve_batch_slots(max_ctx)
            } else {
                1
            };
            let kv = RankKv::alloc(&gpu, &cfg, max_ctx, tp_size, batch_slots)?;
            let has_pp = !w.pp_peer.is_empty();
            any_pp |= has_pp;
            let pp_peer_kv = if has_pp {
                let (l0, l1) = if r == 0 { (0, w.pp_split) } else { (w.pp_split, cfg.num_hidden_layers) };
                let n_swa_own = (l0..l1).filter(|&l| cfg.is_sliding(l)).count();
                let n_glob_own = (l1 - l0) - n_swa_own;
                Some(RankKv::alloc_counts(&gpu, &cfg, max_ctx, tp_size, n_swa_own, n_glob_own)?)
            } else {
                None
            };
            let s = RankScratch::alloc(&gpu, &cfg, r, tp_size, has_pp, w.kind)?;
            if w.kind == WeightKind::Gguf {
                // Warm up cuBLAS handle & workspace once BEFORE any CUDA Graph capture!
                gpu.gemm_bf16_out(s.x_bf16.ptr, s.ggml_deq_bf16.ptr, s.partial_h.ptr, 32, 256, 128, 128)?;
                gpu.sync()?;
            }
            let kv_tot = kv.vram_bytes + pp_peer_kv.as_ref().map(|x| x.vram_bytes).unwrap_or(0);
            let fmt_tag = match w.kind {
                WeightKind::Nvfp4 => "NVFP4",
                WeightKind::Gguf => "GGML-Mixed",
                WeightKind::Fq4 => "FQ4",
            };
            eprintln!(
                "[mgx] GPU{} ({}): {} weights {:.2} GB{} + KV(ctx={}) {:.2} GB = {:.2} GB",
                r,
                gpu.name,
                fmt_tag,
                w.vram_bytes as f64 / 1e9,
                if has_pp { " (TP=2+PP=2)" } else if tp_size == 1 { " (Single-GPU)" } else { " (TP=2)" },
                max_ctx,
                kv_tot as f64 / 1e9,
                (w.vram_bytes + kv_tot) as f64 / 1e9
            );
            let attn_rx = if tp_size == 2 { Some((gpu.event()?, gpu.event()?)) } else { None };
            let abliteration = postnorm::Abliteration::new(&gpu, alpha)?;
            ranks.push(RankState { gpu, k, w, kv, pp_peer_kv, s, attn_rx, abliteration });
        }

        ranks[0].gpu.bind();
        let emb_bytes = MAX_EXCHANGE_TOKENS * cfg.hidden_size * 2;
        let stage_bytes = if any_pp { (2 * emb_bytes).max(32 * 1024 * 1024) } else { emb_bytes };
        let host_stage = HostBuf::new(stage_bytes, false)?;
        let exchange = if tp_size == 2 {
            Some(Tp2Exchange::new()?)
        } else {
            None
        };

        Ok(Self {
            cfg,
            topology,
            max_ctx,
            pos: 0,
            pp_synced: 0,
            use_graphs: true,
            embed,
            host_stage,
            ranks,
            exchange,
            graphs: HashMap::new(),
            dflash: None,
            vision: None,
            spec_committed_block_start: None,
        })
    }

    /// Load and attach the 5-layer GPU0 DFlash-2 block-16 speculative drafter (.mgx).
    pub fn attach_dflash2(&mut self, _target_mgx: &MgxFile, draft_mgx: &MgxFile) -> Result<()> {
        let tp_size = self.ranks.len();
        let gpu1 = self.ranks.get(1).map(|r| &r.gpu);
        let df = DFlash2Engine::load(&self.ranks[0].gpu, gpu1, &self.embed, draft_mgx, tp_size)?;
        self.dflash = Some(df);
        // Clear any previously captured graphs so tap capture & speculative commit are included
        self.graphs.clear();
        self.spec_committed_block_start = None;
        Ok(())
    }

    /// Load and attach the 5-layer Blackwell W4A4 NVFP4 DFlash-2 drafter (.gguf).
    pub fn attach_dflash2_gguf(&mut self, draft_gf: &GgufFile) -> Result<()> {
        let tp_size = self.ranks.len();
        let gpu1 = self.ranks.get(1).map(|r| &r.gpu);
        let df = DFlash2Engine::load_gguf(&self.ranks[0].gpu, gpu1, &self.embed, draft_gf, tp_size)?;
        self.dflash = Some(df);
        self.graphs.clear();
        self.spec_committed_block_start = None;
        Ok(())
    }

    pub fn has_dflash2(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn is_nvfp4(&self) -> bool {
        self.ranks[0].w.is_nvfp4
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.pp_synced = 0;
    }


    pub fn batch_slots(&self) -> usize {
        let kv_slots = self.ranks[0].kv.batch_slots;
        if let Some(df) = &self.dflash {
            kv_slots.min(df.batch_slots)
        } else {
            kv_slots
        }
    }

    pub fn slot_max_ctx(&self) -> usize {
        self.ranks[0].kv.slot_max_ctx
    }


    pub fn supports_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn attach_vision(&mut self, vision_mgx: &MgxFile) -> Result<()> {
        let (gpu_idx, host_stream) = crate::vision::CudaVisionTower::pick_gpu_and_mode(self.ranks.len());
        let vis = crate::vision::CudaVisionTower::load_mgx(
            &self.ranks[gpu_idx].gpu,
            gpu_idx,
            host_stream,
            vision_mgx,
            self.cfg.hidden_size,
            self.cfg.rms_norm_eps,
        )?;
        self.vision = Some(vis);
        Ok(())
    }

    pub fn attach_vision_gguf(&mut self, vision_gguf: &GgufFile) -> Result<()> {
        let (gpu_idx, host_stream) = crate::vision::CudaVisionTower::pick_gpu_and_mode(self.ranks.len());
        let vis = crate::vision::CudaVisionTower::load_gguf(
            &self.ranks[gpu_idx].gpu,
            gpu_idx,
            host_stream,
            vision_gguf,
            self.cfg.hidden_size,
            self.cfg.rms_norm_eps,
        )?;
        self.vision = Some(vis);
        Ok(())
    }

    pub fn encode_patches_raw(
        &self,
        patches_bf16: &[u16],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<mgx_core::vision::EncodedImage> {
        let vis = self
            .vision
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("vision tower is not attached (pass --vision <path>)"))?;
        vis.encode_patches_raw(&self.ranks[vis.gpu_ordinal].gpu, patches_bf16, grid_h, grid_w)
    }

    pub fn encode_image_raw(
        &self,
        raw_bytes: &[u8],
    ) -> Result<std::sync::Arc<mgx_core::vision::EncodedImage>> {
        let vis = self
            .vision
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("vision tower is not attached (pass --vision <path>)"))?;
        vis.encode_image_raw(&self.ranks[vis.gpu_ordinal].gpu, raw_bytes)
    }
}
