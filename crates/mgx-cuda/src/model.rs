//! Native Dual-RTX-3090 (TP=2 & Single-GPU) Muse-Glimmer-1.5-30B inference runtime.
//!
//! Wave-2 Features:
//! - Exact Meta QAD `FRAC_Q4_G256` x dynamic symmetric INT8 (`W4A8`) kernels:
//!   - 2-row/warp `__dp4a` GEMV for `M <= 4` (~755 GB/s HBM)
//!   - 2-stage `cp.async` bank-conflict-free SM86 INT8 Tensor Core GEMM (`BM=16, BN=32`) for `M=5..32`
//!   - 2-stage `cp.async` bank-conflict-free SM86 INT8 Tensor Core GEMM (`BM=32, BN=64`) for `M>32`
//! - Grouped-Head (`G=16`) SM86 FP16 Tensor Core FlashAttention & FlashDecoding + fused gate+INT8 quant
//! - NCCL-free TP=2 via coalesced `uint4` WC mapped host memory + fused `AllReduce + PostNorm + Res + Next PreNorm + INT8 Quant`
//! - Hybrid KV cache: 39 SWA-2048 FP16 ring layers (`52 MB/GPU`) + 13 Global NoPE INT8 layers
//! - Dual-GPU CUDA Graph capture for `M = 1` and `M = 16`

use anyhow::{bail, Result};
use mgx_core::{GgufFile, HostEmbedTable, MgxFile, MuseGlimmerConfig};
use foldhash::{HashMap, HashMapExt};

use crate::dflash2::{DFlash2Engine, DraftBlockResult, DFLASH_NUM_SLOTS, DFLASH_TAPS, GGML_LM_TYPES};
use crate::gpu::{Arg, Buf, Event, Gpu, GraphExec, HostBuf, Kernel};
use crate::handoff::{
    Topology, Tp2Exchange, MAX_EXCHANGE_TOKENS, SLOT_SC_OFFSET, SYNC_SLOT_LM_HEAD, SYNC_SLOT_PP_FINAL_XQ,
    SYNC_SLOT_PP_MB0, TOPK_EXCHANGE,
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

struct RankKv {
    swa_k: Vec<Buf>,
    swa_v: Vec<Buf>,
    glob_k: Vec<Buf>,
    glob_v: Vec<Buf>,
    glob_ks: Vec<Buf>,
    glob_vs: Vec<Buf>,
    batch_slots: usize,
    slot_max_ctx: usize,
    swa_slot_bytes: usize,
    glob_slot_bytes: usize,
    sc_slot_bytes: usize,
    sc_slot_elems: usize,
    vram_bytes: usize,
}

impl RankKv {
    fn alloc_counts_slots(
        gpu: &Gpu,
        cfg: &MuseGlimmerConfig,
        max_ctx: usize,
        tp_size: usize,
        n_swa: usize,
        n_glob: usize,
        batch_slots: usize,
    ) -> Result<Self> {
        let n_kv = cfg.num_key_value_heads / tp_size;
        let hd = cfg.head_dim;

        let slot_max_ctx = max_ctx / batch_slots;
        let swa_slot_bytes = SWA_RING_CAP * n_kv * hd * 2;
        let swa_bytes = swa_slot_bytes * batch_slots;
        let glob_slot_bytes = slot_max_ctx * n_kv * hd;
        let glob_bytes = max_ctx * n_kv * hd;
        let sc_slot_elems = slot_max_ctx * n_kv;
        let sc_slot_bytes = sc_slot_elems * 2;
        let sc_bytes = max_ctx * n_kv * 2;

        let mut swa_k = Vec::with_capacity(n_swa);
        let mut swa_v = Vec::with_capacity(n_swa);
        for _ in 0..n_swa {
            swa_k.push(gpu.alloc_zeroed(swa_bytes)?);
            swa_v.push(gpu.alloc_zeroed(swa_bytes)?);
        }

        let mut glob_k = Vec::with_capacity(n_glob);
        let mut glob_v = Vec::with_capacity(n_glob);
        let mut glob_ks = Vec::with_capacity(n_glob);
        let mut glob_vs = Vec::with_capacity(n_glob);
        for _ in 0..n_glob {
            glob_k.push(gpu.alloc_zeroed(glob_bytes)?);
            glob_v.push(gpu.alloc_zeroed(glob_bytes)?);
            glob_ks.push(gpu.alloc_zeroed(sc_bytes)?);
            glob_vs.push(gpu.alloc_zeroed(sc_bytes)?);
        }

        let vram_bytes = n_swa * 2 * swa_bytes + n_glob * (2 * glob_bytes + 2 * sc_bytes);
        Ok(Self {
            swa_k,
            swa_v,
            glob_k,
            glob_v,
            glob_ks,
            glob_vs,
            batch_slots,
            slot_max_ctx,
            swa_slot_bytes,
            glob_slot_bytes,
            sc_slot_bytes,
            sc_slot_elems,
            vram_bytes,
        })
    }

    fn alloc_counts(
        gpu: &Gpu,
        cfg: &MuseGlimmerConfig,
        max_ctx: usize,
        tp_size: usize,
        n_swa: usize,
        n_glob: usize,
    ) -> Result<Self> {
        Self::alloc_counts_slots(gpu, cfg, max_ctx, tp_size, n_swa, n_glob, 1)
    }

    fn alloc(gpu: &Gpu, cfg: &MuseGlimmerConfig, max_ctx: usize, tp_size: usize, batch_slots: usize) -> Result<Self> {
        Self::alloc_counts_slots(
            gpu,
            cfg,
            max_ctx,
            tp_size,
            cfg.num_sliding_layers(),
            cfg.num_global_layers(),
            batch_slots,
        )
    }

    #[inline]
    fn layer_ptrs(&self, slot: usize, is_sliding: bool, idx: usize) -> (u64, u64, u64, u64) {
        if is_sliding {
            let off = (slot * self.swa_slot_bytes) as u64;
            (self.swa_k[idx].ptr + off, self.swa_v[idx].ptr + off, 0u64, 0u64)
        } else {
            let goff = (slot * self.glob_slot_bytes) as u64;
            let soff = (slot * self.sc_slot_bytes) as u64;
            (
                self.glob_k[idx].ptr + goff,
                self.glob_v[idx].ptr + goff,
                self.glob_ks[idx].ptr + soff,
                self.glob_vs[idx].ptr + soff,
            )
        }
    }
}

#[derive(Clone)]
struct RankKvSnap {
    swa_k: Vec<Vec<u8>>,
    swa_v: Vec<Vec<u8>>,
    glob_k: Vec<Vec<u8>>,
    glob_v: Vec<Vec<u8>>,
    glob_ks: Vec<Vec<u8>>,
    glob_vs: Vec<Vec<u8>>,
}

/// Host-RAM bit-exact KV prefix snapshot (Target both GPUs + DFlash-2, ZERO GPU VRAM!).
#[derive(Clone)]
pub struct KvPrefixSnapshot {
    pub keys: Vec<u32>,
    pub len: usize,
    ranks: Vec<RankKvSnap>,
    df_k: Vec<Vec<u8>>,
    df_v: Vec<Vec<u8>>,
    total_bytes: usize,
}

impl KvPrefixSnapshot {
    pub fn bytes(&self) -> usize {
        self.total_bytes
    }
}

struct RankScratch {
    pos_dev: Buf,
    pos_dev_arr: Buf, // [32] i32 for concurrent PP=2 micro-batches
    h: Buf,
    xq: Buf,
    x_scale: Buf,
    x_gsum: Buf,
    xq_sub: Buf,      // [256, max_k] i8 for PP=2 sub-layer quant without clobbering xq
    x_scale_sub: Buf, // [256] f32
    x_gsum_sub: Buf,  // [256, max_k/256] f32
    // NVFP4 activation scratch
    x_u8: Buf,        // [MAX_CHUNK_M, max_k/2] u8
    x_sf: Buf,        // [MAX_CHUNK_M, max_k/16] u8
    x_bf16: Buf,      // [4, max_k] bf16 (NVFP4 M<=4) or [MAX_CHUNK_M, max_k] bf16 (GGML)
    x_bf16_sub: Buf,  // [256, max_k] bf16 for PP=2 sub-layer (GGML)
    ggml_deq_bf16: Buf, // L2-resident reusable [n_chunk, K] bf16 slab (~14 MB) for cuBLAS GGML prefill!
    x_u8_sub: Buf,    // [256, max_k/2] u8 for PP=2 sub-layer
    x_sf_sub: Buf,    // [256, max_k/16] u8
    qkvg: Buf,
    q_rot: Buf,
    part_o: Buf,
    part_ml: Buf,
    mlp_gu: Buf,
    partial_h: Buf,
    partial_peer: Buf, // [256, H] bf16 for PP=2 local complement-half output
    logits: Buf,
    tk_part_val: Buf,
    tk_part_id: Buf,
    tk_val: Buf,
    tk_id: Buf,
    host_tk_val: HostBuf,
    host_tk_id: HostBuf,
    q2_gsum32: Buf,
    q2_cand_val: Buf,
    q2_cand_id: Buf,
    tree_pos_off: Buf, // [64] i32
    tree_mask: Buf,    // [64] u64
    tree_path: Buf,    // [64] i32
    tap_buf: Buf,      // [tap_rows, 5 * H] bf16 (rank 0 only)
    tap_buf2: Buf,     // [tap_rows, 2 * H] bf16 (PP=2 compact taps 37 & 49 exchange)
}

impl RankScratch {
    fn alloc(
        gpu: &Gpu,
        cfg: &MuseGlimmerConfig,
        rank: usize,
        tp_size: usize,
        has_pp: bool,
        kind: WeightKind,
    ) -> Result<Self> {
        let is_fq4 = kind == WeightKind::Fq4;
        let is_nvfp4 = kind == WeightKind::Nvfp4;
        let is_gguf = kind == WeightKind::Gguf;
        let h = cfg.hidden_size;
        let n_q = cfg.num_attention_heads / tp_size;
        let q_loc = n_q * cfg.head_dim;
        let kv_loc = (cfg.num_key_value_heads / tp_size) * cfg.head_dim;
        let i_loc = cfg.intermediate_size / tp_size;
        let v_loc = cfg.vocab_size / tp_size;
        let max_k = h.max(i_loc);
        let pp_mb_max = 256usize;
        let tap_rows = if has_pp { MAX_EXCHANGE_TOKENS } else { MAX_CHUNK_M };
        // choose_splits() uses one split above 32 rows.
        let attn_rows = MAX_CHUNK_M.max(32 * MAX_ATTN_SPLITS);

        Ok(Self {
            pos_dev: gpu.alloc_zeroed(4)?,
            pos_dev_arr: gpu.alloc_zeroed(32 * 4)?,
            h: gpu.alloc_zeroed(MAX_CHUNK_M * h * 2)?,
            xq: if is_fq4 {
                gpu.alloc_zeroed(MAX_CHUNK_M * max_k)?
            } else if is_nvfp4 {
                gpu.alloc_zeroed(64 * h)?
            } else {
                Buf::empty(gpu.ctx)
            },
            x_scale: if is_fq4 { gpu.alloc_zeroed(MAX_CHUNK_M * 4)? } else { Buf::empty(gpu.ctx) },
            x_gsum: if is_fq4 { gpu.alloc_zeroed(MAX_CHUNK_M * (max_k / 256) * 4)? } else { Buf::empty(gpu.ctx) },
            xq_sub: if is_fq4 && has_pp { gpu.alloc_zeroed(pp_mb_max * max_k)? } else { Buf::empty(gpu.ctx) },
            x_scale_sub: if is_fq4 && has_pp { gpu.alloc_zeroed(pp_mb_max * 4)? } else { Buf::empty(gpu.ctx) },
            x_gsum_sub: if is_fq4 && has_pp { gpu.alloc_zeroed(pp_mb_max * (max_k / 256) * 4)? } else { Buf::empty(gpu.ctx) },
            x_u8: if is_nvfp4 { gpu.alloc_zeroed(MAX_CHUNK_M * (max_k / 2))? } else { Buf::empty(gpu.ctx) },
            x_sf: if is_nvfp4 { gpu.alloc_zeroed(MAX_CHUNK_M * (max_k / 16))? } else { Buf::empty(gpu.ctx) },
            x_bf16: if is_gguf {
                gpu.alloc_zeroed(MAX_CHUNK_M * max_k * 2)?
            } else if is_nvfp4 {
                gpu.alloc_zeroed(4 * max_k * 2)?
            } else {
                Buf::empty(gpu.ctx)
            },
            x_bf16_sub: if is_gguf && has_pp {
                gpu.alloc_zeroed(pp_mb_max * max_k * 2)?
            } else {
                Buf::empty(gpu.ctx)
            },
            ggml_deq_bf16: if is_gguf {
                gpu.alloc_zeroed(1024 * 10240 * 2)?
            } else {
                Buf::empty(gpu.ctx)
            },
            x_u8_sub: if is_nvfp4 && has_pp { gpu.alloc_zeroed(pp_mb_max * (max_k / 2))? } else { Buf::empty(gpu.ctx) },
            x_sf_sub: if is_nvfp4 && has_pp { gpu.alloc_zeroed(pp_mb_max * (max_k / 16))? } else { Buf::empty(gpu.ctx) },
            qkvg: gpu.alloc_zeroed(MAX_CHUNK_M * (2 * q_loc + 2 * kv_loc) * 2)?,
            q_rot: gpu.alloc_zeroed(MAX_CHUNK_M * q_loc * 2)?,
            part_o: gpu.alloc_zeroed(attn_rows * n_q * 128 * 4)?,
            part_ml: gpu.alloc_zeroed(attn_rows * n_q * 2 * 4)?,
            mlp_gu: gpu.alloc_zeroed(MAX_CHUNK_M * 2 * i_loc * 2)?,
            partial_h: gpu.alloc_zeroed(MAX_CHUNK_M * h * 2)?,
            partial_peer: if has_pp { gpu.alloc_zeroed(pp_mb_max * h * 2)? } else { Buf::empty(gpu.ctx) },
            logits: gpu.alloc_zeroed(16 * v_loc * 4)?,
            tk_part_val: gpu.alloc_zeroed(64 * Q2_SCREEN_CTAS * 4 * 4)?,
            tk_part_id: gpu.alloc_zeroed(64 * Q2_SCREEN_CTAS * 4 * 4)?,
            tk_val: gpu.alloc_zeroed(64 * TOPK_EXCHANGE * 4)?,
            tk_id: gpu.alloc_zeroed(64 * TOPK_EXCHANGE * 4)?,
            host_tk_val: HostBuf::new(64 * TOPK_EXCHANGE * 4, false)?,
            host_tk_id: HostBuf::new(64 * TOPK_EXCHANGE * 4, false)?,
            q2_gsum32: if is_fq4 || is_nvfp4 { gpu.alloc_zeroed(64 * (h / 32) * 4)? } else { Buf::empty(gpu.ctx) },
            q2_cand_val: if is_fq4 || is_nvfp4 { gpu.alloc_zeroed(64 * Q2_SCREEN_CTAS * 2 * 4)? } else { Buf::empty(gpu.ctx) },
            q2_cand_id: if is_fq4 || is_nvfp4 { gpu.alloc_zeroed(64 * Q2_SCREEN_CTAS * 2 * 4)? } else { Buf::empty(gpu.ctx) },
            tree_pos_off: gpu.alloc_zeroed(64 * 4)?,
            tree_mask: gpu.alloc_zeroed(64 * 8)?,
            tree_path: gpu.alloc_zeroed(64 * 4)?,
            tap_buf: if rank == 0 {
                gpu.alloc_zeroed(tap_rows * 5 * h * 2)?
            } else {
                Buf::empty(gpu.ctx)
            },
            tap_buf2: if has_pp {
                gpu.alloc_zeroed(tap_rows * 2 * h * 2)?
            } else {
                Buf::empty(gpu.ctx)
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
            ranks.push(RankState { gpu, k, w, kv, pp_peer_kv, s, attn_rx });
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
            let batch_slots: usize = if w.is_nvfp4
                && max_ctx >= 4096
                && std::env::var("MGX_BATCH2").ok().as_deref() != Some("0")
            {
                let default_slots = if max_ctx >= 8192 { 4usize } else { 2usize };
                std::env::var("MGX_BATCH_SLOTS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(default_slots)
                    .clamp(1, if max_ctx >= 8192 { 4 } else { 2 })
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
            ranks.push(RankState { gpu, k, w, kv, pp_peer_kv, s, attn_rx });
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

    #[allow(clippy::too_many_arguments)]
    fn launch_tp_projection(
        rs: &RankState,
        mat: &QuantMatrix,
        m: usize,
        ex: Option<&Tp2Exchange>,
        mode: u8,
        sync_slot: usize,
        flag_val: u32,
        allow_rx_dma: bool,
    ) -> Result<Projection> {
        let ping = sync_slot & 1;
        let mat_n = mat.n();
        // Q6_0 mode (mode == 6): coalesced 128B WC publish + adaptive side-stream H2D DMA receive!
        // Empirically optimal on dual 5060 Ti (PCIe 4.0 x16 + PCIe 3.0 x4):
        //   - M >= 64: Rank 1 DMA on BOTH attn & mlp (-26.3 ms on pp=512, -2.5 ms on M=64!)
        //   - M == 16: Rank 1 BOTH + Rank 0 mlp (RX=2 -> 23.84 ms)
        //   - M == 32: Rank 1 attn only (RX=0 -> 27.12 ms)
        if let Some(ex) = ex.filter(|_| m >= 16 && mode == 6 && mat_n % 64 == 0) {
            static Q6_RX_DMA: std::sync::OnceLock<i8> = std::sync::OnceLock::new();
            static Q6_FUSED: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
            let rx_override = *Q6_RX_DMA.get_or_init(|| {
                std::env::var("MGX_Q6_RX_DMA")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(-1)
            });
            let rx_mode: u8 = if rx_override >= 0 {
                rx_override as u8
            } else if m >= 48 {
                1
            } else if m == 16 {
                2
            } else {
                0
            };
            let fused_mode = *Q6_FUSED.get_or_init(|| {
                std::env::var("MGX_Q6_FUSED")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0)
            });
            let len = (m * mat_n * 13) / 16; // lo(1/2) + hi(1/4) + sc(1/16) = 13/16
            let want_rx = len <= rs.s.part_o.bytes
                && match rx_mode {
                    0 => rs.w.rank == 1 && ping == 0 && (m == 16 || m == 32),
                    1 => rs.w.rank == 1,
                    2 => rs.w.rank == 1 || (rs.w.rank == 0 && ping == 1 && allow_rx_dma),
                    3 => rs.w.rank == 1 || (rs.w.rank == 0 && allow_rx_dma),
                    4 => rs.w.rank == 1 && ping == 1,
                    5 => false,
                    _ => rs.w.rank == 1,
                };
            let mut rx_done = None;
            if want_rx {
                if let Some((start, done)) = rs.attn_rx {
                    let (src_off, peer_flag) = if rs.w.rank == 1 {
                        (
                            crate::handoff::OFF_BUF_G0_TO_G1 + ping * crate::handoff::SLOT_BYTES,
                            ex.flag_g0_to_g1(sync_slot * 4),
                        )
                    } else {
                        (
                            crate::handoff::OFF_BUF_G1_TO_G0 + ping * crate::handoff::SLOT_BYTES,
                            ex.flag_g1_to_g0(sync_slot * 4),
                        )
                    };
                    let src = ex.payload_buf.host_ptr().wrapping_add(src_off);
                    rs.gpu.record(start, false)?;
                    rs.gpu.wait_event(start, true)?;
                    rs.gpu.wait_value_side(peer_flag, flag_val)?;
                    rs.gpu.htod_ptr_side(rs.s.part_o.ptr, src, len)?;
                    rs.gpu.record(done, true)?;
                    rx_done = Some(done);
                }
            }
            let can_fuse_q6 = (m == 16 || m == 32)
                && matches!(mat, QuantMatrix::Nvfp4(_))
                && (fused_mode == 1 || (fused_mode == 2 && !(rs.w.rank == 1 && ping == 0)));
            if can_fuse_q6 {
                let nv = mat.as_nvfp4();
                let buf = if rs.w.rank == 0 { ex.buf_g0_to_g1(ping) } else { ex.buf_g1_to_g0(ping) };
                let lo_bytes = (m * mat_n) / 2;
                let hi_bytes = (m * mat_n) / 4;
                let kern = if m == 16 {
                    rs.k.gemm_nvfp4_mma_m16_bn64_q6
                } else {
                    rs.k.gemm_nvfp4_mma_m32_bn64_q6
                };
                rs.gpu.launch(
                    kern,
                    ((nv.n / 64) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(nv.w_u8.ptr),
                        Arg::P(nv.w_sf_tm.ptr),
                        Arg::P(nv.tile_gscale.ptr),
                        Arg::P(rs.s.x_u8.ptr),
                        Arg::P(rs.s.x_sf.ptr),
                        Arg::P(rs.s.partial_h.ptr),
                        Arg::I(m as i32),
                        Arg::I(nv.n as i32),
                        Arg::I(nv.k as i32),
                        Arg::P(buf),
                        Arg::P(buf + lo_bytes as u64),
                        Arg::P(buf + (lo_bytes + hi_bytes) as u64),
                    ],
                )?;
                return Ok(match rx_done {
                    Some(done) => Projection::PublishedAndReceiving(done),
                    None => Projection::Published(0),
                });
            }
            if let Some(done) = rx_done {
                Self::launch_linear(rs, mat, rs.s.partial_h.ptr, m)?;
                return Ok(Projection::Receiving(done));
            }
        }
        if let Some(ex) = ex.filter(|_| (m == 16 || m == 32) && mode == 2 && mat_n % 64 == 0 && !mat.is_gguf()) {
            let bytes = m * mat_n;
            // Contiguous qs + sc layout enables single-DMA H2D side-stream receive on both attn & MLP!
            let sc_offset = bytes;
            if ping == 0 && rs.w.rank == 1 {
                if let Some((start, done)) = rs.attn_rx {
                    let src = ex
                        .payload_buf
                        .host_ptr()
                        .wrapping_add(crate::handoff::OFF_BUF_G0_TO_G1);
                    let len = bytes + bytes / 16;
                    debug_assert!(len <= rs.s.part_o.bytes);
                    rs.gpu.record(start, false)?;
                    rs.gpu.wait_event(start, true)?;
                    rs.gpu.wait_value_side(ex.flag_g0_to_g1(sync_slot * 4), flag_val)?;
                    rs.gpu.htod_ptr_side(rs.s.part_o.ptr, src, len)?;
                    rs.gpu.record(done, true)?;
                    Self::launch_linear(rs, mat, rs.s.partial_h.ptr, m)?;
                    return Ok(Projection::Receiving(done));
                }
            }
            let rx_mode: u8 = std::env::var("MGX_RX_DMA")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(1);
            let want_rx = match rx_mode {
                0 => false,
                1 => rs.w.rank == 0 && ping == 1 && allow_rx_dma,
                2 => rs.w.rank == 0 && allow_rx_dma,
                _ => false,
            };
            let mut rx_done = None;
            if want_rx {
                if let Some((start, done)) = rs.attn_rx {
                    let src = ex
                        .payload_buf
                        .host_ptr()
                        .wrapping_add(crate::handoff::OFF_BUF_G1_TO_G0 + ping * crate::handoff::SLOT_BYTES);
                    let peer_flag = ex.flag_g1_to_g0(sync_slot * 4);
                    let len = bytes + bytes / 16;
                    debug_assert!(len <= rs.s.part_o.bytes);
                    rs.gpu.record(start, false)?;
                    rs.gpu.wait_event(start, true)?;
                    rs.gpu.wait_value_side(peer_flag, flag_val)?;
                    rs.gpu.htod_ptr_side(rs.s.part_o.ptr, src, len)?;
                    rs.gpu.record(done, true)?;
                    rx_done = Some(done);
                }
            }
            let buf = if rs.w.rank == 0 { ex.buf_g0_to_g1(ping) } else { ex.buf_g1_to_g0(ping) };
            match mat {
                QuantMatrix::Nvfp4(nv) => {
                    let kern = if m == 16 {
                        rs.k.gemm_nvfp4_mma_m16_bn64_q8
                    } else {
                        rs.k.gemm_nvfp4_mma_m32_bn64_q8
                    };
                    rs.gpu.launch(
                        kern,
                        ((nv.n / 64) as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(nv.w_u8.ptr),
                            Arg::P(nv.w_sf_tm.ptr),
                            Arg::P(nv.tile_gscale.ptr),
                            Arg::P(rs.s.x_u8.ptr),
                            Arg::P(rs.s.x_sf.ptr),
                            Arg::P(rs.s.partial_h.ptr),
                            Arg::I(m as i32),
                            Arg::I(nv.n as i32),
                            Arg::I(nv.k as i32),
                            Arg::P(buf),
                            Arg::P(buf + sc_offset as u64),
                        ],
                    )?;
                }
                QuantMatrix::Gguf(_) => {
                    unreachable!("GGML handled by local launch_linear path")
                }
                QuantMatrix::Fq4(fq) => {
                    let kern = if m == 16 {
                        rs.k.gemm_fq4_i8_mma_bn64_q8
                    } else {
                        rs.k.gemm_fq4_i8_mma_prefill_q8
                    };
                    rs.gpu.launch(
                        kern,
                        ((fq.n / 64) as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(fq.qw.ptr),
                            Arg::P(fq.sc_off_gm.ptr),
                            Arg::P(rs.s.xq.ptr),
                            Arg::P(rs.s.x_scale.ptr),
                            Arg::P(rs.s.x_gsum.ptr),
                            Arg::P(rs.s.partial_h.ptr),
                            Arg::I(m as i32),
                            Arg::I(fq.n as i32),
                            Arg::I(fq.k as i32),
                            Arg::P(buf),
                            Arg::P(buf + sc_offset as u64),
                        ],
                    )?;
                }
            }
            return Ok(match rx_done {
                Some(done) => Projection::PublishedAndReceiving(done),
                None => Projection::Published(sc_offset),
            });
        }
        Self::launch_linear(rs, mat, rs.s.partial_h.ptr, m)?;
        Ok(Projection::Local)
    }

    fn launch_linear(rs: &RankState, mat: &QuantMatrix, out_ptr: u64, m: usize) -> Result<()> {
        match mat {
            QuantMatrix::Fq4(fq) => Self::launch_fq4_linear_from(
                rs,
                fq,
                rs.s.xq.ptr,
                rs.s.x_scale.ptr,
                rs.s.x_gsum.ptr,
                out_ptr,
                m,
            ),
            QuantMatrix::Nvfp4(nv) => Self::launch_nvfp4_linear_from(
                rs,
                nv,
                rs.s.x_u8.ptr,
                rs.s.x_sf.ptr,
                rs.s.x_bf16.ptr,
                out_ptr,
                m,
                true,
            ),
            QuantMatrix::Gguf(gm) => Self::launch_gguf_linear_from(
                rs,
                gm,
                rs.s.x_bf16.ptr,
                out_ptr,
                m,
            ),
        }
    }

    fn launch_linear_pp(rs: &RankState, mat: &QuantMatrix, use_sub: bool, out_ptr: u64, m: usize) -> Result<()> {
        match mat {
            QuantMatrix::Fq4(fq) => {
                if use_sub {
                    Self::launch_fq4_linear_from(
                        rs,
                        fq,
                        rs.s.xq_sub.ptr,
                        rs.s.x_scale_sub.ptr,
                        rs.s.x_gsum_sub.ptr,
                        out_ptr,
                        m,
                    )
                } else {
                    Self::launch_fq4_linear_from(
                        rs,
                        fq,
                        rs.s.xq.ptr,
                        rs.s.x_scale.ptr,
                        rs.s.x_gsum.ptr,
                        out_ptr,
                        m,
                    )
                }
            }
            QuantMatrix::Nvfp4(nv) => {
                let (u_ptr, s_ptr) = if use_sub {
                    (rs.s.x_u8_sub.ptr, rs.s.x_sf_sub.ptr)
                } else {
                    (rs.s.x_u8.ptr, rs.s.x_sf.ptr)
                };
                // In PP=2 layers always use W4A4 MMA (even if tail micro-batch m <= 4) so x_bf16 is not needed!
                Self::launch_nvfp4_linear_from(rs, nv, u_ptr, s_ptr, 0, out_ptr, m, false)
            }
            QuantMatrix::Gguf(gm) => {
                let x_ptr = if use_sub { rs.s.x_bf16_sub.ptr } else { rs.s.x_bf16.ptr };
                Self::launch_gguf_linear_from(rs, gm, x_ptr, out_ptr, m)
            }
        }
    }

    fn launch_gguf_linear_from(
        rs: &RankState,
        mat: &GgufMatrix,
        x_bf16_ptr: u64,
        out_ptr: u64,
        m: usize,
    ) -> Result<()> {
        let y_stride = mat.n as i32;
        static CUBLAS_M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let cublas_m = *CUBLAS_M.get_or_init(|| {
            std::env::var("MGX_GGML_CUBLAS_M")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(48)
        });
        for seg in &mat.segs {
            let ks = rs.k.ggml_lin.get(&seg.ggml_type)
                .ok_or_else(|| anyhow::anyhow!("unsupported GGML type {}", seg.ggml_type))?;
            if m <= 4 {
                let grid = ((seg.n as u32).div_ceil(8), m as u32, 1);
                rs.gpu.launch(
                    ks.gemv,
                    grid,
                    128,
                    0,
                    &[
                        Arg::P(seg.data.ptr),
                        Arg::P(x_bf16_ptr),
                        Arg::P(out_ptr),
                        Arg::I(seg.n as i32),
                        Arg::I(seg.k as i32),
                        Arg::I(y_stride),
                        Arg::I(seg.row_off as i32),
                    ],
                )?;
            } else if m >= cublas_m {
                // L2-resident chunked dequant (<= 13.6 MB per chunk inside 32 MB L2!) + cuBLAS BF16 TC!
                let nb = seg.k / 256;
                let row_bytes = nb * crate::weights::ggml_sb256_bytes_rust(seg.ggml_type);
                let max_chunk_rows = ((1024 * 6656) / seg.k).clamp(128, 2048) & !127usize;
                let max_buf_rows = (rs.s.ggml_deq_bf16.bytes / (seg.k * 2)).max(128);
                let n_chunk = max_chunk_rows.min(max_buf_rows);
                let mut r0 = 0usize;
                while r0 < seg.n {
                    let n_cur = (seg.n - r0).min(n_chunk);
                    rs.gpu.launch(
                        ks.deq,
                        (n_cur as u32, nb as u32, 1),
                        32,
                        0,
                        &[
                            Arg::P(seg.data.ptr + (r0 * row_bytes) as u64),
                            Arg::P(rs.s.ggml_deq_bf16.ptr),
                            Arg::I(n_cur as i32),
                            Arg::I(seg.k as i32),
                        ],
                    )?;
                    rs.gpu.gemm_bf16_out(
                        x_bf16_ptr,
                        rs.s.ggml_deq_bf16.ptr,
                        out_ptr + ((seg.row_off + r0) * 2) as u64,
                        m,
                        seg.k,
                        n_cur,
                        mat.n,
                    )?;
                    r0 += n_cur;
                }
            } else if m <= 16 {
                let grid = ((seg.n as u32).div_ceil(16), (m as u32).div_ceil(16), 1);
                rs.gpu.launch(
                    ks.m16,
                    grid,
                    128,
                    0,
                    &[
                        Arg::P(seg.data.ptr),
                        Arg::P(x_bf16_ptr),
                        Arg::P(out_ptr),
                        Arg::I(m as i32),
                        Arg::I(seg.n as i32),
                        Arg::I(seg.k as i32),
                        Arg::I(y_stride),
                        Arg::I(seg.row_off as i32),
                    ],
                )?;
            } else {
                let grid = ((seg.n as u32).div_ceil(16), (m as u32).div_ceil(32), 1);
                rs.gpu.launch(
                    ks.m32,
                    grid,
                    128,
                    0,
                    &[
                        Arg::P(seg.data.ptr),
                        Arg::P(x_bf16_ptr),
                        Arg::P(out_ptr),
                        Arg::I(m as i32),
                        Arg::I(seg.n as i32),
                        Arg::I(seg.k as i32),
                        Arg::I(y_stride),
                        Arg::I(seg.row_off as i32),
                    ],
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_nvfp4_linear_from(
        rs: &RankState,
        mat: &crate::weights::Nvfp4Matrix,
        x_u8_ptr: u64,
        x_sf_ptr: u64,
        x_bf16_ptr: u64,
        out_ptr: u64,
        m: usize,
        allow_gemv: bool,
    ) -> Result<()> {
        if allow_gemv && m <= 4 {
            let grid = ((mat.n as u32).div_ceil(8), m as u32, 1);
            rs.gpu.launch(
                rs.k.gemv_nvfp4_bf16,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.w_u8.ptr),
                    Arg::P(mat.w_sf_tm.ptr),
                    Arg::P(mat.tile_gscale.ptr),
                    Arg::P(x_bf16_ptr),
                    Arg::P(out_ptr),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        } else if m <= 16 {
            let grid = ((mat.n as u32).div_ceil(64), (m as u32).div_ceil(16), 1);
            rs.gpu.launch(
                rs.k.gemm_nvfp4_mma_m16_bn64,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.w_u8.ptr),
                    Arg::P(mat.w_sf_tm.ptr),
                    Arg::P(mat.tile_gscale.ptr),
                    Arg::P(x_u8_ptr),
                    Arg::P(x_sf_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        } else if m <= 32 {
            let grid = ((mat.n as u32).div_ceil(64), (m as u32).div_ceil(32), 1);
            rs.gpu.launch(
                rs.k.gemm_nvfp4_mma_m32_bn64,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.w_u8.ptr),
                    Arg::P(mat.w_sf_tm.ptr),
                    Arg::P(mat.tile_gscale.ptr),
                    Arg::P(x_u8_ptr),
                    Arg::P(x_sf_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        } else {
            let grid = ((m as u32).div_ceil(64), (mat.n as u32).div_ceil(64), 1);
            rs.gpu.launch(
                rs.k.gemm_nvfp4_mma_m64_bn64,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.w_u8.ptr),
                    Arg::P(mat.w_sf_tm.ptr),
                    Arg::P(mat.tile_gscale.ptr),
                    Arg::P(x_u8_ptr),
                    Arg::P(x_sf_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_fq4_linear_from(
        rs: &RankState,
        mat: &crate::weights::Fq4Matrix,
        xq_ptr: u64,
        xsc_ptr: u64,
        xgs_ptr: u64,
        out_ptr: u64,
        m: usize,
    ) -> Result<()> {
        if m <= 4 {
            let grid = ((mat.n as u32).div_ceil(8), m as u32, 1);
            rs.gpu.launch(
                rs.k.gemv_fq4_i8,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.qw.ptr),
                    Arg::P(mat.sc_off.ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        } else if m <= 16 {
            // On dual 5060 Ti, Verify-16 also benefits from BN=64 on narrow projections.
            // Smaller batches keep the wide-MLP-only dispatch.
            // Wave-5D: m == 32 falls through to BM=32 BN=64 `gemm_fq4_i8_mma_prefill` (single weight read!)
            let (kern, bn, blk) = if m == 16 || mat.n >= 8192 {
                (rs.k.gemm_fq4_i8_mma_bn64, 64u32, 128u32)
            } else {
                (rs.k.gemm_fq4_i8_mma, 32u32, 128u32)
            };
            let grid = ((mat.n as u32).div_ceil(bn), (m as u32).div_ceil(16), 1);
            rs.gpu.launch(
                kern,
                grid,
                blk,
                0,
                &[
                    Arg::P(mat.qw.ptr),
                    Arg::P(mat.sc_off_gm.ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        } else if m >= 64 {
            let grid = ((m as u32).div_ceil(64), (mat.n as u32).div_ceil(64), 1);
            rs.gpu.launch(
                rs.k.gemm_fq4_i8_mma_prefill64,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.qw.ptr),
                    Arg::P(mat.sc_off_gm.ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        } else {
            let grid = ((mat.n as u32).div_ceil(64), (m as u32).div_ceil(32), 1);
            rs.gpu.launch(
                rs.k.gemm_fq4_i8_mma_prefill,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.qw.ptr),
                    Arg::P(mat.sc_off_gm.ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_rank_step(
        rs: &RankState,
        cfg: &MuseGlimmerConfig,
        ex: Option<&Tp2Exchange>,
        dflash: Option<&DFlash2Engine>,
        m: usize,
        n_splits: usize,
        compute_logits: bool,
        capture_taps: bool,
        tree_mode: bool,
        flag_val: u32,
        kv_slot: usize,
        batch2: bool,
    ) -> Result<()> {
        let h = cfg.hidden_size;
        let tp = rs.w.tp_size;
        let n_q = cfg.num_attention_heads / tp;
        let n_kv = cfg.num_key_value_heads / tp;
        let i_loc = cfg.intermediate_size / tp;
        let scale = cfg.attn_scale();
        let swa = cfg.sliding_window;
        // Wave-5C + Q6: MGX_TP2_Q6=1 (Q6_0 attn + Q8_0 overlapped MLP), 2 (Q6_0 both);
        // Default: Q6_0 (2) on NVFP4 (saves 1.3ms M=16 / 2.6ms M=32 with zero quality loss!),
        // Q8_0 (0) on INT4 (where 3-stage fused _q8 overlaps cleanly).
        let default_q6: u8 = if rs.w.is_nvfp4 { 2 } else { 0 };
        let tp2_q6_mode: u8 = std::env::var("MGX_TP2_Q6")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_q6);
        let tp2_q4_mode: u8 = std::env::var("MGX_TP2_Q4")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let attn_wc_mode: u8 = if m < 4 {
            1
        } else if tp2_q6_mode >= 1 {
            6
        } else if tp2_q4_mode == 1 {
            4
        } else {
            2
        };
        let mlp_wc_mode: u8 = if m < 4 {
            1
        } else if tp2_q6_mode == 2 {
            6
        } else if tp2_q4_mode == 1 || tp2_q4_mode == 2 {
            4
        } else {
            2
        };
        let n_layers = cfg.num_hidden_layers;

        // 1. Parameter-free embedding RMSNorm + Layer 0 input_norm + quant
        let wkind = rs.w.kind;
        let bf16_ptr = if wkind == WeightKind::Nvfp4 && m <= 4 { rs.s.x_bf16.ptr } else { 0u64 };
        rs.gpu.launch(
            rs.k.embed_norm_bf16,
            (m as u32, 1, 1),
            256,
            0,
            &[Arg::P(rs.s.h.ptr), Arg::I(h as i32), Arg::F(cfg.rms_norm_eps)],
        )?;
        match wkind {
            WeightKind::Nvfp4 => {
                rs.gpu.launch(
                    rs.k.rmsnorm_quant_nvfp4,
                    (m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.h.ptr),
                        Arg::P(rs.w.layers[0].input_norm.ptr),
                        Arg::P(rs.s.x_u8.ptr),
                        Arg::P(rs.s.x_sf.ptr),
                        Arg::P(bf16_ptr),
                        Arg::I(h as i32),
                        Arg::F(cfg.rms_norm_eps),
                    ],
                )?;
            }
            WeightKind::Gguf => {
                rs.gpu.launch(
                    rs.k.rmsnorm_bf16,
                    (m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.h.ptr),
                        Arg::P(rs.w.layers[0].input_norm.ptr),
                        Arg::P(rs.s.x_bf16.ptr),
                        Arg::I(h as i32),
                        Arg::F(cfg.rms_norm_eps),
                    ],
                )?;
            }
            WeightKind::Fq4 => {
                rs.gpu.launch(
                    rs.k.rmsnorm_quant_i8_g256,
                    (m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.h.ptr),
                        Arg::P(rs.w.layers[0].input_norm.ptr),
                        Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.x_scale.ptr),
                        Arg::P(rs.s.x_gsum.ptr),
                        Arg::I(h as i32),
                        Arg::F(cfg.rms_norm_eps),
                    ],
                )?;
            }
        }

        let mut swa_idx = 0usize;
        let mut glob_idx = 0usize;

        let max_multi_lm = if rs.w.is_nvfp4 { 64usize } else { 32usize };
        let spec_commit = capture_taps
            && rs.w.rank == 0
            && (m == 16 || m == 32 || (rs.w.is_nvfp4 && (m == 48 || m == 64)))
            && dflash.is_some();

        for l in 0..n_layers {
            if capture_taps && rs.w.rank == 0 {
                if let Some(tap_idx) = DFLASH_TAPS.iter().position(|&tl| tl == l) {
                    rs.gpu.launch(
                        rs.k.capture_tap_bf16,
                        (((h / 8) as u32).div_ceil(256), m as u32, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.h.ptr),
                            Arg::P(rs.s.tap_buf.ptr),
                            Arg::I(h as i32),
                            Arg::I(tap_idx as i32),
                        ],
                    )?;
                    // Speculative Overlapped Context Commit!
                    // Right after tap 4 (layer 49), fire DFlash-2 fc + 5-layer K/V commit on GPU0 `side` stream
                    // IN PARALLEL with Target layers 49-51 + Target lm_head!
                    if tap_idx == DFLASH_TAPS.len() - 1 && spec_commit {
                        let df = dflash.unwrap();
                        rs.gpu.record(df.ev_taps_ready, false)?;
                        rs.gpu.wait_event(df.ev_taps_ready, true)?;
                        if batch2 {
                            // Overlap ALL B in {2,3,4} active slots' DFlash-2 commits behind Target L49-51 + lm_head!
                            let batch_n = m / 16;
                            for bi in 0..batch_n {
                                let tap_bi = rs.s.tap_buf.ptr + (bi * 16 * DFLASH_TAPS.len() * h * 2) as u64;
                                let pos_bi = rs.s.pos_dev_arr.ptr + (bi * 4) as u64;
                                let slot_bi = rs.s.pos_dev_arr.ptr + ((4 + bi) * 4) as u64;
                                df.enqueue_commit_context_side_dyn(&rs.gpu, tap_bi, pos_bi, slot_bi, 16)?;
                            }
                        } else {
                            df.enqueue_commit_context_side_slot(&rs.gpu, rs.s.tap_buf.ptr, rs.s.pos_dev.ptr, m, kv_slot)?;
                        }
                        rs.gpu.record(df.ev_ctx_done, true)?;
                    }
                }
            }
            let lw = &rs.w.layers[l];
            let is_sliding = cfg.is_sliding(l);
            let theta = cfg.rope_theta(l);

            // Fused QKV + Gate linear (reads quantized input prepared by layer l-1's fused TP2 epilogue!)
            Self::launch_linear(rs, &lw.qkvg, rs.s.qkvg.ptr, m)?;

            // QK-norm + RoPE (if sliding) + KV write
            let kv_slot_eff = if batch2 { 0 } else { kv_slot };
            let (kc_ptr, vc_ptr, ks_ptr, vs_ptr) = if is_sliding {
                let idx = swa_idx;
                swa_idx += 1;
                rs.kv.layer_ptrs(kv_slot_eff, true, idx)
            } else {
                let idx = glob_idx;
                glob_idx += 1;
                rs.kv.layer_ptrs(kv_slot_eff, false, idx)
            };

            let tree_off_ptr = if tree_mode { rs.s.tree_pos_off.ptr } else { 0u64 };
            let tree_mask_ptr = if tree_mode { rs.s.tree_mask.ptr } else { 0u64 };

            if batch2 {
                rs.gpu.launch(
                    rs.k.qk_norm_rope_kv_write_b2,
                    ((n_q + n_kv) as u32, m as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.qkvg.ptr),
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.pos_dev_arr.ptr),
                        Arg::P(tree_off_ptr),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(theta),
                        Arg::F(cfg.rms_norm_eps),
                        Arg::U64(rs.kv.swa_slot_bytes as u64),
                        Arg::U64(rs.kv.glob_slot_bytes as u64),
                        Arg::U64(rs.kv.sc_slot_elems as u64),
                    ],
                )?;
            } else {
                rs.gpu.launch(
                    rs.k.qk_norm_rope_kv_write,
                    ((n_q + n_kv) as u32, m as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.qkvg.ptr),
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.pos_dev.ptr),
                        Arg::P(tree_off_ptr),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(theta),
                        Arg::F(cfg.rms_norm_eps),
                    ],
                )?;
            }

            // Basalt Layer-51 prefill skip (0-ULP exact!): Layer 51 is NOT a DFlash tap (max tap = 49),
            // so once KV is written for all M tokens, tokens 0..M-2 are dead on prefill chunks (M > 32)!
            if l + 1 == n_layers && m > max_multi_lm {
                if !compute_logits {
                    break;
                }
                let last = m - 1;
                let q_dim = n_q * 128;
                let kv_dim = n_kv * 128;
                let qkvg_stride = 2 * q_dim + 2 * kv_dim;
                let q_rot_last = rs.s.q_rot.ptr + (last * q_dim * 2) as u64;
                let qkvg_last = rs.s.qkvg.ptr + (last * qkvg_stride * 2) as u64;
                let h_last = rs.s.h.ptr + (last * h * 2) as u64;
                let layer_splits = if is_sliding { n_splits.min(8) } else { n_splits };
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_stage1,
                    (n_kv as u32, 1, layer_splits as u32),
                    128,
                    0,
                    &[
                        Arg::P(q_rot_last),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(rs.s.pos_dev_arr.ptr),
                        Arg::P(0),
                        Arg::P(0),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                    ],
                )?;
                match wkind {
                    WeightKind::Nvfp4 => {
                        rs.gpu.launch(
                            rs.k.attn_merge_gate_quant_nvfp4,
                            (1, 1, 1),
                            512,
                            0,
                            &[
                                Arg::P(rs.s.part_o.ptr),
                                Arg::P(rs.s.part_ml.ptr),
                                Arg::P(qkvg_last),
                                Arg::P(rs.s.x_u8.ptr),
                                Arg::P(rs.s.x_sf.ptr),
                                Arg::P(0),
                                Arg::I(n_q as i32),
                                Arg::I(n_kv as i32),
                                Arg::I(layer_splits as i32),
                            ],
                        )?;
                        Self::launch_nvfp4_linear_from(
                            rs, lw.o_proj.as_nvfp4(), rs.s.x_u8.ptr, rs.s.x_sf.ptr, 0, rs.s.partial_h.ptr, 1, false,
                        )?;
                    }
                    WeightKind::Gguf => {
                        rs.gpu.launch(
                            rs.k.attn_merge_gate_bf16,
                            (1, 1, 1),
                            512,
                            0,
                            &[
                                Arg::P(rs.s.part_o.ptr),
                                Arg::P(rs.s.part_ml.ptr),
                                Arg::P(qkvg_last),
                                Arg::P(rs.s.x_bf16.ptr),
                                Arg::I(n_q as i32),
                                Arg::I(n_kv as i32),
                                Arg::I(layer_splits as i32),
                            ],
                        )?;
                        Self::launch_linear(rs, &lw.o_proj, rs.s.partial_h.ptr, 1)?;
                    }
                    WeightKind::Fq4 => {
                        rs.gpu.launch(
                            rs.k.attn_merge_gate_quant_i8_g256,
                            (1, 1, 1),
                            512,
                            0,
                            &[
                                Arg::P(rs.s.part_o.ptr),
                                Arg::P(rs.s.part_ml.ptr),
                                Arg::P(qkvg_last),
                                Arg::P(rs.s.xq.ptr),
                                Arg::P(rs.s.x_scale.ptr),
                                Arg::P(rs.s.x_gsum.ptr),
                                Arg::I(n_q as i32),
                                Arg::I(n_kv as i32),
                                Arg::I(layer_splits as i32),
                            ],
                        )?;
                        Self::launch_linear(rs, &lw.o_proj, rs.s.partial_h.ptr, 1)?;
                    }
                }
                Self::tp2_allreduce_postnorm_fused_at(
                    rs, ex, h_last, lw.post_attn_norm.ptr, lw.pre_ffn_norm.ptr,
                    1, h, cfg.post_norm_eps, cfg.rms_norm_eps, l * 2, flag_val, 1, Projection::Local, false,
                )?;
                match wkind {
                    WeightKind::Nvfp4 => {
                        Self::launch_nvfp4_linear_from(
                            rs, lw.mlp_gu.as_nvfp4(), rs.s.x_u8.ptr, rs.s.x_sf.ptr, 0, rs.s.mlp_gu.ptr, 1, false,
                        )?;
                        rs.gpu.launch(
                            rs.k.swiglu_quant_nvfp4,
                            (1, 1, 1),
                            512,
                            0,
                            &[
                                Arg::P(rs.s.mlp_gu.ptr),
                                Arg::P(rs.s.x_u8.ptr),
                                Arg::P(rs.s.x_sf.ptr),
                                Arg::P(0),
                                Arg::I(i_loc as i32),
                            ],
                        )?;
                        Self::launch_nvfp4_linear_from(
                            rs, lw.mlp_dn.as_nvfp4(), rs.s.x_u8.ptr, rs.s.x_sf.ptr, 0, rs.s.partial_h.ptr, 1, false,
                        )?;
                    }
                    WeightKind::Gguf => {
                        Self::launch_linear(rs, &lw.mlp_gu, rs.s.mlp_gu.ptr, 1)?;
                        rs.gpu.launch(
                            rs.k.swiglu_bf16,
                            (1, 1, 1),
                            512,
                            0,
                            &[Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_bf16.ptr), Arg::I(i_loc as i32)],
                        )?;
                        Self::launch_linear(rs, &lw.mlp_dn, rs.s.partial_h.ptr, 1)?;
                    }
                    WeightKind::Fq4 => {
                        Self::launch_linear(rs, &lw.mlp_gu, rs.s.mlp_gu.ptr, 1)?;
                        rs.gpu.launch(
                            rs.k.swiglu_quant_i8_g256,
                            (1, 1, 1),
                            512,
                            0,
                            &[
                                Arg::P(rs.s.mlp_gu.ptr),
                                Arg::P(rs.s.xq.ptr),
                                Arg::P(rs.s.x_scale.ptr),
                                Arg::P(rs.s.x_gsum.ptr),
                                Arg::I(i_loc as i32),
                            ],
                        )?;
                        Self::launch_linear(rs, &lw.mlp_dn, rs.s.partial_h.ptr, 1)?;
                    }
                }
                Self::tp2_allreduce_postnorm_fused_at(
                    rs, ex, h_last, lw.post_ffn_norm.ptr, rs.w.final_norm.ptr,
                    1, h, cfg.post_norm_eps, cfg.rms_norm_eps, l * 2 + 1, flag_val, 1, Projection::Local, false,
                )?;
                break;
            }

            // Grouped-Head (G=16) SM86 Tensor Core Attention + Fused Merge/Gate/Quant!
            // Wave-8: 4-token-per-CTA `attn_gqa16_tc_tree4` cuts KV reads 4x vs stage1 (2x vs prefill2)!
            let layer_splits = if is_sliding { n_splits.min(8) } else { n_splits };
            static USE_TREE4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_tree4 = *USE_TREE4.get_or_init(|| {
                std::env::var("MGX_ATTN_TREE4").ok().as_deref() != Some("0")
            });
            if batch2 {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_tree4_b2,
                    (n_kv as u32, (m as u32).div_ceil(4), layer_splits as u32),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(rs.s.pos_dev_arr.ptr),
                        Arg::P(tree_off_ptr),
                        Arg::P(tree_mask_ptr),
                        Arg::I(m as i32),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                        Arg::U64(rs.kv.swa_slot_bytes as u64),
                        Arg::U64(rs.kv.glob_slot_bytes as u64),
                        Arg::U64(rs.kv.sc_slot_elems as u64),
                    ],
                )?;
            } else if use_tree4 && m >= 16 {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_tree4,
                    (n_kv as u32, (m as u32).div_ceil(4), layer_splits as u32),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(rs.s.pos_dev.ptr),
                        Arg::P(tree_off_ptr),
                        Arg::P(tree_mask_ptr),
                        Arg::I(m as i32),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                    ],
                )?;
            } else if m >= 32 && layer_splits == 1 && !tree_mode {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_prefill2,
                    (n_kv as u32, (m as u32).div_ceil(2), 1),
                    64,
                    0,
                    &[
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(rs.s.pos_dev.ptr),
                        Arg::I(m as i32),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                    ],
                )?;
            } else {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_stage1,
                    (n_kv as u32, m as u32, layer_splits as u32),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(rs.s.pos_dev.ptr),
                        Arg::P(tree_off_ptr),
                        Arg::P(tree_mask_ptr),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                    ],
                )?;
            }

            match wkind {
                WeightKind::Nvfp4 => {
                    rs.gpu.launch(
                        rs.k.attn_merge_gate_quant_nvfp4,
                        (m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.part_o.ptr),
                            Arg::P(rs.s.part_ml.ptr),
                            Arg::P(rs.s.qkvg.ptr),
                            Arg::P(rs.s.x_u8.ptr),
                            Arg::P(rs.s.x_sf.ptr),
                            Arg::P(bf16_ptr),
                            Arg::I(n_q as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(layer_splits as i32),
                        ],
                    )?;
                }
                WeightKind::Gguf => {
                    rs.gpu.launch(
                        rs.k.attn_merge_gate_bf16,
                        (m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.part_o.ptr),
                            Arg::P(rs.s.part_ml.ptr),
                            Arg::P(rs.s.qkvg.ptr),
                            Arg::P(rs.s.x_bf16.ptr),
                            Arg::I(n_q as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(layer_splits as i32),
                        ],
                    )?;
                }
                WeightKind::Fq4 => {
                    rs.gpu.launch(
                        rs.k.attn_merge_gate_quant_i8_g256,
                        (m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.part_o.ptr),
                            Arg::P(rs.s.part_ml.ptr),
                            Arg::P(rs.s.qkvg.ptr),
                            Arg::P(rs.s.xq.ptr),
                            Arg::P(rs.s.x_scale.ptr),
                            Arg::P(rs.s.x_gsum.ptr),
                            Arg::I(n_q as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(layer_splits as i32),
                        ],
                    )?;
                }
            }

            // Row-parallel o_proj -> Fused AllReduce + PostAttnNorm + Residual + PreFFNNorm + Quant!
            let allow_rx_dma = !(spec_commit && l >= DFLASH_TAPS[DFLASH_TAPS.len() - 1]);
            let output = Self::launch_tp_projection(rs, &lw.o_proj, m, ex, attn_wc_mode, l * 2, flag_val, allow_rx_dma)?;
            Self::tp2_allreduce_postnorm_fused(
                rs,
                ex,
                lw.post_attn_norm.ptr,
                lw.pre_ffn_norm.ptr,
                m,
                h,
                cfg.post_norm_eps,
                cfg.rms_norm_eps,
                l * 2,
                flag_val,
                attn_wc_mode,
                output,
                false,
            )?;

            // Fused MLP gate+up -> SwiGLU + quant -> row-parallel down_proj
            Self::launch_linear(rs, &lw.mlp_gu, rs.s.mlp_gu.ptr, m)?;
            match wkind {
                WeightKind::Nvfp4 => {
                    rs.gpu.launch(
                        rs.k.swiglu_quant_nvfp4,
                        (m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.mlp_gu.ptr),
                            Arg::P(rs.s.x_u8.ptr),
                            Arg::P(rs.s.x_sf.ptr),
                            Arg::P(bf16_ptr),
                            Arg::I(i_loc as i32),
                        ],
                    )?;
                }
                WeightKind::Gguf => {
                    rs.gpu.launch(
                        rs.k.swiglu_bf16,
                        (m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.mlp_gu.ptr),
                            Arg::P(rs.s.x_bf16.ptr),
                            Arg::I(i_loc as i32),
                        ],
                    )?;
                }
                WeightKind::Fq4 => {
                    rs.gpu.launch(
                        rs.k.swiglu_quant_i8_g256,
                        (m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.mlp_gu.ptr),
                            Arg::P(rs.s.xq.ptr),
                            Arg::P(rs.s.x_scale.ptr),
                            Arg::P(rs.s.x_gsum.ptr),
                            Arg::I(i_loc as i32),
                        ],
                    )?;
                }
            }
            let output = Self::launch_tp_projection(rs, &lw.mlp_dn, m, ex, mlp_wc_mode, l * 2 + 1, flag_val, allow_rx_dma)?;

            // Fused AllReduce + PostFFNNorm + Residual + NEXT Layer input_norm (or final_norm!) + INT8 Quant!
            let (next_norm_ptr, quant_last_only) = if l + 1 < n_layers {
                (rs.w.layers[l + 1].input_norm.ptr, false)
            } else if compute_logits {
                (rs.w.final_norm.ptr, m > max_multi_lm)
            } else {
                (0u64, false)
            };
            Self::tp2_allreduce_postnorm_fused(
                rs,
                ex,
                lw.post_ffn_norm.ptr,
                next_norm_ptr,
                m,
                h,
                cfg.post_norm_eps,
                cfg.rms_norm_eps,
                l * 2 + 1,
                flag_val,
                mlp_wc_mode,
                output,
                quant_last_only,
            )?;
        }

        if compute_logits {
            // final_norm + INT8 quant was ALREADY fused into layer 51's epilogue!
            let lm_m = if m <= max_multi_lm { m } else { 1 };
            let out_val_ptr = if rs.w.rank == 1 {
                ex.unwrap().topk_val_g1()
            } else {
                rs.s.tk_val.ptr
            };
            let out_id_ptr = if rs.w.rank == 1 {
                ex.unwrap().topk_id_g1()
            } else {
                rs.s.tk_id.ptr
            };

            if let QuantMatrix::Gguf(gm) = &rs.w.lm_head {
                let seg = &gm.segs[0];
                let ks = rs.k.ggml_lm.get(&seg.ggml_type)
                    .ok_or_else(|| anyhow::anyhow!("unsupported GGML lm_head type {}", seg.ggml_type))?;
                if lm_m <= 4 {
                    rs.gpu.launch(
                        ks.f32_gemv,
                        ((seg.n as u32).div_ceil(8), lm_m as u32, 1),
                        128,
                        0,
                        &[
                            Arg::P(seg.data.ptr),
                            Arg::P(rs.s.x_bf16.ptr),
                            Arg::P(rs.s.logits.ptr),
                            Arg::I(seg.n as i32),
                            Arg::I(seg.k as i32),
                            Arg::F(cfg.output_multiplier),
                            Arg::F(cfg.final_logit_softcapping),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.topk64_stage1,
                        (64, lm_m as u32, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.logits.ptr),
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::I(seg.n as i32),
                            Arg::I(rs.w.vocab_offset as i32),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.topk64_stage2,
                        (lm_m as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::P(out_val_ptr),
                            Arg::P(out_id_ptr),
                            Arg::I(64 * 16),
                            Arg::I(TOPK_EXCHANGE as i32),
                        ],
                    )?;
                } else {
                    let lm_ctas = rs.gpu.lm_head_ctas();
                    let kern = if lm_m > 16 { ks.m32_topk } else { ks.m16_topk };
                    rs.gpu.launch(
                        kern,
                        (lm_ctas as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(seg.data.ptr),
                            Arg::P(rs.s.x_bf16.ptr),
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::I(lm_m as i32),
                            Arg::I(seg.n as i32),
                            Arg::I(seg.k as i32),
                            Arg::I(rs.w.vocab_offset as i32),
                            Arg::F(cfg.output_multiplier),
                            Arg::F(cfg.final_logit_softcapping),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.topk64_stage2,
                        (lm_m as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::P(out_val_ptr),
                            Arg::P(out_id_ptr),
                            Arg::I((lm_ctas * 4) as i32),
                            Arg::I(TOPK_EXCHANGE as i32),
                        ],
                    )?;
                }
            } else if let QuantMatrix::Nvfp4(nv) = &rs.w.lm_head {
                if lm_m <= 4 {
                    rs.gpu.launch(
                        rs.k.lm_head_nvfp4_f32,
                        ((nv.n as u32).div_ceil(8), lm_m as u32, 1),
                        128,
                        0,
                        &[
                            Arg::P(nv.w_u8.ptr),
                            Arg::P(nv.w_sf_tm.ptr),
                            Arg::P(nv.tile_gscale.ptr),
                            Arg::P(rs.s.x_bf16.ptr),
                            Arg::P(rs.s.logits.ptr),
                            Arg::I(nv.n as i32),
                            Arg::I(nv.k as i32),
                            Arg::F(cfg.output_multiplier),
                            Arg::F(cfg.final_logit_softcapping),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.topk64_stage1,
                        (64, lm_m as u32, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.logits.ptr),
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::I(nv.n as i32),
                            Arg::I(rs.w.vocab_offset as i32),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.topk64_stage2,
                        (lm_m as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::P(out_val_ptr),
                            Arg::P(out_id_ptr),
                            Arg::I(64 * 16),
                            Arg::I(TOPK_EXCHANGE as i32),
                        ],
                    )?;
                } else if lm_m <= 16 && rs.w.q2_head.is_some() {
                    let q2 = rs.w.q2_head.as_ref().unwrap();
                    // Basalt 2-Bit Q2 Proxy Screen (single 190 MB weight pass for M<=16!) + 100% Exact NVFP4 Top-128 Rescore!
                    // (For M=32, native Blackwell 760 TOPS sm_120a W4A4 MMA is faster: 0.91 ms vs 1.27 ms SM86 INT8 TC!)
                    rs.gpu.launch(
                        rs.k.q2_prep_nvfp4_to_i8_gsum32,
                        (lm_m as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.x_u8.ptr),
                            Arg::P(rs.s.x_sf.ptr),
                            Arg::P(rs.s.xq.ptr),
                            Arg::P(rs.s.q2_gsum32.ptr),
                            Arg::I(q2.k as i32),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.lm_head_q2_screen_i8_mma,
                        (Q2_SCREEN_CTAS as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(q2.data.ptr),
                            Arg::P(q2.scale.ptr),
                            Arg::P(rs.s.xq.ptr),
                            Arg::P(rs.s.q2_gsum32.ptr),
                            Arg::P(rs.s.q2_cand_val.ptr),
                            Arg::P(rs.s.q2_cand_id.ptr),
                            Arg::I(lm_m as i32),
                            Arg::I(q2.n as i32),
                            Arg::I(q2.k as i32),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.lm_head_nvfp4_rescore_top128,
                        (lm_m as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(nv.w_u8.ptr),
                            Arg::P(nv.w_sf_tm.ptr),
                            Arg::P(nv.tile_gscale.ptr),
                            Arg::P(rs.s.x_u8.ptr),
                            Arg::P(rs.s.x_sf.ptr),
                            Arg::P(rs.s.q2_cand_val.ptr),
                            Arg::P(rs.s.q2_cand_id.ptr),
                            Arg::P(out_val_ptr),
                            Arg::P(out_id_ptr),
                            Arg::I((Q2_SCREEN_CTAS * 2) as i32),
                            Arg::I(nv.n as i32),
                            Arg::I(nv.k as i32),
                            Arg::I(rs.w.vocab_offset as i32),
                            Arg::I(TOPK_EXCHANGE as i32),
                            Arg::F(cfg.output_multiplier),
                            Arg::F(cfg.final_logit_softcapping),
                        ],
                    )?;
                } else {
                    let lm_ctas = rs.gpu.lm_head_ctas();
                    let kern = if lm_m > 32 {
                        rs.k.lm_head_nvfp4_mma_bm64_bn64_topk
                    } else if lm_m > 16 {
                        rs.k.lm_head_nvfp4_mma_bm32_bn64_topk
                    } else {
                        rs.k.lm_head_nvfp4_mma_bn64_topk
                    };
                    rs.gpu.launch(
                        kern,
                        (lm_ctas as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(nv.w_u8.ptr),
                            Arg::P(nv.w_sf_tm.ptr),
                            Arg::P(nv.tile_gscale.ptr),
                            Arg::P(rs.s.x_u8.ptr),
                            Arg::P(rs.s.x_sf.ptr),
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::I(lm_m as i32),
                            Arg::I(nv.n as i32),
                            Arg::I(nv.k as i32),
                            Arg::I(rs.w.vocab_offset as i32),
                            Arg::F(cfg.output_multiplier),
                            Arg::F(cfg.final_logit_softcapping),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.topk64_stage2,
                        (lm_m as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::P(out_val_ptr),
                            Arg::P(out_id_ptr),
                            Arg::I((lm_ctas * 4) as i32),
                            Arg::I(TOPK_EXCHANGE as i32),
                        ],
                    )?;
                }
            } else if let Some(q2) = &rs.w.q2_head {
                let lm_fq = rs.w.lm_head.as_fq4();
                // Basalt 2-Bit Q2 Proxy Screen (m16n8k32.u8.s8) + 100% Exact FRAC_Q4_G256 Top-128 Rescore!
                rs.gpu.launch(
                    rs.k.q2_prep_x_gsum32,
                    (lm_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.q2_gsum32.ptr),
                        Arg::I(q2.k as i32),
                    ],
                )?;
                for chunk_off in (0..lm_m).step_by(16) {
                    let cm = (lm_m - chunk_off).min(16);
                    rs.gpu.launch(
                        rs.k.lm_head_q2_screen_i8_mma,
                        (Q2_SCREEN_CTAS as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(q2.data.ptr),
                            Arg::P(q2.scale.ptr),
                            Arg::P(rs.s.xq.ptr + (chunk_off * q2.k) as u64),
                            Arg::P(rs.s.q2_gsum32.ptr + (chunk_off * (q2.k / 32) * 4) as u64),
                            Arg::P(rs.s.q2_cand_val.ptr + (chunk_off * Q2_SCREEN_CTAS * 2 * 4) as u64),
                            Arg::P(rs.s.q2_cand_id.ptr + (chunk_off * Q2_SCREEN_CTAS * 2 * 4) as u64),
                            Arg::I(cm as i32),
                            Arg::I(q2.n as i32),
                            Arg::I(q2.k as i32),
                        ],
                    )?;
                }
                rs.gpu.launch(
                    rs.k.lm_head_fq4_rescore_top128,
                    (lm_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(lm_fq.qw.ptr),
                        Arg::P(lm_fq.sc_off.ptr),
                        Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.x_scale.ptr),
                        Arg::P(rs.s.x_gsum.ptr),
                        Arg::P(rs.s.q2_cand_val.ptr),
                        Arg::P(rs.s.q2_cand_id.ptr),
                        Arg::P(out_val_ptr),
                        Arg::P(out_id_ptr),
                        Arg::I((Q2_SCREEN_CTAS * 2) as i32),
                        Arg::I(lm_fq.k as i32),
                        Arg::I(rs.w.vocab_offset as i32),
                        Arg::I(TOPK_EXCHANGE as i32),
                        Arg::F(cfg.output_multiplier),
                        Arg::F(cfg.final_logit_softcapping),
                    ],
                )?;
            } else if lm_m <= 4 {
                let lm_fq = rs.w.lm_head.as_fq4();
                rs.gpu.launch(
                    rs.k.lm_head_fq4_i8_f32,
                    ((lm_fq.n as u32).div_ceil(8), lm_m as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(lm_fq.qw.ptr),
                        Arg::P(lm_fq.sc_off.ptr),
                        Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.x_scale.ptr),
                        Arg::P(rs.s.x_gsum.ptr),
                        Arg::P(rs.s.logits.ptr),
                        Arg::I(lm_fq.n as i32),
                        Arg::I(lm_fq.k as i32),
                        Arg::F(cfg.output_multiplier),
                        Arg::F(cfg.final_logit_softcapping),
                    ],
                )?;
                rs.gpu.launch(
                    rs.k.topk64_stage1,
                    (64, lm_m as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.logits.ptr),
                        Arg::P(rs.s.tk_part_val.ptr),
                        Arg::P(rs.s.tk_part_id.ptr),
                        Arg::I(lm_fq.n as i32),
                        Arg::I(rs.w.vocab_offset as i32),
                    ],
                )?;
                rs.gpu.launch(
                    rs.k.topk64_stage2,
                    (lm_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.tk_part_val.ptr),
                        Arg::P(rs.s.tk_part_id.ptr),
                        Arg::P(out_val_ptr),
                        Arg::P(out_id_ptr),
                        Arg::I(64 * 16),
                        Arg::I(TOPK_EXCHANGE as i32),
                    ],
                )?;
            } else {
                let lm_fq = rs.w.lm_head.as_fq4();
                // Exact FRAC_Q4_G256 2-stage cp.async BN=64 fused Top-4/CTA (ZERO 6.5MB logit HBM write!)
                // Single weight pass for BOTH M<=16 (BM=16) AND M=17..32 (BM=32)!
                let lm_ctas = rs.gpu.lm_head_ctas();
                let kern = if lm_m > 16 {
                    rs.k.lm_head_fq4_i8_mma_bm32_bn64_topk
                } else {
                    rs.k.lm_head_fq4_i8_mma_bn64_topk
                };
                rs.gpu.launch(
                    kern,
                    (lm_ctas as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(lm_fq.qw.ptr),
                        Arg::P(lm_fq.sc_off_gm.ptr),
                        Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.x_scale.ptr),
                        Arg::P(rs.s.x_gsum.ptr),
                        Arg::P(rs.s.tk_part_val.ptr),
                        Arg::P(rs.s.tk_part_id.ptr),
                        Arg::I(lm_m as i32),
                        Arg::I(lm_fq.n as i32),
                        Arg::I(lm_fq.k as i32),
                        Arg::I(rs.w.vocab_offset as i32),
                        Arg::F(cfg.output_multiplier),
                        Arg::F(cfg.final_logit_softcapping),
                    ],
                )?;
                rs.gpu.launch(
                    rs.k.topk64_stage2,
                    (lm_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.tk_part_val.ptr),
                        Arg::P(rs.s.tk_part_id.ptr),
                        Arg::P(out_val_ptr),
                        Arg::P(out_id_ptr),
                        Arg::I((lm_ctas * 4) as i32),
                        Arg::I(TOPK_EXCHANGE as i32),
                    ],
                )?;
            }
            // In-graph async D2H of rank-0 top-64 logits overlaps with waiting on GPU1's lm_head!
            if rs.w.rank == 0 {
                let n_out = lm_m * TOPK_EXCHANGE;
                let v_slice = unsafe {
                    std::slice::from_raw_parts_mut(rs.s.host_tk_val.host_ptr() as *mut f32, n_out)
                };
                let i_slice = unsafe {
                    std::slice::from_raw_parts_mut(rs.s.host_tk_id.host_ptr() as *mut i32, n_out)
                };
                rs.gpu.dtoh_async(v_slice, rs.s.tk_val.ptr)?;
                rs.gpu.dtoh_async(i_slice, rs.s.tk_id.ptr)?;
            }
            if let Some(ex) = ex {
                if rs.w.rank == 1 {
                    rs.gpu.write_value(ex.flag_g1_to_g0(SYNC_SLOT_LM_HEAD), flag_val)?;
                } else {
                    rs.gpu.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_LM_HEAD), flag_val)?;
                }
            }
        }
        if spec_commit {
            rs.gpu.wait_event(dflash.unwrap().ev_ctx_done, false)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn tp2_allreduce_postnorm_fused(
        rs: &RankState,
        ex: Option<&Tp2Exchange>,
        post_norm_ptr: u64,
        next_pre_norm_ptr: u64,
        m: usize,
        h: usize,
        post_eps: f32,
        next_eps: f32,
        sync_slot: usize,
        flag_val: u32,
        wc_mode: u8, // 1 = BF16 WC, 2 = Q8_0 WC, 4 = Q4_0 WC
        output: Projection,
        quant_last_only: bool,
    ) -> Result<()> {
        Self::tp2_allreduce_postnorm_fused_at(
            rs,
            ex,
            rs.s.h.ptr,
            post_norm_ptr,
            next_pre_norm_ptr,
            m,
            h,
            post_eps,
            next_eps,
            sync_slot,
            flag_val,
            wc_mode,
            output,
            quant_last_only,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn tp2_allreduce_postnorm_fused_at(
        rs: &RankState,
        ex: Option<&Tp2Exchange>,
        h_ptr: u64,
        post_norm_ptr: u64,
        next_pre_norm_ptr: u64,
        m: usize,
        h: usize,
        post_eps: f32,
        next_eps: f32,
        sync_slot: usize,
        flag_val: u32,
        wc_mode: u8, // 1 = BF16 WC, 2 = Q8_0 WC, 4 = Q4_0 WC, 6 = Q6_0 WC
        output: Projection,
        quant_last_only: bool,
    ) -> Result<()> {
        let (peer_bf16, peer_qs, peer_sc, peer_mode) = if let Some(ex) = ex {
            let ping = sync_slot & 1;
            let slot_0 = sync_slot * 4;
            let (my_buf, peer_buf, my_flag, peer_flag) = if rs.w.rank == 0 {
                (
                    ex.buf_g0_to_g1(ping),
                    ex.buf_g1_to_g0(ping),
                    ex.flag_g0_to_g1(slot_0),
                    ex.flag_g1_to_g0(slot_0),
                )
            } else {
                (
                    ex.buf_g1_to_g0(ping),
                    ex.buf_g0_to_g1(ping),
                    ex.flag_g1_to_g0(slot_0),
                    ex.flag_g0_to_g1(slot_0),
                )
            };

            if wc_mode == 6 && matches!(output, Projection::Local | Projection::Receiving(_)) {
                let lo_bytes = (m * h) / 2;
                let hi_bytes = (m * h) / 4;
                rs.gpu.launch(
                    rs.k.tp2_publish_q6_wc,
                    ((h as u32).div_ceil(256), m as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.partial_h.ptr),
                        Arg::P(my_buf),
                        Arg::P(my_buf + lo_bytes as u64),
                        Arg::P(my_buf + (lo_bytes + hi_bytes) as u64),
                        Arg::I(h as i32),
                    ],
                )?;
            } else if wc_mode == 4 {
                rs.gpu.launch(
                    rs.k.tp2_publish_q4_wc,
                    ((h as u32).div_ceil(256), m as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.partial_h.ptr),
                        Arg::P(my_buf),
                        Arg::P(my_buf + SLOT_SC_OFFSET as u64),
                        Arg::I(h as i32),
                    ],
                )?;
            } else if wc_mode == 2 && matches!(output, Projection::Local | Projection::Receiving(_)) {
                let my_sc_off = if (m == 16 || m == 32) && h % 64 == 0 { m * h } else { SLOT_SC_OFFSET };
                rs.gpu.launch(
                    rs.k.tp2_publish_q8_wc,
                    (((h * m) as u32).div_ceil(1024), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.partial_h.ptr),
                        Arg::P(my_buf),
                        Arg::P(my_buf + my_sc_off as u64),
                        Arg::I((h * m) as i32),
                    ],
                )?;
            } else if wc_mode == 1 {
                let total = m * h;
                let n_vec = (total / 8) as u32;
                rs.gpu.launch(
                    rs.k.tp2_publish_bf16_wc,
                    (n_vec.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(rs.s.partial_h.ptr), Arg::P(my_buf), Arg::I(total as i32)],
                )?;
            }
            rs.gpu.write_value(my_flag, flag_val)?;
            match output {
                Projection::Receiving(done) | Projection::PublishedAndReceiving(done) => {
                    rs.gpu.wait_event(done, false)?;
                    if wc_mode == 6 {
                        let lo_bytes = (m * h) / 2;
                        let hi_bytes = (m * h) / 4;
                        (
                            rs.s.part_o.ptr + lo_bytes as u64,
                            rs.s.part_o.ptr,
                            rs.s.part_o.ptr + (lo_bytes + hi_bytes) as u64,
                            6i32,
                        )
                    } else {
                        (0u64, rs.s.part_o.ptr, rs.s.part_o.ptr + (m * h) as u64, 2i32)
                    }
                }
                Projection::Published(sc_off) => {
                    rs.gpu.wait_value(peer_flag, flag_val)?;
                    if wc_mode == 6 {
                        let lo_bytes = (m * h) / 2;
                        let hi_bytes = (m * h) / 4;
                        (
                            peer_buf + lo_bytes as u64,
                            peer_buf,
                            peer_buf + (lo_bytes + hi_bytes) as u64,
                            6i32,
                        )
                    } else {
                        (0u64, peer_buf, peer_buf + sc_off as u64, 2i32)
                    }
                }
                Projection::Local => {
                    rs.gpu.wait_value(peer_flag, flag_val)?;
                    if wc_mode == 6 {
                        let lo_bytes = (m * h) / 2;
                        let hi_bytes = (m * h) / 4;
                        (
                            peer_buf + lo_bytes as u64,
                            peer_buf,
                            peer_buf + (lo_bytes + hi_bytes) as u64,
                            6i32,
                        )
                    } else if wc_mode == 4 {
                        (0u64, peer_buf, peer_buf + SLOT_SC_OFFSET as u64, 4i32)
                    } else if wc_mode == 2 {
                        let sc_off = if (m == 16 || m == 32) && h % 64 == 0 { m * h } else { SLOT_SC_OFFSET };
                        (0u64, peer_buf, peer_buf + sc_off as u64, 2i32)
                    } else {
                        (peer_buf, 0u64, 0u64, 1i32)
                    }
                }
            }
        } else {
            (0u64, 0u64, 0u64, 0i32)
        };

        match rs.w.kind {
            WeightKind::Nvfp4 => {
                let bf16_ptr = if m <= 4 || quant_last_only { rs.s.x_bf16.ptr } else { 0u64 };
                rs.gpu.launch(
                    rs.k.tp2_reduce_postnorm_res_fused_nvfp4,
                    (m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(h_ptr),
                        Arg::P(rs.s.partial_h.ptr),
                        Arg::P(peer_bf16),
                        Arg::P(peer_qs),
                        Arg::P(peer_sc),
                        Arg::P(post_norm_ptr),
                        Arg::P(next_pre_norm_ptr),
                        Arg::P(rs.s.x_u8.ptr),
                        Arg::P(rs.s.x_sf.ptr),
                        Arg::P(bf16_ptr),
                        Arg::I(h as i32),
                        Arg::F(post_eps),
                        Arg::F(next_eps),
                        Arg::I(peer_mode),
                        Arg::I(quant_last_only as i32),
                    ],
                )
            }
            WeightKind::Gguf => rs.gpu.launch(
                rs.k.tp2_reduce_postnorm_res_fused_bf16,
                (m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(h_ptr),
                    Arg::P(rs.s.partial_h.ptr),
                    Arg::P(peer_bf16),
                    Arg::P(peer_qs),
                    Arg::P(peer_sc),
                    Arg::P(post_norm_ptr),
                    Arg::P(next_pre_norm_ptr),
                    Arg::P(rs.s.x_bf16.ptr),
                    Arg::I(h as i32),
                    Arg::F(post_eps),
                    Arg::F(next_eps),
                    Arg::I(peer_mode),
                    Arg::I(quant_last_only as i32),
                ],
            ),
            WeightKind::Fq4 => rs.gpu.launch(
                rs.k.tp2_reduce_postnorm_res_fused,
                (m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(h_ptr),
                    Arg::P(rs.s.partial_h.ptr),
                    Arg::P(peer_bf16),
                    Arg::P(peer_qs),
                    Arg::P(peer_sc),
                    Arg::P(post_norm_ptr),
                    Arg::P(next_pre_norm_ptr),
                    Arg::P(rs.s.xq.ptr),
                    Arg::P(rs.s.x_scale.ptr),
                    Arg::P(rs.s.x_gsum.ptr),
                    Arg::I(h as i32),
                    Arg::F(post_eps),
                    Arg::F(next_eps),
                    Arg::I(peer_mode),
                    Arg::I(quant_last_only as i32),
                ],
            ),
        }
    }

    fn choose_splits(seq_len: usize, m: usize) -> usize {
        if m > 64 {
            return 1;
        }
        if m > 32 {
            return if seq_len < 1024 { 1 } else { 2 };
        }
        if m == 32 {
            return if seq_len < 1024 { 1 } else { 4 };
        }
        if m == 16 {
            return if seq_len < 512 { 1 } else { 8 };
        }
        if seq_len < 128 {
            1
        } else if seq_len < 512 {
            4
        } else if seq_len < 2048 {
            8
        } else {
            MAX_ATTN_SPLITS
        }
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

    /// Snapshot contiguous `[0..keys.len())` KV cache (Target both GPUs + DFlash-2) to Host RAM!
    /// Zero extra GPU VRAM; enables ~5-10 ms prefix restore across alternating prompts/schemas!
    pub fn capture_prefix_snapshot_slot(&self, slot: usize, keys: Vec<u32>) -> Result<KvPrefixSnapshot> {
        let len = keys.len();
        anyhow::ensure!(len > 0 && len <= 2048, "snapshot len {len} must be in 1..=2048");
        anyhow::ensure!(slot < self.batch_slots(), "invalid batch slot {slot}");
        let hd = self.cfg.head_dim;
        let mut rank_snaps = Vec::with_capacity(self.ranks.len());
        let mut total_bytes = keys.len() * 4;

        for rs in &self.ranks {
            let n_kv = self.cfg.num_key_value_heads / rs.w.tp_size;
            let swa_bytes = len * n_kv * hd * 2;
            let glob_bytes = len * n_kv * hd;
            let sc_bytes = len * n_kv * 2;
            let mut swa_k = Vec::with_capacity(rs.kv.swa_k.len());
            let mut swa_v = Vec::with_capacity(rs.kv.swa_v.len());
            for i in 0..rs.kv.swa_k.len() {
                let (kc, vc, _, _) = rs.kv.layer_ptrs(slot, true, i);
                swa_k.push(rs.gpu.download::<u8>(kc, swa_bytes)?);
                swa_v.push(rs.gpu.download::<u8>(vc, swa_bytes)?);
                total_bytes += swa_bytes * 2;
            }
            let mut glob_k = Vec::with_capacity(rs.kv.glob_k.len());
            let mut glob_v = Vec::with_capacity(rs.kv.glob_v.len());
            let mut glob_ks = Vec::with_capacity(rs.kv.glob_ks.len());
            let mut glob_vs = Vec::with_capacity(rs.kv.glob_vs.len());
            for i in 0..rs.kv.glob_k.len() {
                let (kc, vc, ks, vs) = rs.kv.layer_ptrs(slot, false, i);
                glob_k.push(rs.gpu.download::<u8>(kc, glob_bytes)?);
                glob_v.push(rs.gpu.download::<u8>(vc, glob_bytes)?);
                glob_ks.push(rs.gpu.download::<u8>(ks, sc_bytes)?);
                glob_vs.push(rs.gpu.download::<u8>(vs, sc_bytes)?);
                total_bytes += (glob_bytes + sc_bytes) * 2;
            }
            rank_snaps.push(RankKvSnap { swa_k, swa_v, glob_k, glob_v, glob_ks, glob_vs });
        }

        let (df_k, df_v) = if let Some(df) = &self.dflash {
            let (ks, vs) = df.snapshot_kv(&self.ranks[0].gpu, len, slot)?;
            for b in ks.iter().chain(vs.iter()) {
                total_bytes += b.len();
            }
            (ks, vs)
        } else {
            (Vec::new(), Vec::new())
        };

        Ok(KvPrefixSnapshot {
            keys,
            len,
            ranks: rank_snaps,
            df_k,
            df_v,
            total_bytes,
        })
    }

    /// Restore contiguous `[0..prefix_len)` KV cache from Host RAM snapshot into batch slot `slot`!
    pub fn restore_prefix_snapshot_slot(
        &mut self,
        slot: usize,
        snap: &KvPrefixSnapshot,
        prefix_len: usize,
    ) -> Result<()> {
        anyhow::ensure!(prefix_len > 0 && prefix_len <= snap.len);
        anyhow::ensure!(slot < self.batch_slots());
        let hd = self.cfg.head_dim;
        for (ri, rs) in self.ranks.iter().enumerate() {
            let rsnap = &snap.ranks[ri];
            let n_kv = self.cfg.num_key_value_heads / rs.w.tp_size;
            let swa_bytes = prefix_len * n_kv * hd * 2;
            let glob_bytes = prefix_len * n_kv * hd;
            let sc_bytes = prefix_len * n_kv * 2;
            for i in 0..rs.kv.swa_k.len() {
                let (kc, vc, _, _) = rs.kv.layer_ptrs(slot, true, i);
                rs.gpu.htod_async(kc, &rsnap.swa_k[i][..swa_bytes])?;
                rs.gpu.htod_async(vc, &rsnap.swa_v[i][..swa_bytes])?;
            }
            for i in 0..rs.kv.glob_k.len() {
                let (kc, vc, ks, vs) = rs.kv.layer_ptrs(slot, false, i);
                rs.gpu.htod_async(kc, &rsnap.glob_k[i][..glob_bytes])?;
                rs.gpu.htod_async(vc, &rsnap.glob_v[i][..glob_bytes])?;
                rs.gpu.htod_async(ks, &rsnap.glob_ks[i][..sc_bytes])?;
                rs.gpu.htod_async(vs, &rsnap.glob_vs[i][..sc_bytes])?;
            }
        }
        if let Some(df) = &mut self.dflash {
            if !snap.df_k.is_empty() {
                df.restore_kv(&self.ranks[0].gpu, &snap.df_k, &snap.df_v, prefix_len, slot)?;
            }
        }
        for rs in &self.ranks {
            rs.gpu.sync()?;
        }
        if slot == 0 {
            self.pos = prefix_len;
            self.pp_synced = 0;
            self.spec_committed_block_start = None;
        }
        Ok(())
    }

    /// Prefill tokens into batch slot `slot` starting at `start_pos` (leaving other slot's KV untouched!).
    pub fn prefill_slot_with_dflash(
        &mut self,
        slot: usize,
        start_pos: usize,
        tokens: &[u32],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        if slot == 0 {
            self.pos = start_pos;
            return self.prefill_with_dflash(tokens);
        }
        anyhow::ensure!(slot < self.batch_slots());
        let end = start_pos + tokens.len();
        anyhow::ensure!(end <= self.slot_max_ctx(), "slot {slot} context overflow");
        let keep_from = end.saturating_sub(SWA_RING_CAP);
        let mut cur_pos = start_pos;
        let mut out = Vec::new();
        let mut remaining = tokens;
        while !remaining.is_empty() {
            let len = remaining.len().min(MAX_CHUNK_M);
            let (chunk, rest) = remaining.split_at(len);
            remaining = rest;
            let last = cur_pos + chunk.len() == end;
            let taps = self.dflash.is_some() && cur_pos + chunk.len() > keep_from;
            out = self.forward_chunk_impl_at(chunk, cur_pos, last, false, slot, false, None)?;
            if taps {
                self.commit_dflash_context_slot(chunk.len(), cur_pos, slot)?;
            }
            cur_pos += chunk.len();
        }
        Ok(out)
    }

    /// Commit captured taps into batch slot `slot`'s DFlash-2 ring starting at `start_pos`.
    pub fn commit_dflash_context_slot(&mut self, n_tokens: usize, start_pos: usize, slot: usize) -> Result<()> {
        if let Some(df) = &mut self.dflash {
            let rs = &self.ranks[0];
            let stride = DFLASH_TAPS.len() * self.cfg.hidden_size * 2;
            for off in (0..n_tokens).step_by(MAX_CHUNK_M) {
                let ptr = rs.s.tap_buf.ptr + (off * stride) as u64;
                df.commit_context_slot(&rs.gpu, ptr, (n_tokens - off).min(MAX_CHUNK_M), start_pos + off, slot)?;
            }
            self.ranks[0].gpu.sync()?;
        }
        Ok(())
    }

    /// Draft 15 speculative tokens for batch slot `slot` (`0` or `1`) at `block_pos`.
    pub fn draft_block_slot(
        &mut self,
        slot: usize,
        anchor_id: u32,
        block_pos: usize,
        temperature: f32,
        uniforms: &[f32; DFLASH_NUM_SLOTS],
    ) -> Result<DraftBlockResult> {
        let df = self
            .dflash
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 drafter not attached"))?;
        let gpu0 = &self.ranks[0].gpu;
        let gpu1 = self.ranks.get(1).map(|r| &r.gpu);
        let lm_lo = &self.ranks[0].w.lm_head;
        let q2_lo = self.ranks[0].w.q2_head.as_ref();
        let (lm_hi, q2_hi, voff_hi) = if let Some(r1) = self.ranks.get(1) {
            (Some(&r1.w.lm_head), r1.w.q2_head.as_ref(), r1.w.vocab_offset)
        } else {
            (None, None, 0)
        };
        df.draft_block_slot(
            gpu0,
            gpu1,
            &self.embed,
            lm_lo,
            q2_lo,
            lm_hi,
            q2_hi,
            voff_hi,
            self.exchange.as_mut(),
            anchor_id,
            block_pos,
            temperature,
            uniforms,
            self.use_graphs,
            slot,
        )
    }

    /// Batched DFlash-2 drafting for `B in 2..=4` active slots in ONE single weight pass!
    #[allow(clippy::type_complexity)]
    pub fn draft_block_batch(
        &mut self,
        items: &[(usize, u32, usize, f32, [f32; DFLASH_NUM_SLOTS])],
    ) -> Result<Vec<DraftBlockResult>> {
        let df = self
            .dflash
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 drafter not attached"))?;
        let gpu0 = &self.ranks[0].gpu;
        let gpu1 = self.ranks.get(1).map(|r| &r.gpu);
        let lm_lo = &self.ranks[0].w.lm_head;
        let (lm_hi, voff_hi) = if let Some(r1) = self.ranks.get(1) {
            (Some(&r1.w.lm_head), r1.w.vocab_offset)
        } else {
            (None, 0)
        };
        df.draft_block_batch(
            gpu0,
            gpu1,
            &self.embed,
            lm_lo,
            lm_hi,
            voff_hi,
            self.exchange.as_mut(),
            items,
            self.use_graphs,
        )
    }

    /// Verify a 16-node draft tree for batch slot `slot` (`0..batch_slots`) at `start_pos` (`M=16` CUDA Graph).
    pub fn forward_tree16_slot(
        &mut self,
        slot: usize,
        start_pos: usize,
        tokens: &[u32; 16],
        depths: &[i32; 16],
        masks: &[u16; 16],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        if slot == 0 {
            self.pos = start_pos;
            return self.forward_tree16(tokens, depths, masks);
        }
        let masks64: [u64; 16] = masks.map(|m| m as u64);
        for rs in &self.ranks {
            rs.gpu.htod_async(rs.s.tree_pos_off.ptr, depths)?;
            rs.gpu.htod_async(rs.s.tree_mask.ptr, &masks64)?;
        }
        self.forward_chunk_impl_at(tokens, start_pos, true, true, slot, false, None)
    }

    /// True `B in {2, 3, 4}` Continuous Batching: pack `B` independent 16-node speculative trees
    /// (for ANY arbitrary subset of active slots!) into ONE single `M=32/48/64` Dual-GPU CUDA Graph!
    #[allow(clippy::type_complexity)]
    pub fn forward_batch_tree16(
        &mut self,
        items: &[(usize, usize, &[u32; 16], &[i32; 16], &[u16; 16])],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let b = items.len();
        anyhow::ensure!((2..=4).contains(&b) && b <= self.batch_slots(), "invalid batch size {b}");
        let m = b * 16;
        let mut toks = [0u32; 64];
        let mut depths = [0i32; 64];
        let mut masks = [0u64; 64];
        let mut pos_slot = [0i32; 8];
        let mut max_pos = 0usize;
        for (bi, &(slot, pos, t_toks, t_depths, t_masks)) in items.iter().enumerate() {
            anyhow::ensure!(slot < self.batch_slots(), "invalid slot {slot}");
            let base = bi * 16;
            toks[base..base + 16].copy_from_slice(t_toks);
            depths[base..base + 16].copy_from_slice(t_depths);
            for i in 0..16 {
                masks[base + i] = t_masks[i] as u64;
            }
            pos_slot[bi] = pos as i32;
            pos_slot[4 + bi] = slot as i32;
            max_pos = max_pos.max(pos);
            if slot == 0 {
                self.pp_synced = self.pp_synced.min(pos);
            }
        }
        for rs in &self.ranks {
            rs.gpu.htod_async(rs.s.tree_pos_off.ptr, &depths[..m])?;
            rs.gpu.htod_async(rs.s.tree_mask.ptr, &masks[..m])?;
        }
        self.spec_committed_block_start = None;
        self.forward_chunk_impl_at(
            &toks[..m],
            max_pos,
            true,
            true,
            0,
            true,
            Some(pos_slot),
        )
    }

    #[allow(clippy::type_complexity)]
    pub fn forward_batch2_tree16(
        &mut self,
        pos0: usize,
        t0: (&[u32; 16], &[i32; 16], &[u16; 16]),
        pos1: usize,
        t1: (&[u32; 16], &[i32; 16], &[u16; 16]),
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_batch_tree16(&[(0, pos0, t0.0, t0.1, t0.2), (1, pos1, t1.0, t1.1, t1.2)])
    }

    /// Compact accepted tree path KV + DFlash-2 context for batch slot `slot` (`0` or `1`)!
    pub fn commit_verified_tree_dflash_slot(
        &mut self,
        slot: usize,
        block_start: usize,
        tap_row_offset: usize,
        accepted_path: &[usize],
        was_spec: bool,
    ) -> Result<()> {
        let path_len = accepted_path.len();
        assert!(path_len >= 1 && path_len <= 64 && accepted_path[0] == 0);
        let contiguous = accepted_path.iter().enumerate().all(|(i, &node)| node == i);
        if slot == 0 {
            self.pos = block_start + path_len;
            self.spec_committed_block_start = None;
        }
        let h = self.cfg.hidden_size;
        let tap_base_ptr = self.ranks[0].s.tap_buf.ptr + (tap_row_offset * DFLASH_TAPS.len() * h * 2) as u64;
        if contiguous {
            if !was_spec {
                if let Some(df) = &mut self.dflash {
                    df.commit_context_slot(&self.ranks[0].gpu, tap_base_ptr, path_len, block_start, slot)?;
                    self.ranks[0].gpu.sync()?;
                }
            }
            return Ok(());
        }
        let mut path_i32 = [0i32; 64];
        for (i, &node) in accepted_path.iter().enumerate() {
            path_i32[i] = node as i32;
        }
        let n_layers = self.cfg.num_hidden_layers;
        for rs in &self.ranks {
            let n_kv = self.cfg.num_key_value_heads / rs.w.tp_size;
            rs.gpu.htod_async(rs.s.tree_path.ptr, &path_i32[..path_len])?;
            let mut swa_idx = 0usize;
            let mut glob_idx = 0usize;
            for l in 0..n_layers {
                let is_sliding = self.cfg.is_sliding(l);
                let (kc, vc, ks, vs) = if is_sliding {
                    let i = swa_idx;
                    swa_idx += 1;
                    rs.kv.layer_ptrs(slot, true, i)
                } else {
                    let i = glob_idx;
                    glob_idx += 1;
                    rs.kv.layer_ptrs(slot, false, i)
                };
                rs.gpu.launch(
                    rs.k.compact_tree_kv,
                    (n_kv as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(kc),
                        Arg::P(vc),
                        Arg::P(ks),
                        Arg::P(vs),
                        Arg::P(rs.s.tree_path.ptr),
                        Arg::I(block_start as i32),
                        Arg::I(path_len as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(is_sliding as i32),
                    ],
                )?;
            }
        }
        if let Some(df) = &mut self.dflash {
            let rs0 = &self.ranks[0];
            rs0.gpu.launch(
                rs0.k.compact_tree_taps,
                ((((5 * h) / 8) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(tap_base_ptr),
                    Arg::P(rs0.s.tree_path.ptr),
                    Arg::I(h as i32),
                    Arg::I(path_len as i32),
                ],
            )?;
            df.commit_context_slot(&rs0.gpu, tap_base_ptr, path_len, block_start, slot)?;
        }
        for rs in &self.ranks {
            rs.gpu.sync()?;
        }
        Ok(())
    }

    /// Forward a slice of tokens starting at `self.pos`, advancing `self.pos += tokens.len()`.
    /// Returns top-64 `(token_id, logit)` pairs for the last token (or all tokens if `tokens.len() <= 32`).
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_tokens(tokens, false)
    }

    /// Commit the sliding window of prompt taps to DFlash-2 before generation.
    pub fn prefill_with_dflash(&mut self, tokens: &[u32]) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_tokens(tokens, true)
    }

    fn forward_tokens(&mut self, tokens: &[u32], prefill: bool) -> Result<Vec<Vec<(u32, f32)>>> {
        assert!(!tokens.is_empty());
        let end = self.pos + tokens.len();
        if end > self.max_ctx {
            bail!("context overflow: {} + {} > {}", self.pos, tokens.len(), self.max_ctx);
        }
        let pp = self.ranks.len() == 2 && !self.ranks[0].w.pp_peer.is_empty();
        let pp_mb = if pp && tokens.len() >= 128 {
            std::env::var("MGX_PP2_MB")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&v| v == 64 || v == 128 || v == 256)
                .unwrap_or(128)
        } else {
            0
        };
        let limit = if pp { MAX_EXCHANGE_TOKENS } else { MAX_CHUNK_M };
        let keep_from = if prefill { end.saturating_sub(2048) } else { self.pos };
        let mut out = Vec::new();
        let mut remaining = tokens;
        while !remaining.is_empty() {
            let start = self.pos;
            // Before the DFlash window both exchange slots can form one pipeline
            // of up to 32 micro-batches. Keep tap-producing chunks within one slot.
            let wide = pp_mb * 32 >= 2 * limit && start + 2 * limit <= keep_from;
            let len = if wide { 2 * limit } else { remaining.len().min(limit) };
            let (chunk, rest) = remaining.split_at(len);
            remaining = rest;
            let last = start + chunk.len() == end;
            let taps = self.dflash.is_some() && start + chunk.len() > keep_from;
            out = if pp && chunk.len() >= 128 && (start == 0 || chunk.len() >= 256) {
                self.forward_pp2_prefill(chunk, pp_mb, last, taps)?
            } else {
                self.forward_chunk_impl(chunk, last, false)?
            };
            if taps && (prefill || !last) {
                self.commit_dflash_context(chunk.len(), start)?;
            }
        }
        Ok(out)
    }

    /// Commit the first `n_tokens` captured taps from the most recent chunk
    /// into GPU0 DFlash-2's SWA-2048 KV cache starting at `start_pos`.
    pub fn commit_dflash_context(&mut self, n_tokens: usize, start_pos: usize) -> Result<()> {
        if let Some(df) = &mut self.dflash {
            // PP transfers up to 2048 rows. Reuse the smaller drafter scratch in order.
            let rs = &self.ranks[0];
            let stride = DFLASH_TAPS.len() * self.cfg.hidden_size * 2;
            for off in (0..n_tokens).step_by(MAX_CHUNK_M) {
                let ptr = rs.s.tap_buf.ptr + (off * stride) as u64;
                df.commit_context(&rs.gpu, ptr, (n_tokens - off).min(MAX_CHUNK_M), start_pos + off)?;
            }
            self.ranks[0].gpu.sync()?;
        }
        Ok(())
    }

    /// Roll back target `self.pos` after speculative verify and commit only the `n_commit` accepted tokens to DFlash-2.
    /// When `forward_chunk_impl(m=16)` already ran speculative overlapped `commit_context` on GPU0 `side` stream
    /// inside the M=16 verify CUDA Graph, this does ZERO GPU work!
    pub fn commit_verified_dflash(&mut self, block_start: usize, n_commit: usize) -> Result<()> {
        self.pos = block_start + n_commit;
        if self.spec_committed_block_start == Some(block_start) {
            self.spec_committed_block_start = None;
            return Ok(());
        }
        self.spec_committed_block_start = None;
        self.commit_dflash_context(n_commit, block_start)
    }

    /// Draft 15 speculative tokens + full 15x16x16 lattice starting after `anchor_id` at current `self.pos`.
    pub fn draft_block(
        &mut self,
        anchor_id: u32,
        temperature: f32,
        uniforms: &[f32; DFLASH_NUM_SLOTS],
    ) -> Result<DraftBlockResult> {
        let df = self
            .dflash
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 drafter not attached"))?;
        let gpu0 = &self.ranks[0].gpu;
        let gpu1 = self.ranks.get(1).map(|r| &r.gpu);
        let lm_lo = &self.ranks[0].w.lm_head;
        let q2_lo = self.ranks[0].w.q2_head.as_ref();
        let (lm_hi, q2_hi, voff_hi) = if let Some(r1) = self.ranks.get(1) {
            (Some(&r1.w.lm_head), r1.w.q2_head.as_ref(), r1.w.vocab_offset)
        } else {
            (None, None, 0)
        };
        df.draft_block(
            gpu0,
            gpu1,
            &self.embed,
            lm_lo,
            q2_lo,
            lm_hi,
            q2_hi,
            voff_hi,
            self.exchange.as_mut(),
            anchor_id,
            self.pos,
            temperature,
            uniforms,
            self.use_graphs,
        )
    }

    /// 2-Step Confidence-Gated Chained DFlash-2: drafts Block-2 (depths 16..30) from Block-1's
    /// depth-15 leaf `anchor_2` at `block_start + 15` using Block-1's cached K/V states.
    pub fn draft_block_chained(
        &mut self,
        anchor_2: u32,
        block_start: usize,
        temperature: f32,
        uniforms: &[f32; DFLASH_NUM_SLOTS],
    ) -> Result<DraftBlockResult> {
        let df = self
            .dflash
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 drafter not attached"))?;
        let gpu0 = &self.ranks[0].gpu;
        let gpu1 = self.ranks.get(1).map(|r| &r.gpu);
        let lm_lo = &self.ranks[0].w.lm_head;
        let q2_lo = self.ranks[0].w.q2_head.as_ref();
        let (lm_hi, q2_hi, voff_hi) = if let Some(r1) = self.ranks.get(1) {
            (Some(&r1.w.lm_head), r1.w.q2_head.as_ref(), r1.w.vocab_offset)
        } else {
            (None, None, 0)
        };
        df.draft_block_chained(
            gpu0,
            gpu1,
            &self.embed,
            lm_lo,
            q2_lo,
            lm_hi,
            q2_hi,
            voff_hi,
            self.exchange.as_mut(),
            anchor_2,
            block_start,
            temperature,
            uniforms,
            self.use_graphs,
        )
    }

    /// Wave-5D: Verify a 32-token linear speculative burst (`tokens[0] = anchor`, `tokens[1..32] = 31 draft tokens`)
    /// inside a dedicated `M=32` Dual-GPU CUDA Graph using `BM=32, BN=64` single-weight-read Tensor Core GEMMs
    /// + overlapped GPU0 side-stream DFlash-2 context commit!
    pub fn forward_linear32(&mut self, tokens: &[u32; 32]) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_chunk_impl(tokens, true, false)
    }

    /// Verify a 64-token linear speculative burst (`tokens[0] = anchor`, `tokens[1..64] = 63 draft tokens`)
    /// inside a dedicated `M=64` Dual-GPU CUDA Graph!
    pub fn forward_linear64(&mut self, tokens: &[u32; 64]) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_chunk_impl(tokens, true, false)
    }

    /// Verify a 16-node speculative draft tree (`tokens[0] = anchor`, `tokens[1..16]` in topological
    /// order `parent < node`) inside the exact same `M=16` Dual-GPU CUDA Graph!
    pub fn forward_tree16(
        &mut self,
        tokens: &[u32; 16],
        depths: &[i32; 16],
        masks: &[u16; 16],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let masks64: [u64; 16] = masks.map(|m| m as u64);
        for rs in &self.ranks {
            rs.gpu.htod_async(rs.s.tree_pos_off.ptr, depths)?;
            rs.gpu.htod_async(rs.s.tree_mask.ptr, &masks64)?;
        }
        self.forward_chunk_impl(tokens, true, true)
    }

    /// Verify a 32-node speculative draft tree (`tokens[0] = anchor`, `tokens[1..32]` in topological
    /// order `parent < node`) inside a dedicated `M=32` Dual-GPU CUDA Graph with `u64` ancestor masks!
    pub fn forward_tree32(
        &mut self,
        tokens: &[u32; 32],
        depths: &[i32; 32],
        masks: &[u32; 32],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let masks64: [u64; 32] = masks.map(|m| m as u64);
        for rs in &self.ranks {
            rs.gpu.htod_async(rs.s.tree_pos_off.ptr, depths)?;
            rs.gpu.htod_async(rs.s.tree_mask.ptr, &masks64)?;
        }
        self.forward_chunk_impl(tokens, true, true)
    }

    /// Verify a 64-node speculative draft tree (`tokens[0] = anchor`, `tokens[1..64]` in topological
    /// order `parent < node`) inside a dedicated `M=64` Dual-GPU CUDA Graph with `u64` ancestor masks!
    pub fn forward_tree64(
        &mut self,
        tokens: &[u32; 64],
        depths: &[i32; 64],
        masks: &[u64; 64],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        for rs in &self.ranks {
            rs.gpu.htod_async(rs.s.tree_pos_off.ptr, depths)?;
            rs.gpu.htod_async(rs.s.tree_mask.ptr, masks)?;
        }
        self.forward_chunk_impl(tokens, true, true)
    }

    /// Compact accepted Verify-16, Verify-32, or Verify-64 Tree path KV + DFlash-2 context!
    /// When the accepted path is contiguous (`path[i] == i`, e.g. canonical trunk accepted), this does ZERO GPU work!
    pub fn commit_verified_tree_dflash(
        &mut self,
        block_start: usize,
        accepted_path: &[usize],
    ) -> Result<()> {
        let path_len = accepted_path.len();
        assert!(path_len >= 1 && path_len <= 64 && accepted_path[0] == 0);
        let contiguous = accepted_path.iter().enumerate().all(|(i, &node)| node == i);
        self.pos = block_start + path_len;
        let was_spec = self.spec_committed_block_start == Some(block_start);
        self.spec_committed_block_start = None;

        if contiguous {
            if !was_spec {
                self.commit_dflash_context(path_len, block_start)?;
            }
            return Ok(());
        }

        // Side branch accepted: compact Target KV in-place (~15 us) + compact tap_buf & commit DFlash-2!
        let mut path_i32 = [0i32; 64];
        for (i, &node) in accepted_path.iter().enumerate() {
            path_i32[i] = node as i32;
        }
        let n_layers = self.cfg.num_hidden_layers;
        let h = self.cfg.hidden_size;
        for rs in &self.ranks {
            let n_kv = self.cfg.num_key_value_heads / rs.w.tp_size;
            rs.gpu.htod_async(rs.s.tree_path.ptr, &path_i32[..path_len])?;
            let mut swa_idx = 0usize;
            let mut glob_idx = 0usize;
            for l in 0..n_layers {
                let is_sliding = self.cfg.is_sliding(l);
                let (kc, vc, ks, vs) = if is_sliding {
                    let i = swa_idx;
                    swa_idx += 1;
                    (rs.kv.swa_k[i].ptr, rs.kv.swa_v[i].ptr, 0u64, 0u64)
                } else {
                    let i = glob_idx;
                    glob_idx += 1;
                    (
                        rs.kv.glob_k[i].ptr,
                        rs.kv.glob_v[i].ptr,
                        rs.kv.glob_ks[i].ptr,
                        rs.kv.glob_vs[i].ptr,
                    )
                };
                rs.gpu.launch(
                    rs.k.compact_tree_kv,
                    (n_kv as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(kc),
                        Arg::P(vc),
                        Arg::P(ks),
                        Arg::P(vs),
                        Arg::P(rs.s.tree_path.ptr),
                        Arg::I(block_start as i32),
                        Arg::I(path_len as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(is_sliding as i32),
                    ],
                )?;
            }
        }
        if let Some(df) = &mut self.dflash {
            let rs0 = &self.ranks[0];
            rs0.gpu.launch(
                rs0.k.compact_tree_taps,
                ((((5 * h) / 8) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(rs0.s.tap_buf.ptr),
                    Arg::P(rs0.s.tree_path.ptr),
                    Arg::I(h as i32),
                    Arg::I(path_len as i32),
                ],
            )?;
            df.commit_context(&rs0.gpu, rs0.s.tap_buf.ptr, path_len, block_start)?;
        }
        for rs in &self.ranks {
            rs.gpu.sync()?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_pp_layer(
        rs: &RankState,
        cfg: &MuseGlimmerConfig,
        l: usize,
        peer_idx: usize,
        own_swa_idx: usize,
        own_glob_idx: usize,
        peer_swa_idx: usize,
        peer_glob_idx: usize,
        h_ptr: u64,
        pos_ptr: u64,
        mb_len: usize,
        next_norm_ptr: u64,
        quant_last_only: bool,
    ) -> Result<()> {
        let h = cfg.hidden_size;
        let tp = rs.w.tp_size;
        let n_q = cfg.num_attention_heads / tp;
        let n_kv = cfg.num_key_value_heads / tp;
        let i_loc = cfg.intermediate_size / tp;
        let scale = cfg.attn_scale();
        let swa = cfg.sliding_window;
        let lw = &rs.w.layers[l];
        let pw = &rs.w.pp_peer[peer_idx];
        let peer_kv = rs.pp_peer_kv.as_ref().unwrap();
        let is_sliding = cfg.is_sliding(l);
        let theta = cfg.rope_theta(l);
        let is_last_layer = l + 1 == cfg.num_hidden_layers;
        let last_only_skip = is_last_layer && quant_last_only && mb_len > 1;
        let dead_last_layer = is_last_layer && next_norm_ptr == 0;

        let wkind = rs.w.kind;
        let run_attn_half = |qkvg_w: &QuantMatrix,
                             o_w: &QuantMatrix,
                             kv_ref: &RankKv,
                             swa_i: usize,
                             glob_i: usize,
                             out_h_ptr: u64|
         -> Result<()> {
            Self::launch_linear_pp(rs, qkvg_w, false, rs.s.qkvg.ptr, mb_len)?;
            let (kc, vc, ks, vs) = if is_sliding {
                (kv_ref.swa_k[swa_i].ptr, kv_ref.swa_v[swa_i].ptr, 0u64, 0u64)
            } else {
                (kv_ref.glob_k[glob_i].ptr, kv_ref.glob_v[glob_i].ptr, kv_ref.glob_ks[glob_i].ptr, kv_ref.glob_vs[glob_i].ptr)
            };
            rs.gpu.launch(
                rs.k.qk_norm_rope_kv_write,
                ((n_q + n_kv) as u32, mb_len as u32, 1),
                128,
                0,
                &[
                    Arg::P(rs.s.qkvg.ptr),
                    Arg::P(rs.s.q_rot.ptr),
                    Arg::P(kc),
                    Arg::P(vc),
                    Arg::P(ks),
                    Arg::P(vs),
                    Arg::P(pos_ptr),
                    Arg::P(0),
                    Arg::I(n_q as i32),
                    Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32),
                    Arg::I(is_sliding as i32),
                    Arg::F(theta),
                    Arg::F(cfg.rms_norm_eps),
                ],
            )?;
            if dead_last_layer {
                return Ok(());
            }
            let (eff_m, q_rot_p, qkvg_p, attn_pos_p) = if last_only_skip {
                let last = mb_len - 1;
                let q_dim = n_q * 128;
                let kv_dim = n_kv * 128;
                (
                    1usize,
                    rs.s.q_rot.ptr + (last * q_dim * 2) as u64,
                    rs.s.qkvg.ptr + (last * (2 * q_dim + 2 * kv_dim) * 2) as u64,
                    rs.s.pos_dev.ptr,
                )
            } else {
                (mb_len, rs.s.q_rot.ptr, rs.s.qkvg.ptr, pos_ptr)
            };
            static USE_TREE4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_tree4 = *USE_TREE4.get_or_init(|| {
                std::env::var("MGX_ATTN_TREE4").ok().as_deref() != Some("0")
            });
            if use_tree4 && eff_m >= 16 {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_tree4,
                    (n_kv as u32, (eff_m as u32).div_ceil(4), 1),
                    128,
                    0,
                    &[
                        Arg::P(q_rot_p),
                        Arg::P(kc),
                        Arg::P(vc),
                        Arg::P(ks),
                        Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(attn_pos_p),
                        Arg::P(0),
                        Arg::P(0),
                        Arg::I(eff_m as i32),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                    ],
                )?;
            } else if eff_m >= 32 {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_prefill2,
                    (n_kv as u32, (eff_m as u32).div_ceil(2), 1),
                    64,
                    0,
                    &[
                        Arg::P(q_rot_p),
                        Arg::P(kc),
                        Arg::P(vc),
                        Arg::P(ks),
                        Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(attn_pos_p),
                        Arg::I(eff_m as i32),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                    ],
                )?;
            } else {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_stage1,
                    (n_kv as u32, eff_m as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(q_rot_p),
                        Arg::P(kc),
                        Arg::P(vc),
                        Arg::P(ks),
                        Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(attn_pos_p),
                        Arg::P(0),
                        Arg::P(0),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                    ],
                )?;
            }
            match wkind {
                WeightKind::Nvfp4 => {
                    rs.gpu.launch(
                        rs.k.attn_merge_gate_quant_nvfp4,
                        (eff_m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.part_o.ptr),
                            Arg::P(rs.s.part_ml.ptr),
                            Arg::P(qkvg_p),
                            Arg::P(rs.s.x_u8_sub.ptr),
                            Arg::P(rs.s.x_sf_sub.ptr),
                            Arg::P(0),
                            Arg::I(n_q as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(1),
                        ],
                    )?;
                }
                WeightKind::Gguf => {
                    rs.gpu.launch(
                        rs.k.attn_merge_gate_bf16,
                        (eff_m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.part_o.ptr),
                            Arg::P(rs.s.part_ml.ptr),
                            Arg::P(qkvg_p),
                            Arg::P(rs.s.x_bf16_sub.ptr),
                            Arg::I(n_q as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(1),
                        ],
                    )?;
                }
                WeightKind::Fq4 => {
                    rs.gpu.launch(
                        rs.k.attn_merge_gate_quant_i8_g256,
                        (eff_m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.part_o.ptr),
                            Arg::P(rs.s.part_ml.ptr),
                            Arg::P(qkvg_p),
                            Arg::P(rs.s.xq_sub.ptr),
                            Arg::P(rs.s.x_scale_sub.ptr),
                            Arg::P(rs.s.x_gsum_sub.ptr),
                            Arg::I(n_q as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(1),
                        ],
                    )?;
                }
            }
            Self::launch_linear_pp(rs, o_w, true, out_h_ptr, eff_m)
        };

        // Attention half A (own KV) + half B (peer KV) -> local VRAM BF16 fused PostAttnNorm + Res + PreFFNNorm!
        run_attn_half(&lw.qkvg, &lw.o_proj, &rs.kv, own_swa_idx, own_glob_idx, rs.s.partial_h.ptr)?;
        run_attn_half(&pw.qkvg, &pw.o_proj, peer_kv, peer_swa_idx, peer_glob_idx, rs.s.partial_peer.ptr)?;
        if dead_last_layer {
            return Ok(());
        }
        let (eff_m, eff_h_ptr, eff_qlo) = if last_only_skip {
            (1usize, h_ptr + ((mb_len - 1) * h * 2) as u64, false)
        } else {
            (mb_len, h_ptr, quant_last_only)
        };
        match wkind {
            WeightKind::Nvfp4 => {
                rs.gpu.launch(
                    rs.k.tp2_reduce_postnorm_res_fused_nvfp4,
                    (eff_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(eff_h_ptr), Arg::P(rs.s.partial_h.ptr), Arg::P(rs.s.partial_peer.ptr),
                        Arg::P(0), Arg::P(0), Arg::P(lw.post_attn_norm.ptr), Arg::P(lw.pre_ffn_norm.ptr),
                        Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr), Arg::P(0),
                        Arg::I(h as i32), Arg::F(cfg.post_norm_eps), Arg::F(cfg.rms_norm_eps),
                        Arg::I(3), Arg::I(0),
                    ],
                )?;
            }
            WeightKind::Gguf => {
                rs.gpu.launch(
                    rs.k.tp2_reduce_postnorm_res_fused_bf16,
                    (eff_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(eff_h_ptr), Arg::P(rs.s.partial_h.ptr), Arg::P(rs.s.partial_peer.ptr),
                        Arg::P(0), Arg::P(0), Arg::P(lw.post_attn_norm.ptr), Arg::P(lw.pre_ffn_norm.ptr),
                        Arg::P(rs.s.x_bf16.ptr),
                        Arg::I(h as i32), Arg::F(cfg.post_norm_eps), Arg::F(cfg.rms_norm_eps),
                        Arg::I(3), Arg::I(0),
                    ],
                )?;
            }
            WeightKind::Fq4 => {
                rs.gpu.launch(
                    rs.k.tp2_reduce_postnorm_res_fused,
                    (eff_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(eff_h_ptr), Arg::P(rs.s.partial_h.ptr), Arg::P(rs.s.partial_peer.ptr),
                        Arg::P(0), Arg::P(0), Arg::P(lw.post_attn_norm.ptr), Arg::P(lw.pre_ffn_norm.ptr),
                        Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr),
                        Arg::I(h as i32), Arg::F(cfg.post_norm_eps), Arg::F(cfg.rms_norm_eps),
                        Arg::I(3), Arg::I(0),
                    ],
                )?;
            }
        }

        // MLP half A + half B -> local VRAM BF16 fused PostFFNNorm + Res + Next InputNorm!
        Self::launch_linear_pp(rs, &lw.mlp_gu, false, rs.s.mlp_gu.ptr, eff_m)?;
        match wkind {
            WeightKind::Nvfp4 => {
                rs.gpu.launch(
                    rs.k.swiglu_quant_nvfp4,
                    (eff_m as u32, 1, 1),
                    512,
                    0,
                    &[Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_u8_sub.ptr), Arg::P(rs.s.x_sf_sub.ptr), Arg::P(0), Arg::I(i_loc as i32)],
                )?;
            }
            WeightKind::Gguf => {
                rs.gpu.launch(
                    rs.k.swiglu_bf16,
                    (eff_m as u32, 1, 1),
                    512,
                    0,
                    &[Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_bf16_sub.ptr), Arg::I(i_loc as i32)],
                )?;
            }
            WeightKind::Fq4 => {
                rs.gpu.launch(
                    rs.k.swiglu_quant_i8_g256,
                    (eff_m as u32, 1, 1),
                    512,
                    0,
                    &[Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.xq_sub.ptr), Arg::P(rs.s.x_scale_sub.ptr), Arg::P(rs.s.x_gsum_sub.ptr), Arg::I(i_loc as i32)],
                )?;
            }
        }
        Self::launch_linear_pp(rs, &lw.mlp_dn, true, rs.s.partial_h.ptr, eff_m)?;

        Self::launch_linear_pp(rs, &pw.mlp_gu, false, rs.s.mlp_gu.ptr, eff_m)?;
        match wkind {
            WeightKind::Nvfp4 => {
                rs.gpu.launch(
                    rs.k.swiglu_quant_nvfp4,
                    (eff_m as u32, 1, 1),
                    512,
                    0,
                    &[Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_u8_sub.ptr), Arg::P(rs.s.x_sf_sub.ptr), Arg::P(0), Arg::I(i_loc as i32)],
                )?;
            }
            WeightKind::Gguf => {
                rs.gpu.launch(
                    rs.k.swiglu_bf16,
                    (eff_m as u32, 1, 1),
                    512,
                    0,
                    &[Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_bf16_sub.ptr), Arg::I(i_loc as i32)],
                )?;
            }
            WeightKind::Fq4 => {
                rs.gpu.launch(
                    rs.k.swiglu_quant_i8_g256,
                    (eff_m as u32, 1, 1),
                    512,
                    0,
                    &[Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.xq_sub.ptr), Arg::P(rs.s.x_scale_sub.ptr), Arg::P(rs.s.x_gsum_sub.ptr), Arg::I(i_loc as i32)],
                )?;
            }
        }
        Self::launch_linear_pp(rs, &pw.mlp_dn, true, rs.s.partial_peer.ptr, eff_m)?;

        match wkind {
            WeightKind::Nvfp4 => {
                let bf16_ptr = if quant_last_only { rs.s.x_bf16.ptr } else { 0u64 };
                rs.gpu.launch(
                    rs.k.tp2_reduce_postnorm_res_fused_nvfp4,
                    (eff_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(eff_h_ptr), Arg::P(rs.s.partial_h.ptr), Arg::P(rs.s.partial_peer.ptr),
                        Arg::P(0), Arg::P(0), Arg::P(lw.post_ffn_norm.ptr), Arg::P(next_norm_ptr),
                        Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr), Arg::P(bf16_ptr),
                        Arg::I(h as i32), Arg::F(cfg.post_norm_eps), Arg::F(cfg.rms_norm_eps),
                        Arg::I(3), Arg::I(if eff_qlo { 1 } else { 0 }),
                    ],
                )
            }
            WeightKind::Gguf => rs.gpu.launch(
                rs.k.tp2_reduce_postnorm_res_fused_bf16,
                (eff_m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(eff_h_ptr), Arg::P(rs.s.partial_h.ptr), Arg::P(rs.s.partial_peer.ptr),
                    Arg::P(0), Arg::P(0), Arg::P(lw.post_ffn_norm.ptr), Arg::P(next_norm_ptr),
                    Arg::P(rs.s.x_bf16.ptr),
                    Arg::I(h as i32), Arg::F(cfg.post_norm_eps), Arg::F(cfg.rms_norm_eps),
                    Arg::I(3), Arg::I(if eff_qlo { 1 } else { 0 }),
                ],
            ),
            WeightKind::Fq4 => rs.gpu.launch(
                rs.k.tp2_reduce_postnorm_res_fused,
                (eff_m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(eff_h_ptr), Arg::P(rs.s.partial_h.ptr), Arg::P(rs.s.partial_peer.ptr),
                    Arg::P(0), Arg::P(0), Arg::P(lw.post_ffn_norm.ptr), Arg::P(next_norm_ptr),
                    Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr),
                    Arg::I(h as i32), Arg::F(cfg.post_norm_eps), Arg::F(cfg.rms_norm_eps),
                    Arg::I(3), Arg::I(if eff_qlo { 1 } else { 0 }),
                ],
            ),
        }
    }

    /// Bidirectional DMA KV sync between GPU0 and GPU1 for PP=2 prefill!
    /// If `peer_to_main == true`:
    ///   - GPU0 `pp_peer_kv` (layers `0..split`, kv_head=1) -> GPU1 `kv` (layers `0..split`)
    ///   - GPU1 `pp_peer_kv` (layers `split..L`, kv_head=0) -> GPU0 `kv` (layers `split..L`)
    /// If `peer_to_main == false` (continuation prefill `pos > 0` warm-up):
    ///   - GPU1 `kv` (layers `0..split`) -> GPU0 `pp_peer_kv` (layers `0..split`)
    ///   - GPU0 `kv` (layers `split..L`) -> GPU1 `pp_peer_kv` (layers `split..L`)
    fn sync_pp_kv_bidir(&mut self, pos_start: usize, count: usize, peer_to_main: bool) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let split = self.ranks[0].w.pp_split;
        let n_layers = self.cfg.num_hidden_layers;
        let n_kv = self.cfg.num_key_value_heads / 2;
        let hd = self.cfg.head_dim;
        let swa_row_b = n_kv * hd * 2;
        let glob_row_b = n_kv * hd;
        let sc_row_b = n_kv * 2;
        let host_base = self.host_stage.host_ptr();
        let half_cap = 16 * 1024 * 1024usize;

        // Process in slices of <= 512 tokens so each direction fits in <= 6 MB (well under 16 MB)!
        let mut off = 0usize;
        while off < count {
            let cur_pos = pos_start + off;
            let cur_cnt = (count - off).min(512);
            let copy_dir = |src_rank: usize, dst_rank: usize, l0: usize, l1: usize, h_off: usize, do_d2h: bool| -> Result<()> {
                let mut swa_full = 0usize;
                let mut glob_full = 0usize;
                for l in 0..l0 {
                    if self.cfg.is_sliding(l) { swa_full += 1; } else { glob_full += 1; }
                }
                let mut swa_sub = 0usize;
                let mut glob_sub = 0usize;
                let mut ptr_off = h_off;

                let rs = if do_d2h { &self.ranks[src_rank] } else { &self.ranks[dst_rank] };
                let use_subset = if do_d2h { peer_to_main } else { !peer_to_main };
                let kv = if use_subset { rs.pp_peer_kv.as_ref().unwrap() } else { &rs.kv };

                for l in l0..l1 {
                    if self.cfg.is_sliding(l) {
                        let idx = if use_subset { swa_sub } else { swa_full };
                        swa_sub += 1;
                        swa_full += 1;
                        // Earlier positions have already wrapped out of this ring.
                        if cur_pos + cur_cnt <= (pos_start + count).saturating_sub(SWA_RING_CAP) {
                            continue;
                        }
                        let r0 = cur_pos % SWA_RING_CAP;
                        let len1 = cur_cnt.min(SWA_RING_CAP - r0);
                        let len2 = cur_cnt - len1;
                        for buf in [&kv.swa_k[idx], &kv.swa_v[idx]] {
                            let b1 = len1 * swa_row_b;
                            let p1 = unsafe { host_base.add(ptr_off) };
                            if do_d2h {
                                rs.gpu.dtoh_ptr(p1, buf.ptr + (r0 * swa_row_b) as u64, b1)?;
                            } else {
                                rs.gpu.htod_ptr(buf.ptr + (r0 * swa_row_b) as u64, p1, b1)?;
                            }
                            ptr_off += b1;
                            if len2 > 0 {
                                let b2 = len2 * swa_row_b;
                                let p2 = unsafe { host_base.add(ptr_off) };
                                if do_d2h {
                                    rs.gpu.dtoh_ptr(p2, buf.ptr, b2)?;
                                } else {
                                    rs.gpu.htod_ptr(buf.ptr, p2, b2)?;
                                }
                                ptr_off += b2;
                            }
                        }
                    } else {
                        let idx = if use_subset { glob_sub } else { glob_full };
                        glob_sub += 1;
                        glob_full += 1;
                        let bk = cur_cnt * glob_row_b;
                        let bs = cur_cnt * sc_row_b;
                        for (buf, rb, bytes) in [
                            (&kv.glob_k[idx], glob_row_b, bk),
                            (&kv.glob_v[idx], glob_row_b, bk),
                            (&kv.glob_ks[idx], sc_row_b, bs),
                            (&kv.glob_vs[idx], sc_row_b, bs),
                        ] {
                            let p = unsafe { host_base.add(ptr_off) };
                            if do_d2h {
                                rs.gpu.dtoh_ptr(p, buf.ptr + (cur_pos * rb) as u64, bytes)?;
                            } else {
                                rs.gpu.htod_ptr(buf.ptr + (cur_pos * rb) as u64, p, bytes)?;
                            }
                            ptr_off += bytes;
                        }
                    }
                }
                debug_assert!(ptr_off - h_off <= half_cap);
                Ok(())
            };

            if peer_to_main {
                // D2H concurrently: GPU0 (0..split) -> host[0..], GPU1 (split..L) -> host[half_cap..]
                copy_dir(0, 1, 0, split, 0, true)?;
                copy_dir(1, 0, split, n_layers, half_cap, true)?;
                self.ranks[0].gpu.sync()?;
                self.ranks[1].gpu.sync()?;
                // H2D concurrently: host[0..] -> GPU1 (0..split), host[half_cap..] -> GPU0 (split..L)
                copy_dir(0, 1, 0, split, 0, false)?;
                copy_dir(1, 0, split, n_layers, half_cap, false)?;
            } else {
                // Continuation warm-up: GPU1 (0..split) -> GPU0 peer, GPU0 (split..L) -> GPU1 peer
                copy_dir(1, 0, 0, split, 0, true)?;
                copy_dir(0, 1, split, n_layers, half_cap, true)?;
                self.ranks[0].gpu.sync()?;
                self.ranks[1].gpu.sync()?;
                copy_dir(1, 0, 0, split, 0, false)?;
                copy_dir(0, 1, split, n_layers, half_cap, false)?;
            }
            self.ranks[0].gpu.sync()?;
            self.ranks[1].gpu.sync()?;
            off += cur_cnt;
        }
        Ok(())
    }

    /// Wave-5B Hybrid Dual-Resident Micro-Batched PP=2 Prefill!
    /// Pipelines `MGX_PP2_MB` micro-batches across GPU0 (full layers 0..25)
    /// and GPU1 (full layers 26..51) with ZERO TP=2 all-reduces, then syncs the 1-KV-head
    /// shadow slices via DMA (~3-4 ms for 512 tokens) so subsequent TP=2 decode/verify is 100% seamless!
    fn forward_pp2_prefill(
        &mut self,
        tokens: &[u32],
        pp_mb: usize,
        compute_logits: bool,
        capture_taps: bool,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let m = tokens.len();
        let h = self.cfg.hidden_size;
        let start_pos = self.pos;
        let split = self.ranks[0].w.pp_split;
        let n_layers = self.cfg.num_hidden_layers;
        // A cached request may rewind the prefix or append TP-generated tokens.
        self.pp_synced = self.pp_synced.min(start_pos);
        if self.pp_synced < start_pos {
            self.sync_pp_kv_bidir(self.pp_synced, start_pos - self.pp_synced, false)?;
        }

        // Gather token embeddings on CPU once into pinned staging buffer
        {
            let dst: &mut [u16] = self.host_stage.as_mut_slice();
            self.embed.gather_into(tokens, &mut dst[..m * h]);
        }
        let host_emb_base = self.host_stage.host_ptr();

        let n_mb = m.div_ceil(pp_mb);
        assert!(n_mb <= 32);
        debug_assert!(!capture_taps || m <= MAX_EXCHANGE_TOKENS);
        let mut pos_arr = [0i32; 32];
        for mb in 0..n_mb {
            pos_arr[mb] = (start_pos + mb * pp_mb) as i32;
        }
        let pos_last_i32 = (start_pos + m - 1) as i32;
        for rs in &self.ranks {
            rs.gpu.htod_async(rs.s.pos_dev_arr.ptr, &pos_arr[..n_mb])?;
            rs.gpu.htod_async(rs.s.pos_dev.ptr, &[pos_last_i32])?;
        }

        let flag_val = self.exchange.as_mut().unwrap().next_epoch();
        let cfg = &self.cfg;
        let ex = self.exchange.as_ref().unwrap();

        // Precompute SWA / Global base offsets for rank 1 (layers split..n_layers)
        let n_swa_lo = (0..split).filter(|&l| cfg.is_sliding(l)).count();
        let n_glob_lo = split - n_swa_lo;

        let (r0, r1) = self.ranks.split_at_mut(1);
        let rs0 = &mut r0[0];
        let rs1 = &mut r1[0];

        std::thread::scope(|s| -> Result<()> {
            let h1 = s.spawn(move || -> Result<()> {
                rs1.gpu.force_bind();
                for mb in 0..n_mb {
                    let mb_off = mb * pp_mb;
                    let mb_len = (m - mb_off).min(pp_mb);
                    let is_last_mb = mb + 1 == n_mb;
                    let pos_ptr = rs1.s.pos_dev_arr.ptr + (mb * 4) as u64;
                    let host_mb_ptr = ex.buf_g0_to_g1(0) + (mb_off * h * 2) as u64;

                    // Wait for GPU0 to publish micro-batch `mb` after Layer 25, then pull + Layer 26 input_norm + quant!
                    rs1.gpu.wait_value(ex.flag_g0_to_g1(SYNC_SLOT_PP_MB0 + mb), flag_val)?;
                    match rs1.w.kind {
                        WeightKind::Nvfp4 => {
                            rs1.gpu.launch(
                                rs1.k.tp2_pull_bf16_rmsnorm_quant_nvfp4,
                                (mb_len as u32, 1, 1),
                                256,
                                0,
                                &[
                                    Arg::P(host_mb_ptr),
                                    Arg::P(rs1.s.h.ptr),
                                    Arg::P(rs1.w.layers[split].input_norm.ptr),
                                    Arg::P(rs1.s.x_u8.ptr),
                                    Arg::P(rs1.s.x_sf.ptr),
                                    Arg::I(h as i32),
                                    Arg::F(cfg.rms_norm_eps),
                                ],
                            )?;
                        }
                        WeightKind::Gguf => {
                            rs1.gpu.launch(
                                rs1.k.tp2_pull_bf16_rmsnorm_bf16,
                                (mb_len as u32, 1, 1),
                                256,
                                0,
                                &[
                                    Arg::P(host_mb_ptr),
                                    Arg::P(rs1.s.h.ptr),
                                    Arg::P(rs1.w.layers[split].input_norm.ptr),
                                    Arg::P(rs1.s.x_bf16.ptr),
                                    Arg::I(h as i32),
                                    Arg::F(cfg.rms_norm_eps),
                                ],
                            )?;
                        }
                        WeightKind::Fq4 => {
                            rs1.gpu.launch(
                                rs1.k.tp2_pull_bf16_rmsnorm_quant,
                                (mb_len as u32, 1, 1),
                                256,
                                0,
                                &[
                                    Arg::P(host_mb_ptr),
                                    Arg::P(rs1.s.h.ptr),
                                    Arg::P(rs1.w.layers[split].input_norm.ptr),
                                    Arg::P(rs1.s.xq.ptr),
                                    Arg::P(rs1.s.x_scale.ptr),
                                    Arg::P(rs1.s.x_gsum.ptr),
                                    Arg::I(h as i32),
                                    Arg::F(cfg.rms_norm_eps),
                                ],
                            )?;
                        }
                    }

                    let mut own_swa = n_swa_lo;
                    let mut own_glob = n_glob_lo;
                    let mut peer_swa = 0usize;
                    let mut peer_glob = 0usize;
                    for l in split..n_layers {
                        if capture_taps {
                            if let Some(tap_idx) = DFLASH_TAPS.iter().position(|&tl| tl == l) {
                                let slot2 = tap_idx - 3; // layers 37 -> 0, 49 -> 1
                                let tap_dst = rs1.s.tap_buf2.ptr + (mb_off * 2 * h * 2) as u64;
                                rs1.gpu.launch(
                                    rs1.k.capture_tap_compact2_bf16,
                                    (((h / 8) as u32).div_ceil(256), mb_len as u32, 1),
                                    256,
                                    0,
                                    &[
                                        Arg::P(rs1.s.h.ptr),
                                        Arg::P(tap_dst),
                                        Arg::I(h as i32),
                                        Arg::I(slot2 as i32),
                                    ],
                                )?;
                            }
                        }
                        let is_last_layer = l + 1 == n_layers;
                        let (next_norm, quant_last_only) = if !is_last_layer {
                            (rs1.w.layers[l + 1].input_norm.ptr, false)
                        } else if is_last_mb && compute_logits {
                            (rs1.w.final_norm.ptr, true)
                        } else {
                            (0u64, false)
                        };
                        Self::enqueue_pp_layer(
                            rs1,
                            cfg,
                            l,
                            l - split,
                            own_swa,
                            own_glob,
                            peer_swa,
                            peer_glob,
                            rs1.s.h.ptr,
                            pos_ptr,
                            mb_len,
                            next_norm,
                            quant_last_only,
                        )?;
                        if cfg.is_sliding(l) {
                            own_swa += 1;
                            peer_swa += 1;
                        } else {
                            own_glob += 1;
                            peer_glob += 1;
                        }
                    }
                }

                // Final 1-token lm_head shard 1 on GPU1 + publish final norm output to GPU0!
                if compute_logits {
                    match &rs1.w.lm_head {
                        QuantMatrix::Nvfp4(nv) => {
                            let n8 = (h / 8) as u32;
                            rs1.gpu.launch(
                                rs1.k.tp2_publish_bf16_wc,
                                (n8.div_ceil(256), 1, 1),
                                256,
                                0,
                                &[Arg::P(rs1.s.x_bf16.ptr), Arg::P(ex.df_xq_g0_to_g1()), Arg::I(h as i32)],
                            )?;
                            rs1.gpu.write_value(ex.flag_g1_to_g0(SYNC_SLOT_PP_FINAL_XQ), flag_val)?;
                            rs1.gpu.launch(
                                rs1.k.lm_head_nvfp4_f32,
                                ((nv.n as u32).div_ceil(8), 1, 1),
                                128,
                                0,
                                &[
                                    Arg::P(nv.w_u8.ptr), Arg::P(nv.w_sf_tm.ptr), Arg::P(nv.tile_gscale.ptr),
                                    Arg::P(rs1.s.x_bf16.ptr), Arg::P(rs1.s.logits.ptr),
                                    Arg::I(nv.n as i32), Arg::I(nv.k as i32),
                                    Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                                ],
                            )?;
                        }
                        QuantMatrix::Gguf(gm) => {
                            let seg = &gm.segs[0];
                            let ks = rs1.k.ggml_lm.get(&seg.ggml_type)
                                .ok_or_else(|| anyhow::anyhow!("unsupported GGML lm_head type {}", seg.ggml_type))?;
                            let n8 = (h / 8) as u32;
                            rs1.gpu.launch(
                                rs1.k.tp2_publish_bf16_wc,
                                (n8.div_ceil(256), 1, 1),
                                256,
                                0,
                                &[Arg::P(rs1.s.x_bf16.ptr), Arg::P(ex.df_xq_g0_to_g1()), Arg::I(h as i32)],
                            )?;
                            rs1.gpu.write_value(ex.flag_g1_to_g0(SYNC_SLOT_PP_FINAL_XQ), flag_val)?;
                            rs1.gpu.launch(
                                ks.f32_gemv,
                                ((seg.n as u32).div_ceil(8), 1, 1),
                                128,
                                0,
                                &[
                                    Arg::P(seg.data.ptr), Arg::P(rs1.s.x_bf16.ptr), Arg::P(rs1.s.logits.ptr),
                                    Arg::I(seg.n as i32), Arg::I(seg.k as i32),
                                    Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                                ],
                            )?;
                        }
                        QuantMatrix::Fq4(fq) => {
                            let n_vec = (h / 16) as u32;
                            rs1.gpu.launch(
                                rs1.k.tp2_publish_df_xq_wc,
                                (n_vec.div_ceil(256), 1, 1),
                                256,
                                0,
                                &[
                                    Arg::P(rs1.s.xq.ptr), Arg::P(rs1.s.x_scale.ptr), Arg::P(rs1.s.x_gsum.ptr),
                                    Arg::P(ex.df_xq_g0_to_g1()), Arg::P(ex.df_xsc_g0_to_g1()), Arg::P(ex.df_xgs_g0_to_g1()),
                                    Arg::I(1), Arg::I(h as i32),
                                ],
                            )?;
                            rs1.gpu.write_value(ex.flag_g1_to_g0(SYNC_SLOT_PP_FINAL_XQ), flag_val)?;
                            rs1.gpu.launch(
                                rs1.k.lm_head_fq4_i8_f32,
                                ((fq.n as u32).div_ceil(8), 1, 1),
                                128,
                                0,
                                &[
                                    Arg::P(fq.qw.ptr), Arg::P(fq.sc_off.ptr),
                                    Arg::P(rs1.s.xq.ptr), Arg::P(rs1.s.x_scale.ptr), Arg::P(rs1.s.x_gsum.ptr),
                                    Arg::P(rs1.s.logits.ptr), Arg::I(fq.n as i32), Arg::I(fq.k as i32),
                                    Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                                ],
                            )?;
                        }
                    }
                    rs1.gpu.launch(
                        rs1.k.topk64_stage1,
                        (64, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs1.s.logits.ptr),
                            Arg::P(rs1.s.tk_part_val.ptr),
                            Arg::P(rs1.s.tk_part_id.ptr),
                            Arg::I(rs1.w.lm_head.n() as i32),
                            Arg::I(rs1.w.vocab_offset as i32),
                        ],
                    )?;
                    rs1.gpu.launch(
                        rs1.k.topk64_stage2,
                        (1, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs1.s.tk_part_val.ptr),
                            Arg::P(rs1.s.tk_part_id.ptr),
                            Arg::P(ex.topk_val_g1()),
                            Arg::P(ex.topk_id_g1()),
                            Arg::I(64 * 16),
                            Arg::I(TOPK_EXCHANGE as i32),
                        ],
                    )?;
                    rs1.gpu.write_value(ex.flag_g1_to_g0(SYNC_SLOT_LM_HEAD), flag_val)?;
                }
                Ok(())
            });

            // GPU0 stream: run all micro-batches `0..n_mb` through full layers `0..split`!
            rs0.gpu.force_bind();
            for mb in 0..n_mb {
                let mb_off = mb * pp_mb;
                let mb_len = (m - mb_off).min(pp_mb);
                let h_ptr = rs0.s.h.ptr;
                let pos_ptr = rs0.s.pos_dev_arr.ptr + (mb * 4) as u64;
                let host_mb_ptr = ex.buf_g0_to_g1(0) + (mb_off * h * 2) as u64;
                let emb_src = unsafe { host_emb_base.add(mb_off * h * 2) };
                rs0.gpu.htod_ptr(h_ptr, emb_src, mb_len * h * 2)?;

                rs0.gpu.launch(
                    rs0.k.embed_norm_bf16,
                    (mb_len as u32, 1, 1),
                    256,
                    0,
                    &[Arg::P(h_ptr), Arg::I(h as i32), Arg::F(cfg.rms_norm_eps)],
                )?;
                match rs0.w.kind {
                    WeightKind::Nvfp4 => {
                        rs0.gpu.launch(
                            rs0.k.rmsnorm_quant_nvfp4,
                            (mb_len as u32, 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(h_ptr), Arg::P(rs0.w.layers[0].input_norm.ptr),
                                Arg::P(rs0.s.x_u8.ptr), Arg::P(rs0.s.x_sf.ptr), Arg::P(0),
                                Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
                            ],
                        )?;
                    }
                    WeightKind::Gguf => {
                        rs0.gpu.launch(
                            rs0.k.rmsnorm_bf16,
                            (mb_len as u32, 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(h_ptr), Arg::P(rs0.w.layers[0].input_norm.ptr),
                                Arg::P(rs0.s.x_bf16.ptr),
                                Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
                            ],
                        )?;
                    }
                    WeightKind::Fq4 => {
                        rs0.gpu.launch(
                            rs0.k.rmsnorm_quant_i8_g256,
                            (mb_len as u32, 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(h_ptr), Arg::P(rs0.w.layers[0].input_norm.ptr),
                                Arg::P(rs0.s.xq.ptr), Arg::P(rs0.s.x_scale.ptr), Arg::P(rs0.s.x_gsum.ptr),
                                Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
                            ],
                        )?;
                    }
                }

                let mut swa_i = 0usize;
                let mut glob_i = 0usize;
                for l in 0..split {
                    if capture_taps {
                        if let Some(tap_idx) = DFLASH_TAPS.iter().position(|&tl| tl == l) {
                            let tap_dst = rs0.s.tap_buf.ptr + (mb_off * 5 * h * 2) as u64;
                            rs0.gpu.launch(
                                rs0.k.capture_tap_bf16,
                                (((h / 8) as u32).div_ceil(256), mb_len as u32, 1),
                                256,
                                0,
                                &[
                                    Arg::P(h_ptr),
                                    Arg::P(tap_dst),
                                    Arg::I(h as i32),
                                    Arg::I(tap_idx as i32),
                                ],
                            )?;
                        }
                    }
                    let next_norm = if l + 1 < split {
                        rs0.w.layers[l + 1].input_norm.ptr
                    } else {
                        0u64
                    };
                    Self::enqueue_pp_layer(
                        rs0,
                        cfg,
                        l,
                        l,
                        swa_i,
                        glob_i,
                        swa_i,
                        glob_i,
                        h_ptr,
                        pos_ptr,
                        mb_len,
                        next_norm,
                        false,
                    )?;
                    if cfg.is_sliding(l) { swa_i += 1; } else { glob_i += 1; }
                }

                // Publish [mb_len, H] BF16 to mapped host memory & signal GPU1!
                let n8 = ((mb_len * h) / 8) as u32;
                rs0.gpu.launch(
                    rs0.k.tp2_publish_bf16_wc,
                    (n8.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(h_ptr), Arg::P(host_mb_ptr), Arg::I((mb_len * h) as i32)],
                )?;
                rs0.gpu.write_value(ex.flag_g0_to_g1(SYNC_SLOT_PP_MB0 + mb), flag_val)?;
            }

            if compute_logits {
                rs0.gpu.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_PP_FINAL_XQ), flag_val)?;
                match &rs0.w.lm_head {
                    QuantMatrix::Nvfp4(nv) => {
                        let n8 = (h / 8) as u32;
                        rs0.gpu.launch(
                            rs0.k.tp2_pull_bf16_to_vram,
                            (n8.div_ceil(256), 1, 1),
                            256,
                            0,
                            &[Arg::P(ex.df_xq_g0_to_g1()), Arg::P(rs0.s.x_bf16.ptr), Arg::I(h as i32)],
                        )?;
                        rs0.gpu.launch(
                            rs0.k.lm_head_nvfp4_f32,
                            ((nv.n as u32).div_ceil(8), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(nv.w_u8.ptr), Arg::P(nv.w_sf_tm.ptr), Arg::P(nv.tile_gscale.ptr),
                                Arg::P(rs0.s.x_bf16.ptr), Arg::P(rs0.s.logits.ptr),
                                Arg::I(nv.n as i32), Arg::I(nv.k as i32),
                                Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                            ],
                        )?;
                    }
                    QuantMatrix::Gguf(gm) => {
                        let seg = &gm.segs[0];
                        let ks = rs0.k.ggml_lm.get(&seg.ggml_type)
                            .ok_or_else(|| anyhow::anyhow!("unsupported GGML lm_head type {}", seg.ggml_type))?;
                        let n8 = (h / 8) as u32;
                        rs0.gpu.launch(
                            rs0.k.tp2_pull_bf16_to_vram,
                            (n8.div_ceil(256), 1, 1),
                            256,
                            0,
                            &[Arg::P(ex.df_xq_g0_to_g1()), Arg::P(rs0.s.x_bf16.ptr), Arg::I(h as i32)],
                        )?;
                        rs0.gpu.launch(
                            ks.f32_gemv,
                            ((seg.n as u32).div_ceil(8), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(seg.data.ptr), Arg::P(rs0.s.x_bf16.ptr), Arg::P(rs0.s.logits.ptr),
                                Arg::I(seg.n as i32), Arg::I(seg.k as i32),
                                Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                            ],
                        )?;
                    }
                    QuantMatrix::Fq4(fq) => {
                        let n_vec = (h / 16) as u32;
                        rs0.gpu.launch(
                            rs0.k.tp2_pull_df_xq_to_vram,
                            (n_vec.div_ceil(256), 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(ex.df_xq_g0_to_g1()), Arg::P(ex.df_xsc_g0_to_g1()), Arg::P(ex.df_xgs_g0_to_g1()),
                                Arg::P(rs0.s.xq.ptr), Arg::P(rs0.s.x_scale.ptr), Arg::P(rs0.s.x_gsum.ptr),
                                Arg::I(1), Arg::I(h as i32),
                            ],
                        )?;
                        rs0.gpu.launch(
                            rs0.k.lm_head_fq4_i8_f32,
                            ((fq.n as u32).div_ceil(8), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(fq.qw.ptr), Arg::P(fq.sc_off.ptr),
                                Arg::P(rs0.s.xq.ptr), Arg::P(rs0.s.x_scale.ptr), Arg::P(rs0.s.x_gsum.ptr),
                                Arg::P(rs0.s.logits.ptr), Arg::I(fq.n as i32), Arg::I(fq.k as i32),
                                Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                            ],
                        )?;
                    }
                }
                rs0.gpu.launch(
                    rs0.k.topk64_stage1,
                    (64, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs0.s.logits.ptr),
                        Arg::P(rs0.s.tk_part_val.ptr),
                        Arg::P(rs0.s.tk_part_id.ptr),
                        Arg::I(rs0.w.lm_head.n() as i32),
                        Arg::I(rs0.w.vocab_offset as i32),
                    ],
                )?;
                rs0.gpu.launch(
                    rs0.k.topk64_stage2,
                    (1, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs0.s.tk_part_val.ptr),
                        Arg::P(rs0.s.tk_part_id.ptr),
                        Arg::P(rs0.s.tk_val.ptr),
                        Arg::P(rs0.s.tk_id.ptr),
                        Arg::I(64 * 16),
                        Arg::I(TOPK_EXCHANGE as i32),
                    ],
                )?;
                rs0.gpu.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_LM_HEAD), flag_val)?;
            }

            h1.join().unwrap()?;
            Ok(())
        })?;

        self.ranks[0].gpu.sync()?;
        self.ranks[1].gpu.sync()?;

        // Sync the newly written complement KV heads (`~6 MB/dir` for 512 tok -> ~3 ms DMA!)
        self.sync_pp_kv_bidir(start_pos, m, true)?;
        self.pp_synced = start_pos + m;

        // If DFlash-2 is attached, copy GPU1's compact taps 37 & 49 (`[m, 2, H]` <= 13.6 MB) to GPU0!
        if capture_taps {
            let tap_bytes = m * 2 * h * 2;
            let host_p = self.host_stage.host_ptr();
            self.ranks[1].gpu.dtoh_ptr(host_p, self.ranks[1].s.tap_buf2.ptr, tap_bytes)?;
            self.ranks[1].gpu.sync()?;
            self.ranks[0].gpu.htod_ptr(self.ranks[0].s.tap_buf2.ptr, host_p, tap_bytes)?;
            self.ranks[0].gpu.launch(
                self.ranks[0].k.scatter_taps_34_bf16,
                (((h / 8) as u32).div_ceil(256), m as u32, 2),
                256,
                0,
                &[
                    Arg::P(self.ranks[0].s.tap_buf2.ptr),
                    Arg::P(self.ranks[0].s.tap_buf.ptr),
                    Arg::I(h as i32),
                ],
            )?;
            self.ranks[0].gpu.sync()?;
        }

        self.pos += m;
        self.spec_committed_block_start = None;

        if !compute_logits {
            return Ok(Vec::new());
        }

        let g0_val: Vec<f32> = self.ranks[0].gpu.download(self.ranks[0].s.tk_val.ptr, TOPK_EXCHANGE)?;
        let g0_id: Vec<i32> = self.ranks[0].gpu.download(self.ranks[0].s.tk_id.ptr, TOPK_EXCHANGE)?;
        let ex = self.exchange.as_ref().unwrap();
        let g1_val: &[f32] = unsafe {
            std::slice::from_raw_parts(
                ex.flags_buf.host_ptr().add(crate::handoff::OFF_TOPK_VAL_G1) as *const f32,
                TOPK_EXCHANGE,
            )
        };
        let g1_id: &[i32] = unsafe {
            std::slice::from_raw_parts(
                ex.flags_buf.host_ptr().add(crate::handoff::OFF_TOPK_ID_G1) as *const i32,
                TOPK_EXCHANGE,
            )
        };
        let mut merged = Vec::with_capacity(TOPK_EXCHANGE * 2);
        for k in 0..TOPK_EXCHANGE {
            if g0_id[k] >= 0 { merged.push((g0_id[k] as u32, g0_val[k])); }
            if g1_id[k] >= 0 { merged.push((g1_id[k] as u32, g1_val[k])); }
        }
        merged.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        merged.truncate(TOPK_EXCHANGE);
        Ok(vec![merged])
    }

    fn forward_chunk_impl(
        &mut self,
        tokens: &[u32],
        compute_logits: bool,
        tree_mode: bool,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let start_pos = self.pos;
        let out = self.forward_chunk_impl_at(tokens, start_pos, compute_logits, tree_mode, 0, false, None)?;
        self.pos += tokens.len();
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_impl_at(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_logits: bool,
        tree_mode: bool,
        kv_slot: usize,
        batch2: bool,
        b2_pos: Option<[i32; 8]>,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_chunk_impl_at_mm(tokens, start_pos, compute_logits, tree_mode, kv_slot, batch2, b2_pos, &[])
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_impl_at_mm(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_logits: bool,
        tree_mode: bool,
        kv_slot: usize,
        batch2: bool,
        b2_pos: Option<[i32; 8]>,
        img_spans: &[(usize, std::sync::Arc<mgx_core::vision::EncodedImage>)],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let m = tokens.len();
        let h = self.cfg.hidden_size;
        if kv_slot == 0 && !batch2 {
            self.pp_synced = self.pp_synced.min(start_pos);
            if start_pos + m > self.max_ctx {
                bail!("context overflow: {} + {} > {}", start_pos, m, self.max_ctx);
            }
        } else if !batch2 && start_pos + m > self.slot_max_ctx() {
            bail!("slot {} context overflow: {} + {} > {}", kv_slot, start_pos, m, self.slot_max_ctx());
        }

        {
            let dst: &mut [u16] = self.host_stage.as_mut_slice();
            if img_spans.is_empty() {
                self.embed.gather_into(tokens, &mut dst[..m * h]);
            } else {
                let safe_toks: Vec<u32> = tokens
                    .iter()
                    .map(|&t| if (t as usize) < self.cfg.vocab_size { t } else { 0 })
                    .collect();
                self.embed.gather_into(&safe_toks, &mut dst[..m * h]);
                let chunk_end = start_pos + m;
                for (img_start, enc) in img_spans {
                    let img_end = img_start + enc.n_tokens;
                    let ov_s = start_pos.max(*img_start);
                    let ov_e = chunk_end.min(img_end);
                    if ov_s < ov_e {
                        let dst_row = ov_s - start_pos;
                        let src_row = ov_s - *img_start;
                        let cnt = ov_e - ov_s;
                        dst[dst_row * h..(dst_row + cnt) * h]
                            .copy_from_slice(&enc.embeds_bf16[src_row * h..(src_row + cnt) * h]);
                    }
                }
            }
        }
        let emb_bytes = m * h * 2;
        let pos_i32 = start_pos as i32;
        let pos_last_i32 = (start_pos + m - 1) as i32;

        let is_nvfp4 = self.ranks[0].w.is_nvfp4;
        let max_multi_lm = if is_nvfp4 { 64usize } else { 32usize };
        for rs in &self.ranks {
            rs.gpu.htod_ptr(rs.s.h.ptr, self.host_stage.host_ptr(), emb_bytes)?;
            rs.gpu.htod_async(rs.s.pos_dev.ptr, &[pos_i32])?;
            if let Some(p2) = b2_pos {
                rs.gpu.htod_async(rs.s.pos_dev_arr.ptr, &p2)?;
            } else if m > max_multi_lm {
                rs.gpu.htod_async(rs.s.pos_dev_arr.ptr, &[pos_last_i32])?;
            }
        }

        let n_splits = Self::choose_splits(start_pos + m, m);
        let can_graph = self.use_graphs
            && compute_logits
            && (m == 1 || m == 16 || m == 32 || (is_nvfp4 && (m == 48 || m == 64)));
        let capture_taps = self.dflash.is_some();
        let did_spec_commit = capture_taps
            && kv_slot == 0
            && (m == 16 || m == 32 || (is_nvfp4 && (m == 48 || m == 64)));

        if can_graph {
            let key = (m, n_splits, tree_mode, kv_slot, batch2);
            if !self.graphs.contains_key(&key) {
                let mut gexecs = Vec::with_capacity(self.ranks.len());
                for rs in &self.ranks {
                    let df_ref = if rs.w.rank == 0 { self.dflash.as_ref() } else { None };
                    rs.gpu.begin_capture()?;
                    Self::enqueue_rank_step(rs, &self.cfg, self.exchange.as_ref(), df_ref, m, n_splits, true, capture_taps, tree_mode, 1, kv_slot, batch2)?;
                    gexecs.push(rs.gpu.end_capture()?);
                }
                self.graphs.insert(key, gexecs);
            }
            if let Some(ex) = &mut self.exchange {
                unsafe {
                    std::ptr::write_bytes(ex.flags_buf.host_ptr(), 0, crate::handoff::FLAGS_CLEAR_BYTES);
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                }
            }
            let gexecs = &self.graphs[&key];
            for r in (0..self.ranks.len()).rev() {
                self.ranks[r].gpu.launch_graph(&gexecs[r])?;
            }
        } else {
            let flag_val = self.exchange.as_mut().map(|e| e.next_epoch()).unwrap_or(1);
            let cfg = &self.cfg;
            let ex = self.exchange.as_ref();
            let df_ref = self.dflash.as_ref();
            if self.ranks.len() == 2 {
                let (r0, r1) = self.ranks.split_at_mut(1);
                let rs0 = &mut r0[0];
                let rs1 = &mut r1[0];
                std::thread::scope(|s| -> Result<()> {
                    let h1 = s.spawn(move || {
                        rs1.gpu.force_bind();
                        Self::enqueue_rank_step(rs1, cfg, ex, None, m, n_splits, compute_logits, false, tree_mode, flag_val, kv_slot, batch2)
                    });
                    rs0.gpu.force_bind();
                    Self::enqueue_rank_step(rs0, cfg, ex, df_ref, m, n_splits, compute_logits, capture_taps, tree_mode, flag_val, kv_slot, batch2)?;
                    h1.join().unwrap()?;
                    Ok(())
                })?;
            } else {
                Self::enqueue_rank_step(&self.ranks[0], cfg, ex, df_ref, m, n_splits, compute_logits, capture_taps, tree_mode, flag_val, kv_slot, batch2)?;
            }
        }

        self.ranks[0].gpu.sync()?;
        if self.ranks.len() > 1 && !compute_logits {
            self.ranks[1].gpu.sync()?;
        }
        if kv_slot == 0 && !batch2 {
            self.spec_committed_block_start = if did_spec_commit { Some(start_pos) } else { None };
        }

        if !compute_logits {
            return Ok(Vec::new());
        }

        let lm_m = if m <= max_multi_lm { m } else { 1 };
        let g0_val: &[f32] = &self.ranks[0].s.host_tk_val.as_slice()[..lm_m * TOPK_EXCHANGE];
        let g0_id: &[i32] = &self.ranks[0].s.host_tk_id.as_slice()[..lm_m * TOPK_EXCHANGE];

        let mut results = Vec::with_capacity(lm_m);
        if let Some(ex) = &self.exchange {
            let g1_val: &[f32] = unsafe {
                std::slice::from_raw_parts(
                    ex.flags_buf.host_ptr().add(crate::handoff::OFF_TOPK_VAL_G1) as *const f32,
                    lm_m * TOPK_EXCHANGE,
                )
            };
            let g1_id: &[i32] = unsafe {
                std::slice::from_raw_parts(
                    ex.flags_buf.host_ptr().add(crate::handoff::OFF_TOPK_ID_G1) as *const i32,
                    lm_m * TOPK_EXCHANGE,
                )
            };
            for t in 0..lm_m {
                let mut merged = Vec::with_capacity(TOPK_EXCHANGE * 2);
                for k in 0..TOPK_EXCHANGE {
                    merged.push((g0_id[t * TOPK_EXCHANGE + k] as u32, g0_val[t * TOPK_EXCHANGE + k]));
                    merged.push((g1_id[t * TOPK_EXCHANGE + k] as u32, g1_val[t * TOPK_EXCHANGE + k]));
                }
                merged.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                merged.truncate(TOPK_EXCHANGE);
                results.push(merged);
            }
        } else {
            for t in 0..lm_m {
                let mut row = Vec::with_capacity(TOPK_EXCHANGE);
                for k in 0..TOPK_EXCHANGE {
                    row.push((g0_id[t * TOPK_EXCHANGE + k] as u32, g0_val[t * TOPK_EXCHANGE + k]));
                }
                results.push(row);
            }
        }
        Ok(results)
    }

    pub fn debug_last_h8(&self, m: usize) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let off = (m - 1) * h * 2;
        let raw: Vec<u16> = self.ranks[0].gpu.download(self.ranks[0].s.h.ptr + off as u64, 8)?;
        Ok(raw.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect())
    }

    /// Per-stage GPU0 CUDA-event timing breakdown over all 52 layers + lm_head (no graphs).
    pub fn profile_breakdown(&mut self, m: usize) -> Result<Vec<(String, f32)>> {
        let h = self.cfg.hidden_size;
        let start_pos = self.pos;
        let tokens = vec![1000u32; m];
        {
            let dst: &mut [u16] = self.host_stage.as_mut_slice();
            self.embed.gather_into(&tokens, &mut dst[..m * h]);
        }
        let pos_i32 = start_pos as i32;
        let pos_last_i32 = (start_pos + m - 1) as i32;
        for rs in &self.ranks {
            rs.gpu.htod_ptr(rs.s.h.ptr, self.host_stage.host_ptr(), m * h * 2)?;
            rs.gpu.htod_async(rs.s.pos_dev.ptr, &[pos_i32])?;
            if m > 32 {
                rs.gpu.htod_async(rs.s.pos_dev_arr.ptr, &[pos_last_i32])?;
            }
        }
        let n_splits = Self::choose_splits(start_pos + m, m);
        let flag_val = self.exchange.as_mut().map(|e| e.next_epoch()).unwrap_or(1);

        let n_layers = self.cfg.num_hidden_layers;
        // 10 stages per layer + emb+in0 + lm_head + topk
        let n_ev = 2 + n_layers * 10 + 2;
        let mut evs = Vec::with_capacity(n_ev);
        for _ in 0..n_ev {
            evs.push(self.ranks[0].gpu.timed_event()?);
        }

        let cfg = &self.cfg;
        let ex = self.exchange.as_ref();
        let tp = self.ranks[0].w.tp_size;
        let n_q = cfg.num_attention_heads / tp;
        let n_kv = cfg.num_key_value_heads / tp;
        let i_loc = cfg.intermediate_size / tp;
        let scale = cfg.attn_scale();
        let swa = cfg.sliding_window;
        let default_q6: u8 = if self.ranks[0].w.is_nvfp4 { 2 } else { 0 };
        let tp2_q6_mode: u8 = std::env::var("MGX_TP2_Q6")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_q6);
        let tp2_q4_mode: u8 = std::env::var("MGX_TP2_Q4")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let attn_wc_mode: u8 = if m < 4 { 1 } else if tp2_q6_mode >= 1 { 6 } else if tp2_q4_mode == 1 { 4 } else { 2 };
        let mlp_wc_mode: u8 = if m < 4 { 1 } else if tp2_q6_mode == 2 { 6 } else if tp2_q4_mode == 1 || tp2_q4_mode == 2 { 4 } else { 2 };

        let run_r0 = |rs: &RankState, evs: &[crate::gpu::Event]| -> Result<()> {
            let mut ei = 0usize;
            let rec = |idx: &mut usize| -> Result<()> {
                rs.gpu.record(evs[*idx], false)?;
                *idx += 1;
                Ok(())
            };
            let wkind = rs.w.kind;
            let bf16_ptr = if wkind == WeightKind::Nvfp4 && m <= 4 { rs.s.x_bf16.ptr } else { 0u64 };
            rec(&mut ei)?;
            rs.gpu.launch(rs.k.embed_norm_bf16, (m as u32, 1, 1), 256, 0, &[
                Arg::P(rs.s.h.ptr), Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
            ])?;
            match wkind {
                WeightKind::Nvfp4 => {
                    rs.gpu.launch(rs.k.rmsnorm_quant_nvfp4, (m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.h.ptr), Arg::P(rs.w.layers[0].input_norm.ptr),
                        Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr), Arg::P(bf16_ptr),
                        Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
                    ])?;
                }
                WeightKind::Gguf => {
                    rs.gpu.launch(rs.k.rmsnorm_bf16, (m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.h.ptr), Arg::P(rs.w.layers[0].input_norm.ptr), Arg::P(rs.s.x_bf16.ptr),
                        Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
                    ])?;
                }
                WeightKind::Fq4 => {
                    rs.gpu.launch(rs.k.rmsnorm_quant_i8_g256, (m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.h.ptr), Arg::P(rs.w.layers[0].input_norm.ptr), Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr), Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
                    ])?;
                }
            }
            rec(&mut ei)?;

            let mut swa_idx = 0usize;
            let mut glob_idx = 0usize;
            for l in 0..n_layers {
                let lw = &rs.w.layers[l];
                let is_sliding = cfg.is_sliding(l);
                let theta = cfg.rope_theta(l);
                Self::launch_linear(rs, &lw.qkvg, rs.s.qkvg.ptr, m)?;
                rec(&mut ei)?; // 0: qkvg
                let (kc, vc, ks, vs) = if is_sliding {
                    let i = swa_idx; swa_idx += 1;
                    (rs.kv.swa_k[i].ptr, rs.kv.swa_v[i].ptr, 0u64, 0u64)
                } else {
                    let i = glob_idx; glob_idx += 1;
                    (rs.kv.glob_k[i].ptr, rs.kv.glob_v[i].ptr, rs.kv.glob_ks[i].ptr, rs.kv.glob_vs[i].ptr)
                };
                rs.gpu.launch(rs.k.qk_norm_rope_kv_write, ((n_q + n_kv) as u32, m as u32, 1), 128, 0, &[
                    Arg::P(rs.s.qkvg.ptr), Arg::P(rs.s.q_rot.ptr), Arg::P(kc), Arg::P(vc),
                    Arg::P(ks), Arg::P(vs), Arg::P(rs.s.pos_dev.ptr), Arg::P(0), Arg::I(n_q as i32),
                    Arg::I(n_kv as i32), Arg::I(SWA_RING_CAP as i32), Arg::I(is_sliding as i32),
                    Arg::F(theta), Arg::F(cfg.rms_norm_eps),
                ])?;
                rec(&mut ei)?; // 1: qk_rope
                let layer_splits = if is_sliding { n_splits.min(8) } else { n_splits };
                if l + 1 == n_layers && m > 32 {
                    let last = m - 1;
                    let q_dim = n_q * 128;
                    let kv_dim = n_kv * 128;
                    let qkvg_stride = 2 * q_dim + 2 * kv_dim;
                    let q_rot_last = rs.s.q_rot.ptr + (last * q_dim * 2) as u64;
                    let qkvg_last = rs.s.qkvg.ptr + (last * qkvg_stride * 2) as u64;
                    let h_last = rs.s.h.ptr + (last * h * 2) as u64;
                    rs.gpu.launch(rs.k.attn_gqa16_tc_stage1, (n_kv as u32, 1, layer_splits as u32), 128, 0, &[
                        Arg::P(q_rot_last), Arg::P(kc), Arg::P(vc), Arg::P(ks), Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.pos_dev_arr.ptr),
                        Arg::P(0), Arg::P(0),
                        Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32), Arg::I(is_sliding as i32), Arg::F(scale),
                    ])?;
                    rec(&mut ei)?; // 2: attn_s1
                    match wkind {
                        WeightKind::Nvfp4 => {
                            rs.gpu.launch(rs.k.attn_merge_gate_quant_nvfp4, (1, 1, 1), 512, 0, &[
                                Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(qkvg_last),
                                Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr), Arg::P(0),
                                Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(layer_splits as i32),
                            ])?;
                            rec(&mut ei)?; // 3: attn_merge_q
                            Self::launch_nvfp4_linear_from(rs, lw.o_proj.as_nvfp4(), rs.s.x_u8.ptr, rs.s.x_sf.ptr, 0, rs.s.partial_h.ptr, 1, false)?;
                        }
                        WeightKind::Gguf => {
                            rs.gpu.launch(rs.k.attn_merge_gate_bf16, (1, 1, 1), 512, 0, &[
                                Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(qkvg_last),
                                Arg::P(rs.s.x_bf16.ptr),
                                Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(layer_splits as i32),
                            ])?;
                            rec(&mut ei)?; // 3: attn_merge_q
                            Self::launch_linear(rs, &lw.o_proj, rs.s.partial_h.ptr, 1)?;
                        }
                        WeightKind::Fq4 => {
                            rs.gpu.launch(rs.k.attn_merge_gate_quant_i8_g256, (1, 1, 1), 512, 0, &[
                                Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(qkvg_last),
                                Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr),
                                Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(layer_splits as i32),
                            ])?;
                            rec(&mut ei)?; // 3: attn_merge_q
                            Self::launch_linear(rs, &lw.o_proj, rs.s.partial_h.ptr, 1)?;
                        }
                    }
                    rec(&mut ei)?; // 4: o_proj
                    Self::tp2_allreduce_postnorm_fused_at(
                        rs, ex, h_last, lw.post_attn_norm.ptr, lw.pre_ffn_norm.ptr, 1, h,
                        cfg.post_norm_eps, cfg.rms_norm_eps, l * 2, flag_val, 1, Projection::Local, false,
                    )?;
                    rec(&mut ei)?; // 5: tp2_attn_fused
                    match wkind {
                        WeightKind::Nvfp4 => {
                            Self::launch_nvfp4_linear_from(rs, lw.mlp_gu.as_nvfp4(), rs.s.x_u8.ptr, rs.s.x_sf.ptr, 0, rs.s.mlp_gu.ptr, 1, false)?;
                            rec(&mut ei)?; // 6: mlp_gu
                            rs.gpu.launch(rs.k.swiglu_quant_nvfp4, (1, 1, 1), 512, 0, &[
                                Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr),
                                Arg::P(0), Arg::I(i_loc as i32),
                            ])?;
                            rec(&mut ei)?; // 7: swiglu
                            Self::launch_nvfp4_linear_from(rs, lw.mlp_dn.as_nvfp4(), rs.s.x_u8.ptr, rs.s.x_sf.ptr, 0, rs.s.partial_h.ptr, 1, false)?;
                        }
                        WeightKind::Gguf => {
                            Self::launch_linear(rs, &lw.mlp_gu, rs.s.mlp_gu.ptr, 1)?;
                            rec(&mut ei)?; // 6: mlp_gu
                            rs.gpu.launch(rs.k.swiglu_bf16, (1, 1, 1), 512, 0, &[
                                Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_bf16.ptr), Arg::I(i_loc as i32),
                            ])?;
                            rec(&mut ei)?; // 7: swiglu
                            Self::launch_linear(rs, &lw.mlp_dn, rs.s.partial_h.ptr, 1)?;
                        }
                        WeightKind::Fq4 => {
                            Self::launch_linear(rs, &lw.mlp_gu, rs.s.mlp_gu.ptr, 1)?;
                            rec(&mut ei)?; // 6: mlp_gu
                            rs.gpu.launch(rs.k.swiglu_quant_i8_g256, (1, 1, 1), 512, 0, &[
                                Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr),
                                Arg::P(rs.s.x_gsum.ptr), Arg::I(i_loc as i32),
                            ])?;
                            rec(&mut ei)?; // 7: swiglu
                            Self::launch_linear(rs, &lw.mlp_dn, rs.s.partial_h.ptr, 1)?;
                        }
                    }
                    rec(&mut ei)?; // 8: mlp_dn
                    Self::tp2_allreduce_postnorm_fused_at(
                        rs, ex, h_last, lw.post_ffn_norm.ptr, rs.w.final_norm.ptr, 1, h,
                        cfg.post_norm_eps, cfg.rms_norm_eps, l * 2 + 1, flag_val, 1, Projection::Local, false,
                    )?;
                    rec(&mut ei)?; // 9: tp2_mlp_fused
                    break;
                }
                static USE_TREE4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let use_tree4 = *USE_TREE4.get_or_init(|| {
                    std::env::var("MGX_ATTN_TREE4").ok().as_deref() != Some("0")
                });
                if use_tree4 && m >= 16 {
                    rs.gpu.launch(rs.k.attn_gqa16_tc_tree4, (n_kv as u32, (m as u32).div_ceil(4), layer_splits as u32), 128, 0, &[
                        Arg::P(rs.s.q_rot.ptr), Arg::P(kc), Arg::P(vc), Arg::P(ks), Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.pos_dev.ptr),
                        Arg::P(0), Arg::P(0),
                        Arg::I(m as i32), Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32), Arg::I(is_sliding as i32), Arg::F(scale),
                    ])?;
                } else if m >= 32 && layer_splits == 1 {
                    rs.gpu.launch(rs.k.attn_gqa16_tc_prefill2, (n_kv as u32, (m as u32).div_ceil(2), 1), 64, 0, &[
                        Arg::P(rs.s.q_rot.ptr), Arg::P(kc), Arg::P(vc), Arg::P(ks), Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.pos_dev.ptr),
                        Arg::I(m as i32), Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32), Arg::I(is_sliding as i32), Arg::F(scale),
                    ])?;
                } else {
                    rs.gpu.launch(rs.k.attn_gqa16_tc_stage1, (n_kv as u32, m as u32, layer_splits as u32), 128, 0, &[
                        Arg::P(rs.s.q_rot.ptr), Arg::P(kc), Arg::P(vc), Arg::P(ks), Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.pos_dev.ptr),
                        Arg::P(0), Arg::P(0),
                        Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32), Arg::I(is_sliding as i32), Arg::F(scale),
                    ])?;
                }
                rec(&mut ei)?; // 2: attn_s1
                match wkind {
                    WeightKind::Nvfp4 => {
                        rs.gpu.launch(rs.k.attn_merge_gate_quant_nvfp4, (m as u32, 1, 1), 512, 0, &[
                            Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.qkvg.ptr),
                            Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr), Arg::P(bf16_ptr),
                            Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(layer_splits as i32),
                        ])?;
                    }
                    WeightKind::Gguf => {
                        rs.gpu.launch(rs.k.attn_merge_gate_bf16, (m as u32, 1, 1), 512, 0, &[
                            Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.qkvg.ptr),
                            Arg::P(rs.s.x_bf16.ptr),
                            Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(layer_splits as i32),
                        ])?;
                    }
                    WeightKind::Fq4 => {
                        rs.gpu.launch(rs.k.attn_merge_gate_quant_i8_g256, (m as u32, 1, 1), 512, 0, &[
                            Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.qkvg.ptr),
                            Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr),
                            Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(layer_splits as i32),
                        ])?;
                    }
                }
                rec(&mut ei)?; // 3: attn_merge_q
                let output = Self::launch_tp_projection(rs, &lw.o_proj, m, ex, attn_wc_mode, l * 2, flag_val, true)?;
                rec(&mut ei)?; // 4: o_proj
                Self::tp2_allreduce_postnorm_fused(
                    rs, ex, lw.post_attn_norm.ptr, lw.pre_ffn_norm.ptr, m, h,
                    cfg.post_norm_eps, cfg.rms_norm_eps, l * 2, flag_val, attn_wc_mode, output, false,
                )?;
                rec(&mut ei)?; // 5: tp2_attn_fused
                Self::launch_linear(rs, &lw.mlp_gu, rs.s.mlp_gu.ptr, m)?;
                rec(&mut ei)?; // 6: mlp_gu
                match wkind {
                    WeightKind::Nvfp4 => {
                        rs.gpu.launch(rs.k.swiglu_quant_nvfp4, (m as u32, 1, 1), 512, 0, &[
                            Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr),
                            Arg::P(bf16_ptr), Arg::I(i_loc as i32),
                        ])?;
                    }
                    WeightKind::Gguf => {
                        rs.gpu.launch(rs.k.swiglu_bf16, (m as u32, 1, 1), 512, 0, &[
                            Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_bf16.ptr), Arg::I(i_loc as i32),
                        ])?;
                    }
                    WeightKind::Fq4 => {
                        rs.gpu.launch(rs.k.swiglu_quant_i8_g256, (m as u32, 1, 1), 512, 0, &[
                            Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr),
                            Arg::P(rs.s.x_gsum.ptr), Arg::I(i_loc as i32),
                        ])?;
                    }
                }
                rec(&mut ei)?; // 7: swiglu
                let output = Self::launch_tp_projection(rs, &lw.mlp_dn, m, ex, mlp_wc_mode, l * 2 + 1, flag_val, true)?;
                rec(&mut ei)?; // 8: mlp_dn
                let (next_norm_ptr, quant_last_only) = if l + 1 < n_layers {
                    (rs.w.layers[l + 1].input_norm.ptr, false)
                } else {
                    (rs.w.final_norm.ptr, m > 32)
                };
                Self::tp2_allreduce_postnorm_fused(
                    rs, ex, lw.post_ffn_norm.ptr, next_norm_ptr, m, h,
                    cfg.post_norm_eps, cfg.rms_norm_eps, l * 2 + 1, flag_val, mlp_wc_mode, output, quant_last_only,
                )?;
                rec(&mut ei)?; // 9: tp2_mlp_fused
            }
            let lm_m = if m <= 32 { m } else { 1 };
            if let QuantMatrix::Gguf(gm) = &rs.w.lm_head {
                let seg = &gm.segs[0];
                let ks = rs.k.ggml_lm.get(&seg.ggml_type)
                    .ok_or_else(|| anyhow::anyhow!("unsupported GGML lm_head type {}", seg.ggml_type))?;
                if lm_m <= 4 {
                    rs.gpu.launch(ks.f32_gemv, ((seg.n as u32).div_ceil(8), lm_m as u32, 1), 128, 0, &[
                        Arg::P(seg.data.ptr), Arg::P(rs.s.x_bf16.ptr), Arg::P(rs.s.logits.ptr),
                        Arg::I(seg.n as i32), Arg::I(seg.k as i32),
                        Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                    ])?;
                    rec(&mut ei)?;
                    rs.gpu.launch(rs.k.topk64_stage1, (64, lm_m as u32, 1), 256, 0, &[
                        Arg::P(rs.s.logits.ptr), Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::I(seg.n as i32), Arg::I(rs.w.vocab_offset as i32),
                    ])?;
                    rs.gpu.launch(rs.k.topk64_stage2, (lm_m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                        Arg::I(64 * 16), Arg::I(TOPK_EXCHANGE as i32),
                    ])?;
                } else {
                    let lm_ctas = rs.gpu.lm_head_ctas();
                    let kern = if lm_m > 16 { ks.m32_topk } else { ks.m16_topk };
                    rs.gpu.launch(kern, (lm_ctas as u32, 1, 1), 128, 0, &[
                        Arg::P(seg.data.ptr), Arg::P(rs.s.x_bf16.ptr),
                        Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::I(lm_m as i32), Arg::I(seg.n as i32), Arg::I(seg.k as i32),
                        Arg::I(rs.w.vocab_offset as i32), Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                    ])?;
                    rec(&mut ei)?;
                    rs.gpu.launch(rs.k.topk64_stage2, (lm_m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                        Arg::I((lm_ctas * 4) as i32), Arg::I(TOPK_EXCHANGE as i32),
                    ])?;
                }
            } else if let QuantMatrix::Nvfp4(nv) = &rs.w.lm_head {
                if lm_m <= 4 {
                    rs.gpu.launch(rs.k.lm_head_nvfp4_f32, ((nv.n as u32).div_ceil(8), lm_m as u32, 1), 128, 0, &[
                        Arg::P(nv.w_u8.ptr), Arg::P(nv.w_sf_tm.ptr), Arg::P(nv.tile_gscale.ptr),
                        Arg::P(rs.s.x_bf16.ptr), Arg::P(rs.s.logits.ptr),
                        Arg::I(nv.n as i32), Arg::I(nv.k as i32),
                        Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                    ])?;
                    rec(&mut ei)?;
                    rs.gpu.launch(rs.k.topk64_stage1, (64, lm_m as u32, 1), 256, 0, &[
                        Arg::P(rs.s.logits.ptr), Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::I(nv.n as i32), Arg::I(rs.w.vocab_offset as i32),
                    ])?;
                    rs.gpu.launch(rs.k.topk64_stage2, (lm_m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                        Arg::I(64 * 16), Arg::I(TOPK_EXCHANGE as i32),
                    ])?;
                } else if lm_m <= 16 && rs.w.q2_head.is_some() {
                    let q2 = rs.w.q2_head.as_ref().unwrap();
                    rs.gpu.launch(rs.k.q2_prep_nvfp4_to_i8_gsum32, (lm_m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr),
                        Arg::P(rs.s.xq.ptr), Arg::P(rs.s.q2_gsum32.ptr), Arg::I(q2.k as i32),
                    ])?;
                    rs.gpu.launch(rs.k.lm_head_q2_screen_i8_mma, (Q2_SCREEN_CTAS as u32, 1, 1), 128, 0, &[
                        Arg::P(q2.data.ptr), Arg::P(q2.scale.ptr), Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.q2_gsum32.ptr), Arg::P(rs.s.q2_cand_val.ptr), Arg::P(rs.s.q2_cand_id.ptr),
                        Arg::I(lm_m as i32), Arg::I(q2.n as i32), Arg::I(q2.k as i32),
                    ])?;
                    rec(&mut ei)?;
                    rs.gpu.launch(rs.k.lm_head_nvfp4_rescore_top128, (lm_m as u32, 1, 1), 256, 0, &[
                        Arg::P(nv.w_u8.ptr), Arg::P(nv.w_sf_tm.ptr), Arg::P(nv.tile_gscale.ptr),
                        Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr),
                        Arg::P(rs.s.q2_cand_val.ptr), Arg::P(rs.s.q2_cand_id.ptr),
                        Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                        Arg::I((Q2_SCREEN_CTAS * 2) as i32), Arg::I(nv.n as i32), Arg::I(nv.k as i32),
                        Arg::I(rs.w.vocab_offset as i32), Arg::I(TOPK_EXCHANGE as i32),
                        Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                    ])?;
                } else {
                    let lm_ctas = rs.gpu.lm_head_ctas();
                    let kern = if lm_m > 16 { rs.k.lm_head_nvfp4_mma_bm32_bn64_topk } else { rs.k.lm_head_nvfp4_mma_bn64_topk };
                    rs.gpu.launch(kern, (lm_ctas as u32, 1, 1), 128, 0, &[
                        Arg::P(nv.w_u8.ptr), Arg::P(nv.w_sf_tm.ptr), Arg::P(nv.tile_gscale.ptr),
                        Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr),
                        Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::I(lm_m as i32), Arg::I(nv.n as i32), Arg::I(nv.k as i32),
                        Arg::I(rs.w.vocab_offset as i32), Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                    ])?;
                    rec(&mut ei)?;
                    rs.gpu.launch(rs.k.topk64_stage2, (lm_m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                        Arg::I((lm_ctas * 4) as i32), Arg::I(TOPK_EXCHANGE as i32),
                    ])?;
                }
            } else if let Some(q2) = &rs.w.q2_head {
                let lm_fq = rs.w.lm_head.as_fq4();
                rs.gpu.launch(rs.k.q2_prep_x_gsum32, (lm_m as u32, 1, 1), 256, 0, &[
                    Arg::P(rs.s.xq.ptr), Arg::P(rs.s.q2_gsum32.ptr), Arg::I(q2.k as i32),
                ])?;
                rs.gpu.launch(rs.k.lm_head_q2_screen_i8_mma, (Q2_SCREEN_CTAS as u32, 1, 1), 128, 0, &[
                    Arg::P(q2.data.ptr), Arg::P(q2.scale.ptr), Arg::P(rs.s.xq.ptr),
                    Arg::P(rs.s.q2_gsum32.ptr), Arg::P(rs.s.q2_cand_val.ptr), Arg::P(rs.s.q2_cand_id.ptr),
                    Arg::I(lm_m as i32), Arg::I(q2.n as i32), Arg::I(q2.k as i32),
                ])?;
                rec(&mut ei)?;
                rs.gpu.launch(rs.k.lm_head_fq4_rescore_top128, (lm_m as u32, 1, 1), 256, 0, &[
                    Arg::P(lm_fq.qw.ptr), Arg::P(lm_fq.sc_off.ptr), Arg::P(rs.s.xq.ptr),
                    Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr),
                    Arg::P(rs.s.q2_cand_val.ptr), Arg::P(rs.s.q2_cand_id.ptr),
                    Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                    Arg::I((Q2_SCREEN_CTAS * 2) as i32), Arg::I(lm_fq.k as i32),
                    Arg::I(rs.w.vocab_offset as i32), Arg::I(TOPK_EXCHANGE as i32),
                    Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                ])?;
            } else if lm_m <= 4 {
                let lm_fq = rs.w.lm_head.as_fq4();
                rs.gpu.launch(rs.k.lm_head_fq4_i8_f32, ((lm_fq.n as u32).div_ceil(8), lm_m as u32, 1), 128, 0, &[
                    Arg::P(lm_fq.qw.ptr), Arg::P(lm_fq.sc_off.ptr), Arg::P(rs.s.xq.ptr),
                    Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr), Arg::P(rs.s.logits.ptr),
                    Arg::I(lm_fq.n as i32), Arg::I(lm_fq.k as i32),
                    Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                ])?;
                rec(&mut ei)?;
                rs.gpu.launch(rs.k.topk64_stage1, (64, lm_m as u32, 1), 256, 0, &[
                    Arg::P(rs.s.logits.ptr), Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                    Arg::I(lm_fq.n as i32), Arg::I(rs.w.vocab_offset as i32),
                ])?;
                rs.gpu.launch(rs.k.topk64_stage2, (lm_m as u32, 1, 1), 256, 0, &[
                    Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                    Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                    Arg::I(64 * 16), Arg::I(TOPK_EXCHANGE as i32),
                ])?;
            } else {
                let lm_fq = rs.w.lm_head.as_fq4();
                let lm_ctas = rs.gpu.lm_head_ctas();
                let kern = if lm_m > 16 { rs.k.lm_head_fq4_i8_mma_bm32_bn64_topk } else { rs.k.lm_head_fq4_i8_mma_bn64_topk };
                rs.gpu.launch(kern, (lm_ctas as u32, 1, 1), 128, 0, &[
                    Arg::P(lm_fq.qw.ptr), Arg::P(lm_fq.sc_off_gm.ptr),
                    Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr),
                    Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                    Arg::I(lm_m as i32), Arg::I(lm_fq.n as i32), Arg::I(lm_fq.k as i32),
                    Arg::I(rs.w.vocab_offset as i32), Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                ])?;
                rec(&mut ei)?;
                rs.gpu.launch(rs.k.topk64_stage2, (lm_m as u32, 1, 1), 256, 0, &[
                    Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                    Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                    Arg::I((lm_ctas * 4) as i32), Arg::I(TOPK_EXCHANGE as i32),
                ])?;
            }
            if let Some(ex) = ex {
                rs.gpu.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_LM_HEAD), flag_val)?;
            }
            rec(&mut ei)?;
            Ok(())
        };

        if self.ranks.len() == 2 {
            let (r0, r1) = self.ranks.split_at_mut(1);
            let rs0 = &mut r0[0];
            let rs1 = &mut r1[0];
            let ev_ref = &evs;
            std::thread::scope(|s| -> Result<()> {
                let h1 = s.spawn(move || {
                    rs1.gpu.force_bind();
                    Self::enqueue_rank_step(rs1, cfg, ex, None, m, n_splits, true, false, false, flag_val, 0, false)
                });
                rs0.gpu.force_bind();
                run_r0(rs0, ev_ref)?;
                h1.join().unwrap()?;
                Ok(())
            })?;
        } else {
            run_r0(&self.ranks[0], &evs)?;
        }
        self.ranks[0].gpu.sync()?;

        let names = [
            "qkvg", "qk_rope", "attn_s1", "attn_merge_q",
            "o_proj", "tp2_attn_fused", "mlp_gu", "swiglu", "mlp_dn", "tp2_mlp_fused",
        ];
        let mut sums = [0.0f32; 10];
        let mut swa_s1 = 0.0f32;
        let mut glob_s1 = 0.0f32;
        let emb_ms = self.ranks[0].gpu.elapsed_ms(evs[0], evs[1])?;
        for l in 0..n_layers {
            let base = 1 + l * 10;
            for j in 0..10 {
                let dt = self.ranks[0].gpu.elapsed_ms(evs[base + j], evs[base + j + 1])?;
                sums[j] += dt;
                if j == 2 {
                    if self.cfg.is_sliding(l) { swa_s1 += dt; } else { glob_s1 += dt; }
                }
            }
        }
        let end_l = 1 + n_layers * 10;
        let lm_ms = self.ranks[0].gpu.elapsed_ms(evs[end_l], evs[end_l + 1])?;
        let tk_ms = self.ranks[0].gpu.elapsed_ms(evs[end_l + 1], evs[end_l + 2])?;
        let tot_ms = self.ranks[0].gpu.elapsed_ms(evs[0], evs[end_l + 2])?;
        for e in evs {
            self.ranks[0].gpu.destroy_event(e);
        }

        let mut out = vec![("emb_norm_in0".to_string(), emb_ms)];
        for (j, name) in names.iter().enumerate() {
            out.push(((*name).to_string(), sums[j]));
        }
        out.push(("  (attn_s1_swa39)".to_string(), swa_s1));
        out.push(("  (attn_s1_glob13)".to_string(), glob_s1));
        out.push(("lm_head".to_string(), lm_ms));
        out.push(("topk_sync".to_string(), tk_ms));
        out.push(("TOTAL".to_string(), tot_ms));
        Ok(out)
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

    pub fn prefill_multimodal_with_dflash(
        &mut self,
        tokens: &[u32],
        img_spans: &[(usize, std::sync::Arc<mgx_core::vision::EncodedImage>)],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let start_pos = self.pos;
        self.prefill_multimodal_slot_with_dflash(0, start_pos, tokens, img_spans)
    }

    pub fn prefill_multimodal_slot_with_dflash(
        &mut self,
        slot: usize,
        start_pos: usize,
        tokens: &[u32],
        img_spans: &[(usize, std::sync::Arc<mgx_core::vision::EncodedImage>)],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        if img_spans.is_empty() {
            return self.prefill_slot_with_dflash(slot, start_pos, tokens);
        }
        assert!(!tokens.is_empty());
        anyhow::ensure!(slot < self.batch_slots());
        let end = start_pos + tokens.len();
        let max_lim = if slot == 0 { self.max_ctx } else { self.slot_max_ctx() };
        if end > max_lim {
            bail!("slot {slot} multimodal context overflow: {start_pos} + {} > {max_lim}", tokens.len());
        }
        let keep_from = end.saturating_sub(2048);
        let mut cur_pos = start_pos;
        let mut out = Vec::new();
        let mut remaining = tokens;
        while !remaining.is_empty() {
            let len = remaining.len().min(MAX_CHUNK_M);
            let (chunk, rest) = remaining.split_at(len);
            remaining = rest;
            let last = cur_pos + chunk.len() == end;
            let taps = self.dflash.is_some() && cur_pos + chunk.len() > keep_from;
            out = self.forward_chunk_impl_at_mm(chunk, cur_pos, last, false, slot, false, None, img_spans)?;
            if taps {
                self.commit_dflash_context_slot(chunk.len(), cur_pos, slot)?;
            }
            cur_pos += chunk.len();
        }
        if slot == 0 {
            self.pos = end;
        }
        Ok(out)
    }
}
