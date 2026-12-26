//! Native Dual-GPU DFlash-2 Block-16 Speculative Drafter for `Muse-Glimmer-1.5-30B`.
//!
//! Wave-1B Upgrades:
//! - SM86 FP16 Tensor-Core Split-KV Bidirectional Attention (`4 Q heads x 4 tokens = 16 Q rows/CTA`)
//!   + Fused Split-Merge & Dynamic INT8 Quant (eliminates 64x redundant KV reads & 5 quant launches)
//! - 2-GPU Split Basalt 2-Bit Q2 LM-Head Proxy (`m16n8k32.u8.s8`) + Exact FRAC_Q4_G256 Top-128 Rescore
//!   (runs GPU0 `lm_head_lo` + `sel_hproj` in parallel with GPU1 `lm_head_hi`, freeing 336 MB on GPU0!)
//! - Speculative Overlapped `commit_context` on GPU0 `side` stream inside `M=16` verify CUDA Graph
//!   (fires right after Layer 49 tap capture, hiding `fc` + 5-layer context K/V behind target layers 49-51 + lm_head!)
//! - Static pre-uploaded MASK embedding (13 KB single-anchor upload vs 213 KB)
//! - In-graph async D2H of `cand_i[15, 16]` + full bilinear `scores[15, 16, 16]` lattice for exact
//!   Markov walk, Verify-16 Tree, and Zero Entropy Speculation (ZE / MZE)!

use anyhow::{bail, Result};
use mgx_core::{DType, GgufFile, HostEmbedTable, MgxFile};
use serde::Deserialize;

use crate::gpu::{Arg, Buf, Event, Gpu, GraphExec, HostBuf, Kernel};
use crate::handoff::{
    Tp2Exchange, DF_NVFP4_SF_OFFSET, SLOT_SC_OFFSET, SYNC_SLOT_DF_MLP, SYNC_SLOT_DF_TOPK, SYNC_SLOT_DF_XQ,
};
use crate::model::{MAX_CHUNK_M, SWA_RING_CAP};
use crate::weights::{
    load_bf16_buf_gguf, load_f32_as_bf16_buf_gguf, load_f32_buf, load_f32_buf_gguf,
    quantize_bf16_to_fq4, quantize_bf16_to_nvfp4, repack_fq4_slice, repack_nvfp4_slice, upload_fq4,
    upload_nvfp4, Q2LmHead, QuantMatrix, Q2_SCREEN_CTAS,
};

pub const DFLASH_BLOCK_SIZE: usize = 16;
pub const DFLASH_NUM_SLOTS: usize = 15;
pub const DFLASH_TOP_K: usize = 16;
pub const DFLASH_MASK_TOKEN_ID: u32 = 201818;
pub const DFLASH_TAPS: [usize; 5] = [1, 13, 25, 37, 49];
pub const DFLASH_ATTN_SPLITS: usize = 4;

#[derive(Debug, Clone, Deserialize)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub sliding_window: usize,
}

#[derive(Debug, Clone)]
pub struct DraftBlockResult {
    pub draft_ids: [u32; DFLASH_NUM_SLOTS],
    pub cand_ids: [[u32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS],
    pub q_probs: [[f32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS],
    /// Full `[15, 16, 16]` bilinear transition lattice `[slot][pred_idx][cand_idx]`
    /// (for Verify-16 Tree & Stanford Zero Entropy Speculation ZE/MZE!).
    pub scores: [[[f32; DFLASH_TOP_K]; DFLASH_TOP_K]; DFLASH_NUM_SLOTS],
}

/// Pure-CPU <3 us exact Markov walk over `scores[15][16][16]` (matches GPU walk bit-for-bit!).
pub fn selector_markov_walk(
    cand_ids: &[[u32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS],
    scores: &[[[f32; DFLASH_TOP_K]; DFLASH_TOP_K]; DFLASH_NUM_SLOTS],
    temperature: f32,
    uniforms: &[f32; DFLASH_NUM_SLOTS],
) -> ([u32; DFLASH_NUM_SLOTS], [[f32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS]) {
    let greedy = temperature <= 1e-5;
    let mut draft_ids = [0u32; DFLASH_NUM_SLOTS];
    let mut q_probs = [[0.0f32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
    let mut prev_idx = 0usize;
    for e in 0..DFLASH_NUM_SLOTS {
        let p = if e == 0 { 0 } else { prev_idx };
        let row = &scores[e][p];
        let chosen = if greedy {
            let mut best_c = 0usize;
            let mut best_v = row[0];
            for c in 1..DFLASH_TOP_K {
                if row[c] > best_v {
                    best_v = row[c];
                    best_c = c;
                }
            }
            q_probs[e][best_c] = 1.0;
            best_c
        } else {
            let inv_t = 1.0 / temperature;
            let mut mx = f32::NEG_INFINITY;
            for &s in row {
                let v = s * inv_t;
                if v > mx {
                    mx = v;
                }
            }
            let mut sm = 0.0f32;
            for c in 0..DFLASH_TOP_K {
                let ep = (row[c] * inv_t - mx).exp();
                q_probs[e][c] = ep;
                sm += ep;
            }
            let inv_sm = 1.0 / sm.max(1e-12);
            let u = uniforms[e];
            let mut cdf = 0.0f32;
            let mut pick = DFLASH_TOP_K - 1;
            let mut found = false;
            for c in 0..DFLASH_TOP_K {
                q_probs[e][c] *= inv_sm;
                cdf += q_probs[e][c];
                if !found && cdf > u {
                    pick = c;
                    found = true;
                }
            }
            pick
        };
        draft_ids[e] = cand_ids[e][chosen];
        prev_idx = chosen;
    }
    (draft_ids, q_probs)
}

use foldhash::{HashMap, HashMapExt};

pub(crate) const GGML_LM_TYPES: &[(u32, &str)] = &[
    (8, "q8_0"),
    (11, "q3_k"),
    (12, "q4_k"),
    (13, "q5_k"),
    (14, "q6_k"),
    (18, "iq3_xxs"),
    (20, "iq4_nl"),
    (21, "iq3_s"),
    (23, "iq4_xs"),
];

struct DFlashKernels {
    quant_bf16_to_i8_g256: Kernel,
    rmsnorm_quant_i8_g256: Kernel,
    swiglu_quant_i8_g256: Kernel,
    gemv_fq4_i8: Kernel,
    gemm_fq4_i8_mma: Kernel,
    gemm_fq4_i8_mma_bn64: Kernel,
    gemm_fq4_i8_mma_bn64_f32: Kernel,
    gemm_fq4_i8_mma_prefill: Kernel,
    gemm_fq4_i8_mma_prefill64: Kernel,
    lm_head_fq4_i8_mma_bn64_topk: Kernel,
    topk64_stage2: Kernel,
    q2_prep_x_gsum32: Kernel,
    lm_head_q2_screen_i8_mma: Kernel,
    lm_head_fq4_rescore_top128: Kernel,
    tp2_publish_df_xq_wc: Kernel,
    tp2_add_q8_to_bf16_inplace: Kernel,
    dflash_init_block_res: Kernel,
    dflash_rmsnorm_bf16: Kernel,
    dflash_conv_prepare_quant_i8_g256: Kernel,
    dflash_conv_finish_add_rmsnorm: Kernel,
    dflash_ctx_kv_write: Kernel,
    dflash_ctx_kv_write_dyn: Kernel,
    dflash_copy_blk_kv_to_ring: Kernel,
    dflash_block_qk_norm_rope: Kernel,
    dflash_bidir_attn_tc_s1: Kernel,
    dflash_bidir_attn_tc_s1_b: Kernel,
    dflash_attn_merge_quant_i8_g256: Kernel,
    dflash_merge_two_halves_top16: Kernel,
    dflash_selector_scores: Kernel,
    dflash_selector_scores_b: Kernel,
    // Blackwell sm_120a NVFP4 kernels
    quant_bf16_to_nvfp4: Kernel,
    rmsnorm_quant_nvfp4: Kernel,
    swiglu_quant_nvfp4: Kernel,
    gemv_nvfp4_bf16: Kernel,
    gemm_nvfp4_mma_m16_bn64: Kernel,
    gemm_nvfp4_mma_m16_bn64_f32: Kernel,
    gemm_nvfp4_mma_m32_bn64: Kernel,
    gemm_nvfp4_mma_m32_bn64_f32: Kernel,
    gemm_nvfp4_mma_m64_bn64: Kernel,
    lm_head_nvfp4_mma_bn64_topk: Kernel,
    lm_head_nvfp4_mma_bm32_bn64_topk: Kernel,
    lm_head_nvfp4_mma_bm64_bn64_topk: Kernel,
    q2_prep_nvfp4_to_i8_gsum32: Kernel,
    lm_head_nvfp4_rescore_top128: Kernel,
    tp2_publish_df_nvfp4_wc: Kernel,
    dflash_rmsnorm_bf16_nvfp4: Kernel,
    dflash_conv_prepare_quant_nvfp4: Kernel,
    dflash_conv_finish_add_rmsnorm_nvfp4: Kernel,
    dflash_attn_merge_quant_nvfp4: Kernel,
    tp2_publish_bf16_wc: Kernel,
    ggml_lm_m16: HashMap<u32, Kernel>,
}

impl DFlashKernels {
    fn load(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            quant_bf16_to_i8_g256: gpu.kernel("quant_bf16_to_i8_g256")?,
            rmsnorm_quant_i8_g256: gpu.kernel("rmsnorm_quant_i8_g256")?,
            swiglu_quant_i8_g256: gpu.kernel("swiglu_quant_i8_g256")?,
            gemv_fq4_i8: gpu.kernel("gemv_fq4_i8")?,
            gemm_fq4_i8_mma: gpu.kernel("gemm_fq4_i8_mma")?,
            gemm_fq4_i8_mma_bn64: gpu.kernel("gemm_fq4_i8_mma_bn64")?,
            gemm_fq4_i8_mma_bn64_f32: gpu.kernel("gemm_fq4_i8_mma_bn64_f32")?,
            gemm_fq4_i8_mma_prefill: gpu.kernel("gemm_fq4_i8_mma_prefill")?,
            gemm_fq4_i8_mma_prefill64: gpu.kernel("gemm_fq4_i8_mma_prefill64")?,
            lm_head_fq4_i8_mma_bn64_topk: gpu.kernel("lm_head_fq4_i8_mma_bn64_topk")?,
            topk64_stage2: gpu.kernel("topk64_stage2")?,
            q2_prep_x_gsum32: gpu.kernel("q2_prep_x_gsum32")?,
            lm_head_q2_screen_i8_mma: gpu.kernel("lm_head_q2_screen_i8_mma")?,
            lm_head_fq4_rescore_top128: gpu.kernel("lm_head_fq4_rescore_top128")?,
            tp2_publish_df_xq_wc: gpu.kernel("tp2_publish_df_xq_wc")?,
            tp2_add_q8_to_bf16_inplace: gpu.kernel("tp2_add_q8_to_bf16_inplace")?,
            dflash_init_block_res: gpu.kernel("dflash_init_block_res")?,
            dflash_rmsnorm_bf16: gpu.kernel("dflash_rmsnorm_bf16")?,
            dflash_conv_prepare_quant_i8_g256: gpu.kernel("dflash_conv_prepare_quant_i8_g256")?,
            dflash_conv_finish_add_rmsnorm: gpu.kernel("dflash_conv_finish_add_rmsnorm")?,
            dflash_ctx_kv_write: gpu.kernel("dflash_ctx_kv_write")?,
            dflash_ctx_kv_write_dyn: gpu.kernel("dflash_ctx_kv_write_dyn")?,
            dflash_copy_blk_kv_to_ring: gpu.kernel("dflash_copy_blk_kv_to_ring")?,
            dflash_block_qk_norm_rope: gpu.kernel("dflash_block_qk_norm_rope")?,
            dflash_bidir_attn_tc_s1: gpu.kernel("dflash_bidir_attn_tc_s1")?,
            dflash_bidir_attn_tc_s1_b: gpu.kernel("dflash_bidir_attn_tc_s1_b")?,
            dflash_attn_merge_quant_i8_g256: gpu.kernel("dflash_attn_merge_quant_i8_g256")?,
            dflash_merge_two_halves_top16: gpu.kernel("dflash_merge_two_halves_top16")?,
            dflash_selector_scores: gpu.kernel("dflash_selector_scores")?,
            dflash_selector_scores_b: gpu.kernel("dflash_selector_scores_b")?,
            quant_bf16_to_nvfp4: gpu.kernel("quant_bf16_to_nvfp4")?,
            rmsnorm_quant_nvfp4: gpu.kernel("rmsnorm_quant_nvfp4")?,
            swiglu_quant_nvfp4: gpu.kernel("swiglu_quant_nvfp4")?,
            gemv_nvfp4_bf16: gpu.kernel("gemv_nvfp4_bf16")?,
            gemm_nvfp4_mma_m16_bn64: gpu.kernel("gemm_nvfp4_mma_m16_bn64")?,
            gemm_nvfp4_mma_m16_bn64_f32: gpu.kernel("gemm_nvfp4_mma_m16_bn64_f32")?,
            gemm_nvfp4_mma_m32_bn64: gpu.kernel("gemm_nvfp4_mma_m32_bn64")?,
            gemm_nvfp4_mma_m32_bn64_f32: gpu.kernel("gemm_nvfp4_mma_m32_bn64_f32")?,
            gemm_nvfp4_mma_m64_bn64: gpu.kernel("gemm_nvfp4_mma_m64_bn64")?,
            lm_head_nvfp4_mma_bn64_topk: gpu.kernel("lm_head_nvfp4_mma_bn64_topk")?,
            lm_head_nvfp4_mma_bm32_bn64_topk: gpu.kernel("lm_head_nvfp4_mma_bm32_bn64_topk")?,
            lm_head_nvfp4_mma_bm64_bn64_topk: gpu.kernel("lm_head_nvfp4_mma_bm64_bn64_topk")?,
            q2_prep_nvfp4_to_i8_gsum32: gpu.kernel("q2_prep_nvfp4_to_i8_gsum32")?,
            lm_head_nvfp4_rescore_top128: gpu.kernel("lm_head_nvfp4_rescore_top128")?,
            tp2_publish_df_nvfp4_wc: gpu.kernel("tp2_publish_df_nvfp4_wc")?,
            dflash_rmsnorm_bf16_nvfp4: gpu.kernel("dflash_rmsnorm_bf16_nvfp4")?,
            dflash_conv_prepare_quant_nvfp4: gpu.kernel("dflash_conv_prepare_quant_nvfp4")?,
            dflash_conv_finish_add_rmsnorm_nvfp4: gpu.kernel("dflash_conv_finish_add_rmsnorm_nvfp4")?,
            dflash_attn_merge_quant_nvfp4: gpu.kernel("dflash_attn_merge_quant_nvfp4")?,
            tp2_publish_bf16_wc: gpu.kernel("tp2_publish_bf16_wc")?,
            ggml_lm_m16: {
                let mut m = HashMap::new();
                for &(tid, sfx) in GGML_LM_TYPES {
                    let k = gpu.kernel(&format!("lm_head_ggml_m16_topk_{sfx}"))?;
                    gpu.set_smem_carveout(k, 75);
                    m.insert(tid, k);
                }
                m
            },
        })
    }
}

struct DFlashG1Kernels {
    tp2_pull_df_xq_to_vram: Kernel,
    gemm_fq4_i8_mma_bn64: Kernel,
    gemm_fq4_i8_mma_bn64_q8: Kernel,
    swiglu_quant_i8_g256: Kernel,
    q2_prep_x_gsum32: Kernel,
    lm_head_q2_screen_i8_mma: Kernel,
    lm_head_fq4_rescore_top128: Kernel,
    lm_head_fq4_i8_mma_bn64_topk: Kernel,
    topk64_stage2: Kernel,
    // Blackwell sm_120a NVFP4 kernels
    tp2_pull_df_nvfp4_to_vram: Kernel,
    tp2_publish_q8_wc: Kernel,
    gemm_nvfp4_mma_m16_bn64: Kernel,
    gemm_nvfp4_mma_m16_bn64_q8: Kernel,
    gemm_nvfp4_mma_m32_bn64: Kernel,
    gemm_nvfp4_mma_m32_bn64_q8: Kernel,
    gemm_nvfp4_mma_m64_bn64: Kernel,
    swiglu_quant_nvfp4: Kernel,
    lm_head_nvfp4_mma_bn64_topk: Kernel,
    lm_head_nvfp4_mma_bm32_bn64_topk: Kernel,
    lm_head_nvfp4_mma_bm64_bn64_topk: Kernel,
    q2_prep_nvfp4_to_i8_gsum32: Kernel,
    lm_head_nvfp4_rescore_top128: Kernel,
    tp2_pull_bf16_to_vram: Kernel,
    ggml_lm_m16: HashMap<u32, Kernel>,
}

impl DFlashG1Kernels {
    fn load(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            tp2_pull_df_xq_to_vram: gpu.kernel("tp2_pull_df_xq_to_vram")?,
            gemm_fq4_i8_mma_bn64: gpu.kernel("gemm_fq4_i8_mma_bn64")?,
            gemm_fq4_i8_mma_bn64_q8: gpu.kernel("gemm_fq4_i8_mma_bn64_q8")?,
            swiglu_quant_i8_g256: gpu.kernel("swiglu_quant_i8_g256")?,
            q2_prep_x_gsum32: gpu.kernel("q2_prep_x_gsum32")?,
            lm_head_q2_screen_i8_mma: gpu.kernel("lm_head_q2_screen_i8_mma")?,
            lm_head_fq4_rescore_top128: gpu.kernel("lm_head_fq4_rescore_top128")?,
            lm_head_fq4_i8_mma_bn64_topk: gpu.kernel("lm_head_fq4_i8_mma_bn64_topk")?,
            topk64_stage2: gpu.kernel("topk64_stage2")?,
            tp2_pull_df_nvfp4_to_vram: gpu.kernel("tp2_pull_df_nvfp4_to_vram")?,
            tp2_publish_q8_wc: gpu.kernel("tp2_publish_q8_wc")?,
            gemm_nvfp4_mma_m16_bn64: gpu.kernel("gemm_nvfp4_mma_m16_bn64")?,
            gemm_nvfp4_mma_m16_bn64_q8: gpu.kernel("gemm_nvfp4_mma_m16_bn64_q8")?,
            gemm_nvfp4_mma_m32_bn64: gpu.kernel("gemm_nvfp4_mma_m32_bn64")?,
            gemm_nvfp4_mma_m32_bn64_q8: gpu.kernel("gemm_nvfp4_mma_m32_bn64_q8")?,
            gemm_nvfp4_mma_m64_bn64: gpu.kernel("gemm_nvfp4_mma_m64_bn64")?,
            swiglu_quant_nvfp4: gpu.kernel("swiglu_quant_nvfp4")?,
            lm_head_nvfp4_mma_bn64_topk: gpu.kernel("lm_head_nvfp4_mma_bn64_topk")?,
            lm_head_nvfp4_mma_bm32_bn64_topk: gpu.kernel("lm_head_nvfp4_mma_bm32_bn64_topk")?,
            lm_head_nvfp4_mma_bm64_bn64_topk: gpu.kernel("lm_head_nvfp4_mma_bm64_bn64_topk")?,
            q2_prep_nvfp4_to_i8_gsum32: gpu.kernel("q2_prep_nvfp4_to_i8_gsum32")?,
            lm_head_nvfp4_rescore_top128: gpu.kernel("lm_head_nvfp4_rescore_top128")?,
            tp2_pull_bf16_to_vram: gpu.kernel("tp2_pull_bf16_to_vram")?,
            ggml_lm_m16: {
                let mut m = HashMap::new();
                for &(tid, sfx) in GGML_LM_TYPES {
                    let k = gpu.kernel(&format!("lm_head_ggml_m16_topk_{sfx}"))?;
                    gpu.set_smem_carveout(k, 75);
                    m.insert(tid, k);
                }
                m
            },
        })
    }
}

struct DFlashLayer {
    in_norm: Buf,
    post_norm: Buf,
    q_norm: Buf,
    k_norm: Buf,
    attn_base: Buf,  // [2, 2, H] bf16
    attn_kproj: Option<Buf>,          // [1664, H] bf16 (fallback when MGX_DF_KPROJ_FQ4=0)
    attn_kproj_q: Option<QuantMatrix>, // [1664, H] FQ4 or NVFP4 (4x smaller & faster!)
    mlp_base: Buf,   // [2, 2, H] bf16
    mlp_kproj: Option<Buf>,           // [1664, H] bf16
    mlp_kproj_q: Option<QuantMatrix>, // [1664, H] FQ4 or NVFP4
    qkv_proj: QuantMatrix,
    kv_sc_off_gm: Option<Buf>, // [H/256, 2*KV] half2 group-major slice for FQ4 context K/V commit
    kv_w_sf_tm: Option<Buf>,   // [H/256, 2*KV, 16] u8 K-tile-major slice for NVFP4 context K/V commit
    o_proj: QuantMatrix,
    mlp_gu: QuantMatrix,
    peer_gu: Option<QuantMatrix>,
    mlp_dn: QuantMatrix,
    peer_dn: Option<QuantMatrix>,
    k_ring: Buf, // [SWA_RING_CAP, 8, 128] fp16
    v_ring: Buf, // [SWA_RING_CAP, 8, 128] fp16
    k_blk: Buf,  // [16, 8, 128] fp16 (per-layer so Block-1 K/V persists for chained Block-2!)
    v_blk: Buf,  // [16, 8, 128] fp16
}

enum SelectorBuf {
    Device(Buf),
    Host(HostBuf),
}

impl SelectorBuf {
    fn dev_ptr(&self) -> u64 {
        match self {
            SelectorBuf::Device(b) => b.ptr,
            SelectorBuf::Host(h) => h.dev_ptr,
        }
    }

    fn vram_bytes(&self) -> usize {
        match self {
            SelectorBuf::Device(b) => b.bytes,
            SelectorBuf::Host(_) => 0,
        }
    }
}

fn load_selector_mgx(gpu: &Gpu, mgx: &MgxFile, name: &str, pin_host: bool) -> Result<SelectorBuf> {
    let (meta, raw) = mgx.tensor(name)?;
    if meta.dtype != DType::BF16 {
        bail!("{name}: expected BF16, got {:?}", meta.dtype);
    }
    if pin_host {
        let mut hb = HostBuf::new(raw.len(), false)?;
        hb.as_mut_slice::<u8>()[..raw.len()].copy_from_slice(raw);
        Ok(SelectorBuf::Host(hb))
    } else {
        Ok(SelectorBuf::Device(gpu.upload(raw)?))
    }
}

fn load_selector_gguf(gpu: &Gpu, gf: &GgufFile, name: &str, pin_host: bool) -> Result<SelectorBuf> {
    let (meta, raw) = gf.tensor(name)?;
    if meta.ggml_type != 30 {
        bail!("{name}: expected BF16(30), got type {}", meta.ggml_type);
    }
    if pin_host {
        let mut hb = HostBuf::new(raw.len(), false)?;
        hb.as_mut_slice::<u8>()[..raw.len()].copy_from_slice(raw);
        Ok(SelectorBuf::Host(hb))
    } else {
        Ok(SelectorBuf::Device(gpu.upload(raw)?))
    }
}

pub struct DFlash2Engine {
    pub cfg: DFlash2Config,
    pub vram_bytes: usize,
    pub is_nvfp4: bool,
    pub batch_slots: usize,
    pub ring_slot_bytes: usize,
    k: DFlashKernels,
    k_g1: Option<DFlashG1Kernels>,
    fc: QuantMatrix,
    hidden_norm: Buf,
    norm: Buf,
    sel_hproj: Buf,         // [256, H] bf16
    sel_pred: SelectorBuf,  // [V, 256] bf16 (pinned host by default -> -103 MB GPU0 VRAM!)
    sel_succ: SelectorBuf,  // [V, 256] bf16 (pinned host by default -> -103 MB GPU0 VRAM!)
    layers: Vec<DFlashLayer>,
    // Pre-uploaded MASK embedding + single-anchor device buffer (13 KB H2D/step!)
    mask_emb_dev: Buf,
    anchor_emb_dev: Buf,
    host_anchor_emb: HostBuf,
    // Events for speculative overlapped commit_context inside GPU0 M=16 verify graph!
    pub ev_taps_ready: Event,
    pub ev_ctx_done: Event,
    // Separate scratch for context commit (100% disjoint from draft block buffers!)
    ctx_xq: Buf,
    ctx_x_scale: Buf,
    ctx_x_gsum: Buf,
    ctx_x_u8: Buf,
    ctx_x_sf: Buf,
    ctx_x_bf16: Buf,
    ctx_h: Buf,
    ctx_kv: Buf,
    // Scratch buffers for 16-token draft block on GPU0
    pos_dev: Buf,
    anchor_dev: Buf,
    xq: Buf,        // [16, max(H, I)] i8
    x_scale: Buf,   // [16] f32
    x_gsum: Buf,    // [16, max(H, I)/256] f32
    x_u8: Buf,      // [16, max(H, I)/2] u8 (NVFP4)
    x_sf: Buf,      // [16, max(H, I)/16] u8 (NVFP4)
    res: Buf,       // [16, H] bf16
    x_norm: Buf,    // [16, H] bf16
    conv_coeff: Buf,// [16, 1664] f32
    qkv_blk: Buf,   // [16, 6144] bf16
    q_rot: Buf,     // [16, 32, 128] fp16
    df_part_o: Buf, // [16, 32, DFLASH_ATTN_SPLITS, 128] f32
    df_part_ml: Buf,// [16, 32, DFLASH_ATTN_SPLITS, 2] f32
    sub_out: Buf,   // [16, H] bf16
    mlp_gu_out: Buf, // Local gate/up [16, 2 * local_i] bf16
    g1_gu_out: Option<Buf>,
    g1_dn_xq: Option<Buf>,
    g1_dn_x_scale: Option<Buf>,
    g1_dn_x_gsum: Option<Buf>,
    g1_dn_x_u8: Option<Buf>,
    g1_dn_x_sf: Option<Buf>,
    g1_sub_out: Option<Buf>,
    use_q_kproj: bool,
    // Q2 proxy scratch + fallback FQ4 logits on GPU0
    q2_gsum32: Buf,
    q2_cand_val: Buf,
    q2_cand_id: Buf,
    tk_part_v: Buf,
    tk_part_i: Buf,
    tk_v0: Buf,
    tk_i0: Buf,
    cand_v: Buf,
    cand_i: Buf,
    proj_h: Buf,
    scores: Buf,
    // Pinned host output buffers populated via async D2H inside the draft CUDA graph!
    host_cand_i: HostBuf, // [15, 16] i32
    host_scores: HostBuf, // [15, 16, 16] f32
    // GPU1 VRAM staging + Q2/FQ4/NVFP4 scratch for 2-GPU split draft lm_head (zero PCIe thrashing!)
    g1_xq: Option<Buf>,
    g1_x_scale: Option<Buf>,
    g1_x_gsum: Option<Buf>,
    g1_x_u8: Option<Buf>,
    g1_x_sf: Option<Buf>,
    g1_q2_gsum32: Option<Buf>,
    g1_q2_cand_val: Option<Buf>,
    g1_q2_cand_id: Option<Buf>,
    g1_tk_part_v: Option<Buf>,
    g1_tk_part_i: Option<Buf>,
    // Captured Dual-GPU CUDA Graphs for solo B=1 (one per batch slot) AND batched B=2,3,4!
    draft_graph_g0: [Option<GraphExec>; 4],
    draft_graph_g1: Option<GraphExec>,
    draft_batch_g0: [Option<GraphExec>; 3],
    draft_batch_g1: [Option<GraphExec>; 3],
    // Wave-4 Host Ring Log: stores BF16 `ctx_h` per position for instant multi-turn ring restore!
    pub ring_log_ctx_h: Vec<u16>, // [pos * H] BF16 (compact ring history for >512 rollback restore)
    pub ring_log_len: usize,
}

fn load_bf16_buf(gpu: &Gpu, mgx: &MgxFile, name: &str) -> Result<Buf> {
    let (meta, raw) = mgx.tensor(name)?;
    if meta.dtype != DType::BF16 {
        bail!("{name}: expected BF16, got {:?}", meta.dtype);
    }
    gpu.upload(raw)
}

impl DFlash2Engine {
    pub fn load(
        gpu0: &Gpu,
        gpu1: Option<&Gpu>,
        embed: &HostEmbedTable,
        draft_mgx: &MgxFile,
        _tp_size: usize,
    ) -> Result<Self> {
        let cfg: DFlash2Config = serde_json::from_value(draft_mgx.header.config.clone())?;
        let h = cfg.hidden_size;
        let i_full = cfg.intermediate_size;
        let q_full = cfg.num_attention_heads * cfg.head_dim;
        let kv_full = cfg.num_key_value_heads * cfg.head_dim;
        let k = DFlashKernels::load(gpu0)?;
        // Asymmetric TP=2 MLP balance (gate_up + local SwiGLU + down_proj with overlapped Q8 return!).
        // Giving GPU1 a slightly smaller slice (default 35/78 groups = 8960 cols vs GPU0 43/78 = 11008 cols)
        // hides GPU1's PCIe x4 pull_df_xq + Q8 return completely behind GPU0's MLP compute!
        let n_grp_i = i_full / 256;
        let peer_groups = std::env::var("MGX_DF_PEER_GROUPS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(35)
            .clamp(16, n_grp_i - 16);
        let peer_i = if gpu1.is_some() { peer_groups * 256 } else { 0 };
        let local_i = i_full - peer_i;
        let use_q_kproj = std::env::var("MGX_DF_KPROJ_FQ4")
            .map(|v| v != "0")
            .unwrap_or(true);
        let kproj_out = 4 * (h / 16);
        let k_g1 = match gpu1 {
            Some(g1) => Some(DFlashG1Kernels::load(g1)?),
            None => None,
        };

        gpu0.bind();
        let (qw_fc, so_fc) = repack_fq4_slice(draft_mgx, "fc.weight", 0, h, 0, 5 * h)?;
        let fc = QuantMatrix::Fq4(upload_fq4(gpu0, &qw_fc, &so_fc, h, 5 * h)?);
        let hidden_norm = load_f32_buf(gpu0, draft_mgx, "hidden_norm.weight")?;
        let norm = load_f32_buf(gpu0, draft_mgx, "norm.weight")?;
        let sel_hproj = load_bf16_buf(gpu0, draft_mgx, "candidate_selector.hidden_projection.weight")?;
        let sel_pin_host = std::env::var("MGX_DF_SELECTOR_HOST").ok().as_deref() != Some("0");
        let sel_pred = load_selector_mgx(gpu0, draft_mgx, "candidate_selector.predecessor_codebook", sel_pin_host)?;
        let sel_succ = load_selector_mgx(gpu0, draft_mgx, "candidate_selector.successor_codebook", sel_pin_host)?;

        // Pre-upload static MASK token embedding once (eliminates 15/16 of per-draft H2D!)
        let mut mask_host = vec![0u16; h];
        embed.gather_into(&[DFLASH_MASK_TOKEN_ID], &mut mask_host);
        let mask_emb_dev = gpu0.upload(&mask_host)?;
        let anchor_emb_dev = gpu0.alloc_zeroed(h * 2)?;
        let host_anchor_emb = HostBuf::new(h * 2, false)?;

        let mut vram_bytes = fc.vram_bytes()
            + hidden_norm.bytes
            + norm.bytes
            + sel_hproj.bytes
            + sel_pred.vram_bytes()
            + sel_succ.vram_bytes()
            + mask_emb_dev.bytes;

        let ring_bytes = SWA_RING_CAP * cfg.num_key_value_heads * cfg.head_dim * 2;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("layers.{l}");
            let in_norm = load_f32_buf(gpu0, draft_mgx, &format!("{lp}.input_layernorm.weight"))?;
            let post_norm = load_f32_buf(gpu0, draft_mgx, &format!("{lp}.post_attention_layernorm.weight"))?;
            let q_norm = load_f32_buf(gpu0, draft_mgx, &format!("{lp}.self_attn.q_norm.weight"))?;
            let k_norm = load_f32_buf(gpu0, draft_mgx, &format!("{lp}.self_attn.k_norm.weight"))?;
            let attn_base = load_bf16_buf(gpu0, draft_mgx, &format!("{lp}.attention_conv.base_kernel"))?;
            let (attn_kproj, attn_kproj_q) = if use_q_kproj {
                let (meta, raw) = draft_mgx.tensor(&format!("{lp}.attention_conv.kernel_projection.weight"))?;
                if meta.dtype != DType::BF16 {
                    bail!("{lp}.attention_conv.kernel_projection.weight: expected BF16, got {:?}", meta.dtype);
                }
                (None, Some(QuantMatrix::Fq4(quantize_bf16_to_fq4(gpu0, raw, kproj_out, h)?)))
            } else {
                (Some(load_bf16_buf(gpu0, draft_mgx, &format!("{lp}.attention_conv.kernel_projection.weight"))?), None)
            };
            let mlp_base = load_bf16_buf(gpu0, draft_mgx, &format!("{lp}.mlp_conv.base_kernel"))?;
            let (mlp_kproj, mlp_kproj_q) = if use_q_kproj {
                let (meta, raw) = draft_mgx.tensor(&format!("{lp}.mlp_conv.kernel_projection.weight"))?;
                if meta.dtype != DType::BF16 {
                    bail!("{lp}.mlp_conv.kernel_projection.weight: expected BF16, got {:?}", meta.dtype);
                }
                (None, Some(QuantMatrix::Fq4(quantize_bf16_to_fq4(gpu0, raw, kproj_out, h)?)))
            } else {
                (Some(load_bf16_buf(gpu0, draft_mgx, &format!("{lp}.mlp_conv.kernel_projection.weight"))?), None)
            };

            let (qw_q, so_q) = repack_fq4_slice(draft_mgx, &format!("{lp}.self_attn.q_proj.weight"), 0, q_full, 0, h)?;
            let (qw_k, so_k) = repack_fq4_slice(draft_mgx, &format!("{lp}.self_attn.k_proj.weight"), 0, kv_full, 0, h)?;
            let (qw_v, so_v) = repack_fq4_slice(draft_mgx, &format!("{lp}.self_attn.v_proj.weight"), 0, kv_full, 0, h)?;
            let mut qw_qkv = Vec::with_capacity(qw_q.len() + qw_k.len() + qw_v.len());
            qw_qkv.extend_from_slice(&qw_q);
            qw_qkv.extend_from_slice(&qw_k);
            qw_qkv.extend_from_slice(&qw_v);
            let mut so_qkv = Vec::with_capacity(so_q.len() + so_k.len() + so_v.len());
            so_qkv.extend_from_slice(&so_q);
            so_qkv.extend_from_slice(&so_k);
            so_qkv.extend_from_slice(&so_v);
            let qkv_proj = QuantMatrix::Fq4(upload_fq4(gpu0, &qw_qkv, &so_qkv, q_full + 2 * kv_full, h)?);
            let n_grp_h = h / 256;
            let kv_n = 2 * kv_full;
            let mut kv_so_gm_host = vec![0u32; n_grp_h * kv_n];
            for g in 0..n_grp_h {
                for r in 0..kv_n {
                    kv_so_gm_host[g * kv_n + r] = so_qkv[(q_full + r) * n_grp_h + g];
                }
            }
            let kv_sc_off_gm = Some(gpu0.upload(&kv_so_gm_host)?);

            let (qw_o, so_o) = repack_fq4_slice(draft_mgx, &format!("{lp}.self_attn.o_proj.weight"), 0, h, 0, q_full)?;
            let o_proj = QuantMatrix::Fq4(upload_fq4(gpu0, &qw_o, &so_o, h, q_full)?);

            let upload_gu = |gpu: &Gpu, start, rows| -> Result<QuantMatrix> {
                gpu.bind();
                let (mut qw, mut so) = repack_fq4_slice(draft_mgx, &format!("{lp}.mlp.gate_proj.weight"), start, rows, 0, h)?;
                let (wu, su) = repack_fq4_slice(draft_mgx, &format!("{lp}.mlp.up_proj.weight"), start, rows, 0, h)?;
                qw.extend_from_slice(&wu);
                so.extend_from_slice(&su);
                Ok(QuantMatrix::Fq4(upload_fq4(gpu, &qw, &so, 2 * rows, h)?))
            };
            let peer_gu = gpu1.map(|gpu| upload_gu(gpu, local_i, peer_i)).transpose()?;
            let mlp_gu = upload_gu(gpu0, 0, local_i)?;

            let peer_dn = gpu1.map(|gpu| {
                gpu.bind();
                let (qw_dn, so_dn) = repack_fq4_slice(draft_mgx, &format!("{lp}.mlp.down_proj.weight"), 0, h, local_i, peer_i)?;
                Ok::<_, anyhow::Error>(QuantMatrix::Fq4(upload_fq4(gpu, &qw_dn, &so_dn, h, peer_i)?))
            }).transpose()?;
            gpu0.bind();
            let (qw_dn, so_dn) = repack_fq4_slice(draft_mgx, &format!("{lp}.mlp.down_proj.weight"), 0, h, 0, local_i)?;
            let mlp_dn = QuantMatrix::Fq4(upload_fq4(gpu0, &qw_dn, &so_dn, h, local_i)?);

            let k_ring = gpu0.alloc_zeroed(ring_bytes)?;
            let v_ring = gpu0.alloc_zeroed(ring_bytes)?;
            let k_blk = gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * kv_full * 2)?;
            let v_blk = gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * kv_full * 2)?;

            let kp_bytes = attn_kproj.as_ref().map(|b| b.bytes).unwrap_or(0)
                + attn_kproj_q.as_ref().map(|m| m.vram_bytes()).unwrap_or(0)
                + mlp_kproj.as_ref().map(|b| b.bytes).unwrap_or(0)
                + mlp_kproj_q.as_ref().map(|m| m.vram_bytes()).unwrap_or(0);
            vram_bytes += in_norm.bytes + post_norm.bytes + q_norm.bytes + k_norm.bytes
                + attn_base.bytes + mlp_base.bytes + kp_bytes
                + qkv_proj.vram_bytes() + o_proj.vram_bytes() + mlp_gu.vram_bytes() + mlp_dn.vram_bytes()
                + k_ring.bytes + v_ring.bytes + k_blk.bytes + v_blk.bytes;

            layers.push(DFlashLayer {
                in_norm,
                post_norm,
                q_norm,
                k_norm,
                attn_base,
                attn_kproj,
                attn_kproj_q,
                mlp_base,
                mlp_kproj,
                mlp_kproj_q,
                qkv_proj,
                kv_sc_off_gm,
                kv_w_sf_tm: None,
                o_proj,
                mlp_gu,
                peer_gu,
                mlp_dn,
                peer_dn,
                k_ring,
                v_ring,
                k_blk,
                v_blk,
            });
        }

        let n_q = cfg.num_attention_heads;
        let max_blk_k = h.max(i_full);
        let ng_conv = h / 16;

        let (g1_gu_out, g1_dn_xq, g1_dn_x_scale, g1_dn_x_gsum, g1_sub_out) = if let Some(g1) = gpu1 {
            g1.bind();
            (
                Some(g1.alloc_zeroed(DFLASH_BLOCK_SIZE * 2 * peer_i * 2)?),
                Some(g1.alloc_zeroed(DFLASH_BLOCK_SIZE * peer_i)?),
                Some(g1.alloc_zeroed(DFLASH_BLOCK_SIZE * 4)?),
                Some(g1.alloc_zeroed(DFLASH_BLOCK_SIZE * (peer_i / 256) * 4)?),
                Some(g1.alloc_zeroed(DFLASH_BLOCK_SIZE * h * 2)?),
            )
        } else {
            (None, None, None, None, None)
        };
        let gu_cols = 2 * local_i;
        let (g1_xq, g1_x_scale, g1_x_gsum, g1_q2_gsum32, g1_q2_cand_val, g1_q2_cand_id, g1_tk_part_v, g1_tk_part_i) =
            if let Some(g1) = gpu1 {
                g1.bind();
                (
                    Some(g1.alloc_zeroed(DFLASH_BLOCK_SIZE * h)?),
                    Some(g1.alloc_zeroed(DFLASH_BLOCK_SIZE * 4)?),
                    Some(g1.alloc_zeroed(DFLASH_BLOCK_SIZE * (h / 256) * 4)?),
                    Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * (h / 32) * 4)?),
                    Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 2 * 4)?),
                    Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 2 * 4)?),
                    Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 4 * 4)?),
                    Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 4 * 4)?),
                )
            } else {
                (None, None, None, None, None, None, None, None)
            };

        gpu0.bind();
        let ev_taps_ready = gpu0.event()?;
        let ev_ctx_done = gpu0.event()?;

        let s = Self {
            cfg,
            vram_bytes,
            is_nvfp4: false,
            batch_slots: 1,
            ring_slot_bytes: ring_bytes,
            k,
            k_g1,
            fc,
            hidden_norm,
            norm,
            sel_hproj,
            sel_pred,
            sel_succ,
            layers,
            mask_emb_dev,
            anchor_emb_dev,
            host_anchor_emb,
            ev_taps_ready,
            ev_ctx_done,
            ctx_xq: gpu0.alloc_zeroed(MAX_CHUNK_M * 5 * h)?,
            ctx_x_scale: gpu0.alloc_zeroed(MAX_CHUNK_M * 4)?,
            ctx_x_gsum: gpu0.alloc_zeroed(MAX_CHUNK_M * (5 * h / 256) * 4)?,
            ctx_x_u8: Buf::empty(gpu0.ctx),
            ctx_x_sf: Buf::empty(gpu0.ctx),
            ctx_x_bf16: Buf::empty(gpu0.ctx),
            ctx_h: gpu0.alloc_zeroed(MAX_CHUNK_M * h * 2)?,
            ctx_kv: gpu0.alloc_zeroed(MAX_CHUNK_M * 2 * kv_full * 2)?,
            pos_dev: gpu0.alloc_zeroed(4)?,
            anchor_dev: gpu0.alloc_zeroed(4)?,
            xq: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * max_blk_k)?,
            x_scale: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * 4)?,
            x_gsum: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * (max_blk_k / 256) * 4)?,
            x_u8: Buf::empty(gpu0.ctx),
            x_sf: Buf::empty(gpu0.ctx),
            res: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * h * 2)?,
            x_norm: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * h * 2)?,
            conv_coeff: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * 4 * ng_conv * 4)?,
            qkv_blk: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * (q_full + 2 * kv_full) * 2)?,
            q_rot: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * q_full * 2)?,
            df_part_o: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * n_q * DFLASH_ATTN_SPLITS * 128 * 4)?,
            df_part_ml: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * n_q * DFLASH_ATTN_SPLITS * 2 * 4)?,
            sub_out: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * h * 2)?,
            mlp_gu_out: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * gu_cols * 2)?,
            g1_gu_out,
            g1_dn_xq,
            g1_dn_x_scale,
            g1_dn_x_gsum,
            g1_dn_x_u8: None,
            g1_dn_x_sf: None,
            g1_sub_out,
            use_q_kproj,
            q2_gsum32: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * (h / 32) * 4)?,
            q2_cand_val: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 2 * 4)?,
            q2_cand_id: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 2 * 4)?,
            tk_part_v: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 4 * 4)?,
            tk_part_i: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 4 * 4)?,
            tk_v0: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * DFLASH_TOP_K * 4)?,
            tk_i0: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * DFLASH_TOP_K * 4)?,
            cand_v: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * DFLASH_TOP_K * 4)?,
            cand_i: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * DFLASH_TOP_K * 4)?,
            proj_h: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * 256 * 4)?,
            scores: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * DFLASH_TOP_K * DFLASH_TOP_K * 4)?,
            host_cand_i: HostBuf::new(DFLASH_NUM_SLOTS * DFLASH_TOP_K * 4, false)?,
            host_scores: HostBuf::new(DFLASH_NUM_SLOTS * DFLASH_TOP_K * DFLASH_TOP_K * 4, false)?,
            g1_xq,
            g1_x_scale,
            g1_x_gsum,
            g1_x_u8: None,
            g1_x_sf: None,
            g1_q2_gsum32,
            g1_q2_cand_val,
            g1_q2_cand_id,
            g1_tk_part_v,
            g1_tk_part_i,
            draft_graph_g0: [None, None, None, None],
            draft_graph_g1: None,
            draft_batch_g0: [None, None, None],
            draft_batch_g1: [None, None, None],
            ring_log_ctx_h: Vec::new(),
            ring_log_len: 0,
        };
        let head_mode = if std::env::var("MGX_Q2_HEAD").ok().as_deref() == Some("1") { "Q2" } else { "FQ4" };
        let kp_mode = if s.use_q_kproj { "FQ4 kproj" } else { "BF16 kproj" };
        eprintln!(
            "[mgx] DFlash-2 drafter loaded: {:.2} GB GPU0 VRAM (TC split-KV attn + TP2 MLP + {} + 2-GPU {} split lm_head)",
            s.vram_bytes as f64 / 1e9,
            kp_mode,
            head_mode
        );
        Ok(s)
    }

    /// Load native Blackwell `sm_120a` W4A4 NVFP4 DFlash-2 drafter directly from `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`!
    pub fn load_gguf(
        gpu0: &Gpu,
        gpu1: Option<&Gpu>,
        embed: &HostEmbedTable,
        draft_gf: &GgufFile,
        _tp_size: usize,
    ) -> Result<Self> {
        let gcfg = draft_gf.dflash2_config()?;
        let cfg = DFlash2Config {
            hidden_size: gcfg.hidden_size,
            intermediate_size: gcfg.intermediate_size,
            num_hidden_layers: gcfg.num_hidden_layers,
            num_attention_heads: gcfg.num_attention_heads,
            num_key_value_heads: gcfg.num_key_value_heads,
            head_dim: gcfg.head_dim,
            rms_norm_eps: gcfg.rms_norm_eps,
            vocab_size: gcfg.vocab_size,
            sliding_window: gcfg.sliding_window,
        };
        let h = cfg.hidden_size;
        let i_full = cfg.intermediate_size;
        let q_full = cfg.num_attention_heads * cfg.head_dim;
        let kv_full = cfg.num_key_value_heads * cfg.head_dim;
        let k = DFlashKernels::load(gpu0)?;
        let n_grp_i = i_full / 256;
        let peer_groups = std::env::var("MGX_DF_PEER_GROUPS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(35)
            .clamp(16, n_grp_i - 16);
        let peer_i = if gpu1.is_some() { peer_groups * 256 } else { 0 };
        let local_i = i_full - peer_i;
        let use_q_kproj = std::env::var("MGX_DF_KPROJ_FQ4")
            .map(|v| v != "0")
            .unwrap_or(true);
        let kproj_out = 4 * (h / 16);
        let k_g1 = match gpu1 {
            Some(g1) => Some(DFlashG1Kernels::load(g1)?),
            None => None,
        };

        gpu0.bind();
        let (w_fc, s_fc, g_fc) = repack_nvfp4_slice(draft_gf, "fc.weight", "fc.scale", 0, h, 0, 5 * h, 0)?;
        let fc = QuantMatrix::Nvfp4(upload_nvfp4(gpu0, &w_fc, &s_fc, &vec![g_fc; h / 16], h, 5 * h)?);
        let hidden_norm = load_f32_buf_gguf(gpu0, draft_gf, "enc.output_norm.weight")?;
        let norm = load_f32_buf_gguf(gpu0, draft_gf, "output_norm.weight")?;
        let sel_hproj = load_bf16_buf_gguf(gpu0, draft_gf, "selector_hidden.weight")?;
        let sel_pin_host = std::env::var("MGX_DF_SELECTOR_HOST").ok().as_deref() != Some("0");
        let sel_pred = load_selector_gguf(gpu0, draft_gf, "selector_predecessor.weight", sel_pin_host)?;
        let sel_succ = load_selector_gguf(gpu0, draft_gf, "selector_successor.weight", sel_pin_host)?;

        let batch_slots: usize = if std::env::var("MGX_BATCH2").ok().as_deref() == Some("0") {
            1
        } else {
            std::env::var("MGX_BATCH_SLOTS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4)
                .clamp(1, 4)
        };
        let mut mask_host = vec![0u16; h];
        embed.gather_into(&[DFLASH_MASK_TOKEN_ID], &mut mask_host);
        let mask_emb_dev = gpu0.upload(&mask_host)?;
        let anchor_emb_dev = gpu0.alloc_zeroed(batch_slots * h * 2)?;
        let host_anchor_emb = HostBuf::new(batch_slots * h * 2, false)?;

        let mut vram_bytes = fc.vram_bytes()
            + hidden_norm.bytes
            + norm.bytes
            + sel_hproj.bytes
            + sel_pred.vram_bytes()
            + sel_succ.vram_bytes()
            + mask_emb_dev.bytes;

        let ring_bytes = SWA_RING_CAP * cfg.num_key_value_heads * cfg.head_dim * 2;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("blk.{l}");
            let in_norm = load_f32_buf_gguf(gpu0, draft_gf, &format!("{lp}.attn_norm.weight"))?;
            let post_norm = load_f32_buf_gguf(gpu0, draft_gf, &format!("{lp}.ffn_norm.weight"))?;
            let q_norm = load_f32_buf_gguf(gpu0, draft_gf, &format!("{lp}.attn_q_norm.weight"))?;
            let k_norm = load_f32_buf_gguf(gpu0, draft_gf, &format!("{lp}.attn_k_norm.weight"))?;
            let attn_base = load_f32_as_bf16_buf_gguf(gpu0, draft_gf, &format!("{lp}.attn_conv_base"))?;
            let (attn_kproj, attn_kproj_q) = if use_q_kproj {
                let (meta, raw) = draft_gf.tensor(&format!("{lp}.attn_conv_proj.weight"))?;
                if meta.ggml_type != 30 {
                    bail!("{lp}.attn_conv_proj.weight: expected BF16(30), got {}", meta.ggml_type);
                }
                (None, Some(QuantMatrix::Nvfp4(quantize_bf16_to_nvfp4(gpu0, raw, kproj_out, h)?)))
            } else {
                (Some(load_bf16_buf_gguf(gpu0, draft_gf, &format!("{lp}.attn_conv_proj.weight"))?), None)
            };
            let mlp_base = load_f32_as_bf16_buf_gguf(gpu0, draft_gf, &format!("{lp}.ffn_conv_base"))?;
            let (mlp_kproj, mlp_kproj_q) = if use_q_kproj {
                let (meta, raw) = draft_gf.tensor(&format!("{lp}.ffn_conv_proj.weight"))?;
                if meta.ggml_type != 30 {
                    bail!("{lp}.ffn_conv_proj.weight: expected BF16(30), got {}", meta.ggml_type);
                }
                (None, Some(QuantMatrix::Nvfp4(quantize_bf16_to_nvfp4(gpu0, raw, kproj_out, h)?)))
            } else {
                (Some(load_bf16_buf_gguf(gpu0, draft_gf, &format!("{lp}.ffn_conv_proj.weight"))?), None)
            };

            let (wq, sq, gq) = repack_nvfp4_slice(draft_gf, &format!("{lp}.attn_q.weight"), &format!("{lp}.attn_q.scale"), 0, q_full, 0, h, 0)?;
            let (wk, sk, gk) = repack_nvfp4_slice(draft_gf, &format!("{lp}.attn_k.weight"), &format!("{lp}.attn_k.scale"), 0, kv_full, 0, h, 0)?;
            let (wv, sv, gv) = repack_nvfp4_slice(draft_gf, &format!("{lp}.attn_v.weight"), &format!("{lp}.attn_v.scale"), 0, kv_full, 0, h, 0)?;
            let mut w_qkv = Vec::with_capacity(wq.len() + wk.len() + wv.len());
            w_qkv.extend_from_slice(&wq); w_qkv.extend_from_slice(&wk); w_qkv.extend_from_slice(&wv);
            let mut s_qkv = Vec::with_capacity(sq.len() + sk.len() + sv.len());
            s_qkv.extend_from_slice(&sq); s_qkv.extend_from_slice(&sk); s_qkv.extend_from_slice(&sv);
            let mut tgs_qkv = Vec::with_capacity((q_full + 2 * kv_full) / 16);
            tgs_qkv.extend(std::iter::repeat_n(gq, q_full / 16));
            tgs_qkv.extend(std::iter::repeat_n(gk, kv_full / 16));
            tgs_qkv.extend(std::iter::repeat_n(gv, kv_full / 16));
            let qkv_proj = QuantMatrix::Nvfp4(upload_nvfp4(gpu0, &w_qkv, &s_qkv, &tgs_qkv, q_full + 2 * kv_full, h)?);
            let n_kt_h = h / 256;
            let row_sf_h = h / 16;
            let kv_n = 2 * kv_full;
            let mut kv_sf_tm_host = vec![0u8; n_kt_h * kv_n * 16];
            for kt in 0..n_kt_h {
                let off = kt * 16;
                for r in 0..kv_n {
                    let dst_base = (kt * kv_n + r) * 16;
                    let src_base = (q_full + r) * row_sf_h + off;
                    kv_sf_tm_host[dst_base..dst_base + 16].copy_from_slice(&s_qkv[src_base..src_base + 16]);
                }
            }
            let kv_w_sf_tm = Some(gpu0.upload(&kv_sf_tm_host)?);

            let (wo, so, go) = repack_nvfp4_slice(draft_gf, &format!("{lp}.attn_output.weight"), &format!("{lp}.attn_output.scale"), 0, h, 0, q_full, 0)?;
            let o_proj = QuantMatrix::Nvfp4(upload_nvfp4(gpu0, &wo, &so, &vec![go; h / 16], h, q_full)?);

            let upload_gu = |gpu: &Gpu, start, rows| -> Result<QuantMatrix> {
                gpu.bind();
                let (mut wg, mut sg, gg) = repack_nvfp4_slice(draft_gf, &format!("{lp}.ffn_gate.weight"), &format!("{lp}.ffn_gate.scale"), start, rows, 0, h, 0)?;
                let (wu, su, gu) = repack_nvfp4_slice(draft_gf, &format!("{lp}.ffn_up.weight"), &format!("{lp}.ffn_up.scale"), start, rows, 0, h, 0)?;
                wg.extend_from_slice(&wu);
                sg.extend_from_slice(&su);
                let mut tgs = Vec::with_capacity((2 * rows) / 16);
                tgs.extend(std::iter::repeat_n(gg, rows / 16));
                tgs.extend(std::iter::repeat_n(gu, rows / 16));
                Ok(QuantMatrix::Nvfp4(upload_nvfp4(gpu, &wg, &sg, &tgs, 2 * rows, h)?))
            };
            let peer_gu = gpu1.map(|gpu| upload_gu(gpu, local_i, peer_i)).transpose()?;
            let mlp_gu = upload_gu(gpu0, 0, local_i)?;

            let peer_dn = gpu1.map(|gpu| {
                gpu.bind();
                let (wd, sd, gd) = repack_nvfp4_slice(draft_gf, &format!("{lp}.ffn_down.weight"), &format!("{lp}.ffn_down.scale"), 0, h, local_i, peer_i, 0)?;
                Ok::<_, anyhow::Error>(QuantMatrix::Nvfp4(upload_nvfp4(gpu, &wd, &sd, &vec![gd; h / 16], h, peer_i)?))
            }).transpose()?;
            gpu0.bind();
            let (wd, sd, gd) = repack_nvfp4_slice(draft_gf, &format!("{lp}.ffn_down.weight"), &format!("{lp}.ffn_down.scale"), 0, h, 0, local_i, 0)?;
            let mlp_dn = QuantMatrix::Nvfp4(upload_nvfp4(gpu0, &wd, &sd, &vec![gd; h / 16], h, local_i)?);

            let k_ring = gpu0.alloc_zeroed(ring_bytes * batch_slots)?;
            let v_ring = gpu0.alloc_zeroed(ring_bytes * batch_slots)?;
            let k_blk = gpu0.alloc_zeroed(batch_slots * DFLASH_BLOCK_SIZE * kv_full * 2)?;
            let v_blk = gpu0.alloc_zeroed(batch_slots * DFLASH_BLOCK_SIZE * kv_full * 2)?;

            let kp_bytes = attn_kproj.as_ref().map(|b| b.bytes).unwrap_or(0)
                + attn_kproj_q.as_ref().map(|m| m.vram_bytes()).unwrap_or(0)
                + mlp_kproj.as_ref().map(|b| b.bytes).unwrap_or(0)
                + mlp_kproj_q.as_ref().map(|m| m.vram_bytes()).unwrap_or(0);
            vram_bytes += in_norm.bytes + post_norm.bytes + q_norm.bytes + k_norm.bytes
                + attn_base.bytes + mlp_base.bytes + kp_bytes
                + qkv_proj.vram_bytes() + kv_w_sf_tm.as_ref().map(|b| b.bytes).unwrap_or(0)
                + o_proj.vram_bytes() + mlp_gu.vram_bytes() + mlp_dn.vram_bytes()
                + k_ring.bytes + v_ring.bytes + k_blk.bytes + v_blk.bytes;

            layers.push(DFlashLayer {
                in_norm,
                post_norm,
                q_norm,
                k_norm,
                attn_base,
                attn_kproj,
                attn_kproj_q,
                mlp_base,
                mlp_kproj,
                mlp_kproj_q,
                qkv_proj,
                kv_sc_off_gm: None,
                kv_w_sf_tm,
                o_proj,
                mlp_gu,
                peer_gu,
                mlp_dn,
                peer_dn,
                k_ring,
                v_ring,
                k_blk,
                v_blk,
            });
        }

        let n_q = cfg.num_attention_heads;
        let max_blk_k = h.max(i_full);
        let ng_conv = h / 16;

        let max_b = batch_slots;
        let max_blk = max_b * DFLASH_BLOCK_SIZE;
        let max_sl = max_b * DFLASH_NUM_SLOTS;
        let (g1_gu_out, g1_dn_x_u8, g1_dn_x_sf, g1_sub_out) = if let Some(g1) = gpu1 {
            g1.bind();
            (
                Some(g1.alloc_zeroed(max_blk * 2 * peer_i * 2)?),
                Some(g1.alloc_zeroed(max_blk * (peer_i / 2))?),
                Some(g1.alloc_zeroed(max_blk * (peer_i / 16))?),
                Some(g1.alloc_zeroed(max_blk * h * 2)?),
            )
        } else {
            (None, None, None, None)
        };
        let gu_cols = 2 * local_i;
        let (g1_xq, g1_x_u8, g1_x_sf, g1_q2_gsum32, g1_q2_cand_val, g1_q2_cand_id, g1_tk_part_v, g1_tk_part_i) = if let Some(g1) = gpu1 {
            g1.bind();
            (
                Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * h)?),
                Some(g1.alloc_zeroed(max_blk * (h / 2))?),
                Some(g1.alloc_zeroed(max_blk * (h / 16))?),
                Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * (h / 32) * 4)?),
                Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 2 * 4)?),
                Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 2 * 4)?),
                Some(g1.alloc_zeroed(max_sl * Q2_SCREEN_CTAS * 4 * 4)?),
                Some(g1.alloc_zeroed(max_sl * Q2_SCREEN_CTAS * 4 * 4)?),
            )
        } else {
            (None, None, None, None, None, None, None, None)
        };

        gpu0.bind();
        let ev_taps_ready = gpu0.event()?;
        let ev_ctx_done = gpu0.event()?;

        let s = Self {
            cfg,
            vram_bytes,
            is_nvfp4: true,
            batch_slots,
            ring_slot_bytes: ring_bytes,
            k,
            k_g1,
            fc,
            hidden_norm,
            norm,
            sel_hproj,
            sel_pred,
            sel_succ,
            layers,
            mask_emb_dev,
            anchor_emb_dev,
            host_anchor_emb,
            ev_taps_ready,
            ev_ctx_done,
            ctx_xq: Buf::empty(gpu0.ctx),
            ctx_x_scale: Buf::empty(gpu0.ctx),
            ctx_x_gsum: Buf::empty(gpu0.ctx),
            ctx_x_u8: gpu0.alloc_zeroed(MAX_CHUNK_M * (5 * h / 2))?,
            ctx_x_sf: gpu0.alloc_zeroed(MAX_CHUNK_M * (5 * h / 16))?,
            ctx_x_bf16: gpu0.alloc_zeroed(4 * h * 2)?,
            ctx_h: gpu0.alloc_zeroed(MAX_CHUNK_M * h * 2)?,
            ctx_kv: gpu0.alloc_zeroed(MAX_CHUNK_M * 2 * kv_full * 2)?,
            pos_dev: gpu0.alloc_zeroed(8 * 4)?,
            anchor_dev: gpu0.alloc_zeroed(4 * 4)?,
            xq: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * h)?,
            x_scale: Buf::empty(gpu0.ctx),
            x_gsum: Buf::empty(gpu0.ctx),
            x_u8: gpu0.alloc_zeroed(max_blk * (max_blk_k / 2))?,
            x_sf: gpu0.alloc_zeroed(max_blk * (max_blk_k / 16))?,
            res: gpu0.alloc_zeroed(max_blk * h * 2)?,
            x_norm: gpu0.alloc_zeroed(max_blk * h * 2)?,
            conv_coeff: gpu0.alloc_zeroed(max_blk * 4 * ng_conv * 4)?,
            qkv_blk: gpu0.alloc_zeroed(max_blk * (q_full + 2 * kv_full) * 2)?,
            q_rot: gpu0.alloc_zeroed(max_blk * q_full * 2)?,
            df_part_o: gpu0.alloc_zeroed(max_blk * n_q * DFLASH_ATTN_SPLITS * 128 * 4)?,
            df_part_ml: gpu0.alloc_zeroed(max_blk * n_q * DFLASH_ATTN_SPLITS * 2 * 4)?,
            sub_out: gpu0.alloc_zeroed(max_blk * h * 2)?,
            mlp_gu_out: gpu0.alloc_zeroed(max_blk * gu_cols * 2)?,
            g1_gu_out,
            g1_dn_xq: None,
            g1_dn_x_scale: None,
            g1_dn_x_gsum: None,
            g1_dn_x_u8,
            g1_dn_x_sf,
            g1_sub_out,
            use_q_kproj,
            q2_gsum32: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * (h / 32) * 4)?,
            q2_cand_val: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 2 * 4)?,
            q2_cand_id: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 2 * 4)?,
            tk_part_v: gpu0.alloc_zeroed(max_sl * Q2_SCREEN_CTAS * 4 * 4)?,
            tk_part_i: gpu0.alloc_zeroed(max_sl * Q2_SCREEN_CTAS * 4 * 4)?,
            tk_v0: gpu0.alloc_zeroed(max_sl * DFLASH_TOP_K * 4)?,
            tk_i0: gpu0.alloc_zeroed(max_sl * DFLASH_TOP_K * 4)?,
            cand_v: gpu0.alloc_zeroed(max_sl * DFLASH_TOP_K * 4)?,
            cand_i: gpu0.alloc_zeroed(max_sl * DFLASH_TOP_K * 4)?,
            proj_h: gpu0.alloc_zeroed(max_blk * 256 * 4)?,
            scores: gpu0.alloc_zeroed(max_sl * DFLASH_TOP_K * DFLASH_TOP_K * 4)?,
            host_cand_i: HostBuf::new(max_sl * DFLASH_TOP_K * 4, false)?,
            host_scores: HostBuf::new(max_sl * DFLASH_TOP_K * DFLASH_TOP_K * 4, false)?,
            g1_xq,
            g1_x_scale: None,
            g1_x_gsum: None,
            g1_x_u8,
            g1_x_sf,
            g1_q2_gsum32,
            g1_q2_cand_val,
            g1_q2_cand_id,
            g1_tk_part_v,
            g1_tk_part_i,
            draft_graph_g0: [None, None, None, None],
            draft_graph_g1: None,
            draft_batch_g0: [None, None, None],
            draft_batch_g1: [None, None, None],
            ring_log_ctx_h: Vec::new(),
            ring_log_len: 0,
        };
        let kp_mode = if s.use_q_kproj { "NVFP4 kproj" } else { "BF16 kproj" };
        eprintln!(
            "[mgx] DFlash-2 NVFP4 drafter loaded: {:.2} GB GPU0 VRAM (sm_120a W4A4 MMA + TC split-KV attn + TP2 MLP + {} + 2-GPU NVFP4 split lm_head)",
            s.vram_bytes as f64 / 1e9,
            kp_mode
        );
        Ok(s)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_nvfp4_on(
        &self,
        gpu: &Gpu,
        side: bool,
        w_u8_ptr: u64,
        w_sf_tm_ptr: u64,
        tgs_ptr: u64,
        x_u8_ptr: u64,
        x_sf_ptr: u64,
        x_bf16_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let do_launch = |kern: Kernel, grid: (u32, u32, u32), block: u32, args: &[Arg]| -> Result<()> {
            if side {
                gpu.launch_side(kern, grid, block, 0, args)
            } else {
                gpu.launch(kern, grid, block, 0, args)
            }
        };
        if m <= 4 {
            do_launch(
                self.k.gemv_nvfp4_bf16,
                ((n as u32).div_ceil(8), m as u32, 1),
                128,
                &[
                    Arg::P(w_u8_ptr),
                    Arg::P(w_sf_tm_ptr),
                    Arg::P(tgs_ptr),
                    Arg::P(x_bf16_ptr),
                    Arg::P(out_ptr),
                    Arg::I(n as i32),
                    Arg::I(k as i32),
                ],
            )
        } else if m <= 16 {
            do_launch(
                self.k.gemm_nvfp4_mma_m16_bn64,
                ((n as u32).div_ceil(64), (m as u32).div_ceil(16), 1),
                128,
                &[
                    Arg::P(w_u8_ptr),
                    Arg::P(w_sf_tm_ptr),
                    Arg::P(tgs_ptr),
                    Arg::P(x_u8_ptr),
                    Arg::P(x_sf_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(n as i32),
                    Arg::I(k as i32),
                ],
            )
        } else if m <= 32 {
            do_launch(
                self.k.gemm_nvfp4_mma_m32_bn64,
                ((n as u32).div_ceil(64), (m as u32).div_ceil(32), 1),
                128,
                &[
                    Arg::P(w_u8_ptr),
                    Arg::P(w_sf_tm_ptr),
                    Arg::P(tgs_ptr),
                    Arg::P(x_u8_ptr),
                    Arg::P(x_sf_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(n as i32),
                    Arg::I(k as i32),
                ],
            )
        } else {
            do_launch(
                self.k.gemm_nvfp4_mma_m64_bn64,
                ((m as u32).div_ceil(64), (n as u32).div_ceil(64), 1),
                128,
                &[
                    Arg::P(w_u8_ptr),
                    Arg::P(w_sf_tm_ptr),
                    Arg::P(tgs_ptr),
                    Arg::P(x_u8_ptr),
                    Arg::P(x_sf_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(n as i32),
                    Arg::I(k as i32),
                ],
            )
        }
    }

    fn launch_fq4_on(
        &self,
        gpu: &Gpu,
        side: bool,
        qw_ptr: u64,
        so_rm_ptr: u64,
        so_gm_ptr: u64,
        xq_ptr: u64,
        xsc_ptr: u64,
        xgs_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let do_launch = |kern: Kernel, grid: (u32, u32, u32), block: u32, args: &[Arg]| -> Result<()> {
            if side {
                gpu.launch_side(kern, grid, block, 0, args)
            } else {
                gpu.launch(kern, grid, block, 0, args)
            }
        };
        if m <= 4 {
            do_launch(
                self.k.gemv_fq4_i8,
                ((n as u32).div_ceil(8), m as u32, 1),
                128,
                &[
                    Arg::P(qw_ptr),
                    Arg::P(so_rm_ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(n as i32),
                    Arg::I(k as i32),
                ],
            )
        } else if m <= 16 {
            let (kern, bn, blk) = if m == DFLASH_BLOCK_SIZE || n >= 8192 {
                (self.k.gemm_fq4_i8_mma_bn64, 64u32, 128u32)
            } else {
                (self.k.gemm_fq4_i8_mma, 32u32, 128u32)
            };
            do_launch(
                kern,
                ((n as u32).div_ceil(bn), (m as u32).div_ceil(16), 1),
                blk,
                &[
                    Arg::P(qw_ptr),
                    Arg::P(so_gm_ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(n as i32),
                    Arg::I(k as i32),
                ],
            )
        } else if m >= 64 {
            do_launch(
                self.k.gemm_fq4_i8_mma_prefill64,
                ((m as u32).div_ceil(64), (n as u32).div_ceil(64), 1),
                128,
                &[
                    Arg::P(qw_ptr),
                    Arg::P(so_gm_ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(n as i32),
                    Arg::I(k as i32),
                ],
            )
        } else {
            do_launch(
                self.k.gemm_fq4_i8_mma_prefill,
                ((n as u32).div_ceil(64), (m as u32).div_ceil(32), 1),
                128,
                &[
                    Arg::P(qw_ptr),
                    Arg::P(so_gm_ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(n as i32),
                    Arg::I(k as i32),
                ],
            )
        }
    }

    /// Enqueue speculative context commit on GPU0's `side` stream (CUDA-Graph-capturable!).
    /// Runs completely in parallel with Target layers 49-51 + Target `lm_head`!
    pub fn enqueue_commit_context_side(
        &self,
        gpu: &Gpu,
        taps_ptr: u64,
        pos_dev_ptr: u64,
        n_tokens: usize,
    ) -> Result<()> {
        self.enqueue_commit_context_side_slot(gpu, taps_ptr, pos_dev_ptr, n_tokens, 0)
    }

    pub fn enqueue_commit_context_side_slot(
        &self,
        gpu: &Gpu,
        taps_ptr: u64,
        pos_dev_ptr: u64,
        n_tokens: usize,
        slot: usize,
    ) -> Result<()> {
        assert!(slot < self.batch_slots);
        let ring_off = (slot * self.ring_slot_bytes) as u64;
        let h = self.cfg.hidden_size;
        let q_full = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_full = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_kv = self.cfg.num_key_value_heads;

        if self.is_nvfp4 {
            let fc_nv = self.fc.as_nvfp4();
            if n_tokens > 4 {
                let n_blks = ((n_tokens * (5 * h / 16)) as u32).div_ceil(256);
                gpu.launch_side(
                    self.k.quant_bf16_to_nvfp4,
                    (n_blks, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(taps_ptr),
                        Arg::P(self.ctx_x_u8.ptr),
                        Arg::P(self.ctx_x_sf.ptr),
                        Arg::I(n_tokens as i32),
                        Arg::I((5 * h) as i32),
                    ],
                )?;
            }
            self.launch_nvfp4_on(
                gpu,
                true,
                fc_nv.w_u8.ptr,
                fc_nv.w_sf_tm.ptr,
                fc_nv.tile_gscale.ptr,
                self.ctx_x_u8.ptr,
                self.ctx_x_sf.ptr,
                taps_ptr,
                self.ctx_h.ptr,
                n_tokens,
                h,
                5 * h,
            )?;
            let bf16_ptr = if n_tokens <= 4 { self.ctx_x_bf16.ptr } else { 0 };
            gpu.launch_side(
                self.k.rmsnorm_quant_nvfp4,
                (n_tokens as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.ctx_h.ptr),
                    Arg::P(self.hidden_norm.ptr),
                    Arg::P(self.ctx_x_u8.ptr),
                    Arg::P(self.ctx_x_sf.ptr),
                    Arg::P(bf16_ptr),
                    Arg::I(h as i32),
                    Arg::F(self.cfg.rms_norm_eps),
                ],
            )?;
            let kv_w_off = (q_full * (h / 2)) as u64;
            let kv_g_off = ((q_full / 16) * 4) as u64;
            for l in 0..self.layers.len() {
                let dl = &self.layers[l];
                let qkv_nv = dl.qkv_proj.as_nvfp4();
                self.launch_nvfp4_on(
                    gpu,
                    true,
                    qkv_nv.w_u8.ptr + kv_w_off,
                    dl.kv_w_sf_tm.as_ref().unwrap().ptr,
                    qkv_nv.tile_gscale.ptr + kv_g_off,
                    self.ctx_x_u8.ptr,
                    self.ctx_x_sf.ptr,
                    bf16_ptr,
                    self.ctx_kv.ptr,
                    n_tokens,
                    2 * kv_full,
                    h,
                )?;
                gpu.launch_side(
                    self.k.dflash_ctx_kv_write,
                    (n_kv as u32, n_tokens as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(self.ctx_kv.ptr),
                        Arg::P(dl.k_norm.ptr),
                        Arg::P(dl.k_ring.ptr + ring_off),
                        Arg::P(dl.v_ring.ptr + ring_off),
                        Arg::P(pos_dev_ptr),
                        Arg::I(0),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::F(500000.0f32),
                        Arg::F(self.cfg.rms_norm_eps),
                    ],
                )?;
            }
            return Ok(());
        }

        let fc_fq = self.fc.as_fq4();
        gpu.launch_side(
            self.k.quant_bf16_to_i8_g256,
            (n_tokens as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(taps_ptr),
                Arg::P(self.ctx_xq.ptr),
                Arg::P(self.ctx_x_scale.ptr),
                Arg::P(self.ctx_x_gsum.ptr),
                Arg::I((5 * h) as i32),
            ],
        )?;
        self.launch_fq4_on(
            gpu,
            true,
            fc_fq.qw.ptr,
            fc_fq.sc_off.ptr,
            fc_fq.sc_off_gm.ptr,
            self.ctx_xq.ptr,
            self.ctx_x_scale.ptr,
            self.ctx_x_gsum.ptr,
            self.ctx_h.ptr,
            n_tokens,
            h,
            5 * h,
        )?;
        gpu.launch_side(
            self.k.rmsnorm_quant_i8_g256,
            (n_tokens as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.ctx_h.ptr),
                Arg::P(self.hidden_norm.ptr),
                Arg::P(self.ctx_xq.ptr),
                Arg::P(self.ctx_x_scale.ptr),
                Arg::P(self.ctx_x_gsum.ptr),
                Arg::I(h as i32),
                Arg::F(self.cfg.rms_norm_eps),
            ],
        )?;

        let qw_row_bytes = (h / 8) * 4;
        let so_row_bytes = (h / 256) * 4;
        let kv_qw_off = (q_full * qw_row_bytes) as u64;
        let kv_so_off = (q_full * so_row_bytes) as u64;

        for l in 0..self.layers.len() {
            let dl = &self.layers[l];
            let qkv_fq = dl.qkv_proj.as_fq4();
            self.launch_fq4_on(
                gpu,
                true,
                qkv_fq.qw.ptr + kv_qw_off,
                qkv_fq.sc_off.ptr + kv_so_off,
                dl.kv_sc_off_gm.as_ref().unwrap().ptr,
                self.ctx_xq.ptr,
                self.ctx_x_scale.ptr,
                self.ctx_x_gsum.ptr,
                self.ctx_kv.ptr,
                n_tokens,
                2 * kv_full,
                h,
            )?;
            gpu.launch_side(
                self.k.dflash_ctx_kv_write,
                (n_kv as u32, n_tokens as u32, 1),
                128,
                0,
                &[
                    Arg::P(self.ctx_kv.ptr),
                    Arg::P(dl.k_norm.ptr),
                    Arg::P(dl.k_ring.ptr),
                    Arg::P(dl.v_ring.ptr),
                    Arg::P(pos_dev_ptr),
                    Arg::I(0),
                    Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32),
                    Arg::F(500000.0f32),
                    Arg::F(self.cfg.rms_norm_eps),
                ],
            )?;
        }
        Ok(())
    }

    /// CUDA-Graph-capturable overlapped DFlash-2 context commit reading BOTH `pos` and `slot`
    /// dynamically from device pointers (for `B in {2, 3, 4}` arbitrary-slot continuous batching!).
    pub fn enqueue_commit_context_side_dyn(
        &self,
        gpu: &Gpu,
        taps_ptr: u64,
        pos_dev_ptr: u64,
        slot_dev_ptr: u64,
        n_tokens: usize,
    ) -> Result<()> {
        assert!(self.is_nvfp4);
        let h = self.cfg.hidden_size;
        let q_full = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_full = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_kv = self.cfg.num_key_value_heads;
        let ring_slot_elems = (self.ring_slot_bytes / 2) as u64;

        let fc_nv = self.fc.as_nvfp4();
        if n_tokens > 4 {
            let n_blks = ((n_tokens * (5 * h / 16)) as u32).div_ceil(256);
            gpu.launch_side(
                self.k.quant_bf16_to_nvfp4,
                (n_blks, 1, 1),
                256,
                0,
                &[
                    Arg::P(taps_ptr),
                    Arg::P(self.ctx_x_u8.ptr),
                    Arg::P(self.ctx_x_sf.ptr),
                    Arg::I(n_tokens as i32),
                    Arg::I((5 * h) as i32),
                ],
            )?;
        }
        self.launch_nvfp4_on(
            gpu,
            true,
            fc_nv.w_u8.ptr,
            fc_nv.w_sf_tm.ptr,
            fc_nv.tile_gscale.ptr,
            self.ctx_x_u8.ptr,
            self.ctx_x_sf.ptr,
            taps_ptr,
            self.ctx_h.ptr,
            n_tokens,
            h,
            5 * h,
        )?;
        let bf16_ptr = if n_tokens <= 4 { self.ctx_x_bf16.ptr } else { 0 };
        gpu.launch_side(
            self.k.rmsnorm_quant_nvfp4,
            (n_tokens as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.ctx_h.ptr),
                Arg::P(self.hidden_norm.ptr),
                Arg::P(self.ctx_x_u8.ptr),
                Arg::P(self.ctx_x_sf.ptr),
                Arg::P(bf16_ptr),
                Arg::I(h as i32),
                Arg::F(self.cfg.rms_norm_eps),
            ],
        )?;
        let kv_w_off = (q_full * (h / 2)) as u64;
        let kv_g_off = ((q_full / 16) * 4) as u64;
        for l in 0..self.layers.len() {
            let dl = &self.layers[l];
            let qkv_nv = dl.qkv_proj.as_nvfp4();
            self.launch_nvfp4_on(
                gpu,
                true,
                qkv_nv.w_u8.ptr + kv_w_off,
                dl.kv_w_sf_tm.as_ref().unwrap().ptr,
                qkv_nv.tile_gscale.ptr + kv_g_off,
                self.ctx_x_u8.ptr,
                self.ctx_x_sf.ptr,
                bf16_ptr,
                self.ctx_kv.ptr,
                n_tokens,
                2 * kv_full,
                h,
            )?;
            gpu.launch_side(
                self.k.dflash_ctx_kv_write_dyn,
                (n_kv as u32, n_tokens as u32, 1),
                128,
                0,
                &[
                    Arg::P(self.ctx_kv.ptr),
                    Arg::P(dl.k_norm.ptr),
                    Arg::P(dl.k_ring.ptr),
                    Arg::P(dl.v_ring.ptr),
                    Arg::P(pos_dev_ptr),
                    Arg::P(slot_dev_ptr),
                    Arg::U64(ring_slot_elems),
                    Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32),
                    Arg::F(500000.0f32),
                    Arg::F(self.cfg.rms_norm_eps),
                ],
            )?;
        }
        Ok(())
    }

    /// Synchronous context commit on GPU0 main stream (slot 0).
    pub fn commit_context(&mut self, gpu: &Gpu, taps_ptr: u64, n_tokens: usize, start_pos: usize) -> Result<()> {
        self.commit_context_slot(gpu, taps_ptr, n_tokens, start_pos, 0)
    }

    /// Synchronous context commit on GPU0 main stream for batch slot `slot` (`0` or `1`).
    pub fn commit_context_slot(&mut self, gpu: &Gpu, taps_ptr: u64, n_tokens: usize, start_pos: usize, slot: usize) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        assert!(n_tokens <= MAX_CHUNK_M);
        assert!(slot < self.batch_slots);
        let ring_off = (slot * self.ring_slot_bytes) as u64;
        let h = self.cfg.hidden_size;
        let q_full = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_full = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_kv = self.cfg.num_key_value_heads;

        if self.is_nvfp4 {
            let fc_nv = self.fc.as_nvfp4();
            if n_tokens > 4 {
                let n_blks = ((n_tokens * (5 * h / 16)) as u32).div_ceil(256);
                gpu.launch(
                    self.k.quant_bf16_to_nvfp4,
                    (n_blks, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(taps_ptr),
                        Arg::P(self.ctx_x_u8.ptr),
                        Arg::P(self.ctx_x_sf.ptr),
                        Arg::I(n_tokens as i32),
                        Arg::I((5 * h) as i32),
                    ],
                )?;
            }
            self.launch_nvfp4_on(
                gpu,
                false,
                fc_nv.w_u8.ptr,
                fc_nv.w_sf_tm.ptr,
                fc_nv.tile_gscale.ptr,
                self.ctx_x_u8.ptr,
                self.ctx_x_sf.ptr,
                taps_ptr,
                self.ctx_h.ptr,
                n_tokens,
                h,
                5 * h,
            )?;
            let bf16_ptr = if n_tokens <= 4 { self.ctx_x_bf16.ptr } else { 0 };
            gpu.launch(
                self.k.rmsnorm_quant_nvfp4,
                (n_tokens as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.ctx_h.ptr),
                    Arg::P(self.hidden_norm.ptr),
                    Arg::P(self.ctx_x_u8.ptr),
                    Arg::P(self.ctx_x_sf.ptr),
                    Arg::P(bf16_ptr),
                    Arg::I(h as i32),
                    Arg::F(self.cfg.rms_norm_eps),
                ],
            )?;
            let kv_w_off = (q_full * (h / 2)) as u64;
            let kv_g_off = ((q_full / 16) * 4) as u64;
            for l in 0..self.layers.len() {
                let dl = &self.layers[l];
                let qkv_nv = dl.qkv_proj.as_nvfp4();
                self.launch_nvfp4_on(
                    gpu,
                    false,
                    qkv_nv.w_u8.ptr + kv_w_off,
                    dl.kv_w_sf_tm.as_ref().unwrap().ptr,
                    qkv_nv.tile_gscale.ptr + kv_g_off,
                    self.ctx_x_u8.ptr,
                    self.ctx_x_sf.ptr,
                    bf16_ptr,
                    self.ctx_kv.ptr,
                    n_tokens,
                    2 * kv_full,
                    h,
                )?;
                gpu.launch(
                    self.k.dflash_ctx_kv_write,
                    (n_kv as u32, n_tokens as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(self.ctx_kv.ptr),
                        Arg::P(dl.k_norm.ptr),
                        Arg::P(dl.k_ring.ptr + ring_off),
                        Arg::P(dl.v_ring.ptr + ring_off),
                        Arg::P(0),
                        Arg::I(start_pos as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::F(500000.0f32),
                        Arg::F(self.cfg.rms_norm_eps),
                    ],
                )?;
            }
            return Ok(());
        }

        let fc_fq = self.fc.as_fq4();
        gpu.launch(
            self.k.quant_bf16_to_i8_g256,
            (n_tokens as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(taps_ptr),
                Arg::P(self.ctx_xq.ptr),
                Arg::P(self.ctx_x_scale.ptr),
                Arg::P(self.ctx_x_gsum.ptr),
                Arg::I((5 * h) as i32),
            ],
        )?;
        self.launch_fq4_on(
            gpu,
            false,
            fc_fq.qw.ptr,
            fc_fq.sc_off.ptr,
            fc_fq.sc_off_gm.ptr,
            self.ctx_xq.ptr,
            self.ctx_x_scale.ptr,
            self.ctx_x_gsum.ptr,
            self.ctx_h.ptr,
            n_tokens,
            h,
            5 * h,
        )?;
        gpu.launch(
            self.k.rmsnorm_quant_i8_g256,
            (n_tokens as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.ctx_h.ptr),
                Arg::P(self.hidden_norm.ptr),
                Arg::P(self.ctx_xq.ptr),
                Arg::P(self.ctx_x_scale.ptr),
                Arg::P(self.ctx_x_gsum.ptr),
                Arg::I(h as i32),
                Arg::F(self.cfg.rms_norm_eps),
            ],
        )?;

        let qw_row_bytes = (h / 8) * 4;
        let so_row_bytes = (h / 256) * 4;
        let kv_qw_off = (q_full * qw_row_bytes) as u64;
        let kv_so_off = (q_full * so_row_bytes) as u64;

        for l in 0..self.layers.len() {
            let dl = &self.layers[l];
            let qkv_fq = dl.qkv_proj.as_fq4();
            self.launch_fq4_on(
                gpu,
                false,
                qkv_fq.qw.ptr + kv_qw_off,
                qkv_fq.sc_off.ptr + kv_so_off,
                dl.kv_sc_off_gm.as_ref().unwrap().ptr,
                self.ctx_xq.ptr,
                self.ctx_x_scale.ptr,
                self.ctx_x_gsum.ptr,
                self.ctx_kv.ptr,
                n_tokens,
                2 * kv_full,
                h,
            )?;
            gpu.launch(
                self.k.dflash_ctx_kv_write,
                (n_kv as u32, n_tokens as u32, 1),
                128,
                0,
                &[
                    Arg::P(self.ctx_kv.ptr),
                    Arg::P(dl.k_norm.ptr),
                    Arg::P(dl.k_ring.ptr + ring_off),
                    Arg::P(dl.v_ring.ptr + ring_off),
                    Arg::P(0),
                    Arg::I(start_pos as i32),
                    Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32),
                    Arg::F(500000.0f32),
                    Arg::F(self.cfg.rms_norm_eps),
                ],
            )?;
        }
        Ok(())
    }

    /// Snapshot contiguous `[0..len)` FP16 K/V ring bytes for Multi-Prefix LRU KV Cache (`len <= 2048`).
    pub fn snapshot_kv(&self, gpu: &Gpu, len: usize, slot: usize) -> Result<(Vec<Vec<u8>>, Vec<Vec<u8>>)> {
        assert!(slot < self.batch_slots && len <= SWA_RING_CAP);
        let ring_off = (slot * self.ring_slot_bytes) as u64;
        let bytes = len * self.cfg.num_key_value_heads * self.cfg.head_dim * 2;
        let mut ks = Vec::with_capacity(self.layers.len());
        let mut vs = Vec::with_capacity(self.layers.len());
        for dl in &self.layers {
            ks.push(gpu.download::<u8>(dl.k_ring.ptr + ring_off, bytes)?);
            vs.push(gpu.download::<u8>(dl.v_ring.ptr + ring_off, bytes)?);
        }
        Ok((ks, vs))
    }

    /// Restore contiguous `[0..prefix_len)` FP16 K/V ring bytes from host snapshot into `slot`.
    pub fn restore_kv(
        &mut self,
        gpu: &Gpu,
        k_snaps: &[Vec<u8>],
        v_snaps: &[Vec<u8>],
        prefix_len: usize,
        slot: usize,
    ) -> Result<()> {
        assert!(slot < self.batch_slots && prefix_len <= SWA_RING_CAP);
        let ring_off = (slot * self.ring_slot_bytes) as u64;
        let bytes = prefix_len * self.cfg.num_key_value_heads * self.cfg.head_dim * 2;
        for (l, dl) in self.layers.iter().enumerate() {
            gpu.htod_async(dl.k_ring.ptr + ring_off, &k_snaps[l][..bytes])?;
            gpu.htod_async(dl.v_ring.ptr + ring_off, &v_snaps[l][..bytes])?;
        }
        Ok(())
    }

    /// Wave-4: Append `n_tokens` of `ctx_h` from GPU0 into the host ring log (for fast >512 rollback restore!).
    pub fn record_ring_log(&mut self, gpu: &Gpu, start_pos: usize, n_tokens: usize) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        let end_pos = start_pos + n_tokens;
        let data: Vec<u16> = gpu.download(self.ctx_h.ptr, n_tokens * h)?;
        if self.ring_log_ctx_h.len() < end_pos * h {
            self.ring_log_ctx_h.resize(end_pos * h, 0);
        }
        self.ring_log_ctx_h[start_pos * h..end_pos * h].copy_from_slice(&data);
        self.ring_log_len = end_pos;
        Ok(())
    }

    /// Wave-4: Re-materialize the last `min(target_pos, 2048)` entries of the DFlash-2 SWA KV ring
    /// directly from the host `ctx_h` log in ~2 ms (zero target model re-prefill!).
    pub fn restore_ring_from_log(&mut self, gpu: &Gpu, target_pos: usize) -> Result<bool> {
        if target_pos == 0 {
            return Ok(true);
        }
        if target_pos > self.ring_log_len {
            return Ok(false);
        }
        let h = self.cfg.hidden_size;
        let q_full = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_full = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_kv = self.cfg.num_key_value_heads;
        let qw_row_bytes = (h / 8) * 4;
        let so_row_bytes = (h / 256) * 4;
        let kv_qw_off = (q_full * qw_row_bytes) as u64;
        let kv_so_off = (q_full * so_row_bytes) as u64;
        let kv_w_off_nv = (q_full * (h / 2)) as u64;
        let kv_g_off_nv = ((q_full / 16) * 4) as u64;

        let from = target_pos.saturating_sub(self.cfg.sliding_window);
        let mut p = from;
        while p < target_pos {
            let chunk = (target_pos - p).min(MAX_CHUNK_M);
            let slice = &self.ring_log_ctx_h[p * h..(p + chunk) * h];
            gpu.htod_async(self.ctx_h.ptr, slice)?;
            if self.is_nvfp4 {
                let bf16_ptr = if chunk <= 4 { self.ctx_x_bf16.ptr } else { 0 };
                gpu.launch(
                    self.k.rmsnorm_quant_nvfp4,
                    (chunk as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.ctx_h.ptr),
                        Arg::P(self.hidden_norm.ptr),
                        Arg::P(self.ctx_x_u8.ptr),
                        Arg::P(self.ctx_x_sf.ptr),
                        Arg::P(bf16_ptr),
                        Arg::I(h as i32),
                        Arg::F(self.cfg.rms_norm_eps),
                    ],
                )?;
                for l in 0..self.layers.len() {
                    let dl = &self.layers[l];
                    let qkv_nv = dl.qkv_proj.as_nvfp4();
                    self.launch_nvfp4_on(
                        gpu,
                        false,
                        qkv_nv.w_u8.ptr + kv_w_off_nv,
                        dl.kv_w_sf_tm.as_ref().unwrap().ptr,
                        qkv_nv.tile_gscale.ptr + kv_g_off_nv,
                        self.ctx_x_u8.ptr,
                        self.ctx_x_sf.ptr,
                        bf16_ptr,
                        self.ctx_kv.ptr,
                        chunk,
                        2 * kv_full,
                        h,
                    )?;
                    gpu.launch(
                        self.k.dflash_ctx_kv_write,
                        (n_kv as u32, chunk as u32, 1),
                        128,
                        0,
                        &[
                            Arg::P(self.ctx_kv.ptr),
                            Arg::P(dl.k_norm.ptr),
                            Arg::P(dl.k_ring.ptr),
                            Arg::P(dl.v_ring.ptr),
                            Arg::P(0),
                            Arg::I(p as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(SWA_RING_CAP as i32),
                            Arg::F(500000.0f32),
                            Arg::F(self.cfg.rms_norm_eps),
                        ],
                    )?;
                }
            } else {
                gpu.launch(
                    self.k.rmsnorm_quant_i8_g256,
                    (chunk as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.ctx_h.ptr),
                        Arg::P(self.hidden_norm.ptr),
                        Arg::P(self.ctx_xq.ptr),
                        Arg::P(self.ctx_x_scale.ptr),
                        Arg::P(self.ctx_x_gsum.ptr),
                        Arg::I(h as i32),
                        Arg::F(self.cfg.rms_norm_eps),
                    ],
                )?;
                for l in 0..self.layers.len() {
                    let dl = &self.layers[l];
                    let qkv_fq = dl.qkv_proj.as_fq4();
                    self.launch_fq4_on(
                        gpu,
                        false,
                        qkv_fq.qw.ptr + kv_qw_off,
                        qkv_fq.sc_off.ptr + kv_so_off,
                        dl.kv_sc_off_gm.as_ref().unwrap().ptr,
                        self.ctx_xq.ptr,
                        self.ctx_x_scale.ptr,
                        self.ctx_x_gsum.ptr,
                        self.ctx_kv.ptr,
                        chunk,
                        2 * kv_full,
                        h,
                    )?;
                    gpu.launch(
                        self.k.dflash_ctx_kv_write,
                        (n_kv as u32, chunk as u32, 1),
                        128,
                        0,
                        &[
                            Arg::P(self.ctx_kv.ptr),
                            Arg::P(dl.k_norm.ptr),
                            Arg::P(dl.k_ring.ptr),
                            Arg::P(dl.v_ring.ptr),
                            Arg::P(0),
                            Arg::I(p as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(SWA_RING_CAP as i32),
                            Arg::F(500000.0f32),
                            Arg::F(self.cfg.rms_norm_eps),
                        ],
                    )?;
                }
            }
            p += chunk;
        }
        gpu.sync()?;
        Ok(true)
    }

    pub fn clear_ring_log(&mut self) {
        self.ring_log_len = 0;
    }

    fn enqueue_g0_head_half(
        &self,
        gpu: &Gpu,
        lm_head_lo: &QuantMatrix,
        q2_lo: Option<&Q2LmHead>,
        out_v: u64,
        out_i: u64,
    ) -> Result<()> {
        if let QuantMatrix::Gguf(gm) = lm_head_lo {
            let seg = &gm.segs[0];
            let kern = *self.k.ggml_lm_m16.get(&seg.ggml_type)
                .ok_or_else(|| anyhow::anyhow!("unsupported DFlash GGML lm_head type {}", seg.ggml_type))?;
            let lm_ctas = gpu.lm_head_ctas();
            let h = self.cfg.hidden_size;
            gpu.launch(
                kern,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(seg.data.ptr),
                    Arg::P(self.x_norm.ptr + (h * 2) as u64),
                    Arg::P(self.tk_part_v.ptr),
                    Arg::P(self.tk_part_i.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(seg.n as i32),
                    Arg::I(seg.k as i32),
                    Arg::I(0),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )?;
            return gpu.launch(
                self.k.topk64_stage2,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.tk_part_v.ptr),
                    Arg::P(self.tk_part_i.ptr),
                    Arg::P(out_v),
                    Arg::P(out_i),
                    Arg::I((lm_ctas * 4) as i32),
                    Arg::I(DFLASH_TOP_K as i32),
                ],
            );
        }
        if let QuantMatrix::Nvfp4(nv) = lm_head_lo {
            if let Some(q2) = q2_lo {
                gpu.launch(
                    self.k.q2_prep_nvfp4_to_i8_gsum32,
                    (DFLASH_NUM_SLOTS as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.x_u8.ptr),
                        Arg::P(self.x_sf.ptr),
                        Arg::P(self.xq.ptr),
                        Arg::P(self.q2_gsum32.ptr),
                        Arg::I(q2.k as i32),
                    ],
                )?;
                gpu.launch(
                    self.k.lm_head_q2_screen_i8_mma,
                    (Q2_SCREEN_CTAS as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(q2.data.ptr),
                        Arg::P(q2.scale.ptr),
                        Arg::P(self.xq.ptr),
                        Arg::P(self.q2_gsum32.ptr),
                        Arg::P(self.q2_cand_val.ptr),
                        Arg::P(self.q2_cand_id.ptr),
                        Arg::I(DFLASH_NUM_SLOTS as i32),
                        Arg::I(q2.n as i32),
                        Arg::I(q2.k as i32),
                    ],
                )?;
                return gpu.launch(
                    self.k.lm_head_nvfp4_rescore_top128,
                    (DFLASH_NUM_SLOTS as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(nv.w_u8.ptr),
                        Arg::P(nv.w_sf_tm.ptr),
                        Arg::P(nv.tile_gscale.ptr),
                        Arg::P(self.x_u8.ptr),
                        Arg::P(self.x_sf.ptr),
                        Arg::P(self.q2_cand_val.ptr),
                        Arg::P(self.q2_cand_id.ptr),
                        Arg::P(out_v),
                        Arg::P(out_i),
                        Arg::I((Q2_SCREEN_CTAS * 2) as i32),
                        Arg::I(nv.n as i32),
                        Arg::I(nv.k as i32),
                        Arg::I(0),
                        Arg::I(DFLASH_TOP_K as i32),
                        Arg::F(1.0f32),
                        Arg::F(0.0f32),
                    ],
                );
            }
            let lm_ctas = gpu.lm_head_ctas();
            gpu.launch(
                self.k.lm_head_nvfp4_mma_bn64_topk,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(nv.w_u8.ptr),
                    Arg::P(nv.w_sf_tm.ptr),
                    Arg::P(nv.tile_gscale.ptr),
                    Arg::P(self.x_u8.ptr),
                    Arg::P(self.x_sf.ptr),
                    Arg::P(self.tk_part_v.ptr),
                    Arg::P(self.tk_part_i.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(nv.n as i32),
                    Arg::I(nv.k as i32),
                    Arg::I(0),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )?;
            return gpu.launch(
                self.k.topk64_stage2,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.tk_part_v.ptr),
                    Arg::P(self.tk_part_i.ptr),
                    Arg::P(out_v),
                    Arg::P(out_i),
                    Arg::I((lm_ctas * 4) as i32),
                    Arg::I(DFLASH_TOP_K as i32),
                ],
            );
        }
        let lm_head_lo = lm_head_lo.as_fq4();
        if let Some(q2) = q2_lo {
            gpu.launch(
                self.k.q2_prep_x_gsum32,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.xq.ptr),
                    Arg::P(self.q2_gsum32.ptr),
                    Arg::I(q2.k as i32),
                ],
            )?;
            gpu.launch(
                self.k.lm_head_q2_screen_i8_mma,
                (Q2_SCREEN_CTAS as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(q2.data.ptr),
                    Arg::P(q2.scale.ptr),
                    Arg::P(self.xq.ptr),
                    Arg::P(self.q2_gsum32.ptr),
                    Arg::P(self.q2_cand_val.ptr),
                    Arg::P(self.q2_cand_id.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(q2.n as i32),
                    Arg::I(q2.k as i32),
                ],
            )?;
            gpu.launch(
                self.k.lm_head_fq4_rescore_top128,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(lm_head_lo.qw.ptr),
                    Arg::P(lm_head_lo.sc_off.ptr),
                    Arg::P(self.xq.ptr),
                    Arg::P(self.x_scale.ptr),
                    Arg::P(self.x_gsum.ptr),
                    Arg::P(self.q2_cand_val.ptr),
                    Arg::P(self.q2_cand_id.ptr),
                    Arg::P(out_v),
                    Arg::P(out_i),
                    Arg::I((Q2_SCREEN_CTAS * 2) as i32),
                    Arg::I(lm_head_lo.k as i32),
                    Arg::I(0),
                    Arg::I(DFLASH_TOP_K as i32),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )
        } else {
            // Exact FRAC_Q4_G256 2-stage cp.async BN=64 fused Top-4/CTA (ZERO logit HBM write!)
            let lm_ctas = gpu.lm_head_ctas();
            gpu.launch(
                self.k.lm_head_fq4_i8_mma_bn64_topk,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(lm_head_lo.qw.ptr),
                    Arg::P(lm_head_lo.sc_off_gm.ptr),
                    Arg::P(self.xq.ptr),
                    Arg::P(self.x_scale.ptr),
                    Arg::P(self.x_gsum.ptr),
                    Arg::P(self.tk_part_v.ptr),
                    Arg::P(self.tk_part_i.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(lm_head_lo.n as i32),
                    Arg::I(lm_head_lo.k as i32),
                    Arg::I(0),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )?;
            gpu.launch(
                self.k.topk64_stage2,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.tk_part_v.ptr),
                    Arg::P(self.tk_part_i.ptr),
                    Arg::P(out_v),
                    Arg::P(out_i),
                    Arg::I((lm_ctas * 4) as i32),
                    Arg::I(DFLASH_TOP_K as i32),
                ],
            )
        }
    }

    fn enqueue_g1_draft(
        &self,
        gpu1: &Gpu,
        lm_head_hi: &QuantMatrix,
        q2_hi: Option<&Q2LmHead>,
        vocab_offset: usize,
        ex: &Tp2Exchange,
        flag_val: u32,
    ) -> Result<()> {
        let k1 = self.k_g1.as_ref().unwrap();
        let h = self.cfg.hidden_size;
        if self.is_nvfp4 {
            let xu1 = self.g1_x_u8.as_ref().unwrap();
            let xs1 = self.g1_x_sf.as_ref().unwrap();
            let gu = self.g1_gu_out.as_ref().unwrap();
            let dn_u8 = self.g1_dn_x_u8.as_ref().unwrap();
            let dn_sf = self.g1_dn_x_sf.as_ref().unwrap();
            let sub_out = self.g1_sub_out.as_ref().unwrap();
            let pull_nv = |rows: usize, slot: usize| -> Result<()> {
                gpu1.wait_value(ex.flag_g0_to_g1(slot), flag_val)?;
                let n_u4 = ((rows * (h / 2)) / 16) as u32;
                gpu1.launch(
                    k1.tp2_pull_df_nvfp4_to_vram,
                    (n_u4.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(ex.df_xq_g0_to_g1()),
                        Arg::P(ex.df_xq_g0_to_g1() + DF_NVFP4_SF_OFFSET as u64),
                        Arg::P(xu1.ptr),
                        Arg::P(xs1.ptr),
                        Arg::I(rows as i32),
                        Arg::I(h as i32),
                    ],
                )
            };
            for (l, dl) in self.layers.iter().enumerate() {
                let w_gu = dl.peer_gu.as_ref().unwrap().as_nvfp4();
                let w_dn = dl.peer_dn.as_ref().unwrap().as_nvfp4();
                let slot = SYNC_SLOT_DF_MLP + l;
                let ping = l & 1;
                let peer_i = w_gu.n / 2;
                pull_nv(DFLASH_BLOCK_SIZE, slot)?;
                gpu1.launch(
                    k1.gemm_nvfp4_mma_m16_bn64,
                    ((w_gu.n / 64) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(w_gu.w_u8.ptr), Arg::P(w_gu.w_sf_tm.ptr), Arg::P(w_gu.tile_gscale.ptr),
                        Arg::P(xu1.ptr), Arg::P(xs1.ptr), Arg::P(gu.ptr),
                        Arg::I(DFLASH_BLOCK_SIZE as i32), Arg::I(w_gu.n as i32), Arg::I(h as i32),
                    ],
                )?;
                gpu1.launch(
                    k1.swiglu_quant_nvfp4,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    512,
                    0,
                    &[
                        Arg::P(gu.ptr), Arg::P(dn_u8.ptr), Arg::P(dn_sf.ptr),
                        Arg::P(0), Arg::I(peer_i as i32),
                    ],
                )?;
                let buf = ex.buf_g1_to_g0(ping);
                gpu1.launch(
                    k1.gemm_nvfp4_mma_m16_bn64_q8,
                    ((w_dn.n / 64) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(w_dn.w_u8.ptr), Arg::P(w_dn.w_sf_tm.ptr), Arg::P(w_dn.tile_gscale.ptr),
                        Arg::P(dn_u8.ptr), Arg::P(dn_sf.ptr), Arg::P(sub_out.ptr),
                        Arg::I(DFLASH_BLOCK_SIZE as i32), Arg::I(w_dn.n as i32), Arg::I(peer_i as i32),
                        Arg::P(buf), Arg::P(buf + SLOT_SC_OFFSET as u64),
                    ],
                )?;
                gpu1.write_value(ex.flag_g1_to_g0(slot), flag_val)?;
            }
            if let QuantMatrix::Gguf(gm) = lm_head_hi {
                gpu1.wait_value(ex.flag_g0_to_g1(SYNC_SLOT_DF_XQ), flag_val)?;
                let total_elems = DFLASH_NUM_SLOTS * h;
                let n8 = (total_elems / 8) as u32;
                gpu1.launch(
                    k1.tp2_pull_bf16_to_vram,
                    (n8.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(ex.df_xq_g0_to_g1()), Arg::P(sub_out.ptr), Arg::I(total_elems as i32)],
                )?;
                let seg = &gm.segs[0];
                let kern = *k1.ggml_lm_m16.get(&seg.ggml_type)
                    .ok_or_else(|| anyhow::anyhow!("unsupported GPU1 DFlash GGML lm_head type {}", seg.ggml_type))?;
                let pv = self.g1_tk_part_v.as_ref().unwrap();
                let pi = self.g1_tk_part_i.as_ref().unwrap();
                let lm_ctas = gpu1.lm_head_ctas();
                gpu1.launch(
                    kern,
                    (lm_ctas as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(seg.data.ptr), Arg::P(sub_out.ptr),
                        Arg::P(pv.ptr), Arg::P(pi.ptr),
                        Arg::I(DFLASH_NUM_SLOTS as i32), Arg::I(seg.n as i32), Arg::I(seg.k as i32),
                        Arg::I(vocab_offset as i32), Arg::F(1.0f32), Arg::F(0.0f32),
                    ],
                )?;
                gpu1.launch(
                    k1.topk64_stage2,
                    (DFLASH_NUM_SLOTS as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(pv.ptr), Arg::P(pi.ptr),
                        Arg::P(ex.df_topk_val_g1()), Arg::P(ex.df_topk_id_g1()),
                        Arg::I((lm_ctas * 4) as i32), Arg::I(DFLASH_TOP_K as i32),
                    ],
                )?;
                return gpu1.write_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val);
            }
            pull_nv(DFLASH_NUM_SLOTS, SYNC_SLOT_DF_XQ)?;
            let lm_nv = lm_head_hi.as_nvfp4();
            if let Some(q2) = q2_hi {
                let xq1 = self.g1_xq.as_ref().unwrap();
                let gs32 = self.g1_q2_gsum32.as_ref().unwrap();
                let cv = self.g1_q2_cand_val.as_ref().unwrap();
                let ci = self.g1_q2_cand_id.as_ref().unwrap();
                gpu1.launch(
                    k1.q2_prep_nvfp4_to_i8_gsum32,
                    (DFLASH_NUM_SLOTS as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(xu1.ptr),
                        Arg::P(xs1.ptr),
                        Arg::P(xq1.ptr),
                        Arg::P(gs32.ptr),
                        Arg::I(q2.k as i32),
                    ],
                )?;
                gpu1.launch(
                    k1.lm_head_q2_screen_i8_mma,
                    (Q2_SCREEN_CTAS as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(q2.data.ptr),
                        Arg::P(q2.scale.ptr),
                        Arg::P(xq1.ptr),
                        Arg::P(gs32.ptr),
                        Arg::P(cv.ptr),
                        Arg::P(ci.ptr),
                        Arg::I(DFLASH_NUM_SLOTS as i32),
                        Arg::I(q2.n as i32),
                        Arg::I(q2.k as i32),
                    ],
                )?;
                gpu1.launch(
                    k1.lm_head_nvfp4_rescore_top128,
                    (DFLASH_NUM_SLOTS as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(lm_nv.w_u8.ptr),
                        Arg::P(lm_nv.w_sf_tm.ptr),
                        Arg::P(lm_nv.tile_gscale.ptr),
                        Arg::P(xu1.ptr),
                        Arg::P(xs1.ptr),
                        Arg::P(cv.ptr),
                        Arg::P(ci.ptr),
                        Arg::P(ex.df_topk_val_g1()),
                        Arg::P(ex.df_topk_id_g1()),
                        Arg::I((Q2_SCREEN_CTAS * 2) as i32),
                        Arg::I(lm_nv.n as i32),
                        Arg::I(lm_nv.k as i32),
                        Arg::I(vocab_offset as i32),
                        Arg::I(DFLASH_TOP_K as i32),
                        Arg::F(1.0f32),
                        Arg::F(0.0f32),
                    ],
                )?;
                return gpu1.write_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val);
            }
            let pv = self.g1_tk_part_v.as_ref().unwrap();
            let pi = self.g1_tk_part_i.as_ref().unwrap();
            let lm_ctas = gpu1.lm_head_ctas();
            gpu1.launch(
                k1.lm_head_nvfp4_mma_bn64_topk,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(lm_nv.w_u8.ptr), Arg::P(lm_nv.w_sf_tm.ptr), Arg::P(lm_nv.tile_gscale.ptr),
                    Arg::P(xu1.ptr), Arg::P(xs1.ptr),
                    Arg::P(pv.ptr), Arg::P(pi.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32), Arg::I(lm_nv.n as i32), Arg::I(lm_nv.k as i32),
                    Arg::I(vocab_offset as i32), Arg::F(1.0f32), Arg::F(0.0f32),
                ],
            )?;
            gpu1.launch(
                k1.topk64_stage2,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(pv.ptr), Arg::P(pi.ptr),
                    Arg::P(ex.df_topk_val_g1()), Arg::P(ex.df_topk_id_g1()),
                    Arg::I((lm_ctas * 4) as i32), Arg::I(DFLASH_TOP_K as i32),
                ],
            )?;
            return gpu1.write_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val);
        }

        let lm_head_hi_is_gguf = lm_head_hi.is_gguf();
        let xq1 = self.g1_xq.as_ref().unwrap();
        let xsc1 = self.g1_x_scale.as_ref().unwrap();
        let xgs1 = self.g1_x_gsum.as_ref().unwrap();
        let pull = |rows: usize, slot: usize| -> Result<()> {
            gpu1.wait_value(ex.flag_g0_to_g1(slot), flag_val)?;
            let n_vec = ((rows * h) / 16) as u32;
            gpu1.launch(
                k1.tp2_pull_df_xq_to_vram,
                (n_vec.div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(ex.df_xq_g0_to_g1()),
                    Arg::P(ex.df_xsc_g0_to_g1()),
                    Arg::P(ex.df_xgs_g0_to_g1()),
                    Arg::P(xq1.ptr),
                    Arg::P(xsc1.ptr),
                    Arg::P(xgs1.ptr),
                    Arg::I(rows as i32),
                    Arg::I(h as i32),
                ],
            )
        };
        let gu = self.g1_gu_out.as_ref().unwrap();
        let dn_xq = self.g1_dn_xq.as_ref().unwrap();
        let dn_xsc = self.g1_dn_x_scale.as_ref().unwrap();
        let dn_xgs = self.g1_dn_x_gsum.as_ref().unwrap();
        let sub_out = self.g1_sub_out.as_ref().unwrap();
        for (l, dl) in self.layers.iter().enumerate() {
            let w_gu = dl.peer_gu.as_ref().unwrap().as_fq4();
            let w_dn = dl.peer_dn.as_ref().unwrap().as_fq4();
            let slot = SYNC_SLOT_DF_MLP + l;
            let ping = l & 1;
            let peer_i = w_gu.n / 2;
            pull(DFLASH_BLOCK_SIZE, slot)?;
            gpu1.launch(
                k1.gemm_fq4_i8_mma_bn64,
                ((w_gu.n / 64) as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(w_gu.qw.ptr), Arg::P(w_gu.sc_off_gm.ptr),
                    Arg::P(xq1.ptr), Arg::P(xsc1.ptr), Arg::P(xgs1.ptr),
                    Arg::P(gu.ptr), Arg::I(DFLASH_BLOCK_SIZE as i32),
                    Arg::I(w_gu.n as i32), Arg::I(h as i32),
                ],
            )?;
            gpu1.launch(
                k1.swiglu_quant_i8_g256,
                (DFLASH_BLOCK_SIZE as u32, 1, 1),
                512,
                0,
                &[
                    Arg::P(gu.ptr), Arg::P(dn_xq.ptr), Arg::P(dn_xsc.ptr),
                    Arg::P(dn_xgs.ptr), Arg::I(peer_i as i32),
                ],
            )?;
            let buf = ex.buf_g1_to_g0(ping);
            gpu1.launch(
                k1.gemm_fq4_i8_mma_bn64_q8,
                ((w_dn.n / 64) as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(w_dn.qw.ptr), Arg::P(w_dn.sc_off_gm.ptr),
                    Arg::P(dn_xq.ptr), Arg::P(dn_xsc.ptr), Arg::P(dn_xgs.ptr),
                    Arg::P(sub_out.ptr), Arg::I(DFLASH_BLOCK_SIZE as i32),
                    Arg::I(w_dn.n as i32), Arg::I(peer_i as i32),
                    Arg::P(buf), Arg::P(buf + SLOT_SC_OFFSET as u64),
                ],
            )?;
            gpu1.write_value(ex.flag_g1_to_g0(slot), flag_val)?;
        }

        if lm_head_hi_is_gguf {
            gpu1.wait_value(ex.flag_g0_to_g1(SYNC_SLOT_DF_XQ), flag_val)?;
            let total_elems = DFLASH_NUM_SLOTS * h;
            let n8 = (total_elems / 8) as u32;
            gpu1.launch(
                k1.tp2_pull_bf16_to_vram,
                (n8.div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(ex.df_xq_g0_to_g1()), Arg::P(sub_out.ptr), Arg::I(total_elems as i32)],
            )?;
            let seg = &lm_head_hi.as_gguf().segs[0];
            let kern = *k1.ggml_lm_m16.get(&seg.ggml_type)
                .ok_or_else(|| anyhow::anyhow!("unsupported GPU1 DFlash GGML lm_head type {}", seg.ggml_type))?;
            let pv = self.g1_tk_part_v.as_ref().unwrap();
            let pi = self.g1_tk_part_i.as_ref().unwrap();
            let lm_ctas = gpu1.lm_head_ctas();
            gpu1.launch(
                kern,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(seg.data.ptr), Arg::P(sub_out.ptr),
                    Arg::P(pv.ptr), Arg::P(pi.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32), Arg::I(seg.n as i32), Arg::I(seg.k as i32),
                    Arg::I(vocab_offset as i32), Arg::F(1.0f32), Arg::F(0.0f32),
                ],
            )?;
            gpu1.launch(
                k1.topk64_stage2,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(pv.ptr), Arg::P(pi.ptr),
                    Arg::P(ex.df_topk_val_g1()), Arg::P(ex.df_topk_id_g1()),
                    Arg::I((lm_ctas * 4) as i32), Arg::I(DFLASH_TOP_K as i32),
                ],
            )?;
            return gpu1.write_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val);
        }
        let lm_head_hi = lm_head_hi.as_fq4();
        pull(DFLASH_NUM_SLOTS, SYNC_SLOT_DF_XQ)?;
        if let Some(q2) = q2_hi {
            let gs32 = self.g1_q2_gsum32.as_ref().unwrap();
            let cv = self.g1_q2_cand_val.as_ref().unwrap();
            let ci = self.g1_q2_cand_id.as_ref().unwrap();
            gpu1.launch(
                k1.q2_prep_x_gsum32,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(xq1.ptr),
                    Arg::P(gs32.ptr),
                    Arg::I(q2.k as i32),
                ],
            )?;
            gpu1.launch(
                k1.lm_head_q2_screen_i8_mma,
                (Q2_SCREEN_CTAS as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(q2.data.ptr),
                    Arg::P(q2.scale.ptr),
                    Arg::P(xq1.ptr),
                    Arg::P(gs32.ptr),
                    Arg::P(cv.ptr),
                    Arg::P(ci.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(q2.n as i32),
                    Arg::I(q2.k as i32),
                ],
            )?;
            gpu1.launch(
                k1.lm_head_fq4_rescore_top128,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(lm_head_hi.qw.ptr),
                    Arg::P(lm_head_hi.sc_off.ptr),
                    Arg::P(xq1.ptr),
                    Arg::P(xsc1.ptr),
                    Arg::P(xgs1.ptr),
                    Arg::P(cv.ptr),
                    Arg::P(ci.ptr),
                    Arg::P(ex.df_topk_val_g1()),
                    Arg::P(ex.df_topk_id_g1()),
                    Arg::I((Q2_SCREEN_CTAS * 2) as i32),
                    Arg::I(lm_head_hi.k as i32),
                    Arg::I(vocab_offset as i32),
                    Arg::I(DFLASH_TOP_K as i32),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )?;
        } else {
            let pv = self.g1_tk_part_v.as_ref().unwrap();
            let pi = self.g1_tk_part_i.as_ref().unwrap();
            let lm_ctas = gpu1.lm_head_ctas();
            gpu1.launch(
                k1.lm_head_fq4_i8_mma_bn64_topk,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(lm_head_hi.qw.ptr),
                    Arg::P(lm_head_hi.sc_off_gm.ptr),
                    Arg::P(xq1.ptr),
                    Arg::P(xsc1.ptr),
                    Arg::P(xgs1.ptr),
                    Arg::P(pv.ptr),
                    Arg::P(pi.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(lm_head_hi.n as i32),
                    Arg::I(lm_head_hi.k as i32),
                    Arg::I(vocab_offset as i32),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )?;
            gpu1.launch(
                k1.topk64_stage2,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(pv.ptr),
                    Arg::P(pi.ptr),
                    Arg::P(ex.df_topk_val_g1()),
                    Arg::P(ex.df_topk_id_g1()),
                    Arg::I((lm_ctas * 4) as i32),
                    Arg::I(DFLASH_TOP_K as i32),
                ],
            )?;
        }
        gpu1.write_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val)
    }

    /// Enqueue the full 16-token DFlash-2 forward + 2-GPU split lm_head + top-16 + `CandidateSelector`
    /// lattice + async D2H to pinned host memory on GPU0 (capturable as a single CUDA Graph!).
    fn enqueue_draft_core_g0(
        &self,
        gpu0: &Gpu,
        lm_head_lo: &QuantMatrix,
        q2_lo: Option<&Q2LmHead>,
        ex: Option<&Tp2Exchange>,
        flag_val: u32,
        slot: usize,
    ) -> Result<()> {
        assert!(slot < self.batch_slots);
        let ring_off = (slot * self.ring_slot_bytes) as u64;
        let h = self.cfg.hidden_size;
        let n_q = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let q_full = n_q * self.cfg.head_dim;
        let kv_full = n_kv * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let kproj_out = 4 * (h / 16); // 1664
        let base_side1_off = (2 * h * 2) as u64;
        let publish = |ex: &Tp2Exchange, rows: usize, slot: usize| -> Result<()> {
            if self.is_nvfp4 {
                let n_u4 = ((rows * (h / 2)) / 16) as u32;
                gpu0.launch(
                    self.k.tp2_publish_df_nvfp4_wc,
                    (n_u4.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.x_u8.ptr),
                        Arg::P(self.x_sf.ptr),
                        Arg::P(ex.df_xq_g0_to_g1()),
                        Arg::P(ex.df_xq_g0_to_g1() + DF_NVFP4_SF_OFFSET as u64),
                        Arg::I(rows as i32),
                        Arg::I(h as i32),
                    ],
                )?;
            } else {
                let n_vec = ((rows * h) / 16) as u32;
                gpu0.launch(
                    self.k.tp2_publish_df_xq_wc,
                    (n_vec.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.xq.ptr),
                        Arg::P(self.x_scale.ptr),
                        Arg::P(self.x_gsum.ptr),
                        Arg::P(ex.df_xq_g0_to_g1()),
                        Arg::P(ex.df_xsc_g0_to_g1()),
                        Arg::P(ex.df_xgs_g0_to_g1()),
                        Arg::I(rows as i32),
                        Arg::I(h as i32),
                    ],
                )?;
            }
            gpu0.write_value(ex.flag_g0_to_g1(slot), flag_val)
        };

        // 0. Init res[0] = anchor_emb, res[1..15] = static mask_emb (zero 213 KB H2D!)
        gpu0.launch(
            self.k.dflash_init_block_res,
            (DFLASH_BLOCK_SIZE as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.anchor_emb_dev.ptr),
                Arg::P(self.mask_emb_dev.ptr),
                Arg::P(self.res.ptr),
                Arg::I(h as i32),
            ],
        )?;

        // Layer 0 input_layernorm (+ fused quant of x_norm if using quantized kproj!)
        if self.is_nvfp4 {
            let (u_ptr, s_ptr) = if self.use_q_kproj { (self.x_u8.ptr, self.x_sf.ptr) } else { (0, 0) };
            gpu0.launch(
                self.k.dflash_rmsnorm_bf16_nvfp4,
                (DFLASH_BLOCK_SIZE as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.res.ptr),
                    Arg::P(self.layers[0].in_norm.ptr),
                    Arg::P(self.x_norm.ptr),
                    Arg::P(u_ptr),
                    Arg::P(s_ptr),
                    Arg::I(h as i32),
                    Arg::F(eps),
                ],
            )?;
        } else {
            let (q_ptr, qs_ptr, qg_ptr) = if self.use_q_kproj {
                (self.xq.ptr, self.x_scale.ptr, self.x_gsum.ptr)
            } else {
                (0, 0, 0)
            };
            gpu0.launch(
                self.k.dflash_rmsnorm_bf16,
                (DFLASH_BLOCK_SIZE as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.res.ptr),
                    Arg::P(self.layers[0].in_norm.ptr),
                    Arg::P(self.x_norm.ptr),
                    Arg::P(q_ptr),
                    Arg::P(qs_ptr),
                    Arg::P(qg_ptr),
                    Arg::I(h as i32),
                    Arg::F(eps),
                ],
            )?;
        }

        for l in 0..self.layers.len() {
            let dl = &self.layers[l];

            // 1. Attention DFlashGroupedConv prepare + quant
            match &dl.attn_kproj_q {
                Some(QuantMatrix::Nvfp4(kp)) => {
                    gpu0.launch(
                        self.k.gemm_nvfp4_mma_m16_bn64_f32,
                        ((kproj_out as u32).div_ceil(64), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(kp.w_u8.ptr), Arg::P(kp.w_sf_tm.ptr), Arg::P(kp.tile_gscale.ptr),
                            Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr), Arg::P(self.conv_coeff.ptr),
                            Arg::I(DFLASH_BLOCK_SIZE as i32), Arg::I(kproj_out as i32), Arg::I(h as i32),
                        ],
                    )?;
                }
                Some(QuantMatrix::Fq4(kp)) => {
                    gpu0.launch(
                        self.k.gemm_fq4_i8_mma_bn64_f32,
                        ((kproj_out as u32).div_ceil(64), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(kp.qw.ptr), Arg::P(kp.sc_off_gm.ptr),
                            Arg::P(self.xq.ptr), Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr),
                            Arg::P(self.conv_coeff.ptr),
                            Arg::I(DFLASH_BLOCK_SIZE as i32), Arg::I(kproj_out as i32), Arg::I(h as i32),
                        ],
                    )?;
                }
                Some(QuantMatrix::Gguf(_)) => anyhow::bail!("DFlash attn_kproj_q Gguf unsupported"),
                None => {
                    gpu0.gemm_bf16(
                        self.x_norm.ptr,
                        dl.attn_kproj.as_ref().unwrap().ptr,
                        self.conv_coeff.ptr,
                        DFLASH_BLOCK_SIZE,
                        h,
                        kproj_out,
                        kproj_out,
                    )?;
                }
            }
            if self.is_nvfp4 {
                gpu0.launch(
                    self.k.dflash_conv_prepare_quant_nvfp4,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.x_norm.ptr), Arg::P(self.conv_coeff.ptr), Arg::P(dl.attn_base.ptr),
                        Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr), Arg::I(h as i32),
                    ],
                )?;
                let qkv_nv = dl.qkv_proj.as_nvfp4();
                self.launch_nvfp4_on(
                    gpu0, false, qkv_nv.w_u8.ptr, qkv_nv.w_sf_tm.ptr, qkv_nv.tile_gscale.ptr,
                    self.x_u8.ptr, self.x_sf.ptr, 0, self.qkv_blk.ptr,
                    DFLASH_BLOCK_SIZE, q_full + 2 * kv_full, h,
                )?;
            } else {
                gpu0.launch(
                    self.k.dflash_conv_prepare_quant_i8_g256,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.x_norm.ptr), Arg::P(self.conv_coeff.ptr), Arg::P(dl.attn_base.ptr),
                        Arg::P(self.xq.ptr), Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr), Arg::I(h as i32),
                    ],
                )?;
                let qkv_fq = dl.qkv_proj.as_fq4();
                self.launch_fq4_on(
                    gpu0, false, qkv_fq.qw.ptr, qkv_fq.sc_off.ptr, qkv_fq.sc_off_gm.ptr,
                    self.xq.ptr, self.x_scale.ptr, self.x_gsum.ptr, self.qkv_blk.ptr,
                    DFLASH_BLOCK_SIZE, q_full + 2 * kv_full, h,
                )?;
            }

            gpu0.launch(
                self.k.dflash_block_qk_norm_rope,
                ((n_q + n_kv) as u32, DFLASH_BLOCK_SIZE as u32, 1),
                128,
                0,
                &[
                    Arg::P(self.qkv_blk.ptr), Arg::P(dl.q_norm.ptr), Arg::P(dl.k_norm.ptr),
                    Arg::P(self.q_rot.ptr), Arg::P(dl.k_blk.ptr), Arg::P(dl.v_blk.ptr),
                    Arg::P(self.pos_dev.ptr), Arg::I(n_q as i32), Arg::I(n_kv as i32),
                    Arg::F(500000.0f32), Arg::F(eps),
                ],
            )?;
            gpu0.launch(
                self.k.dflash_bidir_attn_tc_s1,
                (n_kv as u32, 4, DFLASH_ATTN_SPLITS as u32),
                128,
                0,
                &[
                    Arg::P(self.q_rot.ptr), Arg::P(dl.k_ring.ptr + ring_off), Arg::P(dl.v_ring.ptr + ring_off),
                    Arg::P(dl.k_blk.ptr), Arg::P(dl.v_blk.ptr),
                    Arg::P(self.df_part_o.ptr), Arg::P(self.df_part_ml.ptr),
                    Arg::P(self.pos_dev.ptr), Arg::I(n_q as i32), Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32), Arg::I(self.cfg.sliding_window as i32), Arg::F(scale),
                ],
            )?;

            if self.is_nvfp4 {
                gpu0.launch(
                    self.k.dflash_attn_merge_quant_nvfp4,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    512,
                    0,
                    &[
                        Arg::P(self.df_part_o.ptr), Arg::P(self.df_part_ml.ptr),
                        Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                        Arg::I(n_q as i32), Arg::I(DFLASH_ATTN_SPLITS as i32),
                    ],
                )?;
                let o_nv = dl.o_proj.as_nvfp4();
                self.launch_nvfp4_on(
                    gpu0, false, o_nv.w_u8.ptr, o_nv.w_sf_tm.ptr, o_nv.tile_gscale.ptr,
                    self.x_u8.ptr, self.x_sf.ptr, 0, self.sub_out.ptr,
                    DFLASH_BLOCK_SIZE, h, q_full,
                )?;
                let q_mode_attn = if self.use_q_kproj { 2i32 } else { 0i32 };
                gpu0.launch(
                    self.k.dflash_conv_finish_add_rmsnorm_nvfp4,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.sub_out.ptr), Arg::P(self.conv_coeff.ptr),
                        Arg::P(dl.attn_base.ptr + base_side1_off), Arg::P(self.res.ptr),
                        Arg::P(dl.post_norm.ptr), Arg::P(self.x_norm.ptr),
                        Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                        Arg::I(h as i32), Arg::F(eps), Arg::I(q_mode_attn),
                    ],
                )?;
            } else {
                gpu0.launch(
                    self.k.dflash_attn_merge_quant_i8_g256,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    512,
                    0,
                    &[
                        Arg::P(self.df_part_o.ptr), Arg::P(self.df_part_ml.ptr),
                        Arg::P(self.xq.ptr), Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr),
                        Arg::I(n_q as i32), Arg::I(DFLASH_ATTN_SPLITS as i32),
                    ],
                )?;
                let o_fq = dl.o_proj.as_fq4();
                self.launch_fq4_on(
                    gpu0, false, o_fq.qw.ptr, o_fq.sc_off.ptr, o_fq.sc_off_gm.ptr,
                    self.xq.ptr, self.x_scale.ptr, self.x_gsum.ptr, self.sub_out.ptr,
                    DFLASH_BLOCK_SIZE, h, q_full,
                )?;
                let q_mode_attn = if self.use_q_kproj { 2i32 } else { 0i32 };
                gpu0.launch(
                    self.k.dflash_conv_finish_add_rmsnorm,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.sub_out.ptr), Arg::P(self.conv_coeff.ptr),
                        Arg::P(dl.attn_base.ptr + base_side1_off), Arg::P(self.res.ptr),
                        Arg::P(dl.post_norm.ptr), Arg::P(self.x_norm.ptr),
                        Arg::P(self.xq.ptr), Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr),
                        Arg::I(h as i32), Arg::F(eps), Arg::I(q_mode_attn),
                    ],
                )?;
            }

            // 4. MLP DFlashGroupedConv prepare + quant -> asymmetric TP=2 gate_up -> SwiGLU -> down_proj!
            match &dl.mlp_kproj_q {
                Some(QuantMatrix::Nvfp4(kp)) => {
                    gpu0.launch(
                        self.k.gemm_nvfp4_mma_m16_bn64_f32,
                        ((kproj_out as u32).div_ceil(64), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(kp.w_u8.ptr), Arg::P(kp.w_sf_tm.ptr), Arg::P(kp.tile_gscale.ptr),
                            Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr), Arg::P(self.conv_coeff.ptr),
                            Arg::I(DFLASH_BLOCK_SIZE as i32), Arg::I(kproj_out as i32), Arg::I(h as i32),
                        ],
                    )?;
                }
                Some(QuantMatrix::Fq4(kp)) => {
                    gpu0.launch(
                        self.k.gemm_fq4_i8_mma_bn64_f32,
                        ((kproj_out as u32).div_ceil(64), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(kp.qw.ptr), Arg::P(kp.sc_off_gm.ptr),
                            Arg::P(self.xq.ptr), Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr),
                            Arg::P(self.conv_coeff.ptr),
                            Arg::I(DFLASH_BLOCK_SIZE as i32), Arg::I(kproj_out as i32), Arg::I(h as i32),
                        ],
                    )?;
                }
                Some(QuantMatrix::Gguf(_)) => anyhow::bail!("DFlash mlp_kproj_q Gguf unsupported"),
                None => {
                    gpu0.gemm_bf16(
                        self.x_norm.ptr,
                        dl.mlp_kproj.as_ref().unwrap().ptr,
                        self.conv_coeff.ptr,
                        DFLASH_BLOCK_SIZE,
                        h,
                        kproj_out,
                        kproj_out,
                    )?;
                }
            }
            let slot = SYNC_SLOT_DF_MLP + l;
            let local_i = dl.mlp_gu.n() / 2;
            if self.is_nvfp4 {
                gpu0.launch(
                    self.k.dflash_conv_prepare_quant_nvfp4,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.x_norm.ptr), Arg::P(self.conv_coeff.ptr), Arg::P(dl.mlp_base.ptr),
                        Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr), Arg::I(h as i32),
                    ],
                )?;
                if let Some(ex) = ex {
                    publish(ex, DFLASH_BLOCK_SIZE, slot)?;
                }
                let gu_nv = dl.mlp_gu.as_nvfp4();
                self.launch_nvfp4_on(
                    gpu0, false, gu_nv.w_u8.ptr, gu_nv.w_sf_tm.ptr, gu_nv.tile_gscale.ptr,
                    self.x_u8.ptr, self.x_sf.ptr, 0, self.mlp_gu_out.ptr,
                    DFLASH_BLOCK_SIZE, gu_nv.n, h,
                )?;
                gpu0.launch(
                    self.k.swiglu_quant_nvfp4,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    512,
                    0,
                    &[
                        Arg::P(self.mlp_gu_out.ptr), Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                        Arg::P(0), Arg::I(local_i as i32),
                    ],
                )?;
                let dn_nv = dl.mlp_dn.as_nvfp4();
                self.launch_nvfp4_on(
                    gpu0, false, dn_nv.w_u8.ptr, dn_nv.w_sf_tm.ptr, dn_nv.tile_gscale.ptr,
                    self.x_u8.ptr, self.x_sf.ptr, 0, self.sub_out.ptr,
                    DFLASH_BLOCK_SIZE, h, local_i,
                )?;
            } else {
                gpu0.launch(
                    self.k.dflash_conv_prepare_quant_i8_g256,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.x_norm.ptr), Arg::P(self.conv_coeff.ptr), Arg::P(dl.mlp_base.ptr),
                        Arg::P(self.xq.ptr), Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr), Arg::I(h as i32),
                    ],
                )?;
                if let Some(ex) = ex {
                    publish(ex, DFLASH_BLOCK_SIZE, slot)?;
                }
                let gu_fq = dl.mlp_gu.as_fq4();
                self.launch_fq4_on(
                    gpu0, false, gu_fq.qw.ptr, gu_fq.sc_off.ptr, gu_fq.sc_off_gm.ptr,
                    self.xq.ptr, self.x_scale.ptr, self.x_gsum.ptr, self.mlp_gu_out.ptr,
                    DFLASH_BLOCK_SIZE, gu_fq.n, h,
                )?;
                gpu0.launch(
                    self.k.swiglu_quant_i8_g256,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    512,
                    0,
                    &[
                        Arg::P(self.mlp_gu_out.ptr), Arg::P(self.xq.ptr),
                        Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr), Arg::I(local_i as i32),
                    ],
                )?;
                let dn_fq = dl.mlp_dn.as_fq4();
                self.launch_fq4_on(
                    gpu0, false, dn_fq.qw.ptr, dn_fq.sc_off.ptr, dn_fq.sc_off_gm.ptr,
                    self.xq.ptr, self.x_scale.ptr, self.x_gsum.ptr, self.sub_out.ptr,
                    DFLASH_BLOCK_SIZE, h, local_i,
                )?;
            }

            if let Some(ex) = ex {
                let ping = l & 1;
                let peer_buf = ex.buf_g1_to_g0(ping);
                gpu0.wait_value(ex.flag_g1_to_g0(slot), flag_val)?;
                gpu0.launch(
                    self.k.tp2_add_q8_to_bf16_inplace,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.sub_out.ptr),
                        Arg::P(peer_buf),
                        Arg::P(peer_buf + SLOT_SC_OFFSET as u64),
                        Arg::I(h as i32),
                    ],
                )?;
            }

            // 5. MLP conv finish + residual add + NEXT input_layernorm (or final norm + quant slots 1..15!)
            let is_last = l + 1 == self.layers.len();
            let next_norm_ptr = if is_last { self.norm.ptr } else { self.layers[l + 1].in_norm.ptr };
            let q_mode_mlp = if is_last { 1i32 } else if self.use_q_kproj { 2i32 } else { 0i32 };
            if self.is_nvfp4 {
                gpu0.launch(
                    self.k.dflash_conv_finish_add_rmsnorm_nvfp4,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.sub_out.ptr), Arg::P(self.conv_coeff.ptr),
                        Arg::P(dl.mlp_base.ptr + base_side1_off), Arg::P(self.res.ptr),
                        Arg::P(next_norm_ptr), Arg::P(self.x_norm.ptr),
                        Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                        Arg::I(h as i32), Arg::F(eps), Arg::I(q_mode_mlp),
                    ],
                )?;
            } else {
                gpu0.launch(
                    self.k.dflash_conv_finish_add_rmsnorm,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.sub_out.ptr), Arg::P(self.conv_coeff.ptr),
                        Arg::P(dl.mlp_base.ptr + base_side1_off), Arg::P(self.res.ptr),
                        Arg::P(next_norm_ptr), Arg::P(self.x_norm.ptr),
                        Arg::P(self.xq.ptr), Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr),
                        Arg::I(h as i32), Arg::F(eps), Arg::I(q_mode_mlp),
                    ],
                )?;
            }
        }

        // 6. 2-GPU Split Q2/FQ4/NVFP4/GGML lm_head + CandidateSelector hidden_proj!
        if let Some(ex) = ex {
            if lm_head_lo.is_gguf() {
                let total_elems = DFLASH_NUM_SLOTS * h;
                let n8 = (total_elems / 8) as u32;
                gpu0.launch(
                    self.k.tp2_publish_bf16_wc,
                    (n8.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.x_norm.ptr + (h * 2) as u64),
                        Arg::P(ex.df_xq_g0_to_g1()),
                        Arg::I(total_elems as i32),
                    ],
                )?;
                gpu0.write_value(ex.flag_g0_to_g1(SYNC_SLOT_DF_XQ), flag_val)?;
            } else {
                publish(ex, DFLASH_NUM_SLOTS, SYNC_SLOT_DF_XQ)?;
            }

            // Run GPU0 half + sel_hproj while GPU1 runs lm_head_hi in parallel!
            self.enqueue_g0_head_half(gpu0, lm_head_lo, q2_lo, self.tk_v0.ptr, self.tk_i0.ptr)?;
            gpu0.gemm_bf16(
                self.x_norm.ptr + (h * 2) as u64,
                self.sel_hproj.ptr,
                self.proj_h.ptr,
                DFLASH_NUM_SLOTS,
                h,
                256,
                256,
            )?;

            gpu0.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val)?;
            gpu0.launch(
                self.k.dflash_merge_two_halves_top16,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                32,
                0,
                &[
                    Arg::P(self.tk_v0.ptr),
                    Arg::P(self.tk_i0.ptr),
                    Arg::P(ex.df_topk_val_g1()),
                    Arg::P(ex.df_topk_id_g1()),
                    Arg::P(self.cand_v.ptr),
                    Arg::P(self.cand_i.ptr),
                ],
            )?;
        } else {
            self.enqueue_g0_head_half(gpu0, lm_head_lo, q2_lo, self.cand_v.ptr, self.cand_i.ptr)?;
            gpu0.gemm_bf16(
                self.x_norm.ptr + (h * 2) as u64,
                self.sel_hproj.ptr,
                self.proj_h.ptr,
                DFLASH_NUM_SLOTS,
                h,
                256,
                256,
            )?;
        }

        // 7. CandidateSelector 15x16x16 bilinear transition lattice (1 CTA/slot!) + in-graph async D2H!
        gpu0.launch(
            self.k.dflash_selector_scores,
            (DFLASH_NUM_SLOTS as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.sel_pred.dev_ptr()),
                Arg::P(self.sel_succ.dev_ptr()),
                Arg::P(self.proj_h.ptr),
                Arg::P(self.cand_i.ptr),
                Arg::P(self.cand_v.ptr),
                Arg::P(self.anchor_dev.ptr),
                Arg::P(self.scores.ptr),
            ],
        )?;
        let cand_slice = unsafe {
            std::slice::from_raw_parts_mut(
                self.host_cand_i.host_ptr() as *mut i32,
                DFLASH_NUM_SLOTS * DFLASH_TOP_K,
            )
        };
        let score_slice = unsafe {
            std::slice::from_raw_parts_mut(
                self.host_scores.host_ptr() as *mut f32,
                DFLASH_NUM_SLOTS * DFLASH_TOP_K * DFLASH_TOP_K,
            )
        };
        gpu0.dtoh_async(cand_slice, self.cand_i.ptr)?;
        gpu0.dtoh_async(score_slice, self.scores.ptr)?;
        Ok(())
    }

    /// Draft 15 tokens + full 15x16x16 CandidateSelector lattice starting after `anchor_id` at `block_pos` (slot 0).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &mut self,
        gpu0: &Gpu,
        gpu1: Option<&Gpu>,
        embed: &HostEmbedTable,
        lm_head_lo: &QuantMatrix,
        q2_lo: Option<&Q2LmHead>,
        lm_head_hi: Option<&QuantMatrix>,
        q2_hi: Option<&Q2LmHead>,
        vocab_offset_hi: usize,
        ex: Option<&mut Tp2Exchange>,
        anchor_id: u32,
        block_pos: usize,
        temperature: f32,
        uniforms: &[f32; DFLASH_NUM_SLOTS],
        use_graphs: bool,
    ) -> Result<DraftBlockResult> {
        self.draft_block_slot(
            gpu0, gpu1, embed, lm_head_lo, q2_lo, lm_head_hi, q2_hi, vocab_offset_hi,
            ex, anchor_id, block_pos, temperature, uniforms, use_graphs, 0,
        )
    }

    /// Draft 15 tokens for batch slot `slot` (`0` or `1`) using its dedicated captured CUDA Graph!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_slot(
        &mut self,
        gpu0: &Gpu,
        gpu1: Option<&Gpu>,
        embed: &HostEmbedTable,
        lm_head_lo: &QuantMatrix,
        q2_lo: Option<&Q2LmHead>,
        lm_head_hi: Option<&QuantMatrix>,
        q2_hi: Option<&Q2LmHead>,
        vocab_offset_hi: usize,
        mut ex: Option<&mut Tp2Exchange>,
        anchor_id: u32,
        block_pos: usize,
        temperature: f32,
        uniforms: &[f32; DFLASH_NUM_SLOTS],
        use_graphs: bool,
        slot: usize,
    ) -> Result<DraftBlockResult> {
        assert!(slot < self.batch_slots);
        let h = self.cfg.hidden_size;
        {
            let dst: &mut [u16] = self.host_anchor_emb.as_mut_slice();
            embed.gather_into(&[anchor_id], &mut dst[..h]);
        }
        let pos_i32 = block_pos as i32;
        let anchor_i32 = anchor_id as i32;
        gpu0.htod_ptr(self.anchor_emb_dev.ptr, self.host_anchor_emb.host_ptr(), h * 2)?;
        gpu0.htod_async(self.pos_dev.ptr, &[pos_i32])?;
        gpu0.htod_async(self.anchor_dev.ptr, &[anchor_i32])?;

        if use_graphs {
            if self.draft_graph_g0[slot].is_none() {
                gpu0.begin_capture()?;
                self.enqueue_draft_core_g0(gpu0, lm_head_lo, q2_lo, ex.as_deref(), 1, slot)?;
                self.draft_graph_g0[slot] = Some(gpu0.end_capture()?);

                if self.draft_graph_g1.is_none() {
                    if let (Some(g1), Some(lm_hi), Some(ex_ref)) = (gpu1, lm_head_hi, ex.as_deref()) {
                        g1.begin_capture()?;
                        self.enqueue_g1_draft(g1, lm_hi, q2_hi, vocab_offset_hi, ex_ref, 1)?;
                        self.draft_graph_g1 = Some(g1.end_capture()?);
                    }
                }
            }
            if let Some(ex_mut) = ex.as_deref_mut() {
                unsafe {
                    let f0 = ex_mut.flags_buf.host_ptr().add(crate::handoff::OFF_FLAGS_G0_TO_G1 + SYNC_SLOT_DF_XQ * 64) as *mut u32;
                    let f1 = ex_mut.flags_buf.host_ptr().add(crate::handoff::OFF_FLAGS_G1_TO_G0 + SYNC_SLOT_DF_TOPK * 64) as *mut u32;
                    for layer in 0..self.layers.len() {
                        let offset = (SYNC_SLOT_DF_MLP + layer) * 64;
                        let flags = ex_mut.flags_buf.host_ptr();
                        std::ptr::write_volatile(flags.add(crate::handoff::OFF_FLAGS_G0_TO_G1 + offset) as *mut u32, 0);
                        std::ptr::write_volatile(flags.add(crate::handoff::OFF_FLAGS_G1_TO_G0 + offset) as *mut u32, 0);
                    }
                    std::ptr::write_volatile(f0, 0);
                    std::ptr::write_volatile(f1, 0);
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                }
            }
            // GPU1 waits for the first MLP input before processing its slices and head.
            if let (Some(g1), Some(gr1)) = (gpu1, self.draft_graph_g1.as_ref()) {
                g1.launch_graph(gr1)?;
            }
            gpu0.launch_graph(self.draft_graph_g0[slot].as_ref().unwrap())?;
        } else {
            let flag_val = ex.as_deref_mut().map(|e| e.next_epoch()).unwrap_or(1);
            if let (Some(g1), Some(lm_hi), Some(ex_ref)) = (gpu1, lm_head_hi, ex.as_deref()) {
                self.enqueue_g1_draft(g1, lm_hi, q2_hi, vocab_offset_hi, ex_ref, flag_val)?;
            }
            self.enqueue_draft_core_g0(gpu0, lm_head_lo, q2_lo, ex.as_deref(), flag_val, slot)?;
        }

        gpu0.sync()?;
        if let Some(g1) = gpu1 {
            g1.sync()?;
        }

        let cands_raw: &[i32] = self.host_cand_i.as_slice();
        let scores_raw: &[f32] = self.host_scores.as_slice();
        let mut cand_ids = [[0u32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
        let mut scores = [[[0.0f32; DFLASH_TOP_K]; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
        for e in 0..DFLASH_NUM_SLOTS {
            for c in 0..DFLASH_TOP_K {
                cand_ids[e][c] = cands_raw[e * DFLASH_TOP_K + c] as u32;
            }
            for p in 0..DFLASH_TOP_K {
                let base = (e * DFLASH_TOP_K + p) * DFLASH_TOP_K;
                scores[e][p].copy_from_slice(&scores_raw[base..base + DFLASH_TOP_K]);
            }
        }
        let (draft_ids, q_probs) = selector_markov_walk(&cand_ids, &scores, temperature, uniforms);
        Ok(DraftBlockResult {
            draft_ids,
            cand_ids,
            q_probs,
            scores,
        })
    }

    /// Batched GPU1 companion pass for `batch_n in 2..=4` (`M = 32/48/64` MLP + `N = 30/45/60` lm_head)!
    fn enqueue_g1_draft_batch(
        &self,
        gpu1: &Gpu,
        lm_head_hi: &QuantMatrix,
        vocab_offset: usize,
        ex: &Tp2Exchange,
        flag_val: u32,
        batch_n: usize,
    ) -> Result<()> {
        assert!(self.is_nvfp4 && (2..=4).contains(&batch_n));
        let k1 = self.k_g1.as_ref().unwrap();
        let h = self.cfg.hidden_size;
        let m = batch_n * DFLASH_BLOCK_SIZE;
        let n_slots = batch_n * DFLASH_NUM_SLOTS;
        let xu1 = self.g1_x_u8.as_ref().unwrap();
        let xs1 = self.g1_x_sf.as_ref().unwrap();
        let gu = self.g1_gu_out.as_ref().unwrap();
        let dn_u8 = self.g1_dn_x_u8.as_ref().unwrap();
        let dn_sf = self.g1_dn_x_sf.as_ref().unwrap();
        let sub_out = self.g1_sub_out.as_ref().unwrap();

        let pull_nv = |rows: usize, slot: usize| -> Result<()> {
            gpu1.wait_value(ex.flag_g0_to_g1(slot), flag_val)?;
            let n_u4 = ((rows * (h / 2)) / 16) as u32;
            gpu1.launch(
                k1.tp2_pull_df_nvfp4_to_vram,
                (n_u4.div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(ex.df_xq_g0_to_g1()),
                    Arg::P(ex.df_xq_g0_to_g1() + DF_NVFP4_SF_OFFSET as u64),
                    Arg::P(xu1.ptr),
                    Arg::P(xs1.ptr),
                    Arg::I(rows as i32),
                    Arg::I(h as i32),
                ],
            )
        };

        for (l, dl) in self.layers.iter().enumerate() {
            let w_gu = dl.peer_gu.as_ref().unwrap().as_nvfp4();
            let w_dn = dl.peer_dn.as_ref().unwrap().as_nvfp4();
            let slot = SYNC_SLOT_DF_MLP + l;
            let ping = l & 1;
            let peer_i = w_gu.n / 2;
            pull_nv(m, slot)?;
            if m <= 32 {
                gpu1.launch(
                    k1.gemm_nvfp4_mma_m32_bn64,
                    ((w_gu.n / 64) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(w_gu.w_u8.ptr), Arg::P(w_gu.w_sf_tm.ptr), Arg::P(w_gu.tile_gscale.ptr),
                        Arg::P(xu1.ptr), Arg::P(xs1.ptr), Arg::P(gu.ptr),
                        Arg::I(m as i32), Arg::I(w_gu.n as i32), Arg::I(h as i32),
                    ],
                )?;
            } else {
                gpu1.launch(
                    k1.gemm_nvfp4_mma_m64_bn64,
                    (1, (w_gu.n / 64) as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(w_gu.w_u8.ptr), Arg::P(w_gu.w_sf_tm.ptr), Arg::P(w_gu.tile_gscale.ptr),
                        Arg::P(xu1.ptr), Arg::P(xs1.ptr), Arg::P(gu.ptr),
                        Arg::I(m as i32), Arg::I(w_gu.n as i32), Arg::I(h as i32),
                    ],
                )?;
            }
            gpu1.launch(
                k1.swiglu_quant_nvfp4,
                (m as u32, 1, 1),
                512,
                0,
                &[
                    Arg::P(gu.ptr), Arg::P(dn_u8.ptr), Arg::P(dn_sf.ptr),
                    Arg::P(0), Arg::I(peer_i as i32),
                ],
            )?;
            let buf = ex.buf_g1_to_g0(ping);
            if m <= 32 {
                gpu1.launch(
                    k1.gemm_nvfp4_mma_m32_bn64_q8,
                    ((w_dn.n / 64) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(w_dn.w_u8.ptr), Arg::P(w_dn.w_sf_tm.ptr), Arg::P(w_dn.tile_gscale.ptr),
                        Arg::P(dn_u8.ptr), Arg::P(dn_sf.ptr), Arg::P(sub_out.ptr),
                        Arg::I(m as i32), Arg::I(w_dn.n as i32), Arg::I(peer_i as i32),
                        Arg::P(buf), Arg::P(buf + SLOT_SC_OFFSET as u64),
                    ],
                )?;
            } else {
                gpu1.launch(
                    k1.gemm_nvfp4_mma_m64_bn64,
                    (1, (w_dn.n / 64) as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(w_dn.w_u8.ptr), Arg::P(w_dn.w_sf_tm.ptr), Arg::P(w_dn.tile_gscale.ptr),
                        Arg::P(dn_u8.ptr), Arg::P(dn_sf.ptr), Arg::P(sub_out.ptr),
                        Arg::I(m as i32), Arg::I(w_dn.n as i32), Arg::I(peer_i as i32),
                    ],
                )?;
                gpu1.launch(
                    k1.tp2_publish_q8_wc,
                    (((h * m) as u32).div_ceil(1024), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(sub_out.ptr),
                        Arg::P(buf),
                        Arg::P(buf + SLOT_SC_OFFSET as u64),
                        Arg::I((h * m) as i32),
                    ],
                )?;
            }
            gpu1.write_value(ex.flag_g1_to_g0(slot), flag_val)?;
        }

        pull_nv(n_slots, SYNC_SLOT_DF_XQ)?;
        let lm_nv = lm_head_hi.as_nvfp4();
        let pv = self.g1_tk_part_v.as_ref().unwrap();
        let pi = self.g1_tk_part_i.as_ref().unwrap();
        let lm_ctas = gpu1.lm_head_ctas();
        let lm_kern = if n_slots <= 32 {
            k1.lm_head_nvfp4_mma_bm32_bn64_topk
        } else {
            k1.lm_head_nvfp4_mma_bm64_bn64_topk
        };
        gpu1.launch(
            lm_kern,
            (lm_ctas as u32, 1, 1),
            128,
            0,
            &[
                Arg::P(lm_nv.w_u8.ptr), Arg::P(lm_nv.w_sf_tm.ptr), Arg::P(lm_nv.tile_gscale.ptr),
                Arg::P(xu1.ptr), Arg::P(xs1.ptr),
                Arg::P(pv.ptr), Arg::P(pi.ptr),
                Arg::I(n_slots as i32), Arg::I(lm_nv.n as i32), Arg::I(lm_nv.k as i32),
                Arg::I(vocab_offset as i32), Arg::F(1.0f32), Arg::F(0.0f32),
            ],
        )?;
        gpu1.launch(
            k1.topk64_stage2,
            (n_slots as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(pv.ptr), Arg::P(pi.ptr),
                Arg::P(ex.df_topk_val_g1()), Arg::P(ex.df_topk_id_g1()),
                Arg::I((lm_ctas * 4) as i32), Arg::I(DFLASH_TOP_K as i32),
            ],
        )?;
        gpu1.write_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val)
    }

    /// Batched GPU0 core for `batch_n in 2..=4` (`M = 32/48/64` in ONE weight read, CUDA-Graph capturable!).
    fn enqueue_draft_batch_g0(
        &self,
        gpu0: &Gpu,
        lm_head_lo: &QuantMatrix,
        ex: Option<&Tp2Exchange>,
        flag_val: u32,
        batch_n: usize,
    ) -> Result<()> {
        assert!(self.is_nvfp4 && (2..=4).contains(&batch_n));
        let h = self.cfg.hidden_size;
        let n_q = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let q_full = n_q * self.cfg.head_dim;
        let kv_full = n_kv * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let kproj_out = 4 * (h / 16);
        let base_side1_off = (2 * h * 2) as u64;
        let m = batch_n * DFLASH_BLOCK_SIZE;
        let n_slots = batch_n * DFLASH_NUM_SLOTS;
        let ring_slot_elems = (self.ring_slot_bytes / 2) as u64;

        let publish = |ex: &Tp2Exchange, rows: usize, slot: usize| -> Result<()> {
            let n_u4 = ((rows * (h / 2)) / 16) as u32;
            gpu0.launch(
                self.k.tp2_publish_df_nvfp4_wc,
                (n_u4.div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(self.x_u8.ptr),
                    Arg::P(self.x_sf.ptr),
                    Arg::P(ex.df_xq_g0_to_g1()),
                    Arg::P(ex.df_xq_g0_to_g1() + DF_NVFP4_SF_OFFSET as u64),
                    Arg::I(rows as i32),
                    Arg::I(h as i32),
                ],
            )?;
            gpu0.write_value(ex.flag_g0_to_g1(slot), flag_val)
        };

        gpu0.launch(
            self.k.dflash_init_block_res,
            (m as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.anchor_emb_dev.ptr),
                Arg::P(self.mask_emb_dev.ptr),
                Arg::P(self.res.ptr),
                Arg::I(h as i32),
            ],
        )?;

        let (u_ptr, s_ptr) = if self.use_q_kproj { (self.x_u8.ptr, self.x_sf.ptr) } else { (0, 0) };
        gpu0.launch(
            self.k.dflash_rmsnorm_bf16_nvfp4,
            (m as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.res.ptr),
                Arg::P(self.layers[0].in_norm.ptr),
                Arg::P(self.x_norm.ptr),
                Arg::P(u_ptr),
                Arg::P(s_ptr),
                Arg::I(h as i32),
                Arg::F(eps),
            ],
        )?;

        for l in 0..self.layers.len() {
            let dl = &self.layers[l];
            match &dl.attn_kproj_q {
                Some(QuantMatrix::Nvfp4(kp)) => {
                    gpu0.launch(
                        self.k.gemm_nvfp4_mma_m32_bn64_f32,
                        ((kproj_out as u32).div_ceil(64), (m as u32).div_ceil(32), 1),
                        128,
                        0,
                        &[
                            Arg::P(kp.w_u8.ptr), Arg::P(kp.w_sf_tm.ptr), Arg::P(kp.tile_gscale.ptr),
                            Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr), Arg::P(self.conv_coeff.ptr),
                            Arg::I(m as i32), Arg::I(kproj_out as i32), Arg::I(h as i32),
                        ],
                    )?;
                }
                _ => {
                    gpu0.gemm_bf16(
                        self.x_norm.ptr,
                        dl.attn_kproj.as_ref().unwrap().ptr,
                        self.conv_coeff.ptr,
                        m,
                        h,
                        kproj_out,
                        kproj_out,
                    )?;
                }
            }
            gpu0.launch(
                self.k.dflash_conv_prepare_quant_nvfp4,
                (m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.x_norm.ptr), Arg::P(self.conv_coeff.ptr), Arg::P(dl.attn_base.ptr),
                    Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr), Arg::I(h as i32),
                ],
            )?;
            let qkv_nv = dl.qkv_proj.as_nvfp4();
            self.launch_nvfp4_on(
                gpu0, false, qkv_nv.w_u8.ptr, qkv_nv.w_sf_tm.ptr, qkv_nv.tile_gscale.ptr,
                self.x_u8.ptr, self.x_sf.ptr, 0, self.qkv_blk.ptr,
                m, q_full + 2 * kv_full, h,
            )?;
            gpu0.launch(
                self.k.dflash_block_qk_norm_rope,
                ((n_q + n_kv) as u32, m as u32, 1),
                128,
                0,
                &[
                    Arg::P(self.qkv_blk.ptr), Arg::P(dl.q_norm.ptr), Arg::P(dl.k_norm.ptr),
                    Arg::P(self.q_rot.ptr), Arg::P(dl.k_blk.ptr), Arg::P(dl.v_blk.ptr),
                    Arg::P(self.pos_dev.ptr), Arg::I(n_q as i32), Arg::I(n_kv as i32),
                    Arg::F(500000.0f32), Arg::F(eps),
                ],
            )?;
            gpu0.launch(
                self.k.dflash_bidir_attn_tc_s1_b,
                (n_kv as u32, (batch_n * 4) as u32, DFLASH_ATTN_SPLITS as u32),
                128,
                0,
                &[
                    Arg::P(self.q_rot.ptr), Arg::P(dl.k_ring.ptr), Arg::P(dl.v_ring.ptr),
                    Arg::P(dl.k_blk.ptr), Arg::P(dl.v_blk.ptr),
                    Arg::P(self.df_part_o.ptr), Arg::P(self.df_part_ml.ptr),
                    Arg::P(self.pos_dev.ptr), Arg::I(n_q as i32), Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32), Arg::I(self.cfg.sliding_window as i32), Arg::F(scale),
                    Arg::U64(ring_slot_elems),
                ],
            )?;
            gpu0.launch(
                self.k.dflash_attn_merge_quant_nvfp4,
                (m as u32, 1, 1),
                512,
                0,
                &[
                    Arg::P(self.df_part_o.ptr), Arg::P(self.df_part_ml.ptr),
                    Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                    Arg::I(n_q as i32), Arg::I(DFLASH_ATTN_SPLITS as i32),
                ],
            )?;
            let o_nv = dl.o_proj.as_nvfp4();
            self.launch_nvfp4_on(
                gpu0, false, o_nv.w_u8.ptr, o_nv.w_sf_tm.ptr, o_nv.tile_gscale.ptr,
                self.x_u8.ptr, self.x_sf.ptr, 0, self.sub_out.ptr,
                m, h, q_full,
            )?;
            let q_mode_attn = if self.use_q_kproj { 2i32 } else { 0i32 };
            gpu0.launch(
                self.k.dflash_conv_finish_add_rmsnorm_nvfp4,
                (m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.sub_out.ptr), Arg::P(self.conv_coeff.ptr),
                    Arg::P(dl.attn_base.ptr + base_side1_off), Arg::P(self.res.ptr),
                    Arg::P(dl.post_norm.ptr), Arg::P(self.x_norm.ptr),
                    Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                    Arg::I(h as i32), Arg::F(eps), Arg::I(q_mode_attn),
                ],
            )?;

            match &dl.mlp_kproj_q {
                Some(QuantMatrix::Nvfp4(kp)) => {
                    gpu0.launch(
                        self.k.gemm_nvfp4_mma_m32_bn64_f32,
                        ((kproj_out as u32).div_ceil(64), (m as u32).div_ceil(32), 1),
                        128,
                        0,
                        &[
                            Arg::P(kp.w_u8.ptr), Arg::P(kp.w_sf_tm.ptr), Arg::P(kp.tile_gscale.ptr),
                            Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr), Arg::P(self.conv_coeff.ptr),
                            Arg::I(m as i32), Arg::I(kproj_out as i32), Arg::I(h as i32),
                        ],
                    )?;
                }
                _ => {
                    gpu0.gemm_bf16(
                        self.x_norm.ptr,
                        dl.mlp_kproj.as_ref().unwrap().ptr,
                        self.conv_coeff.ptr,
                        m,
                        h,
                        kproj_out,
                        kproj_out,
                    )?;
                }
            }
            let sync_slot = SYNC_SLOT_DF_MLP + l;
            let local_i = dl.mlp_gu.n() / 2;
            gpu0.launch(
                self.k.dflash_conv_prepare_quant_nvfp4,
                (m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.x_norm.ptr), Arg::P(self.conv_coeff.ptr), Arg::P(dl.mlp_base.ptr),
                    Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr), Arg::I(h as i32),
                ],
            )?;
            if let Some(ex) = ex {
                publish(ex, m, sync_slot)?;
            }
            let gu_nv = dl.mlp_gu.as_nvfp4();
            self.launch_nvfp4_on(
                gpu0, false, gu_nv.w_u8.ptr, gu_nv.w_sf_tm.ptr, gu_nv.tile_gscale.ptr,
                self.x_u8.ptr, self.x_sf.ptr, 0, self.mlp_gu_out.ptr,
                m, gu_nv.n, h,
            )?;
            gpu0.launch(
                self.k.swiglu_quant_nvfp4,
                (m as u32, 1, 1),
                512,
                0,
                &[
                    Arg::P(self.mlp_gu_out.ptr), Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                    Arg::P(0), Arg::I(local_i as i32),
                ],
            )?;
            let dn_nv = dl.mlp_dn.as_nvfp4();
            self.launch_nvfp4_on(
                gpu0, false, dn_nv.w_u8.ptr, dn_nv.w_sf_tm.ptr, dn_nv.tile_gscale.ptr,
                self.x_u8.ptr, self.x_sf.ptr, 0, self.sub_out.ptr,
                m, h, local_i,
            )?;
            if let Some(ex) = ex {
                let ping = l & 1;
                let peer_buf = ex.buf_g1_to_g0(ping);
                gpu0.wait_value(ex.flag_g1_to_g0(sync_slot), flag_val)?;
                gpu0.launch(
                    self.k.tp2_add_q8_to_bf16_inplace,
                    (m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.sub_out.ptr),
                        Arg::P(peer_buf),
                        Arg::P(peer_buf + SLOT_SC_OFFSET as u64),
                        Arg::I(h as i32),
                    ],
                )?;
            }
            let is_last = l + 1 == self.layers.len();
            let next_norm_ptr = if is_last { self.norm.ptr } else { self.layers[l + 1].in_norm.ptr };
            let q_mode_mlp = if is_last { 1i32 } else if self.use_q_kproj { 2i32 } else { 0i32 };
            gpu0.launch(
                self.k.dflash_conv_finish_add_rmsnorm_nvfp4,
                (m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.sub_out.ptr), Arg::P(self.conv_coeff.ptr),
                    Arg::P(dl.mlp_base.ptr + base_side1_off), Arg::P(self.res.ptr),
                    Arg::P(next_norm_ptr), Arg::P(self.x_norm.ptr),
                    Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                    Arg::I(h as i32), Arg::F(eps), Arg::I(q_mode_mlp),
                ],
            )?;
        }

        // 2-GPU split NVFP4 lm_head across all `n_slots = B * 15` rows in ONE single weight pass!
        let nv = lm_head_lo.as_nvfp4();
        let lm_ctas = gpu0.lm_head_ctas();
        let lm_kern = if n_slots <= 32 {
            self.k.lm_head_nvfp4_mma_bm32_bn64_topk
        } else {
            self.k.lm_head_nvfp4_mma_bm64_bn64_topk
        };
        if let Some(ex) = ex {
            publish(ex, n_slots, SYNC_SLOT_DF_XQ)?;
            gpu0.launch(
                lm_kern,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(nv.w_u8.ptr), Arg::P(nv.w_sf_tm.ptr), Arg::P(nv.tile_gscale.ptr),
                    Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                    Arg::P(self.tk_part_v.ptr), Arg::P(self.tk_part_i.ptr),
                    Arg::I(n_slots as i32), Arg::I(nv.n as i32), Arg::I(nv.k as i32),
                    Arg::I(0), Arg::F(1.0f32), Arg::F(0.0f32),
                ],
            )?;
            gpu0.launch(
                self.k.topk64_stage2,
                (n_slots as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.tk_part_v.ptr), Arg::P(self.tk_part_i.ptr),
                    Arg::P(self.tk_v0.ptr), Arg::P(self.tk_i0.ptr),
                    Arg::I((lm_ctas * 4) as i32), Arg::I(DFLASH_TOP_K as i32),
                ],
            )?;
            gpu0.gemm_bf16(self.x_norm.ptr, self.sel_hproj.ptr, self.proj_h.ptr, m, h, 256, 256)?;
            gpu0.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val)?;
            gpu0.launch(
                self.k.dflash_merge_two_halves_top16,
                (n_slots as u32, 1, 1),
                32,
                0,
                &[
                    Arg::P(self.tk_v0.ptr), Arg::P(self.tk_i0.ptr),
                    Arg::P(ex.df_topk_val_g1()), Arg::P(ex.df_topk_id_g1()),
                    Arg::P(self.cand_v.ptr), Arg::P(self.cand_i.ptr),
                ],
            )?;
        } else {
            gpu0.launch(
                lm_kern,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(nv.w_u8.ptr), Arg::P(nv.w_sf_tm.ptr), Arg::P(nv.tile_gscale.ptr),
                    Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                    Arg::P(self.tk_part_v.ptr), Arg::P(self.tk_part_i.ptr),
                    Arg::I(n_slots as i32), Arg::I(nv.n as i32), Arg::I(nv.k as i32),
                    Arg::I(0), Arg::F(1.0f32), Arg::F(0.0f32),
                ],
            )?;
            gpu0.launch(
                self.k.topk64_stage2,
                (n_slots as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.tk_part_v.ptr), Arg::P(self.tk_part_i.ptr),
                    Arg::P(self.cand_v.ptr), Arg::P(self.cand_i.ptr),
                    Arg::I((lm_ctas * 4) as i32), Arg::I(DFLASH_TOP_K as i32),
                ],
            )?;
            gpu0.gemm_bf16(self.x_norm.ptr, self.sel_hproj.ptr, self.proj_h.ptr, m, h, 256, 256)?;
        }

        gpu0.launch(
            self.k.dflash_selector_scores_b,
            (DFLASH_NUM_SLOTS as u32, batch_n as u32, 1),
            256,
            0,
            &[
                Arg::P(self.sel_pred.dev_ptr()),
                Arg::P(self.sel_succ.dev_ptr()),
                Arg::P(self.proj_h.ptr),
                Arg::P(self.cand_i.ptr),
                Arg::P(self.cand_v.ptr),
                Arg::P(self.anchor_dev.ptr),
                Arg::P(self.scores.ptr),
            ],
        )?;
        let cand_slice = unsafe {
            std::slice::from_raw_parts_mut(
                self.host_cand_i.host_ptr() as *mut i32,
                n_slots * DFLASH_TOP_K,
            )
        };
        let score_slice = unsafe {
            std::slice::from_raw_parts_mut(
                self.host_scores.host_ptr() as *mut f32,
                n_slots * DFLASH_TOP_K * DFLASH_TOP_K,
            )
        };
        gpu0.dtoh_async(cand_slice, self.cand_i.ptr)?;
        gpu0.dtoh_async(score_slice, self.scores.ptr)?;
        Ok(())
    }

    /// Single-pass Batched DFlash-2 for `B in 2..=4` concurrent requests (`M=32/48/64` CUDA Graph)!
    /// Cuts `B=2` draft latency from `6.3 ms -> ~3.7 ms` and `B=4` from `12.6 ms -> ~4.5 ms`!
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn draft_block_batch(
        &mut self,
        gpu0: &Gpu,
        gpu1: Option<&Gpu>,
        embed: &HostEmbedTable,
        lm_head_lo: &QuantMatrix,
        lm_head_hi: Option<&QuantMatrix>,
        vocab_offset_hi: usize,
        mut ex: Option<&mut Tp2Exchange>,
        items: &[(usize, u32, usize, f32, [f32; DFLASH_NUM_SLOTS])],
        use_graphs: bool,
    ) -> Result<Vec<DraftBlockResult>> {
        let b = items.len();
        anyhow::ensure!((2..=4).contains(&b) && b <= self.batch_slots && self.is_nvfp4);
        let h = self.cfg.hidden_size;
        let mut anchors = [0u32; 4];
        let mut pos_slot = [0i32; 8];
        let mut anc_i32 = [0i32; 4];
        for (bi, &(slot, anchor_id, block_pos, _, _)) in items.iter().enumerate() {
            anyhow::ensure!(slot < self.batch_slots);
            anchors[bi] = anchor_id;
            pos_slot[bi] = block_pos as i32;
            pos_slot[4 + bi] = slot as i32;
            anc_i32[bi] = anchor_id as i32;
        }
        {
            let dst: &mut [u16] = self.host_anchor_emb.as_mut_slice();
            embed.gather_into(&anchors[..b], &mut dst[..b * h]);
        }
        gpu0.htod_ptr(self.anchor_emb_dev.ptr, self.host_anchor_emb.host_ptr(), b * h * 2)?;
        gpu0.htod_async(self.pos_dev.ptr, &pos_slot)?;
        gpu0.htod_async(self.anchor_dev.ptr, &anc_i32[..b])?;

        let g_idx = b - 2;
        if use_graphs {
            if self.draft_batch_g0[g_idx].is_none() {
                gpu0.begin_capture()?;
                self.enqueue_draft_batch_g0(gpu0, lm_head_lo, ex.as_deref(), 1, b)?;
                self.draft_batch_g0[g_idx] = Some(gpu0.end_capture()?);

                if let (Some(g1), Some(lm_hi), Some(ex_ref)) = (gpu1, lm_head_hi, ex.as_deref()) {
                    g1.begin_capture()?;
                    self.enqueue_g1_draft_batch(g1, lm_hi, vocab_offset_hi, ex_ref, 1, b)?;
                    self.draft_batch_g1[g_idx] = Some(g1.end_capture()?);
                }
            }
            if let Some(ex_mut) = ex.as_deref_mut() {
                unsafe {
                    let flags = ex_mut.flags_buf.host_ptr();
                    for layer in 0..self.layers.len() {
                        let offset = (SYNC_SLOT_DF_MLP + layer) * 64;
                        std::ptr::write_volatile(flags.add(crate::handoff::OFF_FLAGS_G0_TO_G1 + offset) as *mut u32, 0);
                        std::ptr::write_volatile(flags.add(crate::handoff::OFF_FLAGS_G1_TO_G0 + offset) as *mut u32, 0);
                    }
                    std::ptr::write_volatile(flags.add(crate::handoff::OFF_FLAGS_G0_TO_G1 + SYNC_SLOT_DF_XQ * 64) as *mut u32, 0);
                    std::ptr::write_volatile(flags.add(crate::handoff::OFF_FLAGS_G1_TO_G0 + SYNC_SLOT_DF_TOPK * 64) as *mut u32, 0);
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                }
            }
            if let (Some(g1), Some(gr1)) = (gpu1, self.draft_batch_g1[g_idx].as_ref()) {
                g1.launch_graph(gr1)?;
            }
            gpu0.launch_graph(self.draft_batch_g0[g_idx].as_ref().unwrap())?;
        } else {
            let flag_val = ex.as_deref_mut().map(|e| e.next_epoch()).unwrap_or(1);
            if let (Some(g1), Some(lm_hi), Some(ex_ref)) = (gpu1, lm_head_hi, ex.as_deref()) {
                self.enqueue_g1_draft_batch(g1, lm_hi, vocab_offset_hi, ex_ref, flag_val, b)?;
            }
            self.enqueue_draft_batch_g0(gpu0, lm_head_lo, ex.as_deref(), flag_val, b)?;
        }

        gpu0.sync()?;
        if let Some(g1) = gpu1 {
            g1.sync()?;
        }

        let cands_raw: &[i32] = self.host_cand_i.as_slice();
        let scores_raw: &[f32] = self.host_scores.as_slice();
        let mut results = Vec::with_capacity(b);
        for (bi, &(_, _, _, temperature, ref uniforms)) in items.iter().enumerate() {
            let e_base = bi * DFLASH_NUM_SLOTS;
            let mut cand_ids = [[0u32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
            let mut scores = [[[0.0f32; DFLASH_TOP_K]; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
            for e in 0..DFLASH_NUM_SLOTS {
                let ge = e_base + e;
                for c in 0..DFLASH_TOP_K {
                    cand_ids[e][c] = cands_raw[ge * DFLASH_TOP_K + c] as u32;
                }
                for p in 0..DFLASH_TOP_K {
                    let base = (ge * DFLASH_TOP_K + p) * DFLASH_TOP_K;
                    scores[e][p].copy_from_slice(&scores_raw[base..base + DFLASH_TOP_K]);
                }
            }
            let (draft_ids, q_probs) = selector_markov_walk(&cand_ids, &scores, temperature, uniforms);
            results.push(DraftBlockResult {
                draft_ids,
                cand_ids,
                q_probs,
                scores,
            });
        }
        Ok(results)
    }

    /// 2-Step Confidence-Gated Chained DFlash-2 (breaks depth-15 ceiling -> depth-30 inside Verify-32!).
    /// Temporarily stages Block-1's 15 K/V slots into `k_ring`/`v_ring` at `[block_start .. block_start + 15)`
    /// (which are cleanly overwritten by Target's real `commit_context` right after Verify-32!) and runs
    /// the exact same captured `draft_graph_g0`/`draft_graph_g1` starting at `block_start + 15`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_chained(
        &mut self,
        gpu0: &Gpu,
        gpu1: Option<&Gpu>,
        embed: &HostEmbedTable,
        lm_head_lo: &QuantMatrix,
        q2_lo: Option<&Q2LmHead>,
        lm_head_hi: Option<&QuantMatrix>,
        q2_hi: Option<&Q2LmHead>,
        vocab_offset_hi: usize,
        ex: Option<&mut Tp2Exchange>,
        anchor_2: u32,
        block_start: usize,
        temperature: f32,
        uniforms: &[f32; DFLASH_NUM_SLOTS],
        use_graphs: bool,
    ) -> Result<DraftBlockResult> {
        // Ensure GPU1 finished Block-1's graph epilogue before resetting flags & launching Block-2.
        if let Some(g1) = gpu1 {
            g1.sync()?;
        }
        gpu0.bind();
        let h = self.cfg.hidden_size;
        let q_full = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_full = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_kv = self.cfg.num_key_value_heads;

        static CHAIN_KV_FINAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_final_kv = *CHAIN_KV_FINAL.get_or_init(|| {
            std::env::var("MGX_CHAIN_KV")
                .map(|v| !v.trim().eq_ignore_ascii_case("blk"))
                .unwrap_or(true)
        });

        if use_final_kv && self.is_nvfp4 {
            // Mode "final": project Block-1's final residual `res[0..15]` through `hidden_norm` +
            // each layer's `kv_proj` + `dflash_ctx_kv_write` into `k_ring`/`v_ring[block_start..+15]`.
            gpu0.launch(
                self.k.rmsnorm_quant_nvfp4,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.res.ptr),
                    Arg::P(self.hidden_norm.ptr),
                    Arg::P(self.ctx_x_u8.ptr),
                    Arg::P(self.ctx_x_sf.ptr),
                    Arg::P(0),
                    Arg::I(h as i32),
                    Arg::F(self.cfg.rms_norm_eps),
                ],
            )?;
            let kv_w_off = (q_full * (h / 2)) as u64;
            let kv_g_off = ((q_full / 16) * 4) as u64;
            for l in 0..self.layers.len() {
                let dl = &self.layers[l];
                let qkv_nv = dl.qkv_proj.as_nvfp4();
                self.launch_nvfp4_on(
                    gpu0,
                    false,
                    qkv_nv.w_u8.ptr + kv_w_off,
                    dl.kv_w_sf_tm.as_ref().unwrap().ptr,
                    qkv_nv.tile_gscale.ptr + kv_g_off,
                    self.ctx_x_u8.ptr,
                    self.ctx_x_sf.ptr,
                    0,
                    self.ctx_kv.ptr,
                    DFLASH_NUM_SLOTS,
                    2 * kv_full,
                    h,
                )?;
                gpu0.launch(
                    self.k.dflash_ctx_kv_write,
                    (n_kv as u32, DFLASH_NUM_SLOTS as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(self.ctx_kv.ptr),
                        Arg::P(dl.k_norm.ptr),
                        Arg::P(dl.k_ring.ptr),
                        Arg::P(dl.v_ring.ptr),
                        Arg::P(0),
                        Arg::I(block_start as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::F(500000.0f32),
                        Arg::F(self.cfg.rms_norm_eps),
                    ],
                )?;
            }
        } else {
            // Mode "blk" (default, ~3 us, zero extra GEMMs): copy each layer's native Block-1
            // `k_blk[0..15]`/`v_blk[0..15]` into `k_ring`/`v_ring` at `[block_start .. block_start + 15)`.
            for dl in &self.layers {
                gpu0.launch(
                    self.k.dflash_copy_blk_kv_to_ring,
                    (n_kv as u32, DFLASH_NUM_SLOTS as u32, 1),
                    16,
                    0,
                    &[
                        Arg::P(dl.k_blk.ptr),
                        Arg::P(dl.v_blk.ptr),
                        Arg::P(dl.k_ring.ptr),
                        Arg::P(dl.v_ring.ptr),
                        Arg::I(block_start as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                    ],
                )?;
            }
        }

        self.draft_block(
            gpu0,
            gpu1,
            embed,
            lm_head_lo,
            q2_lo,
            lm_head_hi,
            q2_hi,
            vocab_offset_hi,
            ex,
            anchor_2,
            block_start + DFLASH_NUM_SLOTS,
            temperature,
            uniforms,
            use_graphs,
        )
    }

    pub fn debug_ctx_h8(&self, gpu: &Gpu, tok_idx: usize) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let raw: Vec<u16> = gpu.download(self.ctx_h.ptr + (tok_idx * h * 2) as u64, 8)?;
        Ok(raw.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect())
    }

    pub fn debug_slot0_top8(&self, gpu: &Gpu) -> Result<Vec<(u32, f32)>> {
        let ids: Vec<i32> = gpu.download(self.cand_i.ptr, 8)?;
        let vals: Vec<f32> = gpu.download(self.cand_v.ptr, 8)?;
        Ok(ids.into_iter().zip(vals).map(|(i, v)| (i as u32, v)).collect())
    }
}
