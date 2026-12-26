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


mod batch;
mod commit;
mod load;
mod solo;

use anyhow::Result;
use foldhash::{HashMap, HashMapExt};
use serde::Deserialize;

use crate::gpu::{Arg, Buf, Event, Gpu, GraphExec, HostBuf, Kernel};
use crate::weights::QuantMatrix;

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

impl DFlash2Engine {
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
}
