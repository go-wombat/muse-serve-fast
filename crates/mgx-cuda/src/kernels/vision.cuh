#pragma once
// ============================================================================
// vision.cuh: Pure-CUDA 50-layer ViT-G/14 Vision Tower for Muse-Glimmer-1.5
//
// Matches Meta's MuseGlimmerVisionModel bit-for-bit:
// - Fast Q4_1 / Q8_0 / F16 / F32 -> BF16 weight dequant for RAM-streamed GGUF mmproj
// - Fused 2D bilinear pos_embed + ln_pre + window permutation
// - Register-resident LayerNorm (D = 1536)
// - Fused QKV bias + 2D axial RoPE + head-major transpose
// - Native BF16 Tensor Core (m16n8k16) Bidirectional FlashAttention-2 (head_dim = 96)
//   with register-direct online softmax (0 SMEM for P, 24 KB total SMEM)
// - Exact erf GELU & bias+residual epilogues
// - Fused reverse window permute + ln_post + channel-major 2x2 pixel shuffle
// ============================================================================

#include "common.cuh"

struct VisAttnTileDev {
    uint32_t q_start;
    uint32_t seg_start;
    uint32_t seg_end;
    uint32_t pad;
};

__device__ __forceinline__ float vis_gelu_exact_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

__device__ __forceinline__ uint32_t pack_bf16x2_f32(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

// ----------------------------------------------------------------------------
// 1. Fast GGUF mmproj Weight Dequantizers -> BF16 (Q4_1, Q8_0, F16, F32)
// ----------------------------------------------------------------------------

// GGML Q4_1 (type 3): 20 bytes/block (fp16 d, fp16 m, 16 bytes split-16 nibbles) -> 32 BF16.
// Grid: ((total_blocks + 7) / 8), Block: 128 (8 blocks/CTA, 16 threads/block).
extern "C" __global__ void vis_dequant_q4_1_bf16(
    const uint8_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int total_blocks
) {
    int blk = blockIdx.x * 8 + (threadIdx.x >> 4);
    if (blk >= total_blocks) return;
    int j = threadIdx.x & 15;
    const uint8_t* b = src + (size_t)blk * 20;
    uint16_t dh = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
    uint16_t mh = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
    float d = __half2float(__ushort_as_half(dh));
    float m = __half2float(__ushort_as_half(mh));
    uint8_t q = b[4 + j];
    dst[(size_t)blk * 32 + j]      = f32_to_bf16(__fmaf_rn((float)(q & 0x0F), d, m));
    dst[(size_t)blk * 32 + j + 16] = f32_to_bf16(__fmaf_rn((float)(q >> 4),   d, m));
}

// GGML Q8_0 (type 8): 34 bytes/block (fp16 d, 32 int8 qs) -> 32 BF16.
// Grid: ((total_blocks + 3) / 4), Block: 128 (4 blocks/CTA, 32 threads/block).
extern "C" __global__ void vis_dequant_q8_0_bf16(
    const uint8_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int total_blocks
) {
    int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (blk >= total_blocks) return;
    int lane = threadIdx.x & 31;
    const uint8_t* b = src + (size_t)blk * 34;
    float d = 0.0f;
    if (lane == 0) {
        uint16_t dh = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        d = __half2float(__ushort_as_half(dh));
    }
    d = __shfl_sync(0xffffffffu, d, 0);
    int8_t q = (int8_t)b[2 + lane];
    dst[(size_t)blk * 32 + lane] = f32_to_bf16((float)q * d);
}

extern "C" __global__ void vis_dequant_f16_bf16(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int total_elems
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elems) {
        dst[i] = f32_to_bf16(__half2float(__ushort_as_half(src[i])));
    }
}

extern "C" __global__ void vis_dequant_f32_bf16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int total_elems
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elems) {
        dst[i] = f32_to_bf16(src[i]);
    }
}

// ----------------------------------------------------------------------------
// 2. Fused 2D Bilinear PosEmbed + LayerNorm(ln_pre) + Window Permutation
//    Grid: (N, 1, 1), Block: 256 (8 warps)
// ----------------------------------------------------------------------------
extern "C" __global__ void vis_add_pos_ln_pre_window_perm(
    const uint16_t* __restrict__ patch_out,  // [N_pad, D] BF16
    const uint16_t* __restrict__ pos_table,  // [1024, D] BF16
    const int32_t*  __restrict__ interp_idx, // [N, 4]
    const float*    __restrict__ interp_wt,  // [N, 4]
    const int32_t*  __restrict__ win_idx,    // [N]
    const float*    __restrict__ ln_w,       // [D]
    const float*    __restrict__ ln_b,       // [D]
    uint16_t*       __restrict__ x_out,      // [N_pad, D] BF16
    int N,
    int D,
    float eps
) {
    int dst_row = blockIdx.x;
    if (dst_row >= N) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int src_row = win_idx[dst_row];
    int i0 = interp_idx[src_row * 4 + 0];
    int i1 = interp_idx[src_row * 4 + 1];
    int i2 = interp_idx[src_row * 4 + 2];
    int i3 = interp_idx[src_row * 4 + 3];
    float w0 = interp_wt[src_row * 4 + 0];
    float w1 = interp_wt[src_row * 4 + 1];
    float w2 = interp_wt[src_row * 4 + 2];
    float w3 = interp_wt[src_row * 4 + 3];

    const uint16_t* p_in = patch_out + (size_t)src_row * D;
    const uint16_t* t0   = pos_table + (size_t)i0 * D;
    const uint16_t* t1   = pos_table + (size_t)i1 * D;
    const uint16_t* t2   = pos_table + (size_t)i2 * D;
    const uint16_t* t3   = pos_table + (size_t)i3 * D;

    // D = 1536 -> 6 elements per thread; support up to 16 elems/thread (D <= 4096)
    float vals[8];
    int n_iters = (D + 255) >> 8;
    float sum = 0.0f;
    for (int k = 0; k < n_iters; k++) {
        int d = tid + k * 256;
        if (d < D) {
            float pos_v = w0 * bf16_to_f32(t0[d]) + w1 * bf16_to_f32(t1[d])
                        + w2 * bf16_to_f32(t2[d]) + w3 * bf16_to_f32(t3[d]);
            float v = bf16_to_f32(f32_to_bf16(bf16_to_f32(p_in[d]) + bf16_to_f32(f32_to_bf16(pos_v))));
            vals[k] = v;
            sum += v;
        }
    }
    sum = warp_sum(sum);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) smem[0] = v / (float)D;
    }
    __syncthreads();
    float mean = smem[0];

    float var_sum = 0.0f;
    for (int k = 0; k < n_iters; k++) {
        int d = tid + k * 256;
        if (d < D) {
            float diff = vals[k] - mean;
            var_sum = __fmaf_rn(diff, diff, var_sum);
        }
    }
    var_sum = warp_sum(var_sum);
    if (lane == 0) smem[wid] = var_sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];

    uint16_t* y = x_out + (size_t)dst_row * D;
    for (int k = 0; k < n_iters; k++) {
        int d = tid + k * 256;
        if (d < D) {
            y[d] = f32_to_bf16(__fmaf_rn((vals[k] - mean) * inv, ln_w[d], ln_b[d]));
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Register-Resident LayerNorm on BF16 rows (D = 1536, 256 threads)
//    Grid: (N, 1, 1), Block: 256
// ----------------------------------------------------------------------------
extern "C" __global__ void vis_layernorm_bf16(
    const uint16_t* __restrict__ x,
    const float*    __restrict__ w,
    const float*    __restrict__ b,
    uint16_t*       __restrict__ y,
    int N,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const uint16_t* xrow = x + (size_t)row * D;
    uint16_t* yrow = y + (size_t)row * D;

    float vals[8];
    int n_iters = (D + 255) >> 8;
    float sum = 0.0f;
    for (int k = 0; k < n_iters; k++) {
        int d = tid + k * 256;
        if (d < D) {
            float v = bf16_to_f32(xrow[d]);
            vals[k] = v;
            sum += v;
        }
    }
    sum = warp_sum(sum);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) smem[0] = v / (float)D;
    }
    __syncthreads();
    float mean = smem[0];

    float var_sum = 0.0f;
    for (int k = 0; k < n_iters; k++) {
        int d = tid + k * 256;
        if (d < D) {
            float diff = vals[k] - mean;
            var_sum = __fmaf_rn(diff, diff, var_sum);
        }
    }
    var_sum = warp_sum(var_sum);
    if (lane == 0) smem[wid] = var_sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];

    for (int k = 0; k < n_iters; k++) {
        int d = tid + k * 256;
        if (d < D) {
            yrow[d] = f32_to_bf16(__fmaf_rn((vals[k] - mean) * inv, w[d], b[d]));
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Fused QKV Bias + 2D Axial RoPE + Head-Major Transpose + Tail Zeroing
//    Input: q_in, k_in, v_in [N_pad, 1536] BF16 + qb, kb, vb [1536] F32 + cos_sin [N, 192] F32
//    Output: Q_out, K_out, V_out [16, N_pad, 96] BF16
//    Grid: (N_pad, 1, 1), Block: 192 (16 heads x 12 groups of 4 pairs = 192 threads)
// ----------------------------------------------------------------------------
extern "C" __global__ void vis_qkv_bias_rope_transpose(
    const uint16_t* __restrict__ q_in,
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in,
    const float*    __restrict__ qb,
    const float*    __restrict__ kb,
    const float*    __restrict__ vb,
    const float*    __restrict__ cos_sin, // [N, 192] (cos[96], sin[96])
    uint16_t*       __restrict__ Q_out,   // [16, N_pad, 96]
    uint16_t*       __restrict__ K_out,   // [16, N_pad, 96]
    uint16_t*       __restrict__ V_out,   // [16, N_pad, 96]
    int N,
    int N_pad,
    int interleaved_rope                  // 1 for GGUF mmproj (NORM RoPE), 0 for MGX (NEOX RoPE)
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    if (tid >= 192) return;
    int h = tid / 12;          // 0..15
    int d4 = (tid - h * 12) * 4; // 0, 4, ..., 44 (4 pairs per thread)
    size_t dst_head = ((size_t)h * N_pad + t) * 96;

    if (t >= N) {
        size_t dst_base = dst_head + d4;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            Q_out[dst_base + j]      = 0;
            Q_out[dst_base + 48 + j] = 0;
            K_out[dst_base + j]      = 0;
            K_out[dst_base + 48 + j] = 0;
            V_out[dst_base + j]      = 0;
            V_out[dst_base + 48 + j] = 0;
        }
        return;
    }

    size_t row_off = (size_t)t * 1536;
    const float* cs = cos_sin + (size_t)t * 192;

    if (interleaved_rope) {
        // GGUF mmproj stores Q/K in NORM interleaved layout: pairs are (2*p, 2*p+1) for p = d4..d4+4.
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int p = d4 + j;       // 0..47 (0..23 = width freq, 24..47 = height freq)
            int d_ev = p * 2;
            int d_od = d_ev + 1;
            int c_ev = h * 96 + d_ev;
            int c_od = h * 96 + d_od;

            float q1 = bf16_to_f32(f32_to_bf16(bf16_to_f32(q_in[row_off + c_ev]) + qb[c_ev]));
            float q2 = bf16_to_f32(f32_to_bf16(bf16_to_f32(q_in[row_off + c_od]) + qb[c_od]));
            float k1 = bf16_to_f32(f32_to_bf16(bf16_to_f32(k_in[row_off + c_ev]) + kb[c_ev]));
            float k2 = bf16_to_f32(f32_to_bf16(bf16_to_f32(k_in[row_off + c_od]) + kb[c_od]));

            float c = cs[p];
            float s = cs[96 + p];

            Q_out[dst_head + d_ev] = f32_to_bf16(q1 * c - q2 * s);
            Q_out[dst_head + d_od] = f32_to_bf16(q2 * c + q1 * s);
            K_out[dst_head + d_ev] = f32_to_bf16(k1 * c - k2 * s);
            K_out[dst_head + d_od] = f32_to_bf16(k2 * c + k1 * s);

            // V is unpermuted; write pairs (d_ev, d_od) cleanly
            V_out[dst_head + d_ev] = f32_to_bf16(bf16_to_f32(v_in[row_off + c_ev]) + vb[c_ev]);
            V_out[dst_head + d_od] = f32_to_bf16(bf16_to_f32(v_in[row_off + c_od]) + vb[c_od]);
        }
    } else {
        size_t dst_base = dst_head + d4;
        int c_lo = h * 96 + d4;
        int c_hi = c_lo + 48;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int cl = c_lo + j;
            int ch = c_hi + j;
            int dl = d4 + j;
            int dh = dl + 48;

            float q1 = bf16_to_f32(f32_to_bf16(bf16_to_f32(q_in[row_off + cl]) + qb[cl]));
            float q2 = bf16_to_f32(f32_to_bf16(bf16_to_f32(q_in[row_off + ch]) + qb[ch]));
            float k1 = bf16_to_f32(f32_to_bf16(bf16_to_f32(k_in[row_off + cl]) + kb[cl]));
            float k2 = bf16_to_f32(f32_to_bf16(bf16_to_f32(k_in[row_off + ch]) + kb[ch]));
            uint16_t v1 = f32_to_bf16(bf16_to_f32(v_in[row_off + cl]) + vb[cl]);
            uint16_t v2 = f32_to_bf16(bf16_to_f32(v_in[row_off + ch]) + vb[ch]);

            float c1 = cs[dl];
            float c2 = cs[dh];
            float s1 = cs[96 + dl];
            float s2 = cs[96 + dh];

            Q_out[dst_base + j]      = f32_to_bf16(q1 * c1 - q2 * s1);
            Q_out[dst_base + 48 + j] = f32_to_bf16(q2 * c2 + q1 * s2);
            K_out[dst_base + j]      = f32_to_bf16(k1 * c1 - k2 * s1);
            K_out[dst_base + 48 + j] = f32_to_bf16(k2 * c2 + k1 * s2);
            V_out[dst_base + j]      = v1;
            V_out[dst_base + 48 + j] = v2;
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Native BF16 Tensor Core Bidirectional FlashAttention-2 (head_dim = 96)
//    - M_TILE = 64 (4 warps x 16 rows/warp), N_TILE = 32, head_dim = 96
//    - Register-direct online softmax (0 SMEM for S/P; only 24 KB SMEM for Q,K,V!)
//    - Handles BOTH window_attention & full_attention via VisAttnTileDev[]
//    - Fuses output transpose directly into attn_out[N_pad, 1536]!
//    Grid: (n_tiles, 16, 1), Block: 128 (4 warps)
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 4) vis_attn_tc_hd96(
    const uint16_t*       __restrict__ Q,        // [16, N_pad, 96]
    const uint16_t*       __restrict__ K,        // [16, N_pad, 96]
    const uint16_t*       __restrict__ V,        // [16, N_pad, 96]
    const VisAttnTileDev* __restrict__ tiles,    // [n_tiles]
    uint16_t*             __restrict__ attn_out, // [N_pad, 1536]
    int N_pad,
    float scale
) {
    const VisAttnTileDev tile = tiles[blockIdx.x];
    const int h = blockIdx.y;
    const int q0 = (int)tile.q_start;
    const int seg_start = (int)tile.seg_start;
    const int seg_end = (int)tile.seg_end;
    const int live_rows = min(64, seg_end - q0);

    const int tid_b = threadIdx.x;
    const int wid = tid_b >> 5;
    const int lane = tid_b & 31;
    const int gid = lane >> 2;  // 0..7
    const int t4  = lane & 3;   // 0..3

    __shared__ __align__(16) uint16_t s_Q[64][96]; // 12 KB
    __shared__ __align__(16) uint16_t s_K[32][96]; //  6 KB
    __shared__ __align__(16) uint16_t s_V[32][96]; //  6 KB

    const uint16_t* head_q = Q + ((size_t)h * N_pad + q0) * 96;
    const uint16_t* head_k = K + (size_t)h * N_pad * 96;
    const uint16_t* head_v = V + (size_t)h * N_pad * 96;

    // Load Q[64, 96] once (64 * 12 = 768 uint4 = 6 per thread)
    for (int idx = tid_b; idx < 64 * 12; idx += 128) {
        int r = idx / 12;
        int c = (idx - r * 12) * 8;
        uint4 v = (r < live_rows)
            ? *reinterpret_cast<const uint4*>(head_q + (size_t)r * 96 + c)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&s_Q[r][c]) = v;
    }
    __syncthreads();

    float o_acc[12][4];
    #pragma unroll
    for (int ni = 0; ni < 12; ni++) {
        o_acc[ni][0] = 0.0f; o_acc[ni][1] = 0.0f;
        o_acc[ni][2] = 0.0f; o_acc[ni][3] = 0.0f;
    }
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;

    const int q_warp = wid * 16;

    for (int k0 = seg_start; k0 < seg_end; k0 += 32) {
        // Load K[32, 96] and V[32, 96] (32 * 12 = 384 uint4 = 3 per thread each)
        for (int idx = tid_b; idx < 32 * 12; idx += 128) {
            int r = idx / 12;
            int c = (idx - r * 12) * 8;
            bool ok = (k0 + r) < seg_end;
            uint4 kv = ok
                ? *reinterpret_cast<const uint4*>(head_k + (size_t)(k0 + r) * 96 + c)
                : make_uint4(0, 0, 0, 0);
            uint4 vv = ok
                ? *reinterpret_cast<const uint4*>(head_v + (size_t)(k0 + r) * 96 + c)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_K[r][c]) = kv;
            *reinterpret_cast<uint4*>(&s_V[r][c]) = vv;
        }
        __syncthreads();

        // 1. QK^T: [16, 96] x [32, 96]^T -> sc[4][4] (4 N-tiles of 8 cols)
        float sc[4][4];
        #pragma unroll
        for (int kt = 0; kt < 4; kt++) {
            sc[kt][0] = 0.0f; sc[kt][1] = 0.0f; sc[kt][2] = 0.0f; sc[kt][3] = 0.0f;
        }

        #pragma unroll
        for (int ks = 0; ks < 6; ks++) {
            int d0 = ks * 16;
            uint32_t a0, a1, a2, a3;
            uint32_t sq = __cvta_generic_to_shared(&s_Q[q_warp + (lane & 15)][d0 + (lane >> 4) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(sq) : "memory");

            #pragma unroll
            for (int kt = 0; kt < 4; kt++) {
                uint32_t b0, b1;
                uint32_t sk = __cvta_generic_to_shared(&s_K[kt * 8 + (lane & 7)][d0 + (lane & 8)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(sk) : "memory");
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(sc[kt][0]), "+f"(sc[kt][1]), "+f"(sc[kt][2]), "+f"(sc[kt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }

        // 2. Scale + tail mask + register-direct online softmax
        float tmax_lo = -1e30f;
        float tmax_hi = -1e30f;
        #pragma unroll
        for (int kt = 0; kt < 4; kt++) {
            int c0 = k0 + kt * 8 + 2 * t4;
            int c1 = c0 + 1;
            sc[kt][0] = (c0 < seg_end) ? (sc[kt][0] * scale) : -1e30f;
            sc[kt][1] = (c1 < seg_end) ? (sc[kt][1] * scale) : -1e30f;
            sc[kt][2] = (c0 < seg_end) ? (sc[kt][2] * scale) : -1e30f;
            sc[kt][3] = (c1 < seg_end) ? (sc[kt][3] * scale) : -1e30f;
            tmax_lo = fmaxf(tmax_lo, fmaxf(sc[kt][0], sc[kt][1]));
            tmax_hi = fmaxf(tmax_hi, fmaxf(sc[kt][2], sc[kt][3]));
        }
        tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xffffffffu, tmax_lo, 1));
        tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xffffffffu, tmax_lo, 2));
        tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xffffffffu, tmax_hi, 1));
        tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xffffffffu, tmax_hi, 2));

        float new_m_lo = fmaxf(m_lo, tmax_lo);
        float new_m_hi = fmaxf(m_hi, tmax_hi);
        float alpha_lo = (m_lo > -1e25f) ? expf(m_lo - new_m_lo) : 0.0f;
        float alpha_hi = (m_hi > -1e25f) ? expf(m_hi - new_m_hi) : 0.0f;

        #pragma unroll
        for (int ni = 0; ni < 12; ni++) {
            o_acc[ni][0] *= alpha_lo;
            o_acc[ni][1] *= alpha_lo;
            o_acc[ni][2] *= alpha_hi;
            o_acc[ni][3] *= alpha_hi;
        }
        l_lo *= alpha_lo;
        l_hi *= alpha_hi;
        m_lo = new_m_lo;
        m_hi = new_m_hi;

        float tsum_lo = 0.0f, tsum_hi = 0.0f;
        uint32_t pa[2][4]; // 2 K-tiles of 16 cols, packed directly for m16n8k16 A-operands!
        #pragma unroll
        for (int kt = 0; kt < 4; kt++) {
            int c0 = k0 + kt * 8 + 2 * t4;
            int c1 = c0 + 1;
            float p0 = (c0 < seg_end && m_lo > -1e25f) ? expf(sc[kt][0] - m_lo) : 0.0f;
            float p1 = (c1 < seg_end && m_lo > -1e25f) ? expf(sc[kt][1] - m_lo) : 0.0f;
            float p2 = (c0 < seg_end && m_hi > -1e25f) ? expf(sc[kt][2] - m_hi) : 0.0f;
            float p3 = (c1 < seg_end && m_hi > -1e25f) ? expf(sc[kt][3] - m_hi) : 0.0f;
            tsum_lo += p0 + p1;
            tsum_hi += p2 + p3;
            int ks = kt >> 1;
            int sub = kt & 1;
            pa[ks][sub * 2 + 0] = pack_bf16x2_f32(p0, p1);
            pa[ks][sub * 2 + 1] = pack_bf16x2_f32(p2, p3);
        }
        tsum_lo += __shfl_xor_sync(0xffffffffu, tsum_lo, 1);
        tsum_lo += __shfl_xor_sync(0xffffffffu, tsum_lo, 2);
        tsum_hi += __shfl_xor_sync(0xffffffffu, tsum_hi, 1);
        tsum_hi += __shfl_xor_sync(0xffffffffu, tsum_hi, 2);
        l_lo += tsum_lo;
        l_hi += tsum_hi;

        // 3. PV: [16, 32] x [32, 96] -> o_acc[12][4]
        #pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            int v_row = ks * 16 + (lane & 15);
            #pragma unroll
            for (int ni = 0; ni < 12; ni++) {
                uint32_t b0, b1;
                uint32_t sv = __cvta_generic_to_shared(&s_V[v_row][ni * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(sv) : "memory");
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(o_acc[ni][0]), "+f"(o_acc[ni][1]), "+f"(o_acc[ni][2]), "+f"(o_acc[ni][3])
                    : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

    // 4. Final rescale + fused transpose directly into attn_out[q_pos, h*96 + d]
    float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    int r_lo = q_warp + gid;
    int r_hi = r_lo + 8;

    if (r_lo < live_rows) {
        uint16_t* dst = attn_out + (size_t)(q0 + r_lo) * 1536 + h * 96;
        #pragma unroll
        for (int ni = 0; ni < 12; ni++) {
            int d = ni * 8 + 2 * t4;
            dst[d]     = f32_to_bf16(o_acc[ni][0] * inv_lo);
            dst[d + 1] = f32_to_bf16(o_acc[ni][1] * inv_lo);
        }
    }
    if (r_hi < live_rows) {
        uint16_t* dst = attn_out + (size_t)(q0 + r_hi) * 1536 + h * 96;
        #pragma unroll
        for (int ni = 0; ni < 12; ni++) {
            int d = ni * 8 + 2 * t4;
            dst[d]     = f32_to_bf16(o_acc[ni][2] * inv_hi);
            dst[d + 1] = f32_to_bf16(o_acc[ni][3] * inv_hi);
        }
    }
}

// ----------------------------------------------------------------------------
// 6. Post-cuBLAS Epilogue: bias / bias+residual / bias+exact GELU / exact GELU
//    mode 1: y += bias
//    mode 2: res += y + bias (in-place update into residual `res`)
//    mode 3: y = gelu_exact(y + bias)
//    mode 4: y = gelu_exact(y)
//    Grid: ((M * N + 255) / 256), Block: 256
// ----------------------------------------------------------------------------
extern "C" __global__ void vis_epilogue_bf16(
    uint16_t*       __restrict__ y,
    const float*    __restrict__ bias,
    uint16_t*       __restrict__ res,
    int M,
    int N,
    int mode
) {
    size_t total = (size_t)M * N;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int col = (int)(idx % (size_t)N);
    float v = bf16_to_f32(y[idx]);
    if (mode == 1) {
        y[idx] = f32_to_bf16(v + bias[col]);
    } else if (mode == 2) {
        res[idx] = f32_to_bf16(bf16_to_f32(res[idx]) + v + bias[col]);
    } else if (mode == 3) {
        y[idx] = f32_to_bf16(vis_gelu_exact_f32(v + bias[col]));
    } else if (mode == 4) {
        y[idx] = f32_to_bf16(vis_gelu_exact_f32(v));
    }
}

// ----------------------------------------------------------------------------
// 7. Fused Reverse Window Permute + ln_post + Channel-Major 2x2 Pixel Shuffle
//    out[tok, c * 4 + p] = ln_post(x[win_pos(p), c])
//    Grid: (N_tok, 1, 1), Block: 256
// ----------------------------------------------------------------------------
extern "C" __global__ void vis_reverse_ln_post_shuffle(
    const uint16_t* __restrict__ x,       // [N_pad, D] (window-ordered)
    const int32_t*  __restrict__ rev_idx, // [N] (raster -> win_pos)
    const float*    __restrict__ ln_w,    // [D]
    const float*    __restrict__ ln_b,    // [D]
    uint16_t*       __restrict__ y_out,   // [N_tok, 4 * D]
    int grid_h,
    int grid_w,
    int D,
    float eps
) {
    int mw = grid_w >> 1;
    int mh = grid_h >> 1;
    int n_tok = mh * mw;
    int tok = blockIdx.x;
    if (tok >= n_tok) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int bh = tok / mw;
    int bw = tok - bh * mw;
    uint16_t* out_row = y_out + (size_t)tok * (D * 4);

    __shared__ float smem[8];
    int n_iters = (D + 255) >> 8;

    for (int p = 0; p < 4; p++) {
        int r_h = (bh << 1) + (p >> 1);
        int r_w = (bw << 1) + (p & 1);
        int raster = r_h * grid_w + r_w;
        int win_pos = rev_idx[raster];
        const uint16_t* xrow = x + (size_t)win_pos * D;

        float vals[8];
        float sum = 0.0f;
        for (int k = 0; k < n_iters; k++) {
            int d = tid + k * 256;
            if (d < D) {
                float v = bf16_to_f32(xrow[d]);
                vals[k] = v;
                sum += v;
            }
        }
        sum = warp_sum(sum);
        if (lane == 0) smem[wid] = sum;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            v = warp_sum(v);
            if (lane == 0) smem[0] = v / (float)D;
        }
        __syncthreads();
        float mean = smem[0];

        float var_sum = 0.0f;
        for (int k = 0; k < n_iters; k++) {
            int d = tid + k * 256;
            if (d < D) {
                float diff = vals[k] - mean;
                var_sum = __fmaf_rn(diff, diff, var_sum);
            }
        }
        var_sum = warp_sum(var_sum);
        if (lane == 0) smem[wid] = var_sum;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            v = warp_sum(v);
            if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
        }
        __syncthreads();
        float inv = smem[0];

        for (int k = 0; k < n_iters; k++) {
            int d = tid + k * 256;
            if (d < D) {
                out_row[d * 4 + p] = f32_to_bf16(__fmaf_rn((vals[k] - mean) * inv, ln_w[d], ln_b[d]));
            }
        }
        __syncthreads();
    }
}
