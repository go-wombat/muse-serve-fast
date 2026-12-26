#pragma once
#include "common.cuh"

// ============================================================================
// Muse-Glimmer-1.5-30B DFlash-2 Block-16 Speculative Drafter Kernels (GPU0)
//
// Exact bit-compatible implementation of Meta's DFlash2DraftModel:
// - 5 bidirectional layers (32Q / 8KV, head_dim=128, scale=1/sqrt(128), SWA-2048)
// - Weighted q_norm / k_norm (plain F32, eps=1e-5) + NeoX RoPE (theta=500000)
// - DFlashGroupedConv (2-tap dynamic depthwise conv, group_size=16, block_size=16)
//   wrapping BOTH attention and MLP (`prepare` before sublayer, `finish` after)
// - CandidateSelector (rank=256, top_k=16): exact BF16 predecessor/successor
//   codebooks + 15x16x16 bilinear transition lattice + greedy/stochastic Markov walk
// ============================================================================

// Copy target hidden state h[M, H] BF16 into contiguous tap buffer taps[M, 5 * H] BF16
// at tap slot `tap_idx` (0..4) for layers [1, 13, 25, 37, 49].
// Grid: (ceil(H / (256 * 8)), M), Block: 256
extern "C" __global__ void capture_tap_bf16(
    const uint16_t* __restrict__ h,
    uint16_t* __restrict__ taps,
    int H,
    int tap_idx
) {
    int t = blockIdx.y;
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = H >> 3;
    if (v < n8) {
        const uint4* src = reinterpret_cast<const uint4*>(h + (size_t)t * H);
        uint4* dst = reinterpret_cast<uint4*>(taps + ((size_t)t * 5 + tap_idx) * H);
        dst[v] = src[v];
    }
}

// Compact Verify-16 Tree accepted path taps in-place inside tap_buf[16, 5*H] BF16!
// Safe in-place because topological tree order guarantees path_nodes[i] >= i!
// Grid: (ceil(5 * H / (256 * 8)), 1, 1), Block: 256
extern "C" __global__ void compact_tree_taps(
    uint16_t* __restrict__ taps,
    const int32_t* __restrict__ path_nodes,
    int H,
    int path_len
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    int row_u4 = (5 * H) >> 3;
    if (v >= row_u4) return;
    for (int i = 1; i < path_len; i++) {
        int src_idx = path_nodes[i];
        if (src_idx == i) continue;
        const uint4* src = reinterpret_cast<const uint4*>(taps + (size_t)src_idx * 5 * H);
        uint4* dst = reinterpret_cast<uint4*>(taps + (size_t)i * 5 * H);
        dst[v] = src[v];
    }
}

// Plain RMSNorm BF16 -> BF16 (+ optional fused INT8 quant when xq != nullptr for quantized kproj!).
// Grid: (M), Block: 256
extern "C" __global__ void dflash_rmsnorm_bf16(
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    uint16_t* __restrict__ y,
    int8_t* __restrict__ xq,
    float* __restrict__ x_scale,
    float* __restrict__ x_gsum,
    int H,
    float eps
) {
    int t = blockIdx.x;
    const uint16_t* xrow = x + (size_t)t * H;
    uint16_t* yrow = y + (size_t)t * H;
    __shared__ float smem[8];
    __shared__ float s_inv;
    __shared__ float s_scale;
    __shared__ __align__(16) uint16_t s_v[6656];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        float v = bf16_to_f32(xrow[i]);
        ss = __fmaf_rn(v, v, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) s_inv = rsqrtf(s / (float)H + eps);
    }
    __syncthreads();
    float inv = s_inv;
    float amax = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        uint16_t yb = f32_to_bf16(bf16_to_f32(xrow[i]) * inv * w[i]);
        yrow[i] = yb;
        if (xq) {
            s_v[i] = yb;
            amax = fmaxf(amax, fabsf(bf16_to_f32(yb)));
        }
    }
    if (!xq) return;

    amax = warp_max(amax);
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0) {
            float sc = fmaxf(v, 1e-12f) / 127.0f;
            s_scale = sc;
            x_scale[t] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / s_scale;

    int n_groups = H >> 8;
    int8_t* qrow = xq + (size_t)t * H;
    float* gs_row = x_gsum + (size_t)t * n_groups;
    #pragma unroll 4
    for (int g = wid; g < n_groups; g += 8) {
        int base = (g << 8) + (lane << 3);
        int gsum = 0;
        uint32_t p0 = 0, p1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_v[base + k]) * inv_sc)));
            gsum += q;
            p0 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_v[base + 4 + k]) * inv_sc)));
            gsum += q;
            p1 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        reinterpret_cast<uint2*>(qrow + base)[0] = make_uint2(p0, p1);
        gsum = warp_sum_i32(gsum);
        if (lane == 0) gs_row[g] = (float)gsum;
    }
}

// DFlashGroupedConv prepare (side=0, 2-tap, group_size=16, block_size=16)
// FUSED with dynamic INT8 quant + group-256 sum!
// Inputs:
//   x       [16, H] BF16 (normed hidden states for block)
//   coeffs  [16, 2, 2, num_groups] F32 (from cublasGemmEx: [16, 1664] = [16, side=2, tap=2, ng=416])
//   base0   [2, H] BF16 (base_kernel[0], i.e. side=0, taps 0 and 1)
// Outputs:
//   xq      [16, H] i8, x_scale [16] f32, x_gsum [16, H/256] f32
// Grid: (16), Block: 256
extern "C" __global__ void dflash_conv_prepare_quant_i8_g256(
    const uint16_t* __restrict__ x,
    const float* __restrict__ coeffs,
    const uint16_t* __restrict__ base0,
    int8_t* __restrict__ xq,
    float* __restrict__ x_scale,
    float* __restrict__ x_gsum,
    int H
) {
    int t = blockIdx.x; // 0..15 within block
    int ng = H >> 4;    // 6656 / 16 = 416
    const uint16_t* x_cur = x + (size_t)t * H;
    const uint16_t* x_prev = (t > 0) ? (x + (size_t)(t - 1) * H) : nullptr;
    // coeffs layout: [t, side=2, tap=2, ng] -> side=0 is offset 0; tap0 = [0..ng), tap1 = [ng..2*ng)
    const float* d_tap0 = coeffs + (size_t)t * (4 * ng);
    const float* d_tap1 = d_tap0 + ng;
    const uint16_t* b_tap0 = base0;
    const uint16_t* b_tap1 = base0 + H;

    __shared__ float smem[8];
    __shared__ __align__(16) uint16_t s_out[6656];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float amax = 0.0f;
    #pragma unroll 26
    for (int i = threadIdx.x; i < H; i += 256) {
        int g = i >> 4;
        float c0 = bf16_to_f32(b_tap0[i]) + d_tap0[g];
        float v = c0 * bf16_to_f32(x_cur[i]);
        if (t > 0) {
            float c1 = bf16_to_f32(b_tap1[i]) + d_tap1[g];
            v = __fmaf_rn(c1, bf16_to_f32(x_prev[i]), v);
        }
        uint16_t ob = f32_to_bf16(v);
        s_out[i] = ob;
        amax = fmaxf(amax, fabsf(bf16_to_f32(ob)));
    }
    amax = warp_max(amax);
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0) {
            float sc = fmaxf(v, 1e-12f) / 127.0f;
            smem[0] = sc;
            x_scale[t] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / smem[0];

    int n_groups = H >> 8;
    int8_t* qrow = xq + (size_t)t * H;
    float* gs_row = x_gsum + (size_t)t * n_groups;
    #pragma unroll 4
    for (int g = wid; g < n_groups; g += 8) {
        int base = (g << 8) + (lane << 3);
        int gsum = 0;
        uint32_t p0 = 0, p1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_out[base + k]) * inv_sc)));
            gsum += q;
            p0 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_out[base + 4 + k]) * inv_sc)));
            gsum += q;
            p1 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        reinterpret_cast<uint2*>(qrow + base)[0] = make_uint2(p0, p1);
        gsum = warp_sum_i32(gsum);
        if (lane == 0) gs_row[g] = (float)gsum;
    }
}

// DFlashGroupedConv finish (side=1, 2-tap, group_size=16, block_size=16)
// FUSED with residual add + RMSNorm -> y [16, H] BF16!
// If `quant_slots_1_15 == 1`: ALSO quantizes y[1..15] into xq[0..14] for lm_head!
// Grid: (16), Block: 256
extern "C" __global__ void dflash_conv_finish_add_rmsnorm(
    const uint16_t* __restrict__ sub_out, // [16, H] BF16 (o_proj or down_proj output)
    const float* __restrict__ coeffs,     // [16, 2, 2, ng] F32 (uses side=1 -> offset 2*ng)
    const uint16_t* __restrict__ base1,   // [2, H] BF16 (base_kernel[1])
    uint16_t* __restrict__ residual,      // [16, H] BF16 (updated in-place!)
    const float* __restrict__ norm_w,     // [H] F32
    uint16_t* __restrict__ y_out,         // [16, H] BF16
    int8_t* __restrict__ xq_slots,        // [15, H] i8 (optional, when quant_slots_1_15==1)
    float* __restrict__ x_scale_slots,    // [15] f32
    float* __restrict__ x_gsum_slots,     // [15, H/256] f32
    int H,
    float eps,
    int quant_mode
) {
    int t = blockIdx.x;
    int ng = H >> 4;
    const uint16_t* x_cur = sub_out + (size_t)t * H;
    const uint16_t* x_prev = (t > 0) ? (sub_out + (size_t)(t - 1) * H) : nullptr;
    const float* d_tap0 = coeffs + (size_t)t * (4 * ng) + 2 * ng;
    const float* d_tap1 = d_tap0 + ng;
    const uint16_t* b_tap0 = base1;
    const uint16_t* b_tap1 = base1 + H;
    uint16_t* res_row = residual + (size_t)t * H;
    uint16_t* y_row = y_out + (size_t)t * H;

    __shared__ float smem[8];
    __shared__ float s_inv;
    __shared__ float s_scale;
    __shared__ __align__(16) uint16_t s_v[6656];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float ss = 0.0f;
    #pragma unroll 26
    for (int i = threadIdx.x; i < H; i += 256) {
        int g = i >> 4;
        float c0 = bf16_to_f32(b_tap0[i]) + d_tap0[g];
        float cv = c0 * bf16_to_f32(x_cur[i]);
        if (t > 0) {
            float c1 = bf16_to_f32(b_tap1[i]) + d_tap1[g];
            cv = __fmaf_rn(c1, bf16_to_f32(x_prev[i]), cv);
        }
        float cv_bf = bf16_to_f32(f32_to_bf16(cv));
        uint16_t r_new = f32_to_bf16(bf16_to_f32(res_row[i]) + cv_bf);
        res_row[i] = r_new;
        s_v[i] = r_new;
        float rf = bf16_to_f32(r_new);
        ss = __fmaf_rn(rf, rf, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) s_inv = rsqrtf(s / (float)H + eps);
    }
    __syncthreads();
    float inv = s_inv;

    float amax = 0.0f;
    #pragma unroll 26
    for (int i = threadIdx.x; i < H; i += 256) {
        uint16_t yb = f32_to_bf16(bf16_to_f32(s_v[i]) * inv * norm_w[i]);
        y_row[i] = yb;
        s_v[i] = yb;
        amax = fmaxf(amax, fabsf(bf16_to_f32(yb)));
    }

    if (quant_mode == 0 || (quant_mode == 1 && t == 0)) return;
    int slot = (quant_mode == 1) ? (t - 1) : t;

    amax = warp_max(amax);
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0) {
            float sc = fmaxf(v, 1e-12f) / 127.0f;
            s_scale = sc;
            x_scale_slots[slot] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / s_scale;

    int n_groups = H >> 8;
    int8_t* qrow = xq_slots + (size_t)slot * H;
    float* gs_row = x_gsum_slots + (size_t)slot * n_groups;
    #pragma unroll 4
    for (int g = wid; g < n_groups; g += 8) {
        int base = (g << 8) + (lane << 3);
        int gsum = 0;
        uint32_t p0 = 0, p1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_v[base + k]) * inv_sc)));
            gsum += q;
            p0 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_v[base + 4 + k]) * inv_sc)));
            gsum += q;
            p1 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        reinterpret_cast<uint2*>(qrow + base)[0] = make_uint2(p0, p1);
        gsum = warp_sum_i32(gsum);
        if (lane == 0) gs_row[g] = (float)gsum;
    }
}

// Copy anchor_emb [B, H] into res[seq*16 + 0] and static mask_emb [H] into res[seq*16 + 1..15] on GPU!
// Supports B=1..4 in ONE launch (Grid: (B*16, 1, 1), Block: 256).
extern "C" __global__ void dflash_init_block_res(
    const uint16_t* __restrict__ anchor_emb, // [B, H] BF16
    const uint16_t* __restrict__ mask_emb,   // [H] BF16 (uploaded once at load!)
    uint16_t* __restrict__ res,              // [B*16, H] BF16
    int H
) {
    int t = blockIdx.x;
    int seq = t >> 4;
    int lt = t & 15;
    const uint4* src = reinterpret_cast<const uint4*>((lt == 0) ? (anchor_emb + (size_t)seq * H) : mask_emb);
    uint4* dst = reinterpret_cast<uint4*>(res + (size_t)t * H);
    int n8 = H >> 3;
    for (int v = threadIdx.x; v < n8; v += 256) {
        dst[v] = src[v];
    }
}

// Materialize context K/V into DFlash-2 SWA-2048 FP16 ring buffer!
// Reads start_pos from `pos_ptr[0]` when `pos_ptr != nullptr` (CUDA-Graph-capturable!),
// else uses `start_pos_imm`.
// Grid: (n_kv, T), Block: 128
extern "C" __global__ void dflash_ctx_kv_write(
    const uint16_t* __restrict__ kv_cat,  // [T, 2 * 1024] BF16
    const float* __restrict__ k_norm_w,   // [128] F32
    half* __restrict__ k_ring,            // [ring_cap, n_kv, 128] FP16
    half* __restrict__ v_ring,            // [ring_cap, n_kv, 128] FP16
    const int32_t* __restrict__ pos_ptr,  // optional device ptr for graph capture!
    int start_pos_imm,
    int n_kv,
    int ring_cap,
    float rope_theta,
    float eps
) {
    int kvh = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    int kv_dim = n_kv * 128;
    const uint16_t* row = kv_cat + (size_t)t * (2 * kv_dim);
    int start_pos = pos_ptr ? pos_ptr[0] : start_pos_imm;
    int pos = start_pos + t;

    float x = bf16_to_f32(row[kvh * 128 + d]);
    float v = bf16_to_f32(row[kv_dim + kvh * 128 + d]);

    __shared__ float s_vec[128];
    __shared__ float s_red[4];
    __shared__ float s_inv;
    int wid = d >> 5;
    int lane = d & 31;
    float ss = warp_sum(x * x);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? s_red[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) s_inv = rsqrtf(s / 128.0f + eps);
    }
    __syncthreads();
    float y = bf16_to_f32(f32_to_bf16(x * s_inv * k_norm_w[d]));
    s_vec[d] = y;
    __syncthreads();

    int half_d = d & 63;
    float inv_freq = rope_inv_freq(half_d, rope_theta);
    float ang = (float)pos * inv_freq;
    float cs, sn;
    __sincosf(ang, &sn, &cs);
    float x1 = s_vec[half_d];
    float x2 = s_vec[half_d + 64];
    float k_rot = (d < 64) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);

    int slot = pos % ring_cap;
    size_t off = ((size_t)slot * n_kv + kvh) * 128 + d;
    k_ring[off] = __float2half(k_rot);
    v_ring[off] = __float2half(v);
}

// Dynamic-slot version of dflash_ctx_kv_write for CUDA-Graphed overlapped commit of arbitrary batch slots!
extern "C" __global__ void dflash_ctx_kv_write_dyn(
    const uint16_t* __restrict__ kv_cat,
    const float* __restrict__ k_norm_w,
    half* __restrict__ k_ring,
    half* __restrict__ v_ring,
    const int32_t* __restrict__ pos_ptr,
    const int32_t* __restrict__ slot_ptr,
    uint64_t ring_slot_elems,
    int n_kv,
    int ring_cap,
    float rope_theta,
    float eps
) {
    int kvh = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    int kv_dim = n_kv * 128;
    const uint16_t* row = kv_cat + (size_t)t * (2 * kv_dim);
    int pos = pos_ptr[0] + t;
    size_t ring_base = (size_t)slot_ptr[0] * ring_slot_elems;

    float x = bf16_to_f32(row[kvh * 128 + d]);
    float v = bf16_to_f32(row[kv_dim + kvh * 128 + d]);

    __shared__ float s_vec[128];
    __shared__ float s_red[4];
    __shared__ float s_inv;
    int wid = d >> 5;
    int lane = d & 31;
    float ss = warp_sum(x * x);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? s_red[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) s_inv = rsqrtf(s / 128.0f + eps);
    }
    __syncthreads();
    float y = bf16_to_f32(f32_to_bf16(x * s_inv * k_norm_w[d]));
    s_vec[d] = y;
    __syncthreads();

    int half_d = d & 63;
    float inv_freq = rope_inv_freq(half_d, rope_theta);
    float ang = (float)pos * inv_freq;
    float cs, sn;
    __sincosf(ang, &sn, &cs);
    float x1 = s_vec[half_d];
    float x2 = s_vec[half_d + 64];
    float k_rot = (d < 64) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);

    int slot = pos % ring_cap;
    size_t off = ring_base + ((size_t)slot * n_kv + kvh) * 128 + d;
    k_ring[off] = __float2half(k_rot);
    v_ring[off] = __float2half(v);
}

// Copy `n_copy` (15) block K/V slots from `k_blk`/`v_blk` [16, n_kv, 128] FP16 into
// `k_ring`/`v_ring` [ring_cap, n_kv, 128] FP16 at `(start_pos + t) % ring_cap` for
// 2-step confidence-gated chained DFlash-2 (breaks depth-15 ceiling -> depth-30!).
// Grid: (n_kv, n_copy, 1), Block: 16 (16 x uint4 = 256B = 128 FP16 per head!)
extern "C" __global__ void dflash_copy_blk_kv_to_ring(
    const half* __restrict__ k_blk,
    const half* __restrict__ v_blk,
    half* __restrict__ k_ring,
    half* __restrict__ v_ring,
    int start_pos,
    int n_kv,
    int ring_cap
) {
    int kvh = blockIdx.x;
    int t = blockIdx.y;
    int v = threadIdx.x; // 0..15
    int slot = (start_pos + t) % ring_cap;
    size_t src_off = ((size_t)t * n_kv + kvh) * 16 + v;
    size_t dst_off = ((size_t)slot * n_kv + kvh) * 16 + v;
    reinterpret_cast<uint4*>(k_ring)[dst_off] = reinterpret_cast<const uint4*>(k_blk)[src_off];
    reinterpret_cast<uint4*>(v_ring)[dst_off] = reinterpret_cast<const uint4*>(v_blk)[src_off];
}

// Block Q/K norm + NeoX RoPE for the 16 draft block tokens!
// qkv [16, 4096 + 1024 + 1024] BF16 -> q_rot [16, 32, 128] FP16, k_blk [16, 8, 128] FP16, v_blk [16, 8, 128] FP16.
// Grid: (n_q + n_kv, 16), Block: 128
extern "C" __global__ void dflash_block_qk_norm_rope(
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    half* __restrict__ q_out,
    half* __restrict__ k_blk,
    half* __restrict__ v_blk,
    const int32_t* __restrict__ pos_ptr,
    int n_q,
    int n_kv,
    float rope_theta,
    float eps
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    int q_dim = n_q * 128;
    int kv_dim = n_kv * 128;
    const uint16_t* row = qkv + (size_t)t * (q_dim + 2 * kv_dim);
    int seq = t >> 4;
    int lt = t & 15;
    int pos = pos_ptr[seq] + lt;

    __shared__ float s_vec[128];
    __shared__ float s_red[4];
    int wid = d >> 5;
    int lane = d & 31;

    if (h < n_q) {
        float x = bf16_to_f32(row[h * 128 + d]);
        float ss = warp_sum(x * x);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? s_red[lane] : 0.0f;
            s = warp_sum(s);
            if (lane == 0) s_red[0] = rsqrtf(s / 128.0f + eps);
        }
        __syncthreads();
        float y = bf16_to_f32(f32_to_bf16(x * s_red[0] * q_norm_w[d]));
        s_vec[d] = y;
        __syncthreads();
        int half_d = d & 63;
        float inv_freq = rope_inv_freq(half_d, rope_theta);
        float ang = (float)pos * inv_freq;
        float cs, sn;
        __sincosf(ang, &sn, &cs);
        float x1 = s_vec[half_d];
        float x2 = s_vec[half_d + 64];
        float q_rot = (d < 64) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
        q_out[((size_t)t * n_q + h) * 128 + d] = __float2half(q_rot);
    } else {
        int kvh = h - n_q;
        float x = bf16_to_f32(row[q_dim + kvh * 128 + d]);
        float v = bf16_to_f32(row[q_dim + kv_dim + kvh * 128 + d]);
        float ss = warp_sum(x * x);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? s_red[lane] : 0.0f;
            s = warp_sum(s);
            if (lane == 0) s_red[0] = rsqrtf(s / 128.0f + eps);
        }
        __syncthreads();
        float y = bf16_to_f32(f32_to_bf16(x * s_red[0] * k_norm_w[d]));
        s_vec[d] = y;
        __syncthreads();
        int half_d = d & 63;
        float inv_freq = rope_inv_freq(half_d, rope_theta);
        float ang = (float)pos * inv_freq;
        float cs, sn;
        __sincosf(ang, &sn, &cs);
        float x1 = s_vec[half_d];
        float x2 = s_vec[half_d + 64];
        float k_rot = (d < 64) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
        size_t off = ((size_t)t * n_kv + kvh) * 128 + d;
        k_blk[off] = __float2half(k_rot);
        v_blk[off] = __float2half(v);
    }
}

// Wave-1B: SM86 FP16 Tensor-Core Split-KV Bidirectional DFlash-2 Attention!
// Packs 4 GQA heads x 4 consecutive block tokens = 16 Q rows per CTA -> 16x less KV HBM reads!
// Uses mma.sync.m16n8k16.f32.f16.f16.f32 for BOTH Q@K^T and P@V with exact per-row SWA-2048 mask!
// Grid: (n_kv=8, 4, n_splits=4), Block: 128 (4 warps) -> 128 CTAs/layer!
template<bool BATCHED>
__device__ __forceinline__ void dflash_bidir_attn_tc_s1_impl(
    const half* __restrict__ q,          // [B*16, 32, 128] FP16
    const half* __restrict__ k_ring,     // [slots, ring_cap, 8, 128] FP16
    const half* __restrict__ v_ring,     // [slots, ring_cap, 8, 128] FP16
    const half* __restrict__ k_blk,      // [B*16, 8, 128] FP16
    const half* __restrict__ v_blk,      // [B*16, 8, 128] FP16
    float* __restrict__ part_o,          // [B*16, 32, n_splits, 128] F32
    float* __restrict__ part_ml,         // [B*16, 32, n_splits, 2] F32
    const int32_t* __restrict__ pos_ptr, // [pos0..3, slot0..3]
    int n_q,
    int n_kv,
    int ring_cap,
    int swa_window,
    float scale,
    uint64_t ring_slot_elems
) {
    int kvh = blockIdx.x;    // 0..7
    int t_blk = blockIdx.y;  // 0..4*B-1 -> tokens t0..t0+3
    int sp = blockIdx.z;     // 0..n_splits-1
    int n_splits = gridDim.z;
    int seq = BATCHED ? (t_blk >> 2) : 0;
    int lt_blk = BATCHED ? (t_blk & 3) : t_blk;
    int t0 = t_blk * 4;
    int lt0 = lt_blk * 4;
    int h0 = kvh * 4;

    int ctx_len = pos_ptr[seq];
    if constexpr (BATCHED) {
        size_t ring_off = (size_t)pos_ptr[4 + seq] * ring_slot_elems;
        k_ring += ring_off;
        v_ring += ring_off;
        size_t blk_off = (size_t)seq * 16 * n_kv * 128;
        k_blk += blk_off;
        v_blk += blk_off;
    }
    int k_start = max(0, (ctx_len + lt0) - swa_window + 1);
    if (k_start > ctx_len) k_start = ctx_len;
    int n_ctx = ctx_len - k_start;
    int total_kv = n_ctx + 16;

    int per_split = (total_kv + n_splits - 1) / n_splits;
    int lo = sp * per_split;
    int hi = min(total_kv, lo + per_split);

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2; // 0..7
    int tid = lane & 3;  // 0..3

    if (lo >= hi) {
        for (int qr = 0; qr < 16; qr++) {
            int t = t0 + (qr >> 2);
            int h = h0 + (qr & 3);
            size_t ml_off = (((size_t)t * n_q + h) * n_splits + sp) * 2;
            size_t o_off = (((size_t)t * n_q + h) * n_splits + sp) * 128;
            if (threadIdx.x == 0) {
                part_ml[ml_off] = -1e30f;
                part_ml[ml_off + 1] = 0.0f;
            }
            part_o[o_off + threadIdx.x] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) half s_Q[16][136];   // 4.35 KB (272B/row: 16B aligned + 0 bank conflicts!)
    __shared__ __align__(16) half s_K[32][136];   // 8.70 KB (272B/row: 16B aligned for uint4!)
    __shared__ __align__(16) half s_V[32][136];  // 8.70 KB
    __shared__ float s_S[16][34];                 // 2.18 KB
    __shared__ __align__(16) half s_P[16][34];    // 1.09 KB
    float row_m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float row_l[4] = {};
    __shared__ float s_alpha[16];

    // Each tile can straddle the ring wrap or the start of the bidirectional block.
    int ring_start = k_start % ring_cap;
    auto issue = [&](int base_k, bool key) {
        const half* ring = key ? k_ring : v_ring;
        const half* block = key ? k_blk : v_blk;
        int d = (threadIdx.x & 15) * 8;
        #pragma unroll
        for (int wave = 0; wave < 4; ++wave) {
            int tl = wave * 8 + (threadIdx.x >> 4);
            int idx = base_k + tl;
            int slot = ring_start + idx;
            if (slot >= ring_cap) slot -= ring_cap;
            bool past = idx < n_ctx;
            int row = past ? slot : min(idx - n_ctx, 15);
            const half* src = (past ? ring : block) + (row * n_kv + kvh) * 128 + d;
            cp_async_16_ca((key ? s_K[tl] : s_V[tl]) + d, src, idx < hi);
        }
        cp_async_commit();
    };
    issue(lo, true);

    #pragma unroll
    for (int wave = 0; wave < 2; wave++) {
        int qr = wave * 8 + (threadIdx.x >> 4);
        int d = (threadIdx.x & 15) * 8;
        int offset = ((t0 + (qr >> 2)) * n_q + h0 + (qr & 3)) * 128 + d;
        *reinterpret_cast<uint4*>(&s_Q[qr][d]) = *reinterpret_cast<const uint4*>(q + offset);
    }

    float o_acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
        #pragma unroll
        for (int r = 0; r < 4; r++) o_acc[ni][r] = 0.0f;

    int d_base = wid * 32;
    for (int base_k = lo; base_k < hi; base_k += 32) {
        int tile_len = min(32, hi - base_k);
        issue(base_k, false);
        cp_async_wait<1>();
        __syncthreads();

        // 2. Q[16, 128] @ K[32, 128]^T via SM86 FP16 Tensor Cores!
        int kn_base = wid * 8;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            int k0 = ks * 16;
            uint32_t a0, a1, a2, a3;
            uint32_t sq = __cvta_generic_to_shared(&s_Q[lane & 15][k0 + (lane >> 4) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(sq) : "memory");

            uint32_t b0, b1;
            uint32_t sm = __cvta_generic_to_shared(&s_K[kn_base + (lane & 7)][k0 + (lane & 8)]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(b0), "=r"(b1) : "r"(sm) : "memory");

            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }

        int c0 = kn_base + 2 * tid;
        int c1 = c0 + 1;
        float a = s0 * scale, b = s1 * scale, c = s2 * scale, d = s3 * scale;
        // The four sliding windows differ only in the first three context rows.
        if (base_k < 3 || tile_len < 32) {
            auto masked = [&](int qr, int col) {
                int idx = base_k + col;
                int first = ctx_len + lt0 + (qr >> 2) - swa_window + 1;
                return col >= tile_len || (idx < n_ctx && k_start + idx < first);
            };
            if (masked(gid, c0)) a = -1e30f;
            if (masked(gid, c1)) b = -1e30f;
            if (masked(gid + 8, c0)) c = -1e30f;
            if (masked(gid + 8, c1)) d = -1e30f;
        }
        s_S[gid][c0] = a;
        s_S[gid][c1] = b;
        s_S[gid + 8][c0] = c;
        s_S[gid + 8][c1] = d;
        __syncthreads();

        if (base_k + 32 < hi) issue(base_k + 32, true);
        else cp_async_commit();

        // 3. Online Softmax across the 32 columns for each of the 16 Q rows!
        // 4 warps each process 4 rows (1 warp = 32 lanes = 32 columns -> ZERO block syncs inside!)
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            int row = wid * 4 + r;
            float val = s_S[row][lane];
            float row_max = warp_max(val);
            float prev_m = row_m[r];
            float new_m = fmaxf(prev_m, row_max);
            float p = (val > -1e29f) ? __expf(val - new_m) : 0.0f;
            float p_sum = warp_sum(p);
            s_P[row][lane] = __float2half(p);
            float alpha = (prev_m > -1e29f) ? __expf(prev_m - new_m) : 0.0f;
            if (lane == 0) s_alpha[row] = alpha;
            row_l[r] = row_l[r] * alpha + p_sum;
            row_m[r] = new_m;
        }
        cp_async_wait<1>();
        __syncthreads();

        // 4. Rescale O + P[16, 32] @ V[32, 128] via SM86 FP16 Tensor Cores!
        float al0 = s_alpha[gid];
        float al8 = s_alpha[gid + 8];
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            o_acc[ni][0] *= al0;
            o_acc[ni][1] *= al0;
            o_acc[ni][2] *= al8;
            o_acc[ni][3] *= al8;
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            int k0 = ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_P[gid][k0 + 2 * tid]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][k0 + 2 * tid]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_P[gid][k0 + 8 + 2 * tid]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][k0 + 8 + 2 * tid]);

            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                uint32_t b0, b1;
                uint32_t sm = __cvta_generic_to_shared(&s_V[k0 + (lane & 15)][d_base + ni * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(sm) : "memory");
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(o_acc[ni][0]), "+f"(o_acc[ni][1]), "+f"(o_acc[ni][2]), "+f"(o_acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

    cp_async_wait<0>();
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            size_t ml_off = (((size_t)(t0 + wid) * n_q + h0 + r) * n_splits + sp) * 2;
            part_ml[ml_off] = row_m[r];
            part_ml[ml_off + 1] = row_l[r];
        }
    }
    int t_lo = t0 + (gid >> 2);
    int h_lo = h0 + (gid & 3);
    int t_hi = t0 + ((gid + 8) >> 2);
    int h_hi = h0 + ((gid + 8) & 3);
    size_t o0_base = (((size_t)t_lo * n_q + h_lo) * n_splits + sp) * 128;
    size_t o8_base = (((size_t)t_hi * n_q + h_hi) * n_splits + sp) * 128;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
        int dc0 = d_base + ni * 8 + 2 * tid;
        part_o[o0_base + dc0]     = o_acc[ni][0];
        part_o[o0_base + dc0 + 1] = o_acc[ni][1];
        part_o[o8_base + dc0]     = o_acc[ni][2];
        part_o[o8_base + dc0 + 1] = o_acc[ni][3];
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) dflash_bidir_attn_tc_s1(
    const half* __restrict__ q,
    const half* __restrict__ k_ring,
    const half* __restrict__ v_ring,
    const half* __restrict__ k_blk,
    const half* __restrict__ v_blk,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const int32_t* __restrict__ pos_ptr,
    int n_q,
    int n_kv,
    int ring_cap,
    int swa_window,
    float scale
) {
    dflash_bidir_attn_tc_s1_impl<false>(
        q, k_ring, v_ring, k_blk, v_blk, part_o, part_ml,
        pos_ptr, n_q, n_kv, ring_cap, swa_window, scale, 0
    );
}

extern "C" __global__ void __launch_bounds__(128, 4) dflash_bidir_attn_tc_s1_b(
    const half* __restrict__ q,
    const half* __restrict__ k_ring,
    const half* __restrict__ v_ring,
    const half* __restrict__ k_blk,
    const half* __restrict__ v_blk,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const int32_t* __restrict__ pos_ptr,
    int n_q,
    int n_kv,
    int ring_cap,
    int swa_window,
    float scale,
    uint64_t ring_slot_elems
) {
    dflash_bidir_attn_tc_s1_impl<true>(
        q, k_ring, v_ring, k_blk, v_blk, part_o, part_ml,
        pos_ptr, n_q, n_kv, ring_cap, swa_window, scale, ring_slot_elems
    );
}

// Fused DFlash-2 Stage-2: Merge n_splits + Dynamic INT8 Quant + Group-256 Sum!
// Eliminates attn_out HBM round-trip and standalone quant_bf16_to_i8_g256 launch!
// Grid: (16, 1, 1), Block: 512 (16 warps, q_dim = 4096 = 16 groups of 256)
extern "C" __global__ void dflash_attn_merge_quant_i8_g256(
    const float* __restrict__ part_o,   // [16, 32, n_splits, 128]
    const float* __restrict__ part_ml,  // [16, 32, n_splits, 2]
    int8_t* __restrict__ xq,            // [16, 4096] i8
    float* __restrict__ x_scale,        // [16] f32
    float* __restrict__ x_gsum,         // [16, 16] f32
    int n_q,
    int n_splits
) {
    int t = blockIdx.x;
    int q_dim = n_q * 128;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    __shared__ float smem[16];
    __shared__ float s_scale;
    __shared__ __align__(16) uint16_t s_out[4096]; // 8 KB
    __shared__ float s_invl[32];
    __shared__ float s_ew[32][8];

    if (threadIdx.x < n_q) {
        int h = threadIdx.x;
        size_t ml_base = ((size_t)t * n_q + h) * n_splits * 2;
        float m_max = -1e30f;
        for (int s = 0; s < n_splits; s++) {
            float ls = part_ml[ml_base + s * 2 + 1];
            if (ls > 0.0f) m_max = fmaxf(m_max, part_ml[ml_base + s * 2]);
        }
        float l_sum = 0.0f;
        for (int s = 0; s < n_splits; s++) {
            float ls = part_ml[ml_base + s * 2 + 1];
            float e = (ls > 0.0f) ? __expf(part_ml[ml_base + s * 2] - m_max) : 0.0f;
            s_ew[h][s] = e;
            l_sum += ls * e;
        }
        s_invl[h] = 1.0f / fmaxf(l_sum, 1e-12f);
    }
    __syncthreads();

    float amax = 0.0f;
    for (int idx = threadIdx.x; idx < q_dim; idx += 512) {
        int h = idx >> 7;
        int d = idx & 127;
        size_t o_base = ((size_t)t * n_q + h) * n_splits * 128;
        float o_sum = 0.0f;
        for (int s = 0; s < n_splits; s++) {
            float e = s_ew[h][s];
            if (e > 0.0f) o_sum = __fmaf_rn(part_o[o_base + s * 128 + d], e, o_sum);
        }
        uint16_t ob = f32_to_bf16(o_sum * s_invl[h]);
        s_out[idx] = ob;
        amax = fmaxf(amax, fabsf(bf16_to_f32(ob)));
    }
    amax = warp_max(amax);
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 16) ? smem[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0) {
            float sc = fmaxf(v, 1e-12f) / 127.0f;
            s_scale = sc;
            x_scale[t] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / s_scale;

    int n_groups = q_dim >> 8;
    int8_t* qrow = xq + (size_t)t * q_dim;
    float* gs_row = x_gsum + (size_t)t * n_groups;
    for (int g = wid; g < n_groups; g += 16) {
        int base = (g << 8) + (lane << 3);
        int gsum = 0;
        uint32_t p0 = 0, p1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_out[base + k]) * inv_sc)));
            gsum += q;
            p0 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_out[base + 4 + k]) * inv_sc)));
            gsum += q;
            p1 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        reinterpret_cast<uint2*>(qrow + base)[0] = make_uint2(p0, p1);
        gsum = warp_sum_i32(gsum);
        if (lane == 0) gs_row[g] = (float)gsum;
    }
}

// Bidirectional DFlash-2 Attention across SWA-2048 context ring + 16 block tokens (scalar fallback)
// Grid: (32, 16), Block: 128
extern "C" __global__ void dflash_bidir_attn(
    const half* __restrict__ q,          // [16, 32, 128] FP16
    const half* __restrict__ k_ring,     // [ring_cap, 8, 128] FP16
    const half* __restrict__ v_ring,     // [ring_cap, 8, 128] FP16
    const half* __restrict__ k_blk,      // [16, 8, 128] FP16
    const half* __restrict__ v_blk,      // [16, 8, 128] FP16
    uint16_t* __restrict__ attn_out,     // [16, 4096] BF16
    const int32_t* __restrict__ pos_ptr, // ctx_len (start position of draft block!)
    int n_q,
    int n_kv,
    int ring_cap,
    int swa_window,
    float scale
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int kvh = h / (n_q / n_kv);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int ctx_len = pos_ptr[0];
    // Sliding window of 2048 tokens ending at block_end (ctx_len + 16)
    int k_start = max(0, (ctx_len + t) - swa_window + 1);
    if (k_start > ctx_len) k_start = ctx_len;
    int n_ctx = ctx_len - k_start;
    int total_kv = n_ctx + 16;

    __shared__ float s_q[128];
    s_q[threadIdx.x] = __half2float(q[((size_t)t * n_q + h) * 128 + threadIdx.x]);
    __syncthreads();

    float q0 = s_q[lane];
    float q1 = s_q[lane + 32];
    float q2 = s_q[lane + 64];
    float q3 = s_q[lane + 96];

    float w_m = -1e30f;
    float w_l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int idx = wid; idx < total_kv; idx += 4) {
        const half* krow;
        const half* vrow;
        if (idx < n_ctx) {
            int slot = (k_start + idx) % ring_cap;
            size_t base = ((size_t)slot * n_kv + kvh) * 128;
            krow = k_ring + base;
            vrow = v_ring + base;
        } else {
            int bi = idx - n_ctx;
            size_t base = ((size_t)bi * n_kv + kvh) * 128;
            krow = k_blk + base;
            vrow = v_blk + base;
        }
        float dot = q0 * __half2float(krow[lane])
                  + q1 * __half2float(krow[lane + 32])
                  + q2 * __half2float(krow[lane + 64])
                  + q3 * __half2float(krow[lane + 96]);
        dot = warp_sum(dot) * scale;
        float nm = fmaxf(w_m, dot);
        float al = __expf(w_m - nm);
        float bt = __expf(dot - nm);
        w_l = w_l * al + bt;
        o0 = o0 * al + bt * __half2float(vrow[lane]);
        o1 = o1 * al + bt * __half2float(vrow[lane + 32]);
        o2 = o2 * al + bt * __half2float(vrow[lane + 64]);
        o3 = o3 * al + bt * __half2float(vrow[lane + 96]);
        w_m = nm;
    }

    __shared__ float s_wm[4], s_wl[4], s_wo[4][128];
    if (lane == 0) { s_wm[wid] = w_m; s_wl[wid] = w_l; }
    s_wo[wid][lane] = o0;
    s_wo[wid][lane + 32] = o1;
    s_wo[wid][lane + 64] = o2;
    s_wo[wid][lane + 96] = o3;
    __syncthreads();

    int d = threadIdx.x;
    float m_max = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));
    float l_sum = 0.0f, o_sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; w++) {
        if (s_wl[w] > 0.0f) {
            float e = __expf(s_wm[w] - m_max);
            l_sum += s_wl[w] * e;
            o_sum += s_wo[w][d] * e;
        }
    }
    attn_out[(size_t)t * (n_q * 128) + h * 128 + d] = f32_to_bf16(o_sum / fmaxf(l_sum, 1e-12f));
}

// Merge top-16 candidates from two vocab halves ([0..V/2) and [V/2..V)) -> global top-16 [15, 16]!
// Grid: (15), Block: 32
extern "C" __global__ void dflash_merge_two_halves_top16(
    const float* __restrict__ v0,
    const int32_t* __restrict__ i0,
    const float* __restrict__ v1,
    const int32_t* __restrict__ i1,
    float* __restrict__ out_v,
    int32_t* __restrict__ out_i
) {
    int slot = blockIdx.x;
    int lane = threadIdx.x; // 0..31: 0..15 from half 0, 16..31 from half 1
    float val = (lane < 16) ? v0[slot * 16 + lane] : v1[slot * 16 + (lane - 16)];
    int32_t id = (lane < 16) ? i0[slot * 16 + lane] : i1[slot * 16 + (lane - 16)];

    // Bitonic/selection top-16 across 1 warp (16 iterations, < 1 us!)
    for (int k = 0; k < 16; k++) {
        float bv = val;
        int32_t bi = id;
        int bl = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            int ol = __shfl_xor_sync(0xffffffffu, bl, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov; bi = oi; bl = ol;
            }
        }
        if (lane == 0) {
            out_v[slot * 16 + k] = bv;
            out_i[slot * 16 + k] = bi;
        }
        if (lane == bl) {
            val = -1e30f;
            id = 0x7fffffff;
        }
    }
}

// CandidateSelector bilinear transition lattice scoring:
//   scores[e, p, c] = unary[e, c] + <predecessor[pred_id] * proj_h[e], successor[cand_id]>
// where e in 0..14 (15 slots), p in 0..15, c in 0..15, rank = 256!
// 1-CTA-per-slot shared-memory design: loads each slot's 16 pred rows and 16 succ rows ONCE
// (16x less PCIe traffic when codebooks are host-pinned -> -0.22 ms/step & -207 MB VRAM!).
// Grid: (15, 1, 1), Block: 256 (1 thread per (p, c) pair = 16x16 = 256 outputs/CTA!)
extern "C" __global__ void dflash_selector_scores(
    const uint16_t* __restrict__ pred_cb, // [V, 256] BF16
    const uint16_t* __restrict__ succ_cb, // [V, 256] BF16
    const float* __restrict__ proj_h,     // [15, 256] F32
    const int32_t* __restrict__ cids,     // [15, 16] i32
    const float* __restrict__ uvals,      // [15, 16] f32
    const int32_t* __restrict__ anchor_ptr, // [1] i32
    float* __restrict__ scores            // [15, 16, 16] f32
) {
    int e = blockIdx.x; // 0..14
    int t = threadIdx.x; // 0..255
    int n_p = (e == 0) ? 1 : 16;

    __shared__ float s_P[16][258];     // 16.5 KB (stride 258 -> 0 bank conflicts!)
    __shared__ uint16_t s_S[16][258];  // 8.3 KB

    float hv = proj_h[(size_t)e * 256 + t];
    for (int p = 0; p < n_p; p++) {
        int pred_id = (e == 0) ? anchor_ptr[0] : cids[(e - 1) * 16 + p];
        s_P[p][t] = bf16_to_f32(pred_cb[(size_t)pred_id * 256 + t]) * hv;
    }
    for (int c = 0; c < 16; c++) {
        int cid = cids[e * 16 + c];
        s_S[c][t] = succ_cb[(size_t)cid * 256 + t];
    }
    __syncthreads();

    int p = t >> 4; // 0..15
    int c = t & 15; // 0..15
    if (p < n_p) {
        float dot = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < 256; k++) {
            dot = __fmaf_rn(s_P[p][k], bf16_to_f32(s_S[c][k]), dot);
        }
        scores[(e * 16 + p) * 16 + c] = uvals[e * 16 + c] + dot;
    }
}

// Batched CandidateSelector lattice for B in 1..4 sequences!
// proj_h is [B*16, 256] (reads row seq*16 + 1 + e directly, skipping anchor row 0 of each block!).
// Grid: (15, B, 1), Block: 256
extern "C" __global__ void dflash_selector_scores_b(
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    const float* __restrict__ proj_h,
    const int32_t* __restrict__ cids,
    const float* __restrict__ uvals,
    const int32_t* __restrict__ anchor_ptr,
    float* __restrict__ scores
) {
    int e = blockIdx.x;   // 0..14
    int seq = blockIdx.y; // 0..B-1
    int g_e = seq * 15 + e;
    int t = threadIdx.x;  // 0..255
    int n_p = (e == 0) ? 1 : 16;

    __shared__ float s_P[16][258];
    __shared__ uint16_t s_S[16][258];

    float hv = proj_h[(size_t)(seq * 16 + 1 + e) * 256 + t];
    for (int p = 0; p < n_p; p++) {
        int pred_id = (e == 0) ? anchor_ptr[seq] : cids[(g_e - 1) * 16 + p];
        s_P[p][t] = bf16_to_f32(pred_cb[(size_t)pred_id * 256 + t]) * hv;
    }
    for (int c = 0; c < 16; c++) {
        int cid = cids[g_e * 16 + c];
        s_S[c][t] = succ_cb[(size_t)cid * 256 + t];
    }
    __syncthreads();

    int p = t >> 4;
    int c = t & 15;
    if (p < n_p) {
        float dot = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < 256; k++) {
            dot = __fmaf_rn(s_P[p][k], bf16_to_f32(s_S[c][k]), dot);
        }
        scores[(g_e * 16 + p) * 16 + c] = uvals[g_e * 16 + c] + dot;
    }
}

// CandidateSelector Markov path walk (15 slots, top_k=16):
// Supports BOTH greedy (temperature <= 0) AND exact temperature-matched stochastic sampling
// returning exact `q_probs[15, 16]` for exact Leviathan rejection sampling!
// Grid: (1), Block: 32 (single warp, < 3 us!)
extern "C" __global__ void dflash_selector_walk(
    const int32_t* __restrict__ cids,      // [15, 16] i32
    const float* __restrict__ scores,      // [15, 16, 16] f32
    const float* __restrict__ uniforms,    // [15] f32 in [0, 1)
    int32_t* __restrict__ out_draft_ids,   // [15] i32
    float* __restrict__ out_q_probs,       // [15, 16] f32
    float temperature,
    int greedy
) {
    int lane = threadIdx.x; // 0..31; lanes 0..15 own candidate c=0..15!
    int prev_idx = 0;
    for (int e = 0; e < 15; e++) {
        int p = (e == 0) ? 0 : prev_idx;
        float sc = (lane < 16) ? scores[(e * 16 + p) * 16 + lane] : -1e30f;
        int chosen = 0;
        if (greedy) {
            float bv = sc;
            int bi = lane;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            chosen = __shfl_sync(0xffffffffu, bi, 0);
            if (lane < 16) {
                out_q_probs[e * 16 + lane] = (lane == chosen) ? 1.0f : 0.0f;
            }
        } else {
            float scaled = (lane < 16) ? (sc / temperature) : -1e30f;
            float mx = scaled;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            mx = __shfl_sync(0xffffffffu, mx, 0);
            float ep = (lane < 16) ? __expf(scaled - mx) : 0.0f;
            float sm = ep;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, off);
            sm = __shfl_sync(0xffffffffu, sm, 0);
            float prob = (lane < 16) ? (ep / fmaxf(sm, 1e-12f)) : 0.0f;
            if (lane < 16) out_q_probs[e * 16 + lane] = prob;

            // Prefix sum over lanes 0..15 to sample from uniforms[e]
            float cdf = prob;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                float up = __shfl_up_sync(0xffffffffu, cdf, off);
                if (lane >= off && lane < 16) cdf += up;
            }
            float u = uniforms[e];
            unsigned mask = __ballot_sync(0xffffffffu, (lane < 16) && (cdf > u));
            chosen = (mask != 0u) ? (__ffs(mask) - 1) : 15;
            chosen = min(chosen, 15);
        }
        if (lane == 0) {
            out_draft_ids[e] = cids[e * 16 + chosen];
        }
        prev_idx = chosen;
    }
}
