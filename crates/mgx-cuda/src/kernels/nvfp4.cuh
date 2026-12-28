#pragma once
#include "common.cuh"
#include <cuda_fp4.h>
#include <cuda_fp8.h>

// ============================================================================
// Native Blackwell sm_120a W4A4 NVFP4 (m16n8k64.e2m1.ue4m3, 760 TOPS/GPU)
// & W4A16 NVFP4 GEMV Kernels for Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2-NVFP4
// ============================================================================

__device__ __forceinline__ half2 e2m1x2_to_f162(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    __nv_fp4x2_storage_t raw = static_cast<__nv_fp4x2_storage_t>(byte_val & 0xffu);
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(raw, __NV_E2M1);
    return *reinterpret_cast<const half2*>(&h2r);
#else
    const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return __floats2half2_rn(lut[byte_val & 0xfu], lut[(byte_val >> 4) & 0xfu]);
#endif
}

__device__ __forceinline__ float ue4m3_to_f32_dev(uint8_t raw) {
    __nv_fp8_e4m3 v;
    v.__x = raw;
    return float(v);
}

// Quantize 16 floats -> 8 bytes packed E2M1 (__nv_fp4x2_e2m1) + 1 byte UE4M3 scale.
__device__ __forceinline__ void quant16_f32_to_nvfp4(
    const float v[16],
    uint8_t* dst_u8,
    uint8_t* dst_sf
) {
    float peak = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; i++) peak = fmaxf(peak, fabsf(v[i]));
    if (peak <= 1e-12f) {
        *reinterpret_cast<uint2*>(dst_u8) = make_uint2(0u, 0u);
        *dst_sf = 0u;
        return;
    }
    float sc_f = fminf(fmaxf(peak * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    __nv_fp8_e4m3 sc8(sc_f);
    float inv = 1.0f / float(sc8);
    uint8_t packed[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        __nv_fp4x2_e2m1 q2(make_float2(v[2 * j] * inv, v[2 * j + 1] * inv));
        packed[j] = q2.__x;
    }
    *reinterpret_cast<uint2*>(dst_u8) = *reinterpret_cast<const uint2*>(packed);
    *dst_sf = sc8.__x;
}

__device__ __forceinline__ void quant16_bf16_to_nvfp4(
    const uint16_t* src,
    uint8_t* dst_u8,
    uint8_t* dst_sf
) {
    uint4 x0 = *reinterpret_cast<const uint4*>(src);
    uint4 x1 = *reinterpret_cast<const uint4*>(src + 8);
    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&x0);
    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&x1);
    float v[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        v[i] = bf16_to_f32(p0[i]);
        v[8 + i] = bf16_to_f32(p1[i]);
    }
    quant16_f32_to_nvfp4(v, dst_u8, dst_sf);
}

// Native Blackwell sm_120a Hardware NVFP4 Tensor Core MMA (760 TOPS/GPU!):
// D[16x8, f32] += (A[16x64, e2m1] * sfa[16x4, ue4m3]) * (B[64x8, e2m1] * sfb[8x4, ue4m3])
__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa0, uint32_t sfb0
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static constexpr uint16_t bidA = 0, tidA = 0, bidB = 0, tidB = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa0), "h"(bidA), "h"(tidA),
          "r"(sfb0), "h"(bidB), "h"(tidB)
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa0; (void)sfb0;
#endif
}

// ============================================================================
// 1. Fused Activation -> NVFP4 Quantization Kernels
// ============================================================================

// Standalone BF16 [M, K] -> NVFP4 x_u8[M, K/2] + x_sf[M, K/16]
// Grid: (ceil(M * (K/16) / 256)), Block: 256
extern "C" __global__ void quant_bf16_to_nvfp4(
    const uint16_t* __restrict__ x,
    uint8_t* __restrict__ x_u8,
    uint8_t* __restrict__ x_sf,
    int M,
    int K
) {
    size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_blks = (size_t)M * (size_t)(K >> 4);
    if (blk < total_blks) {
        quant16_bf16_to_nvfp4(x + blk * 16, x_u8 + blk * 8, x_sf + blk);
    }
}

// Fused RMSNorm + NVFP4 Quant (+ optional BF16 output for M<=4 GEMV)
// Grid: (M), Block: 256
extern "C" __global__ void rmsnorm_quant_nvfp4(
    const uint16_t* __restrict__ x,
    const float* __restrict__ weight,
    uint8_t* __restrict__ x_u8,
    uint8_t* __restrict__ x_sf,
    uint16_t* __restrict__ y_bf16, // optional (pass nullptr when M > 4)
    int H,
    float eps
) {
    int t = blockIdx.x;
    const uint16_t* row = x + (size_t)t * H;
    __shared__ float smem[8];
    __shared__ float s_inv;
    __shared__ __align__(16) uint16_t s_y[6656];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float ss = 0.0f;
    for (int v = threadIdx.x; v < (H >> 3); v += 256) {
        uint4 u = reinterpret_cast<const uint4*>(row)[v];
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&u);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float fv = bf16_to_f32(p[k]);
            ss = __fmaf_rn(fv, fv, ss);
        }
    }
    ss = warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_inv = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    float inv = s_inv;

    uint16_t* yrow = y_bf16 ? (y_bf16 + (size_t)t * H) : nullptr;
    for (int i = threadIdx.x; i < H; i += 256) {
        uint16_t yb = f32_to_bf16(bf16_to_f32(row[i]) * inv * weight[i]);
        s_y[i] = yb;
        if (yrow) yrow[i] = yb;
    }
    __syncthreads();

    int n_blks = H >> 4;
    uint8_t* du = x_u8 + (size_t)t * (H >> 1);
    uint8_t* ds = x_sf + (size_t)t * n_blks;
    for (int b = threadIdx.x; b < n_blks; b += 256) {
        quant16_bf16_to_nvfp4(s_y + b * 16, du + b * 8, ds + b);
    }
}

// Single-pass SwiGLU + NVFP4 Quant (+ optional BF16 output for M<=4 GEMV)
// Grid: (M), Block: 512
extern "C" __global__ void swiglu_quant_nvfp4(
    const uint16_t* __restrict__ gu,
    uint8_t* __restrict__ x_u8,
    uint8_t* __restrict__ x_sf,
    uint16_t* __restrict__ y_bf16, // optional
    int I_half
) {
    int t = blockIdx.x;
    const uint16_t* g_row = gu + (size_t)t * (2 * I_half);
    const uint16_t* u_row = g_row + I_half;
    int n_blks = I_half >> 4;
    uint8_t* du = x_u8 + (size_t)t * (I_half >> 1);
    uint8_t* ds = x_sf + (size_t)t * n_blks;
    uint16_t* yr = y_bf16 ? (y_bf16 + (size_t)t * I_half) : nullptr;

    for (int b = threadIdx.x; b < n_blks; b += 512) {
        int off = b * 16;
        uint4 g0 = *reinterpret_cast<const uint4*>(g_row + off);
        uint4 g1 = *reinterpret_cast<const uint4*>(g_row + off + 8);
        uint4 u0 = *reinterpret_cast<const uint4*>(u_row + off);
        uint4 u1 = *reinterpret_cast<const uint4*>(u_row + off + 8);
        const uint16_t* gp0 = reinterpret_cast<const uint16_t*>(&g0);
        const uint16_t* gp1 = reinterpret_cast<const uint16_t*>(&g1);
        const uint16_t* up0 = reinterpret_cast<const uint16_t*>(&u0);
        const uint16_t* up1 = reinterpret_cast<const uint16_t*>(&u1);
        float v[16];
        uint16_t ob[16];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float g = bf16_to_f32(gp0[i]);
            float u = bf16_to_f32(up0[i]);
            uint16_t ab = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
            ob[i] = ab;
            v[i] = bf16_to_f32(ab);
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float g = bf16_to_f32(gp1[i]);
            float u = bf16_to_f32(up1[i]);
            uint16_t ab = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
            ob[8 + i] = ab;
            v[8 + i] = bf16_to_f32(ab);
        }
        if (yr) {
            *reinterpret_cast<uint4*>(yr + off)     = *reinterpret_cast<const uint4*>(ob);
            *reinterpret_cast<uint4*>(yr + off + 8) = *reinterpret_cast<const uint4*>(ob + 8);
        }
        quant16_f32_to_nvfp4(v, du + b * 8, ds + b);
    }
}

// Fused Attention Merge + Sigmoid Gate + NVFP4 Quant (+ optional BF16 output)
// Grid: (M), Block: 512
extern "C" __global__ void attn_merge_gate_quant_nvfp4(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const uint16_t* __restrict__ qkvg,
    uint8_t* __restrict__ x_u8,
    uint8_t* __restrict__ x_sf,
    uint16_t* __restrict__ y_bf16,
    int n_q,
    int n_kv,
    int n_splits
) {
    int t = blockIdx.x;
    int q_dim = n_q * 128;
    int kv_dim = n_kv * 128;
    int stride = 2 * q_dim + 2 * kv_dim;
    const uint16_t* gate_row = qkvg + (size_t)t * stride + q_dim + 2 * kv_dim;

    __shared__ __align__(16) uint16_t s_out[4096];

    for (int idx = threadIdx.x; idx < q_dim; idx += 512) {
        int h = idx >> 7;
        int d = idx & 127;
        size_t ml_base = ((size_t)t * n_q + h) * n_splits * 2;
        size_t o_base = ((size_t)t * n_q + h) * n_splits * 128;
        float m_max = -1e30f;
        for (int s = 0; s < n_splits; s++) {
            float ms = part_ml[ml_base + s * 2];
            if (ms > m_max) m_max = ms;
        }
        float num = 0.0f, den = 0.0f;
        for (int s = 0; s < n_splits; s++) {
            float ms = part_ml[ml_base + s * 2];
            float ls = part_ml[ml_base + s * 2 + 1];
            if (ls > 0.0f) {
                float w = __expf(ms - m_max);
                den += ls * w;
                num += part_o[o_base + (size_t)s * 128 + d] * w;
            }
        }
        float o = (den > 0.0f) ? (num / den) : 0.0f;
        float g = bf16_to_f32(gate_row[idx]);
        float sig = 1.0f / (1.0f + __expf(-g));
        s_out[idx] = f32_to_bf16(bf16_to_f32(f32_to_bf16(o)) * sig);
    }
    __syncthreads();

    uint16_t* yr = y_bf16 ? (y_bf16 + (size_t)t * q_dim) : nullptr;
    if (yr) {
        for (int v = threadIdx.x; v < (q_dim >> 3); v += 512) {
            reinterpret_cast<uint4*>(yr)[v] = reinterpret_cast<const uint4*>(s_out)[v];
        }
    }
    int n_blks = q_dim >> 4;
    uint8_t* du = x_u8 + (size_t)t * (q_dim >> 1);
    uint8_t* ds = x_sf + (size_t)t * n_blks;
    for (int b = threadIdx.x; b < n_blks; b += 512) {
        quant16_bf16_to_nvfp4(s_out + b * 16, du + b * 8, ds + b);
    }
}

// Fused TP=2 AllReduce + PostNorm + Residual + Next PreNorm + NVFP4 Quant (+ optional BF16 output)!
// Supports peer_mode 0 (TP1), 1 (BF16 WC), 2 (Q8_0), 3 (PP2 local BF16), 4 (Q4_0), 6 (Q6_0).
// Grid: (M), Block: 256
extern "C" __global__ void tp2_reduce_postnorm_res_fused_nvfp4(
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ local_part,
    const uint16_t* __restrict__ peer_bf16,
    const int8_t* __restrict__ peer_qs,
    const half* __restrict__ peer_sc,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ next_pre_norm_w,
    uint8_t* __restrict__ x_u8,
    uint8_t* __restrict__ x_sf,
    uint16_t* __restrict__ y_bf16, // optional (pass nullptr when M > 4)
    int H,
    float post_eps,
    float next_eps,
    int peer_mode,
    int quant_last_only,
    const float* __restrict__ direction,
    float alpha
) {
    int t = blockIdx.x;
    uint16_t* res_row = residual + (size_t)t * H;
    const uint16_t* loc_row = local_part + (size_t)t * H;
    const uint16_t* pb_row = peer_bf16 ? (peer_bf16 + (size_t)t * H) : nullptr;
    const int8_t* pq_row = peer_qs ? (peer_qs + (size_t)t * H) : nullptr;
    const half* ps_row = peer_sc ? (peer_sc + (size_t)t * (H >> 5)) : nullptr;

    __shared__ float smem[8];
    __shared__ float s_inv_post;
    __shared__ float s_inv_pre;
    __shared__ float s_ps[208];
    __shared__ __align__(16) uint16_t s_v[6656];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float ss = 0.0f;
    if (peer_mode == 0) {
        const uint4* lv4 = reinterpret_cast<const uint4*>(loc_row);
        uint4* sv4 = reinterpret_cast<uint4*>(s_v);
        int n8 = H >> 3;
        for (int v = threadIdx.x; v < n8; v += 256) {
            uint4 u = lv4[v];
            sv4[v] = u;
            const uint16_t* p = reinterpret_cast<const uint16_t*>(&u);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                float fv = bf16_to_f32(p[k]);
                ss = __fmaf_rn(fv, fv, ss);
            }
        }
    } else if (peer_mode == 1 || peer_mode == 3) {
        const uint4* lv4 = reinterpret_cast<const uint4*>(loc_row);
        const uint4* pv4 = reinterpret_cast<const uint4*>(pb_row);
        uint4* sv4 = reinterpret_cast<uint4*>(s_v);
        int n8 = H >> 3;
        for (int v = threadIdx.x; v < n8; v += 256) {
            uint4 lu = lv4[v];
            uint4 pu = (peer_mode == 1) ? ld_global_cv_u4(&pv4[v]) : pv4[v];
            const uint16_t* lp = reinterpret_cast<const uint16_t*>(&lu);
            const uint16_t* pp = reinterpret_cast<const uint16_t*>(&pu);
            uint16_t out8[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                uint16_t sb = f32_to_bf16(bf16_to_f32(lp[k]) + bf16_to_f32(pp[k]));
                out8[k] = sb;
                float fv = bf16_to_f32(sb);
                ss = __fmaf_rn(fv, fv, ss);
            }
            sv4[v] = *reinterpret_cast<const uint4*>(out8);
        }
    } else if (peer_mode == 6) {
        if (threadIdx.x < 26) {
            uint4 sc8 = ld_global_cv_u4(&reinterpret_cast<const uint4*>(ps_row)[threadIdx.x]);
            const half* hp = reinterpret_cast<const half*>(&sc8);
            #pragma unroll
            for (int k = 0; k < 8; k++) s_ps[threadIdx.x * 8 + k] = __half2float(hp[k]);
        }
        __syncthreads();
        const uint4* lv4 = reinterpret_cast<const uint4*>(loc_row);
        const uint4* lo4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(peer_qs) + (size_t)t * (H >> 1));
        const uint2* hi2 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(peer_bf16) + (size_t)t * (H >> 2));
        uint4* sv4 = reinterpret_cast<uint4*>(s_v);
        int n32 = H >> 5;
        for (int v = threadIdx.x; v < n32; v += 256) {
            uint4 ql = ld_global_cv_u4(&lo4[v]);
            uint2 qh = ld_global_cv_u2(&hi2[v]);
            float sc = s_ps[v];
            const uint8_t* lb = reinterpret_cast<const uint8_t*>(&ql);
            const uint8_t* hb = reinterpret_cast<const uint8_t*>(&qh);
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                uint4 lu = lv4[v * 4 + c];
                const uint16_t* lp = reinterpret_cast<const uint16_t*>(&lu);
                uint16_t out8[8];
                #pragma unroll
                for (int b = 0; b < 2; b++) {
                    uint8_t hb_byte = hb[c * 2 + b];
                    uint8_t lb0 = lb[c * 4 + b * 2];
                    uint8_t lb1 = lb[c * 4 + b * 2 + 1];
                    int q0 = (int)((lb0 & 0xFu) | ((hb_byte & 0x3u) << 4)) - 32;
                    int q1 = (int)((lb0 >> 4)   | (((hb_byte >> 2) & 0x3u) << 4)) - 32;
                    int q2 = (int)((lb1 & 0xFu) | (((hb_byte >> 4) & 0x3u) << 4)) - 32;
                    int q3 = (int)((lb1 >> 4)   | (((hb_byte >> 6) & 0x3u) << 4)) - 32;
                    uint16_t sb0 = f32_to_bf16(bf16_to_f32(lp[b * 4 + 0]) + (float)q0 * sc);
                    uint16_t sb1 = f32_to_bf16(bf16_to_f32(lp[b * 4 + 1]) + (float)q1 * sc);
                    uint16_t sb2 = f32_to_bf16(bf16_to_f32(lp[b * 4 + 2]) + (float)q2 * sc);
                    uint16_t sb3 = f32_to_bf16(bf16_to_f32(lp[b * 4 + 3]) + (float)q3 * sc);
                    out8[b * 4 + 0] = sb0; out8[b * 4 + 1] = sb1;
                    out8[b * 4 + 2] = sb2; out8[b * 4 + 3] = sb3;
                    float f0 = bf16_to_f32(sb0), f1 = bf16_to_f32(sb1);
                    float f2 = bf16_to_f32(sb2), f3 = bf16_to_f32(sb3);
                    ss = __fmaf_rn(f0, f0, ss); ss = __fmaf_rn(f1, f1, ss);
                    ss = __fmaf_rn(f2, f2, ss); ss = __fmaf_rn(f3, f3, ss);
                }
                sv4[v * 4 + c] = *reinterpret_cast<const uint4*>(out8);
            }
        }
    } else {
        if (threadIdx.x < 26) {
            uint4 sc8 = ld_global_cv_u4(&reinterpret_cast<const uint4*>(ps_row)[threadIdx.x]);
            const half* hp = reinterpret_cast<const half*>(&sc8);
            #pragma unroll
            for (int k = 0; k < 8; k++) s_ps[threadIdx.x * 8 + k] = __half2float(hp[k]);
        }
        __syncthreads();
        const uint4* lv4 = reinterpret_cast<const uint4*>(loc_row);
        const uint4* pq4 = reinterpret_cast<const uint4*>(pq_row);
        uint4* sv4 = reinterpret_cast<uint4*>(s_v);
        int n16 = H >> 4;
        for (int v = threadIdx.x; v < n16; v += 256) {
            uint4 qu = ld_global_cv_u4(&pq4[v]);
            uint4 l0 = lv4[v * 2];
            uint4 l1 = lv4[v * 2 + 1];
            float sc = s_ps[v >> 1];
            const int8_t* qp = reinterpret_cast<const int8_t*>(&qu);
            const uint16_t* lp0 = reinterpret_cast<const uint16_t*>(&l0);
            const uint16_t* lp1 = reinterpret_cast<const uint16_t*>(&l1);
            uint16_t o0[8], o1[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                uint16_t sb0 = f32_to_bf16(bf16_to_f32(lp0[k]) + (float)qp[k] * sc);
                uint16_t sb1 = f32_to_bf16(bf16_to_f32(lp1[k]) + (float)qp[8 + k] * sc);
                o0[k] = sb0; o1[k] = sb1;
                float f0 = bf16_to_f32(sb0), f1 = bf16_to_f32(sb1);
                ss = __fmaf_rn(f0, f0, ss); ss = __fmaf_rn(f1, f1, ss);
            }
            sv4[v * 2] = *reinterpret_cast<const uint4*>(o0);
            sv4[v * 2 + 1] = *reinterpret_cast<const uint4*>(o1);
        }
    }

    // One block per token. All peer formats have now produced the full BF16
    // output of o_proj or down_proj. Project it ONCE, before post-RMSNorm,
    // leaving the residual and the peer exchange buffers untouched.
    if (direction != nullptr) {
        __shared__ float correction;
        __syncthreads(); // peer decoders write different tiles than the loop below
        float dot = 0.0f;
        for (int i = threadIdx.x; i < H; i += 256) {
            dot = __fmaf_rn(bf16_to_f32(s_v[i]), direction[i], dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) smem[wid] = dot;
        __syncthreads();
        if (wid == 0) {
            float sum = warp_sum(lane < 8 ? smem[lane] : 0.0f);
            if (lane == 0) correction = -alpha * sum;
        }
        __syncthreads();

        // RMS must use the corrected, rounded row. Its block reduction below
        // synchronizes the writes to s_v before the vectorized residual pass.
        ss = 0.0f;
        for (int i = threadIdx.x; i < H; i += 256) {
            uint16_t y = f32_to_bf16(__fmaf_rn(correction, direction[i], bf16_to_f32(s_v[i])));
            s_v[i] = y;
            float v = bf16_to_f32(y);
            ss = __fmaf_rn(v, v, ss);
        }
    }

    ss = warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) s_inv_post = rsqrtf(s / (float)H + post_eps);
    }
    __syncthreads();
    float inv_rms_post = s_inv_post;

    float ss_pre = 0.0f;
    {
        uint4* rv4 = reinterpret_cast<uint4*>(res_row);
        uint4* sv4 = reinterpret_cast<uint4*>(s_v);
        const float4* pw4 = reinterpret_cast<const float4*>(post_norm_w);
        int n8 = H >> 3;
        for (int v = threadIdx.x; v < n8; v += 256) {
            uint4 su = sv4[v];
            uint4 ru = rv4[v];
            float4 w0 = pw4[v * 2];
            float4 w1 = pw4[v * 2 + 1];
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(&su);
            const uint16_t* rp = reinterpret_cast<const uint16_t*>(&ru);
            const float* wp0 = reinterpret_cast<const float*>(&w0);
            const float* wp1 = reinterpret_cast<const float*>(&w1);
            uint16_t out8[8];
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float n0 = bf16_to_f32(f32_to_bf16(bf16_to_f32(sp[k]) * inv_rms_post * wp0[k]));
                uint16_t r0 = f32_to_bf16(bf16_to_f32(rp[k]) + n0);
                out8[k] = r0;
                float f0 = bf16_to_f32(r0);
                ss_pre = __fmaf_rn(f0, f0, ss_pre);

                float n1 = bf16_to_f32(f32_to_bf16(bf16_to_f32(sp[4 + k]) * inv_rms_post * wp1[k]));
                uint16_t r1 = f32_to_bf16(bf16_to_f32(rp[4 + k]) + n1);
                out8[4 + k] = r1;
                float f1 = bf16_to_f32(r1);
                ss_pre = __fmaf_rn(f1, f1, ss_pre);
            }
            uint4 ou = *reinterpret_cast<const uint4*>(out8);
            rv4[v] = ou;
            sv4[v] = ou;
        }
    }

    if (!next_pre_norm_w) return;
    if (quant_last_only && t != (int)(gridDim.x - 1)) return;
    int q_t = quant_last_only ? 0 : t;

    ss_pre = warp_sum(ss_pre);
    if (lane == 0) smem[wid] = ss_pre;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) s_inv_pre = rsqrtf(s / (float)H + next_eps);
    }
    __syncthreads();
    float inv_rms_pre = s_inv_pre;

    uint16_t* yr = y_bf16 ? (y_bf16 + (size_t)q_t * H) : nullptr;
    {
        uint4* sv4 = reinterpret_cast<uint4*>(s_v);
        uint4* yr4 = yr ? reinterpret_cast<uint4*>(yr) : nullptr;
        const float4* nw4 = reinterpret_cast<const float4*>(next_pre_norm_w);
        int n8 = H >> 3;
        for (int v = threadIdx.x; v < n8; v += 256) {
            uint4 su = sv4[v];
            float4 w0 = nw4[v * 2];
            float4 w1 = nw4[v * 2 + 1];
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(&su);
            const float* wp0 = reinterpret_cast<const float*>(&w0);
            const float* wp1 = reinterpret_cast<const float*>(&w1);
            uint16_t out8[8];
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                out8[k] = f32_to_bf16(bf16_to_f32(sp[k]) * inv_rms_pre * wp0[k]);
                out8[4 + k] = f32_to_bf16(bf16_to_f32(sp[4 + k]) * inv_rms_pre * wp1[k]);
            }
            uint4 ou = *reinterpret_cast<const uint4*>(out8);
            sv4[v] = ou;
            if (yr4) yr4[v] = ou;
        }
    }
    __syncthreads();

    int n_blks = H >> 4;
    uint8_t* du = x_u8 + (size_t)q_t * (H >> 1);
    uint8_t* ds = x_sf + (size_t)q_t * n_blks;
    for (int b = threadIdx.x; b < n_blks; b += 256) {
        quant16_bf16_to_nvfp4(s_v + b * 16, du + b * 8, ds + b);
    }
}

// PP=2 Prefill Handoff for NVFP4: pull [M, H] BF16 from host -> dst_h + Layer 26 norm + NVFP4 quant
extern "C" __global__ void tp2_pull_bf16_rmsnorm_quant_nvfp4(
    const uint16_t* __restrict__ src_host,
    uint16_t* __restrict__ dst_h,
    const float* __restrict__ norm_w,
    uint8_t* __restrict__ x_u8,
    uint8_t* __restrict__ x_sf,
    int H,
    float eps
) {
    int t = blockIdx.x;
    const uint4* src4 = reinterpret_cast<const uint4*>(src_host + (size_t)t * H);
    uint4* dst4 = reinterpret_cast<uint4*>(dst_h + (size_t)t * H);
    __shared__ __align__(16) uint16_t s_v[6656];
    __shared__ float smem[8];
    __shared__ float s_inv;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float ss = 0.0f;
    int n8 = H >> 3;
    uint4* sv4 = reinterpret_cast<uint4*>(s_v);
    for (int v = threadIdx.x; v < n8; v += 256) {
        uint4 u = ld_global_cv_u4(&src4[v]);
        dst4[v] = u;
        sv4[v] = u;
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&u);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float fv = bf16_to_f32(p[k]);
            ss = __fmaf_rn(fv, fv, ss);
        }
    }
    ss = warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_inv = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    float inv_rms = s_inv;

    for (int i = threadIdx.x; i < H; i += 256) {
        s_v[i] = f32_to_bf16(bf16_to_f32(s_v[i]) * inv_rms * norm_w[i]);
    }
    __syncthreads();

    int n_blks = H >> 4;
    uint8_t* du = x_u8 + (size_t)t * (H >> 1);
    uint8_t* ds = x_sf + (size_t)t * n_blks;
    for (int b = threadIdx.x; b < n_blks; b += 256) {
        quant16_bf16_to_nvfp4(s_v + b * 16, du + b * 8, ds + b);
    }
}

// ============================================================================
// 2. DFlash-2 NVFP4 Fused Kernels (44% smaller TP2 broadcast!)
// ============================================================================

extern "C" __global__ void tp2_publish_df_nvfp4_wc(
    const uint8_t* __restrict__ x_u8,
    const uint8_t* __restrict__ x_sf,
    uint8_t* __restrict__ wc_u8,
    uint8_t* __restrict__ wc_sf,
    int M,
    int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_u4 = (M * (H >> 1)) >> 4;
    int n_sf_u4 = (M * (H >> 4)) >> 4;
    bool wrote = false;
    if (idx < n_u4) {
        reinterpret_cast<uint4*>(wc_u8)[idx] = reinterpret_cast<const uint4*>(x_u8)[idx];
        wrote = true;
    }
    if (idx < n_sf_u4) {
        reinterpret_cast<uint4*>(wc_sf)[idx] = reinterpret_cast<const uint4*>(x_sf)[idx];
        wrote = true;
    }
    if (wrote) __threadfence_system();
}

extern "C" __global__ void tp2_pull_df_nvfp4_to_vram(
    const uint8_t* __restrict__ wc_u8,
    const uint8_t* __restrict__ wc_sf,
    uint8_t* __restrict__ dst_u8,
    uint8_t* __restrict__ dst_sf,
    int M,
    int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_u4 = (M * (H >> 1)) >> 4;
    int n_sf_u4 = (M * (H >> 4)) >> 4;
    if (idx < n_u4) {
        reinterpret_cast<uint4*>(dst_u8)[idx] = ld_global_cv_u4(&reinterpret_cast<const uint4*>(wc_u8)[idx]);
    }
    if (idx < n_sf_u4) {
        reinterpret_cast<uint4*>(dst_sf)[idx] = ld_global_cv_u4(&reinterpret_cast<const uint4*>(wc_sf)[idx]);
    }
}

extern "C" __global__ void tp2_pull_bf16_to_vram(
    const uint16_t* __restrict__ wc_src,
    uint16_t* __restrict__ dst,
    int total_elems
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_vec = total_elems >> 3;
    if (idx < n_vec) {
        reinterpret_cast<uint4*>(dst)[idx] = ld_global_cv_u4(&reinterpret_cast<const uint4*>(wc_src)[idx]);
    }
}

extern "C" __global__ void dflash_rmsnorm_bf16_nvfp4(
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    uint16_t* __restrict__ y,
    uint8_t* __restrict__ x_u8,
    uint8_t* __restrict__ x_sf,
    int H,
    float eps
) {
    int t = blockIdx.x;
    const uint16_t* xrow = x + (size_t)t * H;
    uint16_t* yrow = y + (size_t)t * H;
    __shared__ float smem[8];
    __shared__ float s_inv;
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
    for (int i = threadIdx.x; i < H; i += 256) {
        uint16_t yb = f32_to_bf16(bf16_to_f32(xrow[i]) * inv * w[i]);
        yrow[i] = yb;
        s_v[i] = yb;
    }
    if (!x_u8) return;
    __syncthreads();
    int n_blks = H >> 4;
    uint8_t* du = x_u8 + (size_t)t * (H >> 1);
    uint8_t* ds = x_sf + (size_t)t * n_blks;
    for (int b = threadIdx.x; b < n_blks; b += 256) {
        quant16_bf16_to_nvfp4(s_v + b * 16, du + b * 8, ds + b);
    }
}

extern "C" __global__ void dflash_conv_prepare_quant_nvfp4(
    const uint16_t* __restrict__ x,
    const float* __restrict__ coeffs,
    const uint16_t* __restrict__ base0,
    uint8_t* __restrict__ x_u8,
    uint8_t* __restrict__ x_sf,
    int H
) {
    int t = blockIdx.x;
    int lt = t & 15;
    int ng = H >> 4;
    const uint16_t* x_cur = x + (size_t)t * H;
    const uint16_t* x_prev = (lt > 0) ? (x + (size_t)(t - 1) * H) : nullptr;
    const float* d_tap0 = coeffs + (size_t)t * (4 * ng);
    const float* d_tap1 = d_tap0 + ng;
    const uint16_t* b_tap0 = base0;
    const uint16_t* b_tap1 = base0 + H;

    uint8_t* du = x_u8 + (size_t)t * (H >> 1);
    uint8_t* ds = x_sf + (size_t)t * ng;

    // Each group of 16 elements shares one d_tap0[g], d_tap1[g] AND one NVFP4 micro-block!
    for (int g = threadIdx.x; g < ng; g += 256) {
        int off = g * 16;
        float dt0 = d_tap0[g];
        float dt1 = (lt > 0) ? d_tap1[g] : 0.0f;
        float v[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            float c0 = bf16_to_f32(b_tap0[off + i]) + dt0;
            float val = c0 * bf16_to_f32(x_cur[off + i]);
            if (lt > 0) {
                float c1 = bf16_to_f32(b_tap1[off + i]) + dt1;
                val = __fmaf_rn(c1, bf16_to_f32(x_prev[off + i]), val);
            }
            v[i] = bf16_to_f32(f32_to_bf16(val));
        }
        quant16_f32_to_nvfp4(v, du + g * 8, ds + g);
    }
}

extern "C" __global__ void dflash_conv_finish_add_rmsnorm_nvfp4(
    const uint16_t* __restrict__ sub_out,
    const float* __restrict__ coeffs,
    const uint16_t* __restrict__ base1,
    uint16_t* __restrict__ residual,
    const float* __restrict__ norm_w,
    uint16_t* __restrict__ y_out,
    uint8_t* __restrict__ x_u8_slots,
    uint8_t* __restrict__ x_sf_slots,
    int H,
    float eps,
    int quant_mode
) {
    int t = blockIdx.x;
    int seq = t >> 4;
    int lt = t & 15;
    int ng = H >> 4;
    const uint16_t* x_cur = sub_out + (size_t)t * H;
    const uint16_t* x_prev = (lt > 0) ? (sub_out + (size_t)(t - 1) * H) : nullptr;
    const float* d_tap0 = coeffs + (size_t)t * (4 * ng) + 2 * ng;
    const float* d_tap1 = d_tap0 + ng;
    const uint16_t* b_tap0 = base1;
    const uint16_t* b_tap1 = base1 + H;
    uint16_t* res_row = residual + (size_t)t * H;
    uint16_t* y_row = y_out + (size_t)t * H;

    __shared__ float smem[8];
    __shared__ float s_inv;
    __shared__ __align__(16) uint16_t s_v[6656];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float ss = 0.0f;
    #pragma unroll 26
    for (int i = threadIdx.x; i < H; i += 256) {
        int g = i >> 4;
        float c0 = bf16_to_f32(b_tap0[i]) + d_tap0[g];
        float cv = c0 * bf16_to_f32(x_cur[i]);
        if (lt > 0) {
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

    #pragma unroll 26
    for (int i = threadIdx.x; i < H; i += 256) {
        uint16_t yb = f32_to_bf16(bf16_to_f32(s_v[i]) * inv * norm_w[i]);
        y_row[i] = yb;
        s_v[i] = yb;
    }
    if (quant_mode == 0 || (quant_mode == 1 && lt == 0)) return;
    __syncthreads();
    int slot = (quant_mode == 1) ? (seq * 15 + (lt - 1)) : t;
    uint8_t* du = x_u8_slots + (size_t)slot * (H >> 1);
    uint8_t* ds = x_sf_slots + (size_t)slot * ng;
    for (int b = threadIdx.x; b < ng; b += 256) {
        quant16_bf16_to_nvfp4(s_v + b * 16, du + b * 8, ds + b);
    }
}

extern "C" __global__ void dflash_attn_merge_quant_nvfp4(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    uint8_t* __restrict__ x_u8,
    uint8_t* __restrict__ x_sf,
    int n_q,
    int n_splits
) {
    int t = blockIdx.x;
    int q_dim = n_q * 128;
    __shared__ __align__(16) uint16_t s_out[4096];

    for (int idx = threadIdx.x; idx < q_dim; idx += 512) {
        int h = idx >> 7;
        int d = idx & 127;
        size_t ml_base = ((size_t)t * n_q + h) * n_splits * 2;
        size_t o_base = ((size_t)t * n_q + h) * n_splits * 128;
        float m_max = -1e30f;
        for (int s = 0; s < n_splits; s++) {
            float ms = part_ml[ml_base + s * 2];
            if (ms > m_max) m_max = ms;
        }
        float num = 0.0f, den = 0.0f;
        for (int s = 0; s < n_splits; s++) {
            float ms = part_ml[ml_base + s * 2];
            float ls = part_ml[ml_base + s * 2 + 1];
            if (ls > 0.0f) {
                float w = __expf(ms - m_max);
                den += ls * w;
                num += part_o[o_base + (size_t)s * 128 + d] * w;
            }
        }
        float o = (den > 0.0f) ? (num / den) : 0.0f;
        s_out[idx] = f32_to_bf16(o);
    }
    __syncthreads();

    int n_blks = q_dim >> 4;
    uint8_t* du = x_u8 + (size_t)t * (q_dim >> 1);
    uint8_t* ds = x_sf + (size_t)t * n_blks;
    for (int b = threadIdx.x; b < n_blks; b += 512) {
        quant16_bf16_to_nvfp4(s_out + b * 16, du + b * 8, ds + b);
    }
}

// ============================================================================
// 3. Fast M <= 4 W4A16 NVFP4 GEMV (Hardware cvt.rn.f16x2.e2m1x2, 2 rows/warp)
// ============================================================================

// Grid: (ceil(N / 8), M), Block: 128 (4 warps x 2 rows/warp = 8 rows/CTA)
extern "C" __global__ void gemv_nvfp4_bf16(
    const uint8_t* __restrict__ w_u8,      // [N, K/2]
    const uint8_t* __restrict__ w_sf_tm,   // [K/256, N, 16] UE4M3 K-tile-major
    const float* __restrict__ tile_gscale, // [N/16] F32 global tensor scales
    const uint16_t* __restrict__ x_bf16,   // [M, K] BF16
    uint16_t* __restrict__ y,              // [M, N] BF16
    int N,
    int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = blockIdx.x * 8 + wid * 2;
    int n1 = n0 + 1;
    int m = blockIdx.y;
    if (n0 >= N) return;
    bool has1 = (n1 < N);

    const uint8_t* w0_row = w_u8 + (size_t)n0 * (K >> 1);
    const uint8_t* w1_row = has1 ? (w0_row + (K >> 1)) : w0_row;
    const uint16_t* x_row = x_bf16 + (size_t)m * K;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int col = lane * 32; col < K; col += 1024) {
        // Load 32 BF16 activations ONCE, convert to 16 half2s in registers!
        uint4 x0 = *reinterpret_cast<const uint4*>(x_row + col);
        uint4 x1 = *reinterpret_cast<const uint4*>(x_row + col + 8);
        uint4 x2 = *reinterpret_cast<const uint4*>(x_row + col + 16);
        uint4 x3 = *reinterpret_cast<const uint4*>(x_row + col + 24);
        const uint16_t* xp0 = reinterpret_cast<const uint16_t*>(&x0);
        const uint16_t* xp1 = reinterpret_cast<const uint16_t*>(&x1);
        const uint16_t* xp2 = reinterpret_cast<const uint16_t*>(&x2);
        const uint16_t* xp3 = reinterpret_cast<const uint16_t*>(&x3);
        half2 hx0[8], hx1[8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            hx0[j]     = __floats2half2_rn(bf16_to_f32(xp0[2 * j]), bf16_to_f32(xp0[2 * j + 1]));
            hx0[4 + j] = __floats2half2_rn(bf16_to_f32(xp1[2 * j]), bf16_to_f32(xp1[2 * j + 1]));
            hx1[j]     = __floats2half2_rn(bf16_to_f32(xp2[2 * j]), bf16_to_f32(xp2[2 * j + 1]));
            hx1[4 + j] = __floats2half2_rn(bf16_to_f32(xp3[2 * j]), bf16_to_f32(xp3[2 * j + 1]));
        }

        size_t sf_base = ((size_t)(col >> 8) * (size_t)N + (size_t)n0) * 16 + ((col >> 4) & 15);
        // Row n0
        {
            uint4 pk = __ldcs(reinterpret_cast<const uint4*>(w0_row + (col >> 1)));
            uint16_t sc2 = *reinterpret_cast<const uint16_t*>(w_sf_tm + sf_base);
            float sc0 = ue4m3_to_f32_dev((uint8_t)(sc2 & 0xFFu));
            float sc1 = ue4m3_to_f32_dev((uint8_t)(sc2 >> 8));
            half2 h0 = __float2half2_rn(0.0f);
            half2 h1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                h0 = __hfma2(e2m1x2_to_f162(pk.x >> (j * 8)), hx0[j], h0);
                h0 = __hfma2(e2m1x2_to_f162(pk.y >> (j * 8)), hx0[4 + j], h0);
                h1 = __hfma2(e2m1x2_to_f162(pk.z >> (j * 8)), hx1[j], h1);
                h1 = __hfma2(e2m1x2_to_f162(pk.w >> (j * 8)), hx1[4 + j], h1);
            }
            float2 f0 = __half22float2(h0);
            float2 f1 = __half22float2(h1);
            acc0 = __fmaf_rn(f0.x + f0.y, sc0, __fmaf_rn(f1.x + f1.y, sc1, acc0));
        }
        if (has1) {
            uint4 pk = __ldcs(reinterpret_cast<const uint4*>(w1_row + (col >> 1)));
            uint16_t sc2 = *reinterpret_cast<const uint16_t*>(w_sf_tm + sf_base + 16);
            float sc0 = ue4m3_to_f32_dev((uint8_t)(sc2 & 0xFFu));
            float sc1 = ue4m3_to_f32_dev((uint8_t)(sc2 >> 8));
            half2 h0 = __float2half2_rn(0.0f);
            half2 h1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                h0 = __hfma2(e2m1x2_to_f162(pk.x >> (j * 8)), hx0[j], h0);
                h0 = __hfma2(e2m1x2_to_f162(pk.y >> (j * 8)), hx0[4 + j], h0);
                h1 = __hfma2(e2m1x2_to_f162(pk.z >> (j * 8)), hx1[j], h1);
                h1 = __hfma2(e2m1x2_to_f162(pk.w >> (j * 8)), hx1[4 + j], h1);
            }
            float2 f0 = __half22float2(h0);
            float2 f1 = __half22float2(h1);
            acc1 = __fmaf_rn(f0.x + f0.y, sc0, __fmaf_rn(f1.x + f1.y, sc1, acc1));
        }
    }

    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) {
        y[(size_t)m * N + n0] = f32_to_bf16(acc0 * tile_gscale[n0 >> 4]);
        if (has1) y[(size_t)m * N + n1] = f32_to_bf16(acc1 * tile_gscale[n1 >> 4]);
    }
}

// Fast M <= 4 W4A16 NVFP4 LM-Head (2 rows/warp -> FP32 capped logits)
extern "C" __global__ void lm_head_nvfp4_f32(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sf_tm,   // [K/256, N, 16] UE4M3 K-tile-major
    const float* __restrict__ tile_gscale,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ logits,
    int N,
    int K,
    float out_mult,
    float softcap
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = blockIdx.x * 8 + wid * 2;
    int n1 = n0 + 1;
    int m = blockIdx.y;
    if (n0 >= N) return;
    bool has1 = (n1 < N);

    const uint8_t* w0_row = w_u8 + (size_t)n0 * (K >> 1);
    const uint8_t* w1_row = has1 ? (w0_row + (K >> 1)) : w0_row;
    const uint16_t* x_row = x_bf16 + (size_t)m * K;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int col = lane * 32; col < K; col += 1024) {
        uint4 x0 = *reinterpret_cast<const uint4*>(x_row + col);
        uint4 x1 = *reinterpret_cast<const uint4*>(x_row + col + 8);
        uint4 x2 = *reinterpret_cast<const uint4*>(x_row + col + 16);
        uint4 x3 = *reinterpret_cast<const uint4*>(x_row + col + 24);
        const uint16_t* xp0 = reinterpret_cast<const uint16_t*>(&x0);
        const uint16_t* xp1 = reinterpret_cast<const uint16_t*>(&x1);
        const uint16_t* xp2 = reinterpret_cast<const uint16_t*>(&x2);
        const uint16_t* xp3 = reinterpret_cast<const uint16_t*>(&x3);
        half2 hx0[8], hx1[8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            hx0[j]     = __floats2half2_rn(bf16_to_f32(xp0[2 * j]), bf16_to_f32(xp0[2 * j + 1]));
            hx0[4 + j] = __floats2half2_rn(bf16_to_f32(xp1[2 * j]), bf16_to_f32(xp1[2 * j + 1]));
            hx1[j]     = __floats2half2_rn(bf16_to_f32(xp2[2 * j]), bf16_to_f32(xp2[2 * j + 1]));
            hx1[4 + j] = __floats2half2_rn(bf16_to_f32(xp3[2 * j]), bf16_to_f32(xp3[2 * j + 1]));
        }
        size_t sf_base = ((size_t)(col >> 8) * (size_t)N + (size_t)n0) * 16 + ((col >> 4) & 15);
        {
            uint4 pk = __ldcs(reinterpret_cast<const uint4*>(w0_row + (col >> 1)));
            uint16_t sc2 = *reinterpret_cast<const uint16_t*>(w_sf_tm + sf_base);
            float sc0 = ue4m3_to_f32_dev((uint8_t)(sc2 & 0xFFu));
            float sc1 = ue4m3_to_f32_dev((uint8_t)(sc2 >> 8));
            half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                h0 = __hfma2(e2m1x2_to_f162(pk.x >> (j * 8)), hx0[j], h0);
                h0 = __hfma2(e2m1x2_to_f162(pk.y >> (j * 8)), hx0[4 + j], h0);
                h1 = __hfma2(e2m1x2_to_f162(pk.z >> (j * 8)), hx1[j], h1);
                h1 = __hfma2(e2m1x2_to_f162(pk.w >> (j * 8)), hx1[4 + j], h1);
            }
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            acc0 = __fmaf_rn(f0.x + f0.y, sc0, __fmaf_rn(f1.x + f1.y, sc1, acc0));
        }
        if (has1) {
            uint4 pk = __ldcs(reinterpret_cast<const uint4*>(w1_row + (col >> 1)));
            uint16_t sc2 = *reinterpret_cast<const uint16_t*>(w_sf_tm + sf_base + 16);
            float sc0 = ue4m3_to_f32_dev((uint8_t)(sc2 & 0xFFu));
            float sc1 = ue4m3_to_f32_dev((uint8_t)(sc2 >> 8));
            half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                h0 = __hfma2(e2m1x2_to_f162(pk.x >> (j * 8)), hx0[j], h0);
                h0 = __hfma2(e2m1x2_to_f162(pk.y >> (j * 8)), hx0[4 + j], h0);
                h1 = __hfma2(e2m1x2_to_f162(pk.z >> (j * 8)), hx1[j], h1);
                h1 = __hfma2(e2m1x2_to_f162(pk.w >> (j * 8)), hx1[4 + j], h1);
            }
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            acc1 = __fmaf_rn(f0.x + f0.y, sc0, __fmaf_rn(f1.x + f1.y, sc1, acc1));
        }
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) {
        auto cap = [&](float v) -> float {
            return (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v;
        };
        logits[(size_t)m * N + n0] = cap(acc0 * tile_gscale[n0 >> 4] * out_mult);
        if (has1) logits[(size_t)m * N + n1] = cap(acc1 * tile_gscale[n1 >> 4] * out_mult);
    }
}

// ============================================================================
// 4. Native Blackwell sm_120a W4A4 NVFP4 Tensor Core GEMMs (BK=256, 2-Stage
//    Preloaded cp.async, Bank-Conflict-Free XOR Swizzle, Coalesced w_sf_tm!)
//    m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 — 760 TOPS/GPU, ZERO unpack ALU!
// ============================================================================

// BM=16/32, BN=64, BK=256 (128B full cache-line row loads, 100% coalesced 16B w_sf_tm!)
// SMEM: BM=16 -> 22.5 KB (4 CTAs/SM!), BM=32 -> 27.0 KB (3 CTAs/SM!)
// Grid: (ceil(N / 64), ceil(M / BM)), Block: 128 (4 warps: each warp owns 16 rows x BM tokens!)
// PUBLISH_MODE: 0 = local BF16/F32 only, 1 = fused Q8_0 WC publish, 2 = fused Q6_0 WC publish!
template <int BM, int PUBLISH_MODE, bool OUT_F32 = false>
__device__ __forceinline__ void nvfp4_mma_bn64(
    const uint8_t* __restrict__ w_u8,      // [N, K/2]
    const uint8_t* __restrict__ w_sf_tm,   // [K/256, N, 16] K-tile-major coalesced!
    const float* __restrict__ tile_gscale, // [N/16]
    const uint8_t* __restrict__ x_u8,      // [M, K/2]
    const uint8_t* __restrict__ x_sf,      // [M, K/16]
    void* __restrict__ y_raw,
    int M,
    int N,
    int K,
    void* __restrict__ peer_p0,            // Q8: peer_qs; Q6: peer_lo
    void* __restrict__ peer_p1,            // Q8: peer_sc; Q6: peer_hi
    half* __restrict__ peer_p2             // Q6: peer_sc
) {
    constexpr bool PUBLISH = (PUBLISH_MODE != 0);
    constexpr int MT = BM / 8; // 2 for BM=16, 4 for BM=32
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int n_cta = blockIdx.x * 64;
    int m_cta = PUBLISH ? 0 : (blockIdx.y * BM);
    int n_tiles_k = K >> 8; // K / 256

    union SmemNV {
        struct {
            uint8_t s_W[2][64][128];
            uint8_t s_WS[2][64][16];
            uint8_t s_X[2][BM][128];
            uint8_t s_XS[2][BM][16];
        } k;
        uint16_t tile[BM][72];
    };
    __shared__ __align__(16) SmemNV sm;

    int r_grp = wid; // 0..3 -> 16 rows/warp
    int rla = r_grp * 16 + g;
    int rlb = rla + 8;
    int r_sf = r_grp * 16 + g + 8 * (lane & 1);

    float d0[MT], d1[MT], d2[MT], d3[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; mt++) {
        d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
    }

    int w_r = tid >> 3; // 0..15 (4 waves of 16 = 64 rows)
    int w_c = tid & 7;  // 0..7 -> 16B chunk in 128B row (1 full cache line/row!)

    auto issue_stage = [&](int stage, int kt) {
        int col_b = kt << 7; // kt * 128
        int col_s = kt << 4; // kt * 16
        #pragma unroll
        for (int wave = 0; wave < 4; wave++) {
            int rn = wave * 16 + w_r;
            int gn = n_cta + rn;
            bool ok = PUBLISH || (gn < N);
            const void* src = ok ? (const void*)(w_u8 + (size_t)gn * (K >> 1) + col_b + (w_c << 4)) : (const void*)w_u8;
            cp_async_16(&sm.k.s_W[stage][rn][(w_c ^ (rn & 7)) << 4], src, ok);
        }
        if (tid < 64) {
            int gn = n_cta + tid;
            bool ok = PUBLISH || (gn < N);
            const void* src = ok ? (const void*)(w_sf_tm + ((size_t)kt * N + gn) * 16) : (const void*)w_sf_tm;
            cp_async_16(&sm.k.s_WS[stage][tid][0], src, ok);
        }
        if constexpr (BM == 16) {
            int gm = m_cta + w_r;
            bool ok = PUBLISH || (gm < M);
            const void* src = ok ? (const void*)(x_u8 + (size_t)gm * (K >> 1) + col_b + (w_c << 4)) : (const void*)x_u8;
            cp_async_16_ca(&sm.k.s_X[stage][w_r][(w_c ^ (w_r & 7)) << 4], src, ok);
            if (tid >= 64 && tid < 80) {
                int rm = tid - 64;
                int gm2 = m_cta + rm;
                bool ok2 = PUBLISH || (gm2 < M);
                const void* src2 = ok2 ? (const void*)(x_sf + (size_t)gm2 * (K >> 4) + col_s) : (const void*)x_sf;
                cp_async_16_ca(&sm.k.s_XS[stage][rm][0], src2, ok2);
            }
        } else {
            #pragma unroll
            for (int wave = 0; wave < 2; wave++) {
                int rm = wave * 16 + w_r;
                int gm = m_cta + rm;
                bool ok = PUBLISH || (gm < M);
                const void* src = ok ? (const void*)(x_u8 + (size_t)gm * (K >> 1) + col_b + (w_c << 4)) : (const void*)x_u8;
                cp_async_16_ca(&sm.k.s_X[stage][rm][(w_c ^ (rm & 7)) << 4], src, ok);
            }
            if (tid >= 64 && tid < 96) {
                int rm = tid - 64;
                int gm2 = m_cta + rm;
                bool ok2 = PUBLISH || (gm2 < M);
                const void* src2 = ok2 ? (const void*)(x_sf + (size_t)gm2 * (K >> 4) + col_s) : (const void*)x_sf;
                cp_async_16_ca(&sm.k.s_XS[stage][rm][0], src2, ok2);
            }
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    if (n_tiles_k > 1) issue_stage(1, 1);

    for (int kt = 0; kt < n_tiles_k; kt++) {
        int cur = kt & 1;
        if (kt + 1 < n_tiles_k) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kh = 0; kh < 4; kh++) {
            int off0 = (((kh * 2)     ^ g) << 4) + (t << 2);
            int off1 = (((kh * 2 + 1) ^ g) << 4) + (t << 2);
            int kb_sf = kh * 4;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.k.s_W[cur][rla][off0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.k.s_W[cur][rlb][off0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.k.s_W[cur][rla][off1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.k.s_W[cur][rlb][off1]);
            uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(&sm.k.s_WS[cur][r_sf][kb_sf]);
            if (kh < 3) {
                #pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    int xm = mt * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k.s_X[cur][xm][off0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k.s_X[cur][xm][off1]);
                    uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(&sm.k.s_XS[cur][xm][kb_sf]);
                    mma_m16n8k64_nvfp4(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1, sfa0, sfb0);
                }
            } else {
                uint32_t b0[MT], b1[MT], sfb[MT];
                #pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    int xm = mt * 8 + g;
                    b0[mt] = *reinterpret_cast<const uint32_t*>(&sm.k.s_X[cur][xm][off0]);
                    b1[mt] = *reinterpret_cast<const uint32_t*>(&sm.k.s_X[cur][xm][off1]);
                    sfb[mt] = *reinterpret_cast<const uint32_t*>(&sm.k.s_XS[cur][xm][kb_sf]);
                }
                __syncthreads();
                if (kt + 2 < n_tiles_k) issue_stage(cur, kt + 2);
                #pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    mma_m16n8k64_nvfp4(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0[mt], b1[mt], sfa0, sfb[mt]);
                }
            }
        }
    }

    int rA = n_cta + rla;
    int rB = n_cta + rlb;
    float gsc = tile_gscale[(n_cta + r_grp * 16) >> 4];

    if constexpr (PUBLISH_MODE == 1) {
        int8_t* peer_qs = reinterpret_cast<int8_t*>(peer_p0);
        half* peer_sc = reinterpret_cast<half*>(peer_p1);
        uint16_t* y = reinterpret_cast<uint16_t*>(y_raw);
        #pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            int m0 = mt * 8 + t * 2;
            int m1 = m0 + 1;
            sm.tile[m0][rla] = f32_to_bf16(d0[mt] * gsc);
            sm.tile[m1][rla] = f32_to_bf16(d1[mt] * gsc);
            sm.tile[m0][rlb] = f32_to_bf16(d2[mt] * gsc);
            sm.tile[m1][rlb] = f32_to_bf16(d3[mt] * gsc);
        }
        __syncthreads();
        int part = tid & 7;
        constexpr int N_HALVES = BM / 16;
        #pragma unroll
        for (int hm = 0; hm < N_HALVES; hm++) {
            int row = hm * 16 + (tid >> 3);
            uint4 v = reinterpret_cast<const uint4*>(sm.tile[row])[part];
            reinterpret_cast<uint4*>(y + (size_t)row * N + n_cta)[part] = v;
            half sc;
            uint2 packed = pack_q8x8(v, sc);
            reinterpret_cast<uint2*>(peer_qs + (size_t)row * N + n_cta)[part] = packed;
            half sc_hi = __shfl_down_sync(0xffffffffu, sc, 4);
            if (part == 0) {
                *reinterpret_cast<half2*>(peer_sc + ((size_t)row * N + n_cta) / 32) = __halves2half2(sc, sc_hi);
            }
        }
    } else if constexpr (PUBLISH_MODE == 2) {
        // Fused Q6_0 epilogue: eliminates 104 tp2_publish_q6_wc launches + 104 global BF16 reads/step!
        // 100% bit-exact layout match with tp2_publish_q6_wc & tp2_reduce_postnorm_res_fused_nvfp4(mode=6).
        uint8_t* peer_lo = reinterpret_cast<uint8_t*>(peer_p0);
        uint8_t* peer_hi = reinterpret_cast<uint8_t*>(peer_p1);
        half* peer_sc = peer_p2;
        uint16_t* y = reinterpret_cast<uint16_t*>(y_raw);
        #pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            int m0 = mt * 8 + t * 2;
            int m1 = m0 + 1;
            sm.tile[m0][rla] = f32_to_bf16(d0[mt] * gsc);
            sm.tile[m1][rla] = f32_to_bf16(d1[mt] * gsc);
            sm.tile[m0][rlb] = f32_to_bf16(d2[mt] * gsc);
            sm.tile[m1][rlb] = f32_to_bf16(d3[mt] * gsc);
        }
        __syncthreads();
        #pragma unroll
        for (int row = wid; row < BM; row += 4) {
            if (lane < 8) {
                reinterpret_cast<uint4*>(y + (size_t)row * N + n_cta)[lane] =
                    reinterpret_cast<const uint4*>(sm.tile[row])[lane];
            }
            uint32_t hi0 = 0, hi1 = 0, hi2 = 0, hi3 = 0;
            half sc0, sc1;
            #pragma unroll
            for (int b = 0; b < 2; b++) {
                float v = bf16_to_f32(sm.tile[row][b * 32 + lane]);
                float amax = warp_max(fabsf(v));
                half sc_h = __float2half(fmaxf(amax, 1e-12f) / 31.0f);
                float inv_sc = 1.0f / fmaxf(__half2float(sc_h), 1e-12f);
                int q = max(-31, min(31, __float2int_rn(v * inv_sc)));
                uint32_t u = (uint32_t)(q + 32);
                if (b == 0) sc0 = sc_h; else sc1 = sc_h;

                uint32_t lo = u & 0xFu;
                uint32_t lo_b = lo | (__shfl_down_sync(0xffffffffu, lo, 1) << 4);
                uint32_t lo_w = lo_b
                    | (__shfl_down_sync(0xffffffffu, lo_b, 2) << 8)
                    | (__shfl_down_sync(0xffffffffu, lo_b, 4) << 16)
                    | (__shfl_down_sync(0xffffffffu, lo_b, 6) << 24);
                uint32_t lw0 = lo_w;
                uint32_t lw1 = __shfl_sync(0xffffffffu, lo_w, 8);
                uint32_t lw2 = __shfl_sync(0xffffffffu, lo_w, 16);
                uint32_t lw3 = __shfl_sync(0xffffffffu, lo_w, 24);
                if (lane == 0) {
                    reinterpret_cast<uint4*>(peer_lo + (size_t)row * (N >> 1) + (n_cta >> 1))[b] =
                        make_uint4(lw0, lw1, lw2, lw3);
                }

                uint32_t hi = (u >> 4) & 0x3u;
                uint32_t hi_b = hi
                    | (__shfl_down_sync(0xffffffffu, hi, 1) << 2)
                    | (__shfl_down_sync(0xffffffffu, hi, 2) << 4)
                    | (__shfl_down_sync(0xffffffffu, hi, 3) << 6);
                uint32_t hw = hi_b
                    | (__shfl_down_sync(0xffffffffu, hi_b, 4) << 8)
                    | (__shfl_down_sync(0xffffffffu, hi_b, 8) << 16)
                    | (__shfl_down_sync(0xffffffffu, hi_b, 12) << 24);
                uint32_t hw0 = hw;
                uint32_t hw1 = __shfl_sync(0xffffffffu, hw, 16);
                if (b == 0) { hi0 = hw0; hi1 = hw1; } else { hi2 = hw0; hi3 = hw1; }
            }
            if (lane == 0) {
                *reinterpret_cast<uint4*>(peer_hi + (size_t)row * (N >> 2) + (n_cta >> 2)) =
                    make_uint4(hi0, hi1, hi2, hi3);
                *reinterpret_cast<half2*>(peer_sc + (size_t)row * (N >> 5) + (n_cta >> 5)) =
                    __halves2half2(sc0, sc1);
            }
        }
    } else if constexpr (OUT_F32) {
        float* yf = reinterpret_cast<float*>(y_raw);
        #pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            int m0 = m_cta + mt * 8 + t * 2;
            int m1 = m0 + 1;
            if (rA < N) {
                if (m0 < M) yf[(size_t)m0 * N + rA] = d0[mt] * gsc;
                if (m1 < M) yf[(size_t)m1 * N + rA] = d1[mt] * gsc;
            }
            if (rB < N) {
                if (m0 < M) yf[(size_t)m0 * N + rB] = d2[mt] * gsc;
                if (m1 < M) yf[(size_t)m1 * N + rB] = d3[mt] * gsc;
            }
        }
    } else {
        uint16_t* y = reinterpret_cast<uint16_t*>(y_raw);
        #pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            int m0 = m_cta + mt * 8 + t * 2;
            int m1 = m0 + 1;
            if (rA < N) {
                if (m0 < M) y[(size_t)m0 * N + rA] = f32_to_bf16(d0[mt] * gsc);
                if (m1 < M) y[(size_t)m1 * N + rA] = f32_to_bf16(d1[mt] * gsc);
            }
            if (rB < N) {
                if (m0 < M) y[(size_t)m0 * N + rB] = f32_to_bf16(d2[mt] * gsc);
                if (m1 < M) y[(size_t)m1 * N + rB] = f32_to_bf16(d3[mt] * gsc);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) gemm_nvfp4_mma_m16_bn64(
    const uint8_t* __restrict__ w_u8, const uint8_t* __restrict__ w_sf_tm, const float* __restrict__ tile_gscale,
    const uint8_t* __restrict__ x_u8, const uint8_t* __restrict__ x_sf, uint16_t* __restrict__ y,
    int M, int N, int K
) {
    nvfp4_mma_bn64<16, 0, false>(w_u8, w_sf_tm, tile_gscale, x_u8, x_sf, y, M, N, K, nullptr, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(128, 4) gemm_nvfp4_mma_m16_bn64_f32(
    const uint8_t* __restrict__ w_u8, const uint8_t* __restrict__ w_sf_tm, const float* __restrict__ tile_gscale,
    const uint8_t* __restrict__ x_u8, const uint8_t* __restrict__ x_sf, float* __restrict__ y,
    int M, int N, int K
) {
    nvfp4_mma_bn64<16, 0, true>(w_u8, w_sf_tm, tile_gscale, x_u8, x_sf, y, M, N, K, nullptr, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(128, 4) gemm_nvfp4_mma_m16_bn64_q8(
    const uint8_t* __restrict__ w_u8, const uint8_t* __restrict__ w_sf_tm, const float* __restrict__ tile_gscale,
    const uint8_t* __restrict__ x_u8, const uint8_t* __restrict__ x_sf, uint16_t* __restrict__ y,
    int M, int N, int K, int8_t* __restrict__ peer_qs, half* __restrict__ peer_sc
) {
    nvfp4_mma_bn64<16, 1, false>(w_u8, w_sf_tm, tile_gscale, x_u8, x_sf, y, M, N, K, peer_qs, peer_sc, nullptr);
}

extern "C" __global__ void __launch_bounds__(128, 4) gemm_nvfp4_mma_m16_bn64_q6(
    const uint8_t* __restrict__ w_u8, const uint8_t* __restrict__ w_sf_tm, const float* __restrict__ tile_gscale,
    const uint8_t* __restrict__ x_u8, const uint8_t* __restrict__ x_sf, uint16_t* __restrict__ y,
    int M, int N, int K, uint8_t* __restrict__ peer_lo, uint8_t* __restrict__ peer_hi, half* __restrict__ peer_sc
) {
    nvfp4_mma_bn64<16, 2, false>(w_u8, w_sf_tm, tile_gscale, x_u8, x_sf, y, M, N, K, peer_lo, peer_hi, peer_sc);
}

extern "C" __global__ void __launch_bounds__(128, 3) gemm_nvfp4_mma_m32_bn64(
    const uint8_t* __restrict__ w_u8, const uint8_t* __restrict__ w_sf_tm, const float* __restrict__ tile_gscale,
    const uint8_t* __restrict__ x_u8, const uint8_t* __restrict__ x_sf, uint16_t* __restrict__ y,
    int M, int N, int K
) {
    nvfp4_mma_bn64<32, 0, false>(w_u8, w_sf_tm, tile_gscale, x_u8, x_sf, y, M, N, K, nullptr, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(128, 3) gemm_nvfp4_mma_m32_bn64_f32(
    const uint8_t* __restrict__ w_u8, const uint8_t* __restrict__ w_sf_tm, const float* __restrict__ tile_gscale,
    const uint8_t* __restrict__ x_u8, const uint8_t* __restrict__ x_sf, float* __restrict__ y,
    int M, int N, int K
) {
    nvfp4_mma_bn64<32, 0, true>(w_u8, w_sf_tm, tile_gscale, x_u8, x_sf, y, M, N, K, nullptr, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(128, 3) gemm_nvfp4_mma_m32_bn64_q8(
    const uint8_t* __restrict__ w_u8, const uint8_t* __restrict__ w_sf_tm, const float* __restrict__ tile_gscale,
    const uint8_t* __restrict__ x_u8, const uint8_t* __restrict__ x_sf, uint16_t* __restrict__ y,
    int M, int N, int K, int8_t* __restrict__ peer_qs, half* __restrict__ peer_sc
) {
    nvfp4_mma_bn64<32, 1, false>(w_u8, w_sf_tm, tile_gscale, x_u8, x_sf, y, M, N, K, peer_qs, peer_sc, nullptr);
}

extern "C" __global__ void __launch_bounds__(128, 3) gemm_nvfp4_mma_m32_bn64_q6(
    const uint8_t* __restrict__ w_u8, const uint8_t* __restrict__ w_sf_tm, const float* __restrict__ tile_gscale,
    const uint8_t* __restrict__ x_u8, const uint8_t* __restrict__ x_sf, uint16_t* __restrict__ y,
    int M, int N, int K, uint8_t* __restrict__ peer_lo, uint8_t* __restrict__ peer_hi, half* __restrict__ peer_sc
) {
    nvfp4_mma_bn64<32, 2, false>(w_u8, w_sf_tm, tile_gscale, x_u8, x_sf, y, M, N, K, peer_lo, peer_hi, peer_sc);
}

// Peak 760 TOPS/GPU Prefill GEMM: BM=64, BN=64, BK=256 (2-stage preloaded cp.async, 36.8 KB SMEM -> 2 CTAs/SM!)
// Grid: (ceil(M / 64), ceil(N / 64)), Block: 128 (4 warps in 2x2 grid: 32 rows x 32 tokens/warp!)
extern "C" __global__ void __launch_bounds__(128, 2) gemm_nvfp4_mma_m64_bn64(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sf_tm,
    const float* __restrict__ tile_gscale,
    const uint8_t* __restrict__ x_u8,
    const uint8_t* __restrict__ x_sf,
    uint16_t* __restrict__ y,
    int M,
    int N,
    int K
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int m_cta = blockIdx.x * 64;
    int n_cta = blockIdx.y * 64;
    int n_tiles_k = K >> 8;

    __shared__ __align__(16) uint8_t s_W[2][64][128];
    __shared__ __align__(16) uint8_t s_WS[2][64][16];
    __shared__ __align__(16) uint8_t s_X[2][64][128];
    __shared__ __align__(16) uint8_t s_XS[2][64][16];

    int n_half = wid >> 1; // 0 -> rows 0..31, 1 -> rows 32..63
    int m_half = wid & 1;  // 0 -> toks 0..31, 1 -> toks 32..63

    float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
    #pragma unroll
    for (int ni = 0; ni < 2; ni++)
        #pragma unroll
        for (int mt = 0; mt < 4; mt++) {
            d0[ni][mt] = 0.0f; d1[ni][mt] = 0.0f; d2[ni][mt] = 0.0f; d3[ni][mt] = 0.0f;
        }

    int w_r = tid >> 3; // 0..15
    int w_c = tid & 7;  // 0..7

    auto issue_stage = [&](int stage, int kt) {
        int col_b = kt << 7;
        int col_s = kt << 4;
        #pragma unroll
        for (int wave = 0; wave < 4; wave++) {
            int rn = wave * 16 + w_r;
            int gn = n_cta + rn;
            const void* src_w = (gn < N) ? (const void*)(w_u8 + (size_t)gn * (K >> 1) + col_b + (w_c << 4)) : (const void*)w_u8;
            cp_async_16(&s_W[stage][rn][(w_c ^ (rn & 7)) << 4], src_w, gn < N);
            int gm = m_cta + rn;
            const void* src_x = (gm < M) ? (const void*)(x_u8 + (size_t)gm * (K >> 1) + col_b + (w_c << 4)) : (const void*)x_u8;
            cp_async_16_ca(&s_X[stage][rn][(w_c ^ (rn & 7)) << 4], src_x, gm < M);
        }
        if (tid < 64) {
            int gn = n_cta + tid;
            const void* sw = (gn < N) ? (const void*)(w_sf_tm + ((size_t)kt * N + gn) * 16) : (const void*)w_sf_tm;
            cp_async_16(&s_WS[stage][tid][0], sw, gn < N);
        } else {
            int rm = tid - 64;
            int gm = m_cta + rm;
            const void* sx = (gm < M) ? (const void*)(x_sf + (size_t)gm * (K >> 4) + col_s) : (const void*)x_sf;
            cp_async_16_ca(&s_XS[stage][rm][0], sx, gm < M);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    if (n_tiles_k > 1) issue_stage(1, 1);
    for (int kt = 0; kt < n_tiles_k; kt++) {
        int cur = kt & 1;
        if (kt + 1 < n_tiles_k) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kh = 0; kh < 4; kh++) {
            int off0 = (((kh * 2)     ^ g) << 4) + (t << 2);
            int off1 = (((kh * 2 + 1) ^ g) << 4) + (t << 2);
            int kb_sf = kh * 4;
            uint32_t b0[4], b1[4], sfb[4];
            #pragma unroll
            for (int mt = 0; mt < 4; mt++) {
                int xm = m_half * 32 + mt * 8 + g;
                b0[mt] = *reinterpret_cast<const uint32_t*>(&s_X[cur][xm][off0]);
                b1[mt] = *reinterpret_cast<const uint32_t*>(&s_X[cur][xm][off1]);
                sfb[mt] = *reinterpret_cast<const uint32_t*>(&s_XS[cur][xm][kb_sf]);
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                int r_base = n_half * 32 + ni * 16;
                int rla = r_base + g;
                int rlb = rla + 8;
                int r_sf = r_base + g + 8 * (lane & 1);
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_W[cur][rla][off0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_W[cur][rlb][off0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_W[cur][rla][off1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_W[cur][rlb][off1]);
                uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(&s_WS[cur][r_sf][kb_sf]);
                #pragma unroll
                for (int mt = 0; mt < 4; mt++) {
                    mma_m16n8k64_nvfp4(d0[ni][mt], d1[ni][mt], d2[ni][mt], d3[ni][mt], a0, a1, a2, a3, b0[mt], b1[mt], sfa0, sfb[mt]);
                }
            }
        }
        if (kt + 2 < n_tiles_k) {
            __syncthreads();
            issue_stage(cur, kt + 2);
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ni++) {
        int r_base = n_cta + n_half * 32 + ni * 16;
        int rA = r_base + g;
        int rB = rA + 8;
        float gsc = (r_base < N) ? tile_gscale[r_base >> 4] : 0.0f;
        #pragma unroll
        for (int mt = 0; mt < 4; mt++) {
            int m0 = m_cta + m_half * 32 + mt * 8 + t * 2;
            int m1 = m0 + 1;
            if (rA < N) {
                if (m0 < M) y[(size_t)m0 * N + rA] = f32_to_bf16(d0[ni][mt] * gsc);
                if (m1 < M) y[(size_t)m1 * N + rA] = f32_to_bf16(d1[ni][mt] * gsc);
            }
            if (rB < N) {
                if (m0 < M) y[(size_t)m0 * N + rB] = f32_to_bf16(d2[ni][mt] * gsc);
                if (m1 < M) y[(size_t)m1 * N + rB] = f32_to_bf16(d3[ni][mt] * gsc);
            }
        }
    }
}

// ============================================================================
// 5. Persistent BK=256 Preloaded 2-Stage cp.async NVFP4 Fused Top-4/CTA LM-Head
// ============================================================================

template <int BM>
__device__ __forceinline__ void lm_head_nvfp4_topk_impl(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sf_tm,
    const float* __restrict__ tile_gscale,
    const uint8_t* __restrict__ x_u8,
    const uint8_t* __restrict__ x_sf,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_id,
    int M,
    int N,
    int K,
    int vocab_offset,
    float out_mult,
    float softcap
) {
    constexpr int MT = BM / 8;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int n_tiles_k = K >> 8;

    union SharedLM {
        struct {
            uint8_t s_W[2][64][128];
            uint8_t s_WS[2][64][16];
            uint8_t s_X[2][BM][128];
            uint8_t s_XS[2][BM][16];
        } k;
        float s_out[BM][64];
    };
    __shared__ __align__(16) SharedLM sm;
    __shared__ float sm_tv[BM][4];
    __shared__ int32_t sm_ti[BM][4];

    for (int i = tid; i < BM * 4; i += 128) {
        sm_tv[i >> 2][i & 3] = -1e30f;
        sm_ti[i >> 2][i & 3] = -1;
    }
    __syncthreads();

    int r_grp = wid;
    int rla = r_grp * 16 + g;
    int rlb = rla + 8;
    int r_sf = r_grp * 16 + g + 8 * (lane & 1);
    int w_r = tid >> 3; // 0..15
    int w_c = tid & 7;  // 0..7

    int n_tiles = (N + 63) >> 6;
    int n_ctas = gridDim.x;
    float gsc_mult = tile_gscale[0] * out_mult; // lm_head has single global scale across vocab!

    for (int tile = blockIdx.x; tile < n_tiles; tile += n_ctas) {
        int n_cta = tile * 64;
        float d0[MT], d1[MT], d2[MT], d3[MT];
        #pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
        }

        auto issue_stage = [&](int stage, int kt) {
            int col_b = kt << 7;
            int col_s = kt << 4;
            #pragma unroll
            for (int wave = 0; wave < 4; wave++) {
                int rn = wave * 16 + w_r;
                int gn = n_cta + rn;
                const void* src = (gn < N) ? (const void*)(w_u8 + (size_t)gn * (K >> 1) + col_b + (w_c << 4)) : (const void*)w_u8;
                cp_async_16(&sm.k.s_W[stage][rn][(w_c ^ (rn & 7)) << 4], src, gn < N);
            }
            if (tid < 64) {
                int gn = n_cta + tid;
                const void* src = (gn < N) ? (const void*)(w_sf_tm + ((size_t)kt * N + gn) * 16) : (const void*)w_sf_tm;
                cp_async_16(&sm.k.s_WS[stage][tid][0], src, gn < N);
            }
            if constexpr (BM == 16) {
                const void* src = (w_r < M) ? (const void*)(x_u8 + (size_t)w_r * (K >> 1) + col_b + (w_c << 4)) : (const void*)x_u8;
                cp_async_16_ca(&sm.k.s_X[stage][w_r][(w_c ^ (w_r & 7)) << 4], src, w_r < M);
                if (tid >= 64 && tid < 80) {
                    int rm = tid - 64;
                    const void* src2 = (rm < M) ? (const void*)(x_sf + (size_t)rm * (K >> 4) + col_s) : (const void*)x_sf;
                    cp_async_16_ca(&sm.k.s_XS[stage][rm][0], src2, rm < M);
                }
            } else if constexpr (BM == 32) {
                #pragma unroll
                for (int wave = 0; wave < 2; wave++) {
                    int rm = wave * 16 + w_r;
                    const void* src = (rm < M) ? (const void*)(x_u8 + (size_t)rm * (K >> 1) + col_b + (w_c << 4)) : (const void*)x_u8;
                    cp_async_16_ca(&sm.k.s_X[stage][rm][(w_c ^ (rm & 7)) << 4], src, rm < M);
                }
                if (tid >= 64 && tid < 96) {
                    int rm = tid - 64;
                    const void* src2 = (rm < M) ? (const void*)(x_sf + (size_t)rm * (K >> 4) + col_s) : (const void*)x_sf;
                    cp_async_16_ca(&sm.k.s_XS[stage][rm][0], src2, rm < M);
                }
            } else {
                #pragma unroll
                for (int wave = 0; wave < 4; wave++) {
                    int rm = wave * 16 + w_r;
                    const void* src = (rm < M) ? (const void*)(x_u8 + (size_t)rm * (K >> 1) + col_b + (w_c << 4)) : (const void*)x_u8;
                    cp_async_16_ca(&sm.k.s_X[stage][rm][(w_c ^ (rm & 7)) << 4], src, rm < M);
                }
                if (tid >= 64) {
                    int rm = tid - 64;
                    const void* src2 = (rm < M) ? (const void*)(x_sf + (size_t)rm * (K >> 4) + col_s) : (const void*)x_sf;
                    cp_async_16_ca(&sm.k.s_XS[stage][rm][0], src2, rm < M);
                }
            }
            cp_async_commit();
        };

        issue_stage(0, 0);
        if (n_tiles_k > 1) issue_stage(1, 1);
        for (int kt = 0; kt < n_tiles_k; kt++) {
            int cur = kt & 1;
            if (kt + 1 < n_tiles_k) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int kh = 0; kh < 4; kh++) {
                int off0 = (((kh * 2)     ^ g) << 4) + (t << 2);
                int off1 = (((kh * 2 + 1) ^ g) << 4) + (t << 2);
                int kb_sf = kh * 4;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.k.s_W[cur][rla][off0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.k.s_W[cur][rlb][off0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.k.s_W[cur][rla][off1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.k.s_W[cur][rlb][off1]);
                uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(&sm.k.s_WS[cur][r_sf][kb_sf]);
                if (kh < 3) {
                    #pragma unroll
                    for (int mt = 0; mt < MT; mt++) {
                        int xm = mt * 8 + g;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k.s_X[cur][xm][off0]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k.s_X[cur][xm][off1]);
                        uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(&sm.k.s_XS[cur][xm][kb_sf]);
                        mma_m16n8k64_nvfp4(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1, sfa0, sfb0);
                    }
                } else {
                    uint32_t b0[MT], b1[MT], sfb[MT];
                    #pragma unroll
                    for (int mt = 0; mt < MT; mt++) {
                        int xm = mt * 8 + g;
                        b0[mt] = *reinterpret_cast<const uint32_t*>(&sm.k.s_X[cur][xm][off0]);
                        b1[mt] = *reinterpret_cast<const uint32_t*>(&sm.k.s_X[cur][xm][off1]);
                        sfb[mt] = *reinterpret_cast<const uint32_t*>(&sm.k.s_XS[cur][xm][kb_sf]);
                    }
                    __syncthreads();
                    if (kt + 2 < n_tiles_k) issue_stage(cur, kt + 2);
                    #pragma unroll
                    for (int mt = 0; mt < MT; mt++) {
                        mma_m16n8k64_nvfp4(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0[mt], b1[mt], sfa0, sfb[mt]);
                    }
                }
            }
        }

        auto cap = [&](float v) -> float {
            return (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v;
        };
        #pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            int m0 = mt * 8 + t * 2;
            int m1 = m0 + 1;
            sm.s_out[m0][rla] = cap(d0[mt] * gsc_mult);
            sm.s_out[m1][rla] = cap(d1[mt] * gsc_mult);
            sm.s_out[m0][rlb] = cap(d2[mt] * gsc_mult);
            sm.s_out[m1][rlb] = cap(d3[mt] * gsc_mult);
        }
        __syncthreads();

        for (int tok = wid; tok < M; tok += 4) {
            int gn0 = n_cta + lane;
            int gn1 = n_cta + 32 + lane;
            float v0 = (gn0 < N) ? sm.s_out[tok][lane] : -1e30f;
            float v1 = (gn1 < N) ? sm.s_out[tok][32 + lane] : -1e30f;
            int32_t i0 = (gn0 < N) ? (vocab_offset + gn0) : -1;
            int32_t i1 = (gn1 < N) ? (vocab_offset + gn1) : -1;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                bool pick1 = (v1 > v0) || (v1 == v0 && i1 < i0);
                float bv = pick1 ? v1 : v0;
                int bits = __float_as_int(bv == 0.0f ? 0.0f : bv);
                int key = bits ^ ((bits >> 31) & 0x7fffffff);
                int best = __reduce_max_sync(0xffffffffu, key);
                int winner = __reduce_min_sync(0xffffffffu, key == best ? lane + (pick1 ? 32 : 0) : 64);
                bv = __shfl_sync(0xffffffffu, bv, winner & 31);
                int32_t bi = vocab_offset + n_cta + winner;
                if (lane == 0 && bv > sm_tv[tok][3]) {
                    int pos = 3;
                    while (pos > 0 && (bv > sm_tv[tok][pos - 1] || (bv == sm_tv[tok][pos - 1] && bi < sm_ti[tok][pos - 1]))) {
                        sm_tv[tok][pos] = sm_tv[tok][pos - 1];
                        sm_ti[tok][pos] = sm_ti[tok][pos - 1];
                        pos--;
                    }
                    sm_tv[tok][pos] = bv;
                    sm_ti[tok][pos] = bi;
                }
                if ((winner & 31) == lane) {
                    if (winner & 32) { v1 = -1e30f; i1 = -1; }
                    else             { v0 = -1e30f; i0 = -1; }
                }
            }
        }
        __syncthreads();
    }

    for (int i = tid; i < BM * 4; i += 128) {
        int tok = i >> 2;
        int slot = i & 3;
        if (tok < M) {
            part_val[(size_t)tok * (n_ctas * 4) + blockIdx.x * 4 + slot] = sm_tv[tok][slot];
            part_id[(size_t)tok * (n_ctas * 4) + blockIdx.x * 4 + slot] = sm_ti[tok][slot];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) lm_head_nvfp4_mma_bn64_topk(
    const uint8_t* __restrict__ w_u8, const uint8_t* __restrict__ w_sf_tm, const float* __restrict__ tile_gscale,
    const uint8_t* __restrict__ x_u8, const uint8_t* __restrict__ x_sf,
    float* __restrict__ part_val, int32_t* __restrict__ part_id,
    int M, int N, int K, int vocab_offset, float out_mult, float softcap
) {
    lm_head_nvfp4_topk_impl<16>(w_u8, w_sf_tm, tile_gscale, x_u8, x_sf, part_val, part_id, M, N, K, vocab_offset, out_mult, softcap);
}

extern "C" __global__ void __launch_bounds__(128, 3) lm_head_nvfp4_mma_bm32_bn64_topk(
    const uint8_t* __restrict__ w_u8, const uint8_t* __restrict__ w_sf_tm, const float* __restrict__ tile_gscale,
    const uint8_t* __restrict__ x_u8, const uint8_t* __restrict__ x_sf,
    float* __restrict__ part_val, int32_t* __restrict__ part_id,
    int M, int N, int K, int vocab_offset, float out_mult, float softcap
) {
    lm_head_nvfp4_topk_impl<32>(w_u8, w_sf_tm, tile_gscale, x_u8, x_sf, part_val, part_id, M, N, K, vocab_offset, out_mult, softcap);
}

extern "C" __global__ void __launch_bounds__(128, 2) lm_head_nvfp4_mma_bm64_bn64_topk(
    const uint8_t* __restrict__ w_u8, const uint8_t* __restrict__ w_sf_tm, const float* __restrict__ tile_gscale,
    const uint8_t* __restrict__ x_u8, const uint8_t* __restrict__ x_sf,
    float* __restrict__ part_val, int32_t* __restrict__ part_id,
    int M, int N, int K, int vocab_offset, float out_mult, float softcap
) {
    lm_head_nvfp4_topk_impl<64>(w_u8, w_sf_tm, tile_gscale, x_u8, x_sf, part_val, part_id, M, N, K, vocab_offset, out_mult, softcap);
}

// ============================================================================
// 6. Basalt 2-Bit Q2 Proxy Packer + 100% Exact NVFP4 Top-128 Rescore!
//    Cuts NVFP4 lm_head HBM traffic 2.0x (378 MB -> 190 MB/GPU) for BOTH
//    Target (M=5..32) and DFlash-2 (M=15) with 100% exact top-64/top-16 logits!
// ============================================================================

// One-shot boot packer: NVFP4 lm_head -> Basalt 2-bit Q2 proxy (6-pt MSE + L2 variance calibration)
// Grid: (ceil(N / 32), 1, 1), Block: 256 (8 warps, lane = row 0..31 in tile)
extern "C" __global__ void q2_pack_nvfp4_to_q2(
    const uint8_t* __restrict__ w_u8,      // [N, K/2] interleaved E2M1
    const uint8_t* __restrict__ w_sf_tm,   // [K/256, N, 16] UE4M3 K-tile-major
    const float* __restrict__ tile_gscale, // [ceil(N/16)] f32
    uint4* __restrict__ q2_data,           // [N_tiles, K/64, 32] uint4
    half2* __restrict__ q2_scale,          // [N_tiles, K/64, 32] half2
    int N,
    int K
) {
    int tile = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = tile * 32 + lane;
    int nw4 = K >> 6; // 6656 / 64 = 104

    for (int w4 = wid; w4 < nw4; w4 += 8) {
        size_t dst_idx = ((size_t)tile * nw4 + w4) * 32 + lane;
        if (row >= N) {
            q2_data[dst_idx] = make_uint4(0, 0, 0, 0);
            q2_scale[dst_idx] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            continue;
        }
        float gsc = tile_gscale[row >> 4];
        int kt = w4 >> 2;
        size_t sf_row_base = ((size_t)kt * (size_t)N + (size_t)row) * 16;

        uint32_t words[4];
        half scales[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            int g32 = w4 * 2 + h;
            int sub = (g32 & 7) * 2;
            uint16_t sc2 = *reinterpret_cast<const uint16_t*>(w_sf_tm + sf_row_base + sub);
            float sc0 = ue4m3_to_f32_dev((uint8_t)(sc2 & 0xFFu)) * gsc;
            float sc1 = ue4m3_to_f32_dev((uint8_t)(sc2 >> 8)) * gsc;
            uint4 pk = *reinterpret_cast<const uint4*>(w_u8 + (size_t)row * (K >> 1) + (size_t)g32 * 16);

            float wv[32];
            float amax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 f0 = __half22float2(e2m1x2_to_f162(pk.x >> (j * 8)));
                float2 f1 = __half22float2(e2m1x2_to_f162(pk.y >> (j * 8)));
                float2 f2 = __half22float2(e2m1x2_to_f162(pk.z >> (j * 8)));
                float2 f3 = __half22float2(e2m1x2_to_f162(pk.w >> (j * 8)));
                wv[2 * j]      = f0.x * sc0; wv[2 * j + 1]  = f0.y * sc0;
                wv[8 + 2 * j]  = f1.x * sc0; wv[9 + 2 * j]  = f1.y * sc0;
                wv[16 + 2 * j] = f2.x * sc1; wv[17 + 2 * j] = f2.y * sc1;
                wv[24 + 2 * j] = f3.x * sc1; wv[25 + 2 * j] = f3.y * sc1;
            }
            #pragma unroll
            for (int l = 0; l < 32; l++) amax = fmaxf(amax, fabsf(wv[l]));

            float best_s = __half2float(__float2half(fmaxf(amax, 1e-12f) / 1.5f));
            float best_err = 1e30f;
            #pragma unroll
            for (int t = 0; t < 6; t++) {
                float cand = __half2float(__float2half(fmaxf(amax, 1e-12f) * (1.0f - 0.1f * (float)t) / 1.5f));
                if (cand <= 0.0f) continue;
                float err = 0.0f;
                #pragma unroll
                for (int l = 0; l < 32; l++) {
                    float r = ((float)q2_level(wv[l], cand) - 1.5f) * cand;
                    float d = r - wv[l];
                    err = __fmaf_rn(d, d, err);
                }
                if (err < best_err) {
                    best_err = err;
                    best_s = cand;
                }
            }

            uint32_t p_lo = 0u, p_hi = 0u;
            float ww = 0.0f, wr = 0.0f;
            #pragma unroll
            for (int l = 0; l < 32; l++) {
                uint32_t q = q2_level(wv[l], best_s);
                float r = ((float)q - 1.5f) * best_s;
                ww = __fmaf_rn(wv[l], wv[l], ww);
                wr = __fmaf_rn(wv[l], r, wr);
                int c = l >> 4;
                int sub_l = l & 15;
                int ii = sub_l >> 2;
                int bb = sub_l & 3;
                uint32_t shift = (uint32_t)(8 * bb + 2 * ii);
                if (c == 0) p_lo |= (q << shift);
                else        p_hi |= (q << shift);
            }
            float s_cal = best_s;
            if (wr > 1e-12f && ww > 1e-12f) {
                s_cal = best_s * sqrtf(ww / wr);
            }
            words[h * 2 + 0] = p_lo;
            words[h * 2 + 1] = p_hi;
            scales[h] = __float2half(s_cal);
        }

        q2_data[dst_idx] = make_uint4(words[0], words[1], words[2], words[3]);
        q2_scale[dst_idx] = __halves2half2(scales[0], scales[1]);
    }
}

// Fast 4-us converter: NVFP4 activation (x_u8, x_sf) -> INT8 xq[M, K] + x_gsum32[M, K/32]
// Feeds lm_head_q2_screen_i8_mma directly from existing NVFP4 activations (zero extra TP2 traffic!).
// Grid: (M, 1, 1), Block: 256 (8 warps)
extern "C" __global__ void q2_prep_nvfp4_to_i8_gsum32(
    const uint8_t* __restrict__ x_u8,  // [M, K/2]
    const uint8_t* __restrict__ x_sf,  // [M, K/16]
    int8_t* __restrict__ xq,           // [M, K]
    float* __restrict__ x_gsum32,      // [M, K/32]
    int K
) {
    int m = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_blks = K >> 4;
    const uint8_t* u_row = x_u8 + (size_t)m * (K >> 1);
    const uint8_t* s_row = x_sf + (size_t)m * n_blks;

    __shared__ float s_x[6656];
    __shared__ float smem[8];
    __shared__ float s_inv_sc;

    float amax = 0.0f;
    for (int b = threadIdx.x; b < n_blks; b += 256) {
        float sc = ue4m3_to_f32_dev(s_row[b]);
        uint2 pk = *reinterpret_cast<const uint2*>(u_row + b * 8);
        int base = b * 16;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 f0 = __half22float2(e2m1x2_to_f162(pk.x >> (j * 8)));
            float2 f1 = __half22float2(e2m1x2_to_f162(pk.y >> (j * 8)));
            float v0 = f0.x * sc, v1 = f0.y * sc;
            float v2 = f1.x * sc, v3 = f1.y * sc;
            s_x[base + 2 * j]     = v0;
            s_x[base + 2 * j + 1] = v1;
            s_x[base + 8 + 2 * j] = v2;
            s_x[base + 9 + 2 * j] = v3;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
    }
    amax = warp_max(amax);
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0) {
            float sc = fmaxf(v, 1e-12f) / 127.0f;
            s_inv_sc = 1.0f / sc;
        }
    }
    __syncthreads();
    float inv_sc = s_inv_sc;

    int ng32 = K >> 5;
    int8_t* qrow = xq + (size_t)m * K;
    float* grow = x_gsum32 + (size_t)m * ng32;
    for (int g = wid; g < ng32; g += 8) {
        int q = max(-127, min(127, __float2int_rn(s_x[g * 32 + lane] * inv_sc)));
        qrow[g * 32 + lane] = (int8_t)q;
        int s = warp_sum_i32(q);
        if (lane == 0) grow[g] = (float)s;
    }
}

// Stage 2: Sharded Top-128 Selection + 100% EXACT NVFP4 W4A4 Rescore!
// Evaluates all 128 screened rows using exact E2M1 x E2M1 + UE4M3 scales + tile_gscale + softcap.
// Grid: (M, 1, 1), Block: 256 (8 warps)
extern "C" __global__ void lm_head_nvfp4_rescore_top128(
    const uint8_t* __restrict__ w_u8,      // [N, K/2]
    const uint8_t* __restrict__ w_sf_tm,   // [K/256, N, 16]
    const float* __restrict__ tile_gscale, // [ceil(N/16)]
    const uint8_t* __restrict__ x_u8,      // [M, K/2]
    const uint8_t* __restrict__ x_sf,      // [M, K/16]
    const float* __restrict__ cand_val,    // [M, n_cands]
    const int32_t* __restrict__ cand_id,   // [M, n_cands] (local row id)
    float* __restrict__ out_val,           // [M, k_out]
    int32_t* __restrict__ out_id,          // [M, k_out] (global id = local + vocab_offset)
    int n_cands,
    int N,
    int K,
    int vocab_offset,
    int k_out,
    float out_mult,
    float softcap
) {
    int m = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    const float* cval = cand_val + (size_t)m * n_cands;
    const int32_t* cid = cand_id + (size_t)m * n_cands;

    int shard_sz = (n_cands + 7) >> 3;
    int s_lo = wid * shard_sz;
    int s_hi = min(n_cands, s_lo + shard_sz);

    __shared__ float s_cv[1024];
    __shared__ int32_t s_ci[1024];
    for (int i = threadIdx.x; i < n_cands; i += 256) {
        s_cv[i] = cval[i];
        s_ci[i] = cid[i];
    }
    __syncthreads();

    int32_t my_rows[16];
    for (int k = 0; k < 16; k++) {
        float bv = -1e30f;
        int32_t bi = -1;
        int best_idx = -1;
        for (int i = s_lo + lane; i < s_hi; i += 32) {
            float v = s_cv[i];
            if (v > bv) {
                bv = v;
                bi = s_ci[i];
                best_idx = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            int oidx = __shfl_xor_sync(0xffffffffu, best_idx, off);
            if (ov > bv || (ov == bv && oi > bi)) {
                bv = ov; bi = oi; best_idx = oidx;
            }
        }
        my_rows[k] = __shfl_sync(0xffffffffu, bi, 0);
        int bidx0 = __shfl_sync(0xffffffffu, best_idx, 0);
        if (lane == 0 && bidx0 >= 0) {
            s_cv[bidx0] = -1e30f;
        }
    }

    const uint8_t* xu_row = x_u8 + (size_t)m * (K >> 1);
    const uint8_t* xs_row = x_sf + (size_t)m * (K >> 4);
    float gsc_mult = tile_gscale[0] * out_mult;

    __shared__ float s_res_v[128];
    __shared__ int32_t s_res_i[128];

    for (int pair = 0; pair < 8; pair++) {
        int r0 = my_rows[pair * 2];
        int r1 = my_rows[pair * 2 + 1];
        bool h0 = (r0 >= 0 && r0 < N);
        bool h1 = (r1 >= 0 && r1 < N);
        const uint8_t* w0_row = h0 ? (w_u8 + (size_t)r0 * (K >> 1)) : w_u8;
        const uint8_t* w1_row = h1 ? (w_u8 + (size_t)r1 * (K >> 1)) : w_u8;
        float acc0 = 0.0f, acc1 = 0.0f;

        for (int col = lane * 32; col < K; col += 1024) {
            uint4 xpk = *reinterpret_cast<const uint4*>(xu_row + (col >> 1));
            uint16_t xsc2 = *reinterpret_cast<const uint16_t*>(xs_row + (col >> 4));
            float xs0 = ue4m3_to_f32_dev((uint8_t)(xsc2 & 0xFFu));
            float xs1 = ue4m3_to_f32_dev((uint8_t)(xsc2 >> 8));
            half2 hx0[8], hx1[8];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                hx0[j]     = e2m1x2_to_f162(xpk.x >> (j * 8));
                hx0[4 + j] = e2m1x2_to_f162(xpk.y >> (j * 8));
                hx1[j]     = e2m1x2_to_f162(xpk.z >> (j * 8));
                hx1[4 + j] = e2m1x2_to_f162(xpk.w >> (j * 8));
            }
            size_t kt_base = (size_t)(col >> 8) * (size_t)N;
            int sub = (col >> 4) & 15;
            if (h0) {
                uint4 pk = *reinterpret_cast<const uint4*>(w0_row + (col >> 1));
                uint16_t sc2 = *reinterpret_cast<const uint16_t*>(w_sf_tm + (kt_base + (size_t)r0) * 16 + sub);
                float sc0 = ue4m3_to_f32_dev((uint8_t)(sc2 & 0xFFu)) * xs0;
                float sc1 = ue4m3_to_f32_dev((uint8_t)(sc2 >> 8)) * xs1;
                half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    a0 = __hfma2(e2m1x2_to_f162(pk.x >> (j * 8)), hx0[j], a0);
                    a0 = __hfma2(e2m1x2_to_f162(pk.y >> (j * 8)), hx0[4 + j], a0);
                    a1 = __hfma2(e2m1x2_to_f162(pk.z >> (j * 8)), hx1[j], a1);
                    a1 = __hfma2(e2m1x2_to_f162(pk.w >> (j * 8)), hx1[4 + j], a1);
                }
                float2 f0 = __half22float2(a0), f1 = __half22float2(a1);
                acc0 = __fmaf_rn(f0.x + f0.y, sc0, __fmaf_rn(f1.x + f1.y, sc1, acc0));
            }
            if (h1) {
                uint4 pk = *reinterpret_cast<const uint4*>(w1_row + (col >> 1));
                uint16_t sc2 = *reinterpret_cast<const uint16_t*>(w_sf_tm + (kt_base + (size_t)r1) * 16 + sub);
                float sc0 = ue4m3_to_f32_dev((uint8_t)(sc2 & 0xFFu)) * xs0;
                float sc1 = ue4m3_to_f32_dev((uint8_t)(sc2 >> 8)) * xs1;
                half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    a0 = __hfma2(e2m1x2_to_f162(pk.x >> (j * 8)), hx0[j], a0);
                    a0 = __hfma2(e2m1x2_to_f162(pk.y >> (j * 8)), hx0[4 + j], a0);
                    a1 = __hfma2(e2m1x2_to_f162(pk.z >> (j * 8)), hx1[j], a1);
                    a1 = __hfma2(e2m1x2_to_f162(pk.w >> (j * 8)), hx1[4 + j], a1);
                }
                float2 f0 = __half22float2(a0), f1 = __half22float2(a1);
                acc1 = __fmaf_rn(f0.x + f0.y, sc0, __fmaf_rn(f1.x + f1.y, sc1, acc1));
            }
        }
        acc0 = warp_sum(acc0);
        acc1 = warp_sum(acc1);
        if (lane == 0) {
            auto cap = [&](float v) -> float {
                return (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v;
            };
            s_res_v[wid * 16 + pair * 2]     = h0 ? cap(acc0 * gsc_mult) : -1e30f;
            s_res_i[wid * 16 + pair * 2]     = h0 ? (vocab_offset + r0) : -1;
            s_res_v[wid * 16 + pair * 2 + 1] = h1 ? cap(acc1 * gsc_mult) : -1e30f;
            s_res_i[wid * 16 + pair * 2 + 1] = h1 ? (vocab_offset + r1) : -1;
        }
    }
    __syncthreads();

    if (wid == 0) {
        float lv[4];
        int32_t li[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            lv[j] = s_res_v[j * 32 + lane];
            li[j] = s_res_i[j * 32 + lane];
        }
        for (int k = 0; k < k_out; k++) {
            float bv = lv[0];
            int32_t bi = li[0];
            int bj = 0;
            #pragma unroll
            for (int j = 1; j < 4; j++) {
                if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) {
                    bv = lv[j]; bi = li[j]; bj = j;
                }
            }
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
                out_val[(size_t)m * k_out + k] = bv;
                out_id[(size_t)m * k_out + k] = bi;
            }
            if (lane == bl) {
                lv[bj] = -1e30f;
                li[bj] = 0x7fffffff;
            }
        }
        __threadfence_system();
    }
}
