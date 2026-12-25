#pragma once
#include "common.cuh"
#include "ggml_tables.cuh"

// ============================================================================
// Native Blackwell sm_120a Mixed-Precision GGML Kernels (ZERO llama.cpp!)
// Supports all 17 GGML formats used by ISTA-DASLab GSQ-RCO, Unsloth Dynamic,
// and standard GGUFs (Q4_0, Q8_0, Q2_K..Q6_K, IQ1_S..IQ4_XS, IQ4_NL, Q2_0).
//
// Design:
// - 1 warp (32 lanes) = 1 super-block of 256 weights (8 contiguous weights/lane)
//   matching one 16-byte uint4 BF16 activation load!
// - Weight bytes read via __ldcs() (L1-streaming) so 25 KB GGML LUT tables &
//   activations stay 100% L1-resident on Blackwell!
// - M <= 4:  zero-SMEM scale-factored direct-dot GEMV (8 rows/CTA)
// - M = 5..16:  BN=32, BM=16, BK=256 BF16 Tensor Core MMA (25.3 KB SMEM -> 4 CTAs/SM)
// - M >= 17:    BN=32, BM=32, BK=256 BF16 Tensor Core MMA (33.8 KB SMEM -> 2-3 CTAs/SM)
// - Supports arbitrary (y_stride, y_col_off) for zero-copy mixed-precision qkvg/mlp_gu!
// - Supports optional fused Q8_0 WC publish for TP=2 AllReduce overlap!
// ============================================================================

enum MgxGgmlType {
    MGX_GGML_Q4_0    = 2,
    MGX_GGML_Q8_0    = 8,
    MGX_GGML_Q2_K    = 10,
    MGX_GGML_Q3_K    = 11,
    MGX_GGML_Q4_K    = 12,
    MGX_GGML_Q5_K    = 13,
    MGX_GGML_Q6_K    = 14,
    MGX_GGML_IQ2_XXS = 16,
    MGX_GGML_IQ2_XS  = 17,
    MGX_GGML_IQ3_XXS = 18,
    MGX_GGML_IQ1_S   = 19,
    MGX_GGML_IQ4_NL  = 20,
    MGX_GGML_IQ3_S   = 21,
    MGX_GGML_IQ2_S   = 22,
    MGX_GGML_IQ4_XS  = 23,
    MGX_GGML_IQ1_M   = 29,
    MGX_GGML_Q2_0    = 42,
};

// Bytes per 256-element super-block (for block-32/64 types: 8x or 4x sub-blocks)
__host__ __device__ __forceinline__ constexpr int ggml_sb256_bytes(int qtype) {
    switch (qtype) {
        case MGX_GGML_Q4_0:    return 144; // 8 * 18
        case MGX_GGML_Q8_0:    return 272; // 8 * 34
        case MGX_GGML_Q2_K:    return 84;
        case MGX_GGML_Q3_K:    return 110;
        case MGX_GGML_Q4_K:    return 144;
        case MGX_GGML_Q5_K:    return 176;
        case MGX_GGML_Q6_K:    return 210;
        case MGX_GGML_IQ2_XXS: return 66;
        case MGX_GGML_IQ2_XS:  return 74;
        case MGX_GGML_IQ3_XXS: return 98;
        case MGX_GGML_IQ1_S:   return 50;
        case MGX_GGML_IQ4_NL:  return 144; // 8 * 18
        case MGX_GGML_IQ3_S:   return 110;
        case MGX_GGML_IQ2_S:   return 82;
        case MGX_GGML_IQ4_XS:  return 136;
        case MGX_GGML_IQ1_M:   return 56;
        case MGX_GGML_Q2_0:    return 72;  // 4 * 18 (QK2_0=64)
        default: return 0;
    }
}

__device__ __forceinline__ uint8_t ggml_ldcs_u8(const uint8_t* p) {
    return __ldcs(p);
}

__device__ __forceinline__ uint16_t ggml_ldcs_u16(const uint8_t* p) {
    return __ldcs(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ float ggml_ld_f16_a2(const uint8_t* p) {
    uint16_t bits = __ldcs(reinterpret_cast<const uint16_t*>(p));
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t ggml_ld_u32_a2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)__ldcs(&p16[0]) | ((uint32_t)__ldcs(&p16[1]) << 16);
}

__device__ __forceinline__ uint8_t ggml_iq_parity_sign(uint32_t s7) {
    return (uint8_t)(s7 | ((__popc(s7) & 1u) << 7));
}

__device__ __forceinline__ float ggml_sgn_f32(float x, uint32_t neg_bit) {
    return __uint_as_float(__float_as_uint(x) ^ (neg_bit ? 0x80000000u : 0u));
}

__device__ __forceinline__ int ggml_iq4nl_lane_val(int lane) {
    // Immediate 16-entry KVALUES_IQ4NL table across lanes 0..15 / 16..31 -> 0 memory loads, 2-cycle __shfl_sync!
    int idx = lane & 15;
    uint32_t word = (idx < 4) ? 0xbfad9881u : ((idx < 8) ? 0xf6eaddcfu : ((idx < 12) ? 0x26190d01u : 0x71594535u));
    return (int)(int8_t)((word >> ((idx & 3) * 8)) & 0xffu);
}

__device__ __forceinline__ void ggml_unpack_bf16x8(const uint4 xv, float fx[8]) {
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(xb[j]);
        fx[2 * j]     = f.x;
        fx[2 * j + 1] = f.y;
    }
}

__device__ __forceinline__ float ggml_dot8_f32(const float w[8], const float fx[8]) {
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf(w[j], fx[j], acc);
    return acc;
}

__device__ __forceinline__ void ggml_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// ============================================================================
// 1. Decode 8 Contiguous Weights for Lane 0..31 Inside a 256-Elem Super-Block
// ============================================================================

template <int QTYPE>
__device__ __forceinline__ void ggml_decode_chunk8_f32(const uint8_t* __restrict__ blk, int lane, float w[8]) {
    int ib32 = lane >> 2; // 0..7
    int l    = lane & 3;  // 0..3

    if constexpr (QTYPE == MGX_GGML_Q8_0) {
        const uint8_t* sb = blk + ib32 * 34;
        float d = ggml_ld_f16_a2(sb);
        const uint8_t* qs = sb + 2 + l * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            w[j] = d * (float)(int8_t)ggml_ldcs_u8(qs + j);
        }
    } else if constexpr (QTYPE == MGX_GGML_Q4_0) {
        const uint8_t* sb = blk + ib32 * 18;
        float d = ggml_ld_f16_a2(sb);
        const uint8_t* qs = sb + 2 + (l & 1) * 8;
        int sh = (l >> 1) * 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = (int)((ggml_ldcs_u8(qs + j) >> sh) & 0xfu) - 8;
            w[j] = d * (float)q;
        }
    } else if constexpr (QTYPE == MGX_GGML_IQ4_NL) {
        const uint8_t* sb = blk + ib32 * 18;
        float d = ggml_ld_f16_a2(sb);
        const uint8_t* qs = sb + 2 + (l & 1) * 8;
        int sh = (l >> 1) * 4;
        int iq4_lut = ggml_iq4nl_lane_val(lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = (ggml_ldcs_u8(qs + j) >> sh) & 0xfu;
            w[j] = d * (float)__shfl_sync(0xffffffffu, iq4_lut, q);
        }
    } else if constexpr (QTYPE == MGX_GGML_Q2_0) {
        // QK2_0 = 64: 4 blocks per 256 elems, 18 B/block = 2B f16 d + 16B qs (4x 2-bit per byte)
        // Exact upstream ggml formula: 00=-1, 01=0, 10=+1, 11=+2 -> ((int)q - 1) * d
        int ib64 = lane >> 3;
        int in64 = lane & 7;
        const uint8_t* sb = blk + ib64 * 18;
        float d = ggml_ld_f16_a2(sb);
        uint8_t b0 = ggml_ldcs_u8(sb + 2 + in64 * 2);
        uint8_t b1 = ggml_ldcs_u8(sb + 2 + in64 * 2 + 1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q0 = (int)((b0 >> (2 * j)) & 3u) - 1;
            int q1 = (int)((b1 >> (2 * j)) & 3u) - 1;
            w[j]     = d * (float)q0;
            w[j + 4] = d * (float)q1;
        }
    } else if constexpr (QTYPE == MGX_GGML_IQ3_S) {
        float d = ggml_ld_f16_a2(blk);
        uint8_t sc_b = ggml_ldcs_u8(blk + 106 + (ib32 >> 1));
        int sc4 = (ib32 & 1) ? (sc_b >> 4) : (sc_b & 0xf);
        float db = d * (float)(1 + 2 * sc4);
        const uint8_t* qs = blk + 2 + ib32 * 8;
        uint8_t qh_b = ggml_ldcs_u8(blk + 66 + ib32);
        uint8_t sgn  = ggml_ldcs_u8(blk + 74 + lane);
        int idx1 = (int)ggml_ldcs_u8(qs + 2 * l + 0) | (((int)qh_b << (8 - 2 * l)) & 256);
        int idx2 = (int)ggml_ldcs_u8(qs + 2 * l + 1) | (((int)qh_b << (7 - 2 * l)) & 256);
        uint32_t g1 = __ldg(&IQ3S_GRID[idx1]);
        uint32_t g2 = __ldg(&IQ3S_GRID[idx2]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float m1 = (float)((g1 >> (8 * j)) & 0xffu);
            float m2 = (float)((g2 >> (8 * j)) & 0xffu);
            w[j]     = db * ggml_sgn_f32(m1, sgn & (1u << j));
            w[j + 4] = db * ggml_sgn_f32(m2, sgn & (1u << (j + 4)));
        }
    } else if constexpr (QTYPE == MGX_GGML_IQ3_XXS) {
        float d = ggml_ld_f16_a2(blk);
        uint32_t aux32 = ggml_ld_u32_a2(blk + 66 + ib32 * 4);
        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        uint8_t sgn = ggml_iq_parity_sign((aux32 >> (7 * l)) & 127u);
        const uint8_t* qs = blk + 2 + ib32 * 8;
        uint32_t g1 = __ldg(&IQ3XXS_GRID[ggml_ldcs_u8(qs + 2 * l + 0)]);
        uint32_t g2 = __ldg(&IQ3XXS_GRID[ggml_ldcs_u8(qs + 2 * l + 1)]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float m1 = (float)((g1 >> (8 * j)) & 0xffu);
            float m2 = (float)((g2 >> (8 * j)) & 0xffu);
            w[j]     = db * ggml_sgn_f32(m1, sgn & (1u << j));
            w[j + 4] = db * ggml_sgn_f32(m2, sgn & (1u << (j + 4)));
        }
    } else if constexpr (QTYPE == MGX_GGML_IQ2_S) {
        float d = ggml_ld_f16_a2(blk);
        uint8_t sc_b = ggml_ldcs_u8(blk + 74 + ib32);
        int sc4 = (l >= 2) ? (sc_b >> 4) : (sc_b & 0xf);
        float dl = d * (0.5f + (float)sc4) * 0.25f;
        uint8_t q_b  = ggml_ldcs_u8(blk + 2 + lane);
        uint8_t qh_b = ggml_ldcs_u8(blk + 66 + ib32);
        uint8_t sgn  = ggml_ldcs_u8(blk + 34 + lane);
        int idx = (int)q_b | (((int)qh_b << (8 - 2 * l)) & 0x300);
        uint64_t g = __ldg(&IQ2S_GRID[idx]);
        uint32_t glo = (uint32_t)g;
        uint32_t ghi = (uint32_t)(g >> 32);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j]     = dl * ggml_sgn_f32((float)((glo >> (8 * j)) & 0xffu), sgn & (1u << j));
            w[j + 4] = dl * ggml_sgn_f32((float)((ghi >> (8 * j)) & 0xffu), sgn & (1u << (j + 4)));
        }
    } else if constexpr (QTYPE == MGX_GGML_IQ2_XS) {
        float d = ggml_ld_f16_a2(blk);
        uint8_t sc_b = ggml_ldcs_u8(blk + 66 + ib32);
        int sc4 = (l >= 2) ? (sc_b >> 4) : (sc_b & 0xf);
        float dl = d * (0.5f + (float)sc4) * 0.25f;
        uint16_t q16 = ggml_ldcs_u16(blk + 2 + lane * 2);
        uint64_t g = __ldg(&IQ2XS_GRID[q16 & 511u]);
        uint8_t sgn = ggml_iq_parity_sign(q16 >> 9);
        uint32_t glo = (uint32_t)g;
        uint32_t ghi = (uint32_t)(g >> 32);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j]     = dl * ggml_sgn_f32((float)((glo >> (8 * j)) & 0xffu), sgn & (1u << j));
            w[j + 4] = dl * ggml_sgn_f32((float)((ghi >> (8 * j)) & 0xffu), sgn & (1u << (j + 4)));
        }
    } else if constexpr (QTYPE == MGX_GGML_IQ2_XXS) {
        float d = ggml_ld_f16_a2(blk);
        const uint8_t* grp = blk + 2 + ib32 * 8;
        uint32_t aux1 = ggml_ld_u32_a2(grp + 4);
        float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        uint64_t g = __ldg(&IQ2XXS_GRID[ggml_ldcs_u8(grp + l)]);
        uint8_t sgn = ggml_iq_parity_sign((aux1 >> (7 * l)) & 127u);
        uint32_t glo = (uint32_t)g;
        uint32_t ghi = (uint32_t)(g >> 32);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j]     = db * ggml_sgn_f32((float)((glo >> (8 * j)) & 0xffu), sgn & (1u << j));
            w[j + 4] = db * ggml_sgn_f32((float)((ghi >> (8 * j)) & 0xffu), sgn & (1u << (j + 4)));
        }
    } else if constexpr (QTYPE == MGX_GGML_IQ1_M) {
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk + 48);
        uint16_t s0 = __ldcs(&sc[0]), s1 = __ldcs(&sc[1]), s2 = __ldcs(&sc[2]), s3 = __ldcs(&sc[3]);
        uint16_t d_u16 = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);
        float d = __half2float(__ushort_as_half(d_u16));
        int shift = 6 * (ib32 & 1) + ((l >= 2) ? 3 : 0);
        uint16_t si = __ldcs(&sc[ib32 >> 1]);
        float dl = d * (float)(2 * ((si >> shift) & 7u) + 1);
        uint8_t q_b = ggml_ldcs_u8(blk + lane);
        uint8_t qh_b = ggml_ldcs_u8(blk + 32 + ib32 * 2 + (l >> 1));
        int idx = (int)q_b | (((l & 1) == 0 ? ((int)qh_b << 8) : ((int)qh_b << 4)) & 0x700);
        float delta = (qh_b & ((l & 1) == 0 ? 0x08u : 0x80u)) ? -0.125f : 0.125f;
        uint32_t gg = __ldg(&IQ1S_GRID_GPU[idx]);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t b = (gg >> (8 * kk)) & 0xffu;
            w[kk]     = dl * ((float)((int)(b & 0xfu) - 1) + delta);
            w[kk + 4] = dl * ((float)((int)(b >> 4)   - 1) + delta);
        }
    } else if constexpr (QTYPE == MGX_GGML_IQ4_XS) {
        float d = ggml_ld_f16_a2(blk);
        uint16_t scales_h = ggml_ldcs_u16(blk + 2);
        uint8_t sc_l = ggml_ldcs_u8(blk + 4 + (ib32 >> 1));
        int ls = (((sc_l >> (4 * (ib32 & 1))) & 0xf) | ((((int)(scales_h >> (2 * ib32)) & 3) << 4)));
        float dl = d * (float)(ls - 32);
        uint2 qv = __ldcs(reinterpret_cast<const uint2*>(blk + 8 + ib32 * 16 + (l & 1) * 8));
        int hi = (l >> 1) * 4;
        int iq4_lut = ggml_iq4nl_lane_val(lane);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j]     = dl * (float)__shfl_sync(0xffffffffu, iq4_lut, (qv.x >> (8 * j + hi)) & 0xf);
            w[j + 4] = dl * (float)__shfl_sync(0xffffffffu, iq4_lut, (qv.y >> (8 * j + hi)) & 0xf);
        }
    } else if constexpr (QTYPE == MGX_GGML_IQ1_S) {
        float d = ggml_ld_f16_a2(blk);
        uint16_t qh = ggml_ldcs_u16(blk + 34 + ib32 * 2);
        float dl = d * (float)(2 * ((qh >> 12) & 7u) + 1);
        float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        uint8_t q_b = ggml_ldcs_u8(blk + 2 + lane);
        int idx = (int)q_b | (((int)(qh >> (3 * l)) & 7) << 8);
        uint32_t gg = __ldg(&IQ1S_GRID_GPU[idx]);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t b = (gg >> (8 * kk)) & 0xffu;
            w[kk]     = dl * ((float)((int)(b & 0xfu) - 1) + delta);
            w[kk + 4] = dl * ((float)((int)(b >> 4)   - 1) + delta);
        }
    } else if constexpr (QTYPE == MGX_GGML_Q2_K) {
        float d = ggml_ld_f16_a2(blk + 80);
        float dmin = ggml_ld_f16_a2(blk + 82);
        int half = lane >> 4;
        int inh  = lane & 15;
        int j    = inh >> 2;
        int sub16 = (inh >> 1) & 1;
        int sub8  = inh & 1;
        int is = half * 8 + 2 * j + sub16;
        uint8_t sc = ggml_ldcs_u8(blk + is);
        float dl = d * (float)(sc & 0xfu);
        float ml = dmin * (float)(sc >> 4);
        int shift = 2 * j;
        const uint8_t* qp = blk + 16 + half * 32 + sub16 * 16 + sub8 * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = fmaf(dl, (float)((ggml_ldcs_u8(qp + k) >> shift) & 3u), -ml);
        }
    } else if constexpr (QTYPE == MGX_GGML_Q3_K) {
        float d_all = ggml_ld_f16_a2(blk + 108);
        uint32_t a0 = ggml_ld_u32_a2(blk + 96);
        uint32_t a1 = ggml_ld_u32_a2(blk + 100);
        uint32_t tmp = ggml_ld_u32_a2(blk + 104);
        uint32_t aux[4];
        aux[0] = (a0 & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
        aux[1] = (a1 & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
        aux[2] = ((a0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
        aux[3] = ((a1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
        int half = lane >> 4;
        int inh  = lane & 15;
        int j    = inh >> 2;
        int sub16 = (inh >> 1) & 1;
        int sub8  = inh & 1;
        int is = half * 8 + 2 * j + sub16;
        int sc = (int)((aux[is >> 2] >> (8 * (is & 3))) & 0xffu) - 32;
        float dl = d_all * (float)sc;
        int shift = 2 * j;
        uint8_t m = (uint8_t)(1u << (half * 4 + j));
        const uint8_t* qp = blk + 32 + half * 32 + sub16 * 16 + sub8 * 8;
        const uint8_t* hm = blk + sub16 * 16 + sub8 * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int qv = (int)((ggml_ldcs_u8(qp + k) >> shift) & 3u) - ((ggml_ldcs_u8(hm + k) & m) ? 0 : 4);
            w[k] = dl * (float)qv;
        }
    } else if constexpr (QTYPE == MGX_GGML_Q4_K || QTYPE == MGX_GGML_Q5_K) {
        float d = ggml_ld_f16_a2(blk);
        float dmin = ggml_ld_f16_a2(blk + 2);
        const uint8_t* scb = blk + 4;
        int blk64 = lane >> 3;
        int in64  = lane & 7;
        int hi    = (in64 >> 2) & 1;
        int is    = blk64 * 2 + hi;
        int sc, mn;
        if (is < 4) {
            sc = ggml_ldcs_u8(scb + is) & 63;
            mn = ggml_ldcs_u8(scb + is + 4) & 63;
        } else {
            uint8_t b_hi = ggml_ldcs_u8(scb + is + 4);
            sc = (b_hi & 0xf) | ((ggml_ldcs_u8(scb + is - 4) >> 6) << 4);
            mn = (b_hi >> 4)  | ((ggml_ldcs_u8(scb + is)     >> 6) << 4);
        }
        float dl = d * (float)sc;
        float ml = dmin * (float)mn;
        int off8 = (in64 & 3) * 8;
        int sh = hi * 4;
        if constexpr (QTYPE == MGX_GGML_Q4_K) {
            uint2 qv = __ldcs(reinterpret_cast<const uint2*>(blk + 16 + blk64 * 32 + off8));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                w[j]     = fmaf(dl, (float)((qv.x >> (8 * j + sh)) & 0xfu), -ml);
                w[j + 4] = fmaf(dl, (float)((qv.y >> (8 * j + sh)) & 0xfu), -ml);
            }
        } else {
            uint2 hv = __ldcs(reinterpret_cast<const uint2*>(blk + 16 + off8));
            uint2 qv = __ldcs(reinterpret_cast<const uint2*>(blk + 48 + blk64 * 32 + off8));
            uint32_t u = 1u << is;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q0 = ((qv.x >> (8 * j + sh)) & 0xfu) + ((((hv.x >> (8 * j)) & u) != 0) ? 16 : 0);
                int q1 = ((qv.y >> (8 * j + sh)) & 0xfu) + ((((hv.y >> (8 * j)) & u) != 0) ? 16 : 0);
                w[j]     = fmaf(dl, (float)q0, -ml);
                w[j + 4] = fmaf(dl, (float)q1, -ml);
            }
        }
    } else if constexpr (QTYPE == MGX_GGML_Q6_K) {
        float d = ggml_ld_f16_a2(blk + 208);
        int half = lane >> 4;
        int inh  = lane & 15;
        int quad = inh >> 2;
        int sub  = inh & 3;
        int l0   = sub * 8;
        int is   = half * 8 + quad * 2 + (sub >> 1);
        float dl = d * (float)((int8_t)ggml_ldcs_u8(blk + 192 + is));
        const uint8_t* ql = blk + half * 64 + (quad & 1) * 32 + l0;
        const uint8_t* qh = blk + 128 + half * 32 + l0;
        uint32_t ql0 = ggml_ld_u32_a2(ql), ql1 = ggml_ld_u32_a2(ql + 4);
        uint32_t qh0 = ggml_ld_u32_a2(qh), qh1 = ggml_ld_u32_a2(qh + 4);
        int qh_sh = 2 * quad;
        int sh = (quad >> 1) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int v0 = (((ql0 >> (8 * j + sh)) & 0xfu) | (((qh0 >> (8 * j + qh_sh)) & 3u) << 4)) - 32;
            int v1 = (((ql1 >> (8 * j + sh)) & 0xfu) | (((qh1 >> (8 * j + qh_sh)) & 3u) << 4)) - 32;
            w[j]     = dl * (float)v0;
            w[j + 4] = dl * (float)v1;
        }
    }
}

// ============================================================================
// 2. Pure-BF16 Activation & Fused TP=2 AllReduce Epilogue Kernels
// ============================================================================

// RMSNorm [M, H] BF16 -> [M, H] BF16 (Grid: (M), Block: 256)
extern "C" __global__ void rmsnorm_bf16(
    const uint16_t* __restrict__ x,
    const float* __restrict__ weight,
    uint16_t* __restrict__ y,
    int H,
    float eps
) {
    int t = blockIdx.x;
    const uint16_t* row = x + (size_t)t * H;
    uint16_t* yrow = y + (size_t)t * H;
    __shared__ float smem[8];
    __shared__ float s_inv;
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
    for (int i = threadIdx.x; i < H; i += 256) {
        yrow[i] = f32_to_bf16(bf16_to_f32(row[i]) * inv * weight[i]);
    }
}

// SwiGLU [M, 2*I_half] BF16 -> [M, I_half] BF16 (Grid: (M), Block: 512)
extern "C" __global__ void swiglu_bf16(
    const uint16_t* __restrict__ gu,
    uint16_t* __restrict__ y,
    int I_half
) {
    int t = blockIdx.x;
    const uint16_t* g_row = gu + (size_t)t * (2 * I_half);
    const uint16_t* u_row = g_row + I_half;
    uint16_t* yr = y + (size_t)t * I_half;
    int n8 = I_half >> 3;
    for (int v = threadIdx.x; v < n8; v += 512) {
        uint4 gv = reinterpret_cast<const uint4*>(g_row)[v];
        uint4 uv = reinterpret_cast<const uint4*>(u_row)[v];
        const uint16_t* gp = reinterpret_cast<const uint16_t*>(&gv);
        const uint16_t* up = reinterpret_cast<const uint16_t*>(&uv);
        uint16_t ob[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float g = bf16_to_f32(gp[i]);
            float u = bf16_to_f32(up[i]);
            ob[i] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
        }
        reinterpret_cast<uint4*>(yr)[v] = *reinterpret_cast<const uint4*>(ob);
    }
}

// Fused Attention Merge + Sigmoid Gate -> [M, n_q*128] BF16 (Grid: (M), Block: 512)
extern "C" __global__ void attn_merge_gate_bf16(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const uint16_t* __restrict__ qkvg,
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
    uint16_t* yr = y_bf16 + (size_t)t * q_dim;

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
        yr[idx] = f32_to_bf16(bf16_to_f32(f32_to_bf16(o)) * sig);
    }
}

// Fused TP=2/TP=1 AllReduce + PostNorm + Residual + Next PreNorm -> BF16 (Grid: (M), Block: 256)
extern "C" __global__ void tp2_reduce_postnorm_res_fused_bf16(
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ local_part,
    const uint16_t* __restrict__ peer_bf16,
    const int8_t* __restrict__ peer_qs,
    const half* __restrict__ peer_sc,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ next_pre_norm_w,
    uint16_t* __restrict__ y_bf16,
    int H,
    float post_eps,
    float next_eps,
    int peer_mode,
    int quant_last_only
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
    } else if (peer_mode == 4) {
        if (threadIdx.x < 26) {
            uint4 sc8 = ld_global_cv_u4(&reinterpret_cast<const uint4*>(ps_row)[threadIdx.x]);
            const half* hp = reinterpret_cast<const half*>(&sc8);
            #pragma unroll
            for (int k = 0; k < 8; k++) s_ps[threadIdx.x * 8 + k] = __half2float(hp[k]);
        }
        __syncthreads();
        const uint4* lv4 = reinterpret_cast<const uint4*>(loc_row);
        const uint4* pq4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(peer_qs) + (size_t)t * (H >> 1));
        uint4* sv4 = reinterpret_cast<uint4*>(s_v);
        int n32 = H >> 5;
        for (int v = threadIdx.x; v < n32; v += 256) {
            uint4 qu = ld_global_cv_u4(&pq4[v]);
            float sc = s_ps[v];
            const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qu);
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                uint4 lu = lv4[v * 4 + c];
                const uint16_t* lp = reinterpret_cast<const uint16_t*>(&lu);
                uint16_t out8[8];
                #pragma unroll
                for (int b = 0; b < 4; b++) {
                    uint8_t packed = qb[c * 4 + b];
                    uint16_t sb0 = f32_to_bf16(bf16_to_f32(lp[b * 2])     + (float)((int)(packed & 0xFu) - 8) * sc);
                    uint16_t sb1 = f32_to_bf16(bf16_to_f32(lp[b * 2 + 1]) + (float)((int)(packed >> 4) - 8) * sc);
                    out8[b * 2] = sb0; out8[b * 2 + 1] = sb1;
                    float f0 = bf16_to_f32(sb0), f1 = bf16_to_f32(sb1);
                    ss = __fmaf_rn(f0, f0, ss); ss = __fmaf_rn(f1, f1, ss);
                }
                sv4[v * 4 + c] = *reinterpret_cast<const uint4*>(out8);
            }
        }
    } else {
        // peer_mode == 2: Q8_0 WC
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
    #pragma unroll 26
    for (int i = threadIdx.x; i < H; i += 256) {
        float normed = bf16_to_f32(f32_to_bf16(bf16_to_f32(s_v[i]) * inv_rms_post * post_norm_w[i]));
        uint16_t r_new = f32_to_bf16(bf16_to_f32(res_row[i]) + normed);
        res_row[i] = r_new;
        s_v[i] = r_new;
        float rf = bf16_to_f32(r_new);
        ss_pre = __fmaf_rn(rf, rf, ss_pre);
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

    uint16_t* yrow = y_bf16 + (size_t)q_t * H;
    #pragma unroll 26
    for (int i = threadIdx.x; i < H; i += 256) {
        yrow[i] = f32_to_bf16(bf16_to_f32(s_v[i]) * inv_rms_pre * next_pre_norm_w[i]);
    }
}

// PP=2 Prefill Handoff for GGML: pull host BF16 -> local VRAM dst_h AND RMSNorm -> y_bf16
extern "C" __global__ void tp2_pull_bf16_rmsnorm_bf16(
    const uint16_t* __restrict__ src_host,
    uint16_t* __restrict__ dst_h,
    const float* __restrict__ norm_w,
    uint16_t* __restrict__ y_bf16,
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
    float inv = s_inv;
    uint16_t* yrow = y_bf16 + (size_t)t * H;
    for (int i = threadIdx.x; i < H; i += 256) {
        yrow[i] = f32_to_bf16(bf16_to_f32(s_v[i]) * inv * norm_w[i]);
    }
}

// Scale-factored direct dot product of 8 GGML weights against FP32 fx[8] (1 scale mul instead of 8!)
template <int QTYPE>
__device__ __forceinline__ float ggml_dot_chunk8_f32(const uint8_t* __restrict__ blk, int lane, const float fx[8]) {
    int ib32 = lane >> 2;
    int l    = lane & 3;
    if constexpr (QTYPE == MGX_GGML_IQ3_S) {
        float d = ggml_ld_f16_a2(blk);
        uint8_t sc_b = ggml_ldcs_u8(blk + 106 + (ib32 >> 1));
        int sc4 = (ib32 & 1) ? (sc_b >> 4) : (sc_b & 0xf);
        float db = d * (float)(1 + 2 * sc4);
        const uint8_t* qs = blk + 2 + ib32 * 8;
        uint8_t qh_b = ggml_ldcs_u8(blk + 66 + ib32);
        uint8_t sgn  = ggml_ldcs_u8(blk + 74 + lane);
        int idx1 = (int)ggml_ldcs_u8(qs + 2 * l + 0) | (((int)qh_b << (8 - 2 * l)) & 256);
        int idx2 = (int)ggml_ldcs_u8(qs + 2 * l + 1) | (((int)qh_b << (7 - 2 * l)) & 256);
        uint32_t g1 = __ldg(&IQ3S_GRID[idx1]);
        uint32_t g2 = __ldg(&IQ3S_GRID[idx2]);
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s = fmaf((float)((g1 >> (8 * j)) & 0xffu), ggml_sgn_f32(fx[j],     sgn & (1u << j)),       s);
            s = fmaf((float)((g2 >> (8 * j)) & 0xffu), ggml_sgn_f32(fx[j + 4], sgn & (1u << (j + 4))), s);
        }
        return db * s;
    } else if constexpr (QTYPE == MGX_GGML_IQ3_XXS) {
        float d = ggml_ld_f16_a2(blk);
        uint32_t aux32 = ggml_ld_u32_a2(blk + 66 + ib32 * 4);
        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        uint8_t sgn = ggml_iq_parity_sign((aux32 >> (7 * l)) & 127u);
        const uint8_t* qs = blk + 2 + ib32 * 8;
        uint32_t g1 = __ldg(&IQ3XXS_GRID[ggml_ldcs_u8(qs + 2 * l + 0)]);
        uint32_t g2 = __ldg(&IQ3XXS_GRID[ggml_ldcs_u8(qs + 2 * l + 1)]);
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s = fmaf((float)((g1 >> (8 * j)) & 0xffu), ggml_sgn_f32(fx[j],     sgn & (1u << j)),       s);
            s = fmaf((float)((g2 >> (8 * j)) & 0xffu), ggml_sgn_f32(fx[j + 4], sgn & (1u << (j + 4))), s);
        }
        return db * s;
    } else if constexpr (QTYPE == MGX_GGML_IQ2_S) {
        float d = ggml_ld_f16_a2(blk);
        uint8_t sc_b = ggml_ldcs_u8(blk + 74 + ib32);
        int sc4 = (l >= 2) ? (sc_b >> 4) : (sc_b & 0xf);
        float dl = d * (0.5f + (float)sc4) * 0.25f;
        uint8_t q_b  = ggml_ldcs_u8(blk + 2 + lane);
        uint8_t qh_b = ggml_ldcs_u8(blk + 66 + ib32);
        uint8_t sgn  = ggml_ldcs_u8(blk + 34 + lane);
        int idx = (int)q_b | (((int)qh_b << (8 - 2 * l)) & 0x300);
        uint64_t g = __ldg(&IQ2S_GRID[idx]);
        uint32_t glo = (uint32_t)g, ghi = (uint32_t)(g >> 32);
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s = fmaf((float)((glo >> (8 * j)) & 0xffu), ggml_sgn_f32(fx[j],     sgn & (1u << j)),       s);
            s = fmaf((float)((ghi >> (8 * j)) & 0xffu), ggml_sgn_f32(fx[j + 4], sgn & (1u << (j + 4))), s);
        }
        return dl * s;
    } else if constexpr (QTYPE == MGX_GGML_IQ4_XS) {
        float d = ggml_ld_f16_a2(blk);
        uint16_t scales_h = ggml_ldcs_u16(blk + 2);
        uint8_t sc_l = ggml_ldcs_u8(blk + 4 + (ib32 >> 1));
        int ls = (((sc_l >> (4 * (ib32 & 1))) & 0xf) | ((((int)(scales_h >> (2 * ib32)) & 3) << 4)));
        float dl = d * (float)(ls - 32);
        uint2 qv = __ldcs(reinterpret_cast<const uint2*>(blk + 8 + ib32 * 16 + (l & 1) * 8));
        int hi = (l >> 1) * 4;
        int iq4_lut = ggml_iq4nl_lane_val(lane);
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s = fmaf((float)__shfl_sync(0xffffffffu, iq4_lut, (qv.x >> (8 * j + hi)) & 0xf), fx[j],     s);
            s = fmaf((float)__shfl_sync(0xffffffffu, iq4_lut, (qv.y >> (8 * j + hi)) & 0xf), fx[j + 4], s);
        }
        return dl * s;
    } else if constexpr (QTYPE == MGX_GGML_Q8_0) {
        const uint8_t* sb = blk + ib32 * 34;
        float d = ggml_ld_f16_a2(sb);
        const uint8_t* qs = sb + 2 + l * 8;
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) s = fmaf((float)(int8_t)ggml_ldcs_u8(qs + j), fx[j], s);
        return d * s;
    } else {
        float w[8];
        ggml_decode_chunk8_f32<QTYPE>(blk, lane, w);
        return ggml_dot8_f32(w, fx);
    }
}

// ============================================================================
// 3. Dense GGML GEMV (M <= 4), High-Occupancy BN=16 BF16 TC GEMM (M=5..32),
//    & L2-Resident Row Dequantizer (for cuBLAS Prefill M >= 48)
// ============================================================================

// Zero-SMEM 2-rows/warp (8 rows/CTA) scale-factored GEMV: Y[m, y_col_off + r] = X[m, :] @ W[r, :]^T
// Grid: (ceil(N/8), M), Block: 128 (4 warps) -> 100% occupancy (48 warps/SM)!
template <int QTYPE>
__device__ __forceinline__ void ggml_gemv_bf16_impl(
    const uint8_t* __restrict__ w,
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y,
    int N,
    int K,
    int y_stride,
    int y_col_off
) {
    int m = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r0 = blockIdx.x * 8 + wid * 2;
    if (r0 >= N) return;
    int r1 = r0 + 1;
    int nb = K >> 8;
    constexpr int BB = ggml_sb256_bytes(QTYPE);
    size_t row_bytes = (size_t)nb * BB;
    const uint8_t* wr0 = w + (size_t)r0 * row_bytes;
    const uint8_t* wr1 = (r1 < N) ? (wr0 + row_bytes) : wr0;
    const uint16_t* xr = x + (size_t)m * K;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        float fx[8];
        ggml_unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(xr + b * 256 + lane * 8)), fx);
        acc0 += ggml_dot_chunk8_f32<QTYPE>(wr0 + (size_t)b * BB, lane, fx);
        if (r1 < N) {
            acc1 += ggml_dot_chunk8_f32<QTYPE>(wr1 + (size_t)b * BB, lane, fx);
        }
    }
    acc0 = warp_sum(acc0);
    if (lane == 0) y[(size_t)m * y_stride + y_col_off + r0] = f32_to_bf16(acc0);
    if (r1 < N) {
        acc1 = warp_sum(acc1);
        if (lane == 0) y[(size_t)m * y_stride + y_col_off + r1] = f32_to_bf16(acc1);
    }
}

// High-Occupancy Blackwell sm_120a BF16 Tensor Core Dense GGML GEMM (BM=16, BN=16, BK=256):
//   - Only 16.5 KB SMEM -> 4-5 CTAs/SM (16-20 warps/SM) with 75% SMEM carveout!
//   - Split-K=4 across 4 warps (only 4 ks steps/warp/block) + MT=2 independent accumulators -> ZERO HMMA stall!
//   - Measured 74.2 ms/step on IQ3_S TP2 (+43% faster than SIMT)!
//   - Grid: (ceil(N/16), ceil(M/16)), Block: 128
template <int QTYPE>
__device__ __forceinline__ void ggml_gemm_m16_bf16_tc_impl(
    const uint8_t* __restrict__ w,
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y,
    int M,
    int N,
    int K,
    int y_stride,
    int y_col_off
) {
    constexpr int SM_STR = 264;
    union SharedM16 {
        struct {
            __nv_bfloat16 sm_w[16][SM_STR]; // 8,448 B
            __nv_bfloat16 sm_x[16][SM_STR]; // 8,448 B
        } k;
        float sm_red[3][256];               // 3,072 B (overlays sm_w/sm_x after K loop)
    };
    __shared__ __align__(16) SharedM16 sm;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row0 = blockIdx.x * 16;
    int m_base = blockIdx.y * 16;
    if (row0 >= N || m_base >= M) return;

    int m_blk = min(16, M - m_base);
    int nb = K >> 8;
    constexpr int BB = ggml_sb256_bytes(QTYPE);
    size_t row_bytes = (size_t)nb * BB;
    const uint8_t* w_base = w + (size_t)row0 * row_bytes;

    int g = lane >> 2;
    int t = lane & 3;
    int kb = wid * 64;

    float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
    float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int r = wid * 4 + ri;
            if (row0 + r < N) {
                float wf[8];
                ggml_decode_chunk8_f32<QTYPE>(w_base + (size_t)r * row_bytes + (size_t)b * BB, lane, wf);
                __nv_bfloat162 vb[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) vb[j] = __floats2bfloat162_rn(wf[2 * j], wf[2 * j + 1]);
                *reinterpret_cast<uint4*>(&sm.k.sm_w[r][lane * 8]) = *reinterpret_cast<const uint4*>(vb);
            } else {
                *reinterpret_cast<uint4*>(&sm.k.sm_w[r][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int mi = wid; mi < 16; mi += 4) {
            if (mi < m_blk) {
                *reinterpret_cast<uint4*>(&sm.k.sm_x[mi][lane * 8]) =
                    __ldg(reinterpret_cast<const uint4*>(x + (size_t)(m_base + mi) * K + b * 256 + lane * 8));
            } else {
                *reinterpret_cast<uint4*>(&sm.k.sm_x[mi][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            int col = kb + ks + t * 2;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_w[g][col]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_w[g + 8][col]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_w[g][col + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_w[g + 8][col + 8]);
            uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_x[g][col]);
            uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_x[g][col + 8]);
            uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_x[8 + g][col]);
            uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_x[8 + g][col + 8]);
            ggml_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, a0, a1, a2, a3, b0_0, b1_0);
            ggml_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, a0, a1, a2, a3, b0_1, b1_1);
        }
        __syncthreads();
    }

    if (wid > 0) {
        int slot = wid - 1;
        sm.sm_red[slot][lane * 8 + 0] = d0_0; sm.sm_red[slot][lane * 8 + 1] = d1_0;
        sm.sm_red[slot][lane * 8 + 2] = d2_0; sm.sm_red[slot][lane * 8 + 3] = d3_0;
        sm.sm_red[slot][lane * 8 + 4] = d0_1; sm.sm_red[slot][lane * 8 + 5] = d1_1;
        sm.sm_red[slot][lane * 8 + 6] = d2_1; sm.sm_red[slot][lane * 8 + 7] = d3_1;
    }
    __syncthreads();

    if (wid == 0) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            d0_0 += sm.sm_red[s][lane * 8 + 0]; d1_0 += sm.sm_red[s][lane * 8 + 1];
            d2_0 += sm.sm_red[s][lane * 8 + 2]; d3_0 += sm.sm_red[s][lane * 8 + 3];
            d0_1 += sm.sm_red[s][lane * 8 + 4]; d1_1 += sm.sm_red[s][lane * 8 + 5];
            d2_1 += sm.sm_red[s][lane * 8 + 6]; d3_1 += sm.sm_red[s][lane * 8 + 7];
        }
        int rA = row0 + g, rB = row0 + g + 8;
        int m0 = t * 2, m1 = m0 + 1;
        if (m0 < m_blk) {
            uint16_t* row_y = y + (size_t)(m_base + m0) * y_stride + y_col_off;
            if (rA < N) row_y[rA] = f32_to_bf16(d0_0);
            if (rB < N) row_y[rB] = f32_to_bf16(d2_0);
        }
        if (m1 < m_blk) {
            uint16_t* row_y = y + (size_t)(m_base + m1) * y_stride + y_col_off;
            if (rA < N) row_y[rA] = f32_to_bf16(d1_0);
            if (rB < N) row_y[rB] = f32_to_bf16(d3_0);
        }
        int m2 = 8 + t * 2, m3 = m2 + 1;
        if (m2 < m_blk) {
            uint16_t* row_y = y + (size_t)(m_base + m2) * y_stride + y_col_off;
            if (rA < N) row_y[rA] = f32_to_bf16(d0_1);
            if (rB < N) row_y[rB] = f32_to_bf16(d2_1);
        }
        if (m3 < m_blk) {
            uint16_t* row_y = y + (size_t)(m_base + m3) * y_stride + y_col_off;
            if (rA < N) row_y[rA] = f32_to_bf16(d1_1);
            if (rB < N) row_y[rB] = f32_to_bf16(d3_1);
        }
    }
}

// High-Occupancy Blackwell sm_120a BF16 Tensor Core Dense GGML GEMM (BM=32, BN=16, BK=256):
//   - Only 24.75 KB SMEM -> 3 CTAs/SM (12 warps/SM) with 75% SMEM carveout!
//   - Grid: (ceil(N/16), ceil(M/32)), Block: 128
template <int QTYPE>
__device__ __forceinline__ void ggml_gemm_m32_bf16_tc_impl(
    const uint8_t* __restrict__ w,
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y,
    int M,
    int N,
    int K,
    int y_stride,
    int y_col_off
) {
    constexpr int SM_STR = 264;
    union SharedM32 {
        struct {
            __nv_bfloat16 sm_w[16][SM_STR]; //  8,448 B
            __nv_bfloat16 sm_x[32][SM_STR]; // 16,896 B
        } k;
        float sm_red[2][256];               //  2,048 B
    };
    __shared__ __align__(16) SharedM32 sm;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row0 = blockIdx.x * 16;
    int m_base = blockIdx.y * 32;
    if (row0 >= N || m_base >= M) return;

    int m_blk = min(32, M - m_base);
    int nb = K >> 8;
    constexpr int BB = ggml_sb256_bytes(QTYPE);
    size_t row_bytes = (size_t)nb * BB;
    const uint8_t* w_base = w + (size_t)row0 * row_bytes;

    int g = lane >> 2;
    int t = lane & 3;
    int m_half = wid & 1;
    int k_half = wid >> 1;
    int kb = k_half * 128;

    float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
    float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int r = wid * 4 + ri;
            if (row0 + r < N) {
                float wf[8];
                ggml_decode_chunk8_f32<QTYPE>(w_base + (size_t)r * row_bytes + (size_t)b * BB, lane, wf);
                __nv_bfloat162 vb[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) vb[j] = __floats2bfloat162_rn(wf[2 * j], wf[2 * j + 1]);
                *reinterpret_cast<uint4*>(&sm.k.sm_w[r][lane * 8]) = *reinterpret_cast<const uint4*>(vb);
            } else {
                *reinterpret_cast<uint4*>(&sm.k.sm_w[r][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int mi = wid; mi < 32; mi += 4) {
            if (mi < m_blk) {
                *reinterpret_cast<uint4*>(&sm.k.sm_x[mi][lane * 8]) =
                    __ldg(reinterpret_cast<const uint4*>(x + (size_t)(m_base + mi) * K + b * 256 + lane * 8));
            } else {
                *reinterpret_cast<uint4*>(&sm.k.sm_x[mi][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (m_half * 16 < m_blk) {
            int xm0 = m_half * 16 + g;
            int xm1 = xm0 + 8;
            #pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                int col = kb + ks + t * 2;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_w[g][col]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_w[g + 8][col]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_w[g][col + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_w[g + 8][col + 8]);
                uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_x[xm0][col]);
                uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_x[xm0][col + 8]);
                uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_x[xm1][col]);
                uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_x[xm1][col + 8]);
                ggml_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, a0, a1, a2, a3, b0_0, b1_0);
                ggml_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, a0, a1, a2, a3, b0_1, b1_1);
            }
        }
        __syncthreads();
    }

    if (k_half == 1) {
        sm.sm_red[m_half][lane * 8 + 0] = d0_0; sm.sm_red[m_half][lane * 8 + 1] = d1_0;
        sm.sm_red[m_half][lane * 8 + 2] = d2_0; sm.sm_red[m_half][lane * 8 + 3] = d3_0;
        sm.sm_red[m_half][lane * 8 + 4] = d0_1; sm.sm_red[m_half][lane * 8 + 5] = d1_1;
        sm.sm_red[m_half][lane * 8 + 6] = d2_1; sm.sm_red[m_half][lane * 8 + 7] = d3_1;
    }
    __syncthreads();

    if (k_half == 0 && m_half * 16 < m_blk) {
        d0_0 += sm.sm_red[m_half][lane * 8 + 0]; d1_0 += sm.sm_red[m_half][lane * 8 + 1];
        d2_0 += sm.sm_red[m_half][lane * 8 + 2]; d3_0 += sm.sm_red[m_half][lane * 8 + 3];
        d0_1 += sm.sm_red[m_half][lane * 8 + 4]; d1_1 += sm.sm_red[m_half][lane * 8 + 5];
        d2_1 += sm.sm_red[m_half][lane * 8 + 6]; d3_1 += sm.sm_red[m_half][lane * 8 + 7];
        int rA = row0 + g, rB = row0 + g + 8;
        int m0 = m_half * 16 + t * 2, m1 = m0 + 1;
        if (m0 < m_blk) {
            uint16_t* row_y = y + (size_t)(m_base + m0) * y_stride + y_col_off;
            if (rA < N) row_y[rA] = f32_to_bf16(d0_0);
            if (rB < N) row_y[rB] = f32_to_bf16(d2_0);
        }
        if (m1 < m_blk) {
            uint16_t* row_y = y + (size_t)(m_base + m1) * y_stride + y_col_off;
            if (rA < N) row_y[rA] = f32_to_bf16(d1_0);
            if (rB < N) row_y[rB] = f32_to_bf16(d3_0);
        }
        int m2 = m_half * 16 + 8 + t * 2, m3 = m2 + 1;
        if (m2 < m_blk) {
            uint16_t* row_y = y + (size_t)(m_base + m2) * y_stride + y_col_off;
            if (rA < N) row_y[rA] = f32_to_bf16(d0_1);
            if (rB < N) row_y[rB] = f32_to_bf16(d2_1);
        }
        if (m3 < m_blk) {
            uint16_t* row_y = y + (size_t)(m_base + m3) * y_stride + y_col_off;
            if (rA < N) row_y[rA] = f32_to_bf16(d1_1);
            if (rB < N) row_y[rB] = f32_to_bf16(d3_1);
        }
    }
}

// Zero-SMEM Full-Occupancy GGML -> BF16 Row Dequantizer (feeds L2-resident cuBLAS BF16 TC prefill!)
// Grid: (n_rows, K/256), Block: 32 (1 warp = 1 super-block -> coalesced uint4 writes into L2!)
template <int QTYPE>
__device__ __forceinline__ void ggml_dequant_rows_bf16_impl(
    const uint8_t* __restrict__ w,
    uint16_t* __restrict__ dst,
    int n_rows,
    int K
) {
    int r = blockIdx.x;
    int b = blockIdx.y;
    if (r >= n_rows) return;
    int lane = threadIdx.x;
    int nb = K >> 8;
    constexpr int BB = ggml_sb256_bytes(QTYPE);
    float wf[8];
    ggml_decode_chunk8_f32<QTYPE>(w + ((size_t)r * nb + b) * BB, lane, wf);
    __nv_bfloat162 vb[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) vb[j] = __floats2bfloat162_rn(wf[2 * j], wf[2 * j + 1]);
    *reinterpret_cast<uint4*>(dst + (size_t)r * K + b * 256 + lane * 8) = *reinterpret_cast<const uint4*>(vb);
}

// ============================================================================
// 4. Fused Top-4/CTA GGML LM-Head (M<=4 F32, M=5..16 & M=17..32 BF16 TC Top-K)
// ============================================================================

template <int QTYPE>
__device__ __forceinline__ void lm_head_ggml_f32_impl(
    const uint8_t* __restrict__ w,
    const uint16_t* __restrict__ x,
    float* __restrict__ logits,
    int N,
    int K,
    float out_mult,
    float softcap
) {
    int m = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r0 = blockIdx.x * 8 + wid * 2;
    if (r0 >= N) return;
    int r1 = r0 + 1;
    int nb = K >> 8;
    constexpr int BB = ggml_sb256_bytes(QTYPE);
    size_t row_bytes = (size_t)nb * BB;
    const uint8_t* wr0 = w + (size_t)r0 * row_bytes;
    const uint8_t* wr1 = (r1 < N) ? (wr0 + row_bytes) : wr0;
    const uint16_t* xr = x + (size_t)m * K;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        float fx[8];
        ggml_unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(xr + b * 256 + lane * 8)), fx);
        float w0[8];
        ggml_decode_chunk8_f32<QTYPE>(wr0 + (size_t)b * BB, lane, w0);
        acc0 += ggml_dot8_f32(w0, fx);
        if (r1 < N) {
            float w1[8];
            ggml_decode_chunk8_f32<QTYPE>(wr1 + (size_t)b * BB, lane, w1);
            acc1 += ggml_dot8_f32(w1, fx);
        }
    }
    auto cap = [&](float v) -> float {
        v *= out_mult;
        return (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v;
    };
    acc0 = warp_sum(acc0);
    if (lane == 0) logits[(size_t)m * N + r0] = cap(acc0);
    if (r1 < N) {
        acc1 = warp_sum(acc1);
        if (lane == 0) logits[(size_t)m * N + r1] = cap(acc1);
    }
}

template <int QTYPE, int BM>
__device__ __forceinline__ void lm_head_ggml_topk_impl(
    const uint8_t* __restrict__ w,
    const uint16_t* __restrict__ x,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_id,
    int M,
    int N,
    int K,
    int vocab_offset,
    float out_mult,
    float softcap
) {
    constexpr int MT = BM / 16;
    constexpr int SM_STR = 264;
    union SharedGGLM {
        struct {
            __nv_bfloat16 sm_w[32][SM_STR];
            __nv_bfloat16 sm_x[BM][SM_STR];
        } k;
        float s_out[BM][32];
    };
    __shared__ __align__(16) SharedGGLM sm;
    __shared__ float sm_tv[BM][4];
    __shared__ int32_t sm_ti[BM][4];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    if (tid < BM * 4) {
        sm_tv[tid >> 2][tid & 3] = -1e30f;
        sm_ti[tid >> 2][tid & 3] = -1;
    }
    __syncthreads();

    int g = lane >> 2;
    int t = lane & 3;
    int r_grp = wid >> 1;
    int m_half = wid & 1;
    int rla = r_grp * 16 + g;
    int rlb = rla + 8;

    int nb = K >> 8;
    constexpr int BB = ggml_sb256_bytes(QTYPE);
    size_t row_bytes = (size_t)nb * BB;
    int n_tiles = (N + 31) >> 5;
    int n_ctas = gridDim.x;

    for (int tile = blockIdx.x; tile < n_tiles; tile += n_ctas) {
        int n_cta = tile * 32;
        const uint8_t* w_base = w + (size_t)n_cta * row_bytes;
        float d0[MT], d1[MT], d2[MT], d3[MT];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
        }

        for (int b = 0; b < nb; ++b) {
            #pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                int r = wid * 8 + ri;
                if (n_cta + r < N) {
                    float wf[8];
                    ggml_decode_chunk8_f32<QTYPE>(w_base + (size_t)r * row_bytes + (size_t)b * BB, lane, wf);
                    __nv_bfloat162 vb[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) vb[j] = __floats2bfloat162_rn(wf[2 * j], wf[2 * j + 1]);
                    *reinterpret_cast<uint4*>(&sm.k.sm_w[r][lane * 8]) = *reinterpret_cast<const uint4*>(vb);
                } else {
                    *reinterpret_cast<uint4*>(&sm.k.sm_w[r][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            for (int mi = wid; mi < BM; mi += 4) {
                if (mi < M) {
                    *reinterpret_cast<uint4*>(&sm.k.sm_x[mi][lane * 8]) =
                        __ldg(reinterpret_cast<const uint4*>(x + (size_t)mi * K + b * 256 + lane * 8));
                } else {
                    *reinterpret_cast<uint4*>(&sm.k.sm_x[mi][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            if (m_half * (BM / 2) < M) {
                #pragma unroll
                for (int ks = 0; ks < 256; ks += 16) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_w[rla][ks + t * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_w[rlb][ks + t * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_w[rla][ks + 8 + t * 2]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_w[rlb][ks + 8 + t * 2]);
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        int xm = m_half * (BM / 2) + mt * 8 + g;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_x[xm][ks + t * 2]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k.sm_x[xm][ks + 8 + t * 2]);
                        ggml_mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncthreads();
        }

        auto cap = [&](float v) -> float {
            v *= out_mult;
            return (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v;
        };
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int m0 = m_half * (BM / 2) + mt * 8 + t * 2;
            int m1 = m0 + 1;
            sm.s_out[m0][rla] = cap(d0[mt]);
            sm.s_out[m1][rla] = cap(d1[mt]);
            sm.s_out[m0][rlb] = cap(d2[mt]);
            sm.s_out[m1][rlb] = cap(d3[mt]);
        }
        __syncthreads();

        for (int tok = wid; tok < M; tok += 4) {
            int gn = n_cta + lane;
            float v = (gn < N) ? sm.s_out[tok][lane] : -1e30f;
            int32_t id = (gn < N) ? (vocab_offset + gn) : -1;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int bits = __float_as_int(v == 0.0f ? 0.0f : v);
                int key = bits ^ ((bits >> 31) & 0x7fffffff);
                int best = __reduce_max_sync(0xffffffffu, key);
                int winner = __reduce_min_sync(0xffffffffu, key == best ? lane : 32);
                float bv = __shfl_sync(0xffffffffu, v, winner);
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
                if (lane == winner) { v = -1e30f; id = -1; }
            }
        }
        __syncthreads();
    }

    if (tid < BM * 4) {
        int tok = tid >> 2;
        int slot = tid & 3;
        if (tok < M) {
            part_val[(size_t)tok * (n_ctas * 4) + blockIdx.x * 4 + slot] = sm_tv[tok][slot];
            part_id[(size_t)tok * (n_ctas * 4) + blockIdx.x * 4 + slot] = sm_ti[tok][slot];
        }
    }
}

// ============================================================================
// 5. Template Instantiations for All 17 GGML Formats
// ============================================================================

#define MGX_INST_GGML_LINEAR(SUFFIX, QTYPE) \
extern "C" __global__ void __launch_bounds__(128, 4) ggml_gemv_bf16_##SUFFIX( \
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ x, uint16_t* __restrict__ y, \
    int N, int K, int y_stride, int y_col_off) { \
    ggml_gemv_bf16_impl<QTYPE>(w, x, y, N, K, y_stride, y_col_off); \
} \
extern "C" __global__ void __launch_bounds__(128, 4) ggml_gemm_m16_bf16_##SUFFIX( \
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ x, uint16_t* __restrict__ y, \
    int M, int N, int K, int y_stride, int y_col_off) { \
    ggml_gemm_m16_bf16_tc_impl<QTYPE>(w, x, y, M, N, K, y_stride, y_col_off); \
} \
extern "C" __global__ void __launch_bounds__(128, 3) ggml_gemm_m32_bf16_##SUFFIX( \
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ x, uint16_t* __restrict__ y, \
    int M, int N, int K, int y_stride, int y_col_off) { \
    ggml_gemm_m32_bf16_tc_impl<QTYPE>(w, x, y, M, N, K, y_stride, y_col_off); \
} \
extern "C" __global__ void __launch_bounds__(32) ggml_dequant_rows_bf16_##SUFFIX( \
    const uint8_t* __restrict__ w, uint16_t* __restrict__ dst, int n_rows, int K) { \
    ggml_dequant_rows_bf16_impl<QTYPE>(w, dst, n_rows, K); \
}

#define MGX_INST_GGML_LMHEAD(SUFFIX, QTYPE) \
extern "C" __global__ void __launch_bounds__(128, 4) lm_head_ggml_f32_##SUFFIX( \
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ x, float* __restrict__ logits, \
    int N, int K, float out_mult, float softcap) { \
    lm_head_ggml_f32_impl<QTYPE>(w, x, logits, N, K, out_mult, softcap); \
} \
extern "C" __global__ void __launch_bounds__(128, 4) lm_head_ggml_m16_topk_##SUFFIX( \
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ x, \
    float* __restrict__ part_val, int32_t* __restrict__ part_id, \
    int M, int N, int K, int vocab_offset, float out_mult, float softcap) { \
    lm_head_ggml_topk_impl<QTYPE, 16>(w, x, part_val, part_id, M, N, K, vocab_offset, out_mult, softcap); \
} \
extern "C" __global__ void __launch_bounds__(128, 2) lm_head_ggml_m32_topk_##SUFFIX( \
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ x, \
    float* __restrict__ part_val, int32_t* __restrict__ part_id, \
    int M, int N, int K, int vocab_offset, float out_mult, float softcap) { \
    lm_head_ggml_topk_impl<QTYPE, 32>(w, x, part_val, part_id, M, N, K, vocab_offset, out_mult, softcap); \
}

MGX_INST_GGML_LINEAR(q4_0,    MGX_GGML_Q4_0)
MGX_INST_GGML_LINEAR(q8_0,    MGX_GGML_Q8_0)
MGX_INST_GGML_LINEAR(q2_k,    MGX_GGML_Q2_K)
MGX_INST_GGML_LINEAR(q3_k,    MGX_GGML_Q3_K)
MGX_INST_GGML_LINEAR(q4_k,    MGX_GGML_Q4_K)
MGX_INST_GGML_LINEAR(q5_k,    MGX_GGML_Q5_K)
MGX_INST_GGML_LINEAR(q6_k,    MGX_GGML_Q6_K)
MGX_INST_GGML_LINEAR(iq2_xxs, MGX_GGML_IQ2_XXS)
MGX_INST_GGML_LINEAR(iq2_xs,  MGX_GGML_IQ2_XS)
MGX_INST_GGML_LINEAR(iq3_xxs, MGX_GGML_IQ3_XXS)
MGX_INST_GGML_LINEAR(iq1_s,   MGX_GGML_IQ1_S)
MGX_INST_GGML_LINEAR(iq4_nl,  MGX_GGML_IQ4_NL)
MGX_INST_GGML_LINEAR(iq3_s,   MGX_GGML_IQ3_S)
MGX_INST_GGML_LINEAR(iq2_s,   MGX_GGML_IQ2_S)
MGX_INST_GGML_LINEAR(iq4_xs,  MGX_GGML_IQ4_XS)
MGX_INST_GGML_LINEAR(iq1_m,   MGX_GGML_IQ1_M)
MGX_INST_GGML_LINEAR(q2_0,    MGX_GGML_Q2_0)

MGX_INST_GGML_LMHEAD(q8_0,    MGX_GGML_Q8_0)
MGX_INST_GGML_LMHEAD(q3_k,    MGX_GGML_Q3_K)
MGX_INST_GGML_LMHEAD(q4_k,    MGX_GGML_Q4_K)
MGX_INST_GGML_LMHEAD(q5_k,    MGX_GGML_Q5_K)
MGX_INST_GGML_LMHEAD(q6_k,    MGX_GGML_Q6_K)
MGX_INST_GGML_LMHEAD(iq3_xxs, MGX_GGML_IQ3_XXS)
MGX_INST_GGML_LMHEAD(iq3_s,   MGX_GGML_IQ3_S)
MGX_INST_GGML_LMHEAD(iq4_xs,  MGX_GGML_IQ4_XS)
MGX_INST_GGML_LMHEAD(iq4_nl,  MGX_GGML_IQ4_NL)

#undef MGX_INST_GGML_LINEAR
#undef MGX_INST_GGML_LMHEAD
