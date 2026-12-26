#pragma once
#include "common.cuh"

// ============================================================================
// Wave-2 SM86 Grouped-Head (G=16) Tensor Core FlashAttention & FlashDecoding
//
// Key insight for Muse-Glimmer-1.5-30B (32Q / 2KV -> G = 16 ALWAYS):
// - Under BOTH TP=2 (16Q/1KV) and TP=1 (32Q/2KV), every KV head serves 16 Q heads!
// - ONE CTA processes ALL 16 Q heads for a (kvh, token_t, split_s) tile together:
//   * Reads each K, V token ONCE (16x less KV bandwidth than per-head attention!)
//   * Uses SM86 FP16 Tensor Cores (mma.sync.m16n8k16.f32.f16.f16.f32) for BOTH
//     S[16, 32] = Q[16, 128] @ K[32, 128]^T and O[16, 128] += P[16, 32] @ V[32, 128]!
//   * Works across M=1 decode, M=16 DFlash-2 verify, AND M=512 prefill!
// - Fused Stage-2: merges splits + sigmoid(gate) * bf16(O) + dynamic INT8 quant
//   + group-256 sum in ONE kernel (eliminates attn_s2 + attn_quant round-trip!).
// ============================================================================

// Apply QK-norm + optional NeoX RoPE to Q and K, and write K, V into either:
//   is_sliding == 1: FP16 ring buffer (slot = kv_pos % ring_cap)
//   is_sliding == 0: INT8 per-token-head global KV cache (slot = kv_pos)
// Supports Verify-16 & Verify-32 Tree via optional `tree_pos_off[M]` (RoPE uses base_pos + depth;
// KV slot uses base_pos + t so all tree nodes coexist cleanly!).
// Grid: (n_q + n_kv, T), Block: 128
template<bool BATCH2>
__device__ __forceinline__ void qk_norm_rope_kv_write_impl(
    const uint16_t* __restrict__ qkvg,
    uint16_t* __restrict__ q_out,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr,
    const int32_t* __restrict__ tree_pos_off,
    int n_q,
    int n_kv,
    int ring_cap,
    int is_sliding,
    float rope_theta,
    float eps,
    uint64_t swa_slot_bytes,
    uint64_t glob_slot_bytes,
    uint64_t sc_slot_elems
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    int q_dim = n_q * 128;
    int kv_dim = n_kv * 128;
    int stride = 2 * q_dim + 2 * kv_dim;
    const uint16_t* row = qkvg + (size_t)t * stride;
    int seq = BATCH2 ? (t >> 4) : 0;
    int lt = BATCH2 ? (t & 15) : t;
    int base_pos = pos_ptr[seq];
    int kv_slot = BATCH2 ? pos_ptr[4 + seq] : 0;
    int kv_pos = base_pos + lt;
    int rope_pos = base_pos + (tree_pos_off ? tree_pos_off[t] : lt);
    if constexpr (BATCH2) {
        if (kv_slot > 0) {
            if (is_sliding) {
                k_cache = reinterpret_cast<uint8_t*>(k_cache) + (size_t)kv_slot * swa_slot_bytes;
                v_cache = reinterpret_cast<uint8_t*>(v_cache) + (size_t)kv_slot * swa_slot_bytes;
            } else {
                k_cache = reinterpret_cast<uint8_t*>(k_cache) + (size_t)kv_slot * glob_slot_bytes;
                v_cache = reinterpret_cast<uint8_t*>(v_cache) + (size_t)kv_slot * glob_slot_bytes;
                k_scale += (size_t)kv_slot * sc_slot_elems;
                v_scale += (size_t)kv_slot * sc_slot_elems;
            }
        }
    }

    __shared__ float s_vec[128];
    __shared__ float s_red[4];
    __shared__ float s_inv;
    __shared__ float s_ksc;
    __shared__ float s_vsc;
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
            if (lane == 0) s_inv = rsqrtf(s / 128.0f + eps);
        }
        __syncthreads();
        float y = bf16_to_f32(f32_to_bf16(x * s_inv));
        s_vec[d] = y;
        __syncthreads();
        if (rope_theta > 0.0f) {
            int half_d = d & 63;
            float inv_freq = rope_inv_freq(half_d, rope_theta);
            float ang = (float)rope_pos * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
            float x1 = s_vec[half_d];
            float x2 = s_vec[half_d + 64];
            y = (d < 64) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
        }
        q_out[((size_t)t * n_q + h) * 128 + d] = f32_to_bf16(y);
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
            if (lane == 0) s_inv = rsqrtf(s / 128.0f + eps);
        }
        __syncthreads();
        float y = bf16_to_f32(f32_to_bf16(x * s_inv));
        s_vec[d] = y;
        __syncthreads();
        if (rope_theta > 0.0f) {
            int half_d = d & 63;
            float inv_freq = rope_inv_freq(half_d, rope_theta);
            float ang = (float)rope_pos * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
            float x1 = s_vec[half_d];
            float x2 = s_vec[half_d + 64];
            y = (d < 64) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
        }

        if (is_sliding) {
            int slot = kv_pos % ring_cap;
            size_t off = ((size_t)slot * n_kv + kvh) * 128 + d;
            // Store exactly the BF16-rounded inputs used by the FP16 attention MMA.
            reinterpret_cast<half*>(k_cache)[off] = __float2half(bf16_to_f32(f32_to_bf16(y)));
            reinterpret_cast<half*>(v_cache)[off] = __float2half(bf16_to_f32(f32_to_bf16(v)));
        } else {
            float ky = bf16_to_f32(f32_to_bf16(y));
            float ka = warp_max(fabsf(ky));
            float va = warp_max(fabsf(v));
            if (lane == 0) s_red[wid] = ka;
            __syncthreads();
            if (wid == 0) {
                float mk = (lane < 4) ? s_red[lane] : 0.0f;
                mk = warp_max(mk);
                if (lane == 0) s_ksc = __half2float(__float2half(fmaxf(mk, 1e-12f) / 127.0f));
            }
            __syncthreads();
            float ksc = s_ksc;
            if (lane == 0) s_red[wid] = va;
            __syncthreads();
            if (wid == 0) {
                float mv = (lane < 4) ? s_red[lane] : 0.0f;
                mv = warp_max(mv);
                if (lane == 0) s_vsc = __half2float(__float2half(fmaxf(mv, 1e-12f) / 127.0f));
            }
            __syncthreads();
            float vsc = s_vsc;

            size_t off = ((size_t)kv_pos * n_kv + kvh) * 128 + d;
            reinterpret_cast<int8_t*>(k_cache)[off] = (int8_t)max(-127, min(127, __float2int_rn(ky / fmaxf(ksc, 1e-12f))));
            reinterpret_cast<int8_t*>(v_cache)[off] = (int8_t)max(-127, min(127, __float2int_rn(v / fmaxf(vsc, 1e-12f))));
            if (d == 0) {
                k_scale[(size_t)kv_pos * n_kv + kvh] = __float2half(ksc);
                v_scale[(size_t)kv_pos * n_kv + kvh] = __float2half(vsc);
            }
        }
    }
}

extern "C" __global__ void qk_norm_rope_kv_write(
    const uint16_t* __restrict__ qkvg,
    uint16_t* __restrict__ q_out,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr,
    const int32_t* __restrict__ tree_pos_off,
    int n_q,
    int n_kv,
    int ring_cap,
    int is_sliding,
    float rope_theta,
    float eps
) {
    qk_norm_rope_kv_write_impl<false>(
        qkvg, q_out, k_cache, v_cache, k_scale, v_scale, pos_ptr, tree_pos_off,
        n_q, n_kv, ring_cap, is_sliding, rope_theta, eps, 0, 0, 0
    );
}

extern "C" __global__ void qk_norm_rope_kv_write_b2(
    const uint16_t* __restrict__ qkvg,
    uint16_t* __restrict__ q_out,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr,
    const int32_t* __restrict__ tree_pos_off,
    int n_q,
    int n_kv,
    int ring_cap,
    int is_sliding,
    float rope_theta,
    float eps,
    uint64_t swa_slot_bytes,
    uint64_t glob_slot_bytes,
    uint64_t sc_slot_elems
) {
    qk_norm_rope_kv_write_impl<true>(
        qkvg, q_out, k_cache, v_cache, k_scale, v_scale, pos_ptr, tree_pos_off,
        n_q, n_kv, ring_cap, is_sliding, rope_theta, eps,
        swa_slot_bytes, glob_slot_bytes, sc_slot_elems
    );
}

// The global attention kernels stage the next INT8 tile in registers during MMA.
template<int Waves>
struct GlobalKvTile {
    uint4 ku[Waves], vu[Waves];
    half ks[Waves], vs[Waves];

    __device__ __forceinline__ void fetch(int pos, int hi, int n_kv, int kvh,
                                        const void* k_cache, const void* v_cache,
                                        const half* k_scale, const half* v_scale) {
        #pragma unroll
        for (int i = 0; i < Waves; ++i) {
            int p = pos + i * (32 / Waves) + (threadIdx.x >> 3);
            int col = threadIdx.x & 7;
            size_t row = (size_t)p * n_kv + kvh;
            ks[i] = p < hi ? k_scale[row] : __float2half(0.f);
            vs[i] = p < hi ? v_scale[row] : __float2half(0.f);
            ku[i] = p < hi ? static_cast<const uint4*>(k_cache)[row * 8 + col] : uint4{};
            vu[i] = p < hi ? static_cast<const uint4*>(v_cache)[row * 8 + col] : uint4{};
        }
    }

    __device__ __forceinline__ void decode(half s_K[][136], half s_V[][136], float* s_ksc) {
        // XOR maps signed bytes to 0..255. Insert each as the low byte of
        // 1024.0h (spacing 1), then subtract 1152 to recover the exact integer.
        auto unpack = [](uint32_t x, half2* dst, half2 factor, bool scale_v) {
            uint32_t u = x ^ 0x80808080u;
            uint32_t a = __byte_perm(u, 0x64646464u, 0x4140);
            uint32_t b = __byte_perm(u, 0x64646464u, 0x4342);
            half2 bias = __float2half2_rn(1152.f);
            half2 low = __hsub2(*reinterpret_cast<half2*>(&a), bias);
            half2 high = __hsub2(*reinterpret_cast<half2*>(&b), bias);
            dst[0] = scale_v ? __hmul2(low, factor) : low;
            dst[1] = scale_v ? __hmul2(high, factor) : high;
        };
        #pragma unroll
        for (int wave = 0; wave < Waves; ++wave) {
            int tl = wave * (32 / Waves) + (threadIdx.x >> 3);
            int col = threadIdx.x & 7;
            half2* dk = reinterpret_cast<half2*>(&s_K[tl][col * 16]);
            half2* dv = reinterpret_cast<half2*>(&s_V[tl][col * 16]);
            if (col == 0) s_ksc[tl] = __half2float(ks[wave]);
            half2 factor = __half2half2(vs[wave]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                unpack(reinterpret_cast<uint32_t*>(&ku[wave])[j], dk + 2 * j, factor, false);
                unpack(reinterpret_cast<uint32_t*>(&vu[wave])[j], dv + 2 * j, factor, true);
            }
        }
    }
};

// Grouped-Head (G=16) SM86 FP16 Tensor Core Split-KV FlashAttention!
// ONE CTA processes ALL 16 Q heads for (kvh, t, s) in 32-token KV tiles!
// Grid: (n_kv, M, n_splits), Block: 128 (4 warps)
extern "C" __global__ void attn_gqa16_tc_stage1(
    const uint16_t* __restrict__ q,      // [M, n_q, 128] BF16 (n_q = n_kv * 16)
    const void* __restrict__ k_cache,    // FP16 ring if sliding, int8 if global
    const void* __restrict__ v_cache,
    const half* __restrict__ k_scale,    // [max_ctx, n_kv] fp16 (global only)
    const half* __restrict__ v_scale,
    float* __restrict__ part_o,          // [M, n_q, n_splits, 128]
    float* __restrict__ part_ml,         // [M, n_q, n_splits, 2]
    const int32_t* __restrict__ pos_ptr,
    const int32_t* __restrict__ tree_pos_off, // optional [M<=64] depths (nullptr => linear)
    const uint64_t* __restrict__ tree_mask,   // optional [M<=64] ancestor bitmasks (nullptr => causal)
    int n_q,
    int n_kv,
    int ring_cap,
    int swa_window,
    int is_sliding,
    float scale
) {
    int kvh = blockIdx.x;
    int t = blockIdx.y;
    int s = blockIdx.z;
    int n_splits = gridDim.z;
    int q_base = kvh * 16;

    int base_pos = pos_ptr[0];
    int depth = tree_pos_off ? tree_pos_off[t] : t;
    int cur_pos = base_pos + depth;
    int k_start = is_sliding ? max(0, cur_pos - swa_window + 1) : 0;
    // In topological tree order (parent < node), all ancestors of node t lie in [base_pos .. base_pos + t]!
    int k_end = base_pos + t + 1;
    int k_len = k_end - k_start;
    uint64_t tmask = tree_mask ? tree_mask[t] : ~0ULL;

    int per_split = (k_len + n_splits - 1) / n_splits;
    int lo = k_start + s * per_split;
    int hi = min(k_end, lo + per_split);

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2; // 0..7
    int tid = lane & 3;  // 0..3

    if (lo >= hi) {
        for (int qh = 0; qh < 16; qh++) {
            int h = q_base + qh;
            size_t ml_off = (((size_t)t * n_q + h) * n_splits + s) * 2;
            size_t o_off = (((size_t)t * n_q + h) * n_splits + s) * 128;
            if (threadIdx.x == 0) {
                part_ml[ml_off] = -1e30f;
                part_ml[ml_off + 1] = 0.0f;
            }
            part_o[o_off + threadIdx.x] = 0.0f;
        }
        return;
    }

    // Every row is 16-byte aligned for cp.async and ldmatrix.
    __shared__ __align__(16) half s_Q[16][136];
    __shared__ __align__(16) half s_K[32][136];
    __shared__ __align__(16) half s_V[32][136];
    __shared__ float s_S[16][34];                 // 2.18 KB
    __shared__ __align__(16) half s_P[16][34];    // 1.09 KB
    float row_m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float row_l[4] = {};
    __shared__ float s_alpha[16];
    __shared__ float s_ksc[32];

    // Load V while computing QK and fetch the next K during softmax and PV.
    int ring_start = is_sliding ? lo % ring_cap : 0;
    auto issue = [&](int p0, bool key) {
        const half* src = static_cast<const half*>(key ? k_cache : v_cache);
        #pragma unroll
        for (int wave = 0; wave < 4; ++wave) {
            int tl = wave * 8 + (threadIdx.x >> 4);
            int d0 = (threadIdx.x & 15) * 8;
            int slot = ring_start + (p0 - lo) + tl;
            if (slot >= ring_cap) slot -= ring_cap;
            int off = (slot * n_kv + kvh) * 128 + d0;
            half* dst = key ? s_K[tl] : s_V[tl];
            cp_async_16_ca(dst + d0, src + off, p0 + tl < hi);
        }
        cp_async_commit();
    };
    GlobalKvTile<2> tile;
    if (is_sliding) issue(lo, true);
    else tile.fetch(lo, hi, n_kv, kvh, k_cache, v_cache, k_scale, v_scale);

    // Load Q[16, 128] BF16 -> s_Q[16][128] FP16 (pre-scaled by `scale`? Better keep Q unscaled and scale S so FP16 dynamic range stays clean!)
    for (int qh = 0; qh < 16; qh++) {
        float qv = bf16_to_f32(q[((size_t)t * n_q + (q_base + qh)) * 128 + threadIdx.x]);
        s_Q[qh][threadIdx.x] = __float2half(qv);
    }
    __syncthreads();

    // Persistent O accumulators in registers!
    // Each warp wid (0..3) owns 32 columns of D: d_base = wid * 32, 4 n8 tiles x 4 floats = 16 floats!
    float o_acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
        #pragma unroll
        for (int r = 0; r < 4; r++) o_acc[ni][r] = 0.0f;

    int d_base = wid * 32;

    for (int p0 = lo; p0 < hi; p0 += 32) {
        int tile_len = min(32, hi - p0);
        if (is_sliding) {
            issue(p0, false);
            cp_async_wait<1>();
        } else {
            tile.decode(s_K, s_V, s_ksc);
            if (p0 + 32 < hi) tile.fetch(p0 + 32, hi, n_kv, kvh, k_cache, v_cache, k_scale, v_scale);
        }
        __syncthreads();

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
        float sc0 = is_sliding ? scale : (scale * s_ksc[c0]);
        float sc1 = is_sliding ? scale : (scale * s_ksc[c1]);
        float a = s0 * sc0, b = s1 * sc1, c = s2 * sc0, d = s3 * sc1;
        if (p0 + 32 > hi || (tree_mask && p0 + 32 > base_pos)) {
            auto masked = [&](int col) {
                int j = p0 + col - base_pos;
                return col >= tile_len || (tree_mask && j >= 0 && (j >= 64 || !((tmask >> j) & 1ULL)));
            };
            if (masked(c0)) a = c = -1e30f;
            if (masked(c1)) b = d = -1e30f;
        }
        s_S[gid][c0] = a;
        s_S[gid][c1] = b;
        s_S[gid + 8][c0] = c;
        s_S[gid + 8][c1] = d;
        __syncthreads();

        if (is_sliding) {
            if (p0 + 32 < hi) issue(p0 + 32, true);
            else cp_async_commit(); // Keep the V group penultimate for wait<1> on the last tile.
        }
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
        if (is_sliding) cp_async_wait<1>();
        __syncthreads();

        // 4. Rescale O accumulators in registers by s_alpha[gid] / s_alpha[gid+8]
        float al0 = s_alpha[gid];
        float al8 = s_alpha[gid + 8];
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            o_acc[ni][0] *= al0;
            o_acc[ni][1] *= al0;
            o_acc[ni][2] *= al8;
            o_acc[ni][3] *= al8;
        }

        // 5. O[16, 128] += P[16, 32] @ V[32, 128] via SM86 FP16 Tensor Cores!
        // Warp wid owns 32 cols of D: d_base = wid * 32, 4 n8 tiles, k = 0..16, 16..32 (2 steps!)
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

    if (is_sliding) cp_async_wait<0>();
    // Write partial (m, l) and O[16, 128] to global scratch!
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int h = q_base + wid * 4 + r;
            size_t ml_off = (((size_t)t * n_q + h) * n_splits + s) * 2;
            part_ml[ml_off] = row_m[r];
            part_ml[ml_off + 1] = row_l[r];
        }
    }
    int h0 = q_base + gid;
    int h8 = q_base + gid + 8;
    size_t o0_base = (((size_t)t * n_q + h0) * n_splits + s) * 128;
    size_t o8_base = (((size_t)t * n_q + h8) * n_splits + s) * 128;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
        int dc0 = d_base + ni * 8 + 2 * tid;
        part_o[o0_base + dc0]     = o_acc[ni][0];
        part_o[o0_base + dc0 + 1] = o_acc[ni][1];
        part_o[o8_base + dc0]     = o_acc[ni][2];
        part_o[o8_base + dc0 + 1] = o_acc[ni][3];
    }
}

// Fused Stage-2: Merge n_splits + sigmoid(gate) * bf16(O) + Dynamic INT8 Quant + Group-256 Sum!
// Grid: (M), Block: 512 (16 warps; Q_dim = 2048 under TP=2 or 4096 under TP=1)
extern "C" __global__ void attn_merge_gate_quant_i8_g256(
    const float* __restrict__ part_o,    // [M, n_q, n_splits, 128]
    const float* __restrict__ part_ml,   // [M, n_q, n_splits, 2]
    const uint16_t* __restrict__ qkvg,   // [M, 2*Q_dim + 2*KV_dim]
    int8_t* __restrict__ xq,             // [M, Q_dim] i8
    float* __restrict__ x_scale,         // [M] f32
    float* __restrict__ x_gsum,          // [M, Q_dim/256] f32
    int n_q,
    int n_kv,
    int n_splits
) {
    int t = blockIdx.x;
    int q_dim = n_q * 128;
    int kv_dim = n_kv * 128;
    int stride = 2 * q_dim + 2 * kv_dim;
    const uint16_t* gate_row = qkvg + (size_t)t * stride + q_dim + 2 * kv_dim;

    __shared__ float smem[16];
    __shared__ __align__(16) uint16_t s_out[4096]; // 8 KB
    __shared__ float s_invl[32];
    __shared__ float s_ew[32][16];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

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
        float o_bf16 = bf16_to_f32(f32_to_bf16(o_sum * s_invl[h]));
        float gate = bf16_to_f32(gate_row[idx]);
        uint16_t gb = f32_to_bf16(o_bf16 / (1.0f + __expf(-gate)));
        s_out[idx] = gb;
        amax = fmaxf(amax, fabsf(bf16_to_f32(gb)));
    }
    amax = warp_max(amax);
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 16) ? smem[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0) {
            float sc = fmaxf(v, 1e-12f) / 127.0f;
            smem[0] = sc;
            x_scale[t] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / smem[0];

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

// Wave-3B: 2-Token-Per-CTA Prefill SM86 FP16 Tensor Core GQA-16 FlashAttention!
// Processes 2 consecutive tokens (2 x 16 = 32 Q heads) per CTA sharing K/V tiles -> 2x fewer KV reads!
// Grid: (n_kv, ceil(M / 2), 1), Block: 64 (2 warps)
extern "C" __global__ void attn_gqa16_tc_prefill2(
    const uint16_t* __restrict__ q,      // [M, n_q, 128] BF16
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const half* __restrict__ k_scale,
    const half* __restrict__ v_scale,
    float* __restrict__ part_o,          // [M, n_q, 1, 128]
    float* __restrict__ part_ml,         // [M, n_q, 1, 2]
    const int32_t* __restrict__ pos_ptr,
    int M,
    int n_q,
    int n_kv,
    int ring_cap,
    int swa_window,
    int is_sliding,
    float scale
) {
    int kvh = blockIdx.x;
    // Longest-tiles-first scheduling (Basalt): process later causal tokens first to prevent tail imbalance!
    int pair_idx = (gridDim.y - 1) - blockIdx.y;
    int t0 = pair_idx * 2;
    int t1 = t0 + 1;
    bool has1 = (t1 < M);
    int q_base = kvh * 16;

    int base_pos = pos_ptr[0];
    int pos0 = base_pos + t0;
    int pos1 = has1 ? (base_pos + t1) : pos0;
    int k_start = is_sliding ? max(0, pos0 - swa_window + 1) : 0;
    int k_end = pos1 + 1;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;

    // Keep K and V in row order. Transpose V in the tensor-core load.
    __shared__ __align__(16) half s_K[32][136];
    __shared__ __align__(16) half s_V[32][136];
    __shared__ float s_ksc[32];

    // With the sliding window plus one extra query, the tile can wrap only once.
    // Load V while computing QK and fetch the next K during softmax and PV.
    int ring_start = is_sliding ? k_start % ring_cap : 0;
    auto issue = [&](int p0, bool key) {
        const half* src = static_cast<const half*>(key ? k_cache : v_cache);
        #pragma unroll
        for (int wave = 0; wave < 8; ++wave) {
            int tl = wave * 4 + (threadIdx.x >> 4);
            int d0 = (threadIdx.x & 15) * 8;
            int slot = ring_start + (p0 - k_start) + tl;
            if (slot >= ring_cap) slot -= ring_cap;
            int off = (slot * n_kv + kvh) * 128 + d0;
            half* dst = key ? s_K[tl] : s_V[tl];
            cp_async_16_ca(dst + d0, src + off, p0 + tl < k_end);
        }
        cp_async_commit();
    };

    // Prefetch the next global INT8 tile before computing on this one.
    GlobalKvTile<4> tile;
    if (is_sliding) issue(k_start, true);
    else tile.fetch(k_start, k_end, n_kv, kvh, k_cache, v_cache, k_scale, v_scale);

    // One query per warp. Keep Q and the softmax state local throughout.
    const int tt = wid == 0 ? t0 : t1;
    const int pos = wid == 0 ? pos0 : pos1;
    int lo = is_sliding ? max(0, pos - swa_window + 1) : 0;
    uint32_t qa[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = ((size_t)(has1 ? tt : t0) * n_q + q_base + gid + 8*(u & 1)) * 128
                      + ks*16 + 8*(u >> 1) + 2*tid;
            half2 h = __floats2half2_rn(bf16_to_f32(q[idx]), bf16_to_f32(q[idx + 1]));
            qa[ks][u] = *reinterpret_cast<uint32_t*>(&h);
        }
    }
    float o[16][4] = {};
    float rm[2] = {-1e30f,-1e30f};
    float rl[2] = {};
    for (int p0 = k_start; p0 < k_end; p0 += 32) {
        if (is_sliding) {
            issue(p0, false);
            cp_async_wait<1>();
        } else {
            tile.decode(s_K, s_V, s_ksc);
            if (p0 + 32 < k_end) tile.fetch(p0 + 32, k_end, n_kv, kvh, k_cache, v_cache, k_scale, v_scale);
        }
        __syncthreads();

        float score[4][4] = {};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t b0, b1;
                uint32_t sm = __cvta_generic_to_shared(&s_K[c*8 + (lane & 7)][ks*16 + (lane & 8)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(sm) : "memory");
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(score[c][0]), "+f"(score[c][1]), "+f"(score[c][2]), "+f"(score[c][3])
                    : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
        if (is_sliding) {
            if (p0 + 32 < k_end) issue(p0 + 32, true);
            else cp_async_commit();
        }

        uint32_t pa[2][4];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            float s[4][2];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int col = 8*c + 2*tid + j;
                    float sc = is_sliding ? scale : scale * s_ksc[col];
                    s[c][j] = score[c][2*u+j] * sc;
                }
            }
            if (p0 < lo || p0 + 31 > pos) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        int key = p0 + 8*c + 2*tid + j;
                        if (key < lo || key > pos) s[c][j] = -1e30f;
                    }
                }
            }
            // Match the full-warp reduction order: columns XOR 16, 8, 4, 2, 1.
            float mx[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float v = fmaxf(fmaxf(s[0][j],s[2][j]), fmaxf(s[1][j],s[3][j]));
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
                mx[j] = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
            }
            float nm = fmaxf(rm[u], fmaxf(mx[0],mx[1]));
            float alpha = rm[u] > -1e29f ? __expf(rm[u] - nm) : 0.f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    s[c][j] = s[c][j] > -1e29f ? __expf(s[c][j] - nm) : 0.f;
                half2 h = __floats2half2_rn(s[c][0], s[c][1]);
                pa[c>>1][2*(c&1)+u] = *reinterpret_cast<uint32_t*>(&h);
            }
            float sum[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float v = (s[0][j] + s[2][j]) + (s[1][j] + s[3][j]);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                sum[j] = v + __shfl_xor_sync(0xffffffffu, v, 1);
            }
            rl[u] = rl[u] * alpha + (sum[0] + sum[1]);
            rm[u] = nm;
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][2*u] *= alpha;
                o[n][2*u+1] *= alpha;
            }
        }

        if (is_sliding) cp_async_wait<1>();
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                uint32_t b0, b1;
                uint32_t sm = __cvta_generic_to_shared(&s_V[ks*16 + (lane & 15)][n*8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(sm) : "memory");
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(o[n][0]), "+f"(o[n][1]), "+f"(o[n][2]), "+f"(o[n][3])
                    : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }
    if (is_sliding) cp_async_wait<0>();
    // The second warp still helped load tiles for an odd final query.
    if (tt >= M) return;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        size_t row = (size_t)tt * n_q + q_base + gid + 8*u;
        if (tid == 0) {
            part_ml[row*2] = rm[u];
            part_ml[row*2+1] = rl[u];
        }
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            part_o[row*128 + 8*n + 2*tid] = o[n][2*u];
            part_o[row*128 + 8*n + 2*tid + 1] = o[n][2*u+1];
        }
    }
}

// Wave-8: 4-Token-Per-CTA Split-KV + Tree-Mask SM86 FP16 Tensor Core GQA-16 FlashAttention!
// Processes 4 tokens (4 warps x 16 Q heads = 64 Q heads) per CTA sharing K/V tiles in SMEM:
// 4x fewer KV reads than stage1 for M=16/32/64 verify & tree, 2x fewer than prefill2 for M=64..512!
// Grid: (n_kv, ceil(M / 4), n_splits), Block: 128 (4 warps)
template<bool BATCH2>
__device__ __forceinline__ void attn_gqa16_tc_tree4_impl(
    const uint16_t* __restrict__ q,          // [M, n_q, 128] BF16
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const half* __restrict__ k_scale,
    const half* __restrict__ v_scale,
    float* __restrict__ part_o,              // [M, n_q, n_splits, 128]
    float* __restrict__ part_ml,             // [M, n_q, n_splits, 2]
    const int32_t* __restrict__ pos_ptr,
    const int32_t* __restrict__ tree_pos_off,// optional [M<=64] depths (nullptr => linear)
    const uint64_t* __restrict__ tree_mask,  // optional [M<=64] ancestor bitmasks (nullptr => causal)
    int M,
    int n_q,
    int n_kv,
    int ring_cap,
    int swa_window,
    int is_sliding,
    float scale,
    uint64_t swa_slot_bytes,
    uint64_t glob_slot_bytes,
    uint64_t sc_slot_elems
) {
    int kvh = blockIdx.x;
    // Longest-tiles-first scheduling: later tokens have larger k_end = base_pos + t + 1.
    int blk_m = (gridDim.y - 1) - blockIdx.y;
    int t_base = blk_m * 4;
    int s = blockIdx.z;
    int n_splits = gridDim.z;
    int q_base = kvh * 16;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;

    int seq = BATCH2 ? (t_base >> 4) : 0;
    int base_pos = pos_ptr[seq];
    int t_last = min(t_base + 3, M - 1);
    int lt_base = BATCH2 ? (t_base & 15) : t_base;
    int lt_last = BATCH2 ? (t_last & 15) : t_last;
    int cta_k_start = 0;
    if (is_sliding) {
        int min_depth = tree_pos_off ? tree_pos_off[t_base] : lt_base;
        if (tree_pos_off) {
            #pragma unroll
            for (int j = 1; j < 4; j++) {
                int tj = min(t_base + j, M - 1);
                min_depth = min(min_depth, tree_pos_off[tj]);
            }
        }
        cta_k_start = max(0, base_pos + min_depth - swa_window + 1);
    }
    int cta_k_end = base_pos + lt_last + 1;
    int cta_k_len = cta_k_end - cta_k_start;

    int per_split = (cta_k_len + n_splits - 1) / n_splits;
    int lo = cta_k_start + s * per_split;
    int hi = min(cta_k_end, lo + per_split);

    int tt = t_base + wid;
    bool has_t = (tt < M);

    if (lo >= hi) {
        if (has_t) {
            for (int qh = 0; qh < 16; qh++) {
                int h = q_base + qh;
                size_t ml_off = (((size_t)tt * n_q + h) * n_splits + s) * 2;
                size_t o_off = (((size_t)tt * n_q + h) * n_splits + s) * 128;
                if (lane == 0) {
                    part_ml[ml_off] = -1e30f;
                    part_ml[ml_off + 1] = 0.0f;
                }
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    part_o[o_off + j * 32 + lane] = 0.0f;
                }
            }
        }
        return;
    }

    if constexpr (BATCH2) {
        int kv_slot = pos_ptr[4 + seq];
        if (kv_slot > 0) {
            if (is_sliding) {
                k_cache = reinterpret_cast<const uint8_t*>(k_cache) + (size_t)kv_slot * swa_slot_bytes;
                v_cache = reinterpret_cast<const uint8_t*>(v_cache) + (size_t)kv_slot * swa_slot_bytes;
            } else {
                k_cache = reinterpret_cast<const uint8_t*>(k_cache) + (size_t)kv_slot * glob_slot_bytes;
                v_cache = reinterpret_cast<const uint8_t*>(v_cache) + (size_t)kv_slot * glob_slot_bytes;
                k_scale += (size_t)kv_slot * sc_slot_elems;
                v_scale += (size_t)kv_slot * sc_slot_elems;
            }
        }
    }

    int tt_safe = has_t ? tt : t_last;
    int lt_safe = BATCH2 ? (tt_safe & 15) : tt_safe;
    int my_depth = tree_pos_off ? tree_pos_off[tt_safe] : lt_safe;
    int my_cur_pos = base_pos + my_depth;
    int my_k_start = is_sliding ? max(0, my_cur_pos - swa_window + 1) : 0;
    int my_k_end = base_pos + lt_safe + 1;
    uint64_t my_tmask = tree_mask ? tree_mask[tt_safe] : ~0ULL;

    __shared__ __align__(16) half s_K[32][136];
    __shared__ __align__(16) half s_V[32][136];
    __shared__ float s_ksc[32];

    int ring_start = is_sliding ? lo % ring_cap : 0;
    auto issue = [&](int p0, bool key) {
        const half* src = static_cast<const half*>(key ? k_cache : v_cache);
        #pragma unroll
        for (int wave = 0; wave < 4; ++wave) {
            int tl = wave * 8 + (threadIdx.x >> 4);
            int d0 = (threadIdx.x & 15) * 8;
            int slot = ring_start + (p0 - lo) + tl;
            if (slot >= ring_cap) slot -= ring_cap;
            int off = (slot * n_kv + kvh) * 128 + d0;
            half* dst = key ? s_K[tl] : s_V[tl];
            cp_async_16_ca(dst + d0, src + off, p0 + tl < hi);
        }
        cp_async_commit();
    };

    GlobalKvTile<2> tile;
    if (is_sliding) issue(lo, true);
    else tile.fetch(lo, hi, n_kv, kvh, k_cache, v_cache, k_scale, v_scale);

    uint32_t qa[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = ((size_t)tt_safe * n_q + q_base + gid + 8 * (u & 1)) * 128
                      + ks * 16 + 8 * (u >> 1) + 2 * tid;
            half2 h = __floats2half2_rn(bf16_to_f32(q[idx]), bf16_to_f32(q[idx + 1]));
            qa[ks][u] = *reinterpret_cast<uint32_t*>(&h);
        }
    }
    float o[16][4] = {};
    float rm[2] = {-1e30f, -1e30f};
    float rl[2] = {};
    int my_hi = min(hi, my_k_end);

    for (int p0 = lo; p0 < hi; p0 += 32) {
        if (is_sliding) {
            issue(p0, false);
            cp_async_wait<1>();
        } else {
            tile.decode(s_K, s_V, s_ksc);
            if (p0 + 32 < hi) tile.fetch(p0 + 32, hi, n_kv, kvh, k_cache, v_cache, k_scale, v_scale);
        }
        __syncthreads();

        float score[4][4] = {};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t b0, b1;
                uint32_t sm = __cvta_generic_to_shared(&s_K[c * 8 + (lane & 7)][ks * 16 + (lane & 8)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(sm) : "memory");
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(score[c][0]), "+f"(score[c][1]), "+f"(score[c][2]), "+f"(score[c][3])
                    : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
        if (is_sliding) {
            if (p0 + 32 < hi) issue(p0 + 32, true);
            else cp_async_commit();
        }

        bool need_mask = (p0 < my_k_start) || (p0 + 32 > my_hi) || (tree_mask && p0 + 32 > base_pos);
        uint32_t pa[2][4];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            float s_loc[4][2];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int col = 8 * c + 2 * tid + j;
                    float sc = is_sliding ? scale : scale * s_ksc[col];
                    s_loc[c][j] = score[c][2 * u + j] * sc;
                }
            }
            if (need_mask) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        int key = p0 + 8 * c + 2 * tid + j;
                        bool ok = (key >= my_k_start) && (key < my_hi);
                        if (ok && tree_mask && key >= base_pos) {
                            int jj = key - base_pos;
                            constexpr int MAX_BIT = BATCH2 ? 16 : 64;
                            ok = (jj < MAX_BIT) && (((my_tmask >> jj) & 1ULL) != 0ULL);
                        }
                        if (!ok) s_loc[c][j] = -1e30f;
                    }
                }
            }
            float mx[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float v = fmaxf(fmaxf(s_loc[0][j], s_loc[2][j]), fmaxf(s_loc[1][j], s_loc[3][j]));
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
                mx[j] = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
            }
            float nm = fmaxf(rm[u], fmaxf(mx[0], mx[1]));
            float alpha = rm[u] > -1e29f ? __expf(rm[u] - nm) : 0.f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    s_loc[c][j] = s_loc[c][j] > -1e29f ? __expf(s_loc[c][j] - nm) : 0.f;
                half2 h = __floats2half2_rn(s_loc[c][0], s_loc[c][1]);
                pa[c >> 1][2 * (c & 1) + u] = *reinterpret_cast<uint32_t*>(&h);
            }
            float sum[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float v = (s_loc[0][j] + s_loc[2][j]) + (s_loc[1][j] + s_loc[3][j]);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                sum[j] = v + __shfl_xor_sync(0xffffffffu, v, 1);
            }
            rl[u] = rl[u] * alpha + (sum[0] + sum[1]);
            rm[u] = nm;
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][2 * u] *= alpha;
                o[n][2 * u + 1] *= alpha;
            }
        }

        if (is_sliding) cp_async_wait<1>();
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                uint32_t b0, b1;
                uint32_t sm = __cvta_generic_to_shared(&s_V[ks * 16 + (lane & 15)][n * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(sm) : "memory");
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(o[n][0]), "+f"(o[n][1]), "+f"(o[n][2]), "+f"(o[n][3])
                    : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }
    if (is_sliding) cp_async_wait<0>();
    if (!has_t) return;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        size_t base_ml = ((size_t)tt * n_q + (q_base + gid + 8 * u)) * n_splits + s;
        if (tid == 0) {
            part_ml[base_ml * 2] = rm[u];
            part_ml[base_ml * 2 + 1] = rl[u];
        }
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            part_o[base_ml * 128 + 8 * n + 2 * tid] = o[n][2 * u];
            part_o[base_ml * 128 + 8 * n + 2 * tid + 1] = o[n][2 * u + 1];
        }
    }
}

extern "C" __global__ void attn_gqa16_tc_tree4(
    const uint16_t* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const half* __restrict__ k_scale,
    const half* __restrict__ v_scale,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const int32_t* __restrict__ pos_ptr,
    const int32_t* __restrict__ tree_pos_off,
    const uint64_t* __restrict__ tree_mask,
    int M,
    int n_q,
    int n_kv,
    int ring_cap,
    int swa_window,
    int is_sliding,
    float scale
) {
    attn_gqa16_tc_tree4_impl<false>(
        q, k_cache, v_cache, k_scale, v_scale, part_o, part_ml,
        pos_ptr, tree_pos_off, tree_mask, M, n_q, n_kv, ring_cap,
        swa_window, is_sliding, scale, 0, 0, 0
    );
}

extern "C" __global__ void attn_gqa16_tc_tree4_b2(
    const uint16_t* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const half* __restrict__ k_scale,
    const half* __restrict__ v_scale,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const int32_t* __restrict__ pos_ptr,
    const int32_t* __restrict__ tree_pos_off,
    const uint64_t* __restrict__ tree_mask,
    int M,
    int n_q,
    int n_kv,
    int ring_cap,
    int swa_window,
    int is_sliding,
    float scale,
    uint64_t swa_slot_bytes,
    uint64_t glob_slot_bytes,
    uint64_t sc_slot_elems
) {
    attn_gqa16_tc_tree4_impl<true>(
        q, k_cache, v_cache, k_scale, v_scale, part_o, part_ml,
        pos_ptr, tree_pos_off, tree_mask, M, n_q, n_kv, ring_cap,
        swa_window, is_sliding, scale, swa_slot_bytes, glob_slot_bytes, sc_slot_elems
    );
}

// Compact Verify-16 Tree accepted path KV entries in-place:
// For i = 1..path_len-1, copies slot (base_pos + path[i]) -> (base_pos + i).
// Safe in-place because topological tree order guarantees path[i] >= i!
// Grid: (n_kv, 1, 1), Block: 128
extern "C" __global__ void compact_tree_kv(
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    const int32_t* __restrict__ path_nodes, // [path_len] in ascending depth order
    int base_pos,
    int path_len,
    int n_kv,
    int ring_cap,
    int is_sliding
) {
    int kvh = blockIdx.x;
    int d = threadIdx.x;
    for (int i = 1; i < path_len; i++) {
        int src_idx = path_nodes[i];
        if (src_idx == i) continue;
        int src_pos = base_pos + src_idx;
        int dst_pos = base_pos + i;
        if (is_sliding) {
            int s_slot = src_pos % ring_cap;
            int d_slot = dst_pos % ring_cap;
            size_t s_off = ((size_t)s_slot * n_kv + kvh) * 128 + d;
            size_t d_off = ((size_t)d_slot * n_kv + kvh) * 128 + d;
            reinterpret_cast<uint16_t*>(k_cache)[d_off] = reinterpret_cast<const uint16_t*>(k_cache)[s_off];
            reinterpret_cast<uint16_t*>(v_cache)[d_off] = reinterpret_cast<const uint16_t*>(v_cache)[s_off];
        } else {
            size_t s_sc = (size_t)src_pos * n_kv + kvh;
            size_t d_sc = (size_t)dst_pos * n_kv + kvh;
            size_t s_off = s_sc * 128 + d;
            size_t d_off = d_sc * 128 + d;
            reinterpret_cast<int8_t*>(k_cache)[d_off] = reinterpret_cast<const int8_t*>(k_cache)[s_off];
            reinterpret_cast<int8_t*>(v_cache)[d_off] = reinterpret_cast<const int8_t*>(v_cache)[s_off];
            if (d == 0) {
                k_scale[d_sc] = k_scale[s_sc];
                v_scale[d_sc] = v_scale[s_sc];
            }
        }
    }
}
