//! Weight loader & offline SM86 repacker for `Muse-Glimmer-1.5-30B` `.mgx` files.
//!
//! Repacks Meta's `FRAC_Q4_G256` tensors ONCE in parallel on CPU:
//!   - Meta byte `j`: `q[2j] | (q[2j+1] << 4)`
//!   - Repacked u32 `w`: low nibbles = `[q0,q1,q2,q3]`, high nibbles = `[q4,q5,q6,q7]`
//!     so `w & 0x0F0F0F0F` and `(w>>4) & 0x0F0F0F0F` feed directly into SM86 `__dp4a`
//!     AND `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` with ZERO shuffles!
//!   - Scales + offsets interleaved as `half2` (`u32`: low 16 = scale f16, high 16 = offset f16).
//!
//! Slices cleanly for TP=2 on exact group-256 boundaries (zero padding, zero rescaling!):
//!   - Fused `qkvg_proj`: `[Q/tp + KV/tp + KV/tp + Q/tp, H]`
//!   - Row-parallel `o_proj`: `[H, Q/tp]`
//!   - Fused `mlp_gu_proj`: `[2 * I/tp, H]`
//!   - Row-parallel `mlp_down_proj`: `[H, I/tp]`
//!   - Vocab-sharded `lm_head`: `[V/tp, H]`

use anyhow::{bail, Result};
use mgx_core::{DType, GgufFile, MgxFile, MuseGlimmerConfig};
use rayon::prelude::*;

use crate::gpu::{Arg, Buf, Gpu};

pub const Q2_SCREEN_CTAS: usize = 328;

pub struct Fq4Matrix {
    pub qw: Buf,        // [n, k/8] u32
    pub sc_off: Buf,    // [n, k/256] half2 (u32) — row-major for M<=4 GEMV
    pub sc_off_gm: Buf, // [k/256, n] half2 (u32) — group-major 16B-coalesced for MMA GEMM cp.async!
    pub n: usize,
    pub k: usize,
}

impl Fq4Matrix {
    pub fn vram_bytes(&self) -> usize {
        self.qw.bytes + self.sc_off.bytes + self.sc_off_gm.bytes
    }
}

pub struct Nvfp4Matrix {
    pub w_u8: Buf,        // [n, k/2] u8 interleaved E2M1
    pub w_sf_tm: Buf,     // [k/256, n, 16] u8 K-tile-major 16B-coalesced (used by BOTH MMA and M<=4 GEMV!)
    pub tile_gscale: Buf, // [ceil(n/16)] f32 global tensor scales (1 per 16-row warp tile)
    pub n: usize,
    pub k: usize,
}

impl Nvfp4Matrix {
    pub fn vram_bytes(&self) -> usize {
        self.w_u8.bytes + self.w_sf_tm.bytes + self.tile_gscale.bytes
    }
}

pub fn ggml_sb256_bytes_rust(ggml_type: u32) -> usize {
    let (_, info) = mgx_core::gguf::ggml_type_info(ggml_type);
    let (blk_elems, blk_bytes) = info.expect("valid ggml_type");
    (256 / blk_elems) * blk_bytes
}

pub struct GgufSegment {
    pub data: Buf,
    pub n: usize,
    pub k: usize,
    pub row_off: usize,
    pub ggml_type: u32,
}

pub struct GgufMatrix {
    pub segs: Vec<GgufSegment>,
    pub n: usize,
    pub k: usize,
}

impl GgufMatrix {
    pub fn vram_bytes(&self) -> usize {
        self.segs.iter().map(|s| s.data.bytes).sum()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightKind {
    Fq4,
    Nvfp4,
    Gguf,
}

pub enum QuantMatrix {
    Fq4(Fq4Matrix),
    Nvfp4(Nvfp4Matrix),
    Gguf(GgufMatrix),
}

impl QuantMatrix {
    #[inline]
    pub fn n(&self) -> usize {
        match self {
            Self::Fq4(m) => m.n,
            Self::Nvfp4(m) => m.n,
            Self::Gguf(m) => m.n,
        }
    }

    #[inline]
    pub fn k(&self) -> usize {
        match self {
            Self::Fq4(m) => m.k,
            Self::Nvfp4(m) => m.k,
            Self::Gguf(m) => m.k,
        }
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Fq4(m) => m.vram_bytes(),
            Self::Nvfp4(m) => m.vram_bytes(),
            Self::Gguf(m) => m.vram_bytes(),
        }
    }

    #[inline]
    pub fn is_nvfp4(&self) -> bool {
        matches!(self, Self::Nvfp4(_))
    }

    #[inline]
    pub fn is_gguf(&self) -> bool {
        matches!(self, Self::Gguf(_))
    }

    #[inline]
    pub fn as_fq4(&self) -> &Fq4Matrix {
        match self {
            Self::Fq4(m) => m,
            _ => panic!("expected Fq4Matrix"),
        }
    }

    #[inline]
    pub fn as_nvfp4(&self) -> &Nvfp4Matrix {
        match self {
            Self::Nvfp4(m) => m,
            _ => panic!("expected Nvfp4Matrix"),
        }
    }

    #[inline]
    pub fn as_gguf(&self) -> &GgufMatrix {
        match self {
            Self::Gguf(m) => m,
            _ => panic!("expected GgufMatrix"),
        }
    }
}

pub struct Q2LmHead {
    pub data: Buf,  // [n_tiles, k/64, 32] uint4
    pub scale: Buf, // [n_tiles, k/64, 32] half2
    pub n: usize,
    pub k: usize,
}

impl Q2LmHead {
    pub fn pack_from_fq4(gpu: &Gpu, fq: &Fq4Matrix) -> Result<Self> {
        let n_tiles = fq.n.div_ceil(32);
        let nw4 = fq.k / 64;
        let data_bytes = n_tiles * nw4 * 32 * 16;
        let scale_bytes = n_tiles * nw4 * 32 * 4;
        let data = gpu.alloc(data_bytes)?;
        let scale = gpu.alloc(scale_bytes)?;
        let k_pack = gpu.kernel("q2_pack_fq4_to_q2")?;
        gpu.launch(
            k_pack,
            (n_tiles as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(fq.qw.ptr),
                Arg::P(fq.sc_off.ptr),
                Arg::P(data.ptr),
                Arg::P(scale.ptr),
                Arg::I(fq.n as i32),
                Arg::I(fq.k as i32),
            ],
        )?;
        gpu.sync()?;
        Ok(Self {
            data,
            scale,
            n: fq.n,
            k: fq.k,
        })
    }

    pub fn pack_from_nvfp4(gpu: &Gpu, nv: &Nvfp4Matrix) -> Result<Self> {
        let n_tiles = nv.n.div_ceil(32);
        let nw4 = nv.k / 64;
        let data_bytes = n_tiles * nw4 * 32 * 16;
        let scale_bytes = n_tiles * nw4 * 32 * 4;
        let data = gpu.alloc(data_bytes)?;
        let scale = gpu.alloc(scale_bytes)?;
        let k_pack = gpu.kernel("q2_pack_nvfp4_to_q2")?;
        gpu.launch(
            k_pack,
            (n_tiles as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(nv.w_u8.ptr),
                Arg::P(nv.w_sf_tm.ptr),
                Arg::P(nv.tile_gscale.ptr),
                Arg::P(data.ptr),
                Arg::P(scale.ptr),
                Arg::I(nv.n as i32),
                Arg::I(nv.k as i32),
            ],
        )?;
        gpu.sync()?;
        Ok(Self {
            data,
            scale,
            n: nv.n,
            k: nv.k,
        })
    }
}

pub struct LayerWeights {
    pub input_norm: Buf,     // [H] f32 (pre-offset 1+w)
    pub post_attn_norm: Buf, // [H] f32 (pre-offset 1+w)
    pub pre_ffn_norm: Buf,   // [H] f32 (pre-offset 1+w)
    pub post_ffn_norm: Buf,  // [H] f32 (pre-offset 1+w)
    pub qkvg: QuantMatrix,   // fused [Q_local + 2*KV_local + Q_local, H]
    pub o_proj: QuantMatrix, // [H, Q_local]
    pub mlp_gu: QuantMatrix, // fused [2 * I_local, H]
    pub mlp_dn: QuantMatrix, // [H, I_local]
}

pub struct PeerLayerWeights {
    pub qkvg: QuantMatrix,
    pub o_proj: QuantMatrix,
    pub mlp_gu: QuantMatrix,
    pub mlp_dn: QuantMatrix,
}

pub struct RankWeights {
    pub rank: usize,
    pub tp_size: usize,
    pub kind: WeightKind,
    pub is_nvfp4: bool,
    pub layers: Vec<LayerWeights>,
    /// Wave-5B Hybrid PP=2 Prefill complement-half weights:
    /// rank 0 holds rank-1 slices for layers `0..pp_split`;
    /// rank 1 holds rank-0 slices for layers `pp_split..n_layers`.
    pub pp_split: usize,
    pub pp_peer: Vec<PeerLayerWeights>,
    pub final_norm: Buf, // [H] f32 (plain scale)
    pub lm_head: QuantMatrix,
    pub q2_head: Option<Q2LmHead>,
    pub vocab_offset: usize,
    pub vram_bytes: usize,
}

/// Repack a contiguous slice of rows `[row_start..row_end)` and columns `[col_start..col_end)`
/// (both col_start and col_end must be multiples of 256!) from Meta's FRAC_Q4_G256 tensor.
pub(crate) fn repack_fq4_slice(
    mgx: &MgxFile,
    name: &str,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
) -> Result<(Vec<u32>, Vec<u32>)> {
    let (meta, raw) = mgx.tensor(name)?;
    if meta.dtype != DType::FracQ4G256 {
        bail!("{name}: expected FRAC_Q4_G256, got {:?}", meta.dtype);
    }
    let full_n = meta.shape[0];
    let full_k = meta.shape[1];
    assert!(row_start + row_count <= full_n);
    assert!(col_start + col_count <= full_k);
    assert!(col_start % 256 == 0 && col_count % 256 == 0);

    let sc_off_b = meta.meta_u64("sc_off")? as usize;
    let off_off_b = meta.meta_u64("off_off")? as usize;
    let full_groups = full_k / 256;
    let g_start = col_start / 256;
    let g_count = col_count / 256;
    let k_words = col_count / 8;

    let qw_src = &raw[..full_n * (full_k / 2)];
    let sc_src = bytemuck::cast_slice::<u8, u16>(&raw[sc_off_b..sc_off_b + full_n * full_groups * 2]);
    let of_src = bytemuck::cast_slice::<u8, u16>(&raw[off_off_b..off_off_b + full_n * full_groups * 2]);

    let mut qw_out = vec![0u32; row_count * k_words];
    let mut so_out = vec![0u32; row_count * g_count];

    qw_out
        .par_chunks_mut(k_words)
        .zip(so_out.par_chunks_mut(g_count))
        .enumerate()
        .for_each(|(r_rel, (w_dst, so_dst))| {
            let r = row_start + r_rel;
            let row_bytes = &qw_src[r * (full_k / 2) + col_start / 2..r * (full_k / 2) + (col_start + col_count) / 2];
            // Every 4 input bytes = 8 consecutive nibbles (q0..q7):
            //   b0 = q0 | (q1<<4), b1 = q2 | (q3<<4), b2 = q4 | (q5<<4), b3 = q6 | (q7<<4)
            // Target u32:
            //   byte 0 = q0 | (q4<<4), byte 1 = q1 | (q5<<4), byte 2 = q2 | (q6<<4), byte 3 = q3 | (q7<<4)
            for w in 0..k_words {
                let b0 = row_bytes[w * 4];
                let b1 = row_bytes[w * 4 + 1];
                let b2 = row_bytes[w * 4 + 2];
                let b3 = row_bytes[w * 4 + 3];
                let q0 = b0 & 0x0F;
                let q1 = b0 >> 4;
                let q2 = b1 & 0x0F;
                let q3 = b1 >> 4;
                let q4 = b2 & 0x0F;
                let q5 = b2 >> 4;
                let q6 = b3 & 0x0F;
                let q7 = b3 >> 4;
                let o0 = (q0 | (q4 << 4)) as u32;
                let o1 = (q1 | (q5 << 4)) as u32;
                let o2 = (q2 | (q6 << 4)) as u32;
                let o3 = (q3 | (q7 << 4)) as u32;
                w_dst[w] = o0 | (o1 << 8) | (o2 << 16) | (o3 << 24);
            }
            let s_row = &sc_src[r * full_groups + g_start..r * full_groups + g_start + g_count];
            let o_row = &of_src[r * full_groups + g_start..r * full_groups + g_start + g_count];
            for g in 0..g_count {
                so_dst[g] = (s_row[g] as u32) | ((o_row[g] as u32) << 16);
            }
        });

    Ok((qw_out, so_out))
}

pub(crate) fn upload_fq4(gpu: &Gpu, qw: &[u32], so: &[u32], n: usize, k: usize) -> Result<Fq4Matrix> {
    let n_groups = k / 256;
    let mut so_gm = vec![0u32; n_groups * n];
    so_gm.par_chunks_mut(n).enumerate().for_each(|(g, dst)| {
        for r in 0..n {
            dst[r] = so[r * n_groups + g];
        }
    });
    let b_qw = gpu.upload(qw)?;
    let b_so = gpu.upload(so)?;
    let b_so_gm = gpu.upload(&so_gm)?;
    Ok(Fq4Matrix {
        qw: b_qw,
        sc_off: b_so,
        sc_off_gm: b_so_gm,
        n,
        k,
    })
}

pub(crate) fn load_f32_buf(gpu: &Gpu, mgx: &MgxFile, name: &str) -> Result<Buf> {
    let (meta, raw) = mgx.tensor(name)?;
    if meta.dtype != DType::F32 {
        bail!("{name}: expected F32, got {:?}", meta.dtype);
    }
    gpu.upload(raw)
}

/// Quantize a BF16 `[n, k]` weight matrix (`k % 256 == 0`) on CPU into exact `FRAC_Q4_G256` layout
/// for fast Tensor-Core W4A8 execution (4x smaller VRAM & bandwidth vs BF16 cuBLAS!).
pub(crate) fn quantize_bf16_to_fq4(gpu: &Gpu, raw_bf16: &[u8], n: usize, k: usize) -> Result<Fq4Matrix> {
    assert!(k % 256 == 0);
    let src = bytemuck::cast_slice::<u8, u16>(raw_bf16);
    assert_eq!(src.len(), n * k);
    let n_groups = k / 256;
    let k_words = k / 8;
    let mut qw_out = vec![0u32; n * k_words];
    let mut so_out = vec![0u32; n * n_groups];

    qw_out
        .par_chunks_mut(k_words)
        .zip(so_out.par_chunks_mut(n_groups))
        .enumerate()
        .for_each(|(r, (w_dst, so_dst))| {
            let row = &src[r * k..(r + 1) * k];
            for g in 0..n_groups {
                let g_base = g * 256;
                let mut mn = f32::INFINITY;
                let mut mx = f32::NEG_INFINITY;
                let mut vals = [0.0f32; 256];
                for i in 0..256 {
                    let v = half::bf16::from_bits(row[g_base + i]).to_f32();
                    vals[i] = v;
                    if v < mn { mn = v; }
                    if v > mx { mx = v; }
                }
                let span = (mx - mn).max(1e-12);
                let sc_h = half::f16::from_f32(span / 15.0);
                let sc_f = sc_h.to_f32().max(1e-12);
                let off_h = half::f16::from_f32(mn / sc_f);
                let off_f = off_h.to_f32();
                so_dst[g] = (sc_h.to_bits() as u32) | ((off_h.to_bits() as u32) << 16);

                let inv_sc = 1.0 / sc_f;
                let mut qs = [0u8; 256];
                for i in 0..256 {
                    qs[i] = ((vals[i] * inv_sc - off_f).round() as i32).clamp(0, 15) as u8;
                }
                for w in 0..32 {
                    let b = w * 8;
                    let o0 = (qs[b] | (qs[b + 4] << 4)) as u32;
                    let o1 = (qs[b + 1] | (qs[b + 5] << 4)) as u32;
                    let o2 = (qs[b + 2] | (qs[b + 6] << 4)) as u32;
                    let o3 = (qs[b + 3] | (qs[b + 7] << 4)) as u32;
                    w_dst[g * 32 + w] = o0 | (o1 << 8) | (o2 << 16) | (o3 << 24);
                }
            }
        });

    upload_fq4(gpu, &qw_out, &so_out, n, k)
}

/// Repack a contiguous slice `[row_start..row_start+row_count, col_start..col_start+col_count]`
/// from a GGML `NVFP4 (type=40)` tensor (`64 elems = 36B: 4B UE4M3 scales + 32B split-8 E2M1`)
/// into native NVIDIA Blackwell `sm_120a` interleaved E2M1 `w_u8[N, K/2]` + `w_sf[N, K/16]`.
/// When `unpermute_head_dim > 0` (e.g. `128` for Target `attn_q`/`attn_k`), un-permutes GGUF
/// interleaved RoPE rows `[2d, 2d+1]` back to NeoX half-split `[d, d + head_dim/2]` at load time!
#[allow(clippy::too_many_arguments)]
pub(crate) fn repack_nvfp4_slice(
    gf: &GgufFile,
    name: &str,
    scale_name: &str,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
    unpermute_head_dim: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32)> {
    let (meta, raw) = gf.tensor(name)?;
    if meta.ggml_type != 40 || meta.dims.len() != 2 {
        bail!("{name}: expected NVFP4(40) 2D, got type={} dims={:?}", meta.ggml_type, meta.dims);
    }
    let full_k = meta.dims[0];
    let full_n = meta.dims[1];
    assert!(row_start + row_count <= full_n, "{name}: rows {}+{} > {full_n}", row_start, row_count);
    assert!(col_start + col_count <= full_k, "{name}: cols {}+{} > {full_k}", col_start, col_count);
    assert!(col_start % 64 == 0 && col_count % 64 == 0);

    let gsc = gf.tensor_f32_scalar(scale_name)?;
    let full_blks = full_k / 64;
    let blk_start = col_start / 64;
    let blk_count = col_count / 64;
    let row_bytes_out = col_count / 2;
    let row_sf_out = col_count / 16;

    let mut w_u8 = vec![0u8; row_count * row_bytes_out];
    let mut w_sf = vec![0u8; row_count * row_sf_out];

    w_u8.par_chunks_mut(row_bytes_out)
        .zip(w_sf.par_chunks_mut(row_sf_out))
        .enumerate()
        .for_each(|(r_rel, (w_dst, sf_dst))| {
            let r_neox = row_start + r_rel;
            let r = if unpermute_head_dim > 0 {
                let half_d = unpermute_head_dim / 2;
                let h = r_neox / unpermute_head_dim;
                let d = r_neox % unpermute_head_dim;
                h * unpermute_head_dim + if d < half_d { 2 * d } else { 2 * (d - half_d) + 1 }
            } else {
                r_neox
            };
            let src_blk0 = r * full_blks + blk_start;
            for bi in 0..blk_count {
                let blk = &raw[(src_blk0 + bi) * 36..(src_blk0 + bi + 1) * 36];
                sf_dst[bi * 4..bi * 4 + 4].copy_from_slice(&blk[0..4]);
                let qs = &blk[4..36];
                for sb in 0..4 {
                    let b = &qs[sb * 8..sb * 8 + 8];
                    let o = &mut w_dst[bi * 32 + sb * 8..bi * 32 + sb * 8 + 8];
                    // GGML split-8 (lo=0..7, hi=8..15) -> Blackwell interleaved E2M1 (2k, 2k+1)
                    o[0] = (b[0] & 0x0F) | ((b[1] & 0x0F) << 4);
                    o[1] = (b[2] & 0x0F) | ((b[3] & 0x0F) << 4);
                    o[2] = (b[4] & 0x0F) | ((b[5] & 0x0F) << 4);
                    o[3] = (b[6] & 0x0F) | ((b[7] & 0x0F) << 4);
                    o[4] = (b[0] >> 4) | ((b[1] >> 4) << 4);
                    o[5] = (b[2] >> 4) | ((b[3] >> 4) << 4);
                    o[6] = (b[4] >> 4) | ((b[5] >> 4) << 4);
                    o[7] = (b[6] >> 4) | ((b[7] >> 4) << 4);
                }
            }
        });

    Ok((w_u8, w_sf, gsc))
}

pub(crate) fn upload_nvfp4(
    gpu: &Gpu,
    w_u8: &[u8],
    w_sf: &[u8],
    tile_gscales: &[f32],
    n: usize,
    k: usize,
) -> Result<Nvfp4Matrix> {
    assert_eq!(tile_gscales.len(), n.div_ceil(16));
    assert!(k % 256 == 0, "upload_nvfp4 requires k % 256 == 0, got k={k}");
    let n_kt = k / 256;
    let row_sf = k / 16;
    let mut w_sf_tm = vec![0u8; n_kt * n * 16];
    w_sf_tm
        .par_chunks_mut(n * 16)
        .enumerate()
        .for_each(|(kt, dst)| {
            let src_off = kt * 16;
            for r in 0..n {
                dst[r * 16..r * 16 + 16]
                    .copy_from_slice(&w_sf[r * row_sf + src_off..r * row_sf + src_off + 16]);
            }
        });
    let b_w = gpu.upload(w_u8)?;
    let b_sf_tm = gpu.upload(&w_sf_tm)?;
    let b_gs = gpu.upload(tile_gscales)?;
    Ok(Nvfp4Matrix {
        w_u8: b_w,
        w_sf_tm: b_sf_tm,
        tile_gscale: b_gs,
        n,
        k,
    })
}

#[inline]
fn f32_to_ue4m3(v: f32) -> (u8, f32) {
    let x = v.clamp(1.0 / 512.0, 448.0);
    if x < 1.0 / 64.0 {
        let m = (x * 512.0).round().clamp(1.0, 7.0) as u8;
        return (m, (m as f32) / 512.0);
    }
    let bits = x.to_bits();
    let mut exp = (((bits >> 23) & 0xFF) as i32) - 127;
    let mant_f = (bits & 0x007F_FFFF) as f32 / (1u32 << 23) as f32;
    let mut m = (mant_f * 8.0).round() as i32;
    if m == 8 {
        m = 0;
        exp += 1;
    }
    let e4 = (exp + 7).clamp(1, 15);
    if e4 == 15 && m > 6 {
        m = 6; // avoid 0x7F NaN in e4m3fn
    }
    let byte = ((e4 as u8) << 3) | (m as u8);
    let val = (1.0 + (m as f32) / 8.0) * 2.0f32.powi(e4 - 7);
    (byte, val)
}

#[inline]
fn f32_to_e2m1(v: f32) -> u8 {
    let sign = if v < 0.0 { 8u8 } else { 0u8 };
    let a = v.abs();
    let mag = if a < 0.25 {
        0
    } else if a <= 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a <= 1.75 {
        3
    } else if a < 2.5 {
        4
    } else if a <= 3.5 {
        5
    } else if a < 5.0 {
        6
    } else {
        7
    };
    sign | mag
}

/// Quantize a BF16 `[n, k]` weight matrix (`k % 256 == 0`) on CPU directly into native Blackwell NVFP4.
pub(crate) fn quantize_bf16_to_nvfp4(
    gpu: &Gpu,
    raw_bf16: &[u8],
    n: usize,
    k: usize,
) -> Result<Nvfp4Matrix> {
    assert!(k % 256 == 0);
    let src = bytemuck::cast_slice::<u8, u16>(raw_bf16);
    assert_eq!(src.len(), n * k);
    let n_blks = k / 16;
    let row_u8 = k / 2;
    let mut w_u8 = vec![0u8; n * row_u8];
    let mut w_sf = vec![0u8; n * n_blks];

    w_u8.par_chunks_mut(row_u8)
        .zip(w_sf.par_chunks_mut(n_blks))
        .enumerate()
        .for_each(|(r, (u_dst, sf_dst))| {
            let row = &src[r * k..(r + 1) * k];
            for b in 0..n_blks {
                let mut vals = [0.0f32; 16];
                let mut peak = 0.0f32;
                for i in 0..16 {
                    let v = half::bf16::from_bits(row[b * 16 + i]).to_f32();
                    vals[i] = v;
                    peak = peak.max(v.abs());
                }
                if peak <= 1e-12 {
                    sf_dst[b] = 0;
                    for j in 0..8 {
                        u_dst[b * 8 + j] = 0;
                    }
                } else {
                    let (sb, sc_val) = f32_to_ue4m3(peak / 6.0);
                    sf_dst[b] = sb;
                    let inv = 1.0 / sc_val;
                    for j in 0..8 {
                        let q0 = f32_to_e2m1(vals[2 * j] * inv);
                        let q1 = f32_to_e2m1(vals[2 * j + 1] * inv);
                        u_dst[b * 8 + j] = q0 | (q1 << 4);
                    }
                }
            }
        });

    let tile_gscales = vec![1.0f32; n.div_ceil(16)];
    upload_nvfp4(gpu, &w_u8, &w_sf, &tile_gscales, n, k)
}

pub(crate) fn load_f32_buf_gguf(gpu: &Gpu, gf: &GgufFile, name: &str) -> Result<Buf> {
    let (meta, raw) = gf.tensor(name)?;
    if meta.ggml_type != 0 {
        bail!("{name}: expected F32(0), got type {}", meta.ggml_type);
    }
    gpu.upload(raw)
}

pub(crate) fn load_bf16_buf_gguf(gpu: &Gpu, gf: &GgufFile, name: &str) -> Result<Buf> {
    let (meta, raw) = gf.tensor(name)?;
    if meta.ggml_type != 30 {
        bail!("{name}: expected BF16(30), got type {}", meta.ggml_type);
    }
    gpu.upload(raw)
}

pub(crate) fn load_f32_as_bf16_buf_gguf(gpu: &Gpu, gf: &GgufFile, name: &str) -> Result<Buf> {
    let (meta, raw) = gf.tensor(name)?;
    match meta.ggml_type {
        30 => gpu.upload(raw),
        0 => {
            let fs = bytemuck::cast_slice::<u8, f32>(raw);
            let bf: Vec<u16> = fs.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
            gpu.upload(&bf)
        }
        other => bail!("{name}: expected F32(0) or BF16(30), got type {other}"),
    }
}

impl RankWeights {
    pub fn load(gpu: &Gpu, mgx: &MgxFile, cfg: &MuseGlimmerConfig, rank: usize, tp_size: usize) -> Result<Self> {
        let h = cfg.hidden_size;
        let q_full = cfg.num_attention_heads * cfg.head_dim;
        let kv_full = cfg.num_key_value_heads * cfg.head_dim;
        let i_full = cfg.intermediate_size;
        let v_full = cfg.vocab_size;

        assert!(q_full % tp_size == 0 && kv_full % tp_size == 0 && i_full % tp_size == 0 && v_full % tp_size == 0);
        let q_loc = q_full / tp_size;
        let kv_loc = kv_full / tp_size;
        let i_loc = i_full / tp_size;
        let v_loc = v_full / tp_size;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut vram_bytes = 0usize;

        for l in 0..cfg.num_hidden_layers {
            let lp = format!("layers.{l}");
            let input_norm = load_f32_buf(gpu, mgx, &format!("{lp}.input_layernorm.weight"))?;
            let post_attn_norm = load_f32_buf(gpu, mgx, &format!("{lp}.post_attention_layernorm.weight"))?;
            let pre_ffn_norm = load_f32_buf(gpu, mgx, &format!("{lp}.pre_feedforward_layernorm.weight"))?;
            let post_ffn_norm = load_f32_buf(gpu, mgx, &format!("{lp}.post_feedforward_layernorm.weight"))?;

            // Fused QKV+Gate: [q_loc + kv_loc + kv_loc + q_loc, H]
            let (qw_q, so_q) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.q_proj.weight"), rank * q_loc, q_loc, 0, h)?;
            let (qw_k, so_k) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.k_proj.weight"), rank * kv_loc, kv_loc, 0, h)?;
            let (qw_v, so_v) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.v_proj.weight"), rank * kv_loc, kv_loc, 0, h)?;
            let (qw_g, so_g) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.gate_proj.weight"), rank * q_loc, q_loc, 0, h)?;
            let mut qw_qkvg = Vec::with_capacity(qw_q.len() + qw_k.len() + qw_v.len() + qw_g.len());
            qw_qkvg.extend_from_slice(&qw_q);
            qw_qkvg.extend_from_slice(&qw_k);
            qw_qkvg.extend_from_slice(&qw_v);
            qw_qkvg.extend_from_slice(&qw_g);
            let mut so_qkvg = Vec::with_capacity(so_q.len() + so_k.len() + so_v.len() + so_g.len());
            so_qkvg.extend_from_slice(&so_q);
            so_qkvg.extend_from_slice(&so_k);
            so_qkvg.extend_from_slice(&so_v);
            so_qkvg.extend_from_slice(&so_g);
            let qkvg = upload_fq4(gpu, &qw_qkvg, &so_qkvg, 2 * q_loc + 2 * kv_loc, h)?;

            // Row-parallel o_proj: [H, q_loc]
            let (qw_o, so_o) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.o_proj.weight"), 0, h, rank * q_loc, q_loc)?;
            let o_proj = upload_fq4(gpu, &qw_o, &so_o, h, q_loc)?;

            // Fused MLP gate+up: [2 * i_loc, H]
            let (qw_mg, so_mg) = repack_fq4_slice(mgx, &format!("{lp}.mlp.gate_proj.weight"), rank * i_loc, i_loc, 0, h)?;
            let (qw_mu, so_mu) = repack_fq4_slice(mgx, &format!("{lp}.mlp.up_proj.weight"), rank * i_loc, i_loc, 0, h)?;
            let mut qw_gu = Vec::with_capacity(qw_mg.len() + qw_mu.len());
            qw_gu.extend_from_slice(&qw_mg);
            qw_gu.extend_from_slice(&qw_mu);
            let mut so_gu = Vec::with_capacity(so_mg.len() + so_mu.len());
            so_gu.extend_from_slice(&so_mg);
            so_gu.extend_from_slice(&so_mu);
            let mlp_gu = upload_fq4(gpu, &qw_gu, &so_gu, 2 * i_loc, h)?;

            // Row-parallel MLP down_proj: [H, i_loc]
            let (qw_dn, so_dn) = repack_fq4_slice(mgx, &format!("{lp}.mlp.down_proj.weight"), 0, h, rank * i_loc, i_loc)?;
            let mlp_dn = upload_fq4(gpu, &qw_dn, &so_dn, h, i_loc)?;

            vram_bytes += input_norm.bytes + post_attn_norm.bytes + pre_ffn_norm.bytes + post_ffn_norm.bytes
                + qkvg.qw.bytes + qkvg.sc_off.bytes + qkvg.sc_off_gm.bytes
                + o_proj.qw.bytes + o_proj.sc_off.bytes + o_proj.sc_off_gm.bytes
                + mlp_gu.qw.bytes + mlp_gu.sc_off.bytes + mlp_gu.sc_off_gm.bytes
                + mlp_dn.qw.bytes + mlp_dn.sc_off.bytes + mlp_dn.sc_off_gm.bytes;

            layers.push(LayerWeights {
                input_norm,
                post_attn_norm,
                pre_ffn_norm,
                post_ffn_norm,
                qkvg: QuantMatrix::Fq4(qkvg),
                o_proj: QuantMatrix::Fq4(o_proj),
                mlp_gu: QuantMatrix::Fq4(mlp_gu),
                mlp_dn: QuantMatrix::Fq4(mlp_dn),
            });
        }

        let pp_split = cfg.num_hidden_layers / 2;
        let enable_pp2 = tp_size == 2
            && std::env::var("MGX_PP2_PREFILL").ok().as_deref() != Some("0");
        let mut pp_peer = Vec::new();
        if enable_pp2 {
            let peer_rank = 1 - rank;
            let (l_start, l_end) = if rank == 0 {
                (0, pp_split)
            } else {
                (pp_split, cfg.num_hidden_layers)
            };
            pp_peer.reserve(l_end - l_start);
            for l in l_start..l_end {
                let lp = format!("layers.{l}");
                let (qw_q, so_q) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.q_proj.weight"), peer_rank * q_loc, q_loc, 0, h)?;
                let (qw_k, so_k) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.k_proj.weight"), peer_rank * kv_loc, kv_loc, 0, h)?;
                let (qw_v, so_v) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.v_proj.weight"), peer_rank * kv_loc, kv_loc, 0, h)?;
                let (qw_g, so_g) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.gate_proj.weight"), peer_rank * q_loc, q_loc, 0, h)?;
                let mut qw_qkvg = Vec::with_capacity(qw_q.len() + qw_k.len() + qw_v.len() + qw_g.len());
                qw_qkvg.extend_from_slice(&qw_q);
                qw_qkvg.extend_from_slice(&qw_k);
                qw_qkvg.extend_from_slice(&qw_v);
                qw_qkvg.extend_from_slice(&qw_g);
                let mut so_qkvg = Vec::with_capacity(so_q.len() + so_k.len() + so_v.len() + so_g.len());
                so_qkvg.extend_from_slice(&so_q);
                so_qkvg.extend_from_slice(&so_k);
                so_qkvg.extend_from_slice(&so_v);
                so_qkvg.extend_from_slice(&so_g);
                let qkvg = upload_fq4(gpu, &qw_qkvg, &so_qkvg, 2 * q_loc + 2 * kv_loc, h)?;

                let (qw_o, so_o) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.o_proj.weight"), 0, h, peer_rank * q_loc, q_loc)?;
                let o_proj = upload_fq4(gpu, &qw_o, &so_o, h, q_loc)?;

                let (qw_mg, so_mg) = repack_fq4_slice(mgx, &format!("{lp}.mlp.gate_proj.weight"), peer_rank * i_loc, i_loc, 0, h)?;
                let (qw_mu, so_mu) = repack_fq4_slice(mgx, &format!("{lp}.mlp.up_proj.weight"), peer_rank * i_loc, i_loc, 0, h)?;
                let mut qw_gu = Vec::with_capacity(qw_mg.len() + qw_mu.len());
                qw_gu.extend_from_slice(&qw_mg);
                qw_gu.extend_from_slice(&qw_mu);
                let mut so_gu = Vec::with_capacity(so_mg.len() + so_mu.len());
                so_gu.extend_from_slice(&so_mg);
                so_gu.extend_from_slice(&so_mu);
                let mlp_gu = upload_fq4(gpu, &qw_gu, &so_gu, 2 * i_loc, h)?;

                let (qw_dn, so_dn) = repack_fq4_slice(mgx, &format!("{lp}.mlp.down_proj.weight"), 0, h, peer_rank * i_loc, i_loc)?;
                let mlp_dn = upload_fq4(gpu, &qw_dn, &so_dn, h, i_loc)?;

                vram_bytes += qkvg.vram_bytes() + o_proj.vram_bytes() + mlp_gu.vram_bytes() + mlp_dn.vram_bytes();
                pp_peer.push(PeerLayerWeights {
                    qkvg: QuantMatrix::Fq4(qkvg),
                    o_proj: QuantMatrix::Fq4(o_proj),
                    mlp_gu: QuantMatrix::Fq4(mlp_gu),
                    mlp_dn: QuantMatrix::Fq4(mlp_dn),
                });
            }
        }

        let final_norm = load_f32_buf(gpu, mgx, "norm.weight")?;
        let (qw_lm, so_lm) = repack_fq4_slice(mgx, "lm_head.weight", rank * v_loc, v_loc, 0, h)?;
        let lm_head = upload_fq4(gpu, &qw_lm, &so_lm, v_loc, h)?;
        let use_q2 = std::env::var("MGX_Q2_HEAD")
            .map(|v| v == "1")
            .unwrap_or(false);
        let q2_head = if use_q2 {
            Some(Q2LmHead::pack_from_fq4(gpu, &lm_head)?)
        } else {
            None
        };
        vram_bytes += final_norm.bytes
            + lm_head.vram_bytes()
            + q2_head.as_ref().map(|q| q.data.bytes + q.scale.bytes).unwrap_or(0);

        Ok(Self {
            rank,
            tp_size,
            kind: WeightKind::Fq4,
            is_nvfp4: false,
            layers,
            pp_split,
            pp_peer,
            final_norm,
            lm_head: QuantMatrix::Fq4(lm_head),
            q2_head,
            vocab_offset: rank * v_loc,
            vram_bytes,
        })
    }

    /// Load weights directly from a GGUF checkpoint:
    /// - Auto-dispatches native Blackwell `sm_120a` NVFP4 (`Muse-Glimmer-1.5-30B-NVFP4.gguf`)
    /// - Or native Blackwell `sm_120a` mixed-precision GGML (`ISTA-DASLab` GSQ-RCO `IQ3_XXS`/`IQ3_S`, Unsloth, standard GGUFs)!
    pub fn load_gguf(gpu: &Gpu, gf: &GgufFile, cfg: &MuseGlimmerConfig, rank: usize, tp_size: usize) -> Result<Self> {
        if !gf.is_nvfp4_model() {
            return Self::load_gguf_mixed(gpu, gf, cfg, rank, tp_size);
        }
        let h = cfg.hidden_size;
        let q_full = cfg.num_attention_heads * cfg.head_dim;
        let kv_full = cfg.num_key_value_heads * cfg.head_dim;
        let i_full = cfg.intermediate_size;
        let v_full = cfg.vocab_size;

        assert!(q_full % tp_size == 0 && kv_full % tp_size == 0 && i_full % tp_size == 0 && v_full % tp_size == 0);
        let q_loc = q_full / tp_size;
        let kv_loc = kv_full / tp_size;
        let i_loc = i_full / tp_size;
        let v_loc = v_full / tp_size;

        let load_qkvg = |l: usize, r: usize| -> Result<Nvfp4Matrix> {
            let lp = format!("blk.{l}");
            let (wq, sq, gq) = repack_nvfp4_slice(gf, &format!("{lp}.attn_q.weight"), &format!("{lp}.attn_q.scale"), r * q_loc, q_loc, 0, h, cfg.head_dim)?;
            let (wk, sk, gk) = repack_nvfp4_slice(gf, &format!("{lp}.attn_k.weight"), &format!("{lp}.attn_k.scale"), r * kv_loc, kv_loc, 0, h, cfg.head_dim)?;
            let (wv, sv, gv) = repack_nvfp4_slice(gf, &format!("{lp}.attn_v.weight"), &format!("{lp}.attn_v.scale"), r * kv_loc, kv_loc, 0, h, 0)?;
            let (wg, sg, gg) = repack_nvfp4_slice(gf, &format!("{lp}.attn_gate.weight"), &format!("{lp}.attn_gate.scale"), r * q_loc, q_loc, 0, h, 0)?;
            let mut wu = Vec::with_capacity(wq.len() + wk.len() + wv.len() + wg.len());
            wu.extend_from_slice(&wq); wu.extend_from_slice(&wk); wu.extend_from_slice(&wv); wu.extend_from_slice(&wg);
            let mut sf = Vec::with_capacity(sq.len() + sk.len() + sv.len() + sg.len());
            sf.extend_from_slice(&sq); sf.extend_from_slice(&sk); sf.extend_from_slice(&sv); sf.extend_from_slice(&sg);
            let mut tgs = Vec::with_capacity((2 * q_loc + 2 * kv_loc) / 16);
            tgs.extend(std::iter::repeat_n(gq, q_loc / 16));
            tgs.extend(std::iter::repeat_n(gk, kv_loc / 16));
            tgs.extend(std::iter::repeat_n(gv, kv_loc / 16));
            tgs.extend(std::iter::repeat_n(gg, q_loc / 16));
            upload_nvfp4(gpu, &wu, &sf, &tgs, 2 * q_loc + 2 * kv_loc, h)
        };
        let load_o = |l: usize, r: usize| -> Result<Nvfp4Matrix> {
            let lp = format!("blk.{l}");
            let (wo, so, go) = repack_nvfp4_slice(gf, &format!("{lp}.attn_output.weight"), &format!("{lp}.attn_output.scale"), 0, h, r * q_loc, q_loc, 0)?;
            let tgs = vec![go; h.div_ceil(16)];
            upload_nvfp4(gpu, &wo, &so, &tgs, h, q_loc)
        };
        let load_gu = |l: usize, r: usize| -> Result<Nvfp4Matrix> {
            let lp = format!("blk.{l}");
            let (wg, sg, gg) = repack_nvfp4_slice(gf, &format!("{lp}.ffn_gate.weight"), &format!("{lp}.ffn_gate.scale"), r * i_loc, i_loc, 0, h, 0)?;
            let (wu, su, gu) = repack_nvfp4_slice(gf, &format!("{lp}.ffn_up.weight"), &format!("{lp}.ffn_up.scale"), r * i_loc, i_loc, 0, h, 0)?;
            let mut w_all = Vec::with_capacity(wg.len() + wu.len());
            w_all.extend_from_slice(&wg); w_all.extend_from_slice(&wu);
            let mut sf_all = Vec::with_capacity(sg.len() + su.len());
            sf_all.extend_from_slice(&sg); sf_all.extend_from_slice(&su);
            let mut tgs = Vec::with_capacity((2 * i_loc) / 16);
            tgs.extend(std::iter::repeat_n(gg, i_loc / 16));
            tgs.extend(std::iter::repeat_n(gu, i_loc / 16));
            upload_nvfp4(gpu, &w_all, &sf_all, &tgs, 2 * i_loc, h)
        };
        let load_dn = |l: usize, r: usize| -> Result<Nvfp4Matrix> {
            let lp = format!("blk.{l}");
            let (wd, sd, gd) = repack_nvfp4_slice(gf, &format!("{lp}.ffn_down.weight"), &format!("{lp}.ffn_down.scale"), 0, h, r * i_loc, i_loc, 0)?;
            let tgs = vec![gd; h.div_ceil(16)];
            upload_nvfp4(gpu, &wd, &sd, &tgs, h, i_loc)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut vram_bytes = 0usize;

        for l in 0..cfg.num_hidden_layers {
            let lp = format!("blk.{l}");
            let input_norm = load_f32_buf_gguf(gpu, gf, &format!("{lp}.attn_norm.weight"))?;
            let post_attn_norm = load_f32_buf_gguf(gpu, gf, &format!("{lp}.post_attention_norm.weight"))?;
            let pre_ffn_norm = load_f32_buf_gguf(gpu, gf, &format!("{lp}.ffn_norm.weight"))?;
            let post_ffn_norm = load_f32_buf_gguf(gpu, gf, &format!("{lp}.post_ffw_norm.weight"))?;

            let qkvg = load_qkvg(l, rank)?;
            let o_proj = load_o(l, rank)?;
            let mlp_gu = load_gu(l, rank)?;
            let mlp_dn = load_dn(l, rank)?;

            vram_bytes += input_norm.bytes + post_attn_norm.bytes + pre_ffn_norm.bytes + post_ffn_norm.bytes
                + qkvg.vram_bytes() + o_proj.vram_bytes() + mlp_gu.vram_bytes() + mlp_dn.vram_bytes();
            layers.push(LayerWeights {
                input_norm,
                post_attn_norm,
                pre_ffn_norm,
                post_ffn_norm,
                qkvg: QuantMatrix::Nvfp4(qkvg),
                o_proj: QuantMatrix::Nvfp4(o_proj),
                mlp_gu: QuantMatrix::Nvfp4(mlp_gu),
                mlp_dn: QuantMatrix::Nvfp4(mlp_dn),
            });
        }

        let pp_split = cfg.num_hidden_layers / 2;
        let enable_pp2 = tp_size == 2
            && std::env::var("MGX_PP2_PREFILL").ok().as_deref() != Some("0");
        let mut pp_peer = Vec::new();
        if enable_pp2 {
            let peer_rank = 1 - rank;
            let (l_start, l_end) = if rank == 0 {
                (0, pp_split)
            } else {
                (pp_split, cfg.num_hidden_layers)
            };
            pp_peer.reserve(l_end - l_start);
            for l in l_start..l_end {
                let qkvg = load_qkvg(l, peer_rank)?;
                let o_proj = load_o(l, peer_rank)?;
                let mlp_gu = load_gu(l, peer_rank)?;
                let mlp_dn = load_dn(l, peer_rank)?;
                vram_bytes += qkvg.vram_bytes() + o_proj.vram_bytes() + mlp_gu.vram_bytes() + mlp_dn.vram_bytes();
                pp_peer.push(PeerLayerWeights {
                    qkvg: QuantMatrix::Nvfp4(qkvg),
                    o_proj: QuantMatrix::Nvfp4(o_proj),
                    mlp_gu: QuantMatrix::Nvfp4(mlp_gu),
                    mlp_dn: QuantMatrix::Nvfp4(mlp_dn),
                });
            }
        }

        let final_norm = load_f32_buf_gguf(gpu, gf, "output_norm.weight")?;
        let (w_lm, s_lm, g_lm) = repack_nvfp4_slice(gf, "output.weight", "output.scale", rank * v_loc, v_loc, 0, h, 0)?;
        let tgs_lm = vec![g_lm; v_loc.div_ceil(16)];
        let lm_head = upload_nvfp4(gpu, &w_lm, &s_lm, &tgs_lm, v_loc, h)?;
        let use_q2 = std::env::var("MGX_Q2_HEAD")
            .map(|v| v != "0")
            .unwrap_or(true);
        let q2_head = if use_q2 {
            Some(Q2LmHead::pack_from_nvfp4(gpu, &lm_head)?)
        } else {
            None
        };
        vram_bytes += final_norm.bytes
            + lm_head.vram_bytes()
            + q2_head.as_ref().map(|q| q.data.bytes + q.scale.bytes).unwrap_or(0);

        Ok(Self {
            rank,
            tp_size,
            kind: WeightKind::Nvfp4,
            is_nvfp4: true,
            layers,
            pp_split,
            pp_peer,
            final_norm,
            lm_head: QuantMatrix::Nvfp4(lm_head),
            q2_head,
            vocab_offset: rank * v_loc,
            vram_bytes,
        })
    }

    /// Native Blackwell `sm_120a` mixed-precision GGML loader (`Q4_0`, `Q8_0`, `Q2_K..Q6_K`,
    /// `IQ1_S..IQ4_XS`, `IQ4_NL`, `Q2_0`) with automatic adjacent same-type segment fusion,
    /// NeoX RoPE row-unpermutation on `attn_q`/`attn_k`, and both Single-GPU (`TP=1`) and `TP=2` (+ optional `PP=2`)!
    fn load_gguf_mixed(gpu: &Gpu, gf: &GgufFile, cfg: &MuseGlimmerConfig, rank: usize, tp_size: usize) -> Result<Self> {
        let h = cfg.hidden_size;
        let q_full = cfg.num_attention_heads * cfg.head_dim;
        let kv_full = cfg.num_key_value_heads * cfg.head_dim;
        let i_full = cfg.intermediate_size;
        let v_full = cfg.vocab_size;

        assert!(q_full % tp_size == 0 && kv_full % tp_size == 0 && i_full % tp_size == 0 && v_full % tp_size == 0);
        let q_loc = q_full / tp_size;
        let kv_loc = kv_full / tp_size;
        let i_loc = i_full / tp_size;
        let v_loc = v_full / tp_size;

        let slice_ggml = |name: &str,
                          row_start: usize,
                          row_count: usize,
                          col_start: usize,
                          col_count: usize,
                          unpermute_hd: usize|
         -> Result<(u32, Vec<u8>)> {
            let (meta, raw) = gf.tensor(name)?;
            if meta.dims.len() != 2 {
                bail!("{name}: expected 2D tensor, got {:?}", meta.dims);
            }
            let full_k = meta.dims[0];
            let full_n = meta.dims[1];
            assert!(row_start + row_count <= full_n, "{name}: rows {}+{} > {full_n}", row_start, row_count);
            assert!(col_start + col_count <= full_k, "{name}: cols {}+{} > {full_k}", col_start, col_count);
            assert!(col_start % 256 == 0 && col_count % 256 == 0, "{name}: col slice must align to 256");
            let (tname, info) = mgx_core::gguf::ggml_type_info(meta.ggml_type);
            let Some((blk_elems, blk_bytes)) = info else {
                bail!("{name}: unsupported ggml_type {} ({tname})", meta.ggml_type);
            };
            assert!(256 % blk_elems == 0, "{name}: blk_elems {blk_elems} must divide 256");
            let sb256_bytes = (256 / blk_elems) * blk_bytes;
            let full_sbs = full_k / 256;
            let sb_start = col_start / 256;
            let sb_count = col_count / 256;
            let full_row_bytes = full_sbs * sb256_bytes;
            let out_row_bytes = sb_count * sb256_bytes;
            let mut out = vec![0u8; row_count * out_row_bytes];
            out.par_chunks_mut(out_row_bytes).enumerate().for_each(|(r_rel, dst)| {
                let r_neox = row_start + r_rel;
                let r = if unpermute_hd > 0 {
                    let half_d = unpermute_hd / 2;
                    let hh = r_neox / unpermute_hd;
                    let d = r_neox % unpermute_hd;
                    hh * unpermute_hd + if d < half_d { 2 * d } else { 2 * (d - half_d) + 1 }
                } else {
                    r_neox
                };
                let src_off = r * full_row_bytes + sb_start * sb256_bytes;
                dst.copy_from_slice(&raw[src_off..src_off + out_row_bytes]);
            });
            Ok((meta.ggml_type, out))
        };

        // Fuse adjacent segments sharing the exact same ggml_type to minimize kernel launches!
        let build_fused = |parts: Vec<(usize, u32, Vec<u8>)>, k: usize| -> Result<GgufMatrix> {
            let mut merged: Vec<(usize, usize, u32, Vec<u8>)> = Vec::new();
            let mut total_n = 0usize;
            for (n_part, qt, bytes) in parts {
                if let Some(last) = merged.last_mut() {
                    if last.2 == qt {
                        last.1 += n_part;
                        last.3.extend_from_slice(&bytes);
                        total_n += n_part;
                        continue;
                    }
                }
                merged.push((total_n, n_part, qt, bytes));
                total_n += n_part;
            }
            let mut segs = Vec::with_capacity(merged.len());
            for (row_off, n_seg, qt, bytes) in merged {
                let data = gpu.upload(&bytes)?;
                segs.push(GgufSegment {
                    data,
                    n: n_seg,
                    k,
                    row_off,
                    ggml_type: qt,
                });
            }
            Ok(GgufMatrix { segs, n: total_n, k })
        };

        let load_qkvg = |l: usize, r: usize| -> Result<GgufMatrix> {
            let lp = format!("blk.{l}");
            let (tq, bq) = slice_ggml(&format!("{lp}.attn_q.weight"), r * q_loc, q_loc, 0, h, cfg.head_dim)?;
            let (tk, bk) = slice_ggml(&format!("{lp}.attn_k.weight"), r * kv_loc, kv_loc, 0, h, cfg.head_dim)?;
            let (tv, bv) = slice_ggml(&format!("{lp}.attn_v.weight"), r * kv_loc, kv_loc, 0, h, 0)?;
            let (tg, bg) = slice_ggml(&format!("{lp}.attn_gate.weight"), r * q_loc, q_loc, 0, h, 0)?;
            build_fused(vec![(q_loc, tq, bq), (kv_loc, tk, bk), (kv_loc, tv, bv), (q_loc, tg, bg)], h)
        };
        let load_o = |l: usize, r: usize| -> Result<GgufMatrix> {
            let (to, bo) = slice_ggml(&format!("blk.{l}.attn_output.weight"), 0, h, r * q_loc, q_loc, 0)?;
            build_fused(vec![(h, to, bo)], q_loc)
        };
        let load_gu = |l: usize, r: usize| -> Result<GgufMatrix> {
            let lp = format!("blk.{l}");
            let (tg, bg) = slice_ggml(&format!("{lp}.ffn_gate.weight"), r * i_loc, i_loc, 0, h, 0)?;
            let (tu, bu) = slice_ggml(&format!("{lp}.ffn_up.weight"), r * i_loc, i_loc, 0, h, 0)?;
            build_fused(vec![(i_loc, tg, bg), (i_loc, tu, bu)], h)
        };
        let load_dn = |l: usize, r: usize| -> Result<GgufMatrix> {
            let (td, bd) = slice_ggml(&format!("blk.{l}.ffn_down.weight"), 0, h, r * i_loc, i_loc, 0)?;
            build_fused(vec![(h, td, bd)], i_loc)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut vram_bytes = 0usize;
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("blk.{l}");
            let input_norm = load_f32_buf_gguf(gpu, gf, &format!("{lp}.attn_norm.weight"))?;
            let post_attn_norm = load_f32_buf_gguf(gpu, gf, &format!("{lp}.post_attention_norm.weight"))?;
            let pre_ffn_norm = load_f32_buf_gguf(gpu, gf, &format!("{lp}.ffn_norm.weight"))?;
            let post_ffn_norm = load_f32_buf_gguf(gpu, gf, &format!("{lp}.post_ffw_norm.weight"))?;

            let qkvg = load_qkvg(l, rank)?;
            let o_proj = load_o(l, rank)?;
            let mlp_gu = load_gu(l, rank)?;
            let mlp_dn = load_dn(l, rank)?;

            vram_bytes += input_norm.bytes + post_attn_norm.bytes + pre_ffn_norm.bytes + post_ffn_norm.bytes
                + qkvg.vram_bytes() + o_proj.vram_bytes() + mlp_gu.vram_bytes() + mlp_dn.vram_bytes();
            layers.push(LayerWeights {
                input_norm,
                post_attn_norm,
                pre_ffn_norm,
                post_ffn_norm,
                qkvg: QuantMatrix::Gguf(qkvg),
                o_proj: QuantMatrix::Gguf(o_proj),
                mlp_gu: QuantMatrix::Gguf(mlp_gu),
                mlp_dn: QuantMatrix::Gguf(mlp_dn),
            });
        }

        let pp_split = cfg.num_hidden_layers / 2;
        let enable_pp2 = tp_size == 2
            && std::env::var("MGX_PP2_PREFILL").ok().as_deref() != Some("0");
        let mut pp_peer = Vec::new();
        if enable_pp2 {
            let peer_rank = 1 - rank;
            let (l_start, l_end) = if rank == 0 {
                (0, pp_split)
            } else {
                (pp_split, cfg.num_hidden_layers)
            };
            pp_peer.reserve(l_end - l_start);
            for l in l_start..l_end {
                let qkvg = load_qkvg(l, peer_rank)?;
                let o_proj = load_o(l, peer_rank)?;
                let mlp_gu = load_gu(l, peer_rank)?;
                let mlp_dn = load_dn(l, peer_rank)?;
                vram_bytes += qkvg.vram_bytes() + o_proj.vram_bytes() + mlp_gu.vram_bytes() + mlp_dn.vram_bytes();
                pp_peer.push(PeerLayerWeights {
                    qkvg: QuantMatrix::Gguf(qkvg),
                    o_proj: QuantMatrix::Gguf(o_proj),
                    mlp_gu: QuantMatrix::Gguf(mlp_gu),
                    mlp_dn: QuantMatrix::Gguf(mlp_dn),
                });
            }
        }

        let final_norm = load_f32_buf_gguf(gpu, gf, "output_norm.weight")?;
        let (tlm, blm) = slice_ggml("output.weight", rank * v_loc, v_loc, 0, h, 0)?;
        let lm_head = build_fused(vec![(v_loc, tlm, blm)], h)?;
        vram_bytes += final_norm.bytes + lm_head.vram_bytes();

        Ok(Self {
            rank,
            tp_size,
            kind: WeightKind::Gguf,
            is_nvfp4: false,
            layers,
            pp_split,
            pp_peer,
            final_norm,
            lm_head: QuantMatrix::Gguf(lm_head),
            q2_head: None,
            vocab_offset: rank * v_loc,
            vram_bytes,
        })
    }
}
