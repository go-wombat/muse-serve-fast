//! Pure-Rust + CUDA 50-layer ViT-G/14 Vision Tower for Muse-Glimmer-1.5.
//!
//! Features:
//! - Direct GGUF `mmproj` loader (`Q4_1`, `Q8_0`, `BF16`, `F16`, `F32`, and standard GGML quants)
//!   plus `.mgx` BF16 vision loader.
//! - Default double-buffered Host-RAM layer streaming (`MGX_VISION_HOST=1`): keeps all 50 layers
//!   and `mm.0/1/2` in pinned host RAM (~125 MB permanent VRAM) and overlaps PCIe H2D transfer of
//!   layer `L+1` on `side_stream` behind cuBLAS BF16 TC + FlashAttention-2 compute of layer `L`.
//! - Optional GPU-resident mode (`MGX_VISION_HOST=0`) for lowest per-image latency.
//! - 16-entry LRU cache of encoded images (`EncodedImage`).

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use half::bf16;
use mgx_core::vision::{
    EncodedImage, VIS_MAX_IMAGE_TOKENS, VIS_PATCH_K_LIVE, VIS_PATCH_K_PAD,
    compute_vision_geometry_with, hash_image_bytes, preprocess_image_bytes,
};
use mgx_core::{DType, GgufFile, GgufValue, MgxFile};

use cudarc::driver::sys as cu;
use crate::config::RuntimeConfig;
use crate::gpu::{Arg, Buf, Event, Gpu, HostBuf, Kernel};

const MLP_CHUNK_M: usize = 2048;

struct VisionKernels {
    vis_dequant_q4_1_bf16: Kernel,
    vis_dequant_q8_0_bf16: Kernel,
    vis_dequant_f16_bf16: Kernel,
    vis_dequant_f32_bf16: Kernel,
    vis_add_pos_ln_pre_window_perm: Kernel,
    vis_layernorm_bf16: Kernel,
    vis_qkv_bias_rope_transpose: Kernel,
    vis_attn_tc_hd96: Kernel,
    vis_epilogue_bf16: Kernel,
    vis_reverse_ln_post_shuffle: Kernel,
    embed_norm_bf16: Kernel,
    ggml_deq: HashMap<u32, Kernel>,
}

impl VisionKernels {
    fn load(gpu: &Gpu) -> Result<Self> {
        let mut ggml_deq = HashMap::new();
        for &(qtype, sfx) in &[
            (2u32, "q4_0"),
            (10, "q2_k"),
            (11, "q3_k"),
            (12, "q4_k"),
            (13, "q5_k"),
            (14, "q6_k"),
            (20, "iq4_nl"),
            (21, "iq3_s"),
            (23, "iq4_xs"),
        ] {
            if let Ok(k) = gpu.kernel(&format!("ggml_dequant_rows_bf16_{sfx}")) {
                ggml_deq.insert(qtype, k);
            }
        }
        Ok(Self {
            vis_dequant_q4_1_bf16: gpu.kernel("vis_dequant_q4_1_bf16")?,
            vis_dequant_q8_0_bf16: gpu.kernel("vis_dequant_q8_0_bf16")?,
            vis_dequant_f16_bf16: gpu.kernel("vis_dequant_f16_bf16")?,
            vis_dequant_f32_bf16: gpu.kernel("vis_dequant_f32_bf16")?,
            vis_add_pos_ln_pre_window_perm: gpu.kernel("vis_add_pos_ln_pre_window_perm")?,
            vis_layernorm_bf16: gpu.kernel("vis_layernorm_bf16")?,
            vis_qkv_bias_rope_transpose: gpu.kernel("vis_qkv_bias_rope_transpose")?,
            vis_attn_tc_hd96: gpu.kernel("vis_attn_tc_hd96")?,
            vis_epilogue_bf16: gpu.kernel("vis_epilogue_bf16")?,
            vis_reverse_ln_post_shuffle: gpu.kernel("vis_reverse_ln_post_shuffle")?,
            embed_norm_bf16: gpu.kernel("embed_norm_bf16")?,
            ggml_deq,
        })
    }
}

#[derive(Clone, Copy)]
struct MatSlice {
    off: usize,
    ggml_type: u32,
    n: usize, // out_features (rows)
    k: usize, // in_features (cols)
}

enum BlobStore {
    Host(HostBuf),
    Dev(Buf),
}

struct VisionLayer {
    norm1_w: Buf,
    norm1_b: Buf,
    norm2_w: Buf,
    norm2_b: Buf,
    q_b: Buf,
    k_b: Buf,
    v_b: Buf,
    o_b: Buf,
    fc1_b: Buf,
    fc2_b: Buf,
    q: MatSlice,
    k: MatSlice,
    v: MatSlice,
    o: MatSlice,
    fc1: MatSlice,
    fc2: MatSlice,
    blob: BlobStore,
    blob_bytes: usize,
}

struct MmProjMat {
    ggml_type: u32,
    n: usize,
    k: usize,
    bytes: usize,
    store: BlobStore,
}

pub struct CudaVisionTower {
    pub gpu_ordinal: usize,
    pub host_stream: bool,
    pub vram_bytes: usize,
    pub host_bytes: usize,
    interleaved_rope: bool,
    swap_pos_wh: bool,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    head_dim: usize,
    out_hidden_size: usize,
    projector_hidden_size: usize,
    text_hidden_size: usize,
    layer_norm_eps: f32,
    text_rms_norm_eps: f32,
    is_full_attn: Vec<bool>,
    k: VisionKernels,
    patch_img_w: Buf, // [1536, 608] BF16
    pos_embed: Buf,   // [1024, 1536] BF16
    ln_pre_w: Buf,    // [1536] F32
    ln_pre_b: Buf,    // [1536] F32
    ln_post_w: Buf,   // [1536] F32
    ln_post_b: Buf,   // [1536] F32
    layers: Vec<VisionLayer>,
    mm0: MmProjMat,
    mm1: MmProjMat,
    mm2: MmProjMat,
    // Double-buffered layer H2D staging (only allocated when host_stream == true)
    stage: [Option<Buf>; 2],
    ctx: cu::CUcontext,
    ev_copy: [Event; 2],
    ev_use: [Event; 2],
    // Single reusable BF16 dequant/staging buffer for any quantized matrix or streamed mm.0/1/2
    deq_bf16: Buf,
    cache: Mutex<VecDeque<(u64, usize, Arc<EncodedImage>)>>,
}

// Safety: `ctx` is an immutable CUDA context handle; all mutations require `&mut self` or hold `cache`.
unsafe impl Send for CudaVisionTower {}

impl Drop for CudaVisionTower {
    fn drop(&mut self) {
        for &e in &self.ev_copy {
            Gpu::destroy_event_in_ctx(self.ctx, e);
        }
        for &e in &self.ev_use {
            Gpu::destroy_event_in_ctx(self.ctx, e);
        }
    }
}

fn align64(x: usize) -> usize {
    (x + 63) & !63
}

fn gguf_u32(gf: &GgufFile, key: &str, default: usize) -> usize {
    match gf.metadata.get(key) {
        Some(GgufValue::U32(v)) => *v as usize,
        Some(GgufValue::I32(v)) => *v as usize,
        Some(GgufValue::U64(v)) => *v as usize,
        _ => default,
    }
}

fn gguf_f32(gf: &GgufFile, key: &str, default: f32) -> f32 {
    match gf.metadata.get(key) {
        Some(GgufValue::F32(v)) => *v,
        Some(GgufValue::F64(v)) => *v as f32,
        _ => default,
    }
}

fn read_gguf_f32(gf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let (info, raw) = gf.tensor(name).with_context(|| format!("missing GGUF vision tensor {name}"))?;
    match info.ggml_type {
        0 => Ok(bytemuck::cast_slice::<u8, f32>(raw).to_vec()),
        30 => Ok(bytemuck::cast_slice::<u8, u16>(raw)
            .iter()
            .map(|&b| bf16::from_bits(b).to_f32())
            .collect()),
        1 => Ok(bytemuck::cast_slice::<u8, u16>(raw)
            .iter()
            .map(|&b| half::f16::from_bits(b).to_f32())
            .collect()),
        other => bail!("unsupported norm/bias ggml_type {other} for {name}"),
    }
}

fn read_gguf_bf16(gf: &GgufFile, name: &str) -> Result<Vec<u16>> {
    let (info, raw) = gf.tensor(name).with_context(|| format!("missing GGUF vision tensor {name}"))?;
    match info.ggml_type {
        30 => Ok(bytemuck::cast_slice::<u8, u16>(raw).to_vec()),
        0 => Ok(bytemuck::cast_slice::<u8, f32>(raw)
            .iter()
            .map(|&v| bf16::from_f32(v).to_bits())
            .collect()),
        1 => Ok(bytemuck::cast_slice::<u8, u16>(raw)
            .iter()
            .map(|&b| bf16::from_f32(half::f16::from_bits(b).to_f32()).to_bits())
            .collect()),
        other => bail!("unsupported bf16 tensor ggml_type {other} for {name}"),
    }
}

fn read_mgx_f32(mgx: &MgxFile, name: &str) -> Result<Vec<f32>> {
    let (meta, raw) = mgx.tensor(name).with_context(|| format!("missing MGX vision tensor {name}"))?;
    match meta.dtype {
        DType::F32 => Ok(bytemuck::cast_slice::<u8, f32>(raw).to_vec()),
        DType::BF16 => Ok(bytemuck::cast_slice::<u8, u16>(raw)
            .iter()
            .map(|&b| bf16::from_bits(b).to_f32())
            .collect()),
        other => bail!("unexpected dtype {other:?} for {name}"),
    }
}

fn read_mgx_bf16(mgx: &MgxFile, name: &str) -> Result<Vec<u16>> {
    let (meta, raw) = mgx.tensor(name).with_context(|| format!("missing MGX vision tensor {name}"))?;
    match meta.dtype {
        DType::BF16 => Ok(bytemuck::cast_slice::<u8, u16>(raw).to_vec()),
        DType::F32 => Ok(bytemuck::cast_slice::<u8, f32>(raw)
            .iter()
            .map(|&v| bf16::from_f32(v).to_bits())
            .collect()),
        other => bail!("unexpected dtype {other:?} for {name}"),
    }
}

fn store_blob(gpu: &Gpu, data: &[u8], host_stream: bool) -> Result<(BlobStore, usize, usize)> {
    if host_stream {
        let mut hb = HostBuf::new(data.len().max(64), false)?;
        hb.as_mut_slice::<u8>()[..data.len()].copy_from_slice(data);
        Ok((BlobStore::Host(hb), 0, data.len()))
    } else {
        let b = gpu.upload(data)?;
        let n = b.bytes;
        Ok((BlobStore::Dev(b), n, 0))
    }
}

impl CudaVisionTower {
    pub fn pick_gpu_and_mode(n_ranks: usize) -> (usize, bool) {
        let rcfg = RuntimeConfig::global();
        let host_stream = rcfg.vision_host;
        let gpu_idx = rcfg
            .vision_gpu
            .filter(|&i| i < n_ranks)
            .unwrap_or_else(|| {
                if host_stream {
                    0 // GPU 0 has faster PCIe x8 for host streaming (~125 MB VRAM only)
                } else if n_ranks >= 2 {
                    1 // GPU 1 has more free VRAM for GPU-resident weights
                } else {
                    0
                }
            });
        (gpu_idx, host_stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_tower(
        gpu: &Gpu,
        gpu_ordinal: usize,
        host_stream: bool,
        interleaved_rope: bool,
        swap_pos_wh: bool,
        fmt_tag: &str,
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        head_dim: usize,
        out_hidden_size: usize,
        projector_hidden_size: usize,
        text_hidden_size: usize,
        layer_norm_eps: f32,
        text_rms_norm_eps: f32,
        is_full_attn: Vec<bool>,
        k: VisionKernels,
        patch_img_w: Buf,
        pos_embed: Buf,
        ln_pre_w: Buf,
        ln_pre_b: Buf,
        ln_post_w: Buf,
        ln_post_b: Buf,
        layers: Vec<VisionLayer>,
        mm0: MmProjMat,
        mm1: MmProjMat,
        mm2: MmProjMat,
        mut vram_bytes: usize,
        host_bytes: usize,
        max_layer_blob: usize,
        max_deq_elems: usize,
    ) -> Result<Self> {
        let max_deq_elems = max_deq_elems
            .max(projector_hidden_size * out_hidden_size)
            .max(projector_hidden_size * projector_hidden_size)
            .max(text_hidden_size * projector_hidden_size);
        let max_quant_mm_bytes = [&mm0, &mm1, &mm2]
            .iter()
            .filter(|m| m.ggml_type != 30)
            .map(|m| m.bytes)
            .max()
            .unwrap_or(0);
        let max_stage_bytes = max_layer_blob.max(max_quant_mm_bytes);

        let stage = if host_stream {
            let s0 = gpu.alloc(max_stage_bytes)?;
            let s1 = gpu.alloc(max_stage_bytes)?;
            vram_bytes += s0.bytes + s1.bytes;
            [Some(s0), Some(s1)]
        } else {
            [None, None]
        };
        let deq_bf16 = gpu.alloc(max_deq_elems * 2)?;
        vram_bytes += deq_bf16.bytes;

        let ev_copy = [gpu.event()?, gpu.event()?];
        let ev_use = [gpu.event()?, gpu.event()?];

        let mode_str = if host_stream {
            format!(
                "Host-RAM double-buffered stream ({:.2} GB RAM, {:.0} MB permanent GPU{gpu_ordinal} VRAM)",
                host_bytes as f64 / 1e9,
                vram_bytes as f64 / 1e6
            )
        } else {
            format!("GPU{gpu_ordinal}-resident ({:.2} GB VRAM)", vram_bytes as f64 / 1e9)
        };
        eprintln!(
            "[mgx-cuda] Vision tower loaded ({fmt_tag}): {num_hidden_layers}L ViT-G/14 ({mode_str}, swap_pos_wh={swap_pos_wh})"
        );

        Ok(Self {
            gpu_ordinal,
            host_stream,
            vram_bytes,
            host_bytes,
            interleaved_rope,
            swap_pos_wh,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            head_dim,
            out_hidden_size,
            projector_hidden_size,
            text_hidden_size,
            layer_norm_eps,
            text_rms_norm_eps,
            is_full_attn,
            k,
            patch_img_w,
            pos_embed,
            ln_pre_w,
            ln_pre_b,
            ln_post_w,
            ln_post_b,
            layers,
            mm0,
            mm1,
            mm2,
            stage,
            ctx: gpu.ctx,
            ev_copy,
            ev_use,
            deq_bf16,
            cache: Mutex::new(VecDeque::with_capacity(16)),
        })
    }

    pub fn load_gguf(
        gpu: &Gpu,
        gpu_ordinal: usize,
        host_stream: bool,
        gf: &GgufFile,
        text_hidden_size: usize,
        text_rms_norm_eps: f32,
    ) -> Result<Self> {
        gpu.bind();
        let k = VisionKernels::load(gpu)?;

        let hidden_size = gguf_u32(gf, "clip.vision.embedding_length", 1536);
        let intermediate_size = gguf_u32(gf, "clip.vision.feed_forward_length", 8960);
        let num_hidden_layers = gguf_u32(gf, "clip.vision.block_count", 50);
        let num_attention_heads = gguf_u32(gf, "clip.vision.attention.head_count", 16);
        let head_dim = hidden_size / num_attention_heads;
        let layer_norm_eps = gguf_f32(gf, "clip.vision.attention.layer_norm_epsilon", 1e-5);
        let merge_size = gguf_u32(gf, "clip.vision.spatial_merge_size", 2);
        let out_hidden_size = hidden_size * merge_size * merge_size; // 6144

        let (mm0_info, mm0_raw) = gf.tensor("mm.0.weight").context("missing mm.0.weight")?;
        let (mm1_info, mm1_raw) = gf.tensor("mm.1.weight").context("missing mm.1.weight")?;
        let (mm2_info, mm2_raw) = gf.tensor("mm.2.weight").context("missing mm.2.weight")?;
        let projector_hidden_size = mm0_info.dims[1]; // 4096
        let mm2_out = mm2_info.dims[1];
        anyhow::ensure!(
            mm2_out == text_hidden_size,
            "mmproj projection dim {mm2_out} != target text hidden_size {text_hidden_size}"
        );

        // Muse-Glimmer-1.5 vision attention pattern: every 4th layer + final layer is full_attention.
        let is_full_attn: Vec<bool> = (0..num_hidden_layers)
            .map(|l| (l % 4 == 3) || (l == num_hidden_layers - 1))
            .collect();

        // Patch embed: fold temporal_patch_size=2 (v.patch_embd.weight + v.patch_embd.weight.1)
        // into [D, 608] BF16 matching `mgx_core::vision::patchify_rgb_u8`.
        let pe0 = read_gguf_f32(gf, "v.patch_embd.weight")?;
        let pe1 = if gf.tensors.contains_key("v.patch_embd.weight.1") {
            Some(read_gguf_f32(gf, "v.patch_embd.weight.1")?)
        } else {
            None
        };
        anyhow::ensure!(
            pe0.len() == hidden_size * VIS_PATCH_K_LIVE,
            "unexpected patch_embd len {} != {}",
            pe0.len(),
            hidden_size * VIS_PATCH_K_LIVE
        );
        let mut pe_pad = vec![0u16; hidden_size * VIS_PATCH_K_PAD];
        for r in 0..hidden_size {
            let src0 = &pe0[r * VIS_PATCH_K_LIVE..(r + 1) * VIS_PATCH_K_LIVE];
            let dst = &mut pe_pad[r * VIS_PATCH_K_PAD..r * VIS_PATCH_K_PAD + VIS_PATCH_K_LIVE];
            if let Some(p1) = &pe1 {
                let src1 = &p1[r * VIS_PATCH_K_LIVE..(r + 1) * VIS_PATCH_K_LIVE];
                for c in 0..VIS_PATCH_K_LIVE {
                    dst[c] = bf16::from_f32(src0[c] + src1[c]).to_bits();
                }
            } else {
                for c in 0..VIS_PATCH_K_LIVE {
                    dst[c] = bf16::from_f32(src0[c]).to_bits();
                }
            }
        }
        let patch_img_w = gpu.upload(&pe_pad)?;
        let pos_embed = gpu.upload(&read_gguf_bf16(gf, "v.position_embd.weight")?)?;
        let ln_pre_w = gpu.upload(&read_gguf_f32(gf, "v.pre_ln.weight")?)?;
        let ln_pre_b = gpu.upload(&read_gguf_f32(gf, "v.pre_ln.bias")?)?;
        let ln_post_w = gpu.upload(&read_gguf_f32(gf, "v.post_ln.weight")?)?;
        let ln_post_b = gpu.upload(&read_gguf_f32(gf, "v.post_ln.bias")?)?;

        let mut vram_bytes = patch_img_w.bytes
            + pos_embed.bytes
            + ln_pre_w.bytes
            + ln_pre_b.bytes
            + ln_post_w.bytes
            + ln_post_b.bytes;
        let mut host_bytes = 0usize;

        let mut layers = Vec::with_capacity(num_hidden_layers);
        let mut max_layer_blob = 0usize;
        let mut max_deq_elems = 0usize;

        for l in 0..num_hidden_layers {
            let p = format!("v.blk.{l}");
            let norm1_w = gpu.upload(&read_gguf_f32(gf, &format!("{p}.ln1.weight"))?)?;
            let norm1_b = gpu.upload(&read_gguf_f32(gf, &format!("{p}.ln1.bias"))?)?;
            let norm2_w = gpu.upload(&read_gguf_f32(gf, &format!("{p}.ln2.weight"))?)?;
            let norm2_b = gpu.upload(&read_gguf_f32(gf, &format!("{p}.ln2.bias"))?)?;
            let q_b = gpu.upload(&read_gguf_f32(gf, &format!("{p}.attn_q.bias"))?)?;
            let k_b = gpu.upload(&read_gguf_f32(gf, &format!("{p}.attn_k.bias"))?)?;
            let v_b = gpu.upload(&read_gguf_f32(gf, &format!("{p}.attn_v.bias"))?)?;
            let o_b = gpu.upload(&read_gguf_f32(gf, &format!("{p}.attn_out.bias"))?)?;
            let fc1_b = gpu.upload(&read_gguf_f32(gf, &format!("{p}.ffn_up.bias"))?)?;
            let fc2_b = gpu.upload(&read_gguf_f32(gf, &format!("{p}.ffn_down.bias"))?)?;
            vram_bytes += norm1_w.bytes
                + norm1_b.bytes
                + norm2_w.bytes
                + norm2_b.bytes
                + q_b.bytes
                + k_b.bytes
                + v_b.bytes
                + o_b.bytes
                + fc1_b.bytes
                + fc2_b.bytes;

            let (qi, qr) = gf.tensor(&format!("{p}.attn_q.weight"))?;
            let (ki, kr) = gf.tensor(&format!("{p}.attn_k.weight"))?;
            let (vi, vr) = gf.tensor(&format!("{p}.attn_v.weight"))?;
            let (oi, or) = gf.tensor(&format!("{p}.attn_out.weight"))?;
            let (u1i, u1r) = gf.tensor(&format!("{p}.ffn_up.weight"))?;
            let (d2i, d2r) = gf.tensor(&format!("{p}.ffn_down.weight"))?;

            let mut packed = Vec::new();
            let mut push_mat = |raw: &[u8], ggml_type: u32, n: usize, k_in: usize| -> MatSlice {
                let off = align64(packed.len());
                packed.resize(off, 0);
                packed.extend_from_slice(raw);
                max_deq_elems = max_deq_elems.max(n * k_in);
                MatSlice {
                    off,
                    ggml_type,
                    n,
                    k: k_in,
                }
            };
            let q = push_mat(qr, qi.ggml_type, hidden_size, hidden_size);
            let k_m = push_mat(kr, ki.ggml_type, hidden_size, hidden_size);
            let v = push_mat(vr, vi.ggml_type, hidden_size, hidden_size);
            let o = push_mat(or, oi.ggml_type, hidden_size, hidden_size);
            let fc1 = push_mat(u1r, u1i.ggml_type, intermediate_size, hidden_size);
            let fc2 = push_mat(d2r, d2i.ggml_type, hidden_size, intermediate_size);
            let blob_bytes = align64(packed.len());
            packed.resize(blob_bytes, 0);
            max_layer_blob = max_layer_blob.max(blob_bytes);

            let (blob, vb, hb) = store_blob(gpu, &packed, host_stream)?;
            vram_bytes += vb;
            host_bytes += hb;

            layers.push(VisionLayer {
                norm1_w,
                norm1_b,
                norm2_w,
                norm2_b,
                q_b,
                k_b,
                v_b,
                o_b,
                fc1_b,
                fc2_b,
                q,
                k: k_m,
                v,
                o,
                fc1,
                fc2,
                blob,
                blob_bytes,
            });
        }

        let load_mm = |raw: &[u8], ggml_type: u32, n: usize, k_in: usize| -> Result<(MmProjMat, usize, usize)> {
            let (store, vb, hb) = store_blob(gpu, raw, host_stream)?;
            Ok((
                MmProjMat {
                    ggml_type,
                    n,
                    k: k_in,
                    bytes: raw.len(),
                    store,
                },
                vb,
                hb,
            ))
        };
        let (mm0, vb0, hb0) = load_mm(mm0_raw, mm0_info.ggml_type, projector_hidden_size, out_hidden_size)?;
        let (mm1, vb1, hb1) = load_mm(mm1_raw, mm1_info.ggml_type, projector_hidden_size, projector_hidden_size)?;
        let (mm2, vb2, hb2) = load_mm(mm2_raw, mm2_info.ggml_type, text_hidden_size, projector_hidden_size)?;
        vram_bytes += vb0 + vb1 + vb2;
        host_bytes += hb0 + hb1 + hb2;

        let swap_pos_wh = matches!(
            gf.metadata.get("clip.vision.projector_type"),
            Some(GgufValue::Str(s)) if s == "muse-glimmer"
        );
        Self::finalize_tower(
            gpu,
            gpu_ordinal,
            host_stream,
            true,
            swap_pos_wh,
            "GGUF",
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            head_dim,
            out_hidden_size,
            projector_hidden_size,
            text_hidden_size,
            layer_norm_eps,
            text_rms_norm_eps,
            is_full_attn,
            k,
            patch_img_w,
            pos_embed,
            ln_pre_w,
            ln_pre_b,
            ln_post_w,
            ln_post_b,
            layers,
            mm0,
            mm1,
            mm2,
            vram_bytes,
            host_bytes,
            max_layer_blob,
            max_deq_elems,
        )
    }

    pub fn load_mgx(
        gpu: &Gpu,
        gpu_ordinal: usize,
        host_stream: bool,
        mgx: &MgxFile,
        text_hidden_size: usize,
        text_rms_norm_eps: f32,
    ) -> Result<Self> {
        gpu.bind();
        let k = VisionKernels::load(gpu)?;

        let vc = &mgx.header.config;
        let meta = &mgx.header.metadata;
        let hidden_size = vc.get("hidden_size").and_then(|v| v.as_u64()).unwrap_or(1536) as usize;
        let intermediate_size = vc.get("intermediate_size").and_then(|v| v.as_u64()).unwrap_or(8960) as usize;
        let num_hidden_layers = vc.get("num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(50) as usize;
        let num_attention_heads = vc.get("num_attention_heads").and_then(|v| v.as_u64()).unwrap_or(16) as usize;
        let head_dim = hidden_size / num_attention_heads;
        let layer_norm_eps = vc.get("layer_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-5) as f32;
        let out_hidden_size = meta.get("out_hidden_size").and_then(|v| v.as_u64()).unwrap_or(6144) as usize;
        let projector_hidden_size = meta.get("projector_hidden_size").and_then(|v| v.as_u64()).unwrap_or(4096) as usize;

        let is_full_attn: Vec<bool> = vc
            .get("layer_types")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().map(|x| x.as_str() == Some("full_attention")).collect())
            .unwrap_or_else(|| (0..num_hidden_layers).map(|l| (l % 4 == 3) || (l == num_hidden_layers - 1)).collect());

        let patch_img_w = gpu.upload(&read_mgx_bf16(mgx, "patch_embed_img.weight")?)?;
        let pos_embed = gpu.upload(&read_mgx_bf16(mgx, "pos_embed.weight")?)?;
        let ln_pre_w = gpu.upload(&read_mgx_f32(mgx, "ln_pre.weight")?)?;
        let ln_pre_b = gpu.upload(&read_mgx_f32(mgx, "ln_pre.bias")?)?;
        let ln_post_w = gpu.upload(&read_mgx_f32(mgx, "ln_post.weight")?)?;
        let ln_post_b = gpu.upload(&read_mgx_f32(mgx, "ln_post.bias")?)?;

        let mut vram_bytes = patch_img_w.bytes
            + pos_embed.bytes
            + ln_pre_w.bytes
            + ln_pre_b.bytes
            + ln_post_w.bytes
            + ln_post_b.bytes;
        let mut host_bytes = 0usize;

        let mut layers = Vec::with_capacity(num_hidden_layers);
        let mut max_layer_blob = 0usize;
        let mut max_deq_elems = 0usize;

        for l in 0..num_hidden_layers {
            let p = format!("layers.{l}");
            let norm1_w = gpu.upload(&read_mgx_f32(mgx, &format!("{p}.norm1.weight"))?)?;
            let norm1_b = gpu.upload(&read_mgx_f32(mgx, &format!("{p}.norm1.bias"))?)?;
            let norm2_w = gpu.upload(&read_mgx_f32(mgx, &format!("{p}.norm2.weight"))?)?;
            let norm2_b = gpu.upload(&read_mgx_f32(mgx, &format!("{p}.norm2.bias"))?)?;
            let qkv_b = read_mgx_f32(mgx, &format!("{p}.attn.qkv.bias"))?;
            let q_b = gpu.upload(&qkv_b[0..hidden_size])?;
            let k_b = gpu.upload(&qkv_b[hidden_size..2 * hidden_size])?;
            let v_b = gpu.upload(&qkv_b[2 * hidden_size..3 * hidden_size])?;
            let o_b = gpu.upload(&read_mgx_f32(mgx, &format!("{p}.attn.proj.bias"))?)?;
            let fc1_b = gpu.upload(&read_mgx_f32(mgx, &format!("{p}.mlp.fc1.bias"))?)?;
            let fc2_b = gpu.upload(&read_mgx_f32(mgx, &format!("{p}.mlp.fc2.bias"))?)?;
            vram_bytes += norm1_w.bytes
                + norm1_b.bytes
                + norm2_w.bytes
                + norm2_b.bytes
                + q_b.bytes
                + k_b.bytes
                + v_b.bytes
                + o_b.bytes
                + fc1_b.bytes
                + fc2_b.bytes;

            let qkv_w = read_mgx_bf16(mgx, &format!("{p}.attn.qkv.weight"))?;
            let qkv_b_bytes: &[u8] = bytemuck::cast_slice(&qkv_w);
            let mat_dd = hidden_size * hidden_size * 2;
            let ow = read_mgx_bf16(mgx, &format!("{p}.attn.proj.weight"))?;
            let fc1w = read_mgx_bf16(mgx, &format!("{p}.mlp.fc1.weight"))?;
            let fc2w = read_mgx_bf16(mgx, &format!("{p}.mlp.fc2.weight"))?;

            let mut packed = Vec::new();
            let mut push_bf16 = |raw: &[u8], n: usize, k_in: usize| -> MatSlice {
                let off = align64(packed.len());
                packed.resize(off, 0);
                packed.extend_from_slice(raw);
                max_deq_elems = max_deq_elems.max(n * k_in);
                MatSlice {
                    off,
                    ggml_type: 30,
                    n,
                    k: k_in,
                }
            };
            let q = push_bf16(&qkv_b_bytes[0..mat_dd], hidden_size, hidden_size);
            let k_m = push_bf16(&qkv_b_bytes[mat_dd..2 * mat_dd], hidden_size, hidden_size);
            let v = push_bf16(&qkv_b_bytes[2 * mat_dd..3 * mat_dd], hidden_size, hidden_size);
            let o = push_bf16(bytemuck::cast_slice(&ow), hidden_size, hidden_size);
            let fc1 = push_bf16(bytemuck::cast_slice(&fc1w), intermediate_size, hidden_size);
            let fc2 = push_bf16(bytemuck::cast_slice(&fc2w), hidden_size, intermediate_size);
            let blob_bytes = align64(packed.len());
            packed.resize(blob_bytes, 0);
            max_layer_blob = max_layer_blob.max(blob_bytes);

            let (blob, vb, hb) = store_blob(gpu, &packed, host_stream)?;
            vram_bytes += vb;
            host_bytes += hb;

            layers.push(VisionLayer {
                norm1_w,
                norm1_b,
                norm2_w,
                norm2_b,
                q_b,
                k_b,
                v_b,
                o_b,
                fc1_b,
                fc2_b,
                q,
                k: k_m,
                v,
                o,
                fc1,
                fc2,
                blob,
                blob_bytes,
            });
        }

        let load_mm_bf16 = |name: &str, n: usize, k_in: usize| -> Result<(MmProjMat, usize, usize)> {
            let v = read_mgx_bf16(mgx, name)?;
            let raw: &[u8] = bytemuck::cast_slice(&v);
            let (store, vb, hb) = store_blob(gpu, raw, host_stream)?;
            Ok((
                MmProjMat {
                    ggml_type: 30,
                    n,
                    k: k_in,
                    bytes: raw.len(),
                    store,
                },
                vb,
                hb,
            ))
        };
        let (mm0, vb0, hb0) = load_mm_bf16("adapter.fc1.weight", projector_hidden_size, out_hidden_size)?;
        let (mm1, vb1, hb1) = load_mm_bf16("adapter.fc2.weight", projector_hidden_size, projector_hidden_size)?;
        let (mm2, vb2, hb2) = load_mm_bf16("projection.weight", text_hidden_size, projector_hidden_size)?;
        vram_bytes += vb0 + vb1 + vb2;
        host_bytes += hb0 + hb1 + hb2;

        let swap_pos_wh = !vc
            .get("use_ij_pos_encoding")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        Self::finalize_tower(
            gpu,
            gpu_ordinal,
            host_stream,
            false,
            swap_pos_wh,
            "MGX",
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            head_dim,
            out_hidden_size,
            projector_hidden_size,
            text_hidden_size,
            layer_norm_eps,
            text_rms_norm_eps,
            is_full_attn,
            k,
            patch_img_w,
            pos_embed,
            ln_pre_w,
            ln_pre_b,
            ln_post_w,
            ln_post_b,
            layers,
            mm0,
            mm1,
            mm2,
            vram_bytes,
            host_bytes,
            max_layer_blob,
            max_deq_elems,
        )
    }

    fn dequant_to_bf16_ptr(&self, gpu: &Gpu, src_ptr: u64, ggml_type: u32, n: usize, k_in: usize) -> Result<u64> {
        if ggml_type == 30 {
            return Ok(src_ptr);
        }
        let total = n * k_in;
        match ggml_type {
            3 => {
                // Q4_1: 32 elems/block
                let blocks = total / 32;
                gpu.launch(
                    self.k.vis_dequant_q4_1_bf16,
                    ((blocks as u32).div_ceil(8), 1, 1),
                    128,
                    0,
                    &[Arg::P(src_ptr), Arg::P(self.deq_bf16.ptr), Arg::I(blocks as i32)],
                )?;
            }
            8 => {
                // Q8_0: 32 elems/block
                let blocks = total / 32;
                gpu.launch(
                    self.k.vis_dequant_q8_0_bf16,
                    ((blocks as u32).div_ceil(4), 1, 1),
                    128,
                    0,
                    &[Arg::P(src_ptr), Arg::P(self.deq_bf16.ptr), Arg::I(blocks as i32)],
                )?;
            }
            1 => {
                gpu.launch(
                    self.k.vis_dequant_f16_bf16,
                    ((total as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(src_ptr), Arg::P(self.deq_bf16.ptr), Arg::I(total as i32)],
                )?;
            }
            0 => {
                gpu.launch(
                    self.k.vis_dequant_f32_bf16,
                    ((total as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(src_ptr), Arg::P(self.deq_bf16.ptr), Arg::I(total as i32)],
                )?;
            }
            other => {
                let kern = self
                    .k
                    .ggml_deq
                    .get(&other)
                    .copied()
                    .ok_or_else(|| anyhow::anyhow!("unsupported vision ggml_type {other}"))?;
                gpu.launch(
                    kern,
                    (n as u32, 1, 1),
                    32,
                    0,
                    &[
                        Arg::P(src_ptr),
                        Arg::P(self.deq_bf16.ptr),
                        Arg::I(n as i32),
                        Arg::I(k_in as i32),
                    ],
                )?;
            }
        }
        Ok(self.deq_bf16.ptr)
    }

    fn mm_bf16_ptr(&self, gpu: &Gpu, mm: &MmProjMat) -> Result<u64> {
        match &mm.store {
            BlobStore::Dev(b) => self.dequant_to_bf16_ptr(gpu, b.ptr, mm.ggml_type, mm.n, mm.k),
            BlobStore::Host(hb) => {
                if mm.ggml_type == 30 {
                    // Stream BF16 projector matrix directly into reusable deq_bf16 (0 extra staging VRAM!)
                    gpu.htod_ptr(self.deq_bf16.ptr, hb.host_ptr(), mm.bytes)?;
                    Ok(self.deq_bf16.ptr)
                } else {
                    let st0 = self.stage[0].as_ref().unwrap();
                    gpu.htod_ptr(st0.ptr, hb.host_ptr(), mm.bytes)?;
                    self.dequant_to_bf16_ptr(gpu, st0.ptr, mm.ggml_type, mm.n, mm.k)
                }
            }
        }
    }

    pub fn encode_image_raw(&self, gpu: &Gpu, raw_bytes: &[u8]) -> Result<Arc<EncodedImage>> {
        let key = (hash_image_bytes(raw_bytes), raw_bytes.len());
        if let Ok(mut cache) = self.cache.lock() {
            if let Some(pos) = cache.iter().position(|(h, l, _)| (*h, *l) == key) {
                let item = cache.remove(pos).unwrap();
                let res = item.2.clone();
                cache.push_front(item);
                return Ok(res);
            }
        }
        let (patches, grid_h, grid_w) = preprocess_image_bytes(raw_bytes, VIS_MAX_IMAGE_TOKENS)?;
        let enc = Arc::new(self.encode_patches_raw(gpu, &patches, grid_h, grid_w)?);
        if let Ok(mut cache) = self.cache.lock() {
            if cache.len() >= 16 {
                cache.pop_back();
            }
            cache.push_front((key.0, key.1, enc.clone()));
        }
        Ok(enc)
    }

    pub fn encode_patches_raw(
        &self,
        gpu: &Gpu,
        patches_bf16: &[u16],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<EncodedImage> {
        let t0 = Instant::now();
        gpu.bind();

        let geom = compute_vision_geometry_with(grid_h, grid_w, self.swap_pos_wh);
        let n = geom.n_patches;
        let n_pad = geom.n_pad;
        let n_tok = geom.n_tokens;
        let d = self.hidden_size;
        let inter = self.intermediate_size;
        let oh = self.out_hidden_size;
        let ph = self.projector_hidden_size;
        let th = self.text_hidden_size;
        let attn_scale = 1.0f32 / (self.head_dim as f32).sqrt();

        // Start async prefetch of layer 0 on side_stream immediately so it overlaps with patch_embed + uploads!
        if self.host_stream && !self.layers.is_empty() {
            if let BlobStore::Host(hb) = &self.layers[0].blob {
                let st0 = self.stage[0].as_ref().unwrap();
                gpu.htod_ptr_side(st0.ptr, hb.host_ptr(), self.layers[0].blob_bytes)?;
                gpu.record(self.ev_copy[0], true)?;
            }
        }

        // Transient scratch buffers (dropped immediately on return -> ~125 MB idle VRAM!)
        let d_patches = gpu.upload(&patches_bf16[..n_pad * VIS_PATCH_K_PAD])?;
        let d_interp_idx = gpu.upload(&geom.interp_idx)?;
        let d_interp_wt = gpu.upload(&geom.interp_wt)?;
        let d_win_idx = gpu.upload(&geom.win_idx)?;
        let d_rev_idx = gpu.upload(&geom.rev_idx)?;
        let d_cos_sin = gpu.upload(&geom.cos_sin)?;
        let d_win_tiles = gpu.upload(&geom.win_tiles)?;
        let d_full_tiles = gpu.upload(&geom.full_tiles)?;

        let d_patch_out = gpu.alloc(n_pad * d * 2)?;
        let d_x = gpu.alloc(n_pad * d * 2)?;
        let d_x_norm = gpu.alloc(n_pad * d * 2)?;
        let d_q_buf = gpu.alloc(n_pad * d * 2)?;
        let d_k_buf = gpu.alloc(n_pad * d * 2)?;
        let d_v_buf = gpu.alloc(n_pad * d * 2)?;
        let d_q_h = gpu.alloc(self.num_attention_heads * n_pad * self.head_dim * 2)?;
        let d_k_h = gpu.alloc(self.num_attention_heads * n_pad * self.head_dim * 2)?;
        let d_v_h = gpu.alloc(self.num_attention_heads * n_pad * self.head_dim * 2)?;
        let d_attn_out = gpu.alloc(n_pad * d * 2)?;
        let d_tmp_d = gpu.alloc(n_pad * d * 2)?;
        let mlp_cm = n.min(MLP_CHUNK_M);
        let d_ff_mid = gpu.alloc(mlp_cm * inter * 2)?;

        // 1. PatchEmbed: [N, 608] x [1536, 608]^T -> d_patch_out [N, 1536]
        gpu.gemm_bf16_out(d_patches.ptr, self.patch_img_w.ptr, d_patch_out.ptr, n, VIS_PATCH_K_PAD, d, d)?;

        // 2. Fused 2D bilinear PosEmbed + ln_pre + Window Permutation -> d_x [N, 1536]
        gpu.launch(
            self.k.vis_add_pos_ln_pre_window_perm,
            (n as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(d_patch_out.ptr),
                Arg::P(self.pos_embed.ptr),
                Arg::P(d_interp_idx.ptr),
                Arg::P(d_interp_wt.ptr),
                Arg::P(d_win_idx.ptr),
                Arg::P(self.ln_pre_w.ptr),
                Arg::P(self.ln_pre_b.ptr),
                Arg::P(d_x.ptr),
                Arg::I(n as i32),
                Arg::I(d as i32),
                Arg::F(self.layer_norm_eps),
            ],
        )?;

        // 3. All 50 ViT-G/14 layers with double-buffered Host-RAM streaming!
        let n_win_tiles = geom.win_tiles.len() as u32;
        let n_full_tiles = geom.full_tiles.len() as u32;
        for l in 0..self.num_hidden_layers {
            let vl = &self.layers[l];
            let cur = l & 1;
            let nxt = 1 - cur;

            let base_ptr = if self.host_stream {
                gpu.wait_event(self.ev_copy[cur], false)?;
                if l + 1 < self.num_hidden_layers {
                    if l >= 1 {
                        gpu.wait_event(self.ev_use[nxt], true)?;
                    }
                    if let BlobStore::Host(hb_nxt) = &self.layers[l + 1].blob {
                        let st_nxt = self.stage[nxt].as_ref().unwrap();
                        gpu.htod_ptr_side(st_nxt.ptr, hb_nxt.host_ptr(), self.layers[l + 1].blob_bytes)?;
                        gpu.record(self.ev_copy[nxt], true)?;
                    }
                }
                self.stage[cur].as_ref().unwrap().ptr
            } else if let BlobStore::Dev(b) = &vl.blob {
                b.ptr
            } else {
                unreachable!()
            };

            // norm1(x) -> x_norm
            gpu.launch(
                self.k.vis_layernorm_bf16,
                (n as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(d_x.ptr),
                    Arg::P(vl.norm1_w.ptr),
                    Arg::P(vl.norm1_b.ptr),
                    Arg::P(d_x_norm.ptr),
                    Arg::I(n as i32),
                    Arg::I(d as i32),
                    Arg::F(self.layer_norm_eps),
                ],
            )?;

            // Q, K, V projections
            let qw = self.dequant_to_bf16_ptr(gpu, base_ptr + vl.q.off as u64, vl.q.ggml_type, vl.q.n, vl.q.k)?;
            gpu.gemm_bf16_out(d_x_norm.ptr, qw, d_q_buf.ptr, n, d, d, d)?;

            let kw = self.dequant_to_bf16_ptr(gpu, base_ptr + vl.k.off as u64, vl.k.ggml_type, vl.k.n, vl.k.k)?;
            gpu.gemm_bf16_out(d_x_norm.ptr, kw, d_k_buf.ptr, n, d, d, d)?;

            let vw = self.dequant_to_bf16_ptr(gpu, base_ptr + vl.v.off as u64, vl.v.ggml_type, vl.v.n, vl.v.k)?;
            gpu.gemm_bf16_out(d_x_norm.ptr, vw, d_v_buf.ptr, n, d, d, d)?;

            // Fused QKV bias + 2D axial RoPE + head-major transpose + tail zeroing
            gpu.launch(
                self.k.vis_qkv_bias_rope_transpose,
                (n_pad as u32, 1, 1),
                192,
                0,
                &[
                    Arg::P(d_q_buf.ptr),
                    Arg::P(d_k_buf.ptr),
                    Arg::P(d_v_buf.ptr),
                    Arg::P(vl.q_b.ptr),
                    Arg::P(vl.k_b.ptr),
                    Arg::P(vl.v_b.ptr),
                    Arg::P(d_cos_sin.ptr),
                    Arg::P(d_q_h.ptr),
                    Arg::P(d_k_h.ptr),
                    Arg::P(d_v_h.ptr),
                    Arg::I(n as i32),
                    Arg::I(n_pad as i32),
                    Arg::I(if self.interleaved_rope { 1 } else { 0 }),
                ],
            )?;

            // Native BF16 TC Bidirectional FlashAttention-2 (window or full)
            let is_full = self.is_full_attn[l];
            let (tiles_ptr, nt) = if is_full {
                (d_full_tiles.ptr, n_full_tiles)
            } else {
                (d_win_tiles.ptr, n_win_tiles)
            };
            gpu.launch(
                self.k.vis_attn_tc_hd96,
                (nt, self.num_attention_heads as u32, 1),
                128,
                0,
                &[
                    Arg::P(d_q_h.ptr),
                    Arg::P(d_k_h.ptr),
                    Arg::P(d_v_h.ptr),
                    Arg::P(tiles_ptr),
                    Arg::P(d_attn_out.ptr),
                    Arg::I(n_pad as i32),
                    Arg::F(attn_scale),
                ],
            )?;

            // Out-proj + bias + residual: x += attn_out @ o_w^T + o_b
            let ow = self.dequant_to_bf16_ptr(gpu, base_ptr + vl.o.off as u64, vl.o.ggml_type, vl.o.n, vl.o.k)?;
            gpu.gemm_bf16_out(d_attn_out.ptr, ow, d_tmp_d.ptr, n, d, d, d)?;
            let nd_elems = (n * d) as u32;
            gpu.launch(
                self.k.vis_epilogue_bf16,
                (nd_elems.div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(d_tmp_d.ptr),
                    Arg::P(vl.o_b.ptr),
                    Arg::P(d_x.ptr),
                    Arg::I(n as i32),
                    Arg::I(d as i32),
                    Arg::I(2),
                ],
            )?;

            // norm2(x) -> x_norm
            gpu.launch(
                self.k.vis_layernorm_bf16,
                (n as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(d_x.ptr),
                    Arg::P(vl.norm2_w.ptr),
                    Arg::P(vl.norm2_b.ptr),
                    Arg::P(d_x_norm.ptr),
                    Arg::I(n as i32),
                    Arg::I(d as i32),
                    Arg::F(self.layer_norm_eps),
                ],
            )?;

            // Chunked MLP: caps ff_mid scratch at 36 MB even for 4K images!
            let mut off = 0usize;
            while off < n {
                let cm = (n - off).min(MLP_CHUNK_M);
                let row_off_b = (off * d * 2) as u64;

                let w1 = self.dequant_to_bf16_ptr(
                    gpu,
                    base_ptr + vl.fc1.off as u64,
                    vl.fc1.ggml_type,
                    vl.fc1.n,
                    vl.fc1.k,
                )?;
                gpu.gemm_bf16_out(d_x_norm.ptr + row_off_b, w1, d_ff_mid.ptr, cm, d, inter, inter)?;
                let ni_elems = (cm * inter) as u32;
                gpu.launch(
                    self.k.vis_epilogue_bf16,
                    (ni_elems.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(d_ff_mid.ptr),
                        Arg::P(vl.fc1_b.ptr),
                        Arg::P(0),
                        Arg::I(cm as i32),
                        Arg::I(inter as i32),
                        Arg::I(3),
                    ],
                )?;

                let w2 = self.dequant_to_bf16_ptr(
                    gpu,
                    base_ptr + vl.fc2.off as u64,
                    vl.fc2.ggml_type,
                    vl.fc2.n,
                    vl.fc2.k,
                )?;
                gpu.gemm_bf16_out(d_ff_mid.ptr, w2, d_tmp_d.ptr + row_off_b, cm, inter, d, d)?;
                let ncm_elems = (cm * d) as u32;
                gpu.launch(
                    self.k.vis_epilogue_bf16,
                    (ncm_elems.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(d_tmp_d.ptr + row_off_b),
                        Arg::P(vl.fc2_b.ptr),
                        Arg::P(d_x.ptr + row_off_b),
                        Arg::I(cm as i32),
                        Arg::I(d as i32),
                        Arg::I(2),
                    ],
                )?;

                off += cm;
            }

            if self.host_stream {
                gpu.record(self.ev_use[cur], false)?;
            }
        }

        // Release large attention scratch before allocating adapter/projection buffers
        drop(d_ff_mid);
        drop(d_q_h);
        drop(d_k_h);
        drop(d_v_h);
        drop(d_q_buf);
        drop(d_k_buf);
        drop(d_v_buf);
        drop(d_attn_out);
        drop(d_tmp_d);
        drop(d_x_norm);
        drop(d_patch_out);

        // 4. Fused Reverse Permute + ln_post + Channel-Major 2x2 Pixel Shuffle -> [N_tok, 6144]
        let d_shuffle = gpu.alloc(n_tok * oh * 2)?;
        gpu.launch(
            self.k.vis_reverse_ln_post_shuffle,
            (n_tok as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(d_x.ptr),
                Arg::P(d_rev_idx.ptr),
                Arg::P(self.ln_post_w.ptr),
                Arg::P(self.ln_post_b.ptr),
                Arg::P(d_shuffle.ptr),
                Arg::I(grid_h as i32),
                Arg::I(grid_w as i32),
                Arg::I(d as i32),
                Arg::F(self.layer_norm_eps),
            ],
        )?;
        drop(d_x);

        // 5. Adapter (6144 -> 4096 -> 4096, exact GELU each) + Projection (4096 -> 6656)
        let d_ad1 = gpu.alloc(n_tok * ph * 2)?;
        let d_ad2 = gpu.alloc(n_tok * ph * 2)?;
        let d_emb = gpu.alloc(n_tok * th * 2)?;

        let w_mm0 = self.mm_bf16_ptr(gpu, &self.mm0)?;
        gpu.gemm_bf16_out(d_shuffle.ptr, w_mm0, d_ad1.ptr, n_tok, oh, ph, ph)?;
        gpu.launch(
            self.k.vis_epilogue_bf16,
            (((n_tok * ph) as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(d_ad1.ptr),
                Arg::P(0),
                Arg::P(0),
                Arg::I(n_tok as i32),
                Arg::I(ph as i32),
                Arg::I(4),
            ],
        )?;

        let w_mm1 = self.mm_bf16_ptr(gpu, &self.mm1)?;
        gpu.gemm_bf16_out(d_ad1.ptr, w_mm1, d_ad2.ptr, n_tok, ph, ph, ph)?;
        gpu.launch(
            self.k.vis_epilogue_bf16,
            (((n_tok * ph) as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(d_ad2.ptr),
                Arg::P(0),
                Arg::P(0),
                Arg::I(n_tok as i32),
                Arg::I(ph as i32),
                Arg::I(4),
            ],
        )?;

        let w_mm2 = self.mm_bf16_ptr(gpu, &self.mm2)?;
        gpu.gemm_bf16_out(d_ad2.ptr, w_mm2, d_emb.ptr, n_tok, ph, th, th)?;

        // 6. perception_emb_norm (parameter-free RMSNorm eps=1e-5 in-place on emb_out!)
        gpu.launch(
            self.k.embed_norm_bf16,
            (n_tok as u32, 1, 1),
            256,
            0,
            &[Arg::P(d_emb.ptr), Arg::I(th as i32), Arg::F(self.text_rms_norm_eps)],
        )?;

        let embeds_bf16 = gpu.download::<u16>(d_emb.ptr, n_tok * th)?;
        let encode_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "[mgx-cuda] vision encode {grid_h}x{grid_w} ({n} patches -> {n_tok} tok): {encode_ms:.1} ms (host_stream={})",
            self.host_stream
        );

        Ok(EncodedImage {
            grid_h,
            grid_w,
            n_tokens: n_tok,
            embeds_bf16,
            encode_ms,
        })
    }
}
