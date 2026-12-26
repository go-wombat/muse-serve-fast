//! DFlash-2 weight loading (`.mgx` INT4 FQ4 and `.gguf` NVFP4) and scratch allocation.

use anyhow::{bail, Result};
use mgx_core::{DType, GgufFile, HostEmbedTable, MgxFile};

use crate::config::RuntimeConfig;
use crate::gpu::{Buf, Gpu, HostBuf};
use crate::model::{MAX_CHUNK_M, SWA_RING_CAP};
use crate::weights::{
    load_bf16_buf_gguf, load_f32_as_bf16_buf_gguf, load_f32_buf, load_f32_buf_gguf,
    quantize_bf16_to_fq4, quantize_bf16_to_nvfp4, repack_fq4_slice, repack_nvfp4_slice, upload_fq4,
    upload_nvfp4, QuantMatrix, Q2_SCREEN_CTAS,
};

use super::*;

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
        let rt = RuntimeConfig::global();
        let n_grp_i = i_full / 256;
        let peer_groups = rt.df_peer_groups.clamp(16, n_grp_i - 16);
        let peer_i = if gpu1.is_some() { peer_groups * 256 } else { 0 };
        let local_i = i_full - peer_i;
        let use_q_kproj = rt.df_kproj_fq4;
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
        let sel_pin_host = rt.df_selector_host;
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
        let head_mode = if rt.q2_head_fq4 { "Q2" } else { "FQ4" };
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
        let rt = RuntimeConfig::global();
        let n_grp_i = i_full / 256;
        let peer_groups = rt.df_peer_groups.clamp(16, n_grp_i - 16);
        let peer_i = if gpu1.is_some() { peer_groups * 256 } else { 0 };
        let local_i = i_full - peer_i;
        let use_q_kproj = rt.df_kproj_fq4;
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
        let sel_pin_host = rt.df_selector_host;
        let sel_pred = load_selector_gguf(gpu0, draft_gf, "selector_predecessor.weight", sel_pin_host)?;
        let sel_succ = load_selector_gguf(gpu0, draft_gf, "selector_successor.weight", sel_pin_host)?;

        let batch_slots: usize = rt.resolve_batch_slots(65536);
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
}
