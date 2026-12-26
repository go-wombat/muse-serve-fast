//! Per-stage GPU0 CUDA-event timing breakdown and debug helpers.

use super::*;

impl MgxEngine {

    pub fn debug_last_h8(&self, m: usize) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let off = (m - 1) * h * 2;
        let raw: Vec<u16> = self.ranks[0].gpu.download(self.ranks[0].s.h.ptr + off as u64, 8)?;
        Ok(raw.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect())
    }

    /// Per-stage GPU0 CUDA-event timing breakdown over all 52 layers + lm_head (no graphs).
    pub fn profile_breakdown(&mut self, m: usize) -> Result<Vec<(String, f32)>> {
        let h = self.cfg.hidden_size;
        let start_pos = self.pos;
        let tokens = vec![1000u32; m];
        {
            let dst: &mut [u16] = self.host_stage.as_mut_slice();
            self.embed.gather_into(&tokens, &mut dst[..m * h]);
        }
        let pos_i32 = start_pos as i32;
        let pos_last_i32 = (start_pos + m - 1) as i32;
        for rs in &self.ranks {
            rs.gpu.htod_ptr(rs.s.h.ptr, self.host_stage.host_ptr(), m * h * 2)?;
            rs.gpu.htod_async(rs.s.pos_dev.ptr, &[pos_i32])?;
            if m > 32 {
                rs.gpu.htod_async(rs.s.pos_dev_arr.ptr, &[pos_last_i32])?;
            }
        }
        let n_splits = Self::choose_splits(start_pos + m, m);
        let flag_val = self.exchange.as_mut().map(|e| e.next_epoch()).unwrap_or(1);

        let n_layers = self.cfg.num_hidden_layers;
        // 10 stages per layer + emb+in0 + lm_head + topk
        let n_ev = 2 + n_layers * 10 + 2;
        let mut evs = Vec::with_capacity(n_ev);
        for _ in 0..n_ev {
            evs.push(self.ranks[0].gpu.timed_event()?);
        }

        let cfg = &self.cfg;
        let ex = self.exchange.as_ref();
        let tp = self.ranks[0].w.tp_size;
        let n_q = cfg.num_attention_heads / tp;
        let n_kv = cfg.num_key_value_heads / tp;
        let i_loc = cfg.intermediate_size / tp;
        let scale = cfg.attn_scale();
        let swa = cfg.sliding_window;
        let rcfg = RuntimeConfig::global();
        let default_q6: u8 = if self.ranks[0].w.is_nvfp4 { 2 } else { 0 };
        let tp2_q6_mode: u8 = rcfg.tp2_q6_mode.unwrap_or(default_q6);
        let tp2_q4_mode: u8 = rcfg.tp2_q4_mode;
        let attn_wc_mode: u8 = if m < 4 { 1 } else if tp2_q6_mode >= 1 { 6 } else if tp2_q4_mode == 1 { 4 } else { 2 };
        let mlp_wc_mode: u8 = if m < 4 { 1 } else if tp2_q6_mode == 2 { 6 } else if tp2_q4_mode == 1 || tp2_q4_mode == 2 { 4 } else { 2 };

        let run_r0 = |rs: &RankState, evs: &[crate::gpu::Event]| -> Result<()> {
            let mut ei = 0usize;
            let rec = |idx: &mut usize| -> Result<()> {
                rs.gpu.record(evs[*idx], false)?;
                *idx += 1;
                Ok(())
            };
            let wkind = rs.w.kind;
            let bf16_ptr = if wkind == WeightKind::Nvfp4 && m <= 4 { rs.s.x_bf16.ptr } else { 0u64 };
            rec(&mut ei)?;
            rs.gpu.launch(rs.k.embed_norm_bf16, (m as u32, 1, 1), 256, 0, &[
                Arg::P(rs.s.h.ptr), Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
            ])?;
            match wkind {
                WeightKind::Nvfp4 => {
                    rs.gpu.launch(rs.k.rmsnorm_quant_nvfp4, (m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.h.ptr), Arg::P(rs.w.layers[0].input_norm.ptr),
                        Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr), Arg::P(bf16_ptr),
                        Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
                    ])?;
                }
                WeightKind::Gguf => {
                    rs.gpu.launch(rs.k.rmsnorm_bf16, (m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.h.ptr), Arg::P(rs.w.layers[0].input_norm.ptr), Arg::P(rs.s.x_bf16.ptr),
                        Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
                    ])?;
                }
                WeightKind::Fq4 => {
                    rs.gpu.launch(rs.k.rmsnorm_quant_i8_g256, (m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.h.ptr), Arg::P(rs.w.layers[0].input_norm.ptr), Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr), Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
                    ])?;
                }
            }
            rec(&mut ei)?;

            let mut swa_idx = 0usize;
            let mut glob_idx = 0usize;
            for l in 0..n_layers {
                let lw = &rs.w.layers[l];
                let is_sliding = cfg.is_sliding(l);
                let theta = cfg.rope_theta(l);
                Self::launch_linear(rs, &lw.qkvg, rs.s.qkvg.ptr, m)?;
                rec(&mut ei)?; // 0: qkvg
                let (kc, vc, ks, vs) = if is_sliding {
                    let i = swa_idx; swa_idx += 1;
                    (rs.kv.swa_k[i].ptr, rs.kv.swa_v[i].ptr, 0u64, 0u64)
                } else {
                    let i = glob_idx; glob_idx += 1;
                    (rs.kv.glob_k[i].ptr, rs.kv.glob_v[i].ptr, rs.kv.glob_ks[i].ptr, rs.kv.glob_vs[i].ptr)
                };
                rs.gpu.launch(rs.k.qk_norm_rope_kv_write, ((n_q + n_kv) as u32, m as u32, 1), 128, 0, &[
                    Arg::P(rs.s.qkvg.ptr), Arg::P(rs.s.q_rot.ptr), Arg::P(kc), Arg::P(vc),
                    Arg::P(ks), Arg::P(vs), Arg::P(rs.s.pos_dev.ptr), Arg::P(0), Arg::I(n_q as i32),
                    Arg::I(n_kv as i32), Arg::I(SWA_RING_CAP as i32), Arg::I(is_sliding as i32),
                    Arg::F(theta), Arg::F(cfg.rms_norm_eps),
                ])?;
                rec(&mut ei)?; // 1: qk_rope
                let layer_splits = if is_sliding { n_splits.min(8) } else { n_splits };
                if l + 1 == n_layers && m > 32 {
                    let last = m - 1;
                    let q_dim = n_q * 128;
                    let kv_dim = n_kv * 128;
                    let qkvg_stride = 2 * q_dim + 2 * kv_dim;
                    let q_rot_last = rs.s.q_rot.ptr + (last * q_dim * 2) as u64;
                    let qkvg_last = rs.s.qkvg.ptr + (last * qkvg_stride * 2) as u64;
                    let h_last = rs.s.h.ptr + (last * h * 2) as u64;
                    rs.gpu.launch(rs.k.attn_gqa16_tc_stage1, (n_kv as u32, 1, layer_splits as u32), 128, 0, &[
                        Arg::P(q_rot_last), Arg::P(kc), Arg::P(vc), Arg::P(ks), Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.pos_dev_arr.ptr),
                        Arg::P(0), Arg::P(0),
                        Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32), Arg::I(is_sliding as i32), Arg::F(scale),
                    ])?;
                    rec(&mut ei)?; // 2: attn_s1
                    match wkind {
                        WeightKind::Nvfp4 => {
                            rs.gpu.launch(rs.k.attn_merge_gate_quant_nvfp4, (1, 1, 1), 512, 0, &[
                                Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(qkvg_last),
                                Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr), Arg::P(0),
                                Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(layer_splits as i32),
                            ])?;
                            rec(&mut ei)?; // 3: attn_merge_q
                            Self::launch_nvfp4_linear_from(rs, lw.o_proj.as_nvfp4(), rs.s.x_u8.ptr, rs.s.x_sf.ptr, 0, rs.s.partial_h.ptr, 1, false)?;
                        }
                        WeightKind::Gguf => {
                            rs.gpu.launch(rs.k.attn_merge_gate_bf16, (1, 1, 1), 512, 0, &[
                                Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(qkvg_last),
                                Arg::P(rs.s.x_bf16.ptr),
                                Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(layer_splits as i32),
                            ])?;
                            rec(&mut ei)?; // 3: attn_merge_q
                            Self::launch_linear(rs, &lw.o_proj, rs.s.partial_h.ptr, 1)?;
                        }
                        WeightKind::Fq4 => {
                            rs.gpu.launch(rs.k.attn_merge_gate_quant_i8_g256, (1, 1, 1), 512, 0, &[
                                Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(qkvg_last),
                                Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr),
                                Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(layer_splits as i32),
                            ])?;
                            rec(&mut ei)?; // 3: attn_merge_q
                            Self::launch_linear(rs, &lw.o_proj, rs.s.partial_h.ptr, 1)?;
                        }
                    }
                    rec(&mut ei)?; // 4: o_proj
                    Self::tp2_allreduce_postnorm_fused_at(
                        rs, ex, h_last, lw.post_attn_norm.ptr, lw.pre_ffn_norm.ptr, 1, h,
                        cfg.post_norm_eps, cfg.rms_norm_eps, l * 2, flag_val, 1, Projection::Local, false,
                    )?;
                    rec(&mut ei)?; // 5: tp2_attn_fused
                    match wkind {
                        WeightKind::Nvfp4 => {
                            Self::launch_nvfp4_linear_from(rs, lw.mlp_gu.as_nvfp4(), rs.s.x_u8.ptr, rs.s.x_sf.ptr, 0, rs.s.mlp_gu.ptr, 1, false)?;
                            rec(&mut ei)?; // 6: mlp_gu
                            rs.gpu.launch(rs.k.swiglu_quant_nvfp4, (1, 1, 1), 512, 0, &[
                                Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr),
                                Arg::P(0), Arg::I(i_loc as i32),
                            ])?;
                            rec(&mut ei)?; // 7: swiglu
                            Self::launch_nvfp4_linear_from(rs, lw.mlp_dn.as_nvfp4(), rs.s.x_u8.ptr, rs.s.x_sf.ptr, 0, rs.s.partial_h.ptr, 1, false)?;
                        }
                        WeightKind::Gguf => {
                            Self::launch_linear(rs, &lw.mlp_gu, rs.s.mlp_gu.ptr, 1)?;
                            rec(&mut ei)?; // 6: mlp_gu
                            rs.gpu.launch(rs.k.swiglu_bf16, (1, 1, 1), 512, 0, &[
                                Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_bf16.ptr), Arg::I(i_loc as i32),
                            ])?;
                            rec(&mut ei)?; // 7: swiglu
                            Self::launch_linear(rs, &lw.mlp_dn, rs.s.partial_h.ptr, 1)?;
                        }
                        WeightKind::Fq4 => {
                            Self::launch_linear(rs, &lw.mlp_gu, rs.s.mlp_gu.ptr, 1)?;
                            rec(&mut ei)?; // 6: mlp_gu
                            rs.gpu.launch(rs.k.swiglu_quant_i8_g256, (1, 1, 1), 512, 0, &[
                                Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr),
                                Arg::P(rs.s.x_gsum.ptr), Arg::I(i_loc as i32),
                            ])?;
                            rec(&mut ei)?; // 7: swiglu
                            Self::launch_linear(rs, &lw.mlp_dn, rs.s.partial_h.ptr, 1)?;
                        }
                    }
                    rec(&mut ei)?; // 8: mlp_dn
                    Self::tp2_allreduce_postnorm_fused_at(
                        rs, ex, h_last, lw.post_ffn_norm.ptr, rs.w.final_norm.ptr, 1, h,
                        cfg.post_norm_eps, cfg.rms_norm_eps, l * 2 + 1, flag_val, 1, Projection::Local, false,
                    )?;
                    rec(&mut ei)?; // 9: tp2_mlp_fused
                    break;
                }
                let use_tree4 = RuntimeConfig::global().attn_tree4;
                if use_tree4 && m >= 16 {
                    rs.gpu.launch(rs.k.attn_gqa16_tc_tree4, (n_kv as u32, (m as u32).div_ceil(4), layer_splits as u32), 128, 0, &[
                        Arg::P(rs.s.q_rot.ptr), Arg::P(kc), Arg::P(vc), Arg::P(ks), Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.pos_dev.ptr),
                        Arg::P(0), Arg::P(0),
                        Arg::I(m as i32), Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32), Arg::I(is_sliding as i32), Arg::F(scale),
                    ])?;
                } else if m >= 32 && layer_splits == 1 {
                    rs.gpu.launch(rs.k.attn_gqa16_tc_prefill2, (n_kv as u32, (m as u32).div_ceil(2), 1), 64, 0, &[
                        Arg::P(rs.s.q_rot.ptr), Arg::P(kc), Arg::P(vc), Arg::P(ks), Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.pos_dev.ptr),
                        Arg::I(m as i32), Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32), Arg::I(is_sliding as i32), Arg::F(scale),
                    ])?;
                } else {
                    rs.gpu.launch(rs.k.attn_gqa16_tc_stage1, (n_kv as u32, m as u32, layer_splits as u32), 128, 0, &[
                        Arg::P(rs.s.q_rot.ptr), Arg::P(kc), Arg::P(vc), Arg::P(ks), Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.pos_dev.ptr),
                        Arg::P(0), Arg::P(0),
                        Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32), Arg::I(is_sliding as i32), Arg::F(scale),
                    ])?;
                }
                rec(&mut ei)?; // 2: attn_s1
                match wkind {
                    WeightKind::Nvfp4 => {
                        rs.gpu.launch(rs.k.attn_merge_gate_quant_nvfp4, (m as u32, 1, 1), 512, 0, &[
                            Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.qkvg.ptr),
                            Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr), Arg::P(bf16_ptr),
                            Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(layer_splits as i32),
                        ])?;
                    }
                    WeightKind::Gguf => {
                        rs.gpu.launch(rs.k.attn_merge_gate_bf16, (m as u32, 1, 1), 512, 0, &[
                            Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.qkvg.ptr),
                            Arg::P(rs.s.x_bf16.ptr),
                            Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(layer_splits as i32),
                        ])?;
                    }
                    WeightKind::Fq4 => {
                        rs.gpu.launch(rs.k.attn_merge_gate_quant_i8_g256, (m as u32, 1, 1), 512, 0, &[
                            Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.qkvg.ptr),
                            Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr),
                            Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(layer_splits as i32),
                        ])?;
                    }
                }
                rec(&mut ei)?; // 3: attn_merge_q
                let output = Self::launch_tp_projection(rs, &lw.o_proj, m, ex, attn_wc_mode, l * 2, flag_val, true)?;
                rec(&mut ei)?; // 4: o_proj
                Self::tp2_allreduce_postnorm_fused(
                    rs, ex, lw.post_attn_norm.ptr, lw.pre_ffn_norm.ptr, m, h,
                    cfg.post_norm_eps, cfg.rms_norm_eps, l * 2, flag_val, attn_wc_mode, output, false,
                )?;
                rec(&mut ei)?; // 5: tp2_attn_fused
                Self::launch_linear(rs, &lw.mlp_gu, rs.s.mlp_gu.ptr, m)?;
                rec(&mut ei)?; // 6: mlp_gu
                match wkind {
                    WeightKind::Nvfp4 => {
                        rs.gpu.launch(rs.k.swiglu_quant_nvfp4, (m as u32, 1, 1), 512, 0, &[
                            Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr),
                            Arg::P(bf16_ptr), Arg::I(i_loc as i32),
                        ])?;
                    }
                    WeightKind::Gguf => {
                        rs.gpu.launch(rs.k.swiglu_bf16, (m as u32, 1, 1), 512, 0, &[
                            Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_bf16.ptr), Arg::I(i_loc as i32),
                        ])?;
                    }
                    WeightKind::Fq4 => {
                        rs.gpu.launch(rs.k.swiglu_quant_i8_g256, (m as u32, 1, 1), 512, 0, &[
                            Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr),
                            Arg::P(rs.s.x_gsum.ptr), Arg::I(i_loc as i32),
                        ])?;
                    }
                }
                rec(&mut ei)?; // 7: swiglu
                let output = Self::launch_tp_projection(rs, &lw.mlp_dn, m, ex, mlp_wc_mode, l * 2 + 1, flag_val, true)?;
                rec(&mut ei)?; // 8: mlp_dn
                let (next_norm_ptr, quant_last_only) = if l + 1 < n_layers {
                    (rs.w.layers[l + 1].input_norm.ptr, false)
                } else {
                    (rs.w.final_norm.ptr, m > 32)
                };
                Self::tp2_allreduce_postnorm_fused(
                    rs, ex, lw.post_ffn_norm.ptr, next_norm_ptr, m, h,
                    cfg.post_norm_eps, cfg.rms_norm_eps, l * 2 + 1, flag_val, mlp_wc_mode, output, quant_last_only,
                )?;
                rec(&mut ei)?; // 9: tp2_mlp_fused
            }
            let lm_m = if m <= 32 { m } else { 1 };
            if let QuantMatrix::Gguf(gm) = &rs.w.lm_head {
                let seg = &gm.segs[0];
                let ks = rs.k.ggml_lm.get(&seg.ggml_type)
                    .ok_or_else(|| anyhow::anyhow!("unsupported GGML lm_head type {}", seg.ggml_type))?;
                if lm_m <= 4 {
                    rs.gpu.launch(ks.f32_gemv, ((seg.n as u32).div_ceil(8), lm_m as u32, 1), 128, 0, &[
                        Arg::P(seg.data.ptr), Arg::P(rs.s.x_bf16.ptr), Arg::P(rs.s.logits.ptr),
                        Arg::I(seg.n as i32), Arg::I(seg.k as i32),
                        Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                    ])?;
                    rec(&mut ei)?;
                    rs.gpu.launch(rs.k.topk64_stage1, (64, lm_m as u32, 1), 256, 0, &[
                        Arg::P(rs.s.logits.ptr), Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::I(seg.n as i32), Arg::I(rs.w.vocab_offset as i32),
                    ])?;
                    rs.gpu.launch(rs.k.topk64_stage2, (lm_m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                        Arg::I(64 * 16), Arg::I(TOPK_EXCHANGE as i32),
                    ])?;
                } else {
                    let lm_ctas = rs.gpu.lm_head_ctas();
                    let kern = if lm_m > 16 { ks.m32_topk } else { ks.m16_topk };
                    rs.gpu.launch(kern, (lm_ctas as u32, 1, 1), 128, 0, &[
                        Arg::P(seg.data.ptr), Arg::P(rs.s.x_bf16.ptr),
                        Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::I(lm_m as i32), Arg::I(seg.n as i32), Arg::I(seg.k as i32),
                        Arg::I(rs.w.vocab_offset as i32), Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                    ])?;
                    rec(&mut ei)?;
                    rs.gpu.launch(rs.k.topk64_stage2, (lm_m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                        Arg::I((lm_ctas * 4) as i32), Arg::I(TOPK_EXCHANGE as i32),
                    ])?;
                }
            } else if let QuantMatrix::Nvfp4(nv) = &rs.w.lm_head {
                if lm_m <= 4 {
                    rs.gpu.launch(rs.k.lm_head_nvfp4_f32, ((nv.n as u32).div_ceil(8), lm_m as u32, 1), 128, 0, &[
                        Arg::P(nv.w_u8.ptr), Arg::P(nv.w_sf_tm.ptr), Arg::P(nv.tile_gscale.ptr),
                        Arg::P(rs.s.x_bf16.ptr), Arg::P(rs.s.logits.ptr),
                        Arg::I(nv.n as i32), Arg::I(nv.k as i32),
                        Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                    ])?;
                    rec(&mut ei)?;
                    rs.gpu.launch(rs.k.topk64_stage1, (64, lm_m as u32, 1), 256, 0, &[
                        Arg::P(rs.s.logits.ptr), Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::I(nv.n as i32), Arg::I(rs.w.vocab_offset as i32),
                    ])?;
                    rs.gpu.launch(rs.k.topk64_stage2, (lm_m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                        Arg::I(64 * 16), Arg::I(TOPK_EXCHANGE as i32),
                    ])?;
                } else if lm_m <= 16 && rs.w.q2_head.is_some() {
                    let q2 = rs.w.q2_head.as_ref().unwrap();
                    rs.gpu.launch(rs.k.q2_prep_nvfp4_to_i8_gsum32, (lm_m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr),
                        Arg::P(rs.s.xq.ptr), Arg::P(rs.s.q2_gsum32.ptr), Arg::I(q2.k as i32),
                    ])?;
                    rs.gpu.launch(rs.k.lm_head_q2_screen_i8_mma, (Q2_SCREEN_CTAS as u32, 1, 1), 128, 0, &[
                        Arg::P(q2.data.ptr), Arg::P(q2.scale.ptr), Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.q2_gsum32.ptr), Arg::P(rs.s.q2_cand_val.ptr), Arg::P(rs.s.q2_cand_id.ptr),
                        Arg::I(lm_m as i32), Arg::I(q2.n as i32), Arg::I(q2.k as i32),
                    ])?;
                    rec(&mut ei)?;
                    rs.gpu.launch(rs.k.lm_head_nvfp4_rescore_top128, (lm_m as u32, 1, 1), 256, 0, &[
                        Arg::P(nv.w_u8.ptr), Arg::P(nv.w_sf_tm.ptr), Arg::P(nv.tile_gscale.ptr),
                        Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr),
                        Arg::P(rs.s.q2_cand_val.ptr), Arg::P(rs.s.q2_cand_id.ptr),
                        Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                        Arg::I((Q2_SCREEN_CTAS * 2) as i32), Arg::I(nv.n as i32), Arg::I(nv.k as i32),
                        Arg::I(rs.w.vocab_offset as i32), Arg::I(TOPK_EXCHANGE as i32),
                        Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                    ])?;
                } else {
                    let lm_ctas = rs.gpu.lm_head_ctas();
                    let kern = if lm_m > 16 { rs.k.lm_head_nvfp4_mma_bm32_bn64_topk } else { rs.k.lm_head_nvfp4_mma_bn64_topk };
                    rs.gpu.launch(kern, (lm_ctas as u32, 1, 1), 128, 0, &[
                        Arg::P(nv.w_u8.ptr), Arg::P(nv.w_sf_tm.ptr), Arg::P(nv.tile_gscale.ptr),
                        Arg::P(rs.s.x_u8.ptr), Arg::P(rs.s.x_sf.ptr),
                        Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::I(lm_m as i32), Arg::I(nv.n as i32), Arg::I(nv.k as i32),
                        Arg::I(rs.w.vocab_offset as i32), Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                    ])?;
                    rec(&mut ei)?;
                    rs.gpu.launch(rs.k.topk64_stage2, (lm_m as u32, 1, 1), 256, 0, &[
                        Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                        Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                        Arg::I((lm_ctas * 4) as i32), Arg::I(TOPK_EXCHANGE as i32),
                    ])?;
                }
            } else if let Some(q2) = &rs.w.q2_head {
                let lm_fq = rs.w.lm_head.as_fq4();
                rs.gpu.launch(rs.k.q2_prep_x_gsum32, (lm_m as u32, 1, 1), 256, 0, &[
                    Arg::P(rs.s.xq.ptr), Arg::P(rs.s.q2_gsum32.ptr), Arg::I(q2.k as i32),
                ])?;
                rs.gpu.launch(rs.k.lm_head_q2_screen_i8_mma, (Q2_SCREEN_CTAS as u32, 1, 1), 128, 0, &[
                    Arg::P(q2.data.ptr), Arg::P(q2.scale.ptr), Arg::P(rs.s.xq.ptr),
                    Arg::P(rs.s.q2_gsum32.ptr), Arg::P(rs.s.q2_cand_val.ptr), Arg::P(rs.s.q2_cand_id.ptr),
                    Arg::I(lm_m as i32), Arg::I(q2.n as i32), Arg::I(q2.k as i32),
                ])?;
                rec(&mut ei)?;
                rs.gpu.launch(rs.k.lm_head_fq4_rescore_top128, (lm_m as u32, 1, 1), 256, 0, &[
                    Arg::P(lm_fq.qw.ptr), Arg::P(lm_fq.sc_off.ptr), Arg::P(rs.s.xq.ptr),
                    Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr),
                    Arg::P(rs.s.q2_cand_val.ptr), Arg::P(rs.s.q2_cand_id.ptr),
                    Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                    Arg::I((Q2_SCREEN_CTAS * 2) as i32), Arg::I(lm_fq.k as i32),
                    Arg::I(rs.w.vocab_offset as i32), Arg::I(TOPK_EXCHANGE as i32),
                    Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                ])?;
            } else if lm_m <= 4 {
                let lm_fq = rs.w.lm_head.as_fq4();
                rs.gpu.launch(rs.k.lm_head_fq4_i8_f32, ((lm_fq.n as u32).div_ceil(8), lm_m as u32, 1), 128, 0, &[
                    Arg::P(lm_fq.qw.ptr), Arg::P(lm_fq.sc_off.ptr), Arg::P(rs.s.xq.ptr),
                    Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr), Arg::P(rs.s.logits.ptr),
                    Arg::I(lm_fq.n as i32), Arg::I(lm_fq.k as i32),
                    Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                ])?;
                rec(&mut ei)?;
                rs.gpu.launch(rs.k.topk64_stage1, (64, lm_m as u32, 1), 256, 0, &[
                    Arg::P(rs.s.logits.ptr), Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                    Arg::I(lm_fq.n as i32), Arg::I(rs.w.vocab_offset as i32),
                ])?;
                rs.gpu.launch(rs.k.topk64_stage2, (lm_m as u32, 1, 1), 256, 0, &[
                    Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                    Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                    Arg::I(64 * 16), Arg::I(TOPK_EXCHANGE as i32),
                ])?;
            } else {
                let lm_fq = rs.w.lm_head.as_fq4();
                let lm_ctas = rs.gpu.lm_head_ctas();
                let kern = if lm_m > 16 { rs.k.lm_head_fq4_i8_mma_bm32_bn64_topk } else { rs.k.lm_head_fq4_i8_mma_bn64_topk };
                rs.gpu.launch(kern, (lm_ctas as u32, 1, 1), 128, 0, &[
                    Arg::P(lm_fq.qw.ptr), Arg::P(lm_fq.sc_off_gm.ptr),
                    Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr),
                    Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                    Arg::I(lm_m as i32), Arg::I(lm_fq.n as i32), Arg::I(lm_fq.k as i32),
                    Arg::I(rs.w.vocab_offset as i32), Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                ])?;
                rec(&mut ei)?;
                rs.gpu.launch(rs.k.topk64_stage2, (lm_m as u32, 1, 1), 256, 0, &[
                    Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                    Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                    Arg::I((lm_ctas * 4) as i32), Arg::I(TOPK_EXCHANGE as i32),
                ])?;
            }
            if let Some(ex) = ex {
                rs.gpu.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_LM_HEAD), flag_val)?;
            }
            rec(&mut ei)?;
            Ok(())
        };

        if self.ranks.len() == 2 {
            let (r0, r1) = self.ranks.split_at_mut(1);
            let rs0 = &mut r0[0];
            let rs1 = &mut r1[0];
            let ev_ref = &evs;
            std::thread::scope(|s| -> Result<()> {
                let h1 = s.spawn(move || {
                    rs1.gpu.force_bind();
                    Self::enqueue_rank_step(rs1, cfg, ex, None, m, n_splits, true, false, false, flag_val, 0, false)
                });
                rs0.gpu.force_bind();
                run_r0(rs0, ev_ref)?;
                h1.join().unwrap()?;
                Ok(())
            })?;
        } else {
            run_r0(&self.ranks[0], &evs)?;
        }
        self.ranks[0].gpu.sync()?;

        let names = [
            "qkvg", "qk_rope", "attn_s1", "attn_merge_q",
            "o_proj", "tp2_attn_fused", "mlp_gu", "swiglu", "mlp_dn", "tp2_mlp_fused",
        ];
        let mut sums = [0.0f32; 10];
        let mut swa_s1 = 0.0f32;
        let mut glob_s1 = 0.0f32;
        let emb_ms = self.ranks[0].gpu.elapsed_ms(evs[0], evs[1])?;
        for l in 0..n_layers {
            let base = 1 + l * 10;
            for j in 0..10 {
                let dt = self.ranks[0].gpu.elapsed_ms(evs[base + j], evs[base + j + 1])?;
                sums[j] += dt;
                if j == 2 {
                    if self.cfg.is_sliding(l) { swa_s1 += dt; } else { glob_s1 += dt; }
                }
            }
        }
        let end_l = 1 + n_layers * 10;
        let lm_ms = self.ranks[0].gpu.elapsed_ms(evs[end_l], evs[end_l + 1])?;
        let tk_ms = self.ranks[0].gpu.elapsed_ms(evs[end_l + 1], evs[end_l + 2])?;
        let tot_ms = self.ranks[0].gpu.elapsed_ms(evs[0], evs[end_l + 2])?;
        for e in evs {
            self.ranks[0].gpu.destroy_event(e);
        }

        let mut out = vec![("emb_norm_in0".to_string(), emb_ms)];
        for (j, name) in names.iter().enumerate() {
            out.push(((*name).to_string(), sums[j]));
        }
        out.push(("  (attn_s1_swa39)".to_string(), swa_s1));
        out.push(("  (attn_s1_glob13)".to_string(), glob_s1));
        out.push(("lm_head".to_string(), lm_ms));
        out.push(("topk_sync".to_string(), tk_ms));
        out.push(("TOTAL".to_string(), tot_ms));
        Ok(out)
    }
}
