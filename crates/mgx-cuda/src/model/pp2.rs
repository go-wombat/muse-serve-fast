//! Dual-resident PP=2 prefill pipeline and bidirectional TP/PP KV synchronization.

use super::*;

impl MgxEngine {
    #[allow(clippy::too_many_arguments)]
    fn enqueue_pp_layer(
        rs: &RankState,
        cfg: &MuseGlimmerConfig,
        l: usize,
        peer_idx: usize,
        own_swa_idx: usize,
        own_glob_idx: usize,
        peer_swa_idx: usize,
        peer_glob_idx: usize,
        h_ptr: u64,
        pos_ptr: u64,
        mb_len: usize,
        next_norm_ptr: u64,
        quant_last_only: bool,
    ) -> Result<()> {
        let h = cfg.hidden_size;
        let tp = rs.w.tp_size;
        let n_q = cfg.num_attention_heads / tp;
        let n_kv = cfg.num_key_value_heads / tp;
        let i_loc = cfg.intermediate_size / tp;
        let scale = cfg.attn_scale();
        let swa = cfg.sliding_window;
        let lw = &rs.w.layers[l];
        let pw = &rs.w.pp_peer[peer_idx];
        let peer_kv = rs.pp_peer_kv.as_ref().unwrap();
        let is_sliding = cfg.is_sliding(l);
        let theta = cfg.rope_theta(l);
        let is_last_layer = l + 1 == cfg.num_hidden_layers;
        let last_only_skip = is_last_layer && quant_last_only && mb_len > 1;
        let dead_last_layer = is_last_layer && next_norm_ptr == 0;

        let wkind = rs.w.kind;
        let run_attn_half = |qkvg_w: &QuantMatrix,
                             o_w: &QuantMatrix,
                             kv_ref: &RankKv,
                             swa_i: usize,
                             glob_i: usize,
                             out_h_ptr: u64|
         -> Result<()> {
            Self::launch_linear_pp(rs, qkvg_w, false, rs.s.qkvg.ptr, mb_len)?;
            let (kc, vc, ks, vs) = if is_sliding {
                (kv_ref.swa_k[swa_i].ptr, kv_ref.swa_v[swa_i].ptr, 0u64, 0u64)
            } else {
                (kv_ref.glob_k[glob_i].ptr, kv_ref.glob_v[glob_i].ptr, kv_ref.glob_ks[glob_i].ptr, kv_ref.glob_vs[glob_i].ptr)
            };
            rs.gpu.launch(
                rs.k.qk_norm_rope_kv_write,
                ((n_q + n_kv) as u32, mb_len as u32, 1),
                128,
                0,
                &[
                    Arg::P(rs.s.qkvg.ptr),
                    Arg::P(rs.s.q_rot.ptr),
                    Arg::P(kc),
                    Arg::P(vc),
                    Arg::P(ks),
                    Arg::P(vs),
                    Arg::P(pos_ptr),
                    Arg::P(0),
                    Arg::I(n_q as i32),
                    Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32),
                    Arg::I(is_sliding as i32),
                    Arg::F(theta),
                    Arg::F(cfg.rms_norm_eps),
                ],
            )?;
            if dead_last_layer {
                return Ok(());
            }
            let (eff_m, q_rot_p, qkvg_p, attn_pos_p) = if last_only_skip {
                let last = mb_len - 1;
                let q_dim = n_q * 128;
                let kv_dim = n_kv * 128;
                (
                    1usize,
                    rs.s.q_rot.ptr + (last * q_dim * 2) as u64,
                    rs.s.qkvg.ptr + (last * (2 * q_dim + 2 * kv_dim) * 2) as u64,
                    rs.s.pos_dev.ptr,
                )
            } else {
                (mb_len, rs.s.q_rot.ptr, rs.s.qkvg.ptr, pos_ptr)
            };
            let use_tree4 = RuntimeConfig::global().attn_tree4;
            if use_tree4 && eff_m >= 16 {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_tree4,
                    (n_kv as u32, (eff_m as u32).div_ceil(4), 1),
                    128,
                    0,
                    &[
                        Arg::P(q_rot_p),
                        Arg::P(kc),
                        Arg::P(vc),
                        Arg::P(ks),
                        Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(attn_pos_p),
                        Arg::P(0),
                        Arg::P(0),
                        Arg::I(eff_m as i32),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                    ],
                )?;
            } else if eff_m >= 32 {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_prefill2,
                    (n_kv as u32, (eff_m as u32).div_ceil(2), 1),
                    64,
                    0,
                    &[
                        Arg::P(q_rot_p),
                        Arg::P(kc),
                        Arg::P(vc),
                        Arg::P(ks),
                        Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(attn_pos_p),
                        Arg::I(eff_m as i32),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                    ],
                )?;
            } else {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_stage1,
                    (n_kv as u32, eff_m as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(q_rot_p),
                        Arg::P(kc),
                        Arg::P(vc),
                        Arg::P(ks),
                        Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(attn_pos_p),
                        Arg::P(0),
                        Arg::P(0),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                    ],
                )?;
            }
            match wkind {
                WeightKind::Nvfp4 => {
                    rs.gpu.launch(
                        rs.k.attn_merge_gate_quant_nvfp4,
                        (eff_m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.part_o.ptr),
                            Arg::P(rs.s.part_ml.ptr),
                            Arg::P(qkvg_p),
                            Arg::P(rs.s.x_u8_sub.ptr),
                            Arg::P(rs.s.x_sf_sub.ptr),
                            Arg::P(0),
                            Arg::I(n_q as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(1),
                        ],
                    )?;
                }
                WeightKind::Gguf => {
                    rs.gpu.launch(
                        rs.k.attn_merge_gate_bf16,
                        (eff_m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.part_o.ptr),
                            Arg::P(rs.s.part_ml.ptr),
                            Arg::P(qkvg_p),
                            Arg::P(rs.s.x_bf16_sub.ptr),
                            Arg::I(n_q as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(1),
                        ],
                    )?;
                }
                WeightKind::Fq4 => {
                    rs.gpu.launch(
                        rs.k.attn_merge_gate_quant_i8_g256,
                        (eff_m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.part_o.ptr),
                            Arg::P(rs.s.part_ml.ptr),
                            Arg::P(qkvg_p),
                            Arg::P(rs.s.xq_sub.ptr),
                            Arg::P(rs.s.x_scale_sub.ptr),
                            Arg::P(rs.s.x_gsum_sub.ptr),
                            Arg::I(n_q as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(1),
                        ],
                    )?;
                }
            }
            Self::launch_linear_pp(rs, o_w, true, out_h_ptr, eff_m)
        };

        // Attention half A (own KV) + half B (peer KV) -> local VRAM BF16 fused PostAttnNorm + Res + PreFFNNorm!
        run_attn_half(&lw.qkvg, &lw.o_proj, &rs.kv, own_swa_idx, own_glob_idx, rs.s.partial_h.ptr)?;
        run_attn_half(&pw.qkvg, &pw.o_proj, peer_kv, peer_swa_idx, peer_glob_idx, rs.s.partial_peer.ptr)?;
        if dead_last_layer {
            return Ok(());
        }
        let (eff_m, eff_h_ptr, eff_qlo) = if last_only_skip {
            (1usize, h_ptr + ((mb_len - 1) * h * 2) as u64, false)
        } else {
            (mb_len, h_ptr, quant_last_only)
        };
        match wkind {
            WeightKind::Nvfp4 => {
                postnorm::Nvfp4Postnorm {
                    residual: eff_h_ptr,
                    local: rs.s.partial_h.ptr,
                    peer_bf16: rs.s.partial_peer.ptr,
                    peer_qs: 0,
                    peer_sc: 0,
                    post_norm: lw.post_attn_norm.ptr,
                    next_norm: lw.pre_ffn_norm.ptr,
                    x_u8: rs.s.x_u8.ptr,
                    x_sf: rs.s.x_sf.ptr,
                    y_bf16: 0,
                    width: h,
                    post_eps: cfg.post_norm_eps,
                    next_eps: cfg.rms_norm_eps,
                    peer_mode: 3,
                    quant_last_only: false,
                }.launch(rs, eff_m)?;
            }
            WeightKind::Gguf => {
                rs.gpu.launch(
                    rs.k.tp2_reduce_postnorm_res_fused_bf16,
                    (eff_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(eff_h_ptr), Arg::P(rs.s.partial_h.ptr), Arg::P(rs.s.partial_peer.ptr),
                        Arg::P(0), Arg::P(0), Arg::P(lw.post_attn_norm.ptr), Arg::P(lw.pre_ffn_norm.ptr),
                        Arg::P(rs.s.x_bf16.ptr),
                        Arg::I(h as i32), Arg::F(cfg.post_norm_eps), Arg::F(cfg.rms_norm_eps),
                        Arg::I(3), Arg::I(0),
                    ],
                )?;
            }
            WeightKind::Fq4 => {
                rs.gpu.launch(
                    rs.k.tp2_reduce_postnorm_res_fused,
                    (eff_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(eff_h_ptr), Arg::P(rs.s.partial_h.ptr), Arg::P(rs.s.partial_peer.ptr),
                        Arg::P(0), Arg::P(0), Arg::P(lw.post_attn_norm.ptr), Arg::P(lw.pre_ffn_norm.ptr),
                        Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr),
                        Arg::I(h as i32), Arg::F(cfg.post_norm_eps), Arg::F(cfg.rms_norm_eps),
                        Arg::I(3), Arg::I(0),
                    ],
                )?;
            }
        }

        // MLP half A + half B -> local VRAM BF16 fused PostFFNNorm + Res + Next InputNorm!
        Self::launch_linear_pp(rs, &lw.mlp_gu, false, rs.s.mlp_gu.ptr, eff_m)?;
        match wkind {
            WeightKind::Nvfp4 => {
                rs.gpu.launch(
                    rs.k.swiglu_quant_nvfp4,
                    (eff_m as u32, 1, 1),
                    512,
                    0,
                    &[Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_u8_sub.ptr), Arg::P(rs.s.x_sf_sub.ptr), Arg::P(0), Arg::I(i_loc as i32)],
                )?;
            }
            WeightKind::Gguf => {
                rs.gpu.launch(
                    rs.k.swiglu_bf16,
                    (eff_m as u32, 1, 1),
                    512,
                    0,
                    &[Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_bf16_sub.ptr), Arg::I(i_loc as i32)],
                )?;
            }
            WeightKind::Fq4 => {
                rs.gpu.launch(
                    rs.k.swiglu_quant_i8_g256,
                    (eff_m as u32, 1, 1),
                    512,
                    0,
                    &[Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.xq_sub.ptr), Arg::P(rs.s.x_scale_sub.ptr), Arg::P(rs.s.x_gsum_sub.ptr), Arg::I(i_loc as i32)],
                )?;
            }
        }
        Self::launch_linear_pp(rs, &lw.mlp_dn, true, rs.s.partial_h.ptr, eff_m)?;

        Self::launch_linear_pp(rs, &pw.mlp_gu, false, rs.s.mlp_gu.ptr, eff_m)?;
        match wkind {
            WeightKind::Nvfp4 => {
                rs.gpu.launch(
                    rs.k.swiglu_quant_nvfp4,
                    (eff_m as u32, 1, 1),
                    512,
                    0,
                    &[Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_u8_sub.ptr), Arg::P(rs.s.x_sf_sub.ptr), Arg::P(0), Arg::I(i_loc as i32)],
                )?;
            }
            WeightKind::Gguf => {
                rs.gpu.launch(
                    rs.k.swiglu_bf16,
                    (eff_m as u32, 1, 1),
                    512,
                    0,
                    &[Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_bf16_sub.ptr), Arg::I(i_loc as i32)],
                )?;
            }
            WeightKind::Fq4 => {
                rs.gpu.launch(
                    rs.k.swiglu_quant_i8_g256,
                    (eff_m as u32, 1, 1),
                    512,
                    0,
                    &[Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.xq_sub.ptr), Arg::P(rs.s.x_scale_sub.ptr), Arg::P(rs.s.x_gsum_sub.ptr), Arg::I(i_loc as i32)],
                )?;
            }
        }
        Self::launch_linear_pp(rs, &pw.mlp_dn, true, rs.s.partial_peer.ptr, eff_m)?;

        match wkind {
            WeightKind::Nvfp4 => {
                let bf16_ptr = if quant_last_only { rs.s.x_bf16.ptr } else { 0u64 };
                postnorm::Nvfp4Postnorm {
                    residual: eff_h_ptr,
                    local: rs.s.partial_h.ptr,
                    peer_bf16: rs.s.partial_peer.ptr,
                    peer_qs: 0,
                    peer_sc: 0,
                    post_norm: lw.post_ffn_norm.ptr,
                    next_norm: next_norm_ptr,
                    x_u8: rs.s.x_u8.ptr,
                    x_sf: rs.s.x_sf.ptr,
                    y_bf16: bf16_ptr,
                    width: h,
                    post_eps: cfg.post_norm_eps,
                    next_eps: cfg.rms_norm_eps,
                    peer_mode: 3,
                    quant_last_only: eff_qlo,
                }.launch(rs, eff_m)
            }
            WeightKind::Gguf => rs.gpu.launch(
                rs.k.tp2_reduce_postnorm_res_fused_bf16,
                (eff_m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(eff_h_ptr), Arg::P(rs.s.partial_h.ptr), Arg::P(rs.s.partial_peer.ptr),
                    Arg::P(0), Arg::P(0), Arg::P(lw.post_ffn_norm.ptr), Arg::P(next_norm_ptr),
                    Arg::P(rs.s.x_bf16.ptr),
                    Arg::I(h as i32), Arg::F(cfg.post_norm_eps), Arg::F(cfg.rms_norm_eps),
                    Arg::I(3), Arg::I(if eff_qlo { 1 } else { 0 }),
                ],
            ),
            WeightKind::Fq4 => rs.gpu.launch(
                rs.k.tp2_reduce_postnorm_res_fused,
                (eff_m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(eff_h_ptr), Arg::P(rs.s.partial_h.ptr), Arg::P(rs.s.partial_peer.ptr),
                    Arg::P(0), Arg::P(0), Arg::P(lw.post_ffn_norm.ptr), Arg::P(next_norm_ptr),
                    Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr),
                    Arg::I(h as i32), Arg::F(cfg.post_norm_eps), Arg::F(cfg.rms_norm_eps),
                    Arg::I(3), Arg::I(if eff_qlo { 1 } else { 0 }),
                ],
            ),
        }
    }

    /// Bidirectional DMA KV sync between GPU0 and GPU1 for PP=2 prefill!
    /// If `peer_to_main == true`:
    ///   - GPU0 `pp_peer_kv` (layers `0..split`, kv_head=1) -> GPU1 `kv` (layers `0..split`)
    ///   - GPU1 `pp_peer_kv` (layers `split..L`, kv_head=0) -> GPU0 `kv` (layers `split..L`)
    /// If `peer_to_main == false` (continuation prefill `pos > 0` warm-up):
    ///   - GPU1 `kv` (layers `0..split`) -> GPU0 `pp_peer_kv` (layers `0..split`)
    ///   - GPU0 `kv` (layers `split..L`) -> GPU1 `pp_peer_kv` (layers `split..L`)
    fn sync_pp_kv_bidir(&mut self, pos_start: usize, count: usize, peer_to_main: bool) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let split = self.ranks[0].w.pp_split;
        let n_layers = self.cfg.num_hidden_layers;
        let n_kv = self.cfg.num_key_value_heads / 2;
        let hd = self.cfg.head_dim;
        let swa_row_b = n_kv * hd * 2;
        let glob_row_b = n_kv * hd;
        let sc_row_b = n_kv * 2;
        let host_base = self.host_stage.host_ptr();
        let half_cap = 16 * 1024 * 1024usize;

        // Process in slices of <= 512 tokens so each direction fits in <= 6 MB (well under 16 MB)!
        let mut off = 0usize;
        while off < count {
            let cur_pos = pos_start + off;
            let cur_cnt = (count - off).min(512);
            let copy_dir = |src_rank: usize, dst_rank: usize, l0: usize, l1: usize, h_off: usize, do_d2h: bool| -> Result<()> {
                let mut swa_full = 0usize;
                let mut glob_full = 0usize;
                for l in 0..l0 {
                    if self.cfg.is_sliding(l) { swa_full += 1; } else { glob_full += 1; }
                }
                let mut swa_sub = 0usize;
                let mut glob_sub = 0usize;
                let mut ptr_off = h_off;

                let rs = if do_d2h { &self.ranks[src_rank] } else { &self.ranks[dst_rank] };
                let use_subset = if do_d2h { peer_to_main } else { !peer_to_main };
                let kv = if use_subset { rs.pp_peer_kv.as_ref().unwrap() } else { &rs.kv };

                for l in l0..l1 {
                    if self.cfg.is_sliding(l) {
                        let idx = if use_subset { swa_sub } else { swa_full };
                        swa_sub += 1;
                        swa_full += 1;
                        // Earlier positions have already wrapped out of this ring.
                        if cur_pos + cur_cnt <= (pos_start + count).saturating_sub(SWA_RING_CAP) {
                            continue;
                        }
                        let r0 = cur_pos % SWA_RING_CAP;
                        let len1 = cur_cnt.min(SWA_RING_CAP - r0);
                        let len2 = cur_cnt - len1;
                        for buf in [&kv.swa_k[idx], &kv.swa_v[idx]] {
                            let b1 = len1 * swa_row_b;
                            let p1 = unsafe { host_base.add(ptr_off) };
                            if do_d2h {
                                rs.gpu.dtoh_ptr(p1, buf.ptr + (r0 * swa_row_b) as u64, b1)?;
                            } else {
                                rs.gpu.htod_ptr(buf.ptr + (r0 * swa_row_b) as u64, p1, b1)?;
                            }
                            ptr_off += b1;
                            if len2 > 0 {
                                let b2 = len2 * swa_row_b;
                                let p2 = unsafe { host_base.add(ptr_off) };
                                if do_d2h {
                                    rs.gpu.dtoh_ptr(p2, buf.ptr, b2)?;
                                } else {
                                    rs.gpu.htod_ptr(buf.ptr, p2, b2)?;
                                }
                                ptr_off += b2;
                            }
                        }
                    } else {
                        let idx = if use_subset { glob_sub } else { glob_full };
                        glob_sub += 1;
                        glob_full += 1;
                        let bk = cur_cnt * glob_row_b;
                        let bs = cur_cnt * sc_row_b;
                        for (buf, rb, bytes) in [
                            (&kv.glob_k[idx], glob_row_b, bk),
                            (&kv.glob_v[idx], glob_row_b, bk),
                            (&kv.glob_ks[idx], sc_row_b, bs),
                            (&kv.glob_vs[idx], sc_row_b, bs),
                        ] {
                            let p = unsafe { host_base.add(ptr_off) };
                            if do_d2h {
                                rs.gpu.dtoh_ptr(p, buf.ptr + (cur_pos * rb) as u64, bytes)?;
                            } else {
                                rs.gpu.htod_ptr(buf.ptr + (cur_pos * rb) as u64, p, bytes)?;
                            }
                            ptr_off += bytes;
                        }
                    }
                }
                debug_assert!(ptr_off - h_off <= half_cap);
                Ok(())
            };

            if peer_to_main {
                // D2H concurrently: GPU0 (0..split) -> host[0..], GPU1 (split..L) -> host[half_cap..]
                copy_dir(0, 1, 0, split, 0, true)?;
                copy_dir(1, 0, split, n_layers, half_cap, true)?;
                self.ranks[0].gpu.sync()?;
                self.ranks[1].gpu.sync()?;
                // H2D concurrently: host[0..] -> GPU1 (0..split), host[half_cap..] -> GPU0 (split..L)
                copy_dir(0, 1, 0, split, 0, false)?;
                copy_dir(1, 0, split, n_layers, half_cap, false)?;
            } else {
                // Continuation warm-up: GPU1 (0..split) -> GPU0 peer, GPU0 (split..L) -> GPU1 peer
                copy_dir(1, 0, 0, split, 0, true)?;
                copy_dir(0, 1, split, n_layers, half_cap, true)?;
                self.ranks[0].gpu.sync()?;
                self.ranks[1].gpu.sync()?;
                copy_dir(1, 0, 0, split, 0, false)?;
                copy_dir(0, 1, split, n_layers, half_cap, false)?;
            }
            self.ranks[0].gpu.sync()?;
            self.ranks[1].gpu.sync()?;
            off += cur_cnt;
        }
        Ok(())
    }

    /// Wave-5B Hybrid Dual-Resident Micro-Batched PP=2 Prefill!
    /// Pipelines `MGX_PP2_MB` micro-batches across GPU0 (full layers 0..25)
    /// and GPU1 (full layers 26..51) with ZERO TP=2 all-reduces, then syncs the 1-KV-head
    /// shadow slices via DMA (~3-4 ms for 512 tokens) so subsequent TP=2 decode/verify is 100% seamless!
    pub(super) fn forward_pp2_prefill(
        &mut self,
        tokens: &[u32],
        pp_mb: usize,
        compute_logits: bool,
        capture_taps: bool,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let m = tokens.len();
        let h = self.cfg.hidden_size;
        let start_pos = self.pos;
        let split = self.ranks[0].w.pp_split;
        let n_layers = self.cfg.num_hidden_layers;
        // A cached request may rewind the prefix or append TP-generated tokens.
        self.pp_synced = self.pp_synced.min(start_pos);
        if self.pp_synced < start_pos {
            self.sync_pp_kv_bidir(self.pp_synced, start_pos - self.pp_synced, false)?;
        }

        // Gather token embeddings on CPU once into pinned staging buffer
        {
            let dst: &mut [u16] = self.host_stage.as_mut_slice();
            self.embed.gather_into(tokens, &mut dst[..m * h]);
        }
        let host_emb_base = self.host_stage.host_ptr();

        let n_mb = m.div_ceil(pp_mb);
        assert!(n_mb <= 32);
        debug_assert!(!capture_taps || m <= MAX_EXCHANGE_TOKENS);
        let mut pos_arr = [0i32; 32];
        for mb in 0..n_mb {
            pos_arr[mb] = (start_pos + mb * pp_mb) as i32;
        }
        let pos_last_i32 = (start_pos + m - 1) as i32;
        for rs in &self.ranks {
            rs.gpu.htod_async(rs.s.pos_dev_arr.ptr, &pos_arr[..n_mb])?;
            rs.gpu.htod_async(rs.s.pos_dev.ptr, &[pos_last_i32])?;
        }

        let flag_val = self.exchange.as_mut().unwrap().next_epoch();
        let cfg = &self.cfg;
        let ex = self.exchange.as_ref().unwrap();

        // Precompute SWA / Global base offsets for rank 1 (layers split..n_layers)
        let n_swa_lo = (0..split).filter(|&l| cfg.is_sliding(l)).count();
        let n_glob_lo = split - n_swa_lo;

        let (r0, r1) = self.ranks.split_at_mut(1);
        let rs0 = &mut r0[0];
        let rs1 = &mut r1[0];

        std::thread::scope(|s| -> Result<()> {
            let h1 = s.spawn(move || -> Result<()> {
                rs1.gpu.force_bind();
                for mb in 0..n_mb {
                    let mb_off = mb * pp_mb;
                    let mb_len = (m - mb_off).min(pp_mb);
                    let is_last_mb = mb + 1 == n_mb;
                    let pos_ptr = rs1.s.pos_dev_arr.ptr + (mb * 4) as u64;
                    let host_mb_ptr = ex.buf_g0_to_g1(0) + (mb_off * h * 2) as u64;

                    // Wait for GPU0 to publish micro-batch `mb` after Layer 25, then pull + Layer 26 input_norm + quant!
                    rs1.gpu.wait_value(ex.flag_g0_to_g1(SYNC_SLOT_PP_MB0 + mb), flag_val)?;
                    match rs1.w.kind {
                        WeightKind::Nvfp4 => {
                            rs1.gpu.launch(
                                rs1.k.tp2_pull_bf16_rmsnorm_quant_nvfp4,
                                (mb_len as u32, 1, 1),
                                256,
                                0,
                                &[
                                    Arg::P(host_mb_ptr),
                                    Arg::P(rs1.s.h.ptr),
                                    Arg::P(rs1.w.layers[split].input_norm.ptr),
                                    Arg::P(rs1.s.x_u8.ptr),
                                    Arg::P(rs1.s.x_sf.ptr),
                                    Arg::I(h as i32),
                                    Arg::F(cfg.rms_norm_eps),
                                ],
                            )?;
                        }
                        WeightKind::Gguf => {
                            rs1.gpu.launch(
                                rs1.k.tp2_pull_bf16_rmsnorm_bf16,
                                (mb_len as u32, 1, 1),
                                256,
                                0,
                                &[
                                    Arg::P(host_mb_ptr),
                                    Arg::P(rs1.s.h.ptr),
                                    Arg::P(rs1.w.layers[split].input_norm.ptr),
                                    Arg::P(rs1.s.x_bf16.ptr),
                                    Arg::I(h as i32),
                                    Arg::F(cfg.rms_norm_eps),
                                ],
                            )?;
                        }
                        WeightKind::Fq4 => {
                            rs1.gpu.launch(
                                rs1.k.tp2_pull_bf16_rmsnorm_quant,
                                (mb_len as u32, 1, 1),
                                256,
                                0,
                                &[
                                    Arg::P(host_mb_ptr),
                                    Arg::P(rs1.s.h.ptr),
                                    Arg::P(rs1.w.layers[split].input_norm.ptr),
                                    Arg::P(rs1.s.xq.ptr),
                                    Arg::P(rs1.s.x_scale.ptr),
                                    Arg::P(rs1.s.x_gsum.ptr),
                                    Arg::I(h as i32),
                                    Arg::F(cfg.rms_norm_eps),
                                ],
                            )?;
                        }
                    }

                    let mut own_swa = n_swa_lo;
                    let mut own_glob = n_glob_lo;
                    let mut peer_swa = 0usize;
                    let mut peer_glob = 0usize;
                    for l in split..n_layers {
                        if capture_taps {
                            if let Some(tap_idx) = DFLASH_TAPS.iter().position(|&tl| tl == l) {
                                let slot2 = tap_idx - 3; // layers 37 -> 0, 49 -> 1
                                let tap_dst = rs1.s.tap_buf2.ptr + (mb_off * 2 * h * 2) as u64;
                                rs1.gpu.launch(
                                    rs1.k.capture_tap_compact2_bf16,
                                    (((h / 8) as u32).div_ceil(256), mb_len as u32, 1),
                                    256,
                                    0,
                                    &[
                                        Arg::P(rs1.s.h.ptr),
                                        Arg::P(tap_dst),
                                        Arg::I(h as i32),
                                        Arg::I(slot2 as i32),
                                    ],
                                )?;
                            }
                        }
                        let is_last_layer = l + 1 == n_layers;
                        let (next_norm, quant_last_only) = if !is_last_layer {
                            (rs1.w.layers[l + 1].input_norm.ptr, false)
                        } else if is_last_mb && compute_logits {
                            (rs1.w.final_norm.ptr, true)
                        } else {
                            (0u64, false)
                        };
                        Self::enqueue_pp_layer(
                            rs1,
                            cfg,
                            l,
                            l - split,
                            own_swa,
                            own_glob,
                            peer_swa,
                            peer_glob,
                            rs1.s.h.ptr,
                            pos_ptr,
                            mb_len,
                            next_norm,
                            quant_last_only,
                        )?;
                        if cfg.is_sliding(l) {
                            own_swa += 1;
                            peer_swa += 1;
                        } else {
                            own_glob += 1;
                            peer_glob += 1;
                        }
                    }
                }

                // Final 1-token lm_head shard 1 on GPU1 + publish final norm output to GPU0!
                if compute_logits {
                    match &rs1.w.lm_head {
                        QuantMatrix::Nvfp4(nv) => {
                            let n8 = (h / 8) as u32;
                            rs1.gpu.launch(
                                rs1.k.tp2_publish_bf16_wc,
                                (n8.div_ceil(256), 1, 1),
                                256,
                                0,
                                &[Arg::P(rs1.s.x_bf16.ptr), Arg::P(ex.df_xq_g0_to_g1()), Arg::I(h as i32)],
                            )?;
                            rs1.gpu.write_value(ex.flag_g1_to_g0(SYNC_SLOT_PP_FINAL_XQ), flag_val)?;
                            rs1.gpu.launch(
                                rs1.k.lm_head_nvfp4_f32,
                                ((nv.n as u32).div_ceil(8), 1, 1),
                                128,
                                0,
                                &[
                                    Arg::P(nv.w_u8.ptr), Arg::P(nv.w_sf_tm.ptr), Arg::P(nv.tile_gscale.ptr),
                                    Arg::P(rs1.s.x_bf16.ptr), Arg::P(rs1.s.logits.ptr),
                                    Arg::I(nv.n as i32), Arg::I(nv.k as i32),
                                    Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                                ],
                            )?;
                        }
                        QuantMatrix::Gguf(gm) => {
                            let seg = &gm.segs[0];
                            let ks = rs1.k.ggml_lm.get(&seg.ggml_type)
                                .ok_or_else(|| anyhow::anyhow!("unsupported GGML lm_head type {}", seg.ggml_type))?;
                            let n8 = (h / 8) as u32;
                            rs1.gpu.launch(
                                rs1.k.tp2_publish_bf16_wc,
                                (n8.div_ceil(256), 1, 1),
                                256,
                                0,
                                &[Arg::P(rs1.s.x_bf16.ptr), Arg::P(ex.df_xq_g0_to_g1()), Arg::I(h as i32)],
                            )?;
                            rs1.gpu.write_value(ex.flag_g1_to_g0(SYNC_SLOT_PP_FINAL_XQ), flag_val)?;
                            rs1.gpu.launch(
                                ks.f32_gemv,
                                ((seg.n as u32).div_ceil(8), 1, 1),
                                128,
                                0,
                                &[
                                    Arg::P(seg.data.ptr), Arg::P(rs1.s.x_bf16.ptr), Arg::P(rs1.s.logits.ptr),
                                    Arg::I(seg.n as i32), Arg::I(seg.k as i32),
                                    Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                                ],
                            )?;
                        }
                        QuantMatrix::Fq4(fq) => {
                            let n_vec = (h / 16) as u32;
                            rs1.gpu.launch(
                                rs1.k.tp2_publish_df_xq_wc,
                                (n_vec.div_ceil(256), 1, 1),
                                256,
                                0,
                                &[
                                    Arg::P(rs1.s.xq.ptr), Arg::P(rs1.s.x_scale.ptr), Arg::P(rs1.s.x_gsum.ptr),
                                    Arg::P(ex.df_xq_g0_to_g1()), Arg::P(ex.df_xsc_g0_to_g1()), Arg::P(ex.df_xgs_g0_to_g1()),
                                    Arg::I(1), Arg::I(h as i32),
                                ],
                            )?;
                            rs1.gpu.write_value(ex.flag_g1_to_g0(SYNC_SLOT_PP_FINAL_XQ), flag_val)?;
                            rs1.gpu.launch(
                                rs1.k.lm_head_fq4_i8_f32,
                                ((fq.n as u32).div_ceil(8), 1, 1),
                                128,
                                0,
                                &[
                                    Arg::P(fq.qw.ptr), Arg::P(fq.sc_off.ptr),
                                    Arg::P(rs1.s.xq.ptr), Arg::P(rs1.s.x_scale.ptr), Arg::P(rs1.s.x_gsum.ptr),
                                    Arg::P(rs1.s.logits.ptr), Arg::I(fq.n as i32), Arg::I(fq.k as i32),
                                    Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                                ],
                            )?;
                        }
                    }
                    rs1.gpu.launch(
                        rs1.k.topk64_stage1,
                        (64, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs1.s.logits.ptr),
                            Arg::P(rs1.s.tk_part_val.ptr),
                            Arg::P(rs1.s.tk_part_id.ptr),
                            Arg::I(rs1.w.lm_head.n() as i32),
                            Arg::I(rs1.w.vocab_offset as i32),
                        ],
                    )?;
                    rs1.gpu.launch(
                        rs1.k.topk64_stage2,
                        (1, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs1.s.tk_part_val.ptr),
                            Arg::P(rs1.s.tk_part_id.ptr),
                            Arg::P(ex.topk_val_g1()),
                            Arg::P(ex.topk_id_g1()),
                            Arg::I(64 * 16),
                            Arg::I(TOPK_EXCHANGE as i32),
                        ],
                    )?;
                    rs1.gpu.write_value(ex.flag_g1_to_g0(SYNC_SLOT_LM_HEAD), flag_val)?;
                }
                Ok(())
            });

            // GPU0 stream: run all micro-batches `0..n_mb` through full layers `0..split`!
            rs0.gpu.force_bind();
            for mb in 0..n_mb {
                let mb_off = mb * pp_mb;
                let mb_len = (m - mb_off).min(pp_mb);
                let h_ptr = rs0.s.h.ptr;
                let pos_ptr = rs0.s.pos_dev_arr.ptr + (mb * 4) as u64;
                let host_mb_ptr = ex.buf_g0_to_g1(0) + (mb_off * h * 2) as u64;
                let emb_src = unsafe { host_emb_base.add(mb_off * h * 2) };
                rs0.gpu.htod_ptr(h_ptr, emb_src, mb_len * h * 2)?;

                rs0.gpu.launch(
                    rs0.k.embed_norm_bf16,
                    (mb_len as u32, 1, 1),
                    256,
                    0,
                    &[Arg::P(h_ptr), Arg::I(h as i32), Arg::F(cfg.rms_norm_eps)],
                )?;
                match rs0.w.kind {
                    WeightKind::Nvfp4 => {
                        rs0.gpu.launch(
                            rs0.k.rmsnorm_quant_nvfp4,
                            (mb_len as u32, 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(h_ptr), Arg::P(rs0.w.layers[0].input_norm.ptr),
                                Arg::P(rs0.s.x_u8.ptr), Arg::P(rs0.s.x_sf.ptr), Arg::P(0),
                                Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
                            ],
                        )?;
                    }
                    WeightKind::Gguf => {
                        rs0.gpu.launch(
                            rs0.k.rmsnorm_bf16,
                            (mb_len as u32, 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(h_ptr), Arg::P(rs0.w.layers[0].input_norm.ptr),
                                Arg::P(rs0.s.x_bf16.ptr),
                                Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
                            ],
                        )?;
                    }
                    WeightKind::Fq4 => {
                        rs0.gpu.launch(
                            rs0.k.rmsnorm_quant_i8_g256,
                            (mb_len as u32, 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(h_ptr), Arg::P(rs0.w.layers[0].input_norm.ptr),
                                Arg::P(rs0.s.xq.ptr), Arg::P(rs0.s.x_scale.ptr), Arg::P(rs0.s.x_gsum.ptr),
                                Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
                            ],
                        )?;
                    }
                }

                let mut swa_i = 0usize;
                let mut glob_i = 0usize;
                for l in 0..split {
                    if capture_taps {
                        if let Some(tap_idx) = DFLASH_TAPS.iter().position(|&tl| tl == l) {
                            let tap_dst = rs0.s.tap_buf.ptr + (mb_off * 5 * h * 2) as u64;
                            rs0.gpu.launch(
                                rs0.k.capture_tap_bf16,
                                (((h / 8) as u32).div_ceil(256), mb_len as u32, 1),
                                256,
                                0,
                                &[
                                    Arg::P(h_ptr),
                                    Arg::P(tap_dst),
                                    Arg::I(h as i32),
                                    Arg::I(tap_idx as i32),
                                ],
                            )?;
                        }
                    }
                    let next_norm = if l + 1 < split {
                        rs0.w.layers[l + 1].input_norm.ptr
                    } else {
                        0u64
                    };
                    Self::enqueue_pp_layer(
                        rs0,
                        cfg,
                        l,
                        l,
                        swa_i,
                        glob_i,
                        swa_i,
                        glob_i,
                        h_ptr,
                        pos_ptr,
                        mb_len,
                        next_norm,
                        false,
                    )?;
                    if cfg.is_sliding(l) { swa_i += 1; } else { glob_i += 1; }
                }

                // Publish [mb_len, H] BF16 to mapped host memory & signal GPU1!
                let n8 = ((mb_len * h) / 8) as u32;
                rs0.gpu.launch(
                    rs0.k.tp2_publish_bf16_wc,
                    (n8.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(h_ptr), Arg::P(host_mb_ptr), Arg::I((mb_len * h) as i32)],
                )?;
                rs0.gpu.write_value(ex.flag_g0_to_g1(SYNC_SLOT_PP_MB0 + mb), flag_val)?;
            }

            if compute_logits {
                rs0.gpu.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_PP_FINAL_XQ), flag_val)?;
                match &rs0.w.lm_head {
                    QuantMatrix::Nvfp4(nv) => {
                        let n8 = (h / 8) as u32;
                        rs0.gpu.launch(
                            rs0.k.tp2_pull_bf16_to_vram,
                            (n8.div_ceil(256), 1, 1),
                            256,
                            0,
                            &[Arg::P(ex.df_xq_g0_to_g1()), Arg::P(rs0.s.x_bf16.ptr), Arg::I(h as i32)],
                        )?;
                        rs0.gpu.launch(
                            rs0.k.lm_head_nvfp4_f32,
                            ((nv.n as u32).div_ceil(8), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(nv.w_u8.ptr), Arg::P(nv.w_sf_tm.ptr), Arg::P(nv.tile_gscale.ptr),
                                Arg::P(rs0.s.x_bf16.ptr), Arg::P(rs0.s.logits.ptr),
                                Arg::I(nv.n as i32), Arg::I(nv.k as i32),
                                Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                            ],
                        )?;
                    }
                    QuantMatrix::Gguf(gm) => {
                        let seg = &gm.segs[0];
                        let ks = rs0.k.ggml_lm.get(&seg.ggml_type)
                            .ok_or_else(|| anyhow::anyhow!("unsupported GGML lm_head type {}", seg.ggml_type))?;
                        let n8 = (h / 8) as u32;
                        rs0.gpu.launch(
                            rs0.k.tp2_pull_bf16_to_vram,
                            (n8.div_ceil(256), 1, 1),
                            256,
                            0,
                            &[Arg::P(ex.df_xq_g0_to_g1()), Arg::P(rs0.s.x_bf16.ptr), Arg::I(h as i32)],
                        )?;
                        rs0.gpu.launch(
                            ks.f32_gemv,
                            ((seg.n as u32).div_ceil(8), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(seg.data.ptr), Arg::P(rs0.s.x_bf16.ptr), Arg::P(rs0.s.logits.ptr),
                                Arg::I(seg.n as i32), Arg::I(seg.k as i32),
                                Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                            ],
                        )?;
                    }
                    QuantMatrix::Fq4(fq) => {
                        let n_vec = (h / 16) as u32;
                        rs0.gpu.launch(
                            rs0.k.tp2_pull_df_xq_to_vram,
                            (n_vec.div_ceil(256), 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(ex.df_xq_g0_to_g1()), Arg::P(ex.df_xsc_g0_to_g1()), Arg::P(ex.df_xgs_g0_to_g1()),
                                Arg::P(rs0.s.xq.ptr), Arg::P(rs0.s.x_scale.ptr), Arg::P(rs0.s.x_gsum.ptr),
                                Arg::I(1), Arg::I(h as i32),
                            ],
                        )?;
                        rs0.gpu.launch(
                            rs0.k.lm_head_fq4_i8_f32,
                            ((fq.n as u32).div_ceil(8), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(fq.qw.ptr), Arg::P(fq.sc_off.ptr),
                                Arg::P(rs0.s.xq.ptr), Arg::P(rs0.s.x_scale.ptr), Arg::P(rs0.s.x_gsum.ptr),
                                Arg::P(rs0.s.logits.ptr), Arg::I(fq.n as i32), Arg::I(fq.k as i32),
                                Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                            ],
                        )?;
                    }
                }
                rs0.gpu.launch(
                    rs0.k.topk64_stage1,
                    (64, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs0.s.logits.ptr),
                        Arg::P(rs0.s.tk_part_val.ptr),
                        Arg::P(rs0.s.tk_part_id.ptr),
                        Arg::I(rs0.w.lm_head.n() as i32),
                        Arg::I(rs0.w.vocab_offset as i32),
                    ],
                )?;
                rs0.gpu.launch(
                    rs0.k.topk64_stage2,
                    (1, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs0.s.tk_part_val.ptr),
                        Arg::P(rs0.s.tk_part_id.ptr),
                        Arg::P(rs0.s.tk_val.ptr),
                        Arg::P(rs0.s.tk_id.ptr),
                        Arg::I(64 * 16),
                        Arg::I(TOPK_EXCHANGE as i32),
                    ],
                )?;
                rs0.gpu.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_LM_HEAD), flag_val)?;
            }

            h1.join().unwrap()?;
            Ok(())
        })?;

        self.ranks[0].gpu.sync()?;
        self.ranks[1].gpu.sync()?;

        // Sync the newly written complement KV heads (`~6 MB/dir` for 512 tok -> ~3 ms DMA!)
        self.sync_pp_kv_bidir(start_pos, m, true)?;
        self.pp_synced = start_pos + m;

        // If DFlash-2 is attached, copy GPU1's compact taps 37 & 49 (`[m, 2, H]` <= 13.6 MB) to GPU0!
        if capture_taps {
            let tap_bytes = m * 2 * h * 2;
            let host_p = self.host_stage.host_ptr();
            self.ranks[1].gpu.dtoh_ptr(host_p, self.ranks[1].s.tap_buf2.ptr, tap_bytes)?;
            self.ranks[1].gpu.sync()?;
            self.ranks[0].gpu.htod_ptr(self.ranks[0].s.tap_buf2.ptr, host_p, tap_bytes)?;
            self.ranks[0].gpu.launch(
                self.ranks[0].k.scatter_taps_34_bf16,
                (((h / 8) as u32).div_ceil(256), m as u32, 2),
                256,
                0,
                &[
                    Arg::P(self.ranks[0].s.tap_buf2.ptr),
                    Arg::P(self.ranks[0].s.tap_buf.ptr),
                    Arg::I(h as i32),
                ],
            )?;
            self.ranks[0].gpu.sync()?;
        }

        self.pos += m;
        self.spec_committed_block_start = None;

        if !compute_logits {
            return Ok(Vec::new());
        }

        let g0_val: Vec<f32> = self.ranks[0].gpu.download(self.ranks[0].s.tk_val.ptr, TOPK_EXCHANGE)?;
        let g0_id: Vec<i32> = self.ranks[0].gpu.download(self.ranks[0].s.tk_id.ptr, TOPK_EXCHANGE)?;
        let ex = self.exchange.as_ref().unwrap();
        let g1_val: &[f32] = unsafe {
            std::slice::from_raw_parts(
                ex.flags_buf.host_ptr().add(crate::handoff::OFF_TOPK_VAL_G1) as *const f32,
                TOPK_EXCHANGE,
            )
        };
        let g1_id: &[i32] = unsafe {
            std::slice::from_raw_parts(
                ex.flags_buf.host_ptr().add(crate::handoff::OFF_TOPK_ID_G1) as *const i32,
                TOPK_EXCHANGE,
            )
        };
        let mut merged = Vec::with_capacity(TOPK_EXCHANGE * 2);
        for k in 0..TOPK_EXCHANGE {
            if g0_id[k] >= 0 { merged.push((g0_id[k] as u32, g0_val[k])); }
            if g1_id[k] >= 0 { merged.push((g1_id[k] as u32, g1_val[k])); }
        }
        merged.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        merged.truncate(TOPK_EXCHANGE);
        Ok(vec![merged])
    }
}
