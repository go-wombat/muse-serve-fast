//! DFlash-2 Wave-9 single-pass batched (`B=2..=4`, `M=32/48/64`) dual-GPU CUDA Graph drafting.

use anyhow::Result;
use mgx_core::HostEmbedTable;

use crate::gpu::{Arg, Gpu};
use crate::handoff::{
    Tp2Exchange, DF_NVFP4_SF_OFFSET, SLOT_SC_OFFSET, SYNC_SLOT_DF_MLP, SYNC_SLOT_DF_TOPK,
    SYNC_SLOT_DF_XQ,
};
use crate::model::SWA_RING_CAP;
use crate::weights::QuantMatrix;

use super::*;

impl DFlash2Engine {
    /// Batched GPU1 companion pass for `batch_n in 2..=4` (`M = 32/48/64` MLP + `N = 30/45/60` lm_head)!
    fn enqueue_g1_draft_batch(
        &self,
        gpu1: &Gpu,
        lm_head_hi: &QuantMatrix,
        vocab_offset: usize,
        ex: &Tp2Exchange,
        flag_val: u32,
        batch_n: usize,
    ) -> Result<()> {
        assert!(self.is_nvfp4 && (2..=4).contains(&batch_n));
        let k1 = self.k_g1.as_ref().unwrap();
        let h = self.cfg.hidden_size;
        let m = batch_n * DFLASH_BLOCK_SIZE;
        let n_slots = batch_n * DFLASH_NUM_SLOTS;
        let xu1 = self.g1_x_u8.as_ref().unwrap();
        let xs1 = self.g1_x_sf.as_ref().unwrap();
        let gu = self.g1_gu_out.as_ref().unwrap();
        let dn_u8 = self.g1_dn_x_u8.as_ref().unwrap();
        let dn_sf = self.g1_dn_x_sf.as_ref().unwrap();
        let sub_out = self.g1_sub_out.as_ref().unwrap();

        let pull_nv = |rows: usize, slot: usize| -> Result<()> {
            gpu1.wait_value(ex.flag_g0_to_g1(slot), flag_val)?;
            let n_u4 = ((rows * (h / 2)) / 16) as u32;
            gpu1.launch(
                k1.tp2_pull_df_nvfp4_to_vram,
                (n_u4.div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(ex.df_xq_g0_to_g1()),
                    Arg::P(ex.df_xq_g0_to_g1() + DF_NVFP4_SF_OFFSET as u64),
                    Arg::P(xu1.ptr),
                    Arg::P(xs1.ptr),
                    Arg::I(rows as i32),
                    Arg::I(h as i32),
                ],
            )
        };

        for (l, dl) in self.layers.iter().enumerate() {
            let w_gu = dl.peer_gu.as_ref().unwrap().as_nvfp4();
            let w_dn = dl.peer_dn.as_ref().unwrap().as_nvfp4();
            let slot = SYNC_SLOT_DF_MLP + l;
            let ping = l & 1;
            let peer_i = w_gu.n / 2;
            pull_nv(m, slot)?;
            if m <= 32 {
                gpu1.launch(
                    k1.gemm_nvfp4_mma_m32_bn64,
                    ((w_gu.n / 64) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(w_gu.w_u8.ptr), Arg::P(w_gu.w_sf_tm.ptr), Arg::P(w_gu.tile_gscale.ptr),
                        Arg::P(xu1.ptr), Arg::P(xs1.ptr), Arg::P(gu.ptr),
                        Arg::I(m as i32), Arg::I(w_gu.n as i32), Arg::I(h as i32),
                    ],
                )?;
            } else {
                gpu1.launch(
                    k1.gemm_nvfp4_mma_m64_bn64,
                    (1, (w_gu.n / 64) as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(w_gu.w_u8.ptr), Arg::P(w_gu.w_sf_tm.ptr), Arg::P(w_gu.tile_gscale.ptr),
                        Arg::P(xu1.ptr), Arg::P(xs1.ptr), Arg::P(gu.ptr),
                        Arg::I(m as i32), Arg::I(w_gu.n as i32), Arg::I(h as i32),
                    ],
                )?;
            }
            gpu1.launch(
                k1.swiglu_quant_nvfp4,
                (m as u32, 1, 1),
                512,
                0,
                &[
                    Arg::P(gu.ptr), Arg::P(dn_u8.ptr), Arg::P(dn_sf.ptr),
                    Arg::P(0), Arg::I(peer_i as i32),
                ],
            )?;
            let buf = ex.buf_g1_to_g0(ping);
            if m <= 32 {
                gpu1.launch(
                    k1.gemm_nvfp4_mma_m32_bn64_q8,
                    ((w_dn.n / 64) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(w_dn.w_u8.ptr), Arg::P(w_dn.w_sf_tm.ptr), Arg::P(w_dn.tile_gscale.ptr),
                        Arg::P(dn_u8.ptr), Arg::P(dn_sf.ptr), Arg::P(sub_out.ptr),
                        Arg::I(m as i32), Arg::I(w_dn.n as i32), Arg::I(peer_i as i32),
                        Arg::P(buf), Arg::P(buf + SLOT_SC_OFFSET as u64),
                    ],
                )?;
            } else {
                gpu1.launch(
                    k1.gemm_nvfp4_mma_m64_bn64,
                    (1, (w_dn.n / 64) as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(w_dn.w_u8.ptr), Arg::P(w_dn.w_sf_tm.ptr), Arg::P(w_dn.tile_gscale.ptr),
                        Arg::P(dn_u8.ptr), Arg::P(dn_sf.ptr), Arg::P(sub_out.ptr),
                        Arg::I(m as i32), Arg::I(w_dn.n as i32), Arg::I(peer_i as i32),
                    ],
                )?;
                gpu1.launch(
                    k1.tp2_publish_q8_wc,
                    (((h * m) as u32).div_ceil(1024), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(sub_out.ptr),
                        Arg::P(buf),
                        Arg::P(buf + SLOT_SC_OFFSET as u64),
                        Arg::I((h * m) as i32),
                    ],
                )?;
            }
            gpu1.write_value(ex.flag_g1_to_g0(slot), flag_val)?;
        }

        pull_nv(n_slots, SYNC_SLOT_DF_XQ)?;
        let lm_nv = lm_head_hi.as_nvfp4();
        let pv = self.g1_tk_part_v.as_ref().unwrap();
        let pi = self.g1_tk_part_i.as_ref().unwrap();
        let lm_ctas = gpu1.lm_head_ctas();
        let lm_kern = if n_slots <= 32 {
            k1.lm_head_nvfp4_mma_bm32_bn64_topk
        } else {
            k1.lm_head_nvfp4_mma_bm64_bn64_topk
        };
        gpu1.launch(
            lm_kern,
            (lm_ctas as u32, 1, 1),
            128,
            0,
            &[
                Arg::P(lm_nv.w_u8.ptr), Arg::P(lm_nv.w_sf_tm.ptr), Arg::P(lm_nv.tile_gscale.ptr),
                Arg::P(xu1.ptr), Arg::P(xs1.ptr),
                Arg::P(pv.ptr), Arg::P(pi.ptr),
                Arg::I(n_slots as i32), Arg::I(lm_nv.n as i32), Arg::I(lm_nv.k as i32),
                Arg::I(vocab_offset as i32), Arg::F(1.0f32), Arg::F(0.0f32),
            ],
        )?;
        gpu1.launch(
            k1.topk64_stage2,
            (n_slots as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(pv.ptr), Arg::P(pi.ptr),
                Arg::P(ex.df_topk_val_g1()), Arg::P(ex.df_topk_id_g1()),
                Arg::I((lm_ctas * 4) as i32), Arg::I(DFLASH_TOP_K as i32),
            ],
        )?;
        gpu1.write_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val)
    }

    /// Batched GPU0 core for `batch_n in 2..=4` (`M = 32/48/64` in ONE weight read, CUDA-Graph capturable!).
    fn enqueue_draft_batch_g0(
        &self,
        gpu0: &Gpu,
        lm_head_lo: &QuantMatrix,
        ex: Option<&Tp2Exchange>,
        flag_val: u32,
        batch_n: usize,
    ) -> Result<()> {
        assert!(self.is_nvfp4 && (2..=4).contains(&batch_n));
        let h = self.cfg.hidden_size;
        let n_q = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let q_full = n_q * self.cfg.head_dim;
        let kv_full = n_kv * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let kproj_out = 4 * (h / 16);
        let base_side1_off = (2 * h * 2) as u64;
        let m = batch_n * DFLASH_BLOCK_SIZE;
        let n_slots = batch_n * DFLASH_NUM_SLOTS;
        let ring_slot_elems = (self.ring_slot_bytes / 2) as u64;

        let publish = |ex: &Tp2Exchange, rows: usize, slot: usize| -> Result<()> {
            let n_u4 = ((rows * (h / 2)) / 16) as u32;
            gpu0.launch(
                self.k.tp2_publish_df_nvfp4_wc,
                (n_u4.div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(self.x_u8.ptr),
                    Arg::P(self.x_sf.ptr),
                    Arg::P(ex.df_xq_g0_to_g1()),
                    Arg::P(ex.df_xq_g0_to_g1() + DF_NVFP4_SF_OFFSET as u64),
                    Arg::I(rows as i32),
                    Arg::I(h as i32),
                ],
            )?;
            gpu0.write_value(ex.flag_g0_to_g1(slot), flag_val)
        };

        gpu0.launch(
            self.k.dflash_init_block_res,
            (m as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.anchor_emb_dev.ptr),
                Arg::P(self.mask_emb_dev.ptr),
                Arg::P(self.res.ptr),
                Arg::I(h as i32),
            ],
        )?;

        let (u_ptr, s_ptr) = if self.use_q_kproj { (self.x_u8.ptr, self.x_sf.ptr) } else { (0, 0) };
        gpu0.launch(
            self.k.dflash_rmsnorm_bf16_nvfp4,
            (m as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.res.ptr),
                Arg::P(self.layers[0].in_norm.ptr),
                Arg::P(self.x_norm.ptr),
                Arg::P(u_ptr),
                Arg::P(s_ptr),
                Arg::I(h as i32),
                Arg::F(eps),
            ],
        )?;

        for l in 0..self.layers.len() {
            let dl = &self.layers[l];
            match &dl.attn_kproj_q {
                Some(QuantMatrix::Nvfp4(kp)) => {
                    gpu0.launch(
                        self.k.gemm_nvfp4_mma_m32_bn64_f32,
                        ((kproj_out as u32).div_ceil(64), (m as u32).div_ceil(32), 1),
                        128,
                        0,
                        &[
                            Arg::P(kp.w_u8.ptr), Arg::P(kp.w_sf_tm.ptr), Arg::P(kp.tile_gscale.ptr),
                            Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr), Arg::P(self.conv_coeff.ptr),
                            Arg::I(m as i32), Arg::I(kproj_out as i32), Arg::I(h as i32),
                        ],
                    )?;
                }
                _ => {
                    gpu0.gemm_bf16(
                        self.x_norm.ptr,
                        dl.attn_kproj.as_ref().unwrap().ptr,
                        self.conv_coeff.ptr,
                        m,
                        h,
                        kproj_out,
                        kproj_out,
                    )?;
                }
            }
            gpu0.launch(
                self.k.dflash_conv_prepare_quant_nvfp4,
                (m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.x_norm.ptr), Arg::P(self.conv_coeff.ptr), Arg::P(dl.attn_base.ptr),
                    Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr), Arg::I(h as i32),
                ],
            )?;
            let qkv_nv = dl.qkv_proj.as_nvfp4();
            self.launch_nvfp4_on(
                gpu0, false, qkv_nv.w_u8.ptr, qkv_nv.w_sf_tm.ptr, qkv_nv.tile_gscale.ptr,
                self.x_u8.ptr, self.x_sf.ptr, 0, self.qkv_blk.ptr,
                m, q_full + 2 * kv_full, h,
            )?;
            gpu0.launch(
                self.k.dflash_block_qk_norm_rope,
                ((n_q + n_kv) as u32, m as u32, 1),
                128,
                0,
                &[
                    Arg::P(self.qkv_blk.ptr), Arg::P(dl.q_norm.ptr), Arg::P(dl.k_norm.ptr),
                    Arg::P(self.q_rot.ptr), Arg::P(dl.k_blk.ptr), Arg::P(dl.v_blk.ptr),
                    Arg::P(self.pos_dev.ptr), Arg::I(n_q as i32), Arg::I(n_kv as i32),
                    Arg::F(500000.0f32), Arg::F(eps),
                ],
            )?;
            gpu0.launch(
                self.k.dflash_bidir_attn_tc_s1_b,
                (n_kv as u32, (batch_n * 4) as u32, DFLASH_ATTN_SPLITS as u32),
                128,
                0,
                &[
                    Arg::P(self.q_rot.ptr), Arg::P(dl.k_ring.ptr), Arg::P(dl.v_ring.ptr),
                    Arg::P(dl.k_blk.ptr), Arg::P(dl.v_blk.ptr),
                    Arg::P(self.df_part_o.ptr), Arg::P(self.df_part_ml.ptr),
                    Arg::P(self.pos_dev.ptr), Arg::I(n_q as i32), Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32), Arg::I(self.cfg.sliding_window as i32), Arg::F(scale),
                    Arg::U64(ring_slot_elems),
                ],
            )?;
            gpu0.launch(
                self.k.dflash_attn_merge_quant_nvfp4,
                (m as u32, 1, 1),
                512,
                0,
                &[
                    Arg::P(self.df_part_o.ptr), Arg::P(self.df_part_ml.ptr),
                    Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                    Arg::I(n_q as i32), Arg::I(DFLASH_ATTN_SPLITS as i32),
                ],
            )?;
            let o_nv = dl.o_proj.as_nvfp4();
            self.launch_nvfp4_on(
                gpu0, false, o_nv.w_u8.ptr, o_nv.w_sf_tm.ptr, o_nv.tile_gscale.ptr,
                self.x_u8.ptr, self.x_sf.ptr, 0, self.sub_out.ptr,
                m, h, q_full,
            )?;
            let q_mode_attn = if self.use_q_kproj { 2i32 } else { 0i32 };
            gpu0.launch(
                self.k.dflash_conv_finish_add_rmsnorm_nvfp4,
                (m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.sub_out.ptr), Arg::P(self.conv_coeff.ptr),
                    Arg::P(dl.attn_base.ptr + base_side1_off), Arg::P(self.res.ptr),
                    Arg::P(dl.post_norm.ptr), Arg::P(self.x_norm.ptr),
                    Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                    Arg::I(h as i32), Arg::F(eps), Arg::I(q_mode_attn),
                ],
            )?;

            match &dl.mlp_kproj_q {
                Some(QuantMatrix::Nvfp4(kp)) => {
                    gpu0.launch(
                        self.k.gemm_nvfp4_mma_m32_bn64_f32,
                        ((kproj_out as u32).div_ceil(64), (m as u32).div_ceil(32), 1),
                        128,
                        0,
                        &[
                            Arg::P(kp.w_u8.ptr), Arg::P(kp.w_sf_tm.ptr), Arg::P(kp.tile_gscale.ptr),
                            Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr), Arg::P(self.conv_coeff.ptr),
                            Arg::I(m as i32), Arg::I(kproj_out as i32), Arg::I(h as i32),
                        ],
                    )?;
                }
                _ => {
                    gpu0.gemm_bf16(
                        self.x_norm.ptr,
                        dl.mlp_kproj.as_ref().unwrap().ptr,
                        self.conv_coeff.ptr,
                        m,
                        h,
                        kproj_out,
                        kproj_out,
                    )?;
                }
            }
            let sync_slot = SYNC_SLOT_DF_MLP + l;
            let local_i = dl.mlp_gu.n() / 2;
            gpu0.launch(
                self.k.dflash_conv_prepare_quant_nvfp4,
                (m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.x_norm.ptr), Arg::P(self.conv_coeff.ptr), Arg::P(dl.mlp_base.ptr),
                    Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr), Arg::I(h as i32),
                ],
            )?;
            if let Some(ex) = ex {
                publish(ex, m, sync_slot)?;
            }
            let gu_nv = dl.mlp_gu.as_nvfp4();
            self.launch_nvfp4_on(
                gpu0, false, gu_nv.w_u8.ptr, gu_nv.w_sf_tm.ptr, gu_nv.tile_gscale.ptr,
                self.x_u8.ptr, self.x_sf.ptr, 0, self.mlp_gu_out.ptr,
                m, gu_nv.n, h,
            )?;
            gpu0.launch(
                self.k.swiglu_quant_nvfp4,
                (m as u32, 1, 1),
                512,
                0,
                &[
                    Arg::P(self.mlp_gu_out.ptr), Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                    Arg::P(0), Arg::I(local_i as i32),
                ],
            )?;
            let dn_nv = dl.mlp_dn.as_nvfp4();
            self.launch_nvfp4_on(
                gpu0, false, dn_nv.w_u8.ptr, dn_nv.w_sf_tm.ptr, dn_nv.tile_gscale.ptr,
                self.x_u8.ptr, self.x_sf.ptr, 0, self.sub_out.ptr,
                m, h, local_i,
            )?;
            if let Some(ex) = ex {
                let ping = l & 1;
                let peer_buf = ex.buf_g1_to_g0(ping);
                gpu0.wait_value(ex.flag_g1_to_g0(sync_slot), flag_val)?;
                gpu0.launch(
                    self.k.tp2_add_q8_to_bf16_inplace,
                    (m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.sub_out.ptr),
                        Arg::P(peer_buf),
                        Arg::P(peer_buf + SLOT_SC_OFFSET as u64),
                        Arg::I(h as i32),
                    ],
                )?;
            }
            let is_last = l + 1 == self.layers.len();
            let next_norm_ptr = if is_last { self.norm.ptr } else { self.layers[l + 1].in_norm.ptr };
            let q_mode_mlp = if is_last { 1i32 } else if self.use_q_kproj { 2i32 } else { 0i32 };
            gpu0.launch(
                self.k.dflash_conv_finish_add_rmsnorm_nvfp4,
                (m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.sub_out.ptr), Arg::P(self.conv_coeff.ptr),
                    Arg::P(dl.mlp_base.ptr + base_side1_off), Arg::P(self.res.ptr),
                    Arg::P(next_norm_ptr), Arg::P(self.x_norm.ptr),
                    Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                    Arg::I(h as i32), Arg::F(eps), Arg::I(q_mode_mlp),
                ],
            )?;
        }

        // 2-GPU split NVFP4 lm_head across all `n_slots = B * 15` rows in ONE single weight pass!
        let nv = lm_head_lo.as_nvfp4();
        let lm_ctas = gpu0.lm_head_ctas();
        let lm_kern = if n_slots <= 32 {
            self.k.lm_head_nvfp4_mma_bm32_bn64_topk
        } else {
            self.k.lm_head_nvfp4_mma_bm64_bn64_topk
        };
        if let Some(ex) = ex {
            publish(ex, n_slots, SYNC_SLOT_DF_XQ)?;
            gpu0.launch(
                lm_kern,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(nv.w_u8.ptr), Arg::P(nv.w_sf_tm.ptr), Arg::P(nv.tile_gscale.ptr),
                    Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                    Arg::P(self.tk_part_v.ptr), Arg::P(self.tk_part_i.ptr),
                    Arg::I(n_slots as i32), Arg::I(nv.n as i32), Arg::I(nv.k as i32),
                    Arg::I(0), Arg::F(1.0f32), Arg::F(0.0f32),
                ],
            )?;
            gpu0.launch(
                self.k.topk64_stage2,
                (n_slots as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.tk_part_v.ptr), Arg::P(self.tk_part_i.ptr),
                    Arg::P(self.tk_v0.ptr), Arg::P(self.tk_i0.ptr),
                    Arg::I((lm_ctas * 4) as i32), Arg::I(DFLASH_TOP_K as i32),
                ],
            )?;
            gpu0.gemm_bf16(self.x_norm.ptr, self.sel_hproj.ptr, self.proj_h.ptr, m, h, 256, 256)?;
            gpu0.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val)?;
            gpu0.launch(
                self.k.dflash_merge_two_halves_top16,
                (n_slots as u32, 1, 1),
                32,
                0,
                &[
                    Arg::P(self.tk_v0.ptr), Arg::P(self.tk_i0.ptr),
                    Arg::P(ex.df_topk_val_g1()), Arg::P(ex.df_topk_id_g1()),
                    Arg::P(self.cand_v.ptr), Arg::P(self.cand_i.ptr),
                ],
            )?;
        } else {
            gpu0.launch(
                lm_kern,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(nv.w_u8.ptr), Arg::P(nv.w_sf_tm.ptr), Arg::P(nv.tile_gscale.ptr),
                    Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr),
                    Arg::P(self.tk_part_v.ptr), Arg::P(self.tk_part_i.ptr),
                    Arg::I(n_slots as i32), Arg::I(nv.n as i32), Arg::I(nv.k as i32),
                    Arg::I(0), Arg::F(1.0f32), Arg::F(0.0f32),
                ],
            )?;
            gpu0.launch(
                self.k.topk64_stage2,
                (n_slots as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.tk_part_v.ptr), Arg::P(self.tk_part_i.ptr),
                    Arg::P(self.cand_v.ptr), Arg::P(self.cand_i.ptr),
                    Arg::I((lm_ctas * 4) as i32), Arg::I(DFLASH_TOP_K as i32),
                ],
            )?;
            gpu0.gemm_bf16(self.x_norm.ptr, self.sel_hproj.ptr, self.proj_h.ptr, m, h, 256, 256)?;
        }

        gpu0.launch(
            self.k.dflash_selector_scores_b,
            (DFLASH_NUM_SLOTS as u32, batch_n as u32, 1),
            256,
            0,
            &[
                Arg::P(self.sel_pred.dev_ptr()),
                Arg::P(self.sel_succ.dev_ptr()),
                Arg::P(self.proj_h.ptr),
                Arg::P(self.cand_i.ptr),
                Arg::P(self.cand_v.ptr),
                Arg::P(self.anchor_dev.ptr),
                Arg::P(self.scores.ptr),
            ],
        )?;
        let cand_slice = unsafe {
            std::slice::from_raw_parts_mut(
                self.host_cand_i.host_ptr() as *mut i32,
                n_slots * DFLASH_TOP_K,
            )
        };
        let score_slice = unsafe {
            std::slice::from_raw_parts_mut(
                self.host_scores.host_ptr() as *mut f32,
                n_slots * DFLASH_TOP_K * DFLASH_TOP_K,
            )
        };
        gpu0.dtoh_async(cand_slice, self.cand_i.ptr)?;
        gpu0.dtoh_async(score_slice, self.scores.ptr)?;
        Ok(())
    }

    /// Single-pass Batched DFlash-2 for `B in 2..=4` concurrent requests (`M=32/48/64` CUDA Graph)!
    /// Cuts `B=2` draft latency from `6.3 ms -> ~3.7 ms` and `B=4` from `12.6 ms -> ~4.5 ms`!
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn draft_block_batch(
        &mut self,
        gpu0: &Gpu,
        gpu1: Option<&Gpu>,
        embed: &HostEmbedTable,
        lm_head_lo: &QuantMatrix,
        lm_head_hi: Option<&QuantMatrix>,
        vocab_offset_hi: usize,
        mut ex: Option<&mut Tp2Exchange>,
        items: &[(usize, u32, usize, f32, [f32; DFLASH_NUM_SLOTS])],
        use_graphs: bool,
    ) -> Result<Vec<DraftBlockResult>> {
        let b = items.len();
        anyhow::ensure!((2..=4).contains(&b) && b <= self.batch_slots && self.is_nvfp4);
        let h = self.cfg.hidden_size;
        let mut anchors = [0u32; 4];
        let mut pos_slot = [0i32; 8];
        let mut anc_i32 = [0i32; 4];
        for (bi, &(slot, anchor_id, block_pos, _, _)) in items.iter().enumerate() {
            anyhow::ensure!(slot < self.batch_slots);
            anchors[bi] = anchor_id;
            pos_slot[bi] = block_pos as i32;
            pos_slot[4 + bi] = slot as i32;
            anc_i32[bi] = anchor_id as i32;
        }
        {
            let dst: &mut [u16] = self.host_anchor_emb.as_mut_slice();
            embed.gather_into(&anchors[..b], &mut dst[..b * h]);
        }
        gpu0.htod_ptr(self.anchor_emb_dev.ptr, self.host_anchor_emb.host_ptr(), b * h * 2)?;
        gpu0.htod_async(self.pos_dev.ptr, &pos_slot)?;
        gpu0.htod_async(self.anchor_dev.ptr, &anc_i32[..b])?;

        let g_idx = b - 2;
        if use_graphs {
            if self.draft_batch_g0[g_idx].is_none() {
                gpu0.begin_capture()?;
                self.enqueue_draft_batch_g0(gpu0, lm_head_lo, ex.as_deref(), 1, b)?;
                self.draft_batch_g0[g_idx] = Some(gpu0.end_capture()?);

                if let (Some(g1), Some(lm_hi), Some(ex_ref)) = (gpu1, lm_head_hi, ex.as_deref()) {
                    g1.begin_capture()?;
                    self.enqueue_g1_draft_batch(g1, lm_hi, vocab_offset_hi, ex_ref, 1, b)?;
                    self.draft_batch_g1[g_idx] = Some(g1.end_capture()?);
                }
            }
            if let Some(ex_mut) = ex.as_deref_mut() {
                unsafe {
                    let flags = ex_mut.flags_buf.host_ptr();
                    for layer in 0..self.layers.len() {
                        let offset = (SYNC_SLOT_DF_MLP + layer) * 64;
                        std::ptr::write_volatile(flags.add(crate::handoff::OFF_FLAGS_G0_TO_G1 + offset) as *mut u32, 0);
                        std::ptr::write_volatile(flags.add(crate::handoff::OFF_FLAGS_G1_TO_G0 + offset) as *mut u32, 0);
                    }
                    std::ptr::write_volatile(flags.add(crate::handoff::OFF_FLAGS_G0_TO_G1 + SYNC_SLOT_DF_XQ * 64) as *mut u32, 0);
                    std::ptr::write_volatile(flags.add(crate::handoff::OFF_FLAGS_G1_TO_G0 + SYNC_SLOT_DF_TOPK * 64) as *mut u32, 0);
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                }
            }
            if let (Some(g1), Some(gr1)) = (gpu1, self.draft_batch_g1[g_idx].as_ref()) {
                g1.launch_graph(gr1)?;
            }
            gpu0.launch_graph(self.draft_batch_g0[g_idx].as_ref().unwrap())?;
        } else {
            let flag_val = ex.as_deref_mut().map(|e| e.next_epoch()).unwrap_or(1);
            if let (Some(g1), Some(lm_hi), Some(ex_ref)) = (gpu1, lm_head_hi, ex.as_deref()) {
                self.enqueue_g1_draft_batch(g1, lm_hi, vocab_offset_hi, ex_ref, flag_val, b)?;
            }
            self.enqueue_draft_batch_g0(gpu0, lm_head_lo, ex.as_deref(), flag_val, b)?;
        }

        gpu0.sync()?;
        if let Some(g1) = gpu1 {
            g1.sync()?;
        }

        let cands_raw: &[i32] = self.host_cand_i.as_slice();
        let scores_raw: &[f32] = self.host_scores.as_slice();
        let mut results = Vec::with_capacity(b);
        for (bi, &(_, _, _, temperature, ref uniforms)) in items.iter().enumerate() {
            let e_base = bi * DFLASH_NUM_SLOTS;
            let mut cand_ids = [[0u32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
            let mut scores = [[[0.0f32; DFLASH_TOP_K]; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
            for e in 0..DFLASH_NUM_SLOTS {
                let ge = e_base + e;
                for c in 0..DFLASH_TOP_K {
                    cand_ids[e][c] = cands_raw[ge * DFLASH_TOP_K + c] as u32;
                }
                for p in 0..DFLASH_TOP_K {
                    let base = (ge * DFLASH_TOP_K + p) * DFLASH_TOP_K;
                    scores[e][p].copy_from_slice(&scores_raw[base..base + DFLASH_TOP_K]);
                }
            }
            let (draft_ids, q_probs) = selector_markov_walk(&cand_ids, &scores, temperature, uniforms);
            results.push(DraftBlockResult {
                draft_ids,
                cand_ids,
                q_probs,
                scores,
            });
        }
        Ok(results)
    }
}
