//! DFlash-2 solo (`B=1`) drafting, dual-GPU CUDA Graph capture/replay, 2-step chaining, and debug helpers.

use anyhow::Result;
use mgx_core::HostEmbedTable;

use crate::config::RuntimeConfig;
use crate::gpu::{Arg, Gpu};
use crate::handoff::{
    Tp2Exchange, DF_NVFP4_SF_OFFSET, SLOT_SC_OFFSET, SYNC_SLOT_DF_MLP, SYNC_SLOT_DF_TOPK,
    SYNC_SLOT_DF_XQ,
};
use crate::model::SWA_RING_CAP;
use crate::weights::{Q2LmHead, QuantMatrix, Q2_SCREEN_CTAS};

use super::*;

impl DFlash2Engine {
    fn enqueue_g0_head_half(
        &self,
        gpu: &Gpu,
        lm_head_lo: &QuantMatrix,
        q2_lo: Option<&Q2LmHead>,
        out_v: u64,
        out_i: u64,
    ) -> Result<()> {
        if let QuantMatrix::Gguf(gm) = lm_head_lo {
            let seg = &gm.segs[0];
            let kern = *self.k.ggml_lm_m16.get(&seg.ggml_type)
                .ok_or_else(|| anyhow::anyhow!("unsupported DFlash GGML lm_head type {}", seg.ggml_type))?;
            let lm_ctas = gpu.lm_head_ctas();
            let h = self.cfg.hidden_size;
            gpu.launch(
                kern,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(seg.data.ptr),
                    Arg::P(self.x_norm.ptr + (h * 2) as u64),
                    Arg::P(self.tk_part_v.ptr),
                    Arg::P(self.tk_part_i.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(seg.n as i32),
                    Arg::I(seg.k as i32),
                    Arg::I(0),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )?;
            return gpu.launch(
                self.k.topk64_stage2,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.tk_part_v.ptr),
                    Arg::P(self.tk_part_i.ptr),
                    Arg::P(out_v),
                    Arg::P(out_i),
                    Arg::I((lm_ctas * 4) as i32),
                    Arg::I(DFLASH_TOP_K as i32),
                ],
            );
        }
        if let QuantMatrix::Nvfp4(nv) = lm_head_lo {
            if let Some(q2) = q2_lo {
                gpu.launch(
                    self.k.q2_prep_nvfp4_to_i8_gsum32,
                    (DFLASH_NUM_SLOTS as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.x_u8.ptr),
                        Arg::P(self.x_sf.ptr),
                        Arg::P(self.xq.ptr),
                        Arg::P(self.q2_gsum32.ptr),
                        Arg::I(q2.k as i32),
                    ],
                )?;
                gpu.launch(
                    self.k.lm_head_q2_screen_i8_mma,
                    (Q2_SCREEN_CTAS as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(q2.data.ptr),
                        Arg::P(q2.scale.ptr),
                        Arg::P(self.xq.ptr),
                        Arg::P(self.q2_gsum32.ptr),
                        Arg::P(self.q2_cand_val.ptr),
                        Arg::P(self.q2_cand_id.ptr),
                        Arg::I(DFLASH_NUM_SLOTS as i32),
                        Arg::I(q2.n as i32),
                        Arg::I(q2.k as i32),
                    ],
                )?;
                return gpu.launch(
                    self.k.lm_head_nvfp4_rescore_top128,
                    (DFLASH_NUM_SLOTS as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(nv.w_u8.ptr),
                        Arg::P(nv.w_sf_tm.ptr),
                        Arg::P(nv.tile_gscale.ptr),
                        Arg::P(self.x_u8.ptr),
                        Arg::P(self.x_sf.ptr),
                        Arg::P(self.q2_cand_val.ptr),
                        Arg::P(self.q2_cand_id.ptr),
                        Arg::P(out_v),
                        Arg::P(out_i),
                        Arg::I((Q2_SCREEN_CTAS * 2) as i32),
                        Arg::I(nv.n as i32),
                        Arg::I(nv.k as i32),
                        Arg::I(0),
                        Arg::I(DFLASH_TOP_K as i32),
                        Arg::F(1.0f32),
                        Arg::F(0.0f32),
                    ],
                );
            }
            let lm_ctas = gpu.lm_head_ctas();
            gpu.launch(
                self.k.lm_head_nvfp4_mma_bn64_topk,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(nv.w_u8.ptr),
                    Arg::P(nv.w_sf_tm.ptr),
                    Arg::P(nv.tile_gscale.ptr),
                    Arg::P(self.x_u8.ptr),
                    Arg::P(self.x_sf.ptr),
                    Arg::P(self.tk_part_v.ptr),
                    Arg::P(self.tk_part_i.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(nv.n as i32),
                    Arg::I(nv.k as i32),
                    Arg::I(0),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )?;
            return gpu.launch(
                self.k.topk64_stage2,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.tk_part_v.ptr),
                    Arg::P(self.tk_part_i.ptr),
                    Arg::P(out_v),
                    Arg::P(out_i),
                    Arg::I((lm_ctas * 4) as i32),
                    Arg::I(DFLASH_TOP_K as i32),
                ],
            );
        }
        let lm_head_lo = lm_head_lo.as_fq4();
        if let Some(q2) = q2_lo {
            gpu.launch(
                self.k.q2_prep_x_gsum32,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.xq.ptr),
                    Arg::P(self.q2_gsum32.ptr),
                    Arg::I(q2.k as i32),
                ],
            )?;
            gpu.launch(
                self.k.lm_head_q2_screen_i8_mma,
                (Q2_SCREEN_CTAS as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(q2.data.ptr),
                    Arg::P(q2.scale.ptr),
                    Arg::P(self.xq.ptr),
                    Arg::P(self.q2_gsum32.ptr),
                    Arg::P(self.q2_cand_val.ptr),
                    Arg::P(self.q2_cand_id.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(q2.n as i32),
                    Arg::I(q2.k as i32),
                ],
            )?;
            gpu.launch(
                self.k.lm_head_fq4_rescore_top128,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(lm_head_lo.qw.ptr),
                    Arg::P(lm_head_lo.sc_off.ptr),
                    Arg::P(self.xq.ptr),
                    Arg::P(self.x_scale.ptr),
                    Arg::P(self.x_gsum.ptr),
                    Arg::P(self.q2_cand_val.ptr),
                    Arg::P(self.q2_cand_id.ptr),
                    Arg::P(out_v),
                    Arg::P(out_i),
                    Arg::I((Q2_SCREEN_CTAS * 2) as i32),
                    Arg::I(lm_head_lo.k as i32),
                    Arg::I(0),
                    Arg::I(DFLASH_TOP_K as i32),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )
        } else {
            // Exact FRAC_Q4_G256 2-stage cp.async BN=64 fused Top-4/CTA (ZERO logit HBM write!)
            let lm_ctas = gpu.lm_head_ctas();
            gpu.launch(
                self.k.lm_head_fq4_i8_mma_bn64_topk,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(lm_head_lo.qw.ptr),
                    Arg::P(lm_head_lo.sc_off_gm.ptr),
                    Arg::P(self.xq.ptr),
                    Arg::P(self.x_scale.ptr),
                    Arg::P(self.x_gsum.ptr),
                    Arg::P(self.tk_part_v.ptr),
                    Arg::P(self.tk_part_i.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(lm_head_lo.n as i32),
                    Arg::I(lm_head_lo.k as i32),
                    Arg::I(0),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )?;
            gpu.launch(
                self.k.topk64_stage2,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.tk_part_v.ptr),
                    Arg::P(self.tk_part_i.ptr),
                    Arg::P(out_v),
                    Arg::P(out_i),
                    Arg::I((lm_ctas * 4) as i32),
                    Arg::I(DFLASH_TOP_K as i32),
                ],
            )
        }
    }

    fn enqueue_g1_draft(
        &self,
        gpu1: &Gpu,
        lm_head_hi: &QuantMatrix,
        q2_hi: Option<&Q2LmHead>,
        vocab_offset: usize,
        ex: &Tp2Exchange,
        flag_val: u32,
    ) -> Result<()> {
        let k1 = self.k_g1.as_ref().unwrap();
        let h = self.cfg.hidden_size;
        if self.is_nvfp4 {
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
                pull_nv(DFLASH_BLOCK_SIZE, slot)?;
                gpu1.launch(
                    k1.gemm_nvfp4_mma_m16_bn64,
                    ((w_gu.n / 64) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(w_gu.w_u8.ptr), Arg::P(w_gu.w_sf_tm.ptr), Arg::P(w_gu.tile_gscale.ptr),
                        Arg::P(xu1.ptr), Arg::P(xs1.ptr), Arg::P(gu.ptr),
                        Arg::I(DFLASH_BLOCK_SIZE as i32), Arg::I(w_gu.n as i32), Arg::I(h as i32),
                    ],
                )?;
                gpu1.launch(
                    k1.swiglu_quant_nvfp4,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    512,
                    0,
                    &[
                        Arg::P(gu.ptr), Arg::P(dn_u8.ptr), Arg::P(dn_sf.ptr),
                        Arg::P(0), Arg::I(peer_i as i32),
                    ],
                )?;
                let buf = ex.buf_g1_to_g0(ping);
                gpu1.launch(
                    k1.gemm_nvfp4_mma_m16_bn64_q8,
                    ((w_dn.n / 64) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(w_dn.w_u8.ptr), Arg::P(w_dn.w_sf_tm.ptr), Arg::P(w_dn.tile_gscale.ptr),
                        Arg::P(dn_u8.ptr), Arg::P(dn_sf.ptr), Arg::P(sub_out.ptr),
                        Arg::I(DFLASH_BLOCK_SIZE as i32), Arg::I(w_dn.n as i32), Arg::I(peer_i as i32),
                        Arg::P(buf), Arg::P(buf + SLOT_SC_OFFSET as u64),
                    ],
                )?;
                gpu1.write_value(ex.flag_g1_to_g0(slot), flag_val)?;
            }
            if let QuantMatrix::Gguf(gm) = lm_head_hi {
                gpu1.wait_value(ex.flag_g0_to_g1(SYNC_SLOT_DF_XQ), flag_val)?;
                let total_elems = DFLASH_NUM_SLOTS * h;
                let n8 = (total_elems / 8) as u32;
                gpu1.launch(
                    k1.tp2_pull_bf16_to_vram,
                    (n8.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(ex.df_xq_g0_to_g1()), Arg::P(sub_out.ptr), Arg::I(total_elems as i32)],
                )?;
                let seg = &gm.segs[0];
                let kern = *k1.ggml_lm_m16.get(&seg.ggml_type)
                    .ok_or_else(|| anyhow::anyhow!("unsupported GPU1 DFlash GGML lm_head type {}", seg.ggml_type))?;
                let pv = self.g1_tk_part_v.as_ref().unwrap();
                let pi = self.g1_tk_part_i.as_ref().unwrap();
                let lm_ctas = gpu1.lm_head_ctas();
                gpu1.launch(
                    kern,
                    (lm_ctas as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(seg.data.ptr), Arg::P(sub_out.ptr),
                        Arg::P(pv.ptr), Arg::P(pi.ptr),
                        Arg::I(DFLASH_NUM_SLOTS as i32), Arg::I(seg.n as i32), Arg::I(seg.k as i32),
                        Arg::I(vocab_offset as i32), Arg::F(1.0f32), Arg::F(0.0f32),
                    ],
                )?;
                gpu1.launch(
                    k1.topk64_stage2,
                    (DFLASH_NUM_SLOTS as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(pv.ptr), Arg::P(pi.ptr),
                        Arg::P(ex.df_topk_val_g1()), Arg::P(ex.df_topk_id_g1()),
                        Arg::I((lm_ctas * 4) as i32), Arg::I(DFLASH_TOP_K as i32),
                    ],
                )?;
                return gpu1.write_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val);
            }
            pull_nv(DFLASH_NUM_SLOTS, SYNC_SLOT_DF_XQ)?;
            let lm_nv = lm_head_hi.as_nvfp4();
            if let Some(q2) = q2_hi {
                let xq1 = self.g1_xq.as_ref().unwrap();
                let gs32 = self.g1_q2_gsum32.as_ref().unwrap();
                let cv = self.g1_q2_cand_val.as_ref().unwrap();
                let ci = self.g1_q2_cand_id.as_ref().unwrap();
                gpu1.launch(
                    k1.q2_prep_nvfp4_to_i8_gsum32,
                    (DFLASH_NUM_SLOTS as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(xu1.ptr),
                        Arg::P(xs1.ptr),
                        Arg::P(xq1.ptr),
                        Arg::P(gs32.ptr),
                        Arg::I(q2.k as i32),
                    ],
                )?;
                gpu1.launch(
                    k1.lm_head_q2_screen_i8_mma,
                    (Q2_SCREEN_CTAS as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(q2.data.ptr),
                        Arg::P(q2.scale.ptr),
                        Arg::P(xq1.ptr),
                        Arg::P(gs32.ptr),
                        Arg::P(cv.ptr),
                        Arg::P(ci.ptr),
                        Arg::I(DFLASH_NUM_SLOTS as i32),
                        Arg::I(q2.n as i32),
                        Arg::I(q2.k as i32),
                    ],
                )?;
                gpu1.launch(
                    k1.lm_head_nvfp4_rescore_top128,
                    (DFLASH_NUM_SLOTS as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(lm_nv.w_u8.ptr),
                        Arg::P(lm_nv.w_sf_tm.ptr),
                        Arg::P(lm_nv.tile_gscale.ptr),
                        Arg::P(xu1.ptr),
                        Arg::P(xs1.ptr),
                        Arg::P(cv.ptr),
                        Arg::P(ci.ptr),
                        Arg::P(ex.df_topk_val_g1()),
                        Arg::P(ex.df_topk_id_g1()),
                        Arg::I((Q2_SCREEN_CTAS * 2) as i32),
                        Arg::I(lm_nv.n as i32),
                        Arg::I(lm_nv.k as i32),
                        Arg::I(vocab_offset as i32),
                        Arg::I(DFLASH_TOP_K as i32),
                        Arg::F(1.0f32),
                        Arg::F(0.0f32),
                    ],
                )?;
                return gpu1.write_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val);
            }
            let pv = self.g1_tk_part_v.as_ref().unwrap();
            let pi = self.g1_tk_part_i.as_ref().unwrap();
            let lm_ctas = gpu1.lm_head_ctas();
            gpu1.launch(
                k1.lm_head_nvfp4_mma_bn64_topk,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(lm_nv.w_u8.ptr), Arg::P(lm_nv.w_sf_tm.ptr), Arg::P(lm_nv.tile_gscale.ptr),
                    Arg::P(xu1.ptr), Arg::P(xs1.ptr),
                    Arg::P(pv.ptr), Arg::P(pi.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32), Arg::I(lm_nv.n as i32), Arg::I(lm_nv.k as i32),
                    Arg::I(vocab_offset as i32), Arg::F(1.0f32), Arg::F(0.0f32),
                ],
            )?;
            gpu1.launch(
                k1.topk64_stage2,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(pv.ptr), Arg::P(pi.ptr),
                    Arg::P(ex.df_topk_val_g1()), Arg::P(ex.df_topk_id_g1()),
                    Arg::I((lm_ctas * 4) as i32), Arg::I(DFLASH_TOP_K as i32),
                ],
            )?;
            return gpu1.write_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val);
        }

        let lm_head_hi_is_gguf = lm_head_hi.is_gguf();
        let xq1 = self.g1_xq.as_ref().unwrap();
        let xsc1 = self.g1_x_scale.as_ref().unwrap();
        let xgs1 = self.g1_x_gsum.as_ref().unwrap();
        let pull = |rows: usize, slot: usize| -> Result<()> {
            gpu1.wait_value(ex.flag_g0_to_g1(slot), flag_val)?;
            let n_vec = ((rows * h) / 16) as u32;
            gpu1.launch(
                k1.tp2_pull_df_xq_to_vram,
                (n_vec.div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(ex.df_xq_g0_to_g1()),
                    Arg::P(ex.df_xsc_g0_to_g1()),
                    Arg::P(ex.df_xgs_g0_to_g1()),
                    Arg::P(xq1.ptr),
                    Arg::P(xsc1.ptr),
                    Arg::P(xgs1.ptr),
                    Arg::I(rows as i32),
                    Arg::I(h as i32),
                ],
            )
        };
        let gu = self.g1_gu_out.as_ref().unwrap();
        let dn_xq = self.g1_dn_xq.as_ref().unwrap();
        let dn_xsc = self.g1_dn_x_scale.as_ref().unwrap();
        let dn_xgs = self.g1_dn_x_gsum.as_ref().unwrap();
        let sub_out = self.g1_sub_out.as_ref().unwrap();
        for (l, dl) in self.layers.iter().enumerate() {
            let w_gu = dl.peer_gu.as_ref().unwrap().as_fq4();
            let w_dn = dl.peer_dn.as_ref().unwrap().as_fq4();
            let slot = SYNC_SLOT_DF_MLP + l;
            let ping = l & 1;
            let peer_i = w_gu.n / 2;
            pull(DFLASH_BLOCK_SIZE, slot)?;
            gpu1.launch(
                k1.gemm_fq4_i8_mma_bn64,
                ((w_gu.n / 64) as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(w_gu.qw.ptr), Arg::P(w_gu.sc_off_gm.ptr),
                    Arg::P(xq1.ptr), Arg::P(xsc1.ptr), Arg::P(xgs1.ptr),
                    Arg::P(gu.ptr), Arg::I(DFLASH_BLOCK_SIZE as i32),
                    Arg::I(w_gu.n as i32), Arg::I(h as i32),
                ],
            )?;
            gpu1.launch(
                k1.swiglu_quant_i8_g256,
                (DFLASH_BLOCK_SIZE as u32, 1, 1),
                512,
                0,
                &[
                    Arg::P(gu.ptr), Arg::P(dn_xq.ptr), Arg::P(dn_xsc.ptr),
                    Arg::P(dn_xgs.ptr), Arg::I(peer_i as i32),
                ],
            )?;
            let buf = ex.buf_g1_to_g0(ping);
            gpu1.launch(
                k1.gemm_fq4_i8_mma_bn64_q8,
                ((w_dn.n / 64) as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(w_dn.qw.ptr), Arg::P(w_dn.sc_off_gm.ptr),
                    Arg::P(dn_xq.ptr), Arg::P(dn_xsc.ptr), Arg::P(dn_xgs.ptr),
                    Arg::P(sub_out.ptr), Arg::I(DFLASH_BLOCK_SIZE as i32),
                    Arg::I(w_dn.n as i32), Arg::I(peer_i as i32),
                    Arg::P(buf), Arg::P(buf + SLOT_SC_OFFSET as u64),
                ],
            )?;
            gpu1.write_value(ex.flag_g1_to_g0(slot), flag_val)?;
        }

        if lm_head_hi_is_gguf {
            gpu1.wait_value(ex.flag_g0_to_g1(SYNC_SLOT_DF_XQ), flag_val)?;
            let total_elems = DFLASH_NUM_SLOTS * h;
            let n8 = (total_elems / 8) as u32;
            gpu1.launch(
                k1.tp2_pull_bf16_to_vram,
                (n8.div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(ex.df_xq_g0_to_g1()), Arg::P(sub_out.ptr), Arg::I(total_elems as i32)],
            )?;
            let seg = &lm_head_hi.as_gguf().segs[0];
            let kern = *k1.ggml_lm_m16.get(&seg.ggml_type)
                .ok_or_else(|| anyhow::anyhow!("unsupported GPU1 DFlash GGML lm_head type {}", seg.ggml_type))?;
            let pv = self.g1_tk_part_v.as_ref().unwrap();
            let pi = self.g1_tk_part_i.as_ref().unwrap();
            let lm_ctas = gpu1.lm_head_ctas();
            gpu1.launch(
                kern,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(seg.data.ptr), Arg::P(sub_out.ptr),
                    Arg::P(pv.ptr), Arg::P(pi.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32), Arg::I(seg.n as i32), Arg::I(seg.k as i32),
                    Arg::I(vocab_offset as i32), Arg::F(1.0f32), Arg::F(0.0f32),
                ],
            )?;
            gpu1.launch(
                k1.topk64_stage2,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(pv.ptr), Arg::P(pi.ptr),
                    Arg::P(ex.df_topk_val_g1()), Arg::P(ex.df_topk_id_g1()),
                    Arg::I((lm_ctas * 4) as i32), Arg::I(DFLASH_TOP_K as i32),
                ],
            )?;
            return gpu1.write_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val);
        }
        let lm_head_hi = lm_head_hi.as_fq4();
        pull(DFLASH_NUM_SLOTS, SYNC_SLOT_DF_XQ)?;
        if let Some(q2) = q2_hi {
            let gs32 = self.g1_q2_gsum32.as_ref().unwrap();
            let cv = self.g1_q2_cand_val.as_ref().unwrap();
            let ci = self.g1_q2_cand_id.as_ref().unwrap();
            gpu1.launch(
                k1.q2_prep_x_gsum32,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(xq1.ptr),
                    Arg::P(gs32.ptr),
                    Arg::I(q2.k as i32),
                ],
            )?;
            gpu1.launch(
                k1.lm_head_q2_screen_i8_mma,
                (Q2_SCREEN_CTAS as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(q2.data.ptr),
                    Arg::P(q2.scale.ptr),
                    Arg::P(xq1.ptr),
                    Arg::P(gs32.ptr),
                    Arg::P(cv.ptr),
                    Arg::P(ci.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(q2.n as i32),
                    Arg::I(q2.k as i32),
                ],
            )?;
            gpu1.launch(
                k1.lm_head_fq4_rescore_top128,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(lm_head_hi.qw.ptr),
                    Arg::P(lm_head_hi.sc_off.ptr),
                    Arg::P(xq1.ptr),
                    Arg::P(xsc1.ptr),
                    Arg::P(xgs1.ptr),
                    Arg::P(cv.ptr),
                    Arg::P(ci.ptr),
                    Arg::P(ex.df_topk_val_g1()),
                    Arg::P(ex.df_topk_id_g1()),
                    Arg::I((Q2_SCREEN_CTAS * 2) as i32),
                    Arg::I(lm_head_hi.k as i32),
                    Arg::I(vocab_offset as i32),
                    Arg::I(DFLASH_TOP_K as i32),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )?;
        } else {
            let pv = self.g1_tk_part_v.as_ref().unwrap();
            let pi = self.g1_tk_part_i.as_ref().unwrap();
            let lm_ctas = gpu1.lm_head_ctas();
            gpu1.launch(
                k1.lm_head_fq4_i8_mma_bn64_topk,
                (lm_ctas as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(lm_head_hi.qw.ptr),
                    Arg::P(lm_head_hi.sc_off_gm.ptr),
                    Arg::P(xq1.ptr),
                    Arg::P(xsc1.ptr),
                    Arg::P(xgs1.ptr),
                    Arg::P(pv.ptr),
                    Arg::P(pi.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(lm_head_hi.n as i32),
                    Arg::I(lm_head_hi.k as i32),
                    Arg::I(vocab_offset as i32),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )?;
            gpu1.launch(
                k1.topk64_stage2,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(pv.ptr),
                    Arg::P(pi.ptr),
                    Arg::P(ex.df_topk_val_g1()),
                    Arg::P(ex.df_topk_id_g1()),
                    Arg::I((lm_ctas * 4) as i32),
                    Arg::I(DFLASH_TOP_K as i32),
                ],
            )?;
        }
        gpu1.write_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val)
    }

    /// Enqueue the full 16-token DFlash-2 forward + 2-GPU split lm_head + top-16 + `CandidateSelector`
    /// lattice + async D2H to pinned host memory on GPU0 (capturable as a single CUDA Graph!).
    fn enqueue_draft_core_g0(
        &self,
        gpu0: &Gpu,
        lm_head_lo: &QuantMatrix,
        q2_lo: Option<&Q2LmHead>,
        ex: Option<&Tp2Exchange>,
        flag_val: u32,
        slot: usize,
    ) -> Result<()> {
        assert!(slot < self.batch_slots);
        let ring_off = (slot * self.ring_slot_bytes) as u64;
        let h = self.cfg.hidden_size;
        let n_q = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let q_full = n_q * self.cfg.head_dim;
        let kv_full = n_kv * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let kproj_out = 4 * (h / 16); // 1664
        let base_side1_off = (2 * h * 2) as u64;
        let publish = |ex: &Tp2Exchange, rows: usize, slot: usize| -> Result<()> {
            if self.is_nvfp4 {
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
            } else {
                let n_vec = ((rows * h) / 16) as u32;
                gpu0.launch(
                    self.k.tp2_publish_df_xq_wc,
                    (n_vec.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.xq.ptr),
                        Arg::P(self.x_scale.ptr),
                        Arg::P(self.x_gsum.ptr),
                        Arg::P(ex.df_xq_g0_to_g1()),
                        Arg::P(ex.df_xsc_g0_to_g1()),
                        Arg::P(ex.df_xgs_g0_to_g1()),
                        Arg::I(rows as i32),
                        Arg::I(h as i32),
                    ],
                )?;
            }
            gpu0.write_value(ex.flag_g0_to_g1(slot), flag_val)
        };

        // 0. Init res[0] = anchor_emb, res[1..15] = static mask_emb (zero 213 KB H2D!)
        gpu0.launch(
            self.k.dflash_init_block_res,
            (DFLASH_BLOCK_SIZE as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.anchor_emb_dev.ptr),
                Arg::P(self.mask_emb_dev.ptr),
                Arg::P(self.res.ptr),
                Arg::I(h as i32),
            ],
        )?;

        // Layer 0 input_layernorm (+ fused quant of x_norm if using quantized kproj!)
        if self.is_nvfp4 {
            let (u_ptr, s_ptr) = if self.use_q_kproj { (self.x_u8.ptr, self.x_sf.ptr) } else { (0, 0) };
            gpu0.launch(
                self.k.dflash_rmsnorm_bf16_nvfp4,
                (DFLASH_BLOCK_SIZE as u32, 1, 1),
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
        } else {
            let (q_ptr, qs_ptr, qg_ptr) = if self.use_q_kproj {
                (self.xq.ptr, self.x_scale.ptr, self.x_gsum.ptr)
            } else {
                (0, 0, 0)
            };
            gpu0.launch(
                self.k.dflash_rmsnorm_bf16,
                (DFLASH_BLOCK_SIZE as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.res.ptr),
                    Arg::P(self.layers[0].in_norm.ptr),
                    Arg::P(self.x_norm.ptr),
                    Arg::P(q_ptr),
                    Arg::P(qs_ptr),
                    Arg::P(qg_ptr),
                    Arg::I(h as i32),
                    Arg::F(eps),
                ],
            )?;
        }

        for l in 0..self.layers.len() {
            let dl = &self.layers[l];

            // 1. Attention DFlashGroupedConv prepare + quant
            match &dl.attn_kproj_q {
                Some(QuantMatrix::Nvfp4(kp)) => {
                    gpu0.launch(
                        self.k.gemm_nvfp4_mma_m16_bn64_f32,
                        ((kproj_out as u32).div_ceil(64), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(kp.w_u8.ptr), Arg::P(kp.w_sf_tm.ptr), Arg::P(kp.tile_gscale.ptr),
                            Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr), Arg::P(self.conv_coeff.ptr),
                            Arg::I(DFLASH_BLOCK_SIZE as i32), Arg::I(kproj_out as i32), Arg::I(h as i32),
                        ],
                    )?;
                }
                Some(QuantMatrix::Fq4(kp)) => {
                    gpu0.launch(
                        self.k.gemm_fq4_i8_mma_bn64_f32,
                        ((kproj_out as u32).div_ceil(64), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(kp.qw.ptr), Arg::P(kp.sc_off_gm.ptr),
                            Arg::P(self.xq.ptr), Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr),
                            Arg::P(self.conv_coeff.ptr),
                            Arg::I(DFLASH_BLOCK_SIZE as i32), Arg::I(kproj_out as i32), Arg::I(h as i32),
                        ],
                    )?;
                }
                Some(QuantMatrix::Gguf(_)) => anyhow::bail!("DFlash attn_kproj_q Gguf unsupported"),
                None => {
                    gpu0.gemm_bf16(
                        self.x_norm.ptr,
                        dl.attn_kproj.as_ref().unwrap().ptr,
                        self.conv_coeff.ptr,
                        DFLASH_BLOCK_SIZE,
                        h,
                        kproj_out,
                        kproj_out,
                    )?;
                }
            }
            if self.is_nvfp4 {
                gpu0.launch(
                    self.k.dflash_conv_prepare_quant_nvfp4,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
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
                    DFLASH_BLOCK_SIZE, q_full + 2 * kv_full, h,
                )?;
            } else {
                gpu0.launch(
                    self.k.dflash_conv_prepare_quant_i8_g256,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.x_norm.ptr), Arg::P(self.conv_coeff.ptr), Arg::P(dl.attn_base.ptr),
                        Arg::P(self.xq.ptr), Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr), Arg::I(h as i32),
                    ],
                )?;
                let qkv_fq = dl.qkv_proj.as_fq4();
                self.launch_fq4_on(
                    gpu0, false, qkv_fq.qw.ptr, qkv_fq.sc_off.ptr, qkv_fq.sc_off_gm.ptr,
                    self.xq.ptr, self.x_scale.ptr, self.x_gsum.ptr, self.qkv_blk.ptr,
                    DFLASH_BLOCK_SIZE, q_full + 2 * kv_full, h,
                )?;
            }

            gpu0.launch(
                self.k.dflash_block_qk_norm_rope,
                ((n_q + n_kv) as u32, DFLASH_BLOCK_SIZE as u32, 1),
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
                self.k.dflash_bidir_attn_tc_s1,
                (n_kv as u32, 4, DFLASH_ATTN_SPLITS as u32),
                128,
                0,
                &[
                    Arg::P(self.q_rot.ptr), Arg::P(dl.k_ring.ptr + ring_off), Arg::P(dl.v_ring.ptr + ring_off),
                    Arg::P(dl.k_blk.ptr), Arg::P(dl.v_blk.ptr),
                    Arg::P(self.df_part_o.ptr), Arg::P(self.df_part_ml.ptr),
                    Arg::P(self.pos_dev.ptr), Arg::I(n_q as i32), Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32), Arg::I(self.cfg.sliding_window as i32), Arg::F(scale),
                ],
            )?;

            if self.is_nvfp4 {
                gpu0.launch(
                    self.k.dflash_attn_merge_quant_nvfp4,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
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
                    DFLASH_BLOCK_SIZE, h, q_full,
                )?;
                let q_mode_attn = if self.use_q_kproj { 2i32 } else { 0i32 };
                gpu0.launch(
                    self.k.dflash_conv_finish_add_rmsnorm_nvfp4,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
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
            } else {
                gpu0.launch(
                    self.k.dflash_attn_merge_quant_i8_g256,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    512,
                    0,
                    &[
                        Arg::P(self.df_part_o.ptr), Arg::P(self.df_part_ml.ptr),
                        Arg::P(self.xq.ptr), Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr),
                        Arg::I(n_q as i32), Arg::I(DFLASH_ATTN_SPLITS as i32),
                    ],
                )?;
                let o_fq = dl.o_proj.as_fq4();
                self.launch_fq4_on(
                    gpu0, false, o_fq.qw.ptr, o_fq.sc_off.ptr, o_fq.sc_off_gm.ptr,
                    self.xq.ptr, self.x_scale.ptr, self.x_gsum.ptr, self.sub_out.ptr,
                    DFLASH_BLOCK_SIZE, h, q_full,
                )?;
                let q_mode_attn = if self.use_q_kproj { 2i32 } else { 0i32 };
                gpu0.launch(
                    self.k.dflash_conv_finish_add_rmsnorm,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.sub_out.ptr), Arg::P(self.conv_coeff.ptr),
                        Arg::P(dl.attn_base.ptr + base_side1_off), Arg::P(self.res.ptr),
                        Arg::P(dl.post_norm.ptr), Arg::P(self.x_norm.ptr),
                        Arg::P(self.xq.ptr), Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr),
                        Arg::I(h as i32), Arg::F(eps), Arg::I(q_mode_attn),
                    ],
                )?;
            }

            // 4. MLP DFlashGroupedConv prepare + quant -> asymmetric TP=2 gate_up -> SwiGLU -> down_proj!
            match &dl.mlp_kproj_q {
                Some(QuantMatrix::Nvfp4(kp)) => {
                    gpu0.launch(
                        self.k.gemm_nvfp4_mma_m16_bn64_f32,
                        ((kproj_out as u32).div_ceil(64), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(kp.w_u8.ptr), Arg::P(kp.w_sf_tm.ptr), Arg::P(kp.tile_gscale.ptr),
                            Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr), Arg::P(self.conv_coeff.ptr),
                            Arg::I(DFLASH_BLOCK_SIZE as i32), Arg::I(kproj_out as i32), Arg::I(h as i32),
                        ],
                    )?;
                }
                Some(QuantMatrix::Fq4(kp)) => {
                    gpu0.launch(
                        self.k.gemm_fq4_i8_mma_bn64_f32,
                        ((kproj_out as u32).div_ceil(64), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(kp.qw.ptr), Arg::P(kp.sc_off_gm.ptr),
                            Arg::P(self.xq.ptr), Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr),
                            Arg::P(self.conv_coeff.ptr),
                            Arg::I(DFLASH_BLOCK_SIZE as i32), Arg::I(kproj_out as i32), Arg::I(h as i32),
                        ],
                    )?;
                }
                Some(QuantMatrix::Gguf(_)) => anyhow::bail!("DFlash mlp_kproj_q Gguf unsupported"),
                None => {
                    gpu0.gemm_bf16(
                        self.x_norm.ptr,
                        dl.mlp_kproj.as_ref().unwrap().ptr,
                        self.conv_coeff.ptr,
                        DFLASH_BLOCK_SIZE,
                        h,
                        kproj_out,
                        kproj_out,
                    )?;
                }
            }
            let slot = SYNC_SLOT_DF_MLP + l;
            let local_i = dl.mlp_gu.n() / 2;
            if self.is_nvfp4 {
                gpu0.launch(
                    self.k.dflash_conv_prepare_quant_nvfp4,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.x_norm.ptr), Arg::P(self.conv_coeff.ptr), Arg::P(dl.mlp_base.ptr),
                        Arg::P(self.x_u8.ptr), Arg::P(self.x_sf.ptr), Arg::I(h as i32),
                    ],
                )?;
                if let Some(ex) = ex {
                    publish(ex, DFLASH_BLOCK_SIZE, slot)?;
                }
                let gu_nv = dl.mlp_gu.as_nvfp4();
                self.launch_nvfp4_on(
                    gpu0, false, gu_nv.w_u8.ptr, gu_nv.w_sf_tm.ptr, gu_nv.tile_gscale.ptr,
                    self.x_u8.ptr, self.x_sf.ptr, 0, self.mlp_gu_out.ptr,
                    DFLASH_BLOCK_SIZE, gu_nv.n, h,
                )?;
                gpu0.launch(
                    self.k.swiglu_quant_nvfp4,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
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
                    DFLASH_BLOCK_SIZE, h, local_i,
                )?;
            } else {
                gpu0.launch(
                    self.k.dflash_conv_prepare_quant_i8_g256,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.x_norm.ptr), Arg::P(self.conv_coeff.ptr), Arg::P(dl.mlp_base.ptr),
                        Arg::P(self.xq.ptr), Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr), Arg::I(h as i32),
                    ],
                )?;
                if let Some(ex) = ex {
                    publish(ex, DFLASH_BLOCK_SIZE, slot)?;
                }
                let gu_fq = dl.mlp_gu.as_fq4();
                self.launch_fq4_on(
                    gpu0, false, gu_fq.qw.ptr, gu_fq.sc_off.ptr, gu_fq.sc_off_gm.ptr,
                    self.xq.ptr, self.x_scale.ptr, self.x_gsum.ptr, self.mlp_gu_out.ptr,
                    DFLASH_BLOCK_SIZE, gu_fq.n, h,
                )?;
                gpu0.launch(
                    self.k.swiglu_quant_i8_g256,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    512,
                    0,
                    &[
                        Arg::P(self.mlp_gu_out.ptr), Arg::P(self.xq.ptr),
                        Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr), Arg::I(local_i as i32),
                    ],
                )?;
                let dn_fq = dl.mlp_dn.as_fq4();
                self.launch_fq4_on(
                    gpu0, false, dn_fq.qw.ptr, dn_fq.sc_off.ptr, dn_fq.sc_off_gm.ptr,
                    self.xq.ptr, self.x_scale.ptr, self.x_gsum.ptr, self.sub_out.ptr,
                    DFLASH_BLOCK_SIZE, h, local_i,
                )?;
            }

            if let Some(ex) = ex {
                let ping = l & 1;
                let peer_buf = ex.buf_g1_to_g0(ping);
                gpu0.wait_value(ex.flag_g1_to_g0(slot), flag_val)?;
                gpu0.launch(
                    self.k.tp2_add_q8_to_bf16_inplace,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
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

            // 5. MLP conv finish + residual add + NEXT input_layernorm (or final norm + quant slots 1..15!)
            let is_last = l + 1 == self.layers.len();
            let next_norm_ptr = if is_last { self.norm.ptr } else { self.layers[l + 1].in_norm.ptr };
            let q_mode_mlp = if is_last { 1i32 } else if self.use_q_kproj { 2i32 } else { 0i32 };
            if self.is_nvfp4 {
                gpu0.launch(
                    self.k.dflash_conv_finish_add_rmsnorm_nvfp4,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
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
            } else {
                gpu0.launch(
                    self.k.dflash_conv_finish_add_rmsnorm,
                    (DFLASH_BLOCK_SIZE as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.sub_out.ptr), Arg::P(self.conv_coeff.ptr),
                        Arg::P(dl.mlp_base.ptr + base_side1_off), Arg::P(self.res.ptr),
                        Arg::P(next_norm_ptr), Arg::P(self.x_norm.ptr),
                        Arg::P(self.xq.ptr), Arg::P(self.x_scale.ptr), Arg::P(self.x_gsum.ptr),
                        Arg::I(h as i32), Arg::F(eps), Arg::I(q_mode_mlp),
                    ],
                )?;
            }
        }

        // 6. 2-GPU Split Q2/FQ4/NVFP4/GGML lm_head + CandidateSelector hidden_proj!
        if let Some(ex) = ex {
            if lm_head_lo.is_gguf() {
                let total_elems = DFLASH_NUM_SLOTS * h;
                let n8 = (total_elems / 8) as u32;
                gpu0.launch(
                    self.k.tp2_publish_bf16_wc,
                    (n8.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.x_norm.ptr + (h * 2) as u64),
                        Arg::P(ex.df_xq_g0_to_g1()),
                        Arg::I(total_elems as i32),
                    ],
                )?;
                gpu0.write_value(ex.flag_g0_to_g1(SYNC_SLOT_DF_XQ), flag_val)?;
            } else {
                publish(ex, DFLASH_NUM_SLOTS, SYNC_SLOT_DF_XQ)?;
            }

            // Run GPU0 half + sel_hproj while GPU1 runs lm_head_hi in parallel!
            self.enqueue_g0_head_half(gpu0, lm_head_lo, q2_lo, self.tk_v0.ptr, self.tk_i0.ptr)?;
            gpu0.gemm_bf16(
                self.x_norm.ptr + (h * 2) as u64,
                self.sel_hproj.ptr,
                self.proj_h.ptr,
                DFLASH_NUM_SLOTS,
                h,
                256,
                256,
            )?;

            gpu0.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val)?;
            gpu0.launch(
                self.k.dflash_merge_two_halves_top16,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                32,
                0,
                &[
                    Arg::P(self.tk_v0.ptr),
                    Arg::P(self.tk_i0.ptr),
                    Arg::P(ex.df_topk_val_g1()),
                    Arg::P(ex.df_topk_id_g1()),
                    Arg::P(self.cand_v.ptr),
                    Arg::P(self.cand_i.ptr),
                ],
            )?;
        } else {
            self.enqueue_g0_head_half(gpu0, lm_head_lo, q2_lo, self.cand_v.ptr, self.cand_i.ptr)?;
            gpu0.gemm_bf16(
                self.x_norm.ptr + (h * 2) as u64,
                self.sel_hproj.ptr,
                self.proj_h.ptr,
                DFLASH_NUM_SLOTS,
                h,
                256,
                256,
            )?;
        }

        // 7. CandidateSelector 15x16x16 bilinear transition lattice (1 CTA/slot!) + in-graph async D2H!
        gpu0.launch(
            self.k.dflash_selector_scores,
            (DFLASH_NUM_SLOTS as u32, 1, 1),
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
                DFLASH_NUM_SLOTS * DFLASH_TOP_K,
            )
        };
        let score_slice = unsafe {
            std::slice::from_raw_parts_mut(
                self.host_scores.host_ptr() as *mut f32,
                DFLASH_NUM_SLOTS * DFLASH_TOP_K * DFLASH_TOP_K,
            )
        };
        gpu0.dtoh_async(cand_slice, self.cand_i.ptr)?;
        gpu0.dtoh_async(score_slice, self.scores.ptr)?;
        Ok(())
    }

    /// Draft 15 tokens + full 15x16x16 CandidateSelector lattice starting after `anchor_id` at `block_pos` (slot 0).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &mut self,
        gpu0: &Gpu,
        gpu1: Option<&Gpu>,
        embed: &HostEmbedTable,
        lm_head_lo: &QuantMatrix,
        q2_lo: Option<&Q2LmHead>,
        lm_head_hi: Option<&QuantMatrix>,
        q2_hi: Option<&Q2LmHead>,
        vocab_offset_hi: usize,
        ex: Option<&mut Tp2Exchange>,
        anchor_id: u32,
        block_pos: usize,
        temperature: f32,
        uniforms: &[f32; DFLASH_NUM_SLOTS],
        use_graphs: bool,
    ) -> Result<DraftBlockResult> {
        self.draft_block_slot(
            gpu0, gpu1, embed, lm_head_lo, q2_lo, lm_head_hi, q2_hi, vocab_offset_hi,
            ex, anchor_id, block_pos, temperature, uniforms, use_graphs, 0,
        )
    }

    /// Draft 15 tokens for batch slot `slot` (`0` or `1`) using its dedicated captured CUDA Graph!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_slot(
        &mut self,
        gpu0: &Gpu,
        gpu1: Option<&Gpu>,
        embed: &HostEmbedTable,
        lm_head_lo: &QuantMatrix,
        q2_lo: Option<&Q2LmHead>,
        lm_head_hi: Option<&QuantMatrix>,
        q2_hi: Option<&Q2LmHead>,
        vocab_offset_hi: usize,
        mut ex: Option<&mut Tp2Exchange>,
        anchor_id: u32,
        block_pos: usize,
        temperature: f32,
        uniforms: &[f32; DFLASH_NUM_SLOTS],
        use_graphs: bool,
        slot: usize,
    ) -> Result<DraftBlockResult> {
        assert!(slot < self.batch_slots);
        let h = self.cfg.hidden_size;
        {
            let dst: &mut [u16] = self.host_anchor_emb.as_mut_slice();
            embed.gather_into(&[anchor_id], &mut dst[..h]);
        }
        let pos_i32 = block_pos as i32;
        let anchor_i32 = anchor_id as i32;
        gpu0.htod_ptr(self.anchor_emb_dev.ptr, self.host_anchor_emb.host_ptr(), h * 2)?;
        gpu0.htod_async(self.pos_dev.ptr, &[pos_i32])?;
        gpu0.htod_async(self.anchor_dev.ptr, &[anchor_i32])?;

        if use_graphs {
            if self.draft_graph_g0[slot].is_none() {
                gpu0.begin_capture()?;
                self.enqueue_draft_core_g0(gpu0, lm_head_lo, q2_lo, ex.as_deref(), 1, slot)?;
                self.draft_graph_g0[slot] = Some(gpu0.end_capture()?);

                if self.draft_graph_g1.is_none() {
                    if let (Some(g1), Some(lm_hi), Some(ex_ref)) = (gpu1, lm_head_hi, ex.as_deref()) {
                        g1.begin_capture()?;
                        self.enqueue_g1_draft(g1, lm_hi, q2_hi, vocab_offset_hi, ex_ref, 1)?;
                        self.draft_graph_g1 = Some(g1.end_capture()?);
                    }
                }
            }
            if let Some(ex_mut) = ex.as_deref_mut() {
                unsafe {
                    let f0 = ex_mut.flags_buf.host_ptr().add(crate::handoff::OFF_FLAGS_G0_TO_G1 + SYNC_SLOT_DF_XQ * 64) as *mut u32;
                    let f1 = ex_mut.flags_buf.host_ptr().add(crate::handoff::OFF_FLAGS_G1_TO_G0 + SYNC_SLOT_DF_TOPK * 64) as *mut u32;
                    for layer in 0..self.layers.len() {
                        let offset = (SYNC_SLOT_DF_MLP + layer) * 64;
                        let flags = ex_mut.flags_buf.host_ptr();
                        std::ptr::write_volatile(flags.add(crate::handoff::OFF_FLAGS_G0_TO_G1 + offset) as *mut u32, 0);
                        std::ptr::write_volatile(flags.add(crate::handoff::OFF_FLAGS_G1_TO_G0 + offset) as *mut u32, 0);
                    }
                    std::ptr::write_volatile(f0, 0);
                    std::ptr::write_volatile(f1, 0);
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                }
            }
            // GPU1 waits for the first MLP input before processing its slices and head.
            if let (Some(g1), Some(gr1)) = (gpu1, self.draft_graph_g1.as_ref()) {
                g1.launch_graph(gr1)?;
            }
            gpu0.launch_graph(self.draft_graph_g0[slot].as_ref().unwrap())?;
        } else {
            let flag_val = ex.as_deref_mut().map(|e| e.next_epoch()).unwrap_or(1);
            if let (Some(g1), Some(lm_hi), Some(ex_ref)) = (gpu1, lm_head_hi, ex.as_deref()) {
                self.enqueue_g1_draft(g1, lm_hi, q2_hi, vocab_offset_hi, ex_ref, flag_val)?;
            }
            self.enqueue_draft_core_g0(gpu0, lm_head_lo, q2_lo, ex.as_deref(), flag_val, slot)?;
        }

        gpu0.sync()?;
        if let Some(g1) = gpu1 {
            g1.sync()?;
        }

        let cands_raw: &[i32] = self.host_cand_i.as_slice();
        let scores_raw: &[f32] = self.host_scores.as_slice();
        let mut cand_ids = [[0u32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
        let mut scores = [[[0.0f32; DFLASH_TOP_K]; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
        for e in 0..DFLASH_NUM_SLOTS {
            for c in 0..DFLASH_TOP_K {
                cand_ids[e][c] = cands_raw[e * DFLASH_TOP_K + c] as u32;
            }
            for p in 0..DFLASH_TOP_K {
                let base = (e * DFLASH_TOP_K + p) * DFLASH_TOP_K;
                scores[e][p].copy_from_slice(&scores_raw[base..base + DFLASH_TOP_K]);
            }
        }
        let (draft_ids, q_probs) = selector_markov_walk(&cand_ids, &scores, temperature, uniforms);
        Ok(DraftBlockResult {
            draft_ids,
            cand_ids,
            q_probs,
            scores,
        })
    }

    /// 2-Step Confidence-Gated Chained DFlash-2 (breaks depth-15 ceiling -> depth-30 inside Verify-32!).
    /// Temporarily stages Block-1's 15 K/V slots into `k_ring`/`v_ring` at `[block_start .. block_start + 15)`
    /// (which are cleanly overwritten by Target's real `commit_context` right after Verify-32!) and runs
    /// the exact same captured `draft_graph_g0`/`draft_graph_g1` starting at `block_start + 15`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_chained(
        &mut self,
        gpu0: &Gpu,
        gpu1: Option<&Gpu>,
        embed: &HostEmbedTable,
        lm_head_lo: &QuantMatrix,
        q2_lo: Option<&Q2LmHead>,
        lm_head_hi: Option<&QuantMatrix>,
        q2_hi: Option<&Q2LmHead>,
        vocab_offset_hi: usize,
        ex: Option<&mut Tp2Exchange>,
        anchor_2: u32,
        block_start: usize,
        temperature: f32,
        uniforms: &[f32; DFLASH_NUM_SLOTS],
        use_graphs: bool,
    ) -> Result<DraftBlockResult> {
        // Ensure GPU1 finished Block-1's graph epilogue before resetting flags & launching Block-2.
        if let Some(g1) = gpu1 {
            g1.sync()?;
        }
        gpu0.bind();
        let h = self.cfg.hidden_size;
        let q_full = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_full = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_kv = self.cfg.num_key_value_heads;

        let use_final_kv = RuntimeConfig::global().chain_kv_final;

        if use_final_kv && self.is_nvfp4 {
            // Mode "final": project Block-1's final residual `res[0..15]` through `hidden_norm` +
            // each layer's `kv_proj` + `dflash_ctx_kv_write` into `k_ring`/`v_ring[block_start..+15]`.
            gpu0.launch(
                self.k.rmsnorm_quant_nvfp4,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.res.ptr),
                    Arg::P(self.hidden_norm.ptr),
                    Arg::P(self.ctx_x_u8.ptr),
                    Arg::P(self.ctx_x_sf.ptr),
                    Arg::P(0),
                    Arg::I(h as i32),
                    Arg::F(self.cfg.rms_norm_eps),
                ],
            )?;
            let kv_w_off = (q_full * (h / 2)) as u64;
            let kv_g_off = ((q_full / 16) * 4) as u64;
            for l in 0..self.layers.len() {
                let dl = &self.layers[l];
                let qkv_nv = dl.qkv_proj.as_nvfp4();
                self.launch_nvfp4_on(
                    gpu0,
                    false,
                    qkv_nv.w_u8.ptr + kv_w_off,
                    dl.kv_w_sf_tm.as_ref().unwrap().ptr,
                    qkv_nv.tile_gscale.ptr + kv_g_off,
                    self.ctx_x_u8.ptr,
                    self.ctx_x_sf.ptr,
                    0,
                    self.ctx_kv.ptr,
                    DFLASH_NUM_SLOTS,
                    2 * kv_full,
                    h,
                )?;
                gpu0.launch(
                    self.k.dflash_ctx_kv_write,
                    (n_kv as u32, DFLASH_NUM_SLOTS as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(self.ctx_kv.ptr),
                        Arg::P(dl.k_norm.ptr),
                        Arg::P(dl.k_ring.ptr),
                        Arg::P(dl.v_ring.ptr),
                        Arg::P(0),
                        Arg::I(block_start as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::F(500000.0f32),
                        Arg::F(self.cfg.rms_norm_eps),
                    ],
                )?;
            }
        } else {
            // Mode "blk" (default, ~3 us, zero extra GEMMs): copy each layer's native Block-1
            // `k_blk[0..15]`/`v_blk[0..15]` into `k_ring`/`v_ring` at `[block_start .. block_start + 15)`.
            for dl in &self.layers {
                gpu0.launch(
                    self.k.dflash_copy_blk_kv_to_ring,
                    (n_kv as u32, DFLASH_NUM_SLOTS as u32, 1),
                    16,
                    0,
                    &[
                        Arg::P(dl.k_blk.ptr),
                        Arg::P(dl.v_blk.ptr),
                        Arg::P(dl.k_ring.ptr),
                        Arg::P(dl.v_ring.ptr),
                        Arg::I(block_start as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                    ],
                )?;
            }
        }

        self.draft_block(
            gpu0,
            gpu1,
            embed,
            lm_head_lo,
            q2_lo,
            lm_head_hi,
            q2_hi,
            vocab_offset_hi,
            ex,
            anchor_2,
            block_start + DFLASH_NUM_SLOTS,
            temperature,
            uniforms,
            use_graphs,
        )
    }

    pub fn debug_ctx_h8(&self, gpu: &Gpu, tok_idx: usize) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let raw: Vec<u16> = gpu.download(self.ctx_h.ptr + (tok_idx * h * 2) as u64, 8)?;
        Ok(raw.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect())
    }

    pub fn debug_slot0_top8(&self, gpu: &Gpu) -> Result<Vec<(u32, f32)>> {
        let ids: Vec<i32> = gpu.download(self.cand_i.ptr, 8)?;
        let vals: Vec<f32> = gpu.download(self.cand_v.ptr, 8)?;
        Ok(ids.into_iter().zip(vals).map(|(i, v)| (i as u32, v)).collect())
    }
}
