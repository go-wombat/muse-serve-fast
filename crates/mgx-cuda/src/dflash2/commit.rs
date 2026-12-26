//! DFlash-2 context KV projection, overlapped side-stream commit, prefix snapshot/restore, and ring log.

use anyhow::Result;

use crate::gpu::{Arg, Gpu};
use crate::model::{MAX_CHUNK_M, SWA_RING_CAP};

use super::*;

impl DFlash2Engine {
    /// Enqueue speculative context commit on GPU0's `side` stream (CUDA-Graph-capturable!).
    /// Runs completely in parallel with Target layers 49-51 + Target `lm_head`!
    pub fn enqueue_commit_context_side(
        &self,
        gpu: &Gpu,
        taps_ptr: u64,
        pos_dev_ptr: u64,
        n_tokens: usize,
    ) -> Result<()> {
        self.enqueue_commit_context_side_slot(gpu, taps_ptr, pos_dev_ptr, n_tokens, 0)
    }

    pub fn enqueue_commit_context_side_slot(
        &self,
        gpu: &Gpu,
        taps_ptr: u64,
        pos_dev_ptr: u64,
        n_tokens: usize,
        slot: usize,
    ) -> Result<()> {
        assert!(slot < self.batch_slots);
        let ring_off = (slot * self.ring_slot_bytes) as u64;
        let h = self.cfg.hidden_size;
        let q_full = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_full = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_kv = self.cfg.num_key_value_heads;

        if self.is_nvfp4 {
            let fc_nv = self.fc.as_nvfp4();
            if n_tokens > 4 {
                let n_blks = ((n_tokens * (5 * h / 16)) as u32).div_ceil(256);
                gpu.launch_side(
                    self.k.quant_bf16_to_nvfp4,
                    (n_blks, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(taps_ptr),
                        Arg::P(self.ctx_x_u8.ptr),
                        Arg::P(self.ctx_x_sf.ptr),
                        Arg::I(n_tokens as i32),
                        Arg::I((5 * h) as i32),
                    ],
                )?;
            }
            self.launch_nvfp4_on(
                gpu,
                true,
                fc_nv.w_u8.ptr,
                fc_nv.w_sf_tm.ptr,
                fc_nv.tile_gscale.ptr,
                self.ctx_x_u8.ptr,
                self.ctx_x_sf.ptr,
                taps_ptr,
                self.ctx_h.ptr,
                n_tokens,
                h,
                5 * h,
            )?;
            let bf16_ptr = if n_tokens <= 4 { self.ctx_x_bf16.ptr } else { 0 };
            gpu.launch_side(
                self.k.rmsnorm_quant_nvfp4,
                (n_tokens as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.ctx_h.ptr),
                    Arg::P(self.hidden_norm.ptr),
                    Arg::P(self.ctx_x_u8.ptr),
                    Arg::P(self.ctx_x_sf.ptr),
                    Arg::P(bf16_ptr),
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
                    gpu,
                    true,
                    qkv_nv.w_u8.ptr + kv_w_off,
                    dl.kv_w_sf_tm.as_ref().unwrap().ptr,
                    qkv_nv.tile_gscale.ptr + kv_g_off,
                    self.ctx_x_u8.ptr,
                    self.ctx_x_sf.ptr,
                    bf16_ptr,
                    self.ctx_kv.ptr,
                    n_tokens,
                    2 * kv_full,
                    h,
                )?;
                gpu.launch_side(
                    self.k.dflash_ctx_kv_write,
                    (n_kv as u32, n_tokens as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(self.ctx_kv.ptr),
                        Arg::P(dl.k_norm.ptr),
                        Arg::P(dl.k_ring.ptr + ring_off),
                        Arg::P(dl.v_ring.ptr + ring_off),
                        Arg::P(pos_dev_ptr),
                        Arg::I(0),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::F(500000.0f32),
                        Arg::F(self.cfg.rms_norm_eps),
                    ],
                )?;
            }
            return Ok(());
        }

        let fc_fq = self.fc.as_fq4();
        gpu.launch_side(
            self.k.quant_bf16_to_i8_g256,
            (n_tokens as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(taps_ptr),
                Arg::P(self.ctx_xq.ptr),
                Arg::P(self.ctx_x_scale.ptr),
                Arg::P(self.ctx_x_gsum.ptr),
                Arg::I((5 * h) as i32),
            ],
        )?;
        self.launch_fq4_on(
            gpu,
            true,
            fc_fq.qw.ptr,
            fc_fq.sc_off.ptr,
            fc_fq.sc_off_gm.ptr,
            self.ctx_xq.ptr,
            self.ctx_x_scale.ptr,
            self.ctx_x_gsum.ptr,
            self.ctx_h.ptr,
            n_tokens,
            h,
            5 * h,
        )?;
        gpu.launch_side(
            self.k.rmsnorm_quant_i8_g256,
            (n_tokens as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.ctx_h.ptr),
                Arg::P(self.hidden_norm.ptr),
                Arg::P(self.ctx_xq.ptr),
                Arg::P(self.ctx_x_scale.ptr),
                Arg::P(self.ctx_x_gsum.ptr),
                Arg::I(h as i32),
                Arg::F(self.cfg.rms_norm_eps),
            ],
        )?;

        let qw_row_bytes = (h / 8) * 4;
        let so_row_bytes = (h / 256) * 4;
        let kv_qw_off = (q_full * qw_row_bytes) as u64;
        let kv_so_off = (q_full * so_row_bytes) as u64;

        for l in 0..self.layers.len() {
            let dl = &self.layers[l];
            let qkv_fq = dl.qkv_proj.as_fq4();
            self.launch_fq4_on(
                gpu,
                true,
                qkv_fq.qw.ptr + kv_qw_off,
                qkv_fq.sc_off.ptr + kv_so_off,
                dl.kv_sc_off_gm.as_ref().unwrap().ptr,
                self.ctx_xq.ptr,
                self.ctx_x_scale.ptr,
                self.ctx_x_gsum.ptr,
                self.ctx_kv.ptr,
                n_tokens,
                2 * kv_full,
                h,
            )?;
            gpu.launch_side(
                self.k.dflash_ctx_kv_write,
                (n_kv as u32, n_tokens as u32, 1),
                128,
                0,
                &[
                    Arg::P(self.ctx_kv.ptr),
                    Arg::P(dl.k_norm.ptr),
                    Arg::P(dl.k_ring.ptr),
                    Arg::P(dl.v_ring.ptr),
                    Arg::P(pos_dev_ptr),
                    Arg::I(0),
                    Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32),
                    Arg::F(500000.0f32),
                    Arg::F(self.cfg.rms_norm_eps),
                ],
            )?;
        }
        Ok(())
    }

    /// CUDA-Graph-capturable overlapped DFlash-2 context commit reading BOTH `pos` and `slot`
    /// dynamically from device pointers (for `B in {2, 3, 4}` arbitrary-slot continuous batching!).
    pub fn enqueue_commit_context_side_dyn(
        &self,
        gpu: &Gpu,
        taps_ptr: u64,
        pos_dev_ptr: u64,
        slot_dev_ptr: u64,
        n_tokens: usize,
    ) -> Result<()> {
        assert!(self.is_nvfp4);
        let h = self.cfg.hidden_size;
        let q_full = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_full = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_kv = self.cfg.num_key_value_heads;
        let ring_slot_elems = (self.ring_slot_bytes / 2) as u64;

        let fc_nv = self.fc.as_nvfp4();
        if n_tokens > 4 {
            let n_blks = ((n_tokens * (5 * h / 16)) as u32).div_ceil(256);
            gpu.launch_side(
                self.k.quant_bf16_to_nvfp4,
                (n_blks, 1, 1),
                256,
                0,
                &[
                    Arg::P(taps_ptr),
                    Arg::P(self.ctx_x_u8.ptr),
                    Arg::P(self.ctx_x_sf.ptr),
                    Arg::I(n_tokens as i32),
                    Arg::I((5 * h) as i32),
                ],
            )?;
        }
        self.launch_nvfp4_on(
            gpu,
            true,
            fc_nv.w_u8.ptr,
            fc_nv.w_sf_tm.ptr,
            fc_nv.tile_gscale.ptr,
            self.ctx_x_u8.ptr,
            self.ctx_x_sf.ptr,
            taps_ptr,
            self.ctx_h.ptr,
            n_tokens,
            h,
            5 * h,
        )?;
        let bf16_ptr = if n_tokens <= 4 { self.ctx_x_bf16.ptr } else { 0 };
        gpu.launch_side(
            self.k.rmsnorm_quant_nvfp4,
            (n_tokens as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.ctx_h.ptr),
                Arg::P(self.hidden_norm.ptr),
                Arg::P(self.ctx_x_u8.ptr),
                Arg::P(self.ctx_x_sf.ptr),
                Arg::P(bf16_ptr),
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
                gpu,
                true,
                qkv_nv.w_u8.ptr + kv_w_off,
                dl.kv_w_sf_tm.as_ref().unwrap().ptr,
                qkv_nv.tile_gscale.ptr + kv_g_off,
                self.ctx_x_u8.ptr,
                self.ctx_x_sf.ptr,
                bf16_ptr,
                self.ctx_kv.ptr,
                n_tokens,
                2 * kv_full,
                h,
            )?;
            gpu.launch_side(
                self.k.dflash_ctx_kv_write_dyn,
                (n_kv as u32, n_tokens as u32, 1),
                128,
                0,
                &[
                    Arg::P(self.ctx_kv.ptr),
                    Arg::P(dl.k_norm.ptr),
                    Arg::P(dl.k_ring.ptr),
                    Arg::P(dl.v_ring.ptr),
                    Arg::P(pos_dev_ptr),
                    Arg::P(slot_dev_ptr),
                    Arg::U64(ring_slot_elems),
                    Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32),
                    Arg::F(500000.0f32),
                    Arg::F(self.cfg.rms_norm_eps),
                ],
            )?;
        }
        Ok(())
    }

    /// Synchronous context commit on GPU0 main stream (slot 0).
    pub fn commit_context(&mut self, gpu: &Gpu, taps_ptr: u64, n_tokens: usize, start_pos: usize) -> Result<()> {
        self.commit_context_slot(gpu, taps_ptr, n_tokens, start_pos, 0)
    }

    /// Synchronous context commit on GPU0 main stream for batch slot `slot` (`0` or `1`).
    pub fn commit_context_slot(&mut self, gpu: &Gpu, taps_ptr: u64, n_tokens: usize, start_pos: usize, slot: usize) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        assert!(n_tokens <= MAX_CHUNK_M);
        assert!(slot < self.batch_slots);
        let ring_off = (slot * self.ring_slot_bytes) as u64;
        let h = self.cfg.hidden_size;
        let q_full = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_full = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_kv = self.cfg.num_key_value_heads;

        if self.is_nvfp4 {
            let fc_nv = self.fc.as_nvfp4();
            if n_tokens > 4 {
                let n_blks = ((n_tokens * (5 * h / 16)) as u32).div_ceil(256);
                gpu.launch(
                    self.k.quant_bf16_to_nvfp4,
                    (n_blks, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(taps_ptr),
                        Arg::P(self.ctx_x_u8.ptr),
                        Arg::P(self.ctx_x_sf.ptr),
                        Arg::I(n_tokens as i32),
                        Arg::I((5 * h) as i32),
                    ],
                )?;
            }
            self.launch_nvfp4_on(
                gpu,
                false,
                fc_nv.w_u8.ptr,
                fc_nv.w_sf_tm.ptr,
                fc_nv.tile_gscale.ptr,
                self.ctx_x_u8.ptr,
                self.ctx_x_sf.ptr,
                taps_ptr,
                self.ctx_h.ptr,
                n_tokens,
                h,
                5 * h,
            )?;
            let bf16_ptr = if n_tokens <= 4 { self.ctx_x_bf16.ptr } else { 0 };
            gpu.launch(
                self.k.rmsnorm_quant_nvfp4,
                (n_tokens as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.ctx_h.ptr),
                    Arg::P(self.hidden_norm.ptr),
                    Arg::P(self.ctx_x_u8.ptr),
                    Arg::P(self.ctx_x_sf.ptr),
                    Arg::P(bf16_ptr),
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
                    gpu,
                    false,
                    qkv_nv.w_u8.ptr + kv_w_off,
                    dl.kv_w_sf_tm.as_ref().unwrap().ptr,
                    qkv_nv.tile_gscale.ptr + kv_g_off,
                    self.ctx_x_u8.ptr,
                    self.ctx_x_sf.ptr,
                    bf16_ptr,
                    self.ctx_kv.ptr,
                    n_tokens,
                    2 * kv_full,
                    h,
                )?;
                gpu.launch(
                    self.k.dflash_ctx_kv_write,
                    (n_kv as u32, n_tokens as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(self.ctx_kv.ptr),
                        Arg::P(dl.k_norm.ptr),
                        Arg::P(dl.k_ring.ptr + ring_off),
                        Arg::P(dl.v_ring.ptr + ring_off),
                        Arg::P(0),
                        Arg::I(start_pos as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::F(500000.0f32),
                        Arg::F(self.cfg.rms_norm_eps),
                    ],
                )?;
            }
            return Ok(());
        }

        let fc_fq = self.fc.as_fq4();
        gpu.launch(
            self.k.quant_bf16_to_i8_g256,
            (n_tokens as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(taps_ptr),
                Arg::P(self.ctx_xq.ptr),
                Arg::P(self.ctx_x_scale.ptr),
                Arg::P(self.ctx_x_gsum.ptr),
                Arg::I((5 * h) as i32),
            ],
        )?;
        self.launch_fq4_on(
            gpu,
            false,
            fc_fq.qw.ptr,
            fc_fq.sc_off.ptr,
            fc_fq.sc_off_gm.ptr,
            self.ctx_xq.ptr,
            self.ctx_x_scale.ptr,
            self.ctx_x_gsum.ptr,
            self.ctx_h.ptr,
            n_tokens,
            h,
            5 * h,
        )?;
        gpu.launch(
            self.k.rmsnorm_quant_i8_g256,
            (n_tokens as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.ctx_h.ptr),
                Arg::P(self.hidden_norm.ptr),
                Arg::P(self.ctx_xq.ptr),
                Arg::P(self.ctx_x_scale.ptr),
                Arg::P(self.ctx_x_gsum.ptr),
                Arg::I(h as i32),
                Arg::F(self.cfg.rms_norm_eps),
            ],
        )?;

        let qw_row_bytes = (h / 8) * 4;
        let so_row_bytes = (h / 256) * 4;
        let kv_qw_off = (q_full * qw_row_bytes) as u64;
        let kv_so_off = (q_full * so_row_bytes) as u64;

        for l in 0..self.layers.len() {
            let dl = &self.layers[l];
            let qkv_fq = dl.qkv_proj.as_fq4();
            self.launch_fq4_on(
                gpu,
                false,
                qkv_fq.qw.ptr + kv_qw_off,
                qkv_fq.sc_off.ptr + kv_so_off,
                dl.kv_sc_off_gm.as_ref().unwrap().ptr,
                self.ctx_xq.ptr,
                self.ctx_x_scale.ptr,
                self.ctx_x_gsum.ptr,
                self.ctx_kv.ptr,
                n_tokens,
                2 * kv_full,
                h,
            )?;
            gpu.launch(
                self.k.dflash_ctx_kv_write,
                (n_kv as u32, n_tokens as u32, 1),
                128,
                0,
                &[
                    Arg::P(self.ctx_kv.ptr),
                    Arg::P(dl.k_norm.ptr),
                    Arg::P(dl.k_ring.ptr + ring_off),
                    Arg::P(dl.v_ring.ptr + ring_off),
                    Arg::P(0),
                    Arg::I(start_pos as i32),
                    Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32),
                    Arg::F(500000.0f32),
                    Arg::F(self.cfg.rms_norm_eps),
                ],
            )?;
        }
        Ok(())
    }

    /// Snapshot contiguous `[0..len)` FP16 K/V ring bytes for Multi-Prefix LRU KV Cache (`len <= 2048`).
    pub fn snapshot_kv(&self, gpu: &Gpu, len: usize, slot: usize) -> Result<(Vec<Vec<u8>>, Vec<Vec<u8>>)> {
        assert!(slot < self.batch_slots && len <= SWA_RING_CAP);
        let ring_off = (slot * self.ring_slot_bytes) as u64;
        let bytes = len * self.cfg.num_key_value_heads * self.cfg.head_dim * 2;
        let mut ks = Vec::with_capacity(self.layers.len());
        let mut vs = Vec::with_capacity(self.layers.len());
        for dl in &self.layers {
            ks.push(gpu.download::<u8>(dl.k_ring.ptr + ring_off, bytes)?);
            vs.push(gpu.download::<u8>(dl.v_ring.ptr + ring_off, bytes)?);
        }
        Ok((ks, vs))
    }

    /// Restore contiguous `[0..prefix_len)` FP16 K/V ring bytes from host snapshot into `slot`.
    pub fn restore_kv(
        &mut self,
        gpu: &Gpu,
        k_snaps: &[Vec<u8>],
        v_snaps: &[Vec<u8>],
        prefix_len: usize,
        slot: usize,
    ) -> Result<()> {
        assert!(slot < self.batch_slots && prefix_len <= SWA_RING_CAP);
        let ring_off = (slot * self.ring_slot_bytes) as u64;
        let bytes = prefix_len * self.cfg.num_key_value_heads * self.cfg.head_dim * 2;
        for (l, dl) in self.layers.iter().enumerate() {
            gpu.htod_async(dl.k_ring.ptr + ring_off, &k_snaps[l][..bytes])?;
            gpu.htod_async(dl.v_ring.ptr + ring_off, &v_snaps[l][..bytes])?;
        }
        Ok(())
    }

    /// Wave-4: Append `n_tokens` of `ctx_h` from GPU0 into the host ring log (for fast >512 rollback restore!).
    pub fn record_ring_log(&mut self, gpu: &Gpu, start_pos: usize, n_tokens: usize) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        let end_pos = start_pos + n_tokens;
        let data: Vec<u16> = gpu.download(self.ctx_h.ptr, n_tokens * h)?;
        if self.ring_log_ctx_h.len() < end_pos * h {
            self.ring_log_ctx_h.resize(end_pos * h, 0);
        }
        self.ring_log_ctx_h[start_pos * h..end_pos * h].copy_from_slice(&data);
        self.ring_log_len = end_pos;
        Ok(())
    }

    /// Wave-4: Re-materialize the last `min(target_pos, 2048)` entries of the DFlash-2 SWA KV ring
    /// directly from the host `ctx_h` log in ~2 ms (zero target model re-prefill!).
    pub fn restore_ring_from_log(&mut self, gpu: &Gpu, target_pos: usize) -> Result<bool> {
        if target_pos == 0 {
            return Ok(true);
        }
        if target_pos > self.ring_log_len {
            return Ok(false);
        }
        let h = self.cfg.hidden_size;
        let q_full = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_full = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_kv = self.cfg.num_key_value_heads;
        let qw_row_bytes = (h / 8) * 4;
        let so_row_bytes = (h / 256) * 4;
        let kv_qw_off = (q_full * qw_row_bytes) as u64;
        let kv_so_off = (q_full * so_row_bytes) as u64;
        let kv_w_off_nv = (q_full * (h / 2)) as u64;
        let kv_g_off_nv = ((q_full / 16) * 4) as u64;

        let from = target_pos.saturating_sub(self.cfg.sliding_window);
        let mut p = from;
        while p < target_pos {
            let chunk = (target_pos - p).min(MAX_CHUNK_M);
            let slice = &self.ring_log_ctx_h[p * h..(p + chunk) * h];
            gpu.htod_async(self.ctx_h.ptr, slice)?;
            if self.is_nvfp4 {
                let bf16_ptr = if chunk <= 4 { self.ctx_x_bf16.ptr } else { 0 };
                gpu.launch(
                    self.k.rmsnorm_quant_nvfp4,
                    (chunk as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.ctx_h.ptr),
                        Arg::P(self.hidden_norm.ptr),
                        Arg::P(self.ctx_x_u8.ptr),
                        Arg::P(self.ctx_x_sf.ptr),
                        Arg::P(bf16_ptr),
                        Arg::I(h as i32),
                        Arg::F(self.cfg.rms_norm_eps),
                    ],
                )?;
                for l in 0..self.layers.len() {
                    let dl = &self.layers[l];
                    let qkv_nv = dl.qkv_proj.as_nvfp4();
                    self.launch_nvfp4_on(
                        gpu,
                        false,
                        qkv_nv.w_u8.ptr + kv_w_off_nv,
                        dl.kv_w_sf_tm.as_ref().unwrap().ptr,
                        qkv_nv.tile_gscale.ptr + kv_g_off_nv,
                        self.ctx_x_u8.ptr,
                        self.ctx_x_sf.ptr,
                        bf16_ptr,
                        self.ctx_kv.ptr,
                        chunk,
                        2 * kv_full,
                        h,
                    )?;
                    gpu.launch(
                        self.k.dflash_ctx_kv_write,
                        (n_kv as u32, chunk as u32, 1),
                        128,
                        0,
                        &[
                            Arg::P(self.ctx_kv.ptr),
                            Arg::P(dl.k_norm.ptr),
                            Arg::P(dl.k_ring.ptr),
                            Arg::P(dl.v_ring.ptr),
                            Arg::P(0),
                            Arg::I(p as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(SWA_RING_CAP as i32),
                            Arg::F(500000.0f32),
                            Arg::F(self.cfg.rms_norm_eps),
                        ],
                    )?;
                }
            } else {
                gpu.launch(
                    self.k.rmsnorm_quant_i8_g256,
                    (chunk as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.ctx_h.ptr),
                        Arg::P(self.hidden_norm.ptr),
                        Arg::P(self.ctx_xq.ptr),
                        Arg::P(self.ctx_x_scale.ptr),
                        Arg::P(self.ctx_x_gsum.ptr),
                        Arg::I(h as i32),
                        Arg::F(self.cfg.rms_norm_eps),
                    ],
                )?;
                for l in 0..self.layers.len() {
                    let dl = &self.layers[l];
                    let qkv_fq = dl.qkv_proj.as_fq4();
                    self.launch_fq4_on(
                        gpu,
                        false,
                        qkv_fq.qw.ptr + kv_qw_off,
                        qkv_fq.sc_off.ptr + kv_so_off,
                        dl.kv_sc_off_gm.as_ref().unwrap().ptr,
                        self.ctx_xq.ptr,
                        self.ctx_x_scale.ptr,
                        self.ctx_x_gsum.ptr,
                        self.ctx_kv.ptr,
                        chunk,
                        2 * kv_full,
                        h,
                    )?;
                    gpu.launch(
                        self.k.dflash_ctx_kv_write,
                        (n_kv as u32, chunk as u32, 1),
                        128,
                        0,
                        &[
                            Arg::P(self.ctx_kv.ptr),
                            Arg::P(dl.k_norm.ptr),
                            Arg::P(dl.k_ring.ptr),
                            Arg::P(dl.v_ring.ptr),
                            Arg::P(0),
                            Arg::I(p as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(SWA_RING_CAP as i32),
                            Arg::F(500000.0f32),
                            Arg::F(self.cfg.rms_norm_eps),
                        ],
                    )?;
                }
            }
            p += chunk;
        }
        gpu.sync()?;
        Ok(true)
    }

    pub fn clear_ring_log(&mut self) {
        self.ring_log_len = 0;
    }
}
