//! Continuous batching (`B=1..4`), multimodal prefill, and DFlash-2 speculative draft/verify orchestration.

use super::*;

impl MgxEngine {

    /// Prefill tokens into batch slot `slot` starting at `start_pos` (leaving other slot's KV untouched!).
    pub fn prefill_slot_with_dflash(
        &mut self,
        slot: usize,
        start_pos: usize,
        tokens: &[u32],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        if slot == 0 {
            self.pos = start_pos;
            return self.prefill_with_dflash(tokens);
        }
        anyhow::ensure!(slot < self.batch_slots());
        let end = start_pos + tokens.len();
        anyhow::ensure!(end <= self.slot_max_ctx(), "slot {slot} context overflow");
        let keep_from = end.saturating_sub(SWA_RING_CAP);
        let mut cur_pos = start_pos;
        let mut out = Vec::new();
        let mut remaining = tokens;
        while !remaining.is_empty() {
            let len = remaining.len().min(MAX_CHUNK_M);
            let (chunk, rest) = remaining.split_at(len);
            remaining = rest;
            let last = cur_pos + chunk.len() == end;
            let taps = self.dflash.is_some() && cur_pos + chunk.len() > keep_from;
            out = self.forward_chunk_impl_at(chunk, cur_pos, last, false, slot, false, None)?;
            if taps {
                self.commit_dflash_context_slot(chunk.len(), cur_pos, slot)?;
            }
            cur_pos += chunk.len();
        }
        Ok(out)
    }

    /// Commit captured taps into batch slot `slot`'s DFlash-2 ring starting at `start_pos`.
    pub fn commit_dflash_context_slot(&mut self, n_tokens: usize, start_pos: usize, slot: usize) -> Result<()> {
        if let Some(df) = &mut self.dflash {
            let rs = &self.ranks[0];
            let stride = DFLASH_TAPS.len() * self.cfg.hidden_size * 2;
            for off in (0..n_tokens).step_by(MAX_CHUNK_M) {
                let ptr = rs.s.tap_buf.ptr + (off * stride) as u64;
                df.commit_context_slot(&rs.gpu, ptr, (n_tokens - off).min(MAX_CHUNK_M), start_pos + off, slot)?;
            }
            self.ranks[0].gpu.sync()?;
        }
        Ok(())
    }

    /// Draft 15 speculative tokens for batch slot `slot` (`0` or `1`) at `block_pos`.
    pub fn draft_block_slot(
        &mut self,
        slot: usize,
        anchor_id: u32,
        block_pos: usize,
        temperature: f32,
        uniforms: &[f32; DFLASH_NUM_SLOTS],
    ) -> Result<DraftBlockResult> {
        let df = self
            .dflash
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 drafter not attached"))?;
        let gpu0 = &self.ranks[0].gpu;
        let gpu1 = self.ranks.get(1).map(|r| &r.gpu);
        let lm_lo = &self.ranks[0].w.lm_head;
        let q2_lo = self.ranks[0].w.q2_head.as_ref();
        let (lm_hi, q2_hi, voff_hi) = if let Some(r1) = self.ranks.get(1) {
            (Some(&r1.w.lm_head), r1.w.q2_head.as_ref(), r1.w.vocab_offset)
        } else {
            (None, None, 0)
        };
        df.draft_block_slot(
            gpu0,
            gpu1,
            &self.embed,
            lm_lo,
            q2_lo,
            lm_hi,
            q2_hi,
            voff_hi,
            self.exchange.as_mut(),
            anchor_id,
            block_pos,
            temperature,
            uniforms,
            self.use_graphs,
            slot,
        )
    }

    /// Batched DFlash-2 drafting for `B in 2..=4` active slots in ONE single weight pass!
    #[allow(clippy::type_complexity)]
    pub fn draft_block_batch(
        &mut self,
        items: &[(usize, u32, usize, f32, [f32; DFLASH_NUM_SLOTS])],
    ) -> Result<Vec<DraftBlockResult>> {
        let df = self
            .dflash
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 drafter not attached"))?;
        let gpu0 = &self.ranks[0].gpu;
        let gpu1 = self.ranks.get(1).map(|r| &r.gpu);
        let lm_lo = &self.ranks[0].w.lm_head;
        let (lm_hi, voff_hi) = if let Some(r1) = self.ranks.get(1) {
            (Some(&r1.w.lm_head), r1.w.vocab_offset)
        } else {
            (None, 0)
        };
        df.draft_block_batch(
            gpu0,
            gpu1,
            &self.embed,
            lm_lo,
            lm_hi,
            voff_hi,
            self.exchange.as_mut(),
            items,
            self.use_graphs,
        )
    }

    /// Verify a 16-node draft tree for batch slot `slot` (`0..batch_slots`) at `start_pos` (`M=16` CUDA Graph).
    pub fn forward_tree16_slot(
        &mut self,
        slot: usize,
        start_pos: usize,
        tokens: &[u32; 16],
        depths: &[i32; 16],
        masks: &[u16; 16],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        if slot == 0 {
            self.pos = start_pos;
            return self.forward_tree16(tokens, depths, masks);
        }
        let masks64: [u64; 16] = masks.map(|m| m as u64);
        for rs in &self.ranks {
            rs.gpu.htod_async(rs.s.tree_pos_off.ptr, depths)?;
            rs.gpu.htod_async(rs.s.tree_mask.ptr, &masks64)?;
        }
        self.forward_chunk_impl_at(tokens, start_pos, true, true, slot, false, None)
    }

    /// True `B in {2, 3, 4}` Continuous Batching: pack `B` independent 16-node speculative trees
    /// (for ANY arbitrary subset of active slots!) into ONE single `M=32/48/64` Dual-GPU CUDA Graph!
    #[allow(clippy::type_complexity)]
    pub fn forward_batch_tree16(
        &mut self,
        items: &[(usize, usize, &[u32; 16], &[i32; 16], &[u16; 16])],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let b = items.len();
        anyhow::ensure!((2..=4).contains(&b) && b <= self.batch_slots(), "invalid batch size {b}");
        let m = b * 16;
        let mut toks = [0u32; 64];
        let mut depths = [0i32; 64];
        let mut masks = [0u64; 64];
        let mut pos_slot = [0i32; 8];
        let mut max_pos = 0usize;
        for (bi, &(slot, pos, t_toks, t_depths, t_masks)) in items.iter().enumerate() {
            anyhow::ensure!(slot < self.batch_slots(), "invalid slot {slot}");
            let base = bi * 16;
            toks[base..base + 16].copy_from_slice(t_toks);
            depths[base..base + 16].copy_from_slice(t_depths);
            for i in 0..16 {
                masks[base + i] = t_masks[i] as u64;
            }
            pos_slot[bi] = pos as i32;
            pos_slot[4 + bi] = slot as i32;
            max_pos = max_pos.max(pos);
            if slot == 0 {
                self.pp_synced = self.pp_synced.min(pos);
            }
        }
        for rs in &self.ranks {
            rs.gpu.htod_async(rs.s.tree_pos_off.ptr, &depths[..m])?;
            rs.gpu.htod_async(rs.s.tree_mask.ptr, &masks[..m])?;
        }
        self.spec_committed_block_start = None;
        self.forward_chunk_impl_at(
            &toks[..m],
            max_pos,
            true,
            true,
            0,
            true,
            Some(pos_slot),
        )
    }

    pub fn commit_verified_tree_dflash_slot(
        &mut self,
        slot: usize,
        block_start: usize,
        tap_row_offset: usize,
        accepted_path: &[usize],
        was_spec: bool,
    ) -> Result<()> {
        let path_len = accepted_path.len();
        assert!(path_len >= 1 && path_len <= 64 && accepted_path[0] == 0);
        let contiguous = accepted_path.iter().enumerate().all(|(i, &node)| node == i);
        if slot == 0 {
            self.pos = block_start + path_len;
            self.spec_committed_block_start = None;
        }
        let h = self.cfg.hidden_size;
        let tap_base_ptr = self.ranks[0].s.tap_buf.ptr + (tap_row_offset * DFLASH_TAPS.len() * h * 2) as u64;
        if contiguous {
            if !was_spec {
                if let Some(df) = &mut self.dflash {
                    df.commit_context_slot(&self.ranks[0].gpu, tap_base_ptr, path_len, block_start, slot)?;
                    self.ranks[0].gpu.sync()?;
                }
            }
            return Ok(());
        }
        let mut path_i32 = [0i32; 64];
        for (i, &node) in accepted_path.iter().enumerate() {
            path_i32[i] = node as i32;
        }
        let n_layers = self.cfg.num_hidden_layers;
        for rs in &self.ranks {
            let n_kv = self.cfg.num_key_value_heads / rs.w.tp_size;
            rs.gpu.htod_async(rs.s.tree_path.ptr, &path_i32[..path_len])?;
            let mut swa_idx = 0usize;
            let mut glob_idx = 0usize;
            for l in 0..n_layers {
                let is_sliding = self.cfg.is_sliding(l);
                let (kc, vc, ks, vs) = if is_sliding {
                    let i = swa_idx;
                    swa_idx += 1;
                    rs.kv.layer_ptrs(slot, true, i)
                } else {
                    let i = glob_idx;
                    glob_idx += 1;
                    rs.kv.layer_ptrs(slot, false, i)
                };
                rs.gpu.launch(
                    rs.k.compact_tree_kv,
                    (n_kv as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(kc),
                        Arg::P(vc),
                        Arg::P(ks),
                        Arg::P(vs),
                        Arg::P(rs.s.tree_path.ptr),
                        Arg::I(block_start as i32),
                        Arg::I(path_len as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(is_sliding as i32),
                    ],
                )?;
            }
        }
        if let Some(df) = &mut self.dflash {
            let rs0 = &self.ranks[0];
            rs0.gpu.launch(
                rs0.k.compact_tree_taps,
                ((((5 * h) / 8) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(tap_base_ptr),
                    Arg::P(rs0.s.tree_path.ptr),
                    Arg::I(h as i32),
                    Arg::I(path_len as i32),
                ],
            )?;
            df.commit_context_slot(&rs0.gpu, tap_base_ptr, path_len, block_start, slot)?;
        }
        for rs in &self.ranks {
            rs.gpu.sync()?;
        }
        Ok(())
    }

    /// Forward a slice of tokens starting at `self.pos`, advancing `self.pos += tokens.len()`.
    /// Returns top-64 `(token_id, logit)` pairs for the last token (or all tokens if `tokens.len() <= 32`).
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_tokens(tokens, false)
    }

    /// Commit the sliding window of prompt taps to DFlash-2 before generation.
    pub fn prefill_with_dflash(&mut self, tokens: &[u32]) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_tokens(tokens, true)
    }

    fn forward_tokens(&mut self, tokens: &[u32], prefill: bool) -> Result<Vec<Vec<(u32, f32)>>> {
        assert!(!tokens.is_empty());
        let end = self.pos + tokens.len();
        if end > self.max_ctx {
            bail!("context overflow: {} + {} > {}", self.pos, tokens.len(), self.max_ctx);
        }
        let pp = self.ranks.len() == 2 && !self.ranks[0].w.pp_peer.is_empty();
        let pp_mb = if pp && tokens.len() >= 128 {
            RuntimeConfig::global().pp2_mb
        } else {
            0
        };
        let limit = if pp { MAX_EXCHANGE_TOKENS } else { MAX_CHUNK_M };
        let keep_from = if prefill { end.saturating_sub(2048) } else { self.pos };
        let mut out = Vec::new();
        let mut remaining = tokens;
        while !remaining.is_empty() {
            let start = self.pos;
            // Before the DFlash window both exchange slots can form one pipeline
            // of up to 32 micro-batches. Keep tap-producing chunks within one slot.
            let wide = pp_mb * 32 >= 2 * limit && start + 2 * limit <= keep_from;
            let len = if wide { 2 * limit } else { remaining.len().min(limit) };
            let (chunk, rest) = remaining.split_at(len);
            remaining = rest;
            let last = start + chunk.len() == end;
            let taps = self.dflash.is_some() && start + chunk.len() > keep_from;
            out = if pp && chunk.len() >= 128 && (start == 0 || chunk.len() >= 256) {
                self.forward_pp2_prefill(chunk, pp_mb, last, taps)?
            } else {
                self.forward_chunk_impl(chunk, last, false)?
            };
            if taps && (prefill || !last) {
                self.commit_dflash_context(chunk.len(), start)?;
            }
        }
        Ok(out)
    }

    /// Commit the first `n_tokens` captured taps from the most recent chunk
    /// into GPU0 DFlash-2's SWA-2048 KV cache starting at `start_pos`.
    pub fn commit_dflash_context(&mut self, n_tokens: usize, start_pos: usize) -> Result<()> {
        if let Some(df) = &mut self.dflash {
            // PP transfers up to 2048 rows. Reuse the smaller drafter scratch in order.
            let rs = &self.ranks[0];
            let stride = DFLASH_TAPS.len() * self.cfg.hidden_size * 2;
            for off in (0..n_tokens).step_by(MAX_CHUNK_M) {
                let ptr = rs.s.tap_buf.ptr + (off * stride) as u64;
                df.commit_context(&rs.gpu, ptr, (n_tokens - off).min(MAX_CHUNK_M), start_pos + off)?;
            }
            self.ranks[0].gpu.sync()?;
        }
        Ok(())
    }

    /// Roll back target `self.pos` after speculative verify and commit only the `n_commit` accepted tokens to DFlash-2.
    /// When `forward_chunk_impl(m=16)` already ran speculative overlapped `commit_context` on GPU0 `side` stream
    /// inside the M=16 verify CUDA Graph, this does ZERO GPU work!
    pub fn commit_verified_dflash(&mut self, block_start: usize, n_commit: usize) -> Result<()> {
        self.pos = block_start + n_commit;
        if self.spec_committed_block_start == Some(block_start) {
            self.spec_committed_block_start = None;
            return Ok(());
        }
        self.spec_committed_block_start = None;
        self.commit_dflash_context(n_commit, block_start)
    }

    /// Draft 15 speculative tokens + full 15x16x16 lattice starting after `anchor_id` at current `self.pos`.
    pub fn draft_block(
        &mut self,
        anchor_id: u32,
        temperature: f32,
        uniforms: &[f32; DFLASH_NUM_SLOTS],
    ) -> Result<DraftBlockResult> {
        let df = self
            .dflash
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 drafter not attached"))?;
        let gpu0 = &self.ranks[0].gpu;
        let gpu1 = self.ranks.get(1).map(|r| &r.gpu);
        let lm_lo = &self.ranks[0].w.lm_head;
        let q2_lo = self.ranks[0].w.q2_head.as_ref();
        let (lm_hi, q2_hi, voff_hi) = if let Some(r1) = self.ranks.get(1) {
            (Some(&r1.w.lm_head), r1.w.q2_head.as_ref(), r1.w.vocab_offset)
        } else {
            (None, None, 0)
        };
        df.draft_block(
            gpu0,
            gpu1,
            &self.embed,
            lm_lo,
            q2_lo,
            lm_hi,
            q2_hi,
            voff_hi,
            self.exchange.as_mut(),
            anchor_id,
            self.pos,
            temperature,
            uniforms,
            self.use_graphs,
        )
    }

    /// 2-Step Confidence-Gated Chained DFlash-2: drafts Block-2 (depths 16..30) from Block-1's
    /// depth-15 leaf `anchor_2` at `block_start + 15` using Block-1's cached K/V states.
    pub fn draft_block_chained(
        &mut self,
        anchor_2: u32,
        block_start: usize,
        temperature: f32,
        uniforms: &[f32; DFLASH_NUM_SLOTS],
    ) -> Result<DraftBlockResult> {
        let df = self
            .dflash
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 drafter not attached"))?;
        let gpu0 = &self.ranks[0].gpu;
        let gpu1 = self.ranks.get(1).map(|r| &r.gpu);
        let lm_lo = &self.ranks[0].w.lm_head;
        let q2_lo = self.ranks[0].w.q2_head.as_ref();
        let (lm_hi, q2_hi, voff_hi) = if let Some(r1) = self.ranks.get(1) {
            (Some(&r1.w.lm_head), r1.w.q2_head.as_ref(), r1.w.vocab_offset)
        } else {
            (None, None, 0)
        };
        df.draft_block_chained(
            gpu0,
            gpu1,
            &self.embed,
            lm_lo,
            q2_lo,
            lm_hi,
            q2_hi,
            voff_hi,
            self.exchange.as_mut(),
            anchor_2,
            block_start,
            temperature,
            uniforms,
            self.use_graphs,
        )
    }

    /// Wave-5D: Verify a 32-token linear speculative burst (`tokens[0] = anchor`, `tokens[1..32] = 31 draft tokens`)
    /// inside a dedicated `M=32` Dual-GPU CUDA Graph using `BM=32, BN=64` single-weight-read Tensor Core GEMMs
    /// + overlapped GPU0 side-stream DFlash-2 context commit!
    pub fn forward_linear32(&mut self, tokens: &[u32; 32]) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_chunk_impl(tokens, true, false)
    }

    /// Verify a 64-token linear speculative burst (`tokens[0] = anchor`, `tokens[1..64] = 63 draft tokens`)
    /// inside a dedicated `M=64` Dual-GPU CUDA Graph!
    pub fn forward_linear64(&mut self, tokens: &[u32; 64]) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_chunk_impl(tokens, true, false)
    }

    /// Verify a 16-node speculative draft tree (`tokens[0] = anchor`, `tokens[1..16]` in topological
    /// order `parent < node`) inside the exact same `M=16` Dual-GPU CUDA Graph!
    pub fn forward_tree16(
        &mut self,
        tokens: &[u32; 16],
        depths: &[i32; 16],
        masks: &[u16; 16],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let masks64: [u64; 16] = masks.map(|m| m as u64);
        for rs in &self.ranks {
            rs.gpu.htod_async(rs.s.tree_pos_off.ptr, depths)?;
            rs.gpu.htod_async(rs.s.tree_mask.ptr, &masks64)?;
        }
        self.forward_chunk_impl(tokens, true, true)
    }

    /// Verify a 32-node speculative draft tree (`tokens[0] = anchor`, `tokens[1..32]` in topological
    /// order `parent < node`) inside a dedicated `M=32` Dual-GPU CUDA Graph with `u64` ancestor masks!
    pub fn forward_tree32(
        &mut self,
        tokens: &[u32; 32],
        depths: &[i32; 32],
        masks: &[u32; 32],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let masks64: [u64; 32] = masks.map(|m| m as u64);
        for rs in &self.ranks {
            rs.gpu.htod_async(rs.s.tree_pos_off.ptr, depths)?;
            rs.gpu.htod_async(rs.s.tree_mask.ptr, &masks64)?;
        }
        self.forward_chunk_impl(tokens, true, true)
    }

    /// Verify a 64-node speculative draft tree (`tokens[0] = anchor`, `tokens[1..64]` in topological
    /// order `parent < node`) inside a dedicated `M=64` Dual-GPU CUDA Graph with `u64` ancestor masks!
    pub fn forward_tree64(
        &mut self,
        tokens: &[u32; 64],
        depths: &[i32; 64],
        masks: &[u64; 64],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        for rs in &self.ranks {
            rs.gpu.htod_async(rs.s.tree_pos_off.ptr, depths)?;
            rs.gpu.htod_async(rs.s.tree_mask.ptr, masks)?;
        }
        self.forward_chunk_impl(tokens, true, true)
    }

    /// Compact accepted Verify-16, Verify-32, or Verify-64 Tree path KV + DFlash-2 context!
    /// When the accepted path is contiguous (`path[i] == i`, e.g. canonical trunk accepted), this does ZERO GPU work!
    pub fn commit_verified_tree_dflash(
        &mut self,
        block_start: usize,
        accepted_path: &[usize],
    ) -> Result<()> {
        let path_len = accepted_path.len();
        assert!(path_len >= 1 && path_len <= 64 && accepted_path[0] == 0);
        let contiguous = accepted_path.iter().enumerate().all(|(i, &node)| node == i);
        self.pos = block_start + path_len;
        let was_spec = self.spec_committed_block_start == Some(block_start);
        self.spec_committed_block_start = None;

        if contiguous {
            if !was_spec {
                self.commit_dflash_context(path_len, block_start)?;
            }
            return Ok(());
        }

        // Side branch accepted: compact Target KV in-place (~15 us) + compact tap_buf & commit DFlash-2!
        let mut path_i32 = [0i32; 64];
        for (i, &node) in accepted_path.iter().enumerate() {
            path_i32[i] = node as i32;
        }
        let n_layers = self.cfg.num_hidden_layers;
        let h = self.cfg.hidden_size;
        for rs in &self.ranks {
            let n_kv = self.cfg.num_key_value_heads / rs.w.tp_size;
            rs.gpu.htod_async(rs.s.tree_path.ptr, &path_i32[..path_len])?;
            let mut swa_idx = 0usize;
            let mut glob_idx = 0usize;
            for l in 0..n_layers {
                let is_sliding = self.cfg.is_sliding(l);
                let (kc, vc, ks, vs) = if is_sliding {
                    let i = swa_idx;
                    swa_idx += 1;
                    (rs.kv.swa_k[i].ptr, rs.kv.swa_v[i].ptr, 0u64, 0u64)
                } else {
                    let i = glob_idx;
                    glob_idx += 1;
                    (
                        rs.kv.glob_k[i].ptr,
                        rs.kv.glob_v[i].ptr,
                        rs.kv.glob_ks[i].ptr,
                        rs.kv.glob_vs[i].ptr,
                    )
                };
                rs.gpu.launch(
                    rs.k.compact_tree_kv,
                    (n_kv as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(kc),
                        Arg::P(vc),
                        Arg::P(ks),
                        Arg::P(vs),
                        Arg::P(rs.s.tree_path.ptr),
                        Arg::I(block_start as i32),
                        Arg::I(path_len as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(is_sliding as i32),
                    ],
                )?;
            }
        }
        if let Some(df) = &mut self.dflash {
            let rs0 = &self.ranks[0];
            rs0.gpu.launch(
                rs0.k.compact_tree_taps,
                ((((5 * h) / 8) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(rs0.s.tap_buf.ptr),
                    Arg::P(rs0.s.tree_path.ptr),
                    Arg::I(h as i32),
                    Arg::I(path_len as i32),
                ],
            )?;
            df.commit_context(&rs0.gpu, rs0.s.tap_buf.ptr, path_len, block_start)?;
        }
        for rs in &self.ranks {
            rs.gpu.sync()?;
        }
        Ok(())
    }


    pub fn prefill_multimodal_with_dflash(
        &mut self,
        tokens: &[u32],
        img_spans: &[(usize, std::sync::Arc<mgx_core::vision::EncodedImage>)],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let start_pos = self.pos;
        self.prefill_multimodal_slot_with_dflash(0, start_pos, tokens, img_spans)
    }

    pub fn prefill_multimodal_slot_with_dflash(
        &mut self,
        slot: usize,
        start_pos: usize,
        tokens: &[u32],
        img_spans: &[(usize, std::sync::Arc<mgx_core::vision::EncodedImage>)],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        if img_spans.is_empty() {
            return self.prefill_slot_with_dflash(slot, start_pos, tokens);
        }
        assert!(!tokens.is_empty());
        anyhow::ensure!(slot < self.batch_slots());
        let end = start_pos + tokens.len();
        let max_lim = if slot == 0 { self.max_ctx } else { self.slot_max_ctx() };
        if end > max_lim {
            bail!("slot {slot} multimodal context overflow: {start_pos} + {} > {max_lim}", tokens.len());
        }
        let keep_from = end.saturating_sub(2048);
        let mut cur_pos = start_pos;
        let mut out = Vec::new();
        let mut remaining = tokens;
        while !remaining.is_empty() {
            let len = remaining.len().min(MAX_CHUNK_M);
            let (chunk, rest) = remaining.split_at(len);
            remaining = rest;
            let last = cur_pos + chunk.len() == end;
            let taps = self.dflash.is_some() && cur_pos + chunk.len() > keep_from;
            out = self.forward_chunk_impl_at_mm(chunk, cur_pos, last, false, slot, false, None, img_spans)?;
            if taps {
                self.commit_dflash_context_slot(chunk.len(), cur_pos, slot)?;
            }
            cur_pos += chunk.len();
        }
        if slot == 0 {
            self.pos = end;
        }
        Ok(out)
    }
}
