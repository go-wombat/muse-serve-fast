//! Hybrid SWA-2048 FP16 + Global INT8 KV cache, per-rank scratch, and zero-VRAM host-RAM prefix snapshots.

use super::*;

pub(super) struct RankKv {
    pub(super) swa_k: Vec<Buf>,
    pub(super) swa_v: Vec<Buf>,
    pub(super) glob_k: Vec<Buf>,
    pub(super) glob_v: Vec<Buf>,
    pub(super) glob_ks: Vec<Buf>,
    pub(super) glob_vs: Vec<Buf>,
    pub(super) batch_slots: usize,
    pub(super) slot_max_ctx: usize,
    pub(super) swa_slot_bytes: usize,
    pub(super) glob_slot_bytes: usize,
    pub(super) sc_slot_bytes: usize,
    pub(super) sc_slot_elems: usize,
    pub(super) vram_bytes: usize,
}

impl RankKv {
    pub(super) fn alloc_counts_slots(
        gpu: &Gpu,
        cfg: &MuseGlimmerConfig,
        max_ctx: usize,
        tp_size: usize,
        n_swa: usize,
        n_glob: usize,
        batch_slots: usize,
    ) -> Result<Self> {
        let n_kv = cfg.num_key_value_heads / tp_size;
        let hd = cfg.head_dim;

        let slot_max_ctx = max_ctx / batch_slots;
        let swa_slot_bytes = SWA_RING_CAP * n_kv * hd * 2;
        let swa_bytes = swa_slot_bytes * batch_slots;
        let glob_slot_bytes = slot_max_ctx * n_kv * hd;
        let glob_bytes = max_ctx * n_kv * hd;
        let sc_slot_elems = slot_max_ctx * n_kv;
        let sc_slot_bytes = sc_slot_elems * 2;
        let sc_bytes = max_ctx * n_kv * 2;

        let mut swa_k = Vec::with_capacity(n_swa);
        let mut swa_v = Vec::with_capacity(n_swa);
        for _ in 0..n_swa {
            swa_k.push(gpu.alloc_zeroed(swa_bytes)?);
            swa_v.push(gpu.alloc_zeroed(swa_bytes)?);
        }

        let mut glob_k = Vec::with_capacity(n_glob);
        let mut glob_v = Vec::with_capacity(n_glob);
        let mut glob_ks = Vec::with_capacity(n_glob);
        let mut glob_vs = Vec::with_capacity(n_glob);
        for _ in 0..n_glob {
            glob_k.push(gpu.alloc_zeroed(glob_bytes)?);
            glob_v.push(gpu.alloc_zeroed(glob_bytes)?);
            glob_ks.push(gpu.alloc_zeroed(sc_bytes)?);
            glob_vs.push(gpu.alloc_zeroed(sc_bytes)?);
        }

        let vram_bytes = n_swa * 2 * swa_bytes + n_glob * (2 * glob_bytes + 2 * sc_bytes);
        Ok(Self {
            swa_k,
            swa_v,
            glob_k,
            glob_v,
            glob_ks,
            glob_vs,
            batch_slots,
            slot_max_ctx,
            swa_slot_bytes,
            glob_slot_bytes,
            sc_slot_bytes,
            sc_slot_elems,
            vram_bytes,
        })
    }

    pub(super) fn alloc_counts(
        gpu: &Gpu,
        cfg: &MuseGlimmerConfig,
        max_ctx: usize,
        tp_size: usize,
        n_swa: usize,
        n_glob: usize,
    ) -> Result<Self> {
        Self::alloc_counts_slots(gpu, cfg, max_ctx, tp_size, n_swa, n_glob, 1)
    }

    pub(super) fn alloc(gpu: &Gpu, cfg: &MuseGlimmerConfig, max_ctx: usize, tp_size: usize, batch_slots: usize) -> Result<Self> {
        Self::alloc_counts_slots(
            gpu,
            cfg,
            max_ctx,
            tp_size,
            cfg.num_sliding_layers(),
            cfg.num_global_layers(),
            batch_slots,
        )
    }

    #[inline]
    pub(super) fn layer_ptrs(&self, slot: usize, is_sliding: bool, idx: usize) -> (u64, u64, u64, u64) {
        if is_sliding {
            let off = (slot * self.swa_slot_bytes) as u64;
            (self.swa_k[idx].ptr + off, self.swa_v[idx].ptr + off, 0u64, 0u64)
        } else {
            let goff = (slot * self.glob_slot_bytes) as u64;
            let soff = (slot * self.sc_slot_bytes) as u64;
            (
                self.glob_k[idx].ptr + goff,
                self.glob_v[idx].ptr + goff,
                self.glob_ks[idx].ptr + soff,
                self.glob_vs[idx].ptr + soff,
            )
        }
    }
}

#[derive(Clone)]
struct RankKvSnap {
    swa_k: Vec<Vec<u8>>,
    swa_v: Vec<Vec<u8>>,
    glob_k: Vec<Vec<u8>>,
    glob_v: Vec<Vec<u8>>,
    glob_ks: Vec<Vec<u8>>,
    glob_vs: Vec<Vec<u8>>,
}

/// Host-RAM bit-exact KV prefix snapshot (Target both GPUs + DFlash-2, ZERO GPU VRAM!).
#[derive(Clone)]
pub struct KvPrefixSnapshot {
    pub keys: Vec<u32>,
    pub len: usize,
    ranks: Vec<RankKvSnap>,
    df_k: Vec<Vec<u8>>,
    df_v: Vec<Vec<u8>>,
    total_bytes: usize,
}

impl KvPrefixSnapshot {
    pub fn bytes(&self) -> usize {
        self.total_bytes
    }
}

pub(super) struct RankScratch {
    pub(super) pos_dev: Buf,
    pub(super) pos_dev_arr: Buf, // [32] i32 for concurrent PP=2 micro-batches
    pub(super) h: Buf,
    pub(super) xq: Buf,
    pub(super) x_scale: Buf,
    pub(super) x_gsum: Buf,
    pub(super) xq_sub: Buf,      // [256, max_k] i8 for PP=2 sub-layer quant without clobbering xq
    pub(super) x_scale_sub: Buf, // [256] f32
    pub(super) x_gsum_sub: Buf,  // [256, max_k/256] f32
    // NVFP4 activation scratch
    pub(super) x_u8: Buf,        // [MAX_CHUNK_M, max_k/2] u8
    pub(super) x_sf: Buf,        // [MAX_CHUNK_M, max_k/16] u8
    pub(super) x_bf16: Buf,      // [4, max_k] bf16 (NVFP4 M<=4) or [MAX_CHUNK_M, max_k] bf16 (GGML)
    pub(super) x_bf16_sub: Buf,  // [256, max_k] bf16 for PP=2 sub-layer (GGML)
    pub(super) ggml_deq_bf16: Buf, // L2-resident reusable [n_chunk, K] bf16 slab (~14 MB) for cuBLAS GGML prefill!
    pub(super) x_u8_sub: Buf,    // [256, max_k/2] u8 for PP=2 sub-layer
    pub(super) x_sf_sub: Buf,    // [256, max_k/16] u8
    pub(super) qkvg: Buf,
    pub(super) q_rot: Buf,
    pub(super) part_o: Buf,
    pub(super) part_ml: Buf,
    pub(super) mlp_gu: Buf,
    pub(super) partial_h: Buf,
    pub(super) partial_peer: Buf, // [256, H] bf16 for PP=2 local complement-half output
    pub(super) logits: Buf,
    pub(super) tk_part_val: Buf,
    pub(super) tk_part_id: Buf,
    pub(super) tk_val: Buf,
    pub(super) tk_id: Buf,
    pub(super) host_tk_val: HostBuf,
    pub(super) host_tk_id: HostBuf,
    pub(super) q2_gsum32: Buf,
    pub(super) q2_cand_val: Buf,
    pub(super) q2_cand_id: Buf,
    pub(super) tree_pos_off: Buf, // [64] i32
    pub(super) tree_mask: Buf,    // [64] u64
    pub(super) tree_path: Buf,    // [64] i32
    pub(super) tap_buf: Buf,      // [tap_rows, 5 * H] bf16 (rank 0 only)
    pub(super) tap_buf2: Buf,     // [tap_rows, 2 * H] bf16 (PP=2 compact taps 37 & 49 exchange)
}

impl RankScratch {
    pub(super) fn alloc(
        gpu: &Gpu,
        cfg: &MuseGlimmerConfig,
        rank: usize,
        tp_size: usize,
        has_pp: bool,
        kind: WeightKind,
    ) -> Result<Self> {
        let is_fq4 = kind == WeightKind::Fq4;
        let is_nvfp4 = kind == WeightKind::Nvfp4;
        let is_gguf = kind == WeightKind::Gguf;
        let h = cfg.hidden_size;
        let n_q = cfg.num_attention_heads / tp_size;
        let q_loc = n_q * cfg.head_dim;
        let kv_loc = (cfg.num_key_value_heads / tp_size) * cfg.head_dim;
        let i_loc = cfg.intermediate_size / tp_size;
        let v_loc = cfg.vocab_size / tp_size;
        let max_k = h.max(i_loc);
        let pp_mb_max = 256usize;
        let tap_rows = if has_pp { MAX_EXCHANGE_TOKENS } else { MAX_CHUNK_M };
        // choose_splits() uses one split above 32 rows.
        let attn_rows = MAX_CHUNK_M.max(32 * MAX_ATTN_SPLITS);

        Ok(Self {
            pos_dev: gpu.alloc_zeroed(4)?,
            pos_dev_arr: gpu.alloc_zeroed(32 * 4)?,
            h: gpu.alloc_zeroed(MAX_CHUNK_M * h * 2)?,
            xq: if is_fq4 {
                gpu.alloc_zeroed(MAX_CHUNK_M * max_k)?
            } else if is_nvfp4 {
                gpu.alloc_zeroed(64 * h)?
            } else {
                Buf::empty(gpu.ctx)
            },
            x_scale: if is_fq4 { gpu.alloc_zeroed(MAX_CHUNK_M * 4)? } else { Buf::empty(gpu.ctx) },
            x_gsum: if is_fq4 { gpu.alloc_zeroed(MAX_CHUNK_M * (max_k / 256) * 4)? } else { Buf::empty(gpu.ctx) },
            xq_sub: if is_fq4 && has_pp { gpu.alloc_zeroed(pp_mb_max * max_k)? } else { Buf::empty(gpu.ctx) },
            x_scale_sub: if is_fq4 && has_pp { gpu.alloc_zeroed(pp_mb_max * 4)? } else { Buf::empty(gpu.ctx) },
            x_gsum_sub: if is_fq4 && has_pp { gpu.alloc_zeroed(pp_mb_max * (max_k / 256) * 4)? } else { Buf::empty(gpu.ctx) },
            x_u8: if is_nvfp4 { gpu.alloc_zeroed(MAX_CHUNK_M * (max_k / 2))? } else { Buf::empty(gpu.ctx) },
            x_sf: if is_nvfp4 { gpu.alloc_zeroed(MAX_CHUNK_M * (max_k / 16))? } else { Buf::empty(gpu.ctx) },
            x_bf16: if is_gguf {
                gpu.alloc_zeroed(MAX_CHUNK_M * max_k * 2)?
            } else if is_nvfp4 {
                gpu.alloc_zeroed(4 * max_k * 2)?
            } else {
                Buf::empty(gpu.ctx)
            },
            x_bf16_sub: if is_gguf && has_pp {
                gpu.alloc_zeroed(pp_mb_max * max_k * 2)?
            } else {
                Buf::empty(gpu.ctx)
            },
            ggml_deq_bf16: if is_gguf {
                gpu.alloc_zeroed(1024 * 10240 * 2)?
            } else {
                Buf::empty(gpu.ctx)
            },
            x_u8_sub: if is_nvfp4 && has_pp { gpu.alloc_zeroed(pp_mb_max * (max_k / 2))? } else { Buf::empty(gpu.ctx) },
            x_sf_sub: if is_nvfp4 && has_pp { gpu.alloc_zeroed(pp_mb_max * (max_k / 16))? } else { Buf::empty(gpu.ctx) },
            qkvg: gpu.alloc_zeroed(MAX_CHUNK_M * (2 * q_loc + 2 * kv_loc) * 2)?,
            q_rot: gpu.alloc_zeroed(MAX_CHUNK_M * q_loc * 2)?,
            part_o: gpu.alloc_zeroed(attn_rows * n_q * 128 * 4)?,
            part_ml: gpu.alloc_zeroed(attn_rows * n_q * 2 * 4)?,
            mlp_gu: gpu.alloc_zeroed(MAX_CHUNK_M * 2 * i_loc * 2)?,
            partial_h: gpu.alloc_zeroed(MAX_CHUNK_M * h * 2)?,
            partial_peer: if has_pp { gpu.alloc_zeroed(pp_mb_max * h * 2)? } else { Buf::empty(gpu.ctx) },
            logits: gpu.alloc_zeroed(16 * v_loc * 4)?,
            tk_part_val: gpu.alloc_zeroed(64 * Q2_SCREEN_CTAS * 4 * 4)?,
            tk_part_id: gpu.alloc_zeroed(64 * Q2_SCREEN_CTAS * 4 * 4)?,
            tk_val: gpu.alloc_zeroed(64 * TOPK_EXCHANGE * 4)?,
            tk_id: gpu.alloc_zeroed(64 * TOPK_EXCHANGE * 4)?,
            host_tk_val: HostBuf::new(64 * TOPK_EXCHANGE * 4, false)?,
            host_tk_id: HostBuf::new(64 * TOPK_EXCHANGE * 4, false)?,
            q2_gsum32: if is_fq4 || is_nvfp4 { gpu.alloc_zeroed(64 * (h / 32) * 4)? } else { Buf::empty(gpu.ctx) },
            q2_cand_val: if is_fq4 || is_nvfp4 { gpu.alloc_zeroed(64 * Q2_SCREEN_CTAS * 2 * 4)? } else { Buf::empty(gpu.ctx) },
            q2_cand_id: if is_fq4 || is_nvfp4 { gpu.alloc_zeroed(64 * Q2_SCREEN_CTAS * 2 * 4)? } else { Buf::empty(gpu.ctx) },
            tree_pos_off: gpu.alloc_zeroed(64 * 4)?,
            tree_mask: gpu.alloc_zeroed(64 * 8)?,
            tree_path: gpu.alloc_zeroed(64 * 4)?,
            tap_buf: if rank == 0 {
                gpu.alloc_zeroed(tap_rows * 5 * h * 2)?
            } else {
                Buf::empty(gpu.ctx)
            },
            tap_buf2: if has_pp {
                gpu.alloc_zeroed(tap_rows * 2 * h * 2)?
            } else {
                Buf::empty(gpu.ctx)
            },
        })
    }
}

impl MgxEngine {
    /// Snapshot contiguous `[0..keys.len())` KV cache (Target both GPUs + DFlash-2) to Host RAM!
    /// Zero extra GPU VRAM; enables ~5-10 ms prefix restore across alternating prompts/schemas!
    pub fn capture_prefix_snapshot_slot(&self, slot: usize, keys: Vec<u32>) -> Result<KvPrefixSnapshot> {
        let len = keys.len();
        anyhow::ensure!(len > 0 && len <= 2048, "snapshot len {len} must be in 1..=2048");
        anyhow::ensure!(slot < self.batch_slots(), "invalid batch slot {slot}");
        let hd = self.cfg.head_dim;
        let mut rank_snaps = Vec::with_capacity(self.ranks.len());
        let mut total_bytes = keys.len() * 4;

        for rs in &self.ranks {
            let n_kv = self.cfg.num_key_value_heads / rs.w.tp_size;
            let swa_bytes = len * n_kv * hd * 2;
            let glob_bytes = len * n_kv * hd;
            let sc_bytes = len * n_kv * 2;
            let mut swa_k = Vec::with_capacity(rs.kv.swa_k.len());
            let mut swa_v = Vec::with_capacity(rs.kv.swa_v.len());
            for i in 0..rs.kv.swa_k.len() {
                let (kc, vc, _, _) = rs.kv.layer_ptrs(slot, true, i);
                swa_k.push(rs.gpu.download::<u8>(kc, swa_bytes)?);
                swa_v.push(rs.gpu.download::<u8>(vc, swa_bytes)?);
                total_bytes += swa_bytes * 2;
            }
            let mut glob_k = Vec::with_capacity(rs.kv.glob_k.len());
            let mut glob_v = Vec::with_capacity(rs.kv.glob_v.len());
            let mut glob_ks = Vec::with_capacity(rs.kv.glob_ks.len());
            let mut glob_vs = Vec::with_capacity(rs.kv.glob_vs.len());
            for i in 0..rs.kv.glob_k.len() {
                let (kc, vc, ks, vs) = rs.kv.layer_ptrs(slot, false, i);
                glob_k.push(rs.gpu.download::<u8>(kc, glob_bytes)?);
                glob_v.push(rs.gpu.download::<u8>(vc, glob_bytes)?);
                glob_ks.push(rs.gpu.download::<u8>(ks, sc_bytes)?);
                glob_vs.push(rs.gpu.download::<u8>(vs, sc_bytes)?);
                total_bytes += (glob_bytes + sc_bytes) * 2;
            }
            rank_snaps.push(RankKvSnap { swa_k, swa_v, glob_k, glob_v, glob_ks, glob_vs });
        }

        let (df_k, df_v) = if let Some(df) = &self.dflash {
            let (ks, vs) = df.snapshot_kv(&self.ranks[0].gpu, len, slot)?;
            for b in ks.iter().chain(vs.iter()) {
                total_bytes += b.len();
            }
            (ks, vs)
        } else {
            (Vec::new(), Vec::new())
        };

        Ok(KvPrefixSnapshot {
            keys,
            len,
            ranks: rank_snaps,
            df_k,
            df_v,
            total_bytes,
        })
    }

    /// Restore contiguous `[0..prefix_len)` KV cache from Host RAM snapshot into batch slot `slot`!
    pub fn restore_prefix_snapshot_slot(
        &mut self,
        slot: usize,
        snap: &KvPrefixSnapshot,
        prefix_len: usize,
    ) -> Result<()> {
        anyhow::ensure!(prefix_len > 0 && prefix_len <= snap.len);
        anyhow::ensure!(slot < self.batch_slots());
        let hd = self.cfg.head_dim;
        for (ri, rs) in self.ranks.iter().enumerate() {
            let rsnap = &snap.ranks[ri];
            let n_kv = self.cfg.num_key_value_heads / rs.w.tp_size;
            let swa_bytes = prefix_len * n_kv * hd * 2;
            let glob_bytes = prefix_len * n_kv * hd;
            let sc_bytes = prefix_len * n_kv * 2;
            for i in 0..rs.kv.swa_k.len() {
                let (kc, vc, _, _) = rs.kv.layer_ptrs(slot, true, i);
                rs.gpu.htod_async(kc, &rsnap.swa_k[i][..swa_bytes])?;
                rs.gpu.htod_async(vc, &rsnap.swa_v[i][..swa_bytes])?;
            }
            for i in 0..rs.kv.glob_k.len() {
                let (kc, vc, ks, vs) = rs.kv.layer_ptrs(slot, false, i);
                rs.gpu.htod_async(kc, &rsnap.glob_k[i][..glob_bytes])?;
                rs.gpu.htod_async(vc, &rsnap.glob_v[i][..glob_bytes])?;
                rs.gpu.htod_async(ks, &rsnap.glob_ks[i][..sc_bytes])?;
                rs.gpu.htod_async(vs, &rsnap.glob_vs[i][..sc_bytes])?;
            }
        }
        if let Some(df) = &mut self.dflash {
            if !snap.df_k.is_empty() {
                df.restore_kv(&self.ranks[0].gpu, &snap.df_k, &snap.df_v, prefix_len, slot)?;
            }
        }
        for rs in &self.ranks {
            rs.gpu.sync()?;
        }
        if slot == 0 {
            self.pos = prefix_len;
            self.pp_synced = 0;
            self.spec_committed_block_start = None;
        }
        Ok(())
    }
}
