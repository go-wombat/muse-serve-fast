//! Per-rank forward step, TP=2 AllReduce/RMSNorm fusion, and CUDA-graphed chunk execution.

use super::*;

impl MgxEngine {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_tp_projection(
        rs: &RankState,
        mat: &QuantMatrix,
        m: usize,
        ex: Option<&Tp2Exchange>,
        mode: u8,
        sync_slot: usize,
        flag_val: u32,
        allow_rx_dma: bool,
    ) -> Result<Projection> {
        let ping = sync_slot & 1;
        let mat_n = mat.n();
        // Q6_0 mode (mode == 6): coalesced 128B WC publish + adaptive side-stream H2D DMA receive!
        // Empirically optimal on dual 5060 Ti (PCIe 4.0 x16 + PCIe 3.0 x4):
        //   - M >= 64: Rank 1 DMA on BOTH attn & mlp (-26.3 ms on pp=512, -2.5 ms on M=64!)
        //   - M == 16: Rank 1 BOTH + Rank 0 mlp (RX=2 -> 23.84 ms)
        //   - M == 32: Rank 1 attn only (RX=0 -> 27.12 ms)
        if let Some(ex) = ex.filter(|_| m >= 16 && mode == 6 && mat_n % 64 == 0) {
            let rcfg = RuntimeConfig::global();
            let rx_override = rcfg.q6_rx_dma;
            let rx_mode: u8 = if rx_override >= 0 {
                rx_override as u8
            } else if m >= 48 {
                1
            } else if m == 16 {
                2
            } else {
                0
            };
            let fused_mode = rcfg.q6_fused;
            let len = (m * mat_n * 13) / 16; // lo(1/2) + hi(1/4) + sc(1/16) = 13/16
            let want_rx = len <= rs.s.part_o.bytes
                && match rx_mode {
                    0 => rs.w.rank == 1 && ping == 0 && (m == 16 || m == 32),
                    1 => rs.w.rank == 1,
                    2 => rs.w.rank == 1 || (rs.w.rank == 0 && ping == 1 && allow_rx_dma),
                    3 => rs.w.rank == 1 || (rs.w.rank == 0 && allow_rx_dma),
                    4 => rs.w.rank == 1 && ping == 1,
                    5 => false,
                    _ => rs.w.rank == 1,
                };
            let mut rx_done = None;
            if want_rx {
                if let Some((start, done)) = rs.attn_rx {
                    let (src_off, peer_flag) = if rs.w.rank == 1 {
                        (
                            crate::handoff::OFF_BUF_G0_TO_G1 + ping * crate::handoff::SLOT_BYTES,
                            ex.flag_g0_to_g1(sync_slot * 4),
                        )
                    } else {
                        (
                            crate::handoff::OFF_BUF_G1_TO_G0 + ping * crate::handoff::SLOT_BYTES,
                            ex.flag_g1_to_g0(sync_slot * 4),
                        )
                    };
                    let src = ex.payload_buf.host_ptr().wrapping_add(src_off);
                    rs.gpu.record(start, false)?;
                    rs.gpu.wait_event(start, true)?;
                    rs.gpu.wait_value_side(peer_flag, flag_val)?;
                    rs.gpu.htod_ptr_side(rs.s.part_o.ptr, src, len)?;
                    rs.gpu.record(done, true)?;
                    rx_done = Some(done);
                }
            }
            let can_fuse_q6 = (m == 16 || m == 32)
                && matches!(mat, QuantMatrix::Nvfp4(_))
                && (fused_mode == 1 || (fused_mode == 2 && !(rs.w.rank == 1 && ping == 0)));
            if can_fuse_q6 {
                let nv = mat.as_nvfp4();
                let buf = if rs.w.rank == 0 { ex.buf_g0_to_g1(ping) } else { ex.buf_g1_to_g0(ping) };
                let lo_bytes = (m * mat_n) / 2;
                let hi_bytes = (m * mat_n) / 4;
                let kern = if m == 16 {
                    rs.k.gemm_nvfp4_mma_m16_bn64_q6
                } else {
                    rs.k.gemm_nvfp4_mma_m32_bn64_q6
                };
                rs.gpu.launch(
                    kern,
                    ((nv.n / 64) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(nv.w_u8.ptr),
                        Arg::P(nv.w_sf_tm.ptr),
                        Arg::P(nv.tile_gscale.ptr),
                        Arg::P(rs.s.x_u8.ptr),
                        Arg::P(rs.s.x_sf.ptr),
                        Arg::P(rs.s.partial_h.ptr),
                        Arg::I(m as i32),
                        Arg::I(nv.n as i32),
                        Arg::I(nv.k as i32),
                        Arg::P(buf),
                        Arg::P(buf + lo_bytes as u64),
                        Arg::P(buf + (lo_bytes + hi_bytes) as u64),
                    ],
                )?;
                return Ok(match rx_done {
                    Some(done) => Projection::PublishedAndReceiving(done),
                    None => Projection::Published(0),
                });
            }
            if let Some(done) = rx_done {
                Self::launch_linear(rs, mat, rs.s.partial_h.ptr, m)?;
                return Ok(Projection::Receiving(done));
            }
        }
        if let Some(ex) = ex.filter(|_| (m == 16 || m == 32) && mode == 2 && mat_n % 64 == 0 && !mat.is_gguf()) {
            let bytes = m * mat_n;
            // Contiguous qs + sc layout enables single-DMA H2D side-stream receive on both attn & MLP!
            let sc_offset = bytes;
            if ping == 0 && rs.w.rank == 1 {
                if let Some((start, done)) = rs.attn_rx {
                    let src = ex
                        .payload_buf
                        .host_ptr()
                        .wrapping_add(crate::handoff::OFF_BUF_G0_TO_G1);
                    let len = bytes + bytes / 16;
                    debug_assert!(len <= rs.s.part_o.bytes);
                    rs.gpu.record(start, false)?;
                    rs.gpu.wait_event(start, true)?;
                    rs.gpu.wait_value_side(ex.flag_g0_to_g1(sync_slot * 4), flag_val)?;
                    rs.gpu.htod_ptr_side(rs.s.part_o.ptr, src, len)?;
                    rs.gpu.record(done, true)?;
                    Self::launch_linear(rs, mat, rs.s.partial_h.ptr, m)?;
                    return Ok(Projection::Receiving(done));
                }
            }
            let rx_mode: u8 = RuntimeConfig::global().rx_dma;
            let want_rx = match rx_mode {
                0 => false,
                1 => rs.w.rank == 0 && ping == 1 && allow_rx_dma,
                2 => rs.w.rank == 0 && allow_rx_dma,
                _ => false,
            };
            let mut rx_done = None;
            if want_rx {
                if let Some((start, done)) = rs.attn_rx {
                    let src = ex
                        .payload_buf
                        .host_ptr()
                        .wrapping_add(crate::handoff::OFF_BUF_G1_TO_G0 + ping * crate::handoff::SLOT_BYTES);
                    let peer_flag = ex.flag_g1_to_g0(sync_slot * 4);
                    let len = bytes + bytes / 16;
                    debug_assert!(len <= rs.s.part_o.bytes);
                    rs.gpu.record(start, false)?;
                    rs.gpu.wait_event(start, true)?;
                    rs.gpu.wait_value_side(peer_flag, flag_val)?;
                    rs.gpu.htod_ptr_side(rs.s.part_o.ptr, src, len)?;
                    rs.gpu.record(done, true)?;
                    rx_done = Some(done);
                }
            }
            let buf = if rs.w.rank == 0 { ex.buf_g0_to_g1(ping) } else { ex.buf_g1_to_g0(ping) };
            match mat {
                QuantMatrix::Nvfp4(nv) => {
                    let kern = if m == 16 {
                        rs.k.gemm_nvfp4_mma_m16_bn64_q8
                    } else {
                        rs.k.gemm_nvfp4_mma_m32_bn64_q8
                    };
                    rs.gpu.launch(
                        kern,
                        ((nv.n / 64) as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(nv.w_u8.ptr),
                            Arg::P(nv.w_sf_tm.ptr),
                            Arg::P(nv.tile_gscale.ptr),
                            Arg::P(rs.s.x_u8.ptr),
                            Arg::P(rs.s.x_sf.ptr),
                            Arg::P(rs.s.partial_h.ptr),
                            Arg::I(m as i32),
                            Arg::I(nv.n as i32),
                            Arg::I(nv.k as i32),
                            Arg::P(buf),
                            Arg::P(buf + sc_offset as u64),
                        ],
                    )?;
                }
                QuantMatrix::Gguf(_) => {
                    unreachable!("GGML handled by local launch_linear path")
                }
                QuantMatrix::Fq4(fq) => {
                    let kern = if m == 16 {
                        rs.k.gemm_fq4_i8_mma_bn64_q8
                    } else {
                        rs.k.gemm_fq4_i8_mma_prefill_q8
                    };
                    rs.gpu.launch(
                        kern,
                        ((fq.n / 64) as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(fq.qw.ptr),
                            Arg::P(fq.sc_off_gm.ptr),
                            Arg::P(rs.s.xq.ptr),
                            Arg::P(rs.s.x_scale.ptr),
                            Arg::P(rs.s.x_gsum.ptr),
                            Arg::P(rs.s.partial_h.ptr),
                            Arg::I(m as i32),
                            Arg::I(fq.n as i32),
                            Arg::I(fq.k as i32),
                            Arg::P(buf),
                            Arg::P(buf + sc_offset as u64),
                        ],
                    )?;
                }
            }
            return Ok(match rx_done {
                Some(done) => Projection::PublishedAndReceiving(done),
                None => Projection::Published(sc_offset),
            });
        }
        Self::launch_linear(rs, mat, rs.s.partial_h.ptr, m)?;
        Ok(Projection::Local)
    }

    pub(super) fn launch_linear(rs: &RankState, mat: &QuantMatrix, out_ptr: u64, m: usize) -> Result<()> {
        match mat {
            QuantMatrix::Fq4(fq) => Self::launch_fq4_linear_from(
                rs,
                fq,
                rs.s.xq.ptr,
                rs.s.x_scale.ptr,
                rs.s.x_gsum.ptr,
                out_ptr,
                m,
            ),
            QuantMatrix::Nvfp4(nv) => Self::launch_nvfp4_linear_from(
                rs,
                nv,
                rs.s.x_u8.ptr,
                rs.s.x_sf.ptr,
                rs.s.x_bf16.ptr,
                out_ptr,
                m,
                true,
            ),
            QuantMatrix::Gguf(gm) => Self::launch_gguf_linear_from(
                rs,
                gm,
                rs.s.x_bf16.ptr,
                out_ptr,
                m,
            ),
        }
    }

    pub(super) fn launch_linear_pp(rs: &RankState, mat: &QuantMatrix, use_sub: bool, out_ptr: u64, m: usize) -> Result<()> {
        match mat {
            QuantMatrix::Fq4(fq) => {
                if use_sub {
                    Self::launch_fq4_linear_from(
                        rs,
                        fq,
                        rs.s.xq_sub.ptr,
                        rs.s.x_scale_sub.ptr,
                        rs.s.x_gsum_sub.ptr,
                        out_ptr,
                        m,
                    )
                } else {
                    Self::launch_fq4_linear_from(
                        rs,
                        fq,
                        rs.s.xq.ptr,
                        rs.s.x_scale.ptr,
                        rs.s.x_gsum.ptr,
                        out_ptr,
                        m,
                    )
                }
            }
            QuantMatrix::Nvfp4(nv) => {
                let (u_ptr, s_ptr) = if use_sub {
                    (rs.s.x_u8_sub.ptr, rs.s.x_sf_sub.ptr)
                } else {
                    (rs.s.x_u8.ptr, rs.s.x_sf.ptr)
                };
                // In PP=2 layers always use W4A4 MMA (even if tail micro-batch m <= 4) so x_bf16 is not needed!
                Self::launch_nvfp4_linear_from(rs, nv, u_ptr, s_ptr, 0, out_ptr, m, false)
            }
            QuantMatrix::Gguf(gm) => {
                let x_ptr = if use_sub { rs.s.x_bf16_sub.ptr } else { rs.s.x_bf16.ptr };
                Self::launch_gguf_linear_from(rs, gm, x_ptr, out_ptr, m)
            }
        }
    }

    fn launch_gguf_linear_from(
        rs: &RankState,
        mat: &GgufMatrix,
        x_bf16_ptr: u64,
        out_ptr: u64,
        m: usize,
    ) -> Result<()> {
        let y_stride = mat.n as i32;
        let cublas_m = RuntimeConfig::global().ggml_cublas_m;
        for seg in &mat.segs {
            let ks = rs.k.ggml_lin.get(&seg.ggml_type)
                .ok_or_else(|| anyhow::anyhow!("unsupported GGML type {}", seg.ggml_type))?;
            if m <= 4 {
                let grid = ((seg.n as u32).div_ceil(8), m as u32, 1);
                rs.gpu.launch(
                    ks.gemv,
                    grid,
                    128,
                    0,
                    &[
                        Arg::P(seg.data.ptr),
                        Arg::P(x_bf16_ptr),
                        Arg::P(out_ptr),
                        Arg::I(seg.n as i32),
                        Arg::I(seg.k as i32),
                        Arg::I(y_stride),
                        Arg::I(seg.row_off as i32),
                    ],
                )?;
            } else if m >= cublas_m {
                // L2-resident chunked dequant (<= 13.6 MB per chunk inside 32 MB L2!) + cuBLAS BF16 TC!
                let nb = seg.k / 256;
                let row_bytes = nb * crate::weights::ggml_sb256_bytes_rust(seg.ggml_type);
                let max_chunk_rows = ((1024 * 6656) / seg.k).clamp(128, 2048) & !127usize;
                let max_buf_rows = (rs.s.ggml_deq_bf16.bytes / (seg.k * 2)).max(128);
                let n_chunk = max_chunk_rows.min(max_buf_rows);
                let mut r0 = 0usize;
                while r0 < seg.n {
                    let n_cur = (seg.n - r0).min(n_chunk);
                    rs.gpu.launch(
                        ks.deq,
                        (n_cur as u32, nb as u32, 1),
                        32,
                        0,
                        &[
                            Arg::P(seg.data.ptr + (r0 * row_bytes) as u64),
                            Arg::P(rs.s.ggml_deq_bf16.ptr),
                            Arg::I(n_cur as i32),
                            Arg::I(seg.k as i32),
                        ],
                    )?;
                    rs.gpu.gemm_bf16_out(
                        x_bf16_ptr,
                        rs.s.ggml_deq_bf16.ptr,
                        out_ptr + ((seg.row_off + r0) * 2) as u64,
                        m,
                        seg.k,
                        n_cur,
                        mat.n,
                    )?;
                    r0 += n_cur;
                }
            } else if m <= 16 {
                let grid = ((seg.n as u32).div_ceil(16), (m as u32).div_ceil(16), 1);
                rs.gpu.launch(
                    ks.m16,
                    grid,
                    128,
                    0,
                    &[
                        Arg::P(seg.data.ptr),
                        Arg::P(x_bf16_ptr),
                        Arg::P(out_ptr),
                        Arg::I(m as i32),
                        Arg::I(seg.n as i32),
                        Arg::I(seg.k as i32),
                        Arg::I(y_stride),
                        Arg::I(seg.row_off as i32),
                    ],
                )?;
            } else {
                let grid = ((seg.n as u32).div_ceil(16), (m as u32).div_ceil(32), 1);
                rs.gpu.launch(
                    ks.m32,
                    grid,
                    128,
                    0,
                    &[
                        Arg::P(seg.data.ptr),
                        Arg::P(x_bf16_ptr),
                        Arg::P(out_ptr),
                        Arg::I(m as i32),
                        Arg::I(seg.n as i32),
                        Arg::I(seg.k as i32),
                        Arg::I(y_stride),
                        Arg::I(seg.row_off as i32),
                    ],
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_nvfp4_linear_from(
        rs: &RankState,
        mat: &crate::weights::Nvfp4Matrix,
        x_u8_ptr: u64,
        x_sf_ptr: u64,
        x_bf16_ptr: u64,
        out_ptr: u64,
        m: usize,
        allow_gemv: bool,
    ) -> Result<()> {
        if allow_gemv && m <= 4 {
            let grid = ((mat.n as u32).div_ceil(8), m as u32, 1);
            rs.gpu.launch(
                rs.k.gemv_nvfp4_bf16,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.w_u8.ptr),
                    Arg::P(mat.w_sf_tm.ptr),
                    Arg::P(mat.tile_gscale.ptr),
                    Arg::P(x_bf16_ptr),
                    Arg::P(out_ptr),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        } else if m <= 16 {
            let grid = ((mat.n as u32).div_ceil(64), (m as u32).div_ceil(16), 1);
            rs.gpu.launch(
                rs.k.gemm_nvfp4_mma_m16_bn64,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.w_u8.ptr),
                    Arg::P(mat.w_sf_tm.ptr),
                    Arg::P(mat.tile_gscale.ptr),
                    Arg::P(x_u8_ptr),
                    Arg::P(x_sf_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        } else if m <= 32 {
            let grid = ((mat.n as u32).div_ceil(64), (m as u32).div_ceil(32), 1);
            rs.gpu.launch(
                rs.k.gemm_nvfp4_mma_m32_bn64,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.w_u8.ptr),
                    Arg::P(mat.w_sf_tm.ptr),
                    Arg::P(mat.tile_gscale.ptr),
                    Arg::P(x_u8_ptr),
                    Arg::P(x_sf_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        } else {
            let grid = ((m as u32).div_ceil(64), (mat.n as u32).div_ceil(64), 1);
            rs.gpu.launch(
                rs.k.gemm_nvfp4_mma_m64_bn64,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.w_u8.ptr),
                    Arg::P(mat.w_sf_tm.ptr),
                    Arg::P(mat.tile_gscale.ptr),
                    Arg::P(x_u8_ptr),
                    Arg::P(x_sf_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_fq4_linear_from(
        rs: &RankState,
        mat: &crate::weights::Fq4Matrix,
        xq_ptr: u64,
        xsc_ptr: u64,
        xgs_ptr: u64,
        out_ptr: u64,
        m: usize,
    ) -> Result<()> {
        if m <= 4 {
            let grid = ((mat.n as u32).div_ceil(8), m as u32, 1);
            rs.gpu.launch(
                rs.k.gemv_fq4_i8,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.qw.ptr),
                    Arg::P(mat.sc_off.ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        } else if m <= 16 {
            // On dual 5060 Ti, Verify-16 also benefits from BN=64 on narrow projections.
            // Smaller batches keep the wide-MLP-only dispatch.
            // Wave-5D: m == 32 falls through to BM=32 BN=64 `gemm_fq4_i8_mma_prefill` (single weight read!)
            let (kern, bn, blk) = if m == 16 || mat.n >= 8192 {
                (rs.k.gemm_fq4_i8_mma_bn64, 64u32, 128u32)
            } else {
                (rs.k.gemm_fq4_i8_mma, 32u32, 128u32)
            };
            let grid = ((mat.n as u32).div_ceil(bn), (m as u32).div_ceil(16), 1);
            rs.gpu.launch(
                kern,
                grid,
                blk,
                0,
                &[
                    Arg::P(mat.qw.ptr),
                    Arg::P(mat.sc_off_gm.ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        } else if m >= 64 {
            let grid = ((m as u32).div_ceil(64), (mat.n as u32).div_ceil(64), 1);
            rs.gpu.launch(
                rs.k.gemm_fq4_i8_mma_prefill64,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.qw.ptr),
                    Arg::P(mat.sc_off_gm.ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        } else {
            let grid = ((mat.n as u32).div_ceil(64), (m as u32).div_ceil(32), 1);
            rs.gpu.launch(
                rs.k.gemm_fq4_i8_mma_prefill,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.qw.ptr),
                    Arg::P(mat.sc_off_gm.ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_rank_step(
        rs: &RankState,
        cfg: &MuseGlimmerConfig,
        ex: Option<&Tp2Exchange>,
        dflash: Option<&DFlash2Engine>,
        m: usize,
        n_splits: usize,
        compute_logits: bool,
        capture_taps: bool,
        tree_mode: bool,
        flag_val: u32,
        kv_slot: usize,
        batch2: bool,
    ) -> Result<()> {
        let h = cfg.hidden_size;
        let tp = rs.w.tp_size;
        let n_q = cfg.num_attention_heads / tp;
        let n_kv = cfg.num_key_value_heads / tp;
        let i_loc = cfg.intermediate_size / tp;
        let scale = cfg.attn_scale();
        let swa = cfg.sliding_window;
        // Wave-5C + Q6: MGX_TP2_Q6=1 (Q6_0 attn + Q8_0 overlapped MLP), 2 (Q6_0 both);
        // Default: Q6_0 (2) on NVFP4 (saves 1.3ms M=16 / 2.6ms M=32 with zero quality loss!),
        // Q8_0 (0) on INT4 (where 3-stage fused _q8 overlaps cleanly).
        let rcfg = RuntimeConfig::global();
        let default_q6: u8 = if rs.w.is_nvfp4 { 2 } else { 0 };
        let tp2_q6_mode: u8 = rcfg.tp2_q6_mode.unwrap_or(default_q6);
        let tp2_q4_mode: u8 = rcfg.tp2_q4_mode;
        let attn_wc_mode: u8 = if m < 4 {
            1
        } else if tp2_q6_mode >= 1 {
            6
        } else if tp2_q4_mode == 1 {
            4
        } else {
            2
        };
        let mlp_wc_mode: u8 = if m < 4 {
            1
        } else if tp2_q6_mode == 2 {
            6
        } else if tp2_q4_mode == 1 || tp2_q4_mode == 2 {
            4
        } else {
            2
        };
        let n_layers = cfg.num_hidden_layers;

        // 1. Parameter-free embedding RMSNorm + Layer 0 input_norm + quant
        let wkind = rs.w.kind;
        let bf16_ptr = if wkind == WeightKind::Nvfp4 && m <= 4 { rs.s.x_bf16.ptr } else { 0u64 };
        rs.gpu.launch(
            rs.k.embed_norm_bf16,
            (m as u32, 1, 1),
            256,
            0,
            &[Arg::P(rs.s.h.ptr), Arg::I(h as i32), Arg::F(cfg.rms_norm_eps)],
        )?;
        match wkind {
            WeightKind::Nvfp4 => {
                rs.gpu.launch(
                    rs.k.rmsnorm_quant_nvfp4,
                    (m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.h.ptr),
                        Arg::P(rs.w.layers[0].input_norm.ptr),
                        Arg::P(rs.s.x_u8.ptr),
                        Arg::P(rs.s.x_sf.ptr),
                        Arg::P(bf16_ptr),
                        Arg::I(h as i32),
                        Arg::F(cfg.rms_norm_eps),
                    ],
                )?;
            }
            WeightKind::Gguf => {
                rs.gpu.launch(
                    rs.k.rmsnorm_bf16,
                    (m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.h.ptr),
                        Arg::P(rs.w.layers[0].input_norm.ptr),
                        Arg::P(rs.s.x_bf16.ptr),
                        Arg::I(h as i32),
                        Arg::F(cfg.rms_norm_eps),
                    ],
                )?;
            }
            WeightKind::Fq4 => {
                rs.gpu.launch(
                    rs.k.rmsnorm_quant_i8_g256,
                    (m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.h.ptr),
                        Arg::P(rs.w.layers[0].input_norm.ptr),
                        Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.x_scale.ptr),
                        Arg::P(rs.s.x_gsum.ptr),
                        Arg::I(h as i32),
                        Arg::F(cfg.rms_norm_eps),
                    ],
                )?;
            }
        }

        let mut swa_idx = 0usize;
        let mut glob_idx = 0usize;

        let max_multi_lm = if rs.w.is_nvfp4 { 64usize } else { 32usize };
        let spec_commit = capture_taps
            && rs.w.rank == 0
            && (m == 16 || m == 32 || (rs.w.is_nvfp4 && (m == 48 || m == 64)))
            && dflash.is_some();

        for l in 0..n_layers {
            if capture_taps && rs.w.rank == 0 {
                if let Some(tap_idx) = DFLASH_TAPS.iter().position(|&tl| tl == l) {
                    rs.gpu.launch(
                        rs.k.capture_tap_bf16,
                        (((h / 8) as u32).div_ceil(256), m as u32, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.h.ptr),
                            Arg::P(rs.s.tap_buf.ptr),
                            Arg::I(h as i32),
                            Arg::I(tap_idx as i32),
                        ],
                    )?;
                    // Speculative Overlapped Context Commit!
                    // Right after tap 4 (layer 49), fire DFlash-2 fc + 5-layer K/V commit on GPU0 `side` stream
                    // IN PARALLEL with Target layers 49-51 + Target lm_head!
                    if tap_idx == DFLASH_TAPS.len() - 1 && spec_commit {
                        let df = dflash.unwrap();
                        rs.gpu.record(df.ev_taps_ready, false)?;
                        rs.gpu.wait_event(df.ev_taps_ready, true)?;
                        if batch2 {
                            // Overlap ALL B in {2,3,4} active slots' DFlash-2 commits behind Target L49-51 + lm_head!
                            let batch_n = m / 16;
                            for bi in 0..batch_n {
                                let tap_bi = rs.s.tap_buf.ptr + (bi * 16 * DFLASH_TAPS.len() * h * 2) as u64;
                                let pos_bi = rs.s.pos_dev_arr.ptr + (bi * 4) as u64;
                                let slot_bi = rs.s.pos_dev_arr.ptr + ((4 + bi) * 4) as u64;
                                df.enqueue_commit_context_side_dyn(&rs.gpu, tap_bi, pos_bi, slot_bi, 16)?;
                            }
                        } else {
                            df.enqueue_commit_context_side_slot(&rs.gpu, rs.s.tap_buf.ptr, rs.s.pos_dev.ptr, m, kv_slot)?;
                        }
                        rs.gpu.record(df.ev_ctx_done, true)?;
                    }
                }
            }
            let lw = &rs.w.layers[l];
            let is_sliding = cfg.is_sliding(l);
            let theta = cfg.rope_theta(l);

            // Fused QKV + Gate linear (reads quantized input prepared by layer l-1's fused TP2 epilogue!)
            Self::launch_linear(rs, &lw.qkvg, rs.s.qkvg.ptr, m)?;

            // QK-norm + RoPE (if sliding) + KV write
            let kv_slot_eff = if batch2 { 0 } else { kv_slot };
            let (kc_ptr, vc_ptr, ks_ptr, vs_ptr) = if is_sliding {
                let idx = swa_idx;
                swa_idx += 1;
                rs.kv.layer_ptrs(kv_slot_eff, true, idx)
            } else {
                let idx = glob_idx;
                glob_idx += 1;
                rs.kv.layer_ptrs(kv_slot_eff, false, idx)
            };

            let tree_off_ptr = if tree_mode { rs.s.tree_pos_off.ptr } else { 0u64 };
            let tree_mask_ptr = if tree_mode { rs.s.tree_mask.ptr } else { 0u64 };

            if batch2 {
                rs.gpu.launch(
                    rs.k.qk_norm_rope_kv_write_b2,
                    ((n_q + n_kv) as u32, m as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.qkvg.ptr),
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.pos_dev_arr.ptr),
                        Arg::P(tree_off_ptr),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(theta),
                        Arg::F(cfg.rms_norm_eps),
                        Arg::U64(rs.kv.swa_slot_bytes as u64),
                        Arg::U64(rs.kv.glob_slot_bytes as u64),
                        Arg::U64(rs.kv.sc_slot_elems as u64),
                    ],
                )?;
            } else {
                rs.gpu.launch(
                    rs.k.qk_norm_rope_kv_write,
                    ((n_q + n_kv) as u32, m as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.qkvg.ptr),
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.pos_dev.ptr),
                        Arg::P(tree_off_ptr),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(theta),
                        Arg::F(cfg.rms_norm_eps),
                    ],
                )?;
            }

            // Basalt Layer-51 prefill skip (0-ULP exact!): Layer 51 is NOT a DFlash tap (max tap = 49),
            // so once KV is written for all M tokens, tokens 0..M-2 are dead on prefill chunks (M > 32)!
            if l + 1 == n_layers && m > max_multi_lm {
                if !compute_logits {
                    break;
                }
                let last = m - 1;
                let q_dim = n_q * 128;
                let kv_dim = n_kv * 128;
                let qkvg_stride = 2 * q_dim + 2 * kv_dim;
                let q_rot_last = rs.s.q_rot.ptr + (last * q_dim * 2) as u64;
                let qkvg_last = rs.s.qkvg.ptr + (last * qkvg_stride * 2) as u64;
                let h_last = rs.s.h.ptr + (last * h * 2) as u64;
                let layer_splits = if is_sliding { n_splits.min(8) } else { n_splits };
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_stage1,
                    (n_kv as u32, 1, layer_splits as u32),
                    128,
                    0,
                    &[
                        Arg::P(q_rot_last),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(rs.s.pos_dev_arr.ptr),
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
                match wkind {
                    WeightKind::Nvfp4 => {
                        rs.gpu.launch(
                            rs.k.attn_merge_gate_quant_nvfp4,
                            (1, 1, 1),
                            512,
                            0,
                            &[
                                Arg::P(rs.s.part_o.ptr),
                                Arg::P(rs.s.part_ml.ptr),
                                Arg::P(qkvg_last),
                                Arg::P(rs.s.x_u8.ptr),
                                Arg::P(rs.s.x_sf.ptr),
                                Arg::P(0),
                                Arg::I(n_q as i32),
                                Arg::I(n_kv as i32),
                                Arg::I(layer_splits as i32),
                            ],
                        )?;
                        Self::launch_nvfp4_linear_from(
                            rs, lw.o_proj.as_nvfp4(), rs.s.x_u8.ptr, rs.s.x_sf.ptr, 0, rs.s.partial_h.ptr, 1, false,
                        )?;
                    }
                    WeightKind::Gguf => {
                        rs.gpu.launch(
                            rs.k.attn_merge_gate_bf16,
                            (1, 1, 1),
                            512,
                            0,
                            &[
                                Arg::P(rs.s.part_o.ptr),
                                Arg::P(rs.s.part_ml.ptr),
                                Arg::P(qkvg_last),
                                Arg::P(rs.s.x_bf16.ptr),
                                Arg::I(n_q as i32),
                                Arg::I(n_kv as i32),
                                Arg::I(layer_splits as i32),
                            ],
                        )?;
                        Self::launch_linear(rs, &lw.o_proj, rs.s.partial_h.ptr, 1)?;
                    }
                    WeightKind::Fq4 => {
                        rs.gpu.launch(
                            rs.k.attn_merge_gate_quant_i8_g256,
                            (1, 1, 1),
                            512,
                            0,
                            &[
                                Arg::P(rs.s.part_o.ptr),
                                Arg::P(rs.s.part_ml.ptr),
                                Arg::P(qkvg_last),
                                Arg::P(rs.s.xq.ptr),
                                Arg::P(rs.s.x_scale.ptr),
                                Arg::P(rs.s.x_gsum.ptr),
                                Arg::I(n_q as i32),
                                Arg::I(n_kv as i32),
                                Arg::I(layer_splits as i32),
                            ],
                        )?;
                        Self::launch_linear(rs, &lw.o_proj, rs.s.partial_h.ptr, 1)?;
                    }
                }
                Self::tp2_allreduce_postnorm_fused_at(
                    rs, ex, h_last, lw.post_attn_norm.ptr, lw.pre_ffn_norm.ptr,
                    1, h, cfg.post_norm_eps, cfg.rms_norm_eps, l * 2, flag_val, 1, Projection::Local, false,
                )?;
                match wkind {
                    WeightKind::Nvfp4 => {
                        Self::launch_nvfp4_linear_from(
                            rs, lw.mlp_gu.as_nvfp4(), rs.s.x_u8.ptr, rs.s.x_sf.ptr, 0, rs.s.mlp_gu.ptr, 1, false,
                        )?;
                        rs.gpu.launch(
                            rs.k.swiglu_quant_nvfp4,
                            (1, 1, 1),
                            512,
                            0,
                            &[
                                Arg::P(rs.s.mlp_gu.ptr),
                                Arg::P(rs.s.x_u8.ptr),
                                Arg::P(rs.s.x_sf.ptr),
                                Arg::P(0),
                                Arg::I(i_loc as i32),
                            ],
                        )?;
                        Self::launch_nvfp4_linear_from(
                            rs, lw.mlp_dn.as_nvfp4(), rs.s.x_u8.ptr, rs.s.x_sf.ptr, 0, rs.s.partial_h.ptr, 1, false,
                        )?;
                    }
                    WeightKind::Gguf => {
                        Self::launch_linear(rs, &lw.mlp_gu, rs.s.mlp_gu.ptr, 1)?;
                        rs.gpu.launch(
                            rs.k.swiglu_bf16,
                            (1, 1, 1),
                            512,
                            0,
                            &[Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.x_bf16.ptr), Arg::I(i_loc as i32)],
                        )?;
                        Self::launch_linear(rs, &lw.mlp_dn, rs.s.partial_h.ptr, 1)?;
                    }
                    WeightKind::Fq4 => {
                        Self::launch_linear(rs, &lw.mlp_gu, rs.s.mlp_gu.ptr, 1)?;
                        rs.gpu.launch(
                            rs.k.swiglu_quant_i8_g256,
                            (1, 1, 1),
                            512,
                            0,
                            &[
                                Arg::P(rs.s.mlp_gu.ptr),
                                Arg::P(rs.s.xq.ptr),
                                Arg::P(rs.s.x_scale.ptr),
                                Arg::P(rs.s.x_gsum.ptr),
                                Arg::I(i_loc as i32),
                            ],
                        )?;
                        Self::launch_linear(rs, &lw.mlp_dn, rs.s.partial_h.ptr, 1)?;
                    }
                }
                Self::tp2_allreduce_postnorm_fused_at(
                    rs, ex, h_last, lw.post_ffn_norm.ptr, rs.w.final_norm.ptr,
                    1, h, cfg.post_norm_eps, cfg.rms_norm_eps, l * 2 + 1, flag_val, 1, Projection::Local, false,
                )?;
                break;
            }

            // Grouped-Head (G=16) SM86 Tensor Core Attention + Fused Merge/Gate/Quant!
            // Wave-8: 4-token-per-CTA `attn_gqa16_tc_tree4` cuts KV reads 4x vs stage1 (2x vs prefill2)!
            let layer_splits = if is_sliding { n_splits.min(8) } else { n_splits };
            let use_tree4 = RuntimeConfig::global().attn_tree4;
            if batch2 {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_tree4_b2,
                    (n_kv as u32, (m as u32).div_ceil(4), layer_splits as u32),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(rs.s.pos_dev_arr.ptr),
                        Arg::P(tree_off_ptr),
                        Arg::P(tree_mask_ptr),
                        Arg::I(m as i32),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                        Arg::U64(rs.kv.swa_slot_bytes as u64),
                        Arg::U64(rs.kv.glob_slot_bytes as u64),
                        Arg::U64(rs.kv.sc_slot_elems as u64),
                    ],
                )?;
            } else if use_tree4 && m >= 16 {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_tree4,
                    (n_kv as u32, (m as u32).div_ceil(4), layer_splits as u32),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(rs.s.pos_dev.ptr),
                        Arg::P(tree_off_ptr),
                        Arg::P(tree_mask_ptr),
                        Arg::I(m as i32),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                    ],
                )?;
            } else if m >= 32 && layer_splits == 1 && !tree_mode {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_prefill2,
                    (n_kv as u32, (m as u32).div_ceil(2), 1),
                    64,
                    0,
                    &[
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(rs.s.pos_dev.ptr),
                        Arg::I(m as i32),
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
                    (n_kv as u32, m as u32, layer_splits as u32),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(rs.s.pos_dev.ptr),
                        Arg::P(tree_off_ptr),
                        Arg::P(tree_mask_ptr),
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
                        (m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.part_o.ptr),
                            Arg::P(rs.s.part_ml.ptr),
                            Arg::P(rs.s.qkvg.ptr),
                            Arg::P(rs.s.x_u8.ptr),
                            Arg::P(rs.s.x_sf.ptr),
                            Arg::P(bf16_ptr),
                            Arg::I(n_q as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(layer_splits as i32),
                        ],
                    )?;
                }
                WeightKind::Gguf => {
                    rs.gpu.launch(
                        rs.k.attn_merge_gate_bf16,
                        (m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.part_o.ptr),
                            Arg::P(rs.s.part_ml.ptr),
                            Arg::P(rs.s.qkvg.ptr),
                            Arg::P(rs.s.x_bf16.ptr),
                            Arg::I(n_q as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(layer_splits as i32),
                        ],
                    )?;
                }
                WeightKind::Fq4 => {
                    rs.gpu.launch(
                        rs.k.attn_merge_gate_quant_i8_g256,
                        (m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.part_o.ptr),
                            Arg::P(rs.s.part_ml.ptr),
                            Arg::P(rs.s.qkvg.ptr),
                            Arg::P(rs.s.xq.ptr),
                            Arg::P(rs.s.x_scale.ptr),
                            Arg::P(rs.s.x_gsum.ptr),
                            Arg::I(n_q as i32),
                            Arg::I(n_kv as i32),
                            Arg::I(layer_splits as i32),
                        ],
                    )?;
                }
            }

            // Row-parallel o_proj -> Fused AllReduce + PostAttnNorm + Residual + PreFFNNorm + Quant!
            let allow_rx_dma = !(spec_commit && l >= DFLASH_TAPS[DFLASH_TAPS.len() - 1]);
            let output = Self::launch_tp_projection(rs, &lw.o_proj, m, ex, attn_wc_mode, l * 2, flag_val, allow_rx_dma)?;
            Self::tp2_allreduce_postnorm_fused(
                rs,
                ex,
                lw.post_attn_norm.ptr,
                lw.pre_ffn_norm.ptr,
                m,
                h,
                cfg.post_norm_eps,
                cfg.rms_norm_eps,
                l * 2,
                flag_val,
                attn_wc_mode,
                output,
                false,
            )?;

            // Fused MLP gate+up -> SwiGLU + quant -> row-parallel down_proj
            Self::launch_linear(rs, &lw.mlp_gu, rs.s.mlp_gu.ptr, m)?;
            match wkind {
                WeightKind::Nvfp4 => {
                    rs.gpu.launch(
                        rs.k.swiglu_quant_nvfp4,
                        (m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.mlp_gu.ptr),
                            Arg::P(rs.s.x_u8.ptr),
                            Arg::P(rs.s.x_sf.ptr),
                            Arg::P(bf16_ptr),
                            Arg::I(i_loc as i32),
                        ],
                    )?;
                }
                WeightKind::Gguf => {
                    rs.gpu.launch(
                        rs.k.swiglu_bf16,
                        (m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.mlp_gu.ptr),
                            Arg::P(rs.s.x_bf16.ptr),
                            Arg::I(i_loc as i32),
                        ],
                    )?;
                }
                WeightKind::Fq4 => {
                    rs.gpu.launch(
                        rs.k.swiglu_quant_i8_g256,
                        (m as u32, 1, 1),
                        512,
                        0,
                        &[
                            Arg::P(rs.s.mlp_gu.ptr),
                            Arg::P(rs.s.xq.ptr),
                            Arg::P(rs.s.x_scale.ptr),
                            Arg::P(rs.s.x_gsum.ptr),
                            Arg::I(i_loc as i32),
                        ],
                    )?;
                }
            }
            let output = Self::launch_tp_projection(rs, &lw.mlp_dn, m, ex, mlp_wc_mode, l * 2 + 1, flag_val, allow_rx_dma)?;

            // Fused AllReduce + PostFFNNorm + Residual + NEXT Layer input_norm (or final_norm!) + INT8 Quant!
            let (next_norm_ptr, quant_last_only) = if l + 1 < n_layers {
                (rs.w.layers[l + 1].input_norm.ptr, false)
            } else if compute_logits {
                (rs.w.final_norm.ptr, m > max_multi_lm)
            } else {
                (0u64, false)
            };
            Self::tp2_allreduce_postnorm_fused(
                rs,
                ex,
                lw.post_ffn_norm.ptr,
                next_norm_ptr,
                m,
                h,
                cfg.post_norm_eps,
                cfg.rms_norm_eps,
                l * 2 + 1,
                flag_val,
                mlp_wc_mode,
                output,
                quant_last_only,
            )?;
        }

        if compute_logits {
            // final_norm + INT8 quant was ALREADY fused into layer 51's epilogue!
            let lm_m = if m <= max_multi_lm { m } else { 1 };
            let out_val_ptr = if rs.w.rank == 1 {
                ex.unwrap().topk_val_g1()
            } else {
                rs.s.tk_val.ptr
            };
            let out_id_ptr = if rs.w.rank == 1 {
                ex.unwrap().topk_id_g1()
            } else {
                rs.s.tk_id.ptr
            };

            if let QuantMatrix::Gguf(gm) = &rs.w.lm_head {
                let seg = &gm.segs[0];
                let ks = rs.k.ggml_lm.get(&seg.ggml_type)
                    .ok_or_else(|| anyhow::anyhow!("unsupported GGML lm_head type {}", seg.ggml_type))?;
                if lm_m <= 4 {
                    rs.gpu.launch(
                        ks.f32_gemv,
                        ((seg.n as u32).div_ceil(8), lm_m as u32, 1),
                        128,
                        0,
                        &[
                            Arg::P(seg.data.ptr),
                            Arg::P(rs.s.x_bf16.ptr),
                            Arg::P(rs.s.logits.ptr),
                            Arg::I(seg.n as i32),
                            Arg::I(seg.k as i32),
                            Arg::F(cfg.output_multiplier),
                            Arg::F(cfg.final_logit_softcapping),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.topk64_stage1,
                        (64, lm_m as u32, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.logits.ptr),
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::I(seg.n as i32),
                            Arg::I(rs.w.vocab_offset as i32),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.topk64_stage2,
                        (lm_m as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::P(out_val_ptr),
                            Arg::P(out_id_ptr),
                            Arg::I(64 * 16),
                            Arg::I(TOPK_EXCHANGE as i32),
                        ],
                    )?;
                } else {
                    let lm_ctas = rs.gpu.lm_head_ctas();
                    let kern = if lm_m > 16 { ks.m32_topk } else { ks.m16_topk };
                    rs.gpu.launch(
                        kern,
                        (lm_ctas as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(seg.data.ptr),
                            Arg::P(rs.s.x_bf16.ptr),
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::I(lm_m as i32),
                            Arg::I(seg.n as i32),
                            Arg::I(seg.k as i32),
                            Arg::I(rs.w.vocab_offset as i32),
                            Arg::F(cfg.output_multiplier),
                            Arg::F(cfg.final_logit_softcapping),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.topk64_stage2,
                        (lm_m as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::P(out_val_ptr),
                            Arg::P(out_id_ptr),
                            Arg::I((lm_ctas * 4) as i32),
                            Arg::I(TOPK_EXCHANGE as i32),
                        ],
                    )?;
                }
            } else if let QuantMatrix::Nvfp4(nv) = &rs.w.lm_head {
                if lm_m <= 4 {
                    rs.gpu.launch(
                        rs.k.lm_head_nvfp4_f32,
                        ((nv.n as u32).div_ceil(8), lm_m as u32, 1),
                        128,
                        0,
                        &[
                            Arg::P(nv.w_u8.ptr),
                            Arg::P(nv.w_sf_tm.ptr),
                            Arg::P(nv.tile_gscale.ptr),
                            Arg::P(rs.s.x_bf16.ptr),
                            Arg::P(rs.s.logits.ptr),
                            Arg::I(nv.n as i32),
                            Arg::I(nv.k as i32),
                            Arg::F(cfg.output_multiplier),
                            Arg::F(cfg.final_logit_softcapping),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.topk64_stage1,
                        (64, lm_m as u32, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.logits.ptr),
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::I(nv.n as i32),
                            Arg::I(rs.w.vocab_offset as i32),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.topk64_stage2,
                        (lm_m as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::P(out_val_ptr),
                            Arg::P(out_id_ptr),
                            Arg::I(64 * 16),
                            Arg::I(TOPK_EXCHANGE as i32),
                        ],
                    )?;
                } else if lm_m <= 16 && rs.w.q2_head.is_some() {
                    let q2 = rs.w.q2_head.as_ref().unwrap();
                    // Basalt 2-Bit Q2 Proxy Screen (single 190 MB weight pass for M<=16!) + 100% Exact NVFP4 Top-128 Rescore!
                    // (For M=32, native Blackwell 760 TOPS sm_120a W4A4 MMA is faster: 0.91 ms vs 1.27 ms SM86 INT8 TC!)
                    rs.gpu.launch(
                        rs.k.q2_prep_nvfp4_to_i8_gsum32,
                        (lm_m as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.x_u8.ptr),
                            Arg::P(rs.s.x_sf.ptr),
                            Arg::P(rs.s.xq.ptr),
                            Arg::P(rs.s.q2_gsum32.ptr),
                            Arg::I(q2.k as i32),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.lm_head_q2_screen_i8_mma,
                        (Q2_SCREEN_CTAS as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(q2.data.ptr),
                            Arg::P(q2.scale.ptr),
                            Arg::P(rs.s.xq.ptr),
                            Arg::P(rs.s.q2_gsum32.ptr),
                            Arg::P(rs.s.q2_cand_val.ptr),
                            Arg::P(rs.s.q2_cand_id.ptr),
                            Arg::I(lm_m as i32),
                            Arg::I(q2.n as i32),
                            Arg::I(q2.k as i32),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.lm_head_nvfp4_rescore_top128,
                        (lm_m as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(nv.w_u8.ptr),
                            Arg::P(nv.w_sf_tm.ptr),
                            Arg::P(nv.tile_gscale.ptr),
                            Arg::P(rs.s.x_u8.ptr),
                            Arg::P(rs.s.x_sf.ptr),
                            Arg::P(rs.s.q2_cand_val.ptr),
                            Arg::P(rs.s.q2_cand_id.ptr),
                            Arg::P(out_val_ptr),
                            Arg::P(out_id_ptr),
                            Arg::I((Q2_SCREEN_CTAS * 2) as i32),
                            Arg::I(nv.n as i32),
                            Arg::I(nv.k as i32),
                            Arg::I(rs.w.vocab_offset as i32),
                            Arg::I(TOPK_EXCHANGE as i32),
                            Arg::F(cfg.output_multiplier),
                            Arg::F(cfg.final_logit_softcapping),
                        ],
                    )?;
                } else {
                    let lm_ctas = rs.gpu.lm_head_ctas();
                    let kern = if lm_m > 32 {
                        rs.k.lm_head_nvfp4_mma_bm64_bn64_topk
                    } else if lm_m > 16 {
                        rs.k.lm_head_nvfp4_mma_bm32_bn64_topk
                    } else {
                        rs.k.lm_head_nvfp4_mma_bn64_topk
                    };
                    rs.gpu.launch(
                        kern,
                        (lm_ctas as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(nv.w_u8.ptr),
                            Arg::P(nv.w_sf_tm.ptr),
                            Arg::P(nv.tile_gscale.ptr),
                            Arg::P(rs.s.x_u8.ptr),
                            Arg::P(rs.s.x_sf.ptr),
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::I(lm_m as i32),
                            Arg::I(nv.n as i32),
                            Arg::I(nv.k as i32),
                            Arg::I(rs.w.vocab_offset as i32),
                            Arg::F(cfg.output_multiplier),
                            Arg::F(cfg.final_logit_softcapping),
                        ],
                    )?;
                    rs.gpu.launch(
                        rs.k.topk64_stage2,
                        (lm_m as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.tk_part_val.ptr),
                            Arg::P(rs.s.tk_part_id.ptr),
                            Arg::P(out_val_ptr),
                            Arg::P(out_id_ptr),
                            Arg::I((lm_ctas * 4) as i32),
                            Arg::I(TOPK_EXCHANGE as i32),
                        ],
                    )?;
                }
            } else if let Some(q2) = &rs.w.q2_head {
                let lm_fq = rs.w.lm_head.as_fq4();
                // Basalt 2-Bit Q2 Proxy Screen (m16n8k32.u8.s8) + 100% Exact FRAC_Q4_G256 Top-128 Rescore!
                rs.gpu.launch(
                    rs.k.q2_prep_x_gsum32,
                    (lm_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.q2_gsum32.ptr),
                        Arg::I(q2.k as i32),
                    ],
                )?;
                for chunk_off in (0..lm_m).step_by(16) {
                    let cm = (lm_m - chunk_off).min(16);
                    rs.gpu.launch(
                        rs.k.lm_head_q2_screen_i8_mma,
                        (Q2_SCREEN_CTAS as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(q2.data.ptr),
                            Arg::P(q2.scale.ptr),
                            Arg::P(rs.s.xq.ptr + (chunk_off * q2.k) as u64),
                            Arg::P(rs.s.q2_gsum32.ptr + (chunk_off * (q2.k / 32) * 4) as u64),
                            Arg::P(rs.s.q2_cand_val.ptr + (chunk_off * Q2_SCREEN_CTAS * 2 * 4) as u64),
                            Arg::P(rs.s.q2_cand_id.ptr + (chunk_off * Q2_SCREEN_CTAS * 2 * 4) as u64),
                            Arg::I(cm as i32),
                            Arg::I(q2.n as i32),
                            Arg::I(q2.k as i32),
                        ],
                    )?;
                }
                rs.gpu.launch(
                    rs.k.lm_head_fq4_rescore_top128,
                    (lm_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(lm_fq.qw.ptr),
                        Arg::P(lm_fq.sc_off.ptr),
                        Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.x_scale.ptr),
                        Arg::P(rs.s.x_gsum.ptr),
                        Arg::P(rs.s.q2_cand_val.ptr),
                        Arg::P(rs.s.q2_cand_id.ptr),
                        Arg::P(out_val_ptr),
                        Arg::P(out_id_ptr),
                        Arg::I((Q2_SCREEN_CTAS * 2) as i32),
                        Arg::I(lm_fq.k as i32),
                        Arg::I(rs.w.vocab_offset as i32),
                        Arg::I(TOPK_EXCHANGE as i32),
                        Arg::F(cfg.output_multiplier),
                        Arg::F(cfg.final_logit_softcapping),
                    ],
                )?;
            } else if lm_m <= 4 {
                let lm_fq = rs.w.lm_head.as_fq4();
                rs.gpu.launch(
                    rs.k.lm_head_fq4_i8_f32,
                    ((lm_fq.n as u32).div_ceil(8), lm_m as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(lm_fq.qw.ptr),
                        Arg::P(lm_fq.sc_off.ptr),
                        Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.x_scale.ptr),
                        Arg::P(rs.s.x_gsum.ptr),
                        Arg::P(rs.s.logits.ptr),
                        Arg::I(lm_fq.n as i32),
                        Arg::I(lm_fq.k as i32),
                        Arg::F(cfg.output_multiplier),
                        Arg::F(cfg.final_logit_softcapping),
                    ],
                )?;
                rs.gpu.launch(
                    rs.k.topk64_stage1,
                    (64, lm_m as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.logits.ptr),
                        Arg::P(rs.s.tk_part_val.ptr),
                        Arg::P(rs.s.tk_part_id.ptr),
                        Arg::I(lm_fq.n as i32),
                        Arg::I(rs.w.vocab_offset as i32),
                    ],
                )?;
                rs.gpu.launch(
                    rs.k.topk64_stage2,
                    (lm_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.tk_part_val.ptr),
                        Arg::P(rs.s.tk_part_id.ptr),
                        Arg::P(out_val_ptr),
                        Arg::P(out_id_ptr),
                        Arg::I(64 * 16),
                        Arg::I(TOPK_EXCHANGE as i32),
                    ],
                )?;
            } else {
                let lm_fq = rs.w.lm_head.as_fq4();
                // Exact FRAC_Q4_G256 2-stage cp.async BN=64 fused Top-4/CTA (ZERO 6.5MB logit HBM write!)
                // Single weight pass for BOTH M<=16 (BM=16) AND M=17..32 (BM=32)!
                let lm_ctas = rs.gpu.lm_head_ctas();
                let kern = if lm_m > 16 {
                    rs.k.lm_head_fq4_i8_mma_bm32_bn64_topk
                } else {
                    rs.k.lm_head_fq4_i8_mma_bn64_topk
                };
                rs.gpu.launch(
                    kern,
                    (lm_ctas as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(lm_fq.qw.ptr),
                        Arg::P(lm_fq.sc_off_gm.ptr),
                        Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.x_scale.ptr),
                        Arg::P(rs.s.x_gsum.ptr),
                        Arg::P(rs.s.tk_part_val.ptr),
                        Arg::P(rs.s.tk_part_id.ptr),
                        Arg::I(lm_m as i32),
                        Arg::I(lm_fq.n as i32),
                        Arg::I(lm_fq.k as i32),
                        Arg::I(rs.w.vocab_offset as i32),
                        Arg::F(cfg.output_multiplier),
                        Arg::F(cfg.final_logit_softcapping),
                    ],
                )?;
                rs.gpu.launch(
                    rs.k.topk64_stage2,
                    (lm_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.tk_part_val.ptr),
                        Arg::P(rs.s.tk_part_id.ptr),
                        Arg::P(out_val_ptr),
                        Arg::P(out_id_ptr),
                        Arg::I((lm_ctas * 4) as i32),
                        Arg::I(TOPK_EXCHANGE as i32),
                    ],
                )?;
            }
            // In-graph async D2H of rank-0 top-64 logits overlaps with waiting on GPU1's lm_head!
            if rs.w.rank == 0 {
                let n_out = lm_m * TOPK_EXCHANGE;
                let v_slice = unsafe {
                    std::slice::from_raw_parts_mut(rs.s.host_tk_val.host_ptr() as *mut f32, n_out)
                };
                let i_slice = unsafe {
                    std::slice::from_raw_parts_mut(rs.s.host_tk_id.host_ptr() as *mut i32, n_out)
                };
                rs.gpu.dtoh_async(v_slice, rs.s.tk_val.ptr)?;
                rs.gpu.dtoh_async(i_slice, rs.s.tk_id.ptr)?;
            }
            if let Some(ex) = ex {
                if rs.w.rank == 1 {
                    rs.gpu.write_value(ex.flag_g1_to_g0(SYNC_SLOT_LM_HEAD), flag_val)?;
                } else {
                    rs.gpu.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_LM_HEAD), flag_val)?;
                }
            }
        }
        if spec_commit {
            rs.gpu.wait_event(dflash.unwrap().ev_ctx_done, false)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn tp2_allreduce_postnorm_fused(
        rs: &RankState,
        ex: Option<&Tp2Exchange>,
        post_norm_ptr: u64,
        next_pre_norm_ptr: u64,
        m: usize,
        h: usize,
        post_eps: f32,
        next_eps: f32,
        sync_slot: usize,
        flag_val: u32,
        wc_mode: u8, // 1 = BF16 WC, 2 = Q8_0 WC, 4 = Q4_0 WC
        output: Projection,
        quant_last_only: bool,
    ) -> Result<()> {
        Self::tp2_allreduce_postnorm_fused_at(
            rs,
            ex,
            rs.s.h.ptr,
            post_norm_ptr,
            next_pre_norm_ptr,
            m,
            h,
            post_eps,
            next_eps,
            sync_slot,
            flag_val,
            wc_mode,
            output,
            quant_last_only,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn tp2_allreduce_postnorm_fused_at(
        rs: &RankState,
        ex: Option<&Tp2Exchange>,
        h_ptr: u64,
        post_norm_ptr: u64,
        next_pre_norm_ptr: u64,
        m: usize,
        h: usize,
        post_eps: f32,
        next_eps: f32,
        sync_slot: usize,
        flag_val: u32,
        wc_mode: u8, // 1 = BF16 WC, 2 = Q8_0 WC, 4 = Q4_0 WC, 6 = Q6_0 WC
        output: Projection,
        quant_last_only: bool,
    ) -> Result<()> {
        let (peer_bf16, peer_qs, peer_sc, peer_mode) = if let Some(ex) = ex {
            let ping = sync_slot & 1;
            let slot_0 = sync_slot * 4;
            let (my_buf, peer_buf, my_flag, peer_flag) = if rs.w.rank == 0 {
                (
                    ex.buf_g0_to_g1(ping),
                    ex.buf_g1_to_g0(ping),
                    ex.flag_g0_to_g1(slot_0),
                    ex.flag_g1_to_g0(slot_0),
                )
            } else {
                (
                    ex.buf_g1_to_g0(ping),
                    ex.buf_g0_to_g1(ping),
                    ex.flag_g1_to_g0(slot_0),
                    ex.flag_g0_to_g1(slot_0),
                )
            };

            if wc_mode == 6 && matches!(output, Projection::Local | Projection::Receiving(_)) {
                let lo_bytes = (m * h) / 2;
                let hi_bytes = (m * h) / 4;
                rs.gpu.launch(
                    rs.k.tp2_publish_q6_wc,
                    ((h as u32).div_ceil(256), m as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.partial_h.ptr),
                        Arg::P(my_buf),
                        Arg::P(my_buf + lo_bytes as u64),
                        Arg::P(my_buf + (lo_bytes + hi_bytes) as u64),
                        Arg::I(h as i32),
                    ],
                )?;
            } else if wc_mode == 4 {
                rs.gpu.launch(
                    rs.k.tp2_publish_q4_wc,
                    ((h as u32).div_ceil(256), m as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.partial_h.ptr),
                        Arg::P(my_buf),
                        Arg::P(my_buf + SLOT_SC_OFFSET as u64),
                        Arg::I(h as i32),
                    ],
                )?;
            } else if wc_mode == 2 && matches!(output, Projection::Local | Projection::Receiving(_)) {
                let my_sc_off = if (m == 16 || m == 32) && h % 64 == 0 { m * h } else { SLOT_SC_OFFSET };
                rs.gpu.launch(
                    rs.k.tp2_publish_q8_wc,
                    (((h * m) as u32).div_ceil(1024), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.partial_h.ptr),
                        Arg::P(my_buf),
                        Arg::P(my_buf + my_sc_off as u64),
                        Arg::I((h * m) as i32),
                    ],
                )?;
            } else if wc_mode == 1 {
                let total = m * h;
                let n_vec = (total / 8) as u32;
                rs.gpu.launch(
                    rs.k.tp2_publish_bf16_wc,
                    (n_vec.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(rs.s.partial_h.ptr), Arg::P(my_buf), Arg::I(total as i32)],
                )?;
            }
            rs.gpu.write_value(my_flag, flag_val)?;
            match output {
                Projection::Receiving(done) | Projection::PublishedAndReceiving(done) => {
                    rs.gpu.wait_event(done, false)?;
                    if wc_mode == 6 {
                        let lo_bytes = (m * h) / 2;
                        let hi_bytes = (m * h) / 4;
                        (
                            rs.s.part_o.ptr + lo_bytes as u64,
                            rs.s.part_o.ptr,
                            rs.s.part_o.ptr + (lo_bytes + hi_bytes) as u64,
                            6i32,
                        )
                    } else {
                        (0u64, rs.s.part_o.ptr, rs.s.part_o.ptr + (m * h) as u64, 2i32)
                    }
                }
                Projection::Published(sc_off) => {
                    rs.gpu.wait_value(peer_flag, flag_val)?;
                    if wc_mode == 6 {
                        let lo_bytes = (m * h) / 2;
                        let hi_bytes = (m * h) / 4;
                        (
                            peer_buf + lo_bytes as u64,
                            peer_buf,
                            peer_buf + (lo_bytes + hi_bytes) as u64,
                            6i32,
                        )
                    } else {
                        (0u64, peer_buf, peer_buf + sc_off as u64, 2i32)
                    }
                }
                Projection::Local => {
                    rs.gpu.wait_value(peer_flag, flag_val)?;
                    if wc_mode == 6 {
                        let lo_bytes = (m * h) / 2;
                        let hi_bytes = (m * h) / 4;
                        (
                            peer_buf + lo_bytes as u64,
                            peer_buf,
                            peer_buf + (lo_bytes + hi_bytes) as u64,
                            6i32,
                        )
                    } else if wc_mode == 4 {
                        (0u64, peer_buf, peer_buf + SLOT_SC_OFFSET as u64, 4i32)
                    } else if wc_mode == 2 {
                        let sc_off = if (m == 16 || m == 32) && h % 64 == 0 { m * h } else { SLOT_SC_OFFSET };
                        (0u64, peer_buf, peer_buf + sc_off as u64, 2i32)
                    } else {
                        (peer_buf, 0u64, 0u64, 1i32)
                    }
                }
            }
        } else {
            (0u64, 0u64, 0u64, 0i32)
        };

        match rs.w.kind {
            WeightKind::Nvfp4 => {
                let bf16_ptr = if m <= 4 || quant_last_only { rs.s.x_bf16.ptr } else { 0u64 };
                rs.gpu.launch(
                    rs.k.tp2_reduce_postnorm_res_fused_nvfp4,
                    (m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(h_ptr),
                        Arg::P(rs.s.partial_h.ptr),
                        Arg::P(peer_bf16),
                        Arg::P(peer_qs),
                        Arg::P(peer_sc),
                        Arg::P(post_norm_ptr),
                        Arg::P(next_pre_norm_ptr),
                        Arg::P(rs.s.x_u8.ptr),
                        Arg::P(rs.s.x_sf.ptr),
                        Arg::P(bf16_ptr),
                        Arg::I(h as i32),
                        Arg::F(post_eps),
                        Arg::F(next_eps),
                        Arg::I(peer_mode),
                        Arg::I(quant_last_only as i32),
                    ],
                )
            }
            WeightKind::Gguf => rs.gpu.launch(
                rs.k.tp2_reduce_postnorm_res_fused_bf16,
                (m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(h_ptr),
                    Arg::P(rs.s.partial_h.ptr),
                    Arg::P(peer_bf16),
                    Arg::P(peer_qs),
                    Arg::P(peer_sc),
                    Arg::P(post_norm_ptr),
                    Arg::P(next_pre_norm_ptr),
                    Arg::P(rs.s.x_bf16.ptr),
                    Arg::I(h as i32),
                    Arg::F(post_eps),
                    Arg::F(next_eps),
                    Arg::I(peer_mode),
                    Arg::I(quant_last_only as i32),
                ],
            ),
            WeightKind::Fq4 => rs.gpu.launch(
                rs.k.tp2_reduce_postnorm_res_fused,
                (m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(h_ptr),
                    Arg::P(rs.s.partial_h.ptr),
                    Arg::P(peer_bf16),
                    Arg::P(peer_qs),
                    Arg::P(peer_sc),
                    Arg::P(post_norm_ptr),
                    Arg::P(next_pre_norm_ptr),
                    Arg::P(rs.s.xq.ptr),
                    Arg::P(rs.s.x_scale.ptr),
                    Arg::P(rs.s.x_gsum.ptr),
                    Arg::I(h as i32),
                    Arg::F(post_eps),
                    Arg::F(next_eps),
                    Arg::I(peer_mode),
                    Arg::I(quant_last_only as i32),
                ],
            ),
        }
    }

    pub(super) fn choose_splits(seq_len: usize, m: usize) -> usize {
        if m > 64 {
            return 1;
        }
        if m > 32 {
            return if seq_len < 1024 { 1 } else { 2 };
        }
        if m == 32 {
            return if seq_len < 1024 { 1 } else { 4 };
        }
        if m == 16 {
            return if seq_len < 512 { 1 } else { 8 };
        }
        if seq_len < 128 {
            1
        } else if seq_len < 512 {
            4
        } else if seq_len < 2048 {
            8
        } else {
            MAX_ATTN_SPLITS
        }
    }


    pub(super) fn forward_chunk_impl(
        &mut self,
        tokens: &[u32],
        compute_logits: bool,
        tree_mode: bool,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let start_pos = self.pos;
        let out = self.forward_chunk_impl_at(tokens, start_pos, compute_logits, tree_mode, 0, false, None)?;
        self.pos += tokens.len();
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_chunk_impl_at(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_logits: bool,
        tree_mode: bool,
        kv_slot: usize,
        batch2: bool,
        b2_pos: Option<[i32; 8]>,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_chunk_impl_at_mm(tokens, start_pos, compute_logits, tree_mode, kv_slot, batch2, b2_pos, &[])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_chunk_impl_at_mm(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_logits: bool,
        tree_mode: bool,
        kv_slot: usize,
        batch2: bool,
        b2_pos: Option<[i32; 8]>,
        img_spans: &[(usize, std::sync::Arc<mgx_core::vision::EncodedImage>)],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let m = tokens.len();
        let h = self.cfg.hidden_size;
        if kv_slot == 0 && !batch2 {
            self.pp_synced = self.pp_synced.min(start_pos);
            if start_pos + m > self.max_ctx {
                bail!("context overflow: {} + {} > {}", start_pos, m, self.max_ctx);
            }
        } else if !batch2 && start_pos + m > self.slot_max_ctx() {
            bail!("slot {} context overflow: {} + {} > {}", kv_slot, start_pos, m, self.slot_max_ctx());
        }

        {
            let dst: &mut [u16] = self.host_stage.as_mut_slice();
            if img_spans.is_empty() {
                self.embed.gather_into(tokens, &mut dst[..m * h]);
            } else {
                let safe_toks: Vec<u32> = tokens
                    .iter()
                    .map(|&t| if (t as usize) < self.cfg.vocab_size { t } else { 0 })
                    .collect();
                self.embed.gather_into(&safe_toks, &mut dst[..m * h]);
                let chunk_end = start_pos + m;
                for (img_start, enc) in img_spans {
                    let img_end = img_start + enc.n_tokens;
                    let ov_s = start_pos.max(*img_start);
                    let ov_e = chunk_end.min(img_end);
                    if ov_s < ov_e {
                        let dst_row = ov_s - start_pos;
                        let src_row = ov_s - *img_start;
                        let cnt = ov_e - ov_s;
                        dst[dst_row * h..(dst_row + cnt) * h]
                            .copy_from_slice(&enc.embeds_bf16[src_row * h..(src_row + cnt) * h]);
                    }
                }
            }
        }
        let emb_bytes = m * h * 2;
        let pos_i32 = start_pos as i32;
        let pos_last_i32 = (start_pos + m - 1) as i32;

        let is_nvfp4 = self.ranks[0].w.is_nvfp4;
        let max_multi_lm = if is_nvfp4 { 64usize } else { 32usize };
        for rs in &self.ranks {
            rs.gpu.htod_ptr(rs.s.h.ptr, self.host_stage.host_ptr(), emb_bytes)?;
            rs.gpu.htod_async(rs.s.pos_dev.ptr, &[pos_i32])?;
            if let Some(p2) = b2_pos {
                rs.gpu.htod_async(rs.s.pos_dev_arr.ptr, &p2)?;
            } else if m > max_multi_lm {
                rs.gpu.htod_async(rs.s.pos_dev_arr.ptr, &[pos_last_i32])?;
            }
        }

        let n_splits = Self::choose_splits(start_pos + m, m);
        let can_graph = self.use_graphs
            && compute_logits
            && (m == 1 || m == 16 || m == 32 || (is_nvfp4 && (m == 48 || m == 64)));
        let capture_taps = self.dflash.is_some();
        let did_spec_commit = capture_taps
            && kv_slot == 0
            && (m == 16 || m == 32 || (is_nvfp4 && (m == 48 || m == 64)));

        if can_graph {
            let key = (m, n_splits, tree_mode, kv_slot, batch2);
            if !self.graphs.contains_key(&key) {
                let mut gexecs = Vec::with_capacity(self.ranks.len());
                for rs in &self.ranks {
                    let df_ref = if rs.w.rank == 0 { self.dflash.as_ref() } else { None };
                    rs.gpu.begin_capture()?;
                    Self::enqueue_rank_step(rs, &self.cfg, self.exchange.as_ref(), df_ref, m, n_splits, true, capture_taps, tree_mode, 1, kv_slot, batch2)?;
                    gexecs.push(rs.gpu.end_capture()?);
                }
                self.graphs.insert(key, gexecs);
            }
            if let Some(ex) = &mut self.exchange {
                unsafe {
                    std::ptr::write_bytes(ex.flags_buf.host_ptr(), 0, crate::handoff::FLAGS_CLEAR_BYTES);
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                }
            }
            let gexecs = &self.graphs[&key];
            for r in (0..self.ranks.len()).rev() {
                self.ranks[r].gpu.launch_graph(&gexecs[r])?;
            }
        } else {
            let flag_val = self.exchange.as_mut().map(|e| e.next_epoch()).unwrap_or(1);
            let cfg = &self.cfg;
            let ex = self.exchange.as_ref();
            let df_ref = self.dflash.as_ref();
            if self.ranks.len() == 2 {
                let (r0, r1) = self.ranks.split_at_mut(1);
                let rs0 = &mut r0[0];
                let rs1 = &mut r1[0];
                std::thread::scope(|s| -> Result<()> {
                    let h1 = s.spawn(move || {
                        rs1.gpu.force_bind();
                        Self::enqueue_rank_step(rs1, cfg, ex, None, m, n_splits, compute_logits, false, tree_mode, flag_val, kv_slot, batch2)
                    });
                    rs0.gpu.force_bind();
                    Self::enqueue_rank_step(rs0, cfg, ex, df_ref, m, n_splits, compute_logits, capture_taps, tree_mode, flag_val, kv_slot, batch2)?;
                    h1.join().unwrap()?;
                    Ok(())
                })?;
            } else {
                Self::enqueue_rank_step(&self.ranks[0], cfg, ex, df_ref, m, n_splits, compute_logits, capture_taps, tree_mode, flag_val, kv_slot, batch2)?;
            }
        }

        self.ranks[0].gpu.sync()?;
        if self.ranks.len() > 1 && !compute_logits {
            self.ranks[1].gpu.sync()?;
        }
        if kv_slot == 0 && !batch2 {
            self.spec_committed_block_start = if did_spec_commit { Some(start_pos) } else { None };
        }

        if !compute_logits {
            return Ok(Vec::new());
        }

        let lm_m = if m <= max_multi_lm { m } else { 1 };
        let g0_val: &[f32] = &self.ranks[0].s.host_tk_val.as_slice()[..lm_m * TOPK_EXCHANGE];
        let g0_id: &[i32] = &self.ranks[0].s.host_tk_id.as_slice()[..lm_m * TOPK_EXCHANGE];

        let mut results = Vec::with_capacity(lm_m);
        if let Some(ex) = &self.exchange {
            let g1_val: &[f32] = unsafe {
                std::slice::from_raw_parts(
                    ex.flags_buf.host_ptr().add(crate::handoff::OFF_TOPK_VAL_G1) as *const f32,
                    lm_m * TOPK_EXCHANGE,
                )
            };
            let g1_id: &[i32] = unsafe {
                std::slice::from_raw_parts(
                    ex.flags_buf.host_ptr().add(crate::handoff::OFF_TOPK_ID_G1) as *const i32,
                    lm_m * TOPK_EXCHANGE,
                )
            };
            for t in 0..lm_m {
                let mut merged = Vec::with_capacity(TOPK_EXCHANGE * 2);
                for k in 0..TOPK_EXCHANGE {
                    merged.push((g0_id[t * TOPK_EXCHANGE + k] as u32, g0_val[t * TOPK_EXCHANGE + k]));
                    merged.push((g1_id[t * TOPK_EXCHANGE + k] as u32, g1_val[t * TOPK_EXCHANGE + k]));
                }
                merged.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                merged.truncate(TOPK_EXCHANGE);
                results.push(merged);
            }
        } else {
            for t in 0..lm_m {
                let mut row = Vec::with_capacity(TOPK_EXCHANGE);
                for k in 0..TOPK_EXCHANGE {
                    row.push((g0_id[t * TOPK_EXCHANGE + k] as u32, g0_val[t * TOPK_EXCHANGE + k]));
                }
                results.push(row);
            }
        }
        Ok(results)
    }
}
