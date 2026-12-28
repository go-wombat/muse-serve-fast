//! Shared launch ABI for the single-GPU, TP2, and PP2 NVFP4 target paths.
use crate::abliteration::DIRECTION;
use crate::gpu::{Arg, Buf, Gpu, Kernel};
use anyhow::Result;

pub(super) struct Abliteration {
    direction: Buf,
    alpha: f32,
}

impl Abliteration {
    pub(super) fn new(gpu: &Gpu, alpha: f32) -> Result<Self> {
        let direction = if alpha == 0.0 {
            Buf::empty(gpu.ctx)
        } else {
            let buffer = gpu.upload(DIRECTION)?;
            eprintln!(
                "[mgx] GPU{} NVFP4 abliteration alpha={alpha} bytes={} sites=52x2",
                gpu.ordinal, buffer.bytes
            );
            buffer
        };
        Ok(Self { direction, alpha })
    }
}

pub(super) struct Nvfp4Postnorm {
    pub residual: u64,
    pub local: u64,
    pub peer_bf16: u64,
    pub peer_qs: u64,
    pub peer_sc: u64,
    pub post_norm: u64,
    pub next_norm: u64,
    pub x_u8: u64,
    pub x_sf: u64,
    pub y_bf16: u64,
    pub width: usize,
    pub post_eps: f32,
    pub next_eps: f32,
    pub peer_mode: i32,
    pub quant_last_only: bool,
}

impl Nvfp4Postnorm {
    pub(super) fn launch(&self, rs: &super::RankState, rows: usize) -> Result<()> {
        self.enqueue(
            &rs.gpu,
            rs.k.tp2_reduce_postnorm_res_fused_nvfp4,
            rows,
            &rs.abliteration,
        )
    }

    fn enqueue(&self, gpu: &Gpu, kernel: Kernel, rows: usize, edit: &Abliteration) -> Result<()> {
        gpu.launch(
            kernel,
            (rows as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.residual),
                Arg::P(self.local),
                Arg::P(self.peer_bf16),
                Arg::P(self.peer_qs),
                Arg::P(self.peer_sc),
                Arg::P(self.post_norm),
                Arg::P(self.next_norm),
                Arg::P(self.x_u8),
                Arg::P(self.x_sf),
                Arg::P(self.y_bf16),
                Arg::I(self.width as i32),
                Arg::F(self.post_eps),
                Arg::F(self.next_eps),
                Arg::I(self.peer_mode),
                Arg::I(self.quant_last_only as i32),
                Arg::P(edit.direction.ptr),
                Arg::F(edit.alpha),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abliteration::WIDTH;
    use half::{bf16, f16};

    // Test the production kernel, including peer decode, on just one GPU.
    // Null next_norm stops after the actual residual write (no model needed).
    #[test]
    #[ignore = "requires a CUDA GPU matching CUDA_ARCHS"]
    fn nvfp4_abliteration_matches_cpu() -> Result<()> {
        let gpu = Gpu::new(0)?;
        let kernel = gpu.kernel("tp2_reduce_postnorm_res_fused_nvfp4")?;
        let r: Vec<f32> = DIRECTION
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let norm: Vec<f32> = (0..WIDTH).map(|i| 0.75 + (i % 23) as f32 / 32.0).collect();
        let norm_gpu = gpu.upload(&norm)?;
        let n = 3 * WIDTH;
        // Rows with positive, negative and near-zero component along r.
        let local: Vec<bf16> = (0..n)
            .map(|j| {
                let noise = (j * 17 % 97) as f32 / 96.0 - 0.5;
                bf16::from_f32(noise + [36.0, -21.0, 0.0][j / WIDTH] * r[j % WIDTH])
            })
            .collect();
        let local_gpu = gpu.upload(&local)?;
        let residual = vec![bf16::from_f32(0.25); n];
        let out = gpu.alloc(n * 2)?;
        // All peer encodings decode to +0.125. Q6 stores 1+32 = 0b10_0001.
        let peer = gpu.upload(&vec![bf16::from_f32(0.125); n])?;
        let hi = gpu.upload(&vec![0xaa_u8; n / 4])?;
        let lo = gpu.upload(&vec![0x11_u8; n / 2])?;
        let q8 = gpu.upload(&vec![1_i8; n])?;
        let scales = gpu.upload(&vec![f16::from_f32(0.125); n / 32])?;
        for alpha in [0.0, 1.0, 1.22] {
            let edit = Abliteration::new(&gpu, alpha)?;
            for mode in [0, 1, 2, 3, 6] {
                let op = Nvfp4Postnorm {
                    residual: out.ptr,
                    local: local_gpu.ptr,
                    peer_bf16: match mode {
                        1 | 3 => peer.ptr,
                        6 => hi.ptr,
                        _ => 0,
                    },
                    peer_qs: match mode {
                        2 => q8.ptr,
                        6 => lo.ptr,
                        _ => 0,
                    },
                    peer_sc: if matches!(mode, 2 | 6) { scales.ptr } else { 0 },
                    post_norm: norm_gpu.ptr,
                    next_norm: 0,
                    x_u8: 0,
                    x_sf: 0,
                    y_bf16: 0,
                    width: WIDTH,
                    post_eps: 1e-5,
                    next_eps: 1e-5,
                    peer_mode: mode,
                    quant_last_only: false,
                };
                gpu.htod_sync(out.ptr, &residual)?;
                op.enqueue(&gpu, kernel, 3, &edit)?;
                let got = gpu.download::<bf16>(out.ptr, n)?;
                gpu.htod_sync(out.ptr, &residual)?;
                gpu.begin_capture()?;
                op.enqueue(&gpu, kernel, 3, &edit)?;
                let graph = gpu.end_capture()?;
                gpu.launch_graph(&graph)?;
                assert_eq!(got, gpu.download::<bf16>(out.ptr, n)?);

                for (input, result) in local.chunks_exact(WIDTH).zip(got.chunks_exact(WIDTH)) {
                    let peer_value = if mode == 0 { 0.0 } else { 0.125 };
                    let values: Vec<f32> = input
                        .iter()
                        .map(|x| bf16::from_f32(x.to_f32() + peer_value).to_f32())
                        .collect();
                    let dot: f64 = values
                        .iter()
                        .zip(&r)
                        .map(|(&x, &d)| x as f64 * d as f64)
                        .sum();
                    let corrected: Vec<f32> = values
                        .iter()
                        .zip(&r)
                        .map(|(&x, &d)| {
                            bf16::from_f64(x as f64 - alpha as f64 * dot * d as f64).to_f32()
                        })
                        .collect();
                    let ss: f64 = corrected.iter().map(|x| (*x as f64).powi(2)).sum();
                    let inv = (ss / WIDTH as f64 + op.post_eps as f64).sqrt().recip() as f32;
                    let mse: f32 = (0..WIDTH)
                        .map(|i| {
                            let y = bf16::from_f32(corrected[i] * inv * norm[i]);
                            let expected = bf16::from_f32(0.25 + y.to_f32());
                            (result[i].to_f32() - expected.to_f32()).powi(2)
                        })
                        .sum::<f32>()
                        / WIDTH as f32;
                    assert!(mse.sqrt() < 0.002, "mode={mode} alpha={alpha} mse={mse}");
                }
            }
        }
        Ok(())
    }
}
