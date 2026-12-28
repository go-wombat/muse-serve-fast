//! Direction recovered from Muse-Glimmer 1.5 30B BF16 deltas. See
//! experiments/nvfp4-abliteration/README.md for provenance and scope.
use anyhow::{Result, ensure};

pub const WIDTH: usize = 6656;
pub const DIRECTION: &[u8; WIDTH * 4] = include_bytes!("muse.f32");

pub fn parse_alpha(raw: &str) -> Result<f32, &'static str> {
    raw.trim()
        .parse::<f32>()
        .ok()
        .filter(|a| a.is_finite() && *a >= 0.0)
        .ok_or("MGX_ABLITERATION_ALPHA must be a finite nonnegative number (0 disables it)")
}

pub fn validate(alpha: f32, nvfp4: bool, width: usize, layers: usize) -> Result<()> {
    if alpha == 0.0 {
        return Ok(());
    }
    ensure!(
        nvfp4 && width == WIDTH && layers == 52,
        "MGX_ABLITERATION_ALPHA requires a Muse-Glimmer 1.5 30B NVFP4 GGUF target (6656 x 52)"
    );
    let norm2: f64 = DIRECTION
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
        .map(|v| v * v)
        .sum();
    ensure!((norm2 - 1.0).abs() < 1e-5, "invalid embedded direction");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_strength_or_wrong_target() {
        for invalid in ["", "-1", "inf", "NaN", "1.22x"] {
            assert!(parse_alpha(invalid).is_err());
        }
        let alpha = parse_alpha(" 1.22 ").unwrap();
        assert_eq!(alpha, 1.22);
        assert!(validate(alpha, true, WIDTH, 52).is_ok());
        assert!(validate(alpha, false, WIDTH, 52).is_err());
        assert!(validate(alpha, true, WIDTH - 1, 52).is_err());
        assert!(validate(alpha, true, WIDTH, 51).is_err());
        assert!(validate(parse_alpha("0").unwrap(), false, 1, 1).is_ok());
    }
}
