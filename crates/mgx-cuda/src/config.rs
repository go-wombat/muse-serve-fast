//! Centralized runtime configuration parsed once from `MGX_*` environment variables.
//!
//! Eliminates scattered `std::env::var` lookups across `model`, `dflash2`, `weights`,
//! `vision`, `gpu`, and `handoff` while keeping 100% identical defaults and behavior.

use std::sync::OnceLock;

static CONFIG: OnceLock<RuntimeConfig> = OnceLock::new();

#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// Rank-one target activation edit. Resolve errors only when loading the target.
    abliteration_alpha: Result<f32, &'static str>,
    /// Dual-resident PP=2 prefill mirror (`MGX_PP2_PREFILL`, default `true`).
    pub pp2_prefill: bool,
    /// PP=2 micro-batch size (`MGX_PP2_MB`: 64 | 128 | 256, default `128`).
    pub pp2_mb: usize,
    /// Hybrid Q2 screen + exact NVFP4 top-128 rescore (`MGX_Q2_HEAD != "0"`, default `true`).
    pub q2_head_nvfp4: bool,
    /// Opt-in Q2 screen for INT4 FQ4 (`MGX_Q2_HEAD == "1"`, default `false`).
    pub q2_head_fq4: bool,
    /// Disable continuous batching (`MGX_BATCH2 == "0"`).
    pub batch_disabled: bool,
    /// Explicit batch slot override (`MGX_BATCH_SLOTS`).
    pub batch_slots_override: Option<usize>,
    /// DFlash-2 TP=2 MLP peer groups (`MGX_DF_PEER_GROUPS`, default `35`).
    pub df_peer_groups: usize,
    /// Use quantized kproj in DFlash-2 (`MGX_DF_KPROJ_FQ4 != "0"`, default `true`).
    pub df_kproj_fq4: bool,
    /// Pin DFlash-2 selector tables in zero-copy host RAM (`MGX_DF_SELECTOR_HOST != "0"`, default `true`).
    pub df_selector_host: bool,
    /// Chained 2-step DFlash-2 KV mode (`MGX_CHAIN_KV`: `"final"` default vs `"blk"`).
    pub chain_kv_final: bool,
    /// Double-buffered host-RAM streaming for CUDA ViT-G/14 (`MGX_VISION_HOST != "0"`, default `true`).
    pub vision_host: bool,
    /// Optional explicit GPU ordinal for CUDA vision tower (`MGX_VISION_GPU`).
    pub vision_gpu: Option<usize>,
    /// 4-token-per-CTA shared-KV tree attention (`MGX_ATTN_TREE4 != "0"`, default `true`).
    pub attn_tree4: bool,
    /// Write-combined mapped host memory for TP=2 exchange (`MGX_TP2_WC != "0"`, default `true`).
    pub tp2_wc: bool,
    /// Optional Q6_0 TP=2 AllReduce mode (`MGX_TP2_Q6`, default: `2` on NVFP4, `0` on INT4).
    pub tp2_q6_mode: Option<u8>,
    /// Q4_0 TP=2 AllReduce mode (`MGX_TP2_Q4`, default `0`).
    pub tp2_q4_mode: u8,
    /// Optional explicit Q6_0 RX-DMA mode (`MGX_Q6_RX_DMA`, default `-1` = adaptive).
    pub q6_rx_dma: i8,
    /// Fused NVFP4 GEMM -> Q6_0 publish mode (`MGX_Q6_FUSED`, default `0`).
    pub q6_fused: u8,
    /// Standard Q8_0 RX-DMA mode (`MGX_RX_DMA`, default `1`).
    pub rx_dma: u8,
    /// Explicit CTA override for strided lm_head (`MGX_LM_CTAS`).
    pub lm_ctas: Option<usize>,
    /// Batch threshold for GGML L2-chunked cuBLAS BF16 TC prefill (`MGX_GGML_CUBLAS_M`, default `48`).
    pub ggml_cublas_m: usize,
}

fn env_ne_zero(key: &str) -> bool {
    std::env::var(key).ok().as_deref() != Some("0")
}

fn env_eq_one(key: &str) -> bool {
    std::env::var(key).ok().as_deref() == Some("1")
}

fn env_parse<T: std::str::FromStr>(key: &str) -> Option<T> {
    std::env::var(key).ok().and_then(|v| v.parse::<T>().ok())
}

impl RuntimeConfig {
    pub fn from_env() -> Self {
        let pp2_mb = env_parse::<usize>("MGX_PP2_MB")
            .filter(|&v| v == 64 || v == 128 || v == 256)
            .unwrap_or(128);
        Self {
            abliteration_alpha: match std::env::var("MGX_ABLITERATION_ALPHA") {
                Ok(value) => crate::abliteration::parse_alpha(&value),
                Err(std::env::VarError::NotPresent) => Ok(0.0),
                Err(_) => Err("invalid MGX_ABLITERATION_ALPHA"),
            },
            pp2_prefill: env_ne_zero("MGX_PP2_PREFILL"),
            pp2_mb,
            q2_head_nvfp4: env_ne_zero("MGX_Q2_HEAD"),
            q2_head_fq4: env_eq_one("MGX_Q2_HEAD"),
            batch_disabled: !env_ne_zero("MGX_BATCH2"),
            batch_slots_override: env_parse::<usize>("MGX_BATCH_SLOTS"),
            df_peer_groups: env_parse::<usize>("MGX_DF_PEER_GROUPS").unwrap_or(35),
            df_kproj_fq4: env_ne_zero("MGX_DF_KPROJ_FQ4"),
            df_selector_host: env_ne_zero("MGX_DF_SELECTOR_HOST"),
            chain_kv_final: std::env::var("MGX_CHAIN_KV")
                .map(|v| !v.trim().eq_ignore_ascii_case("blk"))
                .unwrap_or(true),
            vision_host: env_ne_zero("MGX_VISION_HOST"),
            vision_gpu: env_parse::<usize>("MGX_VISION_GPU"),
            attn_tree4: env_ne_zero("MGX_ATTN_TREE4"),
            tp2_wc: env_ne_zero("MGX_TP2_WC"),
            tp2_q6_mode: env_parse::<u8>("MGX_TP2_Q6"),
            tp2_q4_mode: env_parse::<u8>("MGX_TP2_Q4").unwrap_or(0),
            q6_rx_dma: env_parse::<i8>("MGX_Q6_RX_DMA").unwrap_or(-1),
            q6_fused: env_parse::<u8>("MGX_Q6_FUSED").unwrap_or(0),
            rx_dma: env_parse::<u8>("MGX_RX_DMA").unwrap_or(1),
            lm_ctas: env_parse::<usize>("MGX_LM_CTAS"),
            ggml_cublas_m: env_parse::<usize>("MGX_GGML_CUBLAS_M").unwrap_or(48),
        }
    }

    #[inline]
    pub fn global() -> &'static Self {
        CONFIG.get_or_init(Self::from_env)
    }

    /// Apply a CLI override before any model, worker or CUDA graph exists.
    pub fn set_abliteration_alpha(value: &str) -> anyhow::Result<()> {
        let alpha = crate::abliteration::parse_alpha(value).map_err(anyhow::Error::msg)?;
        let config = Self {
            abliteration_alpha: Ok(alpha),
            ..Self::from_env()
        };
        CONFIG.set(config).map_err(|_| anyhow::anyhow!("CUDA runtime already configured"))
    }

    /// Validate before allocating device weights or capturing any graphs.
    pub fn target_alpha(&self, nvfp4: bool, width: usize, layers: usize) -> anyhow::Result<f32> {
        let alpha = self.abliteration_alpha.map_err(anyhow::Error::msg)?;
        crate::abliteration::validate(alpha, nvfp4, width, layers)?;
        Ok(alpha)
    }

    /// Resolve continuous-batching slot count (`1..=4`) for NVFP4 target / DFlash-2.
    #[inline]
    pub fn resolve_batch_slots(&self, max_ctx: usize) -> usize {
        if self.batch_disabled || max_ctx < 4096 {
            return 1;
        }
        let max_cap = if max_ctx >= 8192 { 4usize } else { 2usize };
        self.batch_slots_override.unwrap_or(max_cap).clamp(1, max_cap)
    }
}
