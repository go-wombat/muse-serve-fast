//! Production HTTP server for `mgx serve`:
//! - OpenAI `/v1/chat/completions`, `/v1/responses`, `/v1/models` (streaming SSE + non-streaming)
//! - Anthropic `/v1/messages` (streaming SSE + non-streaming, `thinking` + `text` blocks)
//! - Embedded llama.cpp WebUI (`webui/dist` via `rust-embed`) + `/props`, `/slots`, `/health`
//! - Dedicated GPU worker thread with exact KV prefix reuse + DFlash-2 Block-16 + `--burst-edit`


mod api;
mod prefix_cache;
mod scheduler;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use mgx_core::chat::{ReasoningEffort, ToolParamSchemas};
use mgx_core::vision::ImageInput;
use rust_embed::RustEmbed;
use serde_json::Value;
use tokenizers::Tokenizer;
use tokio::sync::{mpsc, oneshot};

use crate::backend::MgxEngine;
use crate::gaad::VocabBytes;
use crate::sampling::{SampleParams, SpecMode};

use api::{
    anthropic_messages, chat_completions, health, list_models, no_streams, no_tools,
    openai_responses, props, slots, webui_asset,
};
use scheduler::spawn_engine_worker;

#[derive(RustEmbed)]
#[folder = "webui/dist"]
struct EmbeddedAssets;

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub model_name: String,
    pub host: String,
    pub port: u16,
    pub ctx: usize,
    pub default_max_tokens: usize,
    pub default_effort: ReasoningEffort,
    pub default_no_think: bool,
    pub burst_edit: bool,
    pub spec_mode: SpecMode,
    pub has_dflash2: bool,
    pub has_vision: bool,
    pub webui_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Default)]
struct LiveStats {
    state: &'static str,
    active_slots: usize,
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    decoded_tokens: usize,
    prefill_tok_per_sec: f64,
    decode_tok_per_sec: f64,
    avg_tok_per_step: f64,
    total_tokens_served: usize,
    total_requests: usize,
    prefix_cache_entries: usize,
    prefix_cache_hits: usize,
    batch2_steps: usize,
    batch3_steps: usize,
    batch4_steps: usize,
}

enum StreamEvent {
    Delta { reasoning: String, content: String },
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
    Done {
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        prefill_ms: f64,
        decode_ms: f64,
        avg_tok_per_step: f64,
        finish_reason: &'static str,
    },
    Error(String),
}

struct GenJob {
    prompt_ids: Vec<u32>,
    images: Vec<ImageInput>,
    max_tokens: usize,
    max_reasoning_tokens: Option<usize>,
    force_user_recipient: bool,
    forced_recipient: Option<String>,
    tool_schemas: ToolParamSchemas,
    response_format: Option<Value>,
    params: SampleParams,
    stop: Vec<String>,
    tx: mpsc::UnboundedSender<StreamEvent>,
}

struct AppState {
    cfg: ServeConfig,
    tok: Arc<Tokenizer>,
    job_tx: mpsc::UnboundedSender<GenJob>,
    stats: Arc<Mutex<LiveStats>>,
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn req_id(prefix: &str) -> String {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{prefix}-{}-{n}", unix_ts())
}

async fn cors_layer(req: axum::extract::Request, next: Next) -> Response {
    let mut res = if req.method() == Method::OPTIONS {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(req).await
    };
    let h = res.headers_mut();
    h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    h.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, OPTIONS"),
    );
    h.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, HeaderValue::from_static("*"));
    res
}

pub async fn serve(cfg: ServeConfig, eng: MgxEngine, tok: Tokenizer) -> Result<()> {
    let tok = Arc::new(tok);
    let vocab = Arc::new(VocabBytes::from_tokenizer(&tok));
    let stats = Arc::new(Mutex::new(LiveStats {
        state: "idle",
        ..Default::default()
    }));
    let job_tx = spawn_engine_worker(
        eng,
        tok.clone(),
        vocab,
        cfg.burst_edit,
        cfg.spec_mode,
        stats.clone(),
    );
    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port).parse()?;
    let st = Arc::new(AppState {
        cfg,
        tok,
        job_tx,
        stats,
    });

    let app = Router::new()
        .route("/health", get(health))
        .route("/props", get(props))
        .route("/slots", get(slots))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/responses", post(openai_responses))
        .route("/openai/v1/models", get(list_models))
        .route("/openai/v1/chat/completions", post(chat_completions))
        .route("/openai/v1/responses", post(openai_responses))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/tools", get(no_tools))
        .route("/v1/streams", get(no_streams))
        .fallback(get(webui_asset))
        .layer(middleware::from_fn(cors_layer))
        .with_state(st.clone());

    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!(
        "[mgx] serving {} on http://{} (ctx={}, dflash2={}, vision={}, burst_edit={}, WebUI embedded at /)",
        st.cfg.model_name, addr, st.cfg.ctx, st.cfg.has_dflash2, st.cfg.has_vision, st.cfg.burst_edit
    );
    let (_shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let _ = shutdown_rx.await;
        })
        .await?;
    Ok(())
}
