//! OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/models`), Anthropic (`/v1/messages`), and WebUI HTTP handlers.

use std::future::Future;
use std::sync::Arc;

use anyhow::Result;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use mgx_core::chat::{
    extract_tool_param_schemas, normalize_anthropic_tools, render_chat_prompt_with_tool_choice,
    resolve_tools_for_choice, ChatMessage, ReasoningEffort, ToolCall, ToolChoice,
    ToolParamSchemas, IMG_SENTINEL,
};
use mgx_core::vision::ImageInput;
use serde::Deserialize;
use serde_json::{json, Value};
use tokenizers::EncodeOptions;
use tokio::sync::mpsc;

use crate::sampling::SampleParams;

use super::{req_id, unix_ts, AppState, EmbeddedAssets, GenJob, StreamEvent};

// ========================== HTTP Handlers ==========================

fn extract_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                    out.push_str(t);
                } else if let Some(s) = item.as_str() {
                    out.push_str(s);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn sniff_image_mime(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(&[0x89, 0x50, 0x4E, 0x47]) {
        "image/png"
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else if bytes.starts_with(b"GIF8") {
        "image/gif"
    } else if bytes.starts_with(b"BM") {
        "image/bmp"
    } else {
        "application/octet-stream"
    }
}

fn decode_b64_image(data: &str, mime_type: &str) -> Result<ImageInput> {
    let cleaned: String = data.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(&cleaned)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&cleaned))
        .map_err(|e| anyhow::anyhow!("invalid base64 image: {e}"))?;
    let mime = if mime_type.is_empty() {
        sniff_image_mime(&bytes).to_string()
    } else {
        mime_type.to_string()
    };
    Ok(ImageInput {
        bytes,
        mime_type: mime,
    })
}

fn decode_data_url(url: &str) -> Result<ImageInput> {
    let trimmed = url.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        let fetch = || -> Result<Vec<u8>> {
            let out = std::process::Command::new("curl")
                .args([
                    "-fsSL",
                    "--max-time",
                    "20",
                    "--max-filesize",
                    "26214400",
                    "--proto",
                    "=http,https",
                    "--",
                    trimmed,
                ])
                .output()
                .map_err(|e| anyhow::anyhow!("failed to invoke curl for image URL: {e}"))?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                anyhow::bail!("failed to fetch image URL {trimmed}: {}", err.trim());
            }
            if out.stdout.is_empty() {
                anyhow::bail!("fetched empty image body from {trimmed}");
            }
            Ok(out.stdout)
        };
        let bytes = if tokio::runtime::Handle::try_current().is_ok() {
            tokio::task::block_in_place(fetch)?
        } else {
            fetch()?
        };
        let mime_type = sniff_image_mime(&bytes).to_string();
        return Ok(ImageInput { bytes, mime_type });
    }

    let rest = trimmed
        .strip_prefix("data:")
        .ok_or_else(|| anyhow::anyhow!("image URL must be a base64 data: URL or http(s):// URL"))?;
    let (meta, data) = rest
        .split_once(',')
        .ok_or_else(|| anyhow::anyhow!("malformed data URL"))?;
    let mime = meta.split(';').next().unwrap_or("image/png");
    decode_b64_image(data, mime)
}

fn extract_content_and_images(
    v: &Value,
    vision_enabled: bool,
    images: &mut Vec<ImageInput>,
) -> Result<String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push_str(s);
                    continue;
                }
                let ptype = p.get("type").and_then(Value::as_str).unwrap_or("");
                match ptype {
                    "text" | "input_text" | "output_text" => {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                        }
                    }
                    "image_url" | "input_image" | "image" => {
                        if !vision_enabled {
                            anyhow::bail!(
                                "image inputs are not supported when vision encoder is not loaded"
                            );
                        }
                        if let Some(url) = p
                            .get("image_url")
                            .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str)))
                            .or_else(|| p.get("url").and_then(Value::as_str))
                            .or_else(|| p.get("image").and_then(Value::as_str))
                        {
                            images.push(decode_data_url(url)?);
                            out.push_str(IMG_SENTINEL);
                        } else if let Some(src) = p.get("source") {
                            if let Some(url) = src.get("url").and_then(Value::as_str) {
                                images.push(decode_data_url(url)?);
                                out.push_str(IMG_SENTINEL);
                            } else if let Some(data) = src.get("data").and_then(Value::as_str) {
                                let media = src
                                    .get("media_type")
                                    .and_then(Value::as_str)
                                    .unwrap_or("image/png");
                                images.push(decode_b64_image(data, media)?);
                                out.push_str(IMG_SENTINEL);
                            } else {
                                anyhow::bail!("image source missing url or base64 data");
                            }
                        } else if let Some(data) = p.get("data").and_then(Value::as_str) {
                            let media = p
                                .get("mimeType")
                                .or_else(|| p.get("media_type"))
                                .and_then(Value::as_str)
                                .unwrap_or("image/png");
                            images.push(decode_b64_image(data, media)?);
                            out.push_str(IMG_SENTINEL);
                        } else {
                            anyhow::bail!("image_url missing url or base64 data");
                        }
                    }
                    _ => {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                        }
                    }
                }
            }
            Ok(out)
        }
        _ => Ok(String::new()),
    }
}

fn parse_openai_messages(
    raw: &[Value],
    vision_enabled: bool,
) -> Result<(Vec<ChatMessage>, Vec<ImageInput>)> {
    let mut msgs = Vec::with_capacity(raw.len());
    let mut images = Vec::new();
    for m in raw {
        let tool_calls: Vec<ToolCall> = m
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .enumerate()
                    .filter_map(|(i, tc)| {
                        let f = tc.get("function")?;
                        let name = f.get("name").and_then(|v| v.as_str())?.to_string();
                        let id = tc
                            .get("id")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| format!("call_hist_{i}"));
                        let arguments = match f.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => {
                                serde_json::to_string(other).unwrap_or_else(|_| "{}".into())
                            }
                            None => "{}".into(),
                        };
                        Some(ToolCall {
                            id,
                            name,
                            arguments,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        let content = match m.get("content") {
            Some(c) => extract_content_and_images(c, vision_enabled, &mut images)?,
            None => String::new(),
        };

        let mut role = m
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("user")
            .to_string();
        if role == "developer" {
            role = "system".into();
        }
        msgs.push(ChatMessage {
            role,
            content,
            reasoning_content: m
                .get("reasoning_content")
                .or_else(|| m.get("reasoning"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            name: m.get("name").and_then(|v| v.as_str()).map(|s| s.to_string()),
            tool_call_id: m
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            tool_calls,
        });
    }
    Ok((msgs, images))
}

fn parse_stop(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}

#[derive(Debug, Deserialize)]
pub(super) struct ChatReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default, alias = "thinking_budget", alias = "reasoning_budget")]
    max_reasoning_tokens: Option<usize>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    response_format: Option<Value>,
}

pub(super) async fn health() -> Response {
    axum::Json(json!({ "status": "ok" })).into_response()
}

pub(super) async fn list_models(State(st): State<Arc<AppState>>) -> Response {
    axum::Json(json!({
        "object": "list",
        "data": [{
            "id": st.cfg.model_name,
            "model": st.cfg.model_name,
            "object": "model",
            "created": unix_ts(),
            "owned_by": "mgx",
            "context_window": st.cfg.ctx,
            "status": { "value": "loaded" }
        }]
    }))
    .into_response()
}

pub(super) async fn props(State(st): State<Arc<AppState>>) -> Response {
    let busy = st.stats.lock().map(|s| s.state != "idle").unwrap_or(false);
    axum::Json(json!({
        "default_generation_settings": {
            "id": 0,
            "id_task": -1,
            "n_ctx": st.cfg.ctx,
            "speculative": st.cfg.has_dflash2,
            "is_processing": busy,
            "params": {
                "n_predict": -1,
                "seed": -1,
                "temperature": 1.0,
                "top_k": 64,
                "top_p": 0.95,
                "min_p": 0.0,
                "max_tokens": st.cfg.default_max_tokens,
                "stream": true,
                "stop": [],
                "samplers": ["top_k", "top_p", "temperature"],
                "reasoning_in_content": false,
                "timings_per_token": false,
                "lora": []
            },
            "prompt": ""
        },
        "total_slots": 1,
        "model_path": st.cfg.model_name,
        "model_alias": st.cfg.model_name,
        "role": "model",
        "modalities": { "vision": st.cfg.has_vision, "audio": false, "video": false },
        "chat_template": "",
        "bos_token": "<|begin_of_text|>",
        "eos_token": "<|eot|>",
        "build_info": concat!("mgx ", env!("CARGO_PKG_VERSION")),
        "ui_settings": {}
    }))
    .into_response()
}

pub(super) async fn slots(State(st): State<Arc<AppState>>) -> Response {
    let s = st.stats.lock().map(|g| g.clone()).unwrap_or_default();
    axum::Json(json!([{
        "id": 0,
        "n_ctx": st.cfg.ctx,
        "is_processing": s.state != "idle",
        "speculative": st.cfg.has_dflash2,
        "spec_mode": if st.cfg.has_dflash2 { "dflash2" } else { "none" },
        "live": {
            "state": s.state,
            "active_slots": s.active_slots,
            "prompt_tokens": s.prompt_tokens,
            "cached_prompt_tokens": s.cached_prompt_tokens,
            "decoded_tokens": s.decoded_tokens,
            "prefill_tok_per_sec": s.prefill_tok_per_sec,
            "decode_tok_per_sec": s.decode_tok_per_sec,
            "avg_tok_per_step": s.avg_tok_per_step,
            "total_tokens_served": s.total_tokens_served,
            "total_requests": s.total_requests,
            "prefix_cache_entries": s.prefix_cache_entries,
            "prefix_cache_hits": s.prefix_cache_hits,
            "batch2_steps": s.batch2_steps,
            "batch3_steps": s.batch3_steps,
            "batch4_steps": s.batch4_steps,
        }
    }]))
    .into_response()
}

pub(super) async fn no_tools() -> Response {
    (
        StatusCode::FORBIDDEN,
        axum::Json(json!({"error": {"message": "server tools are not enabled", "type": "forbidden"}})),
    )
        .into_response()
}

pub(super) async fn no_streams() -> Response {
    axum::Json(json!([])).into_response()
}

pub(super) async fn webui_asset(State(st): State<Arc<AppState>>, uri: Uri) -> Response {
    let rel = uri.path().trim_start_matches('/');
    let rel = if rel.is_empty() { "index.html" } else { rel };
    if let Some(root) = st.cfg.webui_dir.as_deref() {
        let target = root.join(rel);
        let target = if target.is_file() { target } else { root.join("index.html") };
        if let Ok(bytes) = tokio::fs::read(&target).await {
            return bytes.into_response();
        }
        return StatusCode::NOT_FOUND.into_response();
    }
    let (file, name) = match EmbeddedAssets::get(rel) {
        Some(f) => (f, rel),
        None if !rel.contains('.') => match EmbeddedAssets::get("index.html") {
            Some(f) => (f, "index.html"),
            None => return StatusCode::NOT_FOUND.into_response(),
        },
        None => return StatusCode::NOT_FOUND.into_response(),
    };
    let mut res = file.data.into_owned().into_response();
    let h = res.headers_mut();
    if let Ok(v) = HeaderValue::from_str(file.metadata.mimetype()) {
        h.insert(header::CONTENT_TYPE, v);
    }
    let cache = if name.starts_with("_app/immutable/") {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
    res
}

async fn recv_until_disconnect(
    ev_rx: &mut mpsc::UnboundedReceiver<StreamEvent>,
    byte_tx: &mpsc::Sender<Result<Bytes, std::convert::Infallible>>,
) -> Option<StreamEvent> {
    let mut closed = std::pin::pin!(byte_tx.closed());
    std::future::poll_fn(|cx| {
        if closed.as_mut().poll(cx).is_ready() {
            return std::task::Poll::Ready(None);
        }
        ev_rx.poll_recv(cx)
    })
    .await
}

pub(super) async fn chat_completions(
    State(st): State<Arc<AppState>>,
    axum::Json(req): axum::Json<ChatReq>,
) -> Response {
    let model = req.model.unwrap_or_else(|| st.cfg.model_name.clone());
    let (msgs, images) = match parse_openai_messages(&req.messages, st.cfg.has_vision) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({"error": {"message": format!("{e:#}")}})),
            )
                .into_response();
        }
    };

    let kw_no_think = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        .map(|b| !b);
    let max_reasoning_tokens = req.max_reasoning_tokens.or_else(|| {
        req.chat_template_kwargs
            .as_ref()
            .and_then(|v| {
                v.get("max_reasoning_tokens")
                    .or_else(|| v.get("thinking_budget"))
                    .or_else(|| v.get("reasoning_budget"))
            })
            .and_then(Value::as_u64)
            .map(|n| n as usize)
    });
    let eff_str = req.reasoning_effort.as_deref();
    let no_think = if max_reasoning_tokens == Some(0) || matches!(eff_str, Some("none" | "off")) {
        true
    } else if let Some(b) = req.enable_thinking {
        !b
    } else if let Some(nt) = kw_no_think {
        nt
    } else {
        st.cfg.default_no_think
    };
    let effort = eff_str
        .and_then(ReasoningEffort::from_str_opt)
        .unwrap_or(st.cfg.default_effort);

    let tool_choice = match req.tool_choice.as_ref() {
        Some(v) => match ToolChoice::from_openai_value(v) {
            Ok(tc) => tc,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    axum::Json(json!({"error": {"message": e}})),
                )
                    .into_response();
            }
        },
        None => ToolChoice::Auto,
    };
    let resolved_tools = match resolve_tools_for_choice(req.tools.as_deref(), &tool_choice) {
        Ok(ts) => ts,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({"error": {"message": e}})),
            )
                .into_response();
        }
    };
    let tools_slice = resolved_tools.as_deref();
    let has_tools = tools_slice.is_some_and(|t| !t.is_empty());
    let forced_recipient = tool_choice.forced_name().map(str::to_string);
    let force_user_recipient = no_think && (!has_tools || forced_recipient.is_some());
    let tool_schemas = extract_tool_param_schemas(tools_slice);

    let rendered = render_chat_prompt_with_tool_choice(
        &msgs,
        tools_slice,
        &tool_choice,
        effort,
        force_user_recipient,
    );
    let prompt_ids: Vec<u32> = match st.tok.encode(rendered.as_str(), &EncodeOptions::no_specials()).wait() {
        Ok(encs) => encs[0].ids().to_vec(),
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({"error": {"message": format!("encode: {e}")}})),
            )
                .into_response();
        }
    };

    let def = SampleParams::default();
    let params = SampleParams {
        temperature: req.temperature.unwrap_or(def.temperature),
        top_p: req.top_p.unwrap_or(def.top_p),
        top_k: req.top_k.unwrap_or(def.top_k),
        seed: req.seed.unwrap_or_else(|| unix_ts() ^ 0x517c_c1b7),
    };
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(st.cfg.default_max_tokens);
    let stop = parse_stop(req.stop.as_ref());

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    if st
        .job_tx
        .send(GenJob {
            prompt_ids,
            images,
            max_tokens,
            max_reasoning_tokens: max_reasoning_tokens.filter(|&n| n > 0),
            force_user_recipient,
            forced_recipient,
            tool_schemas,
            response_format: req.response_format,
            params,
            stop,
            tx: ev_tx,
        })
        .is_err()
    {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(json!({"error": {"message": "engine worker offline"}})),
        )
            .into_response();
    }

    let id = req_id("chatcmpl");
    let created = unix_ts();

    if req.stream {
        let (byte_tx, byte_rx) = mpsc::channel::<Result<Bytes, std::convert::Infallible>>(64);
        tokio::spawn(async move {
            let mut sent_role = false;
            while let Some(ev) = recv_until_disconnect(&mut ev_rx, &byte_tx).await {
                match ev {
                    StreamEvent::Delta { reasoning, content } => {
                        let mut delta = serde_json::Map::new();
                        if !sent_role {
                            delta.insert("role".into(), json!("assistant"));
                            sent_role = true;
                        }
                        if !reasoning.is_empty() {
                            delta.insert("reasoning_content".into(), json!(reasoning));
                        }
                        if !content.is_empty() {
                            delta.insert("content".into(), json!(content));
                        }
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": delta,
                                "finish_reason": null
                            }]
                        });
                        let s = format!("data: {}\n\n", chunk);
                        if byte_tx.send(Ok(Bytes::from(s))).await.is_err() {
                            return;
                        }
                    }
                    StreamEvent::ToolCall {
                        index,
                        id: tc_id,
                        name,
                        arguments,
                    } => {
                        let mut delta = serde_json::Map::new();
                        if !sent_role {
                            delta.insert("role".into(), json!("assistant"));
                            sent_role = true;
                        }
                        delta.insert(
                            "tool_calls".into(),
                            json!([{
                                "index": index,
                                "id": tc_id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": arguments
                                }
                            }]),
                        );
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": delta,
                                "finish_reason": null
                            }]
                        });
                        let s = format!("data: {}\n\n", chunk);
                        if byte_tx.send(Ok(Bytes::from(s))).await.is_err() {
                            return;
                        }
                    }
                    StreamEvent::Done {
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                        prefill_ms,
                        decode_ms,
                        avg_tok_per_step,
                        finish_reason,
                    } => {
                        let prompt_new = prompt_tokens.saturating_sub(cached_tokens);
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": finish_reason
                            }],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                                "prompt_tokens_details": { "cached_tokens": cached_tokens }
                            },
                            "timings": {
                                "cache_n": cached_tokens,
                                "prompt_n": prompt_new,
                                "prompt_ms": prefill_ms,
                                "prompt_per_second": (prompt_new as f64) / (prefill_ms / 1e3).max(1e-6),
                                "predicted_n": completion_tokens,
                                "predicted_ms": decode_ms,
                                "predicted_per_second": (completion_tokens as f64) / (decode_ms / 1e3).max(1e-6),
                                "avg_tok_per_step": avg_tok_per_step,
                            }
                        });
                        let _ = byte_tx.send(Ok(Bytes::from(format!("data: {}\n\n", chunk)))).await;
                        let _ = byte_tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                        return;
                    }
                    StreamEvent::Error(msg) => {
                        let chunk = json!({"error": {"message": msg}});
                        let _ = byte_tx.send(Ok(Bytes::from(format!("data: {}\n\n", chunk)))).await;
                        let _ = byte_tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                        return;
                    }
                }
            }
        });
        let stream = tokio_stream::wrappers::ReceiverStream::new(byte_rx);
        let mut res = Response::new(Body::from_stream(stream));
        let h = res.headers_mut();
        h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        res
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls_out: Vec<Value> = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            match ev {
                StreamEvent::Delta { reasoning: r, content: c } => {
                    reasoning.push_str(&r);
                    content.push_str(&c);
                }
                StreamEvent::ToolCall {
                    id: tc_id,
                    name,
                    arguments,
                    ..
                } => {
                    tool_calls_out.push(json!({
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": arguments
                        }
                    }));
                }
                StreamEvent::Done {
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    prefill_ms,
                    decode_ms,
                    avg_tok_per_step,
                    finish_reason,
                } => {
                    let prompt_new = prompt_tokens.saturating_sub(cached_tokens);
                    let mut msg = serde_json::Map::new();
                    msg.insert("role".into(), json!("assistant"));
                    if content.is_empty() && !tool_calls_out.is_empty() {
                        msg.insert("content".into(), Value::Null);
                    } else {
                        msg.insert("content".into(), json!(content));
                    }
                    if !reasoning.is_empty() {
                        msg.insert("reasoning_content".into(), json!(reasoning));
                    }
                    if !tool_calls_out.is_empty() {
                        msg.insert("tool_calls".into(), Value::Array(tool_calls_out));
                    }
                    return axum::Json(json!({
                        "id": id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "message": msg,
                            "finish_reason": finish_reason
                        }],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "prompt_tokens_details": { "cached_tokens": cached_tokens }
                        },
                        "timings": {
                            "cache_n": cached_tokens,
                            "prompt_n": prompt_new,
                            "prompt_ms": prefill_ms,
                            "prompt_per_second": (prompt_new as f64) / (prefill_ms / 1e3).max(1e-6),
                            "predicted_n": completion_tokens,
                            "predicted_ms": decode_ms,
                            "predicted_per_second": (completion_tokens as f64) / (decode_ms / 1e3).max(1e-6),
                            "avg_tok_per_step": avg_tok_per_step,
                        }
                    }))
                    .into_response();
                }
                StreamEvent::Error(e) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        axum::Json(json!({"error": {"message": e}})),
                    )
                        .into_response();
                }
            }
        }
        StatusCode::INTERNAL_SERVER_ERROR.into_response()
    }
}

#[derive(Debug, Deserialize)]
pub(super) struct ResponsesReq {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    instructions: Option<String>,
    input: Value,
    #[serde(default)]
    stream: bool,
    #[serde(default, alias = "max_tokens")]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    reasoning: Option<Value>,
    #[serde(default, alias = "thinking_budget", alias = "reasoning_budget")]
    max_reasoning_tokens: Option<usize>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    text: Option<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
}

fn parse_responses_input(
    instructions: Option<&str>,
    input: &Value,
    vision_enabled: bool,
) -> Result<(Vec<ChatMessage>, Vec<ImageInput>)> {
    let mut msgs = Vec::new();
    let mut images = Vec::new();
    if let Some(inst) = instructions.filter(|s| !s.is_empty()) {
        msgs.push(ChatMessage {
            role: "system".into(),
            content: inst.to_string(),
            ..Default::default()
        });
    }
    match input {
        Value::String(s) => {
            msgs.push(ChatMessage {
                role: "user".into(),
                content: s.clone(),
                ..Default::default()
            });
        }
        Value::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                if let Some(s) = item.as_str() {
                    msgs.push(ChatMessage {
                        role: "user".into(),
                        content: s.to_string(),
                        ..Default::default()
                    });
                    continue;
                }
                let itype = item.get("type").and_then(Value::as_str).unwrap_or("");
                match itype {
                    "function_call" => {
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("call_resp_{idx}"));
                        let arguments = match item.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => {
                                serde_json::to_string(other).unwrap_or_else(|_| "{}".into())
                            }
                            None => "{}".into(),
                        };
                        msgs.push(ChatMessage {
                            role: "assistant".into(),
                            tool_calls: vec![ToolCall {
                                id: call_id,
                                name,
                                arguments,
                            }],
                            ..Default::default()
                        });
                    }
                    "function_call_output" => {
                        let call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .map(str::to_string);
                        let content = match item.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => extract_content_and_images(other, vision_enabled, &mut images)?,
                            None => String::new(),
                        };
                        msgs.push(ChatMessage {
                            role: "tool".into(),
                            content,
                            tool_call_id: call_id,
                            ..Default::default()
                        });
                    }
                    "reasoning" => {}
                    _ => {
                        let mut role = item
                            .get("role")
                            .and_then(Value::as_str)
                            .unwrap_or("user")
                            .to_string();
                        if role == "developer" {
                            role = "system".into();
                        }
                        let content = match item.get("content") {
                            Some(c) => extract_content_and_images(c, vision_enabled, &mut images)?,
                            None => String::new(),
                        };
                        msgs.push(ChatMessage {
                            role,
                            content,
                            ..Default::default()
                        });
                    }
                }
            }
        }
        other => {
            let content = extract_content_and_images(other, vision_enabled, &mut images)?;
            msgs.push(ChatMessage {
                role: "user".into(),
                content,
                ..Default::default()
            });
        }
    }
    Ok((msgs, images))
}

#[allow(clippy::too_many_arguments)]
fn build_response_json(
    id: &str,
    msg_id: &str,
    created: u64,
    model: &str,
    status: &str,
    reasoning: &str,
    content: &str,
    tool_calls: &[Value],
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
) -> Value {
    let mut output: Vec<Value> = Vec::new();
    if !reasoning.is_empty() {
        output.push(json!({
            "id": format!("rs_{id}"),
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": reasoning}]
        }));
    }
    if !content.is_empty() || tool_calls.is_empty() {
        output.push(json!({
            "id": msg_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": content,
                "annotations": []
            }]
        }));
    }
    output.extend_from_slice(tool_calls);
    json!({
        "id": id,
        "object": "response",
        "created_at": created,
        "status": status,
        "model": model,
        "output": output,
        "output_text": content,
        "usage": {
            "input_tokens": prompt_tokens,
            "input_tokens_details": { "cached_tokens": cached_tokens },
            "output_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        }
    })
}

pub(super) async fn openai_responses(
    State(st): State<Arc<AppState>>,
    axum::Json(req): axum::Json<ResponsesReq>,
) -> Response {
    let model = req.model.unwrap_or_else(|| st.cfg.model_name.clone());
    let (msgs, images) = match parse_responses_input(
        req.instructions.as_deref(),
        &req.input,
        st.cfg.has_vision,
    ) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({"error": {"message": format!("{e:#}"), "type": "invalid_request_error"}})),
            )
                .into_response();
        }
    };

    let eff_str = req
        .reasoning
        .as_ref()
        .and_then(|v| v.get("effort"))
        .and_then(Value::as_str);
    let max_reasoning_tokens = req.max_reasoning_tokens.or_else(|| {
        req.reasoning
            .as_ref()
            .and_then(|v| v.get("max_tokens").or_else(|| v.get("budget_tokens")))
            .and_then(Value::as_u64)
            .map(|n| n as usize)
    });
    let no_think = if max_reasoning_tokens == Some(0) || matches!(eff_str, Some("none" | "off")) {
        true
    } else if let Some(b) = req.enable_thinking {
        !b
    } else {
        st.cfg.default_no_think
    };
    let effort = eff_str
        .and_then(ReasoningEffort::from_str_opt)
        .unwrap_or(st.cfg.default_effort);

    let norm_tools = req.tools.as_deref().map(normalize_anthropic_tools);
    let tool_choice = match req.tool_choice.as_ref() {
        Some(v) => match ToolChoice::from_openai_value(v) {
            Ok(tc) => tc,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    axum::Json(json!({"error": {"message": e, "type": "invalid_request_error"}})),
                )
                    .into_response();
            }
        },
        None => ToolChoice::Auto,
    };
    let resolved_tools = match resolve_tools_for_choice(norm_tools.as_deref(), &tool_choice) {
        Ok(ts) => ts,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({"error": {"message": e, "type": "invalid_request_error"}})),
            )
                .into_response();
        }
    };
    let tools_slice = resolved_tools.as_deref();
    let has_tools = tools_slice.is_some_and(|t| !t.is_empty());
    let forced_recipient = tool_choice.forced_name().map(str::to_string);
    let force_user_recipient = no_think && (!has_tools || forced_recipient.is_some());
    let tool_schemas = extract_tool_param_schemas(tools_slice);
    let response_format = req
        .text
        .as_ref()
        .and_then(|t| t.get("format"))
        .cloned();

    let rendered = render_chat_prompt_with_tool_choice(
        &msgs,
        tools_slice,
        &tool_choice,
        effort,
        force_user_recipient,
    );
    let prompt_ids: Vec<u32> = match st.tok.encode(rendered.as_str(), &EncodeOptions::no_specials()).wait() {
        Ok(encs) => encs[0].ids().to_vec(),
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({"error": {"message": format!("encode: {e}"), "type": "invalid_request_error"}})),
            )
                .into_response();
        }
    };

    let def = SampleParams::default();
    let params = SampleParams {
        temperature: req.temperature.unwrap_or(def.temperature),
        top_p: req.top_p.unwrap_or(def.top_p),
        top_k: req.top_k.unwrap_or(def.top_k),
        seed: req.seed.unwrap_or_else(|| unix_ts() ^ 0x9e37_79b9),
    };
    let max_tokens = req.max_output_tokens.unwrap_or(st.cfg.default_max_tokens);
    let stop = parse_stop(req.stop.as_ref());

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    if st
        .job_tx
        .send(GenJob {
            prompt_ids,
            images,
            max_tokens,
            max_reasoning_tokens: max_reasoning_tokens.filter(|&n| n > 0),
            force_user_recipient,
            forced_recipient,
            tool_schemas,
            response_format,
            params,
            stop,
            tx: ev_tx,
        })
        .is_err()
    {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(json!({"error": {"message": "engine worker offline"}})),
        )
            .into_response();
    }

    let id = req_id("resp");
    let msg_id = req_id("msg");
    let created = unix_ts();

    if req.stream {
        let (byte_tx, byte_rx) = mpsc::channel::<Result<Bytes, std::convert::Infallible>>(64);
        tokio::spawn(async move {
            let created_ev = json!({
                "type": "response.created",
                "response": {
                    "id": id,
                    "object": "response",
                    "created_at": created,
                    "status": "in_progress",
                    "model": model,
                    "output": []
                }
            });
            if byte_tx
                .send(Ok(Bytes::from(format!("event: response.created\ndata: {created_ev}\n\n"))))
                .await
                .is_err()
            {
                return;
            }
            let mut reasoning = String::new();
            let mut content = String::new();
            let mut tool_calls_out: Vec<Value> = Vec::new();
            let mut msg_added = false;
            let mut out_idx: usize = 0;

            while let Some(ev) = recv_until_disconnect(&mut ev_rx, &byte_tx).await {
                match ev {
                    StreamEvent::Delta { reasoning: r, content: c } => {
                        if !r.is_empty() {
                            reasoning.push_str(&r);
                            let ev_j = json!({
                                "type": "response.reasoning_summary_text.delta",
                                "item_id": format!("rs_{id}"),
                                "output_index": 0,
                                "summary_index": 0,
                                "delta": r
                            });
                            if byte_tx
                                .send(Ok(Bytes::from(format!("event: response.reasoning_summary_text.delta\ndata: {ev_j}\n\n"))))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                        if !c.is_empty() {
                            if !msg_added {
                                msg_added = true;
                                let idx = if reasoning.is_empty() { 0 } else { 1 };
                                out_idx = idx;
                                let add_ev = json!({
                                    "type": "response.output_item.added",
                                    "output_index": idx,
                                    "item": {
                                        "id": msg_id,
                                        "type": "message",
                                        "status": "in_progress",
                                        "role": "assistant",
                                        "content": []
                                    }
                                });
                                if byte_tx
                                    .send(Ok(Bytes::from(format!("event: response.output_item.added\ndata: {add_ev}\n\n"))))
                                    .await
                                    .is_err()
                                {
                                    return;
                                }
                            }
                            content.push_str(&c);
                            let ev_j = json!({
                                "type": "response.output_text.delta",
                                "item_id": msg_id,
                                "output_index": out_idx,
                                "content_index": 0,
                                "delta": c
                            });
                            if byte_tx
                                .send(Ok(Bytes::from(format!("event: response.output_text.delta\ndata: {ev_j}\n\n"))))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                    }
                    StreamEvent::ToolCall { id: tc_id, name, arguments, .. } => {
                        let fc_item = json!({
                            "id": format!("fc_{tc_id}"),
                            "type": "function_call",
                            "status": "completed",
                            "call_id": tc_id,
                            "name": name,
                            "arguments": arguments
                        });
                        let idx = (if reasoning.is_empty() { 0 } else { 1 })
                            + (if msg_added { 1 } else { 0 })
                            + tool_calls_out.len();
                        tool_calls_out.push(fc_item.clone());
                        let add_ev = json!({
                            "type": "response.output_item.done",
                            "output_index": idx,
                            "item": fc_item
                        });
                        if byte_tx
                            .send(Ok(Bytes::from(format!("event: response.output_item.done\ndata: {add_ev}\n\n"))))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    StreamEvent::Done {
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                        finish_reason,
                        ..
                    } => {
                        if msg_added {
                            let done_txt = json!({
                                "type": "response.output_text.done",
                                "item_id": msg_id,
                                "output_index": out_idx,
                                "content_index": 0,
                                "text": content
                            });
                            let _ = byte_tx
                                .send(Ok(Bytes::from(format!("event: response.output_text.done\ndata: {done_txt}\n\n"))))
                                .await;
                        }
                        let status = if finish_reason == "length" { "incomplete" } else { "completed" };
                        let resp = build_response_json(
                            &id,
                            &msg_id,
                            created,
                            &model,
                            status,
                            &reasoning,
                            &content,
                            &tool_calls_out,
                            prompt_tokens,
                            cached_tokens,
                            completion_tokens,
                        );
                        let done_ev = json!({
                            "type": "response.completed",
                            "response": resp
                        });
                        let _ = byte_tx
                            .send(Ok(Bytes::from(format!("event: response.completed\ndata: {done_ev}\n\n"))))
                            .await;
                        return;
                    }
                    StreamEvent::Error(e) => {
                        let err_ev = json!({"type": "error", "error": {"message": e}});
                        let _ = byte_tx
                            .send(Ok(Bytes::from(format!("event: error\ndata: {err_ev}\n\n"))))
                            .await;
                        return;
                    }
                }
            }
        });
        let stream = tokio_stream::wrappers::ReceiverStream::new(byte_rx);
        let mut res = Response::new(Body::from_stream(stream));
        let h = res.headers_mut();
        h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        res
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls_out: Vec<Value> = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            match ev {
                StreamEvent::Delta { reasoning: r, content: c } => {
                    reasoning.push_str(&r);
                    content.push_str(&c);
                }
                StreamEvent::ToolCall { id: tc_id, name, arguments, .. } => {
                    tool_calls_out.push(json!({
                        "id": format!("fc_{tc_id}"),
                        "type": "function_call",
                        "status": "completed",
                        "call_id": tc_id,
                        "name": name,
                        "arguments": arguments
                    }));
                }
                StreamEvent::Done {
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    finish_reason,
                    ..
                } => {
                    let status = if finish_reason == "length" { "incomplete" } else { "completed" };
                    let resp = build_response_json(
                        &id,
                        &msg_id,
                        created,
                        &model,
                        status,
                        &reasoning,
                        &content,
                        &tool_calls_out,
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                    );
                    return axum::Json(resp).into_response();
                }
                StreamEvent::Error(e) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        axum::Json(json!({"error": {"message": e}})),
                    )
                        .into_response();
                }
            }
        }
        StatusCode::INTERNAL_SERVER_ERROR.into_response()
    }
}

#[derive(Debug, Deserialize)]
pub(super) struct AnthropicReq {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<Value>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default, alias = "thinking_budget", alias = "reasoning_budget")]
    max_reasoning_tokens: Option<usize>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
}

pub(super) async fn anthropic_messages(
    State(st): State<Arc<AppState>>,
    axum::Json(req): axum::Json<AnthropicReq>,
) -> Response {
    let model = req.model.unwrap_or_else(|| st.cfg.model_name.clone());
    let mut msgs = Vec::new();
    if let Some(sys) = &req.system {
        let s = extract_text(sys);
        if !s.is_empty() {
            msgs.push(ChatMessage {
                role: "system".into(),
                content: s,
                ..Default::default()
            });
        }
    }
    let (parsed_msgs, images) = match parse_openai_messages(&req.messages, st.cfg.has_vision) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": format!("{e:#}")}})),
            )
                .into_response();
        }
    };
    msgs.extend(parsed_msgs);

    let max_reasoning_tokens = req.max_reasoning_tokens.or_else(|| {
        req.thinking
            .as_ref()
            .and_then(|v| v.get("budget_tokens"))
            .and_then(Value::as_u64)
            .map(|n| n as usize)
    });
    let no_think = if max_reasoning_tokens == Some(0) {
        true
    } else {
        match req.thinking.as_ref().and_then(|v| v.get("type")).and_then(|v| v.as_str()) {
            Some("disabled") => true,
            Some("enabled") => false,
            _ => st.cfg.default_no_think,
        }
    };
    let norm_tools = req.tools.as_deref().map(normalize_anthropic_tools);
    let tool_choice = match req.tool_choice.as_ref() {
        Some(v) => match ToolChoice::from_anthropic_value(v) {
            Ok(tc) => tc,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    axum::Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": e}})),
                )
                    .into_response();
            }
        },
        None => ToolChoice::Auto,
    };
    let resolved_tools = match resolve_tools_for_choice(norm_tools.as_deref(), &tool_choice) {
        Ok(ts) => ts,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": e}})),
            )
                .into_response();
        }
    };
    let tools_slice = resolved_tools.as_deref();
    let has_tools = tools_slice.is_some_and(|t| !t.is_empty());
    let forced_recipient = tool_choice.forced_name().map(str::to_string);
    let force_user_recipient = no_think && (!has_tools || forced_recipient.is_some());
    let tool_schemas = if has_tools {
        extract_tool_param_schemas(tools_slice)
    } else {
        ToolParamSchemas::new()
    };
    let rendered = render_chat_prompt_with_tool_choice(
        &msgs,
        tools_slice,
        &tool_choice,
        st.cfg.default_effort,
        force_user_recipient,
    );
    let prompt_ids: Vec<u32> = match st.tok.encode(rendered.as_str(), &EncodeOptions::no_specials()).wait() {
        Ok(encs) => encs[0].ids().to_vec(),
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": format!("{e}")}})),
            )
                .into_response();
        }
    };

    let def = SampleParams::default();
    let params = SampleParams {
        temperature: req.temperature.unwrap_or(def.temperature),
        top_p: req.top_p.unwrap_or(def.top_p),
        top_k: req.top_k.unwrap_or(def.top_k),
        seed: unix_ts() ^ 0x2545_f491,
    };
    let max_tokens = req.max_tokens.unwrap_or(st.cfg.default_max_tokens);
    let stop = req.stop_sequences.unwrap_or_default();

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    if st
        .job_tx
        .send(GenJob {
            prompt_ids,
            images,
            max_tokens,
            max_reasoning_tokens: max_reasoning_tokens.filter(|&n| n > 0),
            force_user_recipient,
            forced_recipient,
            tool_schemas,
            response_format: None,
            params,
            stop,
            tx: ev_tx,
        })
        .is_err()
    {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }

    let id = req_id("msg");
    if req.stream {
        let (byte_tx, byte_rx) = mpsc::channel::<Result<Bytes, std::convert::Infallible>>(64);
        tokio::spawn(async move {
            let start = json!({
                "type": "message_start",
                "message": {
                    "id": id, "type": "message", "role": "assistant",
                    "model": model, "content": [], "stop_reason": null,
                    "usage": {"input_tokens": 0, "output_tokens": 0}
                }
            });
            let _ = byte_tx.send(Ok(Bytes::from(format!("event: message_start\ndata: {start}\n\n")))).await;
            let mut block_idx: usize = 0;
            let mut cur_kind: Option<&'static str> = None;

            while let Some(ev) = recv_until_disconnect(&mut ev_rx, &byte_tx).await {
                match ev {
                    StreamEvent::Delta { reasoning, content } => {
                        for (kind, text) in [("thinking", reasoning), ("text", content)] {
                            if text.is_empty() {
                                continue;
                            }
                            if cur_kind != Some(kind) {
                                if cur_kind.is_some() {
                                    let stop_ev = json!({"type": "content_block_stop", "index": block_idx});
                                    let _ = byte_tx.send(Ok(Bytes::from(format!("event: content_block_stop\ndata: {stop_ev}\n\n")))).await;
                                    block_idx += 1;
                                }
                                let cb = if kind == "thinking" {
                                    json!({"type": "thinking", "thinking": ""})
                                } else {
                                    json!({"type": "text", "text": ""})
                                };
                                let st_ev = json!({"type": "content_block_start", "index": block_idx, "content_block": cb});
                                let _ = byte_tx.send(Ok(Bytes::from(format!("event: content_block_start\ndata: {st_ev}\n\n")))).await;
                                cur_kind = Some(kind);
                            }
                            let delta = if kind == "thinking" {
                                json!({"type": "thinking_delta", "thinking": text})
                            } else {
                                json!({"type": "text_delta", "text": text})
                            };
                            let d_ev = json!({"type": "content_block_delta", "index": block_idx, "delta": delta});
                            if byte_tx.send(Ok(Bytes::from(format!("event: content_block_delta\ndata: {d_ev}\n\n")))).await.is_err() {
                                return;
                            }
                        }
                    }
                    StreamEvent::ToolCall { id: tc_id, name, arguments, .. } => {
                        if cur_kind.is_some() {
                            let stop_ev = json!({"type": "content_block_stop", "index": block_idx});
                            let _ = byte_tx.send(Ok(Bytes::from(format!("event: content_block_stop\ndata: {stop_ev}\n\n")))).await;
                            block_idx += 1;
                            cur_kind = None;
                        }
                        let st_ev = json!({"type": "content_block_start", "index": block_idx, "content_block": {"type": "tool_use", "id": tc_id, "name": name, "input": {}}});
                        let _ = byte_tx.send(Ok(Bytes::from(format!("event: content_block_start\ndata: {st_ev}\n\n")))).await;
                        let d_ev = json!({"type": "content_block_delta", "index": block_idx, "delta": {"type": "input_json_delta", "partial_json": arguments}});
                        let _ = byte_tx.send(Ok(Bytes::from(format!("event: content_block_delta\ndata: {d_ev}\n\n")))).await;
                        let stop_ev = json!({"type": "content_block_stop", "index": block_idx});
                        let _ = byte_tx.send(Ok(Bytes::from(format!("event: content_block_stop\ndata: {stop_ev}\n\n")))).await;
                        block_idx += 1;
                    }
                    StreamEvent::Done { prompt_tokens, completion_tokens, finish_reason, .. } => {
                        if cur_kind.is_some() {
                            let stop_ev = json!({"type": "content_block_stop", "index": block_idx});
                            let _ = byte_tx.send(Ok(Bytes::from(format!("event: content_block_stop\ndata: {stop_ev}\n\n")))).await;
                        }
                        let sr = if finish_reason == "tool_calls" { "tool_use" } else if finish_reason == "length" { "max_tokens" } else { "end_turn" };
                        let md = json!({
                            "type": "message_delta",
                            "delta": {"stop_reason": sr, "stop_sequence": null},
                            "usage": {"input_tokens": prompt_tokens, "output_tokens": completion_tokens}
                        });
                        let _ = byte_tx.send(Ok(Bytes::from(format!("event: message_delta\ndata: {md}\n\n")))).await;
                        let _ = byte_tx.send(Ok(Bytes::from_static(b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"))).await;
                        return;
                    }
                    StreamEvent::Error(e) => {
                        let err = json!({"type": "error", "error": {"type": "api_error", "message": e}});
                        let _ = byte_tx.send(Ok(Bytes::from(format!("event: error\ndata: {err}\n\n")))).await;
                        return;
                    }
                }
            }
        });
        let stream = tokio_stream::wrappers::ReceiverStream::new(byte_rx);
        let mut res = Response::new(Body::from_stream(stream));
        let h = res.headers_mut();
        h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        res
    } else {
        let mut thinking = String::new();
        let mut text = String::new();
        let mut tool_uses: Vec<Value> = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            match ev {
                StreamEvent::Delta { reasoning, content } => {
                    thinking.push_str(&reasoning);
                    text.push_str(&content);
                }
                StreamEvent::ToolCall { id: tc_id, name, arguments, .. } => {
                    let input: Value = serde_json::from_str(&arguments).unwrap_or_else(|_| json!({}));
                    tool_uses.push(json!({"type": "tool_use", "id": tc_id, "name": name, "input": input}));
                }
                StreamEvent::Done { prompt_tokens, completion_tokens, finish_reason, .. } => {
                    let mut blocks = Vec::new();
                    if !thinking.is_empty() {
                        blocks.push(json!({"type": "thinking", "thinking": thinking}));
                    }
                    if !text.is_empty() || tool_uses.is_empty() {
                        blocks.push(json!({"type": "text", "text": text}));
                    }
                    blocks.extend(tool_uses);
                    let sr = if finish_reason == "tool_calls" { "tool_use" } else if finish_reason == "length" { "max_tokens" } else { "end_turn" };
                    return axum::Json(json!({
                        "id": id,
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": blocks,
                        "stop_reason": sr,
                        "usage": {
                            "input_tokens": prompt_tokens,
                            "output_tokens": completion_tokens
                        }
                    }))
                    .into_response();
                }
                StreamEvent::Error(e) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        axum::Json(json!({"type": "error", "error": {"type": "api_error", "message": e}})),
                    )
                        .into_response();
                }
            }
        }
        StatusCode::INTERNAL_SERVER_ERROR.into_response()
    }
}
