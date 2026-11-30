use std::convert::Infallible;
use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use inference_scheduler::{InferenceRequest, RequestCompletionStats, SamplingParams, TokenEvent};
use inference_tokenizer::StreamingDetokenizer;
use serde_json::json;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;
use uuid::Uuid;

use crate::openai::{
    format_chat_prompt, resolve_agent_metadata, AgentDagSubmitRequest, ChatChoice,
    ChatCompletionRequest, ChatCompletionResponse, ChatMessage, CompletionChoice,
    CompletionRequest, CompletionResponse, UsageStats,
};
use crate::sse::format_chat_sse_chunk;
use crate::{AppState, ServerBackend};

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(prometheus_metrics))
        .route("/v1/stats", get(json_stats))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/agent/dag", post(submit_agent_dag))
        .route("/v1/agent/sessions/{session_id}", get(get_session))
        .with_state(state)
}

async fn health(State(state): State<AppState>) -> impl IntoResponse {
    match &state.backend {
        ServerBackend::Native(engine) => {
            let info = engine.backend_info();
            let pool = engine.pool_stats();
            Json(json!({
                "status": "ok",
                "backend": info,
                "kv_pool": pool,
            }))
        }
        ServerBackend::Proxy(proxy) => Json(json!({
            "status": "ok",
            "mode": "acaas-proxy",
            "upstream_url": proxy.cfg.upstream_url,
            "upstream_engine": proxy.cfg.upstream_engine.as_str(),
            "inflight": proxy.active_inflight(),
        })),
    }
}

async fn prometheus_metrics(State(state): State<AppState>) -> impl IntoResponse {
    let text = match &state.backend {
        ServerBackend::Native(engine) => engine.metrics().export_prometheus(),
        ServerBackend::Proxy(proxy) => proxy.metrics.export_prometheus(),
    };
    (
        StatusCode::OK,
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        text,
    )
}

async fn json_stats(State(state): State<AppState>) -> impl IntoResponse {
    match &state.backend {
        ServerBackend::Native(engine) => Json(json!({
            "metrics": engine.metrics_snapshot(),
            "kv_pool": engine.pool_stats(),
            "backend": engine.backend_info(),
        })),
        ServerBackend::Proxy(proxy) => Json(proxy.stats_json()),
    }
}

async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_name,
            "object": "model",
            "owned_by": "agent-infer"
        }]
    }))
}

async fn get_session(
    State(state): State<AppState>,
    Path(session_id): Path<String>,
) -> impl IntoResponse {
    let nodes = match &state.backend {
        ServerBackend::Native(engine) => engine.session_snapshot(&session_id),
        ServerBackend::Proxy(proxy) => proxy.session_snapshot(&session_id),
    };
    Json(json!({
        "session_id": session_id,
        "nodes": nodes.into_iter().map(|(id, st, cp)| json!({
            "request_id": id,
            "state": st,
            "critical_path_units": cp,
        })).collect::<Vec<_>>()
    }))
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(raw_body): Json<serde_json::Value>,
) -> Response {
    let engine = match &state.backend {
        ServerBackend::Proxy(proxy) => {
            return proxy
                .handle_openai_proxy("/v1/chat/completions", headers, raw_body, None)
                .await;
        }
        ServerBackend::Native(e) => e,
    };
    let req: ChatCompletionRequest = match serde_json::from_value(raw_body) {
        Ok(r) => r,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    let prompt = format_chat_prompt(&req.messages);
    let agent = resolve_agent_metadata(req.agent_metadata, &headers);
    let req_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let prompt_tokens = match state.tokenizer.encode(&prompt, false) {
        Ok(t) => t,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };

    let inf_req = InferenceRequest {
        request_id: req_id.clone(),
        prompt_tokens,
        sampling: SamplingParams {
            max_tokens: req.max_tokens.max(1),
            temperature: req.temperature.unwrap_or(0.0),
            top_p: req.top_p.unwrap_or(1.0),
        },
        eos_token_id: state.tokenizer.eos_token_id(),
        agent,
    };

    let handle = match engine.submit(inf_req) {
        Ok(h) => h,
        Err(e) => {
            return (
                StatusCode::TOO_MANY_REQUESTS,
                [("retry-after", "1")],
                e.to_string(),
            )
                .into_response();
        }
    };

    if req.stream {
        return stream_chat_response(state, req_id, handle).into_response();
    }

    match collect_full_response(&state, handle).await {
        Ok((text, finish_reason, stats)) => {
            let body = ChatCompletionResponse {
                id: req_id,
                object: "chat.completion",
                model: req.model.unwrap_or_else(|| state.model_name.clone()),
                choices: vec![ChatChoice {
                    index: 0,
                    message: ChatMessage {
                        role: "assistant".to_string(),
                        content: text,
                    },
                    finish_reason,
                }],
                usage: UsageStats {
                    prompt_tokens: stats.prompt_tokens,
                    completion_tokens: stats.generated_tokens,
                    total_tokens: stats.prompt_tokens + stats.generated_tokens,
                    prefix_hit_tokens: stats.prefix_hit_tokens,
                    server_ttft_us: stats.ttft_us,
                    server_tpot_us: stats.tpot_us,
                    server_e2e_us: stats.e2e_us,
                    server_scheduler_overhead_us: stats.scheduler_overhead_us,
                },
            };
            let mut resp = Json(body).into_response();
            attach_server_timing_headers(resp.headers_mut(), &stats);
            resp
        }
        Err((code, msg)) => (code, msg).into_response(),
    }
}

async fn completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(raw_body): Json<serde_json::Value>,
) -> Response {
    let engine = match &state.backend {
        ServerBackend::Proxy(proxy) => {
            return proxy
                .handle_openai_proxy("/v1/completions", headers, raw_body, None)
                .await;
        }
        ServerBackend::Native(e) => e,
    };
    let req: CompletionRequest = match serde_json::from_value(raw_body) {
        Ok(r) => r,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    let agent = resolve_agent_metadata(req.agent_metadata, &headers);
    let req_id = format!("cmpl-{}", Uuid::new_v4().simple());
    let prompt_tokens = match state.tokenizer.encode(&req.prompt, false) {
        Ok(t) => t,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };

    let inf_req = InferenceRequest {
        request_id: req_id.clone(),
        prompt_tokens,
        sampling: SamplingParams {
            max_tokens: req.max_tokens.max(1),
            temperature: req.temperature.unwrap_or(0.0),
            top_p: req.top_p.unwrap_or(1.0),
        },
        eos_token_id: state.tokenizer.eos_token_id(),
        agent,
    };

    let handle = match engine.submit(inf_req) {
        Ok(h) => h,
        Err(e) => {
            return (
                StatusCode::TOO_MANY_REQUESTS,
                [("retry-after", "1")],
                e.to_string(),
            )
                .into_response();
        }
    };

    if req.stream {
        return stream_chat_response(state, req_id, handle).into_response();
    }

    match collect_full_response(&state, handle).await {
        Ok((text, finish_reason, stats)) => {
            let body = CompletionResponse {
                id: req_id,
                object: "text_completion",
                model: req.model.unwrap_or_else(|| state.model_name.clone()),
                choices: vec![CompletionChoice {
                    index: 0,
                    text,
                    finish_reason,
                }],
                usage: UsageStats {
                    prompt_tokens: stats.prompt_tokens,
                    completion_tokens: stats.generated_tokens,
                    total_tokens: stats.prompt_tokens + stats.generated_tokens,
                    prefix_hit_tokens: stats.prefix_hit_tokens,
                    server_ttft_us: stats.ttft_us,
                    server_tpot_us: stats.tpot_us,
                    server_e2e_us: stats.e2e_us,
                    server_scheduler_overhead_us: stats.scheduler_overhead_us,
                },
            };
            let mut resp = Json(body).into_response();
            attach_server_timing_headers(resp.headers_mut(), &stats);
            resp
        }
        Err((code, msg)) => (code, msg).into_response(),
    }
}

async fn submit_agent_dag(
    State(state): State<AppState>,
    Json(raw_body): Json<serde_json::Value>,
) -> Response {
    let engine = match &state.backend {
        ServerBackend::Proxy(proxy) => return proxy.handle_agent_dag_proxy(raw_body).await,
        ServerBackend::Native(e) => e,
    };
    let req: AgentDagSubmitRequest = match serde_json::from_value(raw_body) {
        Ok(r) => r,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    let mut handles = Vec::with_capacity(req.nodes.len());
    for node in req.nodes {
        let prompt_tokens = match state.tokenizer.encode(&node.prompt, false) {
            Ok(t) => t,
            Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        };
        let inf_req = InferenceRequest {
            request_id: node.request_id.clone(),
            prompt_tokens,
            sampling: SamplingParams {
                max_tokens: node.max_tokens.max(1),
                temperature: 0.0,
                top_p: 1.0,
            },
            eos_token_id: state.tokenizer.eos_token_id(),
            agent: node.agent_metadata,
        };
        match engine.submit(inf_req) {
            Ok(h) => handles.push((node.request_id, h)),
            Err(e) => {
                return (StatusCode::TOO_MANY_REQUESTS, e.to_string()).into_response();
            }
        }
    }

    let mut results = Vec::with_capacity(handles.len());
    for (rid, h) in handles {
        match collect_full_response(&state, h).await {
            Ok((text, finish_reason, stats)) => {
                results.push(json!({
                    "request_id": rid,
                    "text": text,
                    "finish_reason": finish_reason,
                    "usage": {
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.generated_tokens,
                        "prefix_hit_tokens": stats.prefix_hit_tokens,
                        "server_ttft_us": stats.ttft_us,
                        "server_e2e_us": stats.e2e_us,
                    }
                }));
            }
            Err((code, msg)) => {
                return (code, msg).into_response();
            }
        }
    }

    Json(json!({
        "model": req.model.unwrap_or_else(|| state.model_name.clone()),
        "results": results,
    }))
    .into_response()
}

fn stream_chat_response(
    state: AppState,
    req_id: String,
    handle: inference_scheduler::RequestHandle,
) -> Sse<impl tokio_stream::Stream<Item = Result<Event, Infallible>>> {
    let model = state.model_name.clone();
    let tok = Arc::clone(&state.tokenizer);

    // Split `handle` into receiver + CancelGuard so client disconnect sets cancel_flag.
    let (rx, mut cancel_guard) = handle.into_stream_parts();
    let rx_stream = UnboundedReceiverStream::new(rx);
    let mut detok = StreamingDetokenizer::new(tok, true);

    let mapped = rx_stream.filter_map(move |ev| {
        let _guard = &cancel_guard;
        match ev {
            TokenEvent::Token { token_id, .. } => {
                let delta = detok.step(token_id).unwrap_or_default();
                if delta.is_empty() {
                    None
                } else {
                    let data = format_chat_sse_chunk(&req_id, &model, &delta, None);
                    Some(Ok(Event::default().data(data)))
                }
            }
            TokenEvent::Finished {
                finish_reason,
                stats,
            } => {
                cancel_guard.disarm();
                let tail = detok.finish().unwrap_or_default();
                let chunk = format_chat_sse_chunk(&req_id, &model, &tail, Some(finish_reason));
                let usage_json = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.generated_tokens,
                        "prefix_hit_tokens": stats.prefix_hit_tokens,
                        "server_ttft_us": stats.ttft_us,
                        "server_tpot_us": stats.tpot_us,
                        "server_e2e_us": stats.e2e_us,
                        "server_scheduler_overhead_us": stats.scheduler_overhead_us,
                    }
                });
                let _ = chunk;
                Some(Ok(Event::default().data(format!("{usage_json}"))))
            }
            TokenEvent::Error(err) => {
                cancel_guard.disarm();
                Some(Ok(Event::default().data(json!({ "error": err.to_string() }).to_string())))
            }
        }
    });

    let done_stream = mapped.chain(tokio_stream::once(Ok(Event::default().data("[DONE]"))));
    Sse::new(done_stream).keep_alive(KeepAlive::default())
}

async fn collect_full_response(
    state: &AppState,
    mut handle: inference_scheduler::RequestHandle,
) -> Result<(String, String, RequestCompletionStats), (StatusCode, String)> {
    let mut detok = StreamingDetokenizer::new(Arc::clone(&state.tokenizer), true);
    let mut text = String::new();
    while let Some(ev) = handle.rx.recv().await {
        match ev {
            TokenEvent::Token { token_id, .. } => {
                if let Ok(piece) = detok.step(token_id) {
                    text.push_str(&piece);
                }
            }
            TokenEvent::Finished {
                finish_reason,
                stats,
            } => {
                if let Ok(tail) = detok.finish() {
                    text.push_str(&tail);
                }
                return Ok((text, finish_reason.to_string(), stats));
            }
            TokenEvent::Error(e) => {
                return Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));
            }
        }
    }
    Err((
        StatusCode::INTERNAL_SERVER_ERROR,
        "engine stream closed unexpectedly".to_string(),
    ))
}

fn attach_server_timing_headers(headers: &mut HeaderMap, stats: &RequestCompletionStats) {
    if let Ok(v) = HeaderValue::from_str(&stats.ttft_us.to_string()) {
        headers.insert("x-server-ttft-us", v);
    }
    if let Ok(v) = HeaderValue::from_str(&stats.scheduler_overhead_us.to_string()) {
        headers.insert("x-server-scheduler-us", v);
    }
    if let Ok(v) = HeaderValue::from_str(&stats.prefix_hit_tokens.to_string()) {
        headers.insert("x-prefix-hit-tokens", v);
    }
}
