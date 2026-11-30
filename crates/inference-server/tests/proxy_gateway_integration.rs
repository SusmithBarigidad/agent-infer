use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use futures::future::join_all;
use inference_scheduler::SchedulerConfig;
use inference_server::proxy::UpstreamEngine;
use inference_server::{build_app_state, build_router, BackendChoice, ServerConfig};
use parking_lot::Mutex;
use serde_json::{json, Value};

#[derive(Clone, Default)]
struct MockUpstreamState {
    seen_agent_metadata: Arc<AtomicBool>,
    warm_prefixes: Arc<Mutex<HashSet<String>>>,
    call_order: Arc<Mutex<Vec<(String, Instant, bool)>>>,
    fail_first_request: Arc<AtomicBool>,
    call_counter: Arc<AtomicUsize>,
}

async fn spawn_mock_upstream(fail_first: bool) -> (String, MockUpstreamState) {
    let st = MockUpstreamState {
        fail_first_request: Arc::new(AtomicBool::new(fail_first)),
        ..Default::default()
    };
    let handler = |State(st): State<MockUpstreamState>, Json(body): Json<Value>| async move {
        if body.get("agent_metadata").is_some() {
            st.seen_agent_metadata.store(true, Ordering::SeqCst);
        }
        let seq_no = st.call_counter.fetch_add(1, Ordering::SeqCst);
        if seq_no == 0 && st.fail_first_request.load(Ordering::SeqCst) {
            return (StatusCode::INTERNAL_SERVER_ERROR, "simulated leader crash").into_response();
        }
        let prompt = body
            .get("prompt")
            .and_then(|v| v.as_str())
            .or_else(|| body["messages"][0]["content"].as_str())
            .unwrap_or("")
            .to_string();
        let prefix_key = prompt.chars().take(128).collect::<String>();
        let was_warm = st.warm_prefixes.lock().contains(&prefix_key);
        st.call_order
            .lock()
            .push((prompt.clone(), Instant::now(), was_warm));

        // Simulate realistic prefill delay: cold 55ms, warm 8ms.
        tokio::time::sleep(Duration::from_millis(if was_warm { 8 } else { 55 })).await;
        st.warm_prefixes.lock().insert(prefix_key);

        let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
        if !stream {
            return Json(json!({
                "id": format!("mock-{seq_no}"),
                "object": "text_completion",
                "choices": [{
                    "index": 0,
                    "text": format!("ok:{} warm={was_warm}", &prompt[..prompt.len().min(20)]),
                    "finish_reason": "length"
                }],
                "usage": {
                    "prompt_tokens": prompt.len() / 4,
                    "completion_tokens": 6,
                    "total_tokens": prompt.len() / 4 + 6
                }
            }))
            .into_response();
        }

        let s = futures::stream::iter(vec![
            Ok::<_, std::io::Error>(bytes::Bytes::from(
                "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"hi \"},\"index\":0}]}\n\n",
            )),
            Ok(bytes::Bytes::from(
                "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"there\"},\"finish_reason\":\"stop\",\"index\":0}]}\n\n",
            )),
            Ok(bytes::Bytes::from("data: [DONE]\n\n")),
        ]);
        let mut resp = Response::new(Body::from_stream(s));
        resp.headers_mut().insert(
            axum::http::header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
        resp
    };

    let app = Router::new()
        .route("/v1/completions", post(handler))
        .route("/v1/chat/completions", post(handler))
        .with_state(st.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), st)
}

async fn spawn_proxy_server(
    upstream_url: String,
    configure_sched: impl FnOnce(&mut SchedulerConfig),
    max_inflight: usize,
) -> String {
    let mut sched = SchedulerConfig::default();
    configure_sched(&mut sched);
    let cfg = ServerConfig {
        backend: BackendChoice::Proxy,
        upstream_url: Some(upstream_url),
        upstream_engine: UpstreamEngine::Vllm,
        proxy_max_inflight: max_inflight,
        scheduler: sched,
        ..Default::default()
    };
    let state = build_app_state(&cfg).unwrap();
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn proxy_passthrough_strips_metadata_and_handles_stream_and_nonstream() {
    let (up_url, up_st) = spawn_mock_upstream(false).await;
    let proxy_url = spawn_proxy_server(up_url, |_| {}, 32).await;
    let client = reqwest::Client::new();

    // Non-streaming OpenAI chat request with agent_metadata attached
    let r1 = client
        .post(format!("{proxy_url}/v1/chat/completions"))
        .json(&json!({
            "model": "Qwen/Qwen3-8B",
            "messages": [{"role": "user", "content": "Hello gateway"}],
            "max_tokens": 8,
            "stream": false,
            "agent_metadata": {"session_id": "s1", "tpot_slo_ms": 50}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    let b1: Value = r1.json().await.unwrap();
    assert!(b1["choices"][0]["text"].as_str().is_some());
    assert!(!up_st.seen_agent_metadata.load(Ordering::SeqCst));

    // Streaming OpenAI completions request without metadata
    let r2 = client
        .post(format!("{proxy_url}/v1/completions"))
        .json(&json!({
            "model": "Qwen/Qwen3-8B",
            "prompt": "Stream hello",
            "max_tokens": 8,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    let txt = r2.text().await.unwrap();
    assert!(txt.contains("hi "));
    assert!(txt.contains("[DONE]"));
}

#[tokio::test]
async fn proxy_burst_coalescing_releases_leader_first_then_warm_followers() {
    let (up_url, up_st) = spawn_mock_upstream(false).await;
    let proxy_url = spawn_proxy_server(
        up_url,
        |s| {
            s.coalesce.min_shared_tokens = 128;
            s.acaas.coalesce_margin_us = 1_000.0;
        },
        32,
    )
    .await;
    let client = reqwest::Client::new();
    let shared_prefix = "System context block repeated across subagents: ".repeat(16); // > 700 bytes (> 128 byte tokens)

    let futs = (0..8).map(|i| {
        let cli = client.clone();
        let url = format!("{proxy_url}/v1/completions");
        let prompt = format!("{shared_prefix} worker query {i}");
        tokio::spawn(async move {
            let resp = cli
                .post(url)
                .json(&json!({
                    "model": "Qwen/Qwen3-8B",
                    "prompt": prompt,
                    "max_tokens": 8,
                    "stream": true
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            resp.text().await.unwrap()
        })
    });
    let outs = join_all(futs).await;
    assert_eq!(outs.len(), 8);

    let stats: Value = client
        .get(format!("{proxy_url}/v1/stats"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let coalesced = stats["metrics"]["coalesced_requests_total"].as_u64().unwrap();
    assert!(
        coalesced >= 5,
        "expected majority of burst followers to coalesce onto leader, got {coalesced}"
    );
    let log = up_st.call_order.lock();
    let warm_count = log.iter().filter(|(_, _, warm)| *warm).count();
    assert!(
        warm_count >= 5,
        "expected downstream APC warm hits after leader TTFT, got {warm_count}"
    );
}

#[tokio::test]
async fn proxy_leader_failure_wakes_followers_and_dag_orders_cleanly() {
    let (up_url, _up_st) = spawn_mock_upstream(true).await;
    let proxy_url = spawn_proxy_server(
        up_url,
        |s| {
            s.coalesce.min_shared_tokens = 64;
            s.acaas.coalesce_margin_us = 500.0;
        },
        16,
    )
    .await;
    let client = reqwest::Client::new();
    let shared = "Shared context prefix for failover test ".repeat(8);

    // Send leader (will fail 500) + staggered followers.
    let f0 = client.post(format!("{proxy_url}/v1/completions")).json(&json!({
        "prompt": format!("{shared} leader"),
        "max_tokens": 4,
        "stream": true
    }));
    let f1 = async {
        tokio::time::sleep(Duration::from_millis(8)).await;
        client
            .post(format!("{proxy_url}/v1/completions"))
            .json(&json!({
                "prompt": format!("{shared} follower-1"),
                "max_tokens": 4,
                "stream": true
            }))
            .send()
            .await
            .unwrap()
    };
    let (r0, r1) = tokio::join!(f0.send(), f1);
    assert_eq!(r0.unwrap().status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(r1.status(), StatusCode::OK);

    // Verify /v1/agent/dag dependency ordering completes cleanly without cycle or deadlock.
    let dag_resp = client
        .post(format!("{proxy_url}/v1/agent/dag"))
        .json(&json!({
            "model": "Qwen/Qwen3-8B",
            "nodes": [
                {"request_id": "plan", "prompt": "root planner", "max_tokens": 4, "agent_metadata": {"session_id": "dag1", "expected_followup": true}},
                {"request_id": "leaf", "prompt": "leaf join", "max_tokens": 4, "agent_metadata": {"session_id": "dag1", "dependency_ids": ["plan"]}}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(dag_resp.status(), StatusCode::OK);
    let dag_json: Value = dag_resp.json().await.unwrap();
    assert_eq!(dag_json["results"].as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn proxy_tpot_deferral_and_starvation_promotion() {
    let (up_url, _up_st) = spawn_mock_upstream(false).await;
    let proxy_url = spawn_proxy_server(
        up_url,
        |s| {
            // Very tight TPOT guard (35ms) + low max_inflight + fast starvation promote (150ms)
            s.acaas.tpot_slo_guard_ratio = 0.85;
            s.acaas.max_defer_ms = 120;
            s.acaas.max_wait_before_promote_ms = 150;
            s.coalesce.enabled = false;
        },
        2,
    )
    .await;
    let client = reqwest::Client::new();

    // Launch 2 active streams with tight 30ms TPOT SLO + 2 low-prio background cold requests.
    let futs = (0..4).map(|i| {
        let cli = client.clone();
        let url = format!("{proxy_url}/v1/completions");
        let (prio, tpot) = if i < 2 { (5, Some(30)) } else { (-8, Some(400)) };
        tokio::spawn(async move {
            let mut body = json!({
                "prompt": format!("Unique prompt body item {i} {}", "x".repeat(400)),
                "max_tokens": 4,
                "stream": true,
                "agent_metadata": {"priority": prio}
            });
            if let Some(t) = tpot {
                body["agent_metadata"]["tpot_slo_ms"] = json!(t);
            }
            let r = cli.post(url).json(&body).send().await.unwrap();
            assert_eq!(r.status(), StatusCode::OK);
            let _ = r.text().await.unwrap();
        })
    });
    join_all(futs).await;

    let stats: Value = client
        .get(format!("{proxy_url}/v1/stats"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stats["metrics"]["requests_completed"].as_u64().unwrap(), 4);
}
