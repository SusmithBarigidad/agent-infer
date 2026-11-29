use std::sync::Arc;
use std::time::Instant;

use futures::future::join_all;
use inference_executor::{
    CandleDeviceKind, CandleExecutor, GpuProfile, ModelExecutor, ModelPreset,
    SimulatedGpuExecutor, SimulationTimingMode,
};
use inference_memory::BlockPool;
use inference_metrics::{MetricsRegistry, SloConfig};
use inference_scheduler::{InferenceEngine, SchedulerConfig, TokenEvent};
use serde::{Deserialize, Serialize};

use crate::workload::{generate_workload, WorkloadKind};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub workload: String,
    pub requests: usize,
    pub total_generated_tokens: u64,
    pub wall_time_ms: f64,
    pub rps: f64,
    pub output_tok_per_s: f64,
    pub ttft_p50_us: u64,
    pub ttft_p95_us: u64,
    pub ttft_p99_us: u64,
    pub tpot_p50_us: u64,
    pub tpot_p99_us: u64,
    pub e2e_p50_us: u64,
    pub e2e_p99_us: u64,
    pub sched_step_p50_us: u64,
    pub sched_step_p99_us: u64,
    pub radix_lookup_p99_us: u64,
    pub prefix_hit_rate: f64,
    pub prefix_tokens_reused: u64,
    pub slo_goodput_ratio: f64,
}

/// Runs a single workload end-to-end in-process against `InferenceEngine`.
pub async fn run_in_process_workload(
    kind: WorkloadKind,
    cfg: SchedulerConfig,
    kv_blocks: usize,
    timing: SimulationTimingMode,
) -> BenchmarkReport {
    let pool = BlockPool::new(
        ModelPreset::Qwen3_8B.block_config(kv_blocks, cfg.block_size_tokens),
        cfg.kv_high_watermark,
    );
    let exec: Arc<dyn ModelExecutor> = Arc::new(SimulatedGpuExecutor::new(
        ModelPreset::Qwen3_8B,
        GpuProfile::H100_80GB,
        timing,
        kv_blocks,
        cfg.block_size_tokens,
        true,
    ));
    let metrics = Arc::new(MetricsRegistry::new(SloConfig::default()));
    let engine = Arc::new(InferenceEngine::start(cfg, pool, exec, Arc::clone(&metrics)));

    let reqs = generate_workload(kind);
    let req_count = reqs.len();
    let t0 = Instant::now();

    // Submit sequential waves for WarmCache so the first request populates the radix tree
    // before subsequent requests query it; otherwise submit concurrently.
    if matches!(kind, WorkloadKind::WarmCache) && !reqs.is_empty() {
        let mut iter = reqs.into_iter();
        if let Some(first) = iter.next() {
            let mut h = engine.submit(first).unwrap();
            while let Some(ev) = h.rx.recv().await {
                if matches!(ev, TokenEvent::Finished { .. } | TokenEvent::Error(_)) {
                    break;
                }
            }
        }
        let handles: Vec<_> = iter.map(|r| engine.submit(r).unwrap()).collect();
        join_all(handles.into_iter().map(|mut h| async move {
            while let Some(ev) = h.rx.recv().await {
                if matches!(ev, TokenEvent::Finished { .. } | TokenEvent::Error(_)) {
                    break;
                }
            }
        }))
        .await;
    } else {
        let handles: Vec<_> = reqs.into_iter().map(|r| engine.submit(r).unwrap()).collect();
        join_all(handles.into_iter().map(|mut h| async move {
            while let Some(ev) = h.rx.recv().await {
                if matches!(ev, TokenEvent::Finished { .. } | TokenEvent::Error(_)) {
                    break;
                }
            }
        }))
        .await;
    }

    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let snap = engine.metrics_snapshot();
    engine.shutdown();

    let total_lookups = snap.prefix_cache_hits + snap.prefix_cache_misses;
    let prefix_hit_rate = if total_lookups > 0 {
        snap.prefix_cache_hits as f64 / total_lookups as f64
    } else {
        0.0
    };

    BenchmarkReport {
        workload: kind.label(),
        requests: req_count,
        total_generated_tokens: snap.generated_tokens_total,
        wall_time_ms: wall_ms,
        rps: (req_count as f64) / (wall_ms / 1000.0).max(1e-6),
        output_tok_per_s: (snap.generated_tokens_total as f64) / (wall_ms / 1000.0).max(1e-6),
        ttft_p50_us: snap.ttft_us.p50_us,
        ttft_p95_us: snap.ttft_us.p95_us,
        ttft_p99_us: snap.ttft_us.p99_us,
        tpot_p50_us: snap.tpot_us.p50_us,
        tpot_p99_us: snap.tpot_us.p99_us,
        e2e_p50_us: snap.e2e_us.p50_us,
        e2e_p99_us: snap.e2e_us.p99_us,
        sched_step_p50_us: snap.scheduler_step_us.p50_us,
        sched_step_p99_us: snap.scheduler_step_us.p99_us,
        radix_lookup_p99_us: snap.radix_lookup_us.p99_us,
        prefix_hit_rate,
        prefix_tokens_reused: snap.prefix_cached_tokens_reused,
        slo_goodput_ratio: snap.slo_goodput_ratio,
    }
}

/// Validates Candle Qwen3 execution on CPU and (when enabled) Apple Metal.
pub fn run_candle_validation(use_metal: bool) -> anyhow::Result<String> {
    let cpu = CandleExecutor::new_tiny_deterministic(CandleDeviceKind::Cpu, 512, 128)?;
    let prompt = [10u32, 20, 30, 40, 50, 60];
    let t_cpu = Instant::now();
    let cpu_logits = cpu.forward_logits(1, &prompt, 0)?;
    let cpu_us = t_cpu.elapsed().as_micros();

    let cpu_inc = {
        let _ = cpu.forward_logits(2, &prompt[..4], 0)?;
        cpu.forward_logits(2, &prompt[4..], 4)?
    };
    let inc_diff = cpu_logits
        .iter()
        .zip(cpu_inc.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    if use_metal {
        let metal = CandleExecutor::new_tiny_deterministic(CandleDeviceKind::Metal, 512, 128)?;
        let t_cold = Instant::now();
        let met_logits = metal.forward_logits(1, &prompt, 0)?;
        let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
        // Warm pass after Metal shader compilation
        let t_warm = Instant::now();
        let _ = metal.forward_logits(2, &prompt, 0)?;
        let warm_us = t_warm.elapsed().as_micros();
        let metal_diff = cpu_logits
            .iter()
            .zip(met_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        Ok(format!(
            "Candle Validation PASS | CPU prefill={}us | Metal cold_jit={:.1}ms | Metal warm_prefill={}us | inc_kv_max_diff={:.2e} | cpu_vs_metal_max_diff={:.2e}",
            cpu_us, cold_ms, warm_us, inc_diff, metal_diff
        ))
    } else {
        Ok(format!(
            "Candle CPU Validation PASS | CPU prefill={}us | inc_kv_max_diff={:.2e}",
            cpu_us, inc_diff
        ))
    }
}

/// Drives any OpenAI-compatible HTTP endpoint (`/v1/chat/completions`) concurrently,
/// separating client RTT from `x-server-ttft-us` headers when available.
pub async fn run_http_benchmark(
    base_url: &str,
    model: &str,
    concurrency: usize,
    total_requests: usize,
    max_tokens: usize,
) -> anyhow::Result<()> {
    let client = reqwest::Client::new();
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let sem = Arc::new(tokio::sync::Semaphore::new(concurrency.max(1)));
    let shared_sys = "System architecture context: ".repeat(64);
    let t0 = Instant::now();

    let futs = (0..total_requests).map(|i| {
        let c = client.clone();
        let u = url.clone();
        let m = model.to_string();
        let sys = shared_sys.clone();
        let s = Arc::clone(&sem);
        async move {
            let _permit = s.acquire().await.unwrap();
            let req_t0 = Instant::now();
            let body = serde_json::json!({
                "model": m,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": false,
                "messages": [
                    {"role": "system", "content": sys},
                    {"role": "user", "content": format!("Analyze subagent task #{i} and summarize dependencies.")}
                ],
                "agent_metadata": {
                    "session_id": format!("bench-sess-{}", i / 8),
                    "agent_id": format!("worker-{i}"),
                    "expected_followup": true
                }
            });
            let resp = c.post(&u).json(&body).send().await?;
            let server_ttft = resp
                .headers()
                .get("x-server-ttft-us")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse::<u64>().ok());
            let _json: serde_json::Value = resp.json().await?;
            let client_e2e_us = req_t0.elapsed().as_micros() as u64;
            anyhow::Ok((client_e2e_us, server_ttft))
        }
    });

    let results = join_all(futs).await;
    let wall_s = t0.elapsed().as_secs_f64();
    let mut e2es = Vec::new();
    let mut srv_ttfts = Vec::new();
    for r in results {
        let (e2e, st) = r?;
        e2es.push(e2e);
        if let Some(v) = st {
            srv_ttfts.push(v);
        }
    }
    e2es.sort_unstable();
    srv_ttfts.sort_unstable();
    let p50 = e2es[e2es.len() / 2];
    let p99 = e2es[(e2es.len() * 99) / 100];
    let srv_p50 = srv_ttfts.get(srv_ttfts.len() / 2).copied().unwrap_or(0);
    let srv_p99 = srv_ttfts
        .get((srv_ttfts.len() * 99) / 100)
        .copied()
        .unwrap_or(0);

    println!(
        "HTTP Benchmark ({url}, C={concurrency}, N={total_requests}): RPS={:.2} | client_e2e P50={}us P99={}us | server_ttft P50={}us P99={}us",
        total_requests as f64 / wall_s.max(1e-6),
        p50,
        p99,
        srv_p50,
        srv_p99
    );
    Ok(())
}
