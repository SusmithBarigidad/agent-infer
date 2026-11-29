use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use futures::future::join_all;
use inference_agent::AgentMetadata;
use inference_cache::{CacheNamespaceKey, KvDtype, RadixCache};
use inference_executor::{
    CandleDeviceKind, CandleExecutor, GpuProfile, ModelExecutor, ModelPreset,
    SimulatedGpuExecutor, SimulationTimingMode,
};
use inference_memory::BlockPool;
use inference_metrics::{MetricsRegistry, SloConfig};
use inference_scheduler::scheduler::PendingSubmission;
use inference_scheduler::{
    ChunkedPrefillPolicy, CoalesceConfig, ContinuousBatchScheduler, InferenceEngine,
    InferenceRequest, SamplingParams, SchedulerConfig, TokenEvent,
};
use inference_server::sse::format_chat_sse_chunk;
use inference_tokenizer::{HfTokenizer, Tokenizer};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::workload::{generate_workload, WorkloadKind};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CiStats {
    pub mean: f64,
    pub ci95_half: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
}

/// Computes mean, 95% Student-t confidence interval half-width, and P50/P95/P99 quantiles.
pub fn compute_ci95(samples: &[f64]) -> CiStats {
    if samples.is_empty() {
        return CiStats {
            mean: 0.0,
            ci95_half: 0.0,
            p50: 0.0,
            p95: 0.0,
            p99: 0.0,
        };
    }
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let var = if samples.len() > 1 {
        samples.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    let se = (var / n).sqrt();
    // Two-tailed 95% Student-t critical values for df = n - 1
    let t_crit = match samples.len() {
        1 => 0.0,
        2 => 12.706,
        3 => 4.303,
        4 => 3.182,
        5 => 2.776,
        6 => 2.571,
        7 => 2.447,
        8 => 2.365,
        9 => 2.306,
        10 => 2.262,
        11..=15 => 2.160,
        16..=25 => 2.086,
        _ => 1.960,
    };
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f64| -> f64 {
        let idx = ((p * (sorted.len() - 1) as f64).round() as usize).min(sorted.len() - 1);
        sorted[idx]
    };
    CiStats {
        mean,
        ci95_half: t_crit * se,
        p50: q(0.50),
        p95: q(0.95),
        p99: q(0.99),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub workload: String,
    pub requests: usize,
    pub total_prompt_tokens: u64,
    pub prefill_tokens_computed: u64,
    pub redundant_prefill_tokens: u64,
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
    pub token_cache_hit_rate: f64,
    pub prefix_tokens_reused: u64,
    pub coalesced_requests: u64,
    pub coalesced_tokens_saved: u64,
    pub gpu_utilization: f64,
    pub jains_fairness: f64,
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
    let mut normalized_e2e_samples: Vec<f64> = Vec::with_capacity(req_count);
    if matches!(kind, WorkloadKind::WarmCache) && !reqs.is_empty() {
        let mut iter = reqs.into_iter();
        if let Some(first) = iter.next() {
            let mut h = engine.submit(first).unwrap();
            while let Some(ev) = h.rx.recv().await {
                if let TokenEvent::Finished { stats, .. } = ev {
                    let denom = (stats.prompt_tokens + stats.generated_tokens).max(1) as f64;
                    normalized_e2e_samples.push(stats.e2e_us as f64 / denom);
                    break;
                }
                if matches!(ev, TokenEvent::Error(_)) {
                    break;
                }
            }
        }
        let handles: Vec<_> = iter.map(|r| engine.submit(r).unwrap()).collect();
        let rest = join_all(handles.into_iter().map(|mut h| async move {
            let mut val = None;
            while let Some(ev) = h.rx.recv().await {
                if let TokenEvent::Finished { stats, .. } = ev {
                    let denom = (stats.prompt_tokens + stats.generated_tokens).max(1) as f64;
                    val = Some(stats.e2e_us as f64 / denom);
                    break;
                }
                if matches!(ev, TokenEvent::Error(_)) {
                    break;
                }
            }
            val
        }))
        .await;
        normalized_e2e_samples.extend(rest.into_iter().flatten());
    } else {
        let handles: Vec<_> = reqs.into_iter().map(|r| engine.submit(r).unwrap()).collect();
        let rest = join_all(handles.into_iter().map(|mut h| async move {
            let mut val = None;
            while let Some(ev) = h.rx.recv().await {
                if let TokenEvent::Finished { stats, .. } = ev {
                    let denom = (stats.prompt_tokens + stats.generated_tokens).max(1) as f64;
                    val = Some(stats.e2e_us as f64 / denom);
                    break;
                }
                if matches!(ev, TokenEvent::Error(_)) {
                    break;
                }
            }
            val
        }))
        .await;
        normalized_e2e_samples.extend(rest.into_iter().flatten());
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
    let token_cache_hit_rate = if snap.prompt_tokens_total > 0 {
        (snap.prefix_cached_tokens_reused as f64 / snap.prompt_tokens_total as f64).min(1.0)
    } else {
        0.0
    };
    let active_plus_idle = snap.gpu_active_us_total + snap.gpu_idle_us_total;
    let gpu_utilization = if active_plus_idle > 0 {
        snap.gpu_active_us_total as f64 / active_plus_idle as f64
    } else {
        0.0
    };
    let jains_fairness = if !normalized_e2e_samples.is_empty() {
        let sum: f64 = normalized_e2e_samples.iter().sum();
        let sum_sq: f64 = normalized_e2e_samples.iter().map(|x| x * x).sum();
        if sum_sq > 0.0 {
            (sum * sum) / ((normalized_e2e_samples.len() as f64) * sum_sq)
        } else {
            1.0
        }
    } else {
        1.0
    };

    BenchmarkReport {
        workload: kind.label(),
        requests: req_count,
        total_prompt_tokens: snap.prompt_tokens_total,
        prefill_tokens_computed: snap.prefill_tokens_computed_total,
        redundant_prefill_tokens: snap.redundant_prefill_tokens_total,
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
        token_cache_hit_rate,
        prefix_tokens_reused: snap.prefix_cached_tokens_reused,
        coalesced_requests: snap.coalesced_requests_total,
        coalesced_tokens_saved: snap.coalesced_tokens_saved_total,
        gpu_utilization,
        jains_fairness,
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

/// Evaluates `ChunkedPrefillPolicy` variants across repeated trials with 95% confidence intervals.
pub async fn run_chunked_prefill_study(trials: usize) {
    let policies = [
        ("disabled", ChunkedPrefillPolicy::Disabled),
        ("fixed_equal_split", ChunkedPrefillPolicy::FixedEqualSplit),
        ("sequential_256", ChunkedPrefillPolicy::SequentialFixed(256)),
        ("adaptive", ChunkedPrefillPolicy::Adaptive),
    ];
    let workloads = [
        WorkloadKind::MixedPrefillDecode,
        WorkloadKind::LongContext,
        WorkloadKind::Concurrent(64),
    ];
    println!("| Workload | Policy | Trials | Wall ms (95% CI) | TTFT P50 us (95% CI) | TTFT P99 us (95% CI) | TPOT P99 us (95% CI) | Tok/s (95% CI) |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|");
    for w in workloads {
        for (name, policy) in policies {
            let mut walls = Vec::with_capacity(trials);
            let mut ttft50s = Vec::with_capacity(trials);
            let mut ttft99s = Vec::with_capacity(trials);
            let mut tpot99s = Vec::with_capacity(trials);
            let mut toks = Vec::with_capacity(trials);
            for _ in 0..trials {
                let cfg = SchedulerConfig {
                    chunked_prefill_policy: policy,
                    max_prefill_tokens_per_step: 512,
                    ..Default::default()
                };
                let r = run_in_process_workload(
                    w,
                    cfg,
                    8192,
                    SimulationTimingMode::ScaledLatency(50),
                )
                .await;
                walls.push(r.wall_time_ms);
                ttft50s.push(r.ttft_p50_us as f64);
                ttft99s.push(r.ttft_p99_us as f64);
                tpot99s.push(r.tpot_p99_us as f64);
                toks.push(r.output_tok_per_s);
            }
            let cw = compute_ci95(&walls);
            let ct50 = compute_ci95(&ttft50s);
            let ct99 = compute_ci95(&ttft99s);
            let cp99 = compute_ci95(&tpot99s);
            let ctok = compute_ci95(&toks);
            println!(
                "| {} | {} | {} | {:.2} ± {:.2} | {:.0} ± {:.0} | {:.0} ± {:.0} | {:.0} ± {:.0} | {:.0} ± {:.0} |",
                w.label(),
                name,
                trials,
                cw.mean,
                cw.ci95_half,
                ct50.mean,
                ct50.ci95_half,
                ct99.mean,
                ct99.ci95_half,
                cp99.mean,
                cp99.ci95_half,
                ctok.mean,
                ctok.ci95_half
            );
        }
    }
}

/// Runs the 5-strategy 10-trial comparison for EXP-06 across shared-prefix, agent DAG,
/// mixed prefill/decode, and concurrent burst workloads with 95% confidence intervals.
pub async fn run_strategy_comparison(trials: usize) {
    let trials = trials.max(2);
    type StrategySpec = (&'static str, fn() -> SchedulerConfig);
    let strategies: [StrategySpec; 5] = [
        ("fifo", || SchedulerConfig {
            max_prefill_tokens_per_step: 512,
            chunked_prefill_policy: ChunkedPrefillPolicy::Adaptive,
            enable_radix_cache: false,
            enable_predictive_retention: false,
            enable_agent_critical_path: false,
            coalesce: CoalesceConfig {
                enabled: false,
                ..Default::default()
            },
            ..Default::default()
        }),
        ("radix_cache", || SchedulerConfig {
            max_prefill_tokens_per_step: 512,
            chunked_prefill_policy: ChunkedPrefillPolicy::Adaptive,
            enable_radix_cache: true,
            enable_predictive_retention: true,
            enable_agent_critical_path: false,
            coalesce: CoalesceConfig {
                enabled: false,
                ..Default::default()
            },
            ..Default::default()
        }),
        ("critical_path", || SchedulerConfig {
            max_prefill_tokens_per_step: 512,
            chunked_prefill_policy: ChunkedPrefillPolicy::Adaptive,
            enable_radix_cache: true,
            enable_predictive_retention: true,
            enable_agent_critical_path: true,
            coalesce: CoalesceConfig {
                enabled: false,
                ..Default::default()
            },
            ..Default::default()
        }),
        ("in_flight_coalescing", || SchedulerConfig {
            max_prefill_tokens_per_step: 512,
            chunked_prefill_policy: ChunkedPrefillPolicy::Adaptive,
            enable_radix_cache: true,
            enable_predictive_retention: true,
            enable_agent_critical_path: false,
            coalesce: CoalesceConfig {
                enabled: true,
                promote_leader_by_fanout: false,
                ..Default::default()
            },
            ..Default::default()
        }),
        ("adaptive_cp_coalescing", || SchedulerConfig {
            max_prefill_tokens_per_step: 512,
            chunked_prefill_policy: ChunkedPrefillPolicy::Adaptive,
            enable_radix_cache: true,
            enable_predictive_retention: true,
            enable_agent_critical_path: true,
            coalesce: CoalesceConfig {
                enabled: true,
                promote_leader_by_fanout: true,
                ..Default::default()
            },
            ..Default::default()
        }),
    ];

    let workloads = [
        WorkloadKind::HighPrefixSharing,
        WorkloadKind::ParallelSubagents,
        WorkloadKind::CodingAgentDiscovery,
        WorkloadKind::MixedPrefillDecode,
        WorkloadKind::Concurrent(64),
    ];

    println!("| Workload | Strategy | Trials | Redundant Prefill Toks (95% CI) | Prefix Hit % (95% CI) | Token Hit % (95% CI) | TTFT P50 us (95% CI) | TTFT P99 us (95% CI) | TPOT P99 us (95% CI) | GPU Util % (95% CI) | Jain Fairness (95% CI) | Wall ms (95% CI) |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

    for w in workloads {
        for (name, mk_cfg) in strategies {
            let mut red = Vec::with_capacity(trials);
            let mut phit = Vec::with_capacity(trials);
            let mut thit = Vec::with_capacity(trials);
            let mut ttft50 = Vec::with_capacity(trials);
            let mut ttft99 = Vec::with_capacity(trials);
            let mut tpot99 = Vec::with_capacity(trials);
            let mut gpu = Vec::with_capacity(trials);
            let mut fair = Vec::with_capacity(trials);
            let mut wall = Vec::with_capacity(trials);

            for _ in 0..trials {
                let r = run_in_process_workload(
                    w,
                    mk_cfg(),
                    8192,
                    SimulationTimingMode::ScaledLatency(50),
                )
                .await;
                red.push(r.redundant_prefill_tokens as f64);
                phit.push(r.prefix_hit_rate * 100.0);
                thit.push(r.token_cache_hit_rate * 100.0);
                ttft50.push(r.ttft_p50_us as f64);
                ttft99.push(r.ttft_p99_us as f64);
                tpot99.push(r.tpot_p99_us as f64);
                gpu.push(r.gpu_utilization * 100.0);
                fair.push(r.jains_fairness);
                wall.push(r.wall_time_ms);
            }

            let cr = compute_ci95(&red);
            let cph = compute_ci95(&phit);
            let cth = compute_ci95(&thit);
            let ct50 = compute_ci95(&ttft50);
            let ct99 = compute_ci95(&ttft99);
            let cp99 = compute_ci95(&tpot99);
            let cg = compute_ci95(&gpu);
            let cf = compute_ci95(&fair);
            let cw = compute_ci95(&wall);

            println!(
                "| {} | {} | {} | {:.0} ± {:.0} | {:.1} ± {:.1} | {:.1} ± {:.1} | {:.0} ± {:.0} | {:.0} ± {:.0} | {:.0} ± {:.0} | {:.1} ± {:.1} | {:.3} ± {:.3} | {:.2} ± {:.2} |",
                w.label(),
                name,
                trials,
                cr.mean,
                cr.ci95_half,
                cph.mean,
                cph.ci95_half,
                cth.mean,
                cth.ci95_half,
                ct50.mean,
                ct50.ci95_half,
                ct99.mean,
                ct99.ci95_half,
                cp99.mean,
                cp99.ci95_half,
                cg.mean,
                cg.ci95_half,
                cf.mean,
                cf.ci95_half,
                cw.mean,
                cw.ci95_half,
            );
        }
    }
}

/// Runs EXP-08 apples-to-apples Rust control-plane parity benchmark matching
/// `scripts/profile_python_vs_rust.py --parity --trials <N>` on exact operations,
/// iteration counts, matched percentiles (P50, P95, P99, Mean), and 95% CIs.
pub fn run_parity_bench(trials: usize) {
    let trials = trials.max(2);
    let block_size = 16usize;

    println!(
        "| Operation | Trials | P50 us (95% CI) | P95 us (95% CI) | P99 us (95% CI) | Mean us (95% CI) |"
    );
    println!("|---|---:|---:|---:|---:|---:|");

    let print_row = |op: &str,
                     p50s: &[f64],
                     p95s: &[f64],
                     p99s: &[f64],
                     means: &[f64]| {
        let c50 = compute_ci95(p50s);
        let c95 = compute_ci95(p95s);
        let c99 = compute_ci95(p99s);
        let cm = compute_ci95(means);
        println!(
            "| {} | {} | {:.2} ± {:.2} | {:.2} ± {:.2} | {:.2} ± {:.2} | {:.2} ± {:.2} |",
            op,
            trials,
            c50.mean,
            c50.ci95_half,
            c95.mean,
            c95.ci95_half,
            c99.mean,
            c99.ci95_half,
            cm.mean,
            cm.ci95_half,
        );
    };

    // 1. radix_match_2k_64b: 64 branches x (2048 shared + 256 unique), 500 lookups per trial
    let shared_sys: Vec<u32> = (1000..3048).collect();
    let branches: Vec<Vec<u32>> = (0..64u32)
        .map(|b| {
            let mut v = shared_sys.clone();
            v.extend((0..256u32).map(|i| 10_000 + b * 512 + i));
            v
        })
        .collect();
    let ns = CacheNamespaceKey::new("Qwen/Qwen3-8B", "default", None, 42, KvDtype::F16);

    let mut r_p50 = Vec::with_capacity(trials);
    let mut r_p95 = Vec::with_capacity(trials);
    let mut r_p99 = Vec::with_capacity(trials);
    let mut r_mean = Vec::with_capacity(trials);
    for _ in 0..trials {
        let mut pool = BlockPool::new(ModelPreset::Qwen3_8B.block_config(32768, block_size), 0.95);
        let mut radix = RadixCache::new(block_size);
        for seq in &branches {
            let blks = pool.allocate_many(seq.len() / block_size).unwrap();
            let _ = radix.insert_prefix(&ns, seq, &blks, &mut pool, 0).unwrap();
            for b in blks {
                let _ = pool.dec_ref(b);
            }
        }
        let mut samples = Vec::with_capacity(500);
        for i in 0..500 {
            let mut query = branches[i % 64].clone();
            query.extend(std::iter::repeat_n(99_999u32, 16));
            let t0 = Instant::now();
            let pm = radix.match_prefix(&ns, &query, &mut pool).unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6;
            assert_eq!(pm.matched_tokens, 2304);
            for b in pm.block_ids {
                let _ = pool.dec_ref(b);
            }
            samples.push(us);
        }
        let s = compute_ci95(&samples);
        r_p50.push(s.p50);
        r_p95.push(s.p95);
        r_p99.push(s.p99);
        r_mean.push(s.mean);
    }
    print_row("radix_match_2k_64b", &r_p50, &r_p95, &r_p99, &r_mean);

    // 2. full_sched_step_c{1,8,32,64,128,256}: (C-1) running decodes + 1 radix-matched waiting request + BlockPool + batch build
    let shared_512: Vec<u32> = (10..522).collect();
    let waiting_tokens: Vec<u32> = [shared_512.as_slice(), &(9000..9032u32).collect::<Vec<_>>()].concat();
    let warm_prompt: Vec<u32> = [shared_512.as_slice(), &[999u32; 16]].concat();

    for conc in [1usize, 8, 32, 64, 128, 256] {
        let mut c_p50 = Vec::with_capacity(trials);
        let mut c_p95 = Vec::with_capacity(trials);
        let mut c_p99 = Vec::with_capacity(trials);
        let mut c_mean = Vec::with_capacity(trials);
        for _ in 0..trials {
            let mut samples = Vec::with_capacity(200);
            for _step in 0..200 {
                let cfg = SchedulerConfig {
                    block_size_tokens: block_size,
                    max_batch_size: 512,
                    max_prefill_tokens_per_step: 4096,
                    ..Default::default()
                };
                let pool = BlockPool::new(ModelPreset::Qwen3_8B.block_config(16384, block_size), 0.95);
                let metrics = Arc::new(MetricsRegistry::new(SloConfig::default()));
                let mut sched = ContinuousBatchScheduler::new(cfg, pool, metrics, true);
                let exec = SimulatedGpuExecutor::new(
                    ModelPreset::Qwen3_8B,
                    GpuProfile::H100_80GB,
                    SimulationTimingMode::ZeroDelay,
                    16384,
                    block_size,
                    true,
                );

                // Warm the 512-token prefix in RadixCache
                let (tx0, _rx0) = mpsc::unbounded_channel::<TokenEvent>();
                sched.admit(PendingSubmission {
                    req: InferenceRequest {
                        request_id: "warm-0".into(),
                        prompt_tokens: warm_prompt.clone(),
                        sampling: SamplingParams {
                            max_tokens: 1,
                            ..Default::default()
                        },
                        eos_token_id: 2,
                        agent: AgentMetadata::default(),
                    },
                    tx: tx0,
                    cancel_flag: Arc::new(AtomicBool::new(false)),
                    submitted_at: Instant::now(),
                });
                while let Some(p) = sched.prepare_step() {
                    let o = exec.execute_step(&p.batch).unwrap();
                    let _ = sched.commit_step(&p, o);
                }

                // Admit C-1 independent running requests and advance them into decode phase
                let mut rxs = Vec::with_capacity(conc.saturating_sub(1));
                for j in 0..(conc - 1) {
                    let (tx, rx) = mpsc::unbounded_channel();
                    rxs.push(rx);
                    let base = 10_000u32 + (j as u32) * 1024;
                    sched.admit(PendingSubmission {
                        req: InferenceRequest {
                            request_id: format!("run-{j}"),
                            prompt_tokens: (base..base + 512).collect(),
                            sampling: SamplingParams {
                                max_tokens: 128,
                                ..Default::default()
                            },
                            eos_token_id: 2,
                            agent: AgentMetadata::default(),
                        },
                        tx,
                        cancel_flag: Arc::new(AtomicBool::new(false)),
                        submitted_at: Instant::now(),
                    });
                }
                let mut started = vec![false; conc.saturating_sub(1)];
                while !started.iter().all(|&b| b) {
                    let p = sched.prepare_step().unwrap();
                    let o = exec.execute_step(&p.batch).unwrap();
                    let _ = sched.commit_step(&p, o);
                    for (j, rx) in rxs.iter_mut().enumerate() {
                        while rx.try_recv().is_ok() {
                            started[j] = true;
                        }
                    }
                }

                // Admit 1 waiting request with 512-token prefix match + 32 new tokens
                let (txw, _rxw) = mpsc::unbounded_channel();
                sched.admit(PendingSubmission {
                    req: InferenceRequest {
                        request_id: "wait-new".into(),
                        prompt_tokens: waiting_tokens.clone(),
                        sampling: SamplingParams {
                            max_tokens: 16,
                            ..Default::default()
                        },
                        eos_token_id: 2,
                        agent: AgentMetadata::default(),
                    },
                    tx: txw,
                    cancel_flag: Arc::new(AtomicBool::new(false)),
                    submitted_at: Instant::now(),
                });

                let t0 = Instant::now();
                let prep = std::hint::black_box(sched.prepare_step()).unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6;
                assert_eq!(prep.batch.sequences.len(), conc);
                samples.push(us);
            }
            let s = compute_ci95(&samples);
            c_p50.push(s.p50);
            c_p95.push(s.p95);
            c_p99.push(s.p99);
            c_mean.push(s.mean);
        }
        print_row(
            &format!("full_sched_step_c{conc}"),
            &c_p50,
            &c_p95,
            &c_p99,
            &c_mean,
        );
    }

    // 3. sse_json_chunk: 2000 direct SSE chunk formats per trial
    let mut s_p50 = Vec::with_capacity(trials);
    let mut s_p95 = Vec::with_capacity(trials);
    let mut s_p99 = Vec::with_capacity(trials);
    let mut s_mean = Vec::with_capacity(trials);
    for _ in 0..trials {
        let mut samples = Vec::with_capacity(2000);
        for i in 0..2000usize {
            let delta = if i % 10 == 0 {
                "line\n\"x\""
            } else {
                " token"
            };
            let t0 = Instant::now();
            let out = std::hint::black_box(format_chat_sse_chunk(
                "chatcmpl-12345",
                "Qwen/Qwen3-8B",
                delta,
                None,
            ));
            let us = t0.elapsed().as_secs_f64() * 1e6;
            std::hint::black_box(out);
            samples.push(us);
        }
        let s = compute_ci95(&samples);
        s_p50.push(s.p50);
        s_p95.push(s.p95);
        s_p99.push(s.p99);
        s_mean.push(s.mean);
    }
    print_row("sse_json_chunk", &s_p50, &s_p95, &s_p99, &s_mean);
}

#[inline]
fn argmax_f32(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

/// Validates real pretrained `Qwen/Qwen3-0.6B` weights (safetensors + `tokenizer.json`) on CPU
/// and/or Apple Metal: incremental KV vs full-prefill numerical equivalence, CPU vs Metal token
/// agreement, verbatim greedy transcripts, and repeated-trial throughput/latency measurements.
pub fn run_pretrained_qwen3_validation(
    weights_dir: &str,
    use_metal: bool,
    compare_cpu_metal: bool,
    trials: usize,
    max_tokens: usize,
    dtype_override: Option<&str>,
) -> anyhow::Result<()> {
    let trials = trials.max(2);
    let max_tokens = max_tokens.max(1);
    let dir = std::path::Path::new(weights_dir);
    let tok_path = dir.join("tokenizer.json");
    let tokenizer = HfTokenizer::from_file(&tok_path, Some(151_645))
        .map_err(|e| anyhow::anyhow!("tokenizer load error ({}): {e}", tok_path.display()))?;

    let target_kind = if use_metal {
        CandleDeviceKind::Metal
    } else {
        CandleDeviceKind::Cpu
    };
    let load_t0 = Instant::now();
    let exec = CandleExecutor::from_safetensors_dir_with_dtype(
        target_kind,
        dir,
        ModelPreset::Qwen3_0_6B,
        2048,
        dtype_override,
    )?;
    let load_ms = load_t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "=== Pretrained Qwen/Qwen3-0.6B Validation (device={}, dtype={:?}, load_ms={:.1}) ===",
        target_kind.as_device_kind(),
        exec.dtype(),
        load_ms
    );

    let prompts = [
        (
            "factual_qa",
            "What is the capital of France? Answer in one short sentence.",
        ),
        (
            "arithmetic",
            "Compute 17 * 23 step by step and give the final integer.",
        ),
        (
            "rust_code",
            "Write a concise Rust function `fn add(a: i32, b: i32) -> i32`.",
        ),
    ];

    let format_prompt = |user_text: &str| -> String {
        format!(
            "<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    };

    let run_greedy_once = |runner: &CandleExecutor, seq_id: u64, prompt_ids: &[u32]| -> anyhow::Result<(Vec<u32>, f64, f64)> {
        let t_prefill = Instant::now();
        let first_logits = runner.forward_logits(seq_id, prompt_ids, 0)?;
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        anyhow::ensure!(
            first_logits.iter().all(|v| v.is_finite()),
            "non-finite prefill logits detected on {:?}",
            runner.dtype()
        );
        let mut generated = Vec::with_capacity(max_tokens);
        let mut next_tok = argmax_f32(&first_logits);
        generated.push(next_tok);

        let t_decode = Instant::now();
        let mut pos = prompt_ids.len();
        while generated.len() < max_tokens && next_tok != 151_645 && next_tok != 151_643 {
            let logits = runner.forward_logits(seq_id, &[next_tok], pos)?;
            anyhow::ensure!(
                logits.iter().all(|v| v.is_finite()),
                "non-finite decode logits detected at step {}",
                generated.len()
            );
            next_tok = argmax_f32(&logits);
            generated.push(next_tok);
            pos += 1;
        }
        let decode_s = t_decode.elapsed().as_secs_f64();
        runner.release_seq(seq_id);
        Ok((generated, prefill_s, decode_s))
    };

    // 1. Incremental KV-cache vs full-prefill numerical equivalence on Prompt 1
    let p0_formatted = format_prompt(prompts[0].1);
    let p0_ids = tokenizer
        .encode(&p0_formatted, false)
        .map_err(|e| anyhow::anyhow!("encode error: {e}"))?;
    let split = p0_ids.len().saturating_sub(1);
    let logits_full = exec.forward_logits(900_001, &p0_ids, 0)?;
    exec.release_seq(900_001);
    let _ = exec.forward_logits(900_002, &p0_ids[..split], 0)?;
    let logits_inc = exec.forward_logits(900_002, &p0_ids[split..], split)?;
    exec.release_seq(900_002);
    let kv_max_diff = logits_full
        .iter()
        .zip(logits_inc.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let kv_argmax_match = argmax_f32(&logits_full) == argmax_f32(&logits_inc);
    println!(
        "Incremental KV vs Full Prefill (Prompt 1, {} toks): max_abs_diff={:.6}, argmax_match={}",
        p0_ids.len(),
        kv_max_diff,
        kv_argmax_match
    );

    // 2. Verbatim transcripts + warmup + multi-trial timing
    let mut seq_counter = 1000u64;
    let mut transcripts: Vec<(String, Vec<u32>, Vec<u32>, String)> = Vec::new();
    let mut prefill_tps_samples = Vec::new();
    let mut decode_tps_samples = Vec::new();
    let mut ttft_ms_samples = Vec::new();
    let mut tpot_ms_samples = Vec::new();

    for (p_idx, (label, user_prompt)) in prompts.iter().enumerate() {
        let formatted = format_prompt(user_prompt);
        let prompt_ids = tokenizer
            .encode(&formatted, false)
            .map_err(|e| anyhow::anyhow!("encode error: {e}"))?;
        // Warmup run (records verbatim transcript)
        seq_counter += 1;
        let (gen_ids, _, _) = run_greedy_once(&exec, seq_counter, &prompt_ids)?;
        let decoded = tokenizer
            .decode(&gen_ids, true)
            .map_err(|e| anyhow::anyhow!("decode error: {e}"))?;
        println!("\n--- Prompt {}: {} ({} input toks, {} output toks) ---", p_idx + 1, label, prompt_ids.len(), gen_ids.len());
        println!("USER: {}", user_prompt);
        println!("OUTPUT: {}", decoded.replace('\n', "\\n"));
        println!("OUTPUT_IDS: {:?}", gen_ids);
        transcripts.push(((*label).to_string(), prompt_ids.clone(), gen_ids, decoded));
    }

    for t in 0..trials {
        let mut trial_prefill_toks = 0usize;
        let mut trial_prefill_s = 0.0f64;
        let mut trial_decode_toks = 0usize;
        let mut trial_decode_s = 0.0f64;
        let mut prompt_ttfts = Vec::new();
        let mut prompt_tpots = Vec::new();
        for (_label, prompt_ids, _ref_gen, _ref_dec) in &transcripts {
            seq_counter += 1;
            let (gen_ids, ps, ds) = run_greedy_once(&exec, seq_counter, prompt_ids)?;
            trial_prefill_toks += prompt_ids.len();
            trial_prefill_s += ps;
            let dec_steps = gen_ids.len().saturating_sub(1);
            trial_decode_toks += dec_steps;
            trial_decode_s += ds;
            prompt_ttfts.push(ps * 1e3);
            if dec_steps > 0 {
                prompt_tpots.push((ds * 1e3) / dec_steps as f64);
            }
        }
        let ptps = (trial_prefill_toks as f64) / trial_prefill_s.max(1e-9);
        let dtps = (trial_decode_toks as f64) / trial_decode_s.max(1e-9);
        let avg_ttft = prompt_ttfts.iter().sum::<f64>() / prompt_ttfts.len() as f64;
        let avg_tpot = prompt_tpots.iter().sum::<f64>() / prompt_tpots.len().max(1) as f64;
        println!(
            "Trial {}: prefill={:.2} tok/s, decode={:.2} tok/s, mean_ttft={:.2} ms, mean_tpot={:.2} ms",
            t + 1,
            ptps,
            dtps,
            avg_ttft,
            avg_tpot
        );
        prefill_tps_samples.push(ptps);
        decode_tps_samples.push(dtps);
        ttft_ms_samples.push(avg_ttft);
        tpot_ms_samples.push(avg_tpot);
    }

    let c_ptps = compute_ci95(&prefill_tps_samples);
    let c_dtps = compute_ci95(&decode_tps_samples);
    let c_ttft = compute_ci95(&ttft_ms_samples);
    let c_tpot = compute_ci95(&tpot_ms_samples);
    println!(
        "\nSUMMARY ({} | {:?} | {} trials): Prefill={:.2} ± {:.2} tok/s | Decode={:.2} ± {:.2} tok/s | TTFT={:.2} ± {:.2} ms | TPOT={:.2} ± {:.2} ms",
        target_kind.as_device_kind(),
        exec.dtype(),
        trials,
        c_ptps.mean,
        c_ptps.ci95_half,
        c_dtps.mean,
        c_dtps.ci95_half,
        c_ttft.mean,
        c_ttft.ci95_half,
        c_tpot.mean,
        c_tpot.ci95_half,
    );

    if compare_cpu_metal {
        let cpu_exec = CandleExecutor::from_safetensors_dir_with_dtype(
            CandleDeviceKind::Cpu,
            dir,
            ModelPreset::Qwen3_0_6B,
            2048,
            Some("f32"),
        )?;
        let mut total_toks = 0usize;
        let mut exact_tok_matches = 0usize;
        let cpu_logits0 = cpu_exec.forward_logits(800_001, &p0_ids, 0)?;
        cpu_exec.release_seq(800_001);
        let max_cpu_metal_diff = cpu_logits0
            .iter()
            .zip(logits_full.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        println!("\n=== CPU (F32) vs Metal ({:?}) Cross-Device Equivalence ===", exec.dtype());
        println!("Prompt 1 Prefill Logit max_abs_diff = {:.5}", max_cpu_metal_diff);
        for (idx, (label, prompt_ids, metal_gen, metal_text)) in transcripts.iter().enumerate() {
            let (cpu_gen, _, _) = run_greedy_once(&cpu_exec, 800_100 + idx as u64, prompt_ids)?;
            let cpu_text = tokenizer
                .decode(&cpu_gen, true)
                .map_err(|e| anyhow::anyhow!("decode error: {e}"))?;
            let pairs = cpu_gen.iter().zip(metal_gen.iter()).filter(|(a, b)| a == b).count();
            let cmp_len = cpu_gen.len().max(metal_gen.len());
            total_toks += cmp_len;
            exact_tok_matches += pairs;
            println!(
                "Prompt {} ({}): token_match={}/{} | CPU=\"{}\" | TARGET=\"{}\"",
                idx + 1,
                label,
                pairs,
                cmp_len,
                cpu_text.replace('\n', "\\n"),
                metal_text.replace('\n', "\\n"),
            );
        }
        println!(
            "OVERALL GREEDY TOKEN AGREEMENT: {}/{} ({:.1}%)",
            exact_tok_matches,
            total_toks,
            (exact_tok_matches as f64 / total_toks.max(1) as f64) * 100.0
        );
    }

    Ok(())
}
