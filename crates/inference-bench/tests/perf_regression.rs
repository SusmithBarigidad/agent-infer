use std::sync::Arc;

use inference_agent::AgentMetadata;
use inference_bench::runner::run_in_process_workload;
use inference_bench::workload::WorkloadKind;
use inference_cache::{CacheNamespaceKey, KvDtype, RadixCache};
use inference_executor::{
    CandleDeviceKind, GpuProfile, ModelExecutor, ModelPreset, PagedCandleQwen3Executor,
    SimulatedGpuExecutor, SimulationTimingMode,
};
use inference_memory::{BlockConfig, BlockPool};
use inference_metrics::MetricsRegistry;
use inference_scheduler::{
    CoalesceConfig, InferenceEngine, InferenceRequest, SamplingParams, SchedulerConfig, TokenEvent,
};

#[tokio::test]
async fn test_deterministic_outputs_across_cache_modes() {
    let prompt: Vec<u32> = (10..74).collect();
    let mut outputs = Vec::new();

    for enable_cache in [false, true] {
        let cfg = SchedulerConfig {
            enable_radix_cache: enable_cache,
            block_size_tokens: 8,
            ..Default::default()
        };
        let pool = BlockPool::new(BlockConfig::qwen3_0_6b(256, 8), 0.9);
        let exec: Arc<dyn ModelExecutor> = Arc::new(SimulatedGpuExecutor::new(
            ModelPreset::Qwen3_0_6B,
            GpuProfile::H100_80GB,
            SimulationTimingMode::ZeroDelay,
            256,
            8,
            true,
        ));
        let engine = InferenceEngine::start(cfg, pool, exec, Arc::new(MetricsRegistry::default()));

        let mut h = engine
            .submit(InferenceRequest {
                request_id: "det-0".into(),
                prompt_tokens: prompt.clone(),
                sampling: SamplingParams {
                    max_tokens: 12,
                    ..Default::default()
                },
                eos_token_id: 256,
                agent: AgentMetadata::default(),
            })
            .unwrap();
        let mut toks = Vec::new();
        while let Some(ev) = h.rx.recv().await {
            if let TokenEvent::Token { token_id, .. } = ev {
                toks.push(token_id);
            }
            if matches!(ev, TokenEvent::Finished { .. }) {
                break;
            }
        }
        outputs.push(toks);
        engine.shutdown();
    }
    assert_eq!(outputs[0], outputs[1]);
}

#[test]
fn test_strict_tenant_model_adapter_rope_isolation() {
    let mut pool = BlockPool::new(BlockConfig::qwen3_4b(64, 8), 0.9);
    let mut cache = RadixCache::new(8);
    let toks: Vec<u32> = (1..33).collect();
    let blks = pool.allocate_many(4).unwrap();

    let ns_prod = CacheNamespaceKey::new("Qwen/Qwen3-4B", "acme", None, 100, KvDtype::Bf16);
    cache.insert_prefix(&ns_prod, &toks, &blks, &mut pool, 0).unwrap();

    let ns_other_tenant =
        CacheNamespaceKey::new("Qwen/Qwen3-4B", "globex", None, 100, KvDtype::Bf16);
    let ns_other_model =
        CacheNamespaceKey::new("Qwen/Qwen3-8B", "acme", None, 100, KvDtype::Bf16);
    let ns_other_adapter = CacheNamespaceKey::new(
        "Qwen/Qwen3-4B",
        "acme",
        Some("adapter-v2".into()),
        100,
        KvDtype::Bf16,
    );
    let ns_other_rope = CacheNamespaceKey::new("Qwen/Qwen3-4B", "acme", None, 200, KvDtype::Bf16);
    let ns_other_dtype = CacheNamespaceKey::new("Qwen/Qwen3-4B", "acme", None, 100, KvDtype::Fp8);

    for bad_ns in [
        ns_other_tenant,
        ns_other_model,
        ns_other_adapter,
        ns_other_rope,
        ns_other_dtype,
    ] {
        assert_eq!(
            cache.match_prefix(&bad_ns, &toks, &mut pool).unwrap().matched_tokens,
            0
        );
    }
}

#[tokio::test]
async fn test_perf_regression_warm_prefix_and_scheduler_budget() {
    let report = run_in_process_workload(
        WorkloadKind::WarmCache,
        SchedulerConfig::default(),
        4096,
        SimulationTimingMode::ZeroDelay,
    )
    .await;

    assert!(
        report.prefix_hit_rate >= 0.90,
        "expected >= 90% warm cache hit rate, got {:.2}%",
        report.prefix_hit_rate * 100.0
    );
    #[cfg(debug_assertions)]
    let max_sched_p99_us: u64 = 5_000;
    #[cfg(not(debug_assertions))]
    let max_sched_p99_us: u64 = 1_000;

    assert!(
        report.sched_step_p99_us < max_sched_p99_us,
        "scheduler step P99 exceeded budget ({max_sched_p99_us} us): {} us",
        report.sched_step_p99_us
    );
}

async fn run_paged_tiny_burst(
    device: CandleDeviceKind,
    enable_cache_and_coalesce: bool,
    tenant_ids: &[&str],
) -> (Vec<Vec<u32>>, inference_metrics::MetricsSnapshot) {
    let block_size = 16usize;
    let kv_blocks = 128usize;
    let cfg = SchedulerConfig {
        block_size_tokens: block_size,
        max_prefill_tokens_per_step: 512,
        enable_radix_cache: enable_cache_and_coalesce,
        enable_predictive_retention: enable_cache_and_coalesce,
        coalesce: CoalesceConfig {
            enabled: enable_cache_and_coalesce,
            min_shared_tokens: 64,
            ..Default::default()
        },
        ..Default::default()
    };
    let pool = BlockPool::new(BlockConfig::qwen3_0_6b(kv_blocks, block_size), 0.90);
    let exec: Arc<dyn ModelExecutor> = Arc::new(
        PagedCandleQwen3Executor::new_tiny_deterministic(device, 256, kv_blocks, block_size)
            .expect("paged tiny executor"),
    );
    let metrics = Arc::new(MetricsRegistry::default());
    let engine = InferenceEngine::start(cfg, pool, exec, Arc::clone(&metrics));

    let shared: Vec<u32> = (10..138).collect(); // 128 shared tokens (8 full 16-token blocks)
    let mut handles = Vec::with_capacity(tenant_ids.len());
    for (i, &tenant) in tenant_ids.iter().enumerate() {
        let mut prompt = shared.clone();
        prompt.extend([200 + i as u32, 210 + i as u32, 220 + i as u32, 230 + i as u32]);
        let h = engine
            .submit(InferenceRequest {
                request_id: format!("paged-req-{i}"),
                prompt_tokens: prompt,
                sampling: SamplingParams {
                    max_tokens: 6,
                    temperature: 0.0,
                    top_p: 1.0,
                },
                eos_token_id: 255,
                agent: AgentMetadata {
                    tenant_id: Some(tenant.to_string()),
                    ..Default::default()
                },
            })
            .unwrap();
        handles.push(h);
    }

    let mut outs = Vec::with_capacity(handles.len());
    for mut h in handles {
        let mut toks = Vec::new();
        while let Some(ev) = h.rx.recv().await {
            if let TokenEvent::Token { token_id, .. } = ev {
                toks.push(token_id);
            }
            if matches!(ev, TokenEvent::Finished { .. }) {
                break;
            }
        }
        outs.push(toks);
    }
    let snap = metrics.snapshot();
    engine.shutdown();
    (outs, snap)
}

#[tokio::test]
async fn test_paged_candle_coalesced_prefix_sharing_and_isolation_cpu() {
    let tenants = ["t-alpha", "t-alpha", "t-alpha", "t-alpha", "t-beta", "t-beta"];
    let (cold_outs, cold_snap) =
        run_paged_tiny_burst(CandleDeviceKind::Cpu, false, &tenants).await;
    let (coal_outs, coal_snap) =
        run_paged_tiny_burst(CandleDeviceKind::Cpu, true, &tenants).await;

    assert_eq!(cold_outs, coal_outs);
    assert_eq!(cold_snap.prefix_cache_hits, 0);
    // 4 t-alpha requests -> 1 leader + 3 followers; 2 t-beta requests -> 1 leader + 1 follower.
    assert_eq!(coal_snap.coalesced_requests_total, 4);
    assert_eq!(coal_snap.prefix_cache_hits, 4);
    assert_eq!(coal_snap.redundant_prefill_tokens_total, 0);
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn test_paged_candle_coalesced_prefix_sharing_and_isolation_metal() {
    let tenants = ["t-alpha", "t-alpha", "t-alpha", "t-alpha", "t-beta", "t-beta"];
    let (cold_outs, _) = run_paged_tiny_burst(CandleDeviceKind::Metal, false, &tenants).await;
    let (coal_outs, coal_snap) =
        run_paged_tiny_burst(CandleDeviceKind::Metal, true, &tenants).await;

    assert_eq!(cold_outs, coal_outs);
    assert_eq!(coal_snap.coalesced_requests_total, 4);
    assert_eq!(coal_snap.prefix_cache_hits, 4);
    assert_eq!(coal_snap.redundant_prefill_tokens_total, 0);
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn test_paged_candle_coalesced_prefix_sharing_and_isolation_cuda() {
    let tenants = ["t-alpha", "t-alpha", "t-alpha", "t-alpha", "t-beta", "t-beta"];
    let (cold_outs, _) = run_paged_tiny_burst(CandleDeviceKind::Cuda, false, &tenants).await;
    let (coal_outs, coal_snap) =
        run_paged_tiny_burst(CandleDeviceKind::Cuda, true, &tenants).await;

    assert_eq!(cold_outs, coal_outs);
    assert_eq!(coal_snap.coalesced_requests_total, 4);
    assert_eq!(coal_snap.prefix_cache_hits, 4);
    assert_eq!(coal_snap.redundant_prefill_tokens_total, 0);
}
