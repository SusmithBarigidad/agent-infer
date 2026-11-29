use std::sync::Arc;

use inference_agent::AgentMetadata;
use inference_bench::runner::run_in_process_workload;
use inference_bench::workload::WorkloadKind;
use inference_cache::{CacheNamespaceKey, KvDtype, RadixCache};
use inference_executor::{
    GpuProfile, ModelExecutor, ModelPreset, SimulatedGpuExecutor, SimulationTimingMode,
};
use inference_memory::{BlockConfig, BlockPool};
use inference_metrics::MetricsRegistry;
use inference_scheduler::{InferenceEngine, InferenceRequest, SamplingParams, SchedulerConfig, TokenEvent};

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
