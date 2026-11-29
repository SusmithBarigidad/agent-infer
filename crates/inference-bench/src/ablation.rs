use inference_executor::SimulationTimingMode;
use inference_scheduler::SchedulerConfig;
use serde::Serialize;

use crate::runner::{run_in_process_workload, BenchmarkReport};
use crate::workload::WorkloadKind;

#[derive(Debug, Clone, Serialize)]
pub struct AblationRow {
    pub experiment: String,
    pub variant: String,
    pub report: BenchmarkReport,
}

/// Runs controlled A/B ablations isolating each architectural feature's individual impact.
pub async fn run_ablation_suite() -> Vec<AblationRow> {
    let mut rows = Vec::new();

    // 1. RadixAttention Prefix Caching (HighPrefixSharing)
    for (label, enabled) in [("off", false), ("on", true)] {
        let cfg = SchedulerConfig {
            enable_radix_cache: enabled,
            ..Default::default()
        };
        let r = run_in_process_workload(
            WorkloadKind::HighPrefixSharing,
            cfg,
            4096,
            SimulationTimingMode::ScaledLatency(50),
        )
        .await;
        rows.push(AblationRow {
            experiment: "radix_prefix_caching".into(),
            variant: label.into(),
            report: r,
        });
    }

    // 2. Predictive Cache Retention under Constrained KV Pool (CodingAgentDiscovery)
    for (label, enabled) in [("off", false), ("on", true)] {
        let cfg = SchedulerConfig {
            enable_predictive_retention: enabled,
            enable_agent_critical_path: true,
            ..Default::default()
        };
        let r = run_in_process_workload(
            WorkloadKind::CodingAgentDiscovery,
            cfg,
            320, // deliberately tight KV budget to trigger eviction pressure
            SimulationTimingMode::ZeroDelay,
        )
        .await;
        rows.push(AblationRow {
            experiment: "predictive_retention_tight_kv".into(),
            variant: label.into(),
            report: r,
        });
    }

    // 3. Agent Critical-Path Prioritization under saturated batch capacity (CodingAgentDiscovery)
    for (label, enabled) in [("fifo", false), ("critical_path", true)] {
        let cfg = SchedulerConfig {
            enable_agent_critical_path: enabled,
            max_batch_size: 4,
            ..Default::default()
        };
        let r = run_in_process_workload(
            WorkloadKind::CodingAgentDiscovery,
            cfg,
            4096,
            SimulationTimingMode::ScaledLatency(50),
        )
        .await;
        rows.push(AblationRow {
            experiment: "agent_critical_path_c4".into(),
            variant: label.into(),
            report: r,
        });
    }

    // 4. Adaptive Chunked Prefill (MixedPrefillDecode)
    for (label, enabled) in [("off", false), ("on", true)] {
        let cfg = SchedulerConfig {
            enable_chunked_prefill: enabled,
            max_prefill_tokens_per_step: 512,
            ..Default::default()
        };
        let r = run_in_process_workload(
            WorkloadKind::MixedPrefillDecode,
            cfg,
            4096,
            SimulationTimingMode::ScaledLatency(50),
        )
        .await;
        rows.push(AblationRow {
            experiment: "chunked_prefill_mixed".into(),
            variant: label.into(),
            report: r,
        });
    }

    // 5. Overlapped CPU-Scheduling / Execution Pipeline
    for (label, enabled) in [("sync", false), ("overlap", true)] {
        let cfg = SchedulerConfig {
            enable_overlap_scheduling: enabled,
            use_lockfree_queue: true,
            ..Default::default()
        };
        let r = run_in_process_workload(
            WorkloadKind::Concurrent(64),
            cfg,
            4096,
            SimulationTimingMode::ScaledLatency(50),
        )
        .await;
        rows.push(AblationRow {
            experiment: "overlap_scheduling".into(),
            variant: label.into(),
            report: r,
        });
    }

    rows
}
