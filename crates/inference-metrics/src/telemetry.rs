use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Once;

use serde::{Deserialize, Serialize};
use tracing_subscriber::EnvFilter;

use crate::histogram::{LatencyHistogram, LatencySummary};
use crate::slo::{GoodputTracker, SloConfig};

static TRACING_INIT: Once = Once::new();

/// Initializes structured tracing once per process.
pub fn init_tracing(default_filter: &str) {
    TRACING_INIT.call_once(|| {
        let filter = EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| EnvFilter::new(default_filter));
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(true)
            .try_init();
    });
}

/// Serializable point-in-time snapshot of engine performance metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricsSnapshot {
    pub requests_submitted: u64,
    pub requests_completed: u64,
    pub requests_cancelled: u64,
    pub requests_rejected: u64,
    pub active_requests: u64,
    pub waiting_requests: u64,
    pub prompt_tokens_total: u64,
    pub prefill_tokens_computed_total: u64,
    pub redundant_prefill_tokens_total: u64,
    pub generated_tokens_total: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub potential_reusable_tokens_total: u64,
    pub prefix_cached_tokens_reused: u64,
    pub coalesced_requests_total: u64,
    pub coalesced_tokens_avoided_total: u64,
    pub coalesced_tokens_saved_total: u64,
    pub coalesce_failed_attempts_total: u64,
    pub coalesce_bypassed_deadline_total: u64,
    pub coalesce_leader_failovers_total: u64,
    pub kv_evictions_total: u64,
    pub preemptions_total: u64,
    pub scheduler_steps_total: u64,
    pub gpu_active_us_total: u64,
    pub gpu_idle_us_total: u64,
    pub slo_goodput_ratio: f64,
    #[serde(default)]
    pub policy_action_independent_total: u64,
    #[serde(default)]
    pub policy_action_coalesce_total: u64,
    #[serde(default)]
    pub policy_action_cache_batch_total: u64,
    #[serde(default)]
    pub policy_action_critical_path_total: u64,
    #[serde(default)]
    pub policy_action_defer_total: u64,
    #[serde(default)]
    pub policy_action_predictive_retain_total: u64,
    #[serde(default)]
    pub starvation_promotions_total: u64,
    #[serde(default)]
    pub request_slo_met_total: u64,
    #[serde(default)]
    pub request_slo_violated_total: u64,
    pub ttft_us: LatencySummary,
    pub ttfb_us: LatencySummary,
    pub tpot_us: LatencySummary,
    pub itl_us: LatencySummary,
    pub e2e_us: LatencySummary,
    pub scheduler_step_us: LatencySummary,
    pub radix_lookup_us: LatencySummary,
    pub kernel_launch_us: LatencySummary,
}

/// Central lock-free/low-overhead telemetry registry shared across runtime crates.
pub struct MetricsRegistry {
    pub requests_submitted: AtomicU64,
    pub requests_completed: AtomicU64,
    pub requests_cancelled: AtomicU64,
    pub requests_rejected: AtomicU64,
    pub active_requests: AtomicU64,
    pub waiting_requests: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub prefill_tokens_computed_total: AtomicU64,
    pub redundant_prefill_tokens_total: AtomicU64,
    pub generated_tokens_total: AtomicU64,
    pub prefix_cache_hits: AtomicU64,
    pub prefix_cache_misses: AtomicU64,
    pub potential_reusable_tokens_total: AtomicU64,
    pub prefix_cached_tokens_reused: AtomicU64,
    pub coalesced_requests_total: AtomicU64,
    pub coalesced_tokens_avoided_total: AtomicU64,
    pub coalesced_tokens_saved_total: AtomicU64,
    pub coalesce_failed_attempts_total: AtomicU64,
    pub coalesce_bypassed_deadline_total: AtomicU64,
    pub coalesce_leader_failovers_total: AtomicU64,
    pub kv_evictions_total: AtomicU64,
    pub preemptions_total: AtomicU64,
    pub scheduler_steps_total: AtomicU64,
    pub gpu_active_us_total: AtomicU64,
    pub gpu_idle_us_total: AtomicU64,
    pub policy_action_independent_total: AtomicU64,
    pub policy_action_coalesce_total: AtomicU64,
    pub policy_action_cache_batch_total: AtomicU64,
    pub policy_action_critical_path_total: AtomicU64,
    pub policy_action_defer_total: AtomicU64,
    pub policy_action_predictive_retain_total: AtomicU64,
    pub starvation_promotions_total: AtomicU64,
    pub request_slo_met_total: AtomicU64,
    pub request_slo_violated_total: AtomicU64,
    pub goodput: GoodputTracker,
    pub ttft_us: LatencyHistogram,
    pub ttfb_us: LatencyHistogram,
    pub tpot_us: LatencyHistogram,
    pub itl_us: LatencyHistogram,
    pub e2e_us: LatencyHistogram,
    pub scheduler_step_us: LatencyHistogram,
    pub radix_lookup_us: LatencyHistogram,
    pub kernel_launch_us: LatencyHistogram,
}

impl Default for MetricsRegistry {
    fn default() -> Self {
        Self::new(SloConfig::default())
    }
}

impl MetricsRegistry {
    pub fn new(slo_config: SloConfig) -> Self {
        Self {
            requests_submitted: AtomicU64::new(0),
            requests_completed: AtomicU64::new(0),
            requests_cancelled: AtomicU64::new(0),
            requests_rejected: AtomicU64::new(0),
            active_requests: AtomicU64::new(0),
            waiting_requests: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            prefill_tokens_computed_total: AtomicU64::new(0),
            redundant_prefill_tokens_total: AtomicU64::new(0),
            generated_tokens_total: AtomicU64::new(0),
            prefix_cache_hits: AtomicU64::new(0),
            prefix_cache_misses: AtomicU64::new(0),
            potential_reusable_tokens_total: AtomicU64::new(0),
            prefix_cached_tokens_reused: AtomicU64::new(0),
            coalesced_requests_total: AtomicU64::new(0),
            coalesced_tokens_avoided_total: AtomicU64::new(0),
            coalesced_tokens_saved_total: AtomicU64::new(0),
            coalesce_failed_attempts_total: AtomicU64::new(0),
            coalesce_bypassed_deadline_total: AtomicU64::new(0),
            coalesce_leader_failovers_total: AtomicU64::new(0),
            kv_evictions_total: AtomicU64::new(0),
            preemptions_total: AtomicU64::new(0),
            scheduler_steps_total: AtomicU64::new(0),
            gpu_active_us_total: AtomicU64::new(0),
            gpu_idle_us_total: AtomicU64::new(0),
            policy_action_independent_total: AtomicU64::new(0),
            policy_action_coalesce_total: AtomicU64::new(0),
            policy_action_cache_batch_total: AtomicU64::new(0),
            policy_action_critical_path_total: AtomicU64::new(0),
            policy_action_defer_total: AtomicU64::new(0),
            policy_action_predictive_retain_total: AtomicU64::new(0),
            starvation_promotions_total: AtomicU64::new(0),
            request_slo_met_total: AtomicU64::new(0),
            request_slo_violated_total: AtomicU64::new(0),
            goodput: GoodputTracker::new(slo_config),
            ttft_us: LatencyHistogram::new(),
            ttfb_us: LatencyHistogram::new(),
            tpot_us: LatencyHistogram::new(),
            itl_us: LatencyHistogram::new(),
            e2e_us: LatencyHistogram::new(),
            scheduler_step_us: LatencyHistogram::new(),
            radix_lookup_us: LatencyHistogram::new(),
            kernel_launch_us: LatencyHistogram::new(),
        }
    }

    pub fn snapshot(&self) -> MetricsSnapshot {
        MetricsSnapshot {
            requests_submitted: self.requests_submitted.load(Ordering::Relaxed),
            requests_completed: self.requests_completed.load(Ordering::Relaxed),
            requests_cancelled: self.requests_cancelled.load(Ordering::Relaxed),
            requests_rejected: self.requests_rejected.load(Ordering::Relaxed),
            active_requests: self.active_requests.load(Ordering::Relaxed),
            waiting_requests: self.waiting_requests.load(Ordering::Relaxed),
            prompt_tokens_total: self.prompt_tokens_total.load(Ordering::Relaxed),
            prefill_tokens_computed_total: self.prefill_tokens_computed_total.load(Ordering::Relaxed),
            redundant_prefill_tokens_total: self.redundant_prefill_tokens_total.load(Ordering::Relaxed),
            generated_tokens_total: self.generated_tokens_total.load(Ordering::Relaxed),
            prefix_cache_hits: self.prefix_cache_hits.load(Ordering::Relaxed),
            prefix_cache_misses: self.prefix_cache_misses.load(Ordering::Relaxed),
            potential_reusable_tokens_total: self.potential_reusable_tokens_total.load(Ordering::Relaxed),
            prefix_cached_tokens_reused: self.prefix_cached_tokens_reused.load(Ordering::Relaxed),
            coalesced_requests_total: self.coalesced_requests_total.load(Ordering::Relaxed),
            coalesced_tokens_avoided_total: self.coalesced_tokens_avoided_total.load(Ordering::Relaxed),
            coalesced_tokens_saved_total: self.coalesced_tokens_saved_total.load(Ordering::Relaxed),
            coalesce_failed_attempts_total: self.coalesce_failed_attempts_total.load(Ordering::Relaxed),
            coalesce_bypassed_deadline_total: self.coalesce_bypassed_deadline_total.load(Ordering::Relaxed),
            coalesce_leader_failovers_total: self.coalesce_leader_failovers_total.load(Ordering::Relaxed),
            kv_evictions_total: self.kv_evictions_total.load(Ordering::Relaxed),
            preemptions_total: self.preemptions_total.load(Ordering::Relaxed),
            scheduler_steps_total: self.scheduler_steps_total.load(Ordering::Relaxed),
            gpu_active_us_total: self.gpu_active_us_total.load(Ordering::Relaxed),
            gpu_idle_us_total: self.gpu_idle_us_total.load(Ordering::Relaxed),
            slo_goodput_ratio: self.goodput.goodput_ratio(),
            policy_action_independent_total: self.policy_action_independent_total.load(Ordering::Relaxed),
            policy_action_coalesce_total: self.policy_action_coalesce_total.load(Ordering::Relaxed),
            policy_action_cache_batch_total: self.policy_action_cache_batch_total.load(Ordering::Relaxed),
            policy_action_critical_path_total: self.policy_action_critical_path_total.load(Ordering::Relaxed),
            policy_action_defer_total: self.policy_action_defer_total.load(Ordering::Relaxed),
            policy_action_predictive_retain_total: self.policy_action_predictive_retain_total.load(Ordering::Relaxed),
            starvation_promotions_total: self.starvation_promotions_total.load(Ordering::Relaxed),
            request_slo_met_total: self.request_slo_met_total.load(Ordering::Relaxed),
            request_slo_violated_total: self.request_slo_violated_total.load(Ordering::Relaxed),
            ttft_us: self.ttft_us.summary(),
            ttfb_us: self.ttfb_us.summary(),
            tpot_us: self.tpot_us.summary(),
            itl_us: self.itl_us.summary(),
            e2e_us: self.e2e_us.summary(),
            scheduler_step_us: self.scheduler_step_us.summary(),
            radix_lookup_us: self.radix_lookup_us.summary(),
            kernel_launch_us: self.kernel_launch_us.summary(),
        }
    }

    /// Formats metrics in Prometheus text exposition format for `/metrics`.
    pub fn export_prometheus(&self) -> String {
        let s = self.snapshot();
        format!(
            "# HELP agent_infer_requests_submitted_total Total submitted requests\n\
             # TYPE agent_infer_requests_submitted_total counter\n\
             agent_infer_requests_submitted_total {}\n\
             agent_infer_requests_completed_total {}\n\
             agent_infer_requests_cancelled_total {}\n\
             agent_infer_requests_rejected_total {}\n\
             agent_infer_active_requests {}\n\
             agent_infer_waiting_requests {}\n\
             agent_infer_prompt_tokens_total {}\n\
             agent_infer_prefill_tokens_computed_total {}\n\
             agent_infer_redundant_prefill_tokens_total {}\n\
             agent_infer_generated_tokens_total {}\n\
             agent_infer_prefix_cache_hits_total {}\n\
             agent_infer_prefix_cache_misses_total {}\n\
             agent_infer_potential_reusable_tokens_total {}\n\
             agent_infer_prefix_cached_tokens_reused_total {}\n\
             agent_infer_coalesced_requests_total {}\n\
             agent_infer_coalesced_tokens_avoided_total {}\n\
             agent_infer_coalesced_tokens_saved_total {}\n\
             agent_infer_coalesce_failed_attempts_total {}\n\
             agent_infer_kv_evictions_total {}\n\
             agent_infer_preemptions_total {}\n\
             agent_infer_scheduler_steps_total {}\n\
             agent_infer_slo_goodput_ratio {:.6}\n\
             agent_infer_policy_action_independent_total {}\n\
             agent_infer_policy_action_coalesce_total {}\n\
             agent_infer_policy_action_cache_batch_total {}\n\
             agent_infer_policy_action_critical_path_total {}\n\
             agent_infer_policy_action_defer_total {}\n\
             agent_infer_policy_action_predictive_retain_total {}\n\
             agent_infer_starvation_promotions_total {}\n\
             agent_infer_request_slo_met_total {}\n\
             agent_infer_request_slo_violated_total {}\n\
             agent_infer_ttft_us_p50 {}\n\
             agent_infer_ttft_us_p95 {}\n\
             agent_infer_ttft_us_p99 {}\n\
             agent_infer_tpot_us_p50 {}\n\
             agent_infer_tpot_us_p99 {}\n\
             agent_infer_scheduler_step_us_p50 {}\n\
             agent_infer_scheduler_step_us_p99 {}\n\
             agent_infer_radix_lookup_us_p99 {}\n",
            s.requests_submitted,
            s.requests_completed,
            s.requests_cancelled,
            s.requests_rejected,
            s.active_requests,
            s.waiting_requests,
            s.prompt_tokens_total,
            s.prefill_tokens_computed_total,
            s.redundant_prefill_tokens_total,
            s.generated_tokens_total,
            s.prefix_cache_hits,
            s.prefix_cache_misses,
            s.potential_reusable_tokens_total,
            s.prefix_cached_tokens_reused,
            s.coalesced_requests_total,
            s.coalesced_tokens_avoided_total,
            s.coalesced_tokens_saved_total,
            s.coalesce_failed_attempts_total,
            s.kv_evictions_total,
            s.preemptions_total,
            s.scheduler_steps_total,
            s.slo_goodput_ratio,
            s.policy_action_independent_total,
            s.policy_action_coalesce_total,
            s.policy_action_cache_batch_total,
            s.policy_action_critical_path_total,
            s.policy_action_defer_total,
            s.policy_action_predictive_retain_total,
            s.starvation_promotions_total,
            s.request_slo_met_total,
            s.request_slo_violated_total,
            s.ttft_us.p50_us,
            s.ttft_us.p95_us,
            s.ttft_us.p99_us,
            s.tpot_us.p50_us,
            s.tpot_us.p99_us,
            s.scheduler_step_us.p50_us,
            s.scheduler_step_us.p99_us,
            s.radix_lookup_us.p99_us,
        )
    }
}
