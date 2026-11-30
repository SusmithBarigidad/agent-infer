use inference_cache::KvDtype;
use serde::{Deserialize, Serialize};

use crate::cost_model::HardwareCostModel;
use crate::policy::{AcaasConfig, SchedulingPolicy};

/// Prefill chunking strategy used when interleaving prefill and decode in continuous batching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChunkedPrefillPolicy {
    /// No chunking cap beyond `max_prefill_tokens_per_step`.
    Disabled,
    /// Legacy equal split (`budget / eligible_count`), prone to processor-sharing convoys.
    FixedEqualSplit,
    /// Sequential head-first chunking capped at a fixed token budget per prefill sequence.
    SequentialFixed(usize),
    /// Decode-first sequential chunking: uses full budget when `active_decodes == 0`,
    /// otherwise scales chunk size smoothly with decode load (`budget * 4 / (4 + active_decodes)`).
    Adaptive,
}

/// Configuration for in-flight prefix coalescing across co-arriving / active prefill requests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoalesceConfig {
    pub enabled: bool,
    /// Minimum block-aligned shared prefix length (in tokens) eligible for coalescing.
    pub min_shared_tokens: usize,
    /// Maximum scheduler steps a follower will wait before bypassing coalescing (starvation bound).
    pub max_wait_steps: usize,
    /// Dynamic cost threshold: coalesce only if `leader_remaining <= shared_len * benefit_ratio`.
    pub benefit_ratio: f64,
    /// Boost leader scheduling priority proportional to waiting follower fan-out.
    pub promote_leader_by_fanout: bool,
    /// Minimum chunk size floor used by adaptive prefill chunking under heavy decode load.
    pub min_adaptive_chunk_tokens: usize,
}

impl Default for CoalesceConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_shared_tokens: 128,
            max_wait_steps: 16,
            benefit_ratio: 0.75,
            promote_leader_by_fanout: true,
            min_adaptive_chunk_tokens: 256,
        }
    }
}

/// Tunable configuration for `ContinuousBatchScheduler` and `InferenceEngine`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerConfig {
    pub model_id: String,
    pub rope_config_hash: u64,
    pub kv_dtype: KvDtype,
    pub block_size_tokens: usize,
    pub max_batch_size: usize,
    pub max_prefill_tokens_per_step: usize,
    pub enable_chunked_prefill: bool,
    pub chunked_prefill_policy: ChunkedPrefillPolicy,
    pub enable_radix_cache: bool,
    pub enable_predictive_retention: bool,
    pub enable_agent_critical_path: bool,
    pub enable_overlap_scheduling: bool,
    pub use_lockfree_queue: bool,
    pub kv_high_watermark: f64,
    pub max_waiting_requests: usize,
    pub coalesce: CoalesceConfig,
    /// High-level scheduling algorithm (`AdaptiveCostAware` by default).
    pub policy: SchedulingPolicy,
    /// Interpretable hyperparameters for `AdaptiveCostAware`.
    pub acaas: AcaasConfig,
    /// Calibrated hardware execution cost model (updated online via `observe_step`).
    pub cost_model: HardwareCostModel,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        let model_id = "Qwen/Qwen3-8B".to_string();
        let cost_model = HardwareCostModel::for_model_id(&model_id);
        Self {
            model_id,
            rope_config_hash: 0x517cc1b727220a95,
            kv_dtype: KvDtype::Bf16,
            block_size_tokens: 16,
            max_batch_size: 256,
            max_prefill_tokens_per_step: 2048,
            enable_chunked_prefill: true,
            chunked_prefill_policy: ChunkedPrefillPolicy::Adaptive,
            enable_radix_cache: true,
            enable_predictive_retention: true,
            enable_agent_critical_path: true,
            enable_overlap_scheduling: true,
            use_lockfree_queue: false,
            kv_high_watermark: 0.92,
            max_waiting_requests: 1024,
            coalesce: CoalesceConfig::default(),
            policy: SchedulingPolicy::AdaptiveCostAware,
            acaas: AcaasConfig::default(),
            cost_model,
        }
    }
}

impl SchedulerConfig {
    /// Applies a named `SchedulingPolicy`, aligning boolean feature gates cleanly.
    pub fn with_policy(mut self, policy: SchedulingPolicy) -> Self {
        self.policy = policy;
        match policy {
            SchedulingPolicy::Fifo => {
                self.enable_radix_cache = false;
                self.enable_predictive_retention = false;
                self.enable_agent_critical_path = false;
                self.coalesce.enabled = false;
            }
            SchedulingPolicy::LongestPrefixMatch => {
                self.enable_radix_cache = true;
                self.enable_predictive_retention = false;
                self.enable_agent_critical_path = false;
                self.coalesce.enabled = false;
            }
            SchedulingPolicy::UnconditionalCoalescing => {
                self.enable_radix_cache = true;
                self.enable_predictive_retention = false;
                self.enable_agent_critical_path = false;
                self.coalesce.enabled = true;
            }
            SchedulingPolicy::CriticalPathOnly => {
                self.enable_radix_cache = true;
                self.enable_predictive_retention = false;
                self.enable_agent_critical_path = true;
                self.coalesce.enabled = false;
            }
            SchedulingPolicy::ContinuumTtl => {
                self.enable_radix_cache = true;
                self.enable_predictive_retention = true;
                self.enable_agent_critical_path = false;
                self.coalesce.enabled = false;
            }
            SchedulingPolicy::TopasWorkflow => {
                self.enable_radix_cache = true;
                self.enable_predictive_retention = true;
                self.enable_agent_critical_path = true;
                self.coalesce.enabled = false;
            }
            SchedulingPolicy::AdaptiveCostAware => {
                self.enable_radix_cache = true;
                self.enable_predictive_retention = true;
                self.enable_agent_critical_path = true;
                self.coalesce.enabled = true;
            }
        }
        self
    }

    /// Resolves effective chunking policy, honoring `enable_chunked_prefill = false` overrides.
    pub fn effective_chunk_policy(&self) -> ChunkedPrefillPolicy {
        if !self.enable_chunked_prefill {
            ChunkedPrefillPolicy::Disabled
        } else {
            self.chunked_prefill_policy
        }
    }
}
