use inference_cache::KvDtype;
use serde::{Deserialize, Serialize};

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
    pub enable_radix_cache: bool,
    pub enable_predictive_retention: bool,
    pub enable_agent_critical_path: bool,
    pub enable_overlap_scheduling: bool,
    pub use_lockfree_queue: bool,
    pub kv_high_watermark: f64,
    pub max_waiting_requests: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            model_id: "Qwen/Qwen3-8B".to_string(),
            rope_config_hash: 0x517cc1b727220a95,
            kv_dtype: KvDtype::Bf16,
            block_size_tokens: 16,
            max_batch_size: 256,
            max_prefill_tokens_per_step: 2048,
            enable_chunked_prefill: true,
            enable_radix_cache: true,
            enable_predictive_retention: true,
            enable_agent_critical_path: true,
            enable_overlap_scheduling: false,
            use_lockfree_queue: false,
            kv_high_watermark: 0.92,
            max_waiting_requests: 1024,
        }
    }
}
