use inference_memory::{BlockConfig, BlockId, DeviceKind};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ExecutorError {
    #[error("execution backend error: {0}")]
    Backend(String),
    #[error("model loading error: {0}")]
    ModelLoad(String),
    #[error("invalid batch: {0}")]
    InvalidBatch(String),
}

/// Supported Qwen3 model geometries (plus tiny offline test geometry).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelPreset {
    TinyTest,
    #[serde(rename = "qwen3-0.6b")]
    Qwen3_0_6B,
    #[serde(rename = "qwen3-4b")]
    Qwen3_4B,
    #[serde(rename = "qwen3-8b")]
    Qwen3_8B,
}

impl ModelPreset {
    pub const fn name(self) -> &'static str {
        match self {
            ModelPreset::TinyTest => "qwen3-tiny-test",
            ModelPreset::Qwen3_0_6B => "Qwen/Qwen3-0.6B",
            ModelPreset::Qwen3_4B => "Qwen/Qwen3-4B",
            ModelPreset::Qwen3_8B => "Qwen/Qwen3-8B",
        }
    }

    pub const fn weight_bytes_bf16(self) -> usize {
        match self {
            ModelPreset::TinyTest => 16 * 1024 * 1024,
            ModelPreset::Qwen3_0_6B => 1_200_000_000,
            ModelPreset::Qwen3_4B => 8_000_000_000,
            ModelPreset::Qwen3_8B => 16_400_000_000,
        }
    }

    pub const fn flops_per_token_prefill(self) -> u64 {
        // ~ 2 * active_params FLOPs per token
        match self {
            ModelPreset::TinyTest => 10_000_000,
            ModelPreset::Qwen3_0_6B => 1_200_000_000,
            ModelPreset::Qwen3_4B => 8_000_000_000,
            ModelPreset::Qwen3_8B => 16_400_000_000,
        }
    }

    pub fn block_config(self, num_blocks: usize, block_size_tokens: usize) -> BlockConfig {
        match self {
            ModelPreset::TinyTest => BlockConfig {
                block_size_tokens,
                num_blocks,
                num_layers: 2,
                num_kv_heads: 2,
                head_dim: 16,
                dtype_bytes: 2,
            },
            ModelPreset::Qwen3_0_6B => BlockConfig::qwen3_0_6b(num_blocks, block_size_tokens),
            ModelPreset::Qwen3_4B => BlockConfig::qwen3_4b(num_blocks, block_size_tokens),
            ModelPreset::Qwen3_8B => BlockConfig::qwen3_8b(num_blocks, block_size_tokens),
        }
    }
}

/// Per-sequence input descriptor passed from `inference-scheduler` to `ModelExecutor`.
#[derive(Debug, Clone)]
pub struct ScheduledSeqInput {
    pub seq_id: u64,
    pub token_ids: Vec<u32>,
    /// Offset in the sequence where `token_ids` begins (equals already-computed + cached prefix tokens).
    pub position_offset: usize,
    pub total_prompt_len: usize,
    pub is_prefill_chunk: bool,
    pub is_final_prefill_chunk: bool,
    pub block_table: Vec<BlockId>,
    pub temperature: f32,
    pub top_p: f32,
    pub eos_token_id: u32,
}

/// Unified prefill+decode execution batch for a single scheduler iteration.
#[derive(Debug, Clone)]
pub struct ExecutionBatch {
    pub step_id: u64,
    pub sequences: Vec<ScheduledSeqInput>,
}

impl ExecutionBatch {
    pub fn total_tokens(&self) -> usize {
        self.sequences.iter().map(|s| s.token_ids.len()).sum()
    }

    pub fn prefill_tokens(&self) -> usize {
        self.sequences
            .iter()
            .filter(|s| s.is_prefill_chunk)
            .map(|s| s.token_ids.len())
            .sum()
    }

    pub fn decode_count(&self) -> usize {
        self.sequences.iter().filter(|s| !s.is_prefill_chunk).count()
    }
}

/// Per-sequence output produced by `ModelExecutor::execute_step`.
#[derive(Debug, Clone)]
pub struct SeqStepOutput {
    pub seq_id: u64,
    /// `Some(token_id)` when a token was sampled (final prefill chunk or decode step);
    /// `None` for intermediate chunked prefill steps.
    pub sampled_token: Option<u32>,
}

/// Step-level output and hardware timing telemetry.
#[derive(Debug, Clone)]
pub struct StepOutput {
    pub step_id: u64,
    pub seq_outputs: Vec<SeqStepOutput>,
    pub kernel_launch_us: u64,
    pub step_exec_us: u64,
    pub cuda_graph_replayed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendInfo {
    pub name: String,
    pub device: DeviceKind,
    pub model_name: String,
    pub supports_cuda_graphs: bool,
}

/// Hardware-agnostic execution backend trait.
///
/// Moving from Apple Metal to NVIDIA CUDA or Simulated GPU requires swapping only the
/// `ModelExecutor` implementation—all scheduling, radix caching, and agent DAG logic stays identical.
pub trait ModelExecutor: Send + Sync {
    fn execute_step(&self, batch: &ExecutionBatch) -> Result<StepOutput, ExecutorError>;
    fn backend_info(&self) -> BackendInfo;
    fn kv_capacity_blocks(&self) -> usize;
    fn supports_external_paged_kv(&self) -> bool {
        true
    }
    fn release_sequence(&self, _seq_id: u64) {}
}
