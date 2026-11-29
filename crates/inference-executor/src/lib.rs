//! Hardware-agnostic model execution backends (Simulated GPU, Candle CPU/Metal/CUDA, FlashInfer FFI).

pub mod candle_qwen3;
pub mod cuda_ffi;
pub mod cuda_graph;
pub mod paged_candle_qwen3;
pub mod simulated;
pub mod speculative;
pub mod types;

pub use candle_qwen3::{CandleDeviceKind, CandleExecutor};
pub use cuda_graph::{CudaGraphBucketCache, CudaGraphStats};
pub use paged_candle_qwen3::{PagedCandleQwen3Executor, PagedExecutorOptConfig};
pub use simulated::{GpuProfile, SimulatedGpuExecutor, SimulationTimingMode};
pub use speculative::{SpeculativeDecoder, SpeculativeResult};
pub use types::{
    BackendInfo, ExecutionBatch, ExecutorError, ModelExecutor, ModelPreset, ScheduledSeqInput,
    SeqStepOutput, StepOutput,
};
