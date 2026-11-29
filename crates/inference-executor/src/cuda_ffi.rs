//! Safe descriptor types and `#[cfg(feature = "cuda")]` C-ABI bindings for FlashInfer
//! paged KV attention and CUDA Graph capture/replay without Python or PyTorch.

use serde::{Deserialize, Serialize};

/// Safe host-side descriptor passed across the C-ABI boundary to AOT-compiled FlashInfer kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FlashInferPagedKvPlan {
    pub batch_size: i32,
    pub num_qo_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub page_size: i32,
    pub enable_cuda_graph: bool,
}

/// Device-pointer launch packet for `BatchDecodeWithPagedKVCacheRun` / `BatchPrefillWithPagedKVCacheRun`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FlashInferLaunchPointers {
    pub q_ptr: u64,
    pub paged_k_cache_ptr: u64,
    pub paged_v_cache_ptr: u64,
    pub paged_kv_indptr_ptr: u64,
    pub paged_kv_indices_ptr: u64,
    pub paged_kv_last_page_len_ptr: u64,
    pub out_ptr: u64,
    pub cuda_stream_ptr: u64,
}

#[cfg(feature = "cuda")]
pub mod ffi {
    use super::{FlashInferLaunchPointers, FlashInferPagedKvPlan};

    // Note: Link against `libagent_infer_flashinfer.so` when AOT FlashInfer kernels are built
    // in the CUDA Docker image (`deploy/gcp` / `Dockerfile`). Until linked, Candle CUDA kernels
    // execute attention natively in pure Rust + `cudarc`.
    extern "C" {
        /// Launches FlashInfer's AOT-compiled paged decode attention kernel on `ptrs.cuda_stream_ptr`.
        ///
        /// # Safety
        /// - All device pointers in `ptrs` must point to valid device allocations on the active CUDA
        ///   device with lifetimes exceeding the completion of `ptrs.cuda_stream_ptr`.
        /// - `plan.head_dim` must be 64, 128, or 256 and `plan.num_qo_heads % plan.num_kv_heads == 0`.
        #[allow(dead_code)]
        pub fn agent_infer_flashinfer_paged_decode(
            plan: *const FlashInferPagedKvPlan,
            ptrs: *const FlashInferLaunchPointers,
        ) -> i32;
    }
}
