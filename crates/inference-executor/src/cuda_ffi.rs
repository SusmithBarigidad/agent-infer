//! Safe descriptor types and `#[cfg(feature = "cuda")]` FFI wrappers for custom CUDA
//! paged attention / fused projection kernels, CUDA Graph capture/replay, and optional
//! FlashInfer AOT bindings.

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

/// Device-pointer launch packet for `BatchDecodeWithPagedKVCacheDispatched`.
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

/// Returns true if FlashInfer C++ headers were compiled into this binary.
pub fn is_flashinfer_available() -> bool {
    cfg!(all(feature = "cuda", has_flashinfer))
}

#[cfg(feature = "cuda")]
pub mod ffi {
    use std::ffi::c_void;

    #[cfg(has_flashinfer)]
    use super::{FlashInferLaunchPointers, FlashInferPagedKvPlan};

    extern "C" {
        pub fn agent_infer_silu_and_mul_bf16(
            gate_up: *const c_void,
            out: *mut c_void,
            total_tokens: i32,
            inter_dim: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn agent_infer_silu_and_mul_f32(
            gate_up: *const c_void,
            out: *mut c_void,
            total_tokens: i32,
            inter_dim: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn agent_infer_batched_rope_and_kv_write_bf16(
            q: *mut c_void,
            k: *mut c_void,
            v: *const c_void,
            cos_table: *const c_void,
            sin_table: *const c_void,
            positions: *const u32,
            slot_mapping: *const i32,
            k_pool: *mut c_void,
            v_pool: *mut c_void,
            total_tokens: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            block_size: i32,
            v_row_stride: i64,
            stream: *mut c_void,
        ) -> i32;

        pub fn agent_infer_batched_rope_and_kv_write_f32(
            q: *mut c_void,
            k: *mut c_void,
            v: *const c_void,
            cos_table: *const c_void,
            sin_table: *const c_void,
            positions: *const u32,
            slot_mapping: *const i32,
            k_pool: *mut c_void,
            v_pool: *mut c_void,
            total_tokens: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            block_size: i32,
            v_row_stride: i64,
            stream: *mut c_void,
        ) -> i32;

        pub fn agent_infer_paged_decode_attention_bf16(
            q: *const c_void,
            k_pool: *const c_void,
            v_pool: *const c_void,
            decode_token_indices: *const u32,
            block_tables: *const u32,
            context_lens: *const i32,
            partial_out: *mut f32,
            partial_m: *mut f32,
            partial_l: *mut f32,
            out: *mut c_void,
            num_decode: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            block_size: i32,
            max_blocks_per_seq: i32,
            num_splits: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn agent_infer_paged_decode_attention_f32(
            q: *const c_void,
            k_pool: *const c_void,
            v_pool: *const c_void,
            decode_token_indices: *const u32,
            block_tables: *const u32,
            context_lens: *const i32,
            partial_out: *mut f32,
            partial_m: *mut f32,
            partial_l: *mut f32,
            out: *mut c_void,
            num_decode: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            block_size: i32,
            max_blocks_per_seq: i32,
            num_splits: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn agent_infer_paged_prefill_attention_bf16(
            q: *const c_void,
            k_pool: *const c_void,
            v_pool: *const c_void,
            prefill_q_starts: *const i32,
            prefill_q_lens: *const i32,
            prefill_pos_offsets: *const i32,
            prefill_block_tables: *const u32,
            out: *mut c_void,
            num_prefill: i32,
            max_q_len: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            block_size: i32,
            max_blocks_per_seq: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn agent_infer_paged_prefill_attention_f32(
            q: *const c_void,
            k_pool: *const c_void,
            v_pool: *const c_void,
            prefill_q_starts: *const i32,
            prefill_q_lens: *const i32,
            prefill_pos_offsets: *const i32,
            prefill_block_tables: *const u32,
            out: *mut c_void,
            num_prefill: i32,
            max_q_len: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            block_size: i32,
            max_blocks_per_seq: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn agent_infer_argmax_bf16(
            logits: *const c_void,
            out_ids: *mut u32,
            n_rows: i32,
            vocab_size: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn agent_infer_argmax_f32(
            logits: *const c_void,
            out_ids: *mut u32,
            n_rows: i32,
            vocab_size: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn agent_infer_cuda_stream_begin_capture(stream: *mut c_void) -> i32;
        pub fn agent_infer_cuda_stream_end_capture_instantiate(
            stream: *mut c_void,
            out_graph_exec: *mut *mut c_void,
        ) -> i32;
        pub fn agent_infer_cuda_graph_launch(graph_exec: *mut c_void, stream: *mut c_void) -> i32;
        pub fn agent_infer_cuda_graph_destroy(graph_exec: *mut c_void) -> i32;
        pub fn agent_infer_cuda_memcpy_htod_async(
            dst_dev: *mut c_void,
            src_host: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        pub fn agent_infer_cuda_memcpy_dtoh_async(
            dst_host: *mut c_void,
            src_dev: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        pub fn agent_infer_cuda_stream_synchronize(stream: *mut c_void) -> i32;

        #[cfg(has_flashinfer)]
        pub fn agent_infer_flashinfer_paged_decode(
            plan: *const FlashInferPagedKvPlan,
            ptrs: *const FlashInferLaunchPointers,
        ) -> i32;
    }
}

#[cfg(feature = "cuda")]
pub mod ops {
    use std::ffi::c_void;
    use std::sync::Arc;

    use candle_core::cuda_backend::cudarc::driver::{CudaStream, DevicePtr, SyncOnDrop};
    use candle_core::cuda_backend::CudaStorageSlice;
    use candle_core::{DType, Device, Storage, Tensor};

    use super::ffi;
    use crate::ExecutorError;

    pub fn cuda_stream_from_device(device: &Device) -> Result<Arc<CudaStream>, ExecutorError> {
        match device {
            Device::Cuda(dev) => Ok(dev.cuda_stream()),
            _ => Err(ExecutorError::Backend("expected CUDA device".into())),
        }
    }

    pub fn check_cuda_err(code: i32, ctx: &str) -> Result<(), ExecutorError> {
        if code == 0 {
            Ok(())
        } else {
            Err(ExecutorError::Backend(format!(
                "{ctx} failed with CUDA error code {code}"
            )))
        }
    }

    fn tensor_ptr<'a>(
        t: &'a Tensor,
        stream: &'a CudaStream,
    ) -> Result<(*mut c_void, parking_lot::RwLockReadGuard<'a, Storage>, SyncOnDrop<'a>), ExecutorError>
    {
        let (storage, layout) = t.storage_and_layout();
        let cs = match &*storage {
            Storage::Cuda(cs) => cs,
            _ => {
                return Err(ExecutorError::Backend(
                    "expected CUDA tensor storage in cuda_ffi".into(),
                ))
            }
        };
        let off_bytes = layout.start_offset() * t.dtype().size_in_bytes();
        let (base_u64, guard) = match &cs.slice {
            CudaStorageSlice::BF16(s) => s.device_ptr(stream),
            CudaStorageSlice::F32(s) => s.device_ptr(stream),
            CudaStorageSlice::U32(s) => s.device_ptr(stream),
            CudaStorageSlice::I32(s) => s.device_ptr(stream),
            CudaStorageSlice::U8(s) => s.device_ptr(stream),
            other => {
                return Err(ExecutorError::Backend(format!(
                    "unsupported CUDA storage slice dtype {:?}",
                    other
                )))
            }
        };
        let ptr = (base_u64 + off_bytes as u64) as usize as *mut c_void;
        drop(layout);
        Ok((ptr, storage, guard))
    }

    fn with_raw_stream(device: &Device) -> Result<(Arc<CudaStream>, *mut c_void), ExecutorError> {
        let stream = cuda_stream_from_device(device)?;
        let raw = stream.cu_stream() as *mut c_void;
        Ok((stream, raw))
    }

    pub fn silu_and_mul(
        gate_up: &Tensor,
        out: &Tensor,
        total_tokens: usize,
        inter_dim: usize,
    ) -> Result<(), ExecutorError> {
        let (stream, raw_stream) = with_raw_stream(gate_up.device())?;
        let (gu_ptr, _s1, _g1) = tensor_ptr(gate_up, &stream)?;
        let (out_ptr, _s2, _g2) = tensor_ptr(out, &stream)?;
        let rc = match gate_up.dtype() {
            DType::BF16 => unsafe {
                ffi::agent_infer_silu_and_mul_bf16(
                    gu_ptr,
                    out_ptr,
                    total_tokens as i32,
                    inter_dim as i32,
                    raw_stream,
                )
            },
            DType::F32 => unsafe {
                ffi::agent_infer_silu_and_mul_f32(
                    gu_ptr,
                    out_ptr,
                    total_tokens as i32,
                    inter_dim as i32,
                    raw_stream,
                )
            },
            other => {
                return Err(ExecutorError::Backend(format!(
                    "unsupported dtype {:?} for silu_and_mul",
                    other
                )))
            }
        };
        check_cuda_err(rc, "silu_and_mul")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn batched_rope_and_kv_write(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        cos_table: &Tensor,
        sin_table: &Tensor,
        positions: &Tensor,
        slot_mapping: &Tensor,
        k_pool: &Tensor,
        v_pool: &Tensor,
        total_tokens: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        v_row_stride: usize,
    ) -> Result<(), ExecutorError> {
        let (stream, raw_stream) = with_raw_stream(q.device())?;
        let (q_ptr, _sq, _gq) = tensor_ptr(q, &stream)?;
        let (k_ptr, _sk, _gk) = tensor_ptr(k, &stream)?;
        let (v_ptr, _sv, _gv) = tensor_ptr(v, &stream)?;
        let (cos_ptr, _sc, _gc) = tensor_ptr(cos_table, &stream)?;
        let (sin_ptr, _ss, _gs) = tensor_ptr(sin_table, &stream)?;
        let (pos_ptr, _sp, _gp) = tensor_ptr(positions, &stream)?;
        let (slot_ptr, _ssl, _gsl) = tensor_ptr(slot_mapping, &stream)?;
        let (kp_ptr, _skp, _gkp) = tensor_ptr(k_pool, &stream)?;
        let (vp_ptr, _svp, _gvp) = tensor_ptr(v_pool, &stream)?;

        let rc = match q.dtype() {
            DType::BF16 => unsafe {
                ffi::agent_infer_batched_rope_and_kv_write_bf16(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    cos_ptr,
                    sin_ptr,
                    pos_ptr as *const u32,
                    slot_ptr as *const i32,
                    kp_ptr,
                    vp_ptr,
                    total_tokens as i32,
                    num_q_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    block_size as i32,
                    v_row_stride as i64,
                    raw_stream,
                )
            },
            DType::F32 => unsafe {
                ffi::agent_infer_batched_rope_and_kv_write_f32(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    cos_ptr,
                    sin_ptr,
                    pos_ptr as *const u32,
                    slot_ptr as *const i32,
                    kp_ptr,
                    vp_ptr,
                    total_tokens as i32,
                    num_q_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    block_size as i32,
                    v_row_stride as i64,
                    raw_stream,
                )
            },
            other => {
                return Err(ExecutorError::Backend(format!(
                    "unsupported dtype {:?} for batched_rope_and_kv_write",
                    other
                )))
            }
        };
        check_cuda_err(rc, "batched_rope_and_kv_write")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paged_decode_attention(
        q: &Tensor,
        k_pool: &Tensor,
        v_pool: &Tensor,
        decode_token_indices: &Tensor,
        block_tables: &Tensor,
        context_lens: &Tensor,
        partial_out: &Tensor,
        partial_m: &Tensor,
        partial_l: &Tensor,
        out: &Tensor,
        num_decode: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        max_blocks_per_seq: usize,
        num_splits: usize,
        scale: f32,
    ) -> Result<(), ExecutorError> {
        let (stream, raw_stream) = with_raw_stream(q.device())?;
        let (q_ptr, _sq, _gq) = tensor_ptr(q, &stream)?;
        let (kp_ptr, _skp, _gkp) = tensor_ptr(k_pool, &stream)?;
        let (vp_ptr, _svp, _gvp) = tensor_ptr(v_pool, &stream)?;
        let (idx_ptr, _si, _gi) = tensor_ptr(decode_token_indices, &stream)?;
        let (bt_ptr, _sbt, _gbt) = tensor_ptr(block_tables, &stream)?;
        let (cl_ptr, _scl, _gcl) = tensor_ptr(context_lens, &stream)?;
        let (po_ptr, _spo, _gpo) = tensor_ptr(partial_out, &stream)?;
        let (pm_ptr, _spm, _gpm) = tensor_ptr(partial_m, &stream)?;
        let (pl_ptr, _spl, _gpl) = tensor_ptr(partial_l, &stream)?;
        let (out_ptr, _so, _go) = tensor_ptr(out, &stream)?;

        let rc = match q.dtype() {
            DType::BF16 => unsafe {
                ffi::agent_infer_paged_decode_attention_bf16(
                    q_ptr,
                    kp_ptr,
                    vp_ptr,
                    idx_ptr as *const u32,
                    bt_ptr as *const u32,
                    cl_ptr as *const i32,
                    po_ptr as *mut f32,
                    pm_ptr as *mut f32,
                    pl_ptr as *mut f32,
                    out_ptr,
                    num_decode as i32,
                    num_q_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    block_size as i32,
                    max_blocks_per_seq as i32,
                    num_splits as i32,
                    scale,
                    raw_stream,
                )
            },
            DType::F32 => unsafe {
                ffi::agent_infer_paged_decode_attention_f32(
                    q_ptr,
                    kp_ptr,
                    vp_ptr,
                    idx_ptr as *const u32,
                    bt_ptr as *const u32,
                    cl_ptr as *const i32,
                    po_ptr as *mut f32,
                    pm_ptr as *mut f32,
                    pl_ptr as *mut f32,
                    out_ptr,
                    num_decode as i32,
                    num_q_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    block_size as i32,
                    max_blocks_per_seq as i32,
                    num_splits as i32,
                    scale,
                    raw_stream,
                )
            },
            other => {
                return Err(ExecutorError::Backend(format!(
                    "unsupported dtype {:?} for paged_decode_attention",
                    other
                )))
            }
        };
        check_cuda_err(rc, "paged_decode_attention")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paged_prefill_attention(
        q: &Tensor,
        k_pool: &Tensor,
        v_pool: &Tensor,
        prefill_q_starts: &Tensor,
        prefill_q_lens: &Tensor,
        prefill_pos_offsets: &Tensor,
        prefill_block_tables: &Tensor,
        out: &Tensor,
        num_prefill: usize,
        max_q_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        max_blocks_per_seq: usize,
        scale: f32,
    ) -> Result<(), ExecutorError> {
        let (stream, raw_stream) = with_raw_stream(q.device())?;
        let (q_ptr, _sq, _gq) = tensor_ptr(q, &stream)?;
        let (kp_ptr, _skp, _gkp) = tensor_ptr(k_pool, &stream)?;
        let (vp_ptr, _svp, _gvp) = tensor_ptr(v_pool, &stream)?;
        let (qs_ptr, _sqs, _gqs) = tensor_ptr(prefill_q_starts, &stream)?;
        let (ql_ptr, _sql, _gql) = tensor_ptr(prefill_q_lens, &stream)?;
        let (po_ptr, _spo, _gpo) = tensor_ptr(prefill_pos_offsets, &stream)?;
        let (bt_ptr, _sbt, _gbt) = tensor_ptr(prefill_block_tables, &stream)?;
        let (out_ptr, _so, _go) = tensor_ptr(out, &stream)?;

        let rc = match q.dtype() {
            DType::BF16 => unsafe {
                ffi::agent_infer_paged_prefill_attention_bf16(
                    q_ptr,
                    kp_ptr,
                    vp_ptr,
                    qs_ptr as *const i32,
                    ql_ptr as *const i32,
                    po_ptr as *const i32,
                    bt_ptr as *const u32,
                    out_ptr,
                    num_prefill as i32,
                    max_q_len as i32,
                    num_q_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    block_size as i32,
                    max_blocks_per_seq as i32,
                    scale,
                    raw_stream,
                )
            },
            DType::F32 => unsafe {
                ffi::agent_infer_paged_prefill_attention_f32(
                    q_ptr,
                    kp_ptr,
                    vp_ptr,
                    qs_ptr as *const i32,
                    ql_ptr as *const i32,
                    po_ptr as *const i32,
                    bt_ptr as *const u32,
                    out_ptr,
                    num_prefill as i32,
                    max_q_len as i32,
                    num_q_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    block_size as i32,
                    max_blocks_per_seq as i32,
                    scale,
                    raw_stream,
                )
            },
            other => {
                return Err(ExecutorError::Backend(format!(
                    "unsupported dtype {:?} for paged_prefill_attention",
                    other
                )))
            }
        };
        check_cuda_err(rc, "paged_prefill_attention")
    }

    pub fn batched_argmax(
        logits: &Tensor,
        out_ids: &Tensor,
        n_rows: usize,
        vocab_size: usize,
    ) -> Result<(), ExecutorError> {
        let (stream, raw_stream) = with_raw_stream(logits.device())?;
        let (l_ptr, _sl, _gl) = tensor_ptr(logits, &stream)?;
        let (o_ptr, _so, _go) = tensor_ptr(out_ids, &stream)?;
        let rc = match logits.dtype() {
            DType::BF16 => unsafe {
                ffi::agent_infer_argmax_bf16(
                    l_ptr,
                    o_ptr as *mut u32,
                    n_rows as i32,
                    vocab_size as i32,
                    raw_stream,
                )
            },
            DType::F32 => unsafe {
                ffi::agent_infer_argmax_f32(
                    l_ptr,
                    o_ptr as *mut u32,
                    n_rows as i32,
                    vocab_size as i32,
                    raw_stream,
                )
            },
            other => {
                return Err(ExecutorError::Backend(format!(
                    "unsupported dtype {:?} for batched_argmax",
                    other
                )))
            }
        };
        check_cuda_err(rc, "batched_argmax")
    }

    pub fn copy_u32_to_tensor(dst: &Tensor, host: &[u32]) -> Result<(), ExecutorError> {
        let (stream, raw_stream) = with_raw_stream(dst.device())?;
        let (dst_ptr, _s, _g) = tensor_ptr(dst, &stream)?;
        let bytes = std::mem::size_of_val(host);
        let rc = unsafe {
            ffi::agent_infer_cuda_memcpy_htod_async(
                dst_ptr,
                host.as_ptr() as *const c_void,
                bytes,
                raw_stream,
            )
        };
        check_cuda_err(rc, "memcpy_htod_async(u32)")
    }

    pub fn copy_i32_to_tensor(dst: &Tensor, host: &[i32]) -> Result<(), ExecutorError> {
        let (stream, raw_stream) = with_raw_stream(dst.device())?;
        let (dst_ptr, _s, _g) = tensor_ptr(dst, &stream)?;
        let bytes = std::mem::size_of_val(host);
        let rc = unsafe {
            ffi::agent_infer_cuda_memcpy_htod_async(
                dst_ptr,
                host.as_ptr() as *const c_void,
                bytes,
                raw_stream,
            )
        };
        check_cuda_err(rc, "memcpy_htod_async(i32)")
    }

    pub fn copy_u32_from_tensor(src: &Tensor, host: &mut [u32]) -> Result<(), ExecutorError> {
        let (stream, raw_stream) = with_raw_stream(src.device())?;
        let (src_ptr, _s, _g) = tensor_ptr(src, &stream)?;
        let bytes = std::mem::size_of_val(host);
        let rc = unsafe {
            ffi::agent_infer_cuda_memcpy_dtoh_async(
                host.as_mut_ptr() as *mut c_void,
                src_ptr,
                bytes,
                raw_stream,
            )
        };
        check_cuda_err(rc, "memcpy_dtoh_async(u32)")?;
        let rc_sync = unsafe { ffi::agent_infer_cuda_stream_synchronize(raw_stream) };
        check_cuda_err(rc_sync, "stream_synchronize")
    }

    /// Captures a CUDA Graph over operations launched on `device`'s active stream.
    pub struct CapturedCudaGraph {
        exec: *mut c_void,
    }

    // SAFETY: `cudaGraphExec_t` handles are thread-safe to launch/destroy from host threads
    // serialized by `CudaDecodeGraphRunner`'s Mutex.
    unsafe impl Send for CapturedCudaGraph {}
    unsafe impl Sync for CapturedCudaGraph {}

    impl Drop for CapturedCudaGraph {
        fn drop(&mut self) {
            if !self.exec.is_null() {
                unsafe {
                    let _ = ffi::agent_infer_cuda_graph_destroy(self.exec);
                }
                self.exec = std::ptr::null_mut();
            }
        }
    }

    impl CapturedCudaGraph {
        pub fn capture_with<F>(device: &Device, f: F) -> Result<Self, ExecutorError>
        where
            F: FnOnce() -> Result<(), ExecutorError>,
        {
            let (_stream, raw_stream) = with_raw_stream(device)?;
            let rc_sync = unsafe { ffi::agent_infer_cuda_stream_synchronize(raw_stream) };
            check_cuda_err(rc_sync, "pre_capture_sync")?;
            let rc_beg = unsafe { ffi::agent_infer_cuda_stream_begin_capture(raw_stream) };
            check_cuda_err(rc_beg, "cudaStreamBeginCapture")?;

            let body_res = f();
            let mut exec: *mut c_void = std::ptr::null_mut();
            let rc_end = unsafe {
                ffi::agent_infer_cuda_stream_end_capture_instantiate(raw_stream, &mut exec)
            };
            body_res?;
            check_cuda_err(rc_end, "cudaStreamEndCapture/Instantiate")?;
            Ok(Self { exec })
        }

        pub fn launch(&self, device: &Device) -> Result<(), ExecutorError> {
            let (_stream, raw_stream) = with_raw_stream(device)?;
            let rc = unsafe { ffi::agent_infer_cuda_graph_launch(self.exec, raw_stream) };
            check_cuda_err(rc, "cudaGraphLaunch")
        }
    }
}
