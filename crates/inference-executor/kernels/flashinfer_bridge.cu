#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <flashinfer/attention/decode.cuh>
#include <stdint.h>

extern "C" {

struct FlashInferPagedKvPlan {
    int32_t batch_size;
    int32_t num_qo_heads;
    int32_t num_kv_heads;
    int32_t head_dim;
    int32_t page_size;
    bool enable_cuda_graph;
};

struct FlashInferLaunchPointers {
    uint64_t q_ptr;
    uint64_t paged_k_cache_ptr;
    uint64_t paged_v_cache_ptr;
    uint64_t paged_kv_indptr_ptr;
    uint64_t paged_kv_indices_ptr;
    uint64_t paged_kv_last_page_len_ptr;
    uint64_t out_ptr;
    uint64_t cuda_stream_ptr;
};

int agent_infer_flashinfer_paged_decode(
    const FlashInferPagedKvPlan* plan,
    const FlashInferLaunchPointers* ptrs
) {
    if (!plan || !ptrs) return (int)cudaErrorInvalidValue;
    if (plan->head_dim != 128) return (int)cudaErrorNotSupported;

    using DType = __nv_bfloat16;
    flashinfer::paged_kv_t<DType, int32_t> paged_kv(
        plan->num_kv_heads,
        plan->page_size,
        plan->head_dim,
        plan->batch_size,
        flashinfer::QKVLayout::kHND,
        reinterpret_cast<DType*>(ptrs->paged_k_cache_ptr),
        reinterpret_cast<DType*>(ptrs->paged_v_cache_ptr),
        reinterpret_cast<int32_t*>(ptrs->paged_kv_indices_ptr),
        reinterpret_cast<int32_t*>(ptrs->paged_kv_indptr_ptr),
        reinterpret_cast<int32_t*>(ptrs->paged_kv_last_page_len_ptr)
    );

    flashinfer::BatchDecodeParams<DType, DType, DType, int32_t> params(
        reinterpret_cast<DType*>(ptrs->q_ptr),
        nullptr,
        paged_kv,
        reinterpret_cast<DType*>(ptrs->out_ptr),
        nullptr,
        nullptr,
        plan->num_qo_heads,
        1.0f,
        1.0f / sqrtf((float)plan->head_dim),
        1.0f,
        1e4f
    );

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(ptrs->cuda_stream_ptr);
    cudaError_t err = flashinfer::BatchDecodeWithPagedKVCacheDispatched<
        128,
        flashinfer::PosEncodingMode::kNone,
        flashinfer::DefaultAttention<false, false, false, false>,
        flashinfer::BatchDecodeParams<DType, DType, DType, int32_t>
    >(params, nullptr, stream);
    return (int)err;
}

} // extern "C"
