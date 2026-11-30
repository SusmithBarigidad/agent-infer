#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_f32<float>(float v) {
    return v;
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ float from_f32<float>(float v) {
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, volatile float* shmem) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int num_warps = (blockDim.x + 31) >> 5;

    val = warp_reduce_sum(val);
    if (lane_id == 0) {
        shmem[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float wsum = (lane_id < num_warps) ? shmem[lane_id] : 0.0f;
        wsum = warp_reduce_sum(wsum);
        if (lane_id == 0) {
            shmem[15] = wsum;
        }
    }
    __syncthreads();
    const float res = shmem[15];
    // Prevent faster warps from overwriting shmem on the next KV loop iteration
    // before slower warps have finished reading `shmem[15]`.
    __syncthreads();
    return res;
}

// -----------------------------------------------------------------------------
// 1. Fused SiLU(gate) * up
// -----------------------------------------------------------------------------
template <typename T>
__global__ void silu_and_mul_kernel(
    const T* __restrict__ gate_up,
    T* __restrict__ out,
    int64_t total_elems,
    int32_t inter_dim
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    const int64_t row = idx / inter_dim;
    const int32_t col = (int32_t)(idx % inter_dim);
    const int64_t base = row * (int64_t)(2 * inter_dim);
    const float g = to_f32(gate_up[base + col]);
    const float u = to_f32(gate_up[base + inter_dim + col]);
    const float silu = g / (1.0f + __expf(-g));
    out[idx] = from_f32<T>(silu * u);
}

// -----------------------------------------------------------------------------
// 2. Batched NeoX RoPE (Q & K in-place) + Paged KV Pool Scatter-Write (K & V)
// Grid: (num_q_heads, total_tokens), Block: (head_dim / 2)
// -----------------------------------------------------------------------------
template <typename T>
__global__ void batched_rope_and_kv_write_kernel(
    T* __restrict__ q,
    T* __restrict__ k,
    const T* __restrict__ v,
    const T* __restrict__ cos_table,
    const T* __restrict__ sin_table,
    const uint32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping,
    T* __restrict__ k_pool,
    T* __restrict__ v_pool,
    int32_t total_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int64_t v_row_stride
) {
    const int32_t h = (int32_t)blockIdx.x;
    const int32_t t = (int32_t)blockIdx.y;
    const int32_t d = (int32_t)threadIdx.x;
    const int32_t half_d = head_dim >> 1;
    if (t >= total_tokens || d >= half_d) return;

    const uint32_t pos = positions[t];
    const int64_t cs_off = (int64_t)pos * half_d + d;
    const float c = to_f32(cos_table[cs_off]);
    const float s = to_f32(sin_table[cs_off]);

    if (h < num_q_heads) {
        const int64_t q_base = ((int64_t)t * num_q_heads + h) * head_dim;
        const float x0 = to_f32(q[q_base + d]);
        const float x1 = to_f32(q[q_base + half_d + d]);
        q[q_base + d] = from_f32<T>(x0 * c - x1 * s);
        q[q_base + half_d + d] = from_f32<T>(x0 * s + x1 * c);
    }

    if (h < num_kv_heads) {
        const int64_t k_base = ((int64_t)t * num_kv_heads + h) * head_dim;
        const float kx0 = to_f32(k[k_base + d]);
        const float kx1 = to_f32(k[k_base + half_d + d]);
        const T rk0 = from_f32<T>(kx0 * c - kx1 * s);
        const T rk1 = from_f32<T>(kx0 * s + kx1 * c);
        k[k_base + d] = rk0;
        k[k_base + half_d + d] = rk1;

        const int32_t slot = slot_mapping[t];
        if (slot >= 0) {
            const int32_t blk_id = slot / block_size;
            const int32_t blk_off = slot % block_size;
            const int64_t pool_base =
                (((int64_t)blk_id * num_kv_heads + h) * block_size + blk_off) * head_dim;
            k_pool[pool_base + d] = rk0;
            k_pool[pool_base + half_d + d] = rk1;

            const int64_t v_base = (int64_t)t * v_row_stride + (int64_t)h * head_dim;
            v_pool[pool_base + d] = v[v_base + d];
            v_pool[pool_base + half_d + d] = v[v_base + half_d + d];
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Paged Decode Attention (Split-K FlashDecoding with Online Softmax)
// Pool shape: [num_blocks, num_kv_heads, block_size, head_dim]
// -----------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void online_softmax_kv_loop(
    float q_reg0,
    float q_reg1,
    int32_t tid,
    int32_t head_dim,
    int32_t kv_h,
    int32_t num_kv_heads,
    int32_t block_size,
    const uint32_t* __restrict__ block_table,
    const T* __restrict__ k_pool,
    const T* __restrict__ v_pool,
    int32_t kv_start,
    int32_t kv_end,
    volatile float* __restrict__ shmem,
    float& m_acc,
    float& l_acc,
    float& o_reg0,
    float& o_reg1
) {
    const int32_t stride_d = blockDim.x;
    const bool valid0 = tid < head_dim;
    const bool valid1 = (tid + stride_d) < head_dim;

    for (int32_t t = kv_start; t < kv_end; ++t) {
        const int32_t logical_blk = t / block_size;
        const int32_t blk_off = t % block_size;
        const uint32_t phys_blk = block_table[logical_blk];
        const int64_t kv_base =
            (((int64_t)phys_blk * num_kv_heads + kv_h) * block_size + blk_off) * head_dim;

        float partial = 0.0f;
        float v0 = 0.0f;
        float v1 = 0.0f;
        if (valid0) {
            partial += q_reg0 * to_f32(k_pool[kv_base + tid]);
            v0 = to_f32(v_pool[kv_base + tid]);
        }
        if (valid1) {
            partial += q_reg1 * to_f32(k_pool[kv_base + tid + stride_d]);
            v1 = to_f32(v_pool[kv_base + tid + stride_d]);
        }

        const float score = block_reduce_sum(partial, shmem);
        if (t == kv_start) {
            m_acc = score;
            l_acc = 1.0f;
            o_reg0 = v0;
            o_reg1 = v1;
        } else {
            const float m_new = fmaxf(m_acc, score);
            const float alpha = __expf(m_acc - m_new);
            const float p = __expf(score - m_new);

            o_reg0 = o_reg0 * alpha + p * v0;
            o_reg1 = o_reg1 * alpha + p * v1;
            l_acc = l_acc * alpha + p;
            m_acc = m_new;
        }
    }
}

template <typename T>
__global__ void paged_decode_splitk_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k_pool,
    const T* __restrict__ v_pool,
    const uint32_t* __restrict__ decode_token_indices,
    const uint32_t* __restrict__ block_tables,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    T* __restrict__ final_out,
    int32_t num_decode,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks_per_seq,
    int32_t num_splits,
    float scale
) {
    const int32_t b = (int32_t)blockIdx.x;
    const int32_t q_h = (int32_t)blockIdx.y;
    const int32_t split = (int32_t)blockIdx.z;
    const int32_t tid = (int32_t)threadIdx.x;
    const int32_t stride_d = (int32_t)blockDim.x;
    if (b >= num_decode || q_h >= num_q_heads || split >= num_splits) return;

    __shared__ volatile float shmem[16];
    const int32_t ctx_len = context_lens[b];
    const uint32_t tok_idx = decode_token_indices[b];

    if (ctx_len <= 0) {
        if (split == 0) {
            const int64_t out_base = ((int64_t)tok_idx * num_q_heads + q_h) * head_dim;
            if (tid < head_dim) final_out[out_base + tid] = from_f32<T>(0.0f);
            if (tid + stride_d < head_dim) final_out[out_base + tid + stride_d] = from_f32<T>(0.0f);
        }
        return;
    }

    const int32_t num_kv_groups = num_q_heads / num_kv_heads;
    const int32_t kv_h = q_h / num_kv_groups;
    const int64_t q_base = ((int64_t)tok_idx * num_q_heads + q_h) * head_dim;
    const float q_reg0 = (tid < head_dim) ? to_f32(q[q_base + tid]) * scale : 0.0f;
    const float q_reg1 = (tid + stride_d < head_dim) ? to_f32(q[q_base + tid + stride_d]) * scale : 0.0f;

    const int32_t chunk = (ctx_len + num_splits - 1) / num_splits;
    const int32_t kv_start = split * chunk;
    const int32_t kv_end = min(ctx_len, kv_start + chunk);

    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    float o_reg0 = 0.0f;
    float o_reg1 = 0.0f;

    if (kv_start < kv_end) {
        online_softmax_kv_loop(
            q_reg0,
            q_reg1,
            tid,
            head_dim,
            kv_h,
            num_kv_heads,
            block_size,
            block_tables + (int64_t)b * max_blocks_per_seq,
            k_pool,
            v_pool,
            kv_start,
            kv_end,
            shmem,
            m_acc,
            l_acc,
            o_reg0,
            o_reg1
        );
    }

    if (num_splits == 1) {
        const float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
        const int64_t out_base = ((int64_t)tok_idx * num_q_heads + q_h) * head_dim;
        if (tid < head_dim) final_out[out_base + tid] = from_f32<T>(o_reg0 * inv_l);
        if (tid + stride_d < head_dim) final_out[out_base + tid + stride_d] = from_f32<T>(o_reg1 * inv_l);
    } else {
        const int64_t ml_idx = ((int64_t)b * num_q_heads + q_h) * num_splits + split;
        if (tid == 0) {
            partial_m[ml_idx] = m_acc;
            partial_l[ml_idx] = l_acc;
        }
        const int64_t p_base = ml_idx * head_dim;
        if (tid < head_dim) partial_out[p_base + tid] = o_reg0;
        if (tid + stride_d < head_dim) partial_out[p_base + tid + stride_d] = o_reg1;
    }
}

template <typename T>
__global__ void paged_decode_reduce_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const uint32_t* __restrict__ decode_token_indices,
    const int32_t* __restrict__ context_lens,
    T* __restrict__ final_out,
    int32_t num_decode,
    int32_t num_q_heads,
    int32_t head_dim,
    int32_t num_splits
) {
    const int32_t b = (int32_t)blockIdx.x;
    const int32_t q_h = (int32_t)blockIdx.y;
    const int32_t tid = (int32_t)threadIdx.x;
    const int32_t stride_d = (int32_t)blockDim.x;
    if (b >= num_decode || q_h >= num_q_heads) return;
    if (context_lens[b] <= 0) return;

    const int64_t ml_base = ((int64_t)b * num_q_heads + q_h) * num_splits;
    float m_max = -INFINITY;
    for (int32_t s = 0; s < num_splits; ++s) {
        if (partial_l[ml_base + s] > 0.0f) {
            m_max = fmaxf(m_max, partial_m[ml_base + s]);
        }
    }

    float l_sum = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;
    for (int32_t s = 0; s < num_splits; ++s) {
        const float l_s = partial_l[ml_base + s];
        if (l_s <= 0.0f) continue;
        const float w = __expf(partial_m[ml_base + s] - m_max);
        l_sum += l_s * w;
        const int64_t p_base = (ml_base + s) * head_dim;
        if (tid < head_dim) o0 += partial_out[p_base + tid] * w;
        if (tid + stride_d < head_dim) o1 += partial_out[p_base + tid + stride_d] * w;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const uint32_t tok_idx = decode_token_indices[b];
    const int64_t out_base = ((int64_t)tok_idx * num_q_heads + q_h) * head_dim;
    if (tid < head_dim) final_out[out_base + tid] = from_f32<T>(o0 * inv_l);
    if (tid + stride_d < head_dim) final_out[out_base + tid + stride_d] = from_f32<T>(o1 * inv_l);
}

// -----------------------------------------------------------------------------
// 4. Ragged Causal Varlen Paged Prefill Attention
// Grid: (max_q_len, num_q_heads, num_prefill_seqs)
// -----------------------------------------------------------------------------
template <typename T>
__global__ void paged_prefill_varlen_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k_pool,
    const T* __restrict__ v_pool,
    const int32_t* __restrict__ prefill_q_starts,
    const int32_t* __restrict__ prefill_q_lens,
    const int32_t* __restrict__ prefill_pos_offsets,
    const uint32_t* __restrict__ prefill_block_tables,
    T* __restrict__ out,
    int32_t num_prefill,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks_per_seq,
    float scale
) {
    const int32_t q_rel = (int32_t)blockIdx.x;
    const int32_t q_h = (int32_t)blockIdx.y;
    const int32_t p = (int32_t)blockIdx.z;
    const int32_t tid = (int32_t)threadIdx.x;
    const int32_t stride_d = (int32_t)blockDim.x;
    if (p >= num_prefill || q_h >= num_q_heads) return;

    const int32_t q_len = prefill_q_lens[p];
    if (q_rel >= q_len) return;

    __shared__ volatile float shmem[16];
    const int32_t tok_idx = prefill_q_starts[p] + q_rel;
    const int32_t kv_end = prefill_pos_offsets[p] + q_rel + 1;
    const int32_t kv_h = q_h / (num_q_heads / num_kv_heads);

    const int64_t q_base = ((int64_t)tok_idx * num_q_heads + q_h) * head_dim;
    const float q_reg0 = (tid < head_dim) ? to_f32(q[q_base + tid]) * scale : 0.0f;
    const float q_reg1 = (tid + stride_d < head_dim) ? to_f32(q[q_base + tid + stride_d]) * scale : 0.0f;

    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    float o_reg0 = 0.0f;
    float o_reg1 = 0.0f;

    online_softmax_kv_loop(
        q_reg0,
        q_reg1,
        tid,
        head_dim,
        kv_h,
        num_kv_heads,
        block_size,
        prefill_block_tables + (int64_t)p * max_blocks_per_seq,
        k_pool,
        v_pool,
        0,
        kv_end,
        shmem,
        m_acc,
        l_acc,
        o_reg0,
        o_reg1
    );

    const float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    if (tid < head_dim) out[q_base + tid] = from_f32<T>(o_reg0 * inv_l);
    if (tid + stride_d < head_dim) out[q_base + tid + stride_d] = from_f32<T>(o_reg1 * inv_l);
}

// -----------------------------------------------------------------------------
// 5. Batched Deterministic GPU Argmax ([N, vocab_size] -> out_ids [N])
// -----------------------------------------------------------------------------
template <typename T>
__global__ void batched_argmax_kernel(
    const T* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    int32_t n_rows,
    int32_t vocab_size
) {
    const int32_t row = (int32_t)blockIdx.x;
    if (row >= n_rows) return;
    const int32_t tid = (int32_t)threadIdx.x;
    const int64_t base = (int64_t)row * vocab_size;

    float best_v = -INFINITY;
    uint32_t best_i = 0;
    for (int32_t i = tid; i < vocab_size; i += (int32_t)blockDim.x) {
        const float v = to_f32(logits[base + i]);
        if (v > best_v || (v == best_v && (uint32_t)i < best_i)) {
            best_v = v;
            best_i = (uint32_t)i;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sh_v[8];
    __shared__ uint32_t sh_i[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) {
        sh_v[warp_id] = best_v;
        sh_i[warp_id] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        const int num_warps = (blockDim.x + 31) >> 5;
        float fv = -INFINITY;
        uint32_t fi = 0;
        for (int w = 0; w < num_warps; ++w) {
            if (sh_v[w] > fv || (sh_v[w] == fv && sh_i[w] < fi)) {
                fv = sh_v[w];
                fi = sh_i[w];
            }
        }
        out_ids[row] = fi;
    }
}

static inline int pick_attn_threads(int32_t head_dim) {
    if (head_dim <= 64) return 64;
    return 128;
}

template <typename T>
int launch_decode_impl(
    const T* q,
    const T* k_pool,
    const T* v_pool,
    const uint32_t* decode_token_indices,
    const uint32_t* block_tables,
    const int32_t* context_lens,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    T* out,
    int32_t num_decode,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks_per_seq,
    int32_t num_splits,
    float scale,
    cudaStream_t stream
) {
    if (num_decode <= 0) return 0;
    const int threads = pick_attn_threads(head_dim);
    dim3 grid(num_decode, num_q_heads, num_splits);
    paged_decode_splitk_kernel<T><<<grid, threads, 0, stream>>>(
        q,
        k_pool,
        v_pool,
        decode_token_indices,
        block_tables,
        context_lens,
        partial_out,
        partial_m,
        partial_l,
        out,
        num_decode,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_size,
        max_blocks_per_seq,
        num_splits,
        scale
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    if (num_splits > 1) {
        dim3 rgrid(num_decode, num_q_heads);
        paged_decode_reduce_kernel<T><<<rgrid, threads, 0, stream>>>(
            partial_out,
            partial_m,
            partial_l,
            decode_token_indices,
            context_lens,
            out,
            num_decode,
            num_q_heads,
            head_dim,
            num_splits
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }
    return 0;
}

} // namespace

extern "C" {

int agent_infer_silu_and_mul_bf16(
    const void* gate_up,
    void* out,
    int32_t total_tokens,
    int32_t inter_dim,
    void* stream
) {
    const int64_t total = (int64_t)total_tokens * inter_dim;
    if (total <= 0) return 0;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    silu_and_mul_kernel<__nv_bfloat16><<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)gate_up,
        (__nv_bfloat16*)out,
        total,
        inter_dim
    );
    return (int)cudaGetLastError();
}

int agent_infer_silu_and_mul_f32(
    const void* gate_up,
    void* out,
    int32_t total_tokens,
    int32_t inter_dim,
    void* stream
) {
    const int64_t total = (int64_t)total_tokens * inter_dim;
    if (total <= 0) return 0;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    silu_and_mul_kernel<float><<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const float*)gate_up,
        (float*)out,
        total,
        inter_dim
    );
    return (int)cudaGetLastError();
}

int agent_infer_batched_rope_and_kv_write_bf16(
    void* q,
    void* k,
    const void* v,
    const void* cos_table,
    const void* sin_table,
    const uint32_t* positions,
    const int32_t* slot_mapping,
    void* k_pool,
    void* v_pool,
    int32_t total_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int64_t v_row_stride,
    void* stream
) {
    if (total_tokens <= 0) return 0;
    dim3 grid(num_q_heads, total_tokens);
    const int threads = head_dim >> 1;
    batched_rope_and_kv_write_kernel<__nv_bfloat16><<<grid, threads, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)q,
        (__nv_bfloat16*)k,
        (const __nv_bfloat16*)v,
        (const __nv_bfloat16*)cos_table,
        (const __nv_bfloat16*)sin_table,
        positions,
        slot_mapping,
        (__nv_bfloat16*)k_pool,
        (__nv_bfloat16*)v_pool,
        total_tokens,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_size,
        v_row_stride
    );
    return (int)cudaGetLastError();
}

int agent_infer_batched_rope_and_kv_write_f32(
    void* q,
    void* k,
    const void* v,
    const void* cos_table,
    const void* sin_table,
    const uint32_t* positions,
    const int32_t* slot_mapping,
    void* k_pool,
    void* v_pool,
    int32_t total_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int64_t v_row_stride,
    void* stream
) {
    if (total_tokens <= 0) return 0;
    dim3 grid(num_q_heads, total_tokens);
    const int threads = head_dim >> 1;
    batched_rope_and_kv_write_kernel<float><<<grid, threads, 0, (cudaStream_t)stream>>>(
        (float*)q,
        (float*)k,
        (const float*)v,
        (const float*)cos_table,
        (const float*)sin_table,
        positions,
        slot_mapping,
        (float*)k_pool,
        (float*)v_pool,
        total_tokens,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_size,
        v_row_stride
    );
    return (int)cudaGetLastError();
}

int agent_infer_paged_decode_attention_bf16(
    const void* q,
    const void* k_pool,
    const void* v_pool,
    const uint32_t* decode_token_indices,
    const uint32_t* block_tables,
    const int32_t* context_lens,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    void* out,
    int32_t num_decode,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks_per_seq,
    int32_t num_splits,
    float scale,
    void* stream
) {
    return launch_decode_impl<__nv_bfloat16>(
        (const __nv_bfloat16*)q,
        (const __nv_bfloat16*)k_pool,
        (const __nv_bfloat16*)v_pool,
        decode_token_indices,
        block_tables,
        context_lens,
        partial_out,
        partial_m,
        partial_l,
        (__nv_bfloat16*)out,
        num_decode,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_size,
        max_blocks_per_seq,
        num_splits,
        scale,
        (cudaStream_t)stream
    );
}

int agent_infer_paged_decode_attention_f32(
    const void* q,
    const void* k_pool,
    const void* v_pool,
    const uint32_t* decode_token_indices,
    const uint32_t* block_tables,
    const int32_t* context_lens,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    void* out,
    int32_t num_decode,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks_per_seq,
    int32_t num_splits,
    float scale,
    void* stream
) {
    return launch_decode_impl<float>(
        (const float*)q,
        (const float*)k_pool,
        (const float*)v_pool,
        decode_token_indices,
        block_tables,
        context_lens,
        partial_out,
        partial_m,
        partial_l,
        (float*)out,
        num_decode,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_size,
        max_blocks_per_seq,
        num_splits,
        scale,
        (cudaStream_t)stream
    );
}

int agent_infer_paged_prefill_attention_bf16(
    const void* q,
    const void* k_pool,
    const void* v_pool,
    const int32_t* prefill_q_starts,
    const int32_t* prefill_q_lens,
    const int32_t* prefill_pos_offsets,
    const uint32_t* prefill_block_tables,
    void* out,
    int32_t num_prefill,
    int32_t max_q_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks_per_seq,
    float scale,
    void* stream
) {
    if (num_prefill <= 0 || max_q_len <= 0) return 0;
    const int threads = pick_attn_threads(head_dim);
    dim3 grid(max_q_len, num_q_heads, num_prefill);
    paged_prefill_varlen_kernel<__nv_bfloat16><<<grid, threads, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)q,
        (const __nv_bfloat16*)k_pool,
        (const __nv_bfloat16*)v_pool,
        prefill_q_starts,
        prefill_q_lens,
        prefill_pos_offsets,
        prefill_block_tables,
        (__nv_bfloat16*)out,
        num_prefill,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_size,
        max_blocks_per_seq,
        scale
    );
    return (int)cudaGetLastError();
}

int agent_infer_paged_prefill_attention_f32(
    const void* q,
    const void* k_pool,
    const void* v_pool,
    const int32_t* prefill_q_starts,
    const int32_t* prefill_q_lens,
    const int32_t* prefill_pos_offsets,
    const uint32_t* prefill_block_tables,
    void* out,
    int32_t num_prefill,
    int32_t max_q_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks_per_seq,
    float scale,
    void* stream
) {
    if (num_prefill <= 0 || max_q_len <= 0) return 0;
    const int threads = pick_attn_threads(head_dim);
    dim3 grid(max_q_len, num_q_heads, num_prefill);
    paged_prefill_varlen_kernel<float><<<grid, threads, 0, (cudaStream_t)stream>>>(
        (const float*)q,
        (const float*)k_pool,
        (const float*)v_pool,
        prefill_q_starts,
        prefill_q_lens,
        prefill_pos_offsets,
        prefill_block_tables,
        (float*)out,
        num_prefill,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_size,
        max_blocks_per_seq,
        scale
    );
    return (int)cudaGetLastError();
}

int agent_infer_argmax_bf16(
    const void* logits,
    uint32_t* out_ids,
    int32_t n_rows,
    int32_t vocab_size,
    void* stream
) {
    if (n_rows <= 0 || vocab_size <= 0) return 0;
    batched_argmax_kernel<__nv_bfloat16><<<n_rows, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)logits,
        out_ids,
        n_rows,
        vocab_size
    );
    return (int)cudaGetLastError();
}

int agent_infer_argmax_f32(
    const void* logits,
    uint32_t* out_ids,
    int32_t n_rows,
    int32_t vocab_size,
    void* stream
) {
    if (n_rows <= 0 || vocab_size <= 0) return 0;
    batched_argmax_kernel<float><<<n_rows, 256, 0, (cudaStream_t)stream>>>(
        (const float*)logits,
        out_ids,
        n_rows,
        vocab_size
    );
    return (int)cudaGetLastError();
}

} // extern "C"
