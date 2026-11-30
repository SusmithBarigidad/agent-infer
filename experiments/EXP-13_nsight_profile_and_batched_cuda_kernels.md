# EXP-13: Nsight Profiling & Batched CUDA Kernel Execution on NVIDIA A40

> **Status**: Verified on physical **NVIDIA A40 48 GB** (`46,068 MiB` VRAM, Compute Capability `8.6`, CUDA `12.8`, driver `550+`, RunPod Pod `gc8ljqgh62r0ow`, EU-SE-1, `$0.59/hr`, **terminated cleanly with zero active billable resources**; final account balance `$6.9250`).  
> **Code Commits**: `e7bc117`, `6277e9e`, `27f33a4`, `af909fd` (`paged_attention.cu`, `cuda_graph_ffi.cu`, `flashinfer_bridge.cu`, `cuda_ffi.rs`, `paged_candle_qwen3.rs`, `candle_qwen3.rs`).  
> **Analysis Script**: [analyze_exp13_exp14.py](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/scripts/analyze_exp13_exp14.py)  
> **Raw Artifacts**: [results/runpod_a40_exp13/](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp13/)

---

## 1. Objective & Root-Cause Hypothesis

In [EXP-10](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-10_a40_cuda_validation_and_comparison.md), [EXP-11](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-11_radix_fix_and_honest_telemetry.md), and [EXP-12](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-12_leader_follower_lifecycle.md), fixing `RadixCache` sub-block collisions and `SharedPrefixState` coalescing eliminated `100%` of redundant prefill tokens (`0` recomputed vs `121,544` in `EXP-10`) while keeping Rust scheduler CPU overhead at `24–31 µs P50`. However, batched `Qwen3-8B` decode TPOT still collapsed **4.9x** from `C=32` (`291.4 ms`) to `C=64` (`1,437.5 ms`), trailing `vLLM 0.34.0` and `SGLang 0.5.9` by `10x–19x` on `8B` and `49x–56x` on `0.6B`.

The goal of **EXP-13** is to:
1. Profile the `EXP-12` CUDA executor with **Nsight Systems (`nsys`)** and probe **Nsight Compute (`ncu`)** to measure kernel launches, synchronization/event-tracking overhead, DtoH/HtoD memory traffic, and per-sequence KV copy overhead.
2. Replace the sequential per-sequence attention/projection loop in [paged_candle_qwen3.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-executor/src/paged_candle_qwen3.rs) with Stage 1 (fused projections, event-tracking removal, GPU argmax) and Stage 3 (custom `sm_86` batched CUDA kernels in [paged_attention.cu](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-executor/kernels/paged_attention.cu)).
3. Benchmark Stage 1 and Stage 3 independently on A40 while validating **100% greedy token correctness** against `F32` reference and `vLLM`/`SGLang`.

---

## 2. Baseline Profiling Diagnosis (`nsys` & `ncu`)

### 2.1 Nsight Systems Baseline (`EXP-12` Config, `Qwen3-8B` `BF16`, `C=1,16,32`)
Captured via `nsys profile --trace=cuda,nvtx` over [nsys_baseline_stats.txt](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp13/nsys_baseline_stats.txt) (`Total CUDA API time = 23,304.7 ms`, `Total GPU kernel time = 14,067.7 ms`):

| Profiler Signal (`EXP-12` Baseline, `C=1,16,32`) | Measured Value | Root Cause in Baseline Executor |
|---|---|---|
| `cuLaunchKernel` + `cudaLaunchKernel` | **`1,679,200` calls** (`7,957.8 ms`) | Unfused Q/K/V, gate/up, per-seq RoPE, `slice_set`, `index_select`, `repeat_kv`, `matmul`, `softmax` inside inner `[layer × seq]` loop |
| `cuEventCreate` / `cuEventDestroy_v2` | **`2,708,836` creates + `2,708,836` destroys** (`1,117.7 ms`) | Candle's default `CudaDevice` event-tracking enabled on every temporary tensor slice & alloc |
| `cuMemAllocAsync` / `cuMemFreeAsync` | **`1,354,418` allocs + `1,354,418` frees** (`2,279.8 ms`) | Per-sequence temporary buffers every layer & step |
| `[CUDA memcpy Device-to-Host]` | **`1,919` ops, `29,089.667 MB`** (`2,928.9 ms` GPU, `4,625.7 ms` API) | Copying full `[batch, 151,936]` BF16 logits to CPU every decode step instead of argmaxing on GPU |
| Top 3 GPU kernels (`copy2d_bf16`, `ucopy_bf16`, `is_u32_bf16`) | **`6,012.4 ms` (`42.8%` of total GPU time)** | Per-sequence KV pool `slice_set` scatter and `index_select` gather rather than in-kernel paged block-table indexing |
| Tensor Core GEMMs (`cutlass`/`ampere_bf16` GEMM) | **`5,580.5 ms` (`39.5%` of total GPU time)** | GPU spent less time on matrix multiplication than on KV data movement |

### 2.2 Nsight Compute (`ncu`) Container PMU Diagnostic
Probing the compiled test binary with `/usr/local/cuda-12.8/bin/ncu --target-processes all --launch-count 1` ([ncu_probe.txt](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp13/ncu_probe.txt)) connected to PID `13920` cleanly and returned:
```text
==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.
```
RunPod containers run without `CAP_SYS_ADMIN` / `RmProfilingAdminOnly=0`, blocking hardware PMU replay counters; all kernel-level attribution therefore comes from Nsight Systems (`nsys` CUDA API + GPU kernel durations + memory copy counters) and controlled ablation binaries.

---

## 3. Architecture & Engineering Fixes

### 3.1 Stage 1: Projection Fusion, Event Tracking Removal & GPU Argmax (`--disable-cuda-paged-attn --disable-cuda-graphs`)
- **`QkvProj::Fused` & `MlpGateUp::Fused`**: Concatenate `[q_proj; k_proj; v_proj]` and `[gate_proj; up_proj]` weights at model load so each transformer block performs 2 GEMMs instead of 5.
- **`dev.disable_event_tracking()`**: Eliminates millions of `cuEventCreate`/`cuEventDestroy_v2` calls on Candle's default stream.
- **`batched_argmax_kernel`** ([paged_attention.cu](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-executor/kernels/paged_attention.cu)): Reduces `[N, 151936]` BF16 logits on-device via warp shuffle + shared reduction, transferring only `N × 4` bytes DtoH when `temperature <= 0`.

### 3.2 Stage 3: Custom Batch-Wide CUDA Kernels (`--disable-cuda-graphs`)
Implemented and compiled in [build.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-executor/build.rs) for `sm_86` (`-O3 --use_fast_math --expt-relaxed-constexpr`):
1. **`silu_and_mul_kernel`**: Computes `silu(gate) * up` directly over contiguous `[T, 2 * inter_dim]` `gate_up_proj` output (`cuda_ffi::ops::silu_and_mul`).
2. **`batched_rope_and_kv_write_kernel`**: Single kernel launch across all `total_tokens` in a ragged batch applying NeoX RoPE in-place to `Q` & `K` and scattering `K` & strided `V` (directly reading the narrowed column slice of `qkv` via `v_row_stride`) into `[num_blocks, num_kv_heads, block_size, head_dim]` pools.
3. **`paged_decode_splitk_kernel` + `paged_decode_reduce_kernel`**: FlashDecoding split-K online-softmax kernel across all `len == 1` decode sequences in parallel (`num_splits = 8` for small decode batches or long contexts `> 256`, `1` otherwise), reading directly from non-contiguous physical `block_tables`.
4. **Hybrid Prefill (`paged_prefill_varlen_kernel` vs Tensor-Core cuBLAS)**:
   - **Empirical finding**: Initial profiling (`nsys_optimized_stats` v1) revealed that routing long prefills through scalar `paged_prefill_varlen_kernel` consumed `56.5%` of total GPU time (`8.08 ms` avg per call) compared to cuBLAS Tensor-Core attention (`q @ k^T`).
   - **Resolution**: Route short/chunked prefills (`len <= 16`) through ragged single-launch `paged_prefill_varlen_kernel`, and longer prefills (`len > 16`) through Tensor-Core `matmul` using physical `block_tables` assembled from `k_pool`/`v_pool`.

### 3.3 Critical Correctness Discovery: `nvcc` 12.8 PTX Shared-Memory Hoisting Bug (`af909fd`)
When scaling from synthetic `head_dim=16` (`1` warp) tests to real Qwen3 `head_dim=128` (`4` warps, `BF16`), HTTP outputs corrupted and [paged_qwen3_bf16_head_dim_128_matches_reference_on_cuda](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-executor/src/paged_candle_qwen3.rs) failed selectively on `paged_prefill_varlen_kernel` and `paged_decode_splitk_kernel`:
1. **Trailing Barrier Fix (`27f33a4`)**: Added a second `__syncthreads()` at the end of `block_reduce_sum` so warp 0 cannot enter the next KV iteration and overwrite `shmem[0..num_warps]` before slower warps read the broadcast scalar.
2. **`nvcc` 12.8 PTX Hoisting Root Cause (`af909fd`)**: Inspecting compiled PTX (`nvcc -O3 -arch=sm_86 -ptx`, `paged_prefill_varlen_kernel`) revealed that even with two `__syncthreads()`, `nvcc` hoisted the non-zero threads' read `const float res = shmem[0];` (`ld.shared.f32`) **before** `bar.sync 0` into the `@!p16` (`tid != 0`) path while thread `0` wrote `shmem[0] = total` right before `bar.sync 0`. Consequently, `tid == 0` matched FP32 CPU reference to `1.9e-8` (`gpu[0] == cpu[0]`) across all kernels while `tid >= 1` consumed warp 0's partial dot product (`max_abs_diff = 0.276`).
3. **Fix & Argmax Tie Alignment**: Rewrote `block_reduce_sum` to take `volatile float* shmem`, reduce warp partials using warp-0 `__shfl_xor_sync`, write the block total into a disjoint slot `shmem[15]` (`volatile` blocks PTX load hoisting across `bar.sync`), added `t == kv_start` exact initialization in `online_softmax_kv_loop` (avoiding `--use_fast_math` `-INFINITY` subtraction), and aligned `sample_from_logits` lowest-index tie-breaking ([candle_qwen3.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-executor/src/candle_qwen3.rs#L373-L384)) with `batched_argmax_kernel`.
4. **Verified Result**: `test_paged_kernels_bf16_hd128_direct` achieved **`0.000000` max_abs_diff** across `batched_rope_and_kv_write`, `paged_prefill_attention`, and `paged_decode_attention` (`splits=1` and `splits=8`) in `F32`, and **`0.000445`–`0.001951` max_abs_diff** in `BF16`. All **8/8 CUDA unit tests** ([cuda_exec_tests.txt](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp13/cuda_exec_tests.txt)) and **6/6 `perf_regression` tests** ([perf_regression_cuda.txt](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp13/perf_regression_cuda.txt)) passed on A40.

---

## 4. Stage 1 & Stage 3 Measured A40 Ablation Results (`Qwen3-8B` & `Qwen3-0.6B`, `BF16`)

| Model | Workload | `EXP-12` Baseline (Tok/s / Wall / TPOT P50) | `EXP-13` Stage 1 Fused Proj (Tok/s / Wall) | `EXP-13` Stage 3 Batched Paged CUDA (Tok/s / Wall / TPOT P50) | Speedup (`Stage 3 / EXP-12`) |
|---|---|---:|---:|---:|---:|
| `Qwen3-8B` | `cold_concurrency_c1` | 26.5 / 1,432.6 ms / 35.0 ms | 26.6 / 1,430.3 ms | **29.7** / 1,280.3 ms / 31.3 ms | **1.12x** |
| `Qwen3-8B` | `cold_concurrency_c8` | 86.9 / 3,496.7 ms / 75.1 ms | 60.5 / 5,026.1 ms *(note)* | **162.1** / 1,875.9 ms / 35.5 ms | **1.86x** |
| `Qwen3-8B` | `cold_concurrency_c16` | 104.2 / 5,834.2 ms / 122.9 ms | 114.7 / 5,302.4 ms | **242.2** / 2,510.6 ms / 41.7 ms | **2.32x** |
| `Qwen3-8B` | `cold_concurrency_c32` | 94.3 / 12,890.4 ms / 291.4 ms | 126.8 / 9,578.9 ms | **313.8** / 3,875.4 ms / 71.5 ms | **3.33x** |
| `Qwen3-8B` | `cold_concurrency_c64` | 41.6 / 58,402.2 ms / 1,437.5 ms | 137.9 / 17,612.1 ms | **370.9** / 6,554.0 ms / 99.6 ms | **8.92x** |
| `Qwen3-8B` | `shared_prefix_burst_c16` | 51.7 / 9,822.9 ms / 279.7 ms | — | **170.9** / 3,007.4 ms / 64.3 ms | **3.31x tok/s** (`3.27x wall`) |
| `Qwen3-8B` | `parallel_subagents_c16` | 71.0 / 10,802.7 ms / 216.2 ms | — | **251.5** / 3,053.8 ms / 53.3 ms | **3.54x** |
| `Qwen3-8B` | `shared_prefix_burst_c32` | 49.5 / 20,333.2 ms / 596.9 ms | — | **238.1** / 4,431.1 ms / 96.1 ms | **4.81x tok/s** (`4.59x wall`) |
| `Qwen3-8B` | `parallel_subagents_c32` | 75.3 / 20,302.3 ms / 410.9 ms | — | **350.8** / 4,358.2 ms / 75.0 ms | **4.66x** |
| `Qwen3-8B` | `sequential_agent_dag` | 45.9 / 7,993.3 ms / 101.9 ms | — | **74.8** / 4,922.5 ms / 43.1 ms | **1.63x** |
| `Qwen3-8B` | `mixed_prefill_decode` | 53.8 / 9,246.7 ms / 359.4 ms | — | **105.1** / 4,766.3 ms / 195.8 ms | **1.95x** |
| `Qwen3-0.6B` | `cold_concurrency_c1` | 109.6 / 246.4 ms / 7.9 ms | — | **174.2** / 155.0 ms / 5.0 ms | **1.59x** |
| `Qwen3-0.6B` | `cold_concurrency_c8` | 170.3 / 1,339.0 ms / 39.9 ms | — | **691.1** / 368.9 ms / 6.8 ms | **4.06x** |
| `Qwen3-0.6B` | `cold_concurrency_c32` | 152.2 / 5,934.7 ms / 185.5 ms | — | **1,196.5** / 809.9 ms / 15.5 ms | **7.86x** |
| `Qwen3-0.6B` | `cold_concurrency_c64` | 51.3 / 34,681.2 ms / 1,193.3 ms | — | **1,258.0** / 1,459.5 ms / 28.9 ms | **24.52x** (`23.76x wall`) |
| `Qwen3-0.6B` | `parallel_subagents_c32` | 121.9 / 12,000.2 ms / 245.4 ms | — | **1,104.0** / 1,354.2 ms / 21.5 ms | **9.06x** |

*Negative / subtle finding on Stage 1 `cold_concurrency_c8` (`86.9 -> 60.5 tok/s`)*: Enabling `MlpGateUp::Fused` without `silu_and_mul_kernel` forces Candle eager `narrow()` + `apply(&silu)` on non-contiguous column views, triggering extra `copy2d_bf16` allocations at medium batch size until Stage 3 pairs fused `gate_up_proj` with `silu_and_mul_kernel`.

- **Telemetry Integrity**: `8B Stage 3` reused `129,856` prefix tokens out of `189,028` prompt tokens with `0` redundant prefill tokens (`scheduler_step_us` P50 = `38 µs`); `0.6B Stage 3` reused `129,856` of `189,024` tokens with `0` redundant tokens (`scheduler_step_us` P50 = `17 µs`).
- **Correctness Parity**: Stage 3 greedy outputs matched **5/5** with Stage 4 on both `Qwen3-8B` and `Qwen3-0.6B`, and matched `vLLM 0.34.0` / `SGLang 0.5.9` character-for-character across all 10 prompts (`8B` `rust_code` stopped cleanly at 117 chars vs vLLM 144 chars, identical on chars `0..117`).
