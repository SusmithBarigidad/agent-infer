# EXP-14: CUDA Graph Capture/Replay, FlashInfer Investigation & Head-to-Head Engine Comparison

> **Status**: Verified on physical **NVIDIA A40 48 GB** (`46,068 MiB` VRAM, CC `8.6`, CUDA `12.8`, RunPod Pod `gc8ljqgh62r0ow`, `$0.59/hr`, **terminated cleanly with zero active billable resources**; final account balance `$6.9250`).  
> **Code Commits**: `e7bc117`, `6277e9e`, `27f33a4`, `af909fd`.  
> **Analysis Script**: [analyze_exp13_exp14.py](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/scripts/analyze_exp13_exp14.py)  
> **Raw Artifacts**: [results/runpod_a40_exp14/](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp14/) vs [results/runpod_a40/results/](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40/results/) (`vLLM 0.34.0`, `SGLang 0.5.9`)

---

## 1. Objective

Evaluate **Stage 4** (full Phase 3 stack: Stage 1 + Stage 3 batched CUDA kernels + **CUDA Graph decode bucket capture/replay**), quantify before/after **Nsight Systems** (`nsys`) metrics against `EXP-12`, document our upstream **FlashInfer** header integration probe honestly, and measure end-to-end competitiveness against `vLLM 0.34.0` and `SGLang 0.5.9` on identical NVIDIA A40 hardware, weights, and workloads.

---

## 2. CUDA Graph Decode Architecture & FlashInfer AOT Probe

### 2.1 Bucketed CUDA Graph Capture & Replay
Implemented in [paged_candle_qwen3.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-executor/src/paged_candle_qwen3.rs) (`try_run_decode_cuda_graph`, `forward_decode_graph_body`) backed by [cuda_graph_ffi.cu](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-executor/kernels/cuda_graph_ffi.cu):
- Triggers cleanly on pure-decode batches (`all(|s| s.token_ids.len() == 1)` and context `<= GRAPH_MAX_BLOCKS_PER_SEQ * block_size`), padding to bucket sizes `[1, 2, 4, 8, 16, 32, 64, 128]`.
- Inactive bucket slots receive `slot_mapping = -1` (skipped inside `batched_rope_and_kv_write_kernel`) and `context_lens = 0` (zeroed cleanly inside `paged_decode_splitk_kernel`), preserving KV isolation.
- Calls `cuda_dev.enable_cuda_graph_htod_cache()` and runs a pre-capture warmup step so Candle's internal cuBLAS/tensor constants settle before `cudaStreamBeginCapture` -> `forward_decode_graph_body` -> `cudaStreamEndCapture` -> `cudaGraphInstantiate`.
- In [nsys_optimized_stats.txt](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp14/nsys_optimized_stats.txt), Nsight Systems recorded **`7` instantiated graph buckets** (`cudaGraphInstantiate_v12000`) and **`152` graph replays** (`cudaGraphLaunch_v10000`) with zero capture failures.

### 2.2 Negative Result: Upstream FlashInfer Header C++ API Probe
We cloned `https://github.com/flashinfer-ai/flashinfer` at HEAD (`/tmp/flashinfer`) and built with `FLASHINFER_INCLUDE_DIR=/tmp/flashinfer/include` ([flashinfer_probe.txt](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp14/flashinfer_probe.txt)). Compilation failed with **15 `nvcc` errors**:
- Upstream FlashInfer HEAD removed `flashinfer::DefaultAttention` and replaced the 4-argument template `flashinfer::BatchDecodeParams<DType, DType, DType, int32_t>`.
- `fastdiv.cuh` now requires libcu++ `cuda::fast_mod_div<uint32_t>` headers not matched by minimal standalone NVCC flags.
- **Outcome**: Rather than tracking an unstable Python-generated JIT header interface inside a pure-Rust C-ABI bridge without Torch, we retained the optional `FLASHINFER_INCLUDE_DIR` build hook (`build.rs` `cfg(has_flashinfer)`) and executed all Phase 3 benchmarks on our self-contained, verified `sm_86` Split-K FlashDecoding and ragged prefill kernels in [paged_attention.cu](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-executor/kernels/paged_attention.cu).

---

## 3. Nsight Systems Before (`EXP-12` `C=1..32`) vs. After (`Stage 4` `C=1..64`)

Despite `nsys_optimized_stats.txt` covering `C=1, 16, 32, 64` (larger workload) vs `nsys_baseline_stats.txt` (`C=1, 16, 32`):

| Nsight Systems Metric | `EXP-12` Baseline (`C=1..32`) | `EXP-14` Stage 4 (`C=1..64`) | Verified Reduction / Shift |
|---|---:|---:|---|
| Total GPU kernel time (`cuda_gpu_kern_sum`) | `14,067.7 ms` | **`7,491.5 ms`** | **-46.7%** even with `C=64` added |
| `cuLaunchKernel` + `cudaLaunchKernel` calls | `1,679,200` (`7,957.8 ms`) | **`138,624`** (`4,191.6 ms`) + `152 cudaGraphLaunch` | **12.1x fewer eager launches** |
| `cuEventCreate` / `cuEventDestroy_v2` calls | `2,708,836` + `2,708,836` (`1,117.7 ms`) | **`0` + `0`** (`0.0 ms`) | **100% eliminated** |
| `cuMemAllocAsync` / `cuMemFreeAsync` calls | `1,354,418` + `1,354,418` (`2,279.8 ms`) | **`138,751` + `138,732`** (`442.9 ms`) | **9.8x fewer async allocs** |
| `[CUDA memcpy Device-to-Host]` ops / bytes | `1,919` ops / **`29,089.667 MB`** (`2,928.9 ms`) | **`184` ops / `0.018 MB`** (`0.3 ms`) | **99.9999% DtoH eliminated** |
| KV movement kernels (`copy2d`+`ucopy`+`is_u32`) | `6,012.4 ms` (**`42.8%`** of GPU time) | `954.8 ms` (**`12.8%`** of GPU time) | **6.3x lower kernel copy time** |
| Tensor Core GEMMs (`cutlass`/`ampere_bf16`) | `5,580.5 ms` (`39.5%` share) | `4,807.4 ms` (**`64.0%`** share) | Compute-bound shift |
| New custom CUDA kernels | `0 ms` (`0%`) | `paged_decode_splitk` `262.4 ms` (`3.5%`), `silu_and_mul` `162.7 ms` (`2.2%`), `rope_kv_write` `68.2 ms` (`0.9%`), `paged_prefill` `30.4 ms` (`0.4%`), `decode_reduce` `8.1 ms` (`0.1%`), `argmax` `7.3 ms` (`0.1%`) | Clean fused custom path |

---

## 4. Head-to-Head Comparison: `EXP-14 Stage 4` vs `EXP-12`, `vLLM 0.34.0`, and `SGLang 0.5.9`

### 4.1 `Qwen/Qwen3-8B` (`BF16`, Physical NVIDIA A40 48 GB)

| Workload | `EXP-12` Baseline (Tok/s / Wall) | `Stage 4` Full Opt (Tok/s / Wall / TTFT P50/P99 / TPOT P50/P99) | `vLLM 0.34.0` (Tok/s / Wall) | `SGLang 0.5.9` (Tok/s / Wall) | `Stage 4` vs `EXP-12` | `Stage 4` vs `vLLM` / `SGLang` |
|---|---:|---|---:|---:|---:|---|
| `cold_concurrency_c1` | 26.5 / 1,432.6 ms | **30.3** / 1,253.2 ms / 87.9/87.9 / 30.7/30.7 ms | 31.9 / 1,191.3 ms | 32.2 / 1,181.0 ms | **1.14x** | **1.05x** / **1.06x** wall |
| `cold_concurrency_c8` | 86.9 / 3,496.7 ms | **164.3** / 1,849.9 ms / 496.1/545.4 / 34.8/44.9 ms | 193.0 / 1,575.2 ms | 195.9 / 1,552.0 ms | **1.89x** | **1.17x** / **1.19x** wall |
| `cold_concurrency_c16` | 104.2 / 5,834.2 ms | **243.2** / 2,499.4 ms / 900.6/1,038.3 / 41.0/60.9 ms | 302.6 / 2,009.5 ms | 311.0 / 1,955.1 ms | **2.33x** | **1.24x** / **1.28x** wall |
| `cold_concurrency_c32` | 94.3 / 12,890.4 ms | **315.1** / 3,859.0 ms / 1,324.2/2,091.0 / 64.3/93.8 ms | 424.1 / 2,867.0 ms | 437.1 / 2,782.0 ms | **3.34x** | **1.35x** / **1.39x** wall |
| `cold_concurrency_c64` | 41.6 / 58,402.2 ms | **372.5** / 6,526.5 ms / 2,606.7/4,266.7 / 99.2/148.1 ms | 524.0 / 4,641.3 ms | 550.6 / 4,417.2 ms | **8.95x** | **1.41x** / **1.48x** wall |
| `shared_prefix_burst_c16` | 51.7 / 9,822.9 ms | **174.6** / 2,852.2 ms / 837.4/840.1 / 63.7/73.3 ms | 310.7 / 1,631.7 ms | 262.5 / 1,916.1 ms | **3.44x** wall | 1.75x / 1.49x wall |
| `parallel_subagents_c16` | 71.0 / 10,802.7 ms | **255.0** / 3,012.2 ms / 551.5/553.8 / 52.2/56.9 ms | 415.0 / 1,850.7 ms | 317.6 / 2,418.3 ms | **3.59x** | 1.63x / 1.25x wall |
| `shared_prefix_burst_c32` | 49.5 / 20,333.2 ms | **230.5** / 4,463.7 ms / 1,189.4/1,195.5 / 98.5/118.9 ms | 527.7 / 1,982.1 ms | 453.2 / 2,301.4 ms | **4.56x** wall | 2.25x / 1.94x wall |
| `parallel_subagents_c32` | 75.3 / 20,302.3 ms | **345.7** / 4,425.8 ms / 838.6/843.3 / 76.1/88.0 ms | 712.1 / 2,155.4 ms | 607.2 / 2,529.7 ms | **4.59x** | 2.05x / 1.75x wall |
| `sequential_agent_dag` | 45.9 / 7,993.3 ms | **73.4** / 4,798.3 ms / 188.9/262.3 / 42.0/44.9 ms | 95.5 / 4,105.7 ms | 91.2 / 3,958.5 ms | **1.67x** wall | **1.17x** / **1.21x** wall |
| `mixed_prefill_decode` | 53.8 / 9,246.7 ms | **70.6** / 7,094.2 ms / 1,039.0/3,651.4 / 293.4/306.7 ms | 180.2 / 2,780.2 ms | 185.7 / 2,692.6 ms | **1.30x** wall | 2.55x / 2.63x wall |

### 4.2 `Qwen/Qwen3-0.6B` (`BF16`, Physical NVIDIA A40 48 GB)

| Workload | `EXP-12` Baseline (Tok/s / Wall) | `Stage 4` Full Opt (Tok/s / Wall / TTFT P50/P99 / TPOT P50/P99) | `vLLM 0.34.0` (Tok/s / Wall) | `SGLang 0.5.9` (Tok/s / Wall) | `Stage 4` vs `EXP-12` | `Stage 4` vs `vLLM` / `SGLang` |
|---|---:|---|---:|---:|---:|---|
| `cold_concurrency_c1` | 109.6 / 246.4 ms | **194.0** / 139.2 ms / 20.2/20.2 / 4.4/4.4 ms | 213.5 / 126.5 ms | 229.3 / 117.8 ms | **1.77x** | 1.10x / 1.18x wall |
| `cold_concurrency_c8` | 170.3 / 1,339.0 ms | **685.6** / 319.4 ms / 115.6/127.7 / 6.7/9.9 ms | 879.8 / 266.0 ms | 456.5 / 499.5 ms | **4.19x** wall | 1.20x vLLM / **0.64x (1.56x faster than SGLang)** |
| `cold_concurrency_c16` | 187.7 / 2,461.8 ms | **955.8** / 492.8 ms / 199.8/229.4 / 8.3/11.9 ms | 1,368.2 / 335.5 ms | 1,438.9 / 322.5 ms | **5.09x** | 1.47x / 1.53x wall |
| `cold_concurrency_c32` | 152.2 / 5,934.7 ms | **1,191.7** / 819.9 ms / 288.0/468.5 / 15.9/22.6 ms | 2,023.3 / 445.3 ms | 2,091.3 / 434.7 ms | **7.83x** | 1.84x / 1.89x wall |
| `cold_concurrency_c64` | 51.3 / 34,681.2 ms | **1,281.6** / 1,458.3 ms / 583.4/981.9 / 29.0/43.6 ms | 2,802.1 / 618.8 ms | 1,858.1 / 949.4 ms | **24.98x** (`23.78x` wall) | 2.36x / 1.54x wall |
| `shared_prefix_burst_c16` | 84.2 / 3,966.3 ms | **476.0** / 850.9 ms / 319.3/322.1 / 17.5/21.9 ms | 1,197.6 / 340.7 ms | 1,246.6 / 325.7 ms | **5.65x** (`4.66x` wall) | 2.50x / 2.61x wall |
| `parallel_subagents_c16` | 121.1 / 6,343.9 ms | **916.6** / 837.9 ms / 201.1/203.1 / 13.5/15.9 ms | 1,859.0 / 404.5 ms | 2,028.3 / 367.8 ms | **7.57x** | 2.07x / 2.28x wall |
| `shared_prefix_burst_c32` | 86.2 / 7,758.5 ms | **560.5** / 1,307.7 ms / 492.7/498.4 / 32.2/44.2 ms | 1,410.7 / 499.7 ms | 1,838.4 / 399.8 ms | **6.50x** (`5.93x` wall) | 2.62x / 3.27x wall |
| `parallel_subagents_c32` | 121.9 / 12,000.2 ms | **1,066.0** / 1,411.8 ms / 340.1/347.3 / 22.5/27.4 ms | 3,049.2 / 479.8 ms | 2,933.1 / 502.9 ms | **8.74x** | 2.94x / 2.81x wall |
| `sequential_agent_dag` | 120.2 / 3,684.6 ms | **399.4** / 1,109.0 ms / 67.9/82.2 / 9.9/11.5 ms | 682.8 / 644.4 ms | 666.3 / 660.3 ms | **3.32x** | 1.72x / 1.68x wall |
| `mixed_prefill_decode` | 118.2 / 4,637.0 ms | **394.3** / 1,359.3 ms / 302.6/1,023.2 / 48.5/50.3 ms | 1,106.1 / 474.6 ms | 1,246.3 / 445.3 ms | **3.34x** | 2.86x / 3.05x wall |

- **Rust Control Plane**: Across all `189,024` prompt tokens (`129,856` reused on `8B`, `129,872` on `0.6B`, `0` redundant prefill), server-wide `scheduler_step_us` stayed **`36 µs` P50 (`8B`)** and **`21 µs` P50 (`0.6B`)**.
- **Exact Cross-Engine Greedy Output Parity**: All 5 correctness prompts on both `Qwen3-8B` and `Qwen3-0.6B` (`10/10`!) match `vLLM 0.34.0` and `SGLang 0.5.9` character-for-character across generated tokens (even improving `8B` `arithmetic` & `kv_concept` alignment vs `EXP-12`, which had a 1-ULP BF16 softmax branch).

---

## 5. Candid Limitations & Negative Findings in Stage 4

1. **CUDA Graph Coverage Boundary & Mixed-Batch Trade-off**:
   - Pure-decode bucket graphs cut `C=1` `0.6B` latency (`174.2 -> 194.0 tok/s`, **+11.4%**) and cut eager `cuLaunchKernel` counts `12.1x`, **but** Stage 3 -> Stage 4 gains on `C=8..64` `cold_concurrency` are modest (`370.9 -> 372.5 tok/s` on `8B`, `1,258.0 -> 1,281.6 tok/s` on `0.6B`) because GPU execution in Stage 3 was already `64%+` GEMM-bound.
   - Worse, on `mixed_prefill_decode` (`8B`), Stage 4 regressed relative to Stage 3 (`4,766.3 ms -> 7,094.2 ms`, `105.1 -> 70.6 tok/s`, TPOT `195.8 -> 293.4 ms`) because: (a) mixed prefill+decode steps bypass the pure-decode CUDA Graph runner, and (b) cold bucket instantiations (`cudaGraphInstantiate`, `52.1 ms` across 7 buckets) plus padded `block_tables` allocations inside dynamic arrivals briefly stall interleaved steps.
2. **Remaining 1.1x–2.9x Gap vs `vLLM 0.34.0` & `SGLang 0.5.9`**:
   - Narrowed the `C=64` gap dramatically from **13x–55x down to 1.41x (`8B`) / 2.36x (`0.6B`) vs vLLM** and even **beat `SGLang` 1.56x on `0.6B C=8`**, yet `vLLM`/`SGLang` retain a `1.4x–2.9x` lead on dense bursts (`burst_c32`, `parallel_subagents_c32`, `mixed_prefill_decode`) because:
     1. Our `long_prefills` (`len > 16`) path in [paged_candle_qwen3.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-executor/src/paged_candle_qwen3.rs) still executes per-sequence `index_select` + `repeat_kv` + `softmax_bf16` rather than Tensor-Core FlashAttention-2 varlen prefill (accounting for remaining `ucopy_bf16` `7.6%` / `copy2d_bf16` `3.8%` / `badd_bf16` `8.5%` in Nsight).
     2. Fused RMSNorm+residual adds and fused `Q`/`K` head-norm + RoPE would eliminate remaining `138k` `cuMemAllocAsync` scratch tensors inside Candle layers.
3. **Transition to Phase 4**: Now that `agent-infer` runs within ~`1.05x–1.48x` (`Qwen3-8B C=1..64`) of `vLLM` / `SGLang` with zero correctness error and `21–36 µs` scheduler overhead, the engine is fast enough for Phase 4's **Adaptive Cost-Aware Agent Scheduling** policy to determine when in-flight prefix coalescing helps vs. hurts compared to immediate batching.

---

## 6. RunPod A40 Cost & Teardown Record

- **Instance**: Pod `gc8ljqgh62r0ow` (`NVIDIA A40 48 GB`, `EU-SE-1`, `SECURE`, `$0.59/hr`, **no H100 launched**).
- **Balance**: `$7.4740` (at Pod resume / prior `$7.72` session baseline) -> **`$6.9250`** after retrieval & deletion (**~$0.55** Phase 3 debug/re-profile + `$0.25` initial setup).
- **Resource Verification**: `delete-pod` (`204`), `list-pods == []`, `list-network-volumes == []`, `list-global-volumes == []`.
