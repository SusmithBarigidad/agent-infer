# Research Hypotheses & Empirical Evaluation

> **Validation Boundary**: Local measurements on Apple M3 Pro (`arm64`, Metal 4) and `SimulatedGpuExecutor` (`EXP-06`..`EXP-09`) evaluate **CPU control-plane overhead, scheduler algorithms, cache reuse, and numerical correctness**. **Physical NVIDIA A40 (48 GB) CUDA validation (`EXP-10`)** directly tested `Qwen3-0.6B/4B/8B` (`BF16`) against PyTorch `2.14.0+cu130`, `vLLM 0.34.0`, and `SGLang 0.5.9`.

---

## 1. Evaluation of Target Hypotheses

| Hypothesis | Empirical Status | Supporting & Countervailing Evidence |
|---|---|---|
| **H1: 20–30% reduction in P99 TTFT for concurrent agentic workloads** | **Supported on Roofline Sim; Mixed on Physical A40 CUDA** | Sim (`EXP-06`/`07`): `-30.0%` TTFT P99 vs `radix_cache` (`-24.4%` Adaptive chunking). Physical A40 `Qwen3-8B` (`EXP-10`): in `shared_prefix_burst_c16` (BPE), coalescing trimmed TTFT P50 (`6,171.8 -> 5,225.4 ms`, `-15.3%`) vs `no_coalescing` and adaptive chunking beat `fixed_equal_split` (`5,225.4` vs `8,999.0 ms`, `-41.9%`), **but** the 3-token `<\|im_start\|>` `RadixCache` root collision prevented reuse (`hits=0`, P99 unchanged ~`9.5s`), whereas `vLLM` (`491.8 ms`) and `SGLang` (`800.3 ms`) were 12x–19x faster via FlashAttention-2/FlashInfer + prefix reuse |
| **H2: 50% reduction in CPU-side scheduling & control-plane overhead** | **Supported on Apple M3 Pro & Physical Xeon A40 Host** | 10-trial parity (`EXP-08`, Apple M3 Pro): `8.2x–12.1x` faster on `full_sched_step_c1..c256`. Xeon Gold 6342 (`EXP-10`): `1.79 µs` radix match, `1.83–23.22 µs` full step, and **43 µs P50 live HTTP server `scheduler_step_us`** across all 261 `Qwen3-8B` A40 requests (`< 0.15%` of GPU step time) |
| **H3: Improved throughput at equivalent latency SLOs** | **Supported on Sim & vs PyTorch Eager at `C=1`; Refuted at `C=8..64` vs vLLM/SGLang** | Sim (`EXP-06`/`07`): `+11.6%` overlap / `+15.6%` adaptive. A40 `BF16` single-stream (`EXP-10`): Candle outperforms PyTorch eager **4.29x/4.90x** (`0.6B`) and **1.10x/1.12x** (`8B`), and at `C=1` is within ~17% of `vLLM`/`SGLang` (`26.5` vs `31.9`/`32.2 tok/s`) using 37% less VRAM. **Refuted at `C=8..64`**: `PagedCandle` sequential tensor-op attention trails `vLLM` FlashAttention-2 and `SGLang` FlashInfer + CUDA Graphs by **13x–14x on `8B` `C=64`** (`39.7` vs `524.0`/`550.6 tok/s`) and **49x–75x on `0.6B`** |
| **H4: Improved cache utilization across related agent requests** | **Partially Supported (Diagnostic Block-0 Match & Coalescing Detection); Uncovered Real BPE Root Bug** | In-flight coalescing works in unit/CUDA tests (`test_paged_candle_coalesced_prefix_sharing_and_isolation_cuda`: `0` redundant prefill tokens) and in the A40 byte-tokenized diagnostic run (`96,496` tokens reused on `burst_c16`, `-43.4%` wall vs `no_coalescing`). **Limitation found on A40 BPE (`EXP-10`)**: coalescer detected `96` requests / `117,632` candidate tokens, but `<\|im_start\|>user\n` is 3 tokens (`< 16`), triggering [radix.rs:300-304](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-cache/src/radix.rs#L300-L304) (`common_aligned == 0 -> break`), yielding `0` actual radix hits while `vLLM` hit `65.8%` and `SGLang` hit `61.0%` |
| **H5: Reduced end-to-end agent task completion time** | **Supported on Sim; Refuted End-to-End on A40 `Qwen3-8B` vs vLLM/SGLang** | Sim (`EXP-06`): `-10.4%` wall vs `radix_cache`. On physical A40 `sequential_agent_dag` (`Qwen3-8B`), `vLLM` (`4,105.7 ms`) and `SGLang` (`3,958.5 ms`) finished **2.9x–3.0x faster** than `agent-infer` (`11,876.0 ms`) because kernel decode TPOT (`30.1 ms` vs `101.5 ms`) and BPE radix misses dominated over scheduling savings |
| **H6: No meaningful regression in model output correctness** | **Verified on Real Qwen3 Weights (CPU, Metal & Physical A40 CUDA)** | `EXP-09` (CPU `F32` vs Metal `F16` `0.6B`): **70/70 (100%)** token match. `EXP-10` (A40 `BF16` vs PyTorch `BF16` / `vLLM` / `SGLang`): **100% character match** on `0.6B` across all 5 HTTP prompts and **100% match on `8B` `factual_qa` + `json_schema` + `rust_code` core** |

---

## 2. Where Rust-Native Does NOT Outperform vLLM / SGLang

Honest systems engineering requires identifying workloads where rewriting the control plane in Rust yields **no advantage or a disadvantage**:

1. **Compute-Bound Long Prefills on Dense Models (e.g. 4096+ tokens, cold cache)**:
   - When a single GPU forward pass takes 30–100 ms in GEMM/FlashAttention, saving 100–300 µs of Python scheduling or ZMQ IPC is `< 1%` of end-to-end latency. vLLM and SGLang saturate Tensor Cores identically via CUTLASS/FlashInfer/cuBLAS.
2. **Heterogeneous DAGs Without Burst Prefix Misses (`coding_agent_discovery`)**:
   - Measured in [EXP-06](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/experiments/EXP-06_inflight_prefix_coalescing.md): when an upstream stage has already warmed `RadixCache` before fan-out branches run, `in_flight_coalescing` adds slight waiting jitter (`TPOT P99 339 -> 374 µs`, makespan `21.03 -> 21.95 ms`) compared to `critical_path` without coalescing, even though it reduces redundant prefill tokens to `0`.
   - Meanwhile, on simultaneous-arrival bursts (`high_prefix_sharing`, `parallel_subagents`), in-flight coalescing resolves the prior `0.0%` hit-rate limitation (`0.0% -> 96.9%`).
3. **Single-Producer Uncontended Queue (`SegQueue` vs `Mutex<VecDeque>`)**:
   - Measured in Experiment 02a/02b: lock-free `SegQueue` *regressed* single-producer burst latency by 28% (`2.25 ms -> 2.88 ms`) compared to `parking_lot::Mutex<VecDeque>`.
4. **Tiny Tensors on GPU (`tiny-test` on Apple Metal)**:
   - On 64-dim tiny matrices, Metal command-buffer dispatch (`4,252 µs`) is 2.2x slower than CPU (`1,893 µs`), and cold Metal shader JIT takes `18.5 ms`.
5. **Models Requiring Mature Quantization / Kernel Coverage Today**:
   - Until `agent-infer`'s FlashInfer AOT C-ABI (`cuda_ffi.rs`) and `torch.compile`/piecewise CUDA Graph equivalents are compiled and tuned on NVIDIA GPUs, SGLang and vLLM V1 retain an execution-kernel advantage for FP8/AWQ/GPTQ/MLA/MoE models on Hopper/Blackwell GPUs.
6. **Measured Batched Attention Bottleneck on Physical NVIDIA A40 (`EXP-10`)**:
   - `PagedCandleQwen3Executor` issues per-sequence Candle tensor ops (`slice_set` + `index_select` + `matmul`) inside a sequential Rust loop, causing decode TPOT on `Qwen3-8B` to degrade linearly (`35.0 ms` at `C=1` -> `1,512.5 ms` at `C=64`), trailing `vLLM` (`75.1 ms`) and `SGLang` (`66.6 ms`) by `13x–14x` (`49x–75x` on `0.6B` at `C=64`) even though CPU `scheduler_step_us` is only `43 µs P50`. Replacing that loop with a fused paged attention kernel + CUDA Graphs is required before Rust control-plane gains translate to batched GPU wins.
7. **Sub-Block Chat-Template Root Collision in `RadixCache` (`EXP-10`)**:
   - Real Qwen3 BPE chat headers (`<|im_start|>user\n`) are 3 tokens (`< block_size=16`). Because [radix.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-cache/src/radix.rs#L279-L304) keys node `children` on single token `tokens[0]` (`151644`), every distinct prompt collides at root, yields `common_aligned == 0`, and aborts `insert_prefix()` with `break`, giving `0` radix hits on BPE bursts unless root/child edges are keyed by full `block_size`-token block hashes.
