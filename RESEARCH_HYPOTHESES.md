# Research Hypotheses & Empirical Evaluation

> **Validation Boundary**: Local measurements on Apple M3 Pro (`arm64`, Metal 4) and `SimulatedGpuExecutor` evaluate **CPU control-plane overhead, scheduler algorithms, cache reuse, and numerical correctness**. They **do not** constitute proof of NVIDIA CUDA kernel or end-to-end H100/A100 GPU speedup, which must be validated on NVIDIA hardware using [deploy/gcp/deploy_and_bench.sh](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/deploy/gcp/deploy_and_bench.sh).

---

## 1. Evaluation of Target Hypotheses

| Hypothesis | Local Empirical Status | Supporting Evidence |
|---|---|---|
| **H1: 20–30% reduction in P99 TTFT for concurrent agentic workloads** | **Supported on CPU & Roofline Sim**; pending CUDA verification | `in_flight_coalescing` (EXP-06) cut simulated TTFT P99 by **-30.0%** (`5196 ± 91 -> 3639 ± 112 µs` on `high_prefix_sharing`) and **-19.6%** (`4328 ± 95 -> 3479 ± 76 µs` on `parallel_subagents`) vs `radix_cache` alone (-93.8% vs `fifo`); `Adaptive` chunked prefill (EXP-07) cut `concurrent_c64` TTFT P99 by **-24.4%** vs `fixed_equal_split` |
| **H2: 50% reduction in CPU-side scheduling & control-plane overhead** | **Supported in 10-Trial Parity Bench** | Corrected apples-to-apples 10-trial parity (EXP-08): Rust `full_sched_step_c1..c256` (Radix + BlockPool + decode + batch assembly) is **8.2x–12.1x faster** at P50 (**8.1x–11.9x** at P99, reaching `8.43 ± 0.18 µs` vs Python `99.14 ± 1.63 µs` at `C=256`); `radix_match_2k_64b` is **18.9x faster**; `sse_json_chunk` is **41.8x faster** |
| **H3: Improved throughput at equivalent latency SLOs** | **Supported in Ablations & EXP-06/07**; pending CUDA verification | Overlap scheduling boosted `Concurrent(64)` throughput **+11.6%** (`75,024 -> 83,721 tok/s`); `Adaptive` chunked prefill boosted `concurrent_c64` throughput **+15.6%** over `fixed_equal_split`; `in_flight_coalescing` reduced `high_prefix_sharing` makespan by **-14.1%** vs `radix_cache` (`9.63 -> 8.27 ms`) |
| **H4: Improved cache utilization across related agent requests** | **Supported (including Simultaneous Bursts)** | In-flight prefix coalescing (EXP-06) raised `high_prefix_sharing` and `parallel_subagents` prefix hit rate from **`0.0% -> 96.9%`** (eliminating 100% of `2048`/`1024` redundant prefill tokens), `concurrent_c64` to **`98.4%`**, and `coding_agent_discovery` to **`97.5%`** |
| **H5: Reduced end-to-end agent task completion time** | **Supported with Nuanced DAG Tradeoff** | Coalescing cuts `parallel_subagents` wall-time by **-10.4%** vs `radix_cache` (`8.17 -> 7.32 ms`) and **-77.3%** vs `fifo`; on sequential-dependency `coding_agent_discovery`, `critical_path` gives the fastest mean makespan (`21.03 ± 0.15 ms` vs `21.62 ms` `radix_cache` and `21.95 ms` `adaptive_cp_coalescing`) |
| **H6: No meaningful regression in model output correctness** | **Verified on Real `Qwen/Qwen3-0.6B` Weights (CPU & Apple Metal)** | `EXP-09`: Official HuggingFace `Qwen/Qwen3-0.6B` safetensors + `HfTokenizer` achieve **70/70 (100.0%)** greedy token identity across CPU `F32` and Metal `F16` (`max_abs_diff = 0.05589`); incremental KV matches full prefill (`0.000050` on CPU, `0.068359` on Metal, `argmax_match = true`) |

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
