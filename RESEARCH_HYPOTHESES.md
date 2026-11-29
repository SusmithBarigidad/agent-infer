# Research Hypotheses & Empirical Evaluation

> **Validation Boundary**: Local measurements on Apple M3 Pro (`arm64`, Metal 4) and `SimulatedGpuExecutor` evaluate **CPU control-plane overhead, scheduler algorithms, cache reuse, and numerical correctness**. They **do not** constitute proof of NVIDIA CUDA kernel or end-to-end H100/A100 GPU speedup, which must be validated on NVIDIA hardware using [deploy/gcp/deploy_and_bench.sh](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/deploy/gcp/deploy_and_bench.sh).

---

## 1. Evaluation of Target Hypotheses

| Hypothesis | Local Empirical Status | Supporting Evidence |
|---|---|---|
| **H1: 20–30% reduction in P99 TTFT for concurrent agentic workloads** | **Supported on CPU & Roofline Sim**; pending CUDA verification | `concurrent_c256` TTFT P99 improved **-25.5%** (`1112 -> 828 µs` via eager post-prefill radix insert + O(1) commit); `overlap_scheduling` improved TTFT P99 **-13.2%** (`9943 -> 8631 µs`); `radix_prefix_caching` improved TTFT P99 **-6.6%** (`52,191 -> 48,735 µs`) |
| **H2: 50% reduction in CPU-side scheduling & control-plane overhead** | **Exceeded on Radix & IPC; Parity on stripped loop** | Arena `RadixCache` lookup is **40.5x faster** than Python (`1.80 µs` vs `72.83 µs` P50); direct SSE framing is `57.5 ns` vs `169.6 µs` JSON IPC roundtrip; full Rust `prepare_step` (`79.16 µs` at C=256) beats minimal Python loop (`87.62 µs`) while eliminating ZMQ/pickle (`42.2 µs`) |
| **H3: Improved throughput at equivalent latency SLOs** | **Supported in Ablations**; pending CUDA verification | Overlap scheduling boosted `Concurrent(64)` throughput **+11.6%** (`75,024 -> 83,721 tok/s`) with lower TPOT/TTFT; predictive retention boosted tight-KV throughput **+8.4%** (`257,397 -> 279,093 tok/s`) |
| **H4: Improved cache utilization across related agent requests** | **Supported** | Eager post-prefill radix insert + predictive branch retention achieved **90.0%** prefix hit rate on `coding_agent_discovery`, **93.4%** (`58,880` reused tokens) under tight KV pressure, **96.9%** on `warm_cache`, and **75.0%** on `multi_turn` |
| **H5: Reduced end-to-end agent task completion time** | **Supported in Ablations** | `agent_critical_path_c4` reduced saturated `CodingAgentDiscovery` wall-time by **-2.5%** (`42.07 -> 41.01 ms`), while `overlap_scheduling` cut C=64 wall-time by **-10.4%** |
| **H6: No meaningful regression in model output correctness** | **Verified on CPU & Apple Metal** | `CandleExecutor` incremental KV decode matches full prefill (`max_diff = 0.00e0`); Apple Metal matches CPU (`max_diff = 3.58e-7`); deterministic token identity across cache on/off |

---

## 2. Where Rust-Native Does NOT Outperform vLLM / SGLang

Honest systems engineering requires identifying workloads where rewriting the control plane in Rust yields **no advantage or a disadvantage**:

1. **Compute-Bound Long Prefills on Dense Models (e.g. 4096+ tokens, cold cache)**:
   - When a single GPU forward pass takes 30–100 ms in GEMM/FlashAttention, saving 100–300 µs of Python scheduling or ZMQ IPC is `< 1%` of end-to-end latency. vLLM and SGLang saturate Tensor Cores identically via CUTLASS/FlashInfer/cuBLAS.
2. **Simultaneous First-Wave Burst Arrivals Sharing a Prefix (`high_prefix_sharing`, `parallel_subagents`)**:
   - As measured in [BENCHMARK_RESULTS.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/BENCHMARK_RESULTS.md), when 32 requests share a 2048-token prefix and arrive at the exact same millisecond before request 0 completes prefill, `PrefixHit = 0.0%` unless admission deliberately staggers/deduplicates identical in-flight prefixes ("in-flight prefix coalescing" — flagged as future work in [ROADMAP.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/ROADMAP.md)).
3. **Single-Producer Uncontended Queue (`SegQueue` vs `Mutex<VecDeque>`)**:
   - Measured in Experiment 02a/02b: lock-free `SegQueue` *regressed* single-producer burst latency by 28% (`2.25 ms -> 2.88 ms`) compared to `parking_lot::Mutex<VecDeque>`.
4. **Tiny Tensors on GPU (`tiny-test` on Apple Metal)**:
   - On 64-dim tiny matrices, Metal command-buffer dispatch (`4,252 µs`) is 2.2x slower than CPU (`1,893 µs`), and cold Metal shader JIT takes `18.5 ms`.
5. **Models Requiring Mature Quantization / Kernel Coverage Today**:
   - Until `agent-infer`'s FlashInfer AOT C-ABI (`cuda_ffi.rs`) and `torch.compile`/piecewise CUDA Graph equivalents are compiled and tuned on NVIDIA GPUs, SGLang and vLLM V1 retain an execution-kernel advantage for FP8/AWQ/GPTQ/MLA/MoE models on Hopper/Blackwell GPUs.
