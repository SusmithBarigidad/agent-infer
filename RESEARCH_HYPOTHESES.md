# Research Hypotheses & Empirical Evaluation

> **Validation Boundary**: Local measurements on Apple M3 Pro (`arm64`, Metal 4) and `SimulatedGpuExecutor` (`EXP-06`..`EXP-09`) evaluate **CPU control-plane overhead, scheduler algorithms, cache reuse, and numerical correctness**. **Physical NVIDIA A40 (48 GB) CUDA validation (`EXP-10`, `EXP-11`, `EXP-12`)** directly tested `Qwen3-0.6B/4B/8B` (`BF16`) against PyTorch `2.14.0+cu130`, `vLLM 0.34.0`, and `SGLang 0.5.9`.

---

## 1. Evaluation of Target Hypotheses

| Hypothesis | Empirical Status | Supporting & Countervailing Evidence |
|---|---|---|
| **H1: 20–30% reduction in P99 TTFT for concurrent agentic workloads** | **Supported on Sim & A40 Internal Progress (`EXP-11/12`); Batched Decode Still Slower vs vLLM/SGLang** | Sim (`EXP-06`/`07`): `-30.0%` TTFT P99 vs `radix_cache`. Physical A40 `Qwen3-8B` (`EXP-11`/`EXP-12` vs `EXP-10`): fixing the block-0 collision cut burst TTFT P99 by **10.1x–16.4x** (`9,545 -> 941 ms` at `c16`; `22,534 -> 1,372 ms` at `c32`) and beat `SGLang` TTFT P99 on `parallel_subagents_c16` (`622.1 ms` vs `929.9 ms`). Under chunked prefill (`512`), Phase 2 coalescing cut P99 TTFT a further **2.06x–2.17x** vs `--disable-coalescing`. However, `vLLM` still leads overall on `burst_c32` (`723.1 ms`) due to FlashAttention-2 batch speed |
| **H2: 50% reduction in CPU-side scheduling & control-plane overhead** | **Supported on Apple M3 Pro & Physical Xeon A40 Host (`EXP-08/10/11/12`)** | 10-trial parity (`EXP-08`): `8.2x–12.1x` faster on `full_sched_step_c1..c256`. Xeon Gold 6342 (`EXP-10`): `1.79 µs` radix match, `1.83–23.22 µs` full step. Even with full block-hashed radix matching and `SharedPrefixState` lifecycle tracking (`EXP-12`), live `scheduler_step_us` dropped further to **31 µs P50 (`8B`) / 24 µs P50 (`0.6B`)** |
| **H3: Improved throughput at equivalent latency SLOs** | **Supported on Sim & vs PyTorch Eager at `C=1`; Refuted at `C=8..64` vs vLLM/SGLang** | A40 `BF16` single-stream (`EXP-10`): Candle outperforms PyTorch eager **4.29x/4.90x** (`0.6B`) and **1.10x/1.12x** (`8B`), and at `C=1` is within ~17% of `vLLM`/`SGLang` (`26.5` vs `31.9`/`32.2 tok/s`). **Refuted at `C=8..64`** (`EXP-10/11/12`): even with `0` redundant prefill, `PagedCandle` sequential tensor-op attention collapses **4.9x** from `C=32` to `C=64` (`291 -> 1,438 ms` TPOT), trailing `vLLM`/`SGLang` by **10x–14x on `8B` `C=64`** and **49x–56x on `0.6B`** |
| **H4: Improved cache utilization across related agent requests** | **Supported on Physical A40 CUDA BPE (`EXP-11/12`) & Tight KV (`512` blocks)** | After fixing the sub-block root collision (`9ea498f`), physical A40 BPE prefix reuse jumped from **`0 -> 129,840` tokens (`8B`, `68.7%` of all prompt tokens)** and **`129,856` (`0.6B`)** with **`0` redundant prefill** (down from `121,544`). Under chunked prefill (`512`, `EXP-12`), `SharedPrefixState` coalesced **`92` followers**, avoided **`114,816` tokens** with **`0` failed attempts**, and under `--kv-blocks 512` survived **`1,343` evictions / `6` preemptions** at 100% completion |
| **H5: Reduced end-to-end agent task completion time** | **Supported vs EXP-10 (`-29%` to `-42%`); Refuted End-to-End vs vLLM/SGLang Pending Phase 3 Kernels** | Physical A40 `Qwen3-8B` (`EXP-12` vs `EXP-10`): `shared_prefix_burst_c16` wall `-42.1%` (`16.96s -> 9.82s`), `parallel_subagents_c32` wall `-29.3%` (`28.70s -> 20.30s`), `sequential_agent_dag` wall `-32.7%` (`11.88s -> 7.99s`). Still **2.0x–10.3x slower** than `vLLM`/`SGLang` on `8B` because decode TPOT (`102–597 ms` vs `30–36 ms`) dominates wall time until Phase 3 |
| **H6: No meaningful regression in model output correctness** | **Verified on Real Qwen3 Weights (CPU, Metal & Physical A40 CUDA)** | `EXP-09` (CPU `F32` vs Metal `F16` `0.6B`): **70/70 (100%)** token match. `EXP-10/11/12` (A40 `BF16`): **5/5** exact match across `EXP-10`, `EXP-11`, and `EXP-12` on both `0.6B` and `8B`, plus **5/5** cross-engine match vs `vLLM`/`SGLang` on `0.6B` |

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
6. **Measured Batched Attention Bottleneck on Physical NVIDIA A40 (`EXP-10`, Unchanged in `EXP-11/12`)**:
   - `PagedCandleQwen3Executor` issues per-sequence Candle tensor ops (`slice_set` + `index_select` + `matmul`) inside a sequential Rust loop, causing decode TPOT on `Qwen3-8B` to degrade linearly (`35.0 ms` at `C=1` -> `291.4 ms` at `C=32` -> `1,437.5 ms` at `C=64` in `EXP-12`), trailing `vLLM` (`75.1 ms`) and `SGLang` (`66.6 ms`) by `10x–19x` (`49x–56x` on `0.6B` at `C=64`) even when redundant prefill is `0` and CPU `scheduler_step_us` is `24–31 µs P50`. Replacing that loop with batched QKV/MLP projections, batched paged attention (FlashInfer / fused CUDA kernels), ragged batching, and CUDA Graphs is the exact target of Phase 3.
7. **Unconditional In-Flight Coalescing Batching Trade-Off (`EXP-12`, Chunk Size = `512`)**:
   - The `EXP-10` sub-block `RadixCache` root collision was fixed in Phase 1 (`9ea498f`), recovering `129,840/129,856` reused tokens (`0` redundant prefill) in `EXP-11/12`. Under `--max-prefill-tokens 512` (`EXP-12`), Phase 2 `SharedPrefixState` coalescing avoided `114,816` redundant tokens across `92` followers (`0` failures) and cut burst P99 TTFT by `2.06x–2.17x`, **but** on `shared_prefix_burst_c32` unconditional holding slightly raised decode wall time (`17.58s` OFF vs `20.87s` ON) because releasing 31 followers simultaneously increased shared-batch decode TPOT (`568.5 -> 617.3 ms`) — motivating Phase 4's cost-aware adaptive coalescing model.
