# `agent-infer`: Rust-Native Agent-Aware LLM Inference Engine

A modular, hardware-agnostic, pure-Rust LLM inference runtime combining **vLLM V1** continuous batching / paged KV management and **SGLang** RadixAttention with **agent-aware DAG scheduling, critical-path prioritization, and branch-aware predictive KV retention**—with zero Python or PyTorch in the production request execution path.

---

## Key Capabilities

- **Hardware-Agnostic Execution**: Core runtime (`inference-server`, `inference-scheduler`, `inference-cache`, `inference-agent`, `inference-memory`) is completely decoupled from device APIs. Switch between **Apple Metal** (`--features metal`), **NVIDIA CUDA** (`--features cuda`), **CPU** (`--features cpu`), or **Simulated Roofline GPU** (`--backend simulated`) by swapping only `ModelExecutor`.
- **Agent-Aware Scheduling (`inference-agent`)**:
  - Optional `agent_metadata` (`session_id`, `parent_request_id`, `agent_id`, `dependency_ids`, `priority`, `deadline_ms`, `expected_followup`) or HTTP `X-*` headers. Standard OpenAI requests without metadata run normally.
  - Dependency gating, cycle detection, cascading cancellation, bottom-up **critical-path DP**, and `CacheAwareRouter` session-affinity placement.
- **Namespace-Isolated Arena `RadixCache` (`inference-cache`)**:
  - Contiguous `Vec` arena + `FxHashMap` (`1.80 µs` per 2K prefix lookup vs `72.83 µs` in Python — **40.5x faster**).
  - Strict isolation by `(model_id, tenant_id, adapter_id, rope_config_hash, kv_dtype)`.
  - Eager post-prefill insertion + predictive branch retention protecting active agent parent prefixes under KV pressure.
- **Zero-Serde SSE & Low-Overhead Server (`inference-server`)**:
  - OpenAI-compatible Axum + Tokio endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/agent/dag`, `/v1/agent/sessions/{id}`, `/metrics`, `/v1/stats`, `/health`).
  - Direct preallocated JSON SSE chunk formatting (`57.5 ns` per chunk), HTTP `429` backpressure, and drop-triggered client cancellation.

---

## Workspace Structure

```text
crates/
├── inference-memory     # O(1) BlockPool, refcounts, watermarks, Host/CUDA memory & PinnedStagingPool
├── inference-metrics    # HdrHistogram P50/P95/P99 latencies, GoodputTracker, Prometheus /metrics
├── inference-tokenizer  # FastByteTokenizer, HfTokenizer (fancy-regex), StreamingDetokenizer
├── inference-cache      # CacheNamespaceKey, Arena RadixCache, PagedBlockTable (CoW)
├── inference-agent      # AgentMetadata, AgentDagManager (critical-path DP), CacheAwareRouter
├── inference-executor   # ModelExecutor trait, SimulatedGpuExecutor, CandleExecutor, Speculative, FlashInfer FFI
├── inference-scheduler  # ContinuousBatchScheduler, adaptive chunked prefill, overlap engine loop
├── inference-server     # Axum + Tokio OpenAI REST/SSE server & CLI
└── inference-bench      # 16 workloads, Criterion suite, A/B ablations, HTTP load runner
```

---

## Quickstart (Apple Silicon / CPU)

```bash
# 1. Run all workspace unit & regression tests (CPU)
cargo test --workspace

# 2. Run Apple Metal tests & verify Qwen3 Metal vs CPU numerical equivalence
cargo test -p inference-executor -p inference-server -p inference-bench --features metal

# 3. Start the OpenAI-compatible server (Simulated H100 Roofline or Apple Metal Candle)
cargo run --release -p inference-server -- --backend simulated --sim-mode calibrated --overlap
# Or on Apple Metal (tiny-test offline or local Qwen3-0.6B/4B safetensors weights):
cargo run --release --features metal -p inference-server -- \
  --backend candle --device metal --model-preset tiny-test

# 4. Run benchmarks & ablations
./scripts/bench_cpu.sh
./scripts/run_ablations.sh
```

---

## Benchmark Highlights (Apple M3 Pro)

> **Note**: Simulated GPU roofline benchmarks (`EXP-06`, `EXP-07`), CPU control-plane parity (`EXP-08`), and actual `Qwen/Qwen3-0.6B` neural inference (`EXP-09`) are reported separately and **do not** substitute for NVIDIA CUDA comparisons against vLLM or SGLang (see [deploy/gcp/README.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/deploy/gcp/README.md)).

- **In-Flight Prefix Coalescing (`EXP-06`, 10 Trials)**: Eliminates 100% of redundant shared-prefix prefill (`2048 -> 0` tokens on `high_prefix_sharing`, `0.0% -> 96.9%` prefix hit rate), cutting simulated TTFT P50/P99 by **28.5% / 30.0%** and wall-time by **14.1%** vs `radix_cache`.
- **Adaptive Chunked Prefill (`EXP-07`, 10 Trials)**: Eliminates equal-split processor-sharing convoys, cutting simulated TTFT P50 by **-31.9%** (`mixed_prefill_decode`) and **-34.1%** (`concurrent_c64`) while raising throughput **+15.6%**.
- **Apples-to-Apples Python vs. Rust Control-Plane Parity (`EXP-08`, 10 Trials)**: Full `ContinuousBatchScheduler::prepare_step()` is **8.2x–12.1x faster** at P50 (**8.1x–11.9x** at P99) across `C=1..256`; `RadixCache` 2K prefix lookup is **18.9x faster**; SSE JSON framing is **41.8x faster**.
- **Pretrained `Qwen/Qwen3-0.6B` Validation (`EXP-09`, 3 Trials)**: Real HuggingFace safetensors execution achieves **70/70 (100.0%)** CPU `F32` vs Apple Metal `F16` greedy token agreement (`max_abs_diff = 0.05589`), with Metal delivering **`1096.33 ± 19.91 tok/s` prefill (6.38x CPU)** and **`80.12 ± 1.03 tok/s` decode (3.89x CPU)**.
- **Physical NVIDIA A40 (48 GB) CUDA Validation (`EXP-10`)**: Verified CUDA `BF16` execution across `Qwen3-0.6B/4B/8B` (`4.29x`/`1.65x`/`1.10x` prefill vs PyTorch eager; 100% cross-engine `0.6B` output parity; `43 µs` live `scheduler_step_us` P50). Head-to-head vs `vLLM 0.34.0` and `SGLang 0.5.9` on `Qwen3-8B` is within ~17% at `C=1` (`1,432` vs `1,191`/`1,181 ms` wall, `37%` lower VRAM) and exposes two real bottlenecks at `C=8..64`: Candle's sequential per-request attention loop (`13x–14x` slower at `C=64` than FlashAttention-2/FlashInfer + CUDA Graphs) and a 3-token BPE `<|im_start|>` root collision bug in `RadixCache` (documented in full in [EXP-10](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-10_a40_cuda_validation_and_comparison.md)).

---

## Documentation Index

- [LITERATURE_REVIEW.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/LITERATURE_REVIEW.md) — Prior systems comparison (`SGLang`, `vLLM V1`, `Sarathi-Serve`, `Hydragen`, `Parrot`, `Autellix`, `Continuum`, `KVShare`)
- [ARCHITECTURE.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/ARCHITECTURE.md) & [docs/diagrams.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/docs/diagrams.md)
- [BOTTLENECK_ANALYSIS.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/BOTTLENECK_ANALYSIS.md)
- [BENCHMARK_RESULTS.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/BENCHMARK_RESULTS.md)
- [EXPERIMENT_LOG.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/EXPERIMENT_LOG.md) & [EXP-10 (NVIDIA A40 CUDA Comparison)](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-10_a40_cuda_validation_and_comparison.md)
- [RESEARCH_HYPOTHESES.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/RESEARCH_HYPOTHESES.md)
- [ROADMAP.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/ROADMAP.md)
- [deploy/gcp/README.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/deploy/gcp/README.md)
