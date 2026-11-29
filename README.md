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

## Benchmark Highlights (Apple M3 Pro, Commit `59e9487`)

> **Note**: Local benchmarks measure CPU control-plane execution, calibrated H100 roofline simulation, and Apple Metal `tiny-test` Candle execution. **They do not substitute for NVIDIA CUDA hardware validation** (see [deploy/gcp/README.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/deploy/gcp/README.md)).

- **Radix 2K Prefix Lookup (64 branches)**: `1.80 µs` (Rust Arena) vs `72.83 µs` (Python 3.15) — **40.5x faster**.
- **SSE Token Framing**: `57.51 ns` (direct preallocated JSON) vs `208.17 ns` (`serde_json`) — **3.62x faster**.
- **Overlapped Scheduling (C=64, ScaledLatency)**: `-10.4%` wall-time (`13.65 -> 12.23 ms`), `+11.6%` throughput (`75.0k -> 83.7k tok/s`), `-13.2%` TTFT P99.
- **Coding-Agent Discovery Prefix Reuse**: `90.0%` prefix hit rate (`93.4%` under tight 320-block KV budget).
- **Apple Metal Correctness**: `cpu_vs_metal_max_diff = 3.58e-7`, incremental KV vs full prefill `0.00e0`.

---

## Documentation Index

- [ARCHITECTURE.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/ARCHITECTURE.md) & [docs/diagrams.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/docs/diagrams.md)
- [BOTTLENECK_ANALYSIS.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/BOTTLENECK_ANALYSIS.md)
- [BENCHMARK_RESULTS.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/BENCHMARK_RESULTS.md)
- [EXPERIMENT_LOG.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/EXPERIMENT_LOG.md)
- [RESEARCH_HYPOTHESES.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/RESEARCH_HYPOTHESES.md)
- [ROADMAP.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/ROADMAP.md)
- [deploy/gcp/README.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/deploy/gcp/README.md)
