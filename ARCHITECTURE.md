# System Architecture (`agent-infer`)

`agent-infer` is a modular, hardware-agnostic, Rust-native LLM inference engine engineered to eliminate Python/PyTorch control-plane overhead on the production request path while introducing first-class scheduling and KV-cache primitives for multi-agent DAG workloads.

Detailed diagrams are also available in [diagrams.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/docs/diagrams.md).

## 1. Core Architectural Principle: Hardware-Agnostic Core, Swappable Backend

Every control-plane crate (`inference-server`, `inference-tokenizer`, `inference-scheduler`, `inference-cache`, `inference-agent`, `inference-memory`, `inference-metrics`) is 100% independent of GPU vendor APIs. Switching from local Apple Metal development (`--features metal --device metal`) to NVIDIA CUDA production deployment (`--features cuda --device cuda`) or deterministic GPU simulation (`--backend simulated`) changes **only** the `ModelExecutor` implementation behind `Arc<dyn ModelExecutor>`.

```mermaid
flowchart LR
    API["inference-server (Axum/Tokio)"] --> Sched["inference-scheduler"]
    Sched --> Agent["inference-agent (DAG + Critical Path)"]
    Sched --> Cache["inference-cache (Arena RadixCache)"]
    Cache --> Mem["inference-memory (BlockPool)"]
    Sched --> Trait["ModelExecutor Trait"]
    Trait --> Sim["SimulatedGpuExecutor"]
    Trait --> Metal["CandleExecutor (--features metal)"]
    Trait --> Cuda["CandleExecutor / FlashInfer FFI (--features cuda)"]
```

## 2. Crate Breakdown

| Crate | Responsibility | Key Abstractions |
|---|---|---|
| `inference-memory` | Physical KV block ownership & staging | `BlockPool` (O(1) stack free-list, refcounts, pins, watermarks), `HostMemoryBackend`, `PinnedStagingPool`, `cuda::CudaDeviceBuffer` |
| `inference-metrics` | Telemetry & SLO tracking | `LatencyHistogram` (HdrHistogram P50/P95/P99), `GoodputTracker`, `MetricsRegistry`, Prometheus `/metrics` |
| `inference-tokenizer` | Native Rust tokenization & streaming | `Tokenizer` trait, `FastByteTokenizer`, `HfTokenizer` (`tokenizers` with pure-Rust `fancy-regex`), `StreamingDetokenizer` |
| `inference-cache` | Prefix sharing & strict isolation | `CacheNamespaceKey`, contiguous arena `RadixCache` (`FxHashMap` + tracked `evictable_leaves`), `PagedBlockTable` with CoW |
| `inference-agent` | Multi-agent dependency & priority logic | `AgentMetadata`, `AgentDagManager` (cycle detection, dependency gating, critical-path DP, cascade cancel), `CacheAwareRouter` |
| `inference-executor` | Swappable model execution | `ModelExecutor` trait, `ModelPreset` (Qwen3-0.6B/4B/8B), `SimulatedGpuExecutor`, `CandleExecutor` (CPU/Metal/CUDA), `SpeculativeDecoder`, `CudaGraphBucketCache`, `cuda_ffi` |
| `inference-scheduler` | Continuous batching runtime | `ContinuousBatchScheduler`, `SubmissionQueue` (`Mutex<VecDeque>` / lock-free `SegQueue`), adaptive chunked prefill, preemption, `InferenceEngine` overlap loop |
| `inference-server` | OpenAI-compatible HTTP/SSE server | Axum router (`/v1/chat/completions`, `/v1/completions`, `/v1/agent/dag`, `/v1/agent/sessions/:id`, `/metrics`), direct zero-serde SSE framing, HTTP `429` backpressure |
| `inference-bench` | Reproducible evaluation harness | 16 workload scenarios, `in-process` / `http` / `ablation` / `metal-validate` CLI, Criterion microbenchmarks, performance regression tests |

## 3. Agent-Aware Inference Design

Conventional inference engines treat requests as independent streams. `agent-infer` accepts optional `AgentMetadata` (via JSON `agent_metadata` or HTTP headers `X-Session-Id`, `X-Parent-Request-Id`, `X-Agent-Id`, `X-Priority`, `X-Deadline-Ms`) while treating requests without metadata normally:

1. **Dependency Gating & Cascading Cancellation**: `AgentDagManager` holds requests with unresolved `dependency_ids` in `WaitingOnDeps`, automatically releasing children into `waiting_ready` when parents finish and cascading cancellations on upstream failure.
2. **Critical-Path Prioritization**: Bottom-up topological DP computes `critical_path_units` (longest remaining work to a DAG sink). `effective_priority` combines explicit priority, critical-path urgency, and `deadline_ms` slack so bottleneck discovery branches never starve behind low-urgency work.
3. **Eager Post-Prefill Radix Insert & Predictive Retention**: Completed prompts are inserted into `RadixCache` immediately after their final prefill chunk (not delayed until decode completion), and parent branches with pending child agents or `expected_followup: true` receive a `retention_bonus` protecting shared KV blocks during eviction pressure.
4. **Strict Security & Isolation**: `CacheNamespaceKey` partitions radix roots by `(model_id, tenant_id, adapter_id, rope_config_hash, kv_dtype)` so cross-tenant or cross-adapter KV sharing is structurally impossible.

## 4. Safety & Unsafe Code Policy

- Zero `unsafe` code across 8 of 9 crates (`inference-memory`, `inference-metrics`, `inference-tokenizer`, `inference-cache`, `inference-agent`, `inference-scheduler`, `inference-server`, `inference-bench`).
- Only `inference-executor/src/candle_qwen3.rs` uses `unsafe { VarBuilder::from_mmaped_safetensors(...) }` for read-only weight mmap (standard Candle API) and `cuda_ffi.rs` defines `#[cfg(feature = "cuda")] extern "C"` FlashInfer FFI signatures with documented pointer-lifetime and alignment invariants.
