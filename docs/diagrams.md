# Architecture Diagrams

## 1. Modular 9-Crate System Architecture

```mermaid
flowchart TB
    Client["OpenAI / Agentic Clients\n(REST, SSE, DAG Submit)"] --> Server["inference-server\n(Axum + Tokio, Zero-Serde SSE)"]
    Server --> Tok["inference-tokenizer\n(FastByteTokenizer / HfTokenizer + StreamingDetokenizer)"]
    Server --> Sched["inference-scheduler\n(ContinuousBatchScheduler + Overlap Engine)"]
    Sched --> Agent["inference-agent\n(AgentDagManager + Critical-Path DP + CacheAwareRouter)"]
    Sched --> Cache["inference-cache\n(Arena RadixCache + CacheNamespaceKey + PagedBlockTable CoW)"]
    Cache --> Mem["inference-memory\n(O(1) BlockPool + PinnedStagingPool + MemoryBackend)"]
    Sched --> Exec["inference-executor\n(Hardware-Agnostic ModelExecutor Trait)"]
    Exec --> Sim["SimulatedGpuExecutor\n(ZeroDelay / Roofline H100/A100/L4/M3Pro)"]
    Exec --> CandleCPU["CandleExecutor\n(--features cpu)"]
    Exec --> CandleMetal["CandleExecutor\n(--features metal, Apple M-Series)"]
    Exec --> CandleCUDA["CandleExecutor + cuda_ffi\n(--features cuda, FlashInfer / CUDA Graphs)"]
    Metrics["inference-metrics\n(HdrHistogram + GoodputTracker + Prometheus)"] -.-> Server
    Metrics -.-> Sched
    Bench["inference-bench\n(Workloads, Criterion, Ablations, HTTP Runner)"] --> Sched
    Bench --> Server
```

## 2. End-to-End Request & Agent DAG Lifecycle

```mermaid
sequenceDiagram
    participant C as Client / Orchestrator
    participant S as inference-server (Axum)
    participant D as AgentDagManager
    participant R as RadixCache (Namespace Isolated)
    participant Q as ContinuousBatchScheduler
    participant E as ModelExecutor (Sim / Metal / CUDA)

    C->>S: POST /v1/chat/completions (+ optional agent_metadata)
    S->>S: Native Rust tokenize (HfTokenizer / FastByteTokenizer)
    S->>Q: submit(InferenceRequest) [429 if backpressure]
    Q->>D: register(request_id, dependency_ids, deadline_ms)
    alt Dependencies incomplete
        D-->>Q: WaitingOnDeps (gated until parent finishes)
    else Ready
        D-->>Q: Ready + critical_path_units
        Q->>R: match_prefix(CacheNamespaceKey, tokens)
        R-->>Q: PrefixMatch (ref-counted BlockIds)
        Q->>E: execute_step(ExecutionBatch [prefill chunks + decodes])
        E-->>Q: StepOutput (sampled tokens, timing)
        Q->>R: Eager post-prefill insert_prefix (+ predictive retention bonus)
        Q-->>S: TokenEvent::Token -> zero-serde SSE chunk
        S-->>C: data: {"id":...,"choices":[{"delta":{"content":...}}]}
    end
    Q->>D: mark_completed(parent_id) -> unblocks child subagents
```

## 3. Namespace-Isolated RadixCache & Branch-Aware CoW

```mermaid
flowchart TD
    RootMap["RadixCache Roots Map\nKey: CacheNamespaceKey(model_id, tenant_id, adapter_id, rope_hash, kv_dtype)"]
    RootMap -->|"Tenant A / Qwen3-8B"| RootA["Root Arena Node"]
    RootMap -->|"Tenant B / Qwen3-8B (Disjoint)"| RootB["Root Arena Node"]
    RootA --> Sys["Shared Repo/System Prefix\n(2048 tokens, lock_ref=2, retention_bonus=+15000)"]
    Sys --> Branch1["Subagent 1 Suffix\n(ref=1, CoW tail block)"]
    Sys --> Branch2["Subagent 2 Suffix\n(ref=1, CoW tail block)"]
```

## 4. Overlapped CPU-Scheduling / Device Execution Pipeline

```mermaid
flowchart LR
    T1["Scheduler Thread: prepare_step(N)"] --> Chan["Channel -> Executor Thread"]
    Chan --> GPU["Executor Thread: execute_step(N)"]
    T1 --> Overlap["Overlap Window:\ndrain_queue() & admit() new arrivals\nwhile step N executes"]
    GPU --> Commit["Scheduler Thread: commit_step(N),\nstream SSE tokens, eager radix insert"]
    Overlap --> Commit
```
