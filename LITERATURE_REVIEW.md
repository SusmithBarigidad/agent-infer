# Literature Review & Prior-Art Positioning

Before claiming novelty for any mechanism in `agent-infer`, we review verified existing research and production inference engines across prefix caching, batch/kernel sharing, chunked prefill, and agentic DAG scheduling. See [NOVELTY_MATRIX.md](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/NOVELTY_MATRIX.md) for the structured prior-art vs. novelty classification grounded in `EXP-06`–`EXP-10`.

---

## 1. Prefix Caching & Tree-Structured KV Reuse

| System / Paper | Core Mechanism | Strengths | Gap Under Simultaneous Bursts & Agent DAGs |
|---|---|---|---|
| **vLLM V1 Automatic Prefix Caching** (`vllm-project/vllm`: `block_pool.py`, `kv_cache_manager.py`, `single_type_kv_cache_manager.py`) | Content-hashed fixed-size physical KV blocks (`BlockHashToBlockMap`) + O(1) `FreeKVCacheBlockQueue` | Zero-copy block-level deduplication (`65.8%` cumulative reuse in `EXP-10` A40 benchmarks); low memory fragmentation | Cold simultaneous arrivals or chunked prefill continuations before full block commit can duplicate prefill; no native agent DAG critical-path / tool-pause semantics |
| **SGLang RadixAttention & LPM** (Zheng et al., NeurIPS 2024, `arXiv:2312.07104`; `radix_cache.py`, `schedule_policy.py`) | Compressed radix trie over token IDs with `extra_key` / `cache_salt` isolation and `LPM` / `UniBoost` scheduling | Fine-grained tree splitting, multi-turn & few-shot reuse (`61.0%` cumulative reuse in `EXP-10`) | Post-prefill tree insertion (`process_batch_result_prefill`; upstream Issue `#48963`) means concurrent requests admitted in the same batch miss unless staggered |
| **Hydragen** (Juravsky et al., 2024, `arXiv:2402.05099`) & **FlashInfer Cascade** | Decomposes attention over a shared prefix `P` and divergent suffixes `S_i`, computing `Q K_P^T` via batched GEMM and merging LSE states | Eliminates redundant KV memory bandwidth reads during attention across shared prefixes | Operates at the attention-kernel level once prefix KV exists; does not coordinate admission of uncached simultaneous prefill arrivals |
| **BatchLLM** (Zheng et al., Dec 2024, `arXiv:2412.03594`) | Global prefix identification, prefix-grouped scheduling, and memory-centric token batching | Shrinks KV lifetime and maximizes throughput on large offline/batched workloads | Requires visibility over a static large batch; does not handle online streaming agent arrivals, SLA deadlines, or mid-flight cancellations |
| **KVShare** (2025) | Semantic-aware multi-tenant KV cache reuse and deviation-bounded sharing | Improves multi-tenant cache hit rate under memory pressure | Approximate/semantic cross-tenant sharing; `agent-infer` enforces exact `(model, tenant, adapter, RoPE, dtype)` isolation |

---

## 2. Chunked Prefill & Latency-Throughput Tradeoffs

| System / Paper | Core Mechanism | Key Lesson for `agent-infer` |
|---|---|---|
| **Sarathi-Serve** (Agrawal et al., USENIX OSDI 2024, `arXiv:2403.02310`) & **vLLM V1 Chunked Prefill** | Stall-free scheduling: packs ongoing decodes first, then fills remaining token budget with chunked prefill tokens from the head prefill request | Equal-splitting step budgets (`budget / N`) creates a processor-sharing convoy that regresses TTFT (`EXP-07`, `EXP-10`). Decode-first sequential chunking protects both ITL and TTFT |

---

## 3. Agentic DAG Scheduling, Workflow State & Multi-Turn Retention

| System / Paper | Core Mechanism | Relationship to `agent-infer` |
|---|---|---|
| **Parrot** (Lin et al., USENIX OSDI 2024, `arXiv:2405.19888`, `microsoft/ParrotServe`) | *Semantic Variables* expose application-level data-flow DAGs to the cluster manager (`ServeCore`) | Pioneered exposing agent dataflow DAGs to LLM serving; `agent-infer` uses standard OpenAI JSON/HTTP with optional `agent_metadata` (`dependency_ids`, `deadline_ms`, `expected_followup`) |
| **Autellix** (Luo et al., Feb 2025, `arXiv:2502.13965`) | Program-level scheduling (`PLAS` / `ATLAS`) preempting/prioritizing calls using cumulative service time | Showed program-level scheduling beats request-level FCFS on agent makespan; `agent-infer` combines critical-path DP with fan-out leader promotion |
| **KVFlow** (Pan et al., Jul 2025, `arXiv:2507.07400`) | Agent Step Graph + `steps-to-execution` eviction priorities + background CPU->GPU KV prefetching | Outperforms backward-looking LRU on recurring agent workflows (extended on SGLang) |
| **Continuum** (Li et al., Nov 2025, `arXiv:2511.02230`, `vllm-continuum`) | Selective KV-Cache Time-to-Live (`TTL`) pinning across external tool calls + program-level FCFS | Models tool-pause durations to keep KV resident without deadlocks; avoids multi-turn prefill bubbles |
| **TOPAS** (Ni et al., Aug 2026, `arXiv:2608.25523`) | Workflow-aware prefix-state scheduler jointly optimizing prefix retention vs. batch concurrency + aging | Directly related to our Phase 4 cost model: unifies remaining workflow path, reuse value, and preemption cost inside SGLang |
| **CacheScout** (Zhang et al., `arXiv:2608.14624` / `arXiv:2605.27744`) | Policy-driven agent runtime layer learning online transition matrices for survival eviction & prefetching | Validates separating workflow-aware KV policies into a modular runtime layer above serving engines (aligned with our Phase 5 integration) |

---

## 4. Honest Positioning of `agent-infer`'s Contribution

We do **not** claim to have invented radix trees (SGLang), paged KV blocks (vLLM), stall-free chunked prefill (Sarathi-Serve), DAG-aware LLM scheduling (Parrot/Autellix), workflow eviction/TTL (KVFlow/Continuum/TOPAS/CacheScout), or single-flight coalescing.

Our concrete engineering and research goals—evaluated empirically in [EXP-06](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-06_inflight_prefix_coalescing.md)–[EXP-10](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-10_a40_cuda_validation_and_comparison.md) and classified in [NOVELTY_MATRIX.md](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/NOVELTY_MATRIX.md)—are:
1. **Stateful Online In-Flight Prefix Coalescing (`Reserved -> Computing -> Ready -> Failed/Evicted`)**: Dynamically attaching concurrent partial-prefix arrivals to a single leader under strict `CacheNamespaceKey` isolation, checkpointing KV blocks as the shared prefix completes, and handling leader cancellation/preemption failover.
2. **Hardware-Calibrated Cost-Aware Agent Scheduling**: Replacing uncalibrated heuristics with an interpretable latency/throughput cost model verified on real GPU backends rather than simulated delays alone.
3. **Engine-Agnostic Validation**: Demonstrating scheduling gains independently of Rust vs. Python control-plane overhead by integrating and benchmarking against an optimized production backend (Phase 5).
