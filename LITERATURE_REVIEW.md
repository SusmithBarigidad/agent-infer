# Literature Review & Prior-Art Positioning

Before claiming novelty for any mechanism in `agent-infer`, we review existing research and production inference engines across prefix caching, chunked prefill, shared-prefix batching, and agentic DAG scheduling.

---

## 1. Prefix Caching & Tree-Structured KV Reuse

| System / Paper | Core Mechanism | Strengths | Gap Under Simultaneous Bursts & Agent DAGs |
|---|---|---|---|
| **vLLM V1 Automatic Prefix Caching** (`vllm/v1/core/block_pool.py`, `kv_cache_manager.py`, rev `87d2ad0`) | Content-hashed fixed-size physical KV blocks (`BlockHashToBlockMap`) + doubly-linked LRU `FreeKVCacheBlockQueue` | Zero-copy block-level deduplication across completed blocks; low memory fragmentation | Hash hits occur only *after* a prior request writes and caches a full block; simultaneous arrivals duplicate prefill compute |
| **SGLang RadixAttention & LPM** (Zheng et al., NeurIPS 2024; `radix_cache.py`, `lpm_opportunity.py`, `schedule_policy.py`, rev `ee36913`) | Compressed radix trie over token IDs with `extra_key` / `cache_salt` isolation and Longest Prefix Match (`LPM`) scheduling + `competition_opportunity` working-set check | Fine-grained tree splitting, multi-turn & few-shot reuse, namespace isolation | `LPM` prioritizes requests matching *already-cached* prefixes; when a burst arrives on a cold prefix, peers still enter prefill concurrently unless explicitly coalesced or paced |
| **Hydragen** (Juravsky et al., 2024) & **FlashInfer Cascade Attention** (`cascade.cuh`, rev `4f3c43cf`) | Decomposes attention over a shared prefix `P` and divergent suffixes `S_i`, computing `Q K_P^T` via batched matmul/shared KV reads and merging log-sum-exp states | Eliminates redundant KV memory reads during *attention* across shared prefixes | Operates at the attention-kernel level once prefix KV exists; does not coordinate admission/scheduling of uncached concurrent arrivals |
| **KVShare** (2025) | Semantic-aware multi-tenant KV cache reuse and deviation-bounded sharing | Improves multi-tenant cache hit rate under memory pressure | Focuses on cross-tenant *approximate/semantic* sharing; `agent-infer` enforces *exact* token+tenant+model+adapter+RoPE isolation |

---

## 2. Chunked Prefill & Latency-Throughput Tradeoffs

| System / Paper | Core Mechanism | Key Lesson for `agent-infer` |
|---|---|---|
| **Sarathi-Serve** (Agrawal et al., OSDI 2024) & **vLLM V1 Chunked Prefill** (`scheduler.py:798-808`) | Stall-free scheduling: packs ongoing decodes first, then fills remaining token budget with chunked prefill tokens from the *head* prefill request | Equal-splitting a fixed step budget across *N* waiting prefills (`budget / N`) creates a processor-sharing convoy that delays *every* request's TTFT. Sequential head-first chunking scaled by decode load protects both decode ITL and head-of-line TTFT |

---

## 3. Agentic DAG Scheduling & Multi-Turn Retention

| System / Paper | Core Mechanism | Relationship to `agent-infer` |
|---|---|---|
| **Parrot** (Lin et al., OSDI 2024) | *Semantic Variables* expose application-level data-flow DAGs to the cluster serving engine | Pioneered exposing agent DAGs to LLM serving; `agent-infer` exposes optional REST/HTTP metadata (`dependency_ids`, `parent_request_id`, `deadline_ms`, `expected_followup`) compatible with standard OpenAI clients |
| **Autellix** (Luo et al., 2025) | Program-level scheduling (`PLAS` / `ATLAS`) tracking cumulative service across multi-step agent programs | Demonstrated that program/critical-path scheduling beats request-level FCFS on agent makespan; `agent-infer` adapts critical-path DP + deadline slack into an in-process Rust scheduler |
| **Continuum** (2025) | Selective KV pinning / TTL across tool-execution pauses in multi-turn agents | Motivated `agent-infer`'s `predictive_retention_bonus` protecting parent prefixes while dependent subagents or follow-ups are pending |
| **Single-Flight / Request Coalescing** (Distributed systems & serving gateways) | Collapses identical in-flight cache-miss requests onto a single leader computation | Classic gateway pattern for *identical full outputs*; `agent-infer` applies coalescing at the **shared block-aligned KV-prefix level** (`InFlightPrefixTracker`) so requests with *different* suffixes or sampling parameters still share prefill work |

---

## 4. Honest Positioning of `agent-infer`'s Contribution

We do **not** claim to have invented radix trees (SGLang), paged KV blocks (vLLM), stall-free chunked prefill (Sarathi-Serve), DAG-aware LLM scheduling (Parrot/Autellix), or single-flight coalescing.

Our specific systems contribution in this codebase is the **integration and empirical evaluation in a zero-Python Rust runtime** of:
1. **In-flight prefix coalescing with mid-prefill radix checkpointing and dynamic cost-benefit gating**: Detects shared block-aligned prefixes among co-arriving and in-flight requests within strict `CacheNamespaceKey` isolation, gates admission using a leader-progress vs. remaining-work cost model + deadline slack guard, checkpoints shared KV blocks into `RadixCache` immediately as the leader crosses `shared_len` (without waiting for the leader's full prompt or decode phase to finish), and handles leader cancellation/preemption via deterministic follower promotion.
2. **Adaptive sequential prefill chunking**: Replaces our earlier `budget / eligible_count` equal-split convoy bug with decode-first scheduling and load-scaled sequential prefill chunking.
3. **Adaptive Critical-Path + Prefix Coalescing**: Elects coalescing leaders by critical-path urgency and boosts leader priority proportional to waiting follower fan-out so unblocking shared prefixes accelerates entire agent subtrees.
