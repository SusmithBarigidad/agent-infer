# SGLang Integration Design (`ACAAS`)

Following our Phase 5 strategy ("start with one full internal backend integration (`vLLM V1`) and pair it with a concrete design + zero-fork proxy support for SGLang"), this document specifies both external and internal SGLang integration paths.

## 1. Zero-Fork External Integration (Available Today)
Using `inference-server --backend proxy --upstream-engine sglang --upstream-url http://127.0.0.1:30000`, `agent-infer` sits transparently in front of an **unmodified SGLang HTTP/OpenAI server**:
- Co-arrival simultaneous bursts (which SGLang Issue `#48963` cannot dedup across same-batch prefills before `process_batch_result_prefill` commits to `RadixCache`) are coalesced at the Rust gateway via **Leader-First Dispatch** (`coalesced_requests_total`), emitting Leader `0`'s Token 0 before releasing Followers `1..N` to hit SGLang's warmed RadixCache.
- Downstream agent DAG dependencies, critical-path priority, interactive TPOT deferral, and starvation promotion operate orthogonally without modifying SGLang.

## 2. Internal SGLang `SchedulePolicy` Integration Blueprint (`schedule_policy.py`)
Inside `python/sglang/srt/managers/schedule_policy.py` and `radix_cache.py`:
1. **`PolicyFactor` Extension**: Register `"acaas"` alongside `"lpm"`, `"fcfs"`, and `"dfs-weight"` in `SchedulePolicy._determine_policy_fn()`.
2. **In-Batch Prefix Coalescing Gate (`_get_acaas_priority`)**:
   - Inspect running prefill batches (`running_batch.reqs`) before admitting `waiting_queue` items whose shared prefix aligns with an active leader (`shared_aligned >= 128`).
   - Evaluate `AcaasDecisionEngine.evaluate_coalesce(...)` (reusing `integrations/vllm_acaas/acaas_core.py`) using SGLang `tree_cache.evictable_size_` / `token_to_kv_pool.available_size()` instead of SGLang's static `IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD = 32` heuristic.
3. **TPOT-SLO Chunk Pacing**: Override `SchedulePolicy.calc_priority()` return / `chunked_prefill_size` per step via `cost_model.max_prefill_tokens_for_tpot_budget(...)`.
4. **KV-Pressure-Decayed Radix Eviction (`radix_cache.py`)**: Add `retain_until` decay inside `TreeNode` eviction heap comparisons (`evict(num_tokens)`) gated cleanly when `pool_utilization >= 0.85`.
