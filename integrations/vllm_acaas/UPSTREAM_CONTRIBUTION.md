# Minimal Upstream vLLM Contribution Proposal: Pressure-Decayed KV Retention TTL

## Scope Boundary: Why `--scheduler-cls` Alone Is Not Enough for Retention
Through vLLM V1's `--scheduler-cls` plugin extension point (`vllm.v1.core.sched.async_scheduler.AsyncScheduler` in `vLLM 0.34.0`), **`AcaasV1Scheduler` achieves zero-fork integration** for:
- DAG / critical-path / cache-aware request ordering
- Cost-gated in-flight prefix coalescing
- Per-step TPOT-SLO `max_num_scheduled_tokens` narrowing
- Bounded starvation prevention & online step calibration

> [!IMPORTANT]
> **Live `vLLM 0.34.0` Plugin Requirement**: Custom `--scheduler-cls` plugins MUST subclass `AsyncScheduler` (not `Scheduler`) or `SchedulerConfig.get_scheduler_cls()` silently disables async output-token placeholders (~27–73% throughput regression measured in `EXP-16`), and must preserve `schedule(throttle_prefills=...)` and `finish_requests(...) -> list[Request]` return semantics.

However, **eviction ordering** of unpinned freed blocks lives inside `vllm.v1.core.block_pool.FreeKVCacheBlockQueue` (`popleft()` FIFO/LRU order). Without a minimal eviction priority hook on `FreeKVCacheBlockQueue`, a tool-calling agent session pausing `300–1000 ms` loses its prefix blocks to transient cold bursts even when KV utilization is comfortable (`< 65%`), OR (under naive Continuum-style unconditional pinning) pins blocks when KV pressure exceeds `88%` and induces preemptions.

## Minimal Upstream Diff (`~40` lines, `vllm_block_pool_ttl.diff`)
Instead of maintaining a large fork of vLLM, `vllm_block_pool_ttl.diff` proposes a minimal, strictly backward-compatible addition to `FreeKVCacheBlockQueue`:
1. Optional `retain_until_ts: float = 0.0` field on freed `KVCacheBlock` metadata (default `0.0` = zero overhead on standard FIFO/LRU workloads).
2. `FreeKVCacheBlockQueue.popleft_with_pressure_decay(kv_pressure: float)` skips blocks whose `retain_until_ts > now` **only while `kv_pressure < 0.85`** (re-inserting skipped blocks once, O(1) amortized; falling back immediately to head eviction when `kv_pressure >= 0.85` so paused sessions never cause OOM or preemption storms).
3. Exposed cleanly via `KVCacheManager.free_with_retention_ttl(request, ttl_ms)`.
