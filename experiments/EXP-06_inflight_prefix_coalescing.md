# EXP-06: In-Flight Prefix Coalescing & 5-Strategy Evaluation

## Hypothesis
When concurrent requests or parallel subagents arrive simultaneously with identical system/context prefixes, standard post-completion prefix caching (`RadixCache`) misses because no leader has committed shared KV blocks to the radix tree before co-arriving peers enter prefill (`0.0%` hit rate when admission fills a single `token_budget`, or partial redundant prefill of early chunks across multiple leaders under chunked prefill). Introducing an **in-flight prefix coalescing** tracker (`InFlightPrefixTracker`) with block-aligned leader attachment, incremental mid-prefill radix checkpointing, dynamic cost/deadline/starvation bypass gates, and leader failover on cancellation/preemption will:
1. Reduce `redundant_prefill_tokens_total` across shared-prefix bursts to `0`.
2. Raise simultaneous-burst prefix hit rate from `0.0%` (legacy non-chunked) / `93.8%` (`ChunkedPrefillPolicy::Adaptive` without coalescing) to the theoretical single-leader ceiling `(N - 1) / N` (`96.9%` for `N = 32`, `98.4%` for `N = 64`).
3. Lower TTFT P50/P99 and total wall time on prefix-heavy agentic bursts without hurting cold-prefix or tight-deadline traffic.

## Implementation
- `crates/inference-scheduler/src/coalescing.rs`:
  - `InFlightPrefixTracker` keyed strictly by `CacheNamespaceKey` (`model_id`, `rope_config_hash`, `kv_dtype`, `adapter_id`, `tenant_id`).
  - `evaluate_attachment`: computes block-aligned longest common prefix (`shared_aligned`) against active prefill leaders; guards against already-completed prefixes (`leader_rem == 0`), starvation (`est_wait_steps > max_wait_steps`), late-arrival diminishing returns (`leader_rem > shared_tokens * benefit_ratio`), and tight SLAs (`deadline_slack_ms <= est_required_ms`).
  - `collect_satisfied_followers`: mid-prefill checkpoint release as soon as a leader finishes `shared_tokens`.
  - `on_leader_removed`: promotes the highest-priority waiting follower when a leader completes early, is canceled, or is preempted, rebinding remaining peers without duplicate work or leaked pins.
- `crates/inference-scheduler/src/scheduler.rs`:
  - Post-admission sweep attaches co-arriving burst followers even when the leader fills step 1's `token_budget`.
  - Temporary checkpoint pins (`temp_checkpoint_pins`) keep checkpointed radix leaf blocks safe against concurrent eviction until each woken follower runs `match_prefix`.
  - Enabled by default (`CoalesceConfig::default().enabled = true`).

## Unit Tests Verified (`crates/inference-scheduler/src/scheduler.rs`)
All 4 targeted coalescing tests pass (`cargo test -p inference-scheduler --lib`):
1. `burst_coalescing_eliminates_redundant_prefill_tokens`: 8 simultaneous 544-token requests -> `coalesced_requests_total == 7`, `prefix_cache_hits == 7`, `redundant_prefill_tokens_total == 0`, `prefix_cached_tokens_reused == 7 * 512`.
2. `tenant_isolation_blocks_cross_tenant_coalescing`: `"tenant-alpha"` and `"tenant-beta"` with identical tokens -> `coalesced_requests_total == 0`, `prefix_cache_hits == 0`.
3. `leader_cancellation_mid_prefill_promotes_follower_cleanly`: canceling leader after chunk 1 triggers `coalesce_leader_failovers_total == 1` and both remaining followers complete cleanly.
4. `tight_deadline_follower_bypasses_coalescing`: follower with `deadline_ms = Some(1)` increments `coalesce_bypassed_deadline_total == 1` and co-schedules immediately instead of waiting in `waiting_coalesced`.

## Simulation Setup (Simulated GPU Timing)
Note: The multi-trial latency metrics below come from the simulated executor (`SimulationTimingMode::ScaledLatency(50)` with `ModelPreset::Qwen3_8B`, `GpuProfile::H100_80GB`, `kv_blocks = 8192`, `max_prefill_tokens_per_step = 512`, `ChunkedPrefillPolicy::Adaptive`) rather than physical NVIDIA hardware. All 5 strategies ran `10` independent trials per workload (`t_0.975,9 = 2.262`):
- `fifo`: `enable_radix_cache=false`, `enable_agent_critical_path=false`, `coalesce.enabled=false`
- `radix_cache`: `enable_radix_cache=true`, `enable_agent_critical_path=false`, `coalesce.enabled=false`
- `critical_path`: `enable_radix_cache=true`, `enable_agent_critical_path=true`, `coalesce.enabled=false`
- `in_flight_coalescing`: `enable_radix_cache=true`, `enable_agent_critical_path=false`, `coalesce.enabled=true`, `promote_leader_by_fanout=false`
- `adaptive_cp_coalescing`: `enable_radix_cache=true`, `enable_agent_critical_path=true`, `coalesce.enabled=true`, `promote_leader_by_fanout=true`

Command: `cargo run --release -p inference-bench -- compare-strategies --trials 10`

## Measured Results (Mean ± 95% CI across 10 Trials, Simulated GPU)

| Workload | Strategy | Trials | Redundant Prefill Toks (95% CI) | Prefix Hit % (95% CI) | Token Hit % (95% CI) | TTFT P50 us (95% CI) | TTFT P99 us (95% CI) | TPOT P99 us (95% CI) | GPU Util % (95% CI) | Jain Fairness (95% CI) | Wall ms (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| high_prefix_sharing | fifo | 10 | 63488 ± 0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 30359 ± 409 | 58674 ± 544 | 461 ± 4 | 100.0 ± 0.0 | 0.838 ± 0.002 | 61.46 ± 0.53 |
| high_prefix_sharing | radix_cache | 10 | 2048 ± 0 | 93.8 ± 0.0 | 90.9 ± 0.0 | 4115 ± 90 | 5196 ± 91 | 360 ± 8 | 100.0 ± 0.0 | 0.996 ± 0.000 | 9.63 ± 0.15 |
| high_prefix_sharing | critical_path | 10 | 2048 ± 0 | 93.8 ± 0.0 | 90.9 ± 0.0 | 4086 ± 91 | 5204 ± 141 | 365 ± 8 | 100.0 ± 0.0 | 0.996 ± 0.000 | 9.71 ± 0.13 |
| high_prefix_sharing | in_flight_coalescing | 10 | 0 ± 0 | 96.9 ± 0.0 | 93.9 ± 0.0 | 2943 ± 106 | 3639 ± 112 | 340 ± 4 | 100.0 ± 0.0 | 0.998 ± 0.000 | 8.27 ± 0.14 |
| high_prefix_sharing | adaptive_cp_coalescing | 10 | 0 ± 0 | 96.9 ± 0.0 | 93.9 ± 0.0 | 3015 ± 68 | 3717 ± 69 | 340 ± 7 | 100.0 ± 0.0 | 0.998 ± 0.000 | 8.34 ± 0.11 |
| parallel_subagents | fifo | 10 | 31744 ± 0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 15536 ± 1722 | 29225 ± 2140 | 443 ± 76 | 100.0 ± 0.0 | 0.887 ± 0.007 | 32.18 ± 2.12 |
| parallel_subagents | radix_cache | 10 | 1024 ± 0 | 93.8 ± 0.0 | 85.7 ± 0.0 | 3331 ± 105 | 4328 ± 95 | 320 ± 4 | 100.0 ± 0.0 | 0.995 ± 0.000 | 8.17 ± 0.09 |
| parallel_subagents | critical_path | 10 | 1024 ± 0 | 93.8 ± 0.0 | 85.7 ± 0.0 | 3334 ± 76 | 4414 ± 72 | 326 ± 4 | 100.0 ± 0.0 | 0.995 ± 0.000 | 8.22 ± 0.07 |
| parallel_subagents | in_flight_coalescing | 10 | 0 ± 0 | 96.9 ± 0.0 | 88.6 ± 0.0 | 2499 ± 63 | 3479 ± 76 | 298 ± 4 | 100.0 ± 0.0 | 0.995 ± 0.000 | 7.32 ± 0.05 |
| parallel_subagents | adaptive_cp_coalescing | 10 | 0 ± 0 | 96.9 ± 0.0 | 88.6 ± 0.0 | 2545 ± 67 | 3514 ± 88 | 299 ± 7 | 100.0 ± 0.0 | 0.995 ± 0.000 | 7.37 ± 0.10 |
| coding_agent_discovery | fifo | 10 | 39936 ± 0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 20602 ± 173 | 43180 ± 420 | 419 ± 13 | 100.0 ± 0.0 | 0.860 ± 0.002 | 47.55 ± 0.38 |
| coding_agent_discovery | radix_cache | 10 | 1024 ± 0 | 95.0 ± 0.0 | 84.0 ± 0.0 | 6471 ± 95 | 17423 ± 147 | 335 ± 11 | 100.0 ± 0.0 | 0.897 ± 0.003 | 21.62 ± 0.14 |
| coding_agent_discovery | critical_path | 10 | 1024 ± 0 | 95.0 ± 0.0 | 84.0 ± 0.0 | 6498 ± 94 | 16916 ± 107 | 339 ± 9 | 100.0 ± 0.0 | 0.903 ± 0.002 | 21.03 ± 0.15 |
| coding_agent_discovery | in_flight_coalescing | 10 | 0 ± 0 | 97.5 ± 0.0 | 86.2 ± 0.0 | 6465 ± 141 | 17527 ± 167 | 389 ± 11 | 100.0 ± 0.0 | 0.889 ± 0.002 | 21.65 ± 0.18 |
| coding_agent_discovery | adaptive_cp_coalescing | 10 | 0 ± 0 | 97.5 ± 0.0 | 86.2 ± 0.0 | 6828 ± 459 | 17594 ± 632 | 374 ± 14 | 100.0 ± 0.0 | 0.900 ± 0.008 | 21.95 ± 0.93 |
| mixed_prefill_decode | fifo | 10 | 0 ± 0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 8329 ± 157 | 14766 ± 288 | 459 ± 8 | 100.0 ± 0.0 | 0.529 ± 0.000 | 25.14 ± 0.35 |
| mixed_prefill_decode | radix_cache | 10 | 0 ± 0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 8269 ± 215 | 14594 ± 230 | 452 ± 7 | 100.0 ± 0.0 | 0.529 ± 0.000 | 24.94 ± 0.32 |
| mixed_prefill_decode | critical_path | 10 | 0 ± 0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 8344 ± 134 | 14677 ± 213 | 450 ± 8 | 100.0 ± 0.0 | 0.529 ± 0.000 | 24.92 ± 0.20 |
| mixed_prefill_decode | in_flight_coalescing | 10 | 0 ± 0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 8234 ± 92 | 14409 ± 126 | 449 ± 7 | 100.0 ± 0.0 | 0.529 ± 0.000 | 24.71 ± 0.17 |
| mixed_prefill_decode | adaptive_cp_coalescing | 10 | 0 ± 0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 8076 ± 108 | 14184 ± 168 | 444 ± 13 | 100.0 ± 0.0 | 0.529 ± 0.000 | 24.52 ± 0.19 |
| concurrent_c64 | fifo | 10 | 16128 ± 0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 8261 ± 159 | 15405 ± 179 | 407 ± 8 | 100.0 ± 0.0 | 0.930 ± 0.002 | 18.53 ± 0.21 |
| concurrent_c64 | radix_cache | 10 | 256 ± 0 | 96.9 ± 0.0 | 77.5 ± 0.0 | 2266 ± 55 | 3562 ± 34 | 312 ± 2 | 100.0 ± 0.0 | 0.991 ± 0.000 | 7.33 ± 0.04 |
| concurrent_c64 | critical_path | 10 | 256 ± 0 | 96.9 ± 0.0 | 77.5 ± 0.0 | 2264 ± 77 | 3551 ± 76 | 313 ± 6 | 100.0 ± 0.0 | 0.991 ± 0.001 | 7.35 ± 0.08 |
| concurrent_c64 | in_flight_coalescing | 10 | 0 ± 0 | 98.4 ± 0.0 | 78.8 ± 0.0 | 1860 ± 85 | 3525 ± 118 | 318 ± 8 | 100.0 ± 0.0 | 0.991 ± 0.000 | 7.24 ± 0.13 |
| concurrent_c64 | adaptive_cp_coalescing | 10 | 0 ± 0 | 98.4 ± 0.0 | 78.8 ± 0.0 | 1854 ± 47 | 3502 ± 63 | 316 ± 5 | 100.0 ± 0.0 | 0.991 ± 0.000 | 7.26 ± 0.05 |

Zero-delay default-config run (`cargo run --release -p inference-bench -- in-process --overlap`):
- `high_prefix_sharing`: `0.0% -> 96.9%` prefix hit rate (`TTFT P50/P99 = 243/292 us`).
- `parallel_subagents`: `0.0% -> 96.9%` prefix hit rate (`TTFT P50/P99 = 243/304 us`).
- `coding_agent_discovery`: `97.5%` prefix hit rate.

## Analysis & Failure Modes / Trade-Offs
1. **Shared-prefix bursts (`high_prefix_sharing`, `parallel_subagents`, `concurrent_c64`)**:
   - Even with `Adaptive` chunked prefill already caching later suffixes, `radix_cache` still wastes `1,024–2,048` redundant prefill tokens in step 1 across co-arriving peers because no radix node exists before the first prefill completes.
   - `in_flight_coalescing` eliminates **100% of redundant prefix prefill tokens** (`2048 -> 0`, `1024 -> 0`, `256 -> 0`) and pushes prefix hit rates to the mathematical maximum (`96.9%` on 32 reqs, `98.4%` on 64 reqs).
   - TTFT P50/P99 drops by **28.5% / 30.0%** on `high_prefix_sharing` (`4115 -> 2943 us` / `5196 -> 3639 us`) and **25.0% / 19.6%** on `parallel_subagents` (`3331 -> 2499 us` / `4328 -> 3479 us`) vs `radix_cache`, with end-to-end wall time faster by **14.1%** and **10.4%** respectively.
2. **Heterogeneous DAGs (`coding_agent_discovery`)**:
   - Coalescing cuts the remaining `1024` redundant prefill tokens to `0` (`95.0% -> 97.5%`), while `critical_path` without coalescing achieves the shortest average makespan (`21.03 ± 0.15 ms` vs `21.95 ± 0.93 ms` and lower TPOT P99 `339 ± 9 us` vs `374 ± 14 us`), because waiting up to 1–2 steps for discovery peers slightly delays immediate downstream scheduling when the prefix has already been warmed by earlier stages.
3. **Cold/disjoint workloads (`mixed_prefill_decode`)**:
   - Overhead is negligible; `adaptive_cp_coalescing` matches or slightly improves upon `radix_cache` (`24.52 ± 0.19 ms` vs `24.94 ± 0.32 ms`) and `fifo` (`25.14 ± 0.35 ms`).
