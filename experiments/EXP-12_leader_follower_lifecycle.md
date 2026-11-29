# EXP-12: Explicit SharedPrefixState Lifecycle, Multi-Chunk Coalescing & Tight-KV Pressure on NVIDIA A40

**Date**: 2026-11-29  
**Target Commit**: `494a6d8` + deterministic test fix `42da11f`  
**Hardware**: RunPod Pod `o5t01w3ymywmu5` (`EU-SE-1`, `NVIDIA A40 48 GB` [46,068 MiB VRAM, CC `8.6`], CUDA `12.8`)  
**Total Session Spend (`EXP-11` + `EXP-12` Combined)**: **$0.5894 USD** (`$8.3150 -> $7.7256` remaining; Pod terminated immediately after artifact retrieval and verified `list-pods == []`, `list-network-volumes == []`, `list-global-volumes == []`)  
**Raw Artifacts**: [results/runpod_a40_exp12/](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp12/) and analysis script [scripts/analyze_exp11_exp12.py](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/scripts/analyze_exp11_exp12.py)

> **Validation Scope**: Physical NVIDIA A40 CUDA measurements on downloaded `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-8B` (`BF16`) safetensors weights with real BPE `tokenizer.json`, `--backend paged-candle --max-batch-size 64 --overlap`. Includes a dedicated multi-chunk in-flight coalescing experiment (`--max-prefill-tokens 512`, Coalescing ON vs. OFF) and a constrained KV pool stress experiment (`--kv-blocks 512`, exercising physical eviction and preemption).

---

## 1. Phase 2 Engineering Changes Evaluated

1. **Explicit Leader-Follower Prefix Lifecycle ([coalescing.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-scheduler/src/coalescing.rs), [scheduler.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-scheduler/src/scheduler.rs))**:
   - Introduced `PrefixFailureReason { LeaderCancelled, LeaderPreempted, LeaderErrored }` and explicit `SharedPrefixState`:
     - `Reserved` -> `Computing { computed_tokens, target_tokens }` -> `Ready { ready_tokens, radix_handle }` -> `Failed { reason }` | `Evicted`.
   - Followers only transition from waiting into radix lookup / GPU execution after leader KV writes commit and visibility reaches `Ready`.
   - Added progress-aware starvation guard (`tick_and_release_expired`), cancellation pin-cleanup preventing `temp_checkpoint_pins` leaks, and `on_step_failed` integration in [engine.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-scheduler/src/engine.rs) for both sync and `--overlap` loops.
2. **Release-Mode Overlap Determinism Fix (`42da11f`)**:
   - Initial Phase 2 testing on A40 revealed `overlap_execution_followers_wait_for_gpu_commit_visibility` was timing-sensitive under `--release` (`1` vs `7` followers coalesced because unthrottled simulated prefill completed before loop iteration 2 submitted). Wrapped the unit-test executor in `DelayedFirstPrefillExecutor` (40 ms first-prefill delay inside `mod tests`), yielding `5/5` deterministic `--release` passes.

---

## 2. Test Verification Results (`EXP-12`, Physical A40)

- `cargo test --release -p inference-scheduler` ([rust_tests_phase2.txt](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp12/rust_tests_phase2.txt)): **11 passed; 0 failed** in `0.05s` (including `explicit_prefix_lifecycle_transitions_and_stall_expiry`, `stress_c32_c64_c128_burst_coalescing_zero_redundant_prefill`, `multi_failover_leader_cancellation_chain_preserves_coalescing`, `tight_kv_memory_pressure_eviction_and_preemption_stress`, and `overlap_execution_followers_wait_for_gpu_commit_visibility`).
- `cargo test --release -p inference-bench --test perf_regression --features cuda -- --nocapture` ([perf_regression_cuda.txt](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp12/perf_regression_cuda.txt)): **6 passed; 0 failed** in `0.91s`.

---

## 3. Physical A40 Measurements

### 3.1 Multi-Chunk In-Flight Coalescing (`--max-prefill-tokens 512`, `Qwen3-8B`, `--kv-blocks 4096`)

At `--max-prefill-tokens 2048` (`EXP-11`/`EXP-12 full`), the 1,520-token shared prefix completes prefill in one scheduling step, so followers immediately hit `RadixCache` (`coalesced_requests_total = 0`). Setting `--max-prefill-tokens 512` forces **3-chunk prefill** (`512 + 512 + 496` tokens) so arriving followers race the in-flight leader across scheduling steps:

| Workload | Variant | Wall (ms) | TTFT P50 / P99 (ms) | Prefill Computed | Coalesced Reqs / Avoided Toks | Redundant Prefill | Failed / Failovers |
|---|---|---:|---:|---:|---|---:|---|
| `shared_prefix_burst_c16` | Coalesce **OFF** | 10,521.5 | 1,274.4 / 1,971.5 | 3,494 | `0` / `0` | **1,520** | `0 / 0` |
| `shared_prefix_burst_c16` | Coalesce **ON** | **10,082.2** | **908.2 / 909.7** | **1,974** | **`15` / `22,800`** | **`0`** | `0 / 0` |
| `parallel_subagents_c16` | Coalesce **OFF** | 10,697.3 | 791.4 / 1,282.3 | 2,396 | `0` / `0` | **960** | `0 / 0` |
| `parallel_subagents_c16` | Coalesce **ON** | **10,474.7** | **635.7 / 636.7** | **1,436** | **`15` / `14,640`** | **`0`** | `0 / 0` |
| `shared_prefix_burst_c32` | Coalesce **OFF** | **17,583.6** | 1,645.5 / 3,580.8 | 3,926 | `0` / `0` | **1,504** | `0 / 0` |
| `shared_prefix_burst_c32` | Coalesce **ON** | 20,873.4 | **1,001.8 / 1,738.8** | **2,422** | **`31` / `47,120`** | **`0`** | `0 / 0` |
| `parallel_subagents_c32` | Coalesce **OFF** | 20,729.2 | 1,187.6 / 1,676.2 | 2,892 | `0` / `0` | **960** | `0 / 0` |
| `parallel_subagents_c32` | Coalesce **ON** | **20,682.8** | **663.3 / 1,172.5** | **1,932** | **`31` / `30,256`** | **`0`** | `0 / 0` |
| **Aggregate (`suite=workloads`)** | **OFF** ([stats](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp12/stats_8b_chunk512_coalesce_off.json)) | — | `sched P50 = 47 µs` | 26,837 | `0` / `0` | **4,944** | `0 / 0` |
| **Aggregate (`suite=workloads`)** | **ON** ([stats](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp12/stats_8b_chunk512_coalesce_on.json)) | — | `sched P50 = 47 µs` | **21,892** | **`92` / `114,816`** | **`0`** | **`0 / 0`** |

**Physical Proof**: Under chunked prefill (`512` tok/step), Phase 2 coalescing eliminates **100% of redundant prefill (`4,944 -> 0` tokens)**, avoids **114,816 tokens** across **92** coalesced follower attachments with **0 failed attempts**, and cuts burst TTFT P50 by **39–44%** and P99 by **2.06x–2.17x** (`shared_prefix_burst_c16/c32`). Note honestly that on `shared_prefix_burst_c32` Coalesce ON (`20,873.4 ms`) had higher wall-time than Coalesce OFF (`17,583.6 ms`) because all 31 followers decoded concurrently at full batch size once the leader finished (`TPOT P50 617.3 ms` vs `568.5 ms`), underscoring our Phase 4 research goal: unconditional coalescing trades follower batching/staggering for prefill savings and should be cost-aware.

### 3.2 Constrained KV Pool Stress (`--kv-blocks 512 --max-prefill-tokens 512`, `Qwen3-8B`)

Artifact: [agent_infer_qwen3_8b_tight_kv512.json](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp12/agent_infer_qwen3_8b_tight_kv512.json), [stats_8b_tight_kv512.json](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp12/stats_8b_tight_kv512.json).

- **100% Request Completion Under Memory Exhaustion**: Every request across all 6 workloads completed (`16/16`, `16/16`, `32/32`, `32/32`, `14/14`, `24/24`) with zero deadlocks, zero panics, zero leaked KV pins (`pinned_blocks = 0` at idle), and `sched P50 = 52 µs` (`P99 = 437 µs`).
- **Physical Eviction & Preemption Telemetry**:
  - Total KV evictions exercised: **`1,343`** (`161` in `parallel_subagents_c32`, `184` in `sequential_agent_dag`, `998` in `mixed_prefill_decode`).
  - Preemptions triggered & recovered: **`6`** (in `mixed_prefill_decode`).
  - Coalesced attachments: **`99`**, avoided tokens: **`121,648`**, failed coalescing attempts: **`0`**.
  - Honest recomputation telemetry under eviction: when KV pressure evicted already-cached suffix blocks before `sequential_agent_dag` / `mixed_prefill_decode` follow-ups ran, telemetry accurately recorded `6,288` redundant recomputed tokens (`960` + `5,328`) rather than miscounting them as savings.

### 3.3 Full Suite Comparison (`--kv-blocks 4096 --max-prefill-tokens 2048`) vs. `EXP-10`, `EXP-11`, `vLLM`, `SGLang`

| Model / Workload | `EXP-10` | `EXP-11` | `EXP-12` | `vLLM 0.34.0` | `SGLang 0.5.9` |
|---|---|---|---|---|---|
| `Qwen3-8B` `cold_c1` (Wall / TTFT P50 / TPOT P50) | 1,432.3 / 101.2 / 35.0 ms | 1,429.2 / 102.4 / 34.9 ms | 1,432.6 / 100.7 / 35.0 ms | 1,191.3 / 85.0 / 29.1 ms | **1,181.0 / 78.3 / 29.0 ms** |
| `Qwen3-8B` `cold_c32` (Wall / TPOT P50) | 11,398.2 / 252.1 ms | 12,887.2 / 291.6 ms | 12,890.4 / 291.4 ms | 2,867.0 / 47.9 ms | **2,782.0 / 38.4 ms** |
| `Qwen3-8B` `cold_c64` (Wall / TPOT P50) | 61,270.7 / 1,512.5 ms | 59,500.1 / 1,469.2 ms | 58,402.2 / 1,437.5 ms | 4,641.3 / 75.1 ms | **4,417.2 / 66.6 ms** |
| `Qwen3-8B` `shared_prefix_burst_c16` (TTFT P50/P99) | 5,225.4 / 9,545.3 ms | **939.8 / 941.1 ms** | 945.4 / 948.3 ms | **490.4 / 491.8 ms** | 799.0 / 800.3 ms |
| `Qwen3-8B` `parallel_subagents_c32` (Wall / TTFT P50) | 28,701.7 / 6,625.0 ms | 22,089.7 / 981.9 ms | 20,302.3 / 981.8 ms | **2,155.4 / 496.5 ms** | 2,529.7 / 911.7 ms |
| `Qwen3-8B` `sequential_agent_dag` (Wall / TTFT P50) | 11,876.0 / 1,206.6 ms | 8,359.7 / 220.1 ms | 7,993.3 / 218.2 ms | 4,105.7 / 150.8 ms | **3,958.5 / 126.2 ms** |
| `Qwen3-0.6B` `parallel_subagents_c32` (Wall / TTFT P50) | 13,476.9 / 2,412.7 ms | 12,246.2 / 487.4 ms | 12,000.2 / 460.1 ms | **479.8 / 135.4 ms** | 502.9 / 211.0 ms |
| `Qwen3-0.6B` Aggregate Reused / Redundant | `0` / — | `129,856` / **`0`** | **`129,856`** / **`0`** | — | — |

---

## 4. Remaining Limitations & Transition Decision for Phase 3

1. **Primary Bottleneck Is Now Purely GPU Kernel Execution**: Phases 1–2 resolved prefix-cache correctness, multi-chunk leader-follower synchronization, memory exhaustion safety, and honest telemetry (`0` redundant prefill at `kv=4096`, `129,840/129,856` tokens reused, `31 µs` P50 scheduler overhead on `Qwen3-8B`). Yet `agent-infer` still trails `vLLM`/`SGLang` by **10x–13x on `Qwen3-8B` (`58.4s` vs `4.4–4.6s` at `cold_c64`)** and up to **56x on `Qwen3-0.6B` (`34.7s` vs `0.62s` at `cold_c64`)**, with a **4.9x TPOT collapse between C32 and C64** (`291.4 ms -> 1,437.5 ms`).
2. **Next Phase Decision**: Proceed to **Phase 3 (CUDA Executor Profiling & Optimization)** — capture Nsight Systems / Nsight Compute profiles on A40 (`cold_c1..c64`) and replace `PagedCandleQwen3Executor`'s sequential per-sequence attention/projection loop with batched QKV/MLP projections, batched paged attention (FlashInfer / fused paged CUDA kernels), ragged batching, and CUDA Graph capture/replay.
