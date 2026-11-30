# Autonomous Optimization Experiment Log

**Hardware**: Apple M3 Pro (11 CPU cores, 18 GB unified memory, macOS Darwin 27.2.0 `arm64`).  
**Baseline Commit**: `0da2aac` (`bench: isolate steady-state prepare_step and add sse/warm-metal metrics`, built on initial 9-crate commit `71a98b8`).  
**Verification Gate**: Every kept experiment passed `cargo test --workspace` with zero regressions before measurement.

---

## Summary of Iterations

| Exp | Commit | Target Crate | Hypothesis & Isolated Change | Measured Delta | Verdict |
|---|---|---|---|---|---|
| **01** | `00b74ed` | `inference-cache` | Replace `HashMap<u32, Box<RadixNode>>` + recursive tree scans with contiguous `Vec` arena + `FxHashMap` + parent backpointers + tracked `evictable_leaves` | `radix_cache/match_2k_prefix_64_branches`: `1.873 µs` -> **`1.802 µs`** (**-2.80%**, p=0.00; 40.4x faster than Python `72.83 µs`) | **KEEP** |
| **02a** | *(reverted)* | `inference-scheduler` | Preallocate 5 scratch buffers in `ContinuousBatchScheduler::new` + switch default queue to `SegQueue` + pre-score `waiting_ready` | `scheduler_prepare_step/1`: `1.184 µs` -> `1.578 µs` (**+30% regression**); `concurrent_c256`: `2.25 ms` -> `2.88 ms` (**+28% regression**) | **REVERT** |
| **02b** | `3d7559d` | `inference-scheduler` | Keep `parking_lot::Mutex<VecDeque>` as default (retaining `--lockfree-queue` opt-in), add O(1)-amortized `batch_cursor` + reused `scratch_output_map` in `commit_step` | `concurrent_c256` ZeroDelay: `2.25 ms` -> **`2.16 ms`** (**-4.0%**), TTFT P99 `1112 -> 1042 µs` (**-6.3%**), Sched P99 `229 -> 216 µs` (**-5.7%**) | **KEEP** |
| **03** | `82492e9` | `inference-scheduler` | Enable `enable_overlap_scheduling = true` by default with `recv_timeout(50 µs)` avoiding busy-spin + fix tight-KV watermark eviction deadlock | `overlap_scheduling` (C=64, ScaledLatency): `20.21 ms` -> **`17.79 ms`** (**-12.0% wall**, **+13.6% tok/s**, **-13.5% TTFT P99**) | **KEEP** |
| **04** | `0554f3a` | `inference-scheduler` | Insert completed prompt prefixes into `RadixCache` immediately after final prefill chunk + fix `running` index shift on preemption | `concurrent_c256` TTFT P99: `1042 -> 828 µs` (**-20.5%** vs Exp 02b, **-25.5%** vs baseline), PrefixHit `50.8% -> 87.5%`; `overlap_scheduling` wall: `17.79 -> 12.28 ms`; `predictive_retention_tight_kv` TTFT P50 `943 -> 819 µs` (**-13.1%**) | **KEEP** |
| **05** | `59e9487` | `inference-server` | Replace `serde_json::to_string` struct reflection in `format_chat_sse_chunk` with preallocated `String` + fast-path JSON escaping | `sse_framing/format_chat_sse_chunk`: `208.17 ns` -> **`57.51 ns`** (**-71.9%**, 3.62x faster, p=0.00) | **KEEP** |
| **06** | `1d01210` | `inference-scheduler` | In-flight prefix coalescing (`InFlightPrefixTracker`) with block-aligned leader attachment, mid-prefill radix checkpointing, deadline/starvation bypass, and leader failover | `high_prefix_sharing` / `parallel_subagents` PrefixHit: `0.0% -> 96.9%` (ZeroDelay); 10-trial ScaledLatency redundant prefill `2048 -> 0`, TTFT P50 `-28.5%` / `-25.0%`, Wall `-14.1%` / `-10.4%` vs `radix_cache` | **KEEP** |
| **07** | `e8f93a5` | `inference-scheduler` | Root-caused chunked-prefill TTFT regression (`budget / eligible_count` convoy); implemented decode-first sequential `ChunkedPrefillPolicy::Adaptive` | 10-trial ScaledLatency TTFT P50 vs `fixed_equal_split`: **-31.9%** (`mixed_prefill_decode`), **-43.1%** (`long_context_4096`), **-34.1%** (`concurrent_c64`) | **KEEP** |
| **08** | `ff7216c` | `inference-bench` | Fixed Python-vs-Rust CPU control-plane benchmark parity (matched full-step operations, matched P50/P95/P99/Mean across 10 trials ± 95% CI) | Rust P50 speedup: **8.2x–12.1x** on `full_sched_step_c1..c256` (**8.1x–11.9x** P99), **18.9x** on `radix_match_2k_64b`, **41.8x** on `sse_json_chunk` | **KEEP** |
| **09** | `973b428` | `inference-executor` | Downloaded & validated real HuggingFace `Qwen/Qwen3-0.6B` safetensors weights + `HfTokenizer` across 3 greedy prompts on CPU `F32` and Apple Metal `F16` | **70/70 (100.0%)** CPU vs Metal token match; Metal `1096.33 ± 19.91 tok/s` prefill (**6.38x** vs CPU `171.85`), `80.12 ± 1.03 tok/s` decode (**3.89x** vs CPU `20.60`) | **KEEP** |
| **10** | `5e6f688` | `inference-executor` / `inference-server` | Physical **NVIDIA A40 48 GB** validation (`Qwen3-0.6B/4B/8B BF16`, CUDA unit/coalescing tests, PyTorch eager ref, `vLLM 0.34.0`, `SGLang 0.5.9`, 5 ablations, Xeon parity) | Single-stream Candle `BF16` **4.29x/4.90x** (`0.6B`) and **1.10x/1.12x** (`8B`) faster than PyTorch eager; 100% (`0.6B`) cross-engine output parity; `sched P50 = 43 µs`. **Negative results**: `13x–75x` batched gap at `C=64` vs FlashAttention/FlashInfer+CUDAGraphs; uncovered 3-token BPE `<\|im_start\|>` root collision in `RadixCache` | **MEASURED** |
| **11** | `9ea498f` | `inference-cache` / `inference-metrics` / `inference-scheduler` | Phase 1: Fix `RadixCache` sub-block root collision (`block_size` hash + exact verification) & `split_node` pin/handle leak; add 6-way separated telemetry with deferred coalesced savings; re-run physical A40 `EXP-10` BPE suite | `Qwen3-8B`/`0.6B` physical BPE prefix reuse **`0 -> 129,840 / 129,856`** (**68.7%** prefill eliminated), **`0` redundant prefill** (down from `121,544`), `shared_prefix_burst_c16` wall **-41.1%** (`16.96s -> 9.99s`) & TTFT P99 **10.1x** (`9.55s -> 0.94s`), **5/5** greedy output match vs `EXP-10` | **KEEP** |
| **12** | `494a6d8` + `42da11f` | `inference-scheduler` / `inference-server` | Phase 2: Explicit `SharedPrefixState` (`Reserved`/`Computing`/`Ready`/`Failed`/`Evicted`), progress-aware stall guard, pin-leak-free cancel, `on_step_failed` + multi-chunk (`512`) coalescing ON/OFF & tight-KV (`512` blocks) A40 validation | `--max-prefill-tokens 512` Coalesce ON: **`92` coalesced reqs**, **`114,816` avoided tokens**, **`0` redundant prefill** (vs `4,944` OFF), **2.06x–2.17x lower burst TTFT P99**; `--kv-blocks 512`: `100%` completion under **`1,343` evictions / `6` preemptions** & `0` pin leaks | **KEEP** |
| **13** | `e7bc117`..`af909fd` | `inference-executor` | Phase 3a: Nsight (`nsys`) profile + `ncu` PMU probe (`ERR_NVGPUCTRPERM`), Stage 1 (`qkv_proj`/`gate_up_proj`, `disable_event_tracking()`, GPU `batched_argmax`), Stage 3 (`silu_and_mul`, `batched_rope_and_kv_write`, Split-K `paged_decode_splitk_kernel`, ragged `paged_prefill_varlen_kernel`), fixed `nvcc` 12.8 PTX `shmem` hoisting via `volatile` warp reduction | `8B C=64`: `41.6 -> 370.9 tok/s` (**8.92x**, `58.4s -> 6.55s`); `0.6B C=64`: `51.3 -> 1,258.0 tok/s` (**24.52x**, `34.7s -> 1.46s`); **8/8** CUDA & **6/6** `perf_regression` pass; **10/10** greedy match vs `vLLM`/`SGLang` | **KEEP** |
| **14** | `e7bc117`..`af909fd` | `inference-executor` / `inference-server` | Phase 3b: Bucketed CUDA Graph decode capture/replay (`7` buckets, `152` replays), FlashInfer header build probe (15 API errors documented), full Nsight before/after & head-to-head A40 benchmark vs `vLLM 0.34.0` & `SGLang 0.5.9` | `nsys`: kernel launches **-12.1x** (`1.68M -> 139k`), `cuEventCreate/Destroy` `2.71M -> 0`, DtoH **`29.1 GB -> 18 KB`**, KV copies `42.8% -> 12.8%`; `8B C=64` **8.95x** (`372.5 tok/s`, **1.41x** of `vLLM`), `0.6B C=64` **24.98x** (`1,281.6 tok/s`, `0.6B C=8` **1.56x faster** than `SGLang`); honest caveat on `mixed_prefill_decode` (`4.77s -> 7.09s`) | **KEEP** |

---

## Detailed Findings & Root-Cause Notes

### Exp 01: Arena-Allocated `RadixCache` (`00b74ed`)
- **Hypothesis**: Eliminating per-node `Box` heap allocations, SipHash overhead, and full-tree recursive traversals for `pin_branch`/`unpin_branch`/`evict_blocks` reduces lookup latency and tail jitter.
- **Measured Result**: Criterion `match_2k_prefix_64_branches` improved from `1.8730 µs` to `1.8022 µs` (40.4x faster than our Python 3.15 `PyRadixCache` baseline at `72.83 µs`).

### Exp 02a -> Exp 02b: Why `SegQueue` & Heavy Preallocation Regressed (`3d7559d`)
- **Empirical Surprise**: Switching `SubmissionQueue` default from `Mutex<VecDeque>` to `crossbeam_queue::SegQueue` and eagerly preallocating 5 `max_batch`-sized scratch collections inside `ContinuousBatchScheduler::new` **regressed** `scheduler_prepare_step/1` by +30% and `concurrent_c256` wall-time from `2.25 ms` to `2.88 ms`.
- **Root Cause**:
  1. `SegQueue` allocates 32-element heap blocks and executes atomic CAS operations per item; under single/few-producer Tokio submission bursts, `parking_lot::Mutex<VecDeque>` is an uncontended word-CAS over a contiguous ring buffer.
  2. Large struct fields bloated `ContinuousBatchScheduler` move/cache footprint on small batches.
- **Action**: Reverted Exp 02a (`use_lockfree_queue: false` default, while keeping `--lockfree-queue` CLI flag for multi-producer HTTP scaling) and isolated **only** the O(1)-amortized `batch_cursor` + reused `scratch_output_map` in `commit_step` (Exp 02b), cutting `concurrent_c256` TTFT P99 by 6.3%.

### Exp 03: Overlapped Execution & Tight-KV Watermark Deadlock Fix (`82492e9`)
- **Finding**: Under tight KV budgets (`kv_blocks = 320`), `prepare_step()` previously blocked `waiting_ready` admission whenever `pool.is_high_watermark()` was true, even when `running` was empty and unpinned `RadixCache` leaves were holding the blocks!
- **Fix**: Evict unpinned radix leaves down to `kv_high_watermark` before admission checks when `waiting_ready` is non-empty, and allow admission when `running.is_empty()`.
- **Measured Gain**: Overlapped execution (`ScaledLatency(50)`) reduced `Concurrent(64)` wall-time by 12.0% (`20.21 -> 17.79 ms`) and boosted throughput by +13.6%.

### Exp 04: Eager Post-Prefill Radix Insert & Preemption Safety (`0554f3a`)
- **Finding**: In the baseline `commit_step`, `insert_prefix` sat in the `else` branch of `if let Some(tok) = sampled`, which never ran on `is_final_prefill_chunk` because `ModelExecutor` always samples token 0 on the final prefill step. Thus prompts stayed invisible to `RadixCache` until all decode steps finished. Also discovered and fixed an index-shift bug in `ensure_free_blocks` when preempting `v_idx < r_idx` during tight-KV runs.
- **Measured Gain**: Moving `insert_prefix` immediately after `is_final_prefill` increased `concurrent_c256` prefix hit rate from `50.8% -> 87.5%` (`TTFT P99 1042 -> 828 µs`), cut `overlap_scheduling` C=64 wall-time to `12.28 ms` (`83,721 tok/s`), and improved `predictive_retention_tight_kv` TTFT P50 by 13.1%.

### Exp 05: Direct Preallocated SSE Chunk Framing (`59e9487`)
- **Measured Gain**: Bypassing `serde_json::to_string` struct serialization on the per-token SSE streaming path cut `format_chat_sse_chunk` latency from `208.17 ns` to `57.51 ns` (**3.62x faster**, `-71.9%`).

### Dedicated Research Experiment Reports (`EXP-06` .. `EXP-09`)
Each optimization and validation study has a standalone log with exact configurations, confidence intervals, and caveats:
- [EXP-06: In-Flight Prefix Coalescing & 5-Strategy Evaluation](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/experiments/EXP-06_inflight_prefix_coalescing.md)
- [EXP-07: Chunked Prefill Root-Cause Investigation & Adaptive Chunking](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/experiments/EXP-07_adaptive_chunked_prefill.md)
- [EXP-08: Corrected Apples-to-Apples Python vs Rust Control-Plane Parity](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/experiments/EXP-08_python_vs_rust_parity.md)
- [EXP-09: Pretrained Qwen/Qwen3-0.6B Validation on CPU & Apple Metal](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/experiments/EXP-09_qwen3_pretrained_validation.md)
- [EXP-10: Physical NVIDIA A40 CUDA Validation, Ablations & Comparison vs. vLLM & SGLang](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-10_a40_cuda_validation_and_comparison.md)
- [EXP-11: Collision-Safe Block-Keyed RadixCache, Honest 6-Way Telemetry & Physical NVIDIA A40 Re-Evaluation](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-11_radix_fix_and_honest_telemetry.md)
- [EXP-12: Explicit SharedPrefixState Lifecycle, Multi-Chunk Coalescing & Tight-KV Pressure on NVIDIA A40](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-12_leader_follower_lifecycle.md)
- [EXP-13: Nsight Profiling & Batched CUDA Kernel Execution on NVIDIA A40](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-13_nsight_profile_and_batched_cuda_kernels.md)
- [EXP-14: CUDA Graph Capture/Replay, FlashInfer Investigation & Head-to-Head Engine Comparison](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-14_cuda_graphs_and_engine_comparison.md)
- Literature synthesis prior to novelty claims: [LITERATURE_REVIEW.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/LITERATURE_REVIEW.md) and [NOVELTY_MATRIX.md](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/NOVELTY_MATRIX.md)
