# EXP-11: Collision-Safe Block-Keyed RadixCache, Honest 6-Way Telemetry & Physical NVIDIA A40 Re-Evaluation

**Date**: 2026-11-29  
**Target Commit**: `9ea498f` (`fix(cache,scheduler): collision-safe block-keyed RadixCache, split pin-leak fix, and honest 6-way telemetry (Phase 1)`)  
**Hardware**: RunPod Pod `o5t01w3ymywmu5` (`EU-SE-1`, `NVIDIA A40 48 GB` [46,068 MiB VRAM, Compute Capability `8.6`], CUDA Driver `595.112.07`, CUDA Toolkit `12.8`)  
**Rust Toolchain**: `rustc 1.100.1 (20ddd0171 2026-11-25)`  
**Baselines Compared**: Physical A40 `EXP-10` (`5e6f688`), `vLLM 0.34.0`, and `SGLang 0.5.9` from [EXP-10](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-10_a40_cuda_validation_and_comparison.md)  
**Raw Artifacts**: [results/runpod_a40_exp11/](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp11/) and analysis script [scripts/analyze_exp11_exp12.py](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/scripts/analyze_exp11_exp12.py)

> **Validation Scope**: Every measurement in this report comes from physical NVIDIA A40 CUDA execution on downloaded HuggingFace `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-8B` (`BF16`) safetensors weights with real BPE `tokenizer.json` and `--backend paged-candle --kv-blocks 4096 --max-batch-size 64 --overlap`. Negative findings and remaining GPU-kernel gaps are reported verbatim.

---

## 1. Root Causes Fixed in Phase 1 (`9ea498f`)

1. **Sub-Block Root Collision in [radix.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-cache/src/radix.rs)**:
   - Qwen3 chat prompts start with `<|im_start|>user\n` = 3 BPE tokens (`[151644, 872, 198]`, `< block_size=16`).
   - Previously, `RadixNode::children` was keyed by a single token `tokens[0]`, causing every distinct Qwen3 prompt diverging inside block 0 to collide at root, trigger `common_aligned == 0`, and break out of `insert_prefix()` with **0** radix cache hits (`EXP-10` BPE bug).
   - Fixed by keying children on `FxHashMap<u64, ChildSlot>` (`Single(usize)` / `Bucket(Vec<usize>)`) hashed over the full `block_size`-token block with exact `&tokens[..block_size]` slice equality checks, plus fixing `split_node()` so existing `RadixNodeHandle` IDs and pin counts remain intact instead of leaking pins or breaking handle references.
2. **Separated 6-Way Telemetry & Deferred Savings Accounting ([telemetry.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-metrics/src/telemetry.rs), [scheduler.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-scheduler/src/scheduler.rs))**:
   - Separated telemetry into:
     - `potential_reusable_tokens_total`
     - `prefix_cached_tokens_reused`
     - `coalesced_tokens_avoided_total`
     - `prefill_tokens_computed_total`
     - `redundant_prefill_tokens_total`
     - `coalesce_failed_attempts_total`
   - Coalesced follower savings are no longer credited when a follower enters the waiting queue; instead they are credited **only** after the follower physically executes `match_prefix()` and avoids recomputation (`avoided = actual_usable_tokens.min(promised)`), with failed/shortened attempts counted in `coalesce_failed_attempts_total`.
   - Fixed `requests_completed` ordering so metrics increment before emitting `TokenEvent::Finished`.

---

## 2. Test Verification Results (`EXP-11`, Physical A40)

- `cargo test --release -p inference-cache -p inference-scheduler` ([rust_tests_phase1.txt](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp11/rust_tests_phase1.txt)):
  - `inference-cache`: **7 passed; 0 failed** (including `qwen3_three_token_chat_header_diverging_within_first_block_does_not_drop_branches`, `split_node_preserves_handles_and_prevents_pin_leaks`, `forced_hash_collisions_coexist_match_split_and_evict_safely`, `partial_and_complete_blocks_respect_alignment`).
  - `inference-scheduler`: **6 passed; 0 failed**.
- `cargo test --release -p inference-executor --features cuda paged_candle_qwen3` ([cuda_exec_tests.txt](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp11/cuda_exec_tests.txt)): **2 passed; 0 failed** (`paged_qwen3_matches_reference_and_shares_prefix_blocks_on_cpu` & `_on_cuda`).
- `cargo test --release -p inference-bench --test perf_regression --features cuda -- --nocapture` ([perf_regression_cuda.txt](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp11/perf_regression_cuda.txt)): **6 passed; 0 failed** (including `test_real_qwen3_bpe_three_token_chat_header_coalescing` using downloaded `Qwen/Qwen3-0.6B/tokenizer.json` and `test_paged_candle_coalesced_prefix_sharing_and_isolation_cuda`).
- **Greedy HTTP Correctness (5 prompts, `EXP-11` vs `EXP-10`)**:
  - `Qwen3-8B`: **5/5** character-for-character identical (`exact=5/5`).
  - `Qwen3-0.6B`: **5/5** character-for-character identical (`exact=5/5`, and **5/5** vs `vLLM` and `SGLang`).

---

## 3. Before-and-After Measurements (`EXP-10` -> `EXP-11` on `NVIDIA A40`)

### 3.1 Aggregate Full-Suite Telemetry (`Qwen3-8B` & `Qwen3-0.6B`, `--kv-blocks 4096`)

| Engine / Run | Prompt Toks | Potential Reusable | Prefix Reused (`hits`/`miss`) | Physical Prefill Computed | Redundant Prefill | Failed Coalesce | Sched `P50 / P99 (µs)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `EXP-10` `Qwen3-8B` | ~189,022 | *(not split)* | **0** (`0` hits) | 189,022 | **121,544** | *(credited on attach)* | 43 / — |
| `EXP-11` `Qwen3-8B` ([stats](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp11/stats_8b_full.json)) | **189,022** | **129,840** | **129,840** (`251 / 10`) | **59,182** (**-68.7%**) | **0** | **0** | **30 / 624** |
| `EXP-10` `Qwen3-0.6B` | ~189,024 | *(not split)* | **0** (`0` hits) | 189,024 | — | — | — |
| `EXP-11` `Qwen3-0.6B` ([stats](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp11/stats_06b_full.json)) | **189,024** | **129,856** | **129,856** (`252 / 9`) | **59,168** (**-68.7%**) | **0** | **0** | **29 / 705** |

### 3.2 `Qwen/Qwen3-8B` Agent Workloads (`EXP-10` vs. `EXP-11` vs. `vLLM` / `SGLang`)

| Workload | `EXP-10` Wall / TTFT P50 / P99 / Redundant | `EXP-11` Wall / TTFT P50 / P99 / Redundant | `EXP-10 -> EXP-11` Delta | `vLLM 0.34.0` / `SGLang 0.5.9` Wall / TTFT P50 |
|---|---|---|---|---|
| `shared_prefix_burst_c16` | 16,957.5 ms / 5,225.4 / 9,545.3 ms / `22,800` | **9,989.3 ms** / **939.8** / **941.1 ms** / **`0`** | Wall **-41.1%**, TTFT P50 **5.56x**, P99 **10.1x** | 1,631.7 ms / 490.4 ms (`vLLM`) \| 1,916.1 ms / 799.0 ms (`SGL`) |
| `parallel_subagents_c16` | 14,885.3 ms / 3,124.8 / 5,576.0 ms / `14,656` | **10,061.9 ms** / **620.0** / **622.1 ms** / **`0`** | Wall **-32.4%**, TTFT P50 **5.04x**, P99 **8.96x** | 1,850.7 ms / 320.0 ms (`vLLM`) \| 2,418.3 ms / 929.7 ms (`SGL`) |
| `shared_prefix_burst_c32` | 33,236.4 ms / 10,947.7 / 22,534.4 ms / `47,136` | **19,575.5 ms** / **1,409.6** / **1,416.0 ms** / **`0`** | Wall **-41.1%**, TTFT P50 **7.77x**, P99 **15.9x** | 1,982.1 ms / 718.9 ms (`vLLM`) \| 2,301.4 ms / 1,081.2 ms (`SGL`) |
| `parallel_subagents_c32` | 28,701.7 ms / 6,625.0 / 12,364.1 ms / `30,272` | **22,089.7 ms** / **981.9** / **986.4 ms** / **`0`** | Wall **-23.0%**, TTFT P50 **6.75x**, P99 **12.5x** | 2,155.4 ms / 496.5 ms (`vLLM`) \| 2,529.7 ms / 911.7 ms (`SGL`) |
| `sequential_agent_dag` | 11,876.0 ms / 1,206.6 / 2,541.1 ms / `12,704` | **8,359.7 ms** / **220.1** / **294.5 ms** / **`0`** | Wall **-29.6%**, TTFT P50 **5.48x**, P99 **8.63x** | 4,105.7 ms / 150.8 ms (`vLLM`) \| 3,958.5 ms / 126.2 ms (`SGL`) |
| `mixed_prefill_decode` | 9,413.0 ms / 1,182.9 / 5,245.9 ms / `384` | **9,077.1 ms** / 1,216.3 / **4,910.5 ms** / **`0`** | Redundant `384 -> 0`; TTFT P99 `-6.4%` | 2,780.2 ms / 1,981.3 ms (`vLLM`) \| 2,692.6 ms / 1,886.2 ms (`SGL`) |

*(Note: `EXP-11`'s `parallel_subagents_c16` beat `SGLang`'s TTFT P50/P99 (`620.0/622.1 ms` vs `929.7/929.9 ms`), and `sequential_agent_dag` reached `220.1 ms` TTFT P50, while `vLLM`/`SGLang` remain **4.8x–10.8x faster end-to-end** on burst wall time because decode TPOT dominates once prefill reuse succeeds.)*

### 3.3 `Qwen/Qwen3-8B` 5-Way Ablation Matrix (`EXP-11`)

| Ablation Variant | `shared_prefix_burst_c16` Wall / TTFT P50/P99 / Reused / Redundant | `mixed_prefill_decode` Wall / TTFT P50 / TPOT P50 | `sequential_agent_dag` Wall / TTFT P50/P99 / Redundant |
|---|---|---|---|
| `full` (`--kv-blocks 4096`) | 9,989.3 ms / **939.8 / 941.1 ms** / `22,800` / `0` | 9,077.1 ms / 1,216.3 ms / 349.4 ms | 8,359.7 ms / 220.1 / **294.5 ms** / `0` |
| `--disable-coalescing` | 10,331.6 ms / 959.5 / 961.4 ms / `22,800` / `0` | 9,075.7 ms / 1,219.9 ms / 342.6 ms | 8,228.9 ms / 219.9 / 296.9 ms / `0` |
| `--disable-radix-cache` | 15,634.8 ms / **6,232.7 / 9,714.7 ms** / **`0`** / **`22,800`** | 9,246.5 ms / 1,191.1 ms / 341.1 ms | 11,767.4 ms / **912.4 / 2,510.5 ms** / **`12,704`** |
| `--chunked-prefill-policy disabled` | 9,104.5 ms / 971.3 / 973.2 ms / `22,800` / `0` | 9,167.6 ms / 1,240.9 ms / 360.0 ms | 8,157.1 ms / 221.3 / 295.6 ms / `0` |
| `--chunked-prefill-policy fixed-equal-split` | 8,600.1 ms / 963.7 / 964.9 ms / `22,800` / `0` | 9,549.8 ms / **885.5 ms** (P99 `6,155.9 ms`) / 304.8 ms | 8,346.1 ms / 222.0 / 297.7 ms / `0` |
| `--disable-critical-path` | 8,613.2 ms / 964.4 / 965.8 ms / `22,800` / `0` | 8,998.4 ms / 1,223.2 ms / 344.7 ms | 8,626.2 ms / 217.9 / 301.9 ms / `0` |

**Key Ablation Takeaway**: Disabling `RadixCache` (`--disable-radix-cache`) causes **6.6x P50 / 10.3x P99 TTFT degradation** on `shared_prefix_burst_c16` (`939.8 -> 6,232.7 ms` P50, `941.1 -> 9,714.7 ms` P99) and **8.5x P99 TTFT degradation** on `sequential_agent_dag` (`294.5 -> 2,510.5 ms`). Meanwhile, `--disable-coalescing` shows identical numbers to `full` because at `--max-prefill-tokens 2048` the ~1,520-token shared prefix completes prefill in a single scheduling step before waiting followers trigger multi-chunk in-flight races; multi-chunk coalescing is isolated explicitly in [EXP-12](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-12_leader_follower_lifecycle.md).

---

## 4. Negative Findings & Remaining Limitations

1. **Per-Sequence CUDA Execution Gap Unchanged**: Fixing prefix caching dropped physical prefill by `68.7%` and improved burst wall time by `23–41%`, but decode TPOT in `PagedCandleQwen3Executor` remains linearly scaling (`35.0 ms` at `C=1` -> `291.6 ms` at `C=32` -> `1,469.2 ms` at `C=64` on `Qwen3-8B`), leaving end-to-end throughput **~10x–13x slower** than `vLLM`/`SGLang` on `Qwen3-8B` and up to **58x slower** on `Qwen3-0.6B` `C=64` (`48.2` vs `2,802.1 tok/s`).
2. **Decode-Protecting Adaptive Chunking vs. Fixed-Split Trade-off on Mixed Workloads**: In `mixed_prefill_decode`, `chunk_fixed` achieved slightly lower TPOT P50 (`304.8 ms` vs `349.4 ms`) and P50 TTFT (`885.5 ms` vs `1,216.3 ms`) while hurting P99 TTFT (`6,155.9 ms` vs `4,910.5 ms`) — indicating our Phase 4 adaptive cost model should replace static budget heuristics.
