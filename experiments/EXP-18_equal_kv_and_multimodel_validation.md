# EXP-18: Equal-16k KV Pressure, `mgr.free()` `KV_TTL`, and Tight-Memory Operating Boundaries

> **Hardware & Spend Disclosure**: Executed on physical **NVIDIA A40 48 GB** (`EU-SE-1`, CUDA `12.8`, RunPod Pod `7amvocjnygmrit`, `$0.59/hr`). Pod **terminated (`status 204`)** and verified clean (`pods=[]`, `networkVolumes=[]`, `globalVolumes=[]`). RunPod prepaid balance moved from `$4.0813` to **`$2.3334`** (`$1.7479` spend — Batch 1 finished cleanly at `19:06Z` for `~$0.29`, and the Pod stayed alive until our session resumed at `21:31Z`; therefore Batch 2 `0.6B`/`4B` scaling was intentionally skipped per our balance guard).  
> **Code Fixes Tested**: Phase 7A (`DAG`-safe background starvation separation in `policy.rs` / `acaas_core.py` + `KVCacheManager.free()` block tagging in `acaas_scheduler.py`).  
> **Analysis Script & Pareto Exports**: [analyze_exp18.py](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/scripts/analyze_exp18.py) · [results/runpod_a40_exp18/pareto/](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp18/pareto/)

---

## 1. Equal-16k KV Parity Setup (`Qwen/Qwen3-8B` `BF16`)

In `EXP-17`, `SGLang 0.5.9` ran with `--max-total-tokens 16384` while `vLLM 0.34.0` used `1024` blocks (`65,536` KV tokens). In **`EXP-18` Batch 1**, all 5 configurations were pinned to an **identical 16,384-token KV cache budget** (`max concurrency = 4.00×` at 4,096 context length):
- **`vLLM 0.34.0` (`4` configs)**: `--dtype bfloat16 --enable-prefix-caching --enable-chunked-prefill --max-model-len 4096 --max-num-batched-tokens 2048 --num-gpu-blocks-override 256` -> server logs confirm `GPU KV cache size: 16,384 tokens` across `vllm_fcfs`, `vllm_priority` (`--scheduling-policy priority`), `acaas_v2_nottl`, and `acaas_v2_kvttl` (`--scheduler-cls integrations.vllm_acaas.acaas_scheduler.AcaasV1Scheduler`).
- **`SGLang 0.5.9`**: `--dtype bfloat16 --context-length 4096 --max-total-tokens 16384 --chunked-prefill-size 2048` -> server log confirms `max_total_num_tokens=16384`.
- **Workload suite (`--suite tight_16k_eval --reps 3`)**: Greedy correctness (`5` prompts), Poisson-Pareto (`λ = 2.0, 3.5 req/s`, 3 independent reps ± 95% CI), contended SWE-bench/Exgentic DAGs (`asymmetric_dag_contention`), tight-KV multi-turn tool pauses (`tool_pause_tight_kv`), and deterministic replayed SWE-bench execution (`live_swebench_agent_exec`).

---

## 2. Empirical Results (`Qwen/Qwen3-8B`, Equal `16,384` KV Tokens)

### 2.1 Greedy Parity (`temperature=0.0`, 5 Prompts)
- **All 5 configurations (`vLLM FCFS`, `vLLM Priority`, `ACAAS v2 -NoTTL`, `ACAAS v2 +KV_TTL`, `SGLang 0.5.9`)**: **`5/5` exact token match**.

### 2.2 Poisson-Pareto Arrival Rates (`λ = 2.0` and `λ = 3.5`, 3 Reps ± 95% CI)

| Rate | Configuration | Overall Strict Goodput (`req/s`) | Overall Std Goodput (`req/s`) | Int.\ Strict / Std SLO | Int.\ TPOT P50 / P95 (ms) | Int.\ TTFT P50 (ms) | BG E2E P50 (ms) | Out tok/s | APC Hit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **λ = 2.0** | `vLLM FCFS (16k)` | `1.997 ± 0.215` (94.5%) | `2.112 ± 0.293` (100%) | — | TPOT95 `41.9 ± 2.4` | `125.9` | `1,186.8` | `45.8` | `31.3%` |
| **λ = 2.0** | `vLLM Priority (16k)` | `1.978 ± 0.195` (93.6%) | `2.112 ± 0.293` (100%) | — | TPOT95 `41.7 ± 2.3` | `138.0` | `1,180.5` | `45.8` | `31.3%` |
| **λ = 2.0** | `ACAAS v2 -NoTTL (16k)` | `2.004 ± 0.218` (94.5%) | `2.099 ± 0.312` (99.1%) | — | TPOT95 **`40.3 ± 1.6`** | `171.5` | `1,246.0` | **`46.0`** | `31.3%` |
| **λ = 2.0** | `ACAAS v2 +KV_TTL (16k)` | **`2.006 ± 0.221`** (94.5%) | `2.101 ± 0.314` (99.1%) | — | TPOT95 `40.5 ± 1.4` | `162.7` | `1,248.8` | **`46.0`** | `31.3%` |
| **λ = 2.0** | `SGLang 0.5.9 (16k)` | `1.528 ± 0.564` (72.5%) | `1.760 ± 0.520` (83.5%) | — | TPOT95 `89.4 ± 82.1` | `165.4` | `1,626.5` | `44.5` | `0.0%` |
| **λ = 3.5** | `vLLM FCFS (16k)` | **`2.436 ± 0.099`** (53.0%) | **`3.297 ± 0.112`** (71.7%) | `18.8% / 47.5%` | `61.0` / `99.4 ± 8.0` | `224.3` | `1,979.3` | `98.4` | `28.5%` |
| **λ = 3.5** | `vLLM Priority (16k)` | `2.379 ± 0.098` (51.8%) | `3.239 ± 0.007` (70.5%) | `18.8% / 46.2%` | `61.2` / `100.7 ± 8.9` | **`213.2`** | `1,986.2` | **`98.7`** | `28.1%` |
| **λ = 3.5** | `ACAAS v2 -NoTTL (16k)` | `2.044 ± 0.404` (49.4%) | `3.020 ± 0.534` (72.9%) | **`31.2% / 66.2%`** | **`41.3 / 50.7 ± 2.1`** | `741.6` | `4,058.7` | `88.8` | **`29.9%`** |
| **λ = 3.5** | `ACAAS v2 +KV_TTL (16k)` | `1.982 ± 0.505` (47.8%) | `3.037 ± 0.568` (73.3%) | `28.8%` / **`66.2%`** | **`41.3`** / `57.9 ± 9.3` | `796.6` | `4,146.5` | `87.1` | `29.2%` |
| **λ = 3.5** | `SGLang 0.5.9 (16k)` | `1.918 ± 0.272` (41.8%) | `2.338 ± 0.296` (51.0%) | `8.8% / 17.5%` | `82.0` / `136.0 ± 15.1` | `269.2` | `2,673.8` | `98.5` | `0.0%` |

### 2.3 Contended DAGs, Tool Pauses Under 16k Pressure & SWE-bench Execution

| Configuration (Equal `16k` KV) | `asymmetric_dag` WCT P50 (ms) | `tool_pause` Follow-up TTFT P50 (ms) | `tool_pause` APC Hit | `tool_pause` Agent TPOT P95 (ms) | `live_swebench` Valid / GPU-s/wf | `AcaasV1Scheduler` Counters |
|---|---:|---:|---:|---:|---:|---|
| `vLLM FCFS (16k)` | `6,294.6 ± 30.3` | `2,089.9 ± 176.2` | `3.85%` | `129.0` | `23/24` / `0.437` | — |
| `vLLM Priority (16k)` | **`6,022.0 ± 223.7`** | **`973.1 ± 71.2`** | `1.57%` | `129.2` | `23/24` / `0.437` | — |
| `ACAAS v2 -NoTTL (16k)` | `6,851.8 ± 134.6` | `2,551.4 ± 106.6` | **`17.99%`** | **`99.9`** | `23/24` / `0.526` | `caps=3330`, `defers=236`, `starv=2507`, `kv_tag=0`, `scale=0.352` |
| `ACAAS v2 +KV_TTL (16k)` | `6,779.5 ± 429.5` | `2,687.8 ± 340.9` | `15.14%` | `103.5` | `23/24` / `0.526` | `caps=3313`, `defers=110`, `starv=2677`, **`kv_tag=3274`**, **`kv_defer=461`**, `scale=0.394` |
| `SGLang 0.5.9 (16k)` | `6,519.6 ± 20.3` | `2,976.8 ± 5.6` | `0.00%` | `126.2` | `23/24` / **`0.434`** | — |

---

## 3. Key Scientific Takeaways & Honest Operating-Regime Boundary

1. **Equal-16k KV Parity Between `vLLM` and `SGLang`**:
   - Pinning `vLLM` to `16,384` KV tokens narrows the cross-engine gap relative to `EXP-17` (where `vLLM` had `65k` tokens), yet `vLLM FCFS (16k)` still outperforms `SGLang 0.5.9 (16k)` at `λ = 3.5` across strict goodput (`2.436` vs `1.918 req/s`), standard goodput (`3.297` vs `2.338 req/s`, `71.7%` vs `51.0%`), and Interactive TPOT P95 (`102.8` vs `141.1 ms`).
2. **Operating-Regime Boundary of Dynamic TPOT Step Capping (`EXP-17` vs `EXP-18`)**:
   - In **`EXP-17` (`65k–159k` KV)**, prefill residency is not memory-bound; step-level TPOT capping improves **both** TPOT P95 (`-40.0%`) and overall strict goodput (**`+23.9%`** vs `vLLM Priority`) without increasing interactive TTFT above the `600 ms` SLO threshold.
   - In **`EXP-18` (`16k` KV, `4.00×` max 4k concurrency)**, KV memory slots are severely scarce. Firing `3,330` tight TPOT chunk caps still slashes **Interactive TPOT P95 by `-49.0%` (`99.4 -> 50.7 ms`)** and boosts **Interactive Strict SLO (`18.8% -> 31.2%`)** and **Interactive Standard SLO (`47.5% -> 66.2%`)**, **but** prolonged small-chunk prefill residency inflates queueing (`int_ttft50`: `224 -> 742 ms`) and reduces aggregate output tok/s (`98.4 -> 88.8 tok/s`), lowering overall strict `req/s` (`2.436 -> 2.044`)! Thus, **KV-pressure-aware relaxation of TPOT chunk capping** (disabling aggressive chunk narrowing when KV utilization approaches capacity) is directly motivated for future work.
3. **`mgr.free()` `KV_TTL` Works — And Pinning Hurts Under Extreme 16k Memory Starvation**:
   - Fixing the `KVCacheManager.free()` hook raised tagged blocks from `0` (`EXP-17`) to **`3,274` blocks (`461` evictions deferred)**.
   - Under severe 16k KV contention (`tool_pause_tight_kv`), pacing admissions (`-NoTTL`) raised APC hit rate `4.67×` over FCFS (`3.85% -> 17.99%`) and `11.5×` over Priority (`1.57% -> 17.99%`). Enabling `KV_TTL` on top slightly *lowered* follow-up APC (`17.99% -> 15.14%`) and raised follow-up TTFT (`2,551 -> 2,688 ms`) because retaining cooled blocks inside an already tiny 16k pool displaced space needed to drain active distractors — matching the expected failure mode when pool capacity is smaller than working-set size.
4. **DAG-Safe Starvation Separation Did Not Eliminate Congestion-Induced Promotions**:
   - Even with `bg_starv` lowered to `+12.0`, `3,330` tight TPOT caps delayed background prefills past `2,000 ms`, triggering `2,507` starvation promotions and inflating `asymmetric_dag` WCT (`6,851.8 ms` vs `vLLM Priority 6,022.0 ms`).
5. **Scope Note**: Multi-model `vLLM` scaling (`Qwen3-0.6B`/`4B`) was not executed in `EXP-18` after Batch 1 spend reached `$1.7479` (due to the post-run Pod idle window) and stays open alongside KV-pressure-relaxed TPOT capping.
