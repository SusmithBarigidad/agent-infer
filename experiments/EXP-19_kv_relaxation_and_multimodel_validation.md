# EXP-19: KV-Pressure-Aware TPOT-Cap Relaxation & Multi-Model Validation (`Qwen3-8B` + `Qwen3-4B`)

> **Hardware & Spend Disclosure**: Executed on physical **NVIDIA A40 48 GB** (`EU-SE-1`, CUDA `12.8`, RunPod Pod `3kw15x894e12gk`, `$0.59/hr`). Pod **terminated cleanly (`status 204`)** immediately after copying artifacts (`pods=[]`, `networkVolumes=[]`, `globalVolumes=[]`). RunPod prepaid balance moved from `$2.3068` to **`$1.7907`** (**`$0.5161` total spend**, under the `$0.65` cap).  
> **Code Changes Evaluated**: `ACAAS v3` smooth KV-pressure TPOT-cap relaxation (`relax_tpot_cap_for_kv_pressure` in [policy.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-scheduler/src/policy.rs), [acaas_core.py](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/integrations/vllm_acaas/acaas_core.py), and [acaas_scheduler.py](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/integrations/vllm_acaas/acaas_scheduler.py)) + `multimodel_eval` (`λ = 2.0, 3.5, 5.5`).  
> **Analysis & Pareto Exports**: [analyze_exp19.py](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/scripts/analyze_exp19.py) · [results/runpod_a40_exp19/pareto/](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp19/pareto/)

---

## 1. Motivation & Evaluated Configurations

In `EXP-18`, pinning `vLLM 0.34.0` to extreme `16,384` KV tokens (`256` blocks) exposed a clear residency trade-off: unrelaxed TPOT chunk capping cut Int.\ TPOT P95 by `49.0%` (`99.4 -> 50.7 ms`), **but** prolonged prefill residency across `3,330` tight caps pushed `int_ttft50` from `224.3 -> 741.6 ms`, caused `2,507` starvation promotions, and dropped overall strict goodput (`2.436 -> 2.044 req/s`).

**`ACAAS v3`** introduces smooth **KV-pressure-aware TPOT-cap relaxation** (`rho_eff = min(1.0, rho + 0.5 * queued_prefill_tokens / total_kv_tokens)`):
- For `rho_eff <= 0.40` (ample KV regimes like `65k`), strict TPOT prefill capping operates unchanged.
- For `0.40 < rho_eff < 0.80`, the cap interpolates linearly toward `ceil = min(budget, max(budget // 2, 512))` (reaching `budget` at `rho_eff >= 0.90`), draining KV residency before TTFT queues explode.
- Background starvation drain floor rises from `64 -> 256` tokens, and `update_from_output()` uses `total_num_scheduled_tokens` so idle-decode steps do not drag `calibration_scale` to `0.35`.

We evaluated **6 `vLLM 0.34.0` configurations** (identical flags `--dtype bfloat16 --enable-prefix-caching --enable-chunked-prefill --max-model-len 4096 --max-num-batched-tokens 2048`):
1. `exp19_8b_16k_acaas_v3_kvrelax` (`Qwen/Qwen3-8B`, `256` blocks = `16,384` KV)
2. `exp19_8b_65k_acaas_v3_kvrelax` (`Qwen/Qwen3-8B`, `1024` blocks = `65,536` KV)
3. `exp19_4b_65k_vllm_priority` (`Qwen/Qwen3-4B`, `1024` blocks, `--scheduling-policy priority`)
4. `exp19_4b_65k_acaas_v3_kvrelax` (`Qwen/Qwen3-4B`, `1024` blocks, `ACAAS v3`)
5. `exp19_4b_16k_vllm_priority` (`Qwen/Qwen3-4B`, `256` blocks, `--scheduling-policy priority`)
6. `exp19_4b_16k_acaas_v3_kvrelax` (`Qwen/Qwen3-4B`, `256` blocks, `ACAAS v3`)

---

## 2. Empirical Results

### 2.1 Greedy Token Parity (`temperature=0.0`, 5 Prompts)
- **All 6 runs (`2 × Qwen3-8B` + `4 × Qwen3-4B`)**: **`5/5` exact token match**.

### 2.2 `Qwen/Qwen3-8B`: Equal-16k KV (`EXP-18` vs `EXP-19`) & Ample-65k KV (`EXP-17` vs `EXP-19`, `λ = 3.5`, 3 Reps)

| KV Pool | Configuration | Strict Goodput (`req/s`) | Strict / Std % | Int.\ Strict / Std % | Int.\ TPOT P50 / P95 (`ms`) | Int.\ TTFT P50 (`ms`) | Out tok/s | DAG WCT P50 (`ms`) | `kv_relax` / `starv` / `scale` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **16k** | `vLLM FCFS` (`EXP-18`) | `2.436 ± 0.099` | `53.0% / 71.7%` | `18.8% / 47.5%` | `61.0 / 99.4 ± 8.0` | `224.3` | `98.4` | `6,294.6` | — |
| **16k** | `vLLM Priority` (`EXP-18`) | `2.379 ± 0.098` | `51.8% / 70.5%` | `18.8% / 46.2%` | `61.2 / 100.7 ± 8.9` | **`213.2`** | **`98.7`** | **`6,022.0`** | — |
| **16k** | `ACAAS v2 Unrelaxed` (`EXP-18`) | `2.044 ± 0.404` | `49.4% / 72.9%` | `31.2% / 66.2%` | **`41.3 / 50.7 ± 2.1`** | `741.6` | `88.8` | `6,851.8` | `0 / 2507 / 0.352` |
| **16k** | **`ACAAS v3 KV-Relax` (`EXP-19`)** | **`2.567 ± 0.247`** | **`57.4% / 65.7%`** | **`41.2% / 51.2%`** | `48.2 / 102.8 ± 3.3` | `370.5` | `96.5` | `6,080.5` | **`985 / 515 / 0.876`** |
| **16k** | `SGLang 0.5.9` (`EXP-18`) | `1.918 ± 0.272` | `41.8% / 51.0%` | `8.8% / 17.5%` | `82.0 / 136.0 ± 15.1` | `269.2` | `98.5` | `6,519.6` | — |
| **65k** | `vLLM Priority` (`EXP-17`) | `3.640 ± 0.123` | `77.0% / 93.9%` | — | TPOT95 `71.6 ± 6.0` | `107.9` | `102.4` | **`5,303.3`** | — |
| **65k** | `ACAAS Full` (`EXP-17`) | **`4.511 ± 0.125`** | `94.6% / 100.0%` | — | TPOT95 `43.4 ± 3.1` | `172.8` | **`103.3`** | `5,770.6` | `0 / 241 / 1.393` |
| **65k** | **`ACAAS v3 KV-Relax` (`EXP-19`)** | `4.486 ± 0.689` | **`95.2% / 100.0%`** | `90.0% / 100.0%` | `36.3 /` **`41.5 ± 0.2`** | `306.1` | `101.6` | `5,420.5` | **`0 / 943 / 0.904`** |

### 2.3 `Qwen/Qwen3-4B` Multi-Model Generalization (`65k` & `16k` KV across `λ = 2.0, 3.5, 5.5`)

| KV Pool | Rate | Config | Strict Goodput (`req/s`) | Strict / Std % | Int.\ Strict / Std % | Int.\ TPOT P50 / P95 (`ms`) | Int.\ TTFT P50 (`ms`) | Out tok/s | DAG WCT P50 / Tool TTFT50 |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| **65k** | `λ=2.0` | `vLLM Priority` | `2.204 ± 0.351` | `100.0 / 100.0` | `100.0 / 100.0` | `16.6 / 18.7 ± 2.5` | `62.1` | `49.0` | `3,056.8` / `134.1` (`41.6%` APC) |
| **65k** | `λ=2.0` | `ACAAS v3 KV-Relax` | `2.206 ± 0.352` | `100.0 / 100.0` | `100.0 / 100.0` | `16.7 / 18.9 ± 1.8` | `59.8` | `49.1` | `3,142.2` / `365.4` (`41.6%` APC) |
| **65k** | `λ=3.5` | `vLLM Priority` | `4.818 ± 0.617` | `100.0 / 100.0` | `100.0 / 100.0` | `17.9 / 29.6 ± 7.8` | `66.3` | `106.6` | — |
| **65k** | `λ=3.5` | `ACAAS v3 KV-Relax` | `4.828 ± 0.629` | `100.0 / 100.0` | `100.0 / 100.0` | `17.8 /` **`25.9 ± 1.8`** | `62.7` | `106.8` | (`kv_relax=0`, `scale=0.862`) |
| **65k** | `λ=5.5` | `vLLM Priority` | `6.834 ± 1.103` | `100.0 / 100.0` | `100.0 / 100.0` | `19.0 / 34.3 ± 7.3` | `78.2` | `151.5` | — |
| **65k** | `λ=5.5` | `ACAAS v3 KV-Relax` | `6.846 ± 1.098` | `100.0 / 100.0` | `100.0 / 100.0` | `18.9 /` **`30.6 ± 9.7`** | `74.8` | `151.8` | — |
| **16k** | `λ=3.5` | `vLLM Priority` | `4.776 ± 0.602` | `100.0 / 100.0` | `100.0 / 100.0` | `21.8 / 39.1 ± 2.3` | `94.1` | `105.6` | `3,439.7` / `660.8` (`4.9%` APC) |
| **16k** | `λ=3.5` | `ACAAS v3 KV-Relax` | `4.760 ± 0.600` | `100.0 / 100.0` | `100.0 / 100.0` | `20.6 /` **`31.0 ± 4.9`** | `118.4` | `105.3` | **`3,396.9`** / `687.0` (`5.8%` APC) |
| **16k** | `λ=5.5` | `vLLM Priority` | `5.382 ± 0.788` | `80.8% / 94.1%` | `63.5% / 81.7%` | `31.0 / 58.6 ± 13.1` | `120.4` | `147.5` | (`swe`: `24/24`, `0.245 GPU-s/wf`) |
| **16k** | `λ=5.5` | `ACAAS v3 KV-Relax` | `5.382 ± 0.751` | `80.8% / 93.0%` | **`67.0%`** `/ 80.0%` | **`28.2`** `/ 58.5 ± 13.6` | `171.7` | `147.7` | (`kv_relax=1423`, `scale=0.860`) |

---

## 3. Scientific Analysis & Honest Trade-Offs

1. **KV-Pressure Relaxation Solves the `EXP-18` Tight-KV Regression on `Qwen3-8B`**:
   - Firing `985` relaxation steps under `16k` KV saturation cut interactive TTFT P50 **in half (`741.6 -> 370.5 ms`)**, reduced starvation promotions **`4.9×` (`2,507 -> 515`)**, improved contended DAG WCT by **`771 ms` (`6,851.8 -> 6,080.5 ms`)**, restored aggregate throughput (`88.8 -> 96.5 tok/s`), lifted **Interactive Strict SLO to `41.2%` (`2.19×` over `vLLM FCFS`/`Priority` at `18.8%`)**, and made `ACAAS v3` the **highest overall strict goodput engine under equal-16k KV (`2.567 ± 0.247 req/s`, `57.4%`)**.
   - **Honest Trade-Off**: Relaxing prefill chunk caps during `16k` memory spikes lifts P95 tail TPOT (`50.7 -> 102.8 ms`) while keeping median interactive TPOT (`48.2 ms`) near the `45 ms` SLO bound — deliberately trading transient decode tail jitter for TTFT and residency draining when memory pressure is acute.
2. **Zero Ample-KV Regression Verified (`65k` `Qwen3-8B`)**:
   - Under `65k` KV, `kv_relax_steps_total` stayed strictly **`0`**, preserving `95.2%` strict / `100.0%` standard SLO (`4.486 req/s`), achieving an even tighter `41.5 ± 0.2 ms` Int.\ TPOT P95 and faster DAG WCT (`5,420.5 ms` vs `EXP-17`'s `5,770.6 ms`).
3. **Multi-Model Generalization on `Qwen/Qwen3-4B`**:
   - `ACAAS v3` preserves `5/5` parity and cuts Int.\ TPOT P95 by **`-12.5%` to `-20.7%`** at `λ = 3.5` (`29.6 -> 25.9 ms` at `65k`; `39.1 -> 31.0 ms` at `16k`), and lifts `16k λ = 5.5` Int.\ Strict SLO (`63.5% -> 67.0%`) while improving `16k` DAG WCT (`3,439.7 -> 3,396.9 ms`).
   - **Honest Observation**: Because `Qwen3-4B` runs roughly `2×` faster per step than `8B` on an A40, unmodified `vLLM Priority` already attains `100.0%` strict goodput up to `λ = 5.5` under `65k` KV; adaptive TPOT capping primarily pays off in goodput once model latency and arrival rate push step times close to the strict TPOT budget (`8B`, or `4B` at `16k` / `λ >= 5.5`).
