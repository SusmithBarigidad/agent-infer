# EXP-15: Phase 4 Adaptive Cost-Aware Agent Scheduling (ACAAS)

**Date**: 2026-11-29  
**Commit Baseline (prior)**: `21d34a0` (Phases 0–3 complete)  
**Hardware / Environment Boundary**:
- **Primary Evaluation (`EXP-15` Parts A–D)**: Deterministic `VirtualClock` discrete-event simulator (`GpuProfile::A40_48GB_CALIBRATED`) calibrated via OLS against our physical NVIDIA A40 (48 GB, `BF16`, Stage-4 CUDA graphs) measurements from [EXP-14](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/experiments/EXP-14_cuda_graphs_and_engine_comparison.md). **RunPod GPU spend during Phase 4: `$0.00`** (balance preserved at `$6.9250` for Phase 5/6).
- **Local Real-Tensor Validation (`EXP-15` Part E)**: Physical CPU (`arm64` Apple M3 Pro) `PagedCandleQwen3Executor` (`TinyTest` deterministic weights) running through `ContinuousBatchScheduler` end-to-end.
- **Raw Data & Analysis**: [results/exp15_acaas/](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/results/exp15_acaas/) · [analyze_exp15.py](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/scripts/analyze_exp15.py) · [phase4.rs](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/crates/inference-bench/src/phase4.rs)

---

## 1. Architecture & Mathematical Formulation (`ACAAS`)

To avoid coupling the Phase 4 scheduler to Rust-specific tensor execution (preparing cleanly for **Phase 5** vLLM / SGLang integration), all cost modeling and decision logic reside in two pure-data modules:
- [cost_model.rs](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/crates/inference-scheduler/src/cost_model.rs) (`HardwareCostModel`)
- [policy.rs](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/crates/inference-scheduler/src/policy.rs) (`SchedulingPolicy`, `SchedulingAction`, `AcaasConfig`, `AcaasDecisionEngine`)

### 1.1 Hardware Latency Model & Online Calibration
Using physical NVIDIA A40 `EXP-14` Stage-4 pure-decode and prefill slopes (`s = calibration_scale` initialized to `1.0`, adapted online via bounded EWMA `alpha = 0.12`, clamped `[0.35, 3.0]` over non-zero steps):

$$\hat{t}_{\text{prefill}}(T, \rho) = s \cdot \left(t_{\text{pref\_base}} + c_{\text{tok}} \cdot T \cdot (1 + \alpha_{\text{occ}} \cdot \rho)\right)$$

$$\hat{t}_{\text{decode}}(B, \bar{L}_{\text{kv}}) = s \cdot \left(t_{\text{dec\_base}} + c_{\text{seq}} \cdot B + c_{\text{kv}} \cdot B \cdot \bar{L}_{\text{kv}}\right)$$

where calibrated A40 `Qwen3-8B` (`BF16`) parameters are `t_pref_base = 12,800 µs`, `c_tok = 190.0 µs/tok`, `alpha_occ = 0.05`, `t_dec_base = 29,500 µs`, `c_seq = 320.0 µs/seq`, `c_kv = 0.52 µs/kv_tok` (and for `Qwen3-0.6B`: `4,500 / 42.0 / 0.05 / 4,400 / 150.0 / 0.22`).

Inverting the mixed prefill+decode equation yields the TPOT-safe prefill budget for active decodes carrying minimum TPOT SLO $\text{SLO}_{\text{tpot}}$:

$$T_{\text{cap}} = \left\lfloor \frac{\gamma_{\text{slo}} \cdot \text{SLO}_{\text{tpot}} - \hat{t}_{\text{decode}}(B, \bar{L}_{\text{kv}})}{s \cdot c_{\text{tok}} \cdot (1 + \alpha_{\text{occ}} \cdot \rho)} \right\rfloor$$

### 1.2 Six Dynamic Scheduling Actions & Ten Signals
`AcaasDecisionEngine` consumes `RequestObservation`, `ActiveLeaderObservation`, and `SystemObservation` (encoding shared prefix length, estimated prefill compute savings, expected leader wait time, GPU batch occupancy, KV-cache memory pressure, DAG remaining critical path & descendant count, tool-execution gap, request age, and per-request TTFT/TPOT SLOs) to select among six explicit actions:
1. **`RunIndependent`**: immediate independent admission (when no beneficial leader exists or wave congestion / SLO risk outweighs savings).
2. **`CoalesceInFlight`**: attaches follower to leader iff net latency utility $U_{\text{coalesce}} > \text{margin}$ AND KV pressure $< 0.90$ AND age $< 2000\text{ ms}$:
   - Accounts for **single-GPU prefill pipe saturation** (`queued_prefill + uncached >= 256` tokens serializes independent execution behind the leader), **decode-wave congestion** (`N * c_seq * w_wave * steps * (0.5 + kv_pressure)`), **lost GPU batching parallelism**, and **TTFT SLO breach risk**.
3. **`CacheAwareBatch`**: prioritizes warm `RadixCache` matches weighted by $(1 + \text{kv\_pressure})$.
4. **`CriticalPathPrioritize`**: boosts downstream DAG bottlenecks and high-fanout leaders.
5. **`DeferAdmission`**: temporarily holds non-urgent, zero-critical-path cold prefills when active decode TPOT SLO headroom is zero or KV pressure $\ge 0.82$, strictly bounded by `max_defer_ms = 350 ms` and hard starvation escape `max_wait_before_promote_ms = 2000 ms`.
6. **`PredictiveKvRetain`**: converts `expected_tool_pause_ms` (or inferred per-session inter-turn gap) plus DAG descendant weight into `RadixCache` retention bonus ticks with **smooth KV-pressure decay** (`1.0` at KV $\le 65\%$, linear decay to `0.0` at KV $\ge 88\%$), avoiding Continuum-style pinning storms under tight KV budgets.

Standard OpenAI requests without `agent_metadata` or `X-*` headers (`has_agent_hints() == false`) bypass all DAG logic and smoothly receive cache affinity, starvation-safe aging, and cost-gated coalescing.

---

## 2. Simulator Calibration Verification Against Physical NVIDIA A40 (`EXP-14`)

> All actual physical columns below come verbatim from [exp14_8b_cuda_graphs_full.json](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/results/runpod_a40_exp14/exp14_8b_cuda_graphs_full.json) and [exp14_06b_cuda_graphs_full.json](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/results/runpod_a40_exp14/exp14_06b_cuda_graphs_full.json).

**Overall Calibration MAPE (`16` workloads across `Qwen3-8B` + `Qwen3-0.6B`)**:
- **TPOT P50 MAPE**: **`17.88%`** (`0.0%–11.2%` across all 10 `cold_c1..c64` regimes)
- **Wall Time MAPE**: **`18.14%`** (`1.1%–11.1%` across all 10 `cold_c1..c64` regimes)
- **TTFT P50 MAPE**: **`25.05%`**

| Model | Workload | Actual TPOT P50 | Sim TPOT P50 | TPOT Err | Actual Wall | Sim Wall | Wall Err |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-8B` | `cold_c1` | 30.7 ms | 30.0 ms | 2.1% | 1,253.2 ms | 1,213.7 ms | 3.2% |
| `Qwen3-8B` | `cold_c8` | 34.8 ms | 36.0 ms | 3.3% | 1,849.9 ms | 1,802.0 ms | 2.6% |
| `Qwen3-8B` | `cold_c16` | 41.0 ms | 42.0 ms | 2.4% | 2,499.4 ms | 2,455.1 ms | 1.8% |
| `Qwen3-8B` | `cold_c32` | 64.3 ms | 64.2 ms | 0.1% | 3,859.0 ms | 3,796.7 ms | 1.6% |
| `Qwen3-8B` | `cold_c64` | 99.2 ms | 99.2 ms | 0.0% | 6,526.5 ms | 6,424.5 ms | 1.6% |
| `Qwen3-8B` | `shared_prefix_burst_c16` | 63.7 ms | 47.6 ms | 25.3% | 2,852.2 ms | 1,986.4 ms | 30.4% |
| `Qwen3-8B` | `shared_prefix_burst_c32` | 98.5 ms | 65.7 ms | 33.3% | 4,463.7 ms | 2,803.6 ms | 37.2% |
| `Qwen3-8B` | `mixed_prefill_decode` | 293.4 ms | 94.5 ms | 67.8% | 7,094.2 ms | 3,943.8 ms | 44.4% |
| `Qwen3-0.6B` | `cold_c1` | 4.4 ms | 4.6 ms | 5.2% | 139.2 ms | 142.8 ms | 2.6% |
| `Qwen3-0.6B` | `cold_c8` | 6.7 ms | 7.0 ms | 3.8% | 319.4 ms | 283.8 ms | 11.1% |
| `Qwen3-0.6B` | `cold_c16` | 8.3 ms | 9.3 ms | 11.2% | 492.8 ms | 457.1 ms | 7.3% |
| `Qwen3-0.6B` | `cold_c32` | 15.9 ms | 16.7 ms | 5.0% | 819.9 ms | 796.1 ms | 2.9% |
| `Qwen3-0.6B` | `cold_c64` | 29.0 ms | 28.7 ms | 1.0% | 1,458.3 ms | 1,442.6 ms | 1.1% |
| `Qwen3-0.6B` | `shared_prefix_burst_c16` | 17.5 ms | 12.3 ms | 29.9% | 850.9 ms | 419.6 ms | 50.7% |
| `Qwen3-0.6B` | `shared_prefix_burst_c32` | 32.2 ms | 20.2 ms | 37.4% | 1,307.7 ms | 598.0 ms | 54.3% |
| `Qwen3-0.6B` | `mixed_prefill_decode` | 48.5 ms | 20.3 ms | 58.2% | 1,359.3 ms | 848.6 ms | 37.6% |

**Calibration Limitation Diagnosed Transparently**:
The cold-concurrency curve fits physical A40 hardware within **`0.0%–3.3%` on `8B`** (`Wall <= 3.2%`), proving exact decode/batch slope calibration. On `shared_prefix_burst_c16/c32` and `mixed_prefill_decode`, however, physical A40 runs exhibited `+25%` to `+68%` higher TPOT due to residual Stage-4 CUDA Graph instantiation pauses (`mixed_prefill_decode` in `EXP-14` regressed `4.77s -> 7.09s` due to graph capture!) and `index_select + repeat_kv` attention overhead at `~1,500`-token shared context lengths. Consequently, **all comparative scheduler gains in Section 3 are interpreted strictly within this calibrated simulator and must be re-validated on a physical GPU in Phase 5/6.**

---

## 3. Held-Out Evaluation Suite (5 Seeds ± 95% CI, 7 Policies × 7 Unseen Workloads)

To prevent overfitting, `AcaasConfig` defaults were set only with physical intuitions and inspected on 4 separate tuning workloads (`tune_shared_burst_sweep`, `tune_coding_dag_simple`, `tune_tool_pause_basic`, `tune_mixed_slo_basic`), then **frozen before evaluating 7 unseen held-out workloads × 5 seeds**.

### 3.1 Held-Out Comparison Table (`Qwen3-8B` A40-Calibrated, 5 Seeds)

| Workload | Policy | WCT P50 (ms) | WCT P95 (ms) | TTFT P50 | TPOT P95 | SLO % | Tok/s | Prefill Tok | Evict | Jain | MaxWait |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `eval_staggered_fanout` | `fifo` | 4456.6 ± 100 | 5560.6 ± 24 | 2258.1 | 301.8 | 0.0% | 116.3 | 23,762 | 0 | 0.967 | 3624.2 |
| | `lpm` | 2069.8 ± 752 | 2445.1 ± 1021 | 472.1 | 119.2 | 36.2% | 196.6 | 10,245 | 0 | 0.932 | 1049.5 |
| | `unconditional_coalescing` | **989.0 ± 35** | **1041.2 ± 33** | 276.0 | 50.8 | **100.0%** | 219.3 | **5,458** | 0 | **0.994** | 417.7 |
| | `critical_path_only` / `topas` | 2062.0 ± 743 | 2394.6 ± 1000 | 526.9 | 115.6 | 38.6% | 195.8 | 10,245 | 0 | 0.940 | 940.7 |
| | `continuum_ttl` | 2069.8 ± 752 | 2445.1 ± 1021 | 472.1 | 119.2 | 36.2% | 196.6 | 10,245 | 0 | 0.932 | 1049.5 |
| | **`acaas`** | **989.0 ± 35** | **1041.2 ± 33** | **273.2** | **50.4** | **100.0%** | **219.7** | **5,458** | 0 | 0.993 | **417.6** |
| `eval_mixed_slo_contention` | All 6 baselines | 2808.3 ± 0 | **2972.6 ± 0** | **215.4** | **124.4** | 37.5% | **95.9** | 11,136 | 0 | **0.979** | **1958.2** |
| | **`acaas`** | **1579.5 ± 0** | 3216.7 ± 0 | 444.8 | 151.5 | **93.8%** | 79.8 | 11,136 | 0 | 0.856 | 2977.5 |
| `eval_tight_kv_eviction_storm` | `fifo` | 3157.7 ± 0 | 3236.5 ± 0 | 691.7 | 104.8 | 46.7% | **107.9** | 11,360 | 0 | **0.951** | **1264.0** |
| *(300 KV blocks)* | `lpm` | **2422.7 ± 112** | 3385.5 ± 42 | 640.3 | 104.8 | 66.7% | 107.3 | 10,848 | 407 | 0.897 | 1676.2 |
| | `continuum_ttl` | 3079.9 ± 0 | 3323.5 ± 0 | 720.6 | 104.8 | 60.0% | 105.3 | 11,360 | 432 | 0.927 | 1551.7 |
| | `topas_workflow` | 2896.9 ± 0 | 3160.8 ± 0 | **423.1** | 104.8 | 56.7% | 102.7 | 11,360 | 443 | 0.868 | 2506.8 |
| | **`acaas`** | 2534.2 ± 34 | **3023.4 ± 34** | **423.1** | 104.8 | **74.0%** | 105.8 | **10,656** | **383** | 0.857 | 2403.2 |
| `eval_asymmetric_agent_dags` | `fifo` | 6544.7 ± 0 | 7088.2 ± 0 | 2031.4 | 70.4 | 28.6% | 75.6 | 15,744 | 0 | 0.778 | 5735.4 |
| *(batch=6, budget=512)* | `lpm` / `continuum` | 4466.6 ± 0 | 4859.2 ± 0 | **1330.5** | **43.4** | 28.6% | 110.3 | 4,992 | 0 | 0.818 | 3523.9 |
| | `unconditional_coalescing` | 4622.4 ± 0 | 4652.6 ± 0 | 1380.8 | 48.5 | 21.4% | 115.2 | 4,992 | 0 | **0.855** | **3078.0** |
| | `critical_path` / `topas` | **4205.3 ± 0** | **4416.8 ± 0** | 1380.8 | 48.5 | 28.6% | **121.4** | 4,992 | 0 | 0.846 | 3452.1 |
| | **`acaas`** | 4416.1 ± 0 | 4446.3 ± 0 | 1380.8 | 48.5 | 28.6% | 120.6 | 4,992 | 0 | 0.853 | 3087.7 |
| `eval_starvation_stress` | `fifo` | 2557.7 ± 0 | 3835.7 ± 0 | 1755.1 | 55.1 | 18.8% | 93.9 | 11,520 | 0 | 0.839 | 3678.2 |
| *(batch=6, budget=512)* | `lpm` / `continuum` | 1524.0 ± 0 | **2159.8 ± 0** | 975.9 | 43.2 | 28.1% | 139.9 | 3,200 | 0 | **0.898** | **1931.3** |
| | `critical_path` / `topas` | **1371.4 ± 0** | 3044.4 ± 0 | **834.9** | 40.5 | **37.5%** | **142.2** | 3,200 | 0 | 0.808 | 3149.3 |
| | `unconditional_coalescing` | 1394.5 ± 0 | 2053.7 ± 0 | 858.1 | **37.3** | **37.5%** | 141.1 | **2,880** | 0 | 0.858 | 3055.7 |
| | **`acaas`** | 1394.5 ± 0 | 2216.7 ± 0 | 858.1 | 38.2 | **37.5%** | 141.1 | **2,880** | 0 | 0.871 | 2463.2 |
| `eval_metadata_free_openai` | `fifo` | 2350.6 ± 41 | 2700.9 ± 65 | 849.9 | 119.6 | 0.0% | 168.3 | 9,814 | 0 | **0.989** | 1412.4 |
| *(no agent metadata)* | `lpm` | 1661.3 ± 40 | 2048.9 ± 65 | **427.3** | 85.3 | 60.8% | 224.8 | 6,358 | 0 | 0.975 | 855.8 |
| | `crit_path` / `cont` / `topas` | 1660.1 ± 40 | 2047.8 ± 65 | 428.1 | 85.3 | 56.7% | 224.9 | 6,358 | 0 | 0.975 | 855.0 |
| | **`acaas` / `uncond_coal`** | **1647.1 ± 32** | **1951.5 ± 40** | 429.6 | **84.6** | **72.5%** | **235.8** | **5,782** | 0 | 0.977 | **652.5** |
| `eval_low_prefix_overlap` | All 7 policies (exact tie) | 1747.1 ± 239 | 2152.7 ± 215 | 425.7 | 127.1 | 11.7% | 165.8 | 8,035 | 0 | 0.970 | 973.8 |

### 3.2 Action-Mix Telemetry & CPU Scheduling Overhead (`ACAAS`)

| Workload | `Indep` | `Coalesce` | `CacheBat` | `CritPath` | `Defer` | `Retain` | `StarvProm` | CPU P50 / P99 (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `eval_staggered_fanout` | 0.0 | 7.8 | 4.4 | 29.8 | 0.0 | 86.6 | 0.0 | `1 / 58 µs` |
| `eval_asymmetric_agent_dags` | 0.0 | 0.0 | 0.0 | 28.0 | 0.0 | 51.0 | 63.0 | `2 / 14 µs` |
| `eval_mixed_slo_contention` | 16.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.0 | `1 / 6 µs` |
| `eval_tight_kv_eviction_storm` | 10.0 | 0.0 | 2.2 | 17.8 | 21.0 | 10.0 | 5.4 | `2 / 11 µs` |
| `eval_low_prefix_overlap` | 24.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | `1 / 9 µs` |
| `eval_metadata_free_openai` | 10.0 | 2.0 | 12.0 | 0.0 | 0.0 | 0.0 | 0.0 | `1 / 21 µs` |
| `eval_starvation_stress` | 5.0 | 2.0 | 25.0 | 0.0 | 0.0 | 0.0 | 12.0 | `6 / 18 µs` |

---

## 4. Sensitivity Analysis, Component Ablation & Local Real-Executor Validation

### 4.1 Five-Parameter Sensitivity (`0.5x–1.5x` across 5 Held-Out Workloads × 3 Seeds)
- `coalesce_margin_us` (`0.5x..1.5x`): WCT P95 **`2500.7–2508.9 ms`** (`0.3%` range), SLO **`79.1%–79.6%`**, Tok/s **`160.7–161.0`**.
- `wave_congestion_weight` (`0.5x..1.5x`): WCT P95 **`2500.7–2508.9 ms`**, SLO **`79.1%–79.6%`**, Tok/s **`160.7–161.0`**.
- `starvation_horizon_ms` (`0.5x..1.5x`): WCT P95 **`2504.8–2514.9 ms`**, SLO **`78.5%–79.4%`**, Tok/s **`160.8–161.2`**.
- `tool_ttl_scale` (`0.5x..1.5x`): WCT P95 **`2500.7–2508.9 ms`**, SLO **`79.1%–79.6%`**.
- `kv_defer_threshold` (`0.68..0.94` on KV/SLO contention): WCT P95 **`3095.5–3115.9 ms`**, SLO **`84.1%–85.2%`**.
-> No cliff sensitivity: ACAAS remains within `< 1.1%` across all $\pm 50\%$ parameter perturbations.

### 4.2 Component Ablation (Averaged Across All 7 Held-Out Workloads × 3 Seeds)

| Variant | WCT P50 (ms) | WCT P95 (ms) | TPOT P95 (ms) | SLO % | Prefill Tok | Jain Fairness |
|---|---:|---:|---:|---:|---:|---:|
| **`full_acaas`** | **2,031.7** | 2,563.6 | 85.8 | **60.7%** | 6,934 | 0.911 |
| `no_cost_gated_coalesce` | 2,153.3 (`+121.6`) | 2,814.3 (`+250.7`) | 96.5 (`+10.7`) | 51.3% (`-9.4 pp`) | 7,660 (`+726`) | 0.895 |
| `no_tpot_kv_deferral` | 2,201.5 (`+169.8`) | 2,522.9 (`-40.7`) | 82.0 (`-3.8`) | 53.0% (`-7.7 pp`) | 6,904 | 0.928 |
| `no_critical_path` | 2,093.9 (`+62.2`) | 2,645.5 (`+81.9`) | 85.9 | 60.2% (`-0.5 pp`) | 6,904 | 0.904 |
| `no_tool_retention` | 2,028.7 | 2,569.3 (`+5.7`) | 85.8 | 60.2% (`-0.5 pp`) | 6,950 | 0.911 |
| `no_lpm_affinity` | 2,048.3 | 2,564.0 | 85.8 | 60.7% | 6,934 | 0.911 |
| `no_starvation_aging` | 1,992.9 | 2,527.3 | 85.7 | 61.2% | 6,889 | 0.907 (`-0.004`) |

### 4.3 Local Real-Tensor Validation (`PagedCandleQwen3Executor` `TinyTest` CPU)

| Policy | Greedy Tokens Match FIFO | Wall Time (ms) | Prefill Computed | Cached Reused | Coalesced Avoided | Redundant | Sched P50 |
|---|---|---:|---:|---:|---:|---:|---:|
| `fifo` | Reference (`100%`) | 14.02 | 1,152 | 0 | 0 | 896 | 1 µs |
| `lpm` | Yes (`100%`) | 12.71 | 1,152 | 0 | 0 | 896 | 1 µs |
| `unconditional_coalescing` | Yes (`100%`) | 7.84 | **256** | **896** | **896** | **0** | 2 µs |
| **`acaas`** | **Yes (`100%`)** | **7.93** | **256** | **896** | **896** | **0** | **3 µs** |

---

## 5. Honest Negative / Trade-Off Cases & Phase 4 Conclusions

1. **SLO Trade-off on Background Jobs (`eval_mixed_slo_contention`)**: Raising interactive+aggregate SLO attainment from `37.5% -> 93.8%` cuts `WCT P50` by `43.8%`, **but** caps/defers heavy 1536-tok background prefills (`WCT P95` `2973 -> 3217 ms`, `MaxWait` `1958 -> 2978 ms`, aggregate throughput `95.9 -> 79.8 tok/s`). In SLO-differentiated serving this is intentional; in throughput-only batching with zero SLOs, FIFO/LPM maximizes aggregate tokens/sec.
2. **Zero-Reuse Traffic (`eval_low_prefix_overlap`)**: When shared prefixes are `< block_size` (`0%` hit rate), ACAAS produces exact parity with FIFO/LPM (`0` wasted deferrals, `1 µs` scheduler P50).
3. **Pure DAG Critical Path vs Anti-Starvation Aging (`eval_asymmetric_agent_dags`)**: Aging promotes starved branches slightly earlier than pure `critical_path_only`/`topas_workflow` (`WCT P95` `4446.3` vs `4416.8 ms`, `+0.7%`), while reducing `MaxWait` by `10.6%` (`3088 vs 3452 ms`) and improving Jain fairness (`0.853 vs 0.846`).
4. **Next Step (Phase 5)**: Integrate the pure-data `AcaasDecisionEngine` + `HardwareCostModel` with an external high-speed GPU engine (`vLLM` / `SGLang`) and measure physical NVIDIA A40 end-to-end gains on agent benchmarks (`Phase 6`).
