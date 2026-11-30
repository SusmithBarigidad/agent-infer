# EXP-17: Phase 6 — Scientifically Controlled Evaluation, Pareto Curves & Hypothesis Verdicts

> **Physical Hardware Validation (`NVIDIA A40 48 GB`, Pod `gmh2jdsodgo730` in `CA-MTL-1`, `$0.59/hr`, Terminated cleanly; `pods=[]`, `networkVolumes=[]`, `globalVolumes=[]`)**: Executed a frozen-policy, 12-configuration comparative study on **`Qwen/Qwen3-8B` (`BF16`)** across 3 open-loop Poisson arrival rates (`lambda = 1.0, 2.0, 3.5 req/s`, **3 independent repetitions** each), contended SWE-bench DAGs, and tool-pause stress traces sourced from public benchmarks (**`princeton-nlp/SWE-bench_Lite`** MIT license, **`Exgentic/agent-llm-traces`**, and **`agent-perf-bench/AgentPerfBench`** profiles).
>
> **Budget & Scope Disclosure**: Matrix 1 (all 12 controlled `8B` baselines & independent ablations, `36` multi-rate repetitions + `36` DAG/tool runs) completed cleanly at `06:11Z`. Due to an SSH session hang leaving the Pod idle after Matrix 1 finished (`task-3082`), RunPod spend reached **`$2.5884`** (balance `$6.6697 -> $4.0813`), above our `$1.50` target cap. Per our hard budget guard, Matrix 2 (`default 0.88` scaling) and Matrix 3 (`0.6B`/`4B`) were cancelled immediately rather than spending extra GPU dollars. All 12 Matrix 1 JSONs, 6 `.acaas_stats.json` files, server logs, CSVs, and SVGs are preserved in [results/runpod_a40_exp17/](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp17/).

---

## 1. Experimental Controls, KV-Capacity Audit & Public Trace Provenance

1. **Public Dataset Provenance** ([prepare_phase6_traces.py](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/scripts/prepare_phase6_traces.py), manifest [phase6_public_traces.json](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/workloads/phase6_public_traces.json)):
   - `princeton-nlp/SWE-bench_Lite` (`test` split, **MIT License**): 40 real repository issues driving multi-turn prompts and SWE-bench coding DAGs.
   - `Exgentic/agent-llm-traces` (`train` split): 12 OpenTelemetry agent sessions (`13` extracted `20–5000 ms` inter-turn tool gaps, raw median `2,908.1 ms`, clipped to `[350, 950] ms` for tractable multi-turn tight-KV replay).
   - `agent-perf-bench/AgentPerfBench` (`trace_replay` summary split): 12 reference multi-turn serving profiles.
2. **Frozen Policy & Generation Settings**:
   - Weights `/dev/shm/qwen3-8b` (`Qwen/Qwen3-8B`, `bfloat16`, `--max-model-len 4096`, `temperature=0.0`, deterministic seeds per repetition). All client TTFT/E2E timestamps start strictly at client arrival before proxy queueing.
   - All 11 `vLLM 0.34.0` configurations (`vllm_fcfs_2048`, `vllm_tuned_512`, `vllm_native_priority`, `vllm_static_admission`, `vllm_acaas_gateway`, and 6 internal `AcaasV1Scheduler` configs) used **identical normalized capacity `--num-gpu-blocks-override 1024`** (`1,024 × 64 = 65,536` KV tokens, `26.2 GiB` peak VRAM). Note: `SGLang 0.5.9` was launched with `--max-total-tokens 16384` (`19.6 GiB` VRAM) — a `4x` smaller KV budget that penalizes SGLang's cache hit rate on long bursts and is reported candidly below.
   - Redundant burst coalescing remained **disabled (`ACAAS_ENABLE_COALESCE=0`)** by default for `vLLM V1` (per `EXP-16`) and isolated independently via `exp17_8b_acaas_coalesce_on`.

---

## 2. Greedy Output Parity (`temp=0.0`, 5 Prompts vs. `vLLM FCFS 2048`)

- **`5/5` Exact String Match** (`11/12` configs): `vllm_native_priority`, `vllm_static_admission`, `vllm_acaas_gateway`, **`SGLang 0.5.9`**, `acaas_full`, `acaas_no_agent_meta`, `acaas_no_tpot_cap`, `acaas_no_kv_ttl`, `acaas_coalesce_on`, and `acaas_no_starvation`.
- **`3/5` Exact / `5/5` 40-char Prefix Match**: `vllm_tuned_512` diverged at late BF16 reduction boundary tokens on prompts 0 (`keep` vs `handle`) and 4 (`fails to raise` vs `does not raise`) due to `--max-num-batched-tokens 512` chunking accumulation differences.

---

## 3. Multi-Rate Pareto & Multi-SLO Controlled Evaluation (`Qwen/Qwen3-8B`, 3 Reps ± 95% CI)

### 3A. Saturation Load (`lambda = 3.5 req/s`, `278` Requests across 3 Repetitions)

*SLO Tiers: **Strict** = Interactive `TTFT<=600ms & TPOT<=45ms`, Agent `1000/60ms`, BG `E2E<=8000ms`; **Standard** = Interactive `1000/60ms`, Agent `1500/75ms`, BG `10000ms`.*

| Configuration | Strict Goodput (`req/s`, % Attain) | Std Goodput (`req/s`, % Attain) | Interactive Std Goodput | Interactive TPOT P95 (ms) | Interactive TTFT P50 (ms) | BG E2E P50 (ms) | Out tok/s | GPU Util / VRAM | Prefill Computed |
|---|---|---|---|---|---|---|---|---|---|
| `vLLM FCFS (2048)` | `3.638 ± 0.128` (`77.0%`) | `4.435 ± 0.274` (`93.9%`) | `1.378` (`88.0%`) | `72.3 ± 6.8` | `107.2` | `1,402.2` | `102.4` | `94.3% / 26.2G` | `120,972` |
| `vLLM Tuned (512)` | `4.020 ± 0.195` (`84.9%`) | `4.512 ± 0.338` (`95.3%`) | `1.415` (`90.2%`) | `64.7 ± 13.2` | **`105.7`** | **`1,385.4`** | **`103.3`** | `94.2% / 26.2G` | `120,906` |
| `vLLM Priority (2048)` | `3.640 ± 0.123` (`77.0%`) | `4.437 ± 0.266` (`93.9%`) | `1.378` (`88.0%`) | `71.6 ± 6.0` | `107.9` | `1,402.0` | `102.4` | `94.9% / 26.2G` | `121,040` |
| `Static Adm (Proxy FIFO)` | `3.652 ± 0.248` (`77.3%`) | `4.466 ± 0.299` (`94.6%`) | `1.343` (`85.9%`) | `64.9 ± 3.7` | `112.0` | `1,412.0` | `102.0` | `93.2% / 26.2G` | `120,989` |
| `Rust ACAAS Gateway` | `3.668 ± 0.189` (`77.7%`) | `4.498 ± 0.331` (`95.3%`) | `1.377` (`88.0%`) | `67.7 ± 6.0` | `113.2` | `1,407.1` | `102.3` | `93.7% / 26.2G` | `120,972` |
| `SGLang 0.5.9 (16k KV*)` | `1.811 ± 0.556` (`39.2%`) | `2.106 ± 0.549` (`45.7%`) | `0.330` (`21.7%`) | `134.9 ± 3.8` | `315.3` | `2,800.0` | `99.0` | `95.4% / 19.6G` | `293,247` |
| **`ACAAS Full (Internal)`** | **`4.511 ± 0.125`** (`94.6%`) | **`4.763 ± 0.313`** (**`100.0%`**) | **`1.579` (`100.0%`)** | **`43.4 ± 3.1`** | `172.8` | `1,533.1` | **`103.3`** | `94.3% / 26.2G` | `120,973` |
| **`ACAAS No-AgentMeta`** | **`4.627 ± 0.237`** (`97.1%`) | **`4.762 ± 0.316`** (**`100.0%`**) | **`1.579` (`100.0%`)** | **`43.1 ± 2.8`** | `148.2` | `1,521.6` | `102.9` | `95.5% / 26.5G` | `120,925` |
| `ACAAS No-TpotCap` | `3.624 ± 0.136` (`76.6%`) | `4.438 ± 0.272` (`93.9%`) | `1.379` (`88.0%`) | `72.0 ± 6.5` | `107.6` | `1,416.7` | `102.1` | `93.1% / 26.2G` | `120,966` |
| `ACAAS No-KvTtl` | `4.457 ± 0.120` (`93.5%`) | `4.761 ± 0.315` (`100.0%`) | `1.578` (`100.0%`) | `43.3 ± 2.8` | `177.6` | `1,523.6` | `103.2` | `94.3% / 26.2G` | `120,973` |
| `ACAAS +Coalesce` | `4.492 ± 0.203` (`94.2%`) | `4.764 ± 0.312` (`100.0%`) | `1.578` (`100.0%`) | `43.8 ± 3.0` | `196.8` | `1,533.2` | `102.3` | `95.5% / 26.5G` | `120,980` |
| `ACAAS No-Starvation` | `4.413 ± 0.167` (`93.2%`) | `4.733 ± 0.374` (`100.0%`) | `1.569` (`100.0%`) | `43.8 ± 3.2` | `173.1` | `1,547.0` | `101.9` | `94.9% / 26.2G` | `121,162` |

### 3B. Multi-Rate Scaling (`lambda = 1.0, 2.0, 3.5 req/s`) & Pareto Visuals

- **Low (`lambda = 1.0`)**: Uncontended — all 11 `vLLM` configs achieved `100.0%` Strict/Std SLO goodput (`1.475–1.476 req/s`, Int. TPOT P95 `34.0–34.9 ms`).
- **Moderate (`lambda = 2.0`)**: Divergence begins — Strict attainment reaches `98.5%` on `ACAAS Full` (`2.191±0.385 req/s`, Int. TPOT P95 `40.3 ms`) vs `97.0%` on `FCFS`/`Priority` (`41.1–42.4 ms`) and `84.2%` on `SGLang (16k KV)`.
- **Saturated (`lambda = 3.5`)**: **`ACAAS Full` delivers `4.511 ± 0.125 req/s` Strict goodput (`+23.9%` over `vLLM Priority` `3.640 ± 0.123` with non-overlapping 95% CIs, and `+12.2%` over `vLLM Tuned 512` `4.020 ± 0.195`)**, keeping Interactive TPOT P95 at **`43.4 ± 3.1 ms` (`-39.9%` vs FCFS)** without sacrificing total token throughput (`103.3` vs `102.4 tok/s`).
- Trade-off: Shielding interactive decode slows background prefill queues (`bg_ttft95`: `622.2 -> 1,791.8 ms`, `bg_e2e50`: `1,402.2 -> 1,533.1 ms`, `jain`: `0.886 -> 0.874`).
- Pareto files: [pareto_tpot_vs_throughput.svg](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp17/pareto/pareto_tpot_vs_throughput.svg), [pareto_goodput_vs_lambda.svg](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp17/pareto/pareto_goodput_vs_lambda.svg), [ablation_attribution.svg](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp17/pareto/ablation_attribution.svg).

### 3C. Contended Asymmetric DAGs & Tool-Pause Tight-KV Stress (3 Reps ± 95% CI)

| Configuration | Contended DAG WCT P50 (ms) | Contended DAG WCT P95 (ms) | Tool-Pause Follow-Up TTFT P50 (ms) | Tool-Pause Follow-Up TTFT P95 (ms) | Tool-Pause APC Hit |
|---|---|---|---|---|---|
| `vLLM FCFS (2048)` | `5,466.9 ± 119.5` | `5,476.9 ± 118.2` | `167.4 ± 25.4` | `1,910.3 ± 20.2` | `41.65%` |
| `vLLM Tuned (512)` | `5,944.0 ± 179.2` | `5,991.0 ± 141.4` | `1,922.9 ± 3.7` | `2,503.0 ± 4.0` | `41.65%` |
| `vLLM Priority (2048)` | `5,303.3 ± 116.2` | `5,315.2 ± 125.0` | **`164.4 ± 4.3`** | `834.6 ± 74.1` | `41.65%` |
| `Static Adm (Proxy FIFO)` | `6,110.7 ± 141.6` | `6,128.9 ± 132.8` | `896.3 ± 117.4` | `2,647.7 ± 40.0` | `41.65%` |
| `Rust ACAAS Gateway` | `6,114.2 ± 132.8` | `6,142.6 ± 120.8` | `924.8 ± 99.4` | `1,469.3 ± 216.2` | `41.65%` |
| `SGLang 0.5.9 (16k KV*)` | `6,526.9 ± 28.9` | `6,546.5 ± 30.2` | `3,022.9 ± 12.4` | `4,330.3 ± 3.8` | `0.00%` |
| `ACAAS Full (Internal)` | `5,770.6 ± 335.3` | `5,796.1 ± 328.2` | `592.0 ± 340.0` | `2,030.2 ± 766.8` | `41.65%` |
| `ACAAS No-AgentMeta` | `5,786.6 ± 156.7` | `5,817.6 ± 175.2` | `616.7 ± 295.3` | `2,120.5 ± 733.1` | `41.65%` |
| `ACAAS No-TpotCap` | `5,284.9 ± 132.3` | `5,290.9 ± 129.1` | `167.4 ± 15.0` | `1,496.7 ± 70.0` | `41.65%` |
| **`ACAAS No-Starvation`** | **`4,755.8 ± 265.7`** | **`5,284.5 ± 236.8`** | `260.1 ± 12.1` | **`724.7 ± 310.3`** | `41.65%` |

---

## 4. Independent Ablation Attribution & Negative Findings

1. **`TPOT_CAP` Drives Virtually 100% of Saturated Goodput Gains**: Disabling `ACAAS_ENABLE_TPOT_CAP` drops `lambda=3.5` strict goodput from `4.511 ± 0.125` down to `3.624 ± 0.136 req/s` and worsens TPOT P95 from `43.4 -> 72.0 ms`, collapsing straight back to `vLLM Priority`.
2. **Generic Priority + SLO (`ACAAS No-AgentMeta`) Matches Full Agent Metadata (`ACAAS Full`)**: Across every Poisson rate (`4.627 ± 0.237` vs `4.511 ± 0.125 req/s`), DAG WCT (`5,786.6 ± 156.7` vs `5,770.6 ± 335.3 ms`), and tool-pause TTFT (`616.7` vs `592.0 ms`), stripping DAG critical-path and tool-pause metadata yields statistically indistinguishable CIs on `vLLM 0.34.0` when KV blocks are not under preemption stress (`0` preemptions).
3. **Starvation Promotion Hurts Contended DAGs Under Step Capping**: Because `TPOT_CAP` throttled background prefills (`4,362` caps), `ACAAS Full` triggered `241` starvation promotions on background requests that then preempted downstream DAG branches (`5,770.6 ms` WCT vs **`4,755.8 ms`** in `ACAAS No-Starvation`).
4. **External Admission Control Hurts Under Tight Concurrency**: Capping inflight requests to 12 in front of `vLLM` (`Static Admission` & `Rust ACAAS Gateway`) degraded contended DAG WCT (`5,303 -> 6,114 ms`) and tool follow-up TTFT (`164 -> 925 ms`) without achieving TPOT isolation (`67.7 ms` TPOT P95).
5. **Unverified Runtime `KV_TTL` Hook**: In all `KV_TTL=1` runs, `acaas_stats` reported **`kv_ttl_blocks_tagged_total = 0`** (likely because `vLLM 0.34.0` frees or unmaps block IDs inside `finish_requests` or `1,024 × 64 = 65,536` tokens stayed below the KV eviction threshold, keeping APC identically at `41.65%` across all 11 vLLM runs). Therefore, `EXP-17` cannot claim live `KV_TTL` hardware efficacy on `vLLM 0.34.0`.

---

## 5. Explicit Hypothesis Verdicts & Publication Recommendation

### 5A. Hypothesis Verdicts

| Hypothesis | Verdict | Empirical Basis (`EXP-10..EXP-17`) |
|---|---|---|
| **H1: Tail TTFT Reduction (20–30%) on Concurrent Agentic Bursts** | **Supported on Native Rust & Gateway; Rejected under Tight-KV `vLLM V1` Saturation** | Supported in `EXP-11/12/14` (`10x` burst TTFT P99) & `EXP-16` Gateway (`-37.9%` interactive TTFT). Rejected on `EXP-17` `lambda=3.5` internal ACAAS (`int_ttft50` rose `107.2 -> 172.8 ms`, `bg_ttft95` `622 -> 1,792 ms` while shielding decode TPOT). |
| **H2: CPU Control-Plane Scheduling & Framing Overhead (`>=50%` reduction / negligible overhead)** | **Supported** | Rust `agent-infer` & Rust Proxy gateway measure `10–43 µs` P50 step overhead (`<0.2%` of GPU step), `8.2x–18.9x` faster than Python equivalents (`EXP-08/10/16/17`), though CPU scheduling speed alone does not dominate GPU bottlenecks. |
| **H3: Higher SLO-Compliant Goodput & Interactive Decode Isolation** | **Supported** | On `EXP-17` (`lambda=3.5`, 3 reps), `ACAAS Full` achieves **`4.511 ± 0.125 req/s`** strict goodput (`+23.9%` vs `vLLM Priority`, `+12.2%` vs tuned `512`-chunk `vLLM`) and cuts Int. TPOT P95 **`-40.0%`** (`72.3 -> 43.4 ms`) with higher total tok/s (`103.3` vs `102.4`). |
| **H4: Improved KV-Cache Utilization via Collision-Safe Radix + Coalescing** | **Supported (vs naive Rust / SGLang issue); Inconclusive vs `vLLM V1` APC & `KV_TTL`** | Fixing sub-block `RadixCache` recovered `68.7%` prefill reuse (`129,840` tokens, `0` redundant prefill in `EXP-11/12/14`). However, on `vLLM 0.34.0` (`EXP-16/17`), native chunked APC already hit `41.65%–96.5%`, extra coalescing added latency, and `KV_TTL` logged `0` tagged blocks. |
| **H5: End-to-End Agent DAG WCT Reduction** | **Inconclusive / Config-Sensitive** | Beats FIFO on dense bursts in `EXP-14/15`, and `ACAAS No-Starvation` achieved fastest `EXP-17` contended DAG WCT (`4,755.8 ± 265.7 ms` vs FCFS `5,466.9`), **but** full ACAAS with starvation enabled (`5,770.6 ms`) trailed `vLLM Priority` (`5,303.3 ms`). |
| **H6: Zero Model Output Correctness Regression** | **Supported** | `5/5` greedy match across all `2048`-chunk `vLLM` + `ACAAS` + `Rust Gateway` + `SGLang 0.5.9` configs in `EXP-17`, and `10/10` (`8B` + `0.6B`) in `EXP-13/14`. |
| **H7 (Phase 6): Agent Metadata Beats Generic Priority + SLO (`ACAAS Full > No-AgentMeta`)** | **Rejected on `vLLM 0.34.0` Under Tested Regime** | `ACAAS No-AgentMeta` (`4.627 ± 0.237 req/s`, `43.1 ms` TPOT P95, `5,786.6 ms` DAG) matched or slightly outperformed `ACAAS Full` (`4.511 ± 0.125`, `43.4 ms`, `5,770.6 ms`) across all measured metrics. |

### 5B. Publication Venue Recommendation

- **Recommended Today: Open-Source Release + Systems Workshop Paper** *(NOT yet a full SOSP/OSDI/MLSys paper)*.
- **Why Open-Source + Workshop Is Strongly Justified Now**:
  - Releases a complete Rust-native PagedAttention/CUDA Graph inference stack (`8.95x–24.98x` speedup, SM_86 kernels, zero-fork Rust OpenAI ACAAS proxy, zero-fork `vLLM V1` `AsyncScheduler` plugin) plus reproducible negative findings (`Scheduler` vs `AsyncScheduler` `-50%` throughput pitfall, sub-block BPE `RadixCache` collision, why external proxies cannot isolate TPOT, and empirical proof that dynamic TPOT step-budget narrowing beats static `512`-chunk tuning by `+12.2%` and native `vLLM Priority` by `+23.9%` strict goodput on A40).
- **Concrete Gaps Required Before Submitting a Full Top-Tier Systems Paper**:
  1. Equalize `SGLang` and `vLLM` KV capacities at exact token counts (e.g., `16,384` tokens via `block_size=16` or `--num-gpu-blocks-override 256` on `vLLM`) so preemption/eviction pressure (`>85%` KV occupancy) is actually crossed and `KV_TTL` (`vllm_block_pool_ttl.diff`) is evaluated on physical hardware.
  2. Complete multi-model generalization (`Qwen3-0.6B`, `4B`, `8B`, plus MoE) and isolate starvation-vs-DAG priority interference (`WCT` win without losing decode SLO).
  3. Either demonstrate a clear regime where agent-specific DAG/tool-pause signals beat generic priority+SLO with non-overlapping 95% CIs, or reframe the paper's core algorithmic contribution directly around **cost-model-calibrated dynamic TPOT-SLO step budgeting + zero-overhead `AsyncScheduler` / gateway disaggregation**.
