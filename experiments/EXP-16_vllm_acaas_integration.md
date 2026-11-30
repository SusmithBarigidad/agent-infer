# EXP-16: Phase 5 — Integrating ACAAS with `vLLM 0.34.0` on Physical NVIDIA A40

> **Physical Hardware Validation (`$0.1864` total RunPod spend on Pod `4hngt9c2zbccko`)**: Evaluated three configurations of `vLLM 0.34.0` (V1 `EngineCore`) serving **`Qwen/Qwen3-8B` (`BF16`)** with identical weights, flags, prompts, and deterministic `temperature=0.0` on an **NVIDIA A40 48 GB** (`CA-MTL-1`, CUDA `12.8`, PyTorch `2.8.0+cu128`). Pod was terminated (`status 204`) and verified (`pods=[]`, `networkVolumes=[]`, `globalVolumes=[]`; RunPod balance `$6.8965 -> $6.7101`).

---

## 1. Configurations Tested (Identical Engine & GPU Environment)

All three runs used fresh cold-cache server restarts on `/dev/shm/qwen3-8b` with:
`VLLM_USE_V1=1 --dtype bfloat16 --enable-prefix-caching --enable-chunked-prefill --max-model-len 4096 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.88` (2,488–2,560 KV blocks = `159k–163k` KV tokens on A40).

1. **`vanilla_vllm`**: Unmodified `vLLM 0.34.0` V1 (`AsyncScheduler` + chunked prefill + APC) directly on `:8000`.
2. **`vllm_rust_gateway`**: Unmodified `vLLM 0.34.0` V1 behind our zero-fork Rust OpenAI ACAAS proxy (`target/release/inference-server --backend proxy --upstream-url http://127.0.0.1:8000 --upstream-engine vllm --model-preset qwen3-8b --tokenizer /dev/shm/qwen3-8b/tokenizer.json --scheduling-policy acaas`) on `:8080`.
3. **`vllm_internal_acaas`**: Unmodified `vLLM 0.34.0` loaded with `--scheduler-cls integrations.vllm_acaas.acaas_scheduler.AcaasV1Scheduler` directly on `:8000` (plus a pre-fix ablation `vllm_internal_pre_async` recorded before discovering `vLLM 0.34.0`'s `Scheduler` vs `AsyncScheduler` subtlety).

Raw artifacts:
- [vllm_vanilla.json](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp16/vllm_vanilla.json)
- [vllm_rust_gateway.json](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp16/vllm_rust_gateway.json)
- [vllm_internal_acaas.json](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp16/vllm_internal_acaas.json)
- [vllm_internal_acaas_pre_async_fix.json](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp16/vllm_internal_acaas_pre_async_fix.json)
- [acaas_vllm_stats.json](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp16/acaas_vllm_stats.json)
- Analysis script: [analyze_exp16.py](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/scripts/analyze_exp16.py)

---

## 2. Output Correctness & Cross-Language Consistency

- **Greedy Token Parity (`temperature=0.0`, 5 prompts)**:
  - `vanilla_vllm` vs `vllm_rust_gateway`: **5/5 exact string match**
  - `vanilla_vllm` vs `vllm_internal_acaas`: **5/5 exact string match**
  - `vanilla_vllm` vs `vllm_internal_pre_async`: **5/5 exact string match**
- **Rust-Python Policy Parity**: `6/6` tests pass in [test_cross_language_parity.py](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/integrations/vllm_acaas/test_cross_language_parity.py) across all 15 deterministic [phase4.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-bench/src/phase4.rs) decision vectors (`< 1e-6` score tolerance).

---

## 3. End-to-End Physical A40 Results (`Qwen/Qwen3-8B`, `BF16`)

### 3A. Overall Workload Comparison

| Workload | Config | Wall (ms) | TTFT P50 / P95 / P99 (ms) | TPOT P50 / P95 / P99 (ms) | E2E P99 (ms) | vLLM APC Hit | Out tok/s | SLO Goodput |
|---|---|---|---|---|---|---|---|---|
| `simultaneous_shared_burst_c32` (`32×3072` in) | `vanilla_vllm` | **2,121.4** | **812.4 / 814.7 / 815.1** | **41.9 / 45.5 / 45.5** | **2,111.6** | **96.5%** | **482.7** | **28.1%** |
| `simultaneous_shared_burst_c32` | `vllm_rust_gateway` | 2,593.0 | 1,045.3 / 1,289.1 / 1,290.2 | 48.4 / 53.6 / 54.3 | 2,588.7 | 94.9% | 394.5 | 9.4% |
| `simultaneous_shared_burst_c32` | `vllm_internal_acaas` | 2,409.5 | 1,053.9 / 1,056.3 / 1,058.2 | 43.0 / 43.2 / 55.7 | 2,399.5 | 94.9% | 425.0 | 3.1% |
| `mixed_slo_contention` (`8` bg `2k` + `8` int) | `vanilla_vllm` | 6,382.4 | 1,086.5 / 4,621.1 / 5,147.4 | 126.4 / 238.9 / 275.8 | 6,379.3 | 0.0% | 80.2 | 100.0%* |
| `mixed_slo_contention` | `vllm_rust_gateway` | **6,231.2** | 1,079.0 / 4,583.2 / 5,029.7 | 123.5 / 231.9 / 268.6 | **6,229.5** | 0.0% | **82.2** | 100.0%* |
| `mixed_slo_contention` | `vllm_internal_acaas` | 7,002.1 | 2,076.4 / 5,661.6 / 6,357.0 | **97.9 / 212.8 / 243.9** | 6,816.2 | 0.0% | 73.1 | 100.0%* |
| `asymmetric_agent_dag` (`4` workflows) | `vanilla_vllm` | **4,330.0** | **110.9 / 704.1 / 704.5** | **32.1 / 38.8 / 49.9** | **2,117.0** | **77.3%** | **133.0** | 90.0% |
| `asymmetric_agent_dag` | `vllm_rust_gateway` | 4,388.7 | 206.3 / 713.5 / 713.9 | 32.2 / 38.9 / 50.1 | 2,167.8 | 74.6% | 131.2 | 90.0% |
| `asymmetric_agent_dag` | `vllm_internal_acaas` | 4,386.1 | 173.5 / 715.6 / 716.0 | 32.3 / 39.0 / 50.3 | 2,148.4 | 74.5% | 131.3 | 90.0% |
| `starvation_stress` (wave + low prio) | `vanilla_vllm` | **1,393.5** | 603.0 / **608.5 / 608.7** | **33.9 / 42.2 / 57.2** | **1,386.8** | **86.5%** | **459.3** | 21.4% |
| `starvation_stress` | `vllm_rust_gateway` | 1,686.9 | 846.0 / 855.7 / 891.5 | 39.3 / 48.4 / 65.2 | 1,682.6 | 82.5% | 379.4 | 14.3% |
| `starvation_stress` | `vllm_internal_acaas` | 1,528.0 | **478.4** / 734.7 / 735.0 | 44.5 / 44.7 / 66.3 | 1,514.2 | 82.5% | 418.8 | **75.0%** |
| `metadata_free_cold_c16` (`16×1024` in) | `vanilla_vllm` | 2,695.5 | **1,006.6** / **1,592.4** / 1,676.2 | 51.6 / 68.3 / 76.5 | 2,689.5 | 0.0% | 189.9 | — |
| `metadata_free_cold_c16` | `vllm_rust_gateway` | **2,688.1** | 1,031.4 / 1,625.2 / **1,673.0** | **50.5 / 67.3 / 75.5** | **2,683.3** | 0.0% | **190.5** | — |
| `metadata_free_cold_c16` | `vllm_internal_acaas` | 2,697.7 | 1,033.4 / 1,621.9 / 1,677.7 | 50.6 / 67.5 / 75.9 | 2,691.7 | 0.0% | 189.8 | — |

*\*Note: `slo_goodput_pct` on `mixed_slo_contention` counts requests without explicit failure while `interactive_slo_pct` below measures strict `TTFT <= 900ms && TPOT <= 55ms` for interactive clients.*

### 3B. Agent-Class & SLO Breakdown (`mixed_slo_contention`, `asymmetric_agent_dag`, `starvation_stress`)

| Workload / Metric | `vanilla_vllm` | `vllm_rust_gateway` | `vllm_internal_acaas` | Best & Delta vs Vanilla |
|---|---|---|---|---|
| `mixed_slo`: **Interactive TTFT** (P50 / P95 ms) | 635.7 / 636.4 | **394.8 / 614.6** | 583.8 / 965.6 | **Gateway -37.9% P50** |
| `mixed_slo`: **Interactive TPOT** (P50 / P95 ms) | 126.4 / 131.9 | 123.5 / 129.0 | **77.6 / 107.3** | **Internal ACAAS -38.6% P50** |
| `mixed_slo`: **Interactive Strict SLO** (`TTFT<=900 && TPOT<=55`) | 0.0% | 0.0% | **25.0%** | **+25.0 pp** (only internal cap helps TPOT) |
| `mixed_slo`: **Overall TPOT P50** | 126.4 ms | 123.5 ms | **97.9 ms** | **Internal ACAAS -22.6%** |
| `mixed_slo`: **Background E2E** (P50 ms) | 5,513.1 | **5,359.6** | 6,421.9 | Internal trades +16.5% bg latency to shield decodes |
| `asymmetric_dag`: **Workflow Completion WCT** (P50 / P95 ms) | **4,299.8 / 4,328.1** | 4,386.8 / 4,386.9 | 4,384.2 / 4,384.3 | Parity (~1.3%) on under-saturated GPU |
| `starvation_stress`: **Overall SLO Goodput** | 21.4% | 14.3% | **75.0%** | **Internal ACAAS +53.6 pp** (`-20.7%` TTFT P50) |
| `starvation_stress`: **Low-Prio E2E** (P50 ms) | **1,073.8** | 1,136.5 | 1,255.0 | Coalescing wait + promotion tradeoff |

### 3C. Internal & Gateway Control-Plane Telemetry

- **Rust ACAAS Gateway** ([vllm_rust_gateway.json](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp16/vllm_rust_gateway.json)):
  - `scheduler_step_us`: **P50 = `10 µs`**, **Mean = `14.8 µs`**, **P95 = `39 µs`**, **P99 = `71 µs`**, max = `129 µs` across 127 steps (`3,493` warm prefix blocks tracked, `54` coalesced requests / `124,384` avoided tokens, `149` deferrals, `52` critical-path priorities, `0` leader failovers).
- **Internal `AcaasV1Scheduler`** ([acaas_vllm_stats.json](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp16/acaas_vllm_stats.json)):
  - `steps_total = 550`, `observed_steps = 530`, **online calibrated `scale = 0.8987`**, `avg_step_ms_ewma = 39.03 ms`, `tpot_budget_caps_total = 70`, `coalesced_requests_total = 7` (`22,848` saved tokens, `0` failovers), `starvation_promotions_total = 34`.

---

## 4. Key Systems Findings & Honest Negative Trade-Offs

1. **Empirical Proof of the Gateway vs. Internal Capability Boundary (`mixed_slo_contention`)**:
   - An **external HTTP proxy** (`--backend proxy`) reduced **interactive TTFT P50 by 37.9%** (`635.7 -> 394.8 ms`) solely via queue admission control (`policy_action_defer_total = 149`), **but could not reduce interactive TPOT** (`123.5 ms` vs `126.4 ms`, `0.0%` strict SLO) because once background `2,048`-token prefills enter vLLM, the gateway cannot cap prefill chunk size inside GPU steps.
   - Moving the exact same `ACAAS` cost model into **`AcaasV1Scheduler`** inside `vLLM` enabled per-step `max_num_scheduled_tokens` narrowing (`70` caps fired), cutting **interactive TPOT P50 by 38.6%** (`126.4 -> 77.6 ms`) and raising interactive SLO attainment from **`0.0% -> 25.0%`**, at an honest **+9.7% total wall / +16.5% background E2E trade-off** (`6,382 -> 7,002 ms`).
2. **Negative Result — Coalescing on Simultaneous Bursts Behind Modern `vLLM 0.34.0` V1 APC**:
   - Unlike older engines without allocation-time prefix hashing, `vLLM 0.34.0` V1 + chunked prefill already achieved **96.5% APC hit rate** natively on `simultaneous_shared_burst_c32` (`wall = 2,121.4 ms`, `482.7 tok/s`), because chunks immediately register APC blocks as they execute.
   - Explicitly holding follower requests across HTTP (`vllm_rust_gateway`: `2,593.0 ms`) or in `AcaasV1Scheduler` (`2,409.5 ms`) added scheduling hold latency (`+13.6%` to `+22.2%` wall) and slightly *lowered* net APC hit rate (`96.5% -> 94.9%`). Thus, in-flight holding should only activate when the backend lacks chunk-level APC registration (`SGLang` cold multi-batch issue) or when KV pressure forces duplicate allocations.
3. **Critical `vLLM 0.34.0` Plugin Discovery — `Scheduler` vs. `AsyncScheduler` Ablation**:
   - Subclassing `vllm.v1.core.sched.scheduler.Scheduler` instead of `vllm.v1.core.sched.async_scheduler.AsyncScheduler` silently disables async output-token placeholder scheduling in `SchedulerConfig.get_scheduler_cls()`. In our pre-fix run ([vllm_internal_acaas_pre_async_fix.json](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40_exp16/vllm_internal_acaas_pre_async_fix.json)), this degraded **every workload by 27–73%**: `metadata_free_cold_c16` TPOT rose `51.6 -> 79.0 ms`, and `asymmetric_agent_dag` WCT jumped `4.33s -> 7.51s`.
   - Subclassing `AsyncScheduler` (plus matching `schedule(throttle_prefills)` and `finish_requests(...) -> list[Request]` in `vLLM 0.34.0`, and fixing `cap >= 0` when zero prefill budget is safe for TPOT) eliminated metadata-free regression (`2,695.5 ms` Vanilla vs `2,697.7 ms` Internal = **+0.08%**, TPOT `51.6` vs `50.6 ms`).
4. **Metadata-Free Fallback & Upstream KV-Pool Scope**:
   - Both `vllm_rust_gateway` (`-0.3%` wall, `+0.3%` tok/s) and fixed `vllm_internal_acaas` (`+0.08%` wall, `-0.1%` tok/s) introduce negligible overhead when requests carry no agent hints.
   - Tool-pause KV-retention priority decay (`--kv-pressure-ttl`) could not be exercised inside `--scheduler-cls` alone because `FreeKVCacheBlockQueue` resides inside `vLLM`'s block pool allocator (addressed cleanly by our `~40`-line RFC patch [vllm_block_pool_ttl.diff](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/integrations/vllm_acaas/vllm_block_pool_ttl.diff)).
