# Benchmark Results

> **Hardware Scope & Integrity Notice**:  
> All measurements below were executed directly on **Apple M3 Pro (`arm64`, 11 CPU cores, 18 GB unified RAM, Metal 4, macOS Darwin 27.2.0)**. Because this host has no NVIDIA CUDA GPU, GPU execution experiments use either `ZeroDelay` (pure Rust CPU control-plane overhead), `ScaledLatency(50)` (calibrated H100-SXM-80GB roofline simulator), or Candle CPU/Metal (`tiny-test` Qwen3). **Simulated and Apple Metal results do NOT demonstrate NVIDIA CUDA performance; use `deploy/gcp/` and `scripts/bench_gpu_comparison.sh` to validate Qwen3-0.6B/4B/8B on actual NVIDIA hardware.**

---

## 1. Python Control-Plane vs. Rust Core Microbenchmarks

Measured identically on Apple M3 Pro (`scripts/profile_python_vs_rust.py` on Python 3.15.2 vs. `cargo bench -p inference-bench --bench core_benchmarks` at commit `59e9487`):

| Operation | Python 3.15 P50 | Python 3.15 P99 | Rust (`agent-infer`) Mean | Speedup (vs Py P50) |
|---|---:|---:|---:|---:|
| `radix_match_2k_prefix` (64 branches) | 72.83 µs | 84.75 µs | **1.80 µs** | **40.5x** |
| `scheduler_step` C=1 | 0.54 µs | 1.88 µs | **1.35 µs** | 0.4x *(1)* |
| `scheduler_step` C=8 | 2.92 µs | 3.58 µs | **3.41 µs** | 0.9x *(1)* |
| `scheduler_step` C=32 | 10.92 µs | 24.50 µs | **10.15 µs** | 1.1x *(1)* |
| `scheduler_step` C=64 | 22.12 µs | 29.29 µs | **20.63 µs** | 1.1x *(1)* |
| `scheduler_step` C=128 | 43.58 µs | 55.29 µs | **40.92 µs** | 1.1x *(1)* |
| `scheduler_step` C=256 | 87.62 µs | 103.92 µs | **79.16 µs** | 1.1x *(1)* |
| `ipc_json_roundtrip_2k_tok` vs `sse_framing` | 169.58 µs | 186.79 µs | **0.058 µs** (SSE chunk) | eliminates IPC |
| `block_pool/alloc_free_64_blocks` | — | — | **194.93 ns** | — |
| `agent_dag/register_and_cp_16_nodes` | — | — | **31.25 µs** | — |
| `tokenizer/encode_and_stream_decode` | — | — | **17.88 µs** | — |

*(1) Important nuance*: `PyScheduler.step` in `profile_python_vs_rust.py` is a minimal Python stub **without** `RadixCache` lookups, namespace isolation, DAG critical-path sorting, or KV preemption, whereas `ContinuousBatchScheduler::prepare_step` in Criterion executes full Radix prefix matching, block-table allocation, and `ExecutionBatch` construction. At C=256, full Rust `prepare_step` (`79.16 µs`) is still faster than the stripped Python loop (`87.62 µs`), while eliminating the `42.21 µs` pickle / `169.58 µs` JSON IPC hops completely.

---

## 2. In-Process Workloads (Pure Rust Runtime, `ZeroDelay`, Post-Opt `59e9487`)

Command: `cargo run --release -p inference-bench -- in-process --overlap`

| Workload | Reqs | GenToks | Wall (ms) | RPS | Output Tok/s | TTFT P50/P99 (µs) | TPOT P50/P99 (µs) | Sched P50/P99 (µs) | PrefixHit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_request` | 1 | 32 | 0.44 | 2,271.4 | 72,686.0 | 125 / 125 | 9 / 9 | 1 / 37 | 0.0% |
| `concurrent_c1` | 1 | 16 | 0.15 | 6,851.3 | 109,620.6 | 11 / 11 | 8 / 8 | 1 / 6 | 0.0% |
| `concurrent_c8` | 8 | 128 | 0.23 | 34,353.2 | 549,651.1 | 51 / 55 | 11 / 11 | 2 / 17 | 0.0% |
| `concurrent_c32` | 32 | 512 | 0.47 | 67,599.7 | 1,081,594.9 | 125 / 134 | 20 / 21 | 8 / 56 | 0.0% |
| `concurrent_c64` | 64 | 1024 | 0.68 | 93,921.9 | 1,502,750.9 | 128 / 223 | 30 / 31 | 8 / 71 | 50.0% |
| `concurrent_c128` | 128 | 2048 | 1.14 | 111,802.6 | 1,788,841.6 | 246 / 370 | 50 / 52 | 21 / 105 | 75.0% |
| `concurrent_c256` | 256 | 4096 | 2.42 | 105,936.5 | 1,694,984.0 | 456 / 828 | 104 / 109 | 49 / 194 | 87.5% |
| `short_context_128` | 32 | 512 | 0.40 | 80,192.1 | 1,283,073.0 | 75 / 84 | 19 / 19 | 6 / 41 | 0.0% |
| `long_context_4096` | 8 | 128 | 0.54 | 14,780.6 | 236,489.6 | 239 / 303 | 18 / 18 | 2 / 95 | 0.0% |
| `cold_cache` | 32 | 512 | 0.50 | 63,984.0 | 1,023,744.1 | 175 / 189 | 19 / 19 | 6 / 52 | 0.0% |
| `warm_cache` | 32 | 512 | 0.56 | 57,498.0 | 919,968.2 | 57 / 64 | 18 / 19 | 3 / 49 | **96.9%** |
| `high_prefix_sharing` | 32 | 512 | 1.11 | 28,932.0 | 462,911.9 | 677 / 753 | 25 / 26 | 3 / 151 | 0.0% *(2)* |
| `multi_turn` | 32 | 512 | 1.37 | 23,325.7 | 373,211.8 | 596 / 1167 | 13 / 16 | 1 / 69 | **75.0%** |
| `coding_agent_discovery` | 40 | 688 | 2.32 | 17,212.6 | 296,057.2 | 828 / 1945 | 26 / 26 | 1 / 350 | **90.0%** |
| `parallel_subagents` | 32 | 512 | 1.21 | 26,443.5 | 423,096.8 | 605 / 637 | 37 / 37 | 4 / 80 | 0.0% *(2)* |
| `mixed_prefill_decode` | 16 | 576 | 0.88 | 18,085.0 | 651,061.5 | 90 / 313 | 12 / 18 | 2 / 34 | 0.0% |

*(2) Why `high_prefix_sharing` & `parallel_subagents` show 0.0% when all 32 requests submit simultaneously without staggered parent completion*: All 32 prompts (`2048` tokens each, total `65,536` tokens? Wait: with `max_prefill_tokens_per_step = 2048` and `chunk_cap = 64`, all 32 prompts enter `running` on step 0 in parallel chunks!). In contrast, `concurrent_c64/128/256` (where `max_batch` / budget queues later waves behind step 0), `multi_turn` (75%), `coding_agent_discovery` (90%), and `warm_cache` (96.9%) achieve high prefix reuse.

---

## 3. Calibrated H100 Roofline Simulation (`ScaledLatency(50)`, `59e9487`)

Command: `cargo run --release -p inference-bench -- in-process --scaled-gpu-latency --overlap`

| Workload | Reqs | GenToks | Wall (ms) | RPS | Output Tok/s | TTFT P50/P99 (µs) | TPOT P50/P99 (µs) | PrefixHit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_request` | 1 | 32 | 6.17 | 162.2 | 5,188.9 | 313 / 313 | 188 / 188 | 0.0% |
| `concurrent_c64` | 64 | 1024 | 12.12 | 5,280.4 | 84,486.7 | 7,055 / 8,599 | 234 / 307 | 50.0% |
| `concurrent_c256` | 256 | 4096 | 23.43 | 10,927.7 | 174,843.5 | 12,599 / 17,231 | 641 / 891 | 87.5% |
| `warm_cache` | 32 | 512 | 7.08 | 4,520.3 | 72,325.3 | 403 / 452 | 222 / 222 | 96.9% |
| `cold_cache` | 32 | 512 | 14.30 | 2,238.0 | 35,807.2 | 10,863 / 10,887 | 226 / 226 | 0.0% |
| `coding_agent_discovery` | 40 | 688 | 25.32 | 1,579.6 | 27,169.2 | 9,543 / 20,623 | 244 / 244 | 90.0% |

---

## 4. Controlled Ablation Results (`cargo run --release -p inference-bench -- ablation`)

| Experiment | Variant | Wall (ms) | Output Tok/s | TTFT P50/P99 (µs) | TPOT P99 (µs) | PrefixHit | ReusedToks | Key Delta |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `radix_prefix_caching` | `off` | 55.14 | 9,286.1 | 44,863 / 52,191 | 676 | 0.0% | 0 | Baseline |
| `radix_prefix_caching` | `on` | 51.76 | 9,892.3 | 43,967 / 48,735 | **511** | 8.6% | 6,208 | **-24.4% TPOT P99**, **-6.6% TTFT P99** |
| `predictive_retention_tight_kv` | `off` | 2.67 | 257,396.8 | 986 / 2,271 | 81 | 93.4% | 58,880 | LRU under 320-block pressure |
| `predictive_retention_tight_kv` | `on` | 2.47 | 279,093.4 | **877 / 2,141** | 82 | 93.4% | 58,880 | **-11.1% TTFT P50**, **+8.4% tok/s** |
| `agent_critical_path_c4` | `fifo` | 42.07 | 16,353.5 | 19,839 / 37,567 | 209 | 90.0% | 36,864 | Saturated batch (`max_batch=4`) |
| `agent_critical_path_c4` | `critical_path` | 41.01 | 16,776.7 | 22,591 / **36,351** | 207 | 90.0% | 36,864 | **-2.5% wall**, **-3.3% TTFT P99** |
| `chunked_prefill_mixed` | `off` | 24.81 | 23,212.8 | 6,499 / 12,711 | 389 | 0.0% | 0 | Prefills stall decodes |
| `chunked_prefill_mixed` | `on` | 24.58 | 23,435.2 | 12,095 / 13,743 | **289** | 0.0% | 0 | **-25.7% TPOT P99** (decode protection) |
| `overlap_scheduling` | `sync` | 13.65 | 75,024.5 | 8,031 / 9,943 | 345 | 50.0% | 8,192 | Sync prepare->exec->commit |
| `overlap_scheduling` | `overlap` | 12.23 | 83,721.1 | **7,063 / 8,631** | **312** | 50.0% | 8,192 | **-10.4% wall**, **+11.6% tok/s**, **-13.2% TTFT P99** |

---

## 5. End-to-End HTTP Server vs. Client Overhead (`inference-server`, Qwen3-0.6B `ZeroDelay`)

Measured via `inference-bench http` (N=128 requests per concurrency level, 16 max tokens) separating client E2E from `x-server-ttft-us`:

| Concurrency | RPS | Client E2E P50 (µs) | Client E2E P99 (µs) | Server TTFT P50 (µs) | Server TTFT P99 (µs) |
|---:|---:|---:|---:|---:|---:|
| C=1 | 1,689.97 | 548 | 967 | **27** | **48** |
| C=8 | 7,262.63 | 988 | 2,006 | **105** | **320** |
| C=32 | 7,617.80 | 4,048 | 5,249 | **1,677** | **3,331** |
| C=64 | 5,531.02 | 10,061 | 14,608 | **3,550** | **4,860** |

Aggregate `/v1/stats` across all 512 HTTP requests (8,192 tokens): server ITL P50 = **32 µs**, kernel launch mean = **25.6 µs**.

---

## 6. Local Apple M3 Pro Candle Correctness & Metal Validation

Command: `cargo run --release --features metal -p inference-bench -- metal-validate --metal`

- **Incremental KV-cache vs. Full Prefill (CPU)**: `inc_kv_max_diff = 0.00e0` (exact match).
- **Apple Metal GPU vs. CPU (`tiny-test` Qwen3)**: `cpu_vs_metal_max_diff = 3.58e-7` (FP32 machine epsilon).
- **Prefill Latency (`tiny-test`, 6 tokens)**: CPU = `1,893 µs`, Metal cold shader JIT = `18.5 ms`, Metal warm prefill = `4,252 µs`. *(On tiny 64-dim matrices, Metal command-buffer dispatch overhead exceeds compute, whereas CPU runs in L1/L2 cache.)*

---

## 7. Follow-Up Research Benchmarks (Clearly Separated: Simulated vs. CPU Parity vs. Real Pretrained Qwen3)

Detailed per-experiment logs live in [experiments/](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/experiments/EXP-06_inflight_prefix_coalescing.md) and design context in [LITERATURE_REVIEW.md](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/LITERATURE_REVIEW.md).

### 7A. Simulated GPU Evaluation: In-Flight Prefix Coalescing (`EXP-06`, 10 Trials ± 95% CI, `ScaledLatency(50)`)

> **Scope**: Simulated roofline GPU timing (`H100_80GB`, `kv_blocks=8192`, `max_prefill_tokens_per_step=512`, `ChunkedPrefillPolicy::Adaptive`, 10 trials, Student-$t$ `df=9`). Does **not** measure real NVIDIA hardware.

Command: `cargo run --release -p inference-bench -- compare-strategies --trials 10`

| Workload | Strategy | Redundant Toks | Prefix Hit % | TTFT P50 us (95% CI) | TTFT P99 us (95% CI) | TPOT P99 us (95% CI) | Jain Fairness | Wall ms (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `high_prefix_sharing` | `fifo` | 63488 ± 0 | 0.0 ± 0.0 | 30359 ± 409 | 58674 ± 544 | 461 ± 4 | 0.838 ± 0.002 | 61.46 ± 0.53 |
| `high_prefix_sharing` | `radix_cache` | 2048 ± 0 | 93.8 ± 0.0 | 4115 ± 90 | 5196 ± 91 | 360 ± 8 | 0.996 ± 0.000 | 9.63 ± 0.15 |
| `high_prefix_sharing` | `critical_path` | 2048 ± 0 | 93.8 ± 0.0 | 4086 ± 91 | 5204 ± 141 | 365 ± 8 | 0.996 ± 0.000 | 9.71 ± 0.13 |
| `high_prefix_sharing` | `in_flight_coalescing` | **0 ± 0** | **96.9 ± 0.0** | **2943 ± 106** | **3639 ± 112** | **340 ± 4** | **0.998 ± 0.000** | **8.27 ± 0.14** |
| `high_prefix_sharing` | `adaptive_cp_coalescing` | **0 ± 0** | **96.9 ± 0.0** | 3015 ± 68 | 3717 ± 69 | **340 ± 7** | **0.998 ± 0.000** | 8.34 ± 0.11 |
| `parallel_subagents` | `fifo` | 31744 ± 0 | 0.0 ± 0.0 | 15536 ± 1722 | 29225 ± 2140 | 443 ± 76 | 0.887 ± 0.007 | 32.18 ± 2.12 |
| `parallel_subagents` | `radix_cache` | 1024 ± 0 | 93.8 ± 0.0 | 3331 ± 105 | 4328 ± 95 | 320 ± 4 | 0.995 ± 0.000 | 8.17 ± 0.09 |
| `parallel_subagents` | `critical_path` | 1024 ± 0 | 93.8 ± 0.0 | 3334 ± 76 | 4414 ± 72 | 326 ± 4 | 0.995 ± 0.000 | 8.22 ± 0.07 |
| `parallel_subagents` | `in_flight_coalescing` | **0 ± 0** | **96.9 ± 0.0** | **2499 ± 63** | **3479 ± 76** | **298 ± 4** | **0.995 ± 0.000** | **7.32 ± 0.05** |
| `parallel_subagents` | `adaptive_cp_coalescing` | **0 ± 0** | **96.9 ± 0.0** | 2545 ± 67 | 3514 ± 88 | 299 ± 7 | **0.995 ± 0.000** | 7.37 ± 0.10 |
| `coding_agent_discovery` | `radix_cache` | 1024 ± 0 | 95.0 ± 0.0 | 6471 ± 95 | 17423 ± 147 | **335 ± 11** | 0.897 ± 0.003 | 21.62 ± 0.14 |
| `coding_agent_discovery` | `critical_path` | 1024 ± 0 | 95.0 ± 0.0 | 6498 ± 94 | **16916 ± 107** | 339 ± 9 | **0.903 ± 0.002** | **21.03 ± 0.15** |
| `coding_agent_discovery` | `adaptive_cp_coalescing` | **0 ± 0** | **97.5 ± 0.0** | 6828 ± 459 | 17594 ± 632 | 374 ± 14 | 0.900 ± 0.008 | 21.95 ± 0.93 |
| `concurrent_c64` | `radix_cache` | 256 ± 0 | 96.9 ± 0.0 | 2266 ± 55 | 3562 ± 34 | **312 ± 2** | 0.991 ± 0.000 | 7.33 ± 0.04 |
| `concurrent_c64` | `adaptive_cp_coalescing` | **0 ± 0** | **98.4 ± 0.0** | **1854 ± 47** | **3502 ± 63** | 316 ± 5 | **0.991 ± 0.000** | **7.26 ± 0.05** |

Under default `in-process --overlap` (`ZeroDelay`), `high_prefix_sharing` and `parallel_subagents` prefix hit rates jumped from **`0.0% -> 96.9%`**, and `coding_agent_discovery` reached **`97.5%`** (full table in [EXP-06](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/experiments/EXP-06_inflight_prefix_coalescing.md)).

### 7B. Simulated GPU Evaluation: Adaptive Chunked Prefill (`EXP-07`, 10 Trials ± 95% CI, `ScaledLatency(50)`)

| Workload | Policy | Wall ms (95% CI) | TTFT P50 us (95% CI) | TTFT P99 us (95% CI) | TPOT P99 us (95% CI) | Tok/s (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| `mixed_prefill_decode` | `fixed_equal_split` | 23.84 ± 0.31 | 11468 ± 262 | 13309 ± 278 | **275 ± 5** | 24172 ± 315 |
| `mixed_prefill_decode` | `adaptive` | **23.81 ± 0.26** | **7813 ± 96** (-31.9%) | 13401 ± 240 | 431 ± 12 | **24198 ± 261** |
| `concurrent_c64` | `fixed_equal_split` | 8.74 ± 0.14 | 3442 ± 144 | 4820 ± 110 | **317 ± 6** | 117263 ± 1874 |
| `concurrent_c64` | `adaptive` | **7.56 ± 0.13** | **2267 ± 99** (-34.1%) | **3645 ± 105** (-24.4%) | 326 ± 9 | **135566 ± 2364** |

### 7C. Corrected CPU Control-Plane Parity (`EXP-08`, Matched Percentiles across 10 Trials ± 95% CI)

Compares identical algorithmic operations (`radix_match_2k_64b`, `full_sched_step_c{1..256}` with Radix match + `BlockPool` alloc + decode continuation, and `sse_json_chunk`) across 10 trials on Apple M3 Pro (`python3 scripts/profile_python_vs_rust.py --parity --trials 10` vs `cargo run --release -p inference-bench -- parity-bench --trials 10`). See [EXP-08](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/experiments/EXP-08_python_vs_rust_parity.md) for all percentiles.

| Operation | Python 3.15 P50 us | Python 3.15 P99 us | Rust P50 us | Rust P99 us | P50 Speedup | P99 Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `radix_match_2k_64b` | 48.28 ± 0.95 | 63.41 ± 2.26 | **2.55 ± 0.22** | **3.20 ± 0.78** | **18.9x** | **19.8x** |
| `full_sched_step_c1` | 10.20 ± 0.13 | 14.18 ± 0.99 | **1.24 ± 0.13** | **1.75 ± 0.54** | **8.2x** | **8.1x** |
| `full_sched_step_c8` | 12.40 ± 0.18 | 18.55 ± 1.02 | **1.43 ± 0.09** | **1.89 ± 0.20** | **8.7x** | **9.8x** |
| `full_sched_step_c32` | 20.79 ± 0.40 | 28.40 ± 0.90 | **1.91 ± 0.01** | **2.68 ± 0.11** | **10.9x** | **10.6x** |
| `full_sched_step_c64` | 31.95 ± 0.57 | 41.88 ± 0.90 | **2.63 ± 0.01** | **3.51 ± 0.19** | **12.1x** | **11.9x** |
| `full_sched_step_c128` | 54.57 ± 1.01 | 69.72 ± 1.56 | **4.56 ± 0.11** | **7.64 ± 2.36** | **12.0x** | **9.1x** |
| `full_sched_step_c256` | 99.14 ± 1.63 | 127.97 ± 5.53 | **8.43 ± 0.18** | **11.58 ± 0.81** | **11.8x** | **11.1x** |
| `sse_json_chunk` | 1.67 ± 0.05 | 2.12 ± 0.23 | **0.04 ± 0.00** | **0.08 ± 0.00** | **41.8x** | **26.5x** |

### 7D. Actual Pretrained `Qwen/Qwen3-0.6B` Model Inference (`EXP-09`, CPU & Apple Metal, 3 Trials ± 95% CI)

> **Real Neural Inference**: Executed with downloaded HuggingFace `Qwen/Qwen3-0.6B` safetensors weights (`28` layers, `151,936` vocab) and `HfTokenizer` across 3 greedy prompts (verifiably **70/70 (100.0%)** identical generated tokens between CPU `F32` and Metal `F16`; prefill logit `max_abs_diff = 0.05589`; see [EXP-09](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/experiments/EXP-09_qwen3_pretrained_validation.md) for verbatim transcripts).

| Backend | Dtype | Load ms | Prefill tok/s (95% CI) | Decode tok/s (95% CI) | Mean TTFT ms (95% CI) | Mean TPOT ms (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| CPU (`arm64`) | `F32` | 275.0 | 171.85 ± 1.92 | 20.60 ± 0.06 | 176.52 ± 1.97 | 48.59 ± 0.27 |
| Apple Metal (`M3 Pro`) | `F16` | 1840.4 | **1096.33 ± 19.91** (**6.38x**) | **80.12 ± 1.03** (**3.89x**) | **27.67 ± 0.50** | **12.44 ± 0.16** |

---

## 8. Pending NVIDIA GPU Validation (Qwen3-8B vs. vLLM, SGLang, `mistral.rs`)

Because this development machine lacks an NVIDIA GPU, direct apples-to-apples GPU comparisons for Qwen3-8B against vLLM, SGLang, and `mistral.rs` could not be measured locally. Reproducible GCP provisioning and comparison scripts are provided in:
- [deploy/gcp/provision_gpu_vm.sh](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/deploy/gcp/provision_gpu_vm.sh)
- [deploy/gcp/deploy_and_bench.sh](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/deploy/gcp/deploy_and_bench.sh)
- [scripts/bench_gpu_comparison.sh](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/scripts/bench_gpu_comparison.sh)
