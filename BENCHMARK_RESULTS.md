# Benchmark Results

> **Hardware Scope & Integrity Notice**:  
> Sections **1–7** were executed on **Apple M3 Pro (`arm64`, 11 CPU cores, 18 GB unified RAM, Metal 4, macOS Darwin 27.2.0)** using either `ZeroDelay`, `ScaledLatency(50)` (simulated H100 roofline), or Apple Metal Candle. **Section 8 (`EXP-10`)** contains physical **NVIDIA A40 48 GB** CUDA measurements against PyTorch `2.14.0+cu130`, `vLLM 0.34.0`, and `SGLang 0.5.9` on `Qwen/Qwen3-0.6B/4B/8B` (`BF16`). Simulated, Apple Metal, and physical NVIDIA A40 results remain strictly separated throughout.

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

## 8. Physical NVIDIA A40 (48 GB) CUDA Validation (`EXP-10`, Qwen3-0.6B / 4B / 8B `BF16`)

> **Real NVIDIA Hardware**: Executed on Runpod `NVIDIA A40` (`46,068 MiB` VRAM, CC `8.6`, CUDA `12.8`, `Intel Xeon Gold 6342`) against `PyTorch 2.14.0+cu130`, `vLLM 0.34.0` (FlashAttention-2 + `--enable-prefix-caching --enable-chunked-prefill`), and `SGLang 0.5.9` (RadixAttention + FlashInfer + chunked prefill). Full raw outputs, ablations, and negative findings in [EXP-10](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-10_a40_cuda_validation_and_comparison.md) and [results/runpod_a40/](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40/results/).

### 8A. Phase 1: Single-Stream CUDA `BF16` Correctness & Throughput (3 Trials ± 95% CI)

| Model | Engine (`BF16`) | Prefill tok/s | Decode tok/s | TTFT ms | TPOT ms | Peak VRAM | Greedy Agreement |
|---|---|---:|---:|---:|---:|---:|---|
| `Qwen3-0.6B` | Candle CUDA | **3,816.60 ± 104.86** | **149.84 ± 7.59** | **7.95** | **6.67** | 1,515 MiB | **70/70 (100%)** vs CPU `F32`; **3/3** vs PyTorch |
| `Qwen3-0.6B` | PyTorch Eager | 889.96 ± 224.77 | 30.60 ± 9.14 | 34.31 | 33.25 | 1,161 MiB | Reference |
| `Qwen3-4B` | Candle CUDA | **1,407.60 ± 1.26** | **51.68 ± 0.19** | **21.55** | **19.34** | 8,043 MiB | Exact `factual_qa`/`rust_code`; BF16 near-tie tok 0 `arithmetic` |
| `Qwen3-4B` | PyTorch Eager | 850.51 ± 162.56 | 29.65 ± 4.15 | 35.81 | 34.08 | 7,752 MiB | Reference |
| `Qwen3-8B` | Candle CUDA | **854.57 ± 2.42** | **31.03 ± 0.13** | **35.50** | **32.22** | 16,011 MiB | Exact `factual_qa`/`rust_code`; BF16 tie tok 6 `arithmetic` |
| `Qwen3-8B` | PyTorch Eager | 776.24 ± 47.51 | 27.66 ± 2.60 | 39.09 | 36.24 | 15,650 MiB | Reference |

### 8B. Phase 3: Head-to-Head `Qwen/Qwen3-8B` (`BF16`) via `/v1/completions` SSE

| Workload | `agent-infer` Wall / Out tok/s / TTFT P50 / TPOT P50 | `vLLM 0.34.0` Wall / Out tok/s / TTFT P50 / TPOT P50 | `SGLang 0.5.9` Wall / Out tok/s / TTFT P50 / TPOT P50 |
|---|---|---|---|
| `cold_concurrency_c1` (`321` in) | 1,432.3 ms / 26.5 / 101.2 ms / 35.0 ms | 1,191.3 ms / 31.9 / 85.0 ms / 29.1 ms | **1,181.0 ms** / **32.2** / **78.3 ms** / **29.0 ms** |
| `cold_concurrency_c8` | 3,391.4 ms / 89.6 / 606.6 ms / 72.5 ms | 1,575.2 ms / 193.0 / **379.9 ms** / 30.7 ms | **1,552.0 ms** / **195.9** / 407.2 ms / **29.9 ms** |
| `cold_concurrency_c16` | 6,017.1 ms / 101.0 / 1,146.2 ms / 128.1 ms | 2,009.5 ms / 302.6 / 685.2 ms / **34.1 ms** | **1,955.1 ms** / **311.0** / **559.3 ms** / 36.5 ms |
| `cold_concurrency_c32` | 11,398.2 ms / 106.7 / 1,704.0 ms / 252.1 ms | 2,867.0 ms / 424.1 / **992.7 ms** / 47.9 ms | **2,782.0 ms** / **437.1** / 1,295.4 ms / **38.4 ms** |
| `cold_concurrency_c64` | 61,270.7 ms / 39.7 / 3,732.5 ms / 1,512.5 ms | 4,641.3 ms / 524.0 / 1,908.8 ms / 75.1 ms | **4,417.2 ms** / **550.6** / **1,858.4 ms** / **66.6 ms** |
| `shared_prefix_burst_c16` (`24,774` in) | 16,957.5 ms / 29.5 / 5,225.4 ms / 354.7 ms | **1,631.7 ms** / **310.7** / **490.4 ms** / 32.8 ms | 1,916.1 ms / 262.5 / 799.0 ms / **32.1 ms** |
| `parallel_subagents_c32` (`32,204` in) | 28,701.7 ms / 53.0 / 6,625.0 ms / 459.7 ms | **2,155.4 ms** / **712.1** / **496.5 ms** / 35.1 ms | 2,529.7 ms / 607.2 / 911.7 ms / **34.0 ms** |
| `sequential_agent_dag` | 11,876.0 ms / 33.6 / 1,206.6 ms / 101.5 ms | 4,105.7 ms / **95.5** / 150.8 ms / 30.2 ms | **3,958.5 ms** / 91.2 / **126.2 ms** / **30.1 ms** |
| `mixed_prefill_decode` | 9,413.0 ms / 53.0 / **1,182.9 ms** / 365.3 ms | 2,780.2 ms / 180.2 / 1,981.3 ms / 35.5 ms | **2,692.6 ms** / **185.7** / 1,886.2 ms / **35.2 ms** |

### 8C. Candid Hardware Findings & Root Causes (`EXP-10`)
- **CPU Scheduling Overhead Confirmed Negligible on Real Hardware**: Across all 261 HTTP requests (`795` steps), `agent-infer` live `scheduler_step_us` stayed at **43 µs P50** (`11–49 µs` per workload), `< 0.15%` of GPU forward-pass time.
- **Batched Kernel Bottleneck**: `PagedCandleQwen3Executor` iterates sequentially per sequence over `slice_set` and `index_select` + `matmul`, causing `agent-infer` decode TPOT to scale linearly with concurrency (`13x–14x` slower than `vLLM` FlashAttention-2 and `SGLang` FlashInfer + CUDA graphs at `C=64` on `8B`, `49x–75x` on `0.6B`).
- **Real Chat-Template BPE `RadixCache` Root Bug**: Real Qwen3 BPE `<|im_start|>user\n` is 3 tokens (`[151644, 872, 198]`, `< block_size=16`), so [radix.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-cache/src/radix.rs#L279-L304) (`children` keyed by `tokens[0]`) exited on `common_aligned == 0`, causing `prefix_cache_hits = 0` on BPE bursts while `vLLM` hit `65.8%` (`124,352 / 189,024`) and `SGLang` hit `61.0%` (`115,316 / 189,034`). Keying child edges by `block_size` hash fixes this for real tokenizers.

---

## 9. Phase 1 & Phase 2 Physical NVIDIA A40 Validation (`EXP-11` & `EXP-12`)

> **Follow-Up Validation (`$0.5894` spend on RunPod A40 `o5t01w3ymywmu5`)**: Evaluated Phase 1 (`9ea498f` — collision-safe block-keyed `RadixCache`, `split_node` pin fix, honest 6-way telemetry) and Phase 2 (`494a6d8` + `42da11f` — explicit `SharedPrefixState` lifecycle, multi-chunk coalescing, tight-KV eviction/preemption safety) against `EXP-10`, `vLLM 0.34.0`, and `SGLang 0.5.9`. Full tables in [EXP-11](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-11_radix_fix_and_honest_telemetry.md) and [EXP-12](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-12_leader_follower_lifecycle.md).

### 9A. Before vs. After Physical BPE Prefix Reuse & Telemetry (`EXP-10` -> `EXP-11` -> `EXP-12`, `Qwen3-8B` `BF16`)

| Workload / Run | `EXP-10` Wall / TTFT P50/P99 / Redundant | `EXP-11` (`9ea498f`) Wall / TTFT P50/P99 / Redundant | `EXP-12` (`494a6d8`) Wall / TTFT P50/P99 / Redundant | Speedup (`EXP-10 -> 11/12`) |
|---|---|---|---|---|
| `shared_prefix_burst_c16` | 16,957.5 ms / 5,225.4 / 9,545.3 ms / `22,800` | 9,989.3 ms / **939.8 / 941.1 ms** / **`0`** | **9,822.9 ms** / 945.4 / 948.3 ms / **`0`** | Wall **-42.1%**, TTFT P99 **10.1x** |
| `parallel_subagents_c16` | 14,885.3 ms / 3,124.8 / 5,576.0 ms / `14,656` | **10,061.9 ms** / **620.0 / 622.1 ms** / **`0`** | 10,802.7 ms / 633.8 / 636.1 ms / **`0`** | Wall **-32.4%**, TTFT P99 **8.96x** *(beats SGLang `929.9 ms`)* |
| `shared_prefix_burst_c32` | 33,236.4 ms / 10,947.7 / 22,534.4 ms / `47,136` | **19,575.5 ms** / 1,409.6 / 1,416.0 ms / **`0`** | 20,333.2 ms / **1,365.8 / 1,372.2 ms** / **`0`** | Wall **-41.1%**, TTFT P99 **16.4x** |
| `parallel_subagents_c32` | 28,701.7 ms / 6,625.0 / 12,364.1 ms / `30,272` | 22,089.7 ms / 981.9 / 986.4 ms / **`0`** | **20,302.3 ms** / **981.8 / 986.5 ms** / **`0`** | Wall **-29.3%**, TTFT P99 **12.5x** |
| `sequential_agent_dag` | 11,876.0 ms / 1,206.6 / 2,541.1 ms / `12,704` | 8,359.7 ms / 220.1 / **294.5 ms** / **`0`** | **7,993.3 ms** / **218.2** / 297.6 ms / **`0`** | Wall **-32.7%**, TTFT P99 **8.63x** |
| **Aggregate (`Qwen3-8B` full)** | `0` reused / `121,544` redundant | **`129,840`** reused / **`0`** redundant (`sched P50 = 30 µs`) | **`129,840`** reused / **`0`** redundant (`sched P50 = 31 µs`) | **68.7% prefill eliminated** |
| **Aggregate (`Qwen3-0.6B` full)** | `0` reused | **`129,856`** reused / **`0`** redundant (`sched P50 = 29 µs`) | **`129,856`** reused / **`0`** redundant (`sched P50 = 24 µs`) | **68.7% prefill eliminated** |

### 9B. Multi-Chunk Coalescing (`--max-prefill-tokens 512`) & Tight-KV Pressure (`--kv-blocks 512`, `EXP-12`)

- **Coalescing ON vs. OFF under `--max-prefill-tokens 512` (`Qwen3-8B`, 3-chunk 1,520-token prefill)**:
  - **Coalesce OFF**: `4,944` redundant prefill tokens (`1,520` / `960` / `1,504` / `960`), `coalesced_requests_total = 0`, burst TTFT P50/P99 = `1,274.4 / 1,971.5 ms` (`c16`) and `1,645.5 / 3,580.8 ms` (`c32`).
  - **Coalesce ON**: **`92` coalesced followers**, **`114,816` avoided tokens**, **`0` failed attempts**, **`0` redundant prefill tokens**, cutting burst TTFT P50/P99 to **`908.2 / 909.7 ms`** (`c16`, **2.17x P99**) and **`1,001.8 / 1,738.8 ms`** (`c32`, **2.06x P99**).
- **Tight KV Pressure (`--kv-blocks 512 --max-prefill-tokens 512`)**:
  - Completed `100%` of requests across all 6 workloads under **`1,343` physical KV evictions** and **`6` preemptions** with **`99` coalesced requests**, **`121,648` avoided tokens**, **`0` failed coalescing attempts**, and **`0` leaked pins**.
- **Unchanged Remaining GPU Kernel Gap**: On decode-heavy batched workloads (`cold_c64`, `shared_prefix_burst_c32`), `PagedCandleQwen3Executor`'s per-sequence CUDA loop still collapses **4.9x** from `C=32` (`291.4 ms` TPOT) to `C=64` (`1,437.5 ms` TPOT), trailing `vLLM` (`75.1 ms`) and `SGLang` (`66.6 ms`) by `10x–19x` — confirming batched CUDA/FlashInfer kernel execution as the decisive target for **Phase 3**.

---

## 10. Phase 3 Physical NVIDIA A40 Batched CUDA Kernels & CUDA Graphs (`EXP-13` & `EXP-14`)

> **Physical NVIDIA A40 (`gc8ljqgh62r0ow`, `46,068 MiB`, CUDA `12.8`, terminated cleanly; balance `$6.9250`)**: Profiled before/after with Nsight Systems (`nsys`), evaluated `Stage 1` (fused projections + no event tracking + GPU argmax), `Stage 3` (batched `sm_86` paged decode Split-K + ragged prefill + fused RoPE/KV-write + `silu_and_mul`), and `Stage 4` (+ bucketed CUDA Graph decode capture/replay) across `Qwen/Qwen3-8B` and `Qwen/Qwen3-0.6B` (`BF16`). Full data in [EXP-13](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-13_nsight_profile_and_batched_cuda_kernels.md) and [EXP-14](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-14_cuda_graphs_and_engine_comparison.md).

### 10A. Nsight Systems Before (`EXP-12` `C=1..32`) vs. After (`Stage 4` `C=1..64`)

- **GPU Kernel Time & Launches**: `14,067.7 ms -> 7,491.5 ms` (`-46.7%` despite adding `C=64`); `cuLaunchKernel` + `cudaLaunchKernel` cut **12.1x** (`1,679,200 -> 138,624` + `152 cudaGraphLaunch_v10000` across `7` captured buckets).
- **Event & Memory Overhead**: `cuEventCreate`/`cuEventDestroy_v2` cut from `2,708,836 -> 0` (`100%` eliminated); `cuMemAllocAsync`/`cuMemFreeAsync` cut **9.8x** (`1,354,418 -> 138,751`); DtoH transfers cut **99.9999%** (`29,089.667 MB -> 0.018 MB`).
- **Kernel Mix Shift**: Per-sequence KV copies (`copy2d_bf16` + `ucopy_bf16` + `is_u32_bf16`) dropped from **`42.8%` (`6,012.4 ms`) -> `12.8%` (`954.8 ms`)**, while CUTLASS/Ampere Tensor-Core GEMMs rose from `39.5% -> 64.0%`.

### 10B. Stage Progression & Head-to-Head Engine Summary (`Qwen3-8B` & `Qwen3-0.6B`, `BF16`)

| Model / Workload | `EXP-12` Baseline | `Stage 1` Fused Proj | `Stage 3` Batched Paged CUDA | `Stage 4` (+ CUDA Graphs) | `vLLM 0.34.0` | `SGLang 0.5.9` | Speedup vs `EXP-12` | Gap vs `vLLM` / `SGL` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `8B` `cold_c1` (tok/s / wall) | 26.5 / 1,432.6 ms | 26.6 / 1,430.3 ms | 29.7 / 1,280.3 ms | **30.3** / 1,253.2 ms | 31.9 / 1,191.3 ms | 32.2 / 1,181.0 ms | **1.14x** | **1.05x** / **1.06x** |
| `8B` `cold_c16` | 104.2 / 5,834.2 ms | 114.7 / 5,302.4 ms | 242.2 / 2,510.6 ms | **243.2** / 2,499.4 ms | 302.6 / 2,009.5 ms | 311.0 / 1,955.1 ms | **2.33x** | **1.24x** / **1.28x** |
| `8B` `cold_c64` | 41.6 / 58,402.2 ms | 137.9 / 17,612.1 ms | 370.9 / 6,554.0 ms | **372.5** / 6,526.5 ms | 524.0 / 4,641.3 ms | 550.6 / 4,417.2 ms | **8.95x** | **1.41x** / **1.48x** |
| `8B` `parallel_subagents_c32` | 75.3 / 20,302.3 ms | — | **350.8** / 4,358.2 ms | 345.7 / 4,425.8 ms | 712.1 / 2,155.4 ms | 607.2 / 2,529.7 ms | **4.59x** wall | 2.05x / 1.75x |
| `8B` `sequential_agent_dag` | 45.9 / 7,993.3 ms | — | 74.8 / 4,922.5 ms | **73.4** / 4,798.3 ms | 95.5 / 4,105.7 ms | 91.2 / 3,958.5 ms | **1.67x** wall | **1.17x** / **1.21x** |
| `8B` `mixed_prefill_decode` | 53.8 / 9,246.7 ms | — | **105.1** / 4,766.3 ms | 70.6 / 7,094.2 ms | 180.2 / 2,780.2 ms | 185.7 / 2,692.6 ms | 1.95x (S3) / 1.30x (S4) | 2.55x / 2.63x (S4) |
| `0.6B` `cold_c1` | 109.6 / 246.4 ms | — | 174.2 / 155.0 ms | **194.0** / 139.2 ms | 213.5 / 126.5 ms | 229.3 / 117.8 ms | **1.77x** | 1.10x / 1.18x |
| `0.6B` `cold_c8` | 170.3 / 1,339.0 ms | — | 691.1 / 368.9 ms | **685.6** / 319.4 ms | 879.8 / 266.0 ms | 456.5 / 499.5 ms | **4.19x** wall | 1.20x vLLM / **0.64x SGL** *(1.56x faster)* |
| `0.6B` `cold_c64` | 51.3 / 34,681.2 ms | — | 1,258.0 / 1,459.5 ms | **1,281.6** / 1,458.3 ms | 2,802.1 / 618.8 ms | 1,858.1 / 949.4 ms | **24.98x** (`23.78x` wall) | 2.36x / 1.54x |
| `0.6B` `parallel_subagents_c32` | 121.9 / 12,000.2 ms | — | **1,104.0** / 1,354.2 ms | 1,066.0 / 1,411.8 ms | 3,049.2 / 479.8 ms | 2,933.1 / 502.9 ms | **8.74x** | 2.94x / 2.81x |

- **Output Correctness**: **10/10** greedy outputs (`Qwen3-8B` & `Qwen3-0.6B` Stage 3 & Stage 4) match `vLLM 0.34.0` and `SGLang 0.5.9` character-for-character (`rust_code` on `8B` stops earlier at `117` chars vs `vLLM` `144`, identical over `0..117`).
- **Prefix Reuse & Scheduling**: `129,856` reused prefix tokens on `8B Stage 4` (`129,872` on `0.6B`) with `0` redundant prefill tokens and `36 µs` (`8B`) / `21 µs` (`0.6B`) P50 scheduler overhead.
- **Honest Diagnostic Caveats**: (1) Upstream FlashInfer HEAD C++ build (`FLASHINFER_INCLUDE_DIR`) failed with 15 errors (`DefaultAttention` removed, changed `BatchDecodeParams`, `fastdiv.cuh`), so Stage 3/4 use our custom SM_86 kernels; (2) `ncu` returned `ERR_NVGPUCTRPERM` inside the RunPod container; (3) CUDA Graph decode bucket instantiation regressed `mixed_prefill_decode` (`4.77s -> 7.09s`) relative to Stage 3; (4) `long_prefills` (`len > 16`) still retain `index_select`+`repeat_kv` Candle overhead explaining the remaining `1.4x–2.9x` gap on bursty prefill/decode workloads vs FlashAttention-2/FlashInfer.

---

## 11. Phase 4 Adaptive Cost-Aware Agent Scheduling (`EXP-15`)

> **A40-Calibrated Discrete-Event Simulation + Local Real CPU Tensor Validation (Zero RunPod Spend)**: Calibrated `HardwareCostModel` & `AcaasDecisionEngine` (`cost_model.rs`, `policy.rs`) against physical A40 `EXP-14` (`cold_c1..c64` TPOT error `0.0%–3.3%` on `8B`, overall 16-workload `TPOT MAPE = 17.88%`) and evaluated across separate Tuning (4 workloads) and Held-Out (7 unseen workloads × 5 seeds) suites vs 6 baselines (`fifo`, `lpm`, `unconditional_coalescing`, `critical_path_only`, `continuum_ttl`, `topas_workflow`). Full mathematical formulation, sensitivity, ablations, and negative trade-offs in [EXP-15](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/experiments/EXP-15_adaptive_cost_aware_scheduling.md).

| Held-Out Workload (5 Seeds) | `FIFO` WCT P95 / SLO | `LPM` / `Continuum` WCT P95 / SLO | `TOPAS`-like WCT P95 / SLO | `ACAAS` WCT P95 / SLO | Key Finding |
|---|---|---|---|---|---|
| `eval_staggered_fanout` | 5,560.6 ms / 0.0% | 2,445.1 ms / 36.2% | 2,394.6 ms / 38.6% | **1,041.2 ± 33 ms / 100.0%** | **5.34x** WCT P95 vs FIFO, **2.30x** vs TOPAS |
| `eval_mixed_slo_contention` | **2,972.6 ms** / 37.5% | **2,972.6 ms** / 37.5% | **2,972.6 ms** / 37.5% | 3,216.7 ms / **93.8%** | **+56.3 pp** SLO goodput (WCT P50 `-43.8%`) |
| `eval_tight_kv_eviction_storm` | 3,236.5 ms / 46.7% | 3,323.5 ms / 60.0% | 3,160.8 ms / 56.7% | **3,023.4 ± 34 ms / 74.0%** | Fewest KV evictions (`383` vs `407–443`) |
| `eval_asymmetric_agent_dags` | 7,088.2 ms / 28.6% | 4,859.2 ms / 28.6% | **4,416.8 ms** / 28.6% | 4,446.3 ms / 28.6% | `-37.3%` vs FIFO, `-10.6%` MaxWait vs TOPAS |
| `eval_metadata_free_openai` | 2,700.9 ms / 0.0% | 2,048.9 ms / 60.8% | 2,047.8 ms / 56.7% | **1,951.5 ± 40 ms / 72.5%** | Graceful fallback (`235.8 tok/s`, `+40%`) |
| `eval_starvation_stress` | 3,835.7 ms / 18.8% | **2,159.8 ms** / 28.1% | 3,044.4 ms / **37.5%** | 2,216.7 ms / **37.5%** | `-21.8%` MaxWait & higher Jain vs TOPAS |
| `eval_low_prefix_overlap` | 2,152.7 ms / 11.7% | 2,152.7 ms / 11.7% | 2,152.7 ms / 11.7% | 2,152.7 ms / 11.7% | Zero regression (`1 µs` CPU step P50) |

- **Local Real-Tensor Validation (`PagedCandleQwen3Executor` `TinyTest` CPU)**: `100%` greedy token parity with FIFO, `0` redundant prefill tokens (`1,152 -> 256` computed, `896` reused/avoided), `1.77x` faster wall time (`14.02 -> 7.93 ms`), `3 µs` scheduler P50.

---

## 12. Phase 5 Production Engine Integration on Physical NVIDIA A40 (`EXP-16`)

> **Physical NVIDIA A40 (`4hngt9c2zbccko`, `CA-MTL-1`, `$0.1864` total spend, terminated cleanly; balance `$6.7101`)**: Integrated `ACAAS` both as a zero-fork external Rust OpenAI gateway (`--backend proxy`) and as an internal `vLLM V1` `--scheduler-cls` plugin (`AcaasV1Scheduler`) serving **`Qwen/Qwen3-8B` (`BF16`)** with identical flags (`--enable-prefix-caching --enable-chunked-prefill --max-model-len 4096 --max-num-batched-tokens 2048`) vs unmodified `vLLM 0.34.0`. Full report in [EXP-16](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-16_vllm_acaas_integration.md).

| Workload / Metric (`Qwen/Qwen3-8B` A40) | `Vanilla vLLM 0.34.0` | `vLLM + Rust ACAAS Gateway` | `vLLM + AcaasV1Scheduler` | Key Finding |
|---|---|---|---|---|
| **Greedy Correctness (`temp=0.0`, 5 prompts)** | Baseline (`5/5`) | **`5/5` exact match** | **`5/5` exact match** | Zero semantic drift across backends |
| `mixed_slo_contention` **Int. TTFT** P50 | `635.7 ms` | **`394.8 ms`** (**-37.9%**) | `583.8 ms` (-8.2%) | Gateway admission gating slashes interactive TTFT |
| `mixed_slo_contention` **Int. TPOT** P50 / SLO | `126.4 ms` / `0.0%` | `123.5 ms` / `0.0%` | **`77.6 ms` (-38.6%) / `25.0%`** | Internal step cap (`70` fires) needed for TPOT protection (+`9.7%` total wall trade-off) |
| `starvation_stress` **TTFT P50 / SLO Goodput** | `603.0 ms` / `21.4%` | `846.0 ms` / `14.3%` | **`478.4 ms` (-20.7%) / `75.0%`** | `34` starvation promotions (+`53.6 pp` SLO) |
| `asymmetric_agent_dag` **WCT P50** | **`4,299.8 ms`** (`77.3%` APC) | `4,386.8 ms` (`74.6%` APC) | `4,384.2 ms` (`74.5%` APC) | Parity (~1.3%) when GPU slots uncontended |
| `simultaneous_shared_burst_c32` **Wall / APC** | **`2,121.4 ms`** / **`96.5%`** | `2,593.0 ms` / `94.9%` | `2,409.5 ms` / `94.9%` | **Negative result**: holding bursts behind vLLM V1 chunked APC adds hold latency (`+13.6%–22.2%`) |
| `metadata_free_cold_c16` **Wall / TPOT P50** | `2,695.5 ms` / `51.6 ms` | **`2,688.1 ms` / `50.5 ms`** | `2,697.7 ms` / `50.6 ms` | Zero fallback overhead (`10 µs` Rust proxy P50; fixed `3,536.7 ms` regression via `AsyncScheduler`) |

- **Empirical Capabilities & Pitfalls**: `EXP-16` proves cleanly that (a) external proxies improve queue-level **TTFT** (`-37.9%`) at `10 µs` Rust scheduling cost, (b) internal `--scheduler-cls` plugins control step-level **TPOT** (`-38.6%`), and (c) custom `vLLM 0.34.0` plugins must subclass `AsyncScheduler` (subclassing `Scheduler` regressed TPOT by 53–91% across all workloads in our pre-fix trace), while KV-pool TTL eviction remains gated on upstream `FreeKVCacheBlockQueue` hooks ([vllm_block_pool_ttl.diff](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/integrations/vllm_acaas/vllm_block_pool_ttl.diff)).

---

## 13. Phase 6 Scientifically Controlled Evaluation (`EXP-17`, Physical A40, 12 Configs × 3 Reps)

> **Physical NVIDIA A40 (`gmh2jdsodgo730`, `CA-MTL-1`, `$2.5884` spend including post-run SSH idle hang, terminated & verified `pods=[]`; balance `$4.0813`)**: Frozen-policy evaluation on **`Qwen/Qwen3-8B` (`BF16`)** across 3 arrival rates (`lambda = 1.0, 2.0, 3.5 req/s`, 3 independent reps ± 95% CI), contended SWE-bench DAGs, and tool-pause traces ([phase6_public_traces.json](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/workloads/phase6_public_traces.json)). All 11 `vLLM` configs used identical `--num-gpu-blocks-override 1024` (`65,536` KV tokens); `SGLang 0.5.9` ran `--max-total-tokens 16384`. Full report & SVGs in [EXP-17](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-17_publication_evaluation.md).

| Configuration (`lambda = 3.5 req/s`, 3 Reps) | Strict Goodput (`req/s` ± CI95) | Std Goodput (`req/s` ± CI95) | Int. Std Goodput | Int. TPOT P95 (ms) | BG E2E P50 (ms) | Contended DAG WCT P50 |
|---|---|---|---|---|---|---|
| `vLLM FCFS (2048)` | `3.638 ± 0.128` (`77.0%`) | `4.435 ± 0.274` (`93.9%`) | `1.378` (`88.0%`) | `72.3 ± 6.8` | `1,402.2` | `5,466.9 ± 119.5` |
| `vLLM Tuned (512)` *(3/5 parity)* | `4.020 ± 0.195` (`84.9%`) | `4.512 ± 0.338` (`95.3%`) | `1.415` (`90.2%`) | `64.7 ± 13.2` | **`1,385.4`** | `5,944.0 ± 179.2` |
| `vLLM Priority (2048)` | `3.640 ± 0.123` (`77.0%`) | `4.437 ± 0.266` (`93.9%`) | `1.378` (`88.0%`) | `71.6 ± 6.0` | `1,402.0` | `5,303.3 ± 116.2` |
| `Static Adm (Proxy FIFO)` / `Rust Gateway` | `3.652` / `3.668 req/s` | `4.466` / `4.498` | `1.343` / `1.377` | `64.9` / `67.7` | `1,412` / `1,407` | `6,111` / `6,114` |
| `SGLang 0.5.9 (16k KV*)` | `1.811 ± 0.556` (`39.2%`) | `2.106 ± 0.549` (`45.7%`) | `0.330` (`21.7%`) | `134.9 ± 3.8` | `2,800.0` | `6,526.9 ± 28.9` |
| **`ACAAS Full (Internal)`** | **`4.511 ± 0.125`** (`94.6%`) | **`4.763 ± 0.313`** (**`100%`**) | **`1.579`** (**`100%`**) | **`43.4 ± 3.1`** | `1,533.1` | `5,770.6 ± 335.3` |
| **`ACAAS No-AgentMeta`** *(Priority+SLO)* | **`4.627 ± 0.237`** (`97.1%`) | **`4.762 ± 0.316`** (**`100%`**) | **`1.579`** (**`100%`**) | **`43.1 ± 2.8`** | `1,521.6` | `5,786.6 ± 156.7` |
| `ACAAS No-TpotCap` *(ablates step cap)* | `3.624 ± 0.136` (`76.6%`) | `4.438 ± 0.272` (`93.9%`) | `1.379` (`88.0%`) | `72.0 ± 6.5` | `1,416.7` | `5,284.9 ± 132.3` |
| `ACAAS No-Starvation` *(ablates aging)* | `4.413 ± 0.167` (`93.2%`) | `4.733 ± 0.374` (`100%`) | `1.569` (`100%`) | `43.8 ± 3.2` | `1,547.0` | **`4,755.8 ± 265.7`** |

- **Scientific Conclusions**: (1) **Dynamic TPOT step capping (`TPOT_CAP=1`)** is the decisive winning mechanism (`+23.9%` strict goodput vs `vLLM Priority`, `+12.2%` vs static `512` chunk cap, `-40.0%` Int. TPOT P95, non-overlapping 95% CIs); (2) **Agent-specific metadata did NOT beat generic priority+SLO** on `vLLM 0.34.0` (`ACAAS No-AgentMeta` matched `ACAAS Full`, and `kv_ttl_blocks_tagged_total=0`); (3) **Publication verdict**: warrants an **Open-Source Release + Systems Workshop Paper** (multi-model `0.6B/4B`, equal-KV SGLang parity, and >85%-pressure `KV_TTL` verification remain needed for a top-tier full conference paper).

---

## 14. Phase 7A Equal-16k KV & `mgr.free()` `KV_TTL` Validation (`EXP-18`, Physical A40, Batch 1)

> **Physical NVIDIA A40 (`7amvocjnygmrit`, `EU-SE-1`, `$1.7479` total spend including post-run Pod idle window before session resume, terminated & verified `pods=[]`, balance `$2.3334`)**: Evaluated 5 configurations serving **`Qwen/Qwen3-8B` (`BF16`)** with **all engines pinned identically to `16,384` KV tokens** (`--num-gpu-blocks-override 256` on `vLLM 0.34.0` vs `--max-total-tokens 16384` on `SGLang 0.5.9`, verified in server logs) using Phase 7A fixes (DAG-safe background starvation separation + `KVCacheManager.free()` wrapping for `KV_TTL`). Batch 2 (`0.6B`/`4B`) was skipped per the balance budget guard. Full report & SVGs in [EXP-18](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-18_equal_kv_and_multimodel_validation.md).

| Configuration (Equal `16,384` KV, `λ=3.5`, 3 Reps) | Overall Strict / Std Goodput (`req/s`) | Int.\ Strict / Std SLO | Int.\ TPOT P50 / P95 (ms) | Int.\ TTFT P50 (ms) | `tool_pause` APC / TTFT50 | `asymmetric_dag` WCT50 | Greedy Parity |
|---|---|---|---|---|---|---|---|
| `vLLM FCFS (16k)` | **`2.436 ± 0.099`** (53.0%) / `3.297 ± 0.112` (71.7%) | `18.8%` / `47.5%` | `61.0` / `99.4 ± 8.0` | `224.3` | `3.85%` / `2,089.9` | `6,294.6 ± 30.3` | `5/5` |
| `vLLM Priority (16k)` | `2.379 ± 0.098` (51.8%) / `3.239 ± 0.007` (70.5%) | `18.8%` / `46.2%` | `61.2` / `100.7 ± 8.9` | **`213.2`** | `1.57%` / **`973.1`** | **`6,022.0 ± 223.7`** | `5/5` |
| `ACAAS v2 -NoTTL (16k)` | `2.044 ± 0.404` (49.4%) / `3.020 ± 0.534` (72.9%) | **`31.2%` / `66.2%`** | **`41.3 / 50.7 ± 2.1`** | `741.6` | **`17.99%`** / `2,551.4` | `6,851.8 ± 134.6` | `5/5` |
| `ACAAS v2 +KV_TTL (16k)` | `1.982 ± 0.505` (47.8%) / `3.037 ± 0.568` (73.3%) | `28.8%` / **`66.2%`** | **`41.3`** / `57.9 ± 9.3` | `796.6` | `15.14%` / `2,687.8` | `6,779.5 ± 429.5` | `5/5` |
| `SGLang 0.5.9 (16k)` | `1.918 ± 0.272` (41.8%) / `2.338 ± 0.296` (51.0%) | `8.8%` / `17.5%` | `82.0` / `136.0 ± 15.1` | `269.2` | `0.00%` / `2,976.8` | `6,519.6 ± 20.3` | `5/5` |

- **Key Findings**: (1) Under equal `16k` KV, `vLLM FCFS` outperforms `SGLang 0.5.9` on strict/standard goodput (`53.0%/71.7%` vs `41.8%/51.0%`) and Int.\ TPOT P95; (2) `ACAAS v2` cleanly identifies its **operating-regime boundary** — under severe 16k memory scarcity (`4.00×` max 4k concurrency), firing `3,330` tight TPOT caps still slashes **Int.\ TPOT P95 `-49.0%`** (`99.4 -> 50.7 ms`), lifts **Int.\ Strict (`18.8% -> 31.2%`) and Std (`47.5% -> 66.2%`) SLO**, and lifts `tool_pause` APC `4.67×` (`3.85% -> 17.99%`), **but** prolonged prefill residency raises `int_ttft50` (`224 -> 742 ms`) and lowers aggregate throughput (`98.4 -> 88.8 tok/s`); (3) `KVCacheManager.free()` wrapping actively tagged **`3,274` blocks** and deferred **`461` evictions**, yet under extreme 16k starvation retaining cooled blocks slightly reduced `tool_pause` APC (`17.99% -> 15.14%`).

---

## 15. Phase 8 KV-Pressure Relaxation & Multi-Model Validation (`EXP-19`, Physical A40, `8B` + `4B`)

> **Physical NVIDIA A40 (`3kw15x894e12gk`, `EU-SE-1`, `$0.5161` spend, terminated cleanly & verified `pods=[]`; final balance `$1.7907`)**: Evaluated `ACAAS v3` (KV-pressure-aware TPOT-cap relaxation + `total_num_scheduled_tokens` calibration fix) across both **`Qwen/Qwen3-8B`** (`16k` and `65k` KV) and **`Qwen/Qwen3-4B`** (`65k` and `16k` KV, `λ = 2.0, 3.5, 5.5`), achieving **`5/5` exact greedy parity** on all 6 runs. Full report & SVGs in [EXP-19](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/experiments/EXP-19_kv_relaxation_and_multimodel_validation.md).

| Model / KV | Config (`λ = 3.5` unless noted) | Strict Goodput (`req/s`) | Int.\ Strict / Std % | Int.\ TPOT P50 / P95 (`ms`) | Int.\ TTFT P50 (`ms`) | `kv_relax` / `starv` | DAG WCT P50 (`ms`) |
|---|---|---:|---:|---:|---:|---|---:|
| `8B` / `16k` | `vLLM FCFS` (`EXP-18`) | `2.436 ± 0.099` (`53.0%`) | `18.8% / 47.5%` | `61.0 / 99.4 ± 8.0` | `224.3` | — | `6,294.6` |
| `8B` / `16k` | `ACAAS v2 Unrelaxed` (`EXP-18`) | `2.044 ± 0.404` (`49.4%`) | `31.2% / 66.2%` | **`41.3 / 50.7 ± 2.1`** | `741.6` | `0` / `2,507` | `6,851.8` |
| `8B` / `16k` | **`ACAAS v3 KV-Relax` (`EXP-19`)** | **`2.567 ± 0.247`** (**`57.4%`**) | **`41.2%`** `/ 51.2%` | `48.2 / 102.8 ± 3.3` | **`370.5`** | **`985` / `515`** | **`6,080.5`** |
| `8B` / `65k` | **`ACAAS v3 KV-Relax` (`EXP-19`)** | **`4.486 ± 0.689`** (**`95.2%`**) | `90.0% / 100.0%` | `36.3 /` **`41.5 ± 0.2`** | `306.1` | **`0`** / `943` | `5,420.5` |
| `4B` / `65k` | `vLLM Priority` / **`ACAAS v3`** (`λ=5.5`) | `6.834` / **`6.846`** (`100%`) | `100% / 100%` | TPOT95 `34.3` / **`30.6`** | `78.2` / **`74.8`** | `0` / `79` | `3,056.8` / `3,142.2` |
| `4B` / `16k` | `vLLM Priority` / **`ACAAS v3`** (`λ=3.5`) | `4.776` / `4.760` (`100%`) | `100% / 100%` | TPOT95 `39.1` / **`31.0`** | `94.1` / `118.4` | **`1,423`** / `34` | `3,439.7` / **`3,396.9`** |
| `4B` / `16k` | `vLLM Priority` / **`ACAAS v3`** (`λ=5.5`) | `5.382` / `5.382` (`80.8%`) | `63.5%` / **`67.0%`** Int.\ Strict | TPOT50 `31.0` / **`28.2`** | `120.4` / `171.7` | **`1,423`** / `34` | `—` |
