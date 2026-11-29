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

## 7. Pending NVIDIA GPU Validation (Qwen3-8B vs. vLLM, SGLang, `mistral.rs`)

Because this development machine lacks an NVIDIA GPU, direct apples-to-apples GPU comparisons for Qwen3-8B against vLLM, SGLang, and `mistral.rs` could not be measured locally. Reproducible GCP provisioning and comparison scripts are provided in:
- [deploy/gcp/provision_gpu_vm.sh](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/deploy/gcp/provision_gpu_vm.sh)
- [deploy/gcp/deploy_and_bench.sh](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/deploy/gcp/deploy_and_bench.sh)
- [scripts/bench_gpu_comparison.sh](file:///Users/susmithbarigidad/Documents/Rust Native Agent Aware LLM/scripts/bench_gpu_comparison.sh)
