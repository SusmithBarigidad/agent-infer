# EXP-08: Corrected Apples-to-Apples Python vs Rust Control-Plane Parity Benchmark

## Motivation (Fixing Prior Methodology Flaw)
The initial baseline comparison (`scripts/profile_python_vs_rust.py` vs Criterion `core_benchmarks.rs`) had three methodological flaws that prevented rigorous statistical interpretation:
1. **Unmatched operations in scheduler steps**: `PyScheduler.step()` only iterated an already-running decode list with naive list pops, whereas `ContinuousBatchScheduler::prepare_step()` also ran `RadixCache::match_prefix`, KV `BlockPool` refcounting, coalescing eligibility gates, and `ExecutionBatch` construction. Conversely, Criterion isolated small subsets differently from Python's full loop.
2. **Unmatched summary statistics**: Python reported `P50 / P95 / P99 / Mean` from a single sample set without confidence intervals, while early comparison tables juxtaposed Python `mean` against Rust `P50` / `P99`.
3. **Different iteration counts and warmup/measurement structures**: No repeated multi-trial Student-t confidence intervals across identical iteration counts.

## Corrected Experimental Design
Both harnesses now execute the **exact same 3 operations**, with identical setups, identical iteration counts per trial, and `10` independent trials reporting `Mean ± 95% Student-t CI` (`t_0.975,9 = 2.262`) for **matched percentiles (`P50`, `P95`, `P99`, `Mean`)**:

1. **`radix_match_2k_64b`** (500 lookups/trial × 10 trials):
   - 64 branches in `RadixCache` sharing a 2,048-token prefix (`128 × 16`-token blocks) plus 256 unique branch tokens (`2,304` total cached tokens per branch). Query appends 16 tail tokens (`matched == 2304`). Note: Rust's timed region even includes `BlockPool::inc_ref` on all matched blocks, while Python's does not.
2. **`full_sched_step_c{1,8,32,64,128,256}`** (200 steps/trial × 10 trials):
   - Realistic mixed step with `(C - 1)` active decode sequences (`computed = 512`) and `1` newly waiting sequence sharing a pre-warmed 512-token prefix in `RadixCache` plus 32 uncached tokens. Both Python and Rust execute: (a) decode step capacity check & block allocation for `(C - 1)` running sequences, (b) `RadixCache::match_prefix` on the arriving request, (c) suffix `BlockPool` allocation, and (d) full batch descriptor construction (`batch` of size `C`).
3. **`sse_json_chunk`** (2,000 serializations/trial × 10 trials):
   - OpenAI `chat.completion.chunk` JSON payload formatting per streamed token (90% regular ASCII tokens `" token"`, 10% escaped tokens `"line\n\"x\""`). Compares Python `json.dumps(..., separators=(",", ":"))` against Rust `inference_server::sse::format_chat_sse_chunk`.

Commands run on Apple M3 Pro (macOS Darwin arm64):
- Python (`python3 3.15`): `python3 scripts/profile_python_vs_rust.py --parity --trials 10`
- Rust (`--release`): `cargo run --release -p inference-bench -- parity-bench --trials 10`

## Measured Results (10 Trials, Matched Percentiles ± 95% CI)

### Python Control-Plane Mirror (`scripts/profile_python_vs_rust.py --parity --trials 10`)

| Operation | Trials | P50 us (95% CI) | P95 us (95% CI) | P99 us (95% CI) | Mean us (95% CI) |
|---|---:|---:|---:|---:|---:|
| radix_match_2k_64b | 10 | 48.28 ± 0.95 | 57.09 ± 1.77 | 63.41 ± 2.26 | 49.24 ± 0.61 |
| full_sched_step_c1 | 10 | 10.20 ± 0.13 | 11.80 ± 0.69 | 14.18 ± 0.99 | 10.37 ± 0.17 |
| full_sched_step_c8 | 10 | 12.40 ± 0.18 | 14.87 ± 0.71 | 18.55 ± 1.02 | 12.88 ± 0.25 |
| full_sched_step_c32 | 10 | 20.79 ± 0.40 | 24.05 ± 0.81 | 28.40 ± 0.90 | 21.91 ± 0.68 |
| full_sched_step_c64 | 10 | 31.95 ± 0.57 | 36.91 ± 1.14 | 41.88 ± 0.90 | 32.98 ± 0.56 |
| full_sched_step_c128 | 10 | 54.57 ± 1.01 | 63.50 ± 0.60 | 69.72 ± 1.56 | 55.58 ± 0.66 |
| full_sched_step_c256 | 10 | 99.14 ± 1.63 | 115.08 ± 2.01 | 127.97 ± 5.53 | 101.21 ± 1.03 |
| sse_json_chunk | 10 | 1.67 ± 0.05 | 1.92 ± 0.15 | 2.12 ± 0.23 | 1.71 ± 0.04 |

### Rust Control-Plane (`cargo run --release -p inference-bench -- parity-bench --trials 10`)

| Operation | Trials | P50 us (95% CI) | P95 us (95% CI) | P99 us (95% CI) | Mean us (95% CI) |
|---|---:|---:|---:|---:|---:|
| radix_match_2k_64b | 10 | 2.55 ± 0.22 | 2.81 ± 0.28 | 3.20 ± 0.78 | 2.58 ± 0.24 |
| full_sched_step_c1 | 10 | 1.24 ± 0.13 | 1.42 ± 0.22 | 1.75 ± 0.54 | 1.26 ± 0.14 |
| full_sched_step_c8 | 10 | 1.43 ± 0.09 | 1.59 ± 0.11 | 1.89 ± 0.20 | 1.45 ± 0.09 |
| full_sched_step_c32 | 10 | 1.91 ± 0.01 | 2.19 ± 0.08 | 2.68 ± 0.11 | 1.96 ± 0.02 |
| full_sched_step_c64 | 10 | 2.63 ± 0.01 | 2.95 ± 0.03 | 3.51 ± 0.19 | 2.68 ± 0.02 |
| full_sched_step_c128 | 10 | 4.56 ± 0.11 | 6.30 ± 2.08 | 7.64 ± 2.36 | 4.76 ± 0.20 |
| full_sched_step_c256 | 10 | 8.43 ± 0.18 | 9.48 ± 0.55 | 11.58 ± 0.81 | 8.58 ± 0.11 |
| sse_json_chunk | 10 | 0.04 ± 0.00 | 0.07 ± 0.02 | 0.08 ± 0.00 | 0.04 ± 0.00 |

### Side-by-Side Speedup Summary (Matched Statistics)

| Operation | P50 Speedup | P99 Speedup | Mean Speedup |
|---|---:|---:|---:|
| radix_match_2k_64b | 18.9x | 19.8x | 19.1x |
| full_sched_step_c1 | 8.2x | 8.1x | 8.2x |
| full_sched_step_c8 | 8.7x | 9.8x | 8.9x |
| full_sched_step_c32 | 10.9x | 10.6x | 11.2x |
| full_sched_step_c64 | 12.1x | 11.9x | 12.3x |
| full_sched_step_c128 | 12.0x | 9.1x | 11.7x |
| full_sched_step_c256 | 11.8x | 11.1x | 11.8x |
| sse_json_chunk | 41.8x | 26.5x | 42.8x |

## Conclusions & Scope Disclaimer
- Under matched full-step operations and matched percentile statistics across 10 trials, Rust reduces CPU control-plane latency by **8.2x–12.1x at P50** (**8.1x–11.9x at P99**) for full continuous batching (`C = 1..256`), **18.9x at P50** (**19.8x at P99**) for 2,048-token `RadixCache` prefix matching, and **41.8x at P50** (`1.67 us -> 0.04 us`) for SSE chunk formatting.
- Even at `C = 256` active sequences, a complete Rust `ContinuousBatchScheduler::prepare_step()` finishes in **`8.43 ± 0.18 us` P50 (`11.58 ± 0.81 us` P99)** compared to **`99.14 ± 1.63 us` P50 (`127.97 ± 5.53 us` P99)** in the Python mirror.
- *Scope note*: This experiment compares single-process CPU control-plane components against a pure-Python mirror (`scripts/profile_python_vs_rust.py`) on Apple M3 Pro ARM64; it is **not** a GPU benchmark against full production vLLM or SGLang C++/CUDA deployments on NVIDIA hardware.
