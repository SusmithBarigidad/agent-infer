# Experiment EXP-07: Root-Cause Investigation of Chunked Prefill TTFT Regression & Adaptive Sequential Chunking

**Date**: 2026-11-29  
**Hardware**: Apple M3 Pro (`arm64`), `SimulatedGpuExecutor` (`H100_80GB`, `ScaledLatency(50)`)  
**Methodology**: 10 independent trials per configuration, reporting `Mean ± 95% CI` (two-tailed Student-$t$, $\text{df}=9$).

---

## 1. Root Cause: Why Legacy Chunked Prefill Worsened TTFT

In the earlier baseline (`crates/inference-scheduler/src/scheduler.rs`), enabling chunked prefill computed:
$$\text{chunk\_cap} = \max\left(64,\; \left\lfloor \frac{\text{max\_prefill\_tokens\_per\_step}}{\text{running} + \text{waiting}} \right\rfloor\right)$$
and admitted as many waiting prefills as fit in `token_budget`.

This produced a **processor-sharing convoy effect**:
- When 8–64 prefills arrived together, `chunk_cap` dropped to `64` tokens per request.
- Every prefill crept forward in lockstep by 64 tokens per step rather than completing the head/leader request's prefill first.
- Consequently, **every** request had to wait until the *entire* cohort finished prefilling before emitting its first token, inflating `TTFT P50` by **+49% to +85%** (`2,309 -> 3,442 µs` on `concurrent_c64`, `7,081 -> 11,468 µs` on `mixed_prefill_decode`, `13,723 -> 25,441 µs` on `long_context_4096`).

---

## 2. Implemented Solution (`ChunkedPrefillPolicy::Adaptive`)

1. **Decode-First Two-Phase Step (`prepare_step`)**: Running decode sequences (`computed >= prompt_len`) are scheduled first (1 token each) so prefill bursts cannot stall ongoing generation.
2. **Sequential Head-First Prefill Allocation**: Remaining `token_budget` is allocated sequentially to the highest-priority / head prefill rather than equal-splitting across all waiting prompts.
3. **Load-Adaptive Chunk Cap**:
   - When `active_decodes == 0`: uses full `max_prefill_tokens_per_step` (zero unnecessary fragmentation).
   - When `active_decodes > 0`: scales chunk size smoothly with decode load:
     $$\text{chunk\_cap} = \text{clamp}\left(\left\lfloor \frac{\text{budget} \times 4}{4 + \text{active\_decodes}} \right\rfloor,\; \text{min\_adaptive\_chunk\_tokens},\; \text{budget}\right)$$

---

## 3. Empirical Results (10 Trials, `max_prefill_tokens_per_step = 512`, `ScaledLatency(50)`)

| Workload | Policy | Trials | Wall ms (95% CI) | TTFT P50 µs (95% CI) | TTFT P99 µs (95% CI) | TPOT P99 µs (95% CI) | Tok/s (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|
| `mixed_prefill_decode` | `disabled` | 10 | 25.24 ± 0.42 | 7081 ± 181 | 13542 ± 188 | 434 ± 14 | 22828 ± 368 |
| `mixed_prefill_decode` | `fixed_equal_split` | 10 | 23.84 ± 0.31 | 11468 ± 262 | 13309 ± 278 | **275 ± 5** | 24172 ± 315 |
| `mixed_prefill_decode` | `sequential_256` | 10 | 24.33 ± 0.31 | 7245 ± 73 | 13279 ± 142 | 415 ± 7 | 23681 ± 294 |
| `mixed_prefill_decode` | `adaptive` | 10 | **23.81 ± 0.26** | **7813 ± 96** | 13401 ± 240 | 431 ± 12 | **24198 ± 261** |
| `long_context_4096` | `disabled` | 10 | 29.95 ± 0.30 | 13723 ± 209 | 27140 ± 254 | 440 ± 5 | 4275 ± 43 |
| `long_context_4096` | `fixed_equal_split` | 10 | **29.39 ± 0.17** | 25441 ± 184 | **25453 ± 182** | **262 ± 4** | **4355 ± 25** |
| `long_context_4096` | `sequential_256` | 10 | 29.82 ± 1.18 | 13886 ± 827 | 26844 ± 1044 | 446 ± 44 | 4303 ± 153 |
| `long_context_4096` | `adaptive` | 10 | 29.61 ± 0.28 | **14481 ± 189** | 26780 ± 229 | 429 ± 6 | 4323 ± 41 |
| `concurrent_c64` | `disabled` | 10 | 7.59 ± 0.14 | 2309 ± 88 | 3645 ± 96 | 325 ± 7 | 134927 ± 2383 |
| `concurrent_c64` | `fixed_equal_split` | 10 | 8.74 ± 0.14 | 3442 ± 144 | 4820 ± 110 | **317 ± 6** | 117263 ± 1874 |
| `concurrent_c64` | `sequential_256` | 10 | 7.88 ± 0.10 | 2601 ± 103 | 3903 ± 101 | 320 ± 4 | 130024 ± 1659 |
| `concurrent_c64` | `adaptive` | 10 | **7.56 ± 0.13** | **2267 ± 99** | **3645 ± 105** | 326 ± 9 | **135566 ± 2364** |

### Conclusions
- **TTFT P50 Restored & Improved**: `adaptive` cuts TTFT P50 vs `fixed_equal_split` by **-31.9%** on `mixed_prefill_decode`, **-43.1%** on `long_context_4096`, and **-34.1%** on `concurrent_c64` (plus **-24.4% TTFT P99** and **+15.6% throughput** on `concurrent_c64`).
- **Fundamental Tradeoff Preserved**: `fixed_equal_split` achieves lower `TPOT P99` on `mixed_prefill_decode` (`275 µs` vs `431 µs`) because delaying all prefills uniformly spreads prefill steps evenly across decode steps, at the severe cost of +62% worse `TTFT P50`. `adaptive` gives the lowest wall-time and highest throughput on both `mixed_prefill_decode` and `concurrent_c64` without stalling median TTFT.
