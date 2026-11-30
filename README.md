# `agent-infer` & `vllm-acaas`: Agent-Aware LLM Serving & Step-Level TPOT-SLO Scheduling

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

`agent-infer` combines a **9-crate Rust continuous-batching LLM runtime + CUDA/Metal paged-attention backend** with **`vllm-acaas`**, a zero-fork `--scheduler-cls` plugin for unmodified **vLLM V1 (`0.34.0`)** implementing **Adaptive Cost-Aware Agent Scheduling (`ACAAS`)**.

Across controlled physical **NVIDIA A40 (48 GB)** evaluations against tuned `vLLM 0.34.0` (including native `--scheduling-policy priority`, `512`-token chunking, and static admission control) and `SGLang 0.5.9`:
- **Dynamic step-level TPOT prefill capping (`vllm-acaas`)** delivers **+23.9% higher strict SLO goodput** than native `vLLM Priority` (`4.511 ± 0.125` vs `3.640 ± 0.123 req/s` at $\lambda = 3.5$, non-overlapping 95% CIs) and **+12.2% over static `512`-chunk tuning** (`4.020 ± 0.195 req/s`), cutting interactive TPOT P95 by **-40.0%** (`72.3 → 43.4 ms`) while maintaining higher overall throughput (`103.3` vs `102.4 tok/s`).
- **Pure-Rust engine (`Stage 4` CUDA Graphs + `sm_86` paged kernels)** speeds up `Qwen3-8B` (`C=64`) by **8.95×** (`372.5 tok/s`) and `Qwen3-0.6B` (`C=64`) by **24.98×** (`1,281.6 tok/s`, outperforming `SGLang 0.5.9` by `1.56×` at `C=8`), while maintaining a `21–43 µs` control-plane step and `57.5 ns` zero-serde SSE framing.
- **Explicit negative results & scope boundaries** are documented throughout: generic priority+SLO (`No-AgentMeta`) statistically matched `ACAAS Full` under saturated `vLLM V1` workloads (`H7` rejected in `EXP-17`), external proxies cannot bound in-flight prefill chunk TPOT interference, and prefix coalescing should be disabled when native chunked APC already achieves high hit rates.

---

## Quickstart 1: Zero-Fork `vllm-acaas` Plugin on Unmodified vLLM V1

See [integrations/vllm_acaas/README.md](integrations/vllm_acaas/README.md) for package packaging and options.

```bash
pip install ./integrations/vllm_acaas

ACAAS_MODEL_ID="Qwen/Qwen3-8B" \
ACAAS_ENABLE_COALESCE=0 \
ACAAS_ENABLE_TPOT_CAP=1 \
ACAAS_ENABLE_KV_TTL=1 \
vllm serve Qwen/Qwen3-8B \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --scheduler-cls vllm_acaas.acaas_scheduler.AcaasV1Scheduler
```

Optional per-request hints are passed cleanly via OpenAI `vllm_xargs` (e.g., `tpot_slo_ms`, `ttft_slo_ms`, `expected_tool_pause_ms`) and `priority`. Unannotated OpenAI traffic incurs `< 0.1%` overhead (`EXP-16`).

---

## Quickstart 2: Pure-Rust Runtime & Proxy Gateway (CPU / Metal / CUDA)

```bash
# 1. Run Rust unit & scheduler tests (CPU)
cargo test --workspace

# 2. Run vllm-acaas & cross-language Rust<->Python parity tests
python3 -m unittest discover -s integrations/vllm_acaas -p "test_*.py" -v

# 3. Start Rust OpenAI Server (Simulated A40/H100 Roofline or Apple Metal Candle)
cargo run --release -p inference-server -- \
  --backend simulated --sim-mode calibrated --overlap --scheduling-policy acaas

# Or on Apple Metal (tiny-test or local Qwen3 safetensors):
cargo run --release --features metal -p inference-server -- \
  --backend candle --device metal --model-preset tiny-test --scheduling-policy acaas

# Or as an external Rust ACAAS admission proxy in front of vLLM/SGLang:
cargo run --release -p inference-server -- \
  --backend proxy --upstream-url http://127.0.0.1:8000 --upstream-engine vllm \
  --model-preset qwen3-8b --scheduling-policy acaas --port 8080
```

On NVIDIA CUDA (`sm_86+`), build with `--features cuda` (`--backend candle --device cuda`).

---

## Workspace & Artifact Structure

```text
crates/
├── inference-memory       # O(1) BlockPool, refcounts, watermarks, Host/CUDA PinnedStagingPool
├── inference-metrics      # HdrHistogram latencies, GoodputTracker, Prometheus /metrics
├── inference-tokenizer    # FastByteTokenizer, HfTokenizer, StreamingDetokenizer
├── inference-cache        # CacheNamespaceKey, block-safe Arena RadixCache, PagedBlockTable
├── inference-agent        # AgentMetadata, AgentDagManager (critical-path DP), CacheAwareRouter
├── inference-executor     # ModelExecutor trait, CUDA sm_86 kernels + CUDA Graphs, Candle, Proxy, Sim
├── inference-scheduler    # ContinuousBatchScheduler, HardwareCostModel, AcaasDecisionEngine
├── inference-server       # Axum + Tokio OpenAI REST/SSE server & CLI
└── inference-bench        # 16 workloads, Criterion suite, A/B ablations, Phase 4 sim & HTTP loadgen

integrations/vllm_acaas/   # Zero-fork vLLM V1 AsyncScheduler plugin (`pip install -e .`) + unit tests
paper/                     # Workshop/arXiv LaTeX paper source (`main.tex`, `references.bib`, `README.md`)
experiments/               # Chronological verified experiment logs (`EXP-06` .. `EXP-18`)
scripts/                   # Benchmark runners (`benchmark_phase6.py`), Pareto & profiling analyzers
```

---

## Summary of Physical NVIDIA A40 (48 GB) Milestones

| Phase / Exp | Focus | Key Measured Result | Report |
|---|---|---|---|
| **Phase 1–2 (`EXP-11..12`)** | Sub-block Radix collision fix + `SharedPrefixState` lifecycle | `68.7%` prefix reuse (`0` redundant prefill), `10.1×` burst TTFT P99 speedup; `0` pin leaks under `1,343` tight-KV evictions | [EXP-11](experiments/EXP-11_radix_fix_and_honest_telemetry.md) · [EXP-12](experiments/EXP-12_leader_follower_lifecycle.md) |
| **Phase 3 (`EXP-13..14`)** | Batched CUDA kernels (`sm_86` Split-K FlashDecoding, RoPE+KV, SiLU+Mul) + bucketed CUDA Graphs | `nsys` kernel launches **-12.1×**, DtoH `29.1 GB → 18 KB`; `8B C=64` **8.95×** (`372.5 tok/s`); `0.6B C=64` **24.98×** (`1,281.6 tok/s`) | [EXP-13](experiments/EXP-13_nsight_profile_and_batched_cuda_kernels.md) · [EXP-14](experiments/EXP-14_cuda_graphs_and_engine_comparison.md) |
| **Phase 4 (`EXP-15`)** | A40-calibrated `ACAAS` cost model (`17.88%` MAPE) + 7×5 held-out sim | Held-out WCT P95 **5.34× vs FIFO**, mixed-SLO goodput **37.5% → 93.8%**, `100%` CPU tensor parity | [EXP-15](experiments/EXP-15_adaptive_cost_aware_scheduling.md) |
| **Phase 5 (`EXP-16`)** | Rust ACAAS Proxy vs Internal `AcaasV1Scheduler` (`vLLM 0.34.0`) | Gateway Int. TTFT **-37.9%**; Internal Int. TPOT **-38.6%** (`0%→25%` SLO); starvation goodput **21.4%→75.0%**; `AsyncScheduler` pitfall diagnosed | [EXP-16](experiments/EXP-16_vllm_acaas_integration.md) |
| **Phase 6 (`EXP-17`)** | 12-config frozen evaluation (3 reps ± 95% CIs, ablations, SWE-bench/Exgentic) | `ACAAS Full` **`4.511±0.125 req/s`** strict goodput (**+23.9% vs `vLLM Priority`**, **+12.2% vs static `512`**), `-40%` Int. TPOT P95; **H7 rejected** | [EXP-17](experiments/EXP-17_publication_evaluation.md) |
| **Phase 7A (`EXP-18`)** | Equal-16k KV (`256` blks vs `SGLang`), DAG-safe starvation, `mgr.free()` `KV_TTL` | Equal-16k `vLLM` > `SGLang`; `ACAAS v2` **-49%** Int.\ TPOT P95 (`50.7ms`), **+12.4pp** Int.\ Strict & **+20.0pp** Int.\ Std SLO, **4.67×** `tool_pause` APC (`17.99%`), `KV_TTL` `3,274` blocks tagged; tight-KV TTFT boundary & negative pinning tradeoff documented | [EXP-18](experiments/EXP-18_equal_kv_and_multimodel_validation.md) |
| **Phase 8 (`EXP-19`)** | KV-pressure-relaxed TPOT cap (`ACAAS v3`) + multi-model (`Qwen3-8B` & `Qwen3-4B`) | `8B 16k`: **#1 strict goodput (`2.567 req/s`, `57.4%`)**, Int.\ Strict SLO **`41.2%` (`2.19×` Priority)**, `int_ttft50` halved (`741.6→370.5ms`), `starv -4.9×`; `65k` zero regression (`kv_relax=0`, `95.2%`); `4B` TPOT95 `-12.5%..-20.7%` | [EXP-19](experiments/EXP-19_kv_relaxation_and_multimodel_validation.md) |

---

## Documentation & Research Index

- [paper/main.tex](paper/main.tex) — Technical paper draft + BibTeX & reproduction guide ([paper/README.md](paper/README.md))
- [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) — Complete Apple M3 Pro & physical NVIDIA A40 benchmark tables
- [RESEARCH_HYPOTHESES.md](RESEARCH_HYPOTHESES.md) — Explicit support / rejection verdicts across `H1`–`H7`
- [NOVELTY_MATRIX.md](NOVELTY_MATRIX.md) & [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) — Prior-art positioning (`vLLM`, `SGLang`, `Sarathi-Serve`, `Parrot`, `Autellix`, `KVFlow`, `Continuum`, `TOPAS`, `CacheScout`)
- [ARCHITECTURE.md](ARCHITECTURE.md) & [BOTTLENECK_ANALYSIS.md](BOTTLENECK_ANALYSIS.md)
