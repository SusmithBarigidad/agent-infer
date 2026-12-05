# `agent-infer` & `vllm-acaas`: Adaptive Cost-Aware Scheduling for Mixed-SLO Agentic LLM Serving

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24853157.svg)](https://doi.org/10.5281/zenodo.24853157)

**`agent-infer`** combines a **9-crate Rust continuous-batching LLM runtime + CUDA/Metal paged-attention backend** with **`vllm-acaas`**, a zero-fork `--scheduler-cls` plugin for unmodified **vLLM V1 (`0.34.0`)** implementing **Adaptive Cost-Aware Agent Scheduling (`ACAAS`)**.

Across controlled physical **NVIDIA A40 (48 GB)** evaluations against tuned `vLLM 0.34.0` (FCFS, native `--scheduling-policy priority`, `512`-token chunking, and static admission control) and `SGLang 0.5.9`:
- **Dynamic step-level TPOT prefill capping (`vllm-acaas`, `65k` KV, `EXP-17`)** delivers **+23.9% higher strict SLO goodput** than native `vLLM Priority` (`4.511 ± 0.125` vs `3.640 ± 0.123 req/s` at $\lambda = 3.5$, non-overlapping 95% CIs) and **+12.2% over static `512`-chunk tuning** (`4.020 ± 0.195 req/s`), cutting interactive TPOT P95 by **-40.0%** (`72.3 → 43.4 ms`) with **`5/5` greedy output parity**.
- **KV-pressure-aware TPOT-cap relaxation (`ACAAS v3`, equal `16k` KV, `EXP-19`)** solves tight-KV prefill residency queues (`int_ttft50` `741.6 → 370.5 ms`, starvation promotions `-4.9×`), raises interactive strict SLO attainment to **`41.2%`** (**`2.19×`** over `vLLM FCFS`/`Priority` `18.8%`), achieves the **highest strict goodput among all equal-16k engines (`2.567 ± 0.247 req/s`, `57.4%`)**, keeps zero regression under `65k` KV (`kv_relax = 0`, `95.2%` strict), and generalizes cleanly to **`Qwen/Qwen3-4B`** (`-12.5%` to `-20.7%` Int.\ TPOT P95).
- **Pure-Rust CUDA engine (`Stage 4` CUDA Graphs + `sm_86` paged kernels, `EXP-14`)** speeds up `Qwen3-8B` (`C=64`) by **8.95×** (`372.5 tok/s`) and `Qwen3-0.6B` (`C=64`) by **24.98×** (`1,281.6 tok/s`, `1.56×` faster than `SGLang` at `C=8`) with `21–36 µs` scheduling P50 and `57.5 ns` SSE framing.
- **Honest negative findings** are documented throughout: external HTTP proxies cannot bound intra-step TPOT (`EXP-16`), redundant prefix coalescing hurts behind `vLLM V1` chunked APC (`EXP-16`), generic priority+SLO (`No-AgentMeta`) matched full agent metadata under saturation (`EXP-17`), and naive `KV_TTL` pinning hurts when working set exceeds a `16k` KV pool (`EXP-18`).

---

## Key A40 Benchmark Curves (`Qwen/Qwen3-8B`, 3 Reps)

![EXP-17 Strict SLO Goodput vs Arrival Rate](results/runpod_a40_exp17/pareto/pareto_goodput_vs_lambda.svg)

![EXP-18 vs EXP-19 Equal-16k KV Relaxation Trade-off](results/runpod_a40_exp19/pareto/exp19_8b_16k_kvrelax_comparison.svg)

---

## How to Use

### Option 1: Zero-Fork `vllm-acaas` Plugin on Unmodified vLLM V1

1. **Install `vllm-acaas` alongside vLLM (`0.16.0+` / `0.34.0` tested):**
   ```bash
   pip install "git+https://github.com/SusmithBarigidad/agent-infer.git#subdirectory=integrations/vllm_acaas"
   # Or from a local clone:
   git clone https://github.com/SusmithBarigidad/agent-infer.git
   cd agent-infer && pip install ./integrations/vllm_acaas
   ```

2. **Start `vllm serve` with `AcaasV1Scheduler`:**
   ```bash
   ACAAS_MODEL_ID="Qwen/Qwen3-8B" \
   ACAAS_ENABLE_COALESCE=0 \
   ACAAS_ENABLE_TPOT_CAP=1 \
   ACAAS_ENABLE_KV_RELAX=1 \
   ACAAS_ENABLE_KV_TTL=0 \
   vllm serve Qwen/Qwen3-8B \
     --enable-prefix-caching \
     --enable-chunked-prefill \
     --max-num-batched-tokens 2048 \
     --scheduler-cls vllm_acaas.acaas_scheduler.AcaasV1Scheduler \
     --port 8000
   ```

3. **Send mixed-SLO OpenAI requests (optional `vllm_xargs`):**
   ```bash
   # Interactive turn with strict 45 ms TPOT & 600 ms TTFT SLO
   curl http://localhost:8000/v1/completions \
     -H "Content-Type: application/json" \
     -d '{
       "model": "Qwen/Qwen3-8B",
       "prompt": "Diagnose the lock contention in this Rust trace:",
       "max_tokens": 64,
       "temperature": 0.0,
       "vllm_xargs": {"priority": 12, "ttft_slo_ms": 600, "tpot_slo_ms": 45}
     }'

   # Long cold background synthesis request (deferred/chunked when interactive decodes run)
   curl http://localhost:8000/v1/completions \
     -H "Content-Type: application/json" \
     -d '{
       "model": "Qwen/Qwen3-8B",
       "prompt": "<long 2k-token background context>...",
       "max_tokens": 64,
       "vllm_xargs": {"priority": -8, "ttft_slo_ms": 4000, "tpot_slo_ms": 120}
     }'
   ```
   Unannotated OpenAI requests execute via `AsyncScheduler` + APC with `< 0.1%` overhead (`EXP-16`). Full toggle reference: [integrations/vllm_acaas/README.md](integrations/vllm_acaas/README.md).

---

### Option 2: Pure-Rust Runtime & External ACAAS Proxy Gateway

```bash
# Clone & verify all 9 Rust crates + Python plugin tests
git clone https://github.com/SusmithBarigidad/agent-infer.git
cd agent-infer
cargo test --workspace
python3 -m unittest discover -s integrations/vllm_acaas -p "test_*.py" -v

# Start Rust OpenAI Server (Simulated A40/H100 Roofline)
cargo run --release -p inference-server -- \
  --backend simulated --sim-mode calibrated --overlap --scheduling-policy acaas

# Start on Apple Silicon (Metal Candle) with offline tiny-test weights
cargo run --release --features metal -p inference-server -- \
  --backend candle --device metal --model-preset tiny-test --scheduling-policy acaas

# Or run as a low-overhead Rust ACAAS admission proxy in front of vLLM/SGLang
cargo run --release -p inference-server -- \
  --backend proxy --upstream-url http://127.0.0.1:8000 --upstream-engine vllm \
  --model-preset qwen3-8b --scheduling-policy acaas --port 8080
```

On NVIDIA CUDA (`sm_86+`), build with `--features cuda` (`--backend candle --device cuda`).

---

### Option 3: Reproduce Paper Tables & Pareto Plots (No GPU Required)

All raw NVIDIA A40 benchmark JSONs, logs, and CSVs live under `results/`. Regenerate summary tables and SVG Pareto figures with:

```bash
python3 scripts/analyze_exp17.py   # 12-config EXP-17 comparison & ablations
python3 scripts/analyze_exp18.py   # Equal-16k KV parity & KV_TTL telemetry
python3 scripts/analyze_exp19.py   # ACAAS v3 KV relaxation & Qwen3-4B multi-model eval
```

---

## Workspace & Repository Layout

```text
crates/
├── inference-memory       # O(1) BlockPool, refcounts, watermarks, Host/CUDA PinnedStagingPool
├── inference-metrics      # HdrHistogram latencies, GoodputTracker, Prometheus /metrics
├── inference-tokenizer    # FastByteTokenizer, HfTokenizer, StreamingDetokenizer
├── inference-cache      # CacheNamespaceKey, block-safe Arena RadixCache, PagedBlockTable
├── inference-agent        # AgentMetadata, AgentDagManager (critical-path DP), CacheAwareRouter
├── inference-executor   # ModelExecutor trait, CUDA sm_86 kernels + CUDA Graphs, Candle, Proxy, Sim
├── inference-scheduler    # ContinuousBatchScheduler, HardwareCostModel, AcaasDecisionEngine
├── inference-server     # Axum + Tokio OpenAI REST/SSE server & CLI
└── inference-bench        # 16 workloads, Criterion suite, A/B ablations, Phase 4 sim & HTTP loadgen

integrations/vllm_acaas/   # Zero-fork vLLM V1 AsyncScheduler plugin (pip-installable) + unit tests
paper/                     # EuroMLSys ACM SIGPLAN LaTeX paper + flat arXiv upload archive
experiments/               # Chronological verified experiment reports (EXP-06 .. EXP-19)
results/                   # Raw JSONs, server logs, Nsight profiles, Pareto CSVs/SVGs
scripts/                   # Physical GPU benchmark runners & analysis scripts
docs/ci_workflow.yml       # Ready-to-enable GitHub Actions CI workflow (copy to .github/workflows/ci.yml)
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

## Documentation Index

- [paper/main.tex](paper/main.tex) — EuroMLSys ACM SIGPLAN paper + flat arXiv upload bundle (`paper/arxiv_submission.tar.gz`) & [paper/README.md](paper/README.md)
- [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) — Complete Apple M3 Pro & physical NVIDIA A40 benchmark tables
- [RESEARCH_HYPOTHESES.md](RESEARCH_HYPOTHESES.md) — Explicit support / rejection verdicts across `H1`–`H7`
- [NOVELTY_MATRIX.md](NOVELTY_MATRIX.md) & [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) — Prior-art positioning (`vLLM`, `SGLang`, `Sarathi-Serve`, `Parrot`, `Autellix`, `KVFlow`, `Continuum`, `TOPAS`, `CacheScout`)
- [ARCHITECTURE.md](ARCHITECTURE.md) & [BOTTLENECK_ANALYSIS.md](BOTTLENECK_ANALYSIS.md)

## Citation

```bibtex
@misc{barigidad2026acaas,
  title={Adaptive Cost-Aware Scheduling and In-Engine Step-Level TPOT Isolation for Mixed-SLO Agentic LLM Serving},
  author={Susmith Barigidad},
  year={2026},
  month={dec},
  publisher={Zenodo},
  doi={10.5281/zenodo.24853157},
  url={https://doi.org/10.5281/zenodo.24853157}
}
```
