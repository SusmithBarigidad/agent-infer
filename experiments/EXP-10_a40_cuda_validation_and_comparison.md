# EXP-10: Physical NVIDIA A40 CUDA Validation, Ablations & Head-to-Head Engine Comparison

**Date**: 2026-11-29  
**Hardware**: Runpod Pod `tw3a11xs47nja3` (`EU-SE-1`, `NVIDIA A40 48 GB` [46,068 MiB VRAM, Compute Capability `8.6`], CUDA Driver `595.112.07`, `nvcc 12.8.93`, 96x `Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz`, 503 GiB RAM)  
**Baselines Compared**: PyTorch `2.14.0+cu130` (`transformers 5.22.2`), `vLLM 0.34.0` (FlashAttention-2 + `--enable-prefix-caching --enable-chunked-prefill`), `SGLang 0.5.9` (RadixAttention + FlashInfer + chunked prefill)  
**Rust Toolchain**: `rustc 1.100.1 (20ddd0171 2026-11-25)`  
**Total Spend**: **$1.6536 USD** (`$10.0000 -> $8.3464` remaining; Pod terminated and verified `list-pods == []`, `list-network-volumes == []`, `list-global-volumes == []`)  
**Raw Artifacts**: [results/runpod_a40/](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40/results/) and reproducible scripts [scripts/runpod_gpu_benchmark.py](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/scripts/runpod_gpu_benchmark.py), [scripts/pytorch_ref_qwen3.py](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/scripts/pytorch_ref_qwen3.py), [scripts/analyze_runpod_a40.py](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/scripts/analyze_runpod_a40.py)

> **Validation Scope**: Every number in this report comes from physical NVIDIA A40 CUDA execution on downloaded HuggingFace `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-4B`, and `Qwen/Qwen3-8B` (`BF16`) safetensors weights. Simulated roofline (`EXP-06`/`EXP-07`) and Apple Metal (`EXP-09`) measurements remain cleanly separated in their respective logs. Both positive results and negative findings/architectural bottlenecks are reported verbatim below.

---

## Executive Summary

1. **Phase 1 (CUDA Correctness & Single-Stream Execution)**:
   - `agent-infer` (`CandleExecutor` & `PagedCandleQwen3Executor`) compiled cleanly on CUDA 12.8 (`rustc 1.100.1`) and passed all physical CUDA tests (`paged_qwen3_matches_reference_and_shares_prefix_blocks_on_cuda` and `test_paged_candle_coalesced_prefix_sharing_and_isolation_cuda`).
   - Across `Qwen3-0.6B`, `Qwen3-4B`, and `Qwen3-8B` (`BF16`), incremental KV decoding matched full-prefill logits (`max_abs_diff = 0.4375 / 0.34375 / 0.46875`, `argmax_match = true`). On `Qwen3-0.6B`, CUDA `BF16` matched CPU `F32` on **70/70 (100.0%)** greedy tokens and matched PyTorch `BF16` 100% across all 3 prompts; on `4B` and `8B`, outputs matched `factual_qa` and `rust_code` verbatim with minor BF16 near-tie phrasing divergence on `arithmetic`.
   - Single-stream Candle `BF16` outperformed PyTorch/HuggingFace eager on A40 across all three sizes (`4.29x` prefill / `4.90x` decode on `0.6B`; `1.65x` / `1.74x` on `4B`; `1.10x` / `1.12x` on `8B`).

2. **Phase 2 & 3 (Head-to-Head vs. vLLM 0.34.0 & SGLang 0.5.9 on `Qwen3-8B` & `Qwen3-0.6B`)**:
   - **Where `agent-infer` is competitive**: At `C=1` on `Qwen3-8B` (`cold_concurrency_c1`), `agent-infer` (`101.2 ms` TTFT, `35.0 ms` TPOT, `26.5 tok/s`) is within ~17% of `vLLM` (`85.0 ms` TTFT, `29.1 ms` TPOT, `31.9 tok/s`) and `SGLang` (`78.3 ms` TTFT, `29.0 ms` TPOT, `32.2 tok/s`), while using **37–38% less VRAM** (`25.3 GiB` vs `40.1–41.1 GiB` due to fixed 4096-block allocation vs 88–90% pool preallocation) and keeping live CPU `scheduler_step_us` at **11–49 µs P50**.
   - **Negative Result #1 — Batched Paged Attention Kernel Bottleneck**: Under concurrent batches (`C=8..64`), `vLLM` (FlashAttention-2 + CUDA Graphs) and `SGLang` (FlashInfer + CUDA Graphs) maintain `29–75 ms` TPOT on `Qwen3-8B` up to `C=64` (`524.0` and `550.6 tok/s` output; `4,451.8` and `4,677.6 tok/s` cold input), whereas `PagedCandleQwen3Executor`'s per-sequence Rust tensor-op attention loop (`slice_set` + `index_select` + `matmul` across 36 layers) scales TPOT linearly (`72.5 ms -> 128.1 ms -> 252.1 ms -> 1,512.5 ms` at `C=8..64`), trailing `vLLM`/`SGLang` by **13x–14x on cold `C=64` `Qwen3-8B`** and **49x–75x on `C=64` `Qwen3-0.6B`**.
   - **Negative Result #2 — Sub-Block Root Key Collision Bug in `RadixCache` with Real Chat-Template BPE**: With real `Qwen3` `tokenizer.json` (fixed post-run to auto-detect in [lib.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-server/src/lib.rs)), `<|im_start|>user\n` tokenizes to **3 tokens** (`[151644, 872, 198]`, `< block_size=16`). Because [radix.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-cache/src/radix.rs#L279-L304) keys root children by `tokens[0]` (`151644`) and breaks on `common_aligned == 0`, every subsequent request collided with prompt #0 and silently aborted radix insertion (`prefix_cache_hits == 0` across 261 BPE requests, leaving 129,840 redundant prefill tokens despite the coalescer attaching 96 requests / 117,632 candidate tokens). In contrast, during a diagnostic run with 18-byte `FastByteTokenizer` (`>= 16` matching block 0), radix+coalescing reused `96,496` tokens (`0` redundant tokens on `shared_prefix_burst_c16`), cutting wall time from `89.2s` (`no_coalescing`) and `136.2s` (`no_radix`) to `50.5s` (**-43.4% / -62.9%**). Meanwhile `vLLM` (`124,352 / 189,024 = 65.8%`) and `SGLang` (`115,316 / 189,034 = 61.0%`) hit prefix cache cleanly on BPE prompts.

---

## 1. Phase 1: CUDA Correctness & Single-Stream Reference Comparison (`BF16`)

### 1.1 Numerical & Greedy Token Equivalence

| Model | Backend / Dtype | Load (ms) | Peak VRAM (MiB) | IncKV vs Full MaxAbsDiff | Greedy Agreement vs Reference |
|---|---|---:|---:|---:|---|
| `Qwen/Qwen3-0.6B` | Candle CUDA `BF16` | 7,892.0 | 1,515.0 | `0.437500` (`argmax=true`) | **70/70 (100.0%)** vs CPU `F32` (`max_abs=0.40213`); **3/3 prompts exact** vs PyTorch `BF16` |
| `Qwen/Qwen3-0.6B` | PyTorch CUDA `BF16` | 14,497.2 | 1,160.8 | — | Reference (`transformers 5.22.2`) |
| `Qwen/Qwen3-4B` | Candle CUDA `BF16` | 31,111.2 | 8,043.0 | `0.343750` (`argmax=true`) | Exact on `factual_qa` & `rust_code`; BF16 near-tie at tok 0 on `arithmetic` (`"Let's"` vs `"Sure! Let's"`) |
| `Qwen/Qwen3-4B` | PyTorch CUDA `BF16` | 41,437.7 | 7,751.5 | — | Reference |
| `Qwen/Qwen3-8B` | Candle CUDA `BF16` | 56,628.6 | 16,011.0 | `0.468750` (`argmax=true`) | Exact on `factual_qa` & `rust_code`; BF16 divergence at tok 6 on `arithmetic` (`"---\n\n"` vs `"### Step 1"`) |
| `Qwen/Qwen3-8B` | PyTorch CUDA `BF16` | 54,164.2 | 15,649.7 | — | Reference |

Cross-engine HTTP `/v1/completions` correctness (`Qwen3-0.6B` and `Qwen3-8B`, 5 prompts: `factual_qa`, `arithmetic`, `rust_code`, `json_schema`, `kv_concept`):
- **`Qwen3-0.6B`**: `agent-infer`, `vLLM`, and `SGLang` produced **100% character-for-character identical outputs** on all 5 prompts (`factual_qa`, `arithmetic`, `rust_code`, `json_schema`, `kv_concept`).
- **`Qwen3-8B`**: All 3 engines produced identical outputs on `factual_qa` (`"The capital of France is Paris."`), `json_schema` (valid JSON `{"language": "rust", "zero_python": true}`), and `rust_code` core implementation (`fn add(a: i32, b: i32) -> i32 { a + b }`); minor BF16 kernel reduction-order phrasing differences appeared on open-ended `arithmetic` and `kv_concept` (where `vLLM` and `SGLang` matched each other cleanly).

### 1.2 Single-Stream Throughput vs. PyTorch Eager (3 Trials ± 95% CI)

| Model | Engine (`BF16`) | Prefill tok/s (95% CI) | Decode tok/s (95% CI) | TTFT ms (95% CI) | TPOT ms (95% CI) | GPU Util Mean / Peak | Mean Power |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-0.6B` | Candle CUDA | **3,816.60 ± 104.86** | **149.84 ± 7.59** | **7.95 ± 0.22** | **6.67 ± 0.29** | 3.4% / 73.0% | 87.0 W |
| `Qwen3-0.6B` | PyTorch Eager | 889.96 ± 224.77 | 30.60 ± 9.14 | 34.31 ± 8.31 | 33.25 ± 9.61 | — | — |
| `Qwen3-4B` | Candle CUDA | **1,407.60 ± 1.26** | **51.68 ± 0.19** | **21.55 ± 0.02** | **19.34 ± 0.06** | 15.4% / 98.0% | 106.1 W |
| `Qwen3-4B` | PyTorch Eager | 850.51 ± 162.56 | 29.65 ± 4.15 | 35.81 ± 7.16 | 34.08 ± 5.59 | — | — |
| `Qwen3-8B` | Candle CUDA | **854.57 ± 2.42** | **31.03 ± 0.13** | **35.50 ± 0.10** | **32.22 ± 0.13** | 15.3% / 99.0% | 110.1 W |
| `Qwen3-8B` | PyTorch Eager | 776.24 ± 47.51 | 27.66 ± 2.60 | 39.09 ± 2.43 | 36.24 ± 4.15 | — | — |

---

## 2. Phase 3 & 4: Head-to-Head Comparison (`agent-infer` vs. `vLLM 0.34.0` vs. `SGLang 0.5.9`)

All engines served identical BPE prompts via `/v1/completions` SSE (`temperature=0.0`, `BF16`) on `NVIDIA A40 48 GB`:
- `agent-infer`: `--backend paged-candle --device cuda --dtype bf16 --kv-blocks 4096 --max-batch-size 64 --overlap --tokenizer .../tokenizer.json`
- `vLLM 0.34.0`: `--dtype bfloat16 --enable-prefix-caching --enable-chunked-prefill --gpu-memory-utilization 0.90 --max-model-len 8192`
- `SGLang 0.5.9`: `--dtype bfloat16 --mem-fraction-static 0.88 --context-length 8192 --enable-metrics`

### 2.1 `Qwen/Qwen3-8B` (`BF16`) — Cold Concurrency Scaling (`C=1, 8, 16, 32, 64`)

| Concurrency | Engine | Wall (ms) | In tok/s | Out tok/s | TTFT P50 / P95 / P99 (ms) | TPOT P50 / P95 / P99 (ms) | E2E P50 / P99 (ms) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---|---|---|---:|
| `C=1` (`321` in tok) | `agent-infer` | 1,432.3 | 224.1 | 26.5 | 101.2 / 101.2 / 101.2 | 35.0 / 35.0 / 35.0 | 1,431.8 / 1,431.8 | **25,259** (54.8%) |
| `C=1` | `vLLM` | 1,191.3 | 269.5 | 31.9 | 85.0 / 85.0 / 85.0 | 29.1 / 29.1 / 29.1 | 1,190.8 / 1,190.8 | 40,081 (87.0%) |
| `C=1` | `SGLang` | **1,181.0** | **271.8** | **32.2** | **78.3 / 78.3 / 78.3** | **29.0 / 29.0 / 29.0** | **1,180.6 / 1,180.6** | 41,139 (89.3%) |
| `C=8` (`2,568` in) | `agent-infer` | 3,391.4 | 757.2 | 89.6 | 606.6 / 721.9 / 721.9 | 72.5 / 84.1 / 84.1 | 3,355.0 / 3,390.1 | **25,547** |
| `C=8` | `vLLM` | 1,575.2 | 1,630.2 | 193.0 | **379.9** / 427.7 / 427.7 | 30.7 / **37.1 / 37.1** | **1,545.7** / 1,571.8 | 40,349 |
| `C=8` | `SGLang` | **1,552.0** | **1,654.6** | **195.9** | 407.2 / **407.5 / 407.5** | **29.9** / 37.7 / 37.7 | 1,549.5 / **1,549.8** | 41,391 |
| `C=16` (`5,158` in) | `agent-infer` | 6,017.1 | 857.2 | 101.0 | 1,146.2 / 1,428.5 / 1,428.5 | 128.1 / 139.5 / 149.7 | 5,968.9 / 6,016.1 | **25,547** |
| `C=16` | `vLLM` | 2,009.5 | 2,566.8 | 302.6 | 685.2 / 806.7 / 806.8 | **34.1** / 40.9 / **47.1** | 1,975.6 / 2,004.5 | 40,349 |
| `C=16` | `SGLang` | **1,955.1** | **2,638.3** | **311.0** | **559.3 / 752.3 / 752.3** | 36.5 / **36.5** / 48.1 | **1,950.5 / 1,951.0** | 41,631 |
| `C=32` (`10,326` in) | `agent-infer` | 11,398.2 | 905.9 | 106.7 | 1,704.0 / 3,186.7 / 3,188.1 | 252.1 / 270.7 / 277.8 | 11,173.9 / 11,390.1 | **25,547** |
| `C=32` | `vLLM` | 2,867.0 | 3,601.6 | 424.1 | **992.7** / 1,560.6 / 1,561.0 | 47.9 / 61.5 / **67.4** | 2,796.7 / 2,857.0 | 40,351 |
| `C=32` | `SGLang` | **2,782.0** | **3,711.8** | **437.1** | 1,295.4 / **1,442.5 / 1,442.8** | **38.4 / 53.8** / 69.1 | **2,769.8 / 2,772.7** | 41,823 |
| `C=64` (`20,662` in) | `agent-infer` | 61,270.7 | 337.2 | 39.7 | 3,732.5 / 10,104.4 / 10,120.8 | 1,512.5 / 1,543.3 / 1,543.3 | 60,483.7 / 61,262.0 | **25,547** |
| `C=64` | `vLLM` | 4,641.3 | 4,451.8 | 524.0 | 1,908.8 / 3,104.5 / 3,105.0 | 75.1 / 102.3 / 102.3 | 4,469.1 / 4,594.0 | 40,351 |
| `C=64` | `SGLang` | **4,417.2** | **4,677.6** | **550.6** | **1,858.4 / 2,829.8 / 2,830.0** | **66.6 / 97.3 / 97.3** | **4,401.7 / 4,403.5** | 41,823 |

### 2.2 `Qwen/Qwen3-8B` (`BF16`) — Agentic, Burst & Mixed Workloads

| Workload | Engine | Wall (ms) | In tok/s | Out tok/s | TTFT P50 / P95 / P99 (ms) | TPOT P50 / P95 / P99 (ms) | Cache / Redundant Prefill Telemetry |
|---|---|---:|---:|---:|---|---|---|
| `shared_prefix_burst_c16` (`24,774` in) | `agent-infer` | 16,957.5 | 1,460.9 | 29.5 | 5,225.4 / 9,240.7 / 9,545.3 | 354.7 / 445.2 / 452.4 | `coal_req=14, coal_saved=21,280`, `hits=0, red=22,800` *(Radix root bug)* |
| `shared_prefix_burst_c16` | `vLLM` | **1,631.7** | **15,182.6** | **310.7** | **490.4 / 491.5 / 491.8** | 32.8 / **32.8 / 38.3** | `hits/queries = 22,080 / 24,774` (**89.1%**) |
| `shared_prefix_burst_c16` | `SGLang` | 1,916.1 | 12,929.4 | 262.5 | 799.0 / 800.2 / 800.3 | **32.1** / 33.6 / 48.1 | `delta_hit_rate=0.0` per step (cumulative 61.0% across run) |
| `parallel_subagents_c16` (`16,092` in) | `agent-infer` | 14,885.3 | 1,081.1 | 51.4 | 3,124.8 / 5,034.0 / 5,576.0 | 242.8 / 282.5 / 290.9 | `coal_req=14, coal_saved=13,664`, `hits=0, red=14,656` |
| `parallel_subagents_c16` | `vLLM` | **1,850.7** | **8,695.2** | **415.0** | **320.0 / 321.4 / 321.7** | 32.4 / **32.5 / 34.4** | `hits/queries = 14,400 / 16,092` (**89.5%**) |
| `parallel_subagents_c16` | `SGLang` | 2,418.3 | 6,654.2 | 317.6 | 929.7 / 929.9 / 929.9 | **31.5** / 34.8 / 47.0 | — |
| `shared_prefix_burst_c32` (`49,558` in) | `agent-infer` | 33,236.4 | 1,491.1 | 30.2 | 10,947.7 / 21,235.8 / 22,534.4 | 647.0 / 784.2 / 814.7 | `coal_req=30, coal_saved=45,600`, `hits=0, red=47,136` |
| `shared_prefix_burst_c32` | `vLLM` | **1,982.1** | **25,003.2** | **527.7** | **718.9 / 722.8 / 723.1** | 36.1 / 46.5 / **47.6** | `hits/queries = 45,632 / 49,558` (**92.1%**) |
| `shared_prefix_burst_c32` | `SGLang` | 2,301.4 | 21,533.8 | 453.2 | 1,081.2 / 1,083.0 / 1,083.3 | **34.9 / 40.9** / 59.5 | — |
| `parallel_subagents_c32` (`32,204` in) | `agent-infer` | 28,701.7 | 1,122.0 | 53.0 | 6,625.0 / 11,918.8 / 12,364.1 | 459.7 / 526.2 / 530.8 | `coal_req=30, coal_saved=29,280`, `hits=0, red=30,272` |
| `parallel_subagents_c32` | `vLLM` | **2,155.4** | **14,940.8** | **712.1** | **496.5 / 499.4 / 499.8** | 35.1 / 38.0 / **40.5** | `hits/queries = 29,760 / 32,204` (**92.4%**) |
| `parallel_subagents_c32` | `SGLang` | 2,529.7 | 12,730.3 | 607.2 | 911.7 / 913.7 / 913.7 | **34.0 / 36.1** / 48.1 | — |
| `sequential_agent_dag` (`14,100` in) | `agent-infer` | 11,876.0 | 1,187.3 | 33.6 | 1,206.6 / 2,540.0 / 2,541.1 | 101.5 / 158.2 / 165.2 | `coal_req=8, coal_saved=7,808`, `hits=0, red=12,704` |
| `sequential_agent_dag` | `vLLM` | 4,105.7 | 3,434.0 | **95.5** | 150.8 / 152.9 / **167.3** | 30.2 / **30.3 / 31.0** | `hits/queries = 12,480 / 14,099` (**88.5%**) |
| `sequential_agent_dag` | `SGLang` | **3,958.5** | **3,562.7** | 91.2 | **126.2 / 144.8** / 172.1 | **30.1** / 30.9 / 31.6 | `cache_hit_rate=0.972` |
| `mixed_prefill_decode` (`13,100` in) | `agent-infer` | 9,413.0 | 1,391.7 | 53.0 | **1,182.9** / 4,383.3 / 5,245.9 | 365.3 / 365.3 / 365.3 | `red=384` (0 coalescing expected: distinct prompts) |
| `mixed_prefill_decode` | `vLLM` | 2,780.2 | 4,711.8 | 180.2 | 1,981.3 / 1,982.6 / 1,982.8 | 35.5 / 88.8 / **100.0** | `hits/queries = 0 / 13,100` |
| `mixed_prefill_decode` | `SGLang` | **2,692.6** | **4,865.3** | **185.7** | 1,886.2 / **1,887.4 / 1,887.5** | **35.2 / 78.0** / 103.4 | — |

### 2.3 `Qwen/Qwen3-0.6B` (`BF16`) — Key Scaling Points (`C=1, 32, 64` & Shared Burst `C=32`)

| Workload | Engine | Wall (ms) | In tok/s | Out tok/s | TTFT P50 / P99 (ms) | TPOT P50 / P99 (ms) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---|---|---:|
| `cold_concurrency_c1` | `agent-infer` | 272.7 | 1,176.9 | 110.0 | 35.4 / 35.4 | 7.9 / 7.9 | **8,683** |
| `cold_concurrency_c1` | `vLLM` | 126.5 | 2,538.4 | 213.5 | 39.3 / 39.3 | 3.2 / 3.2 | 40,859 |
| `cold_concurrency_c1` | `SGLang` | **117.8** | **2,726.1** | **229.3** | **33.5 / 33.5** | **3.1 / 3.1** | 41,271 |
| `cold_concurrency_c32` | `agent-infer` | 8,128.2 | 1,270.4 | 111.1 | 671.7 / 1,635.7 | 261.6 / 271.3 | **8,843** |
| `cold_concurrency_c32` | `vLLM` | 445.3 | 23,187.8 | 2,023.3 | **196.8** / 246.9 | 7.7 / **8.8** | 40,943 |
| `cold_concurrency_c32` | `SGLang` | **434.7** | **23,756.5** | **2,091.3** | 207.4 / **232.1** | **6.9** / 9.8 | 41,117 |
| `cold_concurrency_c64` | `agent-infer` | 47,824.6 | 432.0 | 37.5 | 1,471.4 / 6,781.1 | 1,652.1 / 1,751.1 | **8,875** |
| `cold_concurrency_c64` | `vLLM` | **618.8** | **33,389.4** | **2,802.1** | **254.9 / 392.8** | **13.6 / 16.4** | 40,943 |
| `cold_concurrency_c64` | `SGLang` | 949.4 | 21,764.1 | 1,858.1 | 293.1 / 492.1 | 22.1 / 26.6 | 41,235 |
| `shared_prefix_burst_c32` | `agent-infer` | 12,506.8 | 3,962.5 | 59.3 | 4,113.2 / 9,200.1 | 324.6 / 375.2 | **8,971** |
| `shared_prefix_burst_c32` | `vLLM` | 499.7 | 99,167.6 | 1,410.7 | 265.4 / 272.4 | 7.7 / 9.7 | 40,943 |
| `shared_prefix_burst_c32` | `SGLang` | **399.8** | **123,953.9** | **1,838.4** | **205.2 / 206.9** | **7.4 / 9.2** | 41,235 |
| `sequential_agent_dag` | `agent-infer` | 4,652.4 | 3,030.7 | 96.3 | 393.9 / 871.2 | 52.7 / 72.5 | **8,971** |
| `sequential_agent_dag` | `vLLM` | **644.4** | **21,878.2** | **682.8** | **55.5 / 58.9** | 4.3 / **4.4** | 40,943 |
| `sequential_agent_dag` | `SGLang` | 660.3 | 21,351.8 | 666.3 | 78.7 / 106.1 | **3.9** / 4.8 | 41,235 |

---

## 3. CPU Scheduling Overhead (`agent-infer` Live A40 Server + Xeon Gold 6342 Parity)

1. **Live `agent-infer` A40 Server (`Qwen3-8B`, 261 HTTP requests, `/v1/stats`)**:
   - `scheduler_step_us` across 795 scheduling steps: **P50 = `43 µs`, P95 = `215 µs`, P99 = `397 µs`, Mean = `65.8 µs`** (`C=1` P50 `11 µs` -> `C=64` P50 `18 µs`, `C=32` shared burst P50 `44–49 µs`).
   - `radix_lookup_us` across 357 lookups: **P50 = `1 µs`, P99 = `2 µs`, Max = `13 µs`**.
   - At `35–1,512 ms` per GPU step on `Qwen3-8B`, Rust control-plane overhead is **`< 0.15%` of GPU execution time**.
2. **Xeon Gold 6342 `parity-bench` (10 Trials ± 95% CI, [xeon_cpu_parity.txt](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40/results/xeon_cpu_parity.txt))**:
   - `radix_match_2k_64b`: P50 **`1.79 ± 0.00 µs`**, P99 **`2.19 ± 0.47 µs`**
   - `full_sched_step_c1..c256`: P50 **`1.83 µs`** (`c1`), **`6.63 µs`** (`c8`), **`6.30 µs`** (`c32`), **`9.58 µs`** (`c64`), **`16.34 µs`** (`c128`), **`23.22 ± 1.52 µs`** (`c256`)
   - `sse_json_chunk`: P50 **`0.07 ± 0.00 µs`**

---

## 4. Phase 2 Ablation Study (`Qwen/Qwen3-8B` on A40 CUDA `BF16`)

### 4.1 Primary BPE Ablation (`agent_infer_qwen3_8b_*.json`)

| Variant | `shared_prefix_burst_c16` Wall / TTFT P50 / TPOT P50 | `mixed_prefill_decode` Wall / TTFT P50 / TPOT P50 | `sequential_agent_dag` Wall / TTFT P50 | `coal_req` / `coal_saved` (`burst_c16`) | `prefix_cache_hits` |
|---|---|---|---|---:|---:|
| `full` (`Adaptive` + Coalescing + Radix + CP) | 16,957.5 ms / **5,225.4 ms** / 354.7 ms | 9,413.0 ms / 1,182.9 ms / 365.3 ms | 11,876.0 ms / 1,206.6 ms | 14 / 21,280 | **0** *(1)* |
| `no_coalescing` | 15,635.1 ms / 6,171.8 ms / 379.5 ms | 9,192.0 ms / 1,168.1 ms / 353.0 ms | **11,445.4 ms / 905.6 ms** | 0 / 0 | 0 |
| `no_radix` (`+ no_coalescing`) | 15,579.5 ms / 6,182.6 ms / 382.0 ms | 9,151.8 ms / 1,182.2 ms / 352.9 ms | 11,562.7 ms / **897.9 ms** | 0 / 0 | 0 |
| `chunk_disabled` | 15,766.7 ms / 5,464.5 ms / 396.3 ms | 9,229.8 ms / 1,177.9 ms / 373.8 ms | 11,633.9 ms / 1,211.0 ms | 14 / 21,280 | 0 |
| `chunk_fixed_equal` | 16,195.9 ms / 8,999.0 ms / **266.7 ms** | 9,668.6 ms / 949.3 ms / **299.2 ms** | 11,692.9 ms / 1,242.1 ms | 14 / 21,280 | 0 |
| `no_critical_path` | **15,502.4 ms** / **5,214.8 ms** / 363.8 ms | **9,110.5 ms** / **675.9 ms** / 371.3 ms | 11,616.4 ms / 1,205.6 ms | 14 / 21,280 | 0 |

*(1) Honest Interpretation*: Because of the sub-block root key bug in [radix.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-cache/src/radix.rs#L300-L304) (`<|im_start|>user\n` is `3 < 16` BPE tokens), coalescing stalled follower admission (`TTFT P50` improved from `6,171.8 -> 5,225.4 ms` by serializing the burst leader), **yet followers could not retrieve the checkpointed prefix blocks (`prefix_cache_hits = 0`) and recomputed all 24,774 tokens**, leaving `full` slightly slower in wall time (`16.96s` vs `15.58s` `no_radix`)! Under `chunk_fixed_equal`, `shared_prefix_burst_c16` TTFT P50 regressed to **`8,999.0 ms`** (`+72%` vs `full`). On `mixed_prefill_decode` (short non-shared prompts where critical-path metadata adds no DAG ordering gain), `no_critical_path` had slightly lower TTFT P50 than `full`.

### 4.2 Contrast: Pre-Fix Diagnostic Run (`FastByteTokenizer`, 18-byte `<|im_start|>user\n` > 16-token Block 0, `Qwen3-8B`, [phase2.log](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/results/runpod_a40/logs/phase2.log))

When block 0 matched completely (demonstrating the coalescing + `PagedCandleQwen3Executor` block-sharing path when `insert_prefix` does not abort on `common_aligned == 0`), real A40 CUDA execution on `shared_prefix_burst_c16` (`104,374` byte tokens) measured:
- `full`: **50,492.2 ms** wall | TTFT P50 **`6,261.2 ms`** | `prefill_tokens_computed = 7,878` | **`redundant_prefill_tokens = 0`** | `prefix_cache_hits = 16` | `prefix_cached_tokens_reused = 96,496` | `coalesced_tokens_saved = 96,480`
- `no_coalescing`: **89,213.8 ms** (`+76.7%`) | TTFT P50 `46,141.5 ms` (**7.4x slower**) | `redundant_prefill_tokens = 64,480`
- `no_radix`: **136,218.6 ms** (`+169.8%` / `2.70x` slower) | TTFT P50 `46,210.2 ms` | `redundant_prefill_tokens = 142,064`
- `chunk_fixed_equal`: **127,558.2 ms** (`2.53x` slower) | `mixed_prefill_decode` **65,951.4 ms** vs `53,137.5 ms` `full`

*(Note: This byte-tokenized diagnostic run also hit redundant prefill at `burst_c32` (`324,160` redundant tokens) because `PagedCandle` + budget interactions caused leaders/followers to diverge above 1 step. All comparisons against `vLLM`/`SGLang` in Section 2 use strictly the BPE `tokenizer.json` runs.)*

---

## 5. Priority Engineering Action Items Identified by Hardware Validation

1. **Key `RadixCache` node children by `block_size`-token hash (not single token `tokens[0]`)**: Fixes the 3-token `<|im_start|>user\n` chat-template root collision in [radix.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-cache/src/radix.rs#L279-L304) so BPE-tokenized agent prompts hit prefix caching and in-flight coalescing as observed on long/block-aligned prefixes.
2. **Replace `PagedCandleQwen3Executor` per-sequence attention loop with fused FlashAttention / FlashInfer paged kernel + CUDA Graphs**: The single biggest throughput factor (`13x–75x` gap at `C=32..64` vs `vLLM`/`SGLang`) is kernel fusion and CUDA graph capture, not CPU scheduling (`< 50 µs` / step).
3. **Auto-detect `tokenizer.json` inside `--weights-dir`** (completed in [lib.rs](file:///Users/susmithbarigidad/Documents/Rust%20Native%20Agent%20Aware%20LLM/crates/inference-server/src/lib.rs)): Prevents silent fallback to `FastByteTokenizer` when `--tokenizer` is omitted.
