# EXP-09: Pretrained `Qwen/Qwen3-0.6B` Validation on CPU & Apple Metal

> **Separation Notice**: This experiment measures **real neural network execution** using official HuggingFace `Qwen/Qwen3-0.6B` safetensors weights and `HfTokenizer` (`vocab_size = 151,936`, 28 layers, `hidden_size = 1024`, 16 query / 8 KV heads, `head_dim = 128`, `tie_word_embeddings = true`, native `bfloat16` weights cast at mmap load to `F32` on CPU or `F16` on Apple Metal). These measurements are completely separate from simulated GPU scheduler results (`ZeroDelay` / `ScaledLatency(50)`).

## Model & Tokenizer Setup
- Local gitignored weights directory: `research/models/qwen3-0.6b/` (`config.json`, `tokenizer.json`, `model.safetensors`, `1.4G`).
- Permissive HuggingFace `config.json` parser added in `crates/inference-executor/src/candle_qwen3.rs` (`parse_qwen3_config`, `from_safetensors_dir_with_dtype`, `release_seq`).
- Reproducible harness added in `crates/inference-bench/src/runner.rs` (`validate-qwen3 --weights-dir research/models/qwen3-0.6b [--metal --compare-cpu-metal] --trials 3`).
- Sampling: greedy deterministic decoding (`temperature = 0.0`, `max_tokens = 32`, EOS stop on `151645` `<|im_end|>` or `151643` `<|endoftext|>`).

## Commands Executed
1. CPU (`F32`):
   `cargo run --release -p inference-bench -- validate-qwen3 --weights-dir research/models/qwen3-0.6b --trials 3`
2. Apple Metal (`F16`) + Cross-Device CPU Comparison:
   `cargo run --release --features metal -p inference-bench -- validate-qwen3 --weights-dir research/models/qwen3-0.6b --metal --compare-cpu-metal --trials 3`

## Correctness & Numerical Equivalence
- **Incremental KV Cache vs Single-Pass Full Prefill (Prompt 1, 25 tokens)**:
  - CPU (`F32`): `max_abs_diff = 0.000050`, `argmax_match = true`
  - Apple Metal (`F16`): `max_abs_diff = 0.068359`, `argmax_match = true`
- **CPU (`F32`) vs Apple Metal (`F16`) Cross-Device Equivalence**:
  - Prompt 1 prefill logit `max_abs_diff = 0.05589`
  - Greedy token-by-token agreement across all 3 prompts: **`70/70 (100.0%)`** (`8/8` Prompt 1, `32/32` Prompt 2, `30/30` Prompt 3).

## Verbatim Greedy Transcripts (Identical on CPU F32 & Metal F16)

1. **Prompt 1 (`factual_qa`, 25 input toks, 8 output toks)**:
   - User: `What is the capital of France? Answer in one short sentence.`
   - Output: `The capital of France is Paris.`
   - Token IDs: `[785, 6722, 315, 9625, 374, 12095, 13, 151645]`

2. **Prompt 2 (`arithmetic`, 29 input toks, 32 output toks capped at `--max-tokens 32`)**:
   - User: `Compute 17 * 23 step by step and give the final integer.`
   - Output: `To compute $ 17 \times 23 $ step by step:\n\n1. **Break down the multiplication**:\n   $$\n   17`
   - Token IDs: `[1249, 12564, 400, 220, 16, 22, 1124, 15136, 220, 17, 18, 400, 3019, 553, 3019, 1447, 16, 13, 3070, 22524, 1495, 279, 46444, 334, 510, 256, 400, 25046, 256, 220, 16, 22]`

3. **Prompt 3 (`rust_code`, 37 input toks, 30 output toks)**:
   - User: `` Write a concise Rust function `fn add(a: i32, b: i32) -> i32`. ``
   - Output: ```` ```rust\nfn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n``` ````
   - Token IDs: `[73594, 35788, 198, 8822, 912, 2877, 25, 600, 18, 17, 11, 293, 25, 600, 18, 17, 8, 1464, 600, 18, 17, 341, 262, 264, 488, 293, 198, 532, 73594, 151645]`

## Measured Inference Latency & Throughput (3 Timed Trials After Warmup, Mean ± 95% CI, `t_0.975,2 = 4.303`)

| Backend | Dtype | Load Time | Prefill tok/s (95% CI) | Decode tok/s (95% CI) | Mean TTFT ms (95% CI) | Mean TPOT ms (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| CPU (`arm64`) | `F32` | 275.0 ms | 171.85 ± 1.92 | 20.60 ± 0.06 | 176.52 ± 1.97 | 48.59 ± 0.27 |
| Apple Metal (`M3 Pro`) | `F16` | 1840.4 ms | **1096.33 ± 19.91** | **80.12 ± 1.03** | **27.67 ± 0.50** | **12.44 ± 0.16** |

## Conclusions
- Native Rust execution via `CandleExecutor` + `HfTokenizer` produces fluent, coherent, bit-aligned greedy text with official `Qwen/Qwen3-0.6B` weights on both CPU and Apple Metal without any Python or PyTorch runtime dependency.
- On Apple M3 Pro, Metal `F16` accelerates real prefill by **6.38x** (`171.85 -> 1096.33 tok/s`) and autoregressive decode by **3.89x** (`20.60 -> 80.12 tok/s`) while preserving **70/70 (100.0%)** token-for-token agreement with CPU `F32`.
