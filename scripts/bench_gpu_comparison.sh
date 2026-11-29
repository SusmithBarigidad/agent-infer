#!/usr/bin/env bash
set -euo pipefail

# Standardized GPU comparison harness for NVIDIA hosts:
# Drives identical concurrency, prompt lengths, and max_tokens across:
#   1. vLLM         (e.g. http://127.0.0.1:8001)
#   2. SGLang       (e.g. http://127.0.0.1:8002)
#   3. mistral.rs   (e.g. http://127.0.0.1:8003)
#   4. agent-infer  (e.g. http://127.0.0.1:8080)

export PATH="$HOME/.cargo/bin:$PATH"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-8B}"
VLLM_URL="${VLLM_URL:-http://127.0.0.1:8001}"
SGLANG_URL="${SGLANG_URL:-http://127.0.0.1:8002}"
MISTRAL_URL="${MISTRAL_URL:-http://127.0.0.1:8003}"
AGENT_INFER_URL="${AGENT_INFER_URL:-http://127.0.0.1:8080}"

cargo build --release -p inference-bench --features cuda

for name_url in \
  "vllm:${VLLM_URL}" \
  "sglang:${SGLANG_URL}" \
  "mistral.rs:${MISTRAL_URL}" \
  "agent-infer:${AGENT_INFER_URL}"; do
  name="${name_url%%:*}"
  url="${name_url#*:}"
  echo "=== Engine: $name ($url) ==="
  if ! curl -sf "${url}/v1/models" >/dev/null 2>&1; then
    echo "Skipping $name (not listening at $url)"
    continue
  fi
  for conc in 1 8 32 64 128 256; do
    ./target/release/inference-bench http \
      --url "$url" \
      --model "$MODEL_ID" \
      --concurrency "$conc" \
      --requests 256 \
      --max-tokens 64
  done
done
