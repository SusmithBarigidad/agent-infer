#!/usr/bin/env bash
set -euo pipefail

# Run inside the provisioned GCP NVIDIA GPU VM to build agent-infer (--features cuda),
# download Qwen3 weights, and compare identically against vLLM, SGLang, and mistral.rs.

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-0.6B}"
MODEL_PRESET="${MODEL_PRESET:-qwen3-0.6b}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$HOME/models/${MODEL_PRESET}}"
PORT="${PORT:-8080}"

echo "=== 1. Verify NVIDIA GPU & CUDA toolchain ==="
nvidia-smi

if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
  export PATH="$HOME/.cargo/bin:$PATH"
fi

echo "=== 2. Build agent-infer with CUDA feature ==="
cargo build --release -p inference-server --features cuda
cargo build --release -p inference-bench --features cuda

echo "=== 3. Download HuggingFace model weights ($MODEL_ID -> $WEIGHTS_DIR) ==="
mkdir -p "$WEIGHTS_DIR"
python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(repo_id="${MODEL_ID}", local_dir="${WEIGHTS_DIR}")
PY

echo "=== 4. Start agent-infer (Candle CUDA) & benchmark ==="
./target/release/inference-server \
  --host 127.0.0.1 --port "$PORT" \
  --backend candle --device cuda \
  --model-preset "$MODEL_PRESET" \
  --weights-dir "$WEIGHTS_DIR" \
  --tokenizer "$WEIGHTS_DIR/tokenizer.json" \
  --overlap &
SRV_PID=$!
trap "kill $SRV_PID 2>/dev/null || true" EXIT

for _ in $(seq 1 60); do
  curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null && break
  sleep 1
done

for conc in 1 8 32 64 128 256; do
  ./target/release/inference-bench http \
    --url "http://127.0.0.1:${PORT}" \
    --model "$MODEL_ID" \
    --concurrency "$conc" \
    --requests 256 \
    --max-tokens 64
done

echo "=== 5. Optional Nsight Systems trace ==="
echo "nsys profile -o agent_infer_cuda_trace ./target/release/inference-server --backend candle --device cuda --model-preset $MODEL_PRESET --weights-dir $WEIGHTS_DIR"
