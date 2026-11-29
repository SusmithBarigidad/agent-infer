# Google Cloud NVIDIA GPU Deployment & Validation

> **Important**: All local benchmarks in this repository were run on Apple M3 Pro (`arm64`, Metal 4 / CPU) and the calibrated `SimulatedGpuExecutor`. **Simulated or Apple Metal results do NOT demonstrate NVIDIA CUDA performance.** Use the scripts below to validate Qwen3-0.6B, Qwen3-4B, and Qwen3-8B on real NVIDIA GPUs.

## 1. Provision a GCP GPU VM

For Qwen3-0.6B / Qwen3-4B (`nvidia-l4` 24 GB):
```bash
PROJECT_ID=your-gcp-project ZONE=us-central1-a GPU_TYPE=nvidia-l4 MACHINE_TYPE=g2-standard-8 \
  ./deploy/gcp/provision_gpu_vm.sh
```

For Qwen3-8B BF16 (`nvidia-tesla-a100` 80 GB or `nvidia-h100-80gb`):
```bash
PROJECT_ID=your-gcp-project ZONE=us-central1-a GPU_TYPE=nvidia-a100-80gb MACHINE_TYPE=a2-ultragpu-1g \
  ./deploy/gcp/provision_gpu_vm.sh
```

## 2. Build & Benchmark Inside the VM

```bash
gcloud compute ssh agent-infer-gpu --project=your-gcp-project --zone=us-central1-a
git clone <repo-url> agent-infer && cd agent-infer
MODEL_ID=Qwen/Qwen3-0.6B MODEL_PRESET=qwen3-0.6b ./deploy/gcp/deploy_and_bench.sh
# After validating 0.6B/4B correctness, scale to Qwen3-8B:
MODEL_ID=Qwen/Qwen3-8B MODEL_PRESET=qwen3-8b ./deploy/gcp/deploy_and_bench.sh
```

## 3. Container Build (`Dockerfile`)

```bash
docker build -t agent-infer:cuda .
docker run --gpus all -p 8080:8080 -v "$HOME/models:/models" agent-infer:cuda \
  --host 0.0.0.0 --port 8080 --backend candle --device cuda \
  --model-preset qwen3-8b --weights-dir /models/qwen3-8b \
  --tokenizer /models/qwen3-8b/tokenizer.json --overlap
```

## 4. Clean Up GCP Resources

```bash
gcloud compute instances delete agent-infer-gpu --project=your-gcp-project --zone=us-central1-a --quiet
```
