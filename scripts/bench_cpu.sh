#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.cargo/bin:$PATH"

echo "=== 1. Python Control-Plane Baseline Profiler ==="
python3 scripts/profile_python_vs_rust.py

echo "=== 2. Rust Criterion Microbenchmarks ==="
cargo bench -p inference-bench --bench core_benchmarks -- --warm-up-time 1 --measurement-time 2

echo "=== 3. In-Process Workloads (ZeroDelay + Overlap) ==="
cargo run --release -p inference-bench -- in-process --overlap

echo "=== 4. In-Process Workloads (Calibrated H100 Roofline ScaledLatency) ==="
cargo run --release -p inference-bench -- in-process --scaled-gpu-latency --overlap
