# Multi-stage production Dockerfile for NVIDIA CUDA deployment (`--features cuda`)
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates build-essential pkg-config libssl-dev git \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

# Build both the inference server and benchmark CLI with CUDA support enabled.
RUN cargo build --release -p inference-server --features cuda \
    && cargo build --release -p inference-bench --features cuda

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libssl3 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/target/release/inference-server /usr/local/bin/inference-server
COPY --from=builder /app/target/release/inference-bench /usr/local/bin/inference-bench

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/inference-server"]
CMD ["--host", "0.0.0.0", "--port", "8080", "--backend", "candle", "--device", "cuda", "--model-preset", "qwen3-8b"]
