use std::path::PathBuf;

use clap::{Parser, ValueEnum};
use inference_executor::{
    CandleDeviceKind, ModelPreset, PagedExecutorOptConfig, SimulationTimingMode,
};
use inference_metrics::init_tracing;
use inference_scheduler::{ChunkedPrefillPolicy, CoalesceConfig, SchedulerConfig};
use inference_server::{build_app_state, build_router, BackendChoice, ServerConfig};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliBackend {
    Simulated,
    Candle,
    PagedCandle,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliChunkedPolicy {
    Disabled,
    FixedEqualSplit,
    Sequential256,
    Adaptive,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliDevice {
    Cpu,
    Metal,
    Cuda,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliModel {
    TinyTest,
    Qwen3_0_6b,
    Qwen3_4b,
    Qwen3_8b,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSimMode {
    Zero,
    Calibrated,
}

#[derive(Parser, Debug)]
#[command(name = "inference-server", about = "Rust-native agent-aware LLM inference server")]
struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    #[arg(long, value_enum, default_value_t = CliBackend::Simulated)]
    backend: CliBackend,
    #[arg(long, value_enum, default_value_t = CliDevice::Cpu)]
    device: CliDevice,
    #[arg(long, value_enum, default_value_t = CliModel::Qwen3_0_6b)]
    model_preset: CliModel,
    #[arg(long)]
    weights_dir: Option<PathBuf>,
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    #[arg(long)]
    dtype: Option<String>,
    #[arg(long, value_enum, default_value_t = CliSimMode::Zero)]
    sim_mode: CliSimMode,
    #[arg(long, default_value_t = 4096)]
    kv_blocks: usize,
    #[arg(long, default_value_t = false)]
    overlap: bool,
    #[arg(long, default_value_t = false)]
    lockfree_queue: bool,
    #[arg(long, default_value_t = false)]
    disable_radix_cache: bool,
    #[arg(long, default_value_t = false)]
    disable_coalescing: bool,
    #[arg(long, default_value_t = false)]
    disable_critical_path: bool,
    #[arg(long, value_enum, default_value_t = CliChunkedPolicy::Adaptive)]
    chunked_prefill_policy: CliChunkedPolicy,
    #[arg(long, default_value_t = 2048)]
    max_prefill_tokens: usize,
    #[arg(long, default_value_t = 128)]
    max_batch_size: usize,
    #[arg(long, default_value_t = false)]
    disable_fused_projections: bool,
    #[arg(long, default_value_t = false)]
    disable_cuda_paged_attn: bool,
    #[arg(long, default_value_t = false)]
    disable_cuda_graphs: bool,
    #[arg(long, default_value_t = false)]
    use_flashinfer: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    init_tracing("info");
    let args = Args::parse();

    let cfg = ServerConfig {
        host: args.host.clone(),
        port: args.port,
        backend: match args.backend {
            CliBackend::Simulated => BackendChoice::Simulated,
            CliBackend::Candle => BackendChoice::Candle,
            CliBackend::PagedCandle => BackendChoice::PagedCandle,
        },
        device: match args.device {
            CliDevice::Cpu => CandleDeviceKind::Cpu,
            CliDevice::Metal => CandleDeviceKind::Metal,
            CliDevice::Cuda => CandleDeviceKind::Cuda,
        },
        model_preset: match args.model_preset {
            CliModel::TinyTest => ModelPreset::TinyTest,
            CliModel::Qwen3_0_6b => ModelPreset::Qwen3_0_6B,
            CliModel::Qwen3_4b => ModelPreset::Qwen3_4B,
            CliModel::Qwen3_8b => ModelPreset::Qwen3_8B,
        },
        weights_dir: args.weights_dir,
        tokenizer_path: args.tokenizer,
        dtype: args.dtype,
        timing_mode: match args.sim_mode {
            CliSimMode::Zero => SimulationTimingMode::ZeroDelay,
            CliSimMode::Calibrated => SimulationTimingMode::CalibratedLatency,
        },
        kv_blocks: args.kv_blocks,
        scheduler: SchedulerConfig {
            enable_overlap_scheduling: args.overlap,
            use_lockfree_queue: args.lockfree_queue,
            enable_radix_cache: !args.disable_radix_cache,
            enable_predictive_retention: !args.disable_radix_cache,
            enable_agent_critical_path: !args.disable_critical_path,
            max_prefill_tokens_per_step: args.max_prefill_tokens.max(64),
            max_batch_size: args.max_batch_size.max(1),
            chunked_prefill_policy: match args.chunked_prefill_policy {
                CliChunkedPolicy::Disabled => ChunkedPrefillPolicy::Disabled,
                CliChunkedPolicy::FixedEqualSplit => ChunkedPrefillPolicy::FixedEqualSplit,
                CliChunkedPolicy::Sequential256 => ChunkedPrefillPolicy::SequentialFixed(256),
                CliChunkedPolicy::Adaptive => ChunkedPrefillPolicy::Adaptive,
            },
            coalesce: CoalesceConfig {
                enabled: !args.disable_coalescing && !args.disable_radix_cache,
                ..Default::default()
            },
            ..Default::default()
        },
        paged_opts: PagedExecutorOptConfig {
            enable_fused_projections: !args.disable_fused_projections,
            enable_cuda_paged_attn: !args.disable_cuda_paged_attn,
            enable_cuda_graphs: !args.disable_cuda_graphs,
            use_flashinfer: args.use_flashinfer,
        },
    };

    let state = build_app_state(&cfg)?;
    let info = state.engine.backend_info();
    let app = build_router(state);
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!(
        "agent-infer server listening on http://{} (backend={}, device={}, model={})",
        addr,
        info.name,
        info.device,
        info.model_name
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("shutdown signal received");
        })
        .await?;
    Ok(())
}
