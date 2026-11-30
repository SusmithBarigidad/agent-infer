use std::path::PathBuf;

use clap::{Parser, ValueEnum};
use inference_executor::{
    CandleDeviceKind, ModelPreset, PagedExecutorOptConfig, SimulationTimingMode,
};
use inference_metrics::init_tracing;
use inference_scheduler::{
    ChunkedPrefillPolicy, CoalesceConfig, HardwareCostModel, SchedulerConfig, SchedulingPolicy,
};
use inference_server::{
    build_app_state, build_router, proxy::UpstreamEngine, BackendChoice, ServerConfig,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliBackend {
    Simulated,
    Candle,
    PagedCandle,
    Proxy,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliUpstreamEngine {
    Vllm,
    Sglang,
    Generic,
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

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSchedulingPolicy {
    Fifo,
    Lpm,
    UnconditionalCoalescing,
    CriticalPath,
    ContinuumTtl,
    TopasWorkflow,
    Acaas,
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
    #[arg(long, value_enum, default_value_t = CliSchedulingPolicy::Acaas)]
    scheduling_policy: CliSchedulingPolicy,
    #[arg(long)]
    upstream_url: Option<String>,
    #[arg(long, value_enum, default_value_t = CliUpstreamEngine::Vllm)]
    upstream_engine: CliUpstreamEngine,
    #[arg(long, default_value_t = 64)]
    proxy_max_inflight: usize,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    init_tracing("info");
    let args = Args::parse();

    let model_preset = match args.model_preset {
        CliModel::TinyTest => ModelPreset::TinyTest,
        CliModel::Qwen3_0_6b => ModelPreset::Qwen3_0_6B,
        CliModel::Qwen3_4b => ModelPreset::Qwen3_4B,
        CliModel::Qwen3_8b => ModelPreset::Qwen3_8B,
    };
    let policy = match args.scheduling_policy {
        CliSchedulingPolicy::Fifo => SchedulingPolicy::Fifo,
        CliSchedulingPolicy::Lpm => SchedulingPolicy::LongestPrefixMatch,
        CliSchedulingPolicy::UnconditionalCoalescing => SchedulingPolicy::UnconditionalCoalescing,
        CliSchedulingPolicy::CriticalPath => SchedulingPolicy::CriticalPathOnly,
        CliSchedulingPolicy::ContinuumTtl => SchedulingPolicy::ContinuumTtl,
        CliSchedulingPolicy::TopasWorkflow => SchedulingPolicy::TopasWorkflow,
        CliSchedulingPolicy::Acaas => SchedulingPolicy::AdaptiveCostAware,
    };
    let mut sched_cfg = SchedulerConfig::default().with_policy(policy);
    sched_cfg.cost_model = HardwareCostModel::for_preset_a40(model_preset);
    sched_cfg.enable_overlap_scheduling = args.overlap;
    sched_cfg.use_lockfree_queue = args.lockfree_queue;
    if args.disable_radix_cache {
        sched_cfg.enable_radix_cache = false;
        sched_cfg.enable_predictive_retention = false;
        sched_cfg.coalesce.enabled = false;
    }
    if args.disable_coalescing {
        sched_cfg.coalesce.enabled = false;
    }
    if args.disable_critical_path {
        sched_cfg.enable_agent_critical_path = false;
    }
    sched_cfg.max_prefill_tokens_per_step = args.max_prefill_tokens.max(64);
    sched_cfg.max_batch_size = args.max_batch_size.max(1);
    sched_cfg.chunked_prefill_policy = match args.chunked_prefill_policy {
        CliChunkedPolicy::Disabled => ChunkedPrefillPolicy::Disabled,
        CliChunkedPolicy::FixedEqualSplit => ChunkedPrefillPolicy::FixedEqualSplit,
        CliChunkedPolicy::Sequential256 => ChunkedPrefillPolicy::SequentialFixed(256),
        CliChunkedPolicy::Adaptive => ChunkedPrefillPolicy::Adaptive,
    };
    sched_cfg.coalesce = CoalesceConfig {
        enabled: sched_cfg.coalesce.enabled && !args.disable_coalescing && !args.disable_radix_cache,
        ..sched_cfg.coalesce
    };

    let cfg = ServerConfig {
        host: args.host.clone(),
        port: args.port,
        backend: match args.backend {
            CliBackend::Simulated => BackendChoice::Simulated,
            CliBackend::Candle => BackendChoice::Candle,
            CliBackend::PagedCandle => BackendChoice::PagedCandle,
            CliBackend::Proxy => BackendChoice::Proxy,
        },
        device: match args.device {
            CliDevice::Cpu => CandleDeviceKind::Cpu,
            CliDevice::Metal => CandleDeviceKind::Metal,
            CliDevice::Cuda => CandleDeviceKind::Cuda,
        },
        model_preset,
        weights_dir: args.weights_dir,
        tokenizer_path: args.tokenizer,
        dtype: args.dtype,
        timing_mode: match args.sim_mode {
            CliSimMode::Zero => SimulationTimingMode::ZeroDelay,
            CliSimMode::Calibrated => SimulationTimingMode::CalibratedLatency,
        },
        kv_blocks: args.kv_blocks,
        scheduler: sched_cfg,
        paged_opts: PagedExecutorOptConfig {
            enable_fused_projections: !args.disable_fused_projections,
            enable_cuda_paged_attn: !args.disable_cuda_paged_attn,
            enable_cuda_graphs: !args.disable_cuda_graphs,
            use_flashinfer: args.use_flashinfer,
        },
        upstream_url: args.upstream_url,
        upstream_engine: match args.upstream_engine {
            CliUpstreamEngine::Vllm => UpstreamEngine::Vllm,
            CliUpstreamEngine::Sglang => UpstreamEngine::Sglang,
            CliUpstreamEngine::Generic => UpstreamEngine::Generic,
        },
        proxy_max_inflight: args.proxy_max_inflight.max(1),
    };

    let state = build_app_state(&cfg)?;
    let (backend_name, model_name) = state.backend_summary();
    let app = build_router(state);
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!(
        "agent-infer server listening on http://{} (backend={}, model={})",
        addr,
        backend_name,
        model_name
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("shutdown signal received");
        })
        .await?;
    Ok(())
}
