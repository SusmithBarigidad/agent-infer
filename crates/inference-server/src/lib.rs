//! OpenAI-compatible Axum + Tokio HTTP and SSE streaming server.

pub mod openai;
pub mod proxy;
pub mod routes;
pub mod sse;

use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use inference_executor::{
    CandleDeviceKind, CandleExecutor, GpuProfile, ModelExecutor, ModelPreset,
    PagedCandleQwen3Executor, PagedExecutorOptConfig, SimulatedGpuExecutor, SimulationTimingMode,
};
use inference_memory::BlockPool;
use inference_metrics::{MetricsRegistry, SloConfig};
use inference_scheduler::{InferenceEngine, SchedulerConfig};
use inference_tokenizer::{FastByteTokenizer, HfTokenizer, Tokenizer};
use proxy::{AcaasProxyState, ProxyConfig, UpstreamEngine};
use serde::{Deserialize, Serialize};
use tower_http::cors::CorsLayer;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackendChoice {
    Simulated,
    Candle,
    PagedCandle,
    Proxy,
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub backend: BackendChoice,
    pub device: CandleDeviceKind,
    pub model_preset: ModelPreset,
    pub weights_dir: Option<PathBuf>,
    pub tokenizer_path: Option<PathBuf>,
    pub dtype: Option<String>,
    pub timing_mode: SimulationTimingMode,
    pub kv_blocks: usize,
    pub scheduler: SchedulerConfig,
    pub paged_opts: PagedExecutorOptConfig,
    pub upstream_url: Option<String>,
    pub upstream_engine: UpstreamEngine,
    pub proxy_max_inflight: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            backend: BackendChoice::Simulated,
            device: CandleDeviceKind::Cpu,
            model_preset: ModelPreset::Qwen3_0_6B,
            weights_dir: None,
            tokenizer_path: None,
            dtype: None,
            timing_mode: SimulationTimingMode::ZeroDelay,
            kv_blocks: 4096,
            scheduler: SchedulerConfig::default(),
            paged_opts: PagedExecutorOptConfig::default(),
            upstream_url: None,
            upstream_engine: UpstreamEngine::Vllm,
            proxy_max_inflight: 64,
        }
    }
}

#[derive(Clone)]
pub enum ServerBackend {
    Native(Arc<InferenceEngine>),
    Proxy(Arc<AcaasProxyState>),
}

#[derive(Clone)]
pub struct AppState {
    pub backend: ServerBackend,
    pub tokenizer: Arc<dyn Tokenizer>,
    pub model_name: String,
}

impl AppState {
    pub fn backend_summary(&self) -> (String, String) {
        match &self.backend {
            ServerBackend::Native(e) => {
                let info = e.backend_info();
                (info.name, info.model_name)
            }
            ServerBackend::Proxy(p) => (
                format!("{} ({})", p.cfg.upstream_engine.as_str(), p.cfg.upstream_url),
                p.cfg.model_name.clone(),
            ),
        }
    }
}

pub fn build_app_state(cfg: &ServerConfig) -> anyhow::Result<AppState> {
    let tokenizer: Arc<dyn Tokenizer> = if let Some(ref tok_path) = cfg.tokenizer_path {
        Arc::new(HfTokenizer::from_file(tok_path, None)?)
    } else if let Some(ref wdir) = cfg.weights_dir {
        let candidate = wdir.join("tokenizer.json");
        if candidate.is_file() {
            Arc::new(HfTokenizer::from_file(candidate, None)?)
        } else {
            Arc::new(FastByteTokenizer::new())
        }
    } else {
        Arc::new(FastByteTokenizer::new())
    };

    if cfg.backend == BackendChoice::Proxy {
        let upstream_url = cfg
            .upstream_url
            .clone()
            .unwrap_or_else(|| "http://127.0.0.1:8000".to_string());
        let mut sched_cfg = cfg.scheduler.clone();
        sched_cfg.model_id = cfg.model_preset.name().to_string();
        let proxy_cfg = ProxyConfig {
            upstream_url,
            upstream_engine: cfg.upstream_engine,
            model_name: cfg.model_preset.name().to_string(),
            scheduler: sched_cfg,
            max_inflight: cfg.proxy_max_inflight.max(1),
            coalesce_wait_timeout_ms: 5_000,
        };
        let proxy = AcaasProxyState::start(proxy_cfg, Arc::clone(&tokenizer))?;
        return Ok(AppState {
            backend: ServerBackend::Proxy(proxy),
            tokenizer,
            model_name: cfg.model_preset.name().to_string(),
        });
    }

    let block_cfg = cfg
        .model_preset
        .block_config(cfg.kv_blocks, cfg.scheduler.block_size_tokens);
    let pool = BlockPool::new(block_cfg, cfg.scheduler.kv_high_watermark);
    let metrics = Arc::new(MetricsRegistry::new(SloConfig::default()));

    let executor: Arc<dyn ModelExecutor> = match cfg.backend {
        BackendChoice::Simulated | BackendChoice::Proxy => Arc::new(SimulatedGpuExecutor::new(
            cfg.model_preset,
            GpuProfile::H100_80GB,
            cfg.timing_mode,
            cfg.kv_blocks,
            cfg.scheduler.block_size_tokens,
            true,
        )),
        BackendChoice::Candle => {
            if let Some(ref wdir) = cfg.weights_dir {
                Arc::new(CandleExecutor::from_safetensors_dir_with_dtype(
                    cfg.device,
                    wdir,
                    cfg.model_preset,
                    cfg.kv_blocks,
                    cfg.dtype.as_deref(),
                )?)
            } else {
                Arc::new(CandleExecutor::new_tiny_deterministic(
                    cfg.device,
                    tokenizer.vocab_size().min(1024),
                    cfg.kv_blocks,
                )?)
            }
        }
        BackendChoice::PagedCandle => {
            if let Some(ref wdir) = cfg.weights_dir {
                Arc::new(PagedCandleQwen3Executor::from_safetensors_dir_with_opts(
                    cfg.device,
                    wdir,
                    cfg.model_preset,
                    cfg.kv_blocks,
                    cfg.scheduler.block_size_tokens,
                    cfg.dtype.as_deref(),
                    cfg.paged_opts,
                )?)
            } else {
                Arc::new(PagedCandleQwen3Executor::new_tiny_deterministic_with_opts(
                    cfg.device,
                    tokenizer.vocab_size().min(1024),
                    cfg.kv_blocks,
                    cfg.scheduler.block_size_tokens,
                    cfg.paged_opts,
                )?)
            }
        }
    };

    let mut sched_cfg = cfg.scheduler.clone();
    sched_cfg.model_id = cfg.model_preset.name().to_string();

    let engine = Arc::new(InferenceEngine::start(sched_cfg, pool, executor, metrics));
    Ok(AppState {
        backend: ServerBackend::Native(engine),
        tokenizer,
        model_name: cfg.model_preset.name().to_string(),
    })
}

pub fn build_router(state: AppState) -> Router {
    routes::router(state).layer(CorsLayer::permissive())
}
