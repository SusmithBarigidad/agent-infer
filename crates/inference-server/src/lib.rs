//! OpenAI-compatible Axum + Tokio HTTP and SSE streaming server.

pub mod openai;
pub mod routes;
pub mod sse;

use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use inference_executor::{
    CandleDeviceKind, CandleExecutor, GpuProfile, ModelExecutor, ModelPreset,
    SimulatedGpuExecutor, SimulationTimingMode,
};
use inference_memory::BlockPool;
use inference_metrics::{MetricsRegistry, SloConfig};
use inference_scheduler::{InferenceEngine, SchedulerConfig};
use inference_tokenizer::{FastByteTokenizer, HfTokenizer, Tokenizer};
use serde::{Deserialize, Serialize};
use tower_http::cors::CorsLayer;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendChoice {
    Simulated,
    Candle,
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
    pub timing_mode: SimulationTimingMode,
    pub kv_blocks: usize,
    pub scheduler: SchedulerConfig,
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
            timing_mode: SimulationTimingMode::ZeroDelay,
            kv_blocks: 4096,
            scheduler: SchedulerConfig::default(),
        }
    }
}

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<InferenceEngine>,
    pub tokenizer: Arc<dyn Tokenizer>,
    pub model_name: String,
}

pub fn build_app_state(cfg: &ServerConfig) -> anyhow::Result<AppState> {
    let block_cfg = cfg
        .model_preset
        .block_config(cfg.kv_blocks, cfg.scheduler.block_size_tokens);
    let pool = BlockPool::new(block_cfg, cfg.scheduler.kv_high_watermark);
    let metrics = Arc::new(MetricsRegistry::new(SloConfig::default()));

    let tokenizer: Arc<dyn Tokenizer> = if let Some(ref tok_path) = cfg.tokenizer_path {
        Arc::new(HfTokenizer::from_file(tok_path, None)?)
    } else {
        Arc::new(FastByteTokenizer::new())
    };

    let executor: Arc<dyn ModelExecutor> = match cfg.backend {
        BackendChoice::Simulated => Arc::new(SimulatedGpuExecutor::new(
            cfg.model_preset,
            GpuProfile::H100_80GB,
            cfg.timing_mode,
            cfg.kv_blocks,
            cfg.scheduler.block_size_tokens,
            true,
        )),
        BackendChoice::Candle => {
            if let Some(ref wdir) = cfg.weights_dir {
                Arc::new(CandleExecutor::from_safetensors_dir(
                    cfg.device,
                    wdir,
                    cfg.model_preset,
                    cfg.kv_blocks,
                )?)
            } else {
                Arc::new(CandleExecutor::new_tiny_deterministic(
                    cfg.device,
                    tokenizer.vocab_size().min(1024),
                    cfg.kv_blocks,
                )?)
            }
        }
    };

    let mut sched_cfg = cfg.scheduler.clone();
    sched_cfg.model_id = cfg.model_preset.name().to_string();

    let engine = Arc::new(InferenceEngine::start(sched_cfg, pool, executor, metrics));
    Ok(AppState {
        engine,
        tokenizer,
        model_name: cfg.model_preset.name().to_string(),
    })
}

pub fn build_router(state: AppState) -> Router {
    routes::router(state).layer(CorsLayer::permissive())
}
