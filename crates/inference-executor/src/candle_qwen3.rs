use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::qwen3::{Config as Qwen3Config, ModelForCausalLM};
use inference_memory::DeviceKind;
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::types::{
    BackendInfo, ExecutionBatch, ExecutorError, ModelExecutor, ModelPreset, SeqStepOutput,
    StepOutput,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CandleDeviceKind {
    Cpu,
    Metal,
    Cuda,
}

impl CandleDeviceKind {
    pub fn into_device(self) -> Result<Device, ExecutorError> {
        match self {
            CandleDeviceKind::Cpu => Ok(Device::Cpu),
            CandleDeviceKind::Metal => {
                #[cfg(feature = "metal")]
                {
                    Device::new_metal(0).map_err(|e| ExecutorError::Backend(e.to_string()))
                }
                #[cfg(not(feature = "metal"))]
                {
                    Err(ExecutorError::Backend(
                        "Metal backend requested, but binary was compiled without `--features metal`"
                            .to_string(),
                    ))
                }
            }
            CandleDeviceKind::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    Device::new_cuda(0).map_err(|e| ExecutorError::Backend(e.to_string()))
                }
                #[cfg(not(feature = "cuda"))]
                {
                    Err(ExecutorError::Backend(
                        "CUDA backend requested, but binary was compiled without `--features cuda`"
                            .to_string(),
                    ))
                }
            }
        }
    }

    pub const fn as_device_kind(self) -> DeviceKind {
        match self {
            CandleDeviceKind::Cpu => DeviceKind::Cpu,
            CandleDeviceKind::Metal => DeviceKind::Metal,
            CandleDeviceKind::Cuda => DeviceKind::Cuda,
        }
    }
}

struct SequenceModelState {
    model: ModelForCausalLM,
    kv_len: usize,
}

/// Pure-Rust Candle tensor execution backend supporting Qwen3 models on CPU, Apple Metal, and CUDA.
///
/// Each active sequence receives a cloned `ModelForCausalLM` sharing immutable `Arc`-backed
/// weight tensors on `device` while maintaining an isolated per-sequence KV cache.
pub struct CandleExecutor {
    device_kind: CandleDeviceKind,
    device: Device,
    dtype: DType,
    model_name: String,
    vocab_size: usize,
    kv_blocks: usize,
    template_model: ModelForCausalLM,
    sequences: Mutex<FxHashMap<u64, SequenceModelState>>,
}

impl CandleExecutor {
    /// Builds a deterministic tiny Qwen3 model in-memory for offline CPU/Metal correctness tests
    /// and local smoke testing without external weight downloads.
    pub fn new_tiny_deterministic(
        device_kind: CandleDeviceKind,
        vocab_size: usize,
        kv_blocks: usize,
    ) -> Result<Self, ExecutorError> {
        let device = device_kind.into_device()?;
        let dtype = DType::F32;
        let cfg = tiny_qwen3_config(vocab_size);
        let tensors = build_deterministic_qwen3_tensors(&cfg, &device, dtype)
            .map_err(|e| ExecutorError::ModelLoad(e.to_string()))?;
        let vb = VarBuilder::from_tensors(tensors, dtype, &device);
        let template_model =
            ModelForCausalLM::new(&cfg, vb).map_err(|e| ExecutorError::ModelLoad(e.to_string()))?;

        Ok(Self {
            device_kind,
            device,
            dtype,
            model_name: format!("qwen3-tiny-test ({})", device_kind.as_device_kind()),
            vocab_size: cfg.vocab_size,
            kv_blocks,
            template_model,
            sequences: Mutex::new(FxHashMap::default()),
        })
    }

    /// Loads real Qwen3 weights (`config.json` + `*.safetensors`) from `weights_dir` onto `device_kind`.
    pub fn from_safetensors_dir(
        device_kind: CandleDeviceKind,
        weights_dir: impl AsRef<Path>,
        preset: ModelPreset,
        kv_blocks: usize,
    ) -> Result<Self, ExecutorError> {
        Self::from_safetensors_dir_with_dtype(device_kind, weights_dir, preset, kv_blocks, None)
    }

    /// Loads real Qwen3 weights with an optional explicit `DType` override (e.g. `"f16"`, `"bf16"`, `"f32"`).
    pub fn from_safetensors_dir_with_dtype(
        device_kind: CandleDeviceKind,
        weights_dir: impl AsRef<Path>,
        preset: ModelPreset,
        kv_blocks: usize,
        dtype_str: Option<&str>,
    ) -> Result<Self, ExecutorError> {
        let dir = weights_dir.as_ref();
        let (cfg, safetensor_files) = load_qwen3_files(dir)?;
        let device = device_kind.into_device()?;
        let dtype = resolve_qwen3_dtype(device_kind, dtype_str)?;
        // SAFETY: Weight files are immutable read-only safetensors shards on disk.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&safetensor_files, dtype, &device)
                .map_err(|e| ExecutorError::ModelLoad(e.to_string()))?
        };
        let template_model =
            ModelForCausalLM::new(&cfg, vb).map_err(|e| ExecutorError::ModelLoad(e.to_string()))?;

        Ok(Self {
            device_kind,
            device,
            dtype,
            model_name: preset.name().to_string(),
            vocab_size: cfg.vocab_size,
            kv_blocks,
            template_model,
            sequences: Mutex::new(FxHashMap::default()),
        })
    }

    /// Runs a single-sequence forward step and returns full next-token logits (`Vec<f32>`).
    /// Useful for numerical equivalence tests (CPU vs Metal, full-prefill vs incremental KV).
    pub fn forward_logits(
        &self,
        seq_id: u64,
        tokens: &[u32],
        offset: usize,
    ) -> Result<Vec<f32>, ExecutorError> {
        let mut guard = self.sequences.lock();
        let state = guard.entry(seq_id).or_insert_with(|| {
            let mut m = self.template_model.clone();
            m.clear_kv_cache();
            SequenceModelState { model: m, kv_len: 0 }
        });

        let mapped: Vec<u32> = tokens
            .iter()
            .map(|&t| t % (self.vocab_size as u32))
            .collect();
        let len = mapped.len();
        let input = Tensor::from_vec(mapped, (1, len), &self.device)
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;
        let logits = state
            .model
            .forward(&input, offset)
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;
        state.kv_len = offset + len;
        let logits_f32 = logits
            .i((0, 0))
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;
        Ok(logits_f32)
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn release_seq(&self, seq_id: u64) {
        self.sequences.lock().remove(&seq_id);
    }
}

#[derive(Deserialize)]
struct HfQwen3Config {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    head_dim: usize,
    #[serde(default)]
    attention_bias: bool,
    num_key_value_heads: usize,
    max_position_embeddings: usize,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    max_window_layers: Option<usize>,
    #[serde(default = "default_true")]
    tie_word_embeddings: bool,
    rope_theta: f64,
    rms_norm_eps: f64,
    #[serde(default)]
    use_sliding_window: bool,
    #[serde(default = "default_silu")]
    hidden_act: candle_nn::Activation,
}

fn default_true() -> bool {
    true
}

fn default_silu() -> candle_nn::Activation {
    candle_nn::Activation::Silu
}

pub(crate) fn load_qwen3_files(
    dir: &Path,
) -> Result<(Qwen3Config, Vec<std::path::PathBuf>), ExecutorError> {
    let config_path = dir.join("config.json");
    let cfg_bytes = std::fs::read(&config_path).map_err(|e| {
        ExecutorError::ModelLoad(format!("failed to read {}: {e}", config_path.display()))
    })?;
    let cfg = parse_qwen3_config(&cfg_bytes)?;

    let mut safetensor_files = Vec::new();
    let single = dir.join("model.safetensors");
    if single.exists() {
        safetensor_files.push(single);
    } else {
        let entries = std::fs::read_dir(dir).map_err(|e| {
            ExecutorError::ModelLoad(format!("failed to list {}: {e}", dir.display()))
        })?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                safetensor_files.push(p);
            }
        }
        safetensor_files.sort();
    }
    if safetensor_files.is_empty() {
        return Err(ExecutorError::ModelLoad(format!(
            "no .safetensors weight files found in {}",
            dir.display()
        )));
    }
    Ok((cfg, safetensor_files))
}

pub(crate) fn resolve_qwen3_dtype(
    device_kind: CandleDeviceKind,
    dtype_str: Option<&str>,
) -> Result<DType, ExecutorError> {
    match dtype_str {
        Some("f32") => Ok(DType::F32),
        Some("f16") => Ok(DType::F16),
        Some("bf16") => Ok(DType::BF16),
        Some(other) => Err(ExecutorError::ModelLoad(format!(
            "unsupported dtype override '{other}' (expected f32, f16, or bf16)"
        ))),
        None => Ok(match device_kind {
            CandleDeviceKind::Cpu => DType::F32,
            CandleDeviceKind::Metal => DType::F16,
            CandleDeviceKind::Cuda => DType::BF16,
        }),
    }
}

pub(crate) fn parse_qwen3_config(bytes: &[u8]) -> Result<Qwen3Config, ExecutorError> {
    if let Ok(cfg) = serde_json::from_slice::<Qwen3Config>(bytes) {
        return Ok(cfg);
    }
    let hf: HfQwen3Config = serde_json::from_slice(bytes)
        .map_err(|e| ExecutorError::ModelLoad(format!("invalid Qwen3 config.json: {e}")))?;
    Ok(Qwen3Config {
        vocab_size: hf.vocab_size,
        hidden_size: hf.hidden_size,
        intermediate_size: hf.intermediate_size,
        num_hidden_layers: hf.num_hidden_layers,
        num_attention_heads: hf.num_attention_heads,
        head_dim: hf.head_dim,
        attention_bias: hf.attention_bias,
        num_key_value_heads: hf.num_key_value_heads,
        max_position_embeddings: hf.max_position_embeddings,
        sliding_window: hf.sliding_window,
        max_window_layers: hf.max_window_layers.unwrap_or(hf.num_hidden_layers),
        tie_word_embeddings: hf.tie_word_embeddings,
        rope_theta: hf.rope_theta,
        rms_norm_eps: hf.rms_norm_eps,
        use_sliding_window: hf.use_sliding_window,
        hidden_act: hf.hidden_act,
    })
}

impl ModelExecutor for CandleExecutor {
    fn execute_step(&self, batch: &ExecutionBatch) -> Result<StepOutput, ExecutorError> {
        let start = Instant::now();
        let mut seq_outputs = Vec::with_capacity(batch.sequences.len());

        for seq in &batch.sequences {
            if seq.token_ids.is_empty() {
                seq_outputs.push(SeqStepOutput {
                    seq_id: seq.seq_id,
                    sampled_token: None,
                });
                continue;
            }
            let logits = self.forward_logits(seq.seq_id, &seq.token_ids, seq.position_offset)?;
            let sampled = if !seq.is_prefill_chunk || seq.is_final_prefill_chunk {
                Some(sample_from_logits(&logits, seq.temperature))
            } else {
                None
            };
            seq_outputs.push(SeqStepOutput {
                seq_id: seq.seq_id,
                sampled_token: sampled,
            });
        }

        let elapsed_us = start.elapsed().as_micros() as u64;
        Ok(StepOutput {
            step_id: batch.step_id,
            seq_outputs,
            kernel_launch_us: 0,
            step_exec_us: elapsed_us,
            cuda_graph_replayed: false,
        })
    }

    fn backend_info(&self) -> BackendInfo {
        BackendInfo {
            name: format!("candle-{}", self.device_kind.as_device_kind()),
            device: self.device_kind.as_device_kind(),
            model_name: self.model_name.clone(),
            supports_cuda_graphs: false,
        }
    }

    fn kv_capacity_blocks(&self) -> usize {
        self.kv_blocks
    }

    fn supports_external_paged_kv(&self) -> bool {
        false
    }

    fn release_sequence(&self, seq_id: u64) {
        self.sequences.lock().remove(&seq_id);
    }
}

pub(crate) fn sample_from_logits(logits: &[f32], _temperature: f32) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

pub(crate) fn tiny_qwen3_config(vocab_size: usize) -> Qwen3Config {
    Qwen3Config {
        vocab_size,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        head_dim: 16,
        attention_bias: false,
        num_key_value_heads: 2,
        max_position_embeddings: 2048,
        sliding_window: None,
        max_window_layers: 2,
        tie_word_embeddings: true,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        use_sliding_window: false,
        hidden_act: candle_nn::Activation::Silu,
    }
}

fn det_tensor(
    shape: &[usize],
    seed: u64,
    scale: f32,
    device: &Device,
    dtype: DType,
) -> candle_core::Result<Tensor> {
    let numel: usize = shape.iter().product();
    let mut data = Vec::with_capacity(numel);
    let mut s = seed ^ 0x9e3779b97f4a7c15;
    for _ in 0..numel {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
        data.push(u * scale);
    }
    Tensor::from_vec(data, shape, device)?.to_dtype(dtype)
}

fn ones_tensor(shape: &[usize], device: &Device, dtype: DType) -> candle_core::Result<Tensor> {
    Tensor::ones(shape, DType::F32, device)?.to_dtype(dtype)
}

pub(crate) fn build_deterministic_qwen3_tensors(
    cfg: &Qwen3Config,
    device: &Device,
    dtype: DType,
) -> candle_core::Result<HashMap<String, Tensor>> {
    let mut map = HashMap::new();
    map.insert(
        "model.embed_tokens.weight".to_string(),
        det_tensor(&[cfg.vocab_size, cfg.hidden_size], 1, 0.05, device, dtype)?,
    );
    map.insert(
        "model.norm.weight".to_string(),
        ones_tensor(&[cfg.hidden_size], device, dtype)?,
    );

    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    for i in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{i}");
        let s = (i as u64 + 1) * 100;
        map.insert(
            format!("{p}.input_layernorm.weight"),
            ones_tensor(&[cfg.hidden_size], device, dtype)?,
        );
        map.insert(
            format!("{p}.post_attention_layernorm.weight"),
            ones_tensor(&[cfg.hidden_size], device, dtype)?,
        );
        map.insert(
            format!("{p}.self_attn.q_proj.weight"),
            det_tensor(&[q_dim, cfg.hidden_size], s + 1, 0.04, device, dtype)?,
        );
        map.insert(
            format!("{p}.self_attn.k_proj.weight"),
            det_tensor(&[kv_dim, cfg.hidden_size], s + 2, 0.04, device, dtype)?,
        );
        map.insert(
            format!("{p}.self_attn.v_proj.weight"),
            det_tensor(&[kv_dim, cfg.hidden_size], s + 3, 0.04, device, dtype)?,
        );
        map.insert(
            format!("{p}.self_attn.o_proj.weight"),
            det_tensor(&[cfg.hidden_size, q_dim], s + 4, 0.04, device, dtype)?,
        );
        map.insert(
            format!("{p}.self_attn.q_norm.weight"),
            ones_tensor(&[cfg.head_dim], device, dtype)?,
        );
        map.insert(
            format!("{p}.self_attn.k_norm.weight"),
            ones_tensor(&[cfg.head_dim], device, dtype)?,
        );
        map.insert(
            format!("{p}.mlp.gate_proj.weight"),
            det_tensor(&[cfg.intermediate_size, cfg.hidden_size], s + 5, 0.04, device, dtype)?,
        );
        map.insert(
            format!("{p}.mlp.up_proj.weight"),
            det_tensor(&[cfg.intermediate_size, cfg.hidden_size], s + 6, 0.04, device, dtype)?,
        );
        map.insert(
            format!("{p}.mlp.down_proj.weight"),
            det_tensor(&[cfg.hidden_size, cfg.intermediate_size], s + 7, 0.04, device, dtype)?,
        );
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_incremental_kv_matches_full_prefill_logits() {
        let exec = CandleExecutor::new_tiny_deterministic(CandleDeviceKind::Cpu, 512, 128).unwrap();
        let prompt = [12u32, 45, 78, 99, 123];

        // Sequence 1: full forward of all 5 tokens at offset 0
        let full_logits = exec.forward_logits(1, &prompt, 0).unwrap();

        // Sequence 2: prefill first 4 tokens, then incremental 1-token decode at offset 4
        let _ = exec.forward_logits(2, &prompt[..4], 0).unwrap();
        let inc_logits = exec.forward_logits(2, &prompt[4..], 4).unwrap();

        let max_diff = full_logits
            .iter()
            .zip(inc_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "incremental KV decode diverged from full prefill: max_diff={max_diff}"
        );
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_qwen3_matches_cpu_within_tolerance() {
        let cpu = CandleExecutor::new_tiny_deterministic(CandleDeviceKind::Cpu, 512, 128).unwrap();
        let metal =
            CandleExecutor::new_tiny_deterministic(CandleDeviceKind::Metal, 512, 128).unwrap();

        let prompt = [10u32, 20, 30, 40, 50, 60];
        let cpu_l1 = cpu.forward_logits(1, &prompt, 0).unwrap();
        let met_l1 = metal.forward_logits(1, &prompt, 0).unwrap();
        let diff_prefill = cpu_l1
            .iter()
            .zip(met_l1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_prefill < 1e-3,
            "Metal vs CPU prefill diff too high: {diff_prefill}"
        );

        let next_tok = sample_from_logits(&cpu_l1, 0.0);
        let cpu_l2 = cpu.forward_logits(1, &[next_tok], prompt.len()).unwrap();
        let met_l2 = metal.forward_logits(1, &[next_tok], prompt.len()).unwrap();
        let diff_decode = cpu_l2
            .iter()
            .zip(met_l2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_decode < 1e-3,
            "Metal vs CPU decode diff too high: {diff_decode}"
        );
    }
}
