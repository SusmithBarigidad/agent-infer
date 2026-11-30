use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use candle_core::{DType, Device, IndexOp, Module, Result as CandleResult, Tensor};
use candle_nn::{
    embedding, linear_b, linear_no_bias, rms_norm, Activation, Embedding, Linear, RmsNorm,
    VarBuilder,
};
use candle_transformers::models::qwen3::Config as Qwen3Config;
use candle_transformers::utils::repeat_kv;
use parking_lot::Mutex;
#[cfg(feature = "cuda")]
use rustc_hash::FxHashMap;

use crate::candle_qwen3::{
    build_deterministic_qwen3_tensors, load_qwen3_files, resolve_qwen3_dtype, sample_from_logits,
    tiny_qwen3_config, CandleDeviceKind,
};
#[cfg(feature = "cuda")]
use crate::cuda_ffi;
#[cfg(feature = "cuda")]
use crate::cuda_graph::{CudaGraphBucketCache, CudaGraphStats, DEFAULT_DECODE_BUCKETS};
use crate::types::{
    BackendInfo, ExecutionBatch, ExecutorError, ModelExecutor, ModelPreset, ScheduledSeqInput,
    SeqStepOutput, StepOutput,
};

#[cfg(feature = "cuda")]
const GRAPH_MAX_BLOCKS_PER_SEQ: usize = 256;

/// Optimization toggles for `PagedCandleQwen3Executor` (used for independent Phase 3 ablations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedExecutorOptConfig {
    /// Fuse `q_proj+k_proj+v_proj` into one `qkv_proj`, `gate_proj+up_proj` into one `gate_up_proj`,
    /// disable Candle CUDA event tracking overhead, and perform greedy argmax on device.
    pub enable_fused_projections: bool,
    /// Use batch-wide custom CUDA paged decode/prefill kernels + fused RoPE/KV-write + SiLU*up.
    pub enable_cuda_paged_attn: bool,
    /// Capture & replay CUDA Graphs for fixed pure-decode batch buckets.
    pub enable_cuda_graphs: bool,
    /// Prefer AOT FlashInfer paged decode when built with `FLASHINFER_INCLUDE_DIR`.
    pub use_flashinfer: bool,
}

impl Default for PagedExecutorOptConfig {
    fn default() -> Self {
        Self {
            enable_fused_projections: true,
            enable_cuda_paged_attn: true,
            enable_cuda_graphs: true,
            use_flashinfer: false,
        }
    }
}

struct RotaryEmb {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmb {
    fn new(dtype: DType, cfg: &Qwen3Config, dev: &Device) -> CandleResult<Self> {
        let dim = cfg.head_dim;
        let max_seq_len = cfg.max_position_embeddings;
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / cfg.rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_len), dev)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: freqs.sin()?.to_dtype(dtype)?.contiguous()?,
            cos: freqs.cos()?.to_dtype(dtype)?.contiguous()?,
        })
    }

    fn apply(&self, q: &Tensor, k: &Tensor, offset: usize) -> CandleResult<(Tensor, Tensor)> {
        let (_, _, seq_len, _) = q.dims4()?;
        let cos = self.cos.narrow(0, offset, seq_len)?;
        let sin = self.sin.narrow(0, offset, seq_len)?;
        let q_emb = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k_emb = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q_emb, k_emb))
    }
}

enum MlpGateUp {
    Fused {
        gate_up_proj: Linear,
        inter_dim: usize,
    },
    Separate {
        gate_proj: Linear,
        up_proj: Linear,
    },
}

struct PagedQwen3Mlp {
    gate_up: MlpGateUp,
    down_proj: Linear,
    act_fn: Activation,
}

impl PagedQwen3Mlp {
    fn new(cfg: &Qwen3Config, vb: VarBuilder, fused: bool) -> CandleResult<Self> {
        let gate = linear_no_bias(cfg.hidden_size, cfg.intermediate_size, vb.pp("gate_proj"))?;
        let up = linear_no_bias(cfg.hidden_size, cfg.intermediate_size, vb.pp("up_proj"))?;
        let gate_up = if fused {
            let w = Tensor::cat(&[gate.weight(), up.weight()], 0)?.contiguous()?;
            MlpGateUp::Fused {
                gate_up_proj: Linear::new(w, None),
                inter_dim: cfg.intermediate_size,
            }
        } else {
            MlpGateUp::Separate {
                gate_proj: gate,
                up_proj: up,
            }
        };
        Ok(Self {
            gate_up,
            down_proj: linear_no_bias(cfg.intermediate_size, cfg.hidden_size, vb.pp("down_proj"))?,
            act_fn: cfg.hidden_act,
        })
    }

    fn forward_eager(&self, x: &Tensor) -> CandleResult<Tensor> {
        let act = match &self.gate_up {
            MlpGateUp::Fused {
                gate_up_proj,
                inter_dim,
            } => {
                let gu = x.apply(gate_up_proj)?;
                let lhs = gu.narrow(1, 0, *inter_dim)?.apply(&self.act_fn)?;
                let rhs = gu.narrow(1, *inter_dim, *inter_dim)?;
                (lhs * rhs)?
            }
            MlpGateUp::Separate { gate_proj, up_proj } => {
                let lhs = x.apply(gate_proj)?.apply(&self.act_fn)?;
                let rhs = x.apply(up_proj)?;
                (lhs * rhs)?
            }
        };
        act.apply(&self.down_proj)
    }

    #[cfg(feature = "cuda")]
    fn forward_cuda(&self, x: &Tensor, total_tokens: usize) -> Result<Tensor, ExecutorError> {
        match &self.gate_up {
            MlpGateUp::Fused {
                gate_up_proj,
                inter_dim,
            } => {
                let gu = x
                    .apply(gate_up_proj)
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                let act = Tensor::zeros((total_tokens, *inter_dim), gu.dtype(), gu.device())
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                cuda_ffi::ops::silu_and_mul(&gu, &act, total_tokens, *inter_dim)?;
                act.apply(&self.down_proj)
                    .map_err(|e| ExecutorError::Backend(e.to_string()))
            }
            MlpGateUp::Separate { .. } => self
                .forward_eager(x)
                .map_err(|e| ExecutorError::Backend(e.to_string())),
        }
    }
}

enum QkvProj {
    Fused {
        qkv_proj: Linear,
        q_dim: usize,
        kv_dim: usize,
    },
    Separate {
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
    },
}

struct PagedQwen3Layer {
    input_layernorm: RmsNorm,
    qkv: QkvProj,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    mlp: PagedQwen3Mlp,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    hidden_size: usize,
    rotary_emb: Arc<RotaryEmb>,
}

impl PagedQwen3Layer {
    fn new(
        cfg: &Qwen3Config,
        rotary_emb: Arc<RotaryEmb>,
        vb: VarBuilder,
        fused: bool,
    ) -> CandleResult<Self> {
        let attn_vb = vb.pp("self_attn");
        let head_dim = cfg.head_dim;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let num_kv_groups = num_heads / num_kv_heads;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let q_proj = linear_b(cfg.hidden_size, q_dim, cfg.attention_bias, attn_vb.pp("q_proj"))?;
        let k_proj = linear_b(cfg.hidden_size, kv_dim, cfg.attention_bias, attn_vb.pp("k_proj"))?;
        let v_proj = linear_b(cfg.hidden_size, kv_dim, cfg.attention_bias, attn_vb.pp("v_proj"))?;
        let qkv = if fused {
            let w = Tensor::cat(
                &[q_proj.weight(), k_proj.weight(), v_proj.weight()],
                0,
            )?
            .contiguous()?;
            let b = match (q_proj.bias(), k_proj.bias(), v_proj.bias()) {
                (Some(qb), Some(kb), Some(vb_t)) => {
                    Some(Tensor::cat(&[qb, kb, vb_t], 0)?.contiguous()?)
                }
                _ => None,
            };
            QkvProj::Fused {
                qkv_proj: Linear::new(w, b),
                q_dim,
                kv_dim,
            }
        } else {
            QkvProj::Separate {
                q_proj,
                k_proj,
                v_proj,
            }
        };

        let o_proj = linear_b(q_dim, cfg.hidden_size, cfg.attention_bias, attn_vb.pp("o_proj"))?;
        let q_norm = rms_norm(head_dim, cfg.rms_norm_eps, attn_vb.pp("q_norm"))?;
        let k_norm = rms_norm(head_dim, cfg.rms_norm_eps, attn_vb.pp("k_norm"))?;
        let input_layernorm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?;
        let post_attention_layernorm = rms_norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )?;
        let mlp = PagedQwen3Mlp::new(cfg, vb.pp("mlp"), fused)?;

        Ok(Self {
            input_layernorm,
            qkv,
            o_proj,
            q_norm,
            k_norm,
            post_attention_layernorm,
            mlp,
            num_heads,
            num_kv_heads,
            num_kv_groups,
            head_dim,
            hidden_size: q_dim,
            rotary_emb,
        })
    }

    /// Projects `normed [T, H]` into `(q_normed [T, H_q, D], k_normed [T, H_kv, D], v_2d_view, v_row_stride)`.
    fn project_qkv(
        &self,
        normed: &Tensor,
        total_tokens: usize,
    ) -> CandleResult<(Tensor, Tensor, Tensor, usize)> {
        match &self.qkv {
            QkvProj::Fused {
                qkv_proj,
                q_dim,
                kv_dim,
            } => {
                let qkv = normed.apply(qkv_proj)?;
                let q_all = qkv
                    .narrow(1, 0, *q_dim)?
                    .contiguous()?
                    .reshape((total_tokens * self.num_heads, self.head_dim))?;
                let q_all = self
                    .q_norm
                    .forward(&q_all)?
                    .reshape((total_tokens, self.num_heads, self.head_dim))?;

                let k_all = qkv
                    .narrow(1, *q_dim, *kv_dim)?
                    .contiguous()?
                    .reshape((total_tokens * self.num_kv_heads, self.head_dim))?;
                let k_all = self
                    .k_norm
                    .forward(&k_all)?
                    .reshape((total_tokens, self.num_kv_heads, self.head_dim))?;

                let v_view = qkv.narrow(1, *q_dim + *kv_dim, *kv_dim)?;
                Ok((q_all, k_all, v_view, *q_dim + 2 * *kv_dim))
            }
            QkvProj::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => {
                let q_all = normed
                    .apply(q_proj)?
                    .reshape((total_tokens * self.num_heads, self.head_dim))?;
                let q_all = self
                    .q_norm
                    .forward(&q_all)?
                    .reshape((total_tokens, self.num_heads, self.head_dim))?;
                let k_all = normed
                    .apply(k_proj)?
                    .reshape((total_tokens * self.num_kv_heads, self.head_dim))?;
                let k_all = self
                    .k_norm
                    .forward(&k_all)?
                    .reshape((total_tokens, self.num_kv_heads, self.head_dim))?;
                let v_all = normed.apply(v_proj)?;
                Ok((q_all, k_all, v_all, self.num_kv_heads * self.head_dim))
            }
        }
    }
}

struct PagedKvPool {
    k_layers: Vec<Tensor>,
    v_layers: Vec<Tensor>,
    #[cfg(feature = "cuda")]
    splitk_scratch: Option<SplitKScratch>,
}

#[cfg(feature = "cuda")]
struct SplitKScratch {
    capacity_slots: usize,
    partial_out: Tensor,
    partial_m: Tensor,
    partial_l: Tensor,
}

impl PagedKvPool {
    fn allocate(
        num_layers: usize,
        num_blocks: usize,
        num_kv_heads: usize,
        block_size: usize,
        head_dim: usize,
        dtype: DType,
        device: &Device,
    ) -> CandleResult<Self> {
        let shape = (num_blocks, num_kv_heads, block_size, head_dim);
        let mut k_layers = Vec::with_capacity(num_layers);
        let mut v_layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k_layers.push(Tensor::zeros(shape, dtype, device)?);
            v_layers.push(Tensor::zeros(shape, dtype, device)?);
        }
        Ok(Self {
            k_layers,
            v_layers,
            #[cfg(feature = "cuda")]
            splitk_scratch: None,
        })
    }

    #[cfg(feature = "cuda")]
    fn ensure_splitk_scratch(
        &mut self,
        num_decode: usize,
        num_q_heads: usize,
        num_splits: usize,
        head_dim: usize,
        device: &Device,
    ) -> Result<(&Tensor, &Tensor, &Tensor), ExecutorError> {
        let needed = (num_decode * num_q_heads * num_splits).max(1);
        let realloc = self
            .splitk_scratch
            .as_ref()
            .is_none_or(|s| s.capacity_slots < needed);
        if realloc {
            let cap = needed.max(64 * num_q_heads * 8);
            let partial_out = Tensor::zeros(cap * head_dim, DType::F32, device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let partial_m = Tensor::zeros(cap, DType::F32, device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let partial_l = Tensor::zeros(cap, DType::F32, device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            self.splitk_scratch = Some(SplitKScratch {
                capacity_slots: cap,
                partial_out,
                partial_m,
                partial_l,
            });
        }
        let s = self.splitk_scratch.as_ref().expect("just allocated");
        Ok((&s.partial_out, &s.partial_m, &s.partial_l))
    }
}

#[cfg(feature = "cuda")]
struct CapturedDecodeBucket {
    bucket_size: usize,
    num_splits: usize,
    token_ids_dev: Tensor,
    positions_dev: Tensor,
    slot_mapping_dev: Tensor,
    decode_token_indices_dev: Tensor,
    block_tables_dev: Tensor,
    context_lens_dev: Tensor,
    out_ids_dev: Tensor,
    partial_out_dev: Tensor,
    partial_m_dev: Tensor,
    partial_l_dev: Tensor,
    graph: Option<cuda_ffi::ops::CapturedCudaGraph>,
    capture_disabled: bool,
}

#[cfg(feature = "cuda")]
struct CudaDecodeGraphRunner {
    bucket_cache: CudaGraphBucketCache,
    buckets: FxHashMap<usize, CapturedDecodeBucket>,
}

#[cfg(feature = "cuda")]
impl Default for CudaDecodeGraphRunner {
    fn default() -> Self {
        Self {
            bucket_cache: CudaGraphBucketCache::new(
                DEFAULT_DECODE_BUCKETS
                    .iter()
                    .copied()
                    .filter(|&b| b <= 128)
                    .collect(),
            ),
            buckets: FxHashMap::default(),
        }
    }
}

struct ActiveSlice<'a> {
    seq: &'a ScheduledSeqInput,
    start: usize,
    len: usize,
    total_len: usize,
    num_used_blocks: usize,
    block_idx_t: Tensor,
    causal_mask: Option<Tensor>,
}

/// Pure-Rust Candle Qwen3 backend backed directly by the scheduler's external physical KV `BlockPool`.
pub struct PagedCandleQwen3Executor {
    device_kind: CandleDeviceKind,
    device: Device,
    dtype: DType,
    model_name: String,
    vocab_size: usize,
    kv_blocks: usize,
    block_size: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    num_heads: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    head_dim: usize,
    opts: PagedExecutorOptConfig,
    embed_tokens: Embedding,
    layers: Vec<PagedQwen3Layer>,
    norm: RmsNorm,
    lm_head: Linear,
    kv_pool: Mutex<PagedKvPool>,
    #[cfg(feature = "cuda")]
    graph_runner: Mutex<CudaDecodeGraphRunner>,
}

impl PagedCandleQwen3Executor {
    pub fn new_tiny_deterministic(
        device_kind: CandleDeviceKind,
        vocab_size: usize,
        kv_blocks: usize,
        block_size: usize,
    ) -> Result<Self, ExecutorError> {
        Self::new_tiny_deterministic_with_opts(
            device_kind,
            vocab_size,
            kv_blocks,
            block_size,
            PagedExecutorOptConfig::default(),
        )
    }

    pub fn new_tiny_deterministic_with_opts(
        device_kind: CandleDeviceKind,
        vocab_size: usize,
        kv_blocks: usize,
        block_size: usize,
        opts: PagedExecutorOptConfig,
    ) -> Result<Self, ExecutorError> {
        let device = device_kind.into_device()?;
        let dtype = DType::F32;
        let cfg = tiny_qwen3_config(vocab_size);
        let tensors = build_deterministic_qwen3_tensors(&cfg, &device, dtype)
            .map_err(|e| ExecutorError::ModelLoad(e.to_string()))?;
        let vb = VarBuilder::from_tensors(tensors, dtype, &device);
        Self::from_varbuilder(
            device_kind,
            device,
            dtype,
            format!("paged-qwen3-tiny ({})", device_kind.as_device_kind()),
            &cfg,
            vb,
            kv_blocks,
            block_size,
            opts,
        )
    }

    pub fn from_safetensors_dir_with_dtype(
        device_kind: CandleDeviceKind,
        weights_dir: impl AsRef<Path>,
        preset: ModelPreset,
        kv_blocks: usize,
        block_size: usize,
        dtype_str: Option<&str>,
    ) -> Result<Self, ExecutorError> {
        Self::from_safetensors_dir_with_opts(
            device_kind,
            weights_dir,
            preset,
            kv_blocks,
            block_size,
            dtype_str,
            PagedExecutorOptConfig::default(),
        )
    }

    pub fn from_safetensors_dir_with_opts(
        device_kind: CandleDeviceKind,
        weights_dir: impl AsRef<Path>,
        preset: ModelPreset,
        kv_blocks: usize,
        block_size: usize,
        dtype_str: Option<&str>,
        opts: PagedExecutorOptConfig,
    ) -> Result<Self, ExecutorError> {
        let (cfg, safetensor_files) = load_qwen3_files(weights_dir.as_ref())?;
        let device = device_kind.into_device()?;
        let dtype = resolve_qwen3_dtype(device_kind, dtype_str)?;
        // SAFETY: Weight files are immutable read-only safetensors shards on disk.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&safetensor_files, dtype, &device)
                .map_err(|e| ExecutorError::ModelLoad(e.to_string()))?
        };
        Self::from_varbuilder(
            device_kind,
            device,
            dtype,
            preset.name().to_string(),
            &cfg,
            vb,
            kv_blocks,
            block_size,
            opts,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_varbuilder(
        device_kind: CandleDeviceKind,
        device: Device,
        dtype: DType,
        model_name: String,
        cfg: &Qwen3Config,
        vb: VarBuilder,
        kv_blocks: usize,
        block_size: usize,
        opts: PagedExecutorOptConfig,
    ) -> Result<Self, ExecutorError> {
        if cfg.use_sliding_window {
            return Err(ExecutorError::ModelLoad(
                "sliding_window attention is not supported in PagedCandleQwen3Executor".into(),
            ));
        }

        #[cfg(feature = "cuda")]
        if opts.enable_fused_projections || opts.enable_cuda_paged_attn || opts.enable_cuda_graphs {
            if let Device::Cuda(ref cuda_dev) = device {
                // SAFETY: All executor operations synchronize via `candle_stream` / pool mutex;
                // disabling per-tensor CUDA event recording eliminates host launch overhead.
                unsafe {
                    cuda_dev.disable_event_tracking();
                }
            }
        }

        let block_size = block_size.max(1);
        let kv_blocks = kv_blocks.max(1);
        let model_vb = vb.pp("model");
        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, model_vb.pp("embed_tokens"))
            .map_err(|e| ExecutorError::ModelLoad(e.to_string()))?;
        let rotary_emb = Arc::new(
            RotaryEmb::new(dtype, cfg, &device)
                .map_err(|e| ExecutorError::ModelLoad(e.to_string()))?,
        );
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let layers_vb = model_vb.pp("layers");
        for i in 0..cfg.num_hidden_layers {
            layers.push(
                PagedQwen3Layer::new(
                    cfg,
                    Arc::clone(&rotary_emb),
                    layers_vb.pp(i),
                    opts.enable_fused_projections,
                )
                .map_err(|e| ExecutorError::ModelLoad(e.to_string()))?,
            );
        }
        let norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, model_vb.pp("norm"))
            .map_err(|e| ExecutorError::ModelLoad(e.to_string()))?;
        let lm_head = if cfg.tie_word_embeddings {
            Linear::new(embed_tokens.embeddings().clone(), None)
        } else {
            linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))
                .map_err(|e| ExecutorError::ModelLoad(e.to_string()))?
        };
        let kv_pool = PagedKvPool::allocate(
            cfg.num_hidden_layers,
            kv_blocks,
            cfg.num_key_value_heads,
            block_size,
            cfg.head_dim,
            dtype,
            &device,
        )
        .map_err(|e| ExecutorError::ModelLoad(format!("paged KV pool alloc failed: {e}")))?;

        Ok(Self {
            device_kind,
            device,
            dtype,
            model_name,
            vocab_size: cfg.vocab_size,
            kv_blocks,
            block_size,
            num_heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim,
            opts,
            embed_tokens,
            layers,
            norm,
            lm_head,
            kv_pool: Mutex::new(kv_pool),
            #[cfg(feature = "cuda")]
            graph_runner: Mutex::new(CudaDecodeGraphRunner::default()),
        })
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn opts(&self) -> PagedExecutorOptConfig {
        self.opts
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_graph_stats(&self) -> CudaGraphStats {
        self.graph_runner.lock().bucket_cache.stats()
    }

    #[cfg(not(feature = "cuda"))]
    pub fn cuda_graph_stats(&self) -> crate::CudaGraphStats {
        crate::CudaGraphStats::default()
    }

    fn run_batch(&self, batch: &ExecutionBatch) -> Result<(Vec<Option<u32>>, bool), ExecutorError> {
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() && self.opts.enable_cuda_paged_attn {
            if self.opts.enable_cuda_graphs {
                if let Some((out, replayed)) = self.try_run_decode_cuda_graph(batch)? {
                    return Ok((out, replayed));
                }
            }
            let out = self.run_batch_cuda_paged(batch)?;
            return Ok((out, false));
        }
        let out = self.run_batch_eager_fallback(batch)?;
        Ok((out, false))
    }

    /// Attempts CUDA Graph replay or capture for pure-decode batches (`len == 1`, greedy).
    /// Returns `Ok(None)` when batch must take the eager ragged path (prefill, sampling > 0, etc.).
    #[cfg(feature = "cuda")]
    fn try_run_decode_cuda_graph(
        &self,
        batch: &ExecutionBatch,
    ) -> Result<Option<(Vec<Option<u32>>, bool)>, ExecutorError> {
        let mut active_indices = Vec::with_capacity(batch.sequences.len());
        let mut max_blocks_needed = 0usize;
        for (slot_idx, seq) in batch.sequences.iter().enumerate() {
            if seq.token_ids.is_empty() {
                continue;
            }
            if seq.token_ids.len() != 1
                || (seq.is_prefill_chunk && !seq.is_final_prefill_chunk)
                || seq.temperature > 0.0
            {
                return Ok(None);
            }
            let total_len = seq.position_offset + 1;
            let needed_blocks = total_len.div_ceil(self.block_size);
            if needed_blocks > GRAPH_MAX_BLOCKS_PER_SEQ || seq.block_table.len() < needed_blocks {
                return Ok(None);
            }
            max_blocks_needed = max_blocks_needed.max(needed_blocks);
            active_indices.push(slot_idx);
        }

        let active_n = active_indices.len();
        if active_n == 0 || active_n > 128 {
            return Ok(None);
        }

        let Some(&bucket_size) = DEFAULT_DECODE_BUCKETS
            .iter()
            .find(|&&b| b >= active_n && b <= 128)
        else {
            return Ok(None);
        };

        let mut runner = self.graph_runner.lock();
        if runner
            .buckets
            .get(&bucket_size)
            .is_some_and(|b| b.capture_disabled)
        {
            return Ok(None);
        }

        let vocab_mod = self.vocab_size as u32;
        let mut token_ids = vec![0u32; bucket_size];
        let mut positions = vec![0u32; bucket_size];
        let mut slot_mapping = vec![-1i32; bucket_size];
        let mut context_lens = vec![0i32; bucket_size];
        let mut block_tables = vec![0u32; bucket_size * GRAPH_MAX_BLOCKS_PER_SEQ];

        for (b, &slot_idx) in active_indices.iter().enumerate() {
            let seq = &batch.sequences[slot_idx];
            let abs_pos = seq.position_offset;
            let blk_idx = abs_pos / self.block_size;
            let blk_off = abs_pos % self.block_size;
            let phys_blk = seq.block_table[blk_idx].0;
            if phys_blk as usize >= self.kv_blocks {
                return Err(ExecutorError::Backend(format!(
                    "block_id {} exceeds pool capacity {}",
                    phys_blk, self.kv_blocks
                )));
            }
            token_ids[b] = seq.token_ids[0] % vocab_mod;
            positions[b] = abs_pos as u32;
            slot_mapping[b] = (phys_blk as i32) * (self.block_size as i32) + (blk_off as i32);
            context_lens[b] = (abs_pos + 1) as i32;
            let copy_blks = (abs_pos + 1).div_ceil(self.block_size);
            let bt_base = b * GRAPH_MAX_BLOCKS_PER_SEQ;
            for j in 0..copy_blks {
                let bid = seq.block_table[j].0;
                if bid as usize >= self.kv_blocks {
                    return Err(ExecutorError::Backend(format!(
                        "block_id {} exceeds pool capacity {}",
                        bid, self.kv_blocks
                    )));
                }
                block_tables[bt_base + j] = bid;
            }
        }

        let num_splits = if bucket_size <= 16 { 8 } else { 4 };
        if !runner.buckets.contains_key(&bucket_size) {
            let decode_idx_host: Vec<u32> = (0..bucket_size as u32).collect();
            let token_ids_dev = Tensor::zeros(bucket_size, DType::U32, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let positions_dev = Tensor::zeros(bucket_size, DType::U32, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let slot_mapping_dev = Tensor::zeros(bucket_size, DType::I32, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let decode_token_indices_dev =
                Tensor::from_vec(decode_idx_host, bucket_size, &self.device)
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let block_tables_dev =
                Tensor::zeros(bucket_size * GRAPH_MAX_BLOCKS_PER_SEQ, DType::U32, &self.device)
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let context_lens_dev = Tensor::zeros(bucket_size, DType::I32, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let out_ids_dev = Tensor::zeros(bucket_size, DType::U32, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let cap = bucket_size * self.num_heads * num_splits;
            let partial_out_dev = Tensor::zeros(cap * self.head_dim, DType::F32, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let partial_m_dev = Tensor::zeros(cap, DType::F32, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let partial_l_dev = Tensor::zeros(cap, DType::F32, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;

            runner.buckets.insert(
                bucket_size,
                CapturedDecodeBucket {
                    bucket_size,
                    num_splits,
                    token_ids_dev,
                    positions_dev,
                    slot_mapping_dev,
                    decode_token_indices_dev,
                    block_tables_dev,
                    context_lens_dev,
                    out_ids_dev,
                    partial_out_dev,
                    partial_m_dev,
                    partial_l_dev,
                    graph: None,
                    capture_disabled: false,
                },
            );
        }

        let resolved = runner.bucket_cache.resolve_decode_bucket(active_n);
        let bucket = runner
            .buckets
            .get_mut(&bucket_size)
            .expect("bucket inserted above");

        cuda_ffi::ops::copy_u32_to_tensor(&bucket.token_ids_dev, &token_ids)?;
        cuda_ffi::ops::copy_u32_to_tensor(&bucket.positions_dev, &positions)?;
        cuda_ffi::ops::copy_i32_to_tensor(&bucket.slot_mapping_dev, &slot_mapping)?;
        cuda_ffi::ops::copy_u32_to_tensor(&bucket.block_tables_dev, &block_tables)?;
        cuda_ffi::ops::copy_i32_to_tensor(&bucket.context_lens_dev, &context_lens)?;

        let replayed = if let Some(ref graph) = bucket.graph {
            let _pool = self.kv_pool.lock();
            graph.launch(&self.device)?;
            resolved.is_some()
        } else {
            let cuda_dev = match &self.device {
                Device::Cuda(c) => c,
                _ => return Ok(None),
            };
            let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();
            let pool = self.kv_pool.lock();
            // Warmup step populates Candle HtoD constant cache & cuBLAS workspace prior to capture.
            self.forward_decode_graph_body(bucket, &pool)?;
            match cuda_ffi::ops::CapturedCudaGraph::capture_with(&self.device, || {
                self.forward_decode_graph_body(bucket, &pool)
            }) {
                Ok(g) => {
                    bucket.graph = Some(g);
                }
                Err(e) => {
                    bucket.capture_disabled = true;
                    eprintln!(
                        "WARN: CUDA Graph capture failed for bucket {bucket_size} ({e}); falling back to eager batched CUDA"
                    );
                }
            }
            false
        };

        let mut out_host = vec![0u32; bucket_size];
        cuda_ffi::ops::copy_u32_from_tensor(&bucket.out_ids_dev, &mut out_host)?;
        let mut results = vec![None; batch.sequences.len()];
        for (b, &slot_idx) in active_indices.iter().enumerate() {
            results[slot_idx] = Some(out_host[b]);
        }
        Ok(Some((results, replayed)))
    }

    #[cfg(feature = "cuda")]
    fn forward_decode_graph_body(
        &self,
        bucket: &CapturedDecodeBucket,
        pool: &PagedKvPool,
    ) -> Result<(), ExecutorError> {
        let total_tokens = bucket.bucket_size;
        let mut hidden = self
            .embed_tokens
            .forward(&bucket.token_ids_dev)
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let normed = layer
                .input_layernorm
                .forward(&hidden)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let (q_all, k_all, v_view, v_row_stride) = layer
                .project_qkv(&normed, total_tokens)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;

            let k_pool_layer = &pool.k_layers[layer_idx];
            let v_pool_layer = &pool.v_layers[layer_idx];
            cuda_ffi::ops::batched_rope_and_kv_write(
                &q_all,
                &k_all,
                &v_view,
                &layer.rotary_emb.cos,
                &layer.rotary_emb.sin,
                &bucket.positions_dev,
                &bucket.slot_mapping_dev,
                k_pool_layer,
                v_pool_layer,
                total_tokens,
                layer.num_heads,
                layer.num_kv_heads,
                layer.head_dim,
                self.block_size,
                v_row_stride,
            )?;

            let attn_out = Tensor::zeros(
                (total_tokens, layer.num_heads, layer.head_dim),
                self.dtype,
                &self.device,
            )
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let scale = 1.0f32 / (layer.head_dim as f32).sqrt();
            cuda_ffi::ops::paged_decode_attention(
                &q_all,
                k_pool_layer,
                v_pool_layer,
                &bucket.decode_token_indices_dev,
                &bucket.block_tables_dev,
                &bucket.context_lens_dev,
                &bucket.partial_out_dev,
                &bucket.partial_m_dev,
                &bucket.partial_l_dev,
                &attn_out,
                total_tokens,
                layer.num_heads,
                layer.num_kv_heads,
                layer.head_dim,
                self.block_size,
                GRAPH_MAX_BLOCKS_PER_SEQ,
                bucket.num_splits,
                scale,
            )?;

            let attn_flat = attn_out
                .reshape((total_tokens, layer.hidden_size))
                .and_then(|t| t.apply(&layer.o_proj))
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            hidden = (hidden + attn_flat).map_err(|e| ExecutorError::Backend(e.to_string()))?;

            let mlp_in = layer
                .post_attention_layernorm
                .forward(&hidden)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let mlp_out = layer.mlp.forward_cuda(&mlp_in, total_tokens)?;
            hidden = (hidden + mlp_out).map_err(|e| ExecutorError::Backend(e.to_string()))?;
        }

        let logits = self
            .norm
            .forward(&hidden)
            .and_then(|h| h.apply(&self.lm_head))
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;
        cuda_ffi::ops::batched_argmax(&logits, &bucket.out_ids_dev, total_tokens, self.vocab_size)?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn run_batch_cuda_paged(
        &self,
        batch: &ExecutionBatch,
    ) -> Result<Vec<Option<u32>>, ExecutorError> {
        let vocab_mod = self.vocab_size as u32;
        let mut flat_ids: Vec<u32> = Vec::new();
        let mut flat_positions: Vec<u32> = Vec::new();
        let mut flat_slots: Vec<i32> = Vec::new();

        let mut decode_token_indices: Vec<u32> = Vec::new();
        let mut decode_seq_blocks: Vec<&[u32]> = Vec::new();
        let mut decode_ctx_lens: Vec<i32> = Vec::new();
        let mut max_decode_blocks = 0usize;
        let mut max_decode_ctx = 0usize;

        let mut prefill_q_starts: Vec<i32> = Vec::new();
        let mut prefill_q_lens: Vec<i32> = Vec::new();
        let mut prefill_pos_offsets: Vec<i32> = Vec::new();
        let mut prefill_seq_blocks: Vec<&[inference_memory::BlockId]> = Vec::new();
        let mut max_prefill_q_len = 0usize;
        let mut max_prefill_blocks = 0usize;

        struct LongPrefillDesc {
            start: usize,
            len: usize,
            total_len: usize,
            num_used_blocks: usize,
            block_idx_t: Tensor,
            causal_mask: Tensor,
        }
        let mut long_prefills: Vec<LongPrefillDesc> = Vec::new();

        let mut sample_positions: Vec<u32> = Vec::new();
        let mut sample_slots: Vec<(usize, f32)> = Vec::new();

        // Keep decoded block ID buffers alive for decode table construction.
        let mut owned_decode_blocks: Vec<Vec<u32>> = Vec::new();

        for (slot_idx, seq) in batch.sequences.iter().enumerate() {
            if seq.token_ids.is_empty() {
                continue;
            }
            let start = flat_ids.len();
            let len = seq.token_ids.len();
            let total_len = seq.position_offset + len;
            let needed_blocks = total_len.div_ceil(self.block_size);
            if seq.block_table.len() < needed_blocks {
                return Err(ExecutorError::Backend(format!(
                    "seq {} block_table len {} < needed {}",
                    seq.seq_id,
                    seq.block_table.len(),
                    needed_blocks
                )));
            }

            for (rel, &tok) in seq.token_ids.iter().enumerate() {
                let abs_pos = seq.position_offset + rel;
                let blk_idx = abs_pos / self.block_size;
                let blk_off = abs_pos % self.block_size;
                let phys_blk = seq.block_table[blk_idx].0;
                if phys_blk as usize >= self.kv_blocks {
                    return Err(ExecutorError::Backend(format!(
                        "block_id {} exceeds pool capacity {}",
                        phys_blk, self.kv_blocks
                    )));
                }
                flat_ids.push(tok % vocab_mod);
                flat_positions.push(abs_pos as u32);
                flat_slots.push((phys_blk as i32) * (self.block_size as i32) + (blk_off as i32));
            }

            if len == 1 {
                decode_token_indices.push(start as u32);
                let blks: Vec<u32> = seq.block_table[..needed_blocks].iter().map(|b| b.0).collect();
                owned_decode_blocks.push(blks);
                decode_ctx_lens.push(total_len as i32);
                max_decode_blocks = max_decode_blocks.max(needed_blocks);
                max_decode_ctx = max_decode_ctx.max(total_len);
            } else if len <= 16 {
                prefill_q_starts.push(start as i32);
                prefill_q_lens.push(len as i32);
                prefill_pos_offsets.push(seq.position_offset as i32);
                prefill_seq_blocks.push(&seq.block_table[..needed_blocks]);
                max_prefill_q_len = max_prefill_q_len.max(len);
                max_prefill_blocks = max_prefill_blocks.max(needed_blocks);
            } else {
                let block_ids: Vec<u32> = seq.block_table[..needed_blocks]
                    .iter()
                    .map(|b| b.0)
                    .collect();
                let block_idx_t = Tensor::from_vec(block_ids, needed_blocks, &self.device)
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                let pos_offset = seq.position_offset;
                let mask_vals: Vec<f32> = (0..len)
                    .flat_map(|i| {
                        let q_pos = pos_offset + i;
                        (0..total_len)
                            .map(move |j| if j <= q_pos { 0.0f32 } else { f32::NEG_INFINITY })
                    })
                    .collect();
                let causal_mask = Tensor::from_vec(mask_vals, (1, 1, len, total_len), &self.device)
                    .and_then(|m| m.to_dtype(self.dtype))
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                long_prefills.push(LongPrefillDesc {
                    start,
                    len,
                    total_len,
                    num_used_blocks: needed_blocks,
                    block_idx_t,
                    causal_mask,
                });
            }

            if !seq.is_prefill_chunk || seq.is_final_prefill_chunk {
                sample_positions.push((start + len - 1) as u32);
                sample_slots.push((slot_idx, seq.temperature));
            }
        }

        for blks in &owned_decode_blocks {
            decode_seq_blocks.push(blks.as_slice());
        }

        let total_tokens = flat_ids.len();
        if total_tokens == 0 {
            return Ok(vec![None; batch.sequences.len()]);
        }

        let input_t = Tensor::from_vec(flat_ids, total_tokens, &self.device)
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;
        let positions_t = Tensor::from_vec(flat_positions, total_tokens, &self.device)
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;
        let slots_t = Tensor::from_vec(flat_slots, total_tokens, &self.device)
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;

        let num_decode = decode_token_indices.len();
        let decode_meta = if num_decode > 0 {
            let mut bt_flat = vec![0u32; num_decode * max_decode_blocks.max(1)];
            for (i, blks) in decode_seq_blocks.iter().enumerate() {
                let dst = &mut bt_flat[i * max_decode_blocks..i * max_decode_blocks + blks.len()];
                dst.copy_from_slice(blks);
            }
            let idx_t = Tensor::from_vec(decode_token_indices, num_decode, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let bt_t = Tensor::from_vec(bt_flat, num_decode * max_decode_blocks, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let cl_t = Tensor::from_vec(decode_ctx_lens, num_decode, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let num_splits = if num_decode < 8 || max_decode_ctx > 256 {
                8.min(max_decode_ctx.max(1))
            } else {
                1
            };
            Some((idx_t, bt_t, cl_t, max_decode_blocks, num_splits))
        } else {
            None
        };

        let num_prefill = prefill_q_lens.len();
        let prefill_meta = if num_prefill > 0 {
            let mut bt_flat = vec![0u32; num_prefill * max_prefill_blocks.max(1)];
            for (i, blks) in prefill_seq_blocks.iter().enumerate() {
                for (j, &b) in blks.iter().enumerate() {
                    bt_flat[i * max_prefill_blocks + j] = b.0;
                }
            }
            let qs_t = Tensor::from_vec(prefill_q_starts, num_prefill, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let ql_t = Tensor::from_vec(prefill_q_lens, num_prefill, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let po_t = Tensor::from_vec(prefill_pos_offsets, num_prefill, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let bt_t = Tensor::from_vec(bt_flat, num_prefill * max_prefill_blocks, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            Some((qs_t, ql_t, po_t, bt_t, max_prefill_q_len, max_prefill_blocks))
        } else {
            None
        };

        let mut hidden = self
            .embed_tokens
            .forward(&input_t)
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;

        let mut pool = self.kv_pool.lock();
        if let Some((_, _, _, _, num_splits)) = &decode_meta {
            pool.ensure_splitk_scratch(num_decode, self.num_heads, *num_splits, self.head_dim, &self.device)?;
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let normed = layer
                .input_layernorm
                .forward(&hidden)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let (q_all, k_all, v_view, v_row_stride) = layer
                .project_qkv(&normed, total_tokens)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;

            {
                let k_pool_layer = &pool.k_layers[layer_idx];
                let v_pool_layer = &pool.v_layers[layer_idx];
                cuda_ffi::ops::batched_rope_and_kv_write(
                    &q_all,
                    &k_all,
                    &v_view,
                    &layer.rotary_emb.cos,
                    &layer.rotary_emb.sin,
                    &positions_t,
                    &slots_t,
                    k_pool_layer,
                    v_pool_layer,
                    total_tokens,
                    layer.num_heads,
                    layer.num_kv_heads,
                    layer.head_dim,
                    self.block_size,
                    v_row_stride,
                )?;
            }

            let attn_out = Tensor::zeros(
                (total_tokens, layer.num_heads, layer.head_dim),
                self.dtype,
                &self.device,
            )
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let scale = 1.0f32 / (layer.head_dim as f32).sqrt();

            if let Some((ref idx_t, ref bt_t, ref cl_t, max_blks, num_splits)) = decode_meta {
                let scratch = pool.splitk_scratch.as_ref().expect("allocated above");
                cuda_ffi::ops::paged_decode_attention(
                    &q_all,
                    &pool.k_layers[layer_idx],
                    &pool.v_layers[layer_idx],
                    idx_t,
                    bt_t,
                    cl_t,
                    &scratch.partial_out,
                    &scratch.partial_m,
                    &scratch.partial_l,
                    &attn_out,
                    num_decode,
                    layer.num_heads,
                    layer.num_kv_heads,
                    layer.head_dim,
                    self.block_size,
                    max_blks,
                    num_splits,
                    scale,
                )?;
            }

            if let Some((ref qs_t, ref ql_t, ref po_t, ref bt_t, max_ql, max_blks)) = prefill_meta {
                cuda_ffi::ops::paged_prefill_attention(
                    &q_all,
                    &pool.k_layers[layer_idx],
                    &pool.v_layers[layer_idx],
                    qs_t,
                    ql_t,
                    po_t,
                    bt_t,
                    &attn_out,
                    num_prefill,
                    max_ql,
                    layer.num_heads,
                    layer.num_kv_heads,
                    layer.head_dim,
                    self.block_size,
                    max_blks,
                    scale,
                )?;
            }

            for lp in &long_prefills {
                let q_s = q_all
                    .narrow(0, lp.start, lp.len)
                    .and_then(|t| t.unsqueeze(0))
                    .and_then(|t| t.transpose(1, 2))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                let k_seq = pool.k_layers[layer_idx]
                    .index_select(&lp.block_idx_t, 0)
                    .and_then(|t| t.transpose(0, 1))
                    .and_then(|t| {
                        t.reshape((
                            1,
                            layer.num_kv_heads,
                            lp.num_used_blocks * self.block_size,
                            layer.head_dim,
                        ))
                    })
                    .and_then(|t| t.narrow(2, 0, lp.total_len))
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                let v_seq = pool.v_layers[layer_idx]
                    .index_select(&lp.block_idx_t, 0)
                    .and_then(|t| t.transpose(0, 1))
                    .and_then(|t| {
                        t.reshape((
                            1,
                            layer.num_kv_heads,
                            lp.num_used_blocks * self.block_size,
                            layer.head_dim,
                        ))
                    })
                    .and_then(|t| t.narrow(2, 0, lp.total_len))
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                let k_rep = repeat_kv(k_seq, layer.num_kv_groups)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                let v_rep = repeat_kv(v_seq, layer.num_kv_groups)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                let scores = q_s
                    .matmul(
                        &k_rep
                            .transpose(2, 3)
                            .map_err(|e| ExecutorError::Backend(e.to_string()))?,
                    )
                    .and_then(|s| s * (scale as f64))
                    .and_then(|s| s.broadcast_add(&lp.causal_mask))
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                let probs = candle_nn::ops::softmax_last_dim(&scores)
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                let ctx = probs
                    .matmul(&v_rep)
                    .and_then(|t| t.squeeze(0))
                    .and_then(|t| t.transpose(0, 1))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                attn_out
                    .slice_set(&ctx, 0, lp.start)
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            }

            let attn_out_proj = attn_out
                .reshape((total_tokens, layer.hidden_size))
                .and_then(|t| t.apply(&layer.o_proj))
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            hidden = (hidden + attn_out_proj).map_err(|e| ExecutorError::Backend(e.to_string()))?;

            let mlp_in = layer
                .post_attention_layernorm
                .forward(&hidden)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let mlp_out = layer.mlp.forward_cuda(&mlp_in, total_tokens)?;
            hidden = (hidden + mlp_out).map_err(|e| ExecutorError::Backend(e.to_string()))?;
        }
        drop(pool);

        let hidden = self
            .norm
            .forward(&hidden)
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;

        self.sample_hidden_rows(&hidden, batch.sequences.len(), sample_positions, sample_slots)
    }

    fn run_batch_eager_fallback(&self, batch: &ExecutionBatch) -> Result<Vec<Option<u32>>, ExecutorError> {
        let mut flat_ids: Vec<u32> = Vec::new();
        let mut slices: Vec<Option<ActiveSlice<'_>>> = Vec::with_capacity(batch.sequences.len());
        let vocab_mod = self.vocab_size as u32;

        for seq in &batch.sequences {
            if seq.token_ids.is_empty() {
                slices.push(None);
                continue;
            }
            let start = flat_ids.len();
            let len = seq.token_ids.len();
            let total_len = seq.position_offset + len;
            let num_used_blocks = total_len.div_ceil(self.block_size);
            if seq.block_table.len() < num_used_blocks {
                return Err(ExecutorError::Backend(format!(
                    "seq {} block_table len {} < needed {}",
                    seq.seq_id,
                    seq.block_table.len(),
                    num_used_blocks
                )));
            }
            let block_ids: Vec<u32> = seq.block_table[..num_used_blocks]
                .iter()
                .map(|b| b.0)
                .collect();
            let block_idx_t = Tensor::from_vec(block_ids, num_used_blocks, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let causal_mask = if len > 1 {
                let pos_offset = seq.position_offset;
                let mask_vals: Vec<f32> = (0..len)
                    .flat_map(|i| {
                        let q_pos = pos_offset + i;
                        (0..total_len)
                            .map(move |j| if j <= q_pos { 0.0f32 } else { f32::NEG_INFINITY })
                    })
                    .collect();
                Some(
                    Tensor::from_vec(mask_vals, (1, 1, len, total_len), &self.device)
                        .and_then(|m| m.to_dtype(self.dtype))
                        .map_err(|e| ExecutorError::Backend(e.to_string()))?,
                )
            } else {
                None
            };
            flat_ids.extend(seq.token_ids.iter().map(|&t| t % vocab_mod));
            slices.push(Some(ActiveSlice {
                seq,
                start,
                len,
                total_len,
                num_used_blocks,
                block_idx_t,
                causal_mask,
            }));
        }

        let total_tokens = flat_ids.len();
        if total_tokens == 0 {
            return Ok(vec![None; batch.sequences.len()]);
        }

        let input_t = Tensor::from_vec(flat_ids, total_tokens, &self.device)
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;
        let mut hidden = self
            .embed_tokens
            .forward(&input_t)
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;

        let pool = self.kv_pool.lock();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let normed = layer
                .input_layernorm
                .forward(&hidden)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;

            let (q_all, k_all, v_2d, _) = layer
                .project_qkv(&normed, total_tokens)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let v_all = v_2d
                .contiguous()
                .and_then(|t| t.reshape((total_tokens, layer.num_kv_heads, layer.head_dim)))
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;

            let mut attn_chunks: Vec<Tensor> = Vec::with_capacity(slices.len());
            let k_pool_layer = &pool.k_layers[layer_idx];
            let v_pool_layer = &pool.v_layers[layer_idx];
            let scale = 1.0 / (layer.head_dim as f64).sqrt();

            for item in slices.iter().flatten() {
                let len = item.len;
                let pos_offset = item.seq.position_offset;
                let q_s = q_all
                    .narrow(0, item.start, len)
                    .and_then(|t| t.unsqueeze(0))
                    .and_then(|t| t.transpose(1, 2))
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                let k_s = k_all
                    .narrow(0, item.start, len)
                    .and_then(|t| t.unsqueeze(0))
                    .and_then(|t| t.transpose(1, 2))
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                let v_s = v_all
                    .narrow(0, item.start, len)
                    .and_then(|t| t.unsqueeze(0))
                    .and_then(|t| t.transpose(1, 2))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;

                let (q_s, k_s) = layer
                    .rotary_emb
                    .apply(&q_s, &k_s, pos_offset)
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;

                let k_s_3d = k_s
                    .squeeze(0)
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                let v_s_3d = v_s
                    .squeeze(0)
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;

                let mut written = 0usize;
                while written < len {
                    let abs_pos = pos_offset + written;
                    let blk_idx = abs_pos / self.block_size;
                    let slot_start = abs_pos % self.block_size;
                    let take = (self.block_size - slot_start).min(len - written);
                    let blk_id = item.seq.block_table.get(blk_idx).copied().ok_or_else(|| {
                        ExecutorError::Backend(format!(
                            "seq {} missing block {} for abs_pos {}",
                            item.seq.seq_id, blk_idx, abs_pos
                        ))
                    })?;
                    let blk_idx_u = blk_id.0 as usize;
                    if blk_idx_u >= self.kv_blocks {
                        return Err(ExecutorError::Backend(format!(
                            "block_id {} exceeds pool capacity {}",
                            blk_idx_u, self.kv_blocks
                        )));
                    }
                    let k_chunk = k_s_3d
                        .narrow(1, written, take)
                        .and_then(|t| t.contiguous())
                        .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                    let v_chunk = v_s_3d
                        .narrow(1, written, take)
                        .and_then(|t| t.contiguous())
                        .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                    k_pool_layer
                        .narrow(0, blk_idx_u, 1)
                        .and_then(|t| t.squeeze(0))
                        .and_then(|dst| dst.slice_set(&k_chunk, 1, slot_start))
                        .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                    v_pool_layer
                        .narrow(0, blk_idx_u, 1)
                        .and_then(|t| t.squeeze(0))
                        .and_then(|dst| dst.slice_set(&v_chunk, 1, slot_start))
                        .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                    written += take;
                }

                let total_len = item.total_len;
                let num_used_blocks = item.num_used_blocks;

                let k_seq = k_pool_layer
                    .index_select(&item.block_idx_t, 0)
                    .and_then(|t| t.transpose(0, 1))
                    .and_then(|t| {
                        t.reshape((
                            1,
                            layer.num_kv_heads,
                            num_used_blocks * self.block_size,
                            layer.head_dim,
                        ))
                    })
                    .and_then(|t| t.narrow(2, 0, total_len))
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                let v_seq = v_pool_layer
                    .index_select(&item.block_idx_t, 0)
                    .and_then(|t| t.transpose(0, 1))
                    .and_then(|t| {
                        t.reshape((
                            1,
                            layer.num_kv_heads,
                            num_used_blocks * self.block_size,
                            layer.head_dim,
                        ))
                    })
                    .and_then(|t| t.narrow(2, 0, total_len))
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;

                let k_rep = repeat_kv(k_seq, layer.num_kv_groups)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                let v_rep = repeat_kv(v_seq, layer.num_kv_groups)
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;

                let mut scores = q_s
                    .matmul(
                        &k_rep
                            .transpose(2, 3)
                            .map_err(|e| ExecutorError::Backend(e.to_string()))?,
                    )
                    .and_then(|s| s * scale)
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                if let Some(ref mask) = item.causal_mask {
                    scores = scores
                        .broadcast_add(mask)
                        .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                }
                let probs = candle_nn::ops::softmax_last_dim(&scores)
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                let ctx = probs
                    .matmul(&v_rep)
                    .and_then(|t| t.transpose(1, 2))
                    .and_then(|t| t.reshape((len, layer.hidden_size)))
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                attn_chunks.push(ctx);
            }

            let attn_refs: Vec<&Tensor> = attn_chunks.iter().collect();
            let attn_cat = Tensor::cat(&attn_refs, 0)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let attn_out = attn_cat
                .apply(&layer.o_proj)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            hidden = (hidden + attn_out).map_err(|e| ExecutorError::Backend(e.to_string()))?;

            let mlp_in = layer
                .post_attention_layernorm
                .forward(&hidden)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let mlp_out = layer
                .mlp
                .forward_eager(&mlp_in)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            hidden = (hidden + mlp_out).map_err(|e| ExecutorError::Backend(e.to_string()))?;
        }
        drop(pool);

        let hidden = self
            .norm
            .forward(&hidden)
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;

        let mut sample_positions = Vec::new();
        let mut sample_slots = Vec::new();
        for (slot_idx, opt) in slices.iter().enumerate() {
            if let Some(item) = opt {
                if !item.seq.is_prefill_chunk || item.seq.is_final_prefill_chunk {
                    sample_positions.push((item.start + item.len - 1) as u32);
                    sample_slots.push((slot_idx, item.seq.temperature));
                }
            }
        }

        self.sample_hidden_rows(&hidden, batch.sequences.len(), sample_positions, sample_slots)
    }

    fn sample_hidden_rows(
        &self,
        hidden: &Tensor,
        batch_len: usize,
        sample_positions: Vec<u32>,
        sample_slots: Vec<(usize, f32)>,
    ) -> Result<Vec<Option<u32>>, ExecutorError> {
        let mut results = vec![None; batch_len];
        if sample_positions.is_empty() {
            return Ok(results);
        }
        let n_sample = sample_positions.len();
        let pos_t = Tensor::from_vec(sample_positions, n_sample, &self.device)
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;
        let logits = hidden
            .index_select(&pos_t, 0)
            .and_then(|h| h.apply(&self.lm_head))
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;

        #[cfg(feature = "cuda")]
        if self.device.is_cuda()
            && self.opts.enable_fused_projections
            && sample_slots.iter().all(|(_, temp)| *temp <= 0.0)
        {
            let out_ids_t = Tensor::zeros(n_sample, DType::U32, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            cuda_ffi::ops::batched_argmax(&logits, &out_ids_t, n_sample, self.vocab_size)?;
            let ids = out_ids_t
                .to_vec1::<u32>()
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            for ((slot_idx, _), tok) in sample_slots.into_iter().zip(ids) {
                results[slot_idx] = Some(tok);
            }
            return Ok(results);
        }

        let logits_f32 = logits
            .to_dtype(DType::F32)
            .map_err(|e| ExecutorError::Backend(e.to_string()))?;
        for (row_idx, (slot_idx, temp)) in sample_slots.into_iter().enumerate() {
            let row = logits_f32
                .i(row_idx)
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            results[slot_idx] = Some(sample_from_logits(&row, temp));
        }
        Ok(results)
    }
}

impl ModelExecutor for PagedCandleQwen3Executor {
    fn execute_step(&self, batch: &ExecutionBatch) -> Result<StepOutput, ExecutorError> {
        let start = Instant::now();
        let (sampled_list, cuda_graph_replayed) = self.run_batch(batch)?;
        let seq_outputs = batch
            .sequences
            .iter()
            .zip(sampled_list)
            .map(|(seq, sampled_token)| SeqStepOutput {
                seq_id: seq.seq_id,
                sampled_token,
            })
            .collect();
        let elapsed_us = start.elapsed().as_micros() as u64;
        Ok(StepOutput {
            step_id: batch.step_id,
            seq_outputs,
            kernel_launch_us: 0,
            step_exec_us: elapsed_us,
            cuda_graph_replayed,
        })
    }

    fn backend_info(&self) -> BackendInfo {
        BackendInfo {
            name: format!("paged-candle-{}", self.device_kind.as_device_kind()),
            device: self.device_kind.as_device_kind(),
            model_name: self.model_name.clone(),
            supports_cuda_graphs: self.device.is_cuda()
                && self.opts.enable_cuda_paged_attn
                && self.opts.enable_cuda_graphs,
        }
    }

    fn kv_capacity_blocks(&self) -> usize {
        self.kv_blocks
    }

    fn supports_external_paged_kv(&self) -> bool {
        true
    }

    fn release_sequence(&self, _seq_id: u64) {
        // Physical block lifetimes are owned by `BlockPool` + `RadixCache`.
    }
}

#[cfg(test)]
mod tests {
    use inference_memory::BlockId;

    use super::*;
    use crate::candle_qwen3::CandleExecutor;

    fn compare_paged_vs_reference_opts(
        device_kind: CandleDeviceKind,
        opts: PagedExecutorOptConfig,
    ) {
        let block_size = 4usize;
        let ref_exec = CandleExecutor::new_tiny_deterministic(device_kind, 256, 64).unwrap();
        let paged_exec = PagedCandleQwen3Executor::new_tiny_deterministic_with_opts(
            device_kind,
            256,
            64,
            block_size,
            opts,
        )
        .unwrap();

        let prompt = [10u32, 20, 30, 40, 50, 60];
        let full_ref = ref_exec.forward_logits(1, &prompt, 0).unwrap();

        // Step 1: Prefill first 4 tokens (block 0) + chunked prefill remaining 2 tokens (block 1)
        let b1 = ExecutionBatch {
            step_id: 1,
            sequences: vec![ScheduledSeqInput {
                seq_id: 10,
                token_ids: prompt[..4].to_vec(),
                position_offset: 0,
                total_prompt_len: 6,
                is_prefill_chunk: true,
                is_final_prefill_chunk: false,
                block_table: vec![BlockId(3)],
                temperature: 0.0,
                top_p: 1.0,
                eos_token_id: 2,
            }],
        };
        let o1 = paged_exec.execute_step(&b1).unwrap();
        assert_eq!(o1.seq_outputs[0].sampled_token, None);

        let b2 = ExecutionBatch {
            step_id: 2,
            sequences: vec![ScheduledSeqInput {
                seq_id: 10,
                token_ids: prompt[4..].to_vec(),
                position_offset: 4,
                total_prompt_len: 6,
                is_prefill_chunk: true,
                is_final_prefill_chunk: true,
                block_table: vec![BlockId(3), BlockId(7)],
                temperature: 0.0,
                top_p: 1.0,
                eos_token_id: 2,
            }],
        };
        let o2 = paged_exec.execute_step(&b2).unwrap();
        let tok0_paged = o2.seq_outputs[0].sampled_token.unwrap();
        let tok0_ref = sample_from_logits(&full_ref, 0.0);
        assert_eq!(tok0_paged, tok0_ref);

        // Reuse BlockId(3) for [..4], diverge on [4..6], THEN test decode step + mixed ragged batch
        let alt_prompt = [10u32, 20, 30, 40, 77, 88];
        let alt_ref = ref_exec.forward_logits(2, &alt_prompt, 0).unwrap();
        let third_prompt = [91u32, 92, 93, 94, 95];
        let third_ref = ref_exec.forward_logits(3, &third_prompt, 0).unwrap();

        let b_mixed = ExecutionBatch {
            step_id: 3,
            sequences: vec![
                // Decode step of seq 10 at position 6
                ScheduledSeqInput {
                    seq_id: 10,
                    token_ids: vec![tok0_paged],
                    position_offset: 6,
                    total_prompt_len: 6,
                    is_prefill_chunk: false,
                    is_final_prefill_chunk: false,
                    block_table: vec![BlockId(3), BlockId(7)],
                    temperature: 0.0,
                    top_p: 1.0,
                    eos_token_id: 2,
                },
                // Chunked suffix of alt_prompt reusing BlockId(3)
                ScheduledSeqInput {
                    seq_id: 11,
                    token_ids: alt_prompt[4..].to_vec(),
                    position_offset: 4,
                    total_prompt_len: 6,
                    is_prefill_chunk: true,
                    is_final_prefill_chunk: true,
                    block_table: vec![BlockId(3), BlockId(12)],
                    temperature: 0.0,
                    top_p: 1.0,
                    eos_token_id: 2,
                },
                // Cold full prefill of third_prompt in same ragged batch
                ScheduledSeqInput {
                    seq_id: 12,
                    token_ids: third_prompt.to_vec(),
                    position_offset: 0,
                    total_prompt_len: 5,
                    is_prefill_chunk: true,
                    is_final_prefill_chunk: true,
                    block_table: vec![BlockId(20), BlockId(21)],
                    temperature: 0.0,
                    top_p: 1.0,
                    eos_token_id: 2,
                },
            ],
        };
        let o_mixed = paged_exec.execute_step(&b_mixed).unwrap();
        let seq10_ref_tok1 = sample_from_logits(
            &ref_exec.forward_logits(1, &[tok0_ref], 6).unwrap(),
            0.0,
        );
        assert_eq!(o_mixed.seq_outputs[0].sampled_token.unwrap(), seq10_ref_tok1);
        assert_eq!(
            o_mixed.seq_outputs[1].sampled_token.unwrap(),
            sample_from_logits(&alt_ref, 0.0)
        );
        assert_eq!(
            o_mixed.seq_outputs[2].sampled_token.unwrap(),
            sample_from_logits(&third_ref, 0.0)
        );
    }

    #[test]
    fn paged_qwen3_matches_reference_and_shares_prefix_blocks_on_cpu() {
        compare_paged_vs_reference_opts(CandleDeviceKind::Cpu, PagedExecutorOptConfig::default());
        compare_paged_vs_reference_opts(
            CandleDeviceKind::Cpu,
            PagedExecutorOptConfig {
                enable_fused_projections: false,
                ..Default::default()
            },
        );
    }

    #[cfg(feature = "metal")]
    #[test]
    fn paged_qwen3_matches_reference_and_shares_prefix_blocks_on_metal() {
        compare_paged_vs_reference_opts(CandleDeviceKind::Metal, PagedExecutorOptConfig::default());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn paged_qwen3_matches_reference_and_shares_prefix_blocks_on_cuda() {
        // Unfused baseline
        compare_paged_vs_reference_opts(
            CandleDeviceKind::Cuda,
            PagedExecutorOptConfig {
                enable_fused_projections: false,
                enable_cuda_paged_attn: false,
                enable_cuda_graphs: false,
                use_flashinfer: false,
            },
        );
        // Batched CUDA paged attention without graphs
        compare_paged_vs_reference_opts(
            CandleDeviceKind::Cuda,
            PagedExecutorOptConfig {
                enable_fused_projections: true,
                enable_cuda_paged_attn: true,
                enable_cuda_graphs: false,
                use_flashinfer: false,
            },
        );
        // Full stack with CUDA Graph capture + replay (including padded batch_size=3 -> bucket 4)
        let block_size = 4usize;
        let ref_exec =
            CandleExecutor::new_tiny_deterministic(CandleDeviceKind::Cuda, 256, 64).unwrap();
        let paged_exec = PagedCandleQwen3Executor::new_tiny_deterministic(
            CandleDeviceKind::Cuda,
            256,
            64,
            block_size,
        )
        .unwrap();

        let p0 = [10u32, 20, 30, 40, 50];
        let p1 = [11u32, 21, 31, 41, 51];
        let p2 = [12u32, 22, 32, 42, 52];
        let t0 = sample_from_logits(&ref_exec.forward_logits(10, &p0, 0).unwrap(), 0.0);
        let t1 = sample_from_logits(&ref_exec.forward_logits(11, &p1, 0).unwrap(), 0.0);
        let t2 = sample_from_logits(&ref_exec.forward_logits(12, &p2, 0).unwrap(), 0.0);

        let prefill_batch = ExecutionBatch {
            step_id: 1,
            sequences: vec![
                ScheduledSeqInput {
                    seq_id: 10,
                    token_ids: p0.to_vec(),
                    position_offset: 0,
                    total_prompt_len: 5,
                    is_prefill_chunk: true,
                    is_final_prefill_chunk: true,
                    block_table: vec![BlockId(0), BlockId(1)],
                    temperature: 0.0,
                    top_p: 1.0,
                    eos_token_id: 2,
                },
                ScheduledSeqInput {
                    seq_id: 11,
                    token_ids: p1.to_vec(),
                    position_offset: 0,
                    total_prompt_len: 5,
                    is_prefill_chunk: true,
                    is_final_prefill_chunk: true,
                    block_table: vec![BlockId(2), BlockId(3)],
                    temperature: 0.0,
                    top_p: 1.0,
                    eos_token_id: 2,
                },
                ScheduledSeqInput {
                    seq_id: 12,
                    token_ids: p2.to_vec(),
                    position_offset: 0,
                    total_prompt_len: 5,
                    is_prefill_chunk: true,
                    is_final_prefill_chunk: true,
                    block_table: vec![BlockId(4), BlockId(5)],
                    temperature: 0.0,
                    top_p: 1.0,
                    eos_token_id: 2,
                },
            ],
        };
        let pre_out = paged_exec.execute_step(&prefill_batch).unwrap();
        assert_eq!(pre_out.seq_outputs[0].sampled_token, Some(t0));
        assert_eq!(pre_out.seq_outputs[1].sampled_token, Some(t1));
        assert_eq!(pre_out.seq_outputs[2].sampled_token, Some(t2));

        // Decode step 1: batch_size = 3 captures bucket 4
        let d1_batch = ExecutionBatch {
            step_id: 2,
            sequences: vec![
                ScheduledSeqInput {
                    seq_id: 10,
                    token_ids: vec![t0],
                    position_offset: 5,
                    total_prompt_len: 5,
                    is_prefill_chunk: false,
                    is_final_prefill_chunk: false,
                    block_table: vec![BlockId(0), BlockId(1)],
                    temperature: 0.0,
                    top_p: 1.0,
                    eos_token_id: 2,
                },
                ScheduledSeqInput {
                    seq_id: 11,
                    token_ids: vec![t1],
                    position_offset: 5,
                    total_prompt_len: 5,
                    is_prefill_chunk: false,
                    is_final_prefill_chunk: false,
                    block_table: vec![BlockId(2), BlockId(3)],
                    temperature: 0.0,
                    top_p: 1.0,
                    eos_token_id: 2,
                },
                ScheduledSeqInput {
                    seq_id: 12,
                    token_ids: vec![t2],
                    position_offset: 5,
                    total_prompt_len: 5,
                    is_prefill_chunk: false,
                    is_final_prefill_chunk: false,
                    block_table: vec![BlockId(4), BlockId(5)],
                    temperature: 0.0,
                    top_p: 1.0,
                    eos_token_id: 2,
                },
            ],
        };
        let d1_out = paged_exec.execute_step(&d1_batch).unwrap();
        let d1_0 = sample_from_logits(&ref_exec.forward_logits(10, &[t0], 5).unwrap(), 0.0);
        let d1_1 = sample_from_logits(&ref_exec.forward_logits(11, &[t1], 5).unwrap(), 0.0);
        let d1_2 = sample_from_logits(&ref_exec.forward_logits(12, &[t2], 5).unwrap(), 0.0);
        assert_eq!(d1_out.seq_outputs[0].sampled_token, Some(d1_0));
        assert_eq!(d1_out.seq_outputs[1].sampled_token, Some(d1_1));
        assert_eq!(d1_out.seq_outputs[2].sampled_token, Some(d1_2));

        // Decode step 2: replays captured bucket 4 graph and matches step-by-step reference!
        let d2_batch = ExecutionBatch {
            step_id: 3,
            sequences: vec![
                ScheduledSeqInput {
                    seq_id: 10,
                    token_ids: vec![d1_0],
                    position_offset: 6,
                    total_prompt_len: 5,
                    is_prefill_chunk: false,
                    is_final_prefill_chunk: false,
                    block_table: vec![BlockId(0), BlockId(1)],
                    temperature: 0.0,
                    top_p: 1.0,
                    eos_token_id: 2,
                },
                ScheduledSeqInput {
                    seq_id: 11,
                    token_ids: vec![d1_1],
                    position_offset: 6,
                    total_prompt_len: 5,
                    is_prefill_chunk: false,
                    is_final_prefill_chunk: false,
                    block_table: vec![BlockId(2), BlockId(3)],
                    temperature: 0.0,
                    top_p: 1.0,
                    eos_token_id: 2,
                },
                ScheduledSeqInput {
                    seq_id: 12,
                    token_ids: vec![d1_2],
                    position_offset: 6,
                    total_prompt_len: 5,
                    is_prefill_chunk: false,
                    is_final_prefill_chunk: false,
                    block_table: vec![BlockId(4), BlockId(5)],
                    temperature: 0.0,
                    top_p: 1.0,
                    eos_token_id: 2,
                },
            ],
        };
        let d2_out = paged_exec.execute_step(&d2_batch).unwrap();
        let d2_0 = sample_from_logits(&ref_exec.forward_logits(10, &[d1_0], 6).unwrap(), 0.0);
        let d2_1 = sample_from_logits(&ref_exec.forward_logits(11, &[d1_1], 6).unwrap(), 0.0);
        let d2_2 = sample_from_logits(&ref_exec.forward_logits(12, &[d1_2], 6).unwrap(), 0.0);
        assert_eq!(d2_out.seq_outputs[0].sampled_token, Some(d2_0));
        assert_eq!(d2_out.seq_outputs[1].sampled_token, Some(d2_1));
        assert_eq!(d2_out.seq_outputs[2].sampled_token, Some(d2_2));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn paged_qwen3_bf16_head_dim_128_matches_reference_on_cuda() {
        let dev = CandleDeviceKind::Cuda.into_device().unwrap();
        let cfg = Qwen3Config {
            vocab_size: 256,
            hidden_size: 512,
            intermediate_size: 1024,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            head_dim: 128,
            attention_bias: false,
            num_key_value_heads: 2,
            max_position_embeddings: 2048,
            sliding_window: None,
            max_window_layers: 2,
            tie_word_embeddings: true,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            use_sliding_window: false,
            hidden_act: Activation::Silu,
        };
        // Center BF16 weights around 0.0 so logits spread realistically without 1-ULP saturation.
        let mut tensors = std::collections::HashMap::new();
        for (name, tensor) in build_deterministic_qwen3_tensors(&cfg, &dev, DType::F32).unwrap() {
            if name.ends_with("weight") && !name.contains("norm") {
                let centered = (tensor * 2.0)
                    .and_then(|t| {
                        let shift = if name.contains("embed_tokens") {
                            0.05
                        } else {
                            0.04
                        };
                        t + shift
                    })
                    .and_then(|t| t.to_dtype(DType::BF16))
                    .unwrap();
                tensors.insert(name, centered);
            } else {
                tensors.insert(name, tensor.to_dtype(DType::BF16).unwrap());
            }
        }
        let ref_exec = PagedCandleQwen3Executor::from_varbuilder(
            CandleDeviceKind::Cuda,
            dev.clone(),
            DType::BF16,
            "hd128-ref".into(),
            &cfg,
            VarBuilder::from_tensors(tensors.clone(), DType::BF16, &dev),
            64,
            16,
            PagedExecutorOptConfig {
                enable_fused_projections: false,
                enable_cuda_paged_attn: false,
                enable_cuda_graphs: false,
                use_flashinfer: false,
            },
        )
        .unwrap();
        let fused_only_exec = PagedCandleQwen3Executor::from_varbuilder(
            CandleDeviceKind::Cuda,
            dev.clone(),
            DType::BF16,
            "hd128-fused".into(),
            &cfg,
            VarBuilder::from_tensors(tensors.clone(), DType::BF16, &dev),
            64,
            16,
            PagedExecutorOptConfig {
                enable_fused_projections: true,
                enable_cuda_paged_attn: false,
                enable_cuda_graphs: false,
                use_flashinfer: false,
            },
        )
        .unwrap();
        let paged_nofused_exec = PagedCandleQwen3Executor::from_varbuilder(
            CandleDeviceKind::Cuda,
            dev.clone(),
            DType::BF16,
            "hd128-paged-nofused".into(),
            &cfg,
            VarBuilder::from_tensors(tensors.clone(), DType::BF16, &dev),
            64,
            16,
            PagedExecutorOptConfig {
                enable_fused_projections: false,
                enable_cuda_paged_attn: true,
                enable_cuda_graphs: false,
                use_flashinfer: false,
            },
        )
        .unwrap();
        let opt_exec = PagedCandleQwen3Executor::from_varbuilder(
            CandleDeviceKind::Cuda,
            dev.clone(),
            DType::BF16,
            "hd128-opt".into(),
            &cfg,
            VarBuilder::from_tensors(tensors, DType::BF16, &dev),
            64,
            16,
            PagedExecutorOptConfig::default(),
        )
        .unwrap();

        // 1) Long prefill (> 16 tokens) + shared short chunk (<= 16 tokens) + pure decode
        let prompt_long: Vec<u32> = (10..34).collect(); // 24 tokens
        let prompt_short: Vec<u32> = (40..52).collect(); // 12 tokens

        let step1 = ExecutionBatch {
            step_id: 1,
            sequences: vec![
                ScheduledSeqInput {
                    seq_id: 1,
                    token_ids: prompt_long.clone(),
                    position_offset: 0,
                    total_prompt_len: 24,
                    is_prefill_chunk: true,
                    is_final_prefill_chunk: true,
                    block_table: vec![BlockId(0), BlockId(1)],
                    temperature: 0.0,
                    top_p: 1.0,
                    eos_token_id: 2,
                },
                ScheduledSeqInput {
                    seq_id: 2,
                    token_ids: prompt_short.clone(),
                    position_offset: 0,
                    total_prompt_len: 12,
                    is_prefill_chunk: true,
                    is_final_prefill_chunk: true,
                    block_table: vec![BlockId(2)],
                    temperature: 0.0,
                    top_p: 1.0,
                    eos_token_id: 2,
                },
            ],
        };
        let r1 = ref_exec.execute_step(&step1).unwrap();
        let f1 = fused_only_exec.execute_step(&step1).unwrap();
        let p1 = paged_nofused_exec.execute_step(&step1).unwrap();
        let o1 = opt_exec.execute_step(&step1).unwrap();
        let r1_after = ref_exec.execute_step(&step1).unwrap();
        assert_eq!(
            r1_after.seq_outputs[0].sampled_token,
            r1.seq_outputs[0].sampled_token,
            "ref[0] changed after opt init"
        );
        assert_eq!(
            r1_after.seq_outputs[1].sampled_token,
            r1.seq_outputs[1].sampled_token,
            "ref[1] changed after opt init"
        );
        assert_eq!(f1.seq_outputs[0].sampled_token, r1.seq_outputs[0].sampled_token, "fused_only long mismatch");
        assert_eq!(f1.seq_outputs[1].sampled_token, r1.seq_outputs[1].sampled_token, "fused_only short mismatch");
        assert_eq!(p1.seq_outputs[0].sampled_token, r1.seq_outputs[0].sampled_token, "paged_nofused long mismatch");
        assert_eq!(p1.seq_outputs[1].sampled_token, r1.seq_outputs[1].sampled_token, "paged_nofused short mismatch");
        assert_eq!(o1.seq_outputs[0].sampled_token, r1.seq_outputs[0].sampled_token, "opt long mismatch");
        assert_eq!(o1.seq_outputs[1].sampled_token, r1.seq_outputs[1].sampled_token, "opt short mismatch");

        let mut tok0 = o1.seq_outputs[0].sampled_token.unwrap();
        let mut tok1 = o1.seq_outputs[1].sampled_token.unwrap();

        // 2) Pure decode steps (captures on step 2, replays CUDA Graph on step 3)
        for dstep in 0..2usize {
            let db = ExecutionBatch {
                step_id: 2 + dstep as u64,
                sequences: vec![
                    ScheduledSeqInput {
                        seq_id: 1,
                        token_ids: vec![tok0],
                        position_offset: 24 + dstep,
                        total_prompt_len: 24,
                        is_prefill_chunk: false,
                        is_final_prefill_chunk: false,
                        block_table: vec![BlockId(0), BlockId(1)],
                        temperature: 0.0,
                        top_p: 1.0,
                        eos_token_id: 2,
                    },
                    ScheduledSeqInput {
                        seq_id: 2,
                        token_ids: vec![tok1],
                        position_offset: 12 + dstep,
                        total_prompt_len: 12,
                        is_prefill_chunk: false,
                        is_final_prefill_chunk: false,
                        block_table: vec![BlockId(2)],
                        temperature: 0.0,
                        top_p: 1.0,
                        eos_token_id: 2,
                    },
                ],
            };
            let rr = ref_exec.execute_step(&db).unwrap();
            let oo = opt_exec.execute_step(&db).unwrap();
            assert_eq!(oo.seq_outputs[0].sampled_token, rr.seq_outputs[0].sampled_token);
            assert_eq!(oo.seq_outputs[1].sampled_token, rr.seq_outputs[1].sampled_token);
            tok0 = oo.seq_outputs[0].sampled_token.unwrap();
            tok1 = oo.seq_outputs[1].sampled_token.unwrap();
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_paged_kernels_bf16_hd128_direct() {
        fn ref_rope_neox(x: &[f32], cos: &[f32], sin: &[f32], pos: usize, head_dim: usize) -> Vec<f32> {
            let half = head_dim / 2;
            let mut out = vec![0.0f32; head_dim];
            for d in 0..half {
                let c = cos[pos * half + d];
                let s = sin[pos * half + d];
                let x0 = x[d];
                let x1 = x[half + d];
                out[d] = x0 * c - x1 * s;
                out[half + d] = x0 * s + x1 * c;
            }
            out
        }

        fn ref_attn(
            q_vec: &[f32],
            k_vecs: &[Vec<f32>],
            v_vecs: &[Vec<f32>],
            scale: f32,
        ) -> Vec<f32> {
            let hd = q_vec.len();
            let mut scores: Vec<f32> = k_vecs
                .iter()
                .map(|k| q_vec.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale)
                .collect();
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - m).exp();
                sum += *s;
            }
            let mut out = vec![0.0f32; hd];
            for (w, v) in scores.iter().zip(v_vecs) {
                let p = w / sum;
                for d in 0..hd {
                    out[d] += p * v[d];
                }
            }
            out
        }

        let dev = CandleDeviceKind::Cuda.into_device().unwrap();
        let num_q_heads = 4usize;
        let num_kv_heads = 2usize;
        let kv_groups = num_q_heads / num_kv_heads;
        let head_dim = 128usize;
        let block_size = 16usize;
        let num_blocks = 4usize;
        let half_d = head_dim / 2;
        let max_pos = 64usize;

        for dtype in [DType::F32, DType::BF16] {
            let mut cos_host = vec![0.0f32; max_pos * half_d];
            let mut sin_host = vec![0.0f32; max_pos * half_d];
            for pos in 0..max_pos {
                for d in 0..half_d {
                    let ang = (pos as f32) / 10000.0f32.powf((2 * d) as f32 / head_dim as f32);
                    cos_host[pos * half_d + d] = ang.cos();
                    sin_host[pos * half_d + d] = ang.sin();
                }
            }
            let cos_t = Tensor::from_vec(cos_host.clone(), (max_pos, half_d), &dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let sin_t = Tensor::from_vec(sin_host.clone(), (max_pos, half_d), &dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();

            // Populate 20 tokens across blocks 0 (0..16) and 2 (16..20) + 4 prefill tokens at q_start=20..24 in block 3
            let total_tokens = 24usize;
            let mut q_host = Vec::with_capacity(total_tokens * num_q_heads * head_dim);
            let mut k_host = Vec::with_capacity(total_tokens * num_kv_heads * head_dim);
            let mut v_host = Vec::with_capacity(total_tokens * num_kv_heads * head_dim);
            for t in 0..total_tokens {
                for h in 0..num_q_heads {
                    for d in 0..head_dim {
                        q_host.push((((t * 17 + h * 31 + d * 7) % 97) as f32 - 48.0) * 0.03);
                    }
                }
                for h in 0..num_kv_heads {
                    for d in 0..head_dim {
                        k_host.push((((t * 13 + h * 29 + d * 11) % 89) as f32 - 44.0) * 0.03);
                        v_host.push((((t * 19 + h * 23 + d * 5) % 83) as f32 - 41.0) * 0.03);
                    }
                }
            }
            let q_dev = Tensor::from_vec(q_host.clone(), (total_tokens, num_q_heads, head_dim), &dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let k_dev = Tensor::from_vec(k_host.clone(), (total_tokens, num_kv_heads, head_dim), &dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let v_dev = Tensor::from_vec(v_host.clone(), (total_tokens, num_kv_heads * head_dim), &dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let k_pool = Tensor::zeros((num_blocks, num_kv_heads, block_size, head_dim), dtype, &dev).unwrap();
            let v_pool = Tensor::zeros((num_blocks, num_kv_heads, block_size, head_dim), dtype, &dev).unwrap();

            // Tokens 0..16 -> blk 0 (pos 0..16), 16..20 -> blk 2 slots 0..4 (pos 16..20), 20..24 -> blk 3 slots 0..4 (pos 0..4)
            let mut pos_host = Vec::with_capacity(total_tokens);
            let mut slot_host = Vec::with_capacity(total_tokens);
            for t in 0..16usize {
                pos_host.push(t as u32);
                slot_host.push(t as i32);
            }
            for t in 0..4usize {
                pos_host.push((16 + t) as u32);
                slot_host.push((2 * block_size + t) as i32);
            }
            for t in 0..4usize {
                pos_host.push(t as u32);
                slot_host.push((3 * block_size + t) as i32);
            }
            let pos_dev = Tensor::from_vec(pos_host.clone(), total_tokens, &dev).unwrap();
            let slot_dev = Tensor::from_vec(slot_host.clone(), total_tokens, &dev).unwrap();

            cuda_ffi::ops::batched_rope_and_kv_write(
                &q_dev,
                &k_dev,
                &v_dev,
                &cos_t,
                &sin_t,
                &pos_dev,
                &slot_dev,
                &k_pool,
                &v_pool,
                total_tokens,
                num_q_heads,
                num_kv_heads,
                head_dim,
                block_size,
                num_kv_heads * head_dim,
            )
            .unwrap();

            let q_rot_gpu = q_dev.to_dtype(DType::F32).unwrap().to_vec3::<f32>().unwrap();
            let k_rot_gpu = k_dev.to_dtype(DType::F32).unwrap().to_vec3::<f32>().unwrap();
            let k_pool_cpu = k_pool.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let v_pool_cpu = v_pool.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();

            let mut rope_max_diff = 0.0f32;
            let mut kv_max_diff = 0.0f32;
            for t in 0..total_tokens {
                let p = pos_host[t] as usize;
                let s = slot_host[t] as usize;
                let blk = s / block_size;
                let off = s % block_size;
                for h in 0..num_q_heads {
                    let base = (t * num_q_heads + h) * head_dim;
                    let q_ref = ref_rope_neox(&q_host[base..base + head_dim], &cos_host, &sin_host, p, head_dim);
                    for d in 0..head_dim {
                        rope_max_diff = rope_max_diff.max((q_rot_gpu[t][h][d] - q_ref[d]).abs());
                    }
                }
                for h in 0..num_kv_heads {
                    let base = (t * num_kv_heads + h) * head_dim;
                    let k_ref = ref_rope_neox(&k_host[base..base + head_dim], &cos_host, &sin_host, p, head_dim);
                    let pbase = (((blk * num_kv_heads + h) * block_size + off) * head_dim) as usize;
                    for d in 0..head_dim {
                        rope_max_diff = rope_max_diff.max((k_rot_gpu[t][h][d] - k_ref[d]).abs());
                        kv_max_diff = kv_max_diff.max((k_pool_cpu[pbase + d] - k_ref[d]).abs());
                        kv_max_diff = kv_max_diff.max((v_pool_cpu[pbase + d] - v_host[base + d]).abs());
                    }
                }
            }
            let tol = if dtype == DType::BF16 { 0.02 } else { 1e-4 };
            assert!(
                rope_max_diff < tol && kv_max_diff < tol,
                "{dtype:?} rope/kv diff exceeded tol: rope={rope_max_diff} kv={kv_max_diff}"
            );

            // (b) Paged prefill attention on q[20..24] against blk 3
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let prefill_out = Tensor::zeros((total_tokens, num_q_heads, head_dim), dtype, &dev).unwrap();
            let pqs = Tensor::from_vec(vec![20i32], 1, &dev).unwrap();
            let pql = Tensor::from_vec(vec![4i32], 1, &dev).unwrap();
            let ppo = Tensor::from_vec(vec![0i32], 1, &dev).unwrap();
            let pbt = Tensor::from_vec(vec![3u32], 1, &dev).unwrap();
            cuda_ffi::ops::paged_prefill_attention(
                &q_dev,
                &k_pool,
                &v_pool,
                &pqs,
                &pql,
                &ppo,
                &pbt,
                &prefill_out,
                1,
                4,
                num_q_heads,
                num_kv_heads,
                head_dim,
                block_size,
                1,
                scale,
            )
            .unwrap();
            let prefill_gpu = prefill_out.to_dtype(DType::F32).unwrap().to_vec3::<f32>().unwrap();
            let mut prefill_max_diff = 0.0f32;
            for q_rel in 0..4usize {
                for h in 0..num_q_heads {
                    let kv_h = h / kv_groups;
                    let mut ks = Vec::new();
                    let mut vs = Vec::new();
                    for kt in 0..=q_rel {
                        let pbase = (((3 * num_kv_heads + kv_h) * block_size + kt) * head_dim) as usize;
                        ks.push(k_pool_cpu[pbase..pbase + head_dim].to_vec());
                        vs.push(v_pool_cpu[pbase..pbase + head_dim].to_vec());
                    }
                    let cref = ref_attn(&q_rot_gpu[20 + q_rel][h], &ks, &vs, scale);
                    for d in 0..head_dim {
                        prefill_max_diff = prefill_max_diff.max((prefill_gpu[20 + q_rel][h][d] - cref[d]).abs());
                    }
                }
            }
            assert!(
                prefill_max_diff < tol,
                "{dtype:?} paged_prefill max_diff={prefill_max_diff} >= {tol}"
            );

            // (c) Paged decode attention on q[19] with ctx_len=20, block_table=[0, 2], splits=1 and splits=8
            for num_splits in [1usize, 8usize] {
                let dec_out = Tensor::zeros((total_tokens, num_q_heads, head_dim), dtype, &dev).unwrap();
                let d_idx = Tensor::from_vec(vec![19u32], 1, &dev).unwrap();
                let d_bt = Tensor::from_vec(vec![0u32, 2u32], 2, &dev).unwrap();
                let d_cl = Tensor::from_vec(vec![20i32], 1, &dev).unwrap();
                let cap = num_q_heads * num_splits;
                let po = Tensor::zeros(cap * head_dim, DType::F32, &dev).unwrap();
                let pm = Tensor::zeros(cap, DType::F32, &dev).unwrap();
                let pl = Tensor::zeros(cap, DType::F32, &dev).unwrap();
                cuda_ffi::ops::paged_decode_attention(
                    &q_dev,
                    &k_pool,
                    &v_pool,
                    &d_idx,
                    &d_bt,
                    &d_cl,
                    &po,
                    &pm,
                    &pl,
                    &dec_out,
                    1,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    block_size,
                    2,
                    num_splits,
                    scale,
                )
                .unwrap();
                let dec_gpu = dec_out.to_dtype(DType::F32).unwrap().to_vec3::<f32>().unwrap();
                let mut dec_max_diff = 0.0f32;
                for h in 0..num_q_heads {
                    let kv_h = h / kv_groups;
                    let mut ks = Vec::new();
                    let mut vs = Vec::new();
                    for kt in 0..20usize {
                        let blk = if kt < 16 { 0 } else { 2 };
                        let off = kt % block_size;
                        let pbase = (((blk * num_kv_heads + kv_h) * block_size + off) * head_dim) as usize;
                        ks.push(k_pool_cpu[pbase..pbase + head_dim].to_vec());
                        vs.push(v_pool_cpu[pbase..pbase + head_dim].to_vec());
                    }
                    let cref = ref_attn(&q_rot_gpu[19][h], &ks, &vs, scale);
                    for d in 0..head_dim {
                        dec_max_diff = dec_max_diff.max((dec_gpu[19][h][d] - cref[d]).abs());
                    }
                }
                assert!(
                    dec_max_diff < tol,
                    "{dtype:?} paged_decode(splits={num_splits}) max_diff={dec_max_diff} >= {tol}"
                );
            }
        }
    }
}
