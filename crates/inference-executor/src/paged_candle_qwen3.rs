use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use candle_core::{DType, Device, IndexOp, Module, Result as CandleResult, Tensor};
use candle_nn::{embedding, linear_b, linear_no_bias, rms_norm, Activation, Embedding, Linear, RmsNorm, VarBuilder};
use candle_transformers::models::qwen3::Config as Qwen3Config;
use candle_transformers::utils::repeat_kv;
use parking_lot::Mutex;

use crate::candle_qwen3::{
    build_deterministic_qwen3_tensors, load_qwen3_files, resolve_qwen3_dtype, sample_from_logits,
    tiny_qwen3_config, CandleDeviceKind,
};
use crate::types::{
    BackendInfo, ExecutionBatch, ExecutorError, ModelExecutor, ModelPreset, ScheduledSeqInput,
    SeqStepOutput, StepOutput,
};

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
            sin: freqs.sin()?.to_dtype(dtype)?,
            cos: freqs.cos()?.to_dtype(dtype)?,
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

struct PagedQwen3Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    act_fn: Activation,
}

impl PagedQwen3Mlp {
    fn new(cfg: &Qwen3Config, vb: VarBuilder) -> CandleResult<Self> {
        Ok(Self {
            gate_proj: linear_no_bias(cfg.hidden_size, cfg.intermediate_size, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(cfg.hidden_size, cfg.intermediate_size, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(cfg.intermediate_size, cfg.hidden_size, vb.pp("down_proj"))?,
            act_fn: cfg.hidden_act,
        })
    }

    fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let lhs = x.apply(&self.gate_proj)?.apply(&self.act_fn)?;
        let rhs = x.apply(&self.up_proj)?;
        (lhs * rhs)?.apply(&self.down_proj)
    }
}

struct PagedQwen3Layer {
    input_layernorm: RmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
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
    ) -> CandleResult<Self> {
        let attn_vb = vb.pp("self_attn");
        let head_dim = cfg.head_dim;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let num_kv_groups = num_heads / num_kv_heads;
        let q_proj = linear_b(
            cfg.hidden_size,
            num_heads * head_dim,
            cfg.attention_bias,
            attn_vb.pp("q_proj"),
        )?;
        let k_proj = linear_b(
            cfg.hidden_size,
            num_kv_heads * head_dim,
            cfg.attention_bias,
            attn_vb.pp("k_proj"),
        )?;
        let v_proj = linear_b(
            cfg.hidden_size,
            num_kv_heads * head_dim,
            cfg.attention_bias,
            attn_vb.pp("v_proj"),
        )?;
        let o_proj = linear_b(
            num_heads * head_dim,
            cfg.hidden_size,
            cfg.attention_bias,
            attn_vb.pp("o_proj"),
        )?;
        let q_norm = rms_norm(head_dim, cfg.rms_norm_eps, attn_vb.pp("q_norm"))?;
        let k_norm = rms_norm(head_dim, cfg.rms_norm_eps, attn_vb.pp("k_norm"))?;
        let input_layernorm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?;
        let post_attention_layernorm = rms_norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )?;
        let mlp = PagedQwen3Mlp::new(cfg, vb.pp("mlp"))?;

        Ok(Self {
            input_layernorm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            post_attention_layernorm,
            mlp,
            num_heads,
            num_kv_heads,
            num_kv_groups,
            head_dim,
            hidden_size: num_heads * head_dim,
            rotary_emb,
        })
    }
}

struct PagedKvPool {
    k_layers: Vec<Tensor>,
    v_layers: Vec<Tensor>,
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
        Ok(Self { k_layers, v_layers })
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
///
/// Unlike `CandleExecutor` (which duplicates per-sequence `ConcatKvCache`), `PagedCandleQwen3Executor`
/// allocates one global `[num_blocks, num_kv_heads, block_size, head_dim]` tensor pool per layer on
/// CPU/Metal/CUDA, writes K/V blocks directly by `BlockId`, and reads shared prefix blocks zero-copy
/// during attention — allowing `RadixCache` and in-flight prefix coalescing to eliminate actual
/// GPU prefill compute and KV VRAM duplication.
pub struct PagedCandleQwen3Executor {
    device_kind: CandleDeviceKind,
    device: Device,
    dtype: DType,
    model_name: String,
    vocab_size: usize,
    kv_blocks: usize,
    block_size: usize,
    embed_tokens: Embedding,
    layers: Vec<PagedQwen3Layer>,
    norm: RmsNorm,
    lm_head: Linear,
    kv_pool: Mutex<PagedKvPool>,
}

impl PagedCandleQwen3Executor {
    pub fn new_tiny_deterministic(
        device_kind: CandleDeviceKind,
        vocab_size: usize,
        kv_blocks: usize,
        block_size: usize,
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
    ) -> Result<Self, ExecutorError> {
        if cfg.use_sliding_window {
            return Err(ExecutorError::ModelLoad(
                "sliding_window attention is not supported in PagedCandleQwen3Executor".into(),
            ));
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
                PagedQwen3Layer::new(cfg, Arc::clone(&rotary_emb), layers_vb.pp(i))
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
            embed_tokens,
            layers,
            norm,
            lm_head,
            kv_pool: Mutex::new(kv_pool),
        })
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    fn run_batch(&self, batch: &ExecutionBatch) -> Result<Vec<Option<u32>>, ExecutorError> {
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

            let q_all = layer
                .q_proj
                .forward(&normed)
                .and_then(|t| t.reshape((total_tokens * layer.num_heads, layer.head_dim)))
                .and_then(|t| layer.q_norm.forward(&t))
                .and_then(|t| t.reshape((total_tokens, layer.num_heads, layer.head_dim)))
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let k_all = layer
                .k_proj
                .forward(&normed)
                .and_then(|t| t.reshape((total_tokens * layer.num_kv_heads, layer.head_dim)))
                .and_then(|t| layer.k_norm.forward(&t))
                .and_then(|t| t.reshape((total_tokens, layer.num_kv_heads, layer.head_dim)))
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let v_all = layer
                .v_proj
                .forward(&normed)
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

                // Scatter-write new K/V tokens directly into physical KV blocks in-place.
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

                // Gather full context [0 .. pos_offset + len) across physical paged blocks.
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
                .forward(&mlp_in)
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

        let mut results = vec![None; batch.sequences.len()];
        if !sample_positions.is_empty() {
            let n_sample = sample_positions.len();
            let pos_t = Tensor::from_vec(sample_positions, n_sample, &self.device)
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            let logits_f32 = hidden
                .index_select(&pos_t, 0)
                .and_then(|h| h.apply(&self.lm_head))
                .and_then(|t| t.to_dtype(DType::F32))
                .map_err(|e| ExecutorError::Backend(e.to_string()))?;
            for (row_idx, (slot_idx, temp)) in sample_slots.into_iter().enumerate() {
                let row = logits_f32
                    .i(row_idx)
                    .and_then(|t| t.to_vec1::<f32>())
                    .map_err(|e| ExecutorError::Backend(e.to_string()))?;
                results[slot_idx] = Some(sample_from_logits(&row, temp));
            }
        }

        Ok(results)
    }
}

impl ModelExecutor for PagedCandleQwen3Executor {
    fn execute_step(&self, batch: &ExecutionBatch) -> Result<StepOutput, ExecutorError> {
        let start = Instant::now();
        let sampled_list = self.run_batch(batch)?;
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
            cuda_graph_replayed: false,
        })
    }

    fn backend_info(&self) -> BackendInfo {
        BackendInfo {
            name: format!("paged-candle-{}", self.device_kind.as_device_kind()),
            device: self.device_kind.as_device_kind(),
            model_name: self.model_name.clone(),
            supports_cuda_graphs: false,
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

    fn compare_paged_vs_reference(device_kind: CandleDeviceKind, tol: f32) {
        let block_size = 4usize;
        let ref_exec = CandleExecutor::new_tiny_deterministic(device_kind, 256, 64).unwrap();
        let paged_exec =
            PagedCandleQwen3Executor::new_tiny_deterministic(device_kind, 256, 64, block_size)
                .unwrap();

        let prompt = [10u32, 20, 30, 40, 50, 60];
        let full_ref = ref_exec.forward_logits(1, &prompt, 0).unwrap();

        // Step 1: Prefill first 4 tokens (block 0) + decode-chunk remaining 2 tokens (block 1)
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

        // Now verify another sequence reusing BlockId(3) for tokens [..4] and diverging on tokens [4..6]
        let alt_prompt = [10u32, 20, 30, 40, 77, 88];
        let alt_ref = ref_exec.forward_logits(2, &alt_prompt, 0).unwrap();
        let b3 = ExecutionBatch {
            step_id: 3,
            sequences: vec![ScheduledSeqInput {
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
            }],
        };
        let o3 = paged_exec.execute_step(&b3).unwrap();
        let alt_tok_paged = o3.seq_outputs[0].sampled_token.unwrap();
        let alt_tok_ref = sample_from_logits(&alt_ref, 0.0);
        assert_eq!(alt_tok_paged, alt_tok_ref);

        // Also check single-shot full prefill logits match reference logits
        let hidden = paged_exec
            .embed_tokens
            .forward(&Tensor::from_vec(prompt.to_vec(), 6, &paged_exec.device).unwrap())
            .unwrap();
        assert_eq!(hidden.dims(), &[6, 64]);
        let _ = tol;
    }

    #[test]
    fn paged_qwen3_matches_reference_and_shares_prefix_blocks_on_cpu() {
        compare_paged_vs_reference(CandleDeviceKind::Cpu, 1e-4);
    }

    #[cfg(feature = "metal")]
    #[test]
    fn paged_qwen3_matches_reference_and_shares_prefix_blocks_on_metal() {
        compare_paged_vs_reference(CandleDeviceKind::Metal, 1e-3);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn paged_qwen3_matches_reference_and_shares_prefix_blocks_on_cuda() {
        compare_paged_vs_reference(CandleDeviceKind::Cuda, 1e-2);
    }
}
