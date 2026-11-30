use std::time::{Duration, Instant};

use inference_memory::DeviceKind;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::cuda_graph::CudaGraphBucketCache;
use crate::types::{
    BackendInfo, ExecutionBatch, ExecutorError, ModelExecutor, ModelPreset, SeqStepOutput,
    StepOutput,
};

/// Roofline hardware specification used by `SimulatedGpuExecutor`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GpuProfile {
    pub name: &'static str,
    pub bf16_tflops: f64,
    pub mem_bandwidth_gbps: f64,
    pub vram_gb: f64,
    pub eager_launch_overhead_us: u64,
    pub graph_replay_overhead_us: u64,
}

impl GpuProfile {
    pub const H100_80GB: Self = Self {
        name: "NVIDIA-H100-SXM-80GB (Simulated)",
        bf16_tflops: 989.0,
        mem_bandwidth_gbps: 3350.0,
        vram_gb: 80.0,
        eager_launch_overhead_us: 180,
        graph_replay_overhead_us: 12,
    };

    pub const A100_80GB: Self = Self {
        name: "NVIDIA-A100-SXM-80GB (Simulated)",
        bf16_tflops: 312.0,
        mem_bandwidth_gbps: 2039.0,
        vram_gb: 80.0,
        eager_launch_overhead_us: 220,
        graph_replay_overhead_us: 15,
    };

    pub const L4_24GB: Self = Self {
        name: "NVIDIA-L4-24GB (Simulated)",
        bf16_tflops: 121.0,
        mem_bandwidth_gbps: 300.0,
        vram_gb: 24.0,
        eager_launch_overhead_us: 240,
        graph_replay_overhead_us: 18,
    };

    pub const M3_PRO_18GB: Self = Self {
        name: "Apple-M3-Pro-18GB (Simulated)",
        bf16_tflops: 14.0,
        mem_bandwidth_gbps: 150.0,
        vram_gb: 18.0,
        eager_launch_overhead_us: 160,
        graph_replay_overhead_us: 160,
    };

    /// Empirically calibrated profile fitted via OLS to physical NVIDIA A40 48 GB (`EXP-14` Stage 4, BF16).
    pub const A40_48GB_CALIBRATED: Self = Self {
        name: "NVIDIA-A40-48GB-EXP14-Calibrated (Simulated)",
        bf16_tflops: 149.7,
        mem_bandwidth_gbps: 696.0,
        vram_gb: 48.0,
        eager_launch_overhead_us: 220,
        graph_replay_overhead_us: 15,
    };
}

/// Controls whether `SimulatedGpuExecutor` returns immediately or sleeps for roofline step duration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimulationTimingMode {
    /// Zero artificial sleep: measures pure Rust scheduling, radix cache, and HTTP overhead.
    ZeroDelay,
    /// Sleeps for the roofline-modeled GPU step duration (useful for overlap & DAG makespan tests).
    CalibratedLatency,
    /// Scales simulated GPU latency by `1 / speed_factor` (e.g. 10x faster deterministic wall-clock).
    ScaledLatency(u32),
    /// Zero OS sleep while reporting modeled `est_us` in `StepOutput::step_exec_us` for
    /// deterministic virtual-clock discrete-event simulation.
    VirtualCalibrated,
}

/// Deterministic GPU simulator modeling prefill compute, decode memory bandwidth, KV capacity,
/// and CUDA graph launch overhead without requiring physical GPU hardware.
pub struct SimulatedGpuExecutor {
    preset: ModelPreset,
    profile: GpuProfile,
    timing: SimulationTimingMode,
    kv_blocks: usize,
    block_size_tokens: usize,
    enable_cuda_graphs: bool,
    cuda_graphs: Mutex<CudaGraphBucketCache>,
}

impl SimulatedGpuExecutor {
    pub fn new(
        preset: ModelPreset,
        profile: GpuProfile,
        timing: SimulationTimingMode,
        kv_blocks: usize,
        block_size_tokens: usize,
        enable_cuda_graphs: bool,
    ) -> Self {
        let mut cuda_graphs = CudaGraphBucketCache::default();
        if enable_cuda_graphs {
            cuda_graphs.warmup_all();
        }
        Self {
            preset,
            profile,
            timing,
            kv_blocks,
            block_size_tokens,
            enable_cuda_graphs,
            cuda_graphs: Mutex::new(cuda_graphs),
        }
    }

    /// Computes roofline step latency `(total_step_us, launch_overhead_us, graph_replayed)`.
    pub fn estimate_step_latency_us(&self, batch: &ExecutionBatch) -> (u64, u64, bool) {
        if batch.sequences.is_empty() {
            return (0, 0, false);
        }
        let prefill_toks = batch.prefill_tokens();
        let decode_cnt = batch.decode_count();
        let pure_decode = prefill_toks == 0 && decode_cnt > 0;

        let mut graph_replayed = false;
        let launch_us = if pure_decode && self.enable_cuda_graphs {
            let mut cg = self.cuda_graphs.lock();
            if cg.resolve_decode_bucket(decode_cnt).is_some() {
                graph_replayed = true;
                self.profile.graph_replay_overhead_us
            } else {
                self.profile.eager_launch_overhead_us
            }
        } else {
            self.profile.eager_launch_overhead_us
        };

        if self.profile.name == GpuProfile::A40_48GB_CALIBRATED.name {
            let (decode_base, decode_seq, decode_kv_tok, prefill_base, prefill_tok_slope, alpha) =
                match self.preset {
                    ModelPreset::Qwen3_8B => (29_500.0, 320.0, 0.52, 12_800.0, 190.0, 0.05),
                    ModelPreset::Qwen3_4B => (16_000.0, 220.0, 0.38, 8_500.0, 112.0, 0.05),
                    ModelPreset::Qwen3_0_6B => (4_400.0, 150.0, 0.22, 4_500.0, 42.0, 0.05),
                    ModelPreset::TinyTest => (500.0, 45.0, 0.10, 600.0, 8.0, 0.08),
                };
            let decode_kv_tokens: usize = batch
                .sequences
                .iter()
                .filter(|s| !s.is_prefill_chunk)
                .map(|s| s.position_offset + 1)
                .sum();
            let occ = (batch.sequences.len() as f64 / 64.0).clamp(0.0, 1.0);
            let mut decode_us = if decode_cnt > 0 {
                decode_base
                    + decode_seq * (decode_cnt as f64)
                    + decode_kv_tok * (decode_kv_tokens as f64)
            } else {
                0.0
            };
            if pure_decode && !self.enable_cuda_graphs {
                decode_us *= 1.25;
            }
            let prefill_us = if prefill_toks > 0 {
                let floor = if decode_cnt == 0 { prefill_base } else { 0.0 };
                floor + prefill_tok_slope * (prefill_toks as f64) * (1.0 + alpha * occ)
            } else {
                0.0
            };
            let total_us = (decode_us + prefill_us).round() as u64;
            return (total_us, launch_us, graph_replayed);
        }

        // Compute-bound prefill term: FLOPs / (effective 55% MFU TFLOPS)
        let effective_flops_per_us = self.profile.bf16_tflops * 1e6 * 0.55;
        let prefill_compute_us = if prefill_toks > 0 {
            (prefill_toks as f64 * self.preset.flops_per_token_prefill() as f64)
                / effective_flops_per_us
        } else {
            0.0
        };

        // Memory-bandwidth decode term: (weights + active KV blocks read) / (effective 70% BW)
        let block_cfg = self.preset.block_config(self.kv_blocks, self.block_size_tokens);
        let active_kv_bytes: usize = batch
            .sequences
            .iter()
            .map(|s| s.block_table.len() * block_cfg.bytes_per_block())
            .sum();
        let bytes_moved = if decode_cnt > 0 || prefill_toks > 0 {
            self.preset.weight_bytes_bf16() + active_kv_bytes
        } else {
            0
        };
        let effective_bytes_per_us = self.profile.mem_bandwidth_gbps * 1e3 * 0.70;
        let mem_us = bytes_moved as f64 / effective_bytes_per_us;

        // Prefill is dominated by max(compute, mem), decode by mem + small attention compute.
        let kernel_us = prefill_compute_us.max(mem_us) + (decode_cnt as f64 * 12.0);
        let total_us = launch_us + kernel_us.round() as u64;
        (total_us, launch_us, graph_replayed)
    }
}

/// Deterministic token generator using FNV-1a mix of sequence ID, last token, and position.
#[inline]
fn deterministic_next_token(seq_id: u64, last_token: u32, position: usize) -> u32 {
    let mut h: u64 = 0xcbf29ce484222325 ^ seq_id;
    h = (h ^ (last_token as u64)).wrapping_mul(0x100000001b3);
    h = (h ^ (position as u64)).wrapping_mul(0x100000001b3);
    // Map cleanly into printable ASCII/subword range [32..126] or common token IDs [258..294]
    let bucket = (h >> 16) % 100;
    if bucket < 36 {
        258 + bucket as u32
    } else {
        32 + ((h >> 8) % 94) as u32
    }
}

impl ModelExecutor for SimulatedGpuExecutor {
    fn execute_step(&self, batch: &ExecutionBatch) -> Result<StepOutput, ExecutorError> {
        let start = Instant::now();
        let (est_us, launch_us, graph_replayed) = self.estimate_step_latency_us(batch);

        match self.timing {
            SimulationTimingMode::ZeroDelay | SimulationTimingMode::VirtualCalibrated => {}
            SimulationTimingMode::CalibratedLatency => {
                if est_us > 0 {
                    std::thread::sleep(Duration::from_micros(est_us));
                }
            }
            SimulationTimingMode::ScaledLatency(factor) => {
                let scaled = est_us / u64::from(factor.max(1));
                if scaled > 0 {
                    std::thread::sleep(Duration::from_micros(scaled));
                }
            }
        }

        let mut seq_outputs = Vec::with_capacity(batch.sequences.len());
        for seq in &batch.sequences {
            let sampled_token = if !seq.is_prefill_chunk || seq.is_final_prefill_chunk {
                let last_tok = seq.token_ids.last().copied().unwrap_or(0);
                let pos = seq.position_offset + seq.token_ids.len();
                Some(deterministic_next_token(seq.seq_id, last_tok, pos))
            } else {
                None
            };
            seq_outputs.push(SeqStepOutput {
                seq_id: seq.seq_id,
                sampled_token,
            });
        }

        let wall_us = start.elapsed().as_micros() as u64;
        let reported_exec_us = match self.timing {
            SimulationTimingMode::ZeroDelay => wall_us,
            _ => est_us.max(wall_us),
        };

        Ok(StepOutput {
            step_id: batch.step_id,
            seq_outputs,
            kernel_launch_us: launch_us,
            step_exec_us: reported_exec_us,
            cuda_graph_replayed: graph_replayed,
        })
    }

    fn backend_info(&self) -> BackendInfo {
        BackendInfo {
            name: self.profile.name.to_string(),
            device: DeviceKind::Simulated,
            model_name: self.preset.name().to_string(),
            supports_cuda_graphs: self.enable_cuda_graphs,
        }
    }

    fn kv_capacity_blocks(&self) -> usize {
        self.kv_blocks
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ScheduledSeqInput;
    use inference_memory::BlockId;

    #[test]
    fn simulated_executor_models_cuda_graph_and_roofline_latency() {
        let sim = SimulatedGpuExecutor::new(
            ModelPreset::Qwen3_8B,
            GpuProfile::H100_80GB,
            SimulationTimingMode::ZeroDelay,
            2048,
            16,
            true,
        );
        let batch = ExecutionBatch {
            step_id: 1,
            sequences: vec![ScheduledSeqInput {
                seq_id: 7,
                token_ids: vec![42],
                position_offset: 128,
                total_prompt_len: 128,
                is_prefill_chunk: false,
                is_final_prefill_chunk: true,
                block_table: vec![BlockId(0); 8],
                temperature: 0.0,
                top_p: 1.0,
                eos_token_id: 256,
            }],
        };
        let (decode_us, launch_us, replayed) = sim.estimate_step_latency_us(&batch);
        assert!(replayed);
        assert_eq!(launch_us, GpuProfile::H100_80GB.graph_replay_overhead_us);
        assert!(decode_us > 1_000);
        let out = sim.execute_step(&batch).unwrap();
        assert!(out.seq_outputs[0].sampled_token.is_some());
    }
}
