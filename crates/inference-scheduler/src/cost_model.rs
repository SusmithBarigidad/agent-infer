use inference_executor::ModelPreset;
use serde::{Deserialize, Serialize};

/// Interpretable latency cost model predicting prefill, decode, and mixed continuous-batching
/// step execution times in microseconds.
///
/// Default presets are calibrated via OLS against physical NVIDIA A40 (48 GB, BF16, Stage-4
/// CUDA graphs) measurements from `EXP-14`, with bounded online EWMA adaptation from observed
/// step timings (`observe_step`) so the same policy adapts smoothly across other GPUs/backends.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HardwareCostModel {
    /// Fixed per-step prefill launch/setup overhead (microseconds).
    pub prefill_base_us: f64,
    /// Marginal prefill compute time per token (microseconds/token).
    pub prefill_us_per_tok: f64,
    /// Contention scaling factor under active batch occupancy `[0.0, 1.0]`.
    pub prefill_contention_alpha: f64,
    /// Minimum batch prefill tokens required to saturate SM/Tensor-Core pipelines on this GPU.
    /// Above this threshold, concurrent cold prefills serialize on a single GPU queue rather
    /// than executing in parallel for free.
    pub prefill_saturation_tokens: usize,
    /// Fixed weight-streaming / graph-replay decode step floor (microseconds).
    pub decode_base_us: f64,
    /// Marginal per-sequence decode overhead (kernel/KV metadata/head projections, us/seq).
    pub decode_per_seq_us: f64,
    /// Marginal KV-cache memory-bandwidth cost (microseconds per active KV token in batch).
    pub decode_per_kv_tok_us: f64,
    /// Online EWMA smoothing factor `(0, 1]` used when adapting `calibration_scale`.
    pub ewma_alpha: f64,
    /// Multiplicative runtime calibration factor refined by `observe_step` (clamped `[0.35, 3.0]`).
    pub calibration_scale: f64,
    /// Number of non-trivial GPU execution steps incorporated into online calibration.
    pub observed_steps: u64,
}

impl Default for HardwareCostModel {
    fn default() -> Self {
        Self::a40_qwen3_8b()
    }
}

impl HardwareCostModel {
    /// OLS fit to physical NVIDIA A40 48 GB (`EXP-14` Stage 4, BF16) pure-decode & prefill slopes for `Qwen3-8B`.
    pub fn a40_qwen3_8b() -> Self {
        Self {
            prefill_base_us: 12_800.0,
            prefill_us_per_tok: 190.0,
            prefill_contention_alpha: 0.05,
            prefill_saturation_tokens: 256,
            decode_base_us: 29_500.0,
            decode_per_seq_us: 320.0,
            decode_per_kv_tok_us: 0.52,
            ewma_alpha: 0.12,
            calibration_scale: 1.0,
            observed_steps: 0,
        }
    }

    /// Interpolated A40 48 GB profile for `Qwen3-4B` (proportional weight/KV bandwidth scaling).
    pub fn a40_qwen3_4b() -> Self {
        Self {
            prefill_base_us: 8_500.0,
            prefill_us_per_tok: 112.0,
            prefill_contention_alpha: 0.05,
            prefill_saturation_tokens: 256,
            decode_base_us: 16_000.0,
            decode_per_seq_us: 220.0,
            decode_per_kv_tok_us: 0.38,
            ewma_alpha: 0.12,
            calibration_scale: 1.0,
            observed_steps: 0,
        }
    }

    /// OLS fit to physical NVIDIA A40 48 GB (`EXP-14` Stage 4, BF16) pure-decode & prefill slopes for `Qwen3-0.6B`.
    pub fn a40_qwen3_0_6b() -> Self {
        Self {
            prefill_base_us: 4_500.0,
            prefill_us_per_tok: 42.0,
            prefill_contention_alpha: 0.05,
            prefill_saturation_tokens: 256,
            decode_base_us: 4_400.0,
            decode_per_seq_us: 150.0,
            decode_per_kv_tok_us: 0.22,
            ewma_alpha: 0.12,
            calibration_scale: 1.0,
            observed_steps: 0,
        }
    }

    /// Returns the measured A40 preset corresponding to a `ModelPreset`.
    pub fn for_preset_a40(preset: ModelPreset) -> Self {
        match preset {
            ModelPreset::Qwen3_0_6B => Self::a40_qwen3_0_6b(),
            ModelPreset::Qwen3_4B => Self::a40_qwen3_4b(),
            ModelPreset::Qwen3_8B => Self::a40_qwen3_8b(),
            ModelPreset::TinyTest => Self {
                prefill_base_us: 600.0,
                prefill_us_per_tok: 8.0,
                prefill_contention_alpha: 0.08,
                prefill_saturation_tokens: 128,
                decode_base_us: 500.0,
                decode_per_seq_us: 45.0,
                decode_per_kv_tok_us: 0.10,
                ewma_alpha: 0.12,
                calibration_scale: 1.0,
                observed_steps: 0,
            },
        }
    }

    /// Returns the measured A40 preset inferred from a model identifier string.
    pub fn for_model_id(model_id: &str) -> Self {
        let lower = model_id.to_ascii_lowercase();
        if lower.contains("0.6b") || lower.contains("0_6b") {
            Self::a40_qwen3_0_6b()
        } else if lower.contains("4b") {
            Self::a40_qwen3_4b()
        } else if lower.contains("tiny") {
            Self::for_preset_a40(ModelPreset::TinyTest)
        } else {
            Self::a40_qwen3_8b()
        }
    }

    /// Marginal prefill compute time for `tokens` without repeating the step setup floor.
    #[inline]
    pub fn predict_marginal_prefill_us(&self, tokens: usize, batch_occupancy: f64) -> f64 {
        if tokens == 0 {
            return 0.0;
        }
        let occ = batch_occupancy.clamp(0.0, 1.0);
        self.calibration_scale
            * self.prefill_us_per_tok
            * (tokens as f64)
            * (1.0 + self.prefill_contention_alpha * occ)
    }

    /// Full prefill latency including step setup floor.
    #[inline]
    pub fn predict_prefill_us(&self, tokens: usize, batch_occupancy: f64) -> f64 {
        if tokens == 0 {
            return 0.0;
        }
        self.calibration_scale * self.prefill_base_us
            + self.predict_marginal_prefill_us(tokens, batch_occupancy)
    }

    /// Pure decode step duration for `batch_size` sequences holding `avg_kv_tokens` each.
    #[inline]
    pub fn predict_decode_step_us(&self, batch_size: usize, avg_kv_tokens: usize) -> f64 {
        if batch_size == 0 {
            return 0.0;
        }
        let b = batch_size as f64;
        let total_kv = b * (avg_kv_tokens as f64);
        self.calibration_scale
            * (self.decode_base_us
                + self.decode_per_seq_us * b
                + self.decode_per_kv_tok_us * total_kv)
    }

    /// Mixed continuous-batching step duration combining decode pass + chunked prefill tokens.
    #[inline]
    pub fn predict_mixed_step_us(
        &self,
        prefill_tokens: usize,
        decode_batch: usize,
        avg_kv_tokens: usize,
        batch_occupancy: f64,
    ) -> f64 {
        let decode_us = self.predict_decode_step_us(decode_batch, avg_kv_tokens);
        if prefill_tokens == 0 {
            return decode_us;
        }
        let prefill_marginal = self.predict_marginal_prefill_us(prefill_tokens, batch_occupancy);
        if decode_batch == 0 {
            self.calibration_scale * self.prefill_base_us + prefill_marginal
        } else {
            // Decode and prefill share the layer loop weight-streaming pass in continuous batching,
            // so only the marginal prefill compute + minor transition overhead adds on top of decode.
            decode_us + prefill_marginal
        }
    }

    /// Inverts `predict_mixed_step_us` to compute the largest chunked-prefill token budget
    /// that keeps step duration within `target_step_us` (protecting active decodes' TPOT SLO).
    /// Returns `0` when even `min_chunk` tokens would breach `target_step_us`.
    pub fn max_prefill_tokens_for_tpot_budget(
        &self,
        target_step_us: f64,
        decode_batch: usize,
        avg_kv_tokens: usize,
        batch_occupancy: f64,
        min_chunk: usize,
    ) -> usize {
        let decode_us = self.predict_decode_step_us(decode_batch, avg_kv_tokens);
        let headroom = target_step_us - decode_us;
        if headroom <= 0.0 {
            return 0;
        }
        let occ = batch_occupancy.clamp(0.0, 1.0);
        let denom = self.calibration_scale
            * self.prefill_us_per_tok
            * (1.0 + self.prefill_contention_alpha * occ);
        if denom <= 1e-6 {
            return usize::MAX;
        }
        let tokens = (headroom / denom).floor() as usize;
        if tokens < min_chunk {
            0
        } else {
            tokens
        }
    }

    /// Updates `calibration_scale` online from an observed GPU execution step using bounded EWMA.
    /// Zero-delay mock steps (`actual_step_us <= 50`) are ignored so unit tests stay deterministic.
    pub fn observe_step(
        &mut self,
        prefill_tokens: usize,
        decode_batch: usize,
        avg_kv_tokens: usize,
        batch_occupancy: f64,
        actual_step_us: u64,
    ) {
        if actual_step_us <= 50 || (prefill_tokens == 0 && decode_batch == 0) {
            return;
        }
        let baseline_pred = {
            let mut unit = *self;
            unit.calibration_scale = 1.0;
            unit.predict_mixed_step_us(prefill_tokens, decode_batch, avg_kv_tokens, batch_occupancy)
        };
        if baseline_pred <= 50.0 {
            return;
        }
        let observed_ratio = ((actual_step_us as f64) / baseline_pred).clamp(0.35, 3.0);
        if self.observed_steps == 0 {
            self.calibration_scale = (0.5 + 0.5 * observed_ratio).clamp(0.35, 3.0);
        } else {
            let a = self.ewma_alpha.clamp(0.01, 0.5);
            self.calibration_scale =
                ((1.0 - a) * self.calibration_scale + a * observed_ratio).clamp(0.35, 3.0);
        }
        self.observed_steps += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cost_model_matches_a40_exp14_anchors() {
        // EXP-14 Qwen3-8B Stage-4 pure-decode anchors `(wall - ttft_p95) / (gen - 1)`: (B, kv_len, actual_ms)
        let m8 = HardwareCostModel::a40_qwen3_8b();
        let anchors_8b = [
            (1usize, 340usize, 30.7_f64),
            (8, 340, 34.3),
            (16, 340, 38.5),
            (32, 340, 46.6),
            (64, 340, 61.6),
        ];
        let mut mape_8b = 0.0;
        for (b, kv, actual_ms) in anchors_8b {
            let pred_ms = m8.predict_decode_step_us(b, kv) / 1000.0;
            let rel_err = (pred_ms - actual_ms).abs() / actual_ms;
            mape_8b += rel_err;
            assert!(
                rel_err < 0.12,
                "8B B={b} kv={kv}: pred={pred_ms:.2}ms vs actual={actual_ms:.2}ms (err={:.1}%)",
                rel_err * 100.0
            );
        }
        mape_8b /= anchors_8b.len() as f64;
        assert!(mape_8b < 0.05, "8B decode MAPE {:.2}% >= 5%", mape_8b * 100.0);

        // EXP-14 Qwen3-0.6B pure-decode anchors
        let m06 = HardwareCostModel::a40_qwen3_0_6b();
        let mut mape_06b = 0.0;
        let anchors_06b = [(1, 335, 4.4), (8, 335, 7.0), (16, 335, 9.0), (32, 335, 11.5), (64, 335, 17.1)];
        for (b, kv, actual_ms) in anchors_06b {
            let pred_ms = m06.predict_decode_step_us(b, kv) / 1000.0;
            let rel_err = (pred_ms - actual_ms).abs() / actual_ms;
            mape_06b += rel_err;
            assert!(
                rel_err < 0.12,
                "0.6B B={b} kv={kv}: pred={pred_ms:.2}ms vs actual={actual_ms:.2}ms"
            );
        }
        mape_06b /= anchors_06b.len() as f64;
        assert!(mape_06b < 0.09, "0.6B decode MAPE {:.2}% >= 9%", mape_06b * 100.0);
    }

    #[test]
    fn online_ewma_calibration_converges_and_clamps() {
        let mut model = HardwareCostModel::a40_qwen3_8b();
        // Zero-delay observations must be ignored completely.
        model.observe_step(256, 4, 340, 0.2, 5);
        assert_eq!(model.observed_steps, 0);
        assert!((model.calibration_scale - 1.0).abs() < 1e-9);

        // Feed 2x slower real steps and verify monotonic convergence near 2.0.
        let baseline = model.predict_decode_step_us(16, 340);
        for _ in 0..40 {
            model.observe_step(0, 16, 340, 0.25, (baseline * 2.0) as u64);
        }
        assert!(model.calibration_scale > 1.85 && model.calibration_scale <= 2.05);

        // Extreme outlier gets clamped safely at 3.0 (approaches 3.0 asymptotically via EWMA).
        for _ in 0..80 {
            model.observe_step(0, 16, 340, 0.25, (baseline * 50.0) as u64);
        }
        assert!(
            model.calibration_scale > 2.99 && model.calibration_scale <= 3.0,
            "expected near-clamp 3.0, got {}",
            model.calibration_scale
        );
    }
}
