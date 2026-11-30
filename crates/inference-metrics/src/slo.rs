use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

/// Latency SLO thresholds for goodput evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SloConfig {
    pub max_ttft_us: u64,
    pub max_tpot_us: u64,
}

impl Default for SloConfig {
    fn default() -> Self {
        Self {
            max_ttft_us: 500_000, // 500 ms
            max_tpot_us: 50_000,  // 50 ms/tok (20 tok/s per user)
        }
    }
}

/// Lock-free tracker measuring the fraction of completed requests meeting both TTFT and TPOT SLOs.
#[derive(Debug)]
pub struct GoodputTracker {
    config: SloConfig,
    total_completed: AtomicU64,
    slo_compliant: AtomicU64,
}

impl GoodputTracker {
    pub fn new(config: SloConfig) -> Self {
        Self {
            config,
            total_completed: AtomicU64::new(0),
            slo_compliant: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn record(&self, ttft_us: u64, tpot_us: u64) {
        self.total_completed.fetch_add(1, Ordering::Relaxed);
        if ttft_us <= self.config.max_ttft_us && tpot_us <= self.config.max_tpot_us {
            self.slo_compliant.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn goodput_ratio(&self) -> f64 {
        let total = self.total_completed.load(Ordering::Relaxed);
        if total == 0 {
            return 1.0;
        }
        self.slo_compliant.load(Ordering::Relaxed) as f64 / total as f64
    }

    pub fn counts(&self) -> (u64, u64) {
        (
            self.slo_compliant.load(Ordering::Relaxed),
            self.total_completed.load(Ordering::Relaxed),
        )
    }

    #[inline]
    pub fn config(&self) -> SloConfig {
        self.config
    }
}
