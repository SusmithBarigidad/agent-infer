use hdrhistogram::Histogram;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

/// Summary quantiles (in microseconds) extracted from an HdrHistogram.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencySummary {
    pub count: u64,
    pub min_us: u64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub max_us: u64,
    pub mean_us: f64,
}

/// Thread-safe latency histogram recording microsecond durations up to 600s.
pub struct LatencyHistogram {
    inner: Mutex<Histogram<u64>>,
}

impl Default for LatencyHistogram {
    fn default() -> Self {
        Self::new()
    }
}

impl LatencyHistogram {
    pub fn new() -> Self {
        let hist = Histogram::<u64>::new_with_bounds(1, 600_000_000, 3)
            .expect("valid HdrHistogram bounds");
        Self {
            inner: Mutex::new(hist),
        }
    }

    #[inline]
    pub fn record_us(&self, us: u64) {
        let clamped = us.clamp(1, 600_000_000);
        let mut h = self.inner.lock();
        let _ = h.record(clamped);
    }

    pub fn summary(&self) -> LatencySummary {
        let h = self.inner.lock();
        if h.is_empty() {
            return LatencySummary::default();
        }
        LatencySummary {
            count: h.len(),
            min_us: h.min(),
            p50_us: h.value_at_quantile(0.50),
            p95_us: h.value_at_quantile(0.95),
            p99_us: h.value_at_quantile(0.99),
            max_us: h.max(),
            mean_us: h.mean(),
        }
    }

    pub fn reset(&self) {
        self.inner.lock().reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_quantiles_accurate() {
        let hist = LatencyHistogram::new();
        for v in 1..=100 {
            hist.record_us(v * 10);
        }
        let s = hist.summary();
        assert_eq!(s.count, 100);
        assert!(s.p50_us >= 490 && s.p50_us <= 510);
        assert!(s.p95_us >= 940 && s.p95_us <= 960);
        assert!(s.p99_us >= 980 && s.p99_us <= 1000);
    }
}
