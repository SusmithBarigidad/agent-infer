use std::collections::HashSet;

use serde::{Deserialize, Serialize};

/// Standard decode batch-size buckets (mirroring vLLM / SGLang CUDA Graph runners).
pub const DEFAULT_DECODE_BUCKETS: &[usize] = &[1, 2, 4, 8, 16, 32, 64, 128, 256];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaGraphStats {
    pub captured_buckets: usize,
    pub replay_hits: u64,
    pub replay_misses: u64,
    pub padded_slots_total: u64,
}

/// Tracks captured CUDA graph batch shapes and selects the smallest bucket `>= batch_size`.
#[derive(Debug, Clone)]
pub struct CudaGraphBucketCache {
    buckets: Vec<usize>,
    captured: HashSet<usize>,
    replay_hits: u64,
    replay_misses: u64,
    padded_slots_total: u64,
}

impl Default for CudaGraphBucketCache {
    fn default() -> Self {
        Self::new(DEFAULT_DECODE_BUCKETS.to_vec())
    }
}

impl CudaGraphBucketCache {
    pub fn new(mut buckets: Vec<usize>) -> Self {
        buckets.sort_unstable();
        buckets.dedup();
        Self {
            buckets,
            captured: HashSet::new(),
            replay_hits: 0,
            replay_misses: 0,
            padded_slots_total: 0,
        }
    }

    /// Pre-warms all decode batch buckets at startup (matches `DecodeCudaGraphRunner.capture`).
    pub fn warmup_all(&mut self) {
        for &b in &self.buckets {
            self.captured.insert(b);
        }
    }

    /// Resolves whether a pure-decode batch of size `batch_size` can replay a captured graph.
    /// Returns `Some(padded_bucket)` on hit, `None` when eager launch is required.
    pub fn resolve_decode_bucket(&mut self, batch_size: usize) -> Option<usize> {
        if batch_size == 0 {
            return None;
        }
        let Some(&bucket) = self.buckets.iter().find(|&&b| b >= batch_size) else {
            self.replay_misses += 1;
            return None;
        };
        if self.captured.contains(&bucket) {
            self.replay_hits += 1;
            self.padded_slots_total += (bucket - batch_size) as u64;
            Some(bucket)
        } else {
            // Capture on first encounter for this bucket.
            self.captured.insert(bucket);
            self.replay_misses += 1;
            None
        }
    }

    pub fn stats(&self) -> CudaGraphStats {
        CudaGraphStats {
            captured_buckets: self.captured.len(),
            replay_hits: self.replay_hits,
            replay_misses: self.replay_misses,
            padded_slots_total: self.padded_slots_total,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_capture_and_replay() {
        let mut cache = CudaGraphBucketCache::default();
        assert_eq!(cache.resolve_decode_bucket(5), None); // captures bucket 8
        assert_eq!(cache.resolve_decode_bucket(6), Some(8)); // replays bucket 8
        assert_eq!(cache.resolve_decode_bucket(512), None); // exceeds max bucket
        let s = cache.stats();
        assert_eq!(s.captured_buckets, 1);
        assert_eq!(s.replay_hits, 1);
        assert_eq!(s.padded_slots_total, 2);
    }
}
