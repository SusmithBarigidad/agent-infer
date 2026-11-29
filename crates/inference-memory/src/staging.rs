use parking_lot::Mutex;

/// Reusable preallocated staging buffer for CPU-to-GPU metadata (block tables, slot mappings).
///
/// Eliminates per-step heap allocations when preparing `indptr`, `indices`, and `slot_mapping`
/// arrays before host-to-device DMA transfer.
#[derive(Debug)]
pub struct StagingBuffer {
    pub block_tables: Vec<i32>,
    pub slot_mapping: Vec<i32>,
    pub seq_lens: Vec<i32>,
}

impl StagingBuffer {
    pub fn with_capacity(max_seqs: usize, max_blocks_per_seq: usize) -> Self {
        Self {
            block_tables: Vec::with_capacity(max_seqs * max_blocks_per_seq),
            slot_mapping: Vec::with_capacity(max_seqs * 64),
            seq_lens: Vec::with_capacity(max_seqs),
        }
    }

    pub fn clear(&mut self) {
        self.block_tables.clear();
        self.slot_mapping.clear();
        self.seq_lens.clear();
    }
}

/// Pool of reusable staging buffers (mirrors pinned host buffer rings for async H2D copies).
pub struct PinnedStagingPool {
    buffers: Mutex<Vec<StagingBuffer>>,
    max_seqs: usize,
    max_blocks_per_seq: usize,
}

impl PinnedStagingPool {
    pub fn new(initial_count: usize, max_seqs: usize, max_blocks_per_seq: usize) -> Self {
        let buffers = (0..initial_count)
            .map(|_| StagingBuffer::with_capacity(max_seqs, max_blocks_per_seq))
            .collect();
        Self {
            buffers: Mutex::new(buffers),
            max_seqs,
            max_blocks_per_seq,
        }
    }

    pub fn acquire(&self) -> StagingBuffer {
        let mut guard = self.buffers.lock();
        if let Some(mut buf) = guard.pop() {
            buf.clear();
            buf
        } else {
            StagingBuffer::with_capacity(self.max_seqs, self.max_blocks_per_seq)
        }
    }

    pub fn release(&self, mut buf: StagingBuffer) {
        buf.clear();
        self.buffers.lock().push(buf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_pool_reuses_buffers_without_shrinking_capacity() {
        let pool = PinnedStagingPool::new(2, 64, 128);
        let mut buf = pool.acquire();
        buf.block_tables.extend([1, 2, 3, 4]);
        buf.seq_lens.push(64);
        let cap = buf.block_tables.capacity();
        pool.release(buf);

        let buf2 = pool.acquire();
        assert!(buf2.block_tables.is_empty());
        assert_eq!(buf2.block_tables.capacity(), cap);
    }
}
