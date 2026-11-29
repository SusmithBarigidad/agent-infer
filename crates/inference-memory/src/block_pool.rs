use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Opaque physical KV-cache block identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BlockId(pub u32);

impl BlockId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Geometry and memory sizing of a paged KV-cache pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockConfig {
    pub block_size_tokens: usize,
    pub num_blocks: usize,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub dtype_bytes: usize,
}

impl BlockConfig {
    /// Bytes consumed by one physical block across all layers for K and V tensors.
    #[inline]
    pub const fn bytes_per_block(&self) -> usize {
        // 2 tensors (K + V) per layer
        2 * self.num_layers
            * self.block_size_tokens
            * self.num_kv_heads
            * self.head_dim
            * self.dtype_bytes
    }

    /// Total byte capacity of the KV-cache pool.
    #[inline]
    pub const fn total_bytes(&self) -> usize {
        self.num_blocks * self.bytes_per_block()
    }

    /// Preset matching Qwen3-0.6B (28 layers, 8 KV heads, head_dim 128, BF16).
    pub const fn qwen3_0_6b(num_blocks: usize, block_size_tokens: usize) -> Self {
        Self {
            block_size_tokens,
            num_blocks,
            num_layers: 28,
            num_kv_heads: 8,
            head_dim: 128,
            dtype_bytes: 2,
        }
    }

    /// Preset matching Qwen3-4B (36 layers, 8 KV heads, head_dim 128, BF16).
    pub const fn qwen3_4b(num_blocks: usize, block_size_tokens: usize) -> Self {
        Self {
            block_size_tokens,
            num_blocks,
            num_layers: 36,
            num_kv_heads: 8,
            head_dim: 128,
            dtype_bytes: 2,
        }
    }

    /// Preset matching Qwen3-8B (36 layers, 8 KV heads, head_dim 128, BF16).
    pub const fn qwen3_8b(num_blocks: usize, block_size_tokens: usize) -> Self {
        Self {
            block_size_tokens,
            num_blocks,
            num_layers: 36,
            num_kv_heads: 8,
            head_dim: 128,
            dtype_bytes: 2,
        }
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MemoryError {
    #[error("out of KV-cache blocks: requested {requested}, available {available}")]
    OutOfBlocks { requested: usize, available: usize },
    #[error("invalid block id {0:?}")]
    InvalidBlock(BlockId),
    #[error("double free attempted on block {0:?}")]
    DoubleFree(BlockId),
    #[error("cannot free pinned block {0:?} (pin_count={1})")]
    PinnedBlock(BlockId, u32),
    #[error("allocation failed: {0}")]
    AllocationFailed(String),
}

/// Snapshot of current block pool occupancy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PoolStats {
    pub total_blocks: usize,
    pub free_blocks: usize,
    pub used_blocks: usize,
    pub shared_blocks: usize,
    pub pinned_blocks: usize,
    pub utilization: f64,
    pub bytes_used: usize,
    pub bytes_total: usize,
}

/// Preallocated O(1) reference-counted KV-cache block pool.
///
/// All metadata arrays (`free_stack`, `ref_counts`, `pin_counts`) are sized upfront at
/// construction so `allocate`, `free`, `inc_ref`, and `dec_ref` perform zero heap allocations.
pub struct BlockPool {
    config: BlockConfig,
    free_stack: Vec<u32>,
    ref_counts: Vec<u32>,
    pin_counts: Vec<u32>,
    high_watermark: f64,
    used_blocks: usize,
    shared_blocks: usize,
    pinned_blocks: usize,
}

impl BlockPool {
    /// Creates a new preallocated `BlockPool` with `high_watermark` in `(0.0, 1.0]`.
    pub fn new(config: BlockConfig, high_watermark: f64) -> Self {
        let n = config.num_blocks;
        // Push in reverse so BlockId(0) pops first for deterministic sequential tests.
        let free_stack = (0..n as u32).rev().collect();
        Self {
            config,
            free_stack,
            ref_counts: vec![0; n],
            pin_counts: vec![0; n],
            high_watermark: high_watermark.clamp(0.1, 1.0),
            used_blocks: 0,
            shared_blocks: 0,
            pinned_blocks: 0,
        }
    }

    #[inline]
    pub const fn config(&self) -> BlockConfig {
        self.config
    }

    #[inline]
    pub fn free_blocks(&self) -> usize {
        self.free_stack.len()
    }

    #[inline]
    pub const fn total_blocks(&self) -> usize {
        self.config.num_blocks
    }

    #[inline]
    pub const fn used_blocks(&self) -> usize {
        self.used_blocks
    }

    #[inline]
    pub fn utilization(&self) -> f64 {
        if self.config.num_blocks == 0 {
            return 1.0;
        }
        self.used_blocks as f64 / self.config.num_blocks as f64
    }

    #[inline]
    pub fn is_high_watermark(&self) -> bool {
        self.utilization() >= self.high_watermark
    }

    /// Allocates one block in O(1) with `ref_count = 1` and zero heap allocation.
    #[inline]
    pub fn allocate(&mut self) -> Result<BlockId, MemoryError> {
        let raw = self.free_stack.pop().ok_or(MemoryError::OutOfBlocks {
            requested: 1,
            available: 0,
        })?;
        let idx = raw as usize;
        debug_assert_eq!(self.ref_counts[idx], 0);
        self.ref_counts[idx] = 1;
        self.used_blocks += 1;
        Ok(BlockId(raw))
    }

    /// Allocates `count` blocks into `out` without allocating if `out` has capacity.
    pub fn allocate_into(&mut self, count: usize, out: &mut Vec<BlockId>) -> Result<(), MemoryError> {
        if self.free_stack.len() < count {
            return Err(MemoryError::OutOfBlocks {
                requested: count,
                available: self.free_stack.len(),
            });
        }
        for _ in 0..count {
            let id = self.allocate()?;
            out.push(id);
        }
        Ok(())
    }

    /// Allocates `count` blocks and returns them in a `Vec`.
    pub fn allocate_many(&mut self, count: usize) -> Result<Vec<BlockId>, MemoryError> {
        let mut out = Vec::with_capacity(count);
        self.allocate_into(count, &mut out)?;
        Ok(out)
    }

    /// Increments the reference count for a shared KV block (e.g. forked agent branches).
    #[inline]
    pub fn inc_ref(&mut self, id: BlockId) -> Result<u32, MemoryError> {
        let idx = id.index();
        let rc = self
            .ref_counts
            .get_mut(idx)
            .ok_or(MemoryError::InvalidBlock(id))?;
        if *rc == 0 {
            return Err(MemoryError::InvalidBlock(id));
        }
        if *rc == 1 {
            self.shared_blocks += 1;
        }
        *rc += 1;
        Ok(*rc)
    }

    /// Decrements the reference count and returns the block to the free list when it hits 0.
    ///
    /// Returns `Ok(true)` if the block was physically freed, `Ok(false)` if still referenced.
    #[inline]
    pub fn dec_ref(&mut self, id: BlockId) -> Result<bool, MemoryError> {
        let idx = id.index();
        let rc = *self
            .ref_counts
            .get(idx)
            .ok_or(MemoryError::InvalidBlock(id))?;
        if rc == 0 {
            return Err(MemoryError::DoubleFree(id));
        }
        if rc == 1 {
            if self.pin_counts[idx] > 0 {
                return Err(MemoryError::PinnedBlock(id, self.pin_counts[idx]));
            }
            self.ref_counts[idx] = 0;
            self.used_blocks -= 1;
            self.free_stack.push(id.0);
            return Ok(true);
        }
        if rc == 2 {
            self.shared_blocks -= 1;
        }
        self.ref_counts[idx] = rc - 1;
        Ok(false)
    }

    /// Alias for `dec_ref` when releasing a caller's handle to a block.
    #[inline]
    pub fn free(&mut self, id: BlockId) -> Result<bool, MemoryError> {
        self.dec_ref(id)
    }

    /// Pins a block so eviction/free cannot reclaim it until unpinned.
    #[inline]
    pub fn pin(&mut self, id: BlockId) -> Result<u32, MemoryError> {
        let idx = id.index();
        if idx >= self.ref_counts.len() || self.ref_counts[idx] == 0 {
            return Err(MemoryError::InvalidBlock(id));
        }
        if self.pin_counts[idx] == 0 {
            self.pinned_blocks += 1;
        }
        self.pin_counts[idx] += 1;
        Ok(self.pin_counts[idx])
    }

    /// Decrements the pin count on a block.
    #[inline]
    pub fn unpin(&mut self, id: BlockId) -> Result<u32, MemoryError> {
        let idx = id.index();
        let pc = self
            .pin_counts
            .get_mut(idx)
            .ok_or(MemoryError::InvalidBlock(id))?;
        if *pc == 0 {
            return Ok(0);
        }
        *pc -= 1;
        if *pc == 0 {
            self.pinned_blocks -= 1;
        }
        Ok(*pc)
    }

    #[inline]
    pub fn ref_count(&self, id: BlockId) -> Option<u32> {
        self.ref_counts.get(id.index()).copied()
    }

    #[inline]
    pub fn pin_count(&self, id: BlockId) -> Option<u32> {
        self.pin_counts.get(id.index()).copied()
    }

    pub fn stats(&self) -> PoolStats {
        let bytes_per_block = self.config.bytes_per_block();
        PoolStats {
            total_blocks: self.config.num_blocks,
            free_blocks: self.free_blocks(),
            used_blocks: self.used_blocks,
            shared_blocks: self.shared_blocks,
            pinned_blocks: self.pinned_blocks,
            utilization: self.utilization(),
            bytes_used: self.used_blocks * bytes_per_block,
            bytes_total: self.config.total_bytes(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg(num_blocks: usize) -> BlockConfig {
        BlockConfig {
            block_size_tokens: 16,
            num_blocks,
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 64,
            dtype_bytes: 2,
        }
    }

    #[test]
    fn alloc_free_and_exhaustion() {
        let mut pool = BlockPool::new(test_cfg(3), 0.8);
        let b0 = pool.allocate().unwrap();
        let b1 = pool.allocate().unwrap();
        let b2 = pool.allocate().unwrap();
        assert_eq!(b0, BlockId(0));
        assert_eq!(b1, BlockId(1));
        assert_eq!(b2, BlockId(2));
        assert!(pool.is_high_watermark());
        assert!(matches!(
            pool.allocate(),
            Err(MemoryError::OutOfBlocks {
                requested: 1,
                available: 0
            })
        ));

        assert!(pool.free(b1).unwrap());
        assert_eq!(pool.free_blocks(), 1);
        assert!(matches!(pool.free(b1), Err(MemoryError::DoubleFree(_))));

        let reused = pool.allocate().unwrap();
        assert_eq!(reused, b1);
    }

    #[test]
    fn refcount_and_pin_safety() {
        let mut pool = BlockPool::new(test_cfg(4), 0.9);
        let b = pool.allocate().unwrap();
        assert_eq!(pool.inc_ref(b).unwrap(), 2);
        assert_eq!(pool.stats().shared_blocks, 1);

        assert!(!pool.dec_ref(b).unwrap());
        assert_eq!(pool.ref_count(b), Some(1));
        assert_eq!(pool.stats().shared_blocks, 0);

        pool.pin(b).unwrap();
        assert!(matches!(pool.dec_ref(b), Err(MemoryError::PinnedBlock(_, 1))));
        pool.unpin(b).unwrap();
        assert!(pool.dec_ref(b).unwrap());
        assert_eq!(pool.used_blocks(), 0);
    }

    #[test]
    fn allocate_many_is_atomic_on_shortage() {
        let mut pool = BlockPool::new(test_cfg(2), 0.9);
        assert!(matches!(
            pool.allocate_many(3),
            Err(MemoryError::OutOfBlocks {
                requested: 3,
                available: 2
            })
        ));
        assert_eq!(pool.free_blocks(), 2);
    }
}
