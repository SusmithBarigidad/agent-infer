use inference_memory::{BlockId, BlockPool, MemoryError};

/// Per-sequence mapping from logical token positions to physical KV `BlockId`s.
///
/// Supports O(1) prefix attachment, reference-counted shared branch blocks, and
/// Copy-on-Write (CoW) when appending tokens to a shared partial trailing block.
#[derive(Debug, Clone)]
pub struct PagedBlockTable {
    block_size: usize,
    blocks: Vec<BlockId>,
    /// Number of logical tokens whose KV values are materialized in `blocks`.
    cached_tokens: usize,
}

impl PagedBlockTable {
    pub fn new(block_size: usize) -> Self {
        assert!(block_size > 0, "block_size must be positive");
        Self {
            block_size,
            blocks: Vec::new(),
            cached_tokens: 0,
        }
    }

    /// Attaches a sequence of already-allocated (and ref-incremented) prefix blocks.
    pub fn from_prefix(block_size: usize, prefix_blocks: Vec<BlockId>, prefix_tokens: usize) -> Self {
        Self {
            block_size,
            blocks: prefix_blocks,
            cached_tokens: prefix_tokens,
        }
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    #[inline]
    pub fn blocks(&self) -> &[BlockId] {
        &self.blocks
    }

    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    #[inline]
    pub fn cached_tokens(&self) -> usize {
        self.cached_tokens
    }

    /// Ensures physical blocks exist for `target_tokens` total tokens.
    ///
    /// If the trailing existing block is shared (`ref_count > 1`) and partially filled,
    /// performs Copy-on-Write by allocating a fresh block and decrementing the old reference
    /// so sibling agent branches remain uncorrupted.
    pub fn ensure_capacity(
        &mut self,
        target_tokens: usize,
        pool: &mut BlockPool,
    ) -> Result<usize, MemoryError> {
        let mut newly_allocated = 0;

        // Copy-on-Write guard for a shared partial tail block before writing new tokens into it.
        if target_tokens > self.cached_tokens && !self.blocks.is_empty() {
            let tail_offset = self.cached_tokens % self.block_size;
            if tail_offset != 0 {
                let last_idx = self.blocks.len() - 1;
                let last_block = self.blocks[last_idx];
                if pool.ref_count(last_block).unwrap_or(0) > 1 {
                    let cow_block = pool.allocate()?;
                    pool.dec_ref(last_block)?;
                    self.blocks[last_idx] = cow_block;
                    newly_allocated += 1;
                }
            }
        }

        let needed_blocks = target_tokens.div_ceil(self.block_size);
        while self.blocks.len() < needed_blocks {
            let blk = pool.allocate()?;
            self.blocks.push(blk);
            newly_allocated += 1;
        }
        self.cached_tokens = target_tokens;
        Ok(newly_allocated)
    }

    /// Releases all physical blocks held by this table back to `pool`.
    pub fn release_all(&mut self, pool: &mut BlockPool) -> Result<(), MemoryError> {
        for blk in self.blocks.drain(..) {
            pool.dec_ref(blk)?;
        }
        self.cached_tokens = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_memory::BlockConfig;

    #[test]
    fn cow_protects_shared_partial_tail_block() {
        let cfg = BlockConfig::qwen3_0_6b(16, 16);
        let mut pool = BlockPool::new(cfg, 0.9);
        let shared = pool.allocate().unwrap();
        pool.inc_ref(shared).unwrap();

        let mut branch_a = PagedBlockTable::from_prefix(16, vec![shared], 10);
        let mut branch_b = PagedBlockTable::from_prefix(16, vec![shared], 10);

        branch_a.ensure_capacity(14, &mut pool).unwrap();
        assert_ne!(branch_a.blocks()[0], branch_b.blocks()[0]);
        assert_eq!(pool.ref_count(shared), Some(1));

        branch_a.release_all(&mut pool).unwrap();
        branch_b.release_all(&mut pool).unwrap();
        assert_eq!(pool.used_blocks(), 0);
    }
}
