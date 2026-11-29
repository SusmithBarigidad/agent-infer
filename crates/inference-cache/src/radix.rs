use std::cmp::Reverse;
use std::collections::BinaryHeap;

use inference_memory::{BlockId, BlockPool, MemoryError};
use rustc_hash::{FxHashMap, FxHashSet};
use thiserror::Error;

use crate::namespace::CacheNamespaceKey;

#[derive(Debug, Error)]
pub enum CacheError {
    #[error("memory pool error: {0}")]
    Memory(#[from] MemoryError),
    #[error("invalid radix node handle {0}")]
    InvalidHandle(u64),
    #[error("block list length mismatch: {tokens} tokens require {expected_blocks} blocks, got {actual_blocks}")]
    BlockLengthMismatch {
        tokens: usize,
        expected_blocks: usize,
        actual_blocks: usize,
    },
}

/// Opaque handle referencing a cached terminal node in `RadixCache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RadixNodeHandle {
    pub id: u64,
}

/// Result of a prefix match query against `RadixCache`.
#[derive(Debug, Clone)]
pub struct PrefixMatch {
    pub matched_tokens: usize,
    pub block_ids: Vec<BlockId>,
    pub last_node: Option<RadixNodeHandle>,
}

/// Contiguous arena node indexed by `usize` (`NodeIdx`), avoiding pointer chasing and SipHash.
struct RadixNode {
    alive: bool,
    parent: Option<usize>,
    tokens: Vec<u32>,
    blocks: Vec<BlockId>,
    children: FxHashMap<u32, usize>,
    lock_ref: u32,
    last_access_tick: u64,
    retention_bonus: u64,
    hit_count: u64,
}

impl RadixNode {
    #[inline]
    fn effective_priority(&self) -> u64 {
        self.last_access_tick.saturating_add(self.retention_bonus)
    }
}

/// Block-aligned compressed RadixAttention prefix cache backed by a contiguous `Vec` arena,
/// `FxHashMap` edges, parent backpointers for O(depth) pin/unpin, and O(1)-tracked evictable leaves.
pub struct RadixCache {
    block_size: usize,
    nodes: Vec<RadixNode>,
    free_slots: Vec<usize>,
    roots: FxHashMap<CacheNamespaceKey, usize>,
    evictable_leaves: FxHashSet<usize>,
    tick: u64,
    cached_tokens_total: usize,
}

impl RadixCache {
    pub fn new(block_size: usize) -> Self {
        assert!(block_size > 0, "block_size must be positive");
        Self {
            block_size,
            nodes: Vec::with_capacity(256),
            free_slots: Vec::new(),
            roots: FxHashMap::default(),
            evictable_leaves: FxHashSet::default(),
            tick: 0,
            cached_tokens_total: 0,
        }
    }

    #[inline]
    pub const fn block_size(&self) -> usize {
        self.block_size
    }

    #[inline]
    pub fn cached_tokens_total(&self) -> usize {
        self.cached_tokens_total
    }

    #[inline]
    fn align_len(&self, len: usize) -> usize {
        (len / self.block_size) * self.block_size
    }

    fn alloc_node(
        &mut self,
        parent: Option<usize>,
        tokens: Vec<u32>,
        blocks: Vec<BlockId>,
        lock_ref: u32,
        retention_bonus: u64,
    ) -> usize {
        let node = RadixNode {
            alive: true,
            parent,
            tokens,
            blocks,
            children: FxHashMap::default(),
            lock_ref,
            last_access_tick: self.tick,
            retention_bonus,
            hit_count: 0,
        };
        if let Some(slot) = self.free_slots.pop() {
            self.nodes[slot] = node;
            slot
        } else {
            let idx = self.nodes.len();
            self.nodes.push(node);
            idx
        }
    }

    fn get_or_create_root(&mut self, ns: &CacheNamespaceKey) -> usize {
        if let Some(&idx) = self.roots.get(ns) {
            return idx;
        }
        let root_idx = self.alloc_node(None, Vec::new(), Vec::new(), 1, 0);
        self.roots.insert(ns.clone(), root_idx);
        root_idx
    }

    #[inline]
    fn update_leaf_status(&mut self, idx: usize) {
        let n = &self.nodes[idx];
        if n.alive && n.parent.is_some() && n.children.is_empty() && n.lock_ref == 0 && !n.blocks.is_empty() {
            self.evictable_leaves.insert(idx);
        } else {
            self.evictable_leaves.remove(&idx);
        }
    }

    /// Splits `child_idx` at `split_tokens` (already block-aligned), inserting a new suffix node.
    fn split_node(&mut self, child_idx: usize, split_tokens: usize) {
        let split_blocks = split_tokens / self.block_size;
        let suffix_tokens = self.nodes[child_idx].tokens.split_off(split_tokens);
        let suffix_blocks = self.nodes[child_idx].blocks.split_off(split_blocks);
        let suffix_first = suffix_tokens[0];
        let lock_ref = self.nodes[child_idx].lock_ref;
        let last_access_tick = self.nodes[child_idx].last_access_tick;
        let retention_bonus = self.nodes[child_idx].retention_bonus;
        let old_children = std::mem::take(&mut self.nodes[child_idx].children);

        let suffix_idx = self.alloc_node(
            Some(child_idx),
            suffix_tokens,
            suffix_blocks,
            lock_ref,
            retention_bonus,
        );
        self.nodes[suffix_idx].last_access_tick = last_access_tick;
        self.nodes[suffix_idx].children = old_children;
        // Re-parent moved children to point to `suffix_idx`.
        let child_ids: Vec<usize> = self.nodes[suffix_idx].children.values().copied().collect();
        for cid in child_ids {
            self.nodes[cid].parent = Some(suffix_idx);
        }

        self.nodes[child_idx].children.insert(suffix_first, suffix_idx);
        self.evictable_leaves.remove(&child_idx);
        self.update_leaf_status(suffix_idx);
    }

    /// Finds the longest cached block-aligned prefix in `ns` for `tokens`.
    pub fn match_prefix(
        &mut self,
        ns: &CacheNamespaceKey,
        tokens: &[u32],
        pool: &mut BlockPool,
    ) -> Result<PrefixMatch, CacheError> {
        self.tick += 1;
        let tick = self.tick;
        let aligned = self.align_len(tokens.len());
        if aligned == 0 {
            return Ok(PrefixMatch {
                matched_tokens: 0,
                block_ids: Vec::new(),
                last_node: None,
            });
        }
        let Some(&root_idx) = self.roots.get(ns) else {
            return Ok(PrefixMatch {
                matched_tokens: 0,
                block_ids: Vec::new(),
                last_node: None,
            });
        };

        let mut curr_idx = root_idx;
        let mut idx = 0usize;
        let mut matched_blocks = Vec::new();
        let mut last_idx = curr_idx;

        while idx < aligned {
            let first = tokens[idx];
            let Some(&child_idx) = self.nodes[curr_idx].children.get(&first) else {
                break;
            };
            let common = common_prefix_len(&self.nodes[child_idx].tokens, &tokens[idx..aligned]);
            let common_aligned = (common / self.block_size) * self.block_size;
            if common_aligned == 0 {
                break;
            }
            if common_aligned < self.nodes[child_idx].tokens.len() {
                self.split_node(child_idx, common_aligned);
            }

            let child = &mut self.nodes[child_idx];
            child.last_access_tick = tick;
            child.hit_count += 1;
            for &blk in &child.blocks {
                pool.inc_ref(blk)?;
                matched_blocks.push(blk);
            }
            idx += child.tokens.len();
            last_idx = child_idx;
            curr_idx = child_idx;
        }

        Ok(PrefixMatch {
            matched_tokens: idx,
            block_ids: matched_blocks,
            last_node: if idx > 0 {
                Some(RadixNodeHandle {
                    id: last_idx as u64,
                })
            } else {
                None
            },
        })
    }

    /// Inserts a block-aligned prefix and its KV blocks into `ns`, sharing existing prefixes.
    pub fn insert_prefix(
        &mut self,
        ns: &CacheNamespaceKey,
        tokens: &[u32],
        blocks: &[BlockId],
        pool: &mut BlockPool,
        retention_bonus: u64,
    ) -> Result<Option<RadixNodeHandle>, CacheError> {
        self.tick += 1;
        let tick = self.tick;
        let aligned = self.align_len(tokens.len());
        if aligned == 0 {
            return Ok(None);
        }
        let expected_blocks = aligned / self.block_size;
        if blocks.len() < expected_blocks {
            return Err(CacheError::BlockLengthMismatch {
                tokens: aligned,
                expected_blocks,
                actual_blocks: blocks.len(),
            });
        }

        let mut curr_idx = self.get_or_create_root(ns);
        let mut idx = 0usize;
        let mut blk_idx = 0usize;
        let mut added_tokens = 0usize;
        let mut terminal_idx = curr_idx;

        while idx < aligned {
            let first = tokens[idx];
            let Some(&child_idx) = self.nodes[curr_idx].children.get(&first) else {
                let leaf_tokens = tokens[idx..aligned].to_vec();
                let leaf_blocks = blocks[blk_idx..expected_blocks].to_vec();
                for &blk in &leaf_blocks {
                    pool.inc_ref(blk)?;
                }
                added_tokens += leaf_tokens.len();
                let leaf_idx = self.alloc_node(
                    Some(curr_idx),
                    leaf_tokens,
                    leaf_blocks,
                    0,
                    retention_bonus,
                );
                self.nodes[curr_idx].children.insert(first, leaf_idx);
                self.evictable_leaves.remove(&curr_idx);
                self.update_leaf_status(leaf_idx);
                terminal_idx = leaf_idx;
                break;
            };

            let common = common_prefix_len(&self.nodes[child_idx].tokens, &tokens[idx..aligned]);
            let common_aligned = (common / self.block_size) * self.block_size;
            if common_aligned == 0 {
                break;
            }
            if common_aligned < self.nodes[child_idx].tokens.len() {
                self.split_node(child_idx, common_aligned);
            }

            let child = &mut self.nodes[child_idx];
            child.last_access_tick = tick;
            child.retention_bonus = child.retention_bonus.max(retention_bonus);
            let step_blocks = child.tokens.len() / self.block_size;
            idx += child.tokens.len();
            blk_idx += step_blocks;
            terminal_idx = child_idx;
            curr_idx = child_idx;
        }

        self.cached_tokens_total += added_tokens;
        Ok(Some(RadixNodeHandle {
            id: terminal_idx as u64,
        }))
    }

    /// Boosts retention priority along the root-to-node path in O(depth).
    pub fn mark_predictive_retention(&mut self, handle: RadixNodeHandle, bonus: u64) -> bool {
        let mut cur = handle.id as usize;
        if cur >= self.nodes.len() || !self.nodes[cur].alive {
            return false;
        }
        while let Some(parent) = self.nodes[cur].parent {
            self.nodes[cur].retention_bonus = self.nodes[cur].retention_bonus.max(bonus);
            cur = parent;
        }
        true
    }

    /// Pins a branch along its ancestor chain in O(depth).
    pub fn pin_branch(&mut self, handle: RadixNodeHandle) -> bool {
        let mut cur = handle.id as usize;
        if cur >= self.nodes.len() || !self.nodes[cur].alive {
            return false;
        }
        while self.nodes[cur].parent.is_some() {
            self.nodes[cur].lock_ref = self.nodes[cur].lock_ref.saturating_add(1);
            self.evictable_leaves.remove(&cur);
            cur = self.nodes[cur].parent.unwrap();
        }
        true
    }

    /// Unpins a branch along its ancestor chain in O(depth).
    pub fn unpin_branch(&mut self, handle: RadixNodeHandle) -> bool {
        let mut cur = handle.id as usize;
        if cur >= self.nodes.len() || !self.nodes[cur].alive {
            return false;
        }
        while self.nodes[cur].parent.is_some() {
            self.nodes[cur].lock_ref = self.nodes[cur].lock_ref.saturating_sub(1);
            self.update_leaf_status(cur);
            cur = self.nodes[cur].parent.unwrap();
        }
        true
    }

    /// Evicts up to `target_blocks` physical blocks from O(1)-tracked `evictable_leaves`.
    pub fn evict_blocks(
        &mut self,
        target_blocks: usize,
        pool: &mut BlockPool,
    ) -> Result<usize, CacheError> {
        if target_blocks == 0 || self.evictable_leaves.is_empty() {
            return Ok(0);
        }
        let mut heap: BinaryHeap<Reverse<(u64, usize)>> = self
            .evictable_leaves
            .iter()
            .map(|&idx| Reverse((self.nodes[idx].effective_priority(), idx)))
            .collect();

        let mut evicted_blocks = 0usize;
        while evicted_blocks < target_blocks {
            let Some(Reverse((_, leaf_idx))) = heap.pop() else {
                break;
            };
            if !self.nodes[leaf_idx].alive
                || !self.nodes[leaf_idx].children.is_empty()
                || self.nodes[leaf_idx].lock_ref > 0
            {
                continue;
            }
            self.evictable_leaves.remove(&leaf_idx);

            let first_tok = self.nodes[leaf_idx].tokens[0];
            let parent_opt = self.nodes[leaf_idx].parent;
            let removed_tokens = self.nodes[leaf_idx].tokens.len();
            let blocks = std::mem::take(&mut self.nodes[leaf_idx].blocks);
            let blks_len = blocks.len();
            for blk in blocks {
                pool.dec_ref(blk)?;
            }
            self.nodes[leaf_idx].alive = false;
            self.nodes[leaf_idx].tokens.clear();
            self.free_slots.push(leaf_idx);

            self.cached_tokens_total = self.cached_tokens_total.saturating_sub(removed_tokens);
            evicted_blocks += blks_len;

            if let Some(p_idx) = parent_opt {
                self.nodes[p_idx].children.remove(&first_tok);
                self.update_leaf_status(p_idx);
                if self.evictable_leaves.contains(&p_idx) {
                    heap.push(Reverse((self.nodes[p_idx].effective_priority(), p_idx)));
                }
            }
        }
        Ok(evicted_blocks)
    }
}

#[inline]
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    let len = a.len().min(b.len());
    let mut i = 0;
    while i < len && a[i] == b[i] {
        i += 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KvDtype;
    use inference_memory::BlockConfig;

    fn make_pool(num_blocks: usize, block_size: usize) -> BlockPool {
        BlockPool::new(BlockConfig::qwen3_0_6b(num_blocks, block_size), 0.9)
    }

    #[test]
    fn namespace_isolation_prevents_cross_tenant_or_model_sharing() {
        let mut pool = make_pool(32, 4);
        let mut cache = RadixCache::new(4);
        let tokens: Vec<u32> = (10..26).collect();
        let blocks = pool.allocate_many(4).unwrap();

        let ns_a = CacheNamespaceKey::new("qwen3-4b", "tenant-a", None, 123, KvDtype::Bf16);
        let ns_b = CacheNamespaceKey::new("qwen3-4b", "tenant-b", None, 123, KvDtype::Bf16);
        let ns_model2 = CacheNamespaceKey::new("qwen3-8b", "tenant-a", None, 123, KvDtype::Bf16);
        let ns_lora = CacheNamespaceKey::new(
            "qwen3-4b",
            "tenant-a",
            Some("lora-sql".to_string()),
            123,
            KvDtype::Bf16,
        );
        let ns_rope = CacheNamespaceKey::new("qwen3-4b", "tenant-a", None, 999, KvDtype::Bf16);

        cache.insert_prefix(&ns_a, &tokens, &blocks, &mut pool, 0).unwrap();

        assert_eq!(cache.match_prefix(&ns_a, &tokens, &mut pool).unwrap().matched_tokens, 16);
        assert_eq!(cache.match_prefix(&ns_b, &tokens, &mut pool).unwrap().matched_tokens, 0);
        assert_eq!(cache.match_prefix(&ns_model2, &tokens, &mut pool).unwrap().matched_tokens, 0);
        assert_eq!(cache.match_prefix(&ns_lora, &tokens, &mut pool).unwrap().matched_tokens, 0);
        assert_eq!(cache.match_prefix(&ns_rope, &tokens, &mut pool).unwrap().matched_tokens, 0);
    }

    #[test]
    fn branch_split_and_predictive_retention_eviction() {
        let mut pool = make_pool(32, 4);
        let mut cache = RadixCache::new(4);
        let ns = CacheNamespaceKey::default_for_model("qwen3-4b");

        let seq1: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 100, 101, 102, 103];
        let seq2: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 200, 201, 202, 203];

        let b1 = pool.allocate_many(3).unwrap();
        let _h1 = cache.insert_prefix(&ns, &seq1, &b1, &mut pool, 10_000).unwrap().unwrap();
        for b in b1 {
            pool.dec_ref(b).unwrap();
        }

        let m = cache.match_prefix(&ns, &seq2, &mut pool).unwrap();
        assert_eq!(m.matched_tokens, 8);
        let mut b2 = m.block_ids;
        b2.push(pool.allocate().unwrap());
        cache.insert_prefix(&ns, &seq2, &b2, &mut pool, 0).unwrap();
        for b in b2 {
            pool.dec_ref(b).unwrap();
        }

        let evicted = cache.evict_blocks(1, &mut pool).unwrap();
        assert_eq!(evicted, 1);

        let check1 = cache.match_prefix(&ns, &seq1, &mut pool).unwrap();
        assert_eq!(check1.matched_tokens, 12);
        let check2 = cache.match_prefix(&ns, &seq2, &mut pool).unwrap();
        assert_eq!(check2.matched_tokens, 8);
    }
}
