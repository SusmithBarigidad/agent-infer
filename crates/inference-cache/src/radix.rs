use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::hash::{Hash, Hasher};

use inference_memory::{BlockId, BlockPool, MemoryError};
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};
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

/// Edge bucket keyed by full `block_size`-token hash with exact slice verification on lookup.
#[derive(Debug, Clone)]
enum ChildSlot {
    Single(usize),
    Bucket(Vec<usize>),
}

/// Contiguous arena node indexed by `usize` (`NodeIdx`), avoiding pointer chasing and SipHash.
struct RadixNode {
    alive: bool,
    parent: Option<usize>,
    tokens: Vec<u32>,
    blocks: Vec<BlockId>,
    children: FxHashMap<u64, ChildSlot>,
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
/// collision-safe full-block-hashed `FxHashMap` edges, parent backpointers for O(depth) pin/unpin,
/// and O(1)-tracked evictable leaves.
pub struct RadixCache {
    block_size: usize,
    nodes: Vec<RadixNode>,
    free_slots: Vec<usize>,
    roots: FxHashMap<CacheNamespaceKey, usize>,
    evictable_leaves: FxHashSet<usize>,
    tick: u64,
    cached_tokens_total: usize,
    block_hash_fn: fn(&[u32]) -> u64,
}

#[inline]
fn default_hash_block(block: &[u32]) -> u64 {
    let mut h = FxHasher::default();
    block.hash(&mut h);
    h.finish()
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
            block_hash_fn: default_hash_block,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_custom_hasher(block_size: usize, block_hash_fn: fn(&[u32]) -> u64) -> Self {
        let mut cache = Self::new(block_size);
        cache.block_hash_fn = block_hash_fn;
        cache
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

    #[inline]
    fn hash_first_block(&self, block: &[u32]) -> u64 {
        debug_assert!(block.len() >= self.block_size);
        (self.block_hash_fn)(&block[..self.block_size])
    }

    fn find_child(&self, parent_idx: usize, block: &[u32]) -> Option<(u64, usize)> {
        let target = &block[..self.block_size];
        let key = (self.block_hash_fn)(target);
        let slot = self.nodes[parent_idx].children.get(&key)?;
        match slot {
            ChildSlot::Single(cid) => {
                if self.nodes[*cid].tokens[..self.block_size] == *target {
                    Some((key, *cid))
                } else {
                    None
                }
            }
            ChildSlot::Bucket(cids) => cids.iter().find_map(|&cid| {
                if self.nodes[cid].tokens[..self.block_size] == *target {
                    Some((key, cid))
                } else {
                    None
                }
            }),
        }
    }

    fn insert_child_edge(&mut self, parent_idx: usize, key: u64, child_idx: usize) {
        use std::collections::hash_map::Entry;
        match self.nodes[parent_idx].children.entry(key) {
            Entry::Vacant(v) => {
                v.insert(ChildSlot::Single(child_idx));
            }
            Entry::Occupied(mut o) => match o.get_mut() {
                ChildSlot::Single(existing) => {
                    let prev = *existing;
                    *o.get_mut() = ChildSlot::Bucket(vec![prev, child_idx]);
                }
                ChildSlot::Bucket(vec) => {
                    if !vec.contains(&child_idx) {
                        vec.push(child_idx);
                    }
                }
            },
        }
    }

    fn remove_child_edge(&mut self, parent_idx: usize, key: u64, child_idx: usize) {
        let mut drop_entry = false;
        let mut collapse_to: Option<usize> = None;
        if let Some(slot) = self.nodes[parent_idx].children.get_mut(&key) {
            match slot {
                ChildSlot::Single(cid) => {
                    if *cid == child_idx {
                        drop_entry = true;
                    }
                }
                ChildSlot::Bucket(vec) => {
                    vec.retain(|&id| id != child_idx);
                    if vec.is_empty() {
                        drop_entry = true;
                    } else if vec.len() == 1 {
                        collapse_to = Some(vec[0]);
                    }
                }
            }
        }
        if drop_entry {
            self.nodes[parent_idx].children.remove(&key);
        } else if let Some(remaining) = collapse_to {
            self.nodes[parent_idx]
                .children
                .insert(key, ChildSlot::Single(remaining));
        }
    }

    fn replace_child_edge(
        &mut self,
        parent_idx: usize,
        key: u64,
        old_child_idx: usize,
        new_child_idx: usize,
    ) {
        if let Some(slot) = self.nodes[parent_idx].children.get_mut(&key) {
            match slot {
                ChildSlot::Single(cid) => {
                    if *cid == old_child_idx {
                        *cid = new_child_idx;
                    }
                }
                ChildSlot::Bucket(vec) => {
                    for cid in vec.iter_mut() {
                        if *cid == old_child_idx {
                            *cid = new_child_idx;
                            break;
                        }
                    }
                }
            }
        }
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
        if n.alive
            && n.parent.is_some()
            && n.children.is_empty()
            && n.lock_ref == 0
            && !n.blocks.is_empty()
        {
            self.evictable_leaves.insert(idx);
        } else {
            self.evictable_leaves.remove(&idx);
        }
    }

    /// Splits `child_idx` at `split_tokens` (already block-aligned) by inserting a new
    /// `prefix_idx` between `parent_idx` and `child_idx`.
    ///
    /// Keeping `child_idx` as the suffix node preserves all existing `RadixNodeHandle` IDs
    /// pointing to `child_idx` or its descendants and preserves pin/unpin invariants cleanly.
    fn split_node(
        &mut self,
        parent_idx: usize,
        first_block_key: u64,
        child_idx: usize,
        split_tokens: usize,
    ) -> usize {
        let split_blocks = split_tokens / self.block_size;
        let prefix_tokens: Vec<u32> = self.nodes[child_idx].tokens.drain(..split_tokens).collect();
        let prefix_blocks: Vec<BlockId> =
            self.nodes[child_idx].blocks.drain(..split_blocks).collect();
        let lock_ref = self.nodes[child_idx].lock_ref;
        let last_access_tick = self.nodes[child_idx].last_access_tick;
        let retention_bonus = self.nodes[child_idx].retention_bonus;
        let hit_count = self.nodes[child_idx].hit_count;

        let prefix_idx = self.alloc_node(
            Some(parent_idx),
            prefix_tokens,
            prefix_blocks,
            lock_ref,
            retention_bonus,
        );
        self.nodes[prefix_idx].last_access_tick = last_access_tick;
        self.nodes[prefix_idx].hit_count = hit_count;

        self.nodes[child_idx].parent = Some(prefix_idx);
        let suffix_key = self.hash_first_block(&self.nodes[child_idx].tokens);
        self.insert_child_edge(prefix_idx, suffix_key, child_idx);
        self.replace_child_edge(parent_idx, first_block_key, child_idx, prefix_idx);

        self.evictable_leaves.remove(&prefix_idx);
        self.update_leaf_status(child_idx);
        prefix_idx
    }

    /// Read-only probe returning the cached block-aligned prefix length for `tokens` in `ns`
    /// without modifying LRU ticks, pin states, or block reference counts.
    pub fn peek_prefix_len(&self, ns: &CacheNamespaceKey, tokens: &[u32]) -> usize {
        let aligned = self.align_len(tokens.len());
        if aligned == 0 {
            return 0;
        }
        let Some(&root_idx) = self.roots.get(ns) else {
            return 0;
        };
        let mut curr_idx = root_idx;
        let mut idx = 0usize;
        while idx < aligned {
            let Some((_, child_idx)) = self.find_child(curr_idx, &tokens[idx..aligned]) else {
                break;
            };
            let node_tokens = &self.nodes[child_idx].tokens;
            let common = common_prefix_len(node_tokens, &tokens[idx..aligned]);
            let common_aligned = (common / self.block_size) * self.block_size;
            if common_aligned == 0 {
                break;
            }
            idx += common_aligned;
            if common_aligned < node_tokens.len() {
                break;
            }
            curr_idx = child_idx;
        }
        idx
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
            let Some((first_key, raw_child_idx)) = self.find_child(curr_idx, &tokens[idx..aligned])
            else {
                break;
            };
            let common =
                common_prefix_len(&self.nodes[raw_child_idx].tokens, &tokens[idx..aligned]);
            let common_aligned = (common / self.block_size) * self.block_size;
            if common_aligned == 0 {
                break;
            }
            let node_idx = if common_aligned < self.nodes[raw_child_idx].tokens.len() {
                self.split_node(curr_idx, first_key, raw_child_idx, common_aligned)
            } else {
                raw_child_idx
            };

            let child = &mut self.nodes[node_idx];
            child.last_access_tick = tick;
            child.hit_count += 1;
            for &blk in &child.blocks {
                pool.inc_ref(blk)?;
                matched_blocks.push(blk);
            }
            idx += child.tokens.len();
            last_idx = node_idx;
            curr_idx = node_idx;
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
            let Some((first_key, raw_child_idx)) = self.find_child(curr_idx, &tokens[idx..aligned])
            else {
                let leaf_tokens = tokens[idx..aligned].to_vec();
                let leaf_blocks = blocks[blk_idx..expected_blocks].to_vec();
                let leaf_key = self.hash_first_block(&leaf_tokens);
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
                self.insert_child_edge(curr_idx, leaf_key, leaf_idx);
                self.evictable_leaves.remove(&curr_idx);
                self.update_leaf_status(leaf_idx);
                terminal_idx = leaf_idx;
                break;
            };

            let common =
                common_prefix_len(&self.nodes[raw_child_idx].tokens, &tokens[idx..aligned]);
            let common_aligned = (common / self.block_size) * self.block_size;
            if common_aligned == 0 {
                // Unreachable when edges are keyed by full block_size slices, kept defensive.
                break;
            }
            let node_idx = if common_aligned < self.nodes[raw_child_idx].tokens.len() {
                self.split_node(curr_idx, first_key, raw_child_idx, common_aligned)
            } else {
                raw_child_idx
            };

            let child = &mut self.nodes[node_idx];
            child.last_access_tick = tick;
            child.retention_bonus = child.retention_bonus.max(retention_bonus);
            let step_blocks = child.tokens.len() / self.block_size;
            idx += child.tokens.len();
            blk_idx += step_blocks;
            terminal_idx = node_idx;
            curr_idx = node_idx;
        }

        self.cached_tokens_total += added_tokens;
        Ok(if terminal_idx == self.roots[ns] {
            None
        } else {
            Some(RadixNodeHandle {
                id: terminal_idx as u64,
            })
        })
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

            let first_block_key = self.hash_first_block(&self.nodes[leaf_idx].tokens);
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
                self.remove_child_edge(p_idx, first_block_key, leaf_idx);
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

    #[test]
    fn qwen3_three_token_chat_header_diverging_within_first_block_does_not_drop_branches() {
        // Exact EXP-10 failure scenario: all prompts start with Qwen3's 3-token BPE chat header
        // `[151644 (<|im_start|>), 872 (user), 198 (\n)]`, then diverge within block 0 (`< 16`).
        let mut pool = make_pool(64, 16);
        let mut cache = RadixCache::new(16);
        let ns = CacheNamespaceKey::default_for_model("qwen3-8b");

        let mut p1 = vec![151644, 872, 198];
        p1.extend(1000..1029); // 32 tokens total (2 full blocks)

        let mut p2 = vec![151644, 872, 198];
        p2.extend(2000..2045); // 48 tokens total (3 full blocks)

        let mut p3 = p2[..32].to_vec();
        p3.extend(3000..3016); // Shares 2 full blocks with p2, diverges at block 2

        let b1 = pool.allocate_many(2).unwrap();
        let h1 = cache.insert_prefix(&ns, &p1, &b1, &mut pool, 0).unwrap().unwrap();
        for b in b1 {
            pool.dec_ref(b).unwrap();
        }

        let b2 = pool.allocate_many(3).unwrap();
        let h2 = cache.insert_prefix(&ns, &p2, &b2, &mut pool, 0).unwrap().unwrap();
        for b in b2 {
            pool.dec_ref(b).unwrap();
        }

        // Before Phase 1 fix, p2 silently broke on common_aligned == 0 -> cached_tokens_total == 32
        assert_eq!(cache.cached_tokens_total(), 80);

        let m1 = cache.match_prefix(&ns, &p1, &mut pool).unwrap();
        assert_eq!(m1.matched_tokens, 32);
        for b in m1.block_ids {
            pool.dec_ref(b).unwrap();
        }

        let m3 = cache.match_prefix(&ns, &p3, &mut pool).unwrap();
        assert_eq!(m3.matched_tokens, 32);
        assert_eq!(m3.block_ids.len(), 2);
        for b in m3.block_ids {
            pool.dec_ref(b).unwrap();
        }

        // Pin & unpin both handles after p3 split h2, then verify full eviction reclaims 100% of blocks
        assert!(cache.pin_branch(h1));
        assert!(cache.pin_branch(h2));
        assert_eq!(cache.evict_blocks(10, &mut pool).unwrap(), 0);
        assert!(cache.unpin_branch(h1));
        assert!(cache.unpin_branch(h2));
        let evicted = cache.evict_blocks(10, &mut pool).unwrap();
        assert_eq!(evicted, 5);
        assert_eq!(pool.free_blocks(), 64);
    }

    #[test]
    fn split_node_preserves_handles_and_prevents_pin_leaks() {
        let mut pool = make_pool(32, 4);
        let mut cache = RadixCache::new(4);
        let ns = CacheNamespaceKey::default_for_model("qwen3-8b");

        let seq1: Vec<u32> = (1..=12).collect(); // 3 blocks
        let mut seq2: Vec<u32> = (1..=4).collect();
        seq2.extend(90..=97); // shares block 0 (4 tokens), diverges at block 1

        let b1 = pool.allocate_many(3).unwrap();
        let h1 = cache.insert_prefix(&ns, &seq1, &b1, &mut pool, 0).unwrap().unwrap();
        for b in b1 {
            pool.dec_ref(b).unwrap();
        }
        assert!(cache.pin_branch(h1));

        // Split h1 while it is pinned!
        let m2 = cache.match_prefix(&ns, &seq2, &mut pool).unwrap();
        assert_eq!(m2.matched_tokens, 4);
        let mut b2 = m2.block_ids;
        b2.extend(pool.allocate_many(2).unwrap());
        let h2 = cache.insert_prefix(&ns, &seq2, &b2, &mut pool, 0).unwrap().unwrap();
        for b in b2 {
            pool.dec_ref(b).unwrap();
        }

        // Suffix of seq1 must still remain protected against eviction while h1 is pinned,
        // whereas seq2 leaf IS evictable.
        assert_eq!(cache.evict_blocks(10, &mut pool).unwrap(), 2);
        assert!(cache.unpin_branch(h1));
        // Now all 3 blocks of seq1 (split across prefix + suffix) must evict cleanly with zero leak.
        assert_eq!(cache.evict_blocks(10, &mut pool).unwrap(), 3);
        assert_eq!(pool.free_blocks(), 32);
        let _ = h2;
    }

    #[test]
    fn forced_hash_collisions_coexist_match_split_and_evict_safely() {
        fn colliding_hash(_block: &[u32]) -> u64 {
            0xDEAD_BEEF
        }

        let mut pool = make_pool(32, 4);
        let mut cache = RadixCache::with_custom_hasher(4, colliding_hash);
        let ns = CacheNamespaceKey::default_for_model("qwen3-8b");

        let seq_a = vec![1, 2, 3, 4, 10, 11, 12, 13];
        let seq_b = vec![1, 9, 9, 9, 20, 21, 22, 23];
        let seq_a_branch = vec![1, 2, 3, 4, 30, 31, 32, 33];

        let ba = pool.allocate_many(2).unwrap();
        let ha = cache.insert_prefix(&ns, &seq_a, &ba, &mut pool, 0).unwrap().unwrap();
        for b in ba {
            pool.dec_ref(b).unwrap();
        }

        let bb = pool.allocate_many(2).unwrap();
        let hb = cache.insert_prefix(&ns, &seq_b, &bb, &mut pool, 0).unwrap().unwrap();
        for b in bb {
            pool.dec_ref(b).unwrap();
        }

        // Both colliding root branches must remain independently reachable without cross-talk.
        let ma = cache.match_prefix(&ns, &seq_a_branch, &mut pool).unwrap();
        assert_eq!(ma.matched_tokens, 4);
        let mut bab = ma.block_ids;
        bab.push(pool.allocate().unwrap());
        let _hab = cache.insert_prefix(&ns, &seq_a_branch, &bab, &mut pool, 0).unwrap().unwrap();
        for b in bab {
            pool.dec_ref(b).unwrap();
        }

        let mb = cache.match_prefix(&ns, &seq_b, &mut pool).unwrap();
        assert_eq!(mb.matched_tokens, 8);
        assert_eq!(mb.last_node, Some(hb));
        for b in mb.block_ids {
            pool.dec_ref(b).unwrap();
        }

        let ma_full = cache.match_prefix(&ns, &seq_a, &mut pool).unwrap();
        assert_eq!(ma_full.matched_tokens, 8);
        assert_eq!(ma_full.last_node, Some(ha));
        for b in ma_full.block_ids {
            pool.dec_ref(b).unwrap();
        }

        assert_eq!(cache.evict_blocks(10, &mut pool).unwrap(), 5);
        assert_eq!(pool.free_blocks(), 32);
    }

    #[test]
    fn partial_and_complete_blocks_respect_alignment() {
        let mut pool = make_pool(32, 16);
        let mut cache = RadixCache::new(16);
        let ns = CacheNamespaceKey::default_for_model("qwen3-0.6b");

        let p15: Vec<u32> = (0..15).collect();
        let b0 = pool.allocate_many(1).unwrap();
        assert!(cache.insert_prefix(&ns, &p15, &b0, &mut pool, 0).unwrap().is_none());
        pool.dec_ref(b0[0]).unwrap();
        assert_eq!(cache.cached_tokens_total(), 0);

        let p31: Vec<u32> = (0..31).collect();
        let b1 = pool.allocate_many(2).unwrap();
        assert!(cache.insert_prefix(&ns, &p31, &b1, &mut pool, 0).unwrap().is_some());
        for b in b1 {
            pool.dec_ref(b).unwrap();
        }
        assert_eq!(cache.cached_tokens_total(), 16);

        let p48: Vec<u32> = (0..48).collect();
        let m = cache.match_prefix(&ns, &p48, &mut pool).unwrap();
        assert_eq!(m.matched_tokens, 16);
        for b in m.block_ids {
            pool.dec_ref(b).unwrap();
        }
    }
}
