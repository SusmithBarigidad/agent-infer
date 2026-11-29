use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use inference_memory::{BlockId, BlockPool, MemoryError};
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

/// Heap-allocated baseline radix tree node (optimized into an arena in Exp 01).
struct RadixNode {
    id: u64,
    tokens: Vec<u32>,
    blocks: Vec<BlockId>,
    children: HashMap<u32, Box<RadixNode>>,
    lock_ref: u32,
    last_access_tick: u64,
    retention_bonus: u64,
    hit_count: u64,
}

impl RadixNode {
    fn new(id: u64, tokens: Vec<u32>, blocks: Vec<BlockId>, tick: u64, retention_bonus: u64) -> Self {
        Self {
            id,
            tokens,
            blocks,
            children: HashMap::new(),
            lock_ref: 0,
            last_access_tick: tick,
            retention_bonus,
            hit_count: 0,
        }
    }

    #[inline]
    fn effective_priority(&self) -> u64 {
        self.last_access_tick.saturating_add(self.retention_bonus)
    }
}

/// Block-aligned compressed RadixAttention prefix cache with strict namespace isolation
/// and predictive retention scoring for agentic subtrees.
pub struct RadixCache {
    block_size: usize,
    roots: HashMap<CacheNamespaceKey, Box<RadixNode>>,
    next_id: u64,
    tick: u64,
    cached_tokens_total: usize,
}

impl RadixCache {
    pub fn new(block_size: usize) -> Self {
        assert!(block_size > 0, "block_size must be positive");
        Self {
            block_size,
            roots: HashMap::new(),
            next_id: 1,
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

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn get_or_create_root(&mut self, ns: &CacheNamespaceKey) -> &mut Box<RadixNode> {
        if !self.roots.contains_key(ns) {
            let id = self.alloc_id();
            let mut root = Box::new(RadixNode::new(id, Vec::new(), Vec::new(), self.tick, 0));
            root.lock_ref = 1;
            self.roots.insert(ns.clone(), root);
        }
        self.roots.get_mut(ns).expect("root just inserted")
    }

    /// Finds the longest cached block-aligned prefix in `ns` for `tokens`.
    ///
    /// Increments `pool` refcounts on every returned `BlockId` so the caller owns valid
    /// references safe from concurrent eviction until released via `PagedBlockTable`.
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
        let Some(root) = self.roots.get_mut(ns) else {
            return Ok(PrefixMatch {
                matched_tokens: 0,
                block_ids: Vec::new(),
                last_node: None,
            });
        };

        let mut curr: &mut RadixNode = root;
        let mut idx = 0usize;
        let mut matched_blocks = Vec::new();
        let mut last_id = curr.id;

        while idx < aligned {
            let first = tokens[idx];
            if !curr.children.contains_key(&first) {
                break;
            }
            let child = curr.children.get_mut(&first).expect("checked contains_key");
            let common = common_prefix_len(&child.tokens, &tokens[idx..aligned]);
            let common_aligned = (common / self.block_size) * self.block_size;
            if common_aligned == 0 {
                break;
            }
            if common_aligned < child.tokens.len() {
                // Split edge at `common_aligned` so divergent agent suffixes branch cleanly.
                let split_blocks = common_aligned / self.block_size;
                let suffix_tokens = child.tokens.split_off(common_aligned);
                let suffix_blocks = child.blocks.split_off(split_blocks);
                let new_id = self.next_id;
                self.next_id += 1;
                let mut suffix_node = Box::new(RadixNode::new(
                    new_id,
                    suffix_tokens,
                    suffix_blocks,
                    child.last_access_tick,
                    child.retention_bonus,
                ));
                suffix_node.lock_ref = child.lock_ref;
                std::mem::swap(&mut suffix_node.children, &mut child.children);
                let suffix_first = suffix_node.tokens[0];
                child.children.insert(suffix_first, suffix_node);
            }

            child.last_access_tick = tick;
            child.hit_count += 1;
            for &blk in &child.blocks {
                pool.inc_ref(blk)?;
                matched_blocks.push(blk);
            }
            idx += child.tokens.len();
            last_id = child.id;
            curr = child.as_mut();
        }

        Ok(PrefixMatch {
            matched_tokens: idx,
            block_ids: matched_blocks,
            last_node: if idx > 0 {
                Some(RadixNodeHandle { id: last_id })
            } else {
                None
            },
        })
    }

    /// Inserts a block-aligned prefix and its KV blocks into `ns`, sharing existing prefixes.
    ///
    /// Returns the `RadixNodeHandle` of the terminal node covering the inserted prefix.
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

        let mut next_id = self.next_id;
        let block_size = self.block_size;
        let root = self.get_or_create_root(ns);
        let mut curr: &mut RadixNode = root.as_mut();
        let mut idx = 0usize;
        let mut blk_idx = 0usize;
        let mut added_tokens = 0usize;
        let mut terminal_id = curr.id;

        while idx < aligned {
            let first = tokens[idx];
            if !curr.children.contains_key(&first) {
                let leaf_tokens = tokens[idx..aligned].to_vec();
                let leaf_blocks = blocks[blk_idx..expected_blocks].to_vec();
                for &blk in &leaf_blocks {
                    pool.inc_ref(blk)?;
                }
                added_tokens += leaf_tokens.len();
                let id = next_id;
                next_id += 1;
                let leaf = Box::new(RadixNode::new(
                    id,
                    leaf_tokens,
                    leaf_blocks,
                    tick,
                    retention_bonus,
                ));
                curr.children.insert(first, leaf);
                terminal_id = id;
                break;
            }

            let child = curr.children.get_mut(&first).expect("checked contains_key");
            let common = common_prefix_len(&child.tokens, &tokens[idx..aligned]);
            let common_aligned = (common / block_size) * block_size;
            if common_aligned == 0 {
                break;
            }

            if common_aligned < child.tokens.len() {
                let split_blocks = common_aligned / block_size;
                let suffix_tokens = child.tokens.split_off(common_aligned);
                let suffix_blocks = child.blocks.split_off(split_blocks);
                let suffix_id = next_id;
                next_id += 1;
                let mut suffix_node = Box::new(RadixNode::new(
                    suffix_id,
                    suffix_tokens,
                    suffix_blocks,
                    child.last_access_tick,
                    child.retention_bonus,
                ));
                suffix_node.lock_ref = child.lock_ref;
                std::mem::swap(&mut suffix_node.children, &mut child.children);
                let suffix_first = suffix_node.tokens[0];
                child.children.insert(suffix_first, suffix_node);
            }

            child.last_access_tick = tick;
            child.retention_bonus = child.retention_bonus.max(retention_bonus);
            let step_blocks = child.tokens.len() / block_size;
            idx += child.tokens.len();
            blk_idx += step_blocks;
            terminal_id = child.id;
            curr = child.as_mut();
        }

        self.next_id = next_id;
        self.cached_tokens_total += added_tokens;
        Ok(Some(RadixNodeHandle { id: terminal_id }))
    }

    /// Boosts retention priority on a node path (e.g. parent agent waiting for subagents).
    pub fn mark_predictive_retention(&mut self, handle: RadixNodeHandle, bonus: u64) -> bool {
        for root in self.roots.values_mut() {
            if update_retention_recursive(root, handle.id, bonus) {
                return true;
            }
        }
        false
    }

    /// Pins a branch so its leaf and ancestors are protected from eviction.
    pub fn pin_branch(&mut self, handle: RadixNodeHandle) -> bool {
        for root in self.roots.values_mut() {
            if adjust_lock_recursive(root, handle.id, 1) {
                return true;
            }
        }
        false
    }

    /// Unpins a previously pinned branch.
    pub fn unpin_branch(&mut self, handle: RadixNodeHandle) -> bool {
        for root in self.roots.values_mut() {
            if adjust_lock_recursive(root, handle.id, -1) {
                return true;
            }
        }
        false
    }

    /// Evicts up to `target_blocks` physical blocks from unpinned leaves using
    /// predictive-retention-aware priority (`last_access_tick + retention_bonus`).
    pub fn evict_blocks(
        &mut self,
        target_blocks: usize,
        pool: &mut BlockPool,
    ) -> Result<usize, CacheError> {
        if target_blocks == 0 {
            return Ok(0);
        }
        let mut evicted_blocks = 0usize;
        while evicted_blocks < target_blocks {
            // Collect current evictable leaves ranked by lowest effective_priority.
            let mut heap: BinaryHeap<Reverse<(u64, u64)>> = BinaryHeap::new();
            for root in self.roots.values() {
                collect_evictable_leaves(root, &mut heap);
            }
            let Some(Reverse((_, victim_id))) = heap.pop() else {
                break;
            };
            let mut removed_tokens = 0usize;
            let mut removed_blocks = 0usize;
            for root in self.roots.values_mut() {
                if let Some((toks, blks)) = remove_leaf_by_id(root, victim_id, pool)? {
                    removed_tokens = toks;
                    removed_blocks = blks;
                    break;
                }
            }
            if removed_blocks == 0 {
                break;
            }
            self.cached_tokens_total = self.cached_tokens_total.saturating_sub(removed_tokens);
            evicted_blocks += removed_blocks;
        }
        Ok(evicted_blocks)
    }
}

#[inline]
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn update_retention_recursive(node: &mut RadixNode, target_id: u64, bonus: u64) -> bool {
    if node.id == target_id {
        node.retention_bonus = node.retention_bonus.max(bonus);
        return true;
    }
    for child in node.children.values_mut() {
        if update_retention_recursive(child, target_id, bonus) {
            node.retention_bonus = node.retention_bonus.max(bonus);
            return true;
        }
    }
    false
}

fn adjust_lock_recursive(node: &mut RadixNode, target_id: u64, delta: i32) -> bool {
    if node.id == target_id {
        if delta > 0 {
            node.lock_ref = node.lock_ref.saturating_add(delta as u32);
        } else {
            node.lock_ref = node.lock_ref.saturating_sub((-delta) as u32);
        }
        return true;
    }
    for child in node.children.values_mut() {
        if adjust_lock_recursive(child, target_id, delta) {
            if delta > 0 {
                node.lock_ref = node.lock_ref.saturating_add(delta as u32);
            } else {
                node.lock_ref = node.lock_ref.saturating_sub((-delta) as u32);
            }
            return true;
        }
    }
    false
}

fn collect_evictable_leaves(node: &RadixNode, heap: &mut BinaryHeap<Reverse<(u64, u64)>>) {
    if node.children.is_empty() {
        if node.lock_ref == 0 && !node.blocks.is_empty() {
            heap.push(Reverse((node.effective_priority(), node.id)));
        }
        return;
    }
    for child in node.children.values() {
        collect_evictable_leaves(child, heap);
    }
}

fn remove_leaf_by_id(
    node: &mut RadixNode,
    victim_id: u64,
    pool: &mut BlockPool,
) -> Result<Option<(usize, usize)>, CacheError> {
    let mut matched_key = None;
    for (&k, child) in &node.children {
        if child.id == victim_id && child.children.is_empty() && child.lock_ref == 0 {
            matched_key = Some(k);
            break;
        }
    }
    if let Some(k) = matched_key {
        let leaf = node.children.remove(&k).expect("key exists");
        let toks = leaf.tokens.len();
        let blks = leaf.blocks.len();
        for blk in leaf.blocks {
            pool.dec_ref(blk)?;
        }
        return Ok(Some((toks, blks)));
    }
    for child in node.children.values_mut() {
        if let Some(res) = remove_leaf_by_id(child, victim_id, pool)? {
            return Ok(Some(res));
        }
    }
    Ok(None)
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
        let tokens: Vec<u32> = (10..26).collect(); // 16 tokens = 4 blocks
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

        // Shared parent 8 tokens + 2 divergent 4-token branches
        let seq1: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 100, 101, 102, 103];
        let seq2: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 200, 201, 202, 203];

        let b1 = pool.allocate_many(3).unwrap();
        let h1 = cache.insert_prefix(&ns, &seq1, &b1, &mut pool, 10_000).unwrap().unwrap();
        // Release owner refs so only radix cache holds them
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

        // seq1 has predictive retention bonus 10_000, so evicting 1 block must evict seq2's leaf first.
        let _ = h1;
        let evicted = cache.evict_blocks(1, &mut pool).unwrap();
        assert_eq!(evicted, 1);

        let check1 = cache.match_prefix(&ns, &seq1, &mut pool).unwrap();
        assert_eq!(check1.matched_tokens, 12);
        let check2 = cache.match_prefix(&ns, &seq2, &mut pool).unwrap();
        assert_eq!(check2.matched_tokens, 8);
    }
}
