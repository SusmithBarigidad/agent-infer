use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use inference_agent::AgentDagManager;
use inference_cache::{CacheNamespaceKey, PagedBlockTable, RadixCache, RadixNodeHandle};
use inference_executor::{ExecutionBatch, ScheduledSeqInput, StepOutput};
use inference_memory::{BlockPool, PoolStats};
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};
use thiserror::Error;
use tokio::sync::mpsc;

use crate::coalescing::{
    CoalesceDecision, InFlightPrefixTracker, PrefixFailureReason, SharedPrefixState,
};
use crate::config::{ChunkedPrefillPolicy, SchedulerConfig};
use crate::request::{InferenceRequest, RequestCompletionStats, RequestError, TokenEvent};

#[derive(Debug, Error)]
pub enum SchedulerError {
    #[error("engine overloaded: {0}")]
    Overloaded(String),
    #[error("invalid agent DAG: {0}")]
    InvalidDag(String),
}

pub struct PendingSubmission {
    pub req: InferenceRequest,
    pub tx: mpsc::UnboundedSender<TokenEvent>,
    pub cancel_flag: Arc<AtomicBool>,
    pub submitted_at: Instant,
}

struct SequenceState {
    seq_id: u64,
    req: InferenceRequest,
    namespace: CacheNamespaceKey,
    tx: mpsc::UnboundedSender<TokenEvent>,
    cancel_flag: Arc<AtomicBool>,
    submitted_at: Instant,
    submitted_at_ms: u64,
    computed_tokens: usize,
    prefix_hit_tokens: usize,
    generated_tokens: usize,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    scheduler_overhead_us: u64,
    block_table: PagedBlockTable,
    radix_handle: Option<RadixNodeHandle>,
    needs_radix_insert: bool,
    bypass_coalesce: bool,
    promised_coalesce_tokens: usize,
    waited_leader_seq_id: Option<u64>,
    all_tokens: Vec<u32>,
}

/// Output of `ContinuousBatchScheduler::prepare_step`, ready to execute on any `ModelExecutor`.
pub struct PreparedStep {
    pub batch: ExecutionBatch,
    pub scheduled_seq_ids: Vec<u64>,
    pub prepare_us: u64,
    /// When `ModelExecutor::supports_external_paged_kv()` is true, prefill skips cached prefix tokens.
    pub supports_external_paged_kv: bool,
}

/// Continuous batching scheduler unifying RadixCache, PagedBlockTable, and AgentDagManager.
pub struct ContinuousBatchScheduler {
    cfg: SchedulerConfig,
    pool: BlockPool,
    radix: RadixCache,
    dag: AgentDagManager,
    metrics: Arc<inference_metrics::MetricsRegistry>,
    start_epoch: Instant,
    next_seq_id: u64,
    step_counter: u64,
    waiting_deps: FxHashMap<String, SequenceState>,
    waiting_coalesced: FxHashMap<u64, SequenceState>,
    waiting_ready: VecDeque<SequenceState>,
    running: Vec<SequenceState>,
    id_to_seq_id: FxHashMap<String, u64>,
    supports_external_paged_kv: bool,
    coalescing: InFlightPrefixTracker,
    temp_checkpoint_pins: FxHashMap<u64, RadixNodeHandle>,
    scratch_output_map: FxHashMap<u64, Option<u32>>,
    scratch_step_info: FxHashMap<u64, (usize, bool)>,
    seen_prefix_blocks: FxHashSet<u64>,
}

impl ContinuousBatchScheduler {
    pub fn new(
        cfg: SchedulerConfig,
        pool: BlockPool,
        metrics: Arc<inference_metrics::MetricsRegistry>,
        supports_external_paged_kv: bool,
    ) -> Self {
        let block_size = cfg.block_size_tokens;
        Self {
            cfg,
            pool,
            radix: RadixCache::new(block_size),
            dag: AgentDagManager::new(),
            metrics,
            start_epoch: Instant::now(),
            next_seq_id: 1,
            step_counter: 0,
            waiting_deps: FxHashMap::default(),
            waiting_coalesced: FxHashMap::default(),
            waiting_ready: VecDeque::new(),
            running: Vec::new(),
            id_to_seq_id: FxHashMap::default(),
            supports_external_paged_kv,
            coalescing: InFlightPrefixTracker::new(block_size),
            temp_checkpoint_pins: FxHashMap::default(),
            scratch_output_map: FxHashMap::default(),
            scratch_step_info: FxHashMap::default(),
            seen_prefix_blocks: FxHashSet::default(),
        }
    }

    #[inline]
    fn now_ms(&self) -> u64 {
        self.start_epoch.elapsed().as_millis() as u64
    }

    pub fn has_pending_work(&self) -> bool {
        !self.running.is_empty()
            || !self.waiting_ready.is_empty()
            || !self.waiting_deps.is_empty()
            || !self.waiting_coalesced.is_empty()
    }

    pub fn pool_stats(&self) -> PoolStats {
        self.pool.stats()
    }

    pub fn coalescing_state(&self, seq_id: u64) -> Option<&SharedPrefixState> {
        self.coalescing.leader_state(seq_id)
    }

    pub fn dag_session_nodes(&self, session_id: &str) -> Vec<(String, inference_agent::AgentNodeState, u64)> {
        self.dag.session_nodes(session_id)
    }

    pub fn active_session_ids(&self) -> Vec<String> {
        let mut sids: Vec<String> = self
            .running
            .iter()
            .chain(self.waiting_ready.iter())
            .chain(self.waiting_deps.values())
            .filter_map(|s| s.req.agent.session_id.clone())
            .collect();
        sids.sort();
        sids.dedup();
        sids
    }

    /// Admits a newly popped submission into either `waiting_deps` or `waiting_ready`.
    pub fn admit(&mut self, sub: PendingSubmission) {
        if sub.cancel_flag.load(Ordering::Acquire) {
            self.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let seq_id = self.next_seq_id;
        self.next_seq_id += 1;
        let now_ms = self.now_ms();
        let namespace = CacheNamespaceKey::new(
            &self.cfg.model_id,
            sub.req.agent.effective_tenant(),
            sub.req.agent.adapter_id.clone(),
            self.cfg.rope_config_hash,
            self.cfg.kv_dtype,
        );

        let is_ready = if sub.req.agent.has_dag_constraints() {
            let est_work = (sub.req.prompt_tokens.len() + sub.req.sampling.max_tokens) as u64;
            match self.dag.register(
                sub.req.request_id.clone(),
                sub.req.agent.clone(),
                est_work,
                now_ms,
            ) {
                Ok(reg) => reg.is_ready,
                Err(e) => {
                    let _ = sub.tx.send(TokenEvent::Error(RequestError::ExecutionFailed(
                        e.to_string(),
                    )));
                    return;
                }
            }
        } else {
            true
        };

        self.metrics
            .prompt_tokens_total
            .fetch_add(sub.req.prompt_tokens.len() as u64, Ordering::Relaxed);
        self.id_to_seq_id
            .insert(sub.req.request_id.clone(), seq_id);

        let all_tokens = sub.req.prompt_tokens.clone();
        let state = SequenceState {
            seq_id,
            req: sub.req,
            namespace,
            tx: sub.tx,
            cancel_flag: sub.cancel_flag,
            submitted_at: sub.submitted_at,
            submitted_at_ms: now_ms,
            computed_tokens: 0,
            prefix_hit_tokens: 0,
            generated_tokens: 0,
            first_token_at: None,
            last_token_at: None,
            scheduler_overhead_us: 0,
            block_table: PagedBlockTable::new(self.cfg.block_size_tokens),
            radix_handle: None,
            needs_radix_insert: false,
            bypass_coalesce: false,
            promised_coalesce_tokens: 0,
            waited_leader_seq_id: None,
            all_tokens,
        };

        if is_ready {
            self.waiting_ready.push_back(state);
        } else {
            self.waiting_deps.insert(state.req.request_id.clone(), state);
        }
    }

    /// Releases a sequence's KV blocks, unpins radix handle, and cleans up.
    fn cleanup_sequence(&mut self, mut seq: SequenceState) {
        if let Some(pin) = self.temp_checkpoint_pins.remove(&seq.seq_id) {
            self.radix.unpin_branch(pin);
        }
        if let Some(h) = seq.radix_handle.take() {
            self.radix.unpin_branch(h);
        }
        let _ = seq.block_table.release_all(&mut self.pool);
        self.id_to_seq_id.remove(&seq.req.request_id);
    }

    /// Promotes the highest-priority remaining follower if a leader was removed prematurely.
    fn handle_leader_removed(
        &mut self,
        leader_seq_id: u64,
        count_failover: bool,
        reason: Option<PrefixFailureReason>,
    ) {
        let (promoted_opt, reattached) = self.coalescing.on_leader_removed(leader_seq_id, reason);
        if let Some(promoted_id) = promoted_opt {
            if let Some(mut promoted) = self.waiting_coalesced.remove(&promoted_id) {
                if count_failover {
                    self.metrics
                        .coalesce_leader_failovers_total
                        .fetch_add(1, Ordering::Relaxed);
                }
                if !reattached.is_empty() {
                    self.coalescing.register_promoted_leader(
                        promoted.seq_id,
                        promoted.namespace.clone(),
                        promoted.req.prompt_tokens.clone(),
                        promoted.computed_tokens,
                        reattached,
                    );
                }
                promoted.bypass_coalesce = true;
                promoted.promised_coalesce_tokens = 0;
                promoted.waited_leader_seq_id = None;
                self.waiting_ready.push_front(promoted);
            }
        }
    }

    /// Ensures at least `needed_blocks` free blocks by evicting unpinned radix leaves first,
    /// then preempting lowest-priority running sequences if memory remains tight.
    /// Updates `protected_running_idx` in-place if an earlier element of `self.running` is removed.
    fn ensure_free_blocks(
        &mut self,
        needed_blocks: usize,
        mut protected_running_idx: Option<&mut usize>,
    ) -> bool {
        if self.pool.free_blocks() >= needed_blocks {
            return true;
        }
        let deficit = needed_blocks - self.pool.free_blocks();
        if let Ok(evicted) = self.radix.evict_blocks(deficit, &mut self.pool) {
            if evicted > 0 {
                self.metrics
                    .kv_evictions_total
                    .fetch_add(evicted as u64, Ordering::Relaxed);
            }
        }
        if self.pool.free_blocks() >= needed_blocks {
            return true;
        }

        // Preempt lowest-priority running sequence (recompute policy) if still short on blocks.
        let now_ms = self.now_ms();
        while self.pool.free_blocks() < needed_blocks {
            let protected_snapshot = protected_running_idx.as_deref().copied();
            let victim_idx = self
                .running
                .iter()
                .enumerate()
                .filter(|(idx, _)| Some(*idx) != protected_snapshot)
                .min_by_key(|(_, s)| {
                    if self.cfg.enable_agent_critical_path && s.req.agent.has_dag_constraints() {
                        self.dag.effective_priority(&s.req.request_id, now_ms)
                    } else {
                        i64::from(s.req.agent.priority.unwrap_or(0)) * 1_000
                            - (s.submitted_at_ms as i64)
                    }
                })
                .map(|(idx, _)| idx);

            let Some(v_idx) = victim_idx else {
                break;
            };
            let mut victim = self.running.remove(v_idx);
            if let Some(p_idx) = protected_running_idx.as_deref_mut() {
                if v_idx < *p_idx {
                    *p_idx -= 1;
                }
            }
            let victim_seq_id = victim.seq_id;
            if let Some(h) = victim.radix_handle.take() {
                self.radix.unpin_branch(h);
            }
            let _ = victim.block_table.release_all(&mut self.pool);
            victim.computed_tokens = 0;
            victim.prefix_hit_tokens = 0;
            victim.needs_radix_insert = false;
            victim.promised_coalesce_tokens = 0;
            victim.waited_leader_seq_id = None;
            self.waiting_ready.push_front(victim);
            self.handle_leader_removed(victim_seq_id, true, Some(PrefixFailureReason::LeaderPreempted));
            self.metrics.preemptions_total.fetch_add(1, Ordering::Relaxed);
        }

        self.pool.free_blocks() >= needed_blocks
    }

    /// Prepares the next mixed prefill+decode `ExecutionBatch` without executing it yet.
    pub fn prepare_step(&mut self) -> Option<PreparedStep> {
        let step_start = Instant::now();

        // 1. Reclaim cancelled sequences immediately (and fail over any lost coalescing leaders).
        let mut idx = 0;
        while idx < self.running.len() {
            if self.running[idx].cancel_flag.load(Ordering::Acquire) {
                let seq = self.running.remove(idx);
                let sid = seq.seq_id;
                let rid = seq.req.request_id.clone();
                self.cleanup_sequence(seq);
                self.handle_leader_removed(sid, true, Some(PrefixFailureReason::LeaderCancelled));
                self.cancel_dag_node(&rid);
                self.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
            } else {
                idx += 1;
            }
        }
        let cancelled_coalesced: Vec<u64> = self
            .waiting_coalesced
            .iter()
            .filter(|(_, s)| s.cancel_flag.load(Ordering::Acquire))
            .map(|(&sid, _)| sid)
            .collect();
        for sid in cancelled_coalesced {
            if let Some(mut seq) = self.waiting_coalesced.remove(&sid) {
                let rid = seq.req.request_id.clone();
                if seq.promised_coalesce_tokens > 0 {
                    seq.promised_coalesce_tokens = 0;
                    self.metrics
                        .coalesce_failed_attempts_total
                        .fetch_add(1, Ordering::Relaxed);
                }
                self.coalescing.on_follower_removed(sid);
                self.cleanup_sequence(seq);
                self.cancel_dag_node(&rid);
                self.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
            }
        }
        // Progress-aware starvation guard: expire followers only when their leader stops advancing
        // or exceeds the multi-chunk progress bound.
        if self.cfg.coalesce.enabled && !self.waiting_coalesced.is_empty() {
            let expired = self.coalescing.tick_and_release_expired(
                self.cfg.coalesce.max_wait_steps,
                self.cfg.coalesce.min_adaptive_chunk_tokens,
            );
            for fid in expired {
                if let Some(mut f) = self.waiting_coalesced.remove(&fid) {
                    f.bypass_coalesce = true;
                    f.promised_coalesce_tokens = 0;
                    f.waited_leader_seq_id = None;
                    self.metrics
                        .coalesce_failed_attempts_total
                        .fetch_add(1, Ordering::Relaxed);
                    self.waiting_ready.push_front(f);
                }
            }
        }
        let mut r_idx = 0usize;
        while r_idx < self.waiting_ready.len() {
            if self.waiting_ready[r_idx].cancel_flag.load(Ordering::Acquire) {
                if let Some(mut seq) = self.waiting_ready.remove(r_idx) {
                    let rid = seq.req.request_id.clone();
                    if seq.promised_coalesce_tokens > 0 {
                        seq.promised_coalesce_tokens = 0;
                        self.metrics
                            .coalesce_failed_attempts_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    self.cleanup_sequence(seq);
                    self.cancel_dag_node(&rid);
                    self.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                r_idx += 1;
            }
        }

        if self.running.is_empty() && self.waiting_ready.is_empty() {
            self.metrics.active_requests.store(0, Ordering::Relaxed);
            self.metrics.waiting_requests.store(
                (self.waiting_deps.len() + self.waiting_coalesced.len()) as u64,
                Ordering::Relaxed,
            );
            return None;
        }

        self.step_counter += 1;
        let step_id = self.step_counter;
        let now_ms = self.now_ms();

        // 2. Sort waiting_ready by composite critical-path + deadline + explicit priority
        // (+ coalescing fan-out boost when `promote_leader_by_fanout` is enabled).
        if (self.cfg.enable_agent_critical_path || self.cfg.coalesce.enabled)
            && self.waiting_ready.len() > 1
        {
            // Count shared-prefix fanout in waiting queue if adaptive coalescing + fanout promotion is active.
            let fanout_enabled =
                self.cfg.coalesce.enabled && self.cfg.coalesce.promote_leader_by_fanout;
            let min_shared = self.cfg.coalesce.min_shared_tokens;
            let slice = self.waiting_ready.make_contiguous();
            let fanout_counts: Vec<i64> = if fanout_enabled && slice.len() > 1 {
                let mut bucket_counts: FxHashMap<u64, i64> =
                    FxHashMap::with_capacity_and_hasher(slice.len(), Default::default());
                let mut keys: Vec<Option<u64>> = Vec::with_capacity(slice.len());
                for s in slice.iter() {
                    if s.req.prompt_tokens.len() >= min_shared {
                        let mut h = FxHasher::default();
                        s.namespace.hash(&mut h);
                        s.req.prompt_tokens[..min_shared].hash(&mut h);
                        let key = h.finish();
                        *bucket_counts.entry(key).or_insert(0) += 1;
                        keys.push(Some(key));
                    } else {
                        keys.push(None);
                    }
                }
                keys.into_iter()
                    .map(|k_opt| {
                        k_opt
                            .and_then(|k| bucket_counts.get(&k).copied())
                            .unwrap_or(1)
                            .saturating_sub(1)
                    })
                    .collect()
            } else {
                Vec::new()
            };

            // Compute score per element via index mapping or direct closure.
            let mut indexed: Vec<(usize, i64, u64)> = slice
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let base = if self.cfg.enable_agent_critical_path
                        && s.req.agent.has_dag_constraints()
                    {
                        self.dag.effective_priority(&s.req.request_id, now_ms)
                    } else {
                        i64::from(s.req.agent.priority.unwrap_or(0)) * 1_000
                    };
                    let fanout = fanout_counts.get(i).copied().unwrap_or(0) * 500;
                    let bypass_boost = if s.bypass_coalesce { 2_000_000 } else { 0 };
                    (i, base + fanout + bypass_boost, s.seq_id)
                })
                .collect();
            indexed.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
            let already_sorted = indexed.iter().enumerate().all(|(pos, &(idx, _, _))| pos == idx);
            if !already_sorted {
                let mut drained: Vec<Option<SequenceState>> =
                    self.waiting_ready.drain(..).map(Some).collect();
                for (orig_idx, _, _) in indexed {
                    if let Some(item) = drained[orig_idx].take() {
                        self.waiting_ready.push_back(item);
                    }
                }
            }
        }

        let mut token_budget = self.cfg.max_prefill_tokens_per_step.max(1);
        let max_batch = self.cfg.max_batch_size.max(1);
        let active_decodes = self
            .running
            .iter()
            .filter(|s| s.computed_tokens >= s.req.prompt_tokens.len())
            .count();
        let eligible_count = (self.running.len() + self.waiting_ready.len()).max(1);
        let chunk_policy = self.cfg.effective_chunk_policy();
        let chunk_cap = match chunk_policy {
            ChunkedPrefillPolicy::Disabled => self.cfg.max_prefill_tokens_per_step,
            ChunkedPrefillPolicy::FixedEqualSplit => {
                if eligible_count > 1 {
                    (self.cfg.max_prefill_tokens_per_step / eligible_count).max(64)
                } else {
                    self.cfg.max_prefill_tokens_per_step
                }
            }
            ChunkedPrefillPolicy::SequentialFixed(cap) => {
                cap.clamp(64, self.cfg.max_prefill_tokens_per_step.max(64))
            }
            ChunkedPrefillPolicy::Adaptive => {
                if active_decodes == 0 {
                    // No active decodes to protect: run full budget sequentially for minimum TTFT.
                    self.cfg.max_prefill_tokens_per_step
                } else {
                    // Scale prefill chunk smoothly with decode load (Sarathi-style stall-free budget).
                    let min_chunk = self
                        .cfg
                        .coalesce
                        .min_adaptive_chunk_tokens
                        .min(self.cfg.max_prefill_tokens_per_step);
                    ((self.cfg.max_prefill_tokens_per_step * 4) / (4 + active_decodes))
                        .clamp(min_chunk, self.cfg.max_prefill_tokens_per_step)
                }
            }
        };

        let mut batch_seqs = Vec::with_capacity(self.running.len().min(max_batch) + 8);
        let mut scheduled_seq_ids = Vec::with_capacity(max_batch);

        // 3a. Phase A (Decode-First): schedule running decode sequences (1 token each) so
        // prefill bursts never stall ongoing decode ITL/TPOT.
        let mut r_idx = 0;
        while r_idx < self.running.len() && batch_seqs.len() < max_batch && token_budget > 0 {
            let prompt_len = self.running[r_idx].req.prompt_tokens.len();
            let computed = self.running[r_idx].computed_tokens;
            if computed < prompt_len {
                r_idx += 1;
                continue;
            }
            let target_tokens = computed + 1;
            let current_blocks = self.running[r_idx].block_table.num_blocks();
            let needed_blocks = target_tokens
                .div_ceil(self.cfg.block_size_tokens)
                .saturating_sub(current_blocks);
            if needed_blocks > 0 && !self.ensure_free_blocks(needed_blocks, Some(&mut r_idx)) {
                r_idx += 1;
                continue;
            }
            if r_idx >= self.running.len() {
                break;
            }
            if self.running[r_idx]
                .block_table
                .ensure_capacity(target_tokens, &mut self.pool)
                .is_err()
            {
                r_idx += 1;
                continue;
            }
            let s = &self.running[r_idx];
            batch_seqs.push(ScheduledSeqInput {
                seq_id: s.seq_id,
                token_ids: vec![*s.all_tokens.last().unwrap_or(&0)],
                position_offset: computed,
                total_prompt_len: prompt_len,
                is_prefill_chunk: false,
                is_final_prefill_chunk: false,
                block_table: s.block_table.blocks().to_vec(),
                temperature: s.req.sampling.temperature,
                top_p: s.req.sampling.top_p,
                eos_token_id: s.req.eos_token_id,
            });
            scheduled_seq_ids.push(s.seq_id);
            token_budget -= 1;
            r_idx += 1;
        }

        // 3b. Phase B: schedule in-flight running prefill chunks sequentially (head-first).
        let mut r_idx = 0;
        while r_idx < self.running.len() && batch_seqs.len() < max_batch && token_budget > 0 {
            let prompt_len = self.running[r_idx].req.prompt_tokens.len();
            let computed = self.running[r_idx].computed_tokens;
            if computed >= prompt_len {
                r_idx += 1;
                continue;
            }
            let rem = prompt_len - computed;
            let num_new = rem.min(chunk_cap).min(token_budget);
            if num_new == 0 {
                r_idx += 1;
                continue;
            }

            let target_tokens = computed + num_new;
            let current_blocks = self.running[r_idx].block_table.num_blocks();
            let needed_blocks = target_tokens
                .div_ceil(self.cfg.block_size_tokens)
                .saturating_sub(current_blocks);
            if needed_blocks > 0 && !self.ensure_free_blocks(needed_blocks, Some(&mut r_idx)) {
                r_idx += 1;
                continue;
            }
            if r_idx >= self.running.len() {
                break;
            }
            if self.running[r_idx]
                .block_table
                .ensure_capacity(target_tokens, &mut self.pool)
                .is_err()
            {
                r_idx += 1;
                continue;
            }

            let ns = &self.running[r_idx].namespace;
            let tokens_ref = &self.running[r_idx].all_tokens[..target_tokens];
            record_prefill_work(
                self.cfg.block_size_tokens,
                &self.metrics,
                &mut self.seen_prefix_blocks,
                ns,
                tokens_ref,
                computed,
                target_tokens,
            );
            let slice_tokens = self.running[r_idx].all_tokens[computed..target_tokens].to_vec();

            let s = &self.running[r_idx];
            if self.cfg.coalesce.enabled {
                self.coalescing.mark_leader_computing(s.seq_id, target_tokens);
            }
            let is_final_prefill = target_tokens == prompt_len;
            batch_seqs.push(ScheduledSeqInput {
                seq_id: s.seq_id,
                token_ids: slice_tokens,
                position_offset: computed,
                total_prompt_len: prompt_len,
                is_prefill_chunk: true,
                is_final_prefill_chunk: is_final_prefill,
                block_table: s.block_table.blocks().to_vec(),
                temperature: s.req.sampling.temperature,
                top_p: s.req.sampling.top_p,
                eos_token_id: s.req.eos_token_id,
            });
            scheduled_seq_ids.push(s.seq_id);
            token_budget -= num_new;
            r_idx += 1;
        }

        // 4. Admit waiting_ready sequences with RadixCache prefix matching.
        // If pool is above high watermark due to retained radix leaves, evict unpinned leaves first
        // so waiting sequences never deadlock behind stale cached KV blocks.
        if !self.waiting_ready.is_empty() && self.pool.is_high_watermark() {
            let target_used =
                ((self.pool.total_blocks() as f64) * self.cfg.kv_high_watermark) as usize;
            let excess = self.pool.used_blocks().saturating_sub(target_used) + 1;
            if let Ok(evicted) = self.radix.evict_blocks(excess, &mut self.pool) {
                if evicted > 0 {
                    self.metrics
                        .kv_evictions_total
                        .fetch_add(evicted as u64, Ordering::Relaxed);
                }
            }
        }

        let mut leaders_admitted_this_step = 0usize;
        while !self.waiting_ready.is_empty()
            && batch_seqs.len() < max_batch
            && token_budget > 0
            && (self.running.is_empty() || !self.pool.is_high_watermark())
        {
            let mut candidate = self.waiting_ready.pop_front().expect("non-empty");
            let prompt_len = candidate.req.prompt_tokens.len();

            let mut matched_radix = 0usize;
            let mut pending_pm = None;

            if self.cfg.enable_radix_cache && candidate.computed_tokens == 0 && prompt_len > 0 {
                let lookup_t0 = Instant::now();
                if let Ok(pm) =
                    self.radix
                        .match_prefix(&candidate.namespace, &candidate.req.prompt_tokens, &mut self.pool)
                {
                    self.metrics
                        .radix_lookup_us
                        .record_us(lookup_t0.elapsed().as_micros() as u64);
                    matched_radix = pm.matched_tokens;
                    pending_pm = Some(pm);
                }
            }

            // Release any temporary pin held for this follower once `match_prefix` has run.
            if let Some(pin) = self.temp_checkpoint_pins.remove(&candidate.seq_id) {
                self.radix.unpin_branch(pin);
            }

            // In-flight prefix coalescing gate: if this prompt shares a long uncached prefix with an
            // active prefilling leader in the same namespace, attach it as a follower instead of
            // duplicating prefill compute.
            if self.cfg.coalesce.enabled
                && self.cfg.enable_radix_cache
                && self.supports_external_paged_kv
                && !candidate.bypass_coalesce
                && candidate.computed_tokens == 0
            {
                let deadline_slack = candidate.req.agent.deadline_ms.map(|dl| {
                    (candidate.submitted_at_ms.saturating_add(dl)) as i64 - now_ms as i64
                });
                let is_burst = leaders_admitted_this_step > 0 || !self.waiting_ready.is_empty();
                match self.coalescing.evaluate_attachment(
                    &self.cfg.coalesce,
                    &candidate.namespace,
                    &candidate.req.prompt_tokens,
                    matched_radix,
                    chunk_cap.min(token_budget),
                    deadline_slack,
                    is_burst,
                ) {
                    CoalesceDecision::Coalesce {
                        leader_seq_id,
                        shared_tokens,
                    } => {
                        if let Some(pm) = pending_pm.take() {
                            for b in pm.block_ids {
                                let _ = self.pool.dec_ref(b);
                            }
                        }
                        let prio = if self.cfg.enable_agent_critical_path
                            && candidate.req.agent.has_dag_constraints()
                        {
                            self.dag.effective_priority(&candidate.req.request_id, now_ms)
                        } else {
                            i64::from(candidate.req.agent.priority.unwrap_or(0)) * 1_000
                        };
                        let cid = candidate.seq_id;
                        candidate.promised_coalesce_tokens = shared_tokens;
                        candidate.waited_leader_seq_id = Some(leader_seq_id);
                        self.waiting_coalesced.insert(cid, candidate);
                        self.coalescing
                            .attach_follower(cid, leader_seq_id, shared_tokens, prio);
                        self.metrics
                            .coalesced_requests_total
                            .fetch_add(1, Ordering::Relaxed);
                        self.metrics
                            .potential_reusable_tokens_total
                            .fetch_add(shared_tokens as u64, Ordering::Relaxed);
                        continue;
                    }
                    CoalesceDecision::RunIndependent {
                        bypassed_due_to_deadline,
                    } => {
                        if bypassed_due_to_deadline {
                            self.metrics
                                .coalesce_bypassed_deadline_total
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }

            // Record honest physical vs. potential prefix reuse at actual admission time.
            let promised = candidate.promised_coalesce_tokens;
            let waited_leader_sid = candidate.waited_leader_seq_id.take();
            candidate.promised_coalesce_tokens = 0;

            if let Some(pm) = pending_pm {
                // Leave at least 1 prompt token to evaluate on final prefill step to sample token 0.
                let max_reusable = prompt_len.saturating_sub(1);
                let actual_usable_tokens = if self.supports_external_paged_kv {
                    let usable_blocks =
                        pm.matched_tokens.min(max_reusable) / self.cfg.block_size_tokens;
                    usable_blocks * self.cfg.block_size_tokens
                } else {
                    0
                };

                if promised == 0 && pm.matched_tokens > 0 {
                    self.metrics
                        .potential_reusable_tokens_total
                        .fetch_add(pm.matched_tokens as u64, Ordering::Relaxed);
                }

                if actual_usable_tokens > 0 {
                    self.metrics.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                    self.metrics
                        .prefix_cached_tokens_reused
                        .fetch_add(actual_usable_tokens as u64, Ordering::Relaxed);
                } else {
                    self.metrics.prefix_cache_misses.fetch_add(1, Ordering::Relaxed);
                }

                if promised > 0 {
                    let avoided = actual_usable_tokens.min(promised);
                    if avoided > 0 {
                        self.metrics
                            .coalesced_tokens_avoided_total
                            .fetch_add(avoided as u64, Ordering::Relaxed);
                        self.metrics
                            .coalesced_tokens_saved_total
                            .fetch_add(avoided as u64, Ordering::Relaxed);
                    }
                    if avoided < promised {
                        if let Some(lsid) = waited_leader_sid {
                            self.coalescing.mark_evicted(lsid);
                        }
                        self.metrics
                            .coalesce_failed_attempts_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }

                if actual_usable_tokens > 0 {
                    let usable_blocks = actual_usable_tokens / self.cfg.block_size_tokens;
                    let used_prefix_blocks = pm.block_ids[..usable_blocks].to_vec();
                    for &unused in &pm.block_ids[usable_blocks..] {
                        let _ = self.pool.dec_ref(unused);
                    }
                    candidate.block_table = PagedBlockTable::from_prefix(
                        self.cfg.block_size_tokens,
                        used_prefix_blocks,
                        actual_usable_tokens,
                    );
                    candidate.prefix_hit_tokens = actual_usable_tokens;
                    candidate.computed_tokens = actual_usable_tokens;
                    if let Some(h) = pm.last_node {
                        self.radix.pin_branch(h);
                        candidate.radix_handle = Some(h);
                    }
                } else {
                    for b in pm.block_ids {
                        let _ = self.pool.dec_ref(b);
                    }
                }
            } else {
                self.metrics.prefix_cache_misses.fetch_add(1, Ordering::Relaxed);
                if promised > 0 {
                    if let Some(lsid) = waited_leader_sid {
                        self.coalescing.mark_evicted(lsid);
                    }
                    self.metrics
                        .coalesce_failed_attempts_total
                        .fetch_add(1, Ordering::Relaxed);
                }
            }

            let rem_prompt = prompt_len.saturating_sub(candidate.computed_tokens);
            let num_new = if rem_prompt == 0 {
                1
            } else {
                rem_prompt.min(chunk_cap).min(token_budget)
            };

            let target_tokens = candidate.computed_tokens + num_new;
            let needed_blocks = target_tokens
                .div_ceil(self.cfg.block_size_tokens)
                .saturating_sub(candidate.block_table.num_blocks());
            if needed_blocks > 0 && !self.ensure_free_blocks(needed_blocks, None) {
                // Restore candidate to waiting queue and stop admitting this step.
                self.cleanup_waiter_prefix(&mut candidate);
                self.waiting_ready.push_front(candidate);
                break;
            }
            if candidate
                .block_table
                .ensure_capacity(target_tokens, &mut self.pool)
                .is_err()
            {
                self.cleanup_waiter_prefix(&mut candidate);
                self.waiting_ready.push_front(candidate);
                break;
            }

            candidate.needs_radix_insert = true;
            if candidate.req.agent.has_dag_constraints() {
                self.dag.mark_running(&candidate.req.request_id);
            }

            if self.cfg.coalesce.enabled
                && self.cfg.enable_radix_cache
                && self.supports_external_paged_kv
                && prompt_len >= self.cfg.coalesce.min_shared_tokens
                && !candidate.bypass_coalesce
            {
                self.coalescing.register_leader(
                    candidate.seq_id,
                    candidate.namespace.clone(),
                    candidate.req.prompt_tokens.clone(),
                    candidate.computed_tokens,
                );
                self.coalescing
                    .mark_leader_computing(candidate.seq_id, target_tokens);
                leaders_admitted_this_step += 1;
            }

            record_prefill_work(
                self.cfg.block_size_tokens,
                &self.metrics,
                &mut self.seen_prefix_blocks,
                &candidate.namespace,
                &candidate.all_tokens[..target_tokens],
                candidate.computed_tokens,
                target_tokens,
            );

            let slice_tokens = candidate.all_tokens[candidate.computed_tokens..target_tokens].to_vec();
            let is_final_prefill = target_tokens >= prompt_len;
            batch_seqs.push(ScheduledSeqInput {
                seq_id: candidate.seq_id,
                token_ids: slice_tokens,
                position_offset: candidate.computed_tokens,
                total_prompt_len: prompt_len,
                is_prefill_chunk: true,
                is_final_prefill_chunk: is_final_prefill,
                block_table: candidate.block_table.blocks().to_vec(),
                temperature: candidate.req.sampling.temperature,
                top_p: candidate.req.sampling.top_p,
                eos_token_id: candidate.req.eos_token_id,
            });
            scheduled_seq_ids.push(candidate.seq_id);
            token_budget -= num_new;
            self.running.push(candidate);
        }

        // Post-admission coalescing sweep: if the leader filled `token_budget` (e.g. chunked prefill),
        // immediately attach remaining co-arriving followers in `waiting_ready` instead of leaving
        // them stranded or failing over mid-prefill without registered followers.
        if self.cfg.coalesce.enabled
            && self.cfg.enable_radix_cache
            && self.supports_external_paged_kv
            && !self.waiting_ready.is_empty()
            && !self.coalescing.is_empty()
        {
            let mut remaining_ready = std::collections::VecDeque::with_capacity(self.waiting_ready.len());
            while let Some(mut candidate) = self.waiting_ready.pop_front() {
                if !candidate.bypass_coalesce && candidate.computed_tokens == 0 {
                    let deadline_slack = candidate.req.agent.deadline_ms.map(|dl| {
                        (candidate.submitted_at_ms.saturating_add(dl)) as i64 - now_ms as i64
                    });
                    match self.coalescing.evaluate_attachment(
                        &self.cfg.coalesce,
                        &candidate.namespace,
                        &candidate.req.prompt_tokens,
                        0,
                        chunk_cap,
                        deadline_slack,
                        true,
                    ) {
                        CoalesceDecision::Coalesce {
                            leader_seq_id,
                            shared_tokens,
                        } => {
                            let prio = if self.cfg.enable_agent_critical_path
                                && candidate.req.agent.has_dag_constraints()
                            {
                                self.dag.effective_priority(&candidate.req.request_id, now_ms)
                            } else {
                                i64::from(candidate.req.agent.priority.unwrap_or(0)) * 1_000
                            };
                            let cid = candidate.seq_id;
                            candidate.promised_coalesce_tokens = shared_tokens;
                            candidate.waited_leader_seq_id = Some(leader_seq_id);
                            self.waiting_coalesced.insert(cid, candidate);
                            self.coalescing
                                .attach_follower(cid, leader_seq_id, shared_tokens, prio);
                            self.metrics
                                .coalesced_requests_total
                                .fetch_add(1, Ordering::Relaxed);
                            self.metrics
                                .potential_reusable_tokens_total
                                .fetch_add(shared_tokens as u64, Ordering::Relaxed);
                            continue;
                        }
                        CoalesceDecision::RunIndependent {
                            bypassed_due_to_deadline: true,
                        } => {
                            candidate.bypass_coalesce = true;
                            self.metrics
                                .coalesce_bypassed_deadline_total
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        CoalesceDecision::RunIndependent {
                            bypassed_due_to_deadline: false,
                        } => {}
                    }
                }
                remaining_ready.push_back(candidate);
            }
            self.waiting_ready = remaining_ready;
        }

        if batch_seqs.is_empty() {
            return None;
        }

        let prepare_us = step_start.elapsed().as_micros() as u64;
        self.metrics.scheduler_steps_total.fetch_add(1, Ordering::Relaxed);
        self.metrics
            .active_requests
            .store(self.running.len() as u64, Ordering::Relaxed);
        self.metrics.waiting_requests.store(
            (self.waiting_ready.len() + self.waiting_deps.len() + self.waiting_coalesced.len())
                as u64,
            Ordering::Relaxed,
        );

        Some(PreparedStep {
            batch: ExecutionBatch {
                step_id,
                sequences: batch_seqs,
            },
            scheduled_seq_ids,
            prepare_us,
            supports_external_paged_kv: self.supports_external_paged_kv,
        })
    }

    fn cleanup_waiter_prefix(&mut self, candidate: &mut SequenceState) {
        if let Some(h) = candidate.radix_handle.take() {
            self.radix.unpin_branch(h);
        }
        let _ = candidate.block_table.release_all(&mut self.pool);
        candidate.computed_tokens = 0;
        candidate.prefix_hit_tokens = 0;
    }

    /// Commits outputs from `ModelExecutor::execute_step`, streams tokens, updates RadixCache,
    /// and unblocks dependent DAG children. Returns `Vec<u64>` of finished sequence IDs.
    pub fn commit_step(&mut self, prepared: &PreparedStep, output: StepOutput) -> Vec<u64> {
        let commit_start = Instant::now();
        self.metrics
            .kernel_launch_us
            .record_us(output.kernel_launch_us);
        self.metrics
            .gpu_active_us_total
            .fetch_add(output.step_exec_us, Ordering::Relaxed);

        self.scratch_output_map.clear();
        for s_out in output.seq_outputs {
            self.scratch_output_map
                .insert(s_out.seq_id, s_out.sampled_token);
        }

        self.scratch_step_info.clear();
        for s_in in &prepared.batch.sequences {
            self.scratch_step_info.insert(
                s_in.seq_id,
                (
                    s_in.position_offset + s_in.token_ids.len(),
                    s_in.is_prefill_chunk && s_in.is_final_prefill_chunk,
                ),
            );
        }

        let mut finished_seq_ids = Vec::new();
        let mut completed_req_ids = Vec::new();
        let mut idx = 0usize;

        while idx < self.running.len() {
            let seq_id = self.running[idx].seq_id;
            let Some(&(next_computed, is_final_prefill)) = self.scratch_step_info.get(&seq_id)
            else {
                idx += 1;
                continue;
            };

            self.running[idx].computed_tokens = next_computed;
            if self.cfg.coalesce.enabled {
                let pending_cp = self
                    .coalescing
                    .pending_checkpoint_tokens(seq_id, next_computed);
                let mut cp_handle_opt = None;
                if pending_cp > 0 && self.cfg.enable_radix_cache {
                    let bonus = if self.cfg.enable_predictive_retention
                        && self.running[idx].req.agent.has_dag_constraints()
                    {
                        self.dag
                            .predictive_retention_bonus(&self.running[idx].req.request_id)
                            .max(5_000)
                    } else {
                        5_000
                    };
                    let cp_aligned =
                        (pending_cp / self.cfg.block_size_tokens) * self.cfg.block_size_tokens;
                    let cp_blocks_len = cp_aligned / self.cfg.block_size_tokens;
                    let blocks_slice = &self.running[idx].block_table.blocks()[..cp_blocks_len];
                    if let Ok(Some(h)) = self.radix.insert_prefix(
                        &self.running[idx].namespace,
                        &self.running[idx].all_tokens[..cp_aligned],
                        blocks_slice,
                        &mut self.pool,
                        bonus,
                    ) {
                        cp_handle_opt = Some(h);
                    }
                }
                let (_cp_tokens, released_fids) =
                    self.coalescing
                        .commit_leader_progress(seq_id, next_computed, cp_handle_opt);
                if !released_fids.is_empty() {
                    if let Some(h) = cp_handle_opt {
                        for &fid in &released_fids {
                            self.radix.pin_branch(h);
                            self.temp_checkpoint_pins.insert(fid, h);
                        }
                    }
                    for fid in released_fids.into_iter().rev() {
                        if let Some(mut follower) = self.waiting_coalesced.remove(&fid) {
                            follower.bypass_coalesce = true;
                            self.waiting_ready.push_front(follower);
                        }
                    }
                }
            }

            let sampled = self
                .scratch_output_map
                .get(&seq_id)
                .copied()
                .flatten();
            if let Some(tok) = sampled {
                let now = Instant::now();
                let s = &mut self.running[idx];
                let is_first = s.first_token_at.is_none();
                let elapsed_us = now.duration_since(s.submitted_at).as_micros() as u64;
                if is_first {
                    s.first_token_at = Some(now);
                    self.metrics.ttft_us.record_us(elapsed_us);
                    self.metrics.ttfb_us.record_us(elapsed_us);
                } else if let Some(prev) = s.last_token_at {
                    self.metrics
                        .itl_us
                        .record_us(now.duration_since(prev).as_micros() as u64);
                }
                s.last_token_at = Some(now);
                s.generated_tokens += 1;
                s.all_tokens.push(tok);
                self.metrics
                    .generated_tokens_total
                    .fetch_add(1, Ordering::Relaxed);

                let _ = s.tx.send(TokenEvent::Token {
                    token_id: tok,
                    is_first,
                    elapsed_us,
                });

                let hit_eos = tok == s.req.eos_token_id;
                let hit_max = s.generated_tokens >= s.req.sampling.max_tokens;
                if hit_eos || hit_max {
                    let finish_reason = if hit_eos { "stop" } else { "length" };
                    let ttft_us = s
                        .first_token_at
                        .map(|t| t.duration_since(s.submitted_at).as_micros() as u64)
                        .unwrap_or(elapsed_us);
                    let decode_span_us = elapsed_us.saturating_sub(ttft_us);
                    let tpot_us = if s.generated_tokens > 1 {
                        decode_span_us / (s.generated_tokens as u64 - 1)
                    } else {
                        0
                    };
                    self.metrics.tpot_us.record_us(tpot_us);
                    self.metrics.e2e_us.record_us(elapsed_us);
                    self.metrics.goodput.record(ttft_us, tpot_us);

                    let stats = RequestCompletionStats {
                        prompt_tokens: s.req.prompt_tokens.len(),
                        prefix_hit_tokens: s.prefix_hit_tokens,
                        generated_tokens: s.generated_tokens,
                        ttft_us,
                        tpot_us,
                        e2e_us: elapsed_us,
                        scheduler_overhead_us: s.scheduler_overhead_us + prepared.prepare_us,
                    };
                    let finished = self.running.remove(idx);
                    let fin_sid = finished.seq_id;
                    let tx_fin = finished.tx.clone();
                    if self.cfg.enable_radix_cache && finished.needs_radix_insert {
                        let bonus = if self.cfg.enable_predictive_retention
                            && finished.req.agent.has_dag_constraints()
                        {
                            self.dag
                                .predictive_retention_bonus(&finished.req.request_id)
                        } else {
                            0
                        };
                        let _ = self.radix.insert_prefix(
                            &finished.namespace,
                            &finished.all_tokens,
                            finished.block_table.blocks(),
                            &mut self.pool,
                            bonus,
                        );
                    }
                    completed_req_ids.push(finished.req.request_id.clone());
                    finished_seq_ids.push(fin_sid);
                    self.cleanup_sequence(finished);
                    self.handle_leader_removed(fin_sid, false, None);
                    self.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
                    let _ = tx_fin.send(TokenEvent::Finished {
                        finish_reason,
                        stats,
                    });
                    continue;
                }
            }

            if self.cfg.enable_radix_cache
                && is_final_prefill
                && self.running[idx].needs_radix_insert
            {
                let bonus = if self.cfg.enable_predictive_retention
                    && self.running[idx].req.agent.has_dag_constraints()
                {
                    self.dag
                        .predictive_retention_bonus(&self.running[idx].req.request_id)
                } else {
                    0
                };
                if let Ok(Some(h)) = self.radix.insert_prefix(
                    &self.running[idx].namespace,
                    &self.running[idx].req.prompt_tokens,
                    self.running[idx].block_table.blocks(),
                    &mut self.pool,
                    bonus,
                ) {
                    if let Some(old) = self.running[idx].radix_handle.replace(h) {
                        self.radix.unpin_branch(old);
                    }
                    self.radix.pin_branch(h);
                }
            }

            self.running[idx].scheduler_overhead_us += prepared.prepare_us;
            idx += 1;
        }

        // Unblock any dependent agent DAG children whose upstream dependencies completed.
        for rid in completed_req_ids {
            let unblocked = self.dag.mark_completed(&rid);
            for child_id in unblocked {
                if let Some(child_seq) = self.waiting_deps.remove(&child_id) {
                    self.waiting_ready.push_back(child_seq);
                }
            }
        }

        let total_step_cpu_us = prepared.prepare_us + commit_start.elapsed().as_micros() as u64;
        self.metrics.scheduler_step_us.record_us(total_step_cpu_us);
        self.metrics
            .active_requests
            .store(self.running.len() as u64, Ordering::Relaxed);
        self.metrics.waiting_requests.store(
            (self.waiting_ready.len() + self.waiting_deps.len() + self.waiting_coalesced.len())
                as u64,
            Ordering::Relaxed,
        );
        finished_seq_ids
    }

    /// Handles a GPU/executor step failure safely: fails active batch sequences, transitions any
    /// affected coalescing leaders to `Failed { LeaderErrored }`, promotes waiting followers, and
    /// releases all KV blocks cleanly without leaving stale scheduler state.
    pub fn on_step_failed(&mut self, prepared: &PreparedStep, err_msg: &str) -> Vec<u64> {
        let failed_set: FxHashSet<u64> = prepared.scheduled_seq_ids.iter().copied().collect();
        let mut removed_sids = Vec::new();
        let mut idx = 0usize;
        while idx < self.running.len() {
            let sid = self.running[idx].seq_id;
            if failed_set.contains(&sid) {
                let seq = self.running.remove(idx);
                let rid = seq.req.request_id.clone();
                let _ = seq
                    .tx
                    .send(TokenEvent::Error(RequestError::ExecutionFailed(
                        err_msg.to_string(),
                    )));
                self.cleanup_sequence(seq);
                self.handle_leader_removed(sid, true, Some(PrefixFailureReason::LeaderErrored));
                self.cancel_dag_node(&rid);
                removed_sids.push(sid);
            } else {
                idx += 1;
            }
        }
        self.metrics
            .active_requests
            .store(self.running.len() as u64, Ordering::Relaxed);
        self.metrics.waiting_requests.store(
            (self.waiting_ready.len() + self.waiting_deps.len() + self.waiting_coalesced.len())
                as u64,
            Ordering::Relaxed,
        );
        removed_sids
    }

    fn cancel_dag_node(&mut self, request_id: &str) {
        let cascaded = self.dag.mark_failed_or_cancelled(request_id, false);
        for cid in cascaded {
            if let Some(child) = self.waiting_deps.remove(&cid) {
                let _ = child.tx.send(TokenEvent::Error(RequestError::Cancelled));
                self.cleanup_sequence(child);
                self.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Tracks newly computed prefill tokens and detects redundant full-block recomputation
/// within the same `CacheNamespaceKey` for empirical evaluation.
fn record_prefill_work(
    bs: usize,
    metrics: &inference_metrics::MetricsRegistry,
    seen_prefix_blocks: &mut FxHashSet<u64>,
    ns: &CacheNamespaceKey,
    tokens_up_to_target: &[u32],
    old_computed: usize,
    new_computed: usize,
) {
    let delta = new_computed.saturating_sub(old_computed);
    if delta == 0 {
        return;
    }
    metrics
        .prefill_tokens_computed_total
        .fetch_add(delta as u64, Ordering::Relaxed);

    let first_new_block = old_computed / bs;
    let last_full_block = new_computed / bs;
    if last_full_block <= first_new_block {
        return;
    }

    let mut h = FxHasher::default();
    ns.hash(&mut h);
    for blk_idx in 0..last_full_block {
        let start = blk_idx * bs;
        tokens_up_to_target[start..start + bs].hash(&mut h);
        if blk_idx >= first_new_block {
            let block_chain_hash = h.finish();
            if !seen_prefix_blocks.insert(block_chain_hash) {
                metrics
                    .redundant_prefill_tokens_total
                    .fetch_add(bs as u64, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod coalescing_tests {
    use super::*;
    use inference_agent::AgentMetadata;
    use inference_executor::{
        GpuProfile, ModelExecutor, ModelPreset, SimulatedGpuExecutor, SimulationTimingMode,
    };
    use inference_memory::BlockConfig;
    use inference_metrics::MetricsRegistry;

    use crate::request::SamplingParams;

    fn make_sched(cfg: SchedulerConfig, num_blocks: usize) -> ContinuousBatchScheduler {
        let pool = BlockPool::new(
            BlockConfig::qwen3_0_6b(num_blocks, cfg.block_size_tokens),
            cfg.kv_high_watermark,
        );
        ContinuousBatchScheduler::new(cfg, pool, Arc::new(MetricsRegistry::default()), true)
    }

    fn make_sub(
        id: &str,
        prompt_tokens: Vec<u32>,
        agent: AgentMetadata,
    ) -> (PendingSubmission, mpsc::UnboundedReceiver<TokenEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (
            PendingSubmission {
                req: InferenceRequest {
                    request_id: id.to_string(),
                    prompt_tokens,
                    sampling: SamplingParams {
                        max_tokens: 4,
                        ..Default::default()
                    },
                    eos_token_id: 256,
                    agent,
                },
                tx,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                submitted_at: Instant::now(),
            },
            rx,
        )
    }

    #[test]
    fn burst_coalescing_eliminates_redundant_prefill_tokens() {
        let cfg = SchedulerConfig {
            block_size_tokens: 16,
            max_prefill_tokens_per_step: 2048,
            ..Default::default()
        };
        let mut sched = make_sched(cfg, 2048);
        let exec = SimulatedGpuExecutor::new(
            ModelPreset::Qwen3_0_6B,
            GpuProfile::H100_80GB,
            SimulationTimingMode::ZeroDelay,
            2048,
            16,
            true,
        );

        let shared: Vec<u32> = (10..522).collect();
        let mut rxs = Vec::new();
        for i in 0..8 {
            let mut toks = shared.clone();
            toks.extend((1000 + i * 32)..(1000 + i * 32 + 32));
            let (sub, rx) = make_sub(&format!("req-{i}"), toks, AgentMetadata::default());
            sched.admit(sub);
            rxs.push(rx);
        }

        while let Some(prep) = sched.prepare_step() {
            let out = exec.execute_step(&prep.batch).unwrap();
            let _ = sched.commit_step(&prep, out);
        }

        let snap = sched.metrics.snapshot();
        assert_eq!(snap.requests_completed, 8);
        assert_eq!(snap.coalesced_requests_total, 7);
        assert_eq!(snap.prefix_cache_hits, 7);
        assert_eq!(snap.redundant_prefill_tokens_total, 0);
        assert_eq!(snap.prefix_cached_tokens_reused, 7 * 512);
    }

    #[test]
    fn tenant_isolation_blocks_cross_tenant_coalescing() {
        let cfg = SchedulerConfig {
            block_size_tokens: 16,
            ..Default::default()
        };
        let mut sched = make_sched(cfg, 512);
        let exec = SimulatedGpuExecutor::new(
            ModelPreset::Qwen3_0_6B,
            GpuProfile::H100_80GB,
            SimulationTimingMode::ZeroDelay,
            512,
            16,
            true,
        );

        let prompt: Vec<u32> = (10..266).collect();
        let (s1, _r1) = make_sub(
            "t1",
            prompt.clone(),
            AgentMetadata {
                tenant_id: Some("tenant-alpha".into()),
                ..Default::default()
            },
        );
        let (s2, _r2) = make_sub(
            "t2",
            prompt,
            AgentMetadata {
                tenant_id: Some("tenant-beta".into()),
                ..Default::default()
            },
        );
        sched.admit(s1);
        sched.admit(s2);

        while let Some(prep) = sched.prepare_step() {
            let out = exec.execute_step(&prep.batch).unwrap();
            let _ = sched.commit_step(&prep, out);
        }

        let snap = sched.metrics.snapshot();
        assert_eq!(snap.coalesced_requests_total, 0);
        assert_eq!(snap.prefix_cache_hits, 0);
    }

    #[test]
    fn leader_cancellation_mid_prefill_promotes_follower_cleanly() {
        let cfg = SchedulerConfig {
            block_size_tokens: 16,
            max_prefill_tokens_per_step: 128,
            chunked_prefill_policy: ChunkedPrefillPolicy::SequentialFixed(128),
            ..Default::default()
        };
        let mut sched = make_sched(cfg, 512);
        let exec = SimulatedGpuExecutor::new(
            ModelPreset::Qwen3_0_6B,
            GpuProfile::H100_80GB,
            SimulationTimingMode::ZeroDelay,
            512,
            16,
            true,
        );

        let shared: Vec<u32> = (10..522).collect();
        let (s0, _r0) = make_sub(
            "leader",
            [shared.clone(), vec![900; 32]].concat(),
            AgentMetadata::default(),
        );
        let leader_cancel = Arc::clone(&s0.cancel_flag);
        let (s1, mut r1) = make_sub(
            "f1",
            [shared.clone(), vec![901; 32]].concat(),
            AgentMetadata::default(),
        );
        let (s2, mut r2) = make_sub(
            "f2",
            [shared, vec![902; 32]].concat(),
            AgentMetadata::default(),
        );

        sched.admit(s0);
        sched.admit(s1);
        sched.admit(s2);

        let p1 = sched.prepare_step().unwrap();
        let o1 = exec.execute_step(&p1.batch).unwrap();
        sched.commit_step(&p1, o1);
        leader_cancel.store(true, Ordering::Release);

        while let Some(prep) = sched.prepare_step() {
            let out = exec.execute_step(&prep.batch).unwrap();
            let _ = sched.commit_step(&prep, out);
        }

        let snap = sched.metrics.snapshot();
        assert_eq!(snap.coalesce_leader_failovers_total, 1);
        assert_eq!(snap.requests_completed, 2);
        assert!(r1.try_recv().is_ok());
        assert!(r2.try_recv().is_ok());
    }

    #[test]
    fn tight_deadline_follower_bypasses_coalescing() {
        let cfg = SchedulerConfig {
            block_size_tokens: 16,
            max_prefill_tokens_per_step: 512,
            chunked_prefill_policy: ChunkedPrefillPolicy::SequentialFixed(256),
            ..Default::default()
        };
        let mut sched = make_sched(cfg, 512);
        let exec = SimulatedGpuExecutor::new(
            ModelPreset::Qwen3_0_6B,
            GpuProfile::H100_80GB,
            SimulationTimingMode::ZeroDelay,
            512,
            16,
            true,
        );
        let shared: Vec<u32> = (10..1034).collect();

        let (s0, _r0) = make_sub(
            "l0",
            [shared.clone(), vec![1; 16]].concat(),
            AgentMetadata::default(),
        );
        sched.admit(s0);
        let p0 = sched.prepare_step().unwrap();
        let o0 = exec.execute_step(&p0.batch).unwrap();
        sched.commit_step(&p0, o0);

        let (s1, _r1) = make_sub(
            "urgent",
            [shared, vec![2; 16]].concat(),
            AgentMetadata {
                deadline_ms: Some(1),
                ..Default::default()
            },
        );
        sched.admit(s1);

        let prep = sched.prepare_step().unwrap();
        assert_eq!(prep.batch.sequences.len(), 2);
        assert_eq!(sched.metrics.snapshot().coalesce_bypassed_deadline_total, 1);
    }

    #[test]
    fn honest_telemetry_tracks_physical_vs_avoided_vs_failed_coalescing() {
        // 1. Successful coalescing across chunked prefill boundaries with 3-token Qwen3 chat header.
        let cfg = SchedulerConfig {
            block_size_tokens: 16,
            max_prefill_tokens_per_step: 512,
            chunked_prefill_policy: ChunkedPrefillPolicy::SequentialFixed(256),
            ..Default::default()
        };
        let mut sched = make_sched(cfg, 1024);
        let exec = SimulatedGpuExecutor::new(
            ModelPreset::Qwen3_0_6B,
            GpuProfile::H100_80GB,
            SimulationTimingMode::ZeroDelay,
            1024,
            16,
            true,
        );

        let mut shared = vec![151_644u32, 872, 198];
        shared.extend(100..617); // 520 tokens -> aligned checkpoint = 512
        for i in 0..4 {
            let mut toks = shared.clone();
            toks.extend((2000 + i * 24)..(2000 + i * 24 + 24));
            let (sub, _) = make_sub(&format!("bpe-{i}"), toks, AgentMetadata::default());
            sched.admit(sub);
        }
        // Plus a distinct-prefix prompt starting with the same 3-token Qwen3 chat header [151644, 872, 198]
        let mut distinct = vec![151_644u32, 872, 198];
        distinct.extend(9000..9300);
        let (sub_d, _) = make_sub("distinct", distinct, AgentMetadata::default());
        sched.admit(sub_d);

        while let Some(prep) = sched.prepare_step() {
            let out = exec.execute_step(&prep.batch).unwrap();
            let _ = sched.commit_step(&prep, out);
        }

        let snap = sched.metrics.snapshot();
        assert_eq!(snap.requests_completed, 5);
        assert_eq!(snap.coalesced_requests_total, 3);
        assert_eq!(snap.prefix_cache_hits, 3);
        assert_eq!(snap.coalesced_tokens_avoided_total, 3 * 512);
        assert_eq!(snap.coalesced_tokens_saved_total, 3 * 512);
        assert_eq!(snap.prefix_cached_tokens_reused, 3 * 512);
        assert_eq!(snap.potential_reusable_tokens_total, 3 * 512);
        assert_eq!(snap.coalesce_failed_attempts_total, 0);
        assert_eq!(snap.redundant_prefill_tokens_total, 0);
        assert_eq!(
            snap.prompt_tokens_total,
            snap.prefill_tokens_computed_total + snap.prefix_cached_tokens_reused
        );

        // 2. Progress-aware wait guard under Adaptive chunking: follower attaches and stays
        // attached without premature expiry as long as the leader progresses forward.
        use crate::config::CoalesceConfig;
        let cfg_exp = SchedulerConfig {
            block_size_tokens: 16,
            max_prefill_tokens_per_step: 128,
            chunked_prefill_policy: ChunkedPrefillPolicy::Adaptive,
            coalesce: CoalesceConfig {
                min_shared_tokens: 128,
                max_wait_steps: 3,
                benefit_ratio: 1.0,
                min_adaptive_chunk_tokens: 64,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut sched_exp = make_sched(cfg_exp, 512);
        let p384: Vec<u32> = (10..400).collect(); // aligned shared prefix = 384 tokens
        for b_idx in 0..4 {
            let (blk, _) = make_sub(
                &format!("blk-{b_idx}"),
                ((5000 + b_idx * 32)..(5000 + b_idx * 32 + 16)).collect(),
                AgentMetadata {
                    priority: Some(20),
                    ..Default::default()
                },
            );
            sched_exp.admit(blk);
        }
        let (sl, _) = make_sub("leader", p384.clone(), AgentMetadata::default());
        let (sf, _) = make_sub("follower", p384.clone(), AgentMetadata::default());
        let (sf_cancel, _) = make_sub("follower-cancelled", p384, AgentMetadata::default());
        let sf_cancel_flag = Arc::clone(&sf_cancel.cancel_flag);
        sched_exp.admit(sl);
        sched_exp.admit(sf);
        sched_exp.admit(sf_cancel);

        // Step 1: followers attach; cancel `sf_cancel` before leader finishes.
        let p1 = sched_exp.prepare_step().unwrap();
        let o1 = exec.execute_step(&p1.batch).unwrap();
        sched_exp.commit_step(&p1, o1);
        sf_cancel_flag.store(true, Ordering::Release);

        while let Some(prep) = sched_exp.prepare_step() {
            let out = exec.execute_step(&prep.batch).unwrap();
            let _ = sched_exp.commit_step(&prep, out);
        }
        let s_exp = sched_exp.metrics.snapshot();
        assert_eq!(s_exp.coalesced_requests_total, 2);
        // `sf_cancel` records 1 failed attempt (0 avoided tokens); `sf` rides progress-aware guard cleanly!
        assert_eq!(s_exp.coalesce_failed_attempts_total, 1);
        assert_eq!(s_exp.coalesced_tokens_avoided_total, 384);
        assert_eq!(s_exp.coalesced_tokens_saved_total, 384);
    }

    #[test]
    fn explicit_prefix_lifecycle_transitions_and_stall_expiry() {
        let cfg = SchedulerConfig {
            block_size_tokens: 16,
            max_prefill_tokens_per_step: 256,
            chunked_prefill_policy: ChunkedPrefillPolicy::SequentialFixed(256),
            ..Default::default()
        };
        let mut sched = make_sched(cfg, 512);
        let exec = SimulatedGpuExecutor::new(
            ModelPreset::Qwen3_0_6B,
            GpuProfile::H100_80GB,
            SimulationTimingMode::ZeroDelay,
            512,
            16,
            true,
        );

        let mut shared = vec![151_644u32, 872, 198];
        shared.extend(100..617); // 520 tokens -> 512 aligned
        let (sl, _) = make_sub("leader", [shared.clone(), vec![1; 16]].concat(), AgentMetadata::default());
        let (sf, _) = make_sub("follower", [shared.clone(), vec![2; 16]].concat(), AgentMetadata::default());
        sched.admit(sl);
        sched.admit(sf);

        // Step 1 prepare transitions leader -> Computing { 0 -> 256 }
        let p1 = sched.prepare_step().unwrap();
        let leader_sid = p1.batch.sequences[0].seq_id;
        assert_eq!(
            sched.coalescing_state(leader_sid),
            Some(&SharedPrefixState::Computing {
                computed_tokens: 0,
                target_tokens: 256
            })
        );
        let o1 = exec.execute_step(&p1.batch).unwrap();
        sched.commit_step(&p1, o1);

        // Step 2 completes 512 tokens -> Ready { ready_tokens: 512, radix_handle: Some(...) }
        let p2 = sched.prepare_step().unwrap();
        assert_eq!(
            sched.coalescing_state(leader_sid),
            Some(&SharedPrefixState::Computing {
                computed_tokens: 256,
                target_tokens: 512
            })
        );
        let o2 = exec.execute_step(&p2.batch).unwrap();
        sched.commit_step(&p2, o2);
        assert!(matches!(
            sched.coalescing_state(leader_sid),
            Some(&SharedPrefixState::Ready {
                ready_tokens: 512,
                radix_handle: Some(_)
            })
        ));

        while let Some(prep) = sched.prepare_step() {
            let out = exec.execute_step(&prep.batch).unwrap();
            let _ = sched.commit_step(&prep, out);
        }
        assert_eq!(sched.metrics.snapshot().coalesced_tokens_avoided_total, 512);

        // Direct tracker test: stalled leader (`computed == 0` across >2 ticks) expires, whereas
        // actively progressing leader does not.
        let mut tracker = InFlightPrefixTracker::new(16);
        let ns = CacheNamespaceKey::default_for_model("qwen3-8b");
        tracker.register_leader(1, ns.clone(), shared.clone(), 0);
        assert_eq!(tracker.leader_state(1), Some(&SharedPrefixState::Reserved));
        tracker.attach_follower(2, 1, 512, 0);
        assert!(tracker.tick_and_release_expired(2, 128).is_empty()); // stalled=1
        assert!(tracker.tick_and_release_expired(2, 128).is_empty()); // stalled=2
        assert_eq!(tracker.tick_and_release_expired(2, 128), vec![2]); // stalled=3 > 2 -> expired!

        // Test `on_step_failed` transitions Computing leader -> Failed { LeaderErrored }
        let mut sched_err = make_sched(SchedulerConfig::default(), 256);
        let (se, mut re) = make_sub("err-leader", shared.clone(), AgentMetadata::default());
        let (se_f, mut re_f) = make_sub("err-follower", shared, AgentMetadata::default());
        sched_err.admit(se);
        sched_err.admit(se_f);
        let pe = sched_err.prepare_step().unwrap();
        let err_sid = pe.batch.sequences[0].seq_id;
        let removed = sched_err.on_step_failed(&pe, "simulated CUDA failure");
        assert_eq!(removed, vec![err_sid]);
        assert_eq!(
            sched_err.coalescing_state(err_sid),
            Some(&SharedPrefixState::Failed {
                reason: PrefixFailureReason::LeaderErrored
            })
        );
        assert!(matches!(
            re.try_recv(),
            Ok(TokenEvent::Error(RequestError::ExecutionFailed(_)))
        ));
        // Follower promoted cleanly instead of dying silently
        let _p_promoted = sched_err.prepare_step().unwrap();
        assert!(re_f.try_recv().is_err());
    }

    #[test]
    fn stress_c32_c64_c128_burst_coalescing_zero_redundant_prefill() {
        for concurrency in [32usize, 64, 128] {
            let mut cfg = SchedulerConfig {
                block_size_tokens: 16,
                max_batch_size: 256,
                max_prefill_tokens_per_step: 512,
                chunked_prefill_policy: ChunkedPrefillPolicy::Adaptive,
                ..Default::default()
            };
            cfg.coalesce.min_shared_tokens = 128;
            cfg.coalesce.max_wait_steps = 8;

            let total_blocks = 2048;
            let mut sched = make_sched(cfg, total_blocks);
            let exec = SimulatedGpuExecutor::new(
                ModelPreset::Qwen3_0_6B,
                GpuProfile::H100_80GB,
                SimulationTimingMode::ZeroDelay,
                total_blocks,
                16,
                true,
            );

            // Real Qwen3 BPE-style 3-token header + 1536 shared prefix + 28-token suffix.
            let mut shared = vec![151_644u32, 872, 198];
            shared.extend(100..1633); // 1536 tokens = 96 blocks
            assert_eq!(shared.len(), 1536);

            for i in 0..concurrency {
                let mut toks = shared.clone();
                toks.extend((5000 + i as u32 * 32)..(5000 + i as u32 * 32 + 28));
                let (sub, _) = make_sub(&format!("c{concurrency}-{i}"), toks, AgentMetadata::default());
                sched.admit(sub);
            }

            while let Some(prep) = sched.prepare_step() {
                let out = exec.execute_step(&prep.batch).unwrap();
                let _ = sched.commit_step(&prep, out);
            }

            let snap = sched.metrics.snapshot();
            assert_eq!(snap.requests_completed, concurrency as u64);
            assert_eq!(snap.coalesced_requests_total, (concurrency - 1) as u64);
            assert_eq!(snap.prefix_cache_hits, (concurrency - 1) as u64);
            assert_eq!(snap.coalesce_failed_attempts_total, 0);
            assert_eq!(snap.redundant_prefill_tokens_total, 0);
            assert_eq!(
                snap.coalesced_tokens_avoided_total,
                ((concurrency - 1) * 1536) as u64
            );
            assert_eq!(
                snap.prompt_tokens_total,
                snap.prefill_tokens_computed_total + snap.prefix_cached_tokens_reused
            );
            // Evict all retained leaves and verify zero block leaks
            let _ = sched.radix.evict_blocks(total_blocks, &mut sched.pool);
            assert_eq!(sched.pool.free_blocks(), total_blocks);
        }
    }

    #[test]
    fn multi_failover_leader_cancellation_chain_preserves_coalescing() {
        let cfg = SchedulerConfig {
            block_size_tokens: 16,
            max_prefill_tokens_per_step: 128,
            chunked_prefill_policy: ChunkedPrefillPolicy::SequentialFixed(128),
            ..Default::default()
        };
        let mut sched = make_sched(cfg, 1024);
        let exec = SimulatedGpuExecutor::new(
            ModelPreset::Qwen3_0_6B,
            GpuProfile::H100_80GB,
            SimulationTimingMode::ZeroDelay,
            1024,
            16,
            true,
        );

        let mut shared = vec![151_644u32, 872, 198];
        shared.extend(10..522); // 515 tokens -> 512 aligned
        let mut cancels = Vec::new();
        for i in 0..5 {
            let mut toks = shared.clone();
            toks.extend(vec![900 + i as u32; 24]);
            let (sub, _) = make_sub(
                &format!("chain-{i}"),
                toks,
                AgentMetadata {
                    priority: Some(10 - i),
                    ..Default::default()
                },
            );
            cancels.push(Arc::clone(&sub.cancel_flag));
            sched.admit(sub);
        }

        // Step 1: Leader 0 runs chunk 0; followers 1..4 attach. Cancel Leader 0.
        let p1 = sched.prepare_step().unwrap();
        let l0 = p1.batch.sequences[0].seq_id;
        let o1 = exec.execute_step(&p1.batch).unwrap();
        sched.commit_step(&p1, o1);
        cancels[0].store(true, Ordering::Release);

        // Step 2: Leader 1 promoted & runs chunk 0. Cancel Leader 1 too!
        let p2 = sched.prepare_step().unwrap();
        assert_eq!(
            sched.coalescing_state(l0),
            Some(&SharedPrefixState::Failed {
                reason: PrefixFailureReason::LeaderCancelled
            })
        );
        let l1 = p2.batch.sequences[0].seq_id;
        assert_ne!(l1, l0);
        let o2 = exec.execute_step(&p2.batch).unwrap();
        sched.commit_step(&p2, o2);
        cancels[1].store(true, Ordering::Release);

        while let Some(prep) = sched.prepare_step() {
            let out = exec.execute_step(&prep.batch).unwrap();
            let _ = sched.commit_step(&prep, out);
        }

        let snap = sched.metrics.snapshot();
        assert_eq!(snap.coalesce_leader_failovers_total, 2);
        assert_eq!(snap.requests_cancelled, 2);
        assert_eq!(snap.requests_completed, 3);
        assert_eq!(snap.prefix_cache_hits, 2);
        assert_eq!(snap.prefix_cached_tokens_reused, 2 * 512);
        let _ = sched.radix.evict_blocks(1024, &mut sched.pool);
        assert_eq!(sched.pool.free_blocks(), 1024);
    }

    #[test]
    fn tight_kv_memory_pressure_eviction_and_preemption_stress() {
        let mut cfg = SchedulerConfig {
            block_size_tokens: 16,
            max_batch_size: 16,
            max_prefill_tokens_per_step: 512,
            kv_high_watermark: 0.75,
            ..Default::default()
        };
        cfg.coalesce.min_shared_tokens = 128;

        // Only 64 total blocks (`1024` tokens total KV pool) while running 12 bursts of ~280 tokens
        // (18 blocks each = 216 peak blocks if un-evicted), forcing continuous eviction & preemption.
        let total_blocks = 64;
        let mut sched = make_sched(cfg, total_blocks);
        let exec = SimulatedGpuExecutor::new(
            ModelPreset::Qwen3_0_6B,
            GpuProfile::H100_80GB,
            SimulationTimingMode::ZeroDelay,
            total_blocks,
            16,
            true,
        );

        let mut shared = vec![151_644u32, 872, 198];
        shared.extend(100..353); // 256 tokens = 16 blocks shared prefix
        for wave in 0..3 {
            for i in 0..4 {
                let mut toks = shared.clone();
                toks.extend((7000 + (wave * 10 + i) * 32)..(7000 + (wave * 10 + i) * 32 + 24));
                let (sub, _) = make_sub(&format!("tight-{wave}-{i}"), toks, AgentMetadata::default());
                sched.admit(sub);
            }
            for _ in 0..10 {
                if let Some(prep) = sched.prepare_step() {
                    let out = exec.execute_step(&prep.batch).unwrap();
                    let _ = sched.commit_step(&prep, out);
                }
            }
        }
        while let Some(prep) = sched.prepare_step() {
            let out = exec.execute_step(&prep.batch).unwrap();
            let _ = sched.commit_step(&prep, out);
        }

        let snap = sched.metrics.snapshot();
        assert_eq!(snap.requests_completed, 12);
        let _ = sched.radix.evict_blocks(total_blocks, &mut sched.pool);
        assert_eq!(sched.pool.free_blocks(), total_blocks);
    }
}
