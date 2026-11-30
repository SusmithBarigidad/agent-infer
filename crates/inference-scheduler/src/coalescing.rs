use inference_cache::{CacheNamespaceKey, RadixNodeHandle};
use rustc_hash::FxHashMap;

use crate::config::CoalesceConfig;
use crate::policy::ActiveLeaderObservation;

/// Reason an in-flight shared-prefix leader aborted or lost residency before satisfying followers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixFailureReason {
    LeaderCancelled,
    LeaderPreempted,
    LeaderErrored,
}

/// Explicit lifecycle states for an in-flight shared-prefix computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharedPrefixState {
    Reserved,
    Computing {
        computed_tokens: usize,
        target_tokens: usize,
    },
    Ready {
        ready_tokens: usize,
        radix_handle: Option<RadixNodeHandle>,
    },
    Failed {
        reason: PrefixFailureReason,
    },
    Evicted,
}

#[derive(Debug, Clone)]
pub struct InFlightLeader {
    pub seq_id: u64,
    pub namespace: CacheNamespaceKey,
    pub prompt_tokens: Vec<u32>,
    pub computed_tokens: usize,
    pub last_observed_computed: usize,
    pub max_checkpoint_tokens: usize,
    pub follower_seq_ids: Vec<u64>,
    pub state: SharedPrefixState,
}

#[derive(Debug, Clone)]
pub struct CoalescedFollowerMeta {
    pub seq_id: u64,
    pub leader_seq_id: u64,
    pub shared_tokens: usize,
    pub waited_steps: usize,
    pub stalled_steps: usize,
    pub priority_score: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoalesceDecision {
    /// Attach follower to `leader_seq_id` until `shared_tokens` is committed into RadixCache.
    Coalesce {
        leader_seq_id: u64,
        shared_tokens: usize,
    },
    /// Run independent prefill immediately.
    RunIndependent { bypassed_due_to_deadline: bool },
}

/// Tracks active prefill leaders, explicit prefix lifecycle transitions, and waiting followers
/// within strict `CacheNamespaceKey` boundaries.
pub struct InFlightPrefixTracker {
    block_size: usize,
    leaders: FxHashMap<u64, InFlightLeader>,
    followers: FxHashMap<u64, CoalescedFollowerMeta>,
    terminal_states: FxHashMap<u64, SharedPrefixState>,
}

impl InFlightPrefixTracker {
    pub fn new(block_size: usize) -> Self {
        Self {
            block_size: block_size.max(1),
            leaders: FxHashMap::default(),
            followers: FxHashMap::default(),
            terminal_states: FxHashMap::default(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.leaders.is_empty() && self.followers.is_empty()
    }

    pub fn leader_state(&self, seq_id: u64) -> Option<&SharedPrefixState> {
        self.leaders
            .get(&seq_id)
            .map(|l| &l.state)
            .or_else(|| self.terminal_states.get(&seq_id))
    }

    pub fn follower_count_for_leader(&self, leader_seq_id: u64) -> usize {
        self.leaders
            .get(&leader_seq_id)
            .map_or(0, |l| l.follower_seq_ids.len())
    }

    pub fn register_leader(
        &mut self,
        seq_id: u64,
        namespace: CacheNamespaceKey,
        prompt_tokens: Vec<u32>,
        computed_tokens: usize,
    ) {
        self.terminal_states.remove(&seq_id);
        self.leaders.insert(
            seq_id,
            InFlightLeader {
                seq_id,
                namespace,
                prompt_tokens,
                computed_tokens,
                last_observed_computed: computed_tokens,
                max_checkpoint_tokens: 0,
                follower_seq_ids: Vec::new(),
                state: SharedPrefixState::Reserved,
            },
        );
    }

    /// Transitions an admitted or continuing leader into `SharedPrefixState::Computing`.
    pub fn mark_leader_computing(&mut self, seq_id: u64, target_tokens: usize) {
        if let Some(l) = self.leaders.get_mut(&seq_id) {
            l.state = SharedPrefixState::Computing {
                computed_tokens: l.computed_tokens,
                target_tokens,
            };
        }
    }

    /// Records `SharedPrefixState::Evicted` if a follower wakes up from `Ready` after eviction.
    pub fn mark_evicted(&mut self, leader_seq_id: u64) {
        if let Some(l) = self.leaders.get_mut(&leader_seq_id) {
            l.state = SharedPrefixState::Evicted;
        } else {
            self.record_terminal(leader_seq_id, SharedPrefixState::Evicted);
        }
    }

    fn record_terminal(&mut self, seq_id: u64, state: SharedPrefixState) {
        if self.terminal_states.len() >= 1024 {
            self.terminal_states.clear();
        }
        self.terminal_states.insert(seq_id, state);
    }

    /// Finds the best active in-flight leader in `ns` sharing at least `min_shared_tokens`
    /// block-aligned tokens beyond `already_radix_matched`.
    pub fn find_best_leader(
        &self,
        min_shared_tokens: usize,
        ns: &CacheNamespaceKey,
        tokens: &[u32],
        already_radix_matched: usize,
    ) -> Option<ActiveLeaderObservation> {
        if tokens.len() < min_shared_tokens {
            return None;
        }
        let mut best: Option<ActiveLeaderObservation> = None;
        for leader in self.leaders.values() {
            if &leader.namespace != ns {
                continue;
            }
            if matches!(
                leader.state,
                SharedPrefixState::Failed { .. } | SharedPrefixState::Evicted
            ) {
                continue;
            }
            let lcp = common_prefix_len(&leader.prompt_tokens, tokens);
            let shared_aligned = (lcp / self.block_size) * self.block_size;
            if shared_aligned < min_shared_tokens || shared_aligned <= already_radix_matched {
                continue;
            }
            let leader_rem = shared_aligned.saturating_sub(leader.computed_tokens);
            if leader_rem == 0 {
                continue;
            }
            let better = match best {
                None => true,
                Some(b) => {
                    shared_aligned > b.shared_tokens
                        || (shared_aligned == b.shared_tokens
                            && leader_rem < b.remaining_tokens_to_shared)
                }
            };
            if better {
                best = Some(ActiveLeaderObservation {
                    seq_id: leader.seq_id,
                    shared_tokens: shared_aligned,
                    remaining_tokens_to_shared: leader_rem,
                    waiting_followers: leader.follower_seq_ids.len(),
                });
            }
        }
        best
    }

    /// Evaluates whether a waiting request should coalesce onto an active leader in the same
    /// `CacheNamespaceKey`, or bypass coalescing and prefill independently.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_attachment(
        &self,
        cfg: &CoalesceConfig,
        ns: &CacheNamespaceKey,
        tokens: &[u32],
        already_radix_matched: usize,
        prefill_budget: usize,
        deadline_slack_ms: Option<i64>,
        is_burst_coarrival: bool,
    ) -> CoalesceDecision {
        if !cfg.enabled || tokens.len() < cfg.min_shared_tokens {
            return CoalesceDecision::RunIndependent {
                bypassed_due_to_deadline: false,
            };
        }

        let Some(leader) =
            self.find_best_leader(cfg.min_shared_tokens, ns, tokens, already_radix_matched)
        else {
            return CoalesceDecision::RunIndependent {
                bypassed_due_to_deadline: false,
            };
        };
        let leader_seq_id = leader.seq_id;
        let shared_tokens = leader.shared_tokens;
        let leader_rem = leader.remaining_tokens_to_shared;

        let effective_budget = prefill_budget.max(1);
        let est_wait_steps = leader_rem.div_ceil(effective_budget);
        if est_wait_steps > cfg.max_wait_steps {
            return CoalesceDecision::RunIndependent {
                bypassed_due_to_deadline: false,
            };
        }

        let max_beneficial_rem = ((shared_tokens as f64) * cfg.benefit_ratio) as usize;
        if !is_burst_coarrival && leader_rem > max_beneficial_rem {
            return CoalesceDecision::RunIndependent {
                bypassed_due_to_deadline: false,
            };
        }

        if let Some(slack_ms) = deadline_slack_ms {
            let suffix_tokens = tokens.len().saturating_sub(shared_tokens);
            let est_total_steps = est_wait_steps + suffix_tokens.div_ceil(effective_budget) + 2;
            let est_required_ms = (est_total_steps as i64) * 3;
            if slack_ms <= est_required_ms {
                return CoalesceDecision::RunIndependent {
                    bypassed_due_to_deadline: true,
                };
            }
        }

        CoalesceDecision::Coalesce {
            leader_seq_id,
            shared_tokens,
        }
    }

    pub fn attach_follower(
        &mut self,
        follower_seq_id: u64,
        leader_seq_id: u64,
        shared_tokens: usize,
        priority_score: i64,
    ) {
        if let Some(leader) = self.leaders.get_mut(&leader_seq_id) {
            leader.max_checkpoint_tokens = leader.max_checkpoint_tokens.max(shared_tokens);
            leader.follower_seq_ids.push(follower_seq_id);
            self.followers.insert(
                follower_seq_id,
                CoalescedFollowerMeta {
                    seq_id: follower_seq_id,
                    leader_seq_id,
                    shared_tokens,
                    waited_steps: 0,
                    stalled_steps: 0,
                    priority_score,
                },
            );
        }
    }

    /// Returns the largest `shared_tokens` boundary newly reached after GPU execution finishes at
    /// `next_computed`, so the scheduler can insert those committed KV blocks into `RadixCache`
    /// before releasing satisfied followers.
    pub fn pending_checkpoint_tokens(&self, leader_seq_id: u64, next_computed: usize) -> usize {
        let Some(leader) = self.leaders.get(&leader_seq_id) else {
            return 0;
        };
        let mut max_satisfied = 0usize;
        for &fid in &leader.follower_seq_ids {
            if let Some(fmeta) = self.followers.get(&fid) {
                if next_computed >= fmeta.shared_tokens {
                    max_satisfied = max_satisfied.max(fmeta.shared_tokens);
                }
            }
        }
        max_satisfied
    }

    /// Commits post-execution leader progress and transitions satisfied prefix checkpoints to
    /// `SharedPrefixState::Ready`, releasing only followers whose `shared_tokens <= next_computed`.
    pub fn commit_leader_progress(
        &mut self,
        leader_seq_id: u64,
        computed_tokens: usize,
        radix_handle: Option<RadixNodeHandle>,
    ) -> (usize, Vec<u64>) {
        let Some(leader) = self.leaders.get_mut(&leader_seq_id) else {
            return (0, Vec::new());
        };
        leader.computed_tokens = computed_tokens;

        let mut max_satisfied = 0usize;
        let mut released = Vec::new();
        let mut remaining = Vec::with_capacity(leader.follower_seq_ids.len());

        for &fid in &leader.follower_seq_ids {
            if let Some(fmeta) = self.followers.get(&fid) {
                if computed_tokens >= fmeta.shared_tokens {
                    max_satisfied = max_satisfied.max(fmeta.shared_tokens);
                    released.push(fid);
                } else {
                    remaining.push(fid);
                }
            }
        }

        leader.follower_seq_ids = remaining;
        if !released.is_empty()
            || (leader.max_checkpoint_tokens > 0 && computed_tokens >= leader.max_checkpoint_tokens)
        {
            leader.state = SharedPrefixState::Ready {
                ready_tokens: computed_tokens,
                radix_handle,
            };
        }
        for &fid in &released {
            self.followers.remove(&fid);
        }
        (max_satisfied, released)
    }

    /// Progress-aware starvation guard: counts `stalled_steps` only when the leader fails to make
    /// forward prefill progress between steps, while bounding total wait against multi-chunk bursts.
    pub fn tick_and_release_expired(
        &mut self,
        max_stalled_steps: usize,
        min_chunk_tokens: usize,
    ) -> Vec<u64> {
        let min_chunk = min_chunk_tokens.max(64);
        let mut leader_progressed: FxHashMap<u64, bool> = FxHashMap::default();
        for leader in self.leaders.values_mut() {
            let progressed = leader.computed_tokens > leader.last_observed_computed;
            leader.last_observed_computed = leader.computed_tokens;
            leader_progressed.insert(leader.seq_id, progressed);
        }

        let mut expired = Vec::new();
        for fmeta in self.followers.values_mut() {
            fmeta.waited_steps += 1;
            let progressed = leader_progressed
                .get(&fmeta.leader_seq_id)
                .copied()
                .unwrap_or(false);
            if progressed {
                fmeta.stalled_steps = 0;
            } else {
                fmeta.stalled_steps += 1;
            }
            let progress_cap =
                max_stalled_steps.max(fmeta.shared_tokens.div_ceil(min_chunk).saturating_add(4));
            if fmeta.stalled_steps > max_stalled_steps || fmeta.waited_steps > progress_cap {
                expired.push(fmeta.seq_id);
            }
        }
        for &fid in &expired {
            self.on_follower_removed(fid);
        }
        expired
    }

    pub fn on_follower_removed(&mut self, follower_seq_id: u64) {
        if let Some(meta) = self.followers.remove(&follower_seq_id) {
            if let Some(leader) = self.leaders.get_mut(&meta.leader_seq_id) {
                leader.follower_seq_ids.retain(|&id| id != follower_seq_id);
            }
        }
    }

    /// Transitions a removed leader into `SharedPrefixState::Failed { reason }` and promotes
    /// the highest-priority remaining follower to take over the shared prefix cleanly.
    pub fn on_leader_removed(
        &mut self,
        leader_seq_id: u64,
        reason: Option<PrefixFailureReason>,
    ) -> (Option<u64>, Vec<u64>) {
        let Some(old_leader) = self.leaders.remove(&leader_seq_id) else {
            return (None, Vec::new());
        };
        if let Some(r) = reason {
            self.record_terminal(leader_seq_id, SharedPrefixState::Failed { reason: r });
        } else {
            self.record_terminal(leader_seq_id, old_leader.state);
        }
        if old_leader.follower_seq_ids.is_empty() {
            return (None, Vec::new());
        }

        let mut best_fid: Option<u64> = None;
        let mut best_prio = i64::MIN;
        for &fid in &old_leader.follower_seq_ids {
            if let Some(meta) = self.followers.get(&fid) {
                if best_fid.is_none() || meta.priority_score > best_prio {
                    best_prio = meta.priority_score;
                    best_fid = Some(fid);
                }
            }
        }

        let Some(new_leader_id) = best_fid else {
            return (None, Vec::new());
        };
        self.followers.remove(&new_leader_id);

        let mut reattached = Vec::new();
        for &fid in &old_leader.follower_seq_ids {
            if fid != new_leader_id {
                if let Some(meta) = self.followers.get_mut(&fid) {
                    meta.leader_seq_id = new_leader_id;
                    meta.stalled_steps = 0;
                    reattached.push(fid);
                }
            }
        }
        (Some(new_leader_id), reattached)
    }

    /// Registers a promoted follower as the new `InFlightLeader` in `SharedPrefixState::Reserved`.
    pub fn register_promoted_leader(
        &mut self,
        new_leader_id: u64,
        namespace: CacheNamespaceKey,
        prompt_tokens: Vec<u32>,
        computed_tokens: usize,
        reattached_followers: Vec<u64>,
    ) {
        let max_cp = reattached_followers
            .iter()
            .filter_map(|fid| self.followers.get(fid).map(|f| f.shared_tokens))
            .max()
            .unwrap_or(0);
        self.terminal_states.remove(&new_leader_id);
        self.leaders.insert(
            new_leader_id,
            InFlightLeader {
                seq_id: new_leader_id,
                namespace,
                prompt_tokens,
                computed_tokens,
                last_observed_computed: computed_tokens,
                max_checkpoint_tokens: max_cp,
                follower_seq_ids: reattached_followers,
                state: SharedPrefixState::Reserved,
            },
        );
    }
}

#[inline]
pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    let len = a.len().min(b.len());
    let mut i = 0;
    while i < len && a[i] == b[i] {
        i += 1;
    }
    i
}
