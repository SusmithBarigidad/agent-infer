use inference_cache::CacheNamespaceKey;
use rustc_hash::FxHashMap;

use crate::config::CoalesceConfig;

#[derive(Debug, Clone)]
pub struct InFlightLeader {
    pub seq_id: u64,
    pub namespace: CacheNamespaceKey,
    pub prompt_tokens: Vec<u32>,
    pub computed_tokens: usize,
    pub max_checkpoint_tokens: usize,
    pub follower_seq_ids: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct CoalescedFollowerMeta {
    pub seq_id: u64,
    pub leader_seq_id: u64,
    pub shared_tokens: usize,
    pub waited_steps: usize,
    pub priority_score: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoalesceDecision {
    /// Attach follower to `leader_seq_id` until `shared_tokens` is checkpointed into RadixCache.
    Coalesce {
        leader_seq_id: u64,
        shared_tokens: usize,
    },
    /// Run independent prefill immediately.
    RunIndependent { bypassed_due_to_deadline: bool },
}

/// Tracks active prefill leaders and waiting followers within strict `CacheNamespaceKey` boundaries.
pub struct InFlightPrefixTracker {
    block_size: usize,
    leaders: FxHashMap<u64, InFlightLeader>,
    followers: FxHashMap<u64, CoalescedFollowerMeta>,
}

impl InFlightPrefixTracker {
    pub fn new(block_size: usize) -> Self {
        Self {
            block_size: block_size.max(1),
            leaders: FxHashMap::default(),
            followers: FxHashMap::default(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.leaders.is_empty() && self.followers.is_empty()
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
        self.leaders.insert(
            seq_id,
            InFlightLeader {
                seq_id,
                namespace,
                prompt_tokens,
                computed_tokens,
                max_checkpoint_tokens: 0,
                follower_seq_ids: Vec::new(),
            },
        );
    }

    pub fn update_leader_progress(&mut self, seq_id: u64, computed_tokens: usize) {
        if let Some(l) = self.leaders.get_mut(&seq_id) {
            l.computed_tokens = computed_tokens;
        }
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

        let mut best: Option<(u64, usize, usize)> = None; // (leader_seq_id, shared_aligned, leader_rem)
        for leader in self.leaders.values() {
            if &leader.namespace != ns {
                continue;
            }
            let lcp = common_prefix_len(&leader.prompt_tokens, tokens);
            let shared_aligned = (lcp / self.block_size) * self.block_size;
            if shared_aligned < cfg.min_shared_tokens || shared_aligned <= already_radix_matched {
                continue;
            }
            let leader_rem = shared_aligned.saturating_sub(leader.computed_tokens);
            if leader_rem == 0 {
                continue;
            }
            let better = match best {
                None => true,
                Some((_, best_shared, best_rem)) => {
                    shared_aligned > best_shared
                        || (shared_aligned == best_shared && leader_rem < best_rem)
                }
            };
            if better {
                best = Some((leader.seq_id, shared_aligned, leader_rem));
            }
        }

        let Some((leader_seq_id, shared_tokens, leader_rem)) = best else {
            return CoalesceDecision::RunIndependent {
                bypassed_due_to_deadline: false,
            };
        };

        let effective_budget = prefill_budget.max(1);
        let est_wait_steps = leader_rem.div_ceil(effective_budget);
        if est_wait_steps > cfg.max_wait_steps {
            return CoalesceDecision::RunIndependent {
                bypassed_due_to_deadline: false,
            };
        }

        // Dynamic cost-benefit gate: co-arriving bursts always benefit because waiting avoids
        // queueing behind N*shared_tokens, whereas late arrivals only coalesce if leader has
        // already computed enough or remaining work is below `benefit_ratio * shared_tokens`.
        let max_beneficial_rem = ((shared_tokens as f64) * cfg.benefit_ratio) as usize;
        if !is_burst_coarrival && leader_rem > max_beneficial_rem {
            return CoalesceDecision::RunIndependent {
                bypassed_due_to_deadline: false,
            };
        }

        // Deadline slack guard: if the request has a tight SLA (< ~2ms per step * wait + suffix),
        // let it run independently rather than risking a deadline miss waiting on the leader.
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
                    priority_score,
                },
            );
        }
    }

    /// Checks whether `leader_seq_id` reached `shared_tokens` for any attached followers.
    /// Returns `(checkpoint_tokens_to_insert, released_follower_seq_ids)`.
    pub fn collect_satisfied_followers(&mut self, leader_seq_id: u64) -> (usize, Vec<u64>) {
        let Some(leader) = self.leaders.get_mut(&leader_seq_id) else {
            return (0, Vec::new());
        };
        let computed = leader.computed_tokens;
        let mut max_satisfied = 0usize;
        let mut released = Vec::new();
        let mut remaining = Vec::with_capacity(leader.follower_seq_ids.len());

        for &fid in &leader.follower_seq_ids {
            if let Some(fmeta) = self.followers.get(&fid) {
                if computed >= fmeta.shared_tokens {
                    max_satisfied = max_satisfied.max(fmeta.shared_tokens);
                    released.push(fid);
                } else {
                    remaining.push(fid);
                }
            }
        }

        leader.follower_seq_ids = remaining;
        for &fid in &released {
            self.followers.remove(&fid);
        }
        (max_satisfied, released)
    }

    /// Advances step wait counters and returns any followers that exceeded `max_wait_steps`.
    pub fn tick_and_release_expired(&mut self, max_wait_steps: usize) -> Vec<u64> {
        let mut expired = Vec::new();
        for fmeta in self.followers.values_mut() {
            fmeta.waited_steps += 1;
            if fmeta.waited_steps > max_wait_steps {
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

    /// Handles leader completion, cancellation, or preemption.
    /// If unfulfilled followers remain, promotes the highest-priority follower to become
    /// the new leader and returns `(Some(promoted_seq_id), all_released_or_rebound)`.
    /// Returns `(promoted_leader_opt, followers_to_wake_immediately)`.
    pub fn on_leader_removed(&mut self, leader_seq_id: u64) -> (Option<u64>, Vec<u64>) {
        let Some(old_leader) = self.leaders.remove(&leader_seq_id) else {
            return (None, Vec::new());
        };
        if old_leader.follower_seq_ids.is_empty() {
            return (None, Vec::new());
        }

        // Elect highest-priority remaining follower as the new leader.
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

        // Rebind remaining followers to `new_leader_id` if possible; otherwise wake all.
        let mut reattached = Vec::new();
        for &fid in &old_leader.follower_seq_ids {
            if fid != new_leader_id {
                if let Some(meta) = self.followers.get_mut(&fid) {
                    meta.leader_seq_id = new_leader_id;
                    reattached.push(fid);
                }
            }
        }
        // Only wake `new_leader_id` immediately into `waiting_ready`; remaining followers stay
        // attached if `reattached` is registered by caller, or woken if caller passes empty.
        (Some(new_leader_id), reattached)
    }

    /// Registers a promoted follower as the new `InFlightLeader` with its reattached peers.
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
        self.leaders.insert(
            new_leader_id,
            InFlightLeader {
                seq_id: new_leader_id,
                namespace,
                prompt_tokens,
                computed_tokens,
                max_checkpoint_tokens: max_cp,
                follower_seq_ids: reattached_followers,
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
