use serde::{Deserialize, Serialize};

use crate::cost_model::HardwareCostModel;

/// Scheduling policy selector shared across native Rust execution and Phase-5 external engine
/// integrations (vLLM / SGLang).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchedulingPolicy {
    /// Baseline arrival-order (FCFS) with chunked prefill but no radix cache, coalescing, or DAG awareness.
    Fifo,
    /// SGLang-style Longest-Prefix Matching (LPM) over warm RadixCache blocks without coalescing or DAG scheduling.
    LongestPrefixMatch,
    /// Always coalesce in-flight requests sharing `>= min_shared_tokens` with FIFO fallback.
    UnconditionalCoalescing,
    /// Agent DAG critical-path + deadline priority only (no coalescing or tool-pause KV retention).
    CriticalPathOnly,
    /// Prior-art Continuum-inspired static tool-execution KV TTL retention with FCFS queue order.
    ContinuumTtl,
    /// Prior-art TOPAS/KVFlow-inspired DAG critical-path + static workflow KV retention (no cost-gated coalescing or TPOT deferral).
    TopasWorkflow,
    /// Phase-4 Differentiated Algorithm: Adaptive Cost-Aware Agent Scheduling (ACAAS).
    #[default]
    AdaptiveCostAware,
}

/// Reason a candidate prefill was temporarily deferred by ACAAS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeferReason {
    /// Active decode batch TPOT SLO would be breached by admitting another prefill chunk now.
    TpotSloProtection,
    /// KV-cache utilization exceeds safe admission watermark for uncached cold prefills.
    KvMemoryPressure,
    /// Batch occupancy cap reached.
    BatchOccupancyCap,
}

/// Explicit action chosen by the scheduler for a candidate or completed request.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchedulingAction {
    RunIndependent,
    CoalesceInFlight {
        leader_seq_id: u64,
        shared_tokens: usize,
        net_savings_us: f64,
    },
    CacheAwareBatch {
        warm_prefix_tokens: usize,
    },
    CriticalPathPrioritize {
        critical_path_tokens: usize,
    },
    DeferAdmission {
        reason: DeferReason,
        max_defer_ms: u64,
    },
    PredictiveKvRetain {
        retention_ticks: u64,
    },
}

/// Interpretable hyperparameters governing `AdaptiveCostAware` decisions.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AcaasConfig {
    /// Minimum net latency utility (us) required before coalescing over independent execution.
    pub coalesce_margin_us: f64,
    /// Penalizes simultaneously releasing a large follower wave into active decode batches.
    pub wave_congestion_weight: f64,
    /// Accounts for lost GPU batching opportunity when GPU prefill is under-utilized.
    pub lost_batching_weight: f64,
    /// KV utilization threshold `[0.0, 1.0]` above which non-urgent cold prefills are deferred.
    pub kv_defer_threshold: f64,
    /// KV utilization ceiling above which new in-flight follower coalescing is blocked.
    pub kv_coalesce_block_threshold: f64,
    /// Effective KV utilization at which tight TPOT prefill caps start relaxing to drain KV residency.
    pub kv_tpot_relax_start: f64,
    /// Effective KV utilization at which TPOT prefill caps reach their relaxed draining ceiling.
    pub kv_tpot_relax_full: f64,
    /// Fraction of active decodes' minimum TPOT SLO used as mixed-step headroom guard.
    pub tpot_slo_guard_ratio: f64,
    /// Monotonic waiting-age horizon (ms) normalizing anti-starvation priority growth.
    pub starvation_horizon_ms: f64,
    /// Hard upper bound (ms) on waiting before forced starvation-escape promotion.
    pub max_wait_before_promote_ms: u64,
    /// Maximum time (ms) a single request may remain deferred before forced admission.
    pub max_defer_ms: u64,
    /// Scale factor converting expected tool-pause ms into KV retention ticks under healthy KV load.
    pub tool_ttl_scale: f64,
    /// Weight for remaining critical-path work (`critical_path_tokens / 1000`).
    pub w_critical_path: f64,
    /// Weight for TTFT SLO slack urgency.
    pub w_slo_urgency: f64,
    /// Weight for warm RadixCache prefix reuse fraction (`warm / prompt`).
    pub w_cache_affinity: f64,
    /// Weight for monotonic aging (`request_age_ms / starvation_horizon_ms`).
    pub w_aging: f64,
    /// Weight for explicit user priority (`priority`).
    pub w_user_priority: f64,
}

impl Default for AcaasConfig {
    fn default() -> Self {
        Self {
            coalesce_margin_us: 12_000.0,
            wave_congestion_weight: 0.45,
            lost_batching_weight: 0.25,
            kv_defer_threshold: 0.82,
            kv_coalesce_block_threshold: 0.90,
            kv_tpot_relax_start: 0.40,
            kv_tpot_relax_full: 0.80,
            tpot_slo_guard_ratio: 0.90,
            starvation_horizon_ms: 1500.0,
            max_wait_before_promote_ms: 2000,
            max_defer_ms: 350,
            tool_ttl_scale: 1.25,
            w_critical_path: 1.5,
            w_slo_urgency: 2.0,
            w_cache_affinity: 1.1,
            w_aging: 1.4,
            w_user_priority: 0.5,
        }
    }
}

/// Pure-data snapshot of request-level signals evaluated by the policy engine.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct RequestObservation {
    pub prompt_tokens: usize,
    pub warm_cache_tokens: usize,
    pub uncached_tokens: usize,
    pub request_age_ms: u64,
    pub critical_path_tokens: usize,
    pub pending_descendants: usize,
    pub expected_followup: bool,
    pub expected_tool_pause_ms: Option<u64>,
    pub ttft_slo_ms: Option<u64>,
    pub tpot_slo_ms: Option<u64>,
    pub user_priority: i32,
    pub has_agent_hints: bool,
}

/// Pure-data snapshot of a candidate in-flight coalescing leader.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ActiveLeaderObservation {
    pub seq_id: u64,
    pub shared_tokens: usize,
    /// Remaining prompt tokens the leader must prefill before reaching `shared_tokens`.
    pub remaining_tokens_to_shared: usize,
    /// Current number of followers already queued on this leader.
    pub waiting_followers: usize,
}

/// Pure-data system telemetry snapshot read once per scheduling step.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SystemObservation {
    /// Active running batch occupancy normalized to `[0.0, 1.0]`.
    pub gpu_batch_occupancy: f64,
    /// KV-cache pool utilization in `[0.0, 1.0]`.
    pub kv_memory_pressure: f64,
    /// Number of sequences currently in the decode phase.
    pub running_decode_count: usize,
    /// Average KV context length across active running sequences.
    pub avg_active_kv_tokens: usize,
    /// Minimum active decode TPOT SLO target (in microseconds), if any active decode declared one.
    pub min_active_tpot_slo_us: Option<u64>,
    /// Total uncached prefill tokens currently queued/in-flight ahead of this admission decision.
    pub queued_prefill_tokens: usize,
    /// Exponential moving average of step execution latency in ms.
    pub avg_step_ms: f64,
    /// Number of waiting ready requests competing for admission.
    pub waiting_ready_count: usize,
}

/// Output of evaluating whether a waiting request should coalesce onto an active leader.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CoalesceEval {
    pub should_coalesce: bool,
    pub action: SchedulingAction,
    pub net_savings_us: f64,
    pub independent_cost_us: f64,
    pub coalesce_cost_us: f64,
}

/// Output of evaluating admission order, deferral, and chunk capping for one waiting request.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AdmissionEval {
    pub defer: bool,
    pub starvation_promoted: bool,
    pub score: f64,
    pub recommended_chunk_cap: Option<usize>,
    pub action: SchedulingAction,
}

/// Backend-independent scheduling contract shared across native Rust execution, the external
/// OpenAI ACAAS proxy gateway, and Phase-5 external engine integrations (vLLM / SGLang).
pub trait AgentSchedulingPolicy: Send + Sync {
    fn evaluate_coalesce(
        &self,
        req: &RequestObservation,
        leader: &ActiveLeaderObservation,
        sys: &SystemObservation,
        cost: &HardwareCostModel,
    ) -> CoalesceEval;

    fn evaluate_admission(
        &self,
        req: &RequestObservation,
        sys: &SystemObservation,
        cost: &HardwareCostModel,
    ) -> AdmissionEval;

    fn compute_retention_bonus(
        &self,
        req: &RequestObservation,
        sys: &SystemObservation,
    ) -> u64;
}

/// Backend-independent decision engine implementing Adaptive Cost-Aware Agent Scheduling (ACAAS)
/// and comparative baseline score/retention semantics.
#[derive(Debug, Clone)]
pub struct AcaasDecisionEngine {
    pub policy: SchedulingPolicy,
    pub cfg: AcaasConfig,
    pub min_chunk_tokens: usize,
}

impl Default for AcaasDecisionEngine {
    fn default() -> Self {
        Self::new(SchedulingPolicy::AdaptiveCostAware, AcaasConfig::default(), 64)
    }
}

impl AcaasDecisionEngine {
    pub fn new(policy: SchedulingPolicy, cfg: AcaasConfig, min_chunk_tokens: usize) -> Self {
        Self {
            policy,
            cfg,
            min_chunk_tokens: min_chunk_tokens.max(16),
        }
    }

    /// Evaluates whether coalescing onto `leader` yields strictly positive end-to-end latency
    /// utility after accounting for leader wait, follower suffix, decode-wave congestion, lost
    /// batching parallelism, and TTFT SLO risk.
    pub fn evaluate_coalesce(
        &self,
        req: &RequestObservation,
        leader: &ActiveLeaderObservation,
        sys: &SystemObservation,
        cost: &HardwareCostModel,
    ) -> CoalesceEval {
        // Hard safety guards: high KV pressure or aging requests must bypass coalescing.
        if sys.kv_memory_pressure >= self.cfg.kv_coalesce_block_threshold
            || req.request_age_ms >= self.cfg.max_wait_before_promote_ms
            || leader.shared_tokens == 0
        {
            return CoalesceEval {
                should_coalesce: false,
                action: SchedulingAction::RunIndependent,
                net_savings_us: -1.0,
                independent_cost_us: 0.0,
                coalesce_cost_us: 0.0,
            };
        }

        let occ = sys.gpu_batch_occupancy.clamp(0.0, 1.0);
        let shared_compute_saved_us =
            cost.predict_marginal_prefill_us(leader.shared_tokens, occ);
        let leader_wait_us =
            cost.predict_marginal_prefill_us(leader.remaining_tokens_to_shared, occ);
        let suffix_tokens = req.prompt_tokens.saturating_sub(leader.shared_tokens);
        let suffix_us = cost.predict_marginal_prefill_us(suffix_tokens, occ);

        // Single-GPU prefill serialization: once queued + requested prefill tokens exceed the GPU's
        // saturation point, independent execution does NOT run in parallel with the leader — it adds
        // `shared_compute_saved_us` to the GPU work queue ahead of completion.
        let total_prefill_demand = sys.queued_prefill_tokens.saturating_add(req.uncached_tokens);
        let pipe_saturated = total_prefill_demand >= cost.prefill_saturation_tokens;
        let independent_cost_us = if pipe_saturated {
            leader_wait_us + shared_compute_saved_us + suffix_us
        } else {
            cost.predict_marginal_prefill_us(req.uncached_tokens, occ)
        };

        // Decode-wave congestion penalty: releasing N followers simultaneously adds N * per_seq
        // decode latency per decode token across the shared wave under high occupancy/KV pressure.
        let anticipated_decode_steps = 8.0 * (1.0 + 0.5 * occ);
        let wave_congestion_us = ((leader.waiting_followers + 1) as f64)
            * cost.decode_per_seq_us
            * self.cfg.wave_congestion_weight
            * anticipated_decode_steps
            * (0.5 + sys.kv_memory_pressure);

        // If GPU batch occupancy is low and the leader still has substantial work remaining ahead of
        // the shared point while the pipe is NOT saturated, waiting surrenders underutilized GPU cycles.
        let lost_batching_us = if !pipe_saturated {
            (1.0 - occ) * leader_wait_us * self.cfg.lost_batching_weight
        } else {
            0.0
        };

        // Check TTFT SLO violation risk: an urgent request whose remaining slack cannot absorb
        // leader wait + suffix prefill bypasses coalescing so it can make immediate chunked progress.
        let mut slo_risk_us = 0.0;
        if let Some(ttft_slo_ms) = req.ttft_slo_ms {
            let expected_wait_plus_suffix_ms =
                req.request_age_ms as f64 + (leader_wait_us + suffix_us) / 1000.0;
            if expected_wait_plus_suffix_ms > (ttft_slo_ms as f64) * 0.90 {
                slo_risk_us = independent_cost_us + 100_000.0;
            }
        }

        let coalesce_cost_us =
            leader_wait_us + suffix_us + wave_congestion_us + lost_batching_us + slo_risk_us;
        let net_savings_us = independent_cost_us - coalesce_cost_us;

        // Require a meaningful margin proportional to both `coalesce_margin_us` and independent cost
        // so tiny noisy prefixes on small models (like 0.6B) don't jitter endlessly.
        let effective_margin = self.cfg.coalesce_margin_us.min(independent_cost_us * 0.15);
        let should_coalesce = net_savings_us > effective_margin;

        CoalesceEval {
            should_coalesce,
            action: if should_coalesce {
                SchedulingAction::CoalesceInFlight {
                    leader_seq_id: leader.seq_id,
                    shared_tokens: leader.shared_tokens,
                    net_savings_us,
                }
            } else {
                SchedulingAction::RunIndependent
            },
            net_savings_us,
            independent_cost_us,
            coalesce_cost_us,
        }
    }

    /// Evaluates admission score, potential deferral (`DeferAdmission`), anti-starvation promotion,
    /// and TPOT-safe prefill chunk capping for one waiting request.
    pub fn evaluate_admission(
        &self,
        req: &RequestObservation,
        sys: &SystemObservation,
        cost: &HardwareCostModel,
    ) -> AdmissionEval {
        let starvation_promoted = req.request_age_ms >= self.cfg.max_wait_before_promote_ms;

        // Compute TPOT-safe prefill cap when active decodes carry TPOT SLO requirements.
        let mut recommended_chunk_cap = None;
        let mut tpot_defer = false;
        if let Some(min_slo_us) = sys.min_active_tpot_slo_us {
            if sys.running_decode_count > 0 && req.uncached_tokens > 0 && !starvation_promoted {
                let target_step_us = (min_slo_us as f64) * self.cfg.tpot_slo_guard_ratio;
                let cap = cost.max_prefill_tokens_for_tpot_budget(
                    target_step_us,
                    sys.running_decode_count,
                    sys.avg_active_kv_tokens,
                    sys.gpu_batch_occupancy,
                    self.min_chunk_tokens,
                );
                if cap == 0 {
                    // Defer only if request has not waited longer than `max_defer_ms` and has no urgent TTFT SLO.
                    let urgent_ttft = req.ttft_slo_ms.is_some_and(|s| req.request_age_ms * 2 >= s);
                    if req.request_age_ms < self.cfg.max_defer_ms
                        && req.critical_path_tokens == 0
                        && !urgent_ttft
                    {
                        tpot_defer = true;
                    } else {
                        recommended_chunk_cap = Some(self.min_chunk_tokens);
                    }
                } else {
                    recommended_chunk_cap = Some(cap);
                }
            }
        }

        // Defer non-urgent cold prefills under acute KV memory pressure to protect active decodes
        // from expensive preemption thrashing.
        let kv_defer = !starvation_promoted
            && sys.kv_memory_pressure >= self.cfg.kv_defer_threshold
            && sys.running_decode_count > 0
            && req.uncached_tokens > 0
            && req.critical_path_tokens == 0
            && req.request_age_ms < self.cfg.max_defer_ms;

        if tpot_defer || kv_defer {
            let reason = if kv_defer {
                DeferReason::KvMemoryPressure
            } else {
                DeferReason::TpotSloProtection
            };
            return AdmissionEval {
                defer: true,
                starvation_promoted: false,
                score: -1000.0,
                recommended_chunk_cap,
                action: SchedulingAction::DeferAdmission {
                    reason,
                    max_defer_ms: self.cfg.max_defer_ms,
                },
            };
        }

        // Compute normalized, interpretable priority score components.
        let cp_term = if req.has_agent_hints && req.critical_path_tokens > 0 {
            self.cfg.w_critical_path
                * ((req.critical_path_tokens as f64 / 512.0).min(4.0)
                    + 0.25 * (req.pending_descendants.min(8) as f64))
        } else {
            0.0
        };

        let slo_term = match req.ttft_slo_ms {
            Some(slo_ms) => {
                let slack_ms = (slo_ms as f64) - (req.request_age_ms as f64);
                let urgency = if slack_ms <= 0.0 {
                    3.0
                } else {
                    (200.0 / slack_ms.max(20.0)).min(2.5)
                };
                self.cfg.w_slo_urgency * urgency
            }
            None => 0.0,
        };

        let cache_ratio = if req.prompt_tokens > 0 {
            (req.warm_cache_tokens as f64) / (req.prompt_tokens as f64)
        } else {
            0.0
        };
        let cache_term = self.cfg.w_cache_affinity * cache_ratio * (1.0 + sys.kv_memory_pressure);

        let age_term = self.cfg.w_aging
            * ((req.request_age_ms as f64) / self.cfg.starvation_horizon_ms.max(100.0)).min(8.0);
        let priority_term = self.cfg.w_user_priority * f64::from(req.user_priority.clamp(-10, 10));
        let starvation_bonus = if starvation_promoted {
            if req.user_priority < 0 && req.critical_path_tokens == 0 {
                12.0
            } else {
                100.0
            }
        } else {
            0.0
        };

        let score =
            starvation_bonus + cp_term + slo_term + cache_term + age_term + priority_term;

        let action = if cp_term >= cache_term && cp_term > 0.25 {
            SchedulingAction::CriticalPathPrioritize {
                critical_path_tokens: req.critical_path_tokens,
            }
        } else if req.warm_cache_tokens > 0 && cache_term > 0.15 {
            SchedulingAction::CacheAwareBatch {
                warm_prefix_tokens: req.warm_cache_tokens,
            }
        } else {
            SchedulingAction::RunIndependent
        };

        AdmissionEval {
            defer: false,
            starvation_promoted,
            score,
            recommended_chunk_cap,
            action,
        }
    }

    /// Relaxes tight TPOT prefill caps smoothly when effective KV utilization (`kv + backlog`)
    /// rises so chunked prefills do not prolong KV block residency and trigger TTFT queueing spikes.
    pub fn relax_tpot_cap_for_kv_pressure(
        &self,
        base_cap: usize,
        full_budget: usize,
        effective_kv_pressure: f64,
    ) -> usize {
        if effective_kv_pressure <= self.cfg.kv_tpot_relax_start || base_cap >= full_budget {
            return base_cap;
        }
        let span = (self.cfg.kv_tpot_relax_full - self.cfg.kv_tpot_relax_start).max(0.05);
        let lam = ((effective_kv_pressure - self.cfg.kv_tpot_relax_start) / span).clamp(0.0, 1.0);
        let ceil = if effective_kv_pressure >= 0.90 {
            full_budget
        } else {
            full_budget.min((full_budget / 2).max(512))
        };
        let blended = ((1.0 - lam) * (base_cap as f64) + lam * (ceil as f64)).floor() as usize;
        base_cap.max(blended).min(full_budget)
    }

    /// Computes KV-cache eviction-resistance ticks (`PredictiveKvRetain`) calibrated by tool
    /// pause gap, DAG descendants, and smooth KV memory pressure decay.
    pub fn compute_retention_bonus(
        &self,
        req: &RequestObservation,
        sys: &SystemObservation,
    ) -> u64 {
        match self.policy {
            SchedulingPolicy::Fifo
            | SchedulingPolicy::LongestPrefixMatch
            | SchedulingPolicy::UnconditionalCoalescing
            | SchedulingPolicy::CriticalPathOnly => 0,
            SchedulingPolicy::ContinuumTtl => {
                // Prior-art Continuum-style static TTL without KV pressure decay.
                let pause_ms = req.expected_tool_pause_ms.unwrap_or(if req.expected_followup {
                    600
                } else {
                    0
                });
                if pause_ms == 0 {
                    return 0;
                }
                ((pause_ms as f64 / sys.avg_step_ms.max(5.0)) * 30.0)
                    .clamp(500.0, 20_000.0) as u64
            }
            SchedulingPolicy::TopasWorkflow => {
                // Workflow DAG + session retention without tool-pause timing or pressure decay.
                let mut bonus = 0u64;
                if req.pending_descendants > 0 {
                    bonus += (req.pending_descendants as u64).min(8) * 2_000 + 6_000;
                }
                if req.expected_followup {
                    bonus += 4_000;
                }
                bonus
            }
            SchedulingPolicy::AdaptiveCostAware => {
                let mut raw = 0.0f64;
                if let Some(pause_ms) = req.expected_tool_pause_ms {
                    if pause_ms > 0 {
                        let est_steps = (pause_ms as f64) / sys.avg_step_ms.max(5.0);
                        // Scale so retained prefixes outlive the expected tool gap in RadixCache ticks.
                        raw += (est_steps * 24.0 * self.cfg.tool_ttl_scale).clamp(400.0, 14_000.0);
                    }
                }
                if req.pending_descendants > 0 {
                    raw += 5_000.0 + ((req.pending_descendants.min(8) as f64) * 1_500.0);
                }
                if req.expected_followup {
                    raw += 2_500.0;
                }
                if raw <= 0.0 {
                    return 0;
                }
                // Smooth KV pressure decay: keep aggressively below 65% utilization, shed gracefully
                // between 65% and 88% so paused idle sessions do not trigger OOM/preemption storms.
                let kv = sys.kv_memory_pressure.clamp(0.0, 1.0);
                let decay = if kv <= 0.65 {
                    1.0
                } else if kv >= 0.88 {
                    0.0
                } else {
                    (0.88 - kv) / 0.23
                };
                (raw * decay).round() as u64
            }
        }
    }
}

impl AgentSchedulingPolicy for AcaasDecisionEngine {
    fn evaluate_coalesce(
        &self,
        req: &RequestObservation,
        leader: &ActiveLeaderObservation,
        sys: &SystemObservation,
        cost: &HardwareCostModel,
    ) -> CoalesceEval {
        AcaasDecisionEngine::evaluate_coalesce(self, req, leader, sys, cost)
    }

    fn evaluate_admission(
        &self,
        req: &RequestObservation,
        sys: &SystemObservation,
        cost: &HardwareCostModel,
    ) -> AdmissionEval {
        AcaasDecisionEngine::evaluate_admission(self, req, sys, cost)
    }

    fn compute_retention_bonus(
        &self,
        req: &RequestObservation,
        sys: &SystemObservation,
    ) -> u64 {
        AcaasDecisionEngine::compute_retention_bonus(self, req, sys)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acaas_coalesce_gate_accepts_long_burst_and_rejects_high_congestion_short_prefix() {
        let engine = AcaasDecisionEngine::default();
        let cost = HardwareCostModel::a40_qwen3_8b();

        // Case 1: 512-token shared burst with saturated GPU queue -> clear net benefit.
        let req = RequestObservation {
            prompt_tokens: 544,
            uncached_tokens: 544,
            ..Default::default()
        };
        let leader = ActiveLeaderObservation {
            seq_id: 1,
            shared_tokens: 512,
            remaining_tokens_to_shared: 512,
            waiting_followers: 3,
        };
        let sys = SystemObservation {
            gpu_batch_occupancy: 0.15,
            kv_memory_pressure: 0.30,
            queued_prefill_tokens: 2048,
            ..Default::default()
        };
        let ev = engine.evaluate_coalesce(&req, &leader, &sys, &cost);
        assert!(ev.should_coalesce, "expected burst coalesce, net={:.1}", ev.net_savings_us);

        // Case 2: High batch occupancy + 32-follower wave congestion + tight KV on short 64-tok prefix.
        let req_short = RequestObservation {
            prompt_tokens: 256,
            uncached_tokens: 256,
            ..Default::default()
        };
        let leader_short = ActiveLeaderObservation {
            seq_id: 2,
            shared_tokens: 64,
            remaining_tokens_to_shared: 64,
            waiting_followers: 30,
        };
        let sys_hot = SystemObservation {
            gpu_batch_occupancy: 0.80,
            kv_memory_pressure: 0.86,
            queued_prefill_tokens: 512,
            ..Default::default()
        };
        let ev_hot = engine.evaluate_coalesce(&req_short, &leader_short, &sys_hot, &cost);
        assert!(
            !ev_hot.should_coalesce,
            "expected congestion gate rejection, net={:.1}",
            ev_hot.net_savings_us
        );
    }

    #[test]
    fn acaas_retention_bonus_decays_smoothly_under_kv_pressure() {
        let cost_req = RequestObservation {
            expected_tool_pause_ms: Some(500),
            expected_followup: true,
            ..Default::default()
        };
        let acaas = AcaasDecisionEngine::default();
        let cont = AcaasDecisionEngine::new(SchedulingPolicy::ContinuumTtl, AcaasConfig::default(), 64);

        let sys_low = SystemObservation {
            kv_memory_pressure: 0.40,
            avg_step_ms: 25.0,
            ..Default::default()
        };
        let sys_high = SystemObservation {
            kv_memory_pressure: 0.90,
            avg_step_ms: 25.0,
            ..Default::default()
        };

        assert!(acaas.compute_retention_bonus(&cost_req, &sys_low) > 1000);
        assert_eq!(acaas.compute_retention_bonus(&cost_req, &sys_high), 0);
        assert!(cont.compute_retention_bonus(&cost_req, &sys_high) > 0);
    }

    #[test]
    fn acaas_admission_defers_cold_prefill_to_protect_tpot_slo_then_promotes_on_age() {
        let engine = AcaasDecisionEngine::default();
        let cost = HardwareCostModel::a40_qwen3_8b();
        let sys = SystemObservation {
            running_decode_count: 16,
            avg_active_kv_tokens: 400,
            min_active_tpot_slo_us: Some(45_000), // 45ms tight SLO near ~44.9ms pure decode
            gpu_batch_occupancy: 0.5,
            kv_memory_pressure: 0.5,
            ..Default::default()
        };

        let fresh_cold = RequestObservation {
            prompt_tokens: 1024,
            uncached_tokens: 1024,
            request_age_ms: 20,
            ..Default::default()
        };
        let ev1 = engine.evaluate_admission(&fresh_cold, &sys, &cost);
        assert!(ev1.defer);
        assert!(matches!(
            ev1.action,
            SchedulingAction::DeferAdmission {
                reason: DeferReason::TpotSloProtection,
                ..
            }
        ));

        let aged = RequestObservation {
            request_age_ms: 2500,
            ..fresh_cold
        };
        let ev2 = engine.evaluate_admission(&aged, &sys, &cost);
        assert!(!ev2.defer);
        assert!(ev2.starvation_promoted);
    }

    #[test]
    fn acaas_kv_pressure_relaxes_tpot_cap_smoothly() {
        let engine = AcaasDecisionEngine::default();
        // Low KV pressure (<= 0.40) leaves strict TPOT cap untouched.
        assert_eq!(engine.relax_tpot_cap_for_kv_pressure(128, 2048, 0.15), 128);
        assert_eq!(engine.relax_tpot_cap_for_kv_pressure(128, 2048, 0.40), 128);
        // Intermediate pressure interpolates linearly toward ceil=1024 (575 under IEEE-754 floor).
        assert_eq!(engine.relax_tpot_cap_for_kv_pressure(128, 2048, 0.60), 575);
        assert_eq!(engine.relax_tpot_cap_for_kv_pressure(128, 2048, 0.80), 1024);
        // Extreme KV saturation (>= 0.90) lifts ceiling to full_budget to drain memory fast.
        assert_eq!(engine.relax_tpot_cap_for_kv_pressure(128, 2048, 0.95), 2048);
    }
}
