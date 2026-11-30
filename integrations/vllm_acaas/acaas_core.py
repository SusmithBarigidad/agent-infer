"""Backend-independent Python mirror of `inference-scheduler::{cost_model, policy}`.

Keep arithmetic identical to `crates/inference-scheduler/src/{cost_model.rs,policy.rs}` and
verify with `test_cross_language_parity.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _round_half_away(val: float) -> int:
    # Matches Rust f64::round() (half away from zero) for positive retention values.
    return int(math.floor(val + 0.5)) if val >= 0.0 else -int(math.floor(-val + 0.5))


class SchedulingPolicy(str, Enum):
    FIFO = "fifo"
    LONGEST_PREFIX_MATCH = "longest_prefix_match"
    UNCONDITIONAL_COALESCING = "unconditional_coalescing"
    CRITICAL_PATH_ONLY = "critical_path_only"
    CONTINUUM_TTL = "continuum_ttl"
    TOPAS_WORKFLOW = "topas_workflow"
    ADAPTIVE_COST_AWARE = "adaptive_cost_aware"


@dataclass
class HardwareCostModel:
    prefill_base_us: float = 12_800.0
    prefill_us_per_tok: float = 190.0
    prefill_contention_alpha: float = 0.05
    prefill_saturation_tokens: int = 256
    decode_base_us: float = 29_500.0
    decode_per_seq_us: float = 320.0
    decode_per_kv_tok_us: float = 0.52
    ewma_alpha: float = 0.12
    calibration_scale: float = 1.0
    observed_steps: int = 0

    @classmethod
    def a40_qwen3_8b(cls) -> "HardwareCostModel":
        return cls()

    @classmethod
    def a40_qwen3_4b(cls) -> "HardwareCostModel":
        return cls(
            prefill_base_us=8_500.0,
            prefill_us_per_tok=112.0,
            prefill_contention_alpha=0.05,
            prefill_saturation_tokens=256,
            decode_base_us=16_000.0,
            decode_per_seq_us=220.0,
            decode_per_kv_tok_us=0.38,
        )

    @classmethod
    def a40_qwen3_0_6b(cls) -> "HardwareCostModel":
        return cls(
            prefill_base_us=4_500.0,
            prefill_us_per_tok=42.0,
            prefill_contention_alpha=0.05,
            prefill_saturation_tokens=256,
            decode_base_us=4_400.0,
            decode_per_seq_us=150.0,
            decode_per_kv_tok_us=0.22,
        )

    @classmethod
    def for_model_id(cls, model_id: str) -> "HardwareCostModel":
        lower = model_id.lower()
        if "0.6b" in lower or "0_6b" in lower:
            return cls.a40_qwen3_0_6b()
        if "4b" in lower:
            return cls.a40_qwen3_4b()
        return cls.a40_qwen3_8b()

    def predict_marginal_prefill_us(self, tokens: int, batch_occupancy: float) -> float:
        if tokens == 0:
            return 0.0
        occ = _clamp(batch_occupancy, 0.0, 1.0)
        return (
            self.calibration_scale
            * self.prefill_us_per_tok
            * float(tokens)
            * (1.0 + self.prefill_contention_alpha * occ)
        )

    def predict_prefill_us(self, tokens: int, batch_occupancy: float) -> float:
        if tokens == 0:
            return 0.0
        return self.calibration_scale * self.prefill_base_us + self.predict_marginal_prefill_us(
            tokens, batch_occupancy
        )

    def predict_decode_step_us(self, batch_size: int, avg_kv_tokens: int) -> float:
        if batch_size == 0:
            return 0.0
        b = float(batch_size)
        total_kv = b * float(avg_kv_tokens)
        return self.calibration_scale * (
            self.decode_base_us + self.decode_per_seq_us * b + self.decode_per_kv_tok_us * total_kv
        )

    def predict_mixed_step_us(
        self,
        prefill_tokens: int,
        decode_batch: int,
        avg_kv_tokens: int,
        batch_occupancy: float,
    ) -> float:
        decode_us = self.predict_decode_step_us(decode_batch, avg_kv_tokens)
        if prefill_tokens == 0:
            return decode_us
        prefill_marginal = self.predict_marginal_prefill_us(prefill_tokens, batch_occupancy)
        if decode_batch == 0:
            return self.calibration_scale * self.prefill_base_us + prefill_marginal
        return decode_us + prefill_marginal

    def max_prefill_tokens_for_tpot_budget(
        self,
        target_step_us: float,
        decode_batch: int,
        avg_kv_tokens: int,
        batch_occupancy: float,
        min_chunk: int,
    ) -> int:
        decode_us = self.predict_decode_step_us(decode_batch, avg_kv_tokens)
        headroom = target_step_us - decode_us
        if headroom <= 0.0:
            return 0
        occ = _clamp(batch_occupancy, 0.0, 1.0)
        denom = (
            self.calibration_scale
            * self.prefill_us_per_tok
            * (1.0 + self.prefill_contention_alpha * occ)
        )
        if denom <= 1e-6:
            return 1 << 30
        tokens = int(math.floor(headroom / denom))
        return 0 if tokens < min_chunk else tokens

    def observe_step(
        self,
        prefill_tokens: int,
        decode_batch: int,
        avg_kv_tokens: int,
        batch_occupancy: float,
        actual_step_us: int,
    ) -> None:
        if actual_step_us <= 50 or (prefill_tokens == 0 and decode_batch == 0):
            return
        saved_scale = self.calibration_scale
        self.calibration_scale = 1.0
        baseline_pred = self.predict_mixed_step_us(
            prefill_tokens, decode_batch, avg_kv_tokens, batch_occupancy
        )
        self.calibration_scale = saved_scale
        if baseline_pred <= 50.0:
            return
        observed_ratio = _clamp(float(actual_step_us) / baseline_pred, 0.35, 3.0)
        if self.observed_steps == 0:
            self.calibration_scale = _clamp(0.5 + 0.5 * observed_ratio, 0.35, 3.0)
        else:
            a = _clamp(self.ewma_alpha, 0.01, 0.5)
            self.calibration_scale = _clamp(
                (1.0 - a) * self.calibration_scale + a * observed_ratio, 0.35, 3.0
            )
        self.observed_steps += 1


@dataclass
class AcaasConfig:
    coalesce_margin_us: float = 12_000.0
    wave_congestion_weight: float = 0.45
    lost_batching_weight: float = 0.25
    kv_defer_threshold: float = 0.82
    kv_coalesce_block_threshold: float = 0.90
    kv_tpot_relax_start: float = 0.40
    kv_tpot_relax_full: float = 0.80
    tpot_slo_guard_ratio: float = 0.90
    starvation_horizon_ms: float = 1500.0
    max_wait_before_promote_ms: int = 2000
    max_defer_ms: int = 350
    tool_ttl_scale: float = 1.25
    w_critical_path: float = 1.5
    w_slo_urgency: float = 2.0
    w_cache_affinity: float = 1.1
    w_aging: float = 1.4
    w_user_priority: float = 0.5


@dataclass
class RequestObservation:
    prompt_tokens: int = 0
    warm_cache_tokens: int = 0
    uncached_tokens: int = 0
    request_age_ms: int = 0
    critical_path_tokens: int = 0
    pending_descendants: int = 0
    expected_followup: bool = False
    expected_tool_pause_ms: Optional[int] = None
    ttft_slo_ms: Optional[int] = None
    tpot_slo_ms: Optional[int] = None
    user_priority: int = 0
    has_agent_hints: bool = False


@dataclass
class ActiveLeaderObservation:
    seq_id: int
    shared_tokens: int
    remaining_tokens_to_shared: int
    waiting_followers: int


@dataclass
class SystemObservation:
    gpu_batch_occupancy: float = 0.0
    kv_memory_pressure: float = 0.0
    running_decode_count: int = 0
    avg_active_kv_tokens: int = 0
    min_active_tpot_slo_us: Optional[int] = None
    queued_prefill_tokens: int = 0
    avg_step_ms: float = 0.0
    waiting_ready_count: int = 0


@dataclass
class CoalesceEval:
    should_coalesce: bool
    net_savings_us: float
    independent_cost_us: float
    coalesce_cost_us: float


@dataclass
class AdmissionEval:
    defer: bool
    starvation_promoted: bool
    score: float
    recommended_chunk_cap: Optional[int]
    action_kind: str
    defer_reason: Optional[str] = None


class AcaasDecisionEngine:
    def __init__(
        self,
        policy: SchedulingPolicy = SchedulingPolicy.ADAPTIVE_COST_AWARE,
        cfg: Optional[AcaasConfig] = None,
        min_chunk_tokens: int = 64,
    ) -> None:
        self.policy = policy
        self.cfg = cfg or AcaasConfig()
        self.min_chunk_tokens = max(16, min_chunk_tokens)

    def evaluate_coalesce(
        self,
        req: RequestObservation,
        leader: ActiveLeaderObservation,
        sys: SystemObservation,
        cost: HardwareCostModel,
    ) -> CoalesceEval:
        if (
            sys.kv_memory_pressure >= self.cfg.kv_coalesce_block_threshold
            or req.request_age_ms >= self.cfg.max_wait_before_promote_ms
            or leader.shared_tokens == 0
        ):
            return CoalesceEval(False, -1.0, 0.0, 0.0)

        occ = _clamp(sys.gpu_batch_occupancy, 0.0, 1.0)
        shared_compute_saved_us = cost.predict_marginal_prefill_us(leader.shared_tokens, occ)
        leader_wait_us = cost.predict_marginal_prefill_us(leader.remaining_tokens_to_shared, occ)
        suffix_tokens = max(0, req.prompt_tokens - leader.shared_tokens)
        suffix_us = cost.predict_marginal_prefill_us(suffix_tokens, occ)

        total_prefill_demand = sys.queued_prefill_tokens + req.uncached_tokens
        pipe_saturated = total_prefill_demand >= cost.prefill_saturation_tokens
        if pipe_saturated:
            independent_cost_us = leader_wait_us + shared_compute_saved_us + suffix_us
        else:
            independent_cost_us = cost.predict_marginal_prefill_us(req.uncached_tokens, occ)

        anticipated_decode_steps = 8.0 * (1.0 + 0.5 * occ)
        wave_congestion_us = (
            float(leader.waiting_followers + 1)
            * cost.decode_per_seq_us
            * self.cfg.wave_congestion_weight
            * anticipated_decode_steps
            * (0.5 + sys.kv_memory_pressure)
        )
        lost_batching_us = (
            (1.0 - occ) * leader_wait_us * self.cfg.lost_batching_weight
            if not pipe_saturated
            else 0.0
        )

        slo_risk_us = 0.0
        if req.ttft_slo_ms is not None:
            expected_wait_plus_suffix_ms = float(req.request_age_ms) + (
                leader_wait_us + suffix_us
            ) / 1000.0
            if expected_wait_plus_suffix_ms > float(req.ttft_slo_ms) * 0.90:
                slo_risk_us = independent_cost_us + 100_000.0

        coalesce_cost_us = (
            leader_wait_us + suffix_us + wave_congestion_us + lost_batching_us + slo_risk_us
        )
        net_savings_us = independent_cost_us - coalesce_cost_us
        effective_margin = min(self.cfg.coalesce_margin_us, independent_cost_us * 0.15)
        return CoalesceEval(
            should_coalesce=net_savings_us > effective_margin,
            net_savings_us=net_savings_us,
            independent_cost_us=independent_cost_us,
            coalesce_cost_us=coalesce_cost_us,
        )

    def evaluate_admission(
        self,
        req: RequestObservation,
        sys: SystemObservation,
        cost: HardwareCostModel,
    ) -> AdmissionEval:
        starvation_promoted = req.request_age_ms >= self.cfg.max_wait_before_promote_ms

        recommended_chunk_cap: Optional[int] = None
        tpot_defer = False
        if sys.min_active_tpot_slo_us is not None:
            if sys.running_decode_count > 0 and req.uncached_tokens > 0 and not starvation_promoted:
                target_step_us = float(sys.min_active_tpot_slo_us) * self.cfg.tpot_slo_guard_ratio
                cap = cost.max_prefill_tokens_for_tpot_budget(
                    target_step_us,
                    sys.running_decode_count,
                    sys.avg_active_kv_tokens,
                    sys.gpu_batch_occupancy,
                    self.min_chunk_tokens,
                )
                if cap == 0:
                    urgent_ttft = req.ttft_slo_ms is not None and (
                        req.request_age_ms * 2 >= req.ttft_slo_ms
                    )
                    if (
                        req.request_age_ms < self.cfg.max_defer_ms
                        and req.critical_path_tokens == 0
                        and not urgent_ttft
                    ):
                        tpot_defer = True
                    else:
                        recommended_chunk_cap = self.min_chunk_tokens
                else:
                    recommended_chunk_cap = cap

        kv_defer = (
            not starvation_promoted
            and sys.kv_memory_pressure >= self.cfg.kv_defer_threshold
            and sys.running_decode_count > 0
            and req.uncached_tokens > 0
            and req.critical_path_tokens == 0
            and req.request_age_ms < self.cfg.max_defer_ms
        )

        if tpot_defer or kv_defer:
            reason = "kv_memory_pressure" if kv_defer else "tpot_slo_protection"
            return AdmissionEval(
                defer=True,
                starvation_promoted=False,
                score=-1000.0,
                recommended_chunk_cap=recommended_chunk_cap,
                action_kind="defer_admission",
                defer_reason=reason,
            )

        cp_term = 0.0
        if req.has_agent_hints and req.critical_path_tokens > 0:
            cp_term = self.cfg.w_critical_path * (
                min(float(req.critical_path_tokens) / 512.0, 4.0)
                + 0.25 * float(min(req.pending_descendants, 8))
            )

        slo_term = 0.0
        if req.ttft_slo_ms is not None:
            slack_ms = float(req.ttft_slo_ms) - float(req.request_age_ms)
            urgency = 3.0 if slack_ms <= 0.0 else min(200.0 / max(slack_ms, 20.0), 2.5)
            slo_term = self.cfg.w_slo_urgency * urgency

        cache_ratio = (
            float(req.warm_cache_tokens) / float(req.prompt_tokens)
            if req.prompt_tokens > 0
            else 0.0
        )
        cache_term = self.cfg.w_cache_affinity * cache_ratio * (1.0 + sys.kv_memory_pressure)

        age_term = self.cfg.w_aging * min(
            float(req.request_age_ms) / max(self.cfg.starvation_horizon_ms, 100.0), 8.0
        )
        pri = max(-10, min(10, req.user_priority))
        priority_term = self.cfg.w_user_priority * float(pri)
        if starvation_promoted:
            starvation_bonus = 12.0 if (req.user_priority < 0 and req.critical_path_tokens == 0) else 100.0
        else:
            starvation_bonus = 0.0
        score = starvation_bonus + cp_term + slo_term + cache_term + age_term + priority_term

        if cp_term >= cache_term and cp_term > 0.25:
            action_kind = "critical_path_prioritize"
        elif req.warm_cache_tokens > 0 and cache_term > 0.15:
            action_kind = "cache_aware_batch"
        else:
            action_kind = "run_independent"

        return AdmissionEval(
            defer=False,
            starvation_promoted=starvation_promoted,
            score=score,
            recommended_chunk_cap=recommended_chunk_cap,
            action_kind=action_kind,
        )

    def relax_tpot_cap_for_kv_pressure(
        self,
        base_cap: int,
        full_budget: int,
        effective_kv_pressure: float,
    ) -> int:
        if effective_kv_pressure <= self.cfg.kv_tpot_relax_start or base_cap >= full_budget:
            return base_cap
        span = max(self.cfg.kv_tpot_relax_full - self.cfg.kv_tpot_relax_start, 0.05)
        lam = _clamp((effective_kv_pressure - self.cfg.kv_tpot_relax_start) / span, 0.0, 1.0)
        ceil = full_budget if effective_kv_pressure >= 0.90 else min(full_budget, max(full_budget // 2, 512))
        blended = int(math.floor((1.0 - lam) * float(base_cap) + lam * float(ceil)))
        return min(full_budget, max(base_cap, blended))

    def compute_retention_bonus(self, req: RequestObservation, sys: SystemObservation) -> int:
        if self.policy in (
            SchedulingPolicy.FIFO,
            SchedulingPolicy.LONGEST_PREFIX_MATCH,
            SchedulingPolicy.UNCONDITIONAL_COALESCING,
            SchedulingPolicy.CRITICAL_PATH_ONLY,
        ):
            return 0
        if self.policy == SchedulingPolicy.CONTINUUM_TTL:
            pause_ms = (
                req.expected_tool_pause_ms
                if req.expected_tool_pause_ms is not None
                else (600 if req.expected_followup else 0)
            )
            if pause_ms == 0:
                return 0
            val = (float(pause_ms) / max(sys.avg_step_ms, 5.0)) * 30.0
            return int(_clamp(val, 500.0, 20_000.0))
        if self.policy == SchedulingPolicy.TOPAS_WORKFLOW:
            bonus = 0
            if req.pending_descendants > 0:
                bonus += min(req.pending_descendants, 8) * 2_000 + 6_000
            if req.expected_followup:
                bonus += 4_000
            return bonus

        raw = 0.0
        if req.expected_tool_pause_ms is not None and req.expected_tool_pause_ms > 0:
            est_steps = float(req.expected_tool_pause_ms) / max(sys.avg_step_ms, 5.0)
            raw += _clamp(est_steps * 24.0 * self.cfg.tool_ttl_scale, 400.0, 14_000.0)
        if req.pending_descendants > 0:
            raw += 5_000.0 + float(min(req.pending_descendants, 8)) * 1_500.0
        if req.expected_followup:
            raw += 2_500.0
        if raw <= 0.0:
            return 0
        kv = _clamp(sys.kv_memory_pressure, 0.0, 1.0)
        if kv <= 0.65:
            decay = 1.0
        elif kv >= 0.88:
            decay = 0.0
        else:
            decay = (0.88 - kv) / 0.23
        return _round_half_away(raw * decay)
