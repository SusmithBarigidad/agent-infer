"""Zero-fork vLLM V1 `--scheduler-cls` plugin implementing AgentInfer ACAAS.

Usage with unmodified vLLM V1:
    PYTHONPATH=/path/to/repo VLLM_USE_V1=1 python3 -m vllm.entrypoints.openai.api_server \\
        --model Qwen/Qwen3-8B \\
        --enable-prefix-caching --enable-chunked-prefill \\
        --scheduler-cls integrations.vllm_acaas.acaas_scheduler.AcaasV1Scheduler

Compatible both when imported inside live `vllm` V1 and under standalone mock tests.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .acaas_core import (
    AcaasConfig,
    AcaasDecisionEngine,
    ActiveLeaderObservation,
    HardwareCostModel,
    RequestObservation,
    SchedulingPolicy,
    SystemObservation,
)

try:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler as _BaseVllmScheduler  # type: ignore
except ImportError:
    try:
        from vllm.v1.core.sched.scheduler import Scheduler as _BaseVllmScheduler  # type: ignore
    except ImportError:  # Standalone unit testing outside GPU environment

        class _BaseVllmScheduler:  # pragma: no cover - overridden in test doubles
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.waiting = deque()
                self.running = []
                self.kv_cache_manager = None
                self.max_num_batched_tokens = 2048
                self.max_num_scheduled_tokens = 2048

            def add_request(self, request: Any) -> None:
                self.waiting.append(request)

            def schedule(self, *args: Any, **kwargs: Any) -> Any:
                return None

            def update_from_output(self, scheduler_output: Any, model_runner_output: Any) -> Any:
                return None

            def finish_requests(self, request_ids: Any, finished_status: Any) -> Any:
                return []


@dataclass
class AgentRequestMeta:
    submitted_at_s: float = field(default_factory=time.monotonic)
    critical_path_tokens: int = 0
    pending_descendants: int = 0
    expected_followup: bool = False
    expected_tool_pause_ms: Optional[int] = None
    ttft_slo_ms: Optional[int] = None
    tpot_slo_ms: Optional[int] = None
    user_priority: int = 0
    has_agent_hints: bool = False


def _extract_agent_meta(request: Any) -> AgentRequestMeta:
    now = time.monotonic()
    prio = getattr(request, "priority", 0) or 0
    sp = getattr(request, "sampling_params", None)
    extra = getattr(sp, "extra_args", None) if sp is not None else None
    if not isinstance(extra, dict):
        return AgentRequestMeta(submitted_at_s=now, user_priority=int(prio))

    acaas = extra.get("acaas") if isinstance(extra.get("acaas"), dict) else extra
    cp = int(acaas.get("critical_path_tokens", 0) or 0)
    desc = int(acaas.get("pending_descendants", 0) or 0)
    ttft = acaas.get("ttft_slo_ms") or acaas.get("deadline_ms")
    tpot = acaas.get("tpot_slo_ms")
    pause = acaas.get("expected_tool_pause_ms")
    followup = bool(acaas.get("expected_followup", False))
    user_p = int(acaas.get("priority", prio) or 0)
    has_hints = any(
        x is not None for x in (ttft, tpot, pause)
    ) or cp > 0 or desc > 0 or followup or user_p != 0
    return AgentRequestMeta(
        submitted_at_s=now,
        critical_path_tokens=cp,
        pending_descendants=desc,
        expected_followup=followup,
        expected_tool_pause_ms=int(pause) if pause is not None else None,
        ttft_slo_ms=int(ttft) if ttft is not None else None,
        tpot_slo_ms=int(tpot) if tpot is not None else None,
        user_priority=user_p,
        has_agent_hints=has_hints,
    )


def _iter_waiting(waiting: Any) -> List[Any]:
    return list(waiting)


def _replace_waiting(waiting: Any, ordered: List[Any]) -> None:
    # Support standard Python list/deque as well as vLLM V1 RequestQueue.
    if isinstance(waiting, (list, deque)):
        waiting.clear()
        waiting.extend(ordered)
        return
    # RequestQueue exposes popleft()/append()/prepend_requests() across vLLM V1 versions.
    if hasattr(waiting, "clear") and hasattr(waiting, "extend"):
        waiting.clear()
        waiting.extend(ordered)
    elif hasattr(waiting, "pop_request") and hasattr(waiting, "add_request"):
        while len(waiting) > 0:
            waiting.pop_request()
        for r in ordered:
            waiting.add_request(r)


def _common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


class AcaasV1Scheduler(_BaseVllmScheduler):
    """Drop-in `vllm.v1.core.sched.scheduler.Scheduler` subclass adding ACAAS scheduling."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        model_id = os.environ.get("ACAAS_MODEL_ID", "Qwen/Qwen3-8B")
        vllm_cfg = getattr(self, "vllm_config", None)
        if vllm_cfg is not None:
            model_cfg = getattr(vllm_cfg, "model_config", None)
            if model_cfg is not None and getattr(model_cfg, "model", None):
                model_id = str(model_cfg.model)

        self.cost_model = HardwareCostModel.for_model_id(model_id)
        self.enable_coalescing = os.environ.get(
            "ACAAS_ENABLE_COALESCE",
            "0" if os.environ.get("ACAAS_VLLM_NATIVE_APC", "0") == "1" else "1",
        ) != "0"
        self.enable_tpot_cap = os.environ.get("ACAAS_ENABLE_TPOT_CAP", "1") != "0"
        self.enable_agent_meta = os.environ.get("ACAAS_ENABLE_AGENT_META", "1") != "0"
        self.enable_kv_ttl = os.environ.get("ACAAS_ENABLE_KV_TTL", "0") == "1"
        self.kv_ttl_pressure_limit = float(os.environ.get("ACAAS_KV_TTL_PRESSURE_LIMIT", "0.90"))
        self.enable_starvation = os.environ.get("ACAAS_ENABLE_STARVATION", "1") != "0"
        self.enable_kv_relax = os.environ.get("ACAAS_ENABLE_KV_RELAX", "1") != "0"

        cfg = AcaasConfig()
        cfg.kv_tpot_relax_start = float(os.environ.get("ACAAS_KV_RELAX_START", "0.40"))
        cfg.kv_tpot_relax_full = float(os.environ.get("ACAAS_KV_RELAX_FULL", "0.80"))
        if not self.enable_starvation:
            cfg.max_wait_before_promote_ms = 1_000_000_000

        self.acaas_engine = AcaasDecisionEngine(
            policy=SchedulingPolicy.ADAPTIVE_COST_AWARE,
            cfg=cfg,
            min_chunk_tokens=64,
        )
        self.block_size = int(getattr(self, "block_size", 16) or 16)
        self.min_shared_tokens = int(os.environ.get("ACAAS_MIN_SHARED_TOKENS", "128"))

        self._meta: Dict[str, AgentRequestMeta] = {}
        # leader_req_id -> list[(follower_req_id, follower_req, shared_tokens, joined_s)]
        self._coalesced_followers: Dict[str, List[Tuple[str, Any, int, float]]] = {}
        self._retain_until_by_block_id: Dict[int, float] = {}
        self._kv_ttl_hooked: bool = False
        self._last_schedule_t: Optional[float] = None
        self._last_step_counts: Tuple[int, int, int, float] = (0, 0, 0, 0.0)
        self._avg_step_ms_ewma: float = max(10.0, self.cost_model.decode_base_us / 1000.0)
        self._stats: Dict[str, int] = {
            "coalesced_requests_total": 0,
            "coalesced_tokens_saved_total": 0,
            "coalesce_failovers_total": 0,
            "deferred_decisions_total": 0,
            "tpot_budget_caps_total": 0,
            "kv_relax_steps_total": 0,
            "starvation_promotions_total": 0,
            "kv_ttl_blocks_tagged_total": 0,
            "kv_ttl_evictions_deferred_total": 0,
            "steps_total": 0,
        }
        self._stats_path = os.environ.get("ACAAS_STATS_PATH")
        if self.enable_kv_ttl:
            self._install_kv_ttl_hook()

    def _install_kv_ttl_hook(self) -> None:
        if self._kv_ttl_hooked:
            return
        mgr = getattr(self, "kv_cache_manager", None)
        pool = getattr(mgr, "block_pool", None) if mgr is not None else None
        fq = getattr(pool, "free_block_queue", None) if pool is not None else None
        if fq is None or not hasattr(fq, "popleft") or not hasattr(fq, "append"):
            return

        orig_popleft = fq.popleft
        orig_popleft_n = getattr(fq, "popleft_n", None)
        sched = self

        def _ttl_popleft() -> Any:
            blk = orig_popleft()
            kv_pressure = sched._kv_utilization()
            if kv_pressure < sched.kv_ttl_pressure_limit and sched._retain_until_by_block_id:
                now = time.monotonic()
                skips = 0
                while skips < 16:
                    bid = getattr(blk, "block_id", None)
                    exp = sched._retain_until_by_block_id.get(bid, 0.0) if bid is not None else 0.0
                    if exp > now and int(getattr(fq, "num_free_blocks", 0) or 0) > 0:
                        fq.append(blk)
                        sched._stats["kv_ttl_evictions_deferred_total"] += 1
                        blk = orig_popleft()
                        skips += 1
                    else:
                        if bid is not None and exp <= now:
                            sched._retain_until_by_block_id.pop(bid, None)
                        break
            bid = getattr(blk, "block_id", None)
            if bid is not None:
                sched._retain_until_by_block_id.pop(bid, None)
            return blk

        fq.popleft = _ttl_popleft
        if callable(orig_popleft_n):
            def _ttl_popleft_n(n: int) -> List[Any]:
                if n <= 0:
                    return []
                return [_ttl_popleft() for _ in range(n)]
            fq.popleft_n = _ttl_popleft_n

        # Wrap KVCacheManager.free(request) so blocks are tagged BEFORE normal EOS release.
        orig_free = getattr(mgr, "free", None)
        if callable(orig_free):
            def _ttl_free(request: Any, *f_args: Any, **f_kwargs: Any) -> Any:
                rid = str(getattr(request, "request_id", ""))
                if rid:
                    meta = sched._meta.pop(rid, None) or _extract_agent_meta(request)
                    sched._tag_retained_blocks(rid, meta)
                return orig_free(request, *f_args, **f_kwargs)
            mgr.free = _ttl_free

        self._kv_ttl_hooked = True

    def add_request(self, request: Any) -> None:
        rid = str(getattr(request, "request_id", id(request)))
        self._meta[rid] = _extract_agent_meta(request)
        super().add_request(request)

    def _kv_utilization(self) -> float:
        mgr = getattr(self, "kv_cache_manager", None)
        if mgr is None:
            return 0.0
        pool = getattr(mgr, "block_pool", None)
        if pool is not None:
            total = float(getattr(pool, "num_gpu_blocks", 0) or 0)
            free_q = getattr(pool, "free_block_queue", None)
            free_n = float(getattr(free_q, "num_free_blocks", 0) or 0) if free_q is not None else 0.0
            if total > 0.0:
                return max(0.0, min(1.0, (total - free_n) / total))
        usage = getattr(mgr, "usage", None)
        if isinstance(usage, (int, float)):
            return float(max(0.0, min(1.0, usage)))
        return 0.0

    def _effective_kv_pressure(self, sys_obs: SystemObservation) -> float:
        mgr = getattr(self, "kv_cache_manager", None)
        pool = getattr(mgr, "block_pool", None) if mgr is not None else None
        total_blocks = float(getattr(pool, "num_gpu_blocks", 0) or 0) if pool is not None else 0.0
        total_kv_tokens = total_blocks * float(max(self.block_size, 1))
        if total_kv_tokens > 0.0:
            backlog_frac = 0.5 * float(sys_obs.queued_prefill_tokens) / total_kv_tokens
            return min(1.0, max(sys_obs.kv_memory_pressure, sys_obs.kv_memory_pressure + backlog_frac))
        return sys_obs.kv_memory_pressure

    def _warm_prefix_tokens(self, req: Any) -> int:
        mgr = getattr(self, "kv_cache_manager", None)
        if mgr is None:
            return 0
        cached_fn = getattr(mgr, "get_num_cached_tokens", None)
        if callable(cached_fn):
            try:
                return int(cached_fn(req) or 0)
            except Exception:
                pass
        getter = getattr(mgr, "get_computed_blocks", None)
        if callable(getter):
            try:
                res = getter(req)
                if isinstance(res, tuple) and len(res) >= 2 and isinstance(res[1], int):
                    return int(res[1])
            except Exception:
                return 0
        return int(getattr(req, "num_computed_tokens", 0) or 0)

    def _release_ready_followers(self, waiting_list: List[Any]) -> None:
        if not self._coalesced_followers:
            return
        running_by_id = {str(getattr(r, "request_id", id(r))): r for r in self.running}
        now = time.monotonic()
        still_waiting: Dict[str, List[Tuple[str, Any, int, float]]] = {}

        for leader_id, followers in self._coalesced_followers.items():
            leader = running_by_id.get(leader_id)
            if leader is None:
                # Leader finished, preempted, or failed -> release followers immediately.
                self._stats["coalesce_failovers_total"] += len(followers)
                for _fid, freq, _shared, _t in followers:
                    waiting_list.insert(0, freq)
                continue

            computed = int(getattr(leader, "num_computed_tokens", 0) or 0)
            rem_followers: List[Tuple[str, Any, int, float]] = []
            for fid, freq, shared, joined_s in followers:
                waited_ms = (now - joined_s) * 1000.0
                if computed >= shared:
                    self._stats["coalesced_tokens_saved_total"] += shared
                    waiting_list.insert(0, freq)
                elif waited_ms >= float(self.acaas_engine.cfg.max_wait_before_promote_ms):
                    self._stats["starvation_promotions_total"] += 1
                    waiting_list.insert(0, freq)
                else:
                    rem_followers.append((fid, freq, shared, joined_s))
            if rem_followers:
                still_waiting[leader_id] = rem_followers
        self._coalesced_followers = still_waiting

    def _build_sys_obs(self, waiting_count: int) -> SystemObservation:
        decode_cnt = 0
        kv_sum = 0
        queued_prefill = 0
        min_tpot: Optional[int] = None
        for r in self.running:
            prompt_len = int(getattr(r, "num_prompt_tokens", len(getattr(r, "prompt_token_ids", []))))
            comp = int(getattr(r, "num_computed_tokens", 0) or 0)
            kv_sum += max(comp, prompt_len)
            if comp >= prompt_len:
                decode_cnt += 1
                rid = str(getattr(r, "request_id", id(r)))
                meta = self._meta.get(rid)
                if meta and meta.tpot_slo_ms is not None:
                    t_us = meta.tpot_slo_ms * 1000
                    min_tpot = t_us if min_tpot is None else min(min_tpot, t_us)
            else:
                queued_prefill += max(0, prompt_len - comp)
        max_seqs = float(getattr(self, "max_num_running_reqs", 128) or 128)
        avg_kv = kv_sum // len(self.running) if self.running else 0
        return SystemObservation(
            gpu_batch_occupancy=max(0.0, min(1.0, len(self.running) / max_seqs)),
            kv_memory_pressure=self._kv_utilization(),
            running_decode_count=decode_cnt,
            avg_active_kv_tokens=avg_kv,
            min_active_tpot_slo_us=min_tpot,
            queued_prefill_tokens=queued_prefill,
            avg_step_ms=self._avg_step_ms_ewma,
            waiting_ready_count=waiting_count,
        )

    def _find_leader(
        self,
        req: Any,
        warm_tokens: int,
        queued_tokens: int,
    ) -> Optional[Tuple[str, ActiveLeaderObservation]]:
        ptoks = getattr(req, "prompt_token_ids", None)
        if not ptoks or len(ptoks) < self.min_shared_tokens:
            return None
        best: Optional[Tuple[str, ActiveLeaderObservation]] = None
        for r in self.running:
            rp = getattr(r, "prompt_token_ids", None)
            if not rp:
                continue
            r_comp = int(getattr(r, "num_computed_tokens", 0) or 0)
            r_plen = len(rp)
            if r_comp >= r_plen:
                continue
            lcp = _common_prefix_len(rp, ptoks)
            shared_aligned = (lcp // self.block_size) * self.block_size
            if shared_aligned < self.min_shared_tokens or shared_aligned <= warm_tokens:
                continue
            rem = max(0, shared_aligned - r_comp)
            if rem == 0:
                continue
            lid = str(getattr(r, "request_id", id(r)))
            obs = ActiveLeaderObservation(
                seq_id=abs(hash(lid)) & 0xFFFFFFFF,
                shared_tokens=shared_aligned,
                remaining_tokens_to_shared=rem,
                waiting_followers=len(self._coalesced_followers.get(lid, ())),
            )
            if best is None or obs.shared_tokens > best[1].shared_tokens:
                best = (lid, obs)
        return best

    def schedule(self, *args: Any, **kwargs: Any) -> Any:
        now = time.monotonic()
        waiting_list = _iter_waiting(self.waiting)
        self._release_ready_followers(waiting_list)

        sys_obs = self._build_sys_obs(len(waiting_list))
        for r in waiting_list:
            pt = len(getattr(r, "prompt_token_ids", []) or [])
            sys_obs.queued_prefill_tokens += max(0, pt - int(getattr(r, "num_computed_tokens", 0) or 0))

        admissible: List[Tuple[float, int, Any]] = []
        deferred: List[Any] = []
        min_cap: Optional[int] = None
        urgent_starv = False
        bg_starv = False

        for idx, req in enumerate(waiting_list):
            rid = str(getattr(req, "request_id", id(req)))
            meta = self._meta.setdefault(rid, _extract_agent_meta(req))
            age_ms = int((now - meta.submitted_at_s) * 1000.0)
            prompt_len = int(getattr(req, "num_prompt_tokens", len(getattr(req, "prompt_token_ids", []))))
            warm = self._warm_prefix_tokens(req)
            req_obs = RequestObservation(
                prompt_tokens=prompt_len,
                warm_cache_tokens=warm,
                uncached_tokens=max(0, prompt_len - warm),
                request_age_ms=age_ms,
                critical_path_tokens=meta.critical_path_tokens if self.enable_agent_meta else 0,
                pending_descendants=meta.pending_descendants if self.enable_agent_meta else 0,
                expected_followup=meta.expected_followup if self.enable_agent_meta else False,
                expected_tool_pause_ms=(
                    meta.expected_tool_pause_ms if self.enable_agent_meta else None
                ),
                ttft_slo_ms=meta.ttft_slo_ms,
                tpot_slo_ms=meta.tpot_slo_ms,
                user_priority=meta.user_priority,
                has_agent_hints=(
                    meta.has_agent_hints
                    if self.enable_agent_meta
                    else (
                        meta.ttft_slo_ms is not None
                        or meta.tpot_slo_ms is not None
                        or meta.user_priority != 0
                    )
                ),
            )

            # In-flight prefix coalescing gate onto active prefilling leaders in `self.running`
            if self.enable_coalescing and int(getattr(req, "num_computed_tokens", 0) or 0) == 0:
                found = self._find_leader(req, warm, sys_obs.queued_prefill_tokens)
                if found is not None:
                    lid, leader_obs = found
                    ev_c = self.acaas_engine.evaluate_coalesce(
                        req_obs, leader_obs, sys_obs, self.cost_model
                    )
                    if ev_c.should_coalesce:
                        self._coalesced_followers.setdefault(lid, []).append(
                            (rid, req, leader_obs.shared_tokens, now)
                        )
                        self._stats["coalesced_requests_total"] += 1
                        continue

            ev = self.acaas_engine.evaluate_admission(req_obs, sys_obs, self.cost_model)
            if ev.starvation_promoted:
                if req_obs.user_priority < 0 and req_obs.critical_path_tokens == 0:
                    bg_starv = True
                else:
                    urgent_starv = True
                self._stats["starvation_promotions_total"] += 1
            if ev.defer:
                self._stats["deferred_decisions_total"] += 1
                deferred.append(req)
            else:
                if ev.recommended_chunk_cap is not None:
                    min_cap = (
                        ev.recommended_chunk_cap
                        if min_cap is None
                        else min(min_cap, ev.recommended_chunk_cap)
                    )
                admissible.append((ev.score, idx, req))

        admissible.sort(key=lambda t: (-t[0], t[1]))
        reordered = [t[2] for t in admissible] + deferred
        _replace_waiting(self.waiting, reordered)

        # Dynamically narrow step token budget when active decodes carry TPOT SLOs.
        budget_attr = (
            "max_num_scheduled_tokens"
            if hasattr(self, "max_num_scheduled_tokens")
            else "max_num_batched_tokens"
        )
        orig_budget = getattr(self, budget_attr, None)
        prefill_cap_tokens = 0
        try:
            if (
                self.enable_tpot_cap
                and orig_budget is not None
                and not urgent_starv
                and sys_obs.running_decode_count > 0
                and sys_obs.min_active_tpot_slo_us is not None
            ):
                cap = min_cap
                if cap is None:
                    cap = self.cost_model.max_prefill_tokens_for_tpot_budget(
                        float(sys_obs.min_active_tpot_slo_us)
                        * self.acaas_engine.cfg.tpot_slo_guard_ratio,
                        sys_obs.running_decode_count,
                        sys_obs.avg_active_kv_tokens,
                        sys_obs.gpu_batch_occupancy,
                        self.acaas_engine.min_chunk_tokens,
                    )
                if bg_starv:
                    cap = max(cap, min(int(orig_budget), max(self.acaas_engine.min_chunk_tokens, 256)))
                if self.enable_kv_relax:
                    eff_kv = self._effective_kv_pressure(sys_obs)
                    relaxed = self.acaas_engine.relax_tpot_cap_for_kv_pressure(
                        cap, int(orig_budget), eff_kv
                    )
                    if relaxed > cap:
                        self._stats["kv_relax_steps_total"] += 1
                        cap = relaxed
                effective_budget = max(sys_obs.running_decode_count, 1) + cap
                if cap >= 0 and effective_budget < orig_budget:
                    setattr(self, budget_attr, effective_budget)
                    self._stats["tpot_budget_caps_total"] += 1
                    prefill_cap_tokens = cap
            self._last_schedule_t = time.monotonic()
            self._last_step_counts = (
                prefill_cap_tokens,
                sys_obs.running_decode_count,
                sys_obs.avg_active_kv_tokens,
                sys_obs.gpu_batch_occupancy,
            )
            self._stats["steps_total"] += 1
            return super().schedule(*args, **kwargs)
        finally:
            if orig_budget is not None:
                setattr(self, budget_attr, orig_budget)

    def update_from_output(self, scheduler_output: Any, model_runner_output: Any) -> Any:
        if self._last_schedule_t is not None:
            step_us = int((time.monotonic() - self._last_schedule_t) * 1e6)
            pt, dec, kv, occ = self._last_step_counts
            actual_sched = getattr(scheduler_output, "total_num_scheduled_tokens", None)
            if isinstance(actual_sched, int):
                pt = max(0, actual_sched - dec)
            self.cost_model.observe_step(pt, dec, kv, occ, step_us)
            if step_us > 50:
                self._avg_step_ms_ewma = max(
                    1.0, min(5000.0, 0.85 * self._avg_step_ms_ewma + 0.15 * (step_us / 1000.0))
                )
        res = super().update_from_output(scheduler_output, model_runner_output)
        if self._stats_path and (self._stats["steps_total"] % 50 == 0):
            self.dump_stats(self._stats_path)
        return res

    def _tag_retained_blocks(self, rid: str, meta: AgentRequestMeta) -> None:
        if not self.enable_kv_ttl or (not meta.expected_followup and not meta.expected_tool_pause_ms):
            return
        mgr = getattr(self, "kv_cache_manager", None)
        getter = getattr(mgr, "get_block_ids", None) if mgr is not None else None
        if not callable(getter):
            return
        ttl_ms = float(meta.expected_tool_pause_ms or 500)
        ttl_s = max(0.1, min(2.0, ttl_ms / 1000.0))
        exp = time.monotonic() + ttl_s
        try:
            groups = getter(rid)
        except Exception:
            return
        stack = [groups]
        while stack:
            cur = stack.pop()
            if isinstance(cur, int) and cur > 0:
                self._retain_until_by_block_id[cur] = exp
                self._stats["kv_ttl_blocks_tagged_total"] += 1
            elif isinstance(cur, (list, tuple)):
                stack.extend(cur)

    def finish_requests(self, request_ids: Any, finished_status: Any) -> Any:
        if request_ids is not None:
            rids = [request_ids] if isinstance(request_ids, str) else list(request_ids)
            if self.enable_kv_ttl:
                self._install_kv_ttl_hook()
            for rid in rids:
                meta = self._meta.pop(str(rid), None)
                if meta is not None:
                    self._tag_retained_blocks(str(rid), meta)
        if self._stats_path and request_ids is not None:
            self.dump_stats(self._stats_path)
        return super().finish_requests(request_ids, finished_status)

    def dump_stats(self, path: str) -> None:
        try:
            payload = {
                "toggles": {
                    "enable_coalescing": self.enable_coalescing,
                    "enable_tpot_cap": self.enable_tpot_cap,
                    "enable_agent_meta": self.enable_agent_meta,
                    "enable_kv_ttl": self.enable_kv_ttl,
                    "enable_starvation": self.enable_starvation,
                    "enable_kv_relax": self.enable_kv_relax,
                },
                "acaas_stats": dict(self._stats),
                "calibration_scale": self.cost_model.calibration_scale,
                "observed_steps": self.cost_model.observed_steps,
                "avg_step_ms_ewma": self._avg_step_ms_ewma,
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except OSError:
            pass
