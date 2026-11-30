"""Unit tests for `AcaasV1Scheduler` against a mock vLLM V1 Scheduler & KVCacheManager."""

import time
import unittest
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from integrations.vllm_acaas.acaas_scheduler import AcaasV1Scheduler


@dataclass
class MockSamplingParams:
    extra_args: Optional[Dict[str, Any]] = None


@dataclass
class MockRequest:
    request_id: str
    prompt_token_ids: List[int]
    num_computed_tokens: int = 0
    priority: int = 0
    sampling_params: MockSamplingParams = field(default_factory=MockSamplingParams)

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)


class MockFreeQueue:
    def __init__(self, free_blocks: int) -> None:
        self.num_free_blocks = free_blocks


class MockBlockPool:
    def __init__(self, total: int, free: int) -> None:
        self.num_gpu_blocks = total
        self.free_block_queue = MockFreeQueue(free)


class MockKvCacheManager:
    def __init__(self, total: int = 1000, free: int = 900) -> None:
        self.block_pool = MockBlockPool(total, free)
        self.warm_tokens: Dict[str, int] = {}

    def get_computed_blocks(self, req: MockRequest):
        return ([], self.warm_tokens.get(req.request_id, 0))


class MockBaseVllmScheduler:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.waiting = deque()
        self.running: List[MockRequest] = []
        self.kv_cache_manager = MockKvCacheManager()
        self.max_num_scheduled_tokens = 2048
        self.last_budget_seen: Optional[int] = None
        self.last_waiting_order: List[str] = []

    def add_request(self, request: MockRequest) -> None:
        self.waiting.append(request)

    def schedule(self) -> Dict[str, Any]:
        self.last_budget_seen = self.max_num_scheduled_tokens
        self.last_waiting_order = [r.request_id for r in self.waiting]
        return {"waiting_order": self.last_waiting_order, "budget": self.last_budget_seen}

    def update_from_output(self, scheduler_output: Any, model_runner_output: Any) -> Any:
        return None

    def finish_requests(self, request_ids: Any, finished_status: Any) -> None:
        pass


class TestableAcaasScheduler(AcaasV1Scheduler):
    """Binds `MockBaseVllmScheduler` behaviors ahead of `AcaasV1Scheduler` for local tests."""

    def __init__(self) -> None:
        self.waiting = deque()
        self.running = []
        self.kv_cache_manager = MockKvCacheManager()
        self.max_num_scheduled_tokens = 2048
        self.max_num_running_reqs = 64
        self.last_budget_seen = None
        self.last_waiting_order = []
        super().__init__()
        # Restore test mocks in case `_BaseVllmScheduler` initialized defaults
        self.waiting = deque()
        self.running = []
        self.kv_cache_manager = MockKvCacheManager()
        self.max_num_scheduled_tokens = 2048

    def add_request(self, request: Any) -> None:
        rid = str(request.request_id)
        from integrations.vllm_acaas.acaas_scheduler import _extract_agent_meta

        self._meta[rid] = _extract_agent_meta(request)
        self.waiting.append(request)


class VllmPluginSchedulerTests(unittest.TestCase):
    def test_coalesces_inflight_burst_then_releases_after_leader_progress(self):
        sched = TestableAcaasScheduler()
        shared = list(range(100, 740))  # 640 shared tokens
        leader = MockRequest("leader", shared + [1, 2, 3])
        leader.num_computed_tokens = 128  # leader is mid-prefill in running
        sched.running.append(leader)

        f1 = MockRequest("follower-1", shared + [4, 5, 6])
        sched.add_request(f1)
        sched.schedule()

        # Follower should be held in coalesced map while leader_rem = 512
        self.assertEqual(len(sched.waiting), 0)
        self.assertEqual(sched._stats["coalesced_requests_total"], 1)

        # Advance leader past shared_tokens=640 -> follower releases into waiting!
        leader.num_computed_tokens = 640
        sched.schedule()
        self.assertEqual([r.request_id for r in sched.waiting], ["follower-1"])
        self.assertGreaterEqual(sched._stats["coalesced_tokens_saved_total"], 640)

    def test_leader_eviction_or_completion_fails_over_follower(self):
        sched = TestableAcaasScheduler()
        shared = list(range(100, 740))
        leader = MockRequest("leader", shared + [1, 2])
        leader.num_computed_tokens = 128
        sched.running.append(leader)
        sched.add_request(MockRequest("f1", shared + [9, 9]))
        sched.schedule()
        self.assertEqual(len(sched.waiting), 0)

        # Leader disappears (failed / finished / preempted)
        sched.running.clear()
        sched.schedule()
        self.assertEqual([r.request_id for r in sched.waiting], ["f1"])
        self.assertEqual(sched._stats["coalesce_failovers_total"], 1)

    def test_tpot_slo_narrows_step_budget_temporarily_and_restores_in_finally(self):
        sched = TestableAcaasScheduler()
        # 8 active decode sequences, one with 55ms TPOT SLO
        for i in range(8):
            dec = MockRequest(
                f"dec-{i}",
                list(range(10, 210)),
                num_computed_tokens=205,
                sampling_params=MockSamplingParams(extra_args={"tpot_slo_ms": 55}),
            )
            sched._meta[dec.request_id] = __import__(
                "integrations.vllm_acaas.acaas_scheduler", fromlist=["_extract_agent_meta"]
            )._extract_agent_meta(dec)
            sched.running.append(dec)

        bg = MockRequest("bg-cold", list(range(5000, 6536)))
        sched.add_request(bg)
        sched.schedule()
        # Budget restored immediately after super().schedule()
        self.assertEqual(sched.max_num_scheduled_tokens, 2048)
        self.assertGreaterEqual(sched._stats["tpot_budget_caps_total"], 1)

    def test_metadata_free_requests_fallback_and_order_by_cache_hit(self):
        sched = TestableAcaasScheduler()
        cold = MockRequest("cold", list(range(1000, 1512)))
        warm = MockRequest("warm", list(range(2000, 2512)))
        sched.kv_cache_manager.warm_tokens["warm"] = 384
        sched.add_request(cold)
        sched.add_request(warm)
        sched.schedule()
        self.assertEqual([r.request_id for r in sched.waiting], ["warm", "cold"])

    def test_starvation_promotion_rescues_old_low_priority_request(self):
        sched = TestableAcaasScheduler()
        sched.acaas_engine.cfg.max_wait_before_promote_ms = 50
        victim = MockRequest("victim", list(range(1, 200)), priority=-10)
        sched.add_request(victim)
        sched._meta["victim"].submitted_at_s = time.monotonic() - 0.1
        hi = MockRequest("hi", list(range(300, 500)), priority=10)
        sched.add_request(hi)
        sched.schedule()
        self.assertEqual(sched.waiting[0].request_id, "victim")
        self.assertGreaterEqual(sched._stats["starvation_promotions_total"], 1)


if __name__ == "__main__":
    unittest.main()
