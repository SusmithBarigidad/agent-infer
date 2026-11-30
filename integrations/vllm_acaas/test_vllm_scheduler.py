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


class MockBlock:
    def __init__(self, block_id: int) -> None:
        self.block_id = block_id


class MockFreeQueue:
    def __init__(self, free_blocks: int) -> None:
        self._items: deque[MockBlock] = deque(MockBlock(i + 1) for i in range(free_blocks))

    @property
    def num_free_blocks(self) -> int:
        return len(self._items)

    def popleft(self) -> MockBlock:
        return self._items.popleft()

    def append(self, blk: MockBlock) -> None:
        self._items.append(blk)


class MockBlockPool:
    def __init__(self, total: int, free: int) -> None:
        self.num_gpu_blocks = total
        self.free_block_queue = MockFreeQueue(free)


class MockKvCacheManager:
    def __init__(self, total: int = 1000, free: int = 900) -> None:
        self.block_pool = MockBlockPool(total, free)
        self.warm_tokens: Dict[str, int] = {}
        self.req_blocks: Dict[str, List[List[int]]] = {}

    def get_computed_blocks(self, req: MockRequest):
        return ([], self.warm_tokens.get(req.request_id, 0))

    def get_block_ids(self, req_id: str) -> List[List[int]]:
        return self.req_blocks.get(req_id, [])

    def free(self, req: MockRequest) -> None:
        # Simulate vLLM freeing blocks into the free queue and clearing request block table
        bids = self.req_blocks.pop(req.request_id, [])
        for grp in bids:
            for bid in grp:
                self.block_pool.free_block_queue.append(MockBlock(bid))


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

    def test_tpot_cap_toggle_disables_budget_narrowing(self):
        sched = TestableAcaasScheduler()
        sched.enable_tpot_cap = False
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
        sched.add_request(MockRequest("bg-cold", list(range(5000, 6536))))
        sched.schedule()
        self.assertEqual(sched._stats["tpot_budget_caps_total"], 0)

    def test_kv_ttl_hook_defers_under_moderate_pressure_and_evicts_high_pressure(self):
        sched = TestableAcaasScheduler()
        sched.enable_kv_ttl = True
        sched._install_kv_ttl_hook()
        tool_req = MockRequest(
            "tool-session",
            list(range(1, 64)),
            sampling_params=MockSamplingParams(
                extra_args={"expected_tool_pause_ms": 800, "expected_followup": True}
            ),
        )
        sched.add_request(tool_req)
        # Blocks 1 & 2 belong to tool_req; block 3 is unretained
        sched.kv_cache_manager.block_pool = MockBlockPool(total=10, free=3)  # pressure=0.70 < 0.85
        sched._kv_ttl_hooked = False
        sched._install_kv_ttl_hook()
        sched.kv_cache_manager.req_blocks["tool-session"] = [[1, 2]]
        sched.finish_requests(["tool-session"], "finished")
        self.assertGreaterEqual(sched._stats["kv_ttl_blocks_tagged_total"], 2)

        # Popping under 0.70 pressure should skip retained blocks 1, 2 and pop block 3 first
        popped = sched.kv_cache_manager.block_pool.free_block_queue.popleft()
        self.assertEqual(popped.block_id, 3)
        self.assertGreaterEqual(sched._stats["kv_ttl_evictions_deferred_total"], 2)

        # Under high pressure (9/10 used = 0.90 >= 0.85), TTL must not defer eviction
        sched.kv_cache_manager.block_pool.num_gpu_blocks = 20
        prev_def = sched._stats["kv_ttl_evictions_deferred_total"]
        _ = sched.kv_cache_manager.block_pool.free_block_queue.popleft()
        self.assertEqual(sched._stats["kv_ttl_evictions_deferred_total"], prev_def)

    def test_agent_meta_and_starvation_ablation_toggles(self):
        import os
        from unittest import mock

        with mock.patch.dict(
            os.environ,
            {
                "ACAAS_VLLM_NATIVE_APC": "1",
                "ACAAS_ENABLE_AGENT_META": "0",
                "ACAAS_ENABLE_STARVATION": "0",
            },
        ):
            sched = TestableAcaasScheduler()
            self.assertFalse(sched.enable_coalescing)
            self.assertFalse(sched.enable_agent_meta)
            self.assertFalse(sched.enable_starvation)

            # Starvation promotion disabled: old low-priority request must not be promoted above high-prio
            victim = MockRequest("victim", list(range(1, 100)), priority=-10)
            sched.add_request(victim)
            sched._meta["victim"].submitted_at_s = time.monotonic() - 5.0
            hi = MockRequest(
                "hi",
                list(range(200, 300)),
                priority=10,
                sampling_params=MockSamplingParams(
                    extra_args={"critical_path_tokens": 2500, "pending_descendants": 3}
                ),
            )
            sched.add_request(hi)
            sched.schedule()
            self.assertEqual(sched.waiting[0].request_id, "hi")
            self.assertEqual(sched._stats["starvation_promotions_total"], 0)

    def test_mgr_free_tags_retained_blocks_before_release(self):
        sched = TestableAcaasScheduler()
        sched.enable_kv_ttl = True
        sched.kv_cache_manager.block_pool = MockBlockPool(total=10, free=3)  # pressure=0.70 < 0.90
        sched._install_kv_ttl_hook()

        tool_req = MockRequest(
            "eos-tool-req",
            list(range(1, 64)),
            sampling_params=MockSamplingParams(
                extra_args={"expected_tool_pause_ms": 600, "expected_followup": True}
            ),
        )
        sched.add_request(tool_req)
        sched.kv_cache_manager.block_pool.free_block_queue._items.clear()
        sched.kv_cache_manager.req_blocks["eos-tool-req"] = [[41, 42]]
        # Simulate vLLM freeing on normal EOS (without finish_requests), followed by an untagged block 3
        sched.kv_cache_manager.free(tool_req)
        sched.kv_cache_manager.block_pool.free_block_queue.append(MockBlock(3))
        self.assertGreaterEqual(sched._stats["kv_ttl_blocks_tagged_total"], 2)
        popped = sched.kv_cache_manager.block_pool.free_block_queue.popleft()
        self.assertEqual(popped.block_id, 3)
        self.assertGreaterEqual(sched._stats["kv_ttl_evictions_deferred_total"], 2)

    def test_bg_starvation_does_not_leapfrog_active_dag_critical_path(self):
        sched = TestableAcaasScheduler()
        sched.acaas_engine.cfg.max_wait_before_promote_ms = 50
        bg_old = MockRequest("bg-old", list(range(1, 128)), priority=-8)
        sched.add_request(bg_old)
        sched._meta["bg-old"].submitted_at_s = time.monotonic() - 1.0

        dag_cp = MockRequest(
            "dag-cp",
            list(range(200, 328)),
            priority=8,
            sampling_params=MockSamplingParams(
                extra_args={"critical_path_tokens": 2400, "pending_descendants": 3, "ttft_slo_ms": 900}
            ),
        )
        sched.add_request(dag_cp)
        sched.schedule()
        self.assertEqual(sched.waiting[0].request_id, "dag-cp")

    def test_kv_pressure_relaxes_tpot_cap_under_tight_kv_but_not_ample_kv(self):
        # 1. Ample KV (10% used on 1024 blocks) keeps strict TPOT cap without relaxation
        sched_amp = TestableAcaasScheduler()
        sched_amp.block_size = 64
        sched_amp.kv_cache_manager.block_pool = MockBlockPool(total=1024, free=920)
        for i in range(4):
            dec = MockRequest(
                f"dec-{i}",
                list(range(10, 210)),
                num_computed_tokens=205,
                sampling_params=MockSamplingParams(extra_args={"tpot_slo_ms": 45}),
            )
            sched_amp._meta[dec.request_id] = __import__(
                "integrations.vllm_acaas.acaas_scheduler", fromlist=["_extract_agent_meta"]
            )._extract_agent_meta(dec)
            sched_amp.running.append(dec)
        sched_amp.add_request(MockRequest("bg-cold", list(range(5000, 6536))))
        sched_amp.schedule()
        self.assertEqual(sched_amp._stats["kv_relax_steps_total"], 0)
        self.assertEqual(sched_amp._stats["tpot_budget_caps_total"], 1)

        # 2. Tight KV (65% used on 256 blocks + queued prefill backlog) relaxes TPOT cap upward
        sched_tight = TestableAcaasScheduler()
        sched_tight.block_size = 64
        sched_tight.kv_cache_manager.block_pool = MockBlockPool(total=256, free=90)
        for i in range(4):
            dec = MockRequest(
                f"dec-t-{i}",
                list(range(10, 210)),
                num_computed_tokens=205,
                sampling_params=MockSamplingParams(extra_args={"tpot_slo_ms": 45}),
            )
            sched_tight._meta[dec.request_id] = __import__(
                "integrations.vllm_acaas.acaas_scheduler", fromlist=["_extract_agent_meta"]
            )._extract_agent_meta(dec)
            sched_tight.running.append(dec)
        for j in range(4):
            sched_tight.add_request(MockRequest(f"bg-{j}", list(range(5000 + j * 2000, 7048 + j * 2000))))
        sched_tight.schedule()
        self.assertGreater(sched_tight._stats["kv_relax_steps_total"], 0)


if __name__ == "__main__":
    unittest.main()
