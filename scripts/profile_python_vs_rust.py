#!/usr/bin/env python3
"""Empirical CPU profiler for Python-based LLM serving control-plane operations.

Measures actual CPU execution cost (in microseconds) and cProfile hotspots on this
host using Python stdlib primitives mirroring:
  1. SGLang RadixCache (TreeNode, defaultdict children, RadixKey slicing, heapq eviction)
  2. vLLM V1 BlockPool + Continuous Batching Scheduler step
  3. IPC serialization overhead (pickle & JSON per request / per token chunk)

This script requires NO PyTorch, vLLM, or SGLang GPU installation and produces
reproducible baseline CPU measurements for comparison against the Rust crates.
"""

from __future__ import annotations

import argparse
import cProfile
from collections import defaultdict
import heapq
import io
import json
import math
import pickle
import pstats
import random
import statistics
import time
from typing import Dict, List, Optional, Tuple


T_CRIT_95 = {
    2: 12.706,
    3: 4.303,
    4: 3.182,
    5: 2.776,
    6: 2.571,
    7: 2.447,
    8: 2.365,
    9: 2.306,
    10: 2.262,
}


def mean_ci95(vals: List[float]) -> Tuple[float, float]:
    n = len(vals)
    m = statistics.mean(vals)
    if n < 2:
        return m, 0.0
    sd = statistics.stdev(vals)
    t_val = T_CRIT_95.get(n, 2.086 if n <= 25 else 1.960)
    return m, t_val * (sd / math.sqrt(n))


def percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((p / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def summarize(name: str, samples_us: List[float]) -> Dict[str, float]:
    s = sorted(samples_us)
    return {
        "name": name,
        "count": len(s),
        "p50_us": round(percentile(s, 50), 2),
        "p95_us": round(percentile(s, 95), 2),
        "p99_us": round(percentile(s, 99), 2),
        "mean_us": round(statistics.mean(s), 2),
    }


# ---------------------------------------------------------------------------
# 1. Python RadixCache Mirror (SGLang style: TreeNode + defaultdict + heapq)
# ---------------------------------------------------------------------------
class PyTreeNode:
    __slots__ = ("children", "parent", "key", "value", "lock_ref", "last_access", "id")
    _counter = 0

    def __init__(self) -> None:
        self.children: Dict[int, PyTreeNode] = {}
        self.parent: Optional[PyTreeNode] = None
        self.key: Tuple[int, ...] = ()
        self.value: Optional[List[int]] = None
        self.lock_ref: int = 0
        self.last_access: float = time.monotonic()
        self.id = PyTreeNode._counter
        PyTreeNode._counter += 1

    def __lt__(self, other: "PyTreeNode") -> bool:
        return self.last_access < other.last_access


class PyRadixCache:
    def __init__(self) -> None:
        self.root = PyTreeNode()
        self.root.lock_ref = 1
        self.evictable_leaves = set()

    def _split_node(self, key: Tuple[int, ...], child: PyTreeNode, split_len: int) -> PyTreeNode:
        new_node = PyTreeNode()
        new_node.children = {key[split_len]: child}
        new_node.parent = child.parent
        new_node.lock_ref = child.lock_ref
        new_node.key = child.key[:split_len]
        new_node.value = child.value[:split_len] if child.value is not None else None
        child.parent = new_node
        child.key = child.key[split_len:]
        child.value = child.value[split_len:] if child.value is not None else None
        new_node.parent.children[key[0]] = new_node
        return new_node

    def match_prefix(self, tokens: Tuple[int, ...]) -> Tuple[int, PyTreeNode]:
        node = self.root
        matched = 0
        idx = 0
        n = len(tokens)
        now = time.monotonic()
        while idx < n:
            first = tokens[idx]
            child = node.children.get(first)
            if child is None:
                break
            ck = child.key
            limit = min(len(ck), n - idx)
            k = 0
            while k < limit and ck[k] == tokens[idx + k]:
                k += 1
            if k < len(ck):
                child = self._split_node(ck, child, k)
                matched += k
                child.last_access = now
                return matched, child
            matched += k
            idx += k
            child.last_access = now
            node = child
        return matched, node

    def insert(self, tokens: Tuple[int, ...], kv_indices: List[int]) -> int:
        node = self.root
        idx = 0
        n = len(tokens)
        now = time.monotonic()
        while idx < n:
            first = tokens[idx]
            child = node.children.get(first)
            if child is None:
                leaf = PyTreeNode()
                leaf.parent = node
                leaf.key = tokens[idx:]
                leaf.value = kv_indices[idx:]
                leaf.last_access = now
                node.children[first] = leaf
                if node in self.evictable_leaves:
                    self.evictable_leaves.remove(node)
                self.evictable_leaves.add(leaf)
                return idx
            ck = child.key
            limit = min(len(ck), n - idx)
            k = 0
            while k < limit and ck[k] == tokens[idx + k]:
                k += 1
            if k < len(ck):
                child = self._split_node(ck, child, k)
            child.last_access = now
            idx += k
            node = child
        return idx

    def evict(self, num_tokens: int) -> int:
        heap = [(leaf.last_access, leaf) for leaf in self.evictable_leaves if leaf.lock_ref == 0]
        heapq.heapify(heap)
        evicted = 0
        while evicted < num_tokens and heap:
            _, leaf = heapq.heappop(heap)
            self.evictable_leaves.discard(leaf)
            if leaf.value:
                evicted += len(leaf.value)
            parent = leaf.parent
            if parent is not None:
                parent.children.pop(leaf.key[0], None)
                if len(parent.children) == 0 and parent.lock_ref == 0 and parent is not self.root:
                    self.evictable_leaves.add(parent)
                    heapq.heappush(heap, (parent.last_access, parent))
        return evicted


# ---------------------------------------------------------------------------
# 2. Python BlockPool + Scheduler Step Mirror (vLLM V1 style)
# ---------------------------------------------------------------------------
class PyRequest:
    __slots__ = ("req_id", "prompt_len", "computed", "max_tokens", "blocks", "priority")

    def __init__(self, req_id: str, prompt_len: int, max_tokens: int, priority: int = 0) -> None:
        self.req_id = req_id
        self.prompt_len = prompt_len
        self.computed = 0
        self.max_tokens = max_tokens
        self.blocks: List[int] = []
        self.priority = priority


class PyScheduler:
    def __init__(self, num_blocks: int = 8192, block_size: int = 16, max_batched_tokens: int = 2048):
        self.free_blocks = list(range(num_blocks))
        self.block_size = block_size
        self.max_batched_tokens = max_batched_tokens
        self.running: List[PyRequest] = []
        self.waiting: List[PyRequest] = []

    def step(self) -> Tuple[int, int]:
        token_budget = self.max_batched_tokens
        scheduled_tokens: Dict[str, int] = {}
        new_blocks: Dict[str, List[int]] = {}
        # Running requests
        for req in self.running:
            if token_budget <= 0:
                break
            needed = 1 if req.computed >= req.prompt_len else min(req.prompt_len - req.computed, token_budget)
            blocks_needed = ((req.computed + needed + self.block_size - 1) // self.block_size) - len(req.blocks)
            if blocks_needed > len(self.free_blocks):
                continue
            alloc = [self.free_blocks.pop() for _ in range(blocks_needed)]
            req.blocks.extend(alloc)
            req.computed += needed
            token_budget -= needed
            scheduled_tokens[req.req_id] = needed
            if alloc:
                new_blocks[req.req_id] = alloc

        # Waiting requests
        while self.waiting and token_budget > 0:
            req = self.waiting[0]
            needed = min(req.prompt_len, token_budget)
            blocks_needed = (needed + self.block_size - 1) // self.block_size
            if blocks_needed > len(self.free_blocks):
                break
            self.waiting.pop(0)
            alloc = [self.free_blocks.pop() for _ in range(blocks_needed)]
            req.blocks.extend(alloc)
            req.computed = needed
            token_budget -= needed
            scheduled_tokens[req.req_id] = needed
            new_blocks[req.req_id] = alloc
            self.running.append(req)

        return len(scheduled_tokens), self.max_batched_tokens - token_budget


def bench_radix_cache() -> Dict[str, float]:
    rng = random.Random(42)
    cache = PyRadixCache()
    shared_sys = tuple(range(1000, 3048))  # 2048 shared system tokens
    branches = [
        shared_sys + tuple(10000 + b * 512 + i for i in range(256))
        for b in range(64)
    ]
    for b_idx, seq in enumerate(branches):
        cache.insert(seq, list(range(b_idx * 3000, b_idx * 3000 + len(seq))))

    samples = []
    for i in range(1000):
        base = branches[i % len(branches)]
        query = base + (99999, rng.randint(1, 5000))
        t0 = time.perf_counter_ns()
        matched, _ = cache.match_prefix(query)
        t1 = time.perf_counter_ns()
        assert matched >= 2048
        samples.append((t1 - t0) / 1000.0)
    return summarize("py_radix_match_2k_prefix", samples)


def bench_scheduler_concurrency() -> List[Dict[str, float]]:
    results = []
    for conc in (1, 8, 32, 64, 128, 256):
        samples = []
        for _ in range(200):
            sched = PyScheduler(num_blocks=16384, block_size=16, max_batched_tokens=4096)
            for j in range(conc):
                req = PyRequest(f"req-{j}", prompt_len=512, max_tokens=64)
                req.computed = 512
                req.blocks = [sched.free_blocks.pop() for _ in range(32)]
                sched.running.append(req)
            t0 = time.perf_counter_ns()
            sched.step()
            t1 = time.perf_counter_ns()
            samples.append((t1 - t0) / 1000.0)
        results.append(summarize(f"py_sched_step_c{conc}", samples))
    return results


def bench_ipc_serialization() -> List[Dict[str, float]]:
    payload = {
        "request_id": "req-12345678",
        "model": "Qwen/Qwen3-8B",
        "token_ids": list(range(2048)),
        "sampling_params": {"temperature": 0.7, "top_p": 0.95, "max_tokens": 256},
        "metadata": {"session_id": "sess-1", "agent_id": "worker-3", "priority": 10},
    }
    pickle_samples = []
    json_samples = []
    for _ in range(500):
        t0 = time.perf_counter_ns()
        b = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        _ = pickle.loads(b)
        t1 = time.perf_counter_ns()
        pickle_samples.append((t1 - t0) / 1000.0)

        t2 = time.perf_counter_ns()
        s = json.dumps(payload)
        _ = json.loads(s)
        t3 = time.perf_counter_ns()
        json_samples.append((t3 - t2) / 1000.0)
    return [
        summarize("py_ipc_pickle_roundtrip_2k_tok", pickle_samples),
        summarize("py_ipc_json_roundtrip_2k_tok", json_samples),
    ]


def run_cprofile() -> str:
    pr = cProfile.Profile()
    pr.enable()
    bench_radix_cache()
    sched = PyScheduler(num_blocks=32768, block_size=16, max_batched_tokens=4096)
    for j in range(256):
        req = PyRequest(f"req-{j}", prompt_len=512, max_tokens=64)
        req.computed = 512
        req.blocks = [sched.free_blocks.pop() for _ in range(32)]
        sched.running.append(req)
    for _ in range(500):
        sched.step()
    bench_ipc_serialization()
    pr.disable()
    buf = io.StringIO()
    ps = pstats.Stats(pr, stream=buf).sort_stats("tottime")
    ps.print_stats(15)
    return buf.getvalue()


def run_parity_bench(trials: int = 10) -> None:
    trials = max(2, trials)
    block_size = 16
    print(
        "| Operation | Trials | P50 us (95% CI) | P95 us (95% CI) | P99 us (95% CI) | Mean us (95% CI) |"
    )
    print("|---|---:|---:|---:|---:|---:|")

    def print_row(op_name: str, trial_summaries: List[Dict[str, float]]) -> None:
        p50_m, p50_c = mean_ci95([r["p50_us"] for r in trial_summaries])
        p95_m, p95_c = mean_ci95([r["p95_us"] for r in trial_summaries])
        p99_m, p99_c = mean_ci95([r["p99_us"] for r in trial_summaries])
        mn_m, mn_c = mean_ci95([r["mean_us"] for r in trial_summaries])
        print(
            f"| {op_name} | {trials} | {p50_m:.2f} ± {p50_c:.2f} | "
            f"{p95_m:.2f} ± {p95_c:.2f} | {p99_m:.2f} ± {p99_c:.2f} | {mn_m:.2f} ± {mn_c:.2f} |"
        )

    # 1. radix_match_2k_64b: 64 branches x (2048 shared + 256 branch), 500 lookups per trial
    shared_sys = tuple(range(1000, 3048))
    branches = [
        shared_sys + tuple(10000 + b * 512 + i for i in range(256)) for b in range(64)
    ]
    radix_trials = []
    for _ in range(trials):
        cache = PyRadixCache()
        for b_idx, seq in enumerate(branches):
            cache.insert(seq, list(range(b_idx * 3000, b_idx * 3000 + len(seq))))
        samples = []
        for i in range(500):
            query = branches[i % 64] + (99999,) * 16
            t0 = time.perf_counter_ns()
            matched, _ = cache.match_prefix(query)
            t1 = time.perf_counter_ns()
            assert matched == 2304
            samples.append((t1 - t0) / 1000.0)
        radix_trials.append(summarize("radix_match_2k_64b", samples))
    print_row("radix_match_2k_64b", radix_trials)

    # 2. full_sched_step_c{1,8,32,64,128,256}: (C-1) running decodes + 1 radix-matched waiting request + BlockPool alloc + batch build
    shared_512 = tuple(range(10, 522))
    waiting_tokens = shared_512 + tuple(range(9000, 9032))
    for conc in (1, 8, 32, 64, 128, 256):
        conc_trials = []
        for _ in range(trials):
            samples = []
            for _step in range(200):
                sched = PyScheduler(
                    num_blocks=16384, block_size=block_size, max_batched_tokens=4096
                )
                cache = PyRadixCache()
                warm_blocks = [sched.free_blocks.pop() for _ in range(32)]
                cache.insert(shared_512, warm_blocks)

                for j in range(conc - 1):
                    req = PyRequest(f"run-{j}", prompt_len=512, max_tokens=64)
                    req.computed = 512
                    req.blocks = [sched.free_blocks.pop() for _ in range(32)]
                    sched.running.append(req)
                wreq = PyRequest("wait-new", prompt_len=len(waiting_tokens), max_tokens=16)

                t0 = time.perf_counter_ns()
                token_budget = sched.max_batched_tokens
                batch = []
                # Running decode step
                for req in sched.running:
                    if token_budget <= 0:
                        break
                    target = req.computed + 1
                    need_blks = ((target + block_size - 1) // block_size) - len(req.blocks)
                    if need_blks > 0:
                        for _ in range(need_blks):
                            req.blocks.append(sched.free_blocks.pop())
                    token_budget -= 1
                    batch.append((req.req_id, 1, req.computed, list(req.blocks)))
                # Waiting admission with Radix prefix match + BlockPool alloc
                matched, node = cache.match_prefix(waiting_tokens)
                usable = min(matched, len(waiting_tokens) - 1)
                usable = (usable // block_size) * block_size
                if usable > 0:
                    wreq.blocks.extend(node.value[: (usable // block_size)] if node.value else [])
                    wreq.computed = usable
                rem = min(len(waiting_tokens) - wreq.computed, token_budget)
                need_blks = ((wreq.computed + rem + block_size - 1) // block_size) - len(wreq.blocks)
                for _ in range(max(0, need_blks)):
                    wreq.blocks.append(sched.free_blocks.pop())
                batch.append((wreq.req_id, rem, wreq.computed, list(wreq.blocks)))
                t1 = time.perf_counter_ns()
                samples.append((t1 - t0) / 1000.0)
            conc_trials.append(summarize(f"full_sched_step_c{conc}", samples))
        print_row(f"full_sched_step_c{conc}", conc_trials)

    # 3. sse_json_chunk: 2000 OpenAI chat.completion.chunk serializations per trial
    sse_trials = []
    for _ in range(trials):
        samples = []
        for i in range(2000):
            delta = 'line\n"x"' if (i % 10 == 0) else " token"
            t0 = time.perf_counter_ns()
            _ = json.dumps(
                {
                    "id": "chatcmpl-12345",
                    "object": "chat.completion.chunk",
                    "model": "Qwen/Qwen3-8B",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": delta},
                            "finish_reason": None,
                        }
                    ],
                },
                separators=(",", ":"),
            )
            t1 = time.perf_counter_ns()
            samples.append((t1 - t0) / 1000.0)
        sse_trials.append(summarize("sse_json_chunk", samples))
    print_row("sse_json_chunk", sse_trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Python control-plane CPU profiler")
    parser.add_argument("--parity", action="store_true", help="Run 10-trial apples-to-apples parity suite")
    parser.add_argument("--trials", type=int, default=10, help="Number of trials for parity mode")
    args = parser.parse_args()

    if args.parity:
        run_parity_bench(args.trials)
    else:
        print("=== Empirical Python Control-Plane CPU Benchmarks ===")
        all_rows = [bench_radix_cache()] + bench_scheduler_concurrency() + bench_ipc_serialization()
        for row in all_rows:
            print(
                f"{row['name']:32s} | n={row['count']:4d} | "
                f"P50={row['p50_us']:8.2f} us | P95={row['p95_us']:8.2f} us | "
                f"P99={row['p99_us']:8.2f} us | mean={row['mean_us']:8.2f} us"
            )
        print("\n=== cProfile Top 15 CPU Hotspots ===")
        print(run_cprofile())
