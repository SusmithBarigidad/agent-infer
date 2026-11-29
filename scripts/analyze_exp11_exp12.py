#!/usr/bin/env python3
"""Compare EXP-10, EXP-11 (Phase 1), EXP-12 (Phase 2), vLLM, and SGLang on NVIDIA A40."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(rel: str) -> Dict[str, Any]:
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_stats(w: Dict[str, Any]) -> str:
    return (
        f"ok={w['ok']}/{w['requests']} "
        f"wall={w['wall_ms']:.1f}ms "
        f"tok/s={w['output_chunks_per_s']:.1f} "
        f"TTFT={w['ttft_ms']['p50']:.1f}/{w['ttft_ms']['p99']:.1f}ms "
        f"TPOT={w['tpot_ms']['p50']:.1f}/{w['tpot_ms']['p99']:.1f}ms "
        f"E2E={w['e2e_ms']['p50']:.1f}/{w['e2e_ms']['p99']:.1f}ms"
    )


def fmt_delta(d: Dict[str, Any]) -> str:
    if not d:
        return "{}"
    keys = [
        ("prompt", "prompt_tokens_total"),
        ("pot_reuse", "potential_reusable_tokens_total"),
        ("pref_reused", "prefix_cached_tokens_reused"),
        ("phys_prefill", "prefill_tokens_computed_total"),
        ("redundant", "redundant_prefill_tokens_total"),
        ("coal_reqs", "coalesced_requests_total"),
        ("coal_avoided", "coalesced_tokens_avoided_total"),
        ("coal_failed", "coalesce_failed_attempts_total"),
        ("failovers", "coalesce_leader_failovers_total"),
        ("evict", "kv_evictions_total"),
        ("preempt", "preemptions_total"),
        ("hits", "prefix_cache_hits"),
        ("misses", "prefix_cache_misses"),
    ]
    parts = []
    for short, k in keys:
        if k in d:
            parts.append(f"{short}={d[k]}")
    if "prefix_cache_hit_tokens" in d and "prefix_cached_tokens_reused" not in d:
        parts.append(f"cached_hit={d['prefix_cache_hit_tokens']}")
    if "cached_tokens" in d:
        parts.append(f"vllm_cached={d['cached_tokens']}")
    if "prefill_tokens" in d:
        parts.append(f"vllm_prefill={d['prefill_tokens']}")
    return ", ".join(parts)


def check_correctness(label: str, base: Dict[str, Any], other: Dict[str, Any]) -> None:
    b_list = {x["label"]: x.get("text", "") for x in base["workloads"].get("correctness", [])}
    o_list = {x["label"]: x.get("text", "") for x in other["workloads"].get("correctness", [])}
    exact = 0
    total = len(b_list)
    diffs = []
    for k, btxt in b_list.items():
        otxt = o_list.get(k, "")
        if btxt == otxt:
            exact += 1
        else:
            diffs.append((k, btxt[:120], otxt[:120]))
    print(f"Correctness [{label}]: exact={exact}/{total}")
    for k, b, o in diffs:
        print(f"  DIFF {k}:\n    base : {b!r}\n    other: {o!r}")


def main() -> None:
    exp10_8b = load("results/runpod_a40/results/agent_infer_qwen3_8b_full.json")
    exp11_8b = load("results/runpod_a40_exp11/agent_infer_qwen3_8b_full.json")
    exp12_8b = load("results/runpod_a40_exp12/agent_infer_qwen3_8b_full.json")
    vllm_8b = load("results/runpod_a40/results/vllm_qwen3_8b.json")
    sgl_8b = load("results/runpod_a40/results/sglang_qwen3_8b.json")

    exp10_06b = load("results/runpod_a40/results/agent_infer_qwen3_0.6b_full.json")
    exp11_06b = load("results/runpod_a40_exp11/agent_infer_qwen3_0.6b_full.json")
    exp12_06b = load("results/runpod_a40_exp12/agent_infer_qwen3_0.6b_full.json")
    vllm_06b = load("results/runpod_a40/results/vllm_qwen3_0.6b.json")
    sgl_06b = load("results/runpod_a40/results/sglang_qwen3_0.6b.json")

    print("=== 1. GREEDY CORRECTNESS ===")
    check_correctness("8B EXP11 vs EXP10", exp10_8b, exp11_8b)
    check_correctness("8B EXP12 vs EXP10", exp10_8b, exp12_8b)
    check_correctness("8B EXP12 vs vLLM", vllm_8b, exp12_8b)
    check_correctness("8B EXP12 vs SGLang", sgl_8b, exp12_8b)
    check_correctness("0.6B EXP11 vs EXP10", exp10_06b, exp11_06b)
    check_correctness("0.6B EXP12 vs EXP10", exp10_06b, exp12_06b)
    check_correctness("0.6B EXP12 vs vLLM", vllm_06b, exp12_06b)

    print("\n=== 2. QWEN3-8B CONCURRENCY & WORKLOADS (EXP-10 vs EXP-11 vs EXP-12 vs vLLM vs SGLang) ===")
    workloads = [k for k in exp12_8b["workloads"] if k != "correctness"]
    for w in workloads:
        print(f"\n--- {w} ---")
        for name, ds in [
            ("EXP-10", exp10_8b),
            ("EXP-11", exp11_8b),
            ("EXP-12", exp12_8b),
            ("vLLM", vllm_8b),
            ("SGLang", sgl_8b),
        ]:
            wd = ds["workloads"].get(w)
            if wd:
                print(f"  {name:7s}: {fmt_stats(wd)} | {fmt_delta(wd.get('telemetry_delta', {}))}")

    print("\n=== 3. QWEN3-0.6B WORKLOADS (EXP-10 vs EXP-11 vs EXP-12 vs vLLM vs SGLang) ===")
    for w in workloads:
        print(f"\n--- {w} ---")
        for name, ds in [
            ("EXP-10", exp10_06b),
            ("EXP-11", exp11_06b),
            ("EXP-12", exp12_06b),
            ("vLLM", vllm_06b),
            ("SGLang", sgl_06b),
        ]:
            wd = ds["workloads"].get(w)
            if wd:
                print(f"  {name:7s}: {fmt_stats(wd)} | {fmt_delta(wd.get('telemetry_delta', {}))}")

    print("\n=== 4. EXP-11 PHASE 1 ABLATIONS (Qwen3-8B) ===")
    abl_files = [
        ("full (abl keys)", "results/runpod_a40_exp11/agent_infer_qwen3_8b_full.json"),
        ("no_coalescing", "results/runpod_a40_exp11/agent_infer_qwen3_8b_no_coalescing.json"),
        ("no_radix", "results/runpod_a40_exp11/agent_infer_qwen3_8b_no_radix.json"),
        ("chunk_disabled", "results/runpod_a40_exp11/agent_infer_qwen3_8b_chunk_disabled.json"),
        ("chunk_fixed", "results/runpod_a40_exp11/agent_infer_qwen3_8b_chunk_fixed.json"),
        ("no_cp", "results/runpod_a40_exp11/agent_infer_qwen3_8b_no_cp.json"),
    ]
    abl_loaded = [(n, load(p)) for n, p in abl_files]
    for w in ["shared_prefix_burst_c16", "mixed_prefill_decode", "sequential_agent_dag"]:
        print(f"\n--- Ablation {w} ---")
        for n, ds in abl_loaded:
            wd = ds["workloads"][w]
            print(f"  {n:16s}: {fmt_stats(wd)} | {fmt_delta(wd.get('telemetry_delta', {}))}")

    print("\n=== 5. EXP-12 MULTI-CHUNK (max_prefill=512 Coalescing ON vs OFF) & TIGHT KV (kv_blocks=512) ===")
    p2_files = [
        ("chunk512_on", load("results/runpod_a40_exp12/agent_infer_qwen3_8b_chunk512_coalesce_on.json")),
        ("chunk512_off", load("results/runpod_a40_exp12/agent_infer_qwen3_8b_chunk512_coalesce_off.json")),
        ("tight_kv512", load("results/runpod_a40_exp12/agent_infer_qwen3_8b_tight_kv512.json")),
    ]
    for w in [
        "shared_prefix_burst_c16",
        "parallel_subagents_c16",
        "shared_prefix_burst_c32",
        "parallel_subagents_c32",
        "sequential_agent_dag",
        "mixed_prefill_decode",
    ]:
        print(f"\n--- {w} ---")
        for n, ds in p2_files:
            wd = ds["workloads"][w]
            print(f"  {n:13s}: {fmt_stats(wd)} | {fmt_delta(wd.get('telemetry_delta', {}))}")

    print("\n=== 6. SCHEDULER STEP OVERHEAD (EXP-11 vs EXP-12 stats JSONs) ===")
    for label, rel in [
        ("EXP-11 8B full", "results/runpod_a40_exp11/stats_8b_full.json"),
        ("EXP-11 0.6B full", "results/runpod_a40_exp11/stats_06b_full.json"),
        ("EXP-12 8B full", "results/runpod_a40_exp12/stats_8b_full.json"),
        ("EXP-12 8B chunk512_on", "results/runpod_a40_exp12/stats_8b_chunk512_coalesce_on.json"),
        ("EXP-12 8B chunk512_off", "results/runpod_a40_exp12/stats_8b_chunk512_coalesce_off.json"),
        ("EXP-12 8B tight_kv512", "results/runpod_a40_exp12/stats_8b_tight_kv512.json"),
        ("EXP-12 0.6B full", "results/runpod_a40_exp12/stats_06b_full.json"),
    ]:
        s = load(rel)
        m = s.get("metrics", {})
        step = m.get("scheduler_step_us", {})
        print(f"  {label:24s}: step_us={step} | {fmt_delta(m)}")


if __name__ == "__main__":
    main()
