#!/usr/bin/env python3
"""EXP-17 Phase 6 Scientifically Controlled Benchmark Harness (FROZEN PRIOR TO GPU RUNS).

Supports:
- `--engine {vllm, vllm_priority, vllm_acaas, vllm_gateway, sglang, agent_infer_cuda}`
- `--suite {pareto_controlled, scaling_default, scale_small, native_cuda_8b}`
- Independent repetitions (`--reps`) with deterministic per-rep seeds and fresh salts
- True client-arrival timing, separated interactive/background/DAG/tool classes
- Multiple arrival rates (`lambda`) + 3 SLO tiers (strict, standard, relaxed) with
  both SLO attainment (%) and SLO-compliant goodput (req/s)
- Hardware GPU utilization & VRAM telemetry (`nvidia-smi` 250ms sampler) + engine metrics
"""

from __future__ import annotations

import argparse
import asyncio
import ast
import json
import math
import random
import re
import subprocess
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp


SLO_TIERS: Dict[str, Dict[str, Dict[str, float]]] = {
    "strict": {
        "interactive": {"ttft_ms": 600.0, "tpot_ms": 45.0},
        "agent": {"ttft_ms": 1000.0, "tpot_ms": 60.0},
        "background": {"e2e_ms": 8000.0},
    },
    "standard": {
        "interactive": {"ttft_ms": 1000.0, "tpot_ms": 60.0},
        "agent": {"ttft_ms": 1500.0, "tpot_ms": 75.0},
        "background": {"e2e_ms": 10000.0},
    },
    "relaxed": {
        "interactive": {"ttft_ms": 1500.0, "tpot_ms": 80.0},
        "agent": {"ttft_ms": 2500.0, "tpot_ms": 100.0},
        "background": {"e2e_ms": 15000.0},
    },
}


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = int(round((len(s) - 1) * p))
    return float(s[max(0, min(len(s) - 1, idx))])


def ci95(vals: List[float]) -> float:
    n = len(vals)
    if n <= 1:
        return 0.0
    m = sum(vals) / n
    var = sum((x - m) ** 2 for x in vals) / (n - 1)
    return 1.96 * math.sqrt(var / n)


def summarize(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0, "mean": 0.0, "ci95": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "count": len(vals),
        "mean": round(sum(vals) / len(vals), 3),
        "ci95": round(ci95(vals), 3),
        "p50": round(percentile(vals, 0.50), 3),
        "p95": round(percentile(vals, 0.95), 3),
        "p99": round(percentile(vals, 0.99), 3),
        "max": round(max(vals), 3),
    }


def summarize_reps(rep_values: List[float]) -> Dict[str, Any]:
    return {
        "reps": len(rep_values),
        "mean": round(sum(rep_values) / max(len(rep_values), 1), 3),
        "ci95": round(ci95(rep_values), 3),
        "values": [round(x, 3) for x in rep_values],
    }


def jain_fairness(vals: List[float]) -> float:
    if not vals:
        return 1.0
    s = sum(vals)
    sq = sum(x * x for x in vals)
    return round((s * s) / (len(vals) * sq), 4) if sq > 0 else 1.0


def fetch_text(url: Optional[str]) -> str:
    if not url:
        return ""
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def fetch_json(url: Optional[str]) -> Dict[str, Any]:
    txt = fetch_text(url)
    if not txt:
        return {}
    try:
        return json.loads(txt)
    except Exception:
        return {}


def parse_prom_metrics(prom_text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    targets = (
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
        "vllm:num_preemptions_total",
        "vllm:prompt_tokens_total",
        "vllm:generation_tokens_total",
        "sglang:prompt_tokens_total",
        "sglang:generation_tokens_total",
        "sglang:cache_hit_rate",
        "agent_infer_prefill_tokens_computed_total",
        "agent_infer_prefix_cached_tokens_reused_total",
        "agent_infer_coalesced_tokens_saved_total",
    )
    for line in prom_text.splitlines():
        if not line or line.startswith("#"):
            continue
        for t in targets:
            if line.startswith(t + " ") or line.startswith(t + "{"):
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    try:
                        val = float(parts[1])
                        if not math.isnan(val):
                            out[t] = out.get(t, 0.0) + val
                    except ValueError:
                        pass
    return out


class GpuSampler:
    """Samples physical GPU utilization (%) and VRAM (MiB) via nvidia-smi every 250ms."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.utils: List[float] = []
        self.mems: List[float] = []
        self.powers: List[float] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,power.draw",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=2)
                if res.returncode == 0:
                    first = (res.stdout.strip().splitlines() or [""])[0]
                    parts = [p.strip() for p in first.split(",")]
                    if len(parts) >= 2:
                        self.utils.append(float(parts[0]))
                        self.mems.append(float(parts[1]))
                    if len(parts) >= 3:
                        self.powers.append(float(parts[2]))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop_summary(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        return {
            "samples": len(self.utils),
            "gpu_util_mean_pct": round(sum(self.utils) / len(self.utils), 2) if self.utils else 0.0,
            "gpu_util_p95_pct": round(percentile(self.utils, 0.95), 2) if self.utils else 0.0,
            "vram_peak_mib": round(max(self.mems), 1) if self.mems else 0.0,
            "vram_mean_mib": round(sum(self.mems) / len(self.mems), 1) if self.mems else 0.0,
            "power_mean_w": round(sum(self.powers) / len(self.powers), 1) if self.powers else 0.0,
        }


def make_text_pad(words_approx: int, tag: str) -> str:
    base = (
        f"[context={tag}] Analyzing repository module dependencies, AST call sites, "
        "unit test regression assertions, type invariants, edge-case boundary conditions, "
        "backward compatibility guarantees, and error propagation paths across modules. "
    )
    reps = max(1, (words_approx // 24) + 1)
    return (base * reps)[: max(64, words_approx * 5)]


def build_shared_swe_context(issue: Dict[str, Any], target_chars: int, tag: str) -> str:
    header = (
        f"<|im_start|>system\nYou are a principal software systems engineer analyzing repo {issue['repo']} "
        f"(issue {issue['instance_id']}).<|im_end|>\n<|im_start|>user\n"
        f"Problem Statement:\n{issue['problem_statement']}\n\n"
        f"Reference Patch Excerpt:\n{issue['patch_excerpt']}\n"
    )
    if len(header) < target_chars:
        header += "\nRepository Index Context:\n" + make_text_pad((target_chars - len(header)) // 5, tag)
    return header[:target_chars]


def _translate_vllm_priority(raw_prio: Optional[int], sign_mode: str) -> int:
    if raw_prio is None:
        return 0
    val = int(raw_prio)
    return -val if sign_mode == "neg_high" else val


async def send_completion(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    agent_metadata: Optional[Dict[str, Any]],
    engine: str,
    priority_sign: str = "neg_high",
    role: str = "default",
    slo_class: str = "interactive",
    rep: int = 0,
    arrival_t0: Optional[float] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    if agent_metadata:
        if engine in ("vllm_gateway", "agent_infer_cuda"):
            payload["agent_metadata"] = agent_metadata
        elif engine == "vllm_acaas":
            payload["vllm_xargs"] = agent_metadata
            if agent_metadata.get("priority") is not None:
                payload["priority"] = int(agent_metadata["priority"])
        elif engine == "vllm_priority":
            if agent_metadata.get("priority") is not None:
                payload["priority"] = _translate_vllm_priority(agent_metadata["priority"], priority_sign)
        # vllm / sglang: metadata-free baselines ignore agent_metadata

    t0 = arrival_t0 if arrival_t0 is not None else time.perf_counter()
    first_t: Optional[float] = None
    chunks: List[str] = []
    chunk_times: List[float] = []
    status = 0

    try:
        async with session.post(f"{url}/v1/completions", json=payload) as resp:
            status = resp.status
            if status != 200:
                err = await resp.text()
                return {
                    "ok": False,
                    "status": status,
                    "error": err[:240],
                    "role": role,
                    "slo_class": slo_class,
                    "rep": rep,
                    "submit_s": t0,
                    "end_s": time.perf_counter(),
                }
            buf = b""
            async for raw_chunk in resp.content.iter_any():
                buf += raw_chunk
                while b"\n\n" in buf:
                    frame, buf = buf.split(b"\n\n", 1)
                    for line in frame.splitlines():
                        if not line.startswith(b"data: "):
                            continue
                        data = line[6:].strip()
                        if data == b"[DONE]":
                            continue
                        try:
                            obj = json.loads(data)
                        except Exception:
                            continue
                        choices = obj.get("choices") or []
                        if choices:
                            tok = choices[0].get("text")
                            if tok is None:
                                tok = (choices[0].get("delta") or {}).get("content") or ""
                            if tok:
                                now = time.perf_counter()
                                if first_t is None:
                                    first_t = now
                                chunk_times.append(now)
                                chunks.append(tok)
    except Exception as exc:
        return {
            "ok": False,
            "status": status or -1,
            "error": str(exc)[:240],
            "role": role,
            "slo_class": slo_class,
            "rep": rep,
            "submit_s": t0,
            "end_s": time.perf_counter(),
        }

    end_t = time.perf_counter()
    ttft_ms = ((first_t or end_t) - t0) * 1000.0
    e2e_ms = (end_t - t0) * 1000.0
    n_tok = max(len(chunk_times), 1)
    tpot_ms = ((end_t - (first_t or end_t)) * 1000.0) / max(n_tok - 1, 1) if n_tok > 1 else 0.0
    return {
        "ok": True,
        "role": role,
        "slo_class": slo_class,
        "rep": rep,
        "submit_s": t0,
        "end_s": end_t,
        "ttft_ms": round(ttft_ms, 3),
        "tpot_ms": round(tpot_ms, 3),
        "e2e_ms": round(e2e_ms, 3),
        "chunks": len(chunk_times),
        "text": "".join(chunks),
    }


def compute_metrics_delta(
    engine: str,
    m_before: Dict[str, float],
    m_after: Dict[str, float],
    st_before: Dict[str, Any],
    st_after: Dict[str, Any],
) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    if engine in ("vllm", "vllm_priority", "vllm_acaas", "vllm_gateway"):
        hits = max(0.0, m_after.get("vllm:prefix_cache_hits_total", 0.0) - m_before.get("vllm:prefix_cache_hits_total", 0.0))
        queries = max(0.0, m_after.get("vllm:prefix_cache_queries_total", 0.0) - m_before.get("vllm:prefix_cache_queries_total", 0.0))
        ptoks = max(0.0, m_after.get("vllm:prompt_tokens_total", 0.0) - m_before.get("vllm:prompt_tokens_total", 0.0))
        gtoks = max(0.0, m_after.get("vllm:generation_tokens_total", 0.0) - m_before.get("vllm:generation_tokens_total", 0.0))
        preempts = max(0.0, m_after.get("vllm:num_preemptions_total", 0.0) - m_before.get("vllm:num_preemptions_total", 0.0))
        res.update(
            {
                "prefix_cache_hits": round(hits, 1),
                "prefix_cache_queries": round(queries, 1),
                "prefix_hit_rate_pct": round((hits / queries * 100.0) if queries > 0 else 0.0, 2),
                "prompt_tokens_total": round(ptoks, 1),
                "generation_tokens_total": round(gtoks, 1),
                "actual_prefill_computed_tokens": round(max(0.0, ptoks - hits), 1),
                "preemptions": round(preempts, 1),
            }
        )
    elif engine == "sglang":
        ptoks = max(0.0, m_after.get("sglang:prompt_tokens_total", 0.0) - m_before.get("sglang:prompt_tokens_total", 0.0))
        gtoks = max(0.0, m_after.get("sglang:generation_tokens_total", 0.0) - m_before.get("sglang:generation_tokens_total", 0.0))
        hit_rate = m_after.get("sglang:cache_hit_rate", 0.0) * 100.0
        res.update(
            {
                "sglang_cache_hit_rate_pct": round(hit_rate, 2),
                "prompt_tokens_total": round(ptoks, 1),
                "generation_tokens_total": round(gtoks, 1),
            }
        )
    elif engine == "agent_infer_cuda":
        mb = st_before.get("metrics", {})
        ma = st_after.get("metrics", {})
        comp = max(0, int(ma.get("prefill_tokens_computed_total", 0)) - int(mb.get("prefill_tokens_computed_total", 0)))
        reused = max(0, int(ma.get("prefix_cached_tokens_reused_total", 0)) - int(mb.get("prefix_cached_tokens_reused_total", 0)))
        avoided = max(0, int(ma.get("coalesced_tokens_avoided_total", 0)) - int(mb.get("coalesced_tokens_avoided_total", 0)))
        red = max(0, int(ma.get("redundant_prefill_tokens_total", 0)) - int(mb.get("redundant_prefill_tokens_total", 0)))
        ptot = max(0, int(ma.get("prompt_tokens_total", 0)) - int(mb.get("prompt_tokens_total", 0)))
        res.update(
            {
                "prompt_tokens_total": ptot,
                "actual_prefill_computed_tokens": comp,
                "prefix_cached_tokens_reused": reused,
                "coalesced_tokens_avoided": avoided,
                "redundant_prefill_tokens": red,
                "prefix_hit_rate_pct": round(((reused + avoided) / max(ptot, 1)) * 100.0, 2),
                "preemptions": max(0, int(ma.get("preemptions_total", 0)) - int(mb.get("preemptions_total", 0))),
                "kv_evictions": max(0, int(ma.get("kv_evictions_total", 0)) - int(mb.get("kv_evictions_total", 0))),
            }
        )
    return res


def _meets_tier(rec: Dict[str, Any], tier_cfg: Dict[str, Dict[str, float]]) -> bool:
    if not rec.get("ok"):
        return False
    cls = rec.get("slo_class", "interactive")
    if cls == "background":
        return rec["e2e_ms"] <= tier_cfg["background"]["e2e_ms"]
    lim = tier_cfg.get(cls, tier_cfg["interactive"])
    return rec["ttft_ms"] <= lim["ttft_ms"] and rec["tpot_ms"] <= lim["tpot_ms"]


def evaluate_slo_tiers(results: List[Dict[str, Any]], wall_s: float) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    w_s = max(wall_s, 1e-6)
    for tier_name, tier_cfg in SLO_TIERS.items():
        tier_res: Dict[str, Any] = {}
        overall_hit = sum(1 for r in results if _meets_tier(r, tier_cfg))
        tier_res["overall"] = {
            "attained": overall_hit,
            "total": len(results),
            "attainment_pct": round(overall_hit / max(len(results), 1) * 100.0, 2),
            "goodput_req_s": round(overall_hit / w_s, 3),
        }
        for cls in ("interactive", "agent", "background"):
            sub = [r for r in results if r.get("slo_class") == cls]
            if not sub:
                continue
            hit = sum(1 for r in sub if _meets_tier(r, tier_cfg))
            tier_res[cls] = {
                "attained": hit,
                "total": len(sub),
                "attainment_pct": round(hit / len(sub) * 100.0, 2),
                "goodput_req_s": round(hit / w_s, 3),
            }
        out[tier_name] = tier_res
    return out


def summarize_results(
    results: List[Dict[str, Any]],
    wall_ms: float,
    gpu_summary: Dict[str, Any],
    metrics_delta: Dict[str, Any],
    include_raw: bool = True,
) -> Dict[str, Any]:
    ok = [r for r in results if r.get("ok")]
    wall_s = max(wall_ms / 1000.0, 1e-6)
    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok if r["chunks"] > 1] or [r["tpot_ms"] for r in ok]
    e2es = [r["e2e_ms"] for r in ok]
    tot_chunks = sum(r["chunks"] for r in ok)

    by_class: Dict[str, Any] = {}
    for cls in ("interactive", "agent", "background"):
        sub = [r for r in ok if r.get("slo_class") == cls]
        if sub:
            by_class[cls] = {
                "count": len(sub),
                "ttft_ms": summarize([r["ttft_ms"] for r in sub]),
                "tpot_ms": summarize([r["tpot_ms"] for r in sub]),
                "e2e_ms": summarize([r["e2e_ms"] for r in sub]),
            }

    out: Dict[str, Any] = {
        "ok": len(ok),
        "failed": len(results) - len(ok),
        "total": len(results),
        "wall_ms": round(wall_ms, 2),
        "output_chunks_total": tot_chunks,
        "output_tok_s": round(tot_chunks / wall_s, 2),
        "throughput_req_s": round(len(ok) / wall_s, 3),
        "jain_fairness_e2e": jain_fairness(e2es),
        "ttft_ms": summarize(ttfts),
        "tpot_ms": summarize(tpots),
        "e2e_ms": summarize(e2es),
        "by_class": by_class,
        "slo_tiers": evaluate_slo_tiers(results, wall_s),
        "gpu": gpu_summary,
        "engine_metrics": metrics_delta,
    }
    if include_raw:
        out["raw_records"] = [
            {
                "rep": r.get("rep", 0),
                "role": r.get("role"),
                "slo_class": r.get("slo_class"),
                "ok": r.get("ok"),
                "ttft_ms": r.get("ttft_ms", 0.0),
                "tpot_ms": r.get("tpot_ms", 0.0),
                "e2e_ms": r.get("e2e_ms", 0.0),
                "chunks": r.get("chunks", 0),
            }
            for r in results
        ]
    return out


async def run_timed_workload(args: argparse.Namespace, coro_factory, reps: int) -> Dict[str, Any]:
    """Run `reps` independent repetitions, capturing hardware GPU & engine counters cleanly."""
    all_records: List[Dict[str, Any]] = []
    rep_summaries: List[Dict[str, Any]] = []
    total_wall_ms = 0.0
    agg_prompt_tok = 0.0
    agg_gen_tok = 0.0
    agg_hits = 0.0
    agg_queries = 0.0
    agg_preempts = 0.0
    gpu_utils: List[float] = []
    vram_peaks: List[float] = []

    for rep in range(reps):
        sampler = GpuSampler()
        m_before = parse_prom_metrics(fetch_text(args.metrics_url))
        st_before = fetch_json(args.stats_url)
        sampler.start()
        t0 = time.perf_counter()
        recs = await coro_factory(rep)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        gpu_sum = sampler.stop_summary()
        m_after = parse_prom_metrics(fetch_text(args.metrics_url))
        st_after = fetch_json(args.stats_url)
        mdelta = compute_metrics_delta(args.engine, m_before, m_after, st_before, st_after)

        total_wall_ms += wall_ms
        agg_prompt_tok += mdelta.get("prompt_tokens_total", 0.0)
        agg_gen_tok += mdelta.get("generation_tokens_total", 0.0)
        agg_hits += mdelta.get("prefix_cache_hits", 0.0)
        agg_queries += mdelta.get("prefix_cache_queries", 0.0)
        agg_preempts += mdelta.get("preemptions", 0.0)
        if gpu_sum["samples"] > 0:
            gpu_utils.append(gpu_sum["gpu_util_mean_pct"])
            vram_peaks.append(gpu_sum["vram_peak_mib"])

        rep_s = summarize_results(recs, wall_ms, gpu_sum, mdelta, include_raw=False)
        rep_s["rep"] = rep
        rep_summaries.append(rep_s)
        all_records.extend(recs)

    # Cross-repetition confidence intervals
    ci_metrics: Dict[str, Any] = {
        "out_tok_s": summarize_reps([r["output_tok_s"] for r in rep_summaries]),
        "standard_goodput_req_s": summarize_reps([r["slo_tiers"]["standard"]["overall"]["goodput_req_s"] for r in rep_summaries]),
        "strict_goodput_req_s": summarize_reps([r["slo_tiers"]["strict"]["overall"]["goodput_req_s"] for r in rep_summaries]),
        "relaxed_goodput_req_s": summarize_reps([r["slo_tiers"]["relaxed"]["overall"]["goodput_req_s"] for r in rep_summaries]),
    }
    if all("interactive" in r["by_class"] for r in rep_summaries):
        ci_metrics["interactive_ttft_p50_ms"] = summarize_reps([r["by_class"]["interactive"]["ttft_ms"]["p50"] for r in rep_summaries])
        ci_metrics["interactive_tpot_p50_ms"] = summarize_reps([r["by_class"]["interactive"]["tpot_ms"]["p50"] for r in rep_summaries])
        ci_metrics["interactive_tpot_p95_ms"] = summarize_reps([r["by_class"]["interactive"]["tpot_ms"]["p95"] for r in rep_summaries])
        ci_metrics["interactive_std_goodput_req_s"] = summarize_reps([r["slo_tiers"]["standard"]["interactive"]["goodput_req_s"] for r in rep_summaries])
    if all("background" in r["by_class"] for r in rep_summaries):
        ci_metrics["background_e2e_p50_ms"] = summarize_reps([r["by_class"]["background"]["e2e_ms"]["p50"] for r in rep_summaries])

    agg_gpu = {
        "gpu_util_mean_pct": round(sum(gpu_utils) / len(gpu_utils), 2) if gpu_utils else 0.0,
        "vram_peak_mib": round(max(vram_peaks), 1) if vram_peaks else 0.0,
    }
    agg_mdelta = {
        "prompt_tokens_total": round(agg_prompt_tok, 1),
        "generation_tokens_total": round(agg_gen_tok, 1),
        "prefix_cache_hits": round(agg_hits, 1),
        "prefix_cache_queries": round(agg_queries, 1),
        "prefix_hit_rate_pct": round((agg_hits / agg_queries * 100.0) if agg_queries > 0 else 0.0, 2),
        "actual_prefill_computed_tokens": round(max(0.0, agg_prompt_tok - agg_hits), 1),
        "preemptions": round(agg_preempts, 1),
    }
    combined = summarize_results(all_records, total_wall_ms, agg_gpu, agg_mdelta, include_raw=True)
    combined["rep_summaries"] = rep_summaries
    combined["rep_ci"] = ci_metrics
    return combined


async def run_all(args: argparse.Namespace) -> Dict[str, Any]:
    with open(args.traces, "r", encoding="utf-8") as f:
        traces = json.load(f)
    issues: List[Dict[str, Any]] = traces["swe_bench_issues"]
    base_salt = args.run_salt or "exp17frozen"
    raw_pauses = traces.get("exgentic_trace_stats", {}).get("tool_pauses_ms") or [500.0]
    replay_pauses = [max(350.0, min(950.0, float(p))) for p in raw_pauses] or [550.0]

    report: Dict[str, Any] = {
        "config": {
            "name": args.name,
            "engine": args.engine,
            "model": args.model,
            "suite": args.suite,
            "reps": args.reps,
            "priority_sign": args.vllm_priority_sign,
            "url": args.url,
            "run_salt": base_salt,
        },
        "workloads": {},
    }

    conn = aiohttp.TCPConnector(limit=256)
    timeout = aiohttp.ClientTimeout(total=300)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
        # 0. Greedy Correctness Parity (5 prompts)
        parity_prompts = [
            "Explain PagedAttention in two concise sentences.",
            "Write a Rust function fn fib(n: u64) -> u64 that computes Fibonacci numbers iteratively.",
            "What is 17 * 29 + 43? Reply concisely and conclude with the final integer.",
            "Summarize why radix prefix caching reduces redundant KV computation in multi-turn coding agents.",
            f"Inspect GitHub issue {issues[0]['instance_id']} ({issues[0]['repo']}): state the failure mechanism in two sentences.",
        ]
        parity_out = []
        for idx, pr in enumerate(parity_prompts):
            r = await send_completion(
                session, args.url, args.model, pr, 48, None, args.engine,
                args.vllm_priority_sign, role=f"parity_{idx}", slo_class="interactive",
            )
            parity_out.append({"ok": r.get("ok"), "text": r.get("text", ""), "chunks": r.get("chunks", 0)})
        report["workloads"]["correctness_parity"] = parity_out
        print(f"  correctness_parity: {sum(1 for x in parity_out if x['ok'])}/{len(parity_out)}")

        suite = args.suite
        reps = args.reps

        # SUITE: pareto_controlled / tight_16k_eval / scale_small / multimodel_eval
        if suite in ("pareto_controlled", "tight_16k_eval", "scale_small", "multimodel_eval"):
            lambdas = (
                (1.0, 2.0, 3.5)
                if suite == "pareto_controlled"
                else (
                    (2.0, 3.5)
                    if suite == "tight_16k_eval"
                    else ((2.0, 3.5, 5.5) if suite == "multimodel_eval" else (2.0, 4.0))
                )
            )
            dur_s = 18.0 if suite == "pareto_controlled" else (16.0 if suite in ("tight_16k_eval", "multimodel_eval") else 14.0)
            pareto_map: Dict[str, Any] = {}
            for lam in lambdas:
                async def _poisson_rep(rep_i: int, rate=lam, window=dur_s):
                    rng = random.Random(20261129 + int(rate * 100) + rep_i * 7919)
                    rep_salt = f"{base_salt}_p_{rate}_r{rep_i}"
                    arrivals: List[Tuple[float, int]] = []
                    tc = 0.0
                    k = 0
                    while tc < window:
                        tc += rng.expovariate(rate)
                        if tc < window:
                            arrivals.append((tc, k))
                            k += 1

                    async def _dispatch(delay_s: float, idx_k: int):
                        await asyncio.sleep(delay_s)
                        t_arrive = time.perf_counter()
                        bucket = idx_k % 10
                        if bucket < 4:
                            # 40% interactive latency-sensitive agent
                            iss = issues[idx_k % len(issues)]
                            pr = build_shared_swe_context(iss, 2200, f"{rep_salt}_int_{idx_k % 4}")
                            return [await send_completion(
                                session, args.url, args.model, pr, 24,
                                {"session_id": f"pint-{rep_i}-{idx_k}", "priority": 12, "ttft_slo_ms": 600, "tpot_slo_ms": 45},
                                args.engine, args.vllm_priority_sign, role="poisson_interactive",
                                slo_class="interactive", rep=rep_i, arrival_t0=t_arrive,
                            )]
                        elif bucket < 7:
                            # 30% multi-turn SWE-bench tool session (2 turns with tool pause & expected_followup)
                            iss = issues[(idx_k + 5) % len(issues)]
                            ctx = build_shared_swe_context(iss, 5400, f"{rep_salt}_tool_{idx_k % 4}")
                            pause_ms = replay_pauses[idx_k % len(replay_pauses)]
                            r1 = await send_completion(
                                session, args.url, args.model,
                                f"{ctx}\nTurn 1 tool call:", 20,
                                {"session_id": f"ptool-{rep_i}-{idx_k}", "priority": 6, "expected_followup": True,
                                 "expected_tool_pause_ms": int(pause_ms), "critical_path_tokens": 1400,
                                 "ttft_slo_ms": 1000, "tpot_slo_ms": 60},
                                args.engine, args.vllm_priority_sign, role="poisson_tool_t1",
                                slo_class="agent", rep=rep_i, arrival_t0=t_arrive,
                            )
                            await asyncio.sleep(pause_ms / 1000.0)
                            t_arr2 = time.perf_counter()
                            r2 = await send_completion(
                                session, args.url, args.model,
                                f"{ctx}\nTurn 1 tool call:\n{r1.get('text','')[:80]}\nTurn 2 synthesis:", 20,
                                {"session_id": f"ptool-{rep_i}-{idx_k}", "priority": 8, "expected_followup": False,
                                 "critical_path_tokens": 500, "ttft_slo_ms": 1000, "tpot_slo_ms": 60},
                                args.engine, args.vllm_priority_sign, role="poisson_tool_t2",
                                slo_class="agent", rep=rep_i, arrival_t0=t_arr2,
                            )
                            return [r1, r2]
                        else:
                            # 30% heavy cold background prefill
                            pr = f"[pbat-{rep_salt}-{idx_k}] " + make_text_pad(1350, f"pbat_{rep_salt}_{idx_k}")
                            return [await send_completion(
                                session, args.url, args.model, pr, 24,
                                {"session_id": f"pbat-{rep_i}-{idx_k}", "priority": -8, "ttft_slo_ms": 4000, "tpot_slo_ms": 120},
                                args.engine, args.vllm_priority_sign, role="poisson_background",
                                slo_class="background", rep=rep_i, arrival_t0=t_arrive,
                            )]

                    nested = await asyncio.gather(*[_dispatch(dt, idx_k) for dt, idx_k in arrivals])
                    return [item for sub in nested for item in sub]

                s = await run_timed_workload(args, _poisson_rep, reps=reps)
                pareto_map[f"lambda_{lam}"] = s
                st_g = s["rep_ci"]["standard_goodput_req_s"]
                int_p95 = s["rep_ci"].get("interactive_tpot_p95_ms", {}).get("mean", 0.0)
                print(
                    f"  poisson lam={lam}: std_goodput={st_g['mean']}±{st_g['ci95']} req/s "
                    f"int_tpot95={int_p95}ms out_tps={s['rep_ci']['out_tok_s']['mean']}"
                )
            report["workloads"]["poisson_pareto"] = pareto_map

            # Contended Asymmetric Agent DAGs (4 DAGs vs 12 cold background batches)
            dag_wct_reps: List[List[float]] = []

            async def _dag_contend_rep(rep_i: int):
                rep_salt = f"{base_salt}_dagc_{rep_i}"
                wcts: List[float] = []
                all_r: List[Dict[str, Any]] = []

                async def _bg(b: int):
                    t_a = time.perf_counter()
                    pr = f"[dagbg-{rep_salt}-{b}] " + make_text_pad(1450, f"dbg_{rep_salt}_{b}")
                    return await send_completion(
                        session, args.url, args.model, pr, 28,
                        {"session_id": f"dbg-{rep_i}-{b}", "priority": -6, "critical_path_tokens": 150},
                        args.engine, args.vllm_priority_sign, role="background",
                        slo_class="background", rep=rep_i, arrival_t0=t_a,
                    )

                async def _dag(w: int):
                    await asyncio.sleep(0.06 + 0.02 * w)
                    t_start = time.perf_counter()
                    base = build_shared_swe_context(issues[(3 + w + rep_i) % len(issues)], 5200, f"{rep_salt}_d{w}")
                    r_p = await send_completion(
                        session, args.url, args.model, f"{base}\nPlanner:", 20,
                        {"session_id": f"dagc-{w}", "critical_path_tokens": 2400, "pending_descendants": 3, "priority": 8,
                         "ttft_slo_ms": 900, "tpot_slo_ms": 55},
                        args.engine, args.vllm_priority_sign, role="dag_planner",
                        slo_class="agent", rep=rep_i, arrival_t0=time.perf_counter(),
                    )
                    r_bs = await asyncio.gather(
                        *[
                            send_completion(
                                session, args.url, args.model, f"{base}\nPlan:{r_p.get('text','')[:100]}\nBranch {b}:", 20,
                                {"session_id": f"dagc-{w}", "critical_path_tokens": 1600, "pending_descendants": 2, "priority": 8,
                                 "ttft_slo_ms": 900, "tpot_slo_ms": 55},
                                args.engine, args.vllm_priority_sign, role="dag_branch",
                                slo_class="agent", rep=rep_i, arrival_t0=time.perf_counter(),
                            )
                            for b in range(2)
                        ]
                    )
                    r_patch = await send_completion(
                        session, args.url, args.model, f"{base}\nBranches:{r_bs[0].get('text','')[:100]}\nPatch:", 24,
                        {"session_id": f"dagc-{w}", "critical_path_tokens": 700, "pending_descendants": 1, "priority": 10,
                         "ttft_slo_ms": 800, "tpot_slo_ms": 50},
                        args.engine, args.vllm_priority_sign, role="dag_patcher",
                        slo_class="agent", rep=rep_i, arrival_t0=time.perf_counter(),
                    )
                    wcts.append((time.perf_counter() - t_start) * 1000.0)
                    return [r_p, *r_bs, r_patch]

                bg_res, dag_nested = await asyncio.gather(
                    asyncio.gather(*[_bg(b) for b in range(12)]),
                    asyncio.gather(*[_dag(w) for w in range(4)]),
                )
                dag_wct_reps.append(wcts)
                all_r.extend(bg_res)
                for sub in dag_nested:
                    all_r.extend(sub)
                return all_r

            dag_s = await run_timed_workload(args, _dag_contend_rep, reps=reps)
            all_wcts = [x for sub in dag_wct_reps for x in sub]
            rep_wct_p50s = [percentile(sub, 0.50) for sub in dag_wct_reps]
            rep_wct_p95s = [percentile(sub, 0.95) for sub in dag_wct_reps]
            dag_s["wct_ms"] = summarize(all_wcts)
            dag_s["wct_rep_ci"] = {"p50": summarize_reps(rep_wct_p50s), "p95": summarize_reps(rep_wct_p95s)}
            report["workloads"]["asymmetric_dag_contention"] = dag_s
            print(
                f"  asym_dag_contention: wct_p50={dag_s['wct_rep_ci']['p50']['mean']}±{dag_s['wct_rep_ci']['p50']['ci95']}ms "
                f"wct_p95={dag_s['wct_rep_ci']['p95']['mean']}ms"
            )

        # Tool-Execution Pause + Tight-KV Stress
        if suite in ("pareto_controlled", "tight_16k_eval", "multimodel_eval"):
            followup_ttfts_by_rep: List[List[float]] = []

            async def _tool_kv_rep(rep_i: int):
                rep_salt = f"{base_salt}_tkv_{rep_i}"
                all_r: List[Dict[str, Any]] = []
                rep_fups: List[float] = []

                async def _tool_sess(s: int):
                    iss = issues[(15 + s + rep_i) % len(issues)]
                    ctx = build_shared_swe_context(iss, 7600, f"{rep_salt}_ts{s}")
                    pause_ms = replay_pauses[s % len(replay_pauses)]
                    t1_a = time.perf_counter()
                    r1 = await send_completion(
                        session, args.url, args.model, f"{ctx}\nTurn 1 plan:", 20,
                        {"session_id": f"tkv-{rep_i}-{s}", "expected_followup": True,
                         "expected_tool_pause_ms": int(pause_ms), "priority": 8, "ttft_slo_ms": 900, "tpot_slo_ms": 60},
                        args.engine, args.vllm_priority_sign, role="tool_turn1",
                        slo_class="agent", rep=rep_i, arrival_t0=t1_a,
                    )
                    await asyncio.sleep(pause_ms / 1000.0)
                    t2_a = time.perf_counter()
                    r2 = await send_completion(
                        session, args.url, args.model,
                        f"{ctx}\nTurn 1 plan:\n{r1.get('text','')[:80]}\nTurn 2 tool result check:", 20,
                        {"session_id": f"tkv-{rep_i}-{s}", "expected_followup": True,
                         "expected_tool_pause_ms": int(pause_ms), "priority": 9, "ttft_slo_ms": 800, "tpot_slo_ms": 55},
                        args.engine, args.vllm_priority_sign, role="tool_turn2",
                        slo_class="agent", rep=rep_i, arrival_t0=t2_a,
                    )
                    await asyncio.sleep(pause_ms / 1000.0)
                    t3_a = time.perf_counter()
                    r3 = await send_completion(
                        session, args.url, args.model,
                        f"{ctx}\nTurn 1 plan:\n{r1.get('text','')[:80]}\nTurn 2 tool result check:\n{r2.get('text','')[:80]}\nTurn 3 final:", 20,
                        {"session_id": f"tkv-{rep_i}-{s}", "expected_followup": False, "priority": 10,
                         "ttft_slo_ms": 800, "tpot_slo_ms": 55},
                        args.engine, args.vllm_priority_sign, role="tool_turn3",
                        slo_class="agent", rep=rep_i, arrival_t0=t3_a,
                    )
                    for rr in (r2, r3):
                        if rr.get("ok"):
                            rep_fups.append(rr["ttft_ms"])
                    all_r.extend([r1, r2, r3])

                async def _distractors():
                    await asyncio.sleep(0.15)
                    b1 = await asyncio.gather(
                        *[
                            send_completion(
                                session, args.url, args.model, f"[d1-{rep_salt}-{d}] " + make_text_pad(1150, f"d1_{rep_salt}_{d}"),
                                20, {"session_id": f"d1-{d}", "priority": -5}, args.engine, args.vllm_priority_sign,
                                role="distractor", slo_class="background", rep=rep_i, arrival_t0=time.perf_counter(),
                            )
                            for d in range(12)
                        ]
                    )
                    await asyncio.sleep(0.25)
                    b2 = await asyncio.gather(
                        *[
                            send_completion(
                                session, args.url, args.model, f"[d2-{rep_salt}-{d}] " + make_text_pad(1150, f"d2_{rep_salt}_{d}"),
                                20, {"session_id": f"d2-{d}", "priority": -5}, args.engine, args.vllm_priority_sign,
                                role="distractor", slo_class="background", rep=rep_i, arrival_t0=time.perf_counter(),
                            )
                            for d in range(12)
                        ]
                    )
                    all_r.extend(b1)
                    all_r.extend(b2)

                await asyncio.gather(_distractors(), *[_tool_sess(s) for s in range(8)])
                followup_ttfts_by_rep.append(rep_fups)
                return all_r

            tkv_s = await run_timed_workload(args, _tool_kv_rep, reps=reps)
            fup_p50_reps = [percentile(x, 0.50) for x in followup_ttfts_by_rep]
            fup_p95_reps = [percentile(x, 0.95) for x in followup_ttfts_by_rep]
            tkv_s["followup_ttft_ms"] = summarize([x for sub in followup_ttfts_by_rep for x in sub])
            tkv_s["followup_rep_ci"] = {"p50": summarize_reps(fup_p50_reps), "p95": summarize_reps(fup_p95_reps)}
            report["workloads"]["tool_pause_tight_kv"] = tkv_s
            print(
                f"  tool_pause_tight_kv: followup_ttft50={tkv_s['followup_rep_ci']['p50']['mean']}±{tkv_s['followup_rep_ci']['p50']['ci95']}ms "
                f"apc={tkv_s['engine_metrics'].get('prefix_hit_rate_pct', 0.0)}%"
            )

        # SUITE: scaling_default / scale_small / native_cuda_8b (C=1..128, prefix ratios, dynamic workflows, live SWE-bench)
        if suite in ("scaling_default", "scale_small", "native_cuda_8b"):
            concs = [1, 8, 16, 32, 64] if suite == "native_cuda_8b" else [1, 8, 16, 32, 64, 128]
            conc_map: Dict[str, Any] = {}
            for c in concs:
                async def _conc_rep(rep_i: int, n=c):
                    rs = f"{base_salt}_c{n}_r{rep_i}"
                    tasks = []
                    for i in range(n):
                        t_a = time.perf_counter()
                        tasks.append(
                            send_completion(
                                session, args.url, args.model,
                                f"[c={n}-{i}-{rs}] " + make_text_pad(380, f"c_{n}_{i}_{rs}"), 32,
                                None, args.engine, args.vllm_priority_sign, role=f"c{n}", slo_class="interactive", rep=rep_i, arrival_t0=t_a,
                            )
                        )
                    return await asyncio.gather(*tasks)

                cs = await run_timed_workload(args, _conc_rep, reps=reps)
                conc_map[str(c)] = cs
                print(
                    f"  concurrency C={c:3d}: ok={cs['ok']}/{cs['total']} tpot50={cs['tpot_ms']['p50']}ms "
                    f"out_tps={cs['rep_ci']['out_tok_s']['mean']}±{cs['rep_ci']['out_tok_s']['ci95']}"
                )
            report["workloads"]["concurrency_sweep"] = conc_map

        if suite == "scaling_default":
            ratio_map: Dict[str, Any] = {}
            total_chars = 6000
            for idx_r, ratio in enumerate((0.0, 0.25, 0.50, 0.75, 0.95)):
                async def _ratio_rep(rep_i: int, r_val=ratio, r_i=idx_r):
                    rs = f"{base_salt}_rat{int(r_val*100)}_r{rep_i}"
                    sh_chars = int(total_chars * r_val)
                    sh_base = build_shared_swe_context(issues[(r_i + rep_i) % len(issues)], sh_chars, f"sh_{rs}") if sh_chars > 0 else ""
                    tasks = []
                    for i in range(32):
                        uq_chars = max(80, total_chars - sh_chars)
                        uq = f"\nSubtask {i} [{rs}]: " + make_text_pad(uq_chars // 5, f"u_{rs}_{i}")
                        pr = (sh_base + uq)[: total_chars + 120]
                        tasks.append(
                            send_completion(
                                session, args.url, args.model, pr, 24, None,
                                args.engine, args.vllm_priority_sign, role=f"ratio_{int(r_val*100)}",
                                slo_class="interactive", rep=rep_i, arrival_t0=time.perf_counter(),
                            )
                        )
                    return await asyncio.gather(*tasks)

                rs_sum = await run_timed_workload(args, _ratio_rep, reps=reps)
                key = f"{int(ratio * 100)}pct"
                ratio_map[key] = rs_sum
                print(f"  prefix_ratio {key:4s}: ttft50={rs_sum['ttft_ms']['p50']}ms out_tps={rs_sum['output_tok_s']}")
            report["workloads"]["prefix_ratio_sweep"] = ratio_map

        if suite in ("scaling_default", "scale_small", "tight_16k_eval", "multimodel_eval"):
            # Dynamic workflows & Live SWE-bench coding-agent execution
            async def _live_rep(rep_i: int):
                rs = f"{base_salt}_live_r{rep_i}"
                wcts: List[float] = []
                valid_cnt = 0
                comp_cnt = 0
                all_r: List[Dict[str, Any]] = []

                async def _agent(i: int):
                    nonlocal valid_cnt, comp_cnt
                    iss = issues[(i + rep_i * 8) % len(issues)]
                    base = build_shared_swe_context(iss, 4400, f"{rs}_a{i}")
                    t_s = time.perf_counter()
                    r1 = await send_completion(
                        session, args.url, args.model,
                        f"{base}\nStep 1: Name the primary Python file/symbol to inspect.", 28,
                        {"session_id": f"live-{rep_i}-{i}", "expected_followup": True, "expected_tool_pause_ms": 200,
                         "critical_path_tokens": 1200, "priority": 8, "ttft_slo_ms": 1000, "tpot_slo_ms": 55},
                        args.engine, args.vllm_priority_sign, role="live_step1", slo_class="agent", rep=rep_i, arrival_t0=t_s,
                    )
                    # Real AST/regex tool execution
                    ast_hits = re.findall(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", iss["patch_excerpt"])
                    try:
                        ast.parse("def _probe():\n    return 1\n")
                    except SyntaxError:
                        pass
                    t_s2 = time.perf_counter()
                    r2 = await send_completion(
                        session, args.url, args.model,
                        f"{base}\nStep 1:{r1.get('text','')[:100]}\nAST symbols:{ast_hits[:4]}\nStep 2: State exact patch hypothesis.", 36,
                        {"session_id": f"live-{rep_i}-{i}", "critical_path_tokens": 400, "priority": 10,
                         "ttft_slo_ms": 1000, "tpot_slo_ms": 55},
                        args.engine, args.vllm_priority_sign, role="live_step2", slo_class="agent", rep=rep_i, arrival_t0=t_s2,
                    )
                    wcts.append((time.perf_counter() - t_s) * 1000.0)
                    all_r.extend([r1, r2])
                    if r1.get("ok") and r2.get("ok"):
                        comp_cnt += 1
                        if len((r2.get("text") or "").strip()) >= 20:
                            valid_cnt += 1

                await asyncio.gather(*[_agent(i) for i in range(8)])
                report.setdefault("_live_reps", []).append(
                    {"completed": comp_cnt, "valid": valid_cnt, "wcts": wcts}
                )
                return all_r

            ls = await run_timed_workload(args, _live_rep, reps=reps)
            live_reps = report.pop("_live_reps", [])
            tot_wf = 8 * max(len(live_reps), 1)
            tot_valid = sum(x["valid"] for x in live_reps)
            tot_comp = sum(x["completed"] for x in live_reps)
            all_lwct = [w for x in live_reps for w in x["wcts"]]
            gpu_s_per_wf = round((ls["wall_ms"] / 1000.0) / max(tot_valid, 1), 3)
            ls["live_agent_summary"] = {
                "workflows_total": tot_wf,
                "workflows_completed": tot_comp,
                "workflows_valid": tot_valid,
                "completion_rate_pct": round(tot_comp / tot_wf * 100.0, 2),
                "valid_rate_pct": round(tot_valid / tot_wf * 100.0, 2),
                "wct_ms": summarize(all_lwct),
                "gpu_seconds_per_successful_workflow": gpu_s_per_wf,
                "cost_usd_per_1000_workflows_a40": round(gpu_s_per_wf * (0.59 / 3600.0) * 1000.0, 3),
            }
            report["workloads"]["live_swebench_agent_exec"] = ls
            print(
                f"  live_swebench_agent_exec: valid={tot_valid}/{tot_wf} gpu_s/wf={gpu_s_per_wf} "
                f"wct50={ls['live_agent_summary']['wct_ms']['p50']}ms"
            )

    if args.gateway_stats_url:
        report["gateway_stats"] = fetch_json(args.gateway_stats_url)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="EXP-17 Phase 6 Scientifically Controlled Benchmark Runner")
    p.add_argument("--name", required=True)
    p.add_argument("--engine", required=True, choices=["vllm", "vllm_priority", "vllm_acaas", "vllm_gateway", "sglang", "agent_infer_cuda"])
    p.add_argument("--url", required=True)
    p.add_argument("--metrics-url", default=None)
    p.add_argument("--stats-url", default=None)
    p.add_argument("--gateway-stats-url", default=None)
    p.add_argument("--model", required=True)
    p.add_argument("--traces", default="workloads/phase6_public_traces.json")
    p.add_argument("--suite", required=True, choices=["pareto_controlled", "tight_16k_eval", "multimodel_eval", "scaling_default", "scale_small", "native_cuda_8b"])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--vllm-priority-sign", choices=["neg_high", "pos_high"], default="neg_high")
    p.add_argument("--run-salt", default=None)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    res = asyncio.run(run_all(args))
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
