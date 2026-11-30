#!/usr/bin/env python3
"""EXP-16 Physical A40 Benchmark Runner: Vanilla vLLM vs Rust ACAAS Gateway vs vLLM AcaasV1Scheduler.

Runs identical prompts, model weights (Qwen/Qwen3-8B BF16), and sampling settings across engines,
recording TTFT, TPOT, Workflow Completion Time (WCT), SLO attainment, throughput, and vLLM
Prometheus prefix-cache hit counters.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

import aiohttp


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = int(round((len(s) - 1) * p))
    return s[max(0, min(len(s) - 1, idx))]


def ci95(vals: List[float]) -> float:
    n = len(vals)
    if n <= 1:
        return 0.0
    m = sum(vals) / n
    var = sum((x - m) ** 2 for x in vals) / (n - 1)
    return 1.96 * math.sqrt(var / n)


def summarize(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "ci95": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    return {
        "count": len(vals),
        "mean": round(sum(vals) / len(vals), 3),
        "ci95": round(ci95(vals), 3),
        "p50": round(percentile(vals, 0.50), 3),
        "p95": round(percentile(vals, 0.95), 3),
        "p99": round(percentile(vals, 0.99), 3),
    }


def jain_fairness(vals: List[float]) -> float:
    if not vals:
        return 1.0
    s = sum(vals)
    sq = sum(x * x for x in vals)
    return (s * s) / (len(vals) * sq) if sq > 0 else 1.0


def fetch_text(url: str) -> str:
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def parse_vllm_prom(prom_text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    targets = (
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
        "vllm:num_preemptions_total",
        "vllm:prompt_tokens_total",
        "vllm:generation_tokens_total",
    )
    for line in prom_text.splitlines():
        if not line or line.startswith("#"):
            continue
        for t in targets:
            if line.startswith(t):
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    try:
                        out[t] = out.get(t, 0.0) + float(parts[1])
                    except ValueError:
                        pass
    return out


async def send_streaming_completion(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    agent_metadata: Optional[Dict[str, Any]],
    mode: str,
    role: str = "default",
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    headers: Dict[str, str] = {}
    if agent_metadata:
        if mode == "gateway":
            payload["agent_metadata"] = agent_metadata
        elif mode == "vllm_internal":
            # Forward via vLLM OpenAI `vllm_xargs` (mapped into SamplingParams.extra_args)
            payload["vllm_xargs"] = agent_metadata
            if agent_metadata.get("priority") is not None:
                payload["priority"] = int(agent_metadata["priority"])
        # mode == "vanilla": vanilla vLLM does not support `agent_metadata`, so omit cleanly

    t0 = time.perf_counter()
    first_t: Optional[float] = None
    chunks_text: List[str] = []
    chunk_times: List[float] = []
    status = 0

    async with session.post(f"{url}/v1/completions", json=payload, headers=headers) as resp:
        status = resp.status
        if status != 200:
            err = await resp.text()
            return {"ok": False, "status": status, "error": err[:200], "role": role}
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
                        tok_txt = choices[0].get("text")
                        if tok_txt is None:
                            tok_txt = (choices[0].get("delta") or {}).get("content") or ""
                        if tok_txt:
                            now = time.perf_counter()
                            if first_t is None:
                                first_t = now
                            chunk_times.append(now)
                            chunks_text.append(tok_txt)

    end_t = time.perf_counter()
    ttft_ms = ((first_t or end_t) - t0) * 1000.0
    e2e_ms = (end_t - t0) * 1000.0
    n_tok = max(len(chunk_times), 1)
    tpot_ms = ((end_t - (first_t or end_t)) * 1000.0) / max(n_tok - 1, 1) if n_tok > 1 else 0.0
    return {
        "ok": True,
        "role": role,
        "submit_s": t0,
        "end_s": end_t,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": e2e_ms,
        "chunks": len(chunk_times),
        "text": "".join(chunks_text),
    }


def make_text_block(salt: str, target_words: int, label: str = "ctx") -> str:
    # ~1.33 Qwen3 BPE tokens per technical word/identifier
    lines = [
        f"[{label}#{salt} seg={i:03d}] InferenceKV scheduler node_{i % 17} "
        f"allocates paged block_chain_{i} with affine routing policy and tensor shard {i % 8}."
        for i in range(max(1, target_words // 14))
    ]
    return "\n".join(lines)


async def run_workloads(args: argparse.Namespace) -> Dict[str, Any]:
    timeout = aiohttp.ClientTimeout(total=180)
    conn = aiohttp.TCPConnector(limit=256)
    run_salt = uuid.uuid4().hex[:8]
    out: Dict[str, Any] = {
        "config": {
            "name": args.name,
            "url": args.url,
            "vllm_metrics_url": args.vllm_metrics_url,
            "gateway_stats_url": args.gateway_stats_url,
            "model": args.model,
            "mode": args.mode,
            "run_salt": run_salt,
        },
        "workloads": {},
    }

    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
        # 1. Greedy correctness parity (5 deterministic prompts)
        corr_prompts = [
            "Explain PagedAttention in two concise sentences.",
            "Write a Rust function fn fib(n: u64) -> u64 that returns the nth Fibonacci number iteratively.",
            "What is 17 * 29 + 43? Show just the final integer.",
            "Summarize why radix prefix caching reduces KV recomputation in multi-turn agents.",
            "List three systems causes of tail latency spikes during mixed prefill and decode.",
        ]
        corr_res = []
        for idx, p in enumerate(corr_prompts):
            r = await send_streaming_completion(
                session, args.url, args.model, p, 48, None, args.mode, role=f"corr_{idx}"
            )
            corr_res.append({"prompt": p, "text": r.get("text", ""), "ok": r.get("ok", False)})
        out["workloads"]["correctness_parity"] = corr_res

        def wrap_workload_metrics(
            name: str,
            res_list: List[Dict[str, Any]],
            wall_s: float,
            m_before: Dict[str, float],
            m_after: Dict[str, float],
            slo_ttft: Optional[float] = 600.0,
            slo_tpot: Optional[float] = 60.0,
        ) -> Dict[str, Any]:
            ok = [r for r in res_list if r.get("ok")]
            ttfts = [r["ttft_ms"] for r in ok]
            tpots = [r["tpot_ms"] for r in ok if r["chunks"] > 1]
            e2es = [r["e2e_ms"] for r in ok]
            tot_chunks = sum(r["chunks"] for r in ok)
            delta_hits = m_after.get("vllm:prefix_cache_hits_total", 0.0) - m_before.get(
                "vllm:prefix_cache_hits_total", 0.0
            )
            delta_queries = m_after.get("vllm:prefix_cache_queries_total", 0.0) - m_before.get(
                "vllm:prefix_cache_queries_total", 0.0
            )
            delta_preempt = m_after.get("vllm:num_preemptions_total", 0.0) - m_before.get(
                "vllm:num_preemptions_total", 0.0
            )
            slo_ok = sum(
                1
                for r in ok
                if (slo_ttft is None or r["ttft_ms"] <= slo_ttft)
                and (slo_tpot is None or r["tpot_ms"] <= slo_tpot)
            )
            return {
                "ok": len(ok),
                "total": len(res_list),
                "wall_ms": round(wall_s * 1000.0, 2),
                "output_chunks_total": tot_chunks,
                "output_tok_s": round(tot_chunks / max(wall_s, 1e-6), 2),
                "ttft_ms": summarize(ttfts),
                "tpot_ms": summarize(tpots),
                "e2e_ms": summarize(e2es),
                "jain_fairness": round(jain_fairness(e2es), 4),
                "slo_goodput_pct": round((slo_ok / max(len(ok), 1)) * 100.0, 2),
                "vllm_prefix_cache_hits_delta": round(delta_hits, 1),
                "vllm_prefix_cache_queries_delta": round(delta_queries, 1),
                "vllm_prefix_hit_rate_pct": round(
                    (delta_hits / max(delta_queries, 1.0)) * 100.0, 2
                ),
                "vllm_preemptions_delta": round(delta_preempt, 1),
            }

        # 2. Simultaneous shared-prefix burst C=32 (1,500-tok cold prefix)
        shared_ctx = make_text_block(f"burst-{run_salt}", 1050, "sys")
        m0 = parse_vllm_prom(fetch_text(args.vllm_metrics_url))
        t0 = time.perf_counter()
        burst_res = await asyncio.gather(
            *[
                send_streaming_completion(
                    session,
                    args.url,
                    args.model,
                    f"{shared_ctx}\nSubagent task {i}: diagnose concurrency bottleneck #{i}.",
                    32,
                    {"session_id": f"burst-{run_salt}", "expected_followup": False},
                    args.mode,
                )
                for i in range(32)
            ]
        )
        w0 = time.perf_counter() - t0
        m1 = parse_vllm_prom(fetch_text(args.vllm_metrics_url))
        out["workloads"]["simultaneous_shared_burst_c32"] = wrap_workload_metrics(
            "simultaneous_shared_burst_c32", burst_res, w0, m0, m1, slo_ttft=800.0, slo_tpot=75.0
        )

        # 3. Mixed SLO Contention (8 interactive low-TPOT + 8 heavy 1536-tok background prefills)
        m0 = parse_vllm_prom(fetch_text(args.vllm_metrics_url))
        t0 = time.perf_counter()

        async def run_mixed() -> List[Dict[str, Any]]:
            tasks = []
            for i in range(8):
                tasks.append(
                    asyncio.create_task(
                        send_streaming_completion(
                            session,
                            args.url,
                            args.model,
                            f"{make_text_block(f'int-{run_salt}-{i}', 160, 'chat')}\nReply concisely #{i}:",
                            48,
                            {"ttft_slo_ms": 500, "tpot_slo_ms": 45, "priority": 3},
                            args.mode,
                            role="interactive",
                        )
                    )
                )
            await asyncio.sleep(0.18)
            for b in range(8):
                tasks.append(
                    asyncio.create_task(
                        send_streaming_completion(
                            session,
                            args.url,
                            args.model,
                            f"{make_text_block(f'bg-{run_salt}-{b}', 1100, 'doc')}\nSummarize document {b}:",
                            16,
                            {"ttft_slo_ms": 4500, "tpot_slo_ms": 350, "priority": -3},
                            args.mode,
                            role="background",
                        )
                    )
                )
            return list(await asyncio.gather(*tasks))

        mix_res = await run_mixed()
        w0 = time.perf_counter() - t0
        m1 = parse_vllm_prom(fetch_text(args.vllm_metrics_url))
        summary_mix = wrap_workload_metrics(
            "mixed_slo_contention", mix_res, w0, m0, m1, slo_ttft=None, slo_tpot=None
        )
        inter_ok = [r for r in mix_res if r.get("ok") and r["role"] == "interactive"]
        bg_ok = [r for r in mix_res if r.get("ok") and r["role"] == "background"]
        inter_slo_ok = sum(1 for r in inter_ok if r["ttft_ms"] <= 500.0 and r["tpot_ms"] <= 45.0)
        summary_mix["interactive_ttft_ms"] = summarize([r["ttft_ms"] for r in inter_ok])
        summary_mix["interactive_tpot_ms"] = summarize([r["tpot_ms"] for r in inter_ok if r["chunks"] > 1])
        summary_mix["interactive_slo_pct"] = round(
            (inter_slo_ok / max(len(inter_ok), 1)) * 100.0, 2
        )
        summary_mix["background_e2e_ms"] = summarize([r["e2e_ms"] for r in bg_ok])
        out["workloads"]["mixed_slo_contention"] = summary_mix

        # 4. Asymmetric Agent DAGs (4 concurrent 5-node DAGs)
        m0 = parse_vllm_prom(fetch_text(args.vllm_metrics_url))
        t0 = time.perf_counter()

        async def run_one_dag(dag_i: int) -> Tuple[float, List[Dict[str, Any]]]:
            dag_salt = f"dag-{run_salt}-{dag_i}"
            base = make_text_block(dag_salt, 360, "repo")
            ts = time.perf_counter()
            r_plan = await send_streaming_completion(
                session,
                args.url,
                args.model,
                f"{base}\nPlan diagnosis steps for issue {dag_i}.",
                24,
                {
                    "session_id": dag_salt,
                    "critical_path_tokens": 1800,
                    "pending_descendants": 4,
                    "expected_followup": True,
                },
                args.mode,
            )
            workers = await asyncio.gather(
                send_streaming_completion(
                    session,
                    args.url,
                    args.model,
                    f"{base}\n[slow branch]\n{r_plan.get('text','')[:80]}\nAnalyze deep AST trace:",
                    64,
                    {
                        "session_id": dag_salt,
                        "critical_path_tokens": 900,
                        "pending_descendants": 1,
                        "expected_followup": True,
                    },
                    args.mode,
                ),
                send_streaming_completion(
                    session,
                    args.url,
                    args.model,
                    f"{base}\n[fast branch A] Summarize API surface:",
                    16,
                    {"session_id": dag_salt, "critical_path_tokens": 200},
                    args.mode,
                ),
                send_streaming_completion(
                    session,
                    args.url,
                    args.model,
                    f"{base}\n[fast branch B] Check config diff:",
                    16,
                    {"session_id": dag_salt, "critical_path_tokens": 200},
                    args.mode,
                ),
            )
            r_synth = await send_streaming_completion(
                session,
                args.url,
                args.model,
                f"{base}\nSynthesize findings:\n{workers[0].get('text','')[:80]}",
                24,
                {"session_id": dag_salt},
                args.mode,
            )
            wct_ms = (time.perf_counter() - ts) * 1000.0
            return wct_ms, [r_plan, *workers, r_synth]

        dag_runs = await asyncio.gather(*[run_one_dag(d) for d in range(4)])
        w0 = time.perf_counter() - t0
        m1 = parse_vllm_prom(fetch_text(args.vllm_metrics_url))
        all_dag_reqs = [r for _, lst in dag_runs for r in lst]
        dag_summary = wrap_workload_metrics("asymmetric_agent_dag", all_dag_reqs, w0, m0, m1)
        dag_summary["wct_ms"] = summarize([w for w, _ in dag_runs])
        out["workloads"]["asymmetric_agent_dag"] = dag_summary

        # 5. Starvation stress (4 low-prio + 24 high-prio)
        m0 = parse_vllm_prom(fetch_text(args.vllm_metrics_url))
        t0 = time.perf_counter()
        hi_prefix = make_text_block(f"starv-{run_salt}", 300, "hi")
        starv_tasks = [
            send_streaming_completion(
                session,
                args.url,
                args.model,
                f"{make_text_block(f'vic-{run_salt}-{v}', 180, 'low')}\nLow prio query {v}:",
                16,
                {"priority": -8},
                args.mode,
                role="low_prio",
            )
            for v in range(4)
        ] + [
            send_streaming_completion(
                session,
                args.url,
                args.model,
                f"{hi_prefix}\nHigh prio query {h}:",
                24,
                {"priority": 8},
                args.mode,
                role="high_prio",
            )
            for h in range(24)
        ]
        starv_res = await asyncio.gather(*starv_tasks)
        w0 = time.perf_counter() - t0
        m1 = parse_vllm_prom(fetch_text(args.vllm_metrics_url))
        starv_sum = wrap_workload_metrics("starvation_stress", list(starv_res), w0, m0, m1)
        low_ok = [r for r in starv_res if r.get("ok") and r["role"] == "low_prio"]
        starv_sum["low_prio_e2e_ms"] = summarize([r["e2e_ms"] for r in low_ok])
        out["workloads"]["starvation_stress"] = starv_sum

        # 6. Metadata-free OpenAI C=16 (negative-overhead / regression check)
        m0 = parse_vllm_prom(fetch_text(args.vllm_metrics_url))
        t0 = time.perf_counter()
        plain_res = await asyncio.gather(
            *[
                send_streaming_completion(
                    session,
                    args.url,
                    args.model,
                    f"{make_text_block(f'plain-{run_salt}-{i}', 220, 'oai')}\nExplain caching:",
                    32,
                    None,
                    args.mode,
                )
                for i in range(16)
            ]
        )
        w0 = time.perf_counter() - t0
        m1 = parse_vllm_prom(fetch_text(args.vllm_metrics_url))
        out["workloads"]["metadata_free_cold_c16"] = wrap_workload_metrics(
            "metadata_free_cold_c16", list(plain_res), w0, m0, m1
        )

    if args.gateway_stats_url:
        raw_gw = fetch_text(args.gateway_stats_url)
        try:
            out["gateway_stats"] = json.loads(raw_gw)
        except Exception:
            out["gateway_stats_raw"] = raw_gw[:500]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--vllm-metrics-url", required=True)
    ap.add_argument("--gateway-stats-url", default=None)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--mode", choices=["vanilla", "gateway", "vllm_internal"], required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    res = asyncio.run(run_workloads(args))
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {args.output}")
    for wname, w in res["workloads"].items():
        if wname == "correctness_parity":
            print(f"  correctness: {sum(1 for x in w if x['ok'])}/{len(w)}")
            continue
        print(
            f"  {wname:30s} ok={w['ok']}/{w['total']} wall={w['wall_ms']}ms "
            f"ttft50={w['ttft_ms']['p50']}ms tpot50={w['tpot_ms']['p50']}ms "
            f"apc_hit={w['vllm_prefix_hit_rate_pct']}% out_tps={w['output_tok_s']}"
        )


if __name__ == "__main__":
    main()
