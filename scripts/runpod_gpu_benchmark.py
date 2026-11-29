#!/usr/bin/env python3
"""Reproducible multi-engine HTTP/SSE GPU benchmark harness for NVIDIA A40 & Apple Metal.

Drives OpenAI-compatible `/v1/completions` streaming endpoints identically across:
  - agent-infer
  - vLLM
  - SGLang

Records per-request streaming TTFT, TPOT/ITL, E2E latency, prompt/output tokens,
verbatim outputs (for greedy correctness verification), GPU util/VRAM via nvidia-smi,
and engine-specific cache/prefill telemetry from `/v1/stats` or `/metrics`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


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


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def summary_stats(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "ci95": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    m = statistics.mean(vals)
    ci95 = 0.0
    if len(vals) >= 2:
        sd = statistics.stdev(vals)
        t_val = T_CRIT_95.get(len(vals), 2.086 if len(vals) <= 25 else 1.960)
        ci95 = t_val * (sd / math.sqrt(len(vals)))
    return {
        "count": len(vals),
        "mean": round(m, 3),
        "ci95": round(ci95, 3),
        "p50": round(percentile(vals, 50), 3),
        "p95": round(percentile(vals, 95), 3),
        "p99": round(percentile(vals, 99), 3),
    }


def format_qwen3_prompt(user_text: str) -> str:
    return (
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def make_system_code_prefix(repeat_blocks: int) -> str:
    chunk = (
        "fn schedule_step(queue: &[Request], kv_free: usize, budget: usize) -> Batch {\n"
        "    // Analyze token prefix reuse, paged block tables, and DAG critical path weights.\n"
        "    // Preserve strict tenant isolation across CacheNamespaceKey boundaries and avoid starvation.\n"
        "    Batch::with_capacity(queue.len().min(64))\n"
        "}\n"
    )
    return "Reference Rust systems codebase context:\n" + (chunk * repeat_blocks)


class NvidiaSmiSampler:
    """Polls `nvidia-smi` at ~2 Hz during a workload when running on an NVIDIA host."""

    def __init__(self) -> None:
        self.has_smi = shutil.which("nvidia-smi") is not None
        self.samples: List[Tuple[float, float, float]] = []  # (util_pct, mem_used_mib, power_w)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if not self.has_smi:
            return
        self._stop.clear()
        self.samples.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=2.0,
                ).strip()
                if out:
                    first = out.splitlines()[0].split(",")
                    util = float(first[0].strip())
                    mem = float(first[1].strip())
                    pwr = float(first[2].strip()) if len(first) > 2 and first[2].strip() not in ("N/A", "[N/A]") else 0.0
                    self.samples.append((util, mem, pwr))
            except Exception:
                pass
            time.sleep(0.5)

    def stop(self) -> Dict[str, Any]:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=3.0)
        if not self.samples:
            return {"available": False}
        utils = [s[0] for s in self.samples]
        mems = [s[1] for s in self.samples]
        pwrs = [s[2] for s in self.samples]
        return {
            "available": True,
            "samples": len(self.samples),
            "gpu_util_mean_pct": round(statistics.mean(utils), 2),
            "gpu_util_peak_pct": round(max(utils), 2),
            "vram_used_mean_mib": round(statistics.mean(mems), 1),
            "vram_used_peak_mib": round(max(mems), 1),
            "power_mean_w": round(statistics.mean(pwrs), 1),
        }


def fetch_engine_telemetry(base_url: str, engine: str) -> Dict[str, Any]:
    base = base_url.rstrip("/")
    if engine == "agent-infer":
        try:
            with urllib.request.urlopen(f"{base}/v1/stats", timeout=5.0) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as exc:
            return {"error": str(exc)}
    else:
        try:
            with urllib.request.urlopen(f"{base}/metrics", timeout=5.0) as r:
                raw = r.read().decode("utf-8", errors="replace")
            extracted: Dict[str, Any] = {}
            for line in raw.splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                if any(
                    k in line
                    for k in (
                        "prefix_cache",
                        "cache_hit",
                        "kv_cache",
                        "gpu_cache",
                        "num_requests",
                        "prompt_tokens",
                        "generation_tokens",
                    )
                ):
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            extracted[parts[0]] = float(parts[1])
                        except ValueError:
                            pass
            return extracted
        except Exception as exc:
            return {"error": str(exc)}


async def stream_completion_http(
    host: str,
    port: int,
    model: str,
    prompt: str,
    max_tokens: int,
    extra_headers: Optional[Dict[str, str]] = None,
    agent_metadata: Optional[Dict[str, Any]] = None,
    include_agent_metadata: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    body_obj: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": True,
    }
    if include_agent_metadata and agent_metadata is not None:
        body_obj["agent_metadata"] = agent_metadata
    payload = json.dumps(body_obj).encode("utf-8")

    hdr_lines = [
        f"POST /v1/completions HTTP/1.1",
        f"Host: {host}:{port}",
        "Content-Type: application/json",
        f"Content-Length: {len(payload)}",
        "Connection: close",
    ]
    if extra_headers:
        for k, v in extra_headers.items():
            hdr_lines.append(f"{k}: {v}")
    raw_req = ("\r\n".join(hdr_lines) + "\r\n\r\n").encode("utf-8") + payload

    reader, writer = await asyncio.open_connection(host, port)
    writer.write(raw_req)
    await writer.drain()

    status_line = await reader.readline()
    status_code = 0
    if status_line:
        parts = status_line.decode("utf-8", errors="replace").split()
        if len(parts) >= 2 and parts[1].isdigit():
            status_code = int(parts[1])

    resp_headers: Dict[str, str] = {}
    while True:
        hline = await reader.readline()
        if not hline or hline in (b"\r\n", b"\n"):
            break
        decoded = hline.decode("utf-8", errors="replace").strip()
        if ":" in decoded:
            k, v = decoded.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()

    is_chunked = "chunked" in resp_headers.get("transfer-encoding", "").lower()

    token_times: List[float] = []
    text_parts: List[str] = []

    def process_sse_line(line_str: str) -> None:
        s = line_str.strip()
        if not s.startswith("data:"):
            return
        data = s[5:].strip()
        if not data or data == "[DONE]":
            return
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            return
        choices = obj.get("choices") or []
        if not choices:
            return
        c0 = choices[0]
        piece = c0.get("text")
        if piece is None:
            piece = (c0.get("delta") or {}).get("content")
        if piece:
            token_times.append(time.perf_counter())
            text_parts.append(piece)

    if is_chunked:
        buf = b""
        while True:
            size_line = await reader.readline()
            if not size_line:
                break
            size_hex = size_line.decode("ascii", errors="replace").strip().split(";")[0]
            if not size_hex:
                continue
            chunk_len = int(size_hex, 16)
            if chunk_len == 0:
                while True:
                    trail = await reader.readline()
                    if not trail or trail in (b"\r\n", b"\n"):
                        break
                break
            chunk_data = await reader.readexactly(chunk_len)
            _ = await reader.readline()  # trailing CRLF
            buf += chunk_data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                process_sse_line(line.decode("utf-8", errors="replace"))
        if buf:
            process_sse_line(buf.decode("utf-8", errors="replace"))
    else:
        while True:
            line = await reader.readline()
            if not line:
                break
            process_sse_line(line.decode("utf-8", errors="replace"))

    t_end = time.perf_counter()
    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass

    e2e_ms = (t_end - t0) * 1000.0
    ttft_ms = ((token_times[0] - t0) * 1000.0) if token_times else e2e_ms
    itls_ms = [
        (token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))
    ]
    tpot_ms = (
        ((token_times[-1] - token_times[0]) * 1000.0 / (len(token_times) - 1))
        if len(token_times) > 1
        else 0.0
    )

    return {
        "status": status_code,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "itls_ms": itls_ms,
        "e2e_ms": e2e_ms,
        "chunks": len(token_times),
        "text": "".join(text_parts),
    }


def parse_host_port(url: str) -> Tuple[str, int]:
    cleaned = re.sub(r"^https?://", "", url).split("/")[0]
    if ":" in cleaned:
        h, p = cleaned.split(":", 1)
        return h, int(p)
    return cleaned, 80


async def run_burst(
    url: str,
    model: str,
    engine: str,
    specs: List[Tuple[str, int, Optional[Dict[str, str]], Optional[Dict[str, Any]]]],
) -> Dict[str, Any]:
    host, port = parse_host_port(url)
    before = fetch_engine_telemetry(url, engine)
    smi = NvidiaSmiSampler()
    smi.start()
    t0 = time.perf_counter()
    tasks = [
        stream_completion_http(
            host=host,
            port=port,
            model=model,
            prompt=prompt,
            max_tokens=max_tok,
            extra_headers=hdrs,
            agent_metadata=meta,
            include_agent_metadata=(engine == "agent-infer"),
        )
        for prompt, max_tok, hdrs, meta in specs
    ]
    results = await asyncio.gather(*tasks)
    wall_s = time.perf_counter() - t0
    gpu_stats = smi.stop()
    after = fetch_engine_telemetry(url, engine)
    return summarize_burst(engine, specs, results, wall_s, gpu_stats, before, after)


async def run_agent_dag(
    url: str,
    model: str,
    engine: str,
    shared_ctx: str,
) -> Dict[str, Any]:
    host, port = parse_host_port(url)
    session = f"dag-{int(time.time() * 1000)}"
    before = fetch_engine_telemetry(url, engine)
    smi = NvidiaSmiSampler()
    smi.start()
    t0 = time.perf_counter()

    # Stage 1: Root planner (critical_path = longest chain)
    root_prompt = format_qwen3_prompt(
        f"{shared_ctx}\nPlan 4 focused code inspection checks in 2 short bullet points."
    )
    r_root = await stream_completion_http(
        host,
        port,
        model,
        root_prompt,
        32,
        extra_headers={"x-session-id": session} if engine == "agent-infer" else None,
        agent_metadata={"session_id": session, "agent_id": "planner", "priority": 10},
        include_agent_metadata=(engine == "agent-infer"),
    )

    # Stage 2: 8 parallel discovery subagents sharing root system+code context
    disc_tasks = [
        stream_completion_http(
            host,
            port,
            model,
            format_qwen3_prompt(
                f"{shared_ctx}\nSubagent #{i} audit target module {i}: output 1 concise observation."
            ),
            32,
            extra_headers={"x-session-id": session} if engine == "agent-infer" else None,
            agent_metadata={
                "session_id": session,
                "agent_id": f"disc-{i}",
                "parent_request_id": "planner",
                "priority": 6 if i == 0 else 2,
                "expected_followup": True,
            },
            include_agent_metadata=(engine == "agent-infer"),
        )
        for i in range(8)
    ]
    r_disc = await asyncio.gather(*disc_tasks)

    # Stage 3: 4 synthesis workers
    synth_tasks = [
        stream_completion_http(
            host,
            port,
            model,
            format_qwen3_prompt(
                f"{shared_ctx}\nSynthesize findings group {i} ({r_disc[2*i]['text'][:40]}): write 1 sentence."
            ),
            32,
            extra_headers={"x-session-id": session} if engine == "agent-infer" else None,
            agent_metadata={"session_id": session, "agent_id": f"synth-{i}", "priority": 8},
            include_agent_metadata=(engine == "agent-infer"),
        )
        for i in range(4)
    ]
    r_synth = await asyncio.gather(*synth_tasks)

    # Stage 4: Final verifier
    r_ver = await stream_completion_http(
        host,
        port,
        model,
        format_qwen3_prompt(
            f"{shared_ctx}\nFinal verification verdict in 1 sentence based on: {r_synth[0]['text'][:40]}"
        ),
        32,
        extra_headers={"x-session-id": session} if engine == "agent-infer" else None,
        agent_metadata={"session_id": session, "agent_id": "verifier", "priority": 10},
        include_agent_metadata=(engine == "agent-infer"),
    )

    wall_s = time.perf_counter() - t0
    gpu_stats = smi.stop()
    after = fetch_engine_telemetry(url, engine)
    all_res = [r_root] + list(r_disc) + list(r_synth) + [r_ver]
    return summarize_burst(engine, [], all_res, wall_s, gpu_stats, before, after)


def summarize_burst(
    engine: str,
    specs: List[Any],
    results: List[Dict[str, Any]],
    wall_s: float,
    gpu_stats: Dict[str, Any],
    before: Dict[str, Any],
    after: Dict[str, Any],
) -> Dict[str, Any]:
    ok = [r for r in results if r["status"] == 200]
    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok if r["chunks"] > 1]
    e2es = [r["e2e_ms"] for r in ok]
    total_chunks = sum(r["chunks"] for r in ok)

    telemetry_delta: Dict[str, Any] = {}
    if engine == "agent-infer" and "metrics" in before and "metrics" in after:
        bm, am = before["metrics"], after["metrics"]
        for k in (
            "prompt_tokens_total",
            "prefill_tokens_computed_total",
            "redundant_prefill_tokens_total",
            "generated_tokens_total",
            "potential_reusable_tokens_total",
            "prefix_cache_hits",
            "prefix_cache_misses",
            "prefix_cached_tokens_reused",
            "coalesced_requests_total",
            "coalesced_tokens_avoided_total",
            "coalesced_tokens_saved_total",
            "coalesce_failed_attempts_total",
            "coalesce_leader_failovers_total",
            "kv_evictions_total",
            "preemptions_total",
            "requests_completed",
        ):
            telemetry_delta[k] = am.get(k, 0) - bm.get(k, 0)
        telemetry_delta["scheduler_step_us"] = am.get("scheduler_step_us", {})
        telemetry_delta["kv_pool_after"] = after.get("kv_pool", {})
    else:
        for k, v in after.items():
            if isinstance(v, (int, float)) and isinstance(before.get(k), (int, float)):
                telemetry_delta[k] = v - before[k]

    return {
        "requests": len(results),
        "ok": len(ok),
        "wall_ms": round(wall_s * 1000.0, 2),
        "rps": round(len(ok) / max(wall_s, 1e-6), 2),
        "total_output_chunks": total_chunks,
        "output_chunks_per_s": round(total_chunks / max(wall_s, 1e-6), 2),
        "ttft_ms": summary_stats(ttfts),
        "tpot_ms": summary_stats(tpots),
        "e2e_ms": summary_stats(e2es),
        "gpu_smi": gpu_stats,
        "telemetry_delta": telemetry_delta,
        "sample_outputs": [r["text"] for r in ok[:3]],
    }


async def main_async(args: argparse.Namespace) -> None:
    report: Dict[str, Any] = {
        "engine": args.engine,
        "url": args.url,
        "model": args.model,
        "suite": args.suite,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "workloads": {},
    }

    # Warmup call so JIT / CUDA kernels are warmed consistently before measurements
    host, port = parse_host_port(args.url)
    _ = await stream_completion_http(
        host,
        port,
        args.model,
        format_qwen3_prompt("Say ok."),
        8,
    )

    if args.suite in ("all", "correctness"):
        corr_prompts = [
            ("factual_qa", "What is the capital of France? Answer in one short sentence.", 32),
            ("arithmetic", "Compute 17 * 23 step by step and state the final integer.", 64),
            ("rust_code", "Write a concise Rust function `fn add(a: i32, b: i32) -> i32`.", 48),
            ("json_schema", "Return compact JSON with keys `language`=\"rust\" and `zero_python`=true.", 48),
            ("kv_concept", "In one sentence, what is KV-cache paging in LLM inference?", 48),
        ]
        corr_out = []
        for label, prompt, max_tok in corr_prompts:
            res = await stream_completion_http(
                host, port, args.model, format_qwen3_prompt(prompt), max_tok
            )
            corr_out.append({"label": label, "prompt": prompt, **res})
        report["workloads"]["correctness"] = corr_out

    if args.suite in ("all", "concurrency"):
        base_pad = make_system_code_prefix(4)
        concs = [int(x) for x in args.concurrencies.split(",") if x.strip()]
        for c in concs:
            # Cold-unique requests (prevent accidental cross-conc prefix reuse via unique prefix token)
            specs = [
                (
                    format_qwen3_prompt(f"[req_uid={int(time.time()*1000)}_{c}_{i}] {base_pad}\nSummarize in 1 sentence."),
                    64,
                    None,
                    None,
                )
                for i in range(c)
            ]
            res = await run_burst(args.url, args.model, args.engine, specs)
            report["workloads"][f"cold_concurrency_c{c}"] = res

    if args.suite in ("all", "workloads"):
        shared_long = make_system_code_prefix(22)  # ~1,500 tokens
        shared_med = make_system_code_prefix(14)   # ~1,000 tokens
        run_salt = f"run_{int(time.time() * 1000)}"

        for c in (16, 32):
            burst_specs = [
                (
                    format_qwen3_prompt(
                        f"[{run_salt}_shared_c{c}] {shared_long}\nTask #{i}: state one improvement in 1 sentence."
                    ),
                    48,
                    {"x-session-id": f"{run_salt}-shared-c{c}"} if args.engine == "agent-infer" else None,
                    {"session_id": f"{run_salt}-shared-c{c}", "priority": 5},
                )
                for i in range(c)
            ]
            report["workloads"][f"shared_prefix_burst_c{c}"] = await run_burst(
                args.url, args.model, args.engine, burst_specs
            )

            sub_specs = [
                (
                    format_qwen3_prompt(
                        f"[{run_salt}_sub_c{c}] {shared_med}\nSubagent {i} inspect error path #{i} concisely."
                    ),
                    48,
                    {"x-session-id": f"{run_salt}-sub-c{c}"} if args.engine == "agent-infer" else None,
                    {"session_id": f"{run_salt}-sub-c{c}", "agent_id": f"sub-{i}", "priority": 4},
                )
                for i in range(c)
            ]
            report["workloads"][f"parallel_subagents_c{c}"] = await run_burst(
                args.url, args.model, args.engine, sub_specs
            )

        report["workloads"]["sequential_agent_dag"] = await run_agent_dag(
            args.url, args.model, args.engine, f"[{run_salt}_dag] {shared_med}"
        )

        # Mixed prefill-heavy (8 long prompts, 24 decode tokens) + decode-heavy (16 short prompts, 96 decode tokens)
        mixed_specs = []
        for i in range(8):
            mixed_specs.append((
                format_qwen3_prompt(f"[{run_salt}_mix_p_{i}] {shared_long}\nGive 1 bullet summary."),
                24,
                None,
                {"priority": 1},
            ))
        for i in range(16):
            mixed_specs.append((
                format_qwen3_prompt(f"[{run_salt}_mix_d_{i}] Write a short 4-line haiku about systems index {i}."),
                96,
                None,
                {"priority": 5},
            ))
        report["workloads"]["mixed_prefill_decode"] = await run_burst(
            args.url, args.model, args.engine, mixed_specs
        )

    if args.suite == "ablation":
        shared_long = make_system_code_prefix(22)
        run_salt = f"abl_{int(time.time() * 1000)}"
        burst_specs = [
            (
                format_qwen3_prompt(
                    f"[{run_salt}_shared_c16] {shared_long}\nTask #{i}: state one improvement in 1 sentence."
                ),
                48,
                None,
                {"session_id": f"{run_salt}-c16"},
            )
            for i in range(16)
        ]
        report["workloads"]["shared_prefix_burst_c16"] = await run_burst(
            args.url, args.model, args.engine, burst_specs
        )
        mixed_specs = [
            (
                format_qwen3_prompt(f"[{run_salt}_mix_p_{i}] {shared_long}\nGive 1 bullet summary."),
                24,
                None,
                {"priority": 1},
            )
            for i in range(8)
        ] + [
            (
                format_qwen3_prompt(f"[{run_salt}_mix_d_{i}] Write a short 4-line haiku about systems index {i}."),
                96,
                None,
                {"priority": 5},
            )
            for i in range(16)
        ]
        report["workloads"]["mixed_prefill_decode"] = await run_burst(
            args.url, args.model, args.engine, mixed_specs
        )
        report["workloads"]["sequential_agent_dag"] = await run_agent_dag(
            args.url, args.model, args.engine, f"[{run_salt}_dag] {make_system_code_prefix(14)}"
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {args.out}")
    for wname, wdata in report["workloads"].items():
        if isinstance(wdata, dict):
            print(
                f"  {wname:26s} | ok={wdata['ok']}/{wdata['requests']} | wall={wdata['wall_ms']:8.1f} ms | "
                f"tok/s={wdata['output_chunks_per_s']:6.1f} | "
                f"TTFT P50/P99={wdata['ttft_ms']['p50']:7.1f}/{wdata['ttft_ms']['p99']:7.1f} ms | "
                f"TPOT P50/P99={wdata['tpot_ms']['p50']:6.1f}/{wdata['tpot_ms']['p99']:6.1f} ms | "
                f"delta={wdata['telemetry_delta']}"
            )
        else:
            print(f"  {wname:26s} | {len(wdata)} correctness prompts")


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-engine GPU benchmark runner")
    p.add_argument("--engine", required=True, choices=["agent-infer", "vllm", "sglang"])
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="all", choices=["all", "correctness", "concurrency", "workloads", "ablation"])
    p.add_argument("--concurrencies", default="1,8,16,32")
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
