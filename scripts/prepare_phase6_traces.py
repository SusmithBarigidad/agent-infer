"""Fetch public agent benchmarks and traces into workloads/phase6_public_traces.json.

Sources (all public, no private/synthetic substitution):
1. `princeton-nlp/SWE-bench_Lite` (MIT License, test split): 40 real GitHub issue prompts +
   patches + failing test targets for realistic repo-context multi-turn agent workloads and
   live coding-agent tool execution.
2. `Exgentic/agent-llm-traces` (train split): real OpenTelemetry multi-turn coding/app agent
   spans used to extract empirical inter-turn tool-pause latency (ms) and prompt/output
   distributions.
3. `agent-perf-bench/AgentPerfBench` (`trace_replay`, summary split): reference multi-turn
   workload profile metadata.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

OUT_PATH = Path(__file__).resolve().parent.parent / "workloads" / "phase6_public_traces.json"


def _fetch_json(url: str, retries: int = 3) -> Dict[str, Any]:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "agent-infer-phase6/1.0"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def fetch_swe_bench_lite(limit: int = 40) -> List[Dict[str, Any]]:
    url = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset=princeton-nlp/SWE-bench_Lite&config=default&split=test&offset=0&length={limit}"
    )
    data = _fetch_json(url)
    issues: List[Dict[str, Any]] = []
    for item in data.get("rows", []):
        row = item.get("row", {})
        iid = str(row.get("instance_id", "")).strip()
        repo = str(row.get("repo", "")).strip()
        problem = str(row.get("problem_statement", "")).strip()
        patch = str(row.get("patch", "")).strip()
        if not iid or not problem:
            continue
        # Extract real Python identifiers/filenames touched in the patch & problem for AST/symbol tool tasks.
        changed_files = re.findall(r"diff --git a/([^\s]+)", patch)
        symbols = sorted(
            set(re.findall(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", patch))
        )
        try:
            fail_tests = json.loads(row.get("FAIL_TO_PASS") or "[]")
        except Exception:
            fail_tests = []
        issues.append(
            {
                "instance_id": iid,
                "repo": repo,
                "version": str(row.get("version", "")),
                "problem_statement": problem[:2200],
                "patch_excerpt": patch[:1800],
                "changed_files": changed_files[:4],
                "target_symbols": symbols[:6],
                "fail_to_pass": fail_tests[:4],
            }
        )
    return issues


def _parse_iso_ns(ts: Any) -> Optional[float]:
    if ts is None:
        return None
    if isinstance(ts, (int, float)):
        # Heuristic: ns vs ms vs s
        if ts > 1e16:
            return float(ts) / 1e6
        if ts > 1e12:
            return float(ts)
        return float(ts) * 1000.0
    if isinstance(ts, str):
        try:
            s = ts.replace("Z", "+00:00")
            return datetime.fromisoformat(s).timestamp() * 1000.0
        except Exception:
            return None
    return None


def fetch_exgentic_traces(limit: int = 12) -> Dict[str, Any]:
    """Fetch empirical inter-turn gaps and token distributions from Exgentic/agent-llm-traces."""
    url = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset=Exgentic/agent-llm-traces&config=default&split=train&offset=0&length={limit}"
    )
    tool_pauses_ms: List[float] = []
    sessions: List[Dict[str, Any]] = []
    malformed_rows = 0
    raw_rows = 0

    try:
        data = _fetch_json(url)
    except Exception as exc:
        return {
            "status": "error",
            "error": str(exc),
            "sessions_sampled": 0,
            "tool_pauses_ms": [],
        }

    for item in data.get("rows", []):
        raw_rows += 1
        row = item.get("row", {})
        spans_raw = row.get("spans")
        if not spans_raw:
            malformed_rows += 1
            continue
        try:
            spans = json.loads(spans_raw) if isinstance(spans_raw, str) else spans_raw
            if not isinstance(spans, list):
                malformed_rows += 1
                continue
        except Exception:
            malformed_rows += 1
            continue

        llm_spans: List[Dict[str, Any]] = []
        for sp in spans:
            if not isinstance(sp, dict):
                continue
            st = _parse_iso_ns(sp.get("start_time") or sp.get("startTime") or sp.get("start_timestamp"))
            et = _parse_iso_ns(sp.get("end_time") or sp.get("endTime") or sp.get("end_timestamp"))
            if st is None or et is None or et < st:
                continue
            attrs = sp.get("attributes") or {}
            in_tok = int(
                attrs.get("gen_ai.usage.input_tokens")
                or attrs.get("llm.usage.prompt_tokens")
                or 0
            )
            out_tok = int(
                attrs.get("gen_ai.usage.output_tokens")
                or attrs.get("llm.usage.completion_tokens")
                or 0
            )
            llm_spans.append({"start_ms": st, "end_ms": et, "in_tok": in_tok, "out_tok": out_tok})

        llm_spans.sort(key=lambda s: s["start_ms"])
        gaps: List[float] = []
        for i in range(1, len(llm_spans)):
            gap = llm_spans[i]["start_ms"] - llm_spans[i - 1]["end_ms"]
            # Real tool execution pause between sequential agent turns (clamped to realistic 50ms..3000ms band)
            if 20.0 <= gap <= 5000.0:
                gaps.append(round(gap, 1))
                tool_pauses_ms.append(round(gap, 1))

        sessions.append(
            {
                "session_id": str(row.get("session_id", "")),
                "harness": str(row.get("harness", "")),
                "benchmark": str(row.get("benchmark", "")),
                "total_tokens": int(row.get("total_tokens") or 0),
                "num_valid_spans": len(llm_spans),
                "inter_turn_gaps_ms_count": len(gaps),
            }
        )

    # Summarize quantiles honestly
    sorted_pauses = sorted(tool_pauses_ms)

    def _pct(arr: List[float], q: float) -> float:
        if not arr:
            return 0.0
        idx = min(len(arr) - 1, max(0, int(round(q * (len(arr) - 1)))))
        return float(arr[idx])

    return {
        "status": "ok",
        "rows_fetched": raw_rows,
        "malformed_rows": malformed_rows,
        "sessions_sampled": len(sessions),
        "extracted_gap_count": len(sorted_pauses),
        "gap_p25_ms": _pct(sorted_pauses, 0.25),
        "gap_p50_ms": _pct(sorted_pauses, 0.50),
        "gap_p75_ms": _pct(sorted_pauses, 0.75),
        "tool_pauses_ms": sorted_pauses[:128],
        "sessions_meta": sessions,
    }


def fetch_agent_perf_bench_summary(limit: int = 12) -> Dict[str, Any]:
    url = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset=agent-perf-bench/AgentPerfBench&config=trace_replay&split=summary&offset=0&length={limit}"
    )
    try:
        data = _fetch_json(url)
        profiles: List[Dict[str, Any]] = []
        for item in data.get("rows", []):
            row = item.get("row", {})
            profiles.append(
                {
                    "profile": row.get("profile"),
                    "hardware": row.get("hardware"),
                    "engine": row.get("engine"),
                    "concurrency": row.get("concurrency"),
                    "median_ttft_ms": row.get("median_ttft_ms"),
                    "median_tpot_ms": row.get("median_tpot_ms"),
                    "p99_e2el_ms": row.get("p99_e2el_ms"),
                }
            )
        return {"status": "ok", "profiles": profiles}
    except Exception as exc:
        return {"status": "unavailable", "error": str(exc), "profiles": []}


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    swe = fetch_swe_bench_lite(40)
    exgentic = fetch_exgentic_traces(12)
    apb = fetch_agent_perf_bench_summary(12)
    manifest = {
        "schema_version": 1,
        "sources": {
            "swe_bench_lite": {
                "dataset": "princeton-nlp/SWE-bench_Lite",
                "split": "test",
                "license": "MIT",
                "count": len(swe),
            },
            "exgentic_agent_llm_traces": {
                "dataset": "Exgentic/agent-llm-traces",
                "split": "train",
                "status": exgentic.get("status"),
                "sessions_sampled": exgentic.get("sessions_sampled"),
                "extracted_gap_count": exgentic.get("extracted_gap_count"),
                "gap_p50_ms": exgentic.get("gap_p50_ms"),
            },
            "agent_perf_bench_reference": {
                "dataset": "agent-perf-bench/AgentPerfBench",
                "config": "trace_replay",
                "split": "summary",
                "status": apb.get("status"),
                "profiles_sampled": len(apb.get("profiles", [])),
            },
        },
        "swe_bench_issues": swe,
        "exgentic_trace_stats": exgentic,
        "agent_perf_bench_profiles": apb.get("profiles", []),
    }
    OUT_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Saved {OUT_PATH}: swe_bench={len(swe)} issues, "
        f"exgentic_gaps={exgentic.get('extracted_gap_count')} (p50={exgentic.get('gap_p50_ms')}ms), "
        f"agentperfbench_profiles={len(apb.get('profiles', []))}"
    )


if __name__ == "__main__":
    main()
