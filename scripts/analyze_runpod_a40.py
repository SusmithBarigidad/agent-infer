#!/usr/bin/env python3
"""Exact statistical extraction and verification script for results/runpod_a40/."""

from __future__ import annotations

import csv
import json
import os
import statistics
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "runpod_a40" / "results"


def read_text(name: str) -> str:
    return (RES / name).read_text(encoding="utf-8", errors="replace").strip()


def read_json(name: str) -> Dict[str, Any]:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def summarize_smi_csv(name: str) -> Dict[str, float]:
    p = RES / name
    if not p.exists():
        return {}
    utils, mems, pwrs = [], [], []
    with p.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or len(row) < 2:
                continue
            try:
                u = float(row[0].strip().split()[0])
                m = float(row[1].strip().split()[0])
                pw = float(row[2].strip().split()[0]) if len(row) > 2 else 0.0
                utils.append(u)
                mems.append(m)
                pwrs.append(pw)
            except ValueError:
                continue
    if not utils:
        return {}
    return {
        "samples": len(utils),
        "gpu_util_mean_pct": round(statistics.mean(utils), 2),
        "gpu_util_peak_pct": round(max(utils), 2),
        "vram_peak_mib": round(max(mems), 1),
        "power_mean_w": round(statistics.mean(pwrs), 1),
    }


def extract_vllm_cache_summary(metrics_file: str) -> Dict[str, float]:
    out = {}
    for line in read_text(metrics_file).splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for key in (
            "vllm:prefix_cache_queries_total",
            "vllm:prefix_cache_hits_total",
            "vllm:prompt_tokens_total",
            "vllm:prompt_tokens_cached_total",
            "vllm:generation_tokens_total",
        ):
            if line.startswith(key):
                parts = line.split()
                if len(parts) >= 2:
                    out[key] = float(parts[-1])
    return out


def extract_sglang_cache_summary(metrics_file: str) -> Dict[str, float]:
    out = {}
    for line in read_text(metrics_file).splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for key in (
            "sglang:prompt_tokens_total",
            "sglang:generation_tokens_total",
            "sglang:num_requests_total",
            "sglang:cache_hit_rate",
            "sglang:cached_tokens_total",
        ):
            if line.startswith(key):
                parts = line.split()
                if len(parts) >= 2:
                    out[key] = float(parts[-1])
    return out


def print_header(title: str) -> None:
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def main() -> None:
    print_header("0. ENVIRONMENT & XEON CPU PARITY")
    print(read_text("env_versions.txt"))
    print(f"\nvllm_ver: {read_text('vllm_ver.txt')} | sglang_ver: {read_text('sglang_ver.txt')}")
    print("\n--- xeon_cpu_parity.txt ---")
    print(read_text("xeon_cpu_parity.txt"))

    print_header("1. PHASE 1: SINGLE-STREAM CANDLE CUDA BF16 VS PYTORCH BF16")
    for sz in ("0.6b", "4b", "8b"):
        print(f"\n--- Qwen3-{sz.upper()} Candle CUDA ---")
        print(read_text(f"phase1_candle_{sz}.txt"))
        print(f"Candle smi ({sz}): {summarize_smi_csv(f'smi_candle_{sz}.csv')}")
        pt = read_json(f"phase1_pytorch_{sz}.json")
        print(f"PyTorch BF16 ({sz}): load={pt['load_ms']}ms vram={pt['peak_vram_mib']}MiB "
              f"prefill={pt['prefill_tok_s']} decode={pt['decode_tok_s']} "
              f"ttft={pt['ttft_ms']} tpot={pt['tpot_ms']}")
        for t in pt["transcripts"]:
            print(f"  PT {t['label']}: ids={t['output_ids'][:12]} text={t['output_text']!r}")

    print_header("2. CROSS-ENGINE CORRECTNESS COMPARISON (HTTP /v1/completions)")
    for model_tag, files in [
        ("Qwen3-8B", [
            ("agent-infer", "agent_infer_qwen3_8b_full.json"),
            ("vLLM", "vllm_qwen3_8b.json"),
            ("SGLang", "sglang_qwen3_8b.json"),
        ]),
        ("Qwen3-0.6B", [
            ("agent-infer", "agent_infer_qwen3_0.6b_full.json"),
            ("vLLM", "vllm_qwen3_0.6b.json"),
            ("SGLang", "sglang_qwen3_0.6b.json"),
        ]),
    ]:
        print(f"\n--- {model_tag} ---")
        loaded = {eng: read_json(fn)["workloads"]["correctness"] for eng, fn in files}
        n = len(loaded["agent-infer"])
        for i in range(n):
            lbl = loaded["agent-infer"][i]["label"]
            print(f"  [{lbl}]")
            for eng in ("agent-infer", "vLLM", "SGLang"):
                txt = loaded[eng][i]["text"]
                print(f"    {eng:12s} ({loaded[eng][i]['chunks']} chunks, status={loaded[eng][i]['status']}): {txt!r}")

    print_header("3. HEAD-TO-HEAD BENCHMARK TABLES (Qwen3-8B & Qwen3-0.6B)")
    workloads = [
        "cold_concurrency_c1",
        "cold_concurrency_c8",
        "cold_concurrency_c16",
        "cold_concurrency_c32",
        "cold_concurrency_c64",
        "shared_prefix_burst_c16",
        "parallel_subagents_c16",
        "shared_prefix_burst_c32",
        "parallel_subagents_c32",
        "sequential_agent_dag",
        "mixed_prefill_decode",
    ]
    for model_tag, files in [
        ("Qwen3-8B", [
            ("agent-infer", "agent_infer_qwen3_8b_full.json"),
            ("vLLM", "vllm_qwen3_8b.json"),
            ("SGLang", "sglang_qwen3_8b.json"),
        ]),
        ("Qwen3-0.6B", [
            ("agent-infer", "agent_infer_qwen3_0.6b_full.json"),
            ("vLLM", "vllm_qwen3_0.6b.json"),
            ("SGLang", "sglang_qwen3_0.6b.json"),
        ]),
    ]:
        print(f"\n*** {model_tag} ***")
        data = {eng: read_json(fn)["workloads"] for eng, fn in files}
        for w in workloads:
            print(f"\nWorkload: {w}")
            for eng in ("agent-infer", "vLLM", "SGLang"):
                r = data[eng].get(w, {})
                td = r.get("telemetry_delta", {})
                gpu = r.get("gpu_smi", {})
                # compute prompt_tok_s if available
                ptoks = td.get("prompt_tokens_total")
                if ptoks is None:
                    for k, v in td.items():
                        if "prompt_tokens_total" in k:
                            ptoks = v
                            break
                wall_s = r["wall_ms"] / 1000.0
                in_tps = (ptoks / wall_s) if (ptoks and wall_s > 0) else 0.0
                # cache info
                extra = ""
                if eng == "agent-infer":
                    extra = (
                        f"in_tok={td.get('prompt_tokens_total')} comp={td.get('prefill_tokens_computed_total')} "
                        f"red={td.get('redundant_prefill_tokens_total')} coal_req={td.get('coalesced_requests_total')} "
                        f"coal_saved={td.get('coalesced_tokens_saved_total')} cache_hit={td.get('prefix_cache_hits')} "
                        f"sched_p50/p99={td.get('scheduler_step_us', {}).get('p50_us')}/{td.get('scheduler_step_us', {}).get('p99_us')}us"
                    )
                elif eng == "vLLM":
                    q = next((v for k, v in td.items() if "prefix_cache_queries_total" in k), 0)
                    h = next((v for k, v in td.items() if "prefix_cache_hits_total" in k and "external" not in k), 0)
                    extra = f"in_tok={ptoks} cache_hits/queries={h}/{q}"
                else:
                    hr = next((v for k, v in td.items() if "cache_hit_rate" in k), 0)
                    extra = f"in_tok={ptoks} delta_hit_rate={hr:.3f}"
                print(
                    f"  {eng:12s} | ok={r['ok']}/{r['requests']} | wall={r['wall_ms']:8.1f}ms | "
                    f"in={in_tps:7.1f}tok/s out={r['output_chunks_per_s']:6.1f}tok/s | "
                    f"TTFT p50/p95/p99={r['ttft_ms']['p50']:7.1f}/{r['ttft_ms']['p95']:7.1f}/{r['ttft_ms']['p99']:7.1f}ms | "
                    f"TPOT p50/p95/p99={r['tpot_ms']['p50']:6.1f}/{r['tpot_ms']['p95']:6.1f}/{r['tpot_ms']['p99']:6.1f}ms | "
                    f"E2E p50/p99={r['e2e_ms']['p50']:7.1f}/{r['e2e_ms']['p99']:7.1f}ms | "
                    f"GPU={gpu.get('gpu_util_mean_pct')}/{gpu.get('gpu_util_peak_pct')}% {gpu.get('vram_used_peak_mib')}MiB {gpu.get('power_mean_w')}W | {extra}"
                )

    print_header("4. CUMULATIVE /METRICS SNAPSHOTS FOR vLLM & SGLang & agent-infer /v1/stats")
    for fn in ("metrics_vllm_8b.txt", "metrics_vllm_06b.txt"):
        print(f"  {fn}: {extract_vllm_cache_summary(fn)}")
    for fn in ("metrics_sglang_8b.txt", "metrics_sglang_06b.txt"):
        print(f"  {fn}: {extract_sglang_cache_summary(fn)}")

    print_header("5. AGENT-INFER QWEN3-8B ABLATION STUDY")
    abl_files = [
        ("full (baseline)", "agent_infer_qwen3_8b_full.json"),
        ("no_coalescing", "agent_infer_qwen3_8b_abl_no_coalescing.json"),
        ("no_radix (+no_coal)", "agent_infer_qwen3_8b_abl_no_radix.json"),
        ("chunk_disabled", "agent_infer_qwen3_8b_abl_chunk_disabled.json"),
        ("chunk_fixed_equal", "agent_infer_qwen3_8b_abl_chunk_fixed.json"),
        ("no_critical_path", "agent_infer_qwen3_8b_abl_no_cp.json"),
    ]
    abl_data = [(lbl, read_json(fn)["workloads"]) for lbl, fn in abl_files]
    for w in ("shared_prefix_burst_c16", "mixed_prefill_decode", "sequential_agent_dag"):
        print(f"\nAblation Workload: {w}")
        for lbl, wd in abl_data:
            r = wd[w]
            td = r["telemetry_delta"]
            print(
                f"  {lbl:20s} | wall={r['wall_ms']:8.1f}ms | out={r['output_chunks_per_s']:5.1f}tok/s | "
                f"TTFT p50/p99={r['ttft_ms']['p50']:7.1f}/{r['ttft_ms']['p99']:7.1f}ms | "
                f"TPOT p50/p99={r['tpot_ms']['p50']:6.1f}/{r['tpot_ms']['p99']:6.1f}ms | "
                f"comp={td.get('prefill_tokens_computed_total')} red={td.get('redundant_prefill_tokens_total')} "
                f"coal_req={td.get('coalesced_requests_total')} coal_saved={td.get('coalesced_tokens_saved_total')} "
                f"hit={td.get('prefix_cache_hits')} reused={td.get('prefix_cached_tokens_reused')} "
                f"sched_p50={td.get('scheduler_step_us', {}).get('p50_us')}us"
            )


if __name__ == "__main__":
    main()
