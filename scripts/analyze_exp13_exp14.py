#!/usr/bin/env python3
"""Exact statistical extraction & comparison script for EXP-13 and EXP-14 on NVIDIA A40."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
R10 = ROOT / "results" / "runpod_a40" / "results"
R12 = ROOT / "results" / "runpod_a40_exp12"
R13 = ROOT / "results" / "runpod_a40_exp13"
R14 = ROOT / "results" / "runpod_a40_exp14"


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_nsys_sections(path: Path) -> Dict[str, List[Dict[str, str]]]:
    """Parse CUDA API, GPU Kernel, MemOps Time, and MemOps Size tables from nsys stats text."""
    text = path.read_text(encoding="utf-8")
    sections: Dict[str, List[Dict[str, str]]] = {
        "cuda_api_sum": [],
        "cuda_gpu_kern_sum": [],
        "cuda_gpu_mem_time_sum": [],
        "cuda_gpu_mem_size_sum": [],
    }
    cur: Optional[str] = None
    in_rows = False
    for raw in text.splitlines():
        line = raw.rstrip()
        if "cuda_api_sum" in line and "**" in line:
            cur, in_rows = "cuda_api_sum", False
            continue
        if "cuda_gpu_kern_sum" in line and "**" in line:
            cur, in_rows = "cuda_gpu_kern_sum", False
            continue
        if "cuda_gpu_mem_time_sum" in line and "**" in line:
            cur, in_rows = "cuda_gpu_mem_time_sum", False
            continue
        if "cuda_gpu_mem_size_sum" in line and "**" in line:
            cur, in_rows = "cuda_gpu_mem_size_sum", False
            continue
        if cur is None:
            continue
        if line.strip().startswith("--------"):
            in_rows = True
            continue
        if not line.strip():
            in_rows = False
            continue
        if not in_rows:
            continue

        if cur in ("cuda_api_sum", "cuda_gpu_kern_sum"):
            m = re.match(
                r"^\s*([0-9.]+)\s+([0-9]+)\s+([0-9]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(.+?)\s*$",
                line,
            )
            if m:
                sections[cur].append(
                    {
                        "pct": float(m.group(1)),
                        "total_ns": int(m.group(2)),
                        "calls": int(m.group(3)),
                        "avg_ns": float(m.group(4)),
                        "med_ns": float(m.group(5)),
                        "max_ns": float(m.group(7)),
                        "name": m.group(9).strip(),
                    }
                )
        elif cur == "cuda_gpu_mem_time_sum":
            m = re.match(
                r"^\s*([0-9.]+)\s+([0-9]+)\s+([0-9]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\[.+?\])\s*$",
                line,
            )
            if m:
                sections[cur].append(
                    {
                        "pct": float(m.group(1)),
                        "total_ns": int(m.group(2)),
                        "count": int(m.group(3)),
                        "avg_ns": float(m.group(4)),
                        "name": m.group(9).strip(),
                    }
                )
        elif cur == "cuda_gpu_mem_size_sum":
            m = re.match(
                r"^\s*([0-9.]+)\s+([0-9]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\[.+?\])\s*$",
                line,
            )
            if m:
                sections[cur].append(
                    {
                        "total_mb": float(m.group(1)),
                        "count": int(m.group(2)),
                        "avg_mb": float(m.group(3)),
                        "max_mb": float(m.group(6)),
                        "name": m.group(8).strip(),
                    }
                )
    return sections


def get_api_entry(rows: List[Dict[str, Any]], name: str) -> Tuple[int, float]:
    for r in rows:
        if r["name"] == name:
            return r["calls"], r["total_ns"] / 1e6
    return 0, 0.0


def get_kern_match(rows: List[Dict[str, Any]], pat: str) -> Tuple[int, float, float]:
    calls = 0
    ns = 0
    pct = 0.0
    for r in rows:
        if pat in r["name"]:
            calls += r["calls"]
            ns += r["total_ns"]
            pct += r["pct"]
    return calls, ns / 1e6, pct


def fmt_w(w: Dict[str, Any]) -> Dict[str, Any]:
    td = w.get("telemetry_delta") or {}
    sched = td.get("scheduler_step_us") or {}
    return {
        "ok": w.get("ok"),
        "reqs": w.get("requests") if isinstance(w.get("requests"), int) else len(w.get("requests", [])),
        "wall_ms": w.get("wall_ms", 0.0),
        "tok_s": w.get("output_chunks_per_s", 0.0),
        "ttft_p50": w.get("ttft_ms", {}).get("p50", 0.0),
        "ttft_p95": w.get("ttft_ms", {}).get("p95", 0.0),
        "ttft_p99": w.get("ttft_ms", {}).get("p99", 0.0),
        "tpot_p50": w.get("tpot_ms", {}).get("p50", 0.0),
        "tpot_p95": w.get("tpot_ms", {}).get("p95", 0.0),
        "tpot_p99": w.get("tpot_ms", {}).get("p99", 0.0),
        "e2e_p50": w.get("e2e_ms", {}).get("p50", 0.0),
        "e2e_p99": w.get("e2e_ms", {}).get("p99", 0.0),
        "vram_peak_mib": (w.get("gpu_smi") or {}).get("vram_used_peak_mib", 0.0),
        "gpu_util_mean": (w.get("gpu_smi") or {}).get("gpu_util_mean_pct", 0.0),
        "sched_p50_us": sched.get("p50_us", 0),
        "sched_p99_us": sched.get("p99_us", 0),
        "prompt_toks": td.get("prompt_tokens_total", 0),
        "computed_toks": td.get("prefill_tokens_computed_total", 0),
        "reused_toks": td.get("prefix_cached_tokens_reused", 0),
        "avoided_toks": td.get("coalesced_tokens_avoided_total", 0),
        "redundant_toks": td.get("redundant_prefill_tokens_total", 0),
    }


def main() -> None:
    print("=" * 96)
    print("1. NSIGHT SYSTEMS BEFORE (EXP-12 Baseline C=1,16,32) VS AFTER (Stage 4 C=1,16,32,64)")
    print("=" * 96)
    base_nsys = parse_nsys_sections(R13 / "nsys_baseline_stats.txt")
    opt_nsys = parse_nsys_sections(R14 / "nsys_optimized_stats.txt")

    base_total_kern_ms = sum(r["total_ns"] for r in base_nsys["cuda_gpu_kern_sum"]) / 1e6
    opt_total_kern_ms = sum(r["total_ns"] for r in opt_nsys["cuda_gpu_kern_sum"]) / 1e6
    base_total_api_ms = sum(r["total_ns"] for r in base_nsys["cuda_api_sum"]) / 1e6
    opt_total_api_ms = sum(r["total_ns"] for r in opt_nsys["cuda_api_sum"]) / 1e6

    print(f"Total CUDA API time: baseline={base_total_api_ms:.1f} ms vs opt={opt_total_api_ms:.1f} ms")
    print(f"Total GPU kernel time: baseline={base_total_kern_ms:.1f} ms vs opt={opt_total_kern_ms:.1f} ms")
    print("\n--- CUDA API Calls Comparison ---")
    for api_name in [
        "cuLaunchKernel",
        "cudaLaunchKernel",
        "cudaGraphLaunch_v10000",
        "cudaGraphInstantiate_v12000",
        "cuEventCreate",
        "cuEventDestroy_v2",
        "cuMemAllocAsync",
        "cuMemFreeAsync",
        "cuMemcpyHtoDAsync_v2",
        "cuMemcpyDtoHAsync_v2",
        "cudaMemcpyAsync",
        "cudaDeviceSynchronize",
        "cudaStreamSynchronize",
    ]:
        bc, bms = get_api_entry(base_nsys["cuda_api_sum"], api_name)
        oc, oms = get_api_entry(opt_nsys["cuda_api_sum"], api_name)
        print(f"  {api_name:28s} | Base: {bc:9d} calls ({bms:8.1f} ms) | Opt: {oc:9d} calls ({oms:8.1f} ms)")

    print("\n--- GPU Memory Transfers ---")
    for row in base_nsys["cuda_gpu_mem_size_sum"]:
        opt_match = [r for r in opt_nsys["cuda_gpu_mem_size_sum"] if r["name"] == row["name"]]
        oc, omb = (opt_match[0]["count"], opt_match[0]["total_mb"]) if opt_match else (0, 0.0)
        b_time = [r for r in base_nsys["cuda_gpu_mem_time_sum"] if r["name"] == row["name"]][0]["total_ns"] / 1e6
        o_time_l = [r for r in opt_nsys["cuda_gpu_mem_time_sum"] if r["name"] == row["name"]]
        o_time = o_time_l[0]["total_ns"] / 1e6 if o_time_l else 0.0
        print(
            f"  {row['name']:30s} | Base: {row['count']:7d} ops, {row['total_mb']:10.3f} MB ({b_time:7.1f} ms) | "
            f"Opt: {oc:7d} ops, {omb:10.3f} MB ({o_time:7.1f} ms)"
        )

    print("\n--- Key Kernel Families ---")
    for label, pat in [
        ("copy2d_bf16", "copy2d_bf16"),
        ("ucopy_bf16", "ucopy_bf16"),
        ("is_u32_bf16", "is_u32_bf16"),
        ("cutlass/ampere GEMM", "gemm"),
        ("softmax_bf16", "softmax_bf16"),
        ("rope_bf16 (Candle)", "rope_bf16"),
        ("usilu_bf16 (Candle)", "usilu_bf16"),
        ("paged_decode_splitk_kernel", "paged_decode_splitk_kernel"),
        ("paged_decode_reduce_kernel", "paged_decode_reduce_kernel"),
        ("paged_prefill_varlen_kernel", "paged_prefill_varlen_kernel"),
        ("batched_rope_and_kv_write", "batched_rope_and_kv_write"),
        ("silu_and_mul_kernel", "silu_and_mul_kernel"),
        ("batched_argmax_kernel", "batched_argmax_kernel"),
    ]:
        bc, bms, bpct = get_kern_match(base_nsys["cuda_gpu_kern_sum"], pat)
        oc, oms, opct = get_kern_match(opt_nsys["cuda_gpu_kern_sum"], pat)
        print(
            f"  {label:30s} | Base: {bc:8d} calls, {bms:7.1f} ms ({bpct:5.1f}%) | "
            f"Opt: {oc:8d} calls, {oms:7.1f} ms ({opct:5.1f}%)"
        )

    e12_8b = load_json(R12 / "agent_infer_qwen3_8b_full.json")["workloads"]
    e13_s1_8b = load_json(R13 / "exp13_8b_stage1_fused_proj.json")["workloads"]
    e13_s1_corr = load_json(R13 / "exp13_8b_stage1_correctness.json")["workloads"]
    e13_s3_8b = load_json(R13 / "exp13_8b_stage3_batched_paged.json")["workloads"]
    e14_s4_8b = load_json(R14 / "exp14_8b_cuda_graphs_full.json")["workloads"]
    vllm_8b = load_json(R10 / "vllm_qwen3_8b.json")["workloads"]
    sgl_8b = load_json(R10 / "sglang_qwen3_8b.json")["workloads"]

    e12_06b = load_json(R12 / "agent_infer_qwen3_0.6b_full.json")["workloads"]
    e13_s3_06b = load_json(R13 / "exp13_06b_stage3_batched_paged.json")["workloads"]
    e14_s4_06b = load_json(R14 / "exp14_06b_cuda_graphs_full.json")["workloads"]
    vllm_06b = load_json(R10 / "vllm_qwen3_0.6b.json")["workloads"]
    sgl_06b = load_json(R10 / "sglang_qwen3_0.6b.json")["workloads"]

    print("\n" + "=" * 96)
    print("2. QWEN3-8B STAGE ABLATIONS (EXP-12 -> Stage 1 -> Stage 3 -> Stage 4) vs vLLM & SGLang")
    print("=" * 96)
    workloads_8b = [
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
    for wname in workloads_8b:
        w12 = fmt_w(e12_8b[wname])
        w_s1 = fmt_w(e13_s1_8b[wname]) if wname in e13_s1_8b else None
        w_s3 = fmt_w(e13_s3_8b[wname])
        w_s4 = fmt_w(e14_s4_8b[wname])
        wv = fmt_w(vllm_8b[wname])
        ws = fmt_w(sgl_8b[wname])
        sp_vs_12 = w12["wall_ms"] / w_s4["wall_ms"]
        tp_vs_12 = w_s4["tok_s"] / w12["tok_s"]
        gap_v = w_s4["wall_ms"] / wv["wall_ms"]
        gap_s = w_s4["wall_ms"] / ws["wall_ms"]
        s1_str = f"S1={w_s1['tok_s']:6.1f}t/s ({w_s1['wall_ms']:7.1f}ms)" if w_s1 else "S1=N/A"
        print(
            f"{wname:25s} | EXP12={w12['tok_s']:6.1f} ({w12['wall_ms']:7.1f}ms, tpot={w12['tpot_p50']:6.1f}) | "
            f"{s1_str} | S3={w_s3['tok_s']:6.1f} ({w_s3['wall_ms']:7.1f}ms, tpot={w_s3['tpot_p50']:5.1f}) | "
            f"S4={w_s4['tok_s']:6.1f} ({w_s4['wall_ms']:7.1f}ms, ttft={w_s4['ttft_p50']:6.1f}/{w_s4['ttft_p99']:6.1f}, tpot={w_s4['tpot_p50']:5.1f}/{w_s4['tpot_p99']:5.1f}, sched={w_s4['sched_p50_us']}us) | "
            f"vLLM={wv['tok_s']:6.1f} ({wv['wall_ms']:6.1f}ms) | SGL={ws['tok_s']:6.1f} ({ws['wall_ms']:6.1f}ms) | "
            f"S4/E12={sp_vs_12:.2f}x wall ({tp_vs_12:.2f}x tok/s), S4/vLLM={gap_v:.2f}x, S4/SGL={gap_s:.2f}x"
        )

    print("\n" + "=" * 96)
    print("3. QWEN3-0.6B STAGE 3 & STAGE 4 vs EXP-12 vs vLLM & SGLang")
    print("=" * 96)
    for wname in workloads_8b:
        w12 = fmt_w(e12_06b[wname])
        w_s3 = fmt_w(e13_s3_06b[wname])
        w_s4 = fmt_w(e14_s4_06b[wname])
        wv = fmt_w(vllm_06b[wname])
        ws = fmt_w(sgl_06b[wname])
        sp_vs_12 = w12["wall_ms"] / w_s4["wall_ms"]
        tp_vs_12 = w_s4["tok_s"] / w12["tok_s"]
        gap_v = w_s4["wall_ms"] / wv["wall_ms"]
        gap_s = w_s4["wall_ms"] / ws["wall_ms"]
        print(
            f"{wname:25s} | EXP12={w12['tok_s']:6.1f} ({w12['wall_ms']:7.1f}ms, tpot={w12['tpot_p50']:5.1f}) | "
            f"S3={w_s3['tok_s']:7.1f} ({w_s3['wall_ms']:6.1f}ms, tpot={w_s3['tpot_p50']:4.1f}) | "
            f"S4={w_s4['tok_s']:7.1f} ({w_s4['wall_ms']:6.1f}ms, ttft={w_s4['ttft_p50']:5.1f}/{w_s4['ttft_p99']:5.1f}, tpot={w_s4['tpot_p50']:4.1f}/{w_s4['tpot_p99']:4.1f}, sched={w_s4['sched_p50_us']}us) | "
            f"vLLM={wv['tok_s']:7.1f} ({wv['wall_ms']:6.1f}ms) | SGL={ws['tok_s']:7.1f} ({ws['wall_ms']:6.1f}ms) | "
            f"S4/E12={sp_vs_12:.2f}x wall ({tp_vs_12:.2f}x tok/s), S4/vLLM={gap_v:.2f}x, S4/SGL={gap_s:.2f}x"
        )

    print("\n" + "=" * 96)
    print("4. SERVER /v1/stats SNAPSHOTS & CORRECTNESS VERIFICATION")
    print("=" * 96)
    for tag, p in [
        ("8B Stage 1", R13 / "stats_8b_stage1.json"),
        ("8B Stage 3", R13 / "stats_8b_stage3.json"),
        ("8B Stage 4", R14 / "stats_8b_stage4.json"),
        ("0.6B Stage 3", R13 / "stats_06b_stage3.json"),
        ("0.6B Stage 4", R14 / "stats_06b_stage4.json"),
    ]:
        st = load_json(p)
        m = st["metrics"]
        print(
            f"  {tag:14s} | backend={st['backend']['name']} cuda_graphs={st['backend']['supports_cuda_graphs']} | "
            f"prompt_toks={m['prompt_tokens_total']} computed={m['prefill_tokens_computed_total']} "
            f"reused={m['prefix_cached_tokens_reused']} redundant={m['redundant_prefill_tokens_total']} "
            f"sched_p50={m['scheduler_step_us']['p50_us']}us sched_p99={m['scheduler_step_us']['p99_us']}us"
        )

    print("\n--- Correctness Exact String Comparison ---")
    for sz, d_e12, d_s3, d_s4, d_v, d_s, opt_s1 in [
        ("Qwen3-8B", e12_8b, e13_s3_8b, e14_s4_8b, vllm_8b, sgl_8b, e13_s1_corr),
        ("Qwen3-0.6B", e12_06b, e13_s3_06b, e14_s4_06b, vllm_06b, sgl_06b, None),
    ]:
        print(f"\n[{sz}]")
        c12 = {x["label"]: x["text"] for x in d_e12["correctness"]}
        cs3 = {x["label"]: x["text"] for x in d_s3["correctness"]}
        cs4 = {x["label"]: x["text"] for x in d_s4["correctness"]}
        cv = {x["label"]: x["text"] for x in d_v["correctness"]}
        cs = {x["label"]: x["text"] for x in d_s["correctness"]}
        cs1 = {x["label"]: x["text"] for x in opt_s1["correctness"]} if opt_s1 else {}
        for lbl in c12:
            exact_s3_s4 = cs3[lbl] == cs4[lbl]
            exact_s3_12 = cs3[lbl] == c12[lbl]
            prefix16_v = cs4[lbl][:40] == cv[lbl][:40]
            print(
                f"  {lbl:12s} | S3==S4:{exact_s3_s4} | S3==EXP12:{exact_s3_12} | "
                f"S1?={cs1.get(lbl, '') == cs4[lbl] if cs1 else 'N/A'} | S4[:40]==vLLM:{prefix16_v}"
            )
            if not exact_s3_12:
                print(f"    EXP12: {c12[lbl][:90]!r}")
                print(f"    S4   : {cs4[lbl][:90]!r}")


if __name__ == "__main__":
    main()
