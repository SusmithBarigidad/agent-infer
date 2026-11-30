#!/usr/bin/env python3
"""Statistical analysis, CI verification, and SVG Pareto curve generator for EXP-18 (Equal 16k KV)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results" / "runpod_a40_exp18"
PARETO_DIR = RES_DIR / "pareto"

CONFIGS: List[Tuple[str, str, str]] = [
    ("exp18_8b_16k_vllm_fcfs", "vLLM FCFS (16k KV)", "#64748b"),
    ("exp18_8b_16k_vllm_priority", "vLLM Priority (16k KV)", "#8b5cf6"),
    ("exp18_8b_16k_acaas_v2_nottl", "ACAAS v2 -NoTTL (16k KV)", "#0ea5e9"),
    ("exp18_8b_16k_acaas_v2_kvttl", "ACAAS v2 +KV_TTL (16k KV)", "#10b981"),
    ("exp18_8b_16k_sglang", "SGLang 0.5.9 (16k KV)", "#ef4444"),
]


def load_data() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    datas: Dict[str, Dict[str, Any]] = {}
    stats: Dict[str, Dict[str, Any]] = {}
    for key, _, _ in CONFIGS:
        p = RES_DIR / f"{key}.json"
        if p.exists():
            datas[key] = json.loads(p.read_text(encoding="utf-8"))
        sp = RES_DIR / f"{key}.acaas_stats.json"
        if sp.exists():
            stats[key] = json.loads(sp.read_text(encoding="utf-8"))
    return datas, stats


def _svg_header(w: int, h: int, title: str, subtitle: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">\n'
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>\n'
        f'<text x="24" y="30" font-size="16" font-weight="700" fill="#0f172a">{title}</text>\n'
        f'<text x="24" y="48" font-size="11" fill="#475569">{subtitle}</text>\n'
    )


def generate_equal_16k_pareto(datas: Dict[str, Dict[str, Any]]) -> None:
    PARETO_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for key, label, color in CONFIGS:
        if key not in datas:
            continue
        for lam_str, lam_val in (("lambda_2.0", 2.0), ("lambda_3.5", 3.5)):
            w = datas[key]["workloads"]["poisson_pareto"][lam_str]
            ic = w["by_class"]["interactive"]
            bc = w["by_class"]["background"]
            rows.append(
                {
                    "config": key,
                    "label": label,
                    "color": color,
                    "lambda": lam_val,
                    "out_tok_s": w["rep_ci"]["out_tok_s"]["mean"],
                    "out_tok_s_ci95": w["rep_ci"]["out_tok_s"]["ci95"],
                    "int_tpot_p95_ms": w["rep_ci"]["interactive_tpot_p95_ms"]["mean"],
                    "int_tpot_p95_ci95": w["rep_ci"]["interactive_tpot_p95_ms"]["ci95"],
                    "int_ttft_p50_ms": ic["ttft_ms"]["p50"],
                    "int_ttft_p95_ms": ic["ttft_ms"]["p95"],
                    "bg_e2e_p50_ms": bc["e2e_ms"]["p50"],
                    "strict_goodput_req_s": w["rep_ci"]["strict_goodput_req_s"]["mean"],
                    "strict_goodput_ci95": w["rep_ci"]["strict_goodput_req_s"]["ci95"],
                    "strict_pct": w["slo_tiers"]["strict"]["overall"]["attainment_pct"],
                    "standard_goodput_req_s": w["rep_ci"]["standard_goodput_req_s"]["mean"],
                    "standard_goodput_ci95": w["rep_ci"]["standard_goodput_req_s"]["ci95"],
                    "standard_pct": w["slo_tiers"]["standard"]["overall"]["attainment_pct"],
                }
            )

    csv_path = PARETO_DIR / "equal_16k_poisson_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[k for k in rows[0].keys() if k != "color"])
        writer.writeheader()
        for r in rows:
            writer.writerow({k: v for k, v in r.items() if k != "color"})

    # Scatter SVG for lambda=3.5 under equal 16,384 KV tokens
    sub = [r for r in rows if r["lambda"] == 3.5]
    w, h = 760, 420
    pl, pr, pt, pb = 72, 230, 70, 56
    pw, ph = w - pl - pr, h - pt - pb
    xmin, xmax = 75.0, 105.0
    ymin, ymax = 35.0, 145.0

    def sx(x: float) -> float:
        x_c = max(xmin, min(xmax, x))
        return pl + (x_c - xmin) / (xmax - xmin) * pw

    def sy(y: float) -> float:
        y_c = max(ymin, min(ymax, y))
        return pt + ph - (y_c - ymin) / (ymax - ymin) * ph

    svg = [
        _svg_header(
            w,
            h,
            "EXP-18 Equal-16k KV Trade-off (Qwen3-8B, lambda=3.5 req/s, 3 Reps)",
            "All engines pinned identically to 16,384 KV tokens on NVIDIA A40",
        )
    ]
    y45 = sy(45.0)
    svg.append(f'<line x1="{pl}" y1="{y45:.1f}" x2="{pl+pw}" y2="{y45:.1f}" stroke="#10b981" stroke-dasharray="5,4" stroke-width="1.5"/>')
    svg.append(f'<text x="{pl+6}" y="{y45-6:.1f}" font-size="10" fill="#047857">Strict TPOT SLO = 45 ms</text>')
    svg.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{pl}" y1="{pt+ph}" x2="{pl+pw}" y2="{pt+ph}" stroke="#94a3b8"/>')
    for xv in (80, 85, 90, 95, 100):
        xp = sx(xv)
        svg.append(f'<text x="{xp:.1f}" y="{pt+ph+16}" text-anchor="middle" font-size="10" fill="#64748b">{xv}</text>')
    for yv in (40, 60, 80, 100, 120, 140):
        yp = sy(yv)
        svg.append(f'<line x1="{pl}" y1="{yp:.1f}" x2="{pl+pw}" y2="{yp:.1f}" stroke="#f1f5f9"/>')
        svg.append(f'<text x="{pl-8}" y="{yp+4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{yv}</text>')
    svg.append(f'<text x="{pl+pw/2:.1f}" y="{h-14}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Aggregate Output Throughput (tok/s)</text>')
    svg.append(f'<text x="20" y="{pt+ph/2:.1f}" transform="rotate(-90 20 {pt+ph/2:.1f})" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Interactive TPOT P95 (ms)</text>')

    for idx, r in enumerate(sub):
        cx, cy = sx(r["out_tok_s"]), sy(r["int_tpot_p95_ms"])
        svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="{r["color"]}" stroke="#ffffff" stroke-width="1.5"/>')
        ly = pt + 16 + idx * 28
        lx = pl + pw + 18
        svg.append(f'<circle cx="{lx}" cy="{ly-3}" r="5" fill="{r["color"]}"/>')
        svg.append(f'<text x="{lx+12}" y="{ly}" font-size="10.5" fill="#1e293b">{r["label"]} ({r["int_tpot_p95_ms"]:.1f}ms)</text>')
    svg.append("</svg>\n")
    (PARETO_DIR / "equal_16k_tpot_vs_throughput.svg").write_text("".join(svg), encoding="utf-8")


def generate_workload_csv(datas: Dict[str, Dict[str, Any]]) -> None:
    rows = []
    for key, label, _ in CONFIGS:
        if key not in datas:
            continue
        w = datas[key]["workloads"]
        dag = w["asymmetric_dag_contention"]
        tp = w["tool_pause_tight_kv"]
        sw = w["live_swebench_agent_exec"]
        las = sw["live_agent_summary"]
        rows.append(
            {
                "config": key,
                "label": label,
                "dag_wct_p50_ms": dag["wct_rep_ci"]["p50"]["mean"],
                "dag_wct_p50_ci95": dag["wct_rep_ci"]["p50"]["ci95"],
                "dag_wct_p95_ms": dag["wct_rep_ci"]["p95"]["mean"],
                "dag_std_goodput_req_s": dag["rep_ci"]["standard_goodput_req_s"]["mean"],
                "dag_apc_hit_pct": dag["engine_metrics"].get("prefix_hit_rate_pct", 0.0),
                "tool_followup_ttft_p50_ms": tp["followup_rep_ci"]["p50"]["mean"],
                "tool_followup_ttft_p50_ci95": tp["followup_rep_ci"]["p50"]["ci95"],
                "tool_followup_ttft_p95_ms": tp["followup_rep_ci"]["p95"]["mean"],
                "tool_apc_hit_pct": tp["engine_metrics"].get("prefix_hit_rate_pct", 0.0),
                "tool_agent_tpot_p95_ms": tp["by_class"]["agent"]["tpot_ms"]["p95"],
                "swebench_valid": las["workflows_valid"],
                "swebench_total": las["workflows_total"],
                "swebench_gpu_s_per_wf": las["gpu_seconds_per_successful_workflow"],
                "swebench_cost_per_1k_usd": las["cost_usd_per_1000_workflows_a40"],
                "swebench_wct_p50_ms": las["wct_ms"]["p50"],
            }
        )
    csv_path = PARETO_DIR / "equal_16k_agent_workloads.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    datas, stats = load_data()
    generate_equal_16k_pareto(datas)
    generate_workload_csv(datas)

    base_p = datas["exp18_8b_16k_vllm_fcfs"]["workloads"]["correctness_parity"]
    print("=== GREEDY TOKEN PARITY (temp=0.0, 5 prompts vs vLLM FCFS 16k) ===")
    for key, label, _ in CONFIGS:
        cur = datas[key]["workloads"]["correctness_parity"]
        exact = sum(1 for a, b in zip(base_p, cur) if a["text"] == b["text"])
        p40 = sum(1 for a, b in zip(base_p, cur) if a["text"][:40] == b["text"][:40])
        print(f"  {label:28s}: {exact}/5 exact, {p40}/5 40-char match")

    for lam in ("lambda_2.0", "lambda_3.5"):
        print(f"\n=== EQUAL-16K KV POISSON-PARETO ({lam}, 3 Reps, +/-95% CI) ===")
        for key, label, _ in CONFIGS:
            w = datas[key]["workloads"]["poisson_pareto"][lam]
            sr = w["rep_ci"]["strict_goodput_req_s"]
            st = w["rep_ci"]["standard_goodput_req_s"]
            tp = w["rep_ci"]["interactive_tpot_p95_ms"]
            ic = w["by_class"]["interactive"]
            bc = w["by_class"]["background"]
            preempts = sum(r.get("engine_metrics", {}).get("preemptions", 0.0) for r in w.get("rep_summaries", []))
            apc_vals = [r.get("engine_metrics", {}).get("prefix_hit_rate_pct", 0.0) for r in w.get("rep_summaries", [])]
            apc_mean = sum(apc_vals) / max(len(apc_vals), 1)
            print(
                f"  {label:28s} | str_gp={sr['mean']:.3f}±{sr['ci95']:.3f} ({w['slo_tiers']['strict']['overall']['attainment_pct']:5.1f}%) "
                f"| std_gp={st['mean']:.3f}±{st['ci95']:.3f} ({w['slo_tiers']['standard']['overall']['attainment_pct']:5.1f}%) "
                f"| int_tpot95={tp['mean']:5.1f}±{tp['ci95']:4.1f}ms | int_ttft50={ic['ttft_ms']['p50']:5.1f}ms "
                f"| bg_e2e50={bc['e2e_ms']['p50']:6.1f}ms | tps={w['rep_ci']['out_tok_s']['mean']:5.1f} "
                f"| apc={apc_mean:5.1f}% | preempts={preempts:.0f}"
            )

    print("\n=== DAG, TOOL-PAUSE (TIGHT 16K KV), AND SWEBENCH WORKLOADS ===")
    for key, label, _ in CONFIGS:
        w = datas[key]["workloads"]
        dag = w["asymmetric_dag_contention"]
        tp = w["tool_pause_tight_kv"]
        sw = w["live_swebench_agent_exec"]
        las = sw["live_agent_summary"]
        print(
            f"  {label:28s} | dag_wct50={dag['wct_rep_ci']['p50']['mean']:6.1f}±{dag['wct_rep_ci']['p50']['ci95']:5.1f}ms "
            f"| tool_ttft50={tp['followup_rep_ci']['p50']['mean']:6.1f}±{tp['followup_rep_ci']['p50']['ci95']:5.1f}ms "
            f"| tool_apc={tp['engine_metrics'].get('prefix_hit_rate_pct', 0.0):5.2f}% "
            f"| tool_tpot95={tp['by_class']['agent']['tpot_ms']['p95']:5.1f}ms "
            f"| swe={las['workflows_valid']}/{las['workflows_total']} ({las['gpu_seconds_per_successful_workflow']:.3f} GPU-s/wf, wct50={las['wct_ms']['p50']:.1f}ms)"
        )

    print("\n=== INTERNAL ACAAS v2 TELEMETRY ===")
    for key, label, _ in CONFIGS:
        if key in stats:
            s = stats[key]["acaas_stats"]
            print(
                f"  {label:28s} | caps={s['tpot_budget_caps_total']:4d} | defers={s['deferred_decisions_total']:3d} "
                f"| starv={s['starvation_promotions_total']:4d} | kv_tag={s['kv_ttl_blocks_tagged_total']} "
                f"| kv_defer={s['kv_ttl_evictions_deferred_total']} | scale={stats[key]['calibration_scale']:.3f}"
            )


if __name__ == "__main__":
    main()
