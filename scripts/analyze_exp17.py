#!/usr/bin/env python3
"""Statistical analysis, CI verification, and SVG Pareto curve generator for EXP-17."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results" / "runpod_a40_exp17"
PARETO_DIR = RES_DIR / "pareto"

CONFIGS: List[Tuple[str, str, str]] = [
    ("exp17_8b_vllm_fcfs_2048", "vLLM FCFS (2048)", "#64748b"),
    ("exp17_8b_vllm_tuned_512", "vLLM Tuned (512)", "#0ea5e9"),
    ("exp17_8b_vllm_native_priority", "vLLM Priority (2048)", "#8b5cf6"),
    ("exp17_8b_vllm_static_admission", "Static Adm (Proxy FIFO)", "#f59e0b"),
    ("exp17_8b_vllm_acaas_gateway", "Rust ACAAS Gateway", "#d97706"),
    ("exp17_8b_sglang_tightkv", "SGLang 0.5.9 (16k KV)", "#ef4444"),
    ("exp17_8b_acaas_full", "ACAAS Full (Internal)", "#10b981"),
    ("exp17_8b_acaas_no_agent_meta", "ACAAS No-AgentMeta", "#14b8a6"),
    ("exp17_8b_acaas_no_tpot_cap", "ACAAS No-TpotCap", "#ec4899"),
    ("exp17_8b_acaas_no_kv_ttl", "ACAAS No-KvTtl", "#3b82f6"),
    ("exp17_8b_acaas_coalesce_on", "ACAAS +Coalesce", "#6366f1"),
    ("exp17_8b_acaas_no_starvation", "ACAAS No-Starvation", "#84cc16"),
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


def generate_tpot_vs_throughput_pareto(datas: Dict[str, Dict[str, Any]]) -> None:
    PARETO_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for key, label, color in CONFIGS:
        if key not in datas:
            continue
        w = datas[key]["workloads"]["poisson_pareto"]["lambda_3.5"]
        ic = w["by_class"]["interactive"]
        bc = w["by_class"]["background"]
        rows.append(
            {
                "config": key,
                "label": label,
                "color": color,
                "out_tok_s": w["rep_ci"]["out_tok_s"]["mean"],
                "out_tok_s_ci95": w["rep_ci"]["out_tok_s"]["ci95"],
                "int_tpot_p95_ms": w["rep_ci"]["interactive_tpot_p95_ms"]["mean"],
                "int_tpot_p95_ci95": w["rep_ci"]["interactive_tpot_p95_ms"]["ci95"],
                "int_ttft_p95_ms": ic["ttft_ms"]["p95"],
                "bg_e2e_p50_ms": bc["e2e_ms"]["p50"],
                "strict_goodput_req_s": w["rep_ci"]["strict_goodput_req_s"]["mean"],
                "strict_goodput_ci95": w["rep_ci"]["strict_goodput_req_s"]["ci95"],
                "standard_goodput_req_s": w["rep_ci"]["standard_goodput_req_s"]["mean"],
            }
        )

    csv_path = PARETO_DIR / "pareto_tpot_vs_throughput.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[k for k in rows[0].keys() if k != "color"])
        writer.writeheader()
        for r in rows:
            writer.writerow({k: v for k, v in r.items() if k != "color"})

    # SVG scatter: X = Output tok/s, Y = Interactive TPOT P95 (lower is better), focus on vLLM/ACAAS cluster + SGLang callout
    w, h = 760, 440
    pl, pr, pt, pb = 72, 220, 70, 56
    pw, ph = w - pl - pr, h - pt - pb
    xmin, xmax = 98.0, 105.0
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
            "EXP-17 Latency-Throughput Trade-off (Qwen3-8B, lambda=3.5 req/s, 3 Reps)",
            "Interactive TPOT P95 (ms, lower is better) vs Aggregate Output Throughput (tok/s)",
        )
    ]
    # Strict TPOT SLO target line = 45 ms
    y45 = sy(45.0)
    svg.append(f'<line x1="{pl}" y1="{y45:.1f}" x2="{pl+pw}" y2="{y45:.1f}" stroke="#10b981" stroke-dasharray="5,4" stroke-width="1.5"/>')
    svg.append(f'<text x="{pl+6}" y="{y45-6:.1f}" font-size="10" fill="#047857">Strict TPOT SLO = 45 ms</text>')
    # Axes
    svg.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{pl}" y1="{pt+ph}" x2="{pl+pw}" y2="{pt+ph}" stroke="#94a3b8"/>')
    for xv in (99, 100, 101, 102, 103, 104):
        xp = sx(xv)
        svg.append(f'<text x="{xp:.1f}" y="{pt+ph+16}" text-anchor="middle" font-size="10" fill="#64748b">{xv}</text>')
    for yv in (40, 60, 80, 100, 120, 140):
        yp = sy(yv)
        svg.append(f'<line x1="{pl}" y1="{yp:.1f}" x2="{pl+pw}" y2="{yp:.1f}" stroke="#f1f5f9"/>')
        svg.append(f'<text x="{pl-8}" y="{yp+4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{yv}</text>')
    svg.append(f'<text x="{pl+pw/2:.1f}" y="{h-14}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Aggregate Output Throughput (tok/s)</text>')
    svg.append(f'<text x="20" y="{pt+ph/2:.1f}" transform="rotate(-90 20 {pt+ph/2:.1f})" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Interactive TPOT P95 (ms)</text>')

    for idx, r in enumerate(rows):
        cx, cy = sx(r["out_tok_s"]), sy(r["int_tpot_p95_ms"])
        svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{r["color"]}" stroke="#ffffff" stroke-width="1.5"/>')
        ly = pt + 12 + idx * 24
        lx = pl + pw + 18
        svg.append(f'<circle cx="{lx}" cy="{ly-3}" r="5" fill="{r["color"]}"/>')
        svg.append(f'<text x="{lx+12}" y="{ly}" font-size="10.5" fill="#1e293b">{r["label"]} ({r["int_tpot_p95_ms"]:.1f}ms)</text>')
    svg.append("</svg>\n")
    (PARETO_DIR / "pareto_tpot_vs_throughput.svg").write_text("".join(svg), encoding="utf-8")


def generate_goodput_vs_lambda(datas: Dict[str, Dict[str, Any]]) -> None:
    rows: List[Dict[str, Any]] = []
    focus_keys = [
        "exp17_8b_vllm_fcfs_2048",
        "exp17_8b_vllm_tuned_512",
        "exp17_8b_vllm_native_priority",
        "exp17_8b_vllm_acaas_gateway",
        "exp17_8b_sglang_tightkv",
        "exp17_8b_acaas_full",
        "exp17_8b_acaas_no_agent_meta",
        "exp17_8b_acaas_no_tpot_cap",
    ]
    label_map = {k: (lbl, col) for k, lbl, col in CONFIGS}
    for key in focus_keys:
        if key not in datas:
            continue
        for lam_str, lam_val in (("lambda_1.0", 1.0), ("lambda_2.0", 2.0), ("lambda_3.5", 3.5)):
            w = datas[key]["workloads"]["poisson_pareto"][lam_str]
            rows.append(
                {
                    "config": key,
                    "label": label_map[key][0],
                    "lambda": lam_val,
                    "strict_goodput_req_s": w["rep_ci"]["strict_goodput_req_s"]["mean"],
                    "strict_goodput_ci95": w["rep_ci"]["strict_goodput_req_s"]["ci95"],
                    "strict_pct": w["slo_tiers"]["strict"]["overall"]["attainment_pct"],
                    "standard_goodput_req_s": w["rep_ci"]["standard_goodput_req_s"]["mean"],
                    "standard_goodput_ci95": w["rep_ci"]["standard_goodput_req_s"]["ci95"],
                    "standard_pct": w["slo_tiers"]["standard"]["overall"]["attainment_pct"],
                    "relaxed_goodput_req_s": w["rep_ci"]["relaxed_goodput_req_s"]["mean"],
                }
            )
    csv_path = PARETO_DIR / "pareto_goodput_vs_lambda.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    w, h = 760, 420
    pl, pr, pt, pb = 68, 220, 70, 56
    pw, ph = w - pl - pr, h - pt - pb
    xmin, xmax = 0.8, 3.7
    ymin, ymax = 1.0, 5.0

    def sx(x: float) -> float:
        return pl + (x - xmin) / (xmax - xmin) * pw

    def sy(y: float) -> float:
        return pt + ph - (y - ymin) / (ymax - ymin) * ph

    svg = [
        _svg_header(
            w,
            h,
            "EXP-17 Strict SLO-Compliant Goodput vs Arrival Rate (Qwen3-8B, 3 Reps)",
            "Strict SLO: Interactive TTFT<=600ms & TPOT<=45ms, Agent<=1000/60ms, BG E2E<=8000ms",
        )
    ]
    svg.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{pl}" y1="{pt+ph}" x2="{pl+pw}" y2="{pt+ph}" stroke="#94a3b8"/>')
    for lv in (1.0, 2.0, 3.5):
        xp = sx(lv)
        svg.append(f'<text x="{xp:.1f}" y="{pt+ph+16}" text-anchor="middle" font-size="10" fill="#64748b">lam={lv}</text>')
    for yv in (1.5, 2.5, 3.5, 4.5):
        yp = sy(yv)
        svg.append(f'<line x1="{pl}" y1="{yp:.1f}" x2="{pl+pw}" y2="{yp:.1f}" stroke="#f1f5f9"/>')
        svg.append(f'<text x="{pl-8}" y="{yp+4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{yv:.1f}</text>')
    svg.append(f'<text x="{pl+pw/2:.1f}" y="{h-14}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Poisson Arrival Rate (req/s)</text>')
    svg.append(f'<text x="20" y="{pt+ph/2:.1f}" transform="rotate(-90 20 {pt+ph/2:.1f})" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Strict SLO Goodput (req/s)</text>')

    for idx, key in enumerate(focus_keys):
        if key not in datas:
            continue
        lbl, col = label_map[key]
        pts = []
        for lam_str, lam_val in (("lambda_1.0", 1.0), ("lambda_2.0", 2.0), ("lambda_3.5", 3.5)):
            g = datas[key]["workloads"]["poisson_pareto"][lam_str]["rep_ci"]["strict_goodput_req_s"]["mean"]
            pts.append((sx(lam_val), sy(g)))
        path_d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        svg.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="2.3"/>')
        for x, y in pts:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}"/>')
        ly = pt + 16 + idx * 28
        lx = pl + pw + 16
        svg.append(f'<line x1="{lx}" y1="{ly-3}" x2="{lx+16}" y2="{ly-3}" stroke="{col}" stroke-width="2.5"/>')
        svg.append(f'<text x="{lx+22}" y="{ly}" font-size="10.5" fill="#1e293b">{lbl}</text>')
    svg.append("</svg>\n")
    (PARETO_DIR / "pareto_goodput_vs_lambda.svg").write_text("".join(svg), encoding="utf-8")


def generate_ablation_attribution(datas: Dict[str, Dict[str, Any]]) -> None:
    abl_keys = [
        ("exp17_8b_vllm_fcfs_2048", "vLLM FCFS (2048)", "#64748b"),
        ("exp17_8b_vllm_native_priority", "vLLM Priority", "#8b5cf6"),
        ("exp17_8b_acaas_full", "ACAAS Full", "#10b981"),
        ("exp17_8b_acaas_no_agent_meta", "- AgentMeta (Priority+SLO)", "#14b8a6"),
        ("exp17_8b_acaas_no_tpot_cap", "- TpotCap", "#ec4899"),
        ("exp17_8b_acaas_no_kv_ttl", "- KvTtl", "#3b82f6"),
        ("exp17_8b_acaas_coalesce_on", "+ Coalesce", "#6366f1"),
        ("exp17_8b_acaas_no_starvation", "- Starvation", "#84cc16"),
    ]
    rows = []
    for key, label, col in abl_keys:
        if key not in datas:
            continue
        w35 = datas[key]["workloads"]["poisson_pareto"]["lambda_3.5"]
        dag = datas[key]["workloads"]["asymmetric_dag_contention"]
        rows.append(
            {
                "config": key,
                "label": label,
                "color": col,
                "lam35_strict_goodput": w35["rep_ci"]["strict_goodput_req_s"]["mean"],
                "lam35_strict_ci95": w35["rep_ci"]["strict_goodput_req_s"]["ci95"],
                "lam35_int_tpot95_ms": w35["rep_ci"]["interactive_tpot_p95_ms"]["mean"],
                "dag_wct_p50_ms": dag["wct_rep_ci"]["p50"]["mean"],
                "dag_wct_p50_ci95": dag["wct_rep_ci"]["p50"]["ci95"],
            }
        )
    csv_path = PARETO_DIR / "ablation_attribution.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[k for k in rows[0].keys() if k != "color"])
        writer.writeheader()
        for r in rows:
            writer.writerow({k: v for k, v in r.items() if k != "color"})

    w, h = 760, 380
    pl, pr, pt, pb = 190, 60, 68, 46
    pw, ph = w - pl - pr, h - pt - pb
    bh = ph / max(len(rows), 1)
    max_g = 5.0

    svg = [
        _svg_header(
            w,
            h,
            "EXP-17 Component Ablation: Strict SLO Goodput at lambda=3.5 req/s (3 Reps)",
            "Isolating TPOT step capping vs AgentMeta vs KvTtl vs Coalesce vs Starvation",
        )
    ]
    for i, r in enumerate(rows):
        y = pt + i * bh + 6
        bw = (r["lam35_strict_goodput"] / max_g) * pw
        svg.append(f'<text x="{pl-10}" y="{y+bh*0.48:.1f}" text-anchor="end" font-size="11" fill="#1e293b">{r["label"]}</text>')
        svg.append(f'<rect x="{pl}" y="{y:.1f}" width="{bw:.1f}" height="{max(14, bh-12):.1f}" rx="3" fill="{r["color"]}"/>')
        svg.append(
            f'<text x="{pl+bw+6:.1f}" y="{y+bh*0.48:.1f}" font-size="10.5" fill="#0f172a">'
            f'{r["lam35_strict_goodput"]:.3f}±{r["lam35_strict_ci95"]:.3f} req/s (TPOT95={r["lam35_int_tpot95_ms"]:.1f}ms)</text>'
        )
    svg.append("</svg>\n")
    (PARETO_DIR / "ablation_attribution.svg").write_text("".join(svg), encoding="utf-8")


def main() -> None:
    datas, stats = load_data()
    generate_tpot_vs_throughput_pareto(datas)
    generate_goodput_vs_lambda(datas)
    generate_ablation_attribution(datas)

    base_p = datas["exp17_8b_vllm_fcfs_2048"]["workloads"]["correctness_parity"]
    print("=== GREEDY TOKEN PARITY (temp=0.0, 5 prompts vs vLLM FCFS 2048) ===")
    for key, label, _ in CONFIGS:
        cur = datas[key]["workloads"]["correctness_parity"]
        exact = sum(1 for a, b in zip(base_p, cur) if a["text"] == b["text"])
        p40 = sum(1 for a, b in zip(base_p, cur) if a["text"][:40] == b["text"][:40])
        print(f"  {label:26s}: {exact}/5 exact, {p40}/5 40-char match")

    print("\n=== LAMBDA=3.5 SATURATION SUMMARY (3 Independent Reps, +/-95% CI) ===")
    for key, label, _ in CONFIGS:
        w = datas[key]["workloads"]["poisson_pareto"]["lambda_3.5"]
        sr = w["rep_ci"]["strict_goodput_req_s"]
        st = w["rep_ci"]["standard_goodput_req_s"]
        tp = w["rep_ci"]["interactive_tpot_p95_ms"]
        ic = w["by_class"]["interactive"]
        bc = w["by_class"]["background"]
        print(
            f"  {label:26s} | str_gp={sr['mean']:.3f}±{sr['ci95']:.3f} ({w['slo_tiers']['strict']['overall']['attainment_pct']:5.1f}%) "
            f"| std_gp={st['mean']:.3f}±{st['ci95']:.3f} ({w['slo_tiers']['standard']['overall']['attainment_pct']:5.1f}%) "
            f"| int_tpot95={tp['mean']:5.1f}±{tp['ci95']:4.1f}ms | int_ttft50={ic['ttft_ms']['p50']:5.1f}ms "
            f"| bg_e2e50={bc['e2e_ms']['p50']:6.1f}ms | tps={w['rep_ci']['out_tok_s']['mean']:5.1f} "
            f"| jain={w['jain_fairness_e2e']:.4f}"
        )

    print("\n=== INTERNAL ACAAS TELEMETRY ===")
    for key, label, _ in CONFIGS:
        if key in stats:
            s = stats[key]["acaas_stats"]
            print(
                f"  {label:26s} | caps={s['tpot_budget_caps_total']:4d} | defers={s['deferred_decisions_total']:3d} "
                f"| starv={s['starvation_promotions_total']:3d} | coal={s['coalesced_requests_total']:2d} "
                f"| kv_tag={s['kv_ttl_blocks_tagged_total']} | scale={stats[key]['calibration_scale']:.3f}"
            )
    print(f"\nGenerated Pareto CSVs & SVGs in {PARETO_DIR}")


if __name__ == "__main__":
    main()
