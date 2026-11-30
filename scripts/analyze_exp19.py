#!/usr/bin/env python3
"""Statistical analysis, cross-experiment comparison, and SVG Pareto generator for EXP-19."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
RES17 = ROOT / "results" / "runpod_a40_exp17"
RES18 = ROOT / "results" / "runpod_a40_exp18"
RES19 = ROOT / "results" / "runpod_a40_exp19"
PARETO_DIR = RES19 / "pareto"

RUNS_19: List[Tuple[str, str, str, str, str]] = [
    ("exp19_8b_16k_acaas_v3_kvrelax", "8B 16k ACAAS v3 (KV-Relax)", "Qwen/Qwen3-8B", "16k", "#10b981"),
    ("exp19_8b_65k_acaas_v3_kvrelax", "8B 65k ACAAS v3 (KV-Relax)", "Qwen/Qwen3-8B", "65k", "#059669"),
    ("exp19_4b_65k_vllm_priority", "4B 65k vLLM Priority", "Qwen/Qwen3-4B", "65k", "#8b5cf6"),
    ("exp19_4b_65k_acaas_v3_kvrelax", "4B 65k ACAAS v3 (KV-Relax)", "Qwen/Qwen3-4B", "65k", "#0ea5e9"),
    ("exp19_4b_16k_vllm_priority", "4B 16k vLLM Priority", "Qwen/Qwen3-4B", "16k", "#f59e0b"),
    ("exp19_4b_16k_acaas_v3_kvrelax", "4B 16k ACAAS v3 (KV-Relax)", "Qwen/Qwen3-4B", "16k", "#2563eb"),
]


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _svg_header(w: int, h: int, title: str, subtitle: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">\n'
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>\n'
        f'<text x="24" y="30" font-size="16" font-weight="700" fill="#0f172a">{title}</text>\n'
        f'<text x="24" y="48" font-size="11" fill="#475569">{subtitle}</text>\n'
    )


def summarize_poisson(d: Dict[str, Any], lam_str: str) -> Dict[str, Any]:
    w = d["workloads"]["poisson_pareto"][lam_str]
    st = w["slo_tiers"]["strict"]
    sd = w["slo_tiers"]["standard"]
    ic = w["by_class"]["interactive"]
    bc = w["by_class"]["background"]
    sr = w["rep_ci"]["strict_goodput_req_s"]
    str_int = w["rep_ci"].get("standard_goodput_req_s", {})
    tp = w["rep_ci"]["interactive_tpot_p95_ms"]
    return {
        "strict_gp": sr["mean"],
        "strict_ci": sr["ci95"],
        "strict_pct": st["overall"]["attainment_pct"],
        "int_strict_pct": st["interactive"]["attainment_pct"],
        "std_gp": str_int.get("mean", 0.0),
        "std_ci": str_int.get("ci95", 0.0),
        "std_pct": sd["overall"]["attainment_pct"],
        "int_std_pct": sd["interactive"]["attainment_pct"],
        "int_tpot50": ic["tpot_ms"]["p50"],
        "int_tpot95": tp["mean"],
        "int_tpot95_ci": tp["ci95"],
        "int_ttft50": ic["ttft_ms"]["p50"],
        "int_ttft95": ic["ttft_ms"]["p95"],
        "bg_e2e50": bc["e2e_ms"]["p50"],
        "out_tps": w["rep_ci"]["out_tok_s"]["mean"],
    }


def export_csv_and_svg(d18: Dict[str, Dict[str, Any]], d19: Dict[str, Dict[str, Any]]) -> None:
    PARETO_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    # Export all EXP-19 Poisson rows
    for key, label, model, kv, _col in RUNS_19:
        if key not in d19:
            continue
        for lam_str, w in d19[key]["workloads"]["poisson_pareto"].items():
            row = summarize_poisson(d19[key], lam_str)
            row.update({"config": key, "label": label, "model": model, "kv": kv, "lambda": lam_str})
            rows.append(row)
    with (PARETO_DIR / "exp19_poisson_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Export SVG comparing 8B 16k: FCFS vs Priority vs ACAAS v2 vs ACAAS v3 (KV-Relax) vs SGLang
    comp_8b_16k = [
        ("EXP-18 vLLM FCFS (16k)", summarize_poisson(d18["fcfs"], "lambda_3.5"), "#64748b"),
        ("EXP-18 vLLM Priority (16k)", summarize_poisson(d18["priority"], "lambda_3.5"), "#8b5cf6"),
        ("EXP-18 ACAAS v2 Unrelaxed (16k)", summarize_poisson(d18["v2_nottl"], "lambda_3.5"), "#0ea5e9"),
        ("EXP-19 ACAAS v3 KV-Relax (16k)", summarize_poisson(d19["exp19_8b_16k_acaas_v3_kvrelax"], "lambda_3.5"), "#10b981"),
        ("EXP-18 SGLang 0.5.9 (16k)", summarize_poisson(d18["sglang"], "lambda_3.5"), "#ef4444"),
    ]
    w, h = 760, 420
    pl, pr, pt, pb = 72, 240, 70, 56
    pw, ph = w - pl - pr, h - pt - pb
    xmin, xmax = 1.6, 2.8
    ymin, ymax = 40.0, 145.0

    def sx(x: float) -> float:
        return pl + (max(xmin, min(xmax, x)) - xmin) / (xmax - xmin) * pw

    def sy(y: float) -> float:
        return pt + ph - (max(ymin, min(ymax, y)) - ymin) / (ymax - ymin) * ph

    svg = [
        _svg_header(
            w,
            h,
            "EXP-18 vs EXP-19 Equal-16k KV Trade-off (Qwen3-8B, lambda=3.5 req/s)",
            "KV-Pressure Relaxation balances TPOT protection vs TTFT residency",
        )
    ]
    svg.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ph}" stroke="#94a3b8"/>')
    svg.append(f'<line x1="{pl}" y1="{pt+ph}" x2="{pl+pw}" y2="{pt+ph}" stroke="#94a3b8"/>')
    for xv in (1.8, 2.0, 2.2, 2.4, 2.6):
        xp = sx(xv)
        svg.append(f'<text x="{xp:.1f}" y="{pt+ph+16}" text-anchor="middle" font-size="10" fill="#64748b">{xv:.1f}</text>')
    for yv in (45, 65, 85, 105, 125, 140):
        yp = sy(yv)
        svg.append(f'<line x1="{pl}" y1="{yp:.1f}" x2="{pl+pw}" y2="{yp:.1f}" stroke="#f1f5f9"/>')
        svg.append(f'<text x="{pl-8}" y="{yp+4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{yv}</text>')
    svg.append(f'<text x="{pl+pw/2:.1f}" y="{h-14}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Strict SLO Goodput (req/s, higher is better)</text>')
    svg.append(f'<text x="20" y="{pt+ph/2:.1f}" transform="rotate(-90 20 {pt+ph/2:.1f})" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Interactive TPOT P95 (ms, lower is better)</text>')
    for idx, (lbl, m, col) in enumerate(comp_8b_16k):
        cx, cy = sx(m["strict_gp"]), sy(m["int_tpot95"])
        svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>')
        ly = pt + 16 + idx * 28
        lx = pl + pw + 16
        svg.append(f'<circle cx="{lx}" cy="{ly-3}" r="5" fill="{col}"/>')
        svg.append(f'<text x="{lx+12}" y="{ly}" font-size="10.5" fill="#1e293b">{lbl} ({m["strict_gp"]:.3f} req/s)</text>')
    svg.append("</svg>\n")
    (PARETO_DIR / "exp19_8b_16k_kvrelax_comparison.svg").write_text("".join(svg), encoding="utf-8")


def main() -> None:
    d19 = {k: load_json(RES19 / f"{k}.json") for k, _, _, _, _ in RUNS_19 if (RES19 / f"{k}.json").exists()}
    s19 = {k: load_json(RES19 / f"{k}.acaas_stats.json") for k, _, _, _, _ in RUNS_19 if (RES19 / f"{k}.acaas_stats.json").exists()}
    d18 = {
        "fcfs": load_json(RES18 / "exp18_8b_16k_vllm_fcfs.json"),
        "priority": load_json(RES18 / "exp18_8b_16k_vllm_priority.json"),
        "v2_nottl": load_json(RES18 / "exp18_8b_16k_acaas_v2_nottl.json"),
        "sglang": load_json(RES18 / "exp18_8b_16k_sglang.json"),
    }
    d17 = {
        "priority": load_json(RES17 / "exp17_8b_vllm_native_priority.json"),
        "acaas_full": load_json(RES17 / "exp17_8b_acaas_full.json"),
    }
    export_csv_and_svg(d18, d19)

    print("=== GREEDY TOKEN PARITY (temp=0.0, 5 prompts) ===")
    for model, keys in [
        ("Qwen/Qwen3-8B", ["exp19_8b_16k_acaas_v3_kvrelax", "exp19_8b_65k_acaas_v3_kvrelax"]),
        ("Qwen/Qwen3-4B", ["exp19_4b_65k_vllm_priority", "exp19_4b_65k_acaas_v3_kvrelax", "exp19_4b_16k_vllm_priority", "exp19_4b_16k_acaas_v3_kvrelax"]),
    ]:
        base = d18["fcfs"]["workloads"]["correctness_parity"] if "8B" in model else d19["exp19_4b_65k_vllm_priority"]["workloads"]["correctness_parity"]
        for k in keys:
            cur = d19[k]["workloads"]["correctness_parity"]
            exact = sum(1 for a, b in zip(base, cur) if a["text"] == b["text"])
            p40 = sum(1 for a, b in zip(base, cur) if a["text"][:40] == b["text"][:40])
            print(f"  {k:32s}: {exact}/5 exact, {p40}/5 40-char match")

    print("\n=== QWEN3-8B EQUAL-16K KV: EXP-18 vs EXP-19 ACAAS v3 KV-RELAX (lam=3.5) ===")
    for lbl, dat in [
        ("EXP-18 vLLM FCFS (16k)", d18["fcfs"]),
        ("EXP-18 vLLM Priority (16k)", d18["priority"]),
        ("EXP-18 ACAAS v2 Unrelaxed (16k)", d18["v2_nottl"]),
        ("EXP-19 ACAAS v3 KV-Relax (16k)", d19["exp19_8b_16k_acaas_v3_kvrelax"]),
        ("EXP-18 SGLang 0.5.9 (16k)", d18["sglang"]),
    ]:
        m = summarize_poisson(dat, "lambda_3.5")
        dag = dat["workloads"]["asymmetric_dag_contention"]
        tp = dat["workloads"]["tool_pause_tight_kv"]
        print(
            f"  {lbl:34s} | str_gp={m['strict_gp']:.3f}±{m['strict_ci']:.3f} ({m['strict_pct']:5.1f}%) "
            f"| int_str/std={m['int_strict_pct']:4.1f}/{m['int_std_pct']:4.1f}% "
            f"| int_tpot95={m['int_tpot95']:5.1f}±{m['int_tpot95_ci']:4.1f}ms | int_ttft50={m['int_ttft50']:5.1f}ms "
            f"| tps={m['out_tps']:5.1f} | dag50={dag['wct_rep_ci']['p50']['mean']:6.1f}ms | tool_ttft50={tp['followup_rep_ci']['p50']['mean']:6.1f}ms ({tp['engine_metrics'].get('prefix_hit_rate_pct',0.0):4.1f}% APC)"
        )

    print("\n=== QWEN3-8B AMPLE-65K KV: EXP-17 vs EXP-19 ACAAS v3 KV-RELAX (lam=3.5) ===")
    for lbl, dat in [
        ("EXP-17 vLLM Priority (65k)", d17["priority"]),
        ("EXP-17 ACAAS Full (65k)", d17["acaas_full"]),
        ("EXP-19 ACAAS v3 KV-Relax (65k)", d19["exp19_8b_65k_acaas_v3_kvrelax"]),
    ]:
        m = summarize_poisson(dat, "lambda_3.5")
        dag = dat["workloads"]["asymmetric_dag_contention"]
        print(
            f"  {lbl:34s} | str_gp={m['strict_gp']:.3f}±{m['strict_ci']:.3f} ({m['strict_pct']:5.1f}%) "
            f"| std_gp={m['std_gp']:.3f} ({m['std_pct']:5.1f}%) "
            f"| int_tpot95={m['int_tpot95']:5.1f}±{m['int_tpot95_ci']:4.1f}ms | int_ttft50={m['int_ttft50']:5.1f}ms "
            f"| tps={m['out_tps']:5.1f} | dag50={dag['wct_rep_ci']['p50']['mean']:6.1f}ms"
        )

    print("\n=== QWEN3-4B MULTI-MODEL EVALUATION (EXP-19: 65k & 16k KV across lam=2.0, 3.5, 5.5) ===")
    for lam_str in ("lambda_2.0", "lambda_3.5", "lambda_5.5"):
        print(f"  -- {lam_str} --")
        for k, lbl, _, _, _ in RUNS_19[2:]:
            m = summarize_poisson(d19[k], lam_str)
            print(
                f"    {lbl:32s} | str_gp={m['strict_gp']:.3f}±{m['strict_ci']:.3f} ({m['strict_pct']:5.1f}%) "
                f"| std_gp={m['std_gp']:.3f} ({m['std_pct']:5.1f}%) "
                f"| int_str/std={m['int_strict_pct']:4.1f}/{m['int_std_pct']:4.1f}% "
                f"| int_tpot95={m['int_tpot95']:5.1f}±{m['int_tpot95_ci']:4.1f}ms | int_ttft50={m['int_ttft50']:5.1f}ms "
                f"| tps={m['out_tps']:5.1f}"
            )

    print("\n=== QWEN3-4B DAG, TOOL-PAUSE, & SWEBENCH ===")
    for k, lbl, _, _, _ in RUNS_19[2:]:
        w = d19[k]["workloads"]
        dag = w["asymmetric_dag_contention"]
        tp = w["tool_pause_tight_kv"]
        sw = w["live_swebench_agent_exec"]["live_agent_summary"]
        print(
            f"  {lbl:32s} | dag50={dag['wct_rep_ci']['p50']['mean']:6.1f}±{dag['wct_rep_ci']['p50']['ci95']:4.1f}ms "
            f"| tool_ttft50={tp['followup_rep_ci']['p50']['mean']:6.1f}ms (APC {tp['engine_metrics'].get('prefix_hit_rate_pct',0.0):5.2f}%) "
            f"| swe={sw['workflows_valid']}/{sw['workflows_total']} ({sw['gpu_seconds_per_successful_workflow']:.3f} GPU-s/wf, wct50={sw['wct_ms']['p50']:.1f}ms)"
        )

    print("\n=== ACAAS v3 TELEMETRY ===")
    for k, lbl, _, _, _ in RUNS_19:
        if k in s19:
            st = s19[k]["acaas_stats"]
            print(
                f"  {lbl:32s} | caps={st['tpot_budget_caps_total']:4d} | kv_relax={st['kv_relax_steps_total']:4d} "
                f"| starv={st['starvation_promotions_total']:3d} | defers={st['deferred_decisions_total']:3d} "
                f"| scale={s19[k]['calibration_scale']:.3f}"
            )


if __name__ == "__main__":
    main()
