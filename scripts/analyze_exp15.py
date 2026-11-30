#!/usr/bin/env python3
"""Aggregates Phase 4 EXP-15 JSON results into statistical summaries with 95% CIs."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def mean_ci95(vals):
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    if n == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in vals) / (n - 1)
    se = math.sqrt(var / n)
    t = T_CRIT_95.get(n - 1, 1.96)
    return m, t * se


def summarize_group(rows):
    metrics = [
        "wct_p50_ms",
        "wct_p95_ms",
        "wct_p99_ms",
        "ttft_p50_ms",
        "ttft_p95_ms",
        "ttft_p99_ms",
        "tpot_p50_ms",
        "tpot_p95_ms",
        "tpot_p99_ms",
        "slo_attainment_pct",
        "output_throughput_tok_s",
        "wall_time_ms",
        "prefill_tokens_computed",
        "prefix_cached_tokens_reused",
        "coalesced_tokens_avoided",
        "redundant_prefill_tokens",
        "kv_evictions_total",
        "preemptions_total",
        "starvation_promotions_total",
        "jain_fairness_index",
        "max_wait_ms",
        "sched_step_p50_us",
        "sched_step_p99_us",
    ]
    out = {"n": len(rows)}
    for k in metrics:
        m, ci = mean_ci95([float(r[k]) for r in rows])
        out[k] = {"mean": m, "ci95": ci}
    for k in [
        "action_independent",
        "action_coalesce",
        "action_cache_batch",
        "action_critical_path",
        "action_defer",
        "action_predictive_retain",
    ]:
        out[k] = sum(r[k] for r in rows) / len(rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="results/exp15_acaas")
    args = ap.parse_args()
    base = Path(args.input_dir)

    cal = json.loads((base / "calibration_fit.json").read_text())
    print("=== CALIBRATION FIT VS PHYSICAL A40 EXP-14 ===")
    print(
        f"Overall MAPE -> TPOT P50: {cal['overall_tpot_mape_pct']:.2f}%, "
        f"Wall: {cal['overall_wall_mape_pct']:.2f}%, TTFT P50: {cal['overall_ttft_mape_pct']:.2f}%"
    )
    for row in cal["qwen3_8b_rows"] + cal["qwen3_0_6b_rows"]:
        print(
            f"  {row['model']:12s} {row['workload']:24s} "
            f"TPOT: act={row['actual_tpot_p50_ms']:6.1f} sim={row['sim_tpot_p50_ms']:6.1f} ({row['tpot_rel_err_pct']:5.1f}%) | "
            f"Wall: act={row['actual_wall_ms']:7.1f} sim={row['sim_wall_ms']:7.1f} ({row['wall_rel_err_pct']:5.1f}%)"
        )

    for split_name, fname in [("TUNING", "tuning_results.json"), ("HELD-OUT", "heldout_results.json")]:
        data = json.loads((base / fname).read_text())
        grouped = defaultdict(list)
        for r in data:
            grouped[(r["workload"], r["policy"])].append(r)

        workloads = sorted({r["workload"] for r in data})
        policies = [
            "fifo",
            "lpm",
            "unconditional_coalescing",
            "critical_path_only",
            "continuum_ttl",
            "topas_workflow",
            "acaas",
        ]
        print(f"\n=== {split_name} SUITE SUMMARY ===")
        for w in workloads:
            print(f"\nWorkload: {w}")
            print(
                f"{'Policy':26s} {'WCT_P50':>10s} {'WCT_P95':>10s} {'TTFT_P50':>9s} {'TPOT_P95':>9s} "
                f"{'SLO%':>6s} {'Tok/s':>7s} {'Prefill':>8s} {'Evict':>6s} {'Jain':>6s} {'MaxWait':>8s}"
            )
            for p in policies:
                rows = grouped.get((w, p), [])
                if not rows:
                    continue
                s = summarize_group(rows)
                print(
                    f"{p:26s} "
                    f"{s['wct_p50_ms']['mean']:7.1f}±{s['wct_p50_ms']['ci95']:<3.0f} "
                    f"{s['wct_p95_ms']['mean']:7.1f}±{s['wct_p95_ms']['ci95']:<3.0f} "
                    f"{s['ttft_p50_ms']['mean']:9.1f} "
                    f"{s['tpot_p95_ms']['mean']:9.1f} "
                    f"{s['slo_attainment_pct']['mean']:6.1f} "
                    f"{s['output_throughput_tok_s']['mean']:7.1f} "
                    f"{s['prefill_tokens_computed']['mean']:8.0f} "
                    f"{s['kv_evictions_total']['mean']:6.0f} "
                    f"{s['jain_fairness_index']['mean']:6.3f} "
                    f"{s['max_wait_ms']['mean']:8.1f}"
                )
        if split_name == "HELD-OUT":
            print("\n=== ACAAS HELD-OUT ACTION-MIX TELEMETRY ===")
            print(f"{'Workload':30s} {'Indep':>6s} {'Coalesce':>8s} {'CacheBat':>8s} {'CritPath':>8s} {'Defer':>6s} {'Retain':>6s} {'Starv':>5s} {'SchedP50/99':>11s}")
            for w in workloads:
                rows = grouped.get((w, "acaas"), [])
                if not rows:
                    continue
                s = summarize_group(rows)
                print(
                    f"{w:30s} "
                    f"{s['action_independent']:6.1f} "
                    f"{s['action_coalesce']:8.1f} "
                    f"{s['action_cache_batch']:8.1f} "
                    f"{s['action_critical_path']:8.1f} "
                    f"{s['action_defer']:6.1f} "
                    f"{s['action_predictive_retain']:6.1f} "
                    f"{s['starvation_promotions_total']['mean']:5.1f} "
                    f"{s['sched_step_p50_us']['mean']:4.0f}/{s['sched_step_p99_us']['mean']:<6.0f}"
                )

    sens = json.loads((base / "sensitivity_results.json").read_text())
    s_grp = defaultdict(list)
    for r in sens:
        s_grp[(r["parameter"], r["scale_label"])].append(r["metrics"])
    print("\n=== SENSITIVITY ANALYSIS (AVERAGED ACROSS TARGET HELD-OUT WORKLOADS) ===")
    for (param, scale), rows in sorted(s_grp.items()):
        s = summarize_group(rows)
        print(
            f"  {param:24s} {scale:6s} WCT_P95={s['wct_p95_ms']['mean']:7.1f}ms "
            f"SLO={s['slo_attainment_pct']['mean']:5.1f}% Tok/s={s['output_throughput_tok_s']['mean']:6.1f}"
        )

    ab = json.loads((base / "ablation_results.json").read_text())
    ab_grp = defaultdict(list)
    for r in ab:
        ab_grp[r["variant"]].append(r["metrics"])
    print("\n=== COMPONENT ABLATION (AVERAGED ACROSS 7 HELD-OUT WORKLOADS) ===")
    for var in [
        "full_acaas",
        "no_cost_gated_coalesce",
        "no_tpot_kv_deferral",
        "no_critical_path",
        "no_tool_retention",
        "no_lpm_affinity",
        "no_starvation_aging",
    ]:
        rows = ab_grp.get(var, [])
        if not rows:
            continue
        s = summarize_group(rows)
        print(
            f"  {var:24s} WCT_P50={s['wct_p50_ms']['mean']:7.1f}ms WCT_P95={s['wct_p95_ms']['mean']:7.1f}ms "
            f"TPOT_P95={s['tpot_p95_ms']['mean']:6.1f}ms SLO={s['slo_attainment_pct']['mean']:5.1f}% "
            f"Prefill={s['prefill_tokens_computed']['mean']:7.0f} Jain={s['jain_fairness_index']['mean']:.3f}"
        )

    real = json.loads((base / "local_real_executor_validation.json").read_text())
    print("\n=== LOCAL REAL EXECUTOR (PagedCandleQwen3 TinyTest CPU) ===")
    for r in real:
        print(
            f"  {r['policy']:25s} match_fifo={r['greedy_tokens_match_fifo']} "
            f"wall={r['wall_time_ms']:6.2f}ms prefill={r['prefill_tokens_computed']} "
            f"reused={r['cached_tokens_reused']} avoided={r['coalesced_tokens_avoided']} "
            f"redundant={r['redundant_prefill_tokens']} sched_p50={r['sched_step_p50_us']}us"
        )


if __name__ == "__main__":
    main()
