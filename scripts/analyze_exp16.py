"""Analyze EXP-16 physical RunPod NVIDIA A40 (Qwen/Qwen3-8B) benchmark outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "runpod_a40_exp16"

CONFIGS = [
    ("vanilla_vllm", "vllm_vanilla.json"),
    ("vllm_rust_gateway", "vllm_rust_gateway.json"),
    ("vllm_internal_acaas", "vllm_internal_acaas.json"),
    ("vllm_internal_pre_async", "vllm_internal_acaas_pre_async_fix.json"),
]


def load_all() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for label, fname in CONFIGS:
        p = RESULTS_DIR / fname
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                out[label] = json.load(f)
    return out


def main() -> None:
    datas = load_all()
    if "vanilla_vllm" not in datas:
        raise SystemExit("Missing vllm_vanilla.json")

    base_parity = datas["vanilla_vllm"]["workloads"]["correctness_parity"]
    print("=== Greedy Token Parity vs vanilla_vllm (temp=0.0, 5 prompts) ===")
    for label, d in datas.items():
        if label == "vanilla_vllm":
            print(f"  {label:24s}: baseline ({len(base_parity)} prompts)")
            continue
        cur = d["workloads"]["correctness_parity"]
        matches = sum(1 for a, b in zip(base_parity, cur) if a.get("text") == b.get("text"))
        print(f"  {label:24s}: {matches}/{len(base_parity)} exact match")

    workload_names: List[str] = [
        k for k in datas["vanilla_vllm"]["workloads"].keys() if k != "correctness_parity"
    ]
    for wname in workload_names:
        print(f"\n=== {wname} ===")
        for label, d in datas.items():
            w = d["workloads"].get(wname)
            if not w:
                continue
            print(
                f"  {label:24s} | wall={w['wall_ms']:7.1f}ms"
                f" | TTFT(p50/p95/p99)={w['ttft_ms']['p50']:6.1f}/{w['ttft_ms']['p95']:6.1f}/{w['ttft_ms']['p99']:6.1f}"
                f" | TPOT(p50/p95/p99)={w['tpot_ms']['p50']:5.1f}/{w['tpot_ms']['p95']:5.1f}/{w['tpot_ms']['p99']:5.1f}"
                f" | E2E99={w['e2e_ms']['p99']:6.1f}"
                f" | APC={w['vllm_prefix_hit_rate_pct']:5.1f}%"
                f" | tok/s={w['output_tok_s']:6.1f}"
                f" | SLO={w['slo_goodput_pct']:5.1f}%"
            )
            extras = []
            for key in (
                "interactive_ttft_ms",
                "interactive_tpot_ms",
                "background_e2e_ms",
                "wct_ms",
                "low_prio_e2e_ms",
            ):
                if key in w:
                    extras.append(
                        f"{key}=({w[key]['p50']:.1f}/{w[key]['p95']:.1f}/{w[key]['p99']:.1f})"
                    )
            if "interactive_slo_pct" in w:
                extras.append(f"interactive_slo={w['interactive_slo_pct']}%")
            if extras:
                print(f"      breakdown: {' | '.join(extras)}")

    stats_path = RESULTS_DIR / "acaas_vllm_stats.json"
    if stats_path.exists():
        print("\n=== Internal AcaasV1Scheduler Telemetry ===")
        print(json.dumps(json.loads(stats_path.read_text(encoding="utf-8")), indent=2))

    if "gateway_stats" in datas.get("vllm_rust_gateway", {}):
        gw = datas["vllm_rust_gateway"]["gateway_stats"]
        m = gw.get("metrics", {})
        print("\n=== Rust ACAAS Gateway Telemetry ===")
        print(
            json.dumps(
                {
                    "inflight_peak": gw.get("inflight_peak"),
                    "tracked_warm_prefix_blocks": gw.get("tracked_warm_prefix_blocks"),
                    "coalesced_requests_total": m.get("coalesced_requests_total"),
                    "coalesced_tokens_saved_total": m.get("coalesced_tokens_saved_total"),
                    "coalesced_tokens_avoided_total": m.get("coalesced_tokens_avoided_total"),
                    "policy_actions": {
                        k: v for k, v in m.items() if k.startswith("policy_action_")
                    },
                    "scheduler_step_us": m.get("scheduler_step_us"),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
