#!/usr/bin/env python3
"""PyTorch/HuggingFace transformers BF16 reference runner for Qwen3 CUDA correctness & throughput."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

T_CRIT_95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}


def ci95(vals):
    m = statistics.mean(vals)
    if len(vals) < 2:
        return m, 0.0
    sd = statistics.stdev(vals)
    return m, T_CRIT_95.get(len(vals), 2.262) * (sd / math.sqrt(len(vals)))


def format_prompt(user_text: str) -> str:
    return (
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights-dir", required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.weights_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.weights_dir, dtype=torch.bfloat16
    ).to("cuda")
    model.eval()
    load_ms = (time.perf_counter() - t0) * 1000.0

    prompts = [
        ("factual_qa", "What is the capital of France? Answer in one short sentence."),
        ("arithmetic", "Compute 17 * 23 step by step and give the final integer."),
        ("rust_code", "Write a concise Rust function `fn add(a: i32, b: i32) -> i32`."),
    ]
    eos_ids = {tok.eos_token_id, 151645, 151643}

    def run_greedy(input_ids):
        with torch.no_grad():
            torch.cuda.synchronize()
            tp0 = time.perf_counter()
            out = model(input_ids=input_ids, use_cache=True)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - tp0
            logits0 = out.logits[:, -1, :].float()
            nxt = int(torch.argmax(logits0, dim=-1).item())
            past = out.past_key_values
            gen = [nxt]

            torch.cuda.synchronize()
            td0 = time.perf_counter()
            while len(gen) < args.max_tokens and nxt not in eos_ids:
                cur = torch.tensor([[nxt]], device="cuda", dtype=torch.long)
                out = model(input_ids=cur, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = int(torch.argmax(out.logits[:, -1, :].float(), dim=-1).item())
                gen.append(nxt)
            torch.cuda.synchronize()
            decode_s = time.perf_counter() - td0
        return gen, prefill_s, decode_s, logits0[0].cpu()

    torch.cuda.reset_peak_memory_stats()
    transcripts = []
    encoded_list = []
    for label, text in prompts:
        ids = tok.encode(format_prompt(text), add_special_tokens=False)
        inp = torch.tensor([ids], device="cuda", dtype=torch.long)
        encoded_list.append((label, text, ids, inp))
        gen, _, _, _ = run_greedy(inp)
        dec_txt = tok.decode(gen, skip_special_tokens=True)
        transcripts.append({
            "label": label,
            "prompt_tokens": len(ids),
            "output_ids": gen,
            "output_text": dec_txt,
        })

    ptps_list, dtps_list, ttft_list, tpot_list = [], [], [], []
    for _ in range(args.trials):
        ptok, ps_sum, dtok, ds_sum = 0, 0.0, 0, 0.0
        ttfts, tpots = [], []
        for _, _, ids, inp in encoded_list:
            gen, ps, ds, _ = run_greedy(inp)
            ptok += len(ids)
            ps_sum += ps
            steps = max(0, len(gen) - 1)
            dtok += steps
            ds_sum += ds
            ttfts.append(ps * 1000.0)
            if steps > 0:
                tpots.append((ds * 1000.0) / steps)
        ptps_list.append(ptok / max(ps_sum, 1e-9))
        dtps_list.append(dtok / max(ds_sum, 1e-9))
        ttft_list.append(statistics.mean(ttfts))
        tpot_list.append(statistics.mean(tpots) if tpots else 0.0)

    peak_mem_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    p_m, p_c = ci95(ptps_list)
    d_m, d_c = ci95(dtps_list)
    tt_m, tt_c = ci95(ttft_list)
    tp_m, tp_c = ci95(tpot_list)
    result = {
        "model": args.model_name,
        "dtype": "bfloat16",
        "load_ms": round(load_ms, 1),
        "peak_vram_mib": round(peak_mem_mib, 1),
        "prefill_tok_s": {"mean": round(p_m, 2), "ci95": round(p_c, 2)},
        "decode_tok_s": {"mean": round(d_m, 2), "ci95": round(d_c, 2)},
        "ttft_ms": {"mean": round(tt_m, 2), "ci95": round(tt_c, 2)},
        "tpot_ms": {"mean": round(tp_m, 2), "ci95": round(tp_c, 2)},
        "transcripts": transcripts,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(
        f"PyTorch BF16 {args.model_name}: load={load_ms:.1f}ms, vram={peak_mem_mib:.1f}MiB, "
        f"prefill={p_m:.2f}±{p_c:.2f} tok/s, decode={d_m:.2f}±{d_c:.2f} tok/s"
    )
    for t in transcripts:
        print(f"  {t['label']}: ids={t['output_ids'][:10]}... text={t['output_text']!r}")


if __name__ == "__main__":
    main()
