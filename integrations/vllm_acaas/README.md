# `vllm-acaas`: Zero-Fork Dynamic TPOT-SLO & Agent Scheduler Plugin for vLLM V1

`vllm-acaas` provides `AcaasV1Scheduler`, a drop-in subclass of `vllm.v1.core.sched.async_scheduler.AsyncScheduler` implementing calibrated step-level TPOT-SLO prefill chunk budgeting, KV-pressure-aware cap relaxation, cache/priority ordering, DAG-safe starvation prevention, and optional tool-pause KV retention hooks — without forking `vLLM`.

## Install

```bash
# Directly from GitHub
pip install "git+https://github.com/SusmithBarigidad/agent-infer.git#subdirectory=integrations/vllm_acaas"

# Or from a local clone
git clone https://github.com/SusmithBarigidad/agent-infer.git
pip install ./agent-infer/integrations/vllm_acaas
```

## Quickstart with Unmodified vLLM V1

```bash
ACAAS_MODEL_ID="Qwen/Qwen3-8B" \
ACAAS_ENABLE_COALESCE=0 \
ACAAS_ENABLE_TPOT_CAP=1 \
ACAAS_ENABLE_KV_RELAX=1 \
ACAAS_ENABLE_KV_TTL=0 \
vllm serve Qwen/Qwen3-8B \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-batched-tokens 2048 \
  --scheduler-cls vllm_acaas.acaas_scheduler.AcaasV1Scheduler \
  --port 8000
```

## Client Usage (OpenAI API + Optional `vllm_xargs`)

Clients pass per-request SLO or agent hints via OpenAI `vllm_xargs` (interactive requests get higher positive `priority` and strict `tpot_slo_ms`; background batch requests pass negative `priority`). Unannotated OpenAI traffic executes cleanly with `< 0.1%` overhead (`EXP-16`).

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-8B",
    "prompt": "Summarize how chunked prefill bounds decode TPOT:",
    "max_tokens": 64,
    "temperature": 0.0,
    "priority": -12,
    "vllm_xargs": {
      "priority": 12,
      "ttft_slo_ms": 600,
      "tpot_slo_ms": 45
    }
  }'
```

> **Priority sign note**: On `vLLM 0.34.0` V1 `--scheduling-policy priority`, smaller/negative OpenAI `priority` means higher urgency, whereas inside `vllm_xargs` / `AgentRequestMeta` larger positive `priority` means higher urgency.

## Environment Toggles

| Variable | Default | Purpose |
|---|---|---|
| `ACAAS_ENABLE_COALESCE` | `1` (`0` if `ACAAS_VLLM_NATIVE_APC=1`) | Recommend `0` on `vLLM V1` since native chunked APC already deduplicates prefix blocks |
| `ACAAS_ENABLE_TPOT_CAP` | `1` | Dynamically narrow `max_num_scheduled_tokens` when active decodes carry `tpot_slo_ms` |
| `ACAAS_ENABLE_AGENT_META` | `1` | Use `critical_path_tokens`, `pending_descendants`, and tool-pause signals |
| `ACAAS_ENABLE_KV_TTL` | `0` | Protect freed blocks during moderate KV utilization (`< ACAAS_KV_TTL_PRESSURE_LIMIT`) via `KVCacheManager.free()` hook |
| `ACAAS_KV_TTL_PRESSURE_LIMIT` | `0.90` | Pressure cutoff above which TTL immediately yields to FIFO/LRU eviction |
| `ACAAS_ENABLE_STARVATION` | `1` | Bounded age promotion (`bg` starvation capped to avoid leapfrogging active DAG nodes) |
| `ACAAS_ENABLE_KV_RELAX` | `1` | Smoothly relax aggressive TPOT prefill caps when effective KV pressure is high |
| `ACAAS_KV_RELAX_START` | `0.40` | Effective KV pressure (`kv + queued backlog`) at which cap relaxation starts |
| `ACAAS_KV_RELAX_FULL` | `0.80` | Effective KV pressure at which cap reaches its draining ceiling |
| `ACAAS_STATS_PATH` | *(unset)* | Periodic JSON dump of live scheduler counters and online calibration scale |

## Important Upstream Notes

- **Why `AsyncScheduler` (not `Scheduler`)**: In `vLLM 0.34.0`, `SchedulerConfig.get_scheduler_cls()` silently disables async output-token placeholders if a custom `--scheduler-cls` does not subclass `AsyncScheduler` (`EXP-16` measured `-27%` to `-73%` throughput regression otherwise).
- **Minimal Upstream RFC (`~45` lines)**: See [UPSTREAM_CONTRIBUTION.md](UPSTREAM_CONTRIBUTION.md) and [vllm_block_pool_ttl.diff](vllm_block_pool_ttl.diff) for upstreaming native `retain_until_ts` support directly into `FreeKVCacheBlockQueue.popleft`.
