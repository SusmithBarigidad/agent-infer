# Phase 5: Modular Engine Integration Architecture

`agent-infer` separates **what scheduling decision should be made** (`HardwareCostModel` + `AgentSchedulingPolicy` / `AcaasDecisionEngine`) from **how GPU kernels execute**. This boundary cleanly clarifies what an **external OpenAI gateway** can accomplish without touching engine internals versus what requires an **in-process scheduler plugin** or **KV-pool hook**.

| Capability | External Rust Proxy Gateway (`--backend proxy`) | Internal `vLLM V1` Plugin (`--scheduler-cls AcaasV1Scheduler`) | Native Rust Experimental Engine (`--backend paged-candle`) | Minimal Upstream Patch (`vllm_block_pool_ttl.diff`) |
|---|---|---|---|---|
| **Zero-Fork Upstream Engine Compatibility** | **Yes** (works with unmodified `vLLM` & `SGLang`) | **Yes** (`--scheduler-cls` flag in unmodified `vLLM V1`) | Self-contained (`sm_86` CUDA / Metal / CPU) | Requires ~40-line upstream PR |
| **DAG Dependency Gating & Critical Path** | **Full** (`AgentDagManager` + composite priority) | Partial (per-request hints via `extra_args`) | **Full** (native DAG + scheduler loop) | N/A |
| **Co-Arrival Burst Coalescing** | **Leader-First HTTP Dispatch** (waits until Leader TTFT; coarse-grained for non-streaming) | **Exact In-Batch Token Coalescing** (waits until `leader.num_computed_tokens >= shared_tokens`, even mid-prefill!) | **Full `SharedPrefixState` Lifecycle** (`Reserved -> Computing -> Ready -> Failed -> Evicted` + block pinning) | N/A |
| **TPOT SLO Protection** | Coarse Admission (`DeferAdmission` holds new prefills when decode headroom hits zero) | **Fine-Grained Step-Level Pacing** (narrows `max_num_scheduled_tokens` dynamically every GPU step) | **Exact Step-Level Pacing** (`token_budget` + `chunk_cap`) | N/A |
| **Starvation Prevention** | **Full** (`max_wait_before_promote_ms` + monotonic aging) | **Full** (identical `AcaasDecisionEngine`) | **Full** | N/A |
| **KV-Pressure-Decayed Tool-Pause Retention** | No (upstream APC/Radix manages GPU eviction) | Read-only KV pressure sensing only | **Full** (`RadixCache` bonus + smooth `[0.65..0.88]` decay) | **Full** (`popleft(kv_pressure)` TTL retention) |
| **CPU Scheduling Overhead** | `~20–120 µs` async Tokio coord + local loopback TCP | `~50–300 µs` Python `schedule()` wrapper | **`1–36 µs`** native Rust (`EXP-14`/`15`) | Negligible (`O(1)` amortized) |
