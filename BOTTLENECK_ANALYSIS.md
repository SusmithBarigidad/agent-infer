# Upstream Architecture & Bottleneck Analysis

This document records a source-level investigation of five upstream inference and GPU-kernel repositories, alongside empirical CPU profiling on the local Apple M3 Pro (`arm64`, macOS Darwin 27.2.0, Python 3.15.2) host. Every file path, symbol name, and line range below was verified directly against the shallow-cloned repositories under `research/repos/`.

## 1. Analyzed Repositories & Exact Revisions

| Repository | Commit SHA | Role in Analysis |
|---|---|---|
| `sgl-project/sglang` | `ee36913` | RadixAttention, overlap scheduler, ZMQ/pickle IPC, ongoing Rust migration |
| `vllm-project/vllm` | `87d2ad0` | V1 unified scheduler, PagedAttention `BlockPool`, `msgspec`+ZMQ IPC, CUDA graphs |
| `EricLBuehler/mistral.rs` | `21da642` | Pure-Rust engine, Candle execution, PagedAttention port, FlashInfer metadata, client tool loop |
| `huggingface/candle` | `9c1fcff` | Pure-Rust tensor runtime (`0.11.1`), Metal (`objc2_metal`) & CUDA (`cudarc`) backends, `qwen3.rs` |
| `flashinfer-ai/flashinfer` | `4f3c43cf` | Paged KV decode/prefill kernels, cascade attention, C++/CUDA templates & TVM-FFI bindings |

---

## 2. SGLang (`ee36913`) Analysis

### 2.1 Request Lifecycle & Multi-Process IPC
- **HTTP / Tokenization**: `python/sglang/srt/managers/tokenizer_manager.py` (`TokenizerManager.generate_request` L1099, `_send_one_request` L2171) receives requests, tokenizes, and dispatches them over ZMQ (`zmq.asyncio.Context`, `send_to_scheduler`, L860–872).
- **Pickle Serialization in IPC**: `_send_one_request` calls `tokenized_obj.wrap_pickle_fields()` (L2207) and `await await_zmq_send(...)` (L2213). On the scheduler side (`python/sglang/srt/managers/scheduler.py`), elastic/control replies also wrap payloads with `wrap_as_pickle(output)` (L2527–2533).
- **Ongoing Rust Migration (Incomplete)**: SGLang has added a Rust workspace under `rust/` (`rust/Cargo.toml`) containing `sglang-server`, `sglang-processor`, `sglang-mm`, and an excluded `sglang-radix-tree` crate. However:
  - `rust/sglang-server/Cargo.toml` compiles as a `cdylib` PyO3 extension (`sglang.srt.rust_extensions._server`) imported by the Python scheduler process rather than eliminating Python from the scheduler loop (`scheduler.py` L2490–2521 checks `if self.rust_server is not None:` to push into an egress ring).
  - `rust/Cargo.toml` notes that `sglang-radix-tree` is excluded from the main workspace because it *"builds against libtorch through tch"*, and `rust/sglang-radix-tree/src/unified_tree_core.rs` (L11) directly imports `tch::{Kind, Tensor}` alongside `pyo3` bindings. Thus Python and `libtorch` remain embedded in the execution path.

### 2.2 Continuous Batching & Overlap Scheduling
- `python/sglang/srt/managers/scheduler.py` provides two loops:
  - `event_loop_normal` (L2254–2289): synchronously ingests requests (`ingest_requests`), computes `get_next_batch_to_run`, executes `run_batch`, and calls `process_batch_result`. CPU scheduling time sits directly on the critical path between GPU steps.
  - `event_loop_overlap` (L2291–2364): pipelines CPU result post-processing of batch `N-1` (`pop_and_process` from `self.result_queue`) while batch `N` executes asynchronously on the GPU forward stream. Notably, `should_process_last_batch_early` (L2365–2380) forces early synchronization after extend/prefill batches when `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL` is enabled to protect TTFT.

### 2.3 RadixAttention & Eviction
- `python/sglang/srt/mem_cache/radix_cache.py`:
  - `RadixKey` (L60–180) tags token sequences with `extra_key` (LoRA/namespace) and `cache_salt` for isolation. Notice the explicit comment at L103: `# TODO(Jialin): vectorize with numpy without PyLong boxing`.
  - `TreeNode` (L251–280) stores `defaultdict(TreeNode)` children, Python `last_access_time`, `lock_ref`, and `torch.Tensor` values.
  - `RadixCache.match_prefix` (L369–423) traverses Python `TreeNode` objects and may split edges in-place.
  - `RadixCache.evict` (L559–588) rebuilds a `heapq` over `list(self.evictable_leaves)` and pops leaves one-by-one, calling `self.token_to_kv_pool_allocator.free_segment(...)`.
  - `inc_lock_ref` / `dec_lock_ref` (L589–624) walk parent pointers up to `root_node`.
  - **Rust port comparison**: `rust/sglang-radix-tree/src/unified_tree_core.rs` moves this tree into an arena (`NodeArena`, `NodeId`), confirming that SGLang engineers identified Python `TreeNode` traversal and `heapq` eviction as optimization targets.

### 2.4 CUDA Graphs & Prefill/Decode Disaggregation
- **CUDA Graphs**: `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` (`DecodeCudaGraphRunner`, L276; `can_run_graph` L983; `capture` L1324; `capture_one_shape` L1480) captures padded decode batch shapes to eliminate Python/CUDA kernel-launch overhead during decode.
- **Disaggregation**: `python/sglang/srt/disaggregation/` (`prefill.py`, `decode.py`, `mooncake/`, `nixl/`) separates prefill and decode pools using RDMA/NIXL/Mooncake KV transfers.

---

## 3. vLLM V1 (`87d2ad0`) Analysis

### 3.1 V1 Engine Architecture & ZMQ + `msgspec` IPC
- `vllm/v1/engine/async_llm.py` (`AsyncLLM.add_request` L424, `generate` L753) runs the frontend asyncio loop and communicates with `EngineCore` (`vllm/v1/engine/core.py`) via `EngineCoreClient` (`core_client.py`).
- `vllm/v1/engine/core.py` uses `zmq` sockets (`make_zmq_socket`, L1586, L2268) and `msgspec.msgpack.encode` / `decode` (L1622, L1661, L2292) for lower-overhead serialization than `pickle`, plus explicit buffer retention (`pending = deque[tuple[zmq.MessageTracker, bytearray]]()`, L2370) so ZMQ zero-copy sends do not corrupt recycled bytearrays.
- Even with `msgspec`, frontend -> core -> worker IPC crosses process boundaries and serializes per-step token outputs.

### 3.2 Unified Continuous Batching Scheduler
- `vllm/v1/core/sched/scheduler.py` (`Scheduler.schedule`, L732–900+):
  - Unifies prefill and decode under a single token budget (`token_budget = self.max_num_scheduled_tokens`, L758).
  - Supports **adaptive chunked prefill** (`long_prefill_token_threshold`, L798–808: `max(long_prefill_token_threshold, input_budget // num_eligible_reqs)`), preventing long prefills from starving running decodes while letting solo prefills consume the full budget.
  - Builds Python `dict[str, int]` (`num_scheduled_tokens`) and `dict[str, KVCacheBlocks]` (`req_to_new_blocks`) on every step (L756–757).
  - `EngineCore.step` (L710–741) and `step_with_batch_queue` (L772–805) support overlapping input handling and async batch queuing (`batch_queue`), executing `model_executor.execute_model(..., non_block=True)` before waiting for outputs.

### 3.3 PagedAttention `BlockPool` & Prefix Caching
- `vllm/v1/core/kv_cache_manager.py` (`KVCacheManager`, L132; `get_computed_blocks`, L315; `allocate_slots`, L428) delegates physical blocks to `vllm/v1/core/block_pool.py` (`BlockPool`, L107–260).
- `BlockPool` maintains `FreeKVCacheBlockQueue` (a doubly-linked list of `KVCacheBlock` objects) and `BlockHashToBlockMap` (`cached_block_hash_to_block`). Prefix hits match full-block hashes (`hash_block_size`) sequentially via `get_cached_block` (L175–201).
- Unlike SGLang's token-granularity compressed radix tree, block-hash prefix caching requires exact block-aligned hash boundaries and does not naturally maintain tree topology for branch-aware retention across agent subtrees.

### 3.4 CUDA Graphs & Disaggregation
- `vllm/v1/worker/gpu/cudagraph_utils.py` (`CudaGraphManager`, L154–490) manages both `FULL` and `PIECEWISE` CUDA graph modes via `BatchExecutionDescriptor` keys (`self.graphs: dict[BatchExecutionDescriptor, torch.cuda.CUDAGraph]`, L203).
- `vllm/distributed/kv_transfer/kv_connector/v1/` implements pluggable disaggregated KV connectors (`mooncake`, `nixl`, `lmcache_connector.py`, `offloading_connector.py`).

---

## 4. `mistral.rs` (`21da642`) Analysis

- **Pure-Rust Engine Loop**: `mistralrs-core/src/engine/mod.rs` (`Engine::run`, L1846) executes an end-to-end Rust async loop with zero Python/PyTorch runtime dependencies, using `candle_core` for CPU, Apple Metal, and NVIDIA CUDA backends.
- **Scheduler**: `mistralrs-core/src/scheduler/default_scheduler.rs` (`FixedBucketingManager`, L79–150) groups sequences by `BucketKey = (cache_len, media_bucket, token_offset, raw_request)` and prioritizes cohorts with a catch-up heuristic (`MAX_COHORT_CATCH_UP_STEPS = 8`).
- **PagedAttention & Prefix Caching**: `mistralrs-core/src/paged_attention/kv_cache_manager.rs` (L1–140) is explicitly documented as *"a port of vLLM's v1 `KVCacheManager` + `FullAttentionManager`"*, while `mistralrs-core/src/prefix_cacher.rs` (L31–104) stores `IndexMap<CacheKey, CacheElement>` keyed by `(Tokens, adapter_generation)`.
- **FlashInfer Integration**: `mistralrs-core/src/flashinfer/mod.rs` (L1–120) prepares paged-KV metadata tensors (`make_paged_kv_tensors`, `Fa3DecodeScheduleKey`) to invoke compiled CUDA kernels directly from Rust without Python.
- **Gaps for Agentic Workloads**:
  1. `mistralrs-core/src/engine/agentic_loop.rs` implements a *client-side* sequential tool-call loop (`DEFAULT_MAX_TOOL_ROUNDS = 256`), not multi-agent server-side scheduling.
  2. `FixedBucketingManager` groups by `(len, media, offset)` without request DAGs, `dependency_ids`, critical-path prioritization, or deadline slack.
  3. `prefix_cacher.rs` uses flat `Tokens` keys with `shared_prefix_len` scans rather than an O(1)-fork radix tree with branch-aware predictive retention for parallel subagents.

---

## 5. `candle` (`9c1fcff`) & `flashinfer` (`4f3c43cf`) Analysis

### 5.1 Candle (`0.11.1`)
- **Hardware-Agnostic Device Abstraction**: `candle-core/src/metal_backend/device.rs` (`MetalDevice`, L30–81) manages `objc2_metal` command buffers, private vs shared `MTLResourceOptions`, and `Arc<BufferMap>` pooling (avoiding Objective-C retain/release overhead via Rust `Arc::strong_count == 1` reuse). `candle-core/src/cuda_backend/device.rs` wraps `cudarc::driver::CudaStream` (L64, L254, L288).
- **Native Qwen3 Support**: `candle-transformers/src/models/qwen3.rs` (L1–160+) implements Qwen3 (`Config`, `Qwen3RotaryEmbedding`, `Qwen3MLP` SwiGLU, `Qwen3Attention` with `q_norm`/`k_norm` RMSNorm and GQA). This gives `agent-infer` a clean, pure-Rust initial tensor backend across CPU and Apple Metal today, and CUDA on NVIDIA hardware.

### 5.2 FlashInfer (`4f3c43cf`)
- **Two-Phase Plan/Run Architecture**: `csrc/batch_decode.cu` (`BatchDecodeWithPagedKVCacheWorkspaceSize` L83, `BatchDecodeWithPagedKVCachePlan` L39, `BatchDecodeWithPagedKVCacheRun` L129) separates CPU/GPU work estimation (`DecodePlan`, compatible with `enable_cuda_graph`) from kernel execution.
- **Shared-Prefix Cascade Attention**: `include/flashinfer/attention/cascade.cuh` merges attention states across shared prefix levels (`MergeStates`), directly benefiting multi-agent tree-structured prefixes without duplicating KV blocks.
- **Rust FFI Opportunity**: While FlashInfer's Python package uses JIT compilation via TVM-FFI (`flashinfer/jit/`), its underlying C++/CUDA headers (`include/flashinfer/attention/decode.cuh`, `prefill.cuh`, `scheduler.cuh`) can be AOT-compiled into a static/shared library with `extern "C"` entry points accepting raw device pointers (`d_q`, `d_k_cache`, `d_v_cache`, `d_indptr`, `d_indices`, `cudaStream_t`), allowing a Rust runtime to invoke state-of-the-art CUDA kernels with zero Python or PyTorch.

---

## 6. Empirical Python CPU Profiling (Apple M3 Pro, Python 3.15.2)

To avoid assuming Python is the bottleneck without evidence, `scripts/profile_python_vs_rust.py` faithfully benchmarks pure-Python implementations of SGLang's `RadixCache`, vLLM's `BlockPool` + scheduler step (concurrency 1–256), and IPC serialization (`pickle` / `json`).

### 6.1 Measured Latencies (`scripts/profile_python_vs_rust.py`)

| Operation | Samples | P50 (µs) | P95 (µs) | P99 (µs) | Mean (µs) |
|---|---:|---:|---:|---:|---:|
| `py_radix_match_2k_prefix` (64 branches) | 1000 | 72.83 | 78.71 | 84.75 | 73.54 |
| `py_sched_step_c1` (1 req) | 200 | 0.54 | 0.67 | 1.88 | 0.62 |
| `py_sched_step_c8` (8 reqs) | 200 | 2.92 | 3.08 | 3.58 | 2.96 |
| `py_sched_step_c32` (32 reqs) | 200 | 10.92 | 12.00 | 24.50 | 11.61 |
| `py_sched_step_c64` (64 reqs) | 200 | 22.12 | 25.33 | 29.29 | 22.60 |
| `py_sched_step_c128` (128 reqs) | 200 | 43.58 | 47.67 | 55.29 | 44.03 |
| `py_sched_step_c256` (256 reqs) | 200 | 87.62 | 92.79 | 103.92 | 88.20 |
| `py_ipc_pickle_roundtrip_2k_tok` | 500 | 42.21 | 43.17 | 51.96 | 43.13 |
| `py_ipc_json_roundtrip_2k_tok` | 500 | 169.58 | 176.42 | 186.79 | 170.53 |

### 6.2 `cProfile` Top Hotspots (0.295s total across workload)
1. `match_prefix` (1000 calls): `0.075s` internal time (`75 µs/call` spent in Python token loop + `dict.get` + boxed integer comparisons).
2. `PyScheduler.step` (500 calls at C=256): `0.061s` internal (`0.085s` cumulative, `170 µs/call` including `list.extend`, `dict` construction, `len` calls).
3. `json/decoder.py:raw_decode` + `json/encoder.py:iterencode` (500 calls): `0.081s` combined (`162 µs/roundtrip`).
4. `_pickle.loads` + `_pickle.dumps` (500 calls): `0.021s` combined (`42 µs/roundtrip`).

### 6.3 Objective Engineering Conclusions
1. **When Python IS NOT the primary bottleneck**: For a dense 8B–70B model on large batches where a single GPU forward step takes 15–50 ms and CPU scheduling is overlapped (`event_loop_overlap` / `step_with_batch_queue`), ~150–300 µs of Python control-plane work is `< 2%` of step time. Rewriting Python merely because it is Python will **not** yield large throughput gains on compute-bound long prefills.
2. **When Python + IPC IS a major bottleneck**:
   - **Cold/burst TTFT critical path**: HTTP JSON decode (~170 µs) + tokenization + ZMQ `pickle`/`msgspec` IPC (~42–100 µs) + Python `RadixCache.match_prefix` (~73–85 µs per 2K prefix, scaling linearly with token depth) + scheduler step (~88–104 µs at C=256) adds **0.4–1.5 ms+** of un-overlapped latency before the first kernel even launches, and compounds across multi-step agentic tool loops (e.g., 20 subagent calls in sequence).
   - **Fast decode / small models (Qwen3-0.6B, Qwen3-4B, speculative decoding)**: When decode steps drop to 1–4 ms on modern GPUs, 0.3–1.0 ms of Python+IPC+detokenization overhead represents **10–35% of TPOT** and introduces GIL/GC jitter on P99 inter-token latency.
   - **Structural agentic gap**: The largest unrealized gain for agentic workloads is not Python-vs-Rust syntax speed alone, but **agent-aware scheduling and KV retention** (DAG critical-path priority, branch-aware refcounted radix reuse, and predictive retention for pending subagents), which reduces redundant prefill compute and prevents KV cache thrashing.
