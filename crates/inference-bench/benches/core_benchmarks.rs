use std::sync::Arc;
use std::time::Instant;

use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion};
use inference_agent::{AgentDagManager, AgentMetadata};
use inference_cache::{CacheNamespaceKey, RadixCache};
use inference_memory::{BlockConfig, BlockPool};
use inference_metrics::MetricsRegistry;
use inference_scheduler::{
    ContinuousBatchScheduler, InferenceRequest, SamplingParams, SchedulerConfig,
};
use inference_server::sse::format_chat_sse_chunk;
use inference_tokenizer::{FastByteTokenizer, StreamingDetokenizer, Tokenizer};
use std::sync::atomic::AtomicBool;
use tokio::sync::mpsc;

fn bench_radix_cache(c: &mut Criterion) {
    let mut group = c.benchmark_group("radix_cache");
    group.bench_function("match_2k_prefix_64_branches", |b| {
        let mut pool = BlockPool::new(BlockConfig::qwen3_8b(32768, 16), 0.95);
        let mut cache = RadixCache::new(16);
        let ns = CacheNamespaceKey::default_for_model("Qwen/Qwen3-8B");
        let sys: Vec<u32> = (1000..3048).collect(); // 2048 tokens
        let mut branches = Vec::new();
        for b_idx in 0..64u32 {
            let mut seq = sys.clone();
            seq.extend((10_000 + b_idx * 512)..(10_000 + b_idx * 512 + 256));
            let blks = pool.allocate_many(seq.len() / 16).unwrap();
            cache.insert_prefix(&ns, &seq, &blks, &mut pool, 0).unwrap();
            for blk in blks {
                pool.dec_ref(blk).unwrap();
            }
            branches.push(seq);
        }

        let mut i = 0usize;
        b.iter(|| {
            let q = &branches[i % branches.len()];
            i += 1;
            let pm = cache.match_prefix(&ns, q, &mut pool).unwrap();
            for blk in pm.block_ids {
                pool.dec_ref(blk).unwrap();
            }
        });
    });
    group.finish();
}

fn bench_block_pool(c: &mut Criterion) {
    c.benchmark_group("block_pool")
        .bench_function("alloc_free_64_blocks", |b| {
            let mut pool = BlockPool::new(BlockConfig::qwen3_8b(4096, 16), 0.95);
            b.iter(|| {
                let blks = pool.allocate_many(64).unwrap();
                for blk in blks {
                    pool.free(blk).unwrap();
                }
            });
        });
}

fn bench_scheduler_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("scheduler_prepare_step");
    for conc in [1usize, 8, 32, 64, 128, 256] {
        group.bench_with_input(BenchmarkId::from_parameter(conc), &conc, |b, &c_level| {
            b.iter_batched(
                || {
                    let cfg = SchedulerConfig {
                        max_batch_size: 512,
                        max_prefill_tokens_per_step: 32768,
                        ..Default::default()
                    };
                    let pool = BlockPool::new(BlockConfig::qwen3_8b(32768, 16), 0.98);
                    let metrics = Arc::new(MetricsRegistry::default());
                    let mut sched = ContinuousBatchScheduler::new(cfg, pool, metrics, true);
                    let (tx, _rx) = mpsc::unbounded_channel();
                    for j in 0..c_level {
                        sched.admit(inference_scheduler::scheduler::PendingSubmission {
                            req: InferenceRequest {
                                request_id: format!("r-{j}"),
                                prompt_tokens: vec![42u32; 64],
                                sampling: SamplingParams::default(),
                                eos_token_id: 256,
                                agent: AgentMetadata::default(),
                            },
                            tx: tx.clone(),
                            cancel_flag: Arc::new(AtomicBool::new(false)),
                            submitted_at: Instant::now(),
                        });
                    }
                    sched
                },
                |mut sched| {
                    let _ = sched.prepare_step();
                },
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

fn bench_sse_format(c: &mut Criterion) {
    c.benchmark_group("sse_framing")
        .bench_function("format_chat_sse_chunk", |b| {
            b.iter(|| {
                format_chat_sse_chunk(
                    "chatcmpl-0123456789abcdef",
                    "Qwen/Qwen3-8B",
                    " inference",
                    None,
                )
            });
        });
}

fn bench_agent_dag(c: &mut Criterion) {
    c.benchmark_group("agent_dag")
        .bench_function("register_and_cp_16_nodes", |b| {
            b.iter(|| {
                let mut dag = AgentDagManager::new();
                dag.register("root", AgentMetadata::default(), 20, 0).unwrap();
                let mut leaves = Vec::new();
                for i in 0..14 {
                    let id = format!("sub-{i}");
                    dag.register(
                        id.clone(),
                        AgentMetadata {
                            dependency_ids: vec!["root".into()],
                            ..Default::default()
                        },
                        100 + i as u64,
                        1,
                    )
                    .unwrap();
                    leaves.push(id);
                }
                dag.register(
                    "join",
                    AgentMetadata {
                        dependency_ids: leaves,
                        ..Default::default()
                    },
                    50,
                    2,
                )
                .unwrap();
            });
        });
}

fn bench_tokenizer(c: &mut Criterion) {
    let tok: Arc<dyn Tokenizer> = Arc::new(FastByteTokenizer::new());
    let sample = "System context: implement a Rust-native agent-aware LLM inference engine with RadixAttention and continuous batching.";
    c.benchmark_group("tokenizer")
        .bench_function("encode_and_stream_decode", |b| {
            b.iter(|| {
                let ids = tok.encode(sample, false).unwrap();
                let mut detok = StreamingDetokenizer::new(Arc::clone(&tok), true);
                for id in ids {
                    let _ = detok.step(id).unwrap();
                }
                let _ = detok.finish().unwrap();
            });
        });
}

criterion_group!(
    benches,
    bench_radix_cache,
    bench_block_pool,
    bench_scheduler_step,
    bench_agent_dag,
    bench_tokenizer,
    bench_sse_format
);
criterion_main!(benches);
