use std::path::PathBuf;

use clap::{Parser, Subcommand};
use inference_bench::ablation::run_ablation_suite;
use inference_bench::phase4::{export_acaas_parity_vectors, run_phase4_eval};
use inference_bench::runner::{
    run_candle_validation, run_chunked_prefill_study, run_http_benchmark, run_in_process_workload,
    run_parity_bench, run_pretrained_qwen3_validation, run_strategy_comparison,
};
use inference_bench::workload::WorkloadKind;
use inference_executor::{CandleDeviceKind, ModelPreset, SimulationTimingMode};
use inference_scheduler::SchedulerConfig;

#[derive(Parser, Debug)]
#[command(name = "inference-bench", about = "Reproducible benchmark & ablation runner for agent-infer")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Run full 10-workload + concurrency 1..256 in-process suite
    InProcess {
        #[arg(long, default_value_t = false)]
        scaled_gpu_latency: bool,
        #[arg(long, default_value_t = false)]
        overlap: bool,
        #[arg(long, default_value_t = false)]
        lockfree: bool,
    },
    /// Drive an OpenAI-compatible HTTP server (agent-infer, vLLM, SGLang, mistral.rs)
    Http {
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        #[arg(long, default_value = "Qwen/Qwen3-8B")]
        model: String,
        #[arg(long, default_value_t = 32)]
        concurrency: usize,
        #[arg(long, default_value_t = 128)]
        requests: usize,
        #[arg(long, default_value_t = 16)]
        max_tokens: usize,
    },
    /// Run controlled A/B ablations
    Ablation,
    /// Validate Candle Qwen3 execution on CPU and optional Apple Metal
    MetalValidate {
        #[arg(long, default_value_t = false)]
        metal: bool,
    },
    /// Run 10-trial chunked prefill policy comparison with 95% CIs (EXP-07)
    ChunkedStudy {
        #[arg(long, default_value_t = 10)]
        trials: usize,
    },
    /// Run 5-strategy 10-trial coalescing & critical-path evaluation with 95% CIs (EXP-06)
    CompareStrategies {
        #[arg(long, default_value_t = 10)]
        trials: usize,
    },
    /// Run EXP-08 Rust-side parity benchmark matching scripts/profile_python_vs_rust.py --parity
    ParityBench {
        #[arg(long, default_value_t = 10)]
        trials: usize,
    },
    /// Run real pretrained Qwen3 validation on CPU, Apple Metal, or NVIDIA CUDA
    ValidateQwen3 {
        #[arg(long, default_value = "research/models/qwen3-0.6b")]
        weights_dir: String,
        #[arg(long, default_value = "qwen3-0.6b")]
        model_preset: String,
        #[arg(long, default_value_t = false)]
        metal: bool,
        #[arg(long, default_value_t = false)]
        cuda: bool,
        #[arg(long, default_value_t = false)]
        compare_cpu: bool,
        #[arg(long, default_value_t = false)]
        compare_cpu_metal: bool,
        #[arg(long, default_value_t = 3)]
        trials: usize,
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        #[arg(long)]
        dtype: Option<String>,
    },
    /// Run Phase 4 (EXP-15) calibration verification, tuning, held-out comparison, sensitivity & ablation suite
    Phase4Eval {
        #[arg(long, default_value = "results/exp15_acaas")]
        output_dir: PathBuf,
        #[arg(long, default_value_t = 5)]
        seeds: usize,
    },
    /// Emit deterministic ACAAS JSON reference vectors for Phase-5 cross-language parity tests
    AcaasParityVectors,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::InProcess {
            scaled_gpu_latency,
            overlap,
            lockfree,
        } => {
            let timing = if scaled_gpu_latency {
                SimulationTimingMode::ScaledLatency(50)
            } else {
                SimulationTimingMode::ZeroDelay
            };
            let cfg = SchedulerConfig {
                enable_overlap_scheduling: overlap,
                use_lockfree_queue: lockfree,
                ..Default::default()
            };
            let workloads = [
                WorkloadKind::SingleRequest,
                WorkloadKind::Concurrent(1),
                WorkloadKind::Concurrent(8),
                WorkloadKind::Concurrent(32),
                WorkloadKind::Concurrent(64),
                WorkloadKind::Concurrent(128),
                WorkloadKind::Concurrent(256),
                WorkloadKind::ShortContext,
                WorkloadKind::LongContext,
                WorkloadKind::ColdCache,
                WorkloadKind::WarmCache,
                WorkloadKind::HighPrefixSharing,
                WorkloadKind::MultiTurn,
                WorkloadKind::CodingAgentDiscovery,
                WorkloadKind::ParallelSubagents,
                WorkloadKind::MixedPrefillDecode,
            ];
            println!(
                "| Workload | Reqs | GenToks | Wall(ms) | RPS | Tok/s | TTFT P50/P99 (us) | TPOT P50/P99 (us) | Sched P50/P99 (us) | PrefixHit |"
            );
            println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
            for w in workloads {
                let r = run_in_process_workload(w, cfg.clone(), 8192, timing).await;
                println!(
                    "| {} | {} | {} | {:.2} | {:.1} | {:.1} | {}/{} | {}/{} | {}/{} | {:.1}% |",
                    r.workload,
                    r.requests,
                    r.total_generated_tokens,
                    r.wall_time_ms,
                    r.rps,
                    r.output_tok_per_s,
                    r.ttft_p50_us,
                    r.ttft_p99_us,
                    r.tpot_p50_us,
                    r.tpot_p99_us,
                    r.sched_step_p50_us,
                    r.sched_step_p99_us,
                    r.prefix_hit_rate * 100.0,
                );
            }
        }
        Command::Http {
            url,
            model,
            concurrency,
            requests,
            max_tokens,
        } => {
            run_http_benchmark(&url, &model, concurrency, requests, max_tokens).await?;
        }
        Command::Ablation => {
            let rows = run_ablation_suite().await;
            println!("| Experiment | Variant | Wall(ms) | Tok/s | TTFT P50/P99 (us) | TPOT P99 (us) | PrefixHit | ReusedToks |");
            println!("|---|---|---:|---:|---:|---:|---:|---:|");
            for row in rows {
                let r = row.report;
                println!(
                    "| {} | {} | {:.2} | {:.1} | {}/{} | {} | {:.1}% | {} |",
                    row.experiment,
                    row.variant,
                    r.wall_time_ms,
                    r.output_tok_per_s,
                    r.ttft_p50_us,
                    r.ttft_p99_us,
                    r.tpot_p99_us,
                    r.prefix_hit_rate * 100.0,
                    r.prefix_tokens_reused
                );
            }
        }
        Command::MetalValidate { metal } => {
            println!("{}", run_candle_validation(metal)?);
        }
        Command::ChunkedStudy { trials } => {
            run_chunked_prefill_study(trials).await;
        }
        Command::CompareStrategies { trials } => {
            run_strategy_comparison(trials).await;
        }
        Command::ParityBench { trials } => {
            run_parity_bench(trials);
        }
        Command::ValidateQwen3 {
            weights_dir,
            model_preset,
            metal,
            cuda,
            compare_cpu,
            compare_cpu_metal,
            trials,
            max_tokens,
            dtype,
        } => {
            if metal && cuda {
                anyhow::bail!("--metal and --cuda are mutually exclusive");
            }
            let preset = match model_preset.to_ascii_lowercase().as_str() {
                "tiny-test" => ModelPreset::TinyTest,
                "qwen3-0.6b" | "qwen3-0-6b" => ModelPreset::Qwen3_0_6B,
                "qwen3-4b" => ModelPreset::Qwen3_4B,
                "qwen3-8b" => ModelPreset::Qwen3_8B,
                other => anyhow::bail!(
                    "unknown --model-preset '{other}' (expected qwen3-0.6b, qwen3-4b, qwen3-8b, or tiny-test)"
                ),
            };
            let target_kind = if cuda {
                CandleDeviceKind::Cuda
            } else if metal {
                CandleDeviceKind::Metal
            } else {
                CandleDeviceKind::Cpu
            };
            run_pretrained_qwen3_validation(
                &weights_dir,
                target_kind,
                preset,
                compare_cpu || compare_cpu_metal,
                trials,
                max_tokens,
                dtype.as_deref(),
            )?;
        }
        Command::Phase4Eval { output_dir, seeds } => {
            run_phase4_eval(&output_dir, seeds)?;
        }
        Command::AcaasParityVectors => {
            println!("{}", export_acaas_parity_vectors()?);
        }
    }
    Ok(())
}
