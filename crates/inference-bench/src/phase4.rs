use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use inference_agent::AgentMetadata;
use inference_executor::{
    CandleDeviceKind, GpuProfile, ModelExecutor, ModelPreset, PagedCandleQwen3Executor,
    SimulatedGpuExecutor, SimulationTimingMode,
};
use inference_memory::BlockPool;
use inference_metrics::{MetricsRegistry, SloConfig};
use inference_scheduler::{
    ContinuousBatchScheduler, HardwareCostModel, InferenceRequest, SamplingParams,
    SchedulerClock, SchedulerConfig, SchedulingPolicy, TokenEvent,
};
use inference_scheduler::scheduler::PendingSubmission;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct ArrivalItem {
    pub arrival_us: u64,
    pub trigger_after_req_id: Option<String>,
    pub delay_after_trigger_us: u64,
    pub workflow_id: String,
    pub req: InferenceRequest,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioMetrics {
    pub policy: String,
    pub workload: String,
    pub split: String,
    pub seed: u64,
    pub requests_total: usize,
    pub requests_completed: u64,
    pub workflows_total: usize,
    pub wall_time_ms: f64,
    pub output_throughput_tok_s: f64,
    pub wct_p50_ms: f64,
    pub wct_p95_ms: f64,
    pub wct_p99_ms: f64,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub ttft_p99_ms: f64,
    pub tpot_p50_ms: f64,
    pub tpot_p95_ms: f64,
    pub tpot_p99_ms: f64,
    pub slo_attainment_pct: f64,
    pub global_goodput_pct: f64,
    pub jain_fairness_index: f64,
    pub max_wait_ms: f64,
    pub prefill_tokens_computed: u64,
    pub prefix_cached_tokens_reused: u64,
    pub coalesced_tokens_avoided: u64,
    pub redundant_prefill_tokens: u64,
    pub kv_evictions_total: u64,
    pub preemptions_total: u64,
    pub starvation_promotions_total: u64,
    pub action_independent: u64,
    pub action_coalesce: u64,
    pub action_cache_batch: u64,
    pub action_critical_path: u64,
    pub action_defer: u64,
    pub action_predictive_retain: u64,
    pub sched_step_p50_us: u64,
    pub sched_step_p99_us: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationRow {
    pub model: String,
    pub workload: String,
    pub concurrency: usize,
    pub actual_ttft_p50_ms: f64,
    pub sim_ttft_p50_ms: f64,
    pub ttft_rel_err_pct: f64,
    pub actual_tpot_p50_ms: f64,
    pub sim_tpot_p50_ms: f64,
    pub tpot_rel_err_pct: f64,
    pub actual_wall_ms: f64,
    pub sim_wall_ms: f64,
    pub wall_rel_err_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub qwen3_8b_rows: Vec<CalibrationRow>,
    pub qwen3_0_6b_rows: Vec<CalibrationRow>,
    pub overall_tpot_mape_pct: f64,
    pub overall_wall_mape_pct: f64,
    pub overall_ttft_mape_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SensitivityRow {
    pub parameter: String,
    pub scale_label: String,
    pub param_value: f64,
    pub workload: String,
    pub metrics: ScenarioMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AblationRow {
    pub variant: String,
    pub workload: String,
    pub metrics: ScenarioMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalRealExecRow {
    pub backend: String,
    pub policy: String,
    pub requests: usize,
    pub wall_time_ms: f64,
    pub greedy_tokens_match_fifo: bool,
    pub prefill_tokens_computed: u64,
    pub cached_tokens_reused: u64,
    pub coalesced_tokens_avoided: u64,
    pub redundant_prefill_tokens: u64,
    pub sched_step_p50_us: u64,
}

fn policy_name(p: SchedulingPolicy) -> &'static str {
    match p {
        SchedulingPolicy::Fifo => "fifo",
        SchedulingPolicy::LongestPrefixMatch => "lpm",
        SchedulingPolicy::UnconditionalCoalescing => "unconditional_coalescing",
        SchedulingPolicy::CriticalPathOnly => "critical_path_only",
        SchedulingPolicy::ContinuumTtl => "continuum_ttl",
        SchedulingPolicy::TopasWorkflow => "topas_workflow",
        SchedulingPolicy::AdaptiveCostAware => "acaas",
    }
}

fn all_policies() -> [SchedulingPolicy; 7] {
    [
        SchedulingPolicy::Fifo,
        SchedulingPolicy::LongestPrefixMatch,
        SchedulingPolicy::UnconditionalCoalescing,
        SchedulingPolicy::CriticalPathOnly,
        SchedulingPolicy::ContinuumTtl,
        SchedulingPolicy::TopasWorkflow,
        SchedulingPolicy::AdaptiveCostAware,
    ]
}

fn percentile_f64(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Generates a deterministic sequence of unique token IDs seeded by `(tag, len)`.
fn gen_tokens(rng: &mut StdRng, len: usize, min_id: u32, max_id: u32) -> Vec<u32> {
    (0..len).map(|_| rng.random_range(min_id..max_id)).collect()
}

fn make_req(
    id: impl Into<String>,
    tokens: Vec<u32>,
    max_tokens: usize,
    agent: AgentMetadata,
) -> InferenceRequest {
    InferenceRequest {
        request_id: id.into(),
        prompt_tokens: tokens,
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            max_tokens,
        },
        eos_token_id: 2,
        agent,
    }
}

type ReqMetaMap = HashMap<String, (String, u64, Option<u64>, Option<u64>)>;

/// Core deterministic virtual-clock discrete-event runner on A40-calibrated GPU model.
#[allow(clippy::too_many_arguments)]
pub fn run_discrete_event_scenario(
    preset: ModelPreset,
    kv_blocks: usize,
    mut cfg: SchedulerConfig,
    items: Vec<ArrivalItem>,
    policy_label: &str,
    workload_name: &str,
    split: &str,
    seed: u64,
) -> ScenarioMetrics {
    cfg.model_id = preset.name().to_string();
    cfg.cost_model = HardwareCostModel::for_preset_a40(preset);

    let clock = Arc::new(AtomicU64::new(0));
    let pool = BlockPool::new(
        preset.block_config(kv_blocks, cfg.block_size_tokens),
        cfg.kv_high_watermark,
    );
    let metrics = Arc::new(MetricsRegistry::new(SloConfig {
        max_ttft_us: 600_000,
        max_tpot_us: 75_000,
    }));
    let mut sched = ContinuousBatchScheduler::new_with_clock(
        cfg.clone(),
        pool,
        metrics.clone(),
        true,
        SchedulerClock::Virtual(clock.clone()),
    );
    let exec = SimulatedGpuExecutor::new(
        preset,
        GpuProfile::A40_48GB_CALIBRATED,
        SimulationTimingMode::VirtualCalibrated,
        kv_blocks,
        cfg.block_size_tokens,
        true,
    );

    let mut immediate: Vec<ArrivalItem> = Vec::new();
    let mut waiting_trigger: HashMap<String, Vec<ArrivalItem>> = HashMap::new();
    let total_requests = items.len();
    for it in items {
        if let Some(ref trig) = it.trigger_after_req_id {
            waiting_trigger.entry(trig.clone()).or_default().push(it);
        } else {
            immediate.push(it);
        }
    }
    immediate.sort_by_key(|a| a.arrival_us);

    let mut pending_rx = HashMap::new();
    let mut req_meta: ReqMetaMap = HashMap::new();
    let mut wf_spans: HashMap<String, (u64, u64)> = HashMap::new();
    let mut ttfts_ms = Vec::with_capacity(total_requests);
    let mut tpots_ms = Vec::with_capacity(total_requests);
    let mut e2es_ms = Vec::with_capacity(total_requests);
    let mut waits_ms = Vec::with_capacity(total_requests);
    let mut next_imm = 0usize;

    let admit_item = |it: ArrivalItem,
                          sched: &mut ContinuousBatchScheduler,
                          clock: &Arc<AtomicU64>,
                          pending_rx: &mut HashMap<String, mpsc::UnboundedReceiver<TokenEvent>>,
                          req_meta: &mut ReqMetaMap,
                          wf_spans: &mut HashMap<String, (u64, u64)>| {
        let cur_us = clock.load(Ordering::Acquire);
        let (tx, rx) = mpsc::unbounded_channel();
        let rid = it.req.request_id.clone();
        req_meta.insert(
            rid.clone(),
            (
                it.workflow_id.clone(),
                cur_us,
                it.req.agent.ttft_slo_ms,
                it.req.agent.tpot_slo_ms,
            ),
        );
        wf_spans
            .entry(it.workflow_id)
            .and_modify(|(min_s, _)| *min_s = (*min_s).min(cur_us))
            .or_insert((cur_us, 0));
        pending_rx.insert(rid, rx);
        sched.admit(PendingSubmission {
            req: it.req,
            tx,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            submitted_at: Instant::now(),
        });
    };

    let mut safety_iters = 0usize;
    while (next_imm < immediate.len()
        || sched.has_pending_work()
        || !waiting_trigger.is_empty()
        || !pending_rx.is_empty())
        && safety_iters < 200_000
    {
        safety_iters += 1;
        let now_us = clock.load(Ordering::Acquire);
        while next_imm < immediate.len() && immediate[next_imm].arrival_us <= now_us {
            let it = immediate[next_imm].clone();
            next_imm += 1;
            admit_item(
                it,
                &mut sched,
                &clock,
                &mut pending_rx,
                &mut req_meta,
                &mut wf_spans,
            );
        }

        if let Some(prep) = sched.prepare_step() {
            let out = exec.execute_step(&prep.batch).expect("sim step");
            clock.fetch_add(out.step_exec_us, Ordering::Release);
            let step_end_us = clock.load(Ordering::Acquire);
            sched.commit_step(&prep, out);

            let finished_ids: Vec<String> = {
                let mut done = Vec::new();
                for (rid, rx) in pending_rx.iter_mut() {
                    while let Ok(ev) = rx.try_recv() {
                        if let TokenEvent::Finished { stats, .. } = ev {
                            ttfts_ms.push(stats.ttft_us as f64 / 1000.0);
                            if stats.generated_tokens > 1 {
                                tpots_ms.push(stats.tpot_us as f64 / 1000.0);
                            }
                            e2es_ms.push(stats.e2e_us as f64 / 1000.0);
                            // Queue wait approx = TTFT minus own uncached prefill ms (~prefill)
                            waits_ms.push((stats.ttft_us as f64 / 1000.0).max(0.0));
                            if let Some((wf_id, sub_us, _, _)) = req_meta.get(rid) {
                                let fin = sub_us.saturating_add(stats.e2e_us);
                                if let Some((_, max_f)) = wf_spans.get_mut(wf_id) {
                                    *max_f = (*max_f).max(fin);
                                }
                            }
                            done.push(rid.clone());
                        }
                    }
                }
                done
            };
            for rid in finished_ids {
                pending_rx.remove(&rid);
                if let Some(triggered) = waiting_trigger.remove(&rid) {
                    for mut child in triggered {
                        child.arrival_us = step_end_us + child.delay_after_trigger_us;
                        let pos = immediate[next_imm..]
                            .binary_search_by_key(&child.arrival_us, |x| x.arrival_us)
                            .unwrap_or_else(|e| e);
                        immediate.insert(next_imm + pos, child);
                    }
                }
            }
        } else if next_imm < immediate.len() {
            let next_t = immediate[next_imm].arrival_us;
            if next_t > now_us {
                clock.store(next_t, Ordering::Release);
            }
        } else {
            break;
        }
    }

    let snap = metrics.snapshot();
    let wall_us = clock.load(Ordering::Acquire).max(1);
    let wall_ms = wall_us as f64 / 1000.0;
    let mut wcts_ms: Vec<f64> = wf_spans
        .values()
        .filter(|(_, max_f)| *max_f > 0)
        .map(|(min_s, max_f)| max_f.saturating_sub(*min_s) as f64 / 1000.0)
        .collect();
    wcts_ms.sort_by(|a, b| a.total_cmp(b));
    ttfts_ms.sort_by(|a, b| a.total_cmp(b));
    tpots_ms.sort_by(|a, b| a.total_cmp(b));
    e2es_ms.sort_by(|a, b| a.total_cmp(b));

    let jain = if !e2es_ms.is_empty() {
        let sum: f64 = e2es_ms.iter().sum();
        let sum_sq: f64 = e2es_ms.iter().map(|x| x * x).sum();
        if sum_sq > 0.0 {
            (sum * sum) / ((e2es_ms.len() as f64) * sum_sq)
        } else {
            1.0
        }
    } else {
        1.0
    };
    let slo_total = snap.request_slo_met_total + snap.request_slo_violated_total;
    let slo_pct = if slo_total > 0 {
        (snap.request_slo_met_total as f64 / slo_total as f64) * 100.0
    } else {
        100.0
    };
    let max_wait = waits_ms.into_iter().fold(0.0_f64, f64::max);

    ScenarioMetrics {
        policy: policy_label.to_string(),
        workload: workload_name.to_string(),
        split: split.to_string(),
        seed,
        requests_total: total_requests,
        requests_completed: snap.requests_completed,
        workflows_total: wf_spans.len(),
        wall_time_ms: wall_ms,
        output_throughput_tok_s: snap.generated_tokens_total as f64 / (wall_us as f64 / 1e6),
        wct_p50_ms: percentile_f64(&wcts_ms, 0.50),
        wct_p95_ms: percentile_f64(&wcts_ms, 0.95),
        wct_p99_ms: percentile_f64(&wcts_ms, 0.99),
        ttft_p50_ms: percentile_f64(&ttfts_ms, 0.50),
        ttft_p95_ms: percentile_f64(&ttfts_ms, 0.95),
        ttft_p99_ms: percentile_f64(&ttfts_ms, 0.99),
        tpot_p50_ms: percentile_f64(&tpots_ms, 0.50),
        tpot_p95_ms: percentile_f64(&tpots_ms, 0.95),
        tpot_p99_ms: percentile_f64(&tpots_ms, 0.99),
        slo_attainment_pct: slo_pct,
        global_goodput_pct: snap.slo_goodput_ratio * 100.0,
        jain_fairness_index: jain,
        max_wait_ms: max_wait,
        prefill_tokens_computed: snap.prefill_tokens_computed_total,
        prefix_cached_tokens_reused: snap.prefix_cached_tokens_reused,
        coalesced_tokens_avoided: snap.coalesced_tokens_avoided_total,
        redundant_prefill_tokens: snap.redundant_prefill_tokens_total,
        kv_evictions_total: snap.kv_evictions_total,
        preemptions_total: snap.preemptions_total,
        starvation_promotions_total: snap.starvation_promotions_total,
        action_independent: snap.policy_action_independent_total,
        action_coalesce: snap.policy_action_coalesce_total,
        action_cache_batch: snap.policy_action_cache_batch_total,
        action_critical_path: snap.policy_action_critical_path_total,
        action_defer: snap.policy_action_defer_total,
        action_predictive_retain: snap.policy_action_predictive_retain_total,
        sched_step_p50_us: snap.scheduler_step_us.p50_us,
        sched_step_p99_us: snap.scheduler_step_us.p99_us,
    }
}

/// Part A: Verifies `A40_48GB_CALIBRATED` accuracy against actual physical A40 `EXP-14` measurements.
fn run_calibration_verification() -> Result<CalibrationReport> {
    #[derive(Deserialize)]
    struct Exp14Stat {
        p50: f64,
    }
    #[derive(Deserialize)]
    struct Exp14Workload {
        wall_ms: f64,
        ttft_ms: Exp14Stat,
        tpot_ms: Exp14Stat,
        telemetry_delta: serde_json::Value,
    }
    #[derive(Deserialize)]
    struct Exp14File {
        workloads: BTreeMap<String, serde_json::Value>,
    }

    let verify_model = |preset: ModelPreset, path: &str| -> Result<Vec<CalibrationRow>> {
        let mut rows = Vec::new();
        let raw = fs::read_to_string(path)
            .with_context(|| format!("reading physical A40 calibration file {path}"))?;
        let parsed: Exp14File = serde_json::from_str(&raw)?;
        let specs = [
            ("cold_concurrency_c1", 1usize),
            ("cold_concurrency_c8", 8),
            ("cold_concurrency_c16", 16),
            ("cold_concurrency_c32", 32),
            ("cold_concurrency_c64", 64),
            ("shared_prefix_burst_c16", 16),
            ("shared_prefix_burst_c32", 32),
            ("mixed_prefill_decode", 24),
        ];
        for (wname, conc) in specs {
            let Some(val) = parsed.workloads.get(wname) else {
                continue;
            };
            let w: Exp14Workload = serde_json::from_value(val.clone())?;
            let gen_tok_total = w.telemetry_delta["generated_tokens_total"]
                .as_u64()
                .unwrap_or((conc * 39) as u64);
            let prompt_tok_total = w.telemetry_delta["prompt_tokens_total"]
                .as_u64()
                .unwrap_or((conc * 321) as u64);
            let avg_gen = (gen_tok_total as usize / conc.max(1)).clamp(12, 48);
            let avg_prompt = (prompt_tok_total as usize / conc.max(1)).max(128);
            let mut rng = StdRng::seed_from_u64(42);
            let mut items = Vec::with_capacity(conc);
            let shared_prefix = gen_tokens(
                &mut rng,
                avg_prompt.saturating_sub(48).max(128),
                100,
                10_000,
            );
            for i in 0..conc {
                let (toks, req_gen, arr_us) = if wname.starts_with("shared_prefix_burst") {
                    let tail_len = avg_prompt.saturating_sub(shared_prefix.len()).max(32);
                    (
                        [shared_prefix.clone(), gen_tokens(&mut rng, tail_len, 10000, 20000)]
                            .concat(),
                        avg_gen,
                        0,
                    )
                } else if wname == "mixed_prefill_decode" {
                    if i < 8 {
                        (
                            gen_tokens(&mut rng, 160, 100 + (i as u32) * 1000, 500 + (i as u32) * 1000),
                            40,
                            0,
                        )
                    } else {
                        (
                            gen_tokens(&mut rng, 740, 10_000 + (i as u32) * 1000, 11_000 + (i as u32) * 1000),
                            12,
                            120_000 + ((i - 8) as u64) * 30_000,
                        )
                    }
                } else {
                    // Cold requests share only ~16 token chat framing in EXP-14
                    let head = shared_prefix[..16.min(shared_prefix.len())].to_vec();
                    (
                        [
                            head,
                            gen_tokens(&mut rng, avg_prompt.saturating_sub(16), 20000, 50000),
                        ]
                        .concat(),
                        avg_gen,
                        0,
                    )
                };
                items.push(ArrivalItem {
                    arrival_us: arr_us,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: format!("cal-{wname}-{i}"),
                    req: make_req(format!("r-{i}"), toks, req_gen, AgentMetadata::default()),
                });
            }
            let mut cfg =
                SchedulerConfig::default().with_policy(SchedulingPolicy::UnconditionalCoalescing);
            if wname == "mixed_prefill_decode" {
                // Match EXP-14 server default (`--chunked-prefill-policy adaptive`, budget 2048).
                cfg.max_prefill_tokens_per_step = 2048;
            }
            let sim = run_discrete_event_scenario(
                preset,
                4096,
                cfg,
                items,
                "unconditional_coalescing",
                wname,
                "calibration",
                42,
            );
            rows.push(CalibrationRow {
                model: preset.name().to_string(),
                workload: wname.to_string(),
                concurrency: conc,
                actual_ttft_p50_ms: w.ttft_ms.p50,
                sim_ttft_p50_ms: sim.ttft_p50_ms,
                ttft_rel_err_pct: ((sim.ttft_p50_ms - w.ttft_ms.p50).abs() / w.ttft_ms.p50.max(0.1)) * 100.0,
                actual_tpot_p50_ms: w.tpot_ms.p50,
                sim_tpot_p50_ms: sim.tpot_p50_ms,
                tpot_rel_err_pct: ((sim.tpot_p50_ms - w.tpot_ms.p50).abs() / w.tpot_ms.p50.max(0.1)) * 100.0,
                actual_wall_ms: w.wall_ms,
                sim_wall_ms: sim.wall_time_ms,
                wall_rel_err_pct: ((sim.wall_time_ms - w.wall_ms).abs() / w.wall_ms.max(0.1)) * 100.0,
            });
        }
        Ok(rows)
    };

    let q8 = verify_model(
        ModelPreset::Qwen3_8B,
        "results/runpod_a40_exp14/exp14_8b_cuda_graphs_full.json",
    )?;
    let q06 = verify_model(
        ModelPreset::Qwen3_0_6B,
        "results/runpod_a40_exp14/exp14_06b_cuda_graphs_full.json",
    )?;
    let all_rows: Vec<&CalibrationRow> = q8.iter().chain(q06.iter()).collect();
    let n = all_rows.len().max(1) as f64;
    Ok(CalibrationReport {
        overall_tpot_mape_pct: all_rows.iter().map(|r| r.tpot_rel_err_pct).sum::<f64>() / n,
        overall_wall_mape_pct: all_rows.iter().map(|r| r.wall_rel_err_pct).sum::<f64>() / n,
        overall_ttft_mape_pct: all_rows.iter().map(|r| r.ttft_rel_err_pct).sum::<f64>() / n,
        qwen3_8b_rows: q8,
        qwen3_0_6b_rows: q06,
    })
}

/// Separate Tuning vs Held-Out Workload Builders
fn build_tuning_workload(name: &str, seed: u64) -> (usize, Vec<ArrivalItem>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut items = Vec::new();
    match name {
        "tune_shared_burst_sweep" => {
            for (g, plen) in [128usize, 512, 1024].into_iter().enumerate() {
                let prefix = gen_tokens(&mut rng, plen, 100, 10_000);
                let arr_us = (g as u64) * 900_000;
                for i in 0..8 {
                    let toks = [prefix.clone(), gen_tokens(&mut rng, 48, 12_000, 30_000)].concat();
                    items.push(ArrivalItem {
                        arrival_us: arr_us,
                        trigger_after_req_id: None,
                        delay_after_trigger_us: 0,
                        workflow_id: format!("tune-burst-g{g}"),
                        req: make_req(format!("tb-{g}-{i}"), toks, 16, AgentMetadata::default()),
                    });
                }
            }
            (4096, items)
        }
        "tune_coding_dag_simple" => {
            for wf in 0..3 {
                let wf_id = format!("tune-dag-{wf}");
                let base = gen_tokens(&mut rng, 384, 200, 20_000);
                let p_id = format!("{wf_id}-plan");
                items.push(ArrivalItem {
                    arrival_us: (wf as u64) * 50_000,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: wf_id.clone(),
                    req: make_req(
                        p_id.clone(),
                        base.clone(),
                        24,
                        AgentMetadata {
                            session_id: Some(wf_id.clone()),
                            workflow_id: Some(wf_id.clone()),
                            expected_followup: true,
                            ..Default::default()
                        },
                    ),
                });
                let mut child_ids = Vec::new();
                for (w, out_tok) in [64usize, 16, 16].into_iter().enumerate() {
                    let cid = format!("{wf_id}-w{w}");
                    child_ids.push(cid.clone());
                    items.push(ArrivalItem {
                        arrival_us: 0,
                        trigger_after_req_id: None,
                        delay_after_trigger_us: 0,
                        workflow_id: wf_id.clone(),
                        req: make_req(
                            cid,
                            [base.clone(), gen_tokens(&mut rng, 96, 20_000, 40_000)].concat(),
                            out_tok,
                            AgentMetadata {
                                session_id: Some(wf_id.clone()),
                                workflow_id: Some(wf_id.clone()),
                                dependency_ids: vec![p_id.clone()],
                                ..Default::default()
                            },
                        ),
                    });
                }
                items.push(ArrivalItem {
                    arrival_us: 0,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: wf_id.clone(),
                    req: make_req(
                        format!("{wf_id}-synth"),
                        [base, gen_tokens(&mut rng, 128, 40_000, 50_000)].concat(),
                        20,
                        AgentMetadata {
                            session_id: Some(wf_id.clone()),
                            workflow_id: Some(wf_id),
                            dependency_ids: child_ids,
                            ..Default::default()
                        },
                    ),
                });
            }
            (4096, items)
        }
        "tune_tool_pause_basic" => {
            for s in 0..8 {
                let wf_id = format!("tune-tool-{s}");
                let sys_ctx = gen_tokens(&mut rng, 512, 500, 15_000);
                let t1 = format!("{wf_id}-t1");
                items.push(ArrivalItem {
                    arrival_us: (s as u64) * 30_000,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: wf_id.clone(),
                    req: make_req(
                        t1.clone(),
                        sys_ctx.clone(),
                        12,
                        AgentMetadata {
                            session_id: Some(wf_id.clone()),
                            workflow_id: Some(wf_id.clone()),
                            expected_tool_pause_ms: Some(400),
                            expected_followup: true,
                            ..Default::default()
                        },
                    ),
                });
                items.push(ArrivalItem {
                    arrival_us: 0,
                    trigger_after_req_id: Some(t1),
                    delay_after_trigger_us: 400_000,
                    workflow_id: wf_id.clone(),
                    req: make_req(
                        format!("{wf_id}-t2"),
                        [sys_ctx, gen_tokens(&mut rng, 48, 15_000, 30_000)].concat(),
                        16,
                        AgentMetadata {
                            session_id: Some(wf_id.clone()),
                            workflow_id: Some(wf_id),
                            ..Default::default()
                        },
                    ),
                });
            }
            // Add competing cold request noise so RadixCache sees pressure
            for n in 0..10 {
                items.push(ArrivalItem {
                    arrival_us: 350_000 + (n as u64) * 40_000,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: format!("tune-noise-{n}"),
                    req: make_req(
                        format!("tn-{n}"),
                        gen_tokens(&mut rng, 480, 30_000, 60_000),
                        10,
                        AgentMetadata::default(),
                    ),
                });
            }
            (850, items)
        }
        _ => {
            // tune_mixed_slo_basic
            for i in 0..8 {
                items.push(ArrivalItem {
                    arrival_us: 0,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: format!("tune-inter-{i}"),
                    req: make_req(
                        format!("ti-{i}"),
                        gen_tokens(&mut rng, 160, 100, 20_000),
                        24,
                        AgentMetadata {
                            ttft_slo_ms: Some(500),
                            tpot_slo_ms: Some(60),
                            priority: Some(2),
                            ..Default::default()
                        },
                    ),
                });
            }
            for b in 0..6 {
                items.push(ArrivalItem {
                    arrival_us: 250_000 + (b as u64) * 20_000,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: format!("tune-bg-{b}"),
                    req: make_req(
                        format!("tb-{b}"),
                        gen_tokens(&mut rng, 1280, 25_000, 60_000),
                        8,
                        AgentMetadata {
                            ttft_slo_ms: Some(4000),
                            tpot_slo_ms: Some(400),
                            priority: Some(-1),
                            ..Default::default()
                        },
                    ),
                });
            }
            (4096, items)
        }
    }
}

pub fn build_heldout_workload(name: &str, seed: u64) -> (usize, Vec<ArrivalItem>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut items = Vec::new();
    match name {
        "eval_staggered_fanout" => {
            for wave in 0..3 {
                let prefix_len = match wave {
                    0 => 768,
                    1 => 512,
                    _ => 128,
                };
                let prefix = gen_tokens(&mut rng, prefix_len, 100, 15_000);
                let base_arr = (wave as u64) * 1_100_000;
                for i in 0..14 {
                    let jitter = rng.random_range(0..=3) * 15_000;
                    let suffix_len = rng.random_range(32..160);
                    items.push(ArrivalItem {
                        arrival_us: base_arr + jitter,
                        trigger_after_req_id: None,
                        delay_after_trigger_us: 0,
                        workflow_id: format!("fanout-w{wave}"),
                        req: make_req(
                            format!("fo-{wave}-{i}"),
                            [prefix.clone(), gen_tokens(&mut rng, suffix_len, 20_000, 50_000)].concat(),
                            16,
                            AgentMetadata {
                                workflow_id: Some(format!("fanout-w{wave}")),
                                session_id: Some(format!("fanout-w{wave}")),
                                expected_followup: true,
                                ..Default::default()
                            },
                        ),
                    });
                }
            }
            (4096, items)
        }
        "eval_asymmetric_agent_dags" => {
            for wf in 0..4 {
                let wf_id = format!("eval-dag-{wf}");
                let base = gen_tokens(&mut rng, 448, 200, 20_000);
                let root = format!("{wf_id}-root");
                items.push(ArrivalItem {
                    arrival_us: (wf as u64) * 80_000,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: wf_id.clone(),
                    req: make_req(
                        root.clone(),
                        base.clone(),
                        16,
                        AgentMetadata {
                            session_id: Some(wf_id.clone()),
                            workflow_id: Some(wf_id.clone()),
                            expected_tool_pause_ms: Some(300),
                            expected_followup: true,
                            ..Default::default()
                        },
                    ),
                });
                // Long asymmetric critical chain (deep branch -> slow worker -> tool -> verify)
                let deep1 = format!("{wf_id}-deep1");
                let deep2 = format!("{wf_id}-deep2");
                items.push(ArrivalItem {
                    arrival_us: 0,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: wf_id.clone(),
                    req: make_req(
                        deep1.clone(),
                        [base.clone(), gen_tokens(&mut rng, 192, 20_000, 35_000)].concat(),
                        40,
                        AgentMetadata {
                            session_id: Some(wf_id.clone()),
                            workflow_id: Some(wf_id.clone()),
                            dependency_ids: vec![root.clone()],
                            expected_tool_pause_ms: Some(350),
                            expected_followup: true,
                            ..Default::default()
                        },
                    ),
                });
                items.push(ArrivalItem {
                    arrival_us: 0,
                    trigger_after_req_id: Some(deep1.clone()),
                    delay_after_trigger_us: 350_000,
                    workflow_id: wf_id.clone(),
                    req: make_req(
                        deep2.clone(),
                        [base.clone(), gen_tokens(&mut rng, 256, 20_000, 35_000)].concat(),
                        32,
                        AgentMetadata {
                            session_id: Some(wf_id.clone()),
                            workflow_id: Some(wf_id.clone()),
                            expected_followup: true,
                            ..Default::default()
                        },
                    ),
                });
                let mut synth_deps = vec![deep1];
                for s in 0..3 {
                    let wid = format!("{wf_id}-fast{s}");
                    synth_deps.push(wid.clone());
                    items.push(ArrivalItem {
                        arrival_us: 0,
                        trigger_after_req_id: None,
                        delay_after_trigger_us: 0,
                        workflow_id: wf_id.clone(),
                        req: make_req(
                            wid,
                            [base.clone(), gen_tokens(&mut rng, 64, 35_000, 50_000)].concat(),
                            10,
                            AgentMetadata {
                                session_id: Some(wf_id.clone()),
                                workflow_id: Some(wf_id.clone()),
                                dependency_ids: vec![root.clone()],
                                ..Default::default()
                            },
                        ),
                    });
                }
                items.push(ArrivalItem {
                    arrival_us: 0,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: wf_id.clone(),
                    req: make_req(
                        format!("{wf_id}-join"),
                        [base, gen_tokens(&mut rng, 160, 50_000, 60_000)].concat(),
                        16,
                        AgentMetadata {
                            session_id: Some(wf_id.clone()),
                            workflow_id: Some(wf_id),
                            dependency_ids: synth_deps,
                            ..Default::default()
                        },
                    ),
                });
            }
            (4096, items)
        }
        "eval_mixed_slo_contention" => {
            for i in 0..10 {
                items.push(ArrivalItem {
                    arrival_us: (i as u64 / 5) * 180_000,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: format!("chat-{i}"),
                    req: make_req(
                        format!("chat-{i}"),
                        gen_tokens(&mut rng, 192, 100, 20_000),
                        24,
                        AgentMetadata {
                            workflow_id: Some(format!("chat-{i}")),
                            ttft_slo_ms: Some(450),
                            tpot_slo_ms: Some(55),
                            priority: Some(3),
                            ..Default::default()
                        },
                    ),
                });
            }
            for b in 0..6 {
                items.push(ArrivalItem {
                    arrival_us: 220_000 + (b as u64) * 40_000,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: format!("batch-{b}"),
                    req: make_req(
                        format!("batch-{b}"),
                        gen_tokens(&mut rng, 1536, 25_000, 60_000),
                        8,
                        AgentMetadata {
                            workflow_id: Some(format!("batch-{b}")),
                            ttft_slo_ms: Some(4500),
                            tpot_slo_ms: Some(450),
                            priority: Some(-2),
                            ..Default::default()
                        },
                    ),
                });
            }
            (4096, items)
        }
        "eval_tight_kv_eviction_storm" => {
            // Tight 300-block (~4800-token) KV budget where 10 tool sessions pause 350ms while heavy cold storm arrives.
            for s in 0..10 {
                let wf_id = format!("kv-tool-{s}");
                let ctx = gen_tokens(&mut rng, 320, 100 + s as u32 * 500, 100 + s as u32 * 500 + 400);
                let t1 = format!("{wf_id}-t1");
                items.push(ArrivalItem {
                    arrival_us: (s as u64) * 20_000,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: wf_id.clone(),
                    req: make_req(
                        t1.clone(),
                        ctx.clone(),
                        10,
                        AgentMetadata {
                            session_id: Some(wf_id.clone()),
                            workflow_id: Some(wf_id.clone()),
                            expected_tool_pause_ms: Some(350),
                            expected_followup: true,
                            ttft_slo_ms: Some(900),
                            ..Default::default()
                        },
                    ),
                });
                items.push(ArrivalItem {
                    arrival_us: 0,
                    trigger_after_req_id: Some(t1),
                    delay_after_trigger_us: 350_000,
                    workflow_id: wf_id.clone(),
                    req: make_req(
                        format!("{wf_id}-t2"),
                        [ctx, gen_tokens(&mut rng, 48, 30_000, 40_000)].concat(),
                        12,
                        AgentMetadata {
                            session_id: Some(wf_id.clone()),
                            workflow_id: Some(wf_id),
                            ttft_slo_ms: Some(900),
                            ..Default::default()
                        },
                    ),
                });
            }
            // Storm of cold disjoint jobs driving KV utilization > 88% during pause window
            for j in 0..10 {
                items.push(ArrivalItem {
                    arrival_us: 260_000 + (j as u64) * 25_000,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: format!("storm-{j}"),
                    req: make_req(
                        format!("storm-{j}"),
                        gen_tokens(&mut rng, 448, 40_000 + j as u32 * 600, 40_000 + j as u32 * 600 + 500),
                        16,
                        AgentMetadata {
                            ttft_slo_ms: Some(3000),
                            tpot_slo_ms: Some(300),
                            ..Default::default()
                        },
                    ),
                });
            }
            (300, items)
        }
        "eval_low_prefix_overlap" => {
            // Negative control: almost no reusable prefix (0-16 shared tokens, distinct bodies).
            for i in 0..24 {
                let len = rng.random_range(128..512);
                items.push(ArrivalItem {
                    arrival_us: (i as u64 / 4) * 150_000,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: format!("lowov-{i}"),
                    req: make_req(
                        format!("lo-{i}"),
                        gen_tokens(&mut rng, len, 1000 + (i as u32) * 1000, 1000 + (i as u32) * 1000 + 900),
                        16,
                        AgentMetadata::default(),
                    ),
                });
            }
            (4096, items)
        }
        "eval_metadata_free_openai" => {
            // Standard OpenAI clients (no agent_metadata) with moderate shared system prompt + varied bodies.
            let sys_a = gen_tokens(&mut rng, 320, 100, 5000);
            let sys_b = gen_tokens(&mut rng, 256, 5000, 10_000);
            for i in 0..24 {
                let len = rng.random_range(64..256);
                let toks = match i % 3 {
                    0 => [sys_a.clone(), gen_tokens(&mut rng, len, 10_000, 50_000)].concat(),
                    1 => [sys_b.clone(), gen_tokens(&mut rng, len, 10_000, 50_000)].concat(),
                    _ => gen_tokens(&mut rng, len + 160, 20_000, 60_000),
                };
                items.push(ArrivalItem {
                    arrival_us: (i as u64 / 6) * 200_000,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: format!("openai-{i}"),
                    req: make_req(format!("oai-{i}"), toks, 20, AgentMetadata::default()),
                });
            }
            (4096, items)
        }
        _ => {
            // eval_starvation_stress
            for v in 0..4 {
                items.push(ArrivalItem {
                    arrival_us: 0,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: format!("victim-{v}"),
                    req: make_req(
                        format!("vic-{v}"),
                        gen_tokens(&mut rng, 192, 100 + v as u32 * 400, 400 + v as u32 * 400),
                        12,
                        AgentMetadata {
                            workflow_id: Some(format!("victim-{v}")),
                            priority: Some(-8),
                            ..Default::default()
                        },
                    ),
                });
            }
            let hi_prefix = gen_tokens(&mut rng, 320, 10_000, 20_000);
            for h in 0..28 {
                items.push(ArrivalItem {
                    arrival_us: (h as u64 / 3) * 140_000,
                    trigger_after_req_id: None,
                    delay_after_trigger_us: 0,
                    workflow_id: format!("hi-{h}"),
                    req: make_req(
                        format!("hi-{h}"),
                        [hi_prefix.clone(), gen_tokens(&mut rng, 64, 20_000, 50_000)].concat(),
                        16,
                        AgentMetadata {
                            workflow_id: Some(format!("hi-{h}")),
                            priority: Some(8),
                            ..Default::default()
                        },
                    ),
                });
            }
            (4096, items)
        }
    }
}

fn tuning_workloads() -> [&'static str; 4] {
    [
        "tune_shared_burst_sweep",
        "tune_coding_dag_simple",
        "tune_tool_pause_basic",
        "tune_mixed_slo_basic",
    ]
}

fn heldout_workloads() -> [&'static str; 7] {
    [
        "eval_staggered_fanout",
        "eval_asymmetric_agent_dags",
        "eval_mixed_slo_contention",
        "eval_tight_kv_eviction_storm",
        "eval_low_prefix_overlap",
        "eval_metadata_free_openai",
        "eval_starvation_stress",
    ]
}

fn run_sensitivity_suite(seeds: usize) -> Vec<SensitivityRow> {
    let target_workloads = [
        "eval_staggered_fanout",
        "eval_asymmetric_agent_dags",
        "eval_mixed_slo_contention",
        "eval_tight_kv_eviction_storm",
        "eval_starvation_stress",
    ];
    let scales = [(0.5, "0.5x"), (0.75, "0.75x"), (1.0, "1.0x"), (1.25, "1.25x"), (1.5, "1.5x")];
    let kv_levels = [
        (0.68, "0.68"),
        (0.75, "0.75"),
        (0.82, "0.82"),
        (0.88, "0.88"),
        (0.94, "0.94"),
    ];
    let mut rows = Vec::new();
    let sens_seeds = seeds.clamp(1, 3);

    for (mult, label) in scales {
        for w in target_workloads {
            for s in 0..sens_seeds {
                let seed = 5000 + s as u64;
                let (kv_cap, items) = build_heldout_workload(w, seed);

                let mut c1 = SchedulerConfig::default().with_policy(SchedulingPolicy::AdaptiveCostAware);
                c1.acaas.coalesce_margin_us *= mult;
                let m1 = run_discrete_event_scenario(ModelPreset::Qwen3_8B, kv_cap, c1.clone(), items.clone(), "acaas", w, "sensitivity", seed);
                rows.push(SensitivityRow {
                    parameter: "coalesce_margin_us".to_string(),
                    scale_label: label.to_string(),
                    param_value: c1.acaas.coalesce_margin_us,
                    workload: w.to_string(),
                    metrics: m1,
                });

                let mut c2 = SchedulerConfig::default().with_policy(SchedulingPolicy::AdaptiveCostAware);
                c2.acaas.wave_congestion_weight *= mult;
                let m2 = run_discrete_event_scenario(ModelPreset::Qwen3_8B, kv_cap, c2.clone(), items.clone(), "acaas", w, "sensitivity", seed);
                rows.push(SensitivityRow {
                    parameter: "wave_congestion_weight".to_string(),
                    scale_label: label.to_string(),
                    param_value: c2.acaas.wave_congestion_weight,
                    workload: w.to_string(),
                    metrics: m2,
                });

                let mut c3 = SchedulerConfig::default().with_policy(SchedulingPolicy::AdaptiveCostAware);
                c3.acaas.starvation_horizon_ms *= mult;
                let m3 = run_discrete_event_scenario(ModelPreset::Qwen3_8B, kv_cap, c3.clone(), items.clone(), "acaas", w, "sensitivity", seed);
                rows.push(SensitivityRow {
                    parameter: "starvation_horizon_ms".to_string(),
                    scale_label: label.to_string(),
                    param_value: c3.acaas.starvation_horizon_ms,
                    workload: w.to_string(),
                    metrics: m3,
                });

                let mut c4 = SchedulerConfig::default().with_policy(SchedulingPolicy::AdaptiveCostAware);
                c4.acaas.tool_ttl_scale *= mult;
                let m4 = run_discrete_event_scenario(ModelPreset::Qwen3_8B, kv_cap, c4.clone(), items, "acaas", w, "sensitivity", seed);
                rows.push(SensitivityRow {
                    parameter: "tool_ttl_scale".to_string(),
                    scale_label: label.to_string(),
                    param_value: c4.acaas.tool_ttl_scale,
                    workload: w.to_string(),
                    metrics: m4,
                });
            }
        }
    }

    for (thresh, label) in kv_levels {
        for w in ["eval_tight_kv_eviction_storm", "eval_mixed_slo_contention"] {
            for s in 0..sens_seeds {
                let seed = 5000 + s as u64;
                let (kv_cap, items) = build_heldout_workload(w, seed);
                let mut cfg = SchedulerConfig::default().with_policy(SchedulingPolicy::AdaptiveCostAware);
                cfg.acaas.kv_defer_threshold = thresh;
                let m = run_discrete_event_scenario(ModelPreset::Qwen3_8B, kv_cap, cfg, items, "acaas", w, "sensitivity", seed);
                rows.push(SensitivityRow {
                    parameter: "kv_defer_threshold".to_string(),
                    scale_label: label.to_string(),
                    param_value: thresh,
                    workload: w.to_string(),
                    metrics: m,
                });
            }
        }
    }
    rows
}

fn run_ablation_suite_phase4(seeds: usize) -> Vec<AblationRow> {
    let ablations = [
        "full_acaas",
        "no_cost_gated_coalesce",
        "no_tpot_kv_deferral",
        "no_critical_path",
        "no_tool_retention",
        "no_lpm_affinity",
        "no_starvation_aging",
    ];
    let ab_seeds = seeds.clamp(1, 3);
    let mut rows = Vec::new();
    for var in ablations {
        for w in heldout_workloads() {
            for s in 0..ab_seeds {
                let seed = 7000 + s as u64;
                let (kv_cap, items) = build_heldout_workload(w, seed);
                let mut cfg = SchedulerConfig::default().with_policy(SchedulingPolicy::AdaptiveCostAware);
                if w == "eval_starvation_stress" || w == "eval_asymmetric_agent_dags" {
                    cfg.max_batch_size = 6;
                    cfg.max_prefill_tokens_per_step = 512;
                }
                match var {
                    "no_cost_gated_coalesce" => cfg.coalesce.enabled = false,
                    "no_tpot_kv_deferral" => {
                        cfg.acaas.kv_defer_threshold = 1.01;
                        cfg.acaas.tpot_slo_guard_ratio = 100.0;
                    }
                    "no_critical_path" => cfg.acaas.w_critical_path = 0.0,
                    "no_tool_retention" => {
                        cfg.enable_predictive_retention = false;
                        cfg.acaas.tool_ttl_scale = 0.0;
                    }
                    "no_lpm_affinity" => cfg.acaas.w_cache_affinity = 0.0,
                    "no_starvation_aging" => {
                        cfg.acaas.w_aging = 0.0;
                        cfg.acaas.max_wait_before_promote_ms = 600_000;
                    }
                    _ => {}
                }
                let m = run_discrete_event_scenario(
                    ModelPreset::Qwen3_8B,
                    kv_cap,
                    cfg,
                    items,
                    var,
                    w,
                    "ablation",
                    seed,
                );
                rows.push(AblationRow {
                    variant: var.to_string(),
                    workload: w.to_string(),
                    metrics: m,
                });
            }
        }
    }
    rows
}

fn run_local_real_executor_validation() -> Result<Vec<LocalRealExecRow>> {
    let policies = [
        SchedulingPolicy::Fifo,
        SchedulingPolicy::LongestPrefixMatch,
        SchedulingPolicy::UnconditionalCoalescing,
        SchedulingPolicy::AdaptiveCostAware,
    ];
    let shared: Vec<u32> = (10..138).collect();
    let mut baseline_outputs: Option<Vec<Vec<u32>>> = None;
    let mut rows = Vec::new();

    for policy in policies {
        let exec = PagedCandleQwen3Executor::new_tiny_deterministic(
            CandleDeviceKind::Cpu,
            512,
            512,
            16,
        )?;
        let mut cfg = SchedulerConfig::default().with_policy(policy);
        cfg.block_size_tokens = 16;
        cfg.model_id = "TinyTest".to_string();
        cfg.cost_model = HardwareCostModel::for_preset_a40(ModelPreset::TinyTest);
        let pool = BlockPool::new(ModelPreset::TinyTest.block_config(512, 16), cfg.kv_high_watermark);
        let metrics = Arc::new(MetricsRegistry::default());
        let mut sched = ContinuousBatchScheduler::new(cfg, pool, metrics.clone(), true);

        let mut rxs = Vec::new();
        let t0 = Instant::now();
        for i in 0..8 {
            let mut toks = shared.clone();
            toks.extend((200 + (i as u32) * 16)..(200 + (i as u32) * 16 + 16));
            let (tx, rx) = mpsc::unbounded_channel();
            sched.admit(PendingSubmission {
                req: InferenceRequest {
                    request_id: format!("real-{i}"),
                    prompt_tokens: toks,
                    sampling: SamplingParams {
                        temperature: 0.0,
                        top_p: 1.0,
                        max_tokens: 6,
                    },
                    eos_token_id: 511,
                    agent: AgentMetadata::default(),
                },
                tx,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                submitted_at: Instant::now(),
            });
            rxs.push(rx);
        }
        while let Some(prep) = sched.prepare_step() {
            let out = exec.execute_step(&prep.batch)?;
            sched.commit_step(&prep, out);
        }
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut outs = Vec::with_capacity(rxs.len());
        for mut rx in rxs {
            let mut seq_toks = Vec::new();
            while let Ok(ev) = rx.try_recv() {
                if let TokenEvent::Token { token_id, .. } = ev {
                    seq_toks.push(token_id);
                }
            }
            outs.push(seq_toks);
        }
        let greedy_match = match &baseline_outputs {
            None => {
                baseline_outputs = Some(outs);
                true
            }
            Some(base) => base == &outs,
        };
        let snap = metrics.snapshot();
        rows.push(LocalRealExecRow {
            backend: exec.backend_info().name,
            policy: policy_name(policy).to_string(),
            requests: 8,
            wall_time_ms: wall_ms,
            greedy_tokens_match_fifo: greedy_match,
            prefill_tokens_computed: snap.prefill_tokens_computed_total,
            cached_tokens_reused: snap.prefix_cached_tokens_reused,
            coalesced_tokens_avoided: snap.coalesced_tokens_avoided_total,
            redundant_prefill_tokens: snap.redundant_prefill_tokens_total,
            sched_step_p50_us: snap.scheduler_step_us.p50_us,
        });
    }
    Ok(rows)
}

pub fn run_phase4_eval(output_dir: &Path, seeds: usize) -> Result<()> {
    fs::create_dir_all(output_dir)?;

    println!("[EXP-15 Part A] Verifying A40_48GB_CALIBRATED fit against physical A40 EXP-14...");
    let calibration = run_calibration_verification()?;
    println!(
        "  Calibration MAPE: TPOT={:.2}%, Wall={:.2}%, TTFT={:.2}%",
        calibration.overall_tpot_mape_pct,
        calibration.overall_wall_mape_pct,
        calibration.overall_ttft_mape_pct
    );
    fs::write(
        output_dir.join("calibration_fit.json"),
        serde_json::to_string_pretty(&calibration)?,
    )?;

    println!("[EXP-15 Part B] Running separate 4-workload Tuning Suite (3 seeds × 7 policies)...");
    let tune_seeds = seeds.clamp(1, 3);
    let mut tuning_rows = Vec::new();
    for w in tuning_workloads() {
        for s in 0..tune_seeds {
            let seed = 100 + s as u64;
            let (kv_cap, items) = build_tuning_workload(w, seed);
            for p in all_policies() {
                let mut cfg = SchedulerConfig::default().with_policy(p);
                if w == "eval_starvation_stress" {
                    cfg.max_batch_size = 8;
                }
                let m = run_discrete_event_scenario(
                    ModelPreset::Qwen3_8B,
                    kv_cap,
                    cfg,
                    items.clone(),
                    policy_name(p),
                    w,
                    "tuning",
                    seed,
                );
                tuning_rows.push(m);
            }
        }
    }
    fs::write(
        output_dir.join("tuning_results.json"),
        serde_json::to_string_pretty(&tuning_rows)?,
    )?;

    println!("[EXP-15 Part C] Running Held-Out Evaluation Suite ({seeds} seeds × 7 workloads × 7 policies)...");
    let mut heldout_rows = Vec::new();
    for w in heldout_workloads() {
        for s in 0..seeds.max(1) {
            let seed = 1001 + s as u64;
            let (kv_cap, items) = build_heldout_workload(w, seed);
            for p in all_policies() {
                let mut cfg = SchedulerConfig::default().with_policy(p);
                if w == "eval_starvation_stress" || w == "eval_asymmetric_agent_dags" {
                    cfg.max_batch_size = 6;
                    cfg.max_prefill_tokens_per_step = 512;
                }
                let m = run_discrete_event_scenario(
                    ModelPreset::Qwen3_8B,
                    kv_cap,
                    cfg,
                    items.clone(),
                    policy_name(p),
                    w,
                    "heldout",
                    seed,
                );
                heldout_rows.push(m);
            }
        }
    }
    fs::write(
        output_dir.join("heldout_results.json"),
        serde_json::to_string_pretty(&heldout_rows)?,
    )?;

    println!("[EXP-15 Part D] Running Sensitivity & Component Ablation Studies...");
    let sens_rows = run_sensitivity_suite(seeds);
    fs::write(
        output_dir.join("sensitivity_results.json"),
        serde_json::to_string_pretty(&sens_rows)?,
    )?;
    let ab_rows = run_ablation_suite_phase4(seeds);
    fs::write(
        output_dir.join("ablation_results.json"),
        serde_json::to_string_pretty(&ab_rows)?,
    )?;

    println!("[EXP-15 Part E] Running local real tensor executor validation (PagedCandleQwen3 TinyTest)...");
    let real_rows = run_local_real_executor_validation()?;
    fs::write(
        output_dir.join("local_real_executor_validation.json"),
        serde_json::to_string_pretty(&real_rows)?,
    )?;

    println!("EXP-15 complete! Saved artifacts under {}", output_dir.display());
    Ok(())
}

#[derive(Debug, Serialize)]
pub struct AcaasParityVector {
    pub case_name: &'static str,
    pub cost_model: HardwareCostModel,
    pub req: inference_scheduler::RequestObservation,
    pub leader: inference_scheduler::ActiveLeaderObservation,
    pub sys: inference_scheduler::SystemObservation,
    pub coalesce_eval: inference_scheduler::CoalesceEval,
    pub admission_eval: inference_scheduler::AdmissionEval,
    pub retention_bonus: u64,
}

/// Emits 15 deterministic reference evaluation vectors for cross-language parity verification
/// between Rust `AcaasDecisionEngine` and the Python `vllm_acaas` plugin.
pub fn export_acaas_parity_vectors() -> Result<String> {
    use inference_scheduler::{
        AcaasDecisionEngine, ActiveLeaderObservation, AgentSchedulingPolicy, RequestObservation,
        SystemObservation,
    };

    let engine = AcaasDecisionEngine::default();
    let cost_8b = HardwareCostModel::a40_qwen3_8b();
    let cost_06b = HardwareCostModel::a40_qwen3_0_6b();

    let cases: Vec<(&'static str, HardwareCostModel, RequestObservation, ActiveLeaderObservation, SystemObservation)> = vec![
        (
            "burst_long_prefix_saturated",
            cost_8b,
            RequestObservation { prompt_tokens: 1500, uncached_tokens: 1500, ..Default::default() },
            ActiveLeaderObservation { seq_id: 1, shared_tokens: 1024, remaining_tokens_to_shared: 512, waiting_followers: 4 },
            SystemObservation { gpu_batch_occupancy: 0.25, kv_memory_pressure: 0.35, queued_prefill_tokens: 4096, avg_step_ms: 35.0, ..Default::default() },
        ),
        (
            "short_prefix_high_congestion_reject",
            cost_8b,
            RequestObservation { prompt_tokens: 256, uncached_tokens: 256, ..Default::default() },
            ActiveLeaderObservation { seq_id: 2, shared_tokens: 64, remaining_tokens_to_shared: 64, waiting_followers: 30 },
            SystemObservation { gpu_batch_occupancy: 0.85, kv_memory_pressure: 0.86, queued_prefill_tokens: 512, avg_step_ms: 48.0, ..Default::default() },
        ),
        (
            "tight_ttft_slo_bypass",
            cost_8b,
            RequestObservation { prompt_tokens: 1200, uncached_tokens: 1200, request_age_ms: 80, ttft_slo_ms: Some(150), has_agent_hints: true, ..Default::default() },
            ActiveLeaderObservation { seq_id: 3, shared_tokens: 1024, remaining_tokens_to_shared: 800, waiting_followers: 1 },
            SystemObservation { gpu_batch_occupancy: 0.2, kv_memory_pressure: 0.3, queued_prefill_tokens: 1500, avg_step_ms: 30.0, ..Default::default() },
        ),
        (
            "kv_pressure_block_coalesce",
            cost_8b,
            RequestObservation { prompt_tokens: 1024, uncached_tokens: 1024, ..Default::default() },
            ActiveLeaderObservation { seq_id: 4, shared_tokens: 512, remaining_tokens_to_shared: 256, waiting_followers: 2 },
            SystemObservation { gpu_batch_occupancy: 0.4, kv_memory_pressure: 0.91, running_decode_count: 8, avg_active_kv_tokens: 800, queued_prefill_tokens: 1024, avg_step_ms: 40.0, ..Default::default() },
        ),
        (
            "tpot_slo_defer_cold_prefill",
            cost_8b,
            RequestObservation { prompt_tokens: 1536, uncached_tokens: 1536, request_age_ms: 40, user_priority: -2, has_agent_hints: true, ..Default::default() },
            ActiveLeaderObservation { seq_id: 5, shared_tokens: 0, remaining_tokens_to_shared: 0, waiting_followers: 0 },
            SystemObservation { gpu_batch_occupancy: 0.5, kv_memory_pressure: 0.5, running_decode_count: 16, avg_active_kv_tokens: 450, min_active_tpot_slo_us: Some(45_000), avg_step_ms: 38.0, ..Default::default() },
        ),
        (
            "tpot_slo_bounded_chunk_cap",
            cost_8b,
            RequestObservation { prompt_tokens: 1536, uncached_tokens: 1536, request_age_ms: 50, user_priority: 1, has_agent_hints: true, ..Default::default() },
            ActiveLeaderObservation { seq_id: 6, shared_tokens: 0, remaining_tokens_to_shared: 0, waiting_followers: 0 },
            SystemObservation { gpu_batch_occupancy: 0.3, kv_memory_pressure: 0.4, running_decode_count: 8, avg_active_kv_tokens: 300, min_active_tpot_slo_us: Some(80_000), avg_step_ms: 35.0, ..Default::default() },
        ),
        (
            "starvation_hard_promote",
            cost_8b,
            RequestObservation { prompt_tokens: 1024, uncached_tokens: 1024, request_age_ms: 2150, user_priority: -8, has_agent_hints: true, ..Default::default() },
            ActiveLeaderObservation { seq_id: 7, shared_tokens: 512, remaining_tokens_to_shared: 256, waiting_followers: 2 },
            SystemObservation { gpu_batch_occupancy: 0.6, kv_memory_pressure: 0.85, running_decode_count: 12, avg_active_kv_tokens: 500, min_active_tpot_slo_us: Some(42_000), avg_step_ms: 40.0, ..Default::default() },
        ),
        (
            "critical_path_dag_root",
            cost_8b,
            RequestObservation { prompt_tokens: 768, warm_cache_tokens: 128, uncached_tokens: 640, request_age_ms: 25, critical_path_tokens: 2048, pending_descendants: 4, expected_followup: true, expected_tool_pause_ms: Some(400), has_agent_hints: true, ..Default::default() },
            ActiveLeaderObservation { seq_id: 8, shared_tokens: 256, remaining_tokens_to_shared: 128, waiting_followers: 0 },
            SystemObservation { gpu_batch_occupancy: 0.2, kv_memory_pressure: 0.55, avg_step_ms: 35.0, queued_prefill_tokens: 1024, ..Default::default() },
        ),
        (
            "warm_cache_batch_high_hit",
            cost_8b,
            RequestObservation { prompt_tokens: 1024, warm_cache_tokens: 896, uncached_tokens: 128, request_age_ms: 15, ..Default::default() },
            ActiveLeaderObservation { seq_id: 9, shared_tokens: 0, remaining_tokens_to_shared: 0, waiting_followers: 0 },
            SystemObservation { gpu_batch_occupancy: 0.35, kv_memory_pressure: 0.60, avg_step_ms: 34.0, ..Default::default() },
        ),
        (
            "tool_retention_mid_pressure_decay",
            cost_8b,
            RequestObservation { prompt_tokens: 512, uncached_tokens: 512, expected_tool_pause_ms: Some(800), pending_descendants: 2, expected_followup: true, has_agent_hints: true, ..Default::default() },
            ActiveLeaderObservation { seq_id: 10, shared_tokens: 0, remaining_tokens_to_shared: 0, waiting_followers: 0 },
            SystemObservation { kv_memory_pressure: 0.76, avg_step_ms: 32.0, ..Default::default() },
        ),
        (
            "tool_retention_high_pressure_zero",
            cost_8b,
            RequestObservation { prompt_tokens: 512, uncached_tokens: 512, expected_tool_pause_ms: Some(800), pending_descendants: 3, expected_followup: true, has_agent_hints: true, ..Default::default() },
            ActiveLeaderObservation { seq_id: 11, shared_tokens: 0, remaining_tokens_to_shared: 0, waiting_followers: 0 },
            SystemObservation { kv_memory_pressure: 0.89, avg_step_ms: 32.0, ..Default::default() },
        ),
        (
            "metadata_free_openai_standard",
            cost_8b,
            RequestObservation { prompt_tokens: 384, warm_cache_tokens: 64, uncached_tokens: 320, request_age_ms: 120, has_agent_hints: false, ..Default::default() },
            ActiveLeaderObservation { seq_id: 12, shared_tokens: 256, remaining_tokens_to_shared: 128, waiting_followers: 1 },
            SystemObservation { gpu_batch_occupancy: 0.10, kv_memory_pressure: 0.25, queued_prefill_tokens: 128, avg_step_ms: 31.0, ..Default::default() },
        ),
        (
            "qwen3_06b_unsaturated_pipe",
            cost_06b,
            RequestObservation { prompt_tokens: 192, uncached_tokens: 192, request_age_ms: 5, ..Default::default() },
            ActiveLeaderObservation { seq_id: 13, shared_tokens: 128, remaining_tokens_to_shared: 128, waiting_followers: 0 },
            SystemObservation { gpu_batch_occupancy: 0.05, kv_memory_pressure: 0.15, queued_prefill_tokens: 32, avg_step_ms: 6.0, ..Default::default() },
        ),
        (
            "kv_pressure_defer_cold",
            cost_8b,
            RequestObservation { prompt_tokens: 512, uncached_tokens: 512, request_age_ms: 50, ..Default::default() },
            ActiveLeaderObservation { seq_id: 14, shared_tokens: 0, remaining_tokens_to_shared: 0, waiting_followers: 0 },
            SystemObservation { gpu_batch_occupancy: 0.45, kv_memory_pressure: 0.84, running_decode_count: 6, avg_active_kv_tokens: 900, avg_step_ms: 42.0, ..Default::default() },
        ),
        (
            "overdue_ttft_slo_urgency",
            cost_8b,
            RequestObservation { prompt_tokens: 640, warm_cache_tokens: 256, uncached_tokens: 384, request_age_ms: 550, ttft_slo_ms: Some(500), has_agent_hints: true, ..Default::default() },
            ActiveLeaderObservation { seq_id: 15, shared_tokens: 0, remaining_tokens_to_shared: 0, waiting_followers: 0 },
            SystemObservation { gpu_batch_occupancy: 0.30, kv_memory_pressure: 0.45, running_decode_count: 4, avg_active_kv_tokens: 300, avg_step_ms: 33.0, ..Default::default() },
        ),
    ];

    let vectors: Vec<AcaasParityVector> = cases
        .into_iter()
        .map(|(case_name, cost_model, req, leader, sys)| AcaasParityVector {
            case_name,
            cost_model,
            req,
            leader,
            sys,
            coalesce_eval: AgentSchedulingPolicy::evaluate_coalesce(&engine, &req, &leader, &sys, &cost_model),
            admission_eval: AgentSchedulingPolicy::evaluate_admission(&engine, &req, &sys, &cost_model),
            retention_bonus: AgentSchedulingPolicy::compute_retention_bonus(&engine, &req, &sys),
        })
        .collect();
    Ok(serde_json::to_string_pretty(&vectors)?)
}
