use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use inference_agent::AgentNodeState;
use inference_executor::ModelExecutor;
use inference_memory::BlockPool;
use inference_metrics::{MetricsRegistry, MetricsSnapshot};
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tokio::sync::{mpsc, Notify};

use crate::config::SchedulerConfig;
use crate::queue::SubmissionQueue;
use crate::request::{InferenceRequest, RequestError, RequestHandle};
use crate::scheduler::{ContinuousBatchScheduler, PendingSubmission, SchedulerError};

type SessionSnapshotMap = FxHashMap<String, Vec<(String, AgentNodeState, u64)>>;

/// High-level inference runtime owning the scheduler thread, submission queue, and `ModelExecutor`.
pub struct InferenceEngine {
    cfg: SchedulerConfig,
    executor: Arc<dyn ModelExecutor>,
    queue: Arc<SubmissionQueue<PendingSubmission>>,
    metrics: Arc<MetricsRegistry>,
    wake: Arc<Notify>,
    shutdown: Arc<AtomicBool>,
    worker: Mutex<Option<JoinHandle<()>>>,
    pool_stats_snapshot: Arc<Mutex<inference_memory::PoolStats>>,
    dag_lookup: Arc<Mutex<SessionSnapshotMap>>,
}

impl InferenceEngine {
    /// Starts a dedicated background engine thread executing continuous batching over `executor`.
    pub fn start(
        cfg: SchedulerConfig,
        pool: BlockPool,
        executor: Arc<dyn ModelExecutor>,
        metrics: Arc<MetricsRegistry>,
    ) -> Self {
        let queue = Arc::new(SubmissionQueue::new(cfg.use_lockfree_queue));
        let wake = Arc::new(Notify::new());
        let shutdown = Arc::new(AtomicBool::new(false));
        let initial_stats = pool.stats();
        let pool_stats_snapshot = Arc::new(Mutex::new(initial_stats));
        let dag_lookup = Arc::new(Mutex::new(FxHashMap::default()));

        let mut scheduler = ContinuousBatchScheduler::new(
            cfg.clone(),
            pool,
            Arc::clone(&metrics),
            executor.supports_external_paged_kv(),
        );

        let q_clone = Arc::clone(&queue);
        let exec_clone = Arc::clone(&executor);
        let metrics_clone = Arc::clone(&metrics);
        let wake_clone = Arc::clone(&wake);
        let shutdown_clone = Arc::clone(&shutdown);
        let stats_clone = Arc::clone(&pool_stats_snapshot);
        let dag_clone = Arc::clone(&dag_lookup);
        let overlap = cfg.enable_overlap_scheduling;

        let handle = std::thread::Builder::new()
            .name("agent-infer-engine".to_string())
            .spawn(move || {
                run_engine_loop(
                    &mut scheduler,
                    q_clone,
                    exec_clone,
                    metrics_clone,
                    wake_clone,
                    shutdown_clone,
                    stats_clone,
                    dag_clone,
                    overlap,
                );
            })
            .expect("spawn engine thread");

        Self {
            cfg,
            executor,
            queue,
            metrics,
            wake,
            shutdown,
            worker: Mutex::new(Some(handle)),
            pool_stats_snapshot,
            dag_lookup,
        }
    }

    /// Submits a request for execution, returning a streaming `RequestHandle` or backpressure error.
    pub fn submit(&self, req: InferenceRequest) -> Result<RequestHandle, SchedulerError> {
        if self.queue.len() >= self.cfg.max_waiting_requests {
            self.metrics.requests_rejected.fetch_add(1, Ordering::Relaxed);
            return Err(SchedulerError::Overloaded(format!(
                "waiting queue full ({} >= {})",
                self.queue.len(),
                self.cfg.max_waiting_requests
            )));
        }

        self.metrics.requests_submitted.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let submitted_at = Instant::now();
        let req_id = req.request_id.clone();

        self.queue.push(PendingSubmission {
            req,
            tx,
            cancel_flag: Arc::clone(&cancel_flag),
            submitted_at,
        });
        self.wake.notify_one();

        Ok(RequestHandle::new(req_id, rx, cancel_flag, submitted_at))
    }

    pub fn metrics(&self) -> &Arc<MetricsRegistry> {
        &self.metrics
    }

    pub fn metrics_snapshot(&self) -> MetricsSnapshot {
        self.metrics.snapshot()
    }

    pub fn pool_stats(&self) -> inference_memory::PoolStats {
        *self.pool_stats_snapshot.lock()
    }

    pub fn backend_info(&self) -> inference_executor::BackendInfo {
        self.executor.backend_info()
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.cfg
    }

    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        self.wake.notify_waiters();
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
    }

    pub fn session_snapshot(&self, session_id: &str) -> Vec<(String, AgentNodeState, u64)> {
        self.dag_lookup
            .lock()
            .get(session_id)
            .cloned()
            .unwrap_or_default()
    }
}

impl Drop for InferenceEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn sync_session_snapshots(
    scheduler: &ContinuousBatchScheduler,
    dag_lookup: &Arc<Mutex<SessionSnapshotMap>>,
) {
    let sids = scheduler.active_session_ids();
    if sids.is_empty() {
        return;
    }
    let mut guard = dag_lookup.lock();
    for sid in sids {
        guard.insert(sid.clone(), scheduler.dag_session_nodes(&sid));
    }
}

fn drain_queue(queue: &SubmissionQueue<PendingSubmission>, scheduler: &mut ContinuousBatchScheduler) {
    while let Some(sub) = queue.pop() {
        scheduler.admit(sub);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_engine_loop(
    scheduler: &mut ContinuousBatchScheduler,
    queue: Arc<SubmissionQueue<PendingSubmission>>,
    executor: Arc<dyn ModelExecutor>,
    metrics: Arc<MetricsRegistry>,
    wake: Arc<Notify>,
    shutdown: Arc<AtomicBool>,
    pool_stats_snapshot: Arc<Mutex<inference_memory::PoolStats>>,
    dag_lookup: Arc<Mutex<SessionSnapshotMap>>,
    enable_overlap: bool,
) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("tokio current_thread runtime for engine wakeup");

    if !enable_overlap {
        loop {
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            drain_queue(&queue, scheduler);
            if let Some(prepared) = scheduler.prepare_step() {
                sync_session_snapshots(scheduler, &dag_lookup);
                match executor.execute_step(&prepared.batch) {
                    Ok(output) => {
                        let finished = scheduler.commit_step(&prepared, output);
                        for seq_id in finished {
                            executor.release_sequence(seq_id);
                        }
                        sync_session_snapshots(scheduler, &dag_lookup);
                    }
                    Err(e) => {
                        tracing::error!("executor step failed: {e}");
                        let failed = scheduler.on_step_failed(&prepared, &e.to_string());
                        for seq_id in failed {
                            executor.release_sequence(seq_id);
                        }
                    }
                }
                *pool_stats_snapshot.lock() = scheduler.pool_stats();
            } else {
                let idle_start = Instant::now();
                rt.block_on(async {
                    tokio::select! {
                        _ = wake.notified() => {}
                        _ = tokio::time::sleep(Duration::from_millis(2)) => {}
                    }
                });
                if !scheduler.has_pending_work() && queue.is_empty() {
                    metrics
                        .gpu_idle_us_total
                        .fetch_add(idle_start.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
            }
        }
        return;
    }

    // Overlapped CPU-scheduling / GPU-execution pipeline:
    // While batch N executes on the dedicated executor thread, the scheduler thread drains
    // newly arrived requests and admits them into the waiting queue immediately.
    let (batch_tx, batch_rx) = std::sync::mpsc::channel::<inference_executor::ExecutionBatch>();
    let (result_tx, result_rx) =
        std::sync::mpsc::channel::<Result<inference_executor::StepOutput, inference_executor::ExecutorError>>();
    let exec_worker_handle = std::thread::Builder::new()
        .name("agent-infer-gpu-worker".to_string())
        .spawn({
            let exec = Arc::clone(&executor);
            move || {
                while let Ok(batch) = batch_rx.recv() {
                    let res = exec.execute_step(&batch);
                    if result_tx.send(res).is_err() {
                        break;
                    }
                }
            }
        })
        .expect("spawn gpu worker");

    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        drain_queue(&queue, scheduler);
        if let Some(prepared) = scheduler.prepare_step() {
            sync_session_snapshots(scheduler, &dag_lookup);
            if batch_tx.send(prepared.batch.clone()).is_err() {
                break;
            }
            // Overlap window: drain incoming requests while GPU worker executes `prepared.batch`,
            // then wait briefly on `result_rx` without spinning CPU at 100%.
            loop {
                drain_queue(&queue, scheduler);
                match result_rx.try_recv() {
                    Ok(res) => {
                        match res {
                            Ok(output) => {
                                let finished = scheduler.commit_step(&prepared, output);
                                for seq_id in finished {
                                    executor.release_sequence(seq_id);
                                }
                                sync_session_snapshots(scheduler, &dag_lookup);
                            }
                            Err(e) => {
                                tracing::error!("executor step failed in overlap worker: {e}");
                                let failed = scheduler.on_step_failed(&prepared, &e.to_string());
                                for seq_id in failed {
                                    executor.release_sequence(seq_id);
                                }
                            }
                        }
                        break;
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        if queue.is_empty() {
                            match result_rx.recv_timeout(Duration::from_micros(50)) {
                                Ok(res) => {
                                    match res {
                                        Ok(output) => {
                                            let finished = scheduler.commit_step(&prepared, output);
                                            for seq_id in finished {
                                                executor.release_sequence(seq_id);
                                            }
                                            sync_session_snapshots(scheduler, &dag_lookup);
                                        }
                                        Err(e) => {
                                            tracing::error!("executor step failed in overlap worker: {e}");
                                            let failed =
                                                scheduler.on_step_failed(&prepared, &e.to_string());
                                            for seq_id in failed {
                                                executor.release_sequence(seq_id);
                                            }
                                        }
                                    }
                                    break;
                                }
                                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                            }
                        }
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
                }
            }
            *pool_stats_snapshot.lock() = scheduler.pool_stats();
        } else {
            let idle_start = Instant::now();
            rt.block_on(async {
                tokio::select! {
                    _ = wake.notified() => {}
                    _ = tokio::time::sleep(Duration::from_millis(2)) => {}
                }
            });
            if !scheduler.has_pending_work() && queue.is_empty() {
                metrics
                    .gpu_idle_us_total
                    .fetch_add(idle_start.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }

    drop(batch_tx);
    let _ = exec_worker_handle.join();
}

/// Suppress unused import warning on `RequestError` when only used via `TokenEvent`.
#[allow(dead_code)]
fn _check_error_type(_: RequestError) {}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use super::*;
    use inference_agent::AgentMetadata;
    use inference_executor::{
        BackendInfo, ExecutionBatch, ExecutorError, GpuProfile, ModelExecutor, ModelPreset,
        SimulatedGpuExecutor, SimulationTimingMode, StepOutput,
    };
    use inference_memory::BlockConfig;

    use crate::request::{SamplingParams, TokenEvent};

    struct DelayedFirstPrefillExecutor {
        inner: SimulatedGpuExecutor,
        delayed: AtomicBool,
        delay: Duration,
    }

    impl DelayedFirstPrefillExecutor {
        fn new(inner: SimulatedGpuExecutor, delay: Duration) -> Self {
            Self {
                inner,
                delayed: AtomicBool::new(false),
                delay,
            }
        }
    }

    impl ModelExecutor for DelayedFirstPrefillExecutor {
        fn execute_step(&self, batch: &ExecutionBatch) -> Result<StepOutput, ExecutorError> {
            let has_prefill = batch.prefill_tokens() > 0;
            if has_prefill && !self.delayed.swap(true, Ordering::SeqCst) {
                std::thread::sleep(self.delay);
            }
            self.inner.execute_step(batch)
        }

        fn backend_info(&self) -> BackendInfo {
            self.inner.backend_info()
        }

        fn kv_capacity_blocks(&self) -> usize {
            self.inner.kv_capacity_blocks()
        }

        fn supports_external_paged_kv(&self) -> bool {
            self.inner.supports_external_paged_kv()
        }

        fn release_sequence(&self, seq_id: u64) {
            self.inner.release_sequence(seq_id);
        }
    }

    #[tokio::test]
    async fn engine_executes_agent_dag_and_standard_requests() {
        let cfg = SchedulerConfig {
            block_size_tokens: 4,
            enable_overlap_scheduling: true,
            use_lockfree_queue: true,
            ..Default::default()
        };
        let pool = BlockPool::new(BlockConfig::qwen3_0_6b(256, 4), 0.9);
        let exec: Arc<dyn ModelExecutor> = Arc::new(SimulatedGpuExecutor::new(
            ModelPreset::Qwen3_0_6B,
            GpuProfile::H100_80GB,
            SimulationTimingMode::ZeroDelay,
            256,
            4,
            true,
        ));
        let metrics = Arc::new(MetricsRegistry::default());
        let engine = InferenceEngine::start(cfg, pool, exec, metrics);

        let mut parent = engine
            .submit(InferenceRequest {
                request_id: "parent-1".into(),
                prompt_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
                sampling: SamplingParams {
                    max_tokens: 4,
                    ..Default::default()
                },
                eos_token_id: 256,
                agent: AgentMetadata {
                    session_id: Some("s1".into()),
                    expected_followup: true,
                    ..Default::default()
                },
            })
            .unwrap();

        let mut child = engine
            .submit(InferenceRequest {
                request_id: "child-1".into(),
                prompt_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8, 99, 100],
                sampling: SamplingParams {
                    max_tokens: 3,
                    ..Default::default()
                },
                eos_token_id: 256,
                agent: AgentMetadata {
                    session_id: Some("s1".into()),
                    parent_request_id: Some("parent-1".into()),
                    dependency_ids: vec!["parent-1".into()],
                    ..Default::default()
                },
            })
            .unwrap();

        let mut parent_tokens = 0;
        while let Some(ev) = parent.rx.recv().await {
            if let TokenEvent::Token { .. } = ev {
                parent_tokens += 1;
            }
            if matches!(ev, TokenEvent::Finished { .. }) {
                break;
            }
        }
        assert_eq!(parent_tokens, 4);

        let mut child_stats = None;
        while let Some(ev) = child.rx.recv().await {
            if let TokenEvent::Finished { stats, .. } = ev {
                child_stats = Some(stats);
                break;
            }
        }
        let stats = child_stats.unwrap();
        assert_eq!(stats.generated_tokens, 3);
        assert_eq!(stats.prefix_hit_tokens, 8);
    }

    #[tokio::test]
    async fn overlap_execution_followers_wait_for_gpu_commit_visibility() {
        let cfg = SchedulerConfig {
            block_size_tokens: 16,
            max_prefill_tokens_per_step: 512,
            enable_overlap_scheduling: true,
            use_lockfree_queue: false,
            ..Default::default()
        };
        let pool = BlockPool::new(BlockConfig::qwen3_0_6b(2048, 16), 0.92);
        // Hold the first prefill GPU execution open briefly so overlap followers deterministically
        // observe SharedPrefixState::Computing even under `--release` builds.
        let exec: Arc<dyn ModelExecutor> = Arc::new(DelayedFirstPrefillExecutor::new(
            SimulatedGpuExecutor::new(
                ModelPreset::Qwen3_0_6B,
                GpuProfile::H100_80GB,
                SimulationTimingMode::CalibratedLatency,
                2048,
                16,
                true,
            ),
            Duration::from_millis(40),
        ));
        let metrics = Arc::new(MetricsRegistry::default());
        let engine = InferenceEngine::start(cfg, pool, exec, Arc::clone(&metrics));

        let mut shared = vec![151_644u32, 872, 198];
        shared.extend(100..617); // 520 tokens -> 512 aligned
        let mut handles = Vec::new();
        for i in 0..8 {
            let mut toks = shared.clone();
            toks.extend((3000 + i * 32)..(3000 + i * 32 + 24));
            let h = engine
                .submit(InferenceRequest {
                    request_id: format!("ov-{i}"),
                    prompt_tokens: toks,
                    sampling: SamplingParams {
                        max_tokens: 4,
                        ..Default::default()
                    },
                    eos_token_id: 151_645,
                    agent: AgentMetadata::default(),
                })
                .unwrap();
            handles.push(h);
        }

        let mut hit_counts = Vec::new();
        for mut h in handles {
            while let Some(ev) = h.rx.recv().await {
                if let TokenEvent::Finished { stats, .. } = ev {
                    hit_counts.push(stats.prefix_hit_tokens);
                    break;
                }
            }
        }
        engine.shutdown();

        let snap = metrics.snapshot();
        assert_eq!(snap.requests_completed, 8);
        assert_eq!(snap.coalesced_requests_total, 7);
        assert_eq!(snap.prefix_cache_hits, 7);
        assert_eq!(snap.coalesced_tokens_avoided_total, 7 * 512);
        assert_eq!(snap.coalesce_failed_attempts_total, 0);
        assert_eq!(snap.redundant_prefill_tokens_total, 0);
        assert_eq!(hit_counts.iter().filter(|&&t| t == 512).count(), 7);
    }
}
