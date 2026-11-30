use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::StreamExt;
use inference_agent::{AgentDagManager, AgentMetadata, AgentNodeState};
use inference_metrics::{MetricsRegistry, MetricsSnapshot, SloConfig};
use inference_scheduler::{
    AcaasDecisionEngine, ActiveLeaderObservation, HardwareCostModel,
    RequestObservation, SchedulerConfig, SchedulingAction, SchedulingPolicy, SystemObservation,
};
use inference_tokenizer::Tokenizer;
use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHasher};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{oneshot, Notify};

use crate::openai::{format_chat_prompt, resolve_agent_metadata, ChatMessage};

/// Target upstream engine behind the Rust OpenAI ACAAS proxy gateway.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum UpstreamEngine {
    #[default]
    Vllm,
    Sglang,
    Generic,
}

impl UpstreamEngine {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Vllm => "vllm-upstream",
            Self::Sglang => "sglang-upstream",
            Self::Generic => "openai-upstream",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub upstream_url: String,
    pub upstream_engine: UpstreamEngine,
    pub model_name: String,
    pub scheduler: SchedulerConfig,
    pub max_inflight: usize,
    pub coalesce_wait_timeout_ms: u64,
}

#[derive(Clone)]
struct LeaderEntry {
    seq_id: u64,
    namespace_hash: u64,
    tokens: Vec<u32>,
    waiting_followers: usize,
    ttft_ready: bool,
    failed: bool,
    started_at: Instant,
    notify: Arc<Notify>,
}

struct ActiveUpstreamEntry {
    in_decode: bool,
    avg_kv_tokens: usize,
    tpot_slo_ms: Option<u64>,
}

struct WaitingProxyReq {
    seq_id: u64,
    request_id: String,
    namespace_hash: u64,
    tokens: Vec<u32>,
    warm_cache_tokens: usize,
    agent: AgentMetadata,
    submitted_at: Instant,
    tx: oneshot::Sender<Result<UpstreamPermit, String>>,
}

struct UpstreamPermit {
    seq_id: u64,
    request_id: String,
    warm_cache_tokens: usize,
    is_leader: bool,
    agent: AgentMetadata,
    submitted_at: Instant,
}

struct Coordinator {
    epoch: Instant,
    next_seq_id: u64,
    dag: AgentDagManager,
    cost_model: HardwareCostModel,
    policy_engine: AcaasDecisionEngine,
    block_size: usize,
    min_shared_tokens: usize,
    coalesce_enabled: bool,
    max_inflight: usize,
    inflight: FxHashMap<u64, ActiveUpstreamEntry>,
    leaders: FxHashMap<u64, LeaderEntry>,
    warm_blocks: FxHashMap<u64, Instant>,
    waiting_ready: Vec<WaitingProxyReq>,
    waiting_deps: FxHashMap<String, WaitingProxyReq>,
    session_last_completed_ms: FxHashMap<String, u64>,
    observed_itl_ms_ewma: f64,
    observed_prefill_us_per_tok: f64,
    avg_step_ms_ewma: f64,
}

impl Coordinator {
    fn new(cfg: &ProxyConfig) -> Self {
        let sched = &cfg.scheduler;
        let cost_model = sched.cost_model;
        let avg_step = (cost_model.decode_base_us / 1000.0).max(10.0);
        Self {
            epoch: Instant::now(),
            next_seq_id: 1,
            dag: AgentDagManager::new(),
            cost_model,
            policy_engine: AcaasDecisionEngine::new(
                sched.policy,
                sched.acaas,
                sched.coalesce.min_adaptive_chunk_tokens.min(64),
            ),
            block_size: sched.block_size_tokens.max(1),
            min_shared_tokens: sched.coalesce.min_shared_tokens.max(16),
            coalesce_enabled: sched.coalesce.enabled && sched.enable_radix_cache,
            max_inflight: cfg.max_inflight.max(1),
            inflight: FxHashMap::default(),
            leaders: FxHashMap::default(),
            warm_blocks: FxHashMap::default(),
            waiting_ready: Vec::new(),
            waiting_deps: FxHashMap::default(),
            session_last_completed_ms: FxHashMap::default(),
            observed_itl_ms_ewma: avg_step,
            observed_prefill_us_per_tok: cost_model.prefill_us_per_tok,
            avg_step_ms_ewma: avg_step,
        }
    }

    #[inline]
    fn now_ms(&self) -> u64 {
        self.epoch.elapsed().as_millis() as u64
    }

    fn count_warm_prefix_tokens(&self, ns_hash: u64, tokens: &[u32]) -> usize {
        let blocks = tokens.len() / self.block_size;
        if blocks == 0 || self.warm_blocks.is_empty() {
            return 0;
        }
        let mut h = FxHasher::default();
        ns_hash.hash(&mut h);
        let mut matched = 0usize;
        for b in 0..blocks {
            let start = b * self.block_size;
            tokens[start..start + self.block_size].hash(&mut h);
            let key = h.finish();
            if self.warm_blocks.contains_key(&key) {
                matched += self.block_size;
            } else {
                break;
            }
        }
        matched
    }

    fn record_warm_prefix_blocks(&mut self, ns_hash: u64, tokens: &[u32]) {
        let blocks = tokens.len() / self.block_size;
        if blocks == 0 {
            return;
        }
        if self.warm_blocks.len() > 32_768 {
            let cutoff = Instant::now() - Duration::from_secs(60);
            self.warm_blocks.retain(|_, t| *t >= cutoff);
        }
        let now = Instant::now();
        let mut h = FxHasher::default();
        ns_hash.hash(&mut h);
        for b in 0..blocks {
            let start = b * self.block_size;
            tokens[start..start + self.block_size].hash(&mut h);
            self.warm_blocks.insert(h.finish(), now);
        }
    }

    fn build_sys_obs(&self) -> SystemObservation {
        let mut decode_cnt = 0usize;
        let mut kv_sum = 0usize;
        let mut min_tpot: Option<u64> = None;
        let mut queued_prefill = 0usize;
        for a in self.inflight.values() {
            kv_sum += a.avg_kv_tokens;
            if a.in_decode {
                decode_cnt += 1;
                if let Some(t) = a.tpot_slo_ms {
                    let us = t.saturating_mul(1000);
                    min_tpot = Some(min_tpot.map_or(us, |cur| cur.min(us)));
                }
            } else {
                queued_prefill += a.avg_kv_tokens;
            }
        }
        for w in &self.waiting_ready {
            queued_prefill += w.tokens.len().saturating_sub(w.warm_cache_tokens);
        }
        let avg_kv = if self.inflight.is_empty() {
            0
        } else {
            kv_sum / self.inflight.len()
        };
        SystemObservation {
            gpu_batch_occupancy: (self.inflight.len() as f64 / self.max_inflight as f64)
                .clamp(0.0, 1.0),
            kv_memory_pressure: (self.inflight.len() as f64 / (self.max_inflight as f64 * 1.15))
                .clamp(0.0, 0.95),
            running_decode_count: decode_cnt,
            avg_active_kv_tokens: avg_kv,
            min_active_tpot_slo_us: min_tpot,
            queued_prefill_tokens: queued_prefill,
            avg_step_ms: self.avg_step_ms_ewma,
            waiting_ready_count: self.waiting_ready.len(),
        }
    }

    fn build_req_obs(&self, w: &WaitingProxyReq, warm_override: Option<usize>) -> RequestObservation {
        let has_hints = w.agent.has_agent_hints();
        let (cp_tokens, desc_cnt) = if has_hints && w.agent.has_dag_constraints() {
            (
                self.dag.remaining_critical_path_tokens(&w.request_id),
                self.dag.pending_descendant_count(&w.request_id),
            )
        } else {
            (0, 0)
        };
        let warm = warm_override.unwrap_or(w.warm_cache_tokens);
        let prompt_len = w.tokens.len();
        RequestObservation {
            prompt_tokens: prompt_len,
            warm_cache_tokens: warm,
            uncached_tokens: prompt_len.saturating_sub(warm),
            request_age_ms: w.submitted_at.elapsed().as_millis() as u64,
            critical_path_tokens: cp_tokens,
            pending_descendants: desc_cnt,
            expected_followup: w.agent.expected_followup,
            expected_tool_pause_ms: w.agent.expected_tool_pause_ms.or_else(|| {
                w.agent
                    .session_id
                    .as_ref()
                    .and_then(|s| self.session_last_completed_ms.get(s).copied())
            }),
            ttft_slo_ms: w.agent.ttft_slo_ms.or(w.agent.deadline_ms),
            tpot_slo_ms: w.agent.tpot_slo_ms,
            user_priority: w.agent.priority.unwrap_or(0),
            has_agent_hints: has_hints,
        }
    }

    fn find_active_leader(
        &self,
        ns_hash: u64,
        tokens: &[u32],
        warm_tokens: usize,
    ) -> Option<(LeaderEntry, ActiveLeaderObservation)> {
        if !self.coalesce_enabled || tokens.len() < self.min_shared_tokens {
            return None;
        }
        let mut best: Option<(LeaderEntry, ActiveLeaderObservation)> = None;
        for leader in self.leaders.values() {
            if leader.namespace_hash != ns_hash || leader.ttft_ready || leader.failed {
                continue;
            }
            let lcp = leader
                .tokens
                .iter()
                .zip(tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let shared_aligned = (lcp / self.block_size) * self.block_size;
            if shared_aligned < self.min_shared_tokens || shared_aligned <= warm_tokens {
                continue;
            }
            let elapsed_tok = ((leader.started_at.elapsed().as_micros() as f64)
                / self.observed_prefill_us_per_tok.max(10.0)) as usize;
            let rem = shared_aligned.saturating_sub(elapsed_tok).max(16);
            let obs = ActiveLeaderObservation {
                seq_id: leader.seq_id,
                shared_tokens: shared_aligned,
                remaining_tokens_to_shared: rem,
                waiting_followers: leader.waiting_followers,
            };
            let take = best
                .as_ref()
                .is_none_or(|(_, b)| shared_aligned > b.shared_tokens);
            if take {
                best = Some((leader.clone(), obs));
            }
        }
        best
    }
}

/// Shared OpenAI ACAAS Gateway state orchestrating requests over an unmodified upstream engine
/// (`vLLM` or `SGLang`) via `/v1/chat/completions`, `/v1/completions`, and `/v1/agent/dag`.
pub struct AcaasProxyState {
    pub cfg: ProxyConfig,
    pub client: reqwest::Client,
    pub metrics: Arc<MetricsRegistry>,
    pub tokenizer: Arc<dyn Tokenizer>,
    coord: Arc<Mutex<Coordinator>>,
    defer_notify: Arc<Notify>,
    pub inflight_peak: AtomicU64,
}

struct ProxyOutcome {
    gen_tokens: usize,
    ttft_us: u64,
    tpot_us: u64,
    e2e_us: u64,
    failed: bool,
}

impl ProxyOutcome {
    fn failed(e2e_us: u64) -> Self {
        Self {
            gen_tokens: 0,
            ttft_us: 0,
            tpot_us: 0,
            e2e_us,
            failed: true,
        }
    }
}

impl AcaasProxyState {
    pub fn start(cfg: ProxyConfig, tokenizer: Arc<dyn Tokenizer>) -> anyhow::Result<Arc<Self>> {
        let client = reqwest::Client::builder()
            .pool_max_idle_per_host(256)
            .tcp_nodelay(true)
            .build()?;
        let metrics = Arc::new(MetricsRegistry::new(SloConfig {
            max_ttft_us: 600_000,
            max_tpot_us: 75_000,
        }));
        let coord = Arc::new(Mutex::new(Coordinator::new(&cfg)));
        let defer_notify = Arc::new(Notify::new());
        let state = Arc::new(Self {
            cfg,
            client,
            metrics,
            tokenizer,
            coord,
            defer_notify,
            inflight_peak: AtomicU64::new(0),
        });

        // Periodic lightweight wakeup (25ms) guarantees deferred low-priority requests promote
        // immediately once `max_defer_ms` / `max_wait_before_promote_ms` expires.
        let bg = Arc::clone(&state);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(25));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    _ = interval.tick() => {}
                    _ = bg.defer_notify.notified() => {}
                }
                bg.dispatch_ready();
            }
        });

        Ok(state)
    }

    pub fn active_inflight(&self) -> usize {
        self.coord.lock().inflight.len()
    }

    pub fn session_snapshot(&self, session_id: &str) -> Vec<(String, AgentNodeState, u64)> {
        self.coord.lock().dag.session_nodes(session_id)
    }

    fn namespace_hash(&self, agent: &AgentMetadata) -> u64 {
        let mut h = FxHasher::default();
        self.cfg.model_name.hash(&mut h);
        agent.effective_tenant().hash(&mut h);
        agent.adapter_id.hash(&mut h);
        h.finish()
    }

    fn dispatch_ready(&self) {
        let dispatch_t0 = Instant::now();
        let mut c = self.coord.lock();
        if c.waiting_ready.is_empty() {
            return;
        }
        let sys_obs = c.build_sys_obs();
        let policy = c.policy_engine.policy;
        let now_ms = c.now_ms();

        // Score & sort waiting_ready by active policy.
        let mut indices: Vec<(usize, f64, bool, u64)> = Vec::with_capacity(c.waiting_ready.len());
        for (i, w) in c.waiting_ready.iter().enumerate() {
            let warm = c.count_warm_prefix_tokens(w.namespace_hash, &w.tokens);
            let req_obs = c.build_req_obs(w, Some(warm));
            let (score, defer) = match policy {
                SchedulingPolicy::Fifo
                | SchedulingPolicy::UnconditionalCoalescing
                | SchedulingPolicy::ContinuumTtl => (-(w.seq_id as f64), false),
                SchedulingPolicy::LongestPrefixMatch => (warm as f64, false),
                SchedulingPolicy::CriticalPathOnly | SchedulingPolicy::TopasWorkflow => (
                    if w.agent.has_dag_constraints() {
                        c.dag.effective_priority(&w.request_id, now_ms) as f64
                    } else {
                        f64::from(w.agent.priority.unwrap_or(0)) * 1000.0
                    },
                    false,
                ),
                SchedulingPolicy::AdaptiveCostAware => {
                    let ev = c.policy_engine.evaluate_admission(&req_obs, &sys_obs, &c.cost_model);
                    if ev.starvation_promoted {
                        self.metrics
                            .starvation_promotions_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    (ev.score, ev.defer)
                }
            };
            indices.push((i, score, defer, w.seq_id));
        }

        // Update cached warm_cache_tokens on waiting entries, then reorder.
        for (i, _, _, _) in &indices {
            let warm = c.count_warm_prefix_tokens(
                c.waiting_ready[*i].namespace_hash,
                &c.waiting_ready[*i].tokens,
            );
            c.waiting_ready[*i].warm_cache_tokens = warm;
        }
        indices.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.3.cmp(&b.3)));

        let drained: Vec<WaitingProxyReq> = std::mem::take(&mut c.waiting_ready);
        let mut opt_items: Vec<Option<WaitingProxyReq>> = drained.into_iter().map(Some).collect();
        let mut to_dispatch = Vec::new();
        let mut deferred = Vec::new();

        for (orig_idx, _score, defer, _sid) in indices {
            let Some(item) = opt_items[orig_idx].take() else {
                continue;
            };
            if defer || c.inflight.len() + to_dispatch.len() >= c.max_inflight {
                if defer {
                    self.metrics
                        .policy_action_defer_total
                        .fetch_add(1, Ordering::Relaxed);
                }
                deferred.push(item);
                continue;
            }
            if policy == SchedulingPolicy::AdaptiveCostAware {
                let req_obs = c.build_req_obs(&item, None);
                let ev = c.policy_engine.evaluate_admission(&req_obs, &sys_obs, &c.cost_model);
                match ev.action {
                    SchedulingAction::CriticalPathPrioritize { .. } => {
                        self.metrics
                            .policy_action_critical_path_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    SchedulingAction::CacheAwareBatch { .. } => {
                        self.metrics
                            .policy_action_cache_batch_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {
                        self.metrics
                            .policy_action_independent_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            to_dispatch.push(item);
        }
        c.waiting_ready = deferred;

        for item in to_dispatch {
            let sid = item.seq_id;
            let req_id = item.request_id.clone();
            let ns_hash = item.namespace_hash;
            let tokens = item.tokens;
            let warm = item.warm_cache_tokens;
            if item.agent.has_dag_constraints() {
                c.dag.mark_running(&req_id);
            }
            c.inflight.insert(
                sid,
                ActiveUpstreamEntry {
                    in_decode: false,
                    avg_kv_tokens: tokens.len(),
                    tpot_slo_ms: item.agent.tpot_slo_ms,
                },
            );
            let is_leader = tokens.len() >= c.min_shared_tokens && warm < tokens.len();
            if is_leader {
                c.leaders.insert(
                    sid,
                    LeaderEntry {
                        seq_id: sid,
                        namespace_hash: ns_hash,
                        tokens,
                        waiting_followers: 0,
                        ttft_ready: false,
                        failed: false,
                        started_at: Instant::now(),
                        notify: Arc::new(Notify::new()),
                    },
                );
            }
            if warm > 0 {
                self.metrics.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                self.metrics
                    .prefix_cached_tokens_reused
                    .fetch_add(warm as u64, Ordering::Relaxed);
            } else {
                self.metrics.prefix_cache_misses.fetch_add(1, Ordering::Relaxed);
            }
            let cur_inflight = c.inflight.len() as u64;
            self.inflight_peak.fetch_max(cur_inflight, Ordering::Relaxed);
            let _ = item.tx.send(Ok(UpstreamPermit {
                seq_id: sid,
                request_id: req_id,
                warm_cache_tokens: warm,
                is_leader,
                agent: item.agent,
                submitted_at: item.submitted_at,
            }));
        }

        let elapsed_us = dispatch_t0.elapsed().as_micros() as u64;
        self.metrics.scheduler_steps_total.fetch_add(1, Ordering::Relaxed);
        self.metrics.scheduler_step_us.record_us(elapsed_us);
        self.metrics
            .active_requests
            .store(c.inflight.len() as u64, Ordering::Relaxed);
        self.metrics.waiting_requests.store(
            (c.waiting_ready.len() + c.waiting_deps.len()) as u64,
            Ordering::Relaxed,
        );
    }

    async fn acquire_permit(
        self: &Arc<Self>,
        request_id: String,
        tokens: Vec<u32>,
        agent: AgentMetadata,
        est_max_tokens: usize,
    ) -> Result<UpstreamPermit, (StatusCode, String)> {
        self.metrics
            .requests_submitted
            .fetch_add(1, Ordering::Relaxed);
        self.metrics
            .prompt_tokens_total
            .fetch_add(tokens.len() as u64, Ordering::Relaxed);

        let ns_hash = self.namespace_hash(&agent);

        // Step A: In-flight burst coalescing check BEFORE dispatching duplicate cold prefill!
        let leader_wait: Option<(LeaderEntry, usize)> = {
            let mut c = self.coord.lock();
            if c.coalesce_enabled
                && !matches!(
                    c.policy_engine.policy,
                    SchedulingPolicy::Fifo
                        | SchedulingPolicy::LongestPrefixMatch
                        | SchedulingPolicy::CriticalPathOnly
                        | SchedulingPolicy::ContinuumTtl
                        | SchedulingPolicy::TopasWorkflow
                )
            {
                let warm = c.count_warm_prefix_tokens(ns_hash, &tokens);
                if let Some((mut leader, obs)) = c.find_active_leader(ns_hash, &tokens, warm) {
                    let should = match c.policy_engine.policy {
                        SchedulingPolicy::UnconditionalCoalescing => true,
                        SchedulingPolicy::AdaptiveCostAware => {
                            let sys_obs = c.build_sys_obs();
                            let req_obs = RequestObservation {
                                prompt_tokens: tokens.len(),
                                warm_cache_tokens: warm,
                                uncached_tokens: tokens.len().saturating_sub(warm),
                                request_age_ms: 0,
                                critical_path_tokens: 0,
                                pending_descendants: 0,
                                expected_followup: agent.expected_followup,
                                expected_tool_pause_ms: agent.expected_tool_pause_ms,
                                ttft_slo_ms: agent.ttft_slo_ms.or(agent.deadline_ms),
                                tpot_slo_ms: agent.tpot_slo_ms,
                                user_priority: agent.priority.unwrap_or(0),
                                has_agent_hints: agent.has_agent_hints(),
                            };
                            c.policy_engine
                                .evaluate_coalesce(&req_obs, &obs, &sys_obs, &c.cost_model)
                                .should_coalesce
                        }
                        _ => false,
                    };
                    if should {
                        if let Some(l) = c.leaders.get_mut(&leader.seq_id) {
                            l.waiting_followers += 1;
                            leader = l.clone();
                        }
                        self.metrics
                            .coalesced_requests_total
                            .fetch_add(1, Ordering::Relaxed);
                        self.metrics
                            .policy_action_coalesce_total
                            .fetch_add(1, Ordering::Relaxed);
                        self.metrics
                            .potential_reusable_tokens_total
                            .fetch_add(obs.shared_tokens as u64, Ordering::Relaxed);
                        Some((leader, obs.shared_tokens))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };

        let mut coalesced_shared = 0usize;
        if let Some((leader, shared_tokens)) = leader_wait {
            coalesced_shared = shared_tokens;
            let wait_fut = async {
                loop {
                    {
                        let c = self.coord.lock();
                        if let Some(l) = c.leaders.get(&leader.seq_id) {
                            if l.ttft_ready || l.failed {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    leader.notify.notified().await;
                }
            };
            let _ = tokio::time::timeout(
                Duration::from_millis(self.cfg.coalesce_wait_timeout_ms),
                wait_fut,
            )
            .await;
            let mut c = self.coord.lock();
            if let Some(l) = c.leaders.get_mut(&leader.seq_id) {
                l.waiting_followers = l.waiting_followers.saturating_sub(1);
                if l.failed {
                    self.metrics
                        .coalesce_failed_attempts_total
                        .fetch_add(1, Ordering::Relaxed);
                } else if l.ttft_ready {
                    self.metrics
                        .coalesced_tokens_avoided_total
                        .fetch_add(shared_tokens as u64, Ordering::Relaxed);
                    self.metrics
                        .coalesced_tokens_saved_total
                        .fetch_add(shared_tokens as u64, Ordering::Relaxed);
                }
            }
        }

        // Step B: Register with DAG + admission queue & await permit.
        let rx = {
            let mut c = self.coord.lock();
            let seq_id = c.next_seq_id;
            c.next_seq_id += 1;
            let now_ms = c.now_ms();
            let is_ready = if agent.has_dag_constraints() {
                let work = (tokens.len() + est_max_tokens) as u64;
                match c.dag.register(request_id.clone(), agent.clone(), work, now_ms) {
                    Ok(reg) => reg.is_ready,
                    Err(e) => return Err((StatusCode::BAD_REQUEST, e.to_string())),
                }
            } else {
                true
            };
            let warm = c.count_warm_prefix_tokens(ns_hash, &tokens);
            if coalesced_shared > 0 && warm == 0 {
                // Record that upstream leader failed or timed out before warming blocks.
                self.metrics
                    .coalesce_failed_attempts_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            let (tx, rx) = oneshot::channel();
            let req = WaitingProxyReq {
                seq_id,
                request_id: request_id.clone(),
                namespace_hash: ns_hash,
                tokens,
                warm_cache_tokens: warm,
                agent,
                submitted_at: Instant::now(),
                tx,
            };
            if is_ready {
                c.waiting_ready.push(req);
            } else {
                c.waiting_deps.insert(request_id, req);
            }
            rx
        };

        self.dispatch_ready();

        match rx.await {
            Ok(Ok(permit)) => Ok(permit),
            Ok(Err(e)) => Err((StatusCode::BAD_GATEWAY, e)),
            Err(_) => Err((StatusCode::INTERNAL_SERVER_ERROR, "proxy queue dropped".to_string())),
        }
    }

    fn on_leader_ttft(&self, permit: &UpstreamPermit, tokens: &[u32], ttft_us: u64) {
        let ns_hash = self.namespace_hash(&permit.agent);
        let mut c = self.coord.lock();
        c.record_warm_prefix_blocks(ns_hash, tokens);
        if let Some(a) = c.inflight.get_mut(&permit.seq_id) {
            a.in_decode = true;
        }
        if permit.is_leader {
            if let Some(l) = c.leaders.get_mut(&permit.seq_id) {
                l.ttft_ready = true;
                l.notify.notify_waiters();
            }
        }
        let uncached = tokens.len().saturating_sub(permit.warm_cache_tokens).max(1);
        if uncached >= 64 && ttft_us > 1000 {
            let obs_slope = (ttft_us as f64) / (uncached as f64);
            c.observed_prefill_us_per_tok =
                (0.85 * c.observed_prefill_us_per_tok + 0.15 * obs_slope).clamp(15.0, 1500.0);
        }
    }

    fn on_request_finished(&self, permit: &UpstreamPermit, tokens: &[u32], out: ProxyOutcome) {
        let ProxyOutcome {
            gen_tokens,
            ttft_us,
            tpot_us,
            e2e_us,
            failed,
        } = out;
        {
            let mut c = self.coord.lock();
            c.inflight.remove(&permit.seq_id);
            let now_ms = c.now_ms();
            if let Some(mut leader) = c.leaders.remove(&permit.seq_id) {
                if failed {
                    leader.failed = true;
                } else {
                    let ns_hash = self.namespace_hash(&permit.agent);
                    c.record_warm_prefix_blocks(ns_hash, tokens);
                    leader.ttft_ready = true;
                }
                leader.notify.notify_waiters();
            }
            if failed {
                let cascaded = c.dag.mark_failed_or_cancelled(&permit.request_id, true);
                for cid in cascaded {
                    if let Some(child) = c.waiting_deps.remove(&cid) {
                        let _ = child.tx.send(Err("upstream DAG parent failed".to_string()));
                        self.metrics
                            .requests_cancelled
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
            } else {
                if let Some(ref sid) = permit.agent.session_id {
                    if c.session_last_completed_ms.len() >= 2048 {
                        c.session_last_completed_ms.clear();
                    }
                    c.session_last_completed_ms.insert(sid.clone(), now_ms);
                }
                let unblocked = c.dag.mark_completed(&permit.request_id);
                for child_id in unblocked {
                    if let Some(child) = c.waiting_deps.remove(&child_id) {
                        c.waiting_ready.push(child);
                    }
                }
                if tpot_us > 500 && gen_tokens > 1 {
                    c.avg_step_ms_ewma =
                        (0.85 * c.avg_step_ms_ewma + 0.15 * (tpot_us as f64 / 1000.0))
                            .clamp(2.0, 2000.0);
                    c.observed_itl_ms_ewma = c.avg_step_ms_ewma;
                }
            }
        }

        if !failed {
            self.metrics
                .requests_completed
                .fetch_add(1, Ordering::Relaxed);
            self.metrics
                .generated_tokens_total
                .fetch_add(gen_tokens as u64, Ordering::Relaxed);
            self.metrics
                .prefill_tokens_computed_total
                .fetch_add(
                    tokens.len().saturating_sub(permit.warm_cache_tokens) as u64,
                    Ordering::Relaxed,
                );
            self.metrics.ttft_us.record_us(ttft_us);
            self.metrics.tpot_us.record_us(tpot_us);
            self.metrics.e2e_us.record_us(e2e_us);
            self.metrics.goodput.record(ttft_us, tpot_us);

            let def_slo = self.metrics.goodput.config();
            let req_ttft = permit
                .agent
                .ttft_slo_ms
                .map(|m| m.saturating_mul(1000))
                .unwrap_or(def_slo.max_ttft_us);
            let req_tpot = permit
                .agent
                .tpot_slo_ms
                .map(|m| m.saturating_mul(1000))
                .unwrap_or(def_slo.max_tpot_us);
            if ttft_us <= req_ttft && tpot_us <= req_tpot {
                self.metrics
                    .request_slo_met_total
                    .fetch_add(1, Ordering::Relaxed);
            } else {
                self.metrics
                    .request_slo_violated_total
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        self.dispatch_ready();
        self.defer_notify.notify_one();
    }

    pub fn stats_json(&self) -> Value {
        let s: MetricsSnapshot = self.metrics.snapshot();
        let (inflight, waiting_ready, waiting_deps, warm_blocks) = {
            let c = self.coord.lock();
            (
                c.inflight.len(),
                c.waiting_ready.len(),
                c.waiting_deps.len(),
                c.warm_blocks.len(),
            )
        };
        json!({
            "mode": "acaas-proxy",
            "upstream_url": self.cfg.upstream_url,
            "upstream_engine": self.cfg.upstream_engine.as_str(),
            "inflight_current": inflight,
            "inflight_peak": self.inflight_peak.load(Ordering::Relaxed),
            "waiting_ready": waiting_ready,
            "waiting_deps": waiting_deps,
            "tracked_warm_prefix_blocks": warm_blocks,
            "metrics": s,
        })
    }

    /// Handles `/v1/chat/completions` or `/v1/completions` by stripping `agent_metadata`,
    /// applying ACAAS DAG/coalescing/SLO admission control, forwarding clean JSON to upstream,
    /// and streaming SSE chunks (or forwarding JSON response) cleanly with timing telemetry.
    pub async fn handle_openai_proxy(
        self: &Arc<Self>,
        endpoint_path: &str,
        headers: HeaderMap,
        mut payload: Value,
        request_id_override: Option<String>,
    ) -> Response {
        let body_meta = payload
            .as_object_mut()
            .and_then(|obj| obj.remove("agent_metadata"))
            .and_then(|v| serde_json::from_value::<AgentMetadata>(v).ok());
        let agent = resolve_agent_metadata(body_meta, &headers);

        let is_stream = payload
            .get("stream")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let max_tokens = payload
            .get("max_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(64) as usize;
        let prompt_text = if let Some(p) = payload.get("prompt").and_then(|v| v.as_str()) {
            p.to_string()
        } else if let Some(msgs) = payload.get("messages").and_then(|v| v.as_array()) {
            let parsed: Vec<ChatMessage> = msgs
                .iter()
                .filter_map(|m| serde_json::from_value::<ChatMessage>(m.clone()).ok())
                .collect();
            format_chat_prompt(&parsed)
        } else {
            payload.to_string()
        };

        let tokens = match self.tokenizer.encode(&prompt_text, false) {
            Ok(t) => t,
            Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
        };
        let req_id = request_id_override
            .unwrap_or_else(|| format!("proxy-{}", uuid::Uuid::new_v4().simple()));

        let permit = match self
            .acquire_permit(req_id, tokens.clone(), agent, max_tokens)
            .await
        {
            Ok(p) => p,
            Err((code, msg)) => return (code, msg).into_response(),
        };

        let upstream_url = format!(
            "{}{}",
            self.cfg.upstream_url.trim_end_matches('/'),
            endpoint_path
        );
        let upstream_resp = match self.client.post(&upstream_url).json(&payload).send().await {
            Ok(r) => r,
            Err(e) => {
                self.on_request_finished(&permit, &tokens, ProxyOutcome::failed(0));
                return (StatusCode::BAD_GATEWAY, format!("upstream connect error: {e}"))
                    .into_response();
            }
        };

        let status = StatusCode::from_u16(upstream_resp.status().as_u16())
            .unwrap_or(StatusCode::BAD_GATEWAY);
        if !status.is_success() {
            let err_body = upstream_resp.text().await.unwrap_or_default();
            self.on_request_finished(&permit, &tokens, ProxyOutcome::failed(0));
            return (status, err_body).into_response();
        }

        if !is_stream {
            let body_bytes = match upstream_resp.bytes().await {
                Ok(b) => b,
                Err(e) => {
                    self.on_request_finished(&permit, &tokens, ProxyOutcome::failed(0));
                    return (StatusCode::BAD_GATEWAY, e.to_string()).into_response();
                }
            };
            let e2e_us = permit.submitted_at.elapsed().as_micros() as u64;
            let completion_toks = serde_json::from_slice::<Value>(&body_bytes)
                .ok()
                .and_then(|v| v["usage"]["completion_tokens"].as_u64())
                .unwrap_or(1) as usize;
            let ttft_us = e2e_us;
            let tpot_us = if completion_toks > 1 {
                e2e_us / (completion_toks as u64)
            } else {
                0
            };
            self.on_leader_ttft(&permit, &tokens, ttft_us);
            self.on_request_finished(
                &permit,
                &tokens,
                ProxyOutcome {
                    gen_tokens: completion_toks,
                    ttft_us,
                    tpot_us,
                    e2e_us,
                    failed: false,
                },
            );
            let mut resp = (
                status,
                [(axum::http::header::CONTENT_TYPE, "application/json")],
                body_bytes,
            )
                .into_response();
            attach_proxy_headers(resp.headers_mut(), &permit, ttft_us);
            return resp;
        }

        // Streaming SSE passthrough: monitor first-token arrival without buffering payloads.
        let state_arc = Arc::clone(self);
        let permit_arc = Arc::new(permit);
        let tokens_arc = Arc::new(tokens);
        let byte_stream = upstream_resp.bytes_stream();

        struct DropCleanup {
            state: Arc<AcaasProxyState>,
            permit: Arc<UpstreamPermit>,
            tokens: Arc<Vec<u32>>,
            first_token_us: Option<u64>,
            chunks_seen: usize,
            finished: bool,
        }
        impl Drop for DropCleanup {
            fn drop(&mut self) {
                if !self.finished {
                    let e2e = self.permit.submitted_at.elapsed().as_micros() as u64;
                    let ttft = self.first_token_us.unwrap_or(e2e);
                    let tpot = if self.chunks_seen > 1 {
                        e2e.saturating_sub(ttft) / (self.chunks_seen as u64 - 1)
                    } else {
                        0
                    };
                    self.state.on_request_finished(
                        &self.permit,
                        &self.tokens,
                        ProxyOutcome {
                            gen_tokens: self.chunks_seen,
                            ttft_us: ttft,
                            tpot_us: tpot,
                            e2e_us: e2e,
                            failed: true,
                        },
                    );
                }
            }
        }

        let guard = Arc::new(Mutex::new(DropCleanup {
            state: Arc::clone(&state_arc),
            permit: Arc::clone(&permit_arc),
            tokens: Arc::clone(&tokens_arc),
            first_token_us: None,
            chunks_seen: 0,
            finished: false,
        }));

        let guard_stream = Arc::clone(&guard);
        let mapped = byte_stream.map(move |chunk_res| {
            let mut g = guard_stream.lock();
            match chunk_res {
                Ok(bytes) => {
                    if g.first_token_us.is_none() && !bytes.is_empty() {
                        let ttft = g.permit.submitted_at.elapsed().as_micros() as u64;
                        g.first_token_us = Some(ttft);
                        g.state.on_leader_ttft(&g.permit, &g.tokens, ttft);
                    }
                    // Count SSE events seen without delaying bytes.
                    let event_lines = bytes.iter().filter(|&&b| b == b'\n').count() / 2;
                    g.chunks_seen += event_lines.max(1);
                    if bytes.windows(6).any(|w| w == b"[DONE]") && !g.finished {
                        g.finished = true;
                        let e2e = g.permit.submitted_at.elapsed().as_micros() as u64;
                        let ttft = g.first_token_us.unwrap_or(e2e);
                        let toks = g.chunks_seen.max(1);
                        let tpot = if toks > 1 {
                            e2e.saturating_sub(ttft) / (toks as u64 - 1)
                        } else {
                            0
                        };
                        g.state.on_request_finished(
                            &g.permit,
                            &g.tokens,
                            ProxyOutcome {
                                gen_tokens: toks,
                                ttft_us: ttft,
                                tpot_us: tpot,
                                e2e_us: e2e,
                                failed: false,
                            },
                        );
                    }
                    Ok::<_, std::io::Error>(bytes)
                }
                Err(e) => {
                    if !g.finished {
                        g.finished = true;
                        let e2e = g.permit.submitted_at.elapsed().as_micros() as u64;
                        g.state
                            .on_request_finished(&g.permit, &g.tokens, ProxyOutcome::failed(e2e));
                    }
                    Err(std::io::Error::other(e))
                }
            }
        });

        // Wrap stream completion in case upstream closes gracefully without explicit [DONE].
        let guard_end = Arc::clone(&guard);
        let final_stream = mapped.chain(futures::stream::once(async move {
            let mut g = guard_end.lock();
            if !g.finished {
                g.finished = true;
                let e2e = g.permit.submitted_at.elapsed().as_micros() as u64;
                let ttft = g.first_token_us.unwrap_or(e2e);
                let toks = g.chunks_seen.max(1);
                let tpot = if toks > 1 {
                    e2e.saturating_sub(ttft) / (toks as u64 - 1)
                } else {
                    0
                };
                g.state.on_request_finished(
                    &g.permit,
                    &g.tokens,
                    ProxyOutcome {
                        gen_tokens: toks,
                        ttft_us: ttft,
                        tpot_us: tpot,
                        e2e_us: e2e,
                        failed: false,
                    },
                );
            }
            Ok::<_, std::io::Error>(bytes::Bytes::new())
        }));

        let mut resp = Response::new(Body::from_stream(final_stream));
        resp.headers_mut().insert(
            axum::http::header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
        resp.headers_mut().insert(
            axum::http::header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache"),
        );
        resp
    }

    pub async fn handle_agent_dag_proxy(self: &Arc<Self>, payload: Value) -> Response {
        let Some(nodes) = payload.get("nodes").and_then(|v| v.as_array()).cloned() else {
            return (StatusCode::BAD_REQUEST, "missing nodes array").into_response();
        };
        let model = payload
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or(&self.cfg.model_name)
            .to_string();

        let mut tasks = Vec::with_capacity(nodes.len());
        for node in nodes {
            let rid = node["request_id"]
                .as_str()
                .unwrap_or("dag-node")
                .to_string();
            let prompt = node["prompt"].as_str().unwrap_or("").to_string();
            let max_tokens = node["max_tokens"].as_u64().unwrap_or(32);
            let meta = node.get("agent_metadata").cloned();
            let mut req_body = json!({
                "model": model,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": false,
            });
            if let Some(m) = meta {
                req_body["agent_metadata"] = m;
            }
            let st = Arc::clone(self);
            tasks.push(tokio::spawn(async move {
                let t0 = Instant::now();
                let resp = st
                    .handle_openai_proxy("/v1/completions", HeaderMap::new(), req_body, Some(rid.clone()))
                    .await;
                let status = resp.status();
                let bytes = axum::body::to_bytes(resp.into_body(), 8 * 1024 * 1024)
                    .await
                    .unwrap_or_default();
                let parsed: Value = serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({"raw": String::from_utf8_lossy(&bytes).to_string()}));
                (rid, status, t0.elapsed().as_micros() as u64, parsed)
            }));
        }

        let mut results = Vec::with_capacity(tasks.len());
        for h in tasks {
            match h.await {
                Ok((rid, status, e2e_us, body)) => {
                    if !status.is_success() {
                        return (status, body.to_string()).into_response();
                    }
                    let text = body["choices"][0]["text"].as_str().unwrap_or("").to_string();
                    results.push(json!({
                        "request_id": rid,
                        "text": text,
                        "finish_reason": body["choices"][0]["finish_reason"],
                        "usage": body["usage"],
                        "gateway_e2e_us": e2e_us,
                    }));
                }
                Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
            }
        }
        Json(json!({ "model": model, "results": results })).into_response()
    }
}

fn attach_proxy_headers(headers: &mut HeaderMap, permit: &UpstreamPermit, ttft_us: u64) {
    if let Ok(v) = HeaderValue::from_str(&ttft_us.to_string()) {
        headers.insert("x-server-ttft-us", v);
    }
    if let Ok(v) = HeaderValue::from_str(&permit.warm_cache_tokens.to_string()) {
        headers.insert("x-prefix-hit-tokens", v);
    }
}
