use inference_agent::AgentMetadata;
use inference_scheduler::{InferenceRequest, SamplingParams};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkloadKind {
    SingleRequest,
    Concurrent(usize),
    ShortContext,
    LongContext,
    ColdCache,
    WarmCache,
    HighPrefixSharing,
    MultiTurn,
    CodingAgentDiscovery,
    ParallelSubagents,
    MixedPrefillDecode,
}

impl WorkloadKind {
    pub fn label(self) -> String {
        match self {
            WorkloadKind::SingleRequest => "single_request".into(),
            WorkloadKind::Concurrent(c) => format!("concurrent_c{c}"),
            WorkloadKind::ShortContext => "short_context_128".into(),
            WorkloadKind::LongContext => "long_context_4096".into(),
            WorkloadKind::ColdCache => "cold_cache".into(),
            WorkloadKind::WarmCache => "warm_cache".into(),
            WorkloadKind::HighPrefixSharing => "high_prefix_sharing".into(),
            WorkloadKind::MultiTurn => "multi_turn".into(),
            WorkloadKind::CodingAgentDiscovery => "coding_agent_discovery".into(),
            WorkloadKind::ParallelSubagents => "parallel_subagents".into(),
            WorkloadKind::MixedPrefillDecode => "mixed_prefill_decode".into(),
        }
    }
}

/// Deterministic token sequence generator (values in printable ASCII / common range).
pub fn deterministic_tokens(seed: u64, len: usize) -> Vec<u32> {
    let mut s = seed ^ 0x9e3779b97f4a7c15;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            32 + ((s >> 32) % 94) as u32
        })
        .collect()
}

/// Generates a deterministic list of `InferenceRequest`s for a given `WorkloadKind`.
pub fn generate_workload(kind: WorkloadKind) -> Vec<InferenceRequest> {
    let eos = 256u32;
    match kind {
        WorkloadKind::SingleRequest => vec![InferenceRequest {
            request_id: "single-0".into(),
            prompt_tokens: deterministic_tokens(1, 256),
            sampling: SamplingParams {
                max_tokens: 32,
                ..Default::default()
            },
            eos_token_id: eos,
            agent: AgentMetadata::default(),
        }],
        WorkloadKind::Concurrent(c) => (0..c)
            .map(|i| {
                let mut prompt = deterministic_tokens(42, 256);
                prompt.extend(deterministic_tokens(1000 + i as u64, 64));
                InferenceRequest {
                    request_id: format!("conc-{c}-{i}"),
                    prompt_tokens: prompt,
                    sampling: SamplingParams {
                        max_tokens: 16,
                        ..Default::default()
                    },
                    eos_token_id: eos,
                    agent: AgentMetadata::default(),
                }
            })
            .collect(),
        WorkloadKind::ShortContext => (0..32)
            .map(|i| InferenceRequest {
                request_id: format!("short-{i}"),
                prompt_tokens: deterministic_tokens(100 + i as u64, 128),
                sampling: SamplingParams {
                    max_tokens: 16,
                    ..Default::default()
                },
                eos_token_id: eos,
                agent: AgentMetadata::default(),
            })
            .collect(),
        WorkloadKind::LongContext => (0..8)
            .map(|i| InferenceRequest {
                request_id: format!("long-{i}"),
                prompt_tokens: deterministic_tokens(200 + i as u64, 4096),
                sampling: SamplingParams {
                    max_tokens: 16,
                    ..Default::default()
                },
                eos_token_id: eos,
                agent: AgentMetadata::default(),
            })
            .collect(),
        WorkloadKind::ColdCache => (0..32)
            .map(|i| InferenceRequest {
                request_id: format!("cold-{i}"),
                prompt_tokens: deterministic_tokens(5000 + i as u64, 512),
                sampling: SamplingParams {
                    max_tokens: 16,
                    ..Default::default()
                },
                eos_token_id: eos,
                agent: AgentMetadata::default(),
            })
            .collect(),
        WorkloadKind::WarmCache => {
            let shared = deterministic_tokens(777, 512);
            (0..32)
                .map(|i| InferenceRequest {
                    request_id: format!("warm-{i}"),
                    prompt_tokens: shared.clone(),
                    sampling: SamplingParams {
                        max_tokens: 16,
                        ..Default::default()
                    },
                    eos_token_id: eos,
                    agent: AgentMetadata::default(),
                })
                .collect()
        }
        WorkloadKind::HighPrefixSharing => {
            let system_prompt = deterministic_tokens(888, 2048);
            (0..32)
                .map(|i| {
                    let mut tokens = system_prompt.clone();
                    tokens.extend(deterministic_tokens(9000 + i as u64, 64));
                    InferenceRequest {
                        request_id: format!("prefix-{i}"),
                        prompt_tokens: tokens,
                        sampling: SamplingParams {
                            max_tokens: 16,
                            ..Default::default()
                        },
                        eos_token_id: eos,
                        agent: AgentMetadata::default(),
                    }
                })
                .collect()
        }
        WorkloadKind::MultiTurn => {
            let mut reqs = Vec::new();
            for sess in 0..8 {
                let mut history = deterministic_tokens(300 + sess as u64, 256);
                let mut prev_id: Option<String> = None;
                for turn in 0..4 {
                    history.extend(deterministic_tokens((sess * 100 + turn) as u64, 128));
                    let rid = format!("mt-s{sess}-t{turn}");
                    reqs.push(InferenceRequest {
                        request_id: rid.clone(),
                        prompt_tokens: history.clone(),
                        sampling: SamplingParams {
                            max_tokens: 16,
                            ..Default::default()
                        },
                        eos_token_id: eos,
                        agent: AgentMetadata {
                            session_id: Some(format!("session-{sess}")),
                            parent_request_id: prev_id.clone(),
                            dependency_ids: prev_id.clone().into_iter().collect(),
                            expected_followup: turn < 3,
                            ..Default::default()
                        },
                    });
                    prev_id = Some(rid);
                }
            }
            reqs
        }
        WorkloadKind::CodingAgentDiscovery => {
            let mut reqs = Vec::new();
            let repo_ctx = deterministic_tokens(4242, 1024);
            for wf in 0..4 {
                let sid = format!("code-wf-{wf}");
                let root_id = format!("{sid}-planner");
                let mut planner_toks = repo_ctx.clone();
                planner_toks.extend(deterministic_tokens(10 + wf as u64, 64));
                reqs.push(InferenceRequest {
                    request_id: root_id.clone(),
                    prompt_tokens: planner_toks,
                    sampling: SamplingParams {
                        max_tokens: 16,
                        ..Default::default()
                    },
                    eos_token_id: eos,
                    agent: AgentMetadata {
                        session_id: Some(sid.clone()),
                        agent_id: Some("planner".into()),
                        priority: Some(5),
                        expected_followup: true,
                        ..Default::default()
                    },
                });

                let mut leaf_ids = Vec::new();
                for sub in 0..8 {
                    let sub_id = format!("{sid}-discover-{sub}");
                    leaf_ids.push(sub_id.clone());
                    let mut sub_toks = repo_ctx.clone();
                    sub_toks.extend(deterministic_tokens(100 + (wf * 16 + sub) as u64, 128));
                    reqs.push(InferenceRequest {
                        request_id: sub_id,
                        prompt_tokens: sub_toks,
                        sampling: SamplingParams {
                            max_tokens: if sub == 0 { 48 } else { 12 },
                            ..Default::default()
                        },
                        eos_token_id: eos,
                        agent: AgentMetadata {
                            session_id: Some(sid.clone()),
                            parent_request_id: Some(root_id.clone()),
                            agent_id: Some(format!("discover-{sub}")),
                            dependency_ids: vec![root_id.clone()],
                            deadline_ms: Some(if sub == 0 { 500 } else { 2000 }),
                            expected_followup: true,
                            ..Default::default()
                        },
                    });
                }

                let mut synth_toks = repo_ctx.clone();
                synth_toks.extend(deterministic_tokens(999 + wf as u64, 256));
                reqs.push(InferenceRequest {
                    request_id: format!("{sid}-synthesizer"),
                    prompt_tokens: synth_toks,
                    sampling: SamplingParams {
                        max_tokens: 24,
                        ..Default::default()
                    },
                    eos_token_id: eos,
                    agent: AgentMetadata {
                        session_id: Some(sid),
                        parent_request_id: Some(root_id),
                        agent_id: Some("synthesizer".into()),
                        dependency_ids: leaf_ids,
                        priority: Some(10),
                        ..Default::default()
                    },
                });
            }
            reqs
        }
        WorkloadKind::ParallelSubagents => {
            let shared_ctx = deterministic_tokens(7171, 1024);
            let mut reqs = Vec::new();
            for i in 0..32 {
                let mut toks = shared_ctx.clone();
                toks.extend(deterministic_tokens(8000 + i as u64, 96));
                reqs.push(InferenceRequest {
                    request_id: format!("subagent-{i}"),
                    prompt_tokens: toks,
                    sampling: SamplingParams {
                        max_tokens: 16,
                        ..Default::default()
                    },
                    eos_token_id: eos,
                    agent: AgentMetadata {
                        session_id: Some(format!("fanout-{}", i / 8)),
                        agent_id: Some(format!("worker-{i}")),
                        priority: Some(if i % 8 == 0 { 10 } else { 1 }),
                        expected_followup: true,
                        ..Default::default()
                    },
                });
            }
            reqs
        }
        WorkloadKind::MixedPrefillDecode => {
            let mut reqs = Vec::new();
            for i in 0..16 {
                let is_prefill_heavy = i % 2 == 0;
                reqs.push(InferenceRequest {
                    request_id: format!("mixed-{i}"),
                    prompt_tokens: deterministic_tokens(
                        6000 + i as u64,
                        if is_prefill_heavy { 2048 } else { 64 },
                    ),
                    sampling: SamplingParams {
                        max_tokens: if is_prefill_heavy { 8 } else { 64 },
                        ..Default::default()
                    },
                    eos_token_id: eos,
                    agent: AgentMetadata::default(),
                });
            }
            reqs
        }
    }
}
