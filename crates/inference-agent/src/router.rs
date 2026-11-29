use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::metadata::AgentMetadata;

/// Runtime load & prefix-cache state advertised by a single worker shard/replica.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerShardState {
    pub worker_id: String,
    pub endpoint: String,
    pub queue_depth: usize,
    pub kv_utilization: f64,
    pub estimated_prefix_hit_tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacementDecision {
    pub worker_id: String,
    pub endpoint: String,
    pub score: f64,
    pub session_affine: bool,
}

/// Cache-aware & session-affine router for placing subagents across worker shards.
pub struct CacheAwareRouter {
    session_affinity: FxHashMap<String, String>,
}

impl Default for CacheAwareRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl CacheAwareRouter {
    pub fn new() -> Self {
        Self {
            session_affinity: FxHashMap::default(),
        }
    }

    /// Selects the highest-scoring worker balancing prefix cache reuse, session affinity,
    /// KV headroom, and queue load.
    pub fn route(
        &mut self,
        meta: &AgentMetadata,
        shards: &[WorkerShardState],
    ) -> Option<PlacementDecision> {
        if shards.is_empty() {
            return None;
        }
        let affine_worker = meta
            .session_id
            .as_ref()
            .and_then(|sid| self.session_affinity.get(sid))
            .cloned();

        let mut best: Option<PlacementDecision> = None;
        for shard in shards {
            let is_affine = affine_worker.as_deref() == Some(shard.worker_id.as_str());
            let prefix_score = (shard.estimated_prefix_hit_tokens as f64) * 0.5;
            let affinity_score = if is_affine { 500.0 } else { 0.0 };
            let load_penalty =
                (shard.queue_depth as f64) * 40.0 + shard.kv_utilization * 400.0;
            let score = prefix_score + affinity_score - load_penalty;

            let replace = match &best {
                None => true,
                Some(b) => score > b.score,
            };
            if replace {
                best = Some(PlacementDecision {
                    worker_id: shard.worker_id.clone(),
                    endpoint: shard.endpoint.clone(),
                    score,
                    session_affine: is_affine,
                });
            }
        }

        if let (Some(sid), Some(chosen)) = (&meta.session_id, &best) {
            self.session_affinity
                .insert(sid.clone(), chosen.worker_id.clone());
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_prefers_session_affine_and_prefix_warm_worker() {
        let mut router = CacheAwareRouter::new();
        let meta = AgentMetadata {
            session_id: Some("sess-42".to_string()),
            ..Default::default()
        };
        let shards = vec![
            WorkerShardState {
                worker_id: "w0".into(),
                endpoint: "http://127.0.0.1:8001".into(),
                queue_depth: 2,
                kv_utilization: 0.4,
                estimated_prefix_hit_tokens: 2048,
            },
            WorkerShardState {
                worker_id: "w1".into(),
                endpoint: "http://127.0.0.1:8002".into(),
                queue_depth: 1,
                kv_utilization: 0.2,
                estimated_prefix_hit_tokens: 0,
            },
        ];
        let d = router.route(&meta, &shards).unwrap();
        assert_eq!(d.worker_id, "w0");
    }
}
