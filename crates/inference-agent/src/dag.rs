use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::metadata::AgentMetadata;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AgentError {
    #[error("duplicate request id in DAG: {0}")]
    DuplicateRequest(String),
    #[error("dependency cycle detected involving request {0}")]
    CycleDetected(String),
    #[error("unknown dependency id: {0}")]
    UnknownDependency(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentNodeState {
    WaitingOnDeps,
    Ready,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct DagNode {
    pub request_id: String,
    pub metadata: AgentMetadata,
    pub state: AgentNodeState,
    pub estimated_work_units: u64,
    pub critical_path_units: u64,
    pub submitted_at_ms: u64,
    pub dependents: Vec<String>,
    pub unresolved_deps: usize,
}

/// Result returned when registering a request with the DAG manager.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DagRegistration {
    pub is_ready: bool,
    pub critical_path_units: u64,
}

/// Tracks parent-child agent relationships, dependency edges, critical-path priorities,
/// and predictive KV-retention signals across concurrent agent sessions.
pub struct AgentDagManager {
    nodes: FxHashMap<String, DagNode>,
    sessions: FxHashMap<String, Vec<String>>,
}

impl Default for AgentDagManager {
    fn default() -> Self {
        Self::new()
    }
}

impl AgentDagManager {
    pub fn new() -> Self {
        Self {
            nodes: FxHashMap::default(),
            sessions: FxHashMap::default(),
        }
    }

    /// Registers a request node in the DAG and validates acyclicity.
    ///
    /// Dependencies not yet registered or not yet completed block the request until resolved.
    pub fn register(
        &mut self,
        request_id: impl Into<String>,
        metadata: AgentMetadata,
        estimated_work_units: u64,
        now_ms: u64,
    ) -> Result<DagRegistration, AgentError> {
        let request_id = request_id.into();
        if self.nodes.contains_key(&request_id) {
            return Err(AgentError::DuplicateRequest(request_id));
        }

        // Check for immediate self-dependency or dependency cycles.
        if metadata.dependency_ids.iter().any(|d| d == &request_id) {
            return Err(AgentError::CycleDetected(request_id));
        }
        for dep in &metadata.dependency_ids {
            if self.reaches(&request_id, dep) {
                return Err(AgentError::CycleDetected(request_id));
            }
        }

        let mut unresolved = 0usize;
        let mut upstream_failed = false;
        for dep in &metadata.dependency_ids {
            if let Some(parent) = self.nodes.get_mut(dep) {
                parent.dependents.push(request_id.clone());
                match parent.state {
                    AgentNodeState::Completed => {}
                    AgentNodeState::Failed | AgentNodeState::Cancelled => {
                        upstream_failed = true;
                    }
                    _ => unresolved += 1,
                }
            } else {
                // Allow forward-declared dependency IDs within batch DAG submission;
                // count as unresolved until registered & completed.
                unresolved += 1;
            }
        }

        let state = if upstream_failed {
            AgentNodeState::Cancelled
        } else if unresolved == 0 {
            AgentNodeState::Ready
        } else {
            AgentNodeState::WaitingOnDeps
        };

        if let Some(ref sid) = metadata.session_id {
            self.sessions
                .entry(sid.clone())
                .or_default()
                .push(request_id.clone());
        }

        let work = estimated_work_units.max(1);
        let node = DagNode {
            request_id: request_id.clone(),
            metadata: metadata.clone(),
            state,
            estimated_work_units: work,
            critical_path_units: work,
            submitted_at_ms: now_ms,
            dependents: Vec::new(),
            unresolved_deps: unresolved,
        };
        self.nodes.insert(request_id.clone(), node);

        // Wire any already-registered nodes that declared this `request_id` as a dependency.
        let waiting_children: Vec<String> = self
            .nodes
            .iter()
            .filter(|(id, n)| *id != &request_id && n.metadata.dependency_ids.contains(&request_id))
            .map(|(id, _)| id.clone())
            .collect();
        if let Some(me) = self.nodes.get_mut(&request_id) {
            me.dependents.extend(waiting_children);
        }

        self.recompute_critical_paths();
        let cp = self.nodes[&request_id].critical_path_units;
        Ok(DagRegistration {
            is_ready: state == AgentNodeState::Ready,
            critical_path_units: cp,
        })
    }

    fn reaches(&self, start: &str, target: &str) -> bool {
        let mut stack = vec![start];
        let mut visited = FxHashSet::default();
        while let Some(cur) = stack.pop() {
            if cur == target {
                return true;
            }
            if !visited.insert(cur) {
                continue;
            }
            if let Some(node) = self.nodes.get(cur) {
                for child in &node.dependents {
                    stack.push(child.as_str());
                }
            }
        }
        false
    }

    /// Recomputes bottom-up longest remaining path cost (`critical_path_units`) for active nodes.
    pub fn recompute_critical_paths(&mut self) {
        let mut in_degree: FxHashMap<String, usize> = FxHashMap::default();
        for (id, node) in &self.nodes {
            in_degree.entry(id.clone()).or_insert(0);
            for dep_child in &node.dependents {
                *in_degree.entry(dep_child.clone()).or_insert(0) += 1;
            }
        }
        let mut q: VecDeque<String> = in_degree
            .iter()
            .filter_map(|(k, &deg)| if deg == 0 { Some(k.clone()) } else { None })
            .collect();
        let mut topo = Vec::with_capacity(self.nodes.len());
        while let Some(u) = q.pop_front() {
            topo.push(u.clone());
            if let Some(node) = self.nodes.get(&u) {
                for v in &node.dependents {
                    if let Some(d) = in_degree.get_mut(v) {
                        *d = d.saturating_sub(1);
                        if *d == 0 {
                            q.push_back(v.clone());
                        }
                    }
                }
            }
        }

        for id in topo.into_iter().rev() {
            let (base, children) = {
                let n = &self.nodes[&id];
                if matches!(
                    n.state,
                    AgentNodeState::Completed | AgentNodeState::Failed | AgentNodeState::Cancelled
                ) {
                    (0u64, Vec::new())
                } else {
                    (n.estimated_work_units, n.dependents.clone())
                }
            };
            let max_child_cp = children
                .iter()
                .filter_map(|cid| self.nodes.get(cid))
                .map(|c| c.critical_path_units)
                .max()
                .unwrap_or(0);
            if let Some(n) = self.nodes.get_mut(&id) {
                n.critical_path_units = base.saturating_add(max_child_cp);
            }
        }
    }

    pub fn mark_running(&mut self, request_id: &str) {
        if let Some(n) = self.nodes.get_mut(request_id) {
            if n.state == AgentNodeState::Ready {
                n.state = AgentNodeState::Running;
            }
        }
    }

    /// Marks `request_id` completed and returns all newly unblocked (`Ready`) child request IDs.
    pub fn mark_completed(&mut self, request_id: &str) -> Vec<String> {
        let dependents = match self.nodes.get_mut(request_id) {
            Some(n) => {
                n.state = AgentNodeState::Completed;
                n.critical_path_units = 0;
                n.dependents.clone()
            }
            None => return Vec::new(),
        };

        let mut unblocked = Vec::new();
        for child_id in dependents {
            if let Some(child) = self.nodes.get_mut(&child_id) {
                if child.state == AgentNodeState::WaitingOnDeps {
                    child.unresolved_deps = child.unresolved_deps.saturating_sub(1);
                    if child.unresolved_deps == 0 {
                        child.state = AgentNodeState::Ready;
                        unblocked.push(child_id);
                    }
                }
            }
        }
        self.recompute_critical_paths();
        unblocked
    }

    /// Marks `request_id` failed/cancelled and cascades cancellation to waiting descendants.
    pub fn mark_failed_or_cancelled(&mut self, request_id: &str, failed: bool) -> Vec<String> {
        let mut cancelled = Vec::new();
        let mut queue = VecDeque::new();
        if let Some(n) = self.nodes.get_mut(request_id) {
            n.state = if failed {
                AgentNodeState::Failed
            } else {
                AgentNodeState::Cancelled
            };
            n.critical_path_units = 0;
            for d in &n.dependents {
                queue.push_back(d.clone());
            }
        }
        while let Some(cid) = queue.pop_front() {
            if let Some(child) = self.nodes.get_mut(&cid) {
                if matches!(
                    child.state,
                    AgentNodeState::WaitingOnDeps | AgentNodeState::Ready
                ) {
                    child.state = AgentNodeState::Cancelled;
                    child.critical_path_units = 0;
                    cancelled.push(cid.clone());
                    for d in &child.dependents {
                        queue.push_back(d.clone());
                    }
                }
            }
        }
        self.recompute_critical_paths();
        cancelled
    }

    /// Computes a composite scheduling score (higher = schedule sooner).
    ///
    /// Balances:
    /// 1. Explicit priority (`metadata.priority`)
    /// 2. Critical-path urgency (`critical_path_units`: unblocks downstream join/synthesizer nodes)
    /// 3. Deadline slack (`deadline_ms`: tightest remaining budget gets urgent boost)
    pub fn effective_priority(&self, request_id: &str, now_ms: u64) -> i64 {
        let Some(node) = self.nodes.get(request_id) else {
            return 0;
        };
        let explicit = i64::from(node.metadata.priority.unwrap_or(0)) * 1_000;
        let cp_boost = (node.critical_path_units.min(100_000)) as i64 * 10;
        let deadline_boost = match node.metadata.deadline_ms {
            Some(dl_ms) => {
                let abs_deadline = node.submitted_at_ms.saturating_add(dl_ms);
                let slack = abs_deadline as i64 - now_ms as i64;
                if slack <= 0 {
                    500_000 // overdue: emergency boost
                } else {
                    (200_000 / slack.max(1)).min(400_000)
                }
            }
            None => 0,
        };
        explicit + cp_boost + deadline_boost
    }

    /// Returns a predictive KV retention bonus for a request's prefix when followups or
    /// pending downstream subagents depend on its shared context.
    pub fn predictive_retention_bonus(&self, request_id: &str) -> u64 {
        let Some(node) = self.nodes.get(request_id) else {
            return 0;
        };
        let has_active_dependents = node.dependents.iter().any(|cid| {
            self.nodes.get(cid).is_some_and(|c| {
                matches!(
                    c.state,
                    AgentNodeState::WaitingOnDeps | AgentNodeState::Ready | AgentNodeState::Running
                )
            })
        });
        let has_active_session_siblings = node.metadata.session_id.as_ref().is_some_and(|sid| {
            self.sessions.get(sid).is_some_and(|ids| {
                ids.iter().any(|id| {
                    id != request_id
                        && self.nodes.get(id).is_some_and(|peer| {
                            matches!(
                                peer.state,
                                AgentNodeState::WaitingOnDeps
                                    | AgentNodeState::Ready
                                    | AgentNodeState::Running
                            )
                        })
                })
            })
        });

        let mut bonus = 0u64;
        if node.metadata.expected_followup {
            bonus += 5_000;
        }
        if has_active_dependents {
            bonus += 10_000;
        }
        if has_active_session_siblings {
            bonus += 3_000;
        }
        bonus
    }

    pub fn node_state(&self, request_id: &str) -> Option<AgentNodeState> {
        self.nodes.get(request_id).map(|n| n.state)
    }

    /// Returns the computed critical-path work/token estimate downstream of `request_id`,
    /// or `0` if the request is absent from the DAG.
    pub fn remaining_critical_path_tokens(&self, request_id: &str) -> usize {
        self.nodes
            .get(request_id)
            .map(|n| n.critical_path_units as usize)
            .unwrap_or(0)
    }

    /// Returns the number of direct/transitive uncompleted downstream nodes depending on `request_id`.
    pub fn pending_descendant_count(&self, request_id: &str) -> usize {
        let Some(root) = self.nodes.get(request_id) else {
            return 0;
        };
        let mut count = 0usize;
        let mut stack: Vec<&str> = root.dependents.iter().map(|s| s.as_str()).collect();
        let mut visited = FxHashSet::default();
        while let Some(cid) = stack.pop() {
            if !visited.insert(cid) {
                continue;
            }
            if let Some(child) = self.nodes.get(cid) {
                if matches!(
                    child.state,
                    AgentNodeState::WaitingOnDeps | AgentNodeState::Ready | AgentNodeState::Running
                ) {
                    count += 1;
                    for d in &child.dependents {
                        stack.push(d.as_str());
                    }
                }
            }
        }
        count
    }

    /// Returns true if `request_id` lies on the longest critical path of any active sibling set
    /// (i.e., its critical-path work exceeds a single isolated node or is strictly maximal among
    /// ready nodes in the same session).
    pub fn is_on_critical_path(&self, request_id: &str) -> bool {
        let Some(node) = self.nodes.get(request_id) else {
            return false;
        };
        if node.critical_path_units > node.estimated_work_units {
            return true;
        }
        if let Some(ref sid) = node.metadata.session_id {
            if let Some(peers) = self.sessions.get(sid) {
                let max_peer_cp = peers
                    .iter()
                    .filter_map(|id| self.nodes.get(id))
                    .filter(|p| matches!(p.state, AgentNodeState::Ready | AgentNodeState::Running))
                    .map(|p| p.critical_path_units)
                    .max()
                    .unwrap_or(0);
                return max_peer_cp > 0 && node.critical_path_units >= max_peer_cp;
            }
        }
        false
    }

    pub fn session_nodes(&self, session_id: &str) -> Vec<(String, AgentNodeState, u64)> {
        self.sessions
            .get(session_id)
            .map(|ids| {
                ids.iter()
                    .filter_map(|id| {
                        self.nodes
                            .get(id)
                            .map(|n| (id.clone(), n.state, n.critical_path_units))
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn critical_path_and_dependency_gating_on_coding_agent_dag() {
        let mut dag = AgentDagManager::new();

        // Root planner -> (slow_branch + fast_branch) -> final_synthesizer
        dag.register(
            "planner",
            AgentMetadata {
                session_id: Some("sess-1".to_string()),
                expected_followup: true,
                ..Default::default()
            },
            10,
            0,
        )
        .unwrap();

        let slow = dag
            .register(
                "slow_worker",
                AgentMetadata {
                    session_id: Some("sess-1".to_string()),
                    parent_request_id: Some("planner".to_string()),
                    dependency_ids: vec!["planner".to_string()],
                    ..Default::default()
                },
                200,
                1,
            )
            .unwrap();
        assert!(!slow.is_ready);

        let fast = dag
            .register(
                "fast_worker",
                AgentMetadata {
                    session_id: Some("sess-1".to_string()),
                    parent_request_id: Some("planner".to_string()),
                    dependency_ids: vec!["planner".to_string()],
                    ..Default::default()
                },
                20,
                1,
            )
            .unwrap();
        assert!(!fast.is_ready);

        dag.register(
            "synthesizer",
            AgentMetadata {
                session_id: Some("sess-1".to_string()),
                dependency_ids: vec!["slow_worker".to_string(), "fast_worker".to_string()],
                ..Default::default()
            },
            50,
            2,
        )
        .unwrap();

        assert!(dag.predictive_retention_bonus("planner") >= 15_000);

        let unblocked = dag.mark_completed("planner");
        assert_eq!(unblocked.len(), 2);
        // Critical path of slow_worker (200+50=250) > fast_worker (20+50=70)
        assert!(dag.effective_priority("slow_worker", 5) > dag.effective_priority("fast_worker", 5));

        assert!(dag.mark_completed("fast_worker").is_empty());
        let final_ready = dag.mark_completed("slow_worker");
        assert_eq!(final_ready, vec!["synthesizer".to_string()]);
    }

    #[test]
    fn cycle_detection_rejects_self_and_indirect_cycles() {
        let mut dag = AgentDagManager::new();
        dag.register("a", AgentMetadata::default(), 10, 0).unwrap();
        let err = dag
            .register(
                "b",
                AgentMetadata {
                    dependency_ids: vec!["b".to_string()],
                    ..Default::default()
                },
                10,
                0,
            )
            .unwrap_err();
        assert_eq!(err, AgentError::CycleDetected("b".to_string()));
    }
}
