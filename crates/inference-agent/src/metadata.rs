use serde::{Deserialize, Serialize};

/// Optional agentic execution metadata attached to inference requests.
///
/// Requests omitting all fields (`AgentMetadata::default()`) are processed identically to
/// standard independent OpenAI API requests with zero DAG overhead.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentMetadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dependency_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline_ms: Option<u64>,
    #[serde(default)]
    pub expected_followup: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_id: Option<String>,
    /// Optional workflow identifier grouping multi-turn or DAG requests for end-to-end WCT tracking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workflow_id: Option<String>,
    /// Expected external tool-execution gap in ms before the next turn reuses this session's KV prefix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_tool_pause_ms: Option<u64>,
    /// Optional per-request TTFT SLO target in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_slo_ms: Option<u64>,
    /// Optional per-request TPOT SLO target in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tpot_slo_ms: Option<u64>,
}

impl AgentMetadata {
    #[inline]
    pub fn has_dag_constraints(&self) -> bool {
        self.parent_request_id.is_some()
            || !self.dependency_ids.is_empty()
            || self.session_id.is_some()
            || self.expected_followup
    }

    /// Returns true iff any agent workflow, tool-pause, priority, or SLO hint is present.
    /// Requests returning false gracefully take the metadata-free OpenAI fallback path.
    #[inline]
    pub fn has_agent_hints(&self) -> bool {
        self.has_dag_constraints()
            || self.agent_id.is_some()
            || self.priority.is_some()
            || self.deadline_ms.is_some()
            || self.workflow_id.is_some()
            || self.expected_tool_pause_ms.is_some()
            || self.ttft_slo_ms.is_some()
            || self.tpot_slo_ms.is_some()
    }

    #[inline]
    pub fn effective_tenant(&self) -> &str {
        self.tenant_id.as_deref().unwrap_or("default")
    }
}
