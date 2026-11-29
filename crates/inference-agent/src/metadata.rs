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
}

impl AgentMetadata {
    #[inline]
    pub fn has_dag_constraints(&self) -> bool {
        self.parent_request_id.is_some()
            || !self.dependency_ids.is_empty()
            || self.session_id.is_some()
            || self.expected_followup
    }

    #[inline]
    pub fn effective_tenant(&self) -> &str {
        self.tenant_id.as_deref().unwrap_or("default")
    }
}
