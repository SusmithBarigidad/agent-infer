use axum::http::HeaderMap;
use inference_agent::AgentMetadata;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub agent_metadata: Option<AgentMetadata>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: String,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub agent_metadata: Option<AgentMetadata>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AgentDagNodeInput {
    pub request_id: String,
    pub prompt: String,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub agent_metadata: AgentMetadata,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AgentDagSubmitRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub nodes: Vec<AgentDagNodeInput>,
}

fn default_max_tokens() -> usize {
    64
}

/// Merges optional JSON `agent_metadata` with HTTP `X-*` headers so standard OpenAI clients
/// work unchanged while agentic orchestrators can supply either JSON fields or HTTP headers.
pub fn resolve_agent_metadata(
    body_meta: Option<AgentMetadata>,
    headers: &HeaderMap,
) -> AgentMetadata {
    let mut meta = body_meta.unwrap_or_default();
    if meta.session_id.is_none() {
        meta.session_id = header_str(headers, "x-session-id");
    }
    if meta.parent_request_id.is_none() {
        meta.parent_request_id = header_str(headers, "x-parent-request-id");
    }
    if meta.agent_id.is_none() {
        meta.agent_id = header_str(headers, "x-agent-id");
    }
    if meta.tenant_id.is_none() {
        meta.tenant_id = header_str(headers, "x-tenant-id");
    }
    if meta.adapter_id.is_none() {
        meta.adapter_id = header_str(headers, "x-adapter-id");
    }
    if meta.priority.is_none() {
        meta.priority = header_str(headers, "x-priority").and_then(|s| s.parse::<i32>().ok());
    }
    if meta.deadline_ms.is_none() {
        meta.deadline_ms = header_str(headers, "x-deadline-ms").and_then(|s| s.parse::<u64>().ok());
    }
    if meta.workflow_id.is_none() {
        meta.workflow_id = header_str(headers, "x-workflow-id");
    }
    if meta.expected_tool_pause_ms.is_none() {
        meta.expected_tool_pause_ms =
            header_str(headers, "x-tool-pause-ms").and_then(|s| s.parse::<u64>().ok());
    }
    if meta.ttft_slo_ms.is_none() {
        meta.ttft_slo_ms = header_str(headers, "x-ttft-slo-ms").and_then(|s| s.parse::<u64>().ok());
    }
    if meta.tpot_slo_ms.is_none() {
        meta.tpot_slo_ms = header_str(headers, "x-tpot-slo-ms").and_then(|s| s.parse::<u64>().ok());
    }
    meta
}

fn header_str(headers: &HeaderMap, key: &str) -> Option<String> {
    headers
        .get(key)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
}

pub fn format_chat_prompt(messages: &[ChatMessage]) -> String {
    let mut out = String::with_capacity(messages.len() * 64);
    for msg in messages {
        out.push_str("<|im_start|>");
        out.push_str(&msg.role);
        out.push('\n');
        out.push_str(&msg.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

#[derive(Debug, Serialize)]
pub struct UsageStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub prefix_hit_tokens: usize,
    pub server_ttft_us: u64,
    pub server_tpot_us: u64,
    pub server_e2e_us: u64,
    pub server_scheduler_overhead_us: u64,
}

#[derive(Debug, Serialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatMessage,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: UsageStats,
}

#[derive(Debug, Serialize)]
pub struct CompletionChoice {
    pub index: usize,
    pub text: String,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: UsageStats,
}
