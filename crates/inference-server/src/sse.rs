use serde::Serialize;

#[derive(Serialize)]
struct DeltaContent<'a> {
    content: &'a str,
}

#[derive(Serialize)]
struct StreamChoice<'a> {
    index: usize,
    delta: DeltaContent<'a>,
    finish_reason: Option<&'a str>,
}

#[derive(Serialize)]
struct ChatChunkPayload<'a> {
    id: &'a str,
    object: &'static str,
    model: &'a str,
    choices: [StreamChoice<'a>; 1],
}

/// Formats an OpenAI-compatible SSE chunk JSON payload (baseline `serde_json`).
#[inline]
pub fn format_chat_sse_chunk(
    id: &str,
    model: &str,
    delta_text: &str,
    finish_reason: Option<&str>,
) -> String {
    let payload = ChatChunkPayload {
        id,
        object: "chat.completion.chunk",
        model,
        choices: [StreamChoice {
            index: 0,
            delta: DeltaContent {
                content: delta_text,
            },
            finish_reason,
        }],
    };
    serde_json::to_string(&payload).unwrap_or_default()
}
