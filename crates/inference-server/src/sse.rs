/// Formats an OpenAI-compatible SSE chunk JSON payload directly into a preallocated `String`,
/// bypassing `serde_json` struct reflection and intermediate allocations on the token hot path.
#[inline]
pub fn format_chat_sse_chunk(
    id: &str,
    model: &str,
    delta_text: &str,
    finish_reason: Option<&str>,
) -> String {
    let cap = 128 + id.len() + model.len() + delta_text.len() * 2;
    let mut out = String::with_capacity(cap);
    out.push_str("{\"id\":\"");
    push_json_escaped(&mut out, id);
    out.push_str("\",\"object\":\"chat.completion.chunk\",\"model\":\"");
    push_json_escaped(&mut out, model);
    out.push_str("\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"");
    push_json_escaped(&mut out, delta_text);
    out.push_str("\"},\"finish_reason\":");
    match finish_reason {
        Some(reason) => {
            out.push('"');
            push_json_escaped(&mut out, reason);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push_str("}]}");
    out
}

#[inline]
fn push_json_escaped(out: &mut String, s: &str) {
    // Fast path when no escaping is needed (common case for English/ASCII subwords).
    if s.bytes().all(|b| b >= 0x20 && b != b'"' && b != b'\\') {
        out.push_str(s);
        return;
    }
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn direct_sse_json_escapes_special_chars_and_utf8() {
        let s = format_chat_sse_chunk(
            "chatcmpl-1",
            "Qwen/Qwen3-8B",
            "line1\n\"quoted\"\\path\t🚀",
            Some("stop"),
        );
        let v: Value = serde_json::from_str(&s).expect("valid JSON");
        assert_eq!(v["id"], "chatcmpl-1");
        assert_eq!(v["object"], "chat.completion.chunk");
        assert_eq!(v["model"], "Qwen/Qwen3-8B");
        assert_eq!(
            v["choices"][0]["delta"]["content"],
            "line1\n\"quoted\"\\path\t🚀"
        );
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
    }
}
