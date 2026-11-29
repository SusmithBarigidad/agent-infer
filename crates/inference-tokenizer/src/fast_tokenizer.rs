use rustc_hash::FxHashMap;

use crate::{Tokenizer, TokenizerError};

/// Deterministic offline byte/wordpiece-hybrid tokenizer with zero external model files.
///
/// Token IDs `[0..=255]` map directly to raw UTF-8 bytes, `256` is EOS, `257` is BOS,
/// and common English/agent keywords map to compact subword IDs `[258..]` so prompts
/// achieve realistic token compression and exact round-trip decoding.
pub struct FastByteTokenizer {
    eos_id: u32,
    bos_id: u32,
    word_to_id: FxHashMap<&'static str, u32>,
    id_to_word: Vec<&'static str>,
}

const COMMON_TOKENS: &[&str] = &[
    " the ", " and ", " for ", " with ", " that ", " this ", " from ", " into ",
    " function ", " struct ", " impl ", " async ", " await ", " return ", "agent",
    "system", "user", "assistant", "context", "repository", "benchmark", "cache",
    "prefix", "token", "latency", "scheduler", "inference", "kernel", "memory",
    "block", "batch", "request", "response", "subagent", "parent", "child",
];

impl Default for FastByteTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl FastByteTokenizer {
    pub fn new() -> Self {
        let mut word_to_id = FxHashMap::default();
        let mut id_to_word = Vec::with_capacity(COMMON_TOKENS.len());
        for (i, &w) in COMMON_TOKENS.iter().enumerate() {
            let id = 258 + i as u32;
            word_to_id.insert(w, id);
            id_to_word.push(w);
        }
        Self {
            eos_id: 256,
            bos_id: 257,
            word_to_id,
            id_to_word,
        }
    }
}

impl Tokenizer for FastByteTokenizer {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, TokenizerError> {
        let mut out = Vec::with_capacity(text.len() + usize::from(add_special_tokens));
        if add_special_tokens {
            out.push(self.bos_id);
        }
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            // Greedy match longest known common token on UTF-8 boundaries.
            let mut matched = None;
            if text.is_char_boundary(i) {
                let rem = &text[i..];
                for (&kw, &id) in &self.word_to_id {
                    if rem.starts_with(kw) {
                        match matched {
                            Some((best_len, _)) if best_len >= kw.len() => {}
                            _ => matched = Some((kw.len(), id)),
                        }
                    }
                }
            }
            if let Some((len, id)) = matched {
                out.push(id);
                i += len;
            } else {
                out.push(bytes[i] as u32);
                i += 1;
            }
        }
        Ok(out)
    }

    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, TokenizerError> {
        let mut buf = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            if id == self.eos_id || id == self.bos_id {
                if !skip_special_tokens {
                    buf.extend_from_slice(if id == self.eos_id { b"<eos>" } else { b"<bos>" });
                }
            } else if id < 256 {
                buf.push(id as u8);
            } else if let Some(&word) = self.id_to_word.get((id - 258) as usize) {
                buf.extend_from_slice(word.as_bytes());
            } else {
                // Deterministic fallback token text for simulated model-generated IDs.
                let tag = format!(" tok{id}");
                buf.extend_from_slice(tag.as_bytes());
            }
        }
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    fn vocab_size(&self) -> usize {
        151_936 // Qwen3 vocabulary size compatibility
    }

    fn eos_token_id(&self) -> u32 {
        self.eos_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_utf8_and_keywords() {
        let tok = FastByteTokenizer::new();
        let text = "Hello agent! This is a benchmark for prefix cache with UTF-8: café 🚀";
        let ids = tok.encode(text, true).unwrap();
        assert_eq!(ids[0], 257);
        let decoded = tok.decode(&ids, true).unwrap();
        assert_eq!(decoded, text);
    }
}
