use std::sync::Arc;

use crate::{Tokenizer, TokenizerError};

/// Incremental UTF-8 boundary-safe streaming detokenizer.
///
/// Decodes newly emitted tokens in O(1) incremental windows without re-decoding the entire
/// sequence on every generated token, buffering incomplete multi-byte UTF-8 sequences
/// (`U+FFFD` replacement chars) until the next token completes the scalar value.
pub struct StreamingDetokenizer {
    tokenizer: Arc<dyn Tokenizer>,
    pending_ids: Vec<u32>,
    emitted_prefix_len: usize,
    skip_special_tokens: bool,
}

impl StreamingDetokenizer {
    pub fn new(tokenizer: Arc<dyn Tokenizer>, skip_special_tokens: bool) -> Self {
        Self {
            tokenizer,
            pending_ids: Vec::with_capacity(8),
            emitted_prefix_len: 0,
            skip_special_tokens,
        }
    }

    /// Pushes one newly sampled token ID and returns any newly completed valid UTF-8 delta.
    pub fn step(&mut self, token_id: u32) -> Result<String, TokenizerError> {
        self.pending_ids.push(token_id);
        let decoded = self
            .tokenizer
            .decode(&self.pending_ids, self.skip_special_tokens)?;
        // Hold back incomplete UTF-8 sequences if decoder emitted U+FFFD at the tail.
        if decoded.ends_with('\u{FFFD}') {
            return Ok(String::new());
        }
        let delta = if decoded.len() > self.emitted_prefix_len {
            decoded[self.emitted_prefix_len..].to_string()
        } else {
            String::new()
        };
        // Once a clean boundary is reached, drop old context beyond a tiny lookback window.
        if self.pending_ids.len() > 4 {
            let keep_from = self.pending_ids.len() - 2;
            self.pending_ids.drain(..keep_from);
            let new_prefix = self
                .tokenizer
                .decode(&self.pending_ids, self.skip_special_tokens)?;
            self.emitted_prefix_len = new_prefix.len();
        } else {
            self.emitted_prefix_len = decoded.len();
        }
        Ok(delta)
    }

    /// Flushes any trailing buffered bytes on EOS.
    pub fn finish(&mut self) -> Result<String, TokenizerError> {
        let decoded = self
            .tokenizer
            .decode(&self.pending_ids, self.skip_special_tokens)?;
        let rem = if decoded.len() > self.emitted_prefix_len {
            decoded[self.emitted_prefix_len..].to_string()
        } else {
            String::new()
        };
        self.pending_ids.clear();
        self.emitted_prefix_len = 0;
        Ok(rem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FastByteTokenizer;

    #[test]
    fn incremental_utf8_multibyte_stream() {
        let tok: Arc<dyn Tokenizer> = Arc::new(FastByteTokenizer::new());
        let ids = tok.encode("hi 🚀!", false).unwrap();
        let mut stream = StreamingDetokenizer::new(tok, true);
        let mut assembled = String::new();
        for id in ids {
            assembled.push_str(&stream.step(id).unwrap());
        }
        assembled.push_str(&stream.finish().unwrap());
        assert_eq!(assembled, "hi 🚀!");
    }
}
