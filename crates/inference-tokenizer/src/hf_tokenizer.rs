use std::path::Path;

use crate::{Tokenizer, TokenizerError};

/// Native Rust HuggingFace `tokenizer.json` wrapper (uses `fancy-regex`, zero Python/C deps).
pub struct HfTokenizer {
    inner: tokenizers::Tokenizer,
    eos_id: u32,
}

impl HfTokenizer {
    pub fn from_file(path: impl AsRef<Path>, eos_token_id: Option<u32>) -> Result<Self, TokenizerError> {
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| TokenizerError::Load(e.to_string()))?;
        let eos_id = eos_token_id
            .or_else(|| inner.token_to_id("<|im_end|>"))
            .or_else(|| inner.token_to_id("<|endoftext|>"))
            .or_else(|| inner.token_to_id("</s>"))
            .unwrap_or(151_645);
        Ok(Self { inner, eos_id })
    }
}

impl Tokenizer for HfTokenizer {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, TokenizerError> {
        let encoding = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| TokenizerError::Encode(e.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, TokenizerError> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| TokenizerError::Decode(e.to_string()))
    }

    fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    fn eos_token_id(&self) -> u32 {
        self.eos_id
    }
}
