//! Native Rust tokenization and streaming UTF-8 boundary-safe detokenization.

pub mod detokenizer;
pub mod fast_tokenizer;
pub mod hf_tokenizer;

use thiserror::Error;

pub use detokenizer::StreamingDetokenizer;
pub use fast_tokenizer::FastByteTokenizer;
pub use hf_tokenizer::HfTokenizer;

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("failed to load tokenizer: {0}")]
    Load(String),
    #[error("tokenization failed: {0}")]
    Encode(String),
    #[error("detokenization failed: {0}")]
    Decode(String),
}

/// Thread-safe tokenizer interface shared across HTTP server and benchmark clients.
pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, TokenizerError>;
    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, TokenizerError>;
    fn vocab_size(&self) -> usize;
    fn eos_token_id(&self) -> u32;
}
