use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use inference_agent::AgentMetadata;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 64,
            temperature: 0.0,
            top_p: 1.0,
        }
    }
}

/// Request submitted to `InferenceEngine`.
#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub request_id: String,
    pub prompt_tokens: Vec<u32>,
    pub sampling: SamplingParams,
    pub eos_token_id: u32,
    pub agent: AgentMetadata,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RequestCompletionStats {
    pub prompt_tokens: usize,
    pub prefix_hit_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_us: u64,
    pub tpot_us: u64,
    pub e2e_us: u64,
    pub scheduler_overhead_us: u64,
}

#[derive(Debug, Error, Clone)]
pub enum RequestError {
    #[error("request rejected due to engine backpressure: {0}")]
    Overloaded(String),
    #[error("request cancelled")]
    Cancelled,
    #[error("execution failed: {0}")]
    ExecutionFailed(String),
}

/// Streamed token or completion event emitted by `InferenceEngine`.
#[derive(Debug, Clone)]
pub enum TokenEvent {
    Token {
        token_id: u32,
        is_first: bool,
        elapsed_us: u64,
    },
    Finished {
        finish_reason: &'static str,
        stats: RequestCompletionStats,
    },
    Error(RequestError),
}

/// Guard that cancels the associated request when dropped (unless explicitly disarmed).
pub struct CancelGuard {
    cancel_flag: Arc<AtomicBool>,
    armed: bool,
}

impl CancelGuard {
    pub fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.cancel_flag.store(true, Ordering::Release);
        }
    }
}

/// Caller handle for receiving streamed tokens and cancelling an in-flight request.
pub struct RequestHandle {
    pub request_id: String,
    pub rx: mpsc::UnboundedReceiver<TokenEvent>,
    cancel_flag: Option<Arc<AtomicBool>>,
    pub submitted_at: Instant,
}

impl RequestHandle {
    pub(crate) fn new(
        request_id: String,
        rx: mpsc::UnboundedReceiver<TokenEvent>,
        cancel_flag: Arc<AtomicBool>,
        submitted_at: Instant,
    ) -> Self {
        Self {
            request_id,
            rx,
            cancel_flag: Some(cancel_flag),
            submitted_at,
        }
    }

    /// Splits the handle into its token receiver and a drop-based `CancelGuard`.
    pub fn into_stream_parts(mut self) -> (mpsc::UnboundedReceiver<TokenEvent>, CancelGuard) {
        let dummy = mpsc::unbounded_channel().1;
        let rx = std::mem::replace(&mut self.rx, dummy);
        let flag = self.cancel_flag.take().expect("cancel_flag present");
        (
            rx,
            CancelGuard {
                cancel_flag: flag,
                armed: true,
            },
        )
    }

    /// Signals cancellation to the scheduler so unshared KV blocks are freed promptly.
    pub fn cancel(&self) {
        if let Some(ref flag) = self.cancel_flag {
            flag.store(true, Ordering::Release);
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Acquire))
    }
}

impl Drop for RequestHandle {
    fn drop(&mut self) {
        // Dropping an unsplit handle (e.g. non-streaming timeout) cancels the request.
        if let Some(ref flag) = self.cancel_flag {
            flag.store(true, Ordering::Release);
        }
    }
}
