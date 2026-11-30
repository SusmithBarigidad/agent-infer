//! Continuous batching scheduler, adaptive chunked prefill, KV preemption, and async engine runtime.

pub mod coalescing;
pub mod config;
pub mod cost_model;
pub mod engine;
pub mod policy;
pub mod queue;
pub mod request;
pub mod scheduler;

pub use coalescing::{CoalesceDecision, InFlightPrefixTracker};
pub use config::{ChunkedPrefillPolicy, CoalesceConfig, SchedulerConfig};
pub use cost_model::HardwareCostModel;
pub use engine::InferenceEngine;
pub use policy::{
    AcaasConfig, AcaasDecisionEngine, ActiveLeaderObservation, AdmissionEval,
    AgentSchedulingPolicy, CoalesceEval, DeferReason, RequestObservation, SchedulingAction,
    SchedulingPolicy, SystemObservation,
};
pub use request::{
    CancelGuard, InferenceRequest, RequestCompletionStats, RequestError, RequestHandle,
    SamplingParams, TokenEvent,
};
pub use scheduler::{ContinuousBatchScheduler, SchedulerClock, SchedulerError};
