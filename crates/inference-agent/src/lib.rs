//! Agent-aware inference primitives: metadata, dependency DAGs, critical-path scheduling, and routing.

pub mod dag;
pub mod metadata;
pub mod router;

pub use dag::{AgentDagManager, AgentError, AgentNodeState, DagRegistration};
pub use metadata::AgentMetadata;
pub use router::{CacheAwareRouter, PlacementDecision, WorkerShardState};
