//! Low-overhead latency histograms, atomic counters, SLO goodput tracking, and Prometheus export.

pub mod histogram;
pub mod slo;
pub mod telemetry;

pub use histogram::{LatencyHistogram, LatencySummary};
pub use slo::{GoodputTracker, SloConfig};
pub use telemetry::{init_tracing, MetricsRegistry, MetricsSnapshot};
