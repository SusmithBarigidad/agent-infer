//! Hardware-agnostic paged KV-cache block memory pool, ownership, and staging buffers.

pub mod backend;
pub mod block_pool;
pub mod staging;

pub use backend::{DeviceKind, HostMemoryBackend, MemoryBackend, MemoryRegion};
pub use block_pool::{BlockConfig, BlockId, BlockPool, MemoryError, PoolStats};
pub use staging::{PinnedStagingPool, StagingBuffer};
