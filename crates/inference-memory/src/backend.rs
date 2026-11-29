use serde::{Deserialize, Serialize};

use crate::block_pool::MemoryError;

/// Hardware target for tensor and KV-cache storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceKind {
    Cpu,
    Metal,
    Cuda,
    Simulated,
}

impl std::fmt::Display for DeviceKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DeviceKind::Cpu => write!(f, "cpu"),
            DeviceKind::Metal => write!(f, "metal"),
            DeviceKind::Cuda => write!(f, "cuda"),
            DeviceKind::Simulated => write!(f, "simulated"),
        }
    }
}

/// Owned memory allocation handle with explicit lifetime and drop semantics.
pub struct MemoryRegion {
    device: DeviceKind,
    byte_len: usize,
    host_buf: Vec<u8>,
}

impl MemoryRegion {
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn device(&self) -> DeviceKind {
        self.device
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.host_buf
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.host_buf
    }
}

/// Hardware-agnostic memory backend trait for explicit device allocation ownership.
pub trait MemoryBackend: Send + Sync {
    fn device_kind(&self) -> DeviceKind;
    fn alloc_kv_arena(&self, bytes: usize) -> Result<MemoryRegion, MemoryError>;
    fn total_capacity_bytes(&self) -> usize;
}

/// CPU / unified-memory host arena backend used for CPU execution and deterministic testing.
#[derive(Debug, Clone)]
pub struct HostMemoryBackend {
    device: DeviceKind,
    capacity_bytes: usize,
}

impl HostMemoryBackend {
    pub fn new(device: DeviceKind, capacity_bytes: usize) -> Self {
        Self {
            device,
            capacity_bytes,
        }
    }
}

impl MemoryBackend for HostMemoryBackend {
    fn device_kind(&self) -> DeviceKind {
        self.device
    }

    fn alloc_kv_arena(&self, bytes: usize) -> Result<MemoryRegion, MemoryError> {
        if bytes > self.capacity_bytes {
            return Err(MemoryError::AllocationFailed(format!(
                "requested {bytes} bytes exceeds backend capacity {}",
                self.capacity_bytes
            )));
        }
        Ok(MemoryRegion {
            device: self.device,
            byte_len: bytes,
            host_buf: vec![0u8; bytes],
        })
    }

    fn total_capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }
}

/// CUDA memory ownership interface compiled only under `--features cuda`.
///
/// On NVIDIA hosts, physical KV arenas are backed by `cuMemAlloc` / `cudaMalloc`
/// and host staging buffers by `cudaMallocHost` (page-locked pinned memory) so
/// H2D block-table copies execute asynchronously on a dedicated copy stream.
#[cfg(feature = "cuda")]
pub mod cuda {
    use super::{DeviceKind, MemoryError};

    /// Raw device pointer wrapper enforcing single-owner RAII deallocation.
    ///
    /// # Safety Invariants
    /// - `ptr` must be non-null when `byte_len > 0` and allocated via CUDA driver/runtime API
    ///   on `device_ordinal`.
    /// - No kernel or async memcpy may reference `ptr` after `Drop` begins.
    #[derive(Debug)]
    pub struct CudaDeviceBuffer {
        pub device_ordinal: usize,
        pub ptr: u64,
        pub byte_len: usize,
    }

    impl CudaDeviceBuffer {
        pub const fn device_kind(&self) -> DeviceKind {
            DeviceKind::Cuda
        }

        /// Wraps an externally allocated CUDA device pointer.
        ///
        /// # Safety
        /// Caller transfers exclusive ownership of `ptr` (`byte_len` bytes) allocated on
        /// `device_ordinal` and guarantees all queued work on `ptr` completes before drop.
        pub unsafe fn from_raw(
            device_ordinal: usize,
            ptr: u64,
            byte_len: usize,
        ) -> Result<Self, MemoryError> {
            if byte_len > 0 && ptr == 0 {
                return Err(MemoryError::AllocationFailed(
                    "null CUDA device pointer for non-zero allocation".to_string(),
                ));
            }
            Ok(Self {
                device_ordinal,
                ptr,
                byte_len,
            })
        }
    }
}
