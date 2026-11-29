use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};

use crossbeam_queue::SegQueue;
use parking_lot::Mutex;

/// Submission queue supporting both lock-based `VecDeque` (baseline) and lock-free `SegQueue`
/// (ablation / Exp 02) for zero-contention request ingress under high concurrency.
pub enum SubmissionQueue<T> {
    MutexQueue {
        inner: Mutex<VecDeque<T>>,
        len: AtomicUsize,
    },
    LockFree {
        inner: Box<SegQueue<T>>,
        len: AtomicUsize,
    },
}

impl<T> SubmissionQueue<T> {
    pub fn new(use_lockfree: bool) -> Self {
        if use_lockfree {
            Self::LockFree {
                inner: Box::new(SegQueue::new()),
                len: AtomicUsize::new(0),
            }
        } else {
            Self::MutexQueue {
                inner: Mutex::new(VecDeque::new()),
                len: AtomicUsize::new(0),
            }
        }
    }

    #[inline]
    pub fn push(&self, item: T) {
        match self {
            Self::MutexQueue { inner, len } => {
                inner.lock().push_back(item);
                len.fetch_add(1, Ordering::Relaxed);
            }
            Self::LockFree { inner, len } => {
                inner.push(item);
                len.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    pub fn pop(&self) -> Option<T> {
        match self {
            Self::MutexQueue { inner, len } => {
                let item = inner.lock().pop_front();
                if item.is_some() {
                    len.fetch_sub(1, Ordering::Relaxed);
                }
                item
            }
            Self::LockFree { inner, len } => {
                let item = inner.pop();
                if item.is_some() {
                    len.fetch_sub(1, Ordering::Relaxed);
                }
                item
            }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::MutexQueue { len, .. } | Self::LockFree { len, .. } => {
                len.load(Ordering::Relaxed)
            }
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
