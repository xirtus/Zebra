// SPDX-License-Identifier: GPL-3.0-only
//! Host-only helpers (feature `std`): a thread pool over std threads.

use crate::ops::Pool;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Splits each `for_each` across `n` scoped std threads, handing out work by counter.
pub struct Threads(pub usize);

impl Threads {
    pub fn available() -> Threads {
        Threads(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
    }
}

impl Pool for Threads {
    fn threads(&self) -> usize {
        self.0
    }
    fn for_each(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        let next = AtomicUsize::new(0);
        let work = || loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            f(i);
        };
        std::thread::scope(|s| {
            for _ in 1..self.0.min(n) {
                s.spawn(work);
            }
            work();
        });
    }
}
