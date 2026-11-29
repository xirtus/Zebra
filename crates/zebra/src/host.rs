// SPDX-License-Identifier: GPL-3.0-only
//! Host-only helpers (feature `std`): a persistent worker pool over std threads.
//!
//! A decode step makes a few hundred small parallel calls, so threads are started once
//! and kept: between calls they spin briefly, then sleep on a condvar.

use crate::ops::Pool;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

type Job = (*const (dyn Fn(usize) + Sync), usize);

struct Inner {
    gen: AtomicU64,
    job: UnsafeCell<Job>,
    next: AtomicUsize,
    busy: AtomicUsize,
    quit: AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
}

// SAFETY: `job` is written only by the caller of `for_each` while no worker reads it
// (all workers are idle: `busy == 0`), and read only after `gen` is bumped (Release/Acquire).
unsafe impl Sync for Inner {}
unsafe impl Send for Inner {}

pub struct Threads {
    n: usize,
    inner: Arc<Inner>,
    workers: Vec<std::thread::JoinHandle<()>>,
    /// Only one `for_each` at a time.
    call: Mutex<()>,
}

const SPIN: u32 = 20_000;

impl Threads {
    pub fn new(n: usize) -> Threads {
        let n = n.max(1);
        let nothing: &(dyn Fn(usize) + Sync) = &|_| {};
        let inner = Arc::new(Inner {
            gen: AtomicU64::new(0),
            job: UnsafeCell::new((nothing as *const _, 0)),
            next: AtomicUsize::new(0),
            busy: AtomicUsize::new(0),
            quit: AtomicBool::new(false),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        });
        let workers = (1..n)
            .map(|_| {
                let inner = inner.clone();
                std::thread::spawn(move || worker(&inner))
            })
            .collect();
        Threads { n, inner, workers, call: Mutex::new(()) }
    }

    pub fn available() -> Threads {
        Threads::new(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
    }
}

fn run(inner: &Inner) {
    // SAFETY: see `Inner`; the closure outlives the call that published it.
    let (f, n) = unsafe { *inner.job.get() };
    let f = unsafe { &*f };
    loop {
        let i = inner.next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        f(i);
    }
}

fn worker(inner: &Inner) {
    let mut seen = 0u64;
    loop {
        let mut spins = 0;
        while inner.gen.load(Ordering::Acquire) == seen {
            if spins < SPIN {
                spins += 1;
                std::hint::spin_loop();
            } else {
                let g = inner.lock.lock().unwrap();
                let _g = inner.cv.wait_while(g, |_| inner.gen.load(Ordering::Acquire) == seen).unwrap();
            }
        }
        seen = inner.gen.load(Ordering::Acquire);
        if inner.quit.load(Ordering::Acquire) {
            return;
        }
        run(inner);
        inner.busy.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Pool for Threads {
    fn threads(&self) -> usize {
        self.n
    }
    fn for_each(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if self.n == 1 || n <= 1 {
            (0..n).for_each(f);
            return;
        }
        let _one = self.call.lock().unwrap();
        let inner = &*self.inner;
        // SAFETY: every worker is idle (the previous call waited for busy == 0), and
        // this call does not return before they are idle again, so `f` outlives its use.
        unsafe {
            *inner.job.get() = (core::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(f) as *const _, n);
        }
        inner.next.store(0, Ordering::Relaxed);
        inner.busy.store(self.n - 1, Ordering::Relaxed);
        {
            let _g = inner.lock.lock().unwrap();
            inner.gen.fetch_add(1, Ordering::Release);
        }
        inner.cv.notify_all();
        run(inner);
        while inner.busy.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
    }
}

impl Drop for Threads {
    fn drop(&mut self) {
        self.inner.quit.store(true, Ordering::Release);
        {
            let _g = self.inner.lock.lock().unwrap();
            self.inner.gen.fetch_add(1, Ordering::Release);
        }
        self.inner.cv.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_index_once_many_times() {
        let p = Threads::new(4);
        for round in 0..2000 {
            let n = 1 + round % 97;
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            p.for_each(n, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "round {round}");
        }
    }
}
