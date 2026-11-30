// SPDX-License-Identifier: GPL-3.0-only
//! Host-only helpers (feature `std`): a persistent worker pool over std threads.
//!
//! A decode step makes a few hundred small parallel calls, so threads are started once
//! and kept: between calls they spin briefly, then sleep on a condvar.

use crate::ops::Pool;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// The current call, published by `for_each`. Tasks are claimed from `ticket`, whose
/// top 32 bits are the call's generation and low 32 bits the next index, so a worker
/// that wakes late (or reads a job half way through it being replaced) can only claim
/// tasks of the call it read: its claim fails once that call's indices are used up.
struct Inner {
    gen: AtomicU64,
    /// The job's fat pointer and length, valid for generation `gen`.
    f_data: AtomicUsize,
    f_meta: AtomicUsize,
    len: AtomicUsize,
    ticket: AtomicU64,
    /// Tasks finished in the current call.
    done: AtomicUsize,
    sleepers: AtomicUsize,
    quit: AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
}

pub struct Threads {
    n: usize,
    inner: Arc<Inner>,
    workers: Vec<std::thread::JoinHandle<()>>,
    /// Only one `for_each` at a time.
    call: Mutex<()>,
}

const SPIN: u32 = 20_000;

type Job<'a> = &'a (dyn Fn(usize) + Sync);

fn split(f: Job<'_>) -> (usize, usize) {
    // SAFETY: a `&dyn` is two words (data, vtable).
    unsafe { core::mem::transmute::<Job<'_>, (usize, usize)>(f) }
}

impl Threads {
    pub fn new(n: usize) -> Threads {
        let n = n.max(1);
        let inner = Arc::new(Inner {
            gen: AtomicU64::new(0),
            f_data: AtomicUsize::new(0),
            f_meta: AtomicUsize::new(0),
            len: AtomicUsize::new(0),
            ticket: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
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

/// Claims and runs tasks of generation `g` until none are left.
fn run(inner: &Inner, g: u64) {
    let (data, meta, n) = (inner.f_data.load(Ordering::Acquire), inner.f_meta.load(Ordering::Acquire), inner.len.load(Ordering::Acquire));
    let tag = (g & 0xffff_ffff) << 32;
    let mut t = inner.ticket.load(Ordering::Acquire);
    loop {
        if t & !0xffff_ffff != tag || (t & 0xffff_ffff) as usize >= n {
            return;
        }
        match inner.ticket.compare_exchange_weak(t, t + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {
                // SAFETY: the claim succeeded for generation `g`, so `g`'s call is still
                // waiting for this task and its closure (read above, published before
                // `gen` became `g`) is alive.
                let f: Job<'_> = unsafe { core::mem::transmute::<(usize, usize), Job<'_>>((data, meta)) };
                f((t & 0xffff_ffff) as usize);
                inner.done.fetch_add(1, Ordering::AcqRel);
                t = inner.ticket.load(Ordering::Acquire);
            }
            Err(now) => t = now,
        }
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
                inner.sleepers.fetch_add(1, Ordering::SeqCst);
                let g = inner.lock.lock().unwrap();
                let _g = inner.cv.wait_while(g, |_| inner.gen.load(Ordering::SeqCst) == seen).unwrap();
                inner.sleepers.fetch_sub(1, Ordering::SeqCst);
            }
        }
        seen = inner.gen.load(Ordering::Acquire);
        if inner.quit.load(Ordering::Acquire) {
            return;
        }
        run(inner, seen);
    }
}

impl Pool for Threads {
    fn threads(&self) -> usize {
        self.n
    }
    /// Returns once every task has run; a worker that is slow to wake only misses the
    /// work, it never holds up the call.
    fn for_each(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if self.n == 1 || n <= 1 {
            (0..n).for_each(f);
            return;
        }
        assert!(n < 1 << 32);
        let _one = self.call.lock().unwrap();
        let inner = &*self.inner;
        let g = inner.gen.load(Ordering::Relaxed) + 1;
        let (data, meta) = split(f);
        // The ticket moves to the new generation first: a late worker of the last
        // call that then reads any of the new fields also sees the new ticket, so its
        // claim (tagged with the old generation) fails.
        inner.done.store(0, Ordering::Release);
        inner.ticket.store((g & 0xffff_ffff) << 32, Ordering::Release);
        inner.f_data.store(data, Ordering::Release);
        inner.f_meta.store(meta, Ordering::Release);
        inner.len.store(n, Ordering::Release);
        inner.gen.store(g, Ordering::SeqCst);
        if inner.sleepers.load(Ordering::SeqCst) > 0 {
            let _g = inner.lock.lock().unwrap();
            inner.cv.notify_all();
        }
        run(inner, g);
        while inner.done.load(Ordering::Acquire) != n {
            std::hint::spin_loop();
        }
    }
}

impl Drop for Threads {
    fn drop(&mut self) {
        self.inner.quit.store(true, Ordering::Release);
        {
            let _g = self.inner.lock.lock().unwrap();
            self.inner.gen.fetch_add(1, Ordering::SeqCst);
            self.inner.cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn oversubscribed_and_sleepy() {
        // More threads than cores, and pauses long enough for workers to fall asleep:
        // late wakers must never run a stale or finished call's tasks.
        let p = Threads::new(16);
        for round in 0..3000 {
            let n = 1 + round % 41;
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            p.for_each(n, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "round {round}");
            if round % 500 == 0 {
                std::thread::sleep(std::time::Duration::from_millis(30));
            }
        }
    }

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
