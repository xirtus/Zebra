// SPDX-License-Identifier: GPL-3.0-only
//! Picking the next token: greedy, or temperature with top-k, top-p and min-p.

use crate::ops;
use alloc::vec::Vec;

#[derive(Clone, Debug)]
pub struct Sampler {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_window: usize,
    rng: u64,
    scratch: Vec<(f32, u32)>,
    masked: Vec<f32>,
}

impl Sampler {
    pub fn greedy() -> Sampler {
        Sampler::new(0.0, 0)
    }
    pub fn new(temperature: f32, seed: u64) -> Sampler {
        Sampler { temperature, top_k: 40, top_p: 0.95, min_p: 0.05, repeat_penalty: 1.0, repeat_window: 64, rng: seed | 1, scratch: Vec::new(), masked: Vec::new() }
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        ((self.rng.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32) / (1u64 << 24) as f32
    }

    /// Like `sample`, over the tokens whose bit is set in `allowed` only (bit `id % 64`
    /// of word `id / 64`): the others count as impossible, before any other setting.
    pub fn sample_masked(&mut self, logits: &[f32], history: &[u32], allowed: &[u64]) -> u32 {
        let mut m = core::mem::take(&mut self.masked);
        m.clear();
        m.extend(logits.iter().enumerate().map(|(i, &v)| if allowed.get(i / 64).is_some_and(|w| w >> (i % 64) & 1 == 1) { v } else { f32::NEG_INFINITY }));
        let t = self.sample(&m, history);
        self.masked = m;
        t
    }

    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        let (rp, rw) = (self.repeat_penalty, self.repeat_window);
        let pen = |v: f32| if v > 0.0 { v / rp } else { v * rp };
        // The ids a repeat penalty touches: only those in the window, not a scan of
        // the window for every one of the vocabulary's ids.
        let mut hit: Vec<u32> = Vec::new();
        if rp != 1.0 {
            hit.extend(history.iter().rev().take(rw).copied().filter(|&h| (h as usize) < logits.len()));
            hit.sort_unstable();
            hit.dedup();
        }
        let at = |i: usize, v: f32| if !hit.is_empty() && hit.binary_search(&(i as u32)).is_ok() { pen(v) } else { v };
        if self.temperature <= 0.0 {
            let mut best = (f32::NEG_INFINITY, 0u32);
            for (i, &v) in logits.iter().enumerate() {
                let v = at(i, v);
                if v > best.0 {
                    best = (v, i as u32);
                }
            }
            return best.1;
        }
        let t = self.temperature;
        let mut c: Vec<(f32, u32)> = core::mem::take(&mut self.scratch);
        c.clear();
        c.extend(logits.iter().enumerate().map(|(i, &v)| (at(i, v) / t, i as u32)));
        // Largest first, ties to the lower id: a total order, so picking the top k
        // first and sorting only those gives what sorting everything would.
        let order = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        if self.top_k > 0 && self.top_k < c.len() {
            c.select_nth_unstable_by(self.top_k - 1, order);
            c.truncate(self.top_k);
        }
        c.sort_unstable_by(order);
        let mut p: Vec<f32> = c.iter().map(|x| x.0).collect();
        ops::softmax(&mut p);
        let floor = p[0] * self.min_p;
        let mut cum = 0.0;
        let mut keep = 0;
        for (i, &pi) in p.iter().enumerate() {
            if pi < floor && i > 0 {
                break;
            }
            cum += pi;
            keep = i + 1;
            if cum >= self.top_p {
                break;
            }
        }
        let r = self.next_f32() * cum;
        let mut acc = 0.0;
        let mut pick = c[keep - 1].1;
        for i in 0..keep {
            acc += p[i];
            if r < acc {
                pick = c[i].1;
                break;
            }
        }
        self.scratch = c;
        pick
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                // A few exact ties, as real logits have.
                (((x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 52) as f32) - 2048.0) / 256.0
            })
            .collect()
    }

    /// The sampler as it was: every id sorted, the window scanned for every id.
    fn reference(s: &mut Sampler, logits: &[f32], history: &[u32]) -> u32 {
        let (rp, rw) = (s.repeat_penalty, s.repeat_window);
        let pen = |id: usize, v: f32| {
            if rp != 1.0 && history.iter().rev().take(rw).any(|&h| h as usize == id) {
                if v > 0.0 { v / rp } else { v * rp }
            } else {
                v
            }
        };
        let mut c: Vec<(f32, u32)> = logits.iter().enumerate().map(|(i, &v)| (pen(i, v) / s.temperature, i as u32)).collect();
        c.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        if s.top_k > 0 && s.top_k < c.len() {
            c.truncate(s.top_k);
        }
        let mut p: Vec<f32> = c.iter().map(|x| x.0).collect();
        ops::softmax(&mut p);
        let floor = p[0] * s.min_p;
        let (mut cum, mut keep) = (0.0, 0);
        for (i, &pi) in p.iter().enumerate() {
            if pi < floor && i > 0 {
                break;
            }
            cum += pi;
            keep = i + 1;
            if cum >= s.top_p {
                break;
            }
        }
        let r = s.next_f32() * cum;
        let mut acc = 0.0;
        for i in 0..keep {
            acc += p[i];
            if r < acc {
                return c[i].1;
            }
        }
        c[keep - 1].1
    }

    #[test]
    fn picks_what_a_full_sort_picks() {
        for (k, rp) in [(40, 1.0), (40, 1.3), (5, 1.1), (0, 1.0), (1, 1.0)] {
            let mut a = Sampler::new(0.8, 7);
            let mut b = Sampler::new(0.8, 7);
            for s in [&mut a, &mut b] {
                s.top_k = k;
                s.repeat_penalty = rp;
                s.min_p = 0.0;
                s.top_p = 0.99;
            }
            let mut hist = Vec::new();
            for step in 0..300u64 {
                let l = logits(5000, step * 31 + k as u64);
                let x = a.sample(&l, &hist);
                let y = reference(&mut b, &l, &hist);
                assert_eq!(x, y, "top_k {k}, penalty {rp}, step {step}");
                hist.push(x);
            }
        }
    }
}
