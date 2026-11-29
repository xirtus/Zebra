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
}

impl Sampler {
    pub fn greedy() -> Sampler {
        Sampler::new(0.0, 0)
    }
    pub fn new(temperature: f32, seed: u64) -> Sampler {
        Sampler { temperature, top_k: 40, top_p: 0.95, min_p: 0.05, repeat_penalty: 1.0, repeat_window: 64, rng: seed | 1, scratch: Vec::new() }
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        ((self.rng.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32) / (1u64 << 24) as f32
    }

    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        let (rp, rw) = (self.repeat_penalty, self.repeat_window);
        let pen = |id: usize, v: f32| {
            if rp != 1.0 && history.iter().rev().take(rw).any(|&h| h as usize == id) {
                if v > 0.0 { v / rp } else { v * rp }
            } else {
                v
            }
        };
        if self.temperature <= 0.0 {
            let mut best = (f32::NEG_INFINITY, 0u32);
            for (i, &v) in logits.iter().enumerate() {
                let v = pen(i, v);
                if v > best.0 {
                    best = (v, i as u32);
                }
            }
            return best.1;
        }
        let t = self.temperature;
        let mut c: Vec<(f32, u32)> = core::mem::take(&mut self.scratch);
        c.clear();
        c.extend(logits.iter().enumerate().map(|(i, &v)| (pen(i, v) / t, i as u32)));
        c.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(core::cmp::Ordering::Equal));
        if self.top_k > 0 && self.top_k < c.len() {
            c.truncate(self.top_k);
        }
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
