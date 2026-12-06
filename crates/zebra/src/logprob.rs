// SPDX-License-Identifier: GPL-3.0-only
//! What the model thought of a token, and of a text as a whole.
//!
//! - Log-probabilities: the natural log of the model's own next-token distribution
//!   (a softmax over the raw logits, before temperature, top-k, top-p or a repeat
//!   penalty reshape it for sampling), for a chosen token and its nearest rivals.
//!   Distilling, routing by confidence and measuring what a compression cost all
//!   read these.
//! - Embeddings: the last layer's output-normed vectors of a text's tokens, pooled
//!   into one vector of unit length.

use crate::model::{Model, State};
use crate::ops::{self, Pool};
use alloc::vec::Vec;

/// One token and how likely the model held it.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub token: u32,
    /// `None` for a text's first token, which follows nothing.
    pub logprob: Option<f32>,
    /// The most likely tokens at this place, most likely first (ties: lower id first).
    pub top: Vec<(u32, f32)>,
}

/// `ln(sum(exp(logits)))`, summed in f64 around the largest logit.
pub fn log_sum_exp(logits: &[f32]) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return max as f64;
    }
    let sum: f64 = logits.iter().map(|&v| ops::exp(v - max) as f64).sum();
    max as f64 + ops::ln(sum)
}

/// The log-probability of every token.
pub fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let z = log_sum_exp(logits);
    logits.iter().map(|&v| (v as f64 - z) as f32).collect()
}

/// The log-probability of `token` and of the `top` most likely tokens.
pub fn of(logits: &[f32], token: u32, top: usize) -> TokenLogprob {
    let z = log_sum_exp(logits);
    let lp = |v: f32| (v as f64 - z) as f32;
    let logprob = logits.get(token as usize).map(|&v| lp(v));
    let top = top.min(logits.len());
    let mut best: Vec<(u32, f32)> = Vec::new();
    if top > 0 {
        let mut c: Vec<(f32, u32)> = logits.iter().enumerate().map(|(i, &v)| (v, i as u32)).collect();
        let order = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        if top < c.len() {
            c.select_nth_unstable_by(top - 1, order);
            c.truncate(top);
        }
        c.sort_unstable_by(order);
        best.extend(c.iter().map(|&(v, i)| (i, lp(v))));
    }
    TokenLogprob { token, logprob, top: best }
}

/// How a text's token vectors become one vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    /// The mean over all tokens.
    Mean,
    /// The last token's vector (the only one that has seen the whole text).
    Last,
}

/// The embedding of `ids`: their last-layer vectors (after the output norm) pooled
/// and scaled to unit length, `dim` floats. Starts `state` over at position 0, so its
/// cache holds this text afterwards. `None` when `ids` is empty or longer than the
/// state's context, or when the state runs on a device (see [`Model::hidden`]).
pub fn embed(model: &Model<'_>, pool: &dyn Pool, state: &mut State, ids: &[u32], pooling: Pooling) -> Option<Vec<f32>> {
    if ids.is_empty() || ids.len() > state.ctx {
        return None;
    }
    state.pos = 0;
    let d = model.cfg.dim;
    let h = model.hidden(pool, state, ids)?;
    let mut acc: Vec<f64> = match pooling {
        Pooling::Last => h[h.len() - d..].iter().map(|&v| v as f64).collect(),
        Pooling::Mean => {
            let mut acc = alloc::vec![0f64; d];
            for row in h.chunks_exact(d) {
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a += v as f64;
                }
            }
            let n = ids.len() as f64;
            acc.iter_mut().for_each(|a| *a /= n);
            acc
        }
    };
    let norm2: f64 = acc.iter().map(|v| v * v).sum();
    if norm2 > 0.0 {
        // sqrt by Newton from the f32 root: two steps reach f64 precision.
        let mut r = ops::libm_sqrt(norm2 as f32) as f64;
        if r > 0.0 {
            r = 0.5 * (r + norm2 / r);
            r = 0.5 * (r + norm2 / r);
            acc.iter_mut().for_each(|a| *a /= r);
        }
    }
    Some(acc.into_iter().map(|v| v as f32).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_to_one_and_orders_ties_by_id() {
        let l = [0.5f32, 2.0, -1.0, 2.0, 0.0, -30.0];
        let lp = log_softmax(&l);
        let total: f64 = lp.iter().map(|&v| (v as f64).exp()).sum();
        assert!((total - 1.0).abs() < 1e-6, "probabilities sum to {total}");
        let t = of(&l, 4, 3);
        assert_eq!(t.logprob, Some(lp[4]));
        assert_eq!(t.top.iter().map(|x| x.0).collect::<Vec<_>>(), [1, 3, 0]);
        assert_eq!(t.top[0].1, lp[1]);
        assert_eq!(of(&l, 1, 0).top, []);
        assert_eq!(of(&l, 1, 99).top.len(), 6);
    }

    #[test]
    fn large_logits_do_not_overflow() {
        let l = [1000.0f32, 999.0, -1000.0];
        let lp = log_softmax(&l);
        assert!((lp[0] + 0.313_261_7).abs() < 1e-5, "{}", lp[0]);
        assert!((lp[1] + 1.313_261_7).abs() < 1e-5, "{}", lp[1]);
        assert!(lp[2] < -1999.0);
    }
}
