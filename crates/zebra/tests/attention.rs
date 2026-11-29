// SPDX-License-Identifier: GPL-3.0-only
//! Prompt attention (many queries at once, tiled where the CPU allows) against the
//! one-query kernel decoding uses, for every tile shape and causal offset.

#[test]
fn many_queries_match_one_at_a_time() {
    let (hd, stride, nk) = (64, 128, 40);
    let mut s = 3u64;
    let mut r = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    };
    let k: Vec<f32> = (0..nk * stride).map(|_| r()).collect();
    let v: Vec<f32> = (0..nk * stride).map(|_| r()).collect();
    let qs = 96;
    for pos0 in 0..18 {
        for nq in 1..=(nk - pos0).min(22) {
            // Large queries too: peaked softmax and big score gaps.
            let mag = if nq % 2 == 0 { 40.0 } else { 1.0 };
            let q: Vec<f32> = (0..nq * qs).map(|_| r() * mag).collect();
            let mut o = vec![0f32; nq * qs];
            let mut sc = vec![0f32; nk];
            zebra::ops::attend_many(&q, qs, &k, &v, stride, nq, pos0, hd, 0.125, &mut sc, &mut o, qs);
            for i in 0..nq {
                let mut one = vec![0f32; hd];
                zebra::ops::attend(&q[i * qs..i * qs + hd], &k, &v, stride, pos0 + i + 1, 0.125, &mut sc, &mut one);
                let d = one.iter().zip(&o[i * qs..]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(d < 1e-5, "pos0 {pos0} nq {nq} query {i}: off by {d}");
            }
        }
    }
}
