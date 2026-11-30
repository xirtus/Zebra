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
    // The KV cache holds halves.
    let h = |n: usize, r: &mut dyn FnMut() -> f32| -> Vec<u16> { (0..n).map(|_| zebra::f16::f32_to_f16(r())).collect() };
    let k = h(nk * stride, &mut r);
    let v = h(nk * stride, &mut r);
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

/// Every attention path against an f64 reference on the widened halves, and the
/// half conversion against the scalar one (all paths round to nearest even).
#[test]
fn halves_round_and_attend_like_the_reference() {
    let mut s = 7u64;
    let mut r = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    };
    let src: Vec<f32> = (0..1003).map(|i| r() * [1e-6, 1.0, 300.0, 7e4][i % 4]).collect();
    let mut got = vec![0u16; src.len()];
    zebra::ops::to_f16(&mut got, &src);
    for (i, (&g, &x)) in got.iter().zip(&src).enumerate() {
        assert_eq!(g, zebra::f16::f32_to_f16(x), "element {i}: {x}");
    }
    for hd in [16usize, 64, 128] {
        let (stride, n) = (hd + 8, 37);
        let k: Vec<u16> = (0..n * stride).map(|_| zebra::f16::f32_to_f16(r())).collect();
        let v: Vec<u16> = (0..n * stride).map(|_| zebra::f16::f32_to_f16(r())).collect();
        let q: Vec<f32> = (0..hd).map(|_| r() * 3.0).collect();
        let f = |x: u16| zebra::f16::f16_to_f32(x) as f64;
        let sc: Vec<f64> = (0..n).map(|j| (0..hd).map(|d| q[d] as f64 * f(k[j * stride + d])).sum::<f64>() * 0.125).collect();
        let m = sc.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
        let z: f64 = e.iter().sum();
        let want: Vec<f64> = (0..hd).map(|d| (0..n).map(|j| e[j] / z * f(v[j * stride + d])).sum()).collect();
        let mut o = vec![0f32; hd];
        let mut scr = vec![0f32; n];
        zebra::ops::attend(&q, &k, &v, stride, n, 0.125, &mut scr, &mut o);
        for d in 0..hd {
            assert!((o[d] as f64 - want[d]).abs() < 1e-5, "hd {hd} d {d}: {} vs {}", o[d], want[d]);
        }
    }
}
