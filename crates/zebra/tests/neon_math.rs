// SPDX-License-Identifier: GPL-3.0-only
//! Parity and benchmark tests for AArch64 NEON `softmax`, `silu_mul`,
//! `quantize_q8_k`, and `quantize_q8_0` fast paths against scalar references.

use zebra::cpu;
use zebra::ops;
use zebra::quant::{quantize_q8_0, quantize_q8_k, Q8};

struct Rng(u64);
impl Rng {
    fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((self.0 >> 33) as f32) / ((1u32 << 31) as f32);
        (u - 0.5) * 2.0 * scale
    }
}

#[test]
fn neon_softmax_and_silu_mul_match_scalar() {
    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    for &len in &[0usize, 1, 3, 4, 7, 8, 15, 64, 127, 4096, 8197] {
        let mut a_ref: Vec<f32> = (0..len).map(|_| rng.next_f32(12.0)).collect();
        let b: Vec<f32> = (0..len).map(|_| rng.next_f32(3.0)).collect();
        if len >= 4 {
            a_ref[0] = -120.0; // underflow clamp check
            a_ref[1] = -87.3;
            a_ref[2] = 0.0;
        }
        let mut a_simd = a_ref.clone();
        let mut s_ref = a_ref.clone();
        let mut s_simd = a_ref.clone();

        cpu::force_scalar(true);
        ops::silu_mul(&mut a_ref, &b);
        ops::softmax(&mut s_ref);
        cpu::force_scalar(false);

        ops::silu_mul(&mut a_simd, &b);
        ops::softmax(&mut s_simd);

        let silu_err = a_ref
            .iter()
            .zip(&a_simd)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let sm_err = s_ref
            .iter()
            .zip(&s_simd)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(silu_err < 2e-5, "len={len} silu_mul max err {silu_err}");
        assert!(sm_err < 2e-6, "len={len} softmax max err {sm_err}");
        if len > 0 {
            let sum: f32 = s_simd.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "len={len} softmax sum {sum}");
        }
    }

    // Extreme underflow/overflow edge cases for softmax.
    let mut extreme = vec![-1000.0f32, -200.0, 0.0, 200.0, -500.0, 100.0, 199.5, -87.5, 200.0];
    let mut ext_ref = extreme.clone();
    cpu::force_scalar(true);
    ops::softmax(&mut ext_ref);
    cpu::force_scalar(false);
    ops::softmax(&mut extreme);
    let err = ext_ref.iter().zip(&extreme).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(err < 1e-6, "extreme softmax err {err}");
}

#[test]
fn neon_quantize_q8_k_and_q8_0_bit_exact() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut x = vec![0.0f32; 4096];
    for (i, v) in x.iter_mut().enumerate() {
        *v = rng.next_f32(5.0);
        if i % 512 == 0 {
            *v = -10.0; // negative max check
        } else if i % 512 == 256 {
            *v = 0.0;
        }
    }
    // Insert an all-zero block and a half-way tie block.
    x[256..512].fill(0.0);
    x[512..544].fill(0.0);
    x[512] = 127.0;
    x[513] = 0.5;
    x[514] = -0.5;
    x[515] = 1.5;
    x[516] = -1.5;

    let (mut qk_ref, mut qk_fast) = (Q8::default(), Q8::default());
    let (mut q0_ref, mut q0_fast) = (Q8::default(), Q8::default());

    cpu::force_scalar(true);
    quantize_q8_k(&x, &mut qk_ref);
    quantize_q8_0(&x, &mut q0_ref);
    cpu::force_scalar(false);

    quantize_q8_k(&x, &mut qk_fast);
    quantize_q8_0(&x, &mut q0_fast);

    assert_eq!(qk_fast.d.len(), qk_ref.d.len());
    for (i, (&a, &b)) in qk_fast.d.iter().zip(&qk_ref.d).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "q8_k d[{i}] mismatch: {a} vs {b}");
    }
    assert_eq!(qk_fast.qs, qk_ref.qs, "q8_k qs mismatch");
    assert_eq!(qk_fast.sums, qk_ref.sums, "q8_k sums mismatch");

    for (i, (&a, &b)) in q0_fast.d.iter().zip(&q0_ref.d).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "q8_0 d[{i}] mismatch: {a} vs {b}");
    }
    assert_eq!(q0_fast.qs, q0_ref.qs, "q8_0 qs mismatch");
    assert_eq!(q0_fast.sums, q0_ref.sums, "q8_0 sums mismatch");
}

#[test]
#[ignore]
fn bench_neon_math_and_quant() {
    let mut rng = Rng(0xfeed_babe_1234_5678);
    fn bench(label: &str, pairs: usize, inner: usize, mut f: impl FnMut(bool)) {
        for _ in 0..10 {
            f(true);
            f(false);
        }
        let mut sc_v = Vec::with_capacity(pairs);
        let mut nn_v = Vec::with_capacity(pairs);
        for p in 0..pairs {
            let order = if p & 1 == 0 { [true, false] } else { [false, true] };
            for s in order {
                let t0 = std::time::Instant::now();
                for _ in 0..inner {
                    f(s);
                }
                let us = t0.elapsed().as_secs_f64() * 1e6 / inner as f64;
                if s {
                    sc_v.push(us);
                } else {
                    nn_v.push(us);
                }
            }
        }
        sc_v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        nn_v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (sc_min, nn_min) = (sc_v[0], nn_v[0]);
        let (sc_med, nn_med) = (sc_v[pairs / 2], nn_v[pairs / 2]);
        eprintln!(
            "[{label:20}] min: scalar={sc_min:6.2}us neon={nn_min:6.2}us ({:.2}x) | med: scalar={sc_med:6.2}us neon={nn_med:6.2}us ({:.2}x)",
            sc_min / nn_min.max(1e-6),
            sc_med / nn_med.max(1e-6)
        );
    }

    let n_sm = 4096usize;
    let src_sm: Vec<f32> = (0..n_sm).map(|_| rng.next_f32(8.0)).collect();
    let mut buf_sm = vec![0.0f32; n_sm];
    bench("softmax-4096", 60, 50, |scalar| {
        buf_sm.copy_from_slice(&src_sm);
        cpu::force_scalar(scalar);
        ops::softmax(&mut buf_sm);
        std::hint::black_box(&buf_sm);
    });

    let n_silu = 8192usize;
    let src_a: Vec<f32> = (0..n_silu).map(|_| rng.next_f32(6.0)).collect();
    let src_b: Vec<f32> = (0..n_silu).map(|_| rng.next_f32(2.0)).collect();
    let mut buf_a = vec![0.0f32; n_silu];
    bench("silu_mul-8192", 60, 50, |scalar| {
        buf_a.copy_from_slice(&src_a);
        cpu::force_scalar(scalar);
        ops::silu_mul(&mut buf_a, &src_b);
        std::hint::black_box(&buf_a);
    });

    let x_q: Vec<f32> = (0..8192).map(|_| rng.next_f32(4.0)).collect();
    let mut qk = Q8::default();
    bench("quantize_q8_k-8192", 60, 50, |scalar| {
        cpu::force_scalar(scalar);
        quantize_q8_k(&x_q, &mut qk);
        std::hint::black_box(&qk.qs);
    });

    let mut q0 = Q8::default();
    bench("quantize_q8_0-8192", 60, 50, |scalar| {
        cpu::force_scalar(scalar);
        quantize_q8_0(&x_q, &mut q0);
        std::hint::black_box(&q0.qs);
    });
    cpu::force_scalar(false);
}
