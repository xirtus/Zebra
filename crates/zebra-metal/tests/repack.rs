// SPDX-License-Identifier: GPL-3.0-only
//! The GPU layouts hold the same weights as the file's: a dot product over a
//! repacked row equals one over the row dequantised by the CPU reference.

use zebra::quant::{self, GgmlType};
use zebra_metal::repack::{self, Kind};

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn check(ty: GgmlType, cols: usize, rows: usize) {
    let mut seed = 0x9e3779b97f4a7c15u64 ^ cols as u64;
    let rb = ty.row_bytes(cols);
    let mut src = vec![0u8; rows * rb];
    for b in src.iter_mut() {
        *b = rng(&mut seed) as u8;
    }
    // Random bytes are not valid halves or floats everywhere: give the float fields sane values.
    let bb = ty.block_bytes();
    for blk in src.chunks_exact_mut(bb) {
        let small = |s: &mut u64| zebra::f16::f32_to_f16((rng(s) % 1000) as f32 / 4000.0 + 0.01).to_le_bytes();
        match ty {
            GgmlType::Q4_K | GgmlType::Q5_K => {
                let (d, m) = (small(&mut seed), small(&mut seed));
                blk[0..2].copy_from_slice(&d);
                blk[2..4].copy_from_slice(&m);
            }
            GgmlType::Q6_K => blk[208..210].copy_from_slice(&small(&mut seed)),
            GgmlType::Q8_0 | GgmlType::Q4_0 => blk[0..2].copy_from_slice(&small(&mut seed)),
            GgmlType::A4_64 => {
                let (sc, bias) = (small(&mut seed), small(&mut seed));
                blk[0..2].copy_from_slice(&sc);
                blk[2..4].copy_from_slice(&bias);
            }
            GgmlType::F16 => blk.copy_from_slice(&small(&mut seed)),
            GgmlType::F32 => blk.copy_from_slice(&((rng(&mut seed) % 1000) as f32 / 500.0 - 1.0).to_le_bytes()),
            _ => {}
        }
    }
    let x: Vec<f32> = (0..cols).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
    let kind = Kind::of(ty);
    let ob = kind.row_bytes(cols);
    let mut out = vec![0u8; rows * ob];
    repack::repack(ty, cols, rows, &src, &mut out, 3);
    let mut deq = vec![0f32; cols];
    for r in 0..rows {
        quant::dequant_row(ty, &src[r * rb..(r + 1) * rb], &mut deq);
        let want: f64 = deq.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
        let scale: f64 = deq.iter().zip(&x).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum::<f64>().max(1.0);
        let got = repack::dot(kind, &out[r * ob..(r + 1) * ob], &x) as f64;
        let tol = if kind == Kind::F16 && ty != GgmlType::F16 { 2e-3 } else { 1e-4 };
        assert!((got - want).abs() <= tol * scale, "{ty:?} row {r}: got {got}, want {want}");
    }
}

#[test]
fn repacked_rows_hold_the_same_weights() {
    check(GgmlType::Q4_K, 512, 7);
    check(GgmlType::Q4_K, 3072, 3);
    check(GgmlType::Q6_K, 256, 9);
    check(GgmlType::Q6_K, 3072, 3);
    check(GgmlType::F32, 96, 5);
    check(GgmlType::F16, 96, 5);
    check(GgmlType::Q8_0, 128, 5);
    check(GgmlType::Q5_K, 512, 5);
    check(GgmlType::A4_64, 512, 5);
    check(GgmlType::A4_64, 3072, 3);
}
