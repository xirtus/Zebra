// SPDX-License-Identifier: GPL-3.0-only
//! The fast paths (SIMD dot products, prefill tiles, the SME matrix unit) against the
//! scalar reference, on synthetic K-quant blocks. Needs no fixtures, so it runs on
//! every machine; each path is only exercised where the CPU has it.

use zebra::ops::{self, Mat, Serial};
use zebra::quant::{self, Act, GgmlType};

const COLS: usize = 512;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn f(&mut self) -> f32 {
        (self.next() as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
}

/// `rows` rows of random but well-formed blocks: f16 scales set to small normal values.
fn matrix(ty: GgmlType, rows: usize, rng: &mut Rng) -> Vec<u8> {
    let bb = ty.block_bytes();
    let nb = COLS / ty.block_elems();
    let mut data: Vec<u8> = (0..rows * nb * bb).map(|_| rng.next() as u8).collect();
    let f16 = |v: f32| zebra::f16::f32_to_f16(v).to_le_bytes();
    for b in data.chunks_exact_mut(bb) {
        match ty {
            GgmlType::Q4_K | GgmlType::Q5_K => {
                b[0..2].copy_from_slice(&f16(0.01 + 0.02 * (rng.f().abs())));
                b[2..4].copy_from_slice(&f16(0.005 + 0.01 * (rng.f().abs())));
            }
            GgmlType::Q6_K => b[208..210].copy_from_slice(&f16(0.01 + 0.02 * (rng.f().abs()))),
            _ => unreachable!(),
        }
    }
    data
}

fn acts(n: usize, ty: GgmlType, rng: &mut Rng) -> (Vec<Vec<f32>>, Vec<Act>) {
    let xs: Vec<Vec<f32>> = (0..n)
        .map(|_| (0..COLS).map(|_| rng.f() * 3.0).collect())
        .collect();
    let acts = xs
        .iter()
        .map(|x| {
            let mut a = Act::new(COLS);
            a.set(x);
            a.prepare(ty.act());
            a
        })
        .collect();
    (xs, acts)
}

const TYPES: [GgmlType; 3] = [GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K];

#[test]
fn tiles_match_reference() {
    let mut rng = Rng(11);
    for ty in TYPES {
        let rb = ty.row_bytes(COLS);
        let data = matrix(ty, 2, &mut rng);
        let rows = [&data[..rb], &data[rb..2 * rb]];
        let (_, a) = acts(4, ty, &mut rng);
        let a4 = [&a[0], &a[1], &a[2], &a[3]];
        let tile = quant::tile_2x4(ty, rows, a4);
        let four = quant::vec_dot4(ty, rows[0], a4);
        for r in 0..2 {
            for k in 0..4 {
                let want = quant::vec_dot_ref(ty, rows[r], &a[k]);
                let one = quant::vec_dot(ty, rows[r], &a[k]);
                let tol = 1e-5 * want.abs().max(1.0);
                assert!(
                    (tile[r][k] - want).abs() <= tol,
                    "{ty:?} tile [{r}][{k}]: {} vs {want}",
                    tile[r][k]
                );
                assert!(
                    (one - want).abs() <= tol,
                    "{ty:?} vec_dot [{r}][{k}]: {one} vs {want}"
                );
                if r == 0 {
                    assert!(
                        (four[k] - want).abs() <= tol,
                        "{ty:?} vec_dot4 [{k}]: {} vs {want}",
                        four[k]
                    );
                }
            }
        }
    }
}

/// Prefill matmat (SME where present, else the integer tiles) against the dequantised
/// product, for a ragged size: 45 rows (one full and one partial 32-row block) and 40
/// tokens (one full and one partial 32-token panel).
#[test]
fn matmat_matches_dequantised() {
    let mut rng = Rng(5);
    let (rows, n) = (45, 40);
    let pool = zebra::host::Threads::new(3);
    for ty in TYPES {
        let data = matrix(ty, rows, &mut rng);
        let w = Mat {
            ty,
            cols: COLS,
            rows,
            data: &data,
            pack: None,
        };
        let (xs, mut a) = acts(n, ty, &mut rng);
        let stride = rows + 3;
        for p in [&pool as &dyn ops::Pool, &Serial] {
            let mut out = vec![f32::NAN; n * stride];
            ops::matmat(p, &w, &mut a, &mut out, stride);
            let mut deq = vec![0f32; COLS];
            for r in 0..rows {
                quant::dequant_row(ty, w.row(r), &mut deq);
                for (t, x) in xs.iter().enumerate() {
                    let want: f32 = deq.iter().zip(x).map(|(w, x)| w * x).sum();
                    let mag: f32 = deq.iter().zip(x).map(|(w, x)| (w * x).abs()).sum();
                    // Integer paths round activations to 8 bits; SME uses them as f32.
                    let tol = 2e-2 * mag.max(1e-3);
                    let got = out[t * stride + r];
                    assert!(
                        (got - want).abs() <= tol,
                        "{ty:?} row {r} token {t}: {got} vs {want} (sme {})",
                        zebra::cpu::features().sme
                    );
                    if zebra::cpu::features().sme {
                        assert!(
                            (got - want).abs() <= 1e-4 * mag.max(1.0),
                            "{ty:?} row {r} token {t}: sme {got} vs f32 {want}"
                        );
                    }
                }
            }
        }
    }
}
