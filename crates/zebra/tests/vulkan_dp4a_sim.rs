// SPDX-License-Identifier: GPL-3.0-only
//! Deterministic CPU simulator parity tests for the Vulkan DP4A compute kernels:
//!   - `kernels/vulkan/quantize_q8k.comp`
//!   - `kernels/vulkan/matvec_q4k_dp4a.comp`
//!   - `kernels/vulkan/matvec_q6k_dp4a.comp`
//!   - `kernels/vulkan/gemm_q4k_dp4a.comp` (M=8 x N=8 tile)
//!   - `kernels/vulkan/gemm_q6k_dp4a.comp` (M=8 x N=8 tile)
//!
//! Mirrors every bit operation, SWAR unpack, shared-memory layout, and per-block
//! integer `subgroupAdd` reduction of the GLSL shaders, checking:
//!   1. `quantize_q8k` matches `zebra::quant::quantize_q8_k` bit-for-bit.
//!   2. DP4A `matvec_{q4k,q6k}_dp4a` matches `zebra::quant::vec_dot_ref` (0.0 diff)
//!      and matches the committed f32-acts Vulkan fixtures (`matvec_{q4k,q6k}.out.bin`)
//!      within expected Q8_K activation quantization tolerance.
//!   3. Tiled `gemm_{q4k,q6k}_dp4a` matches `M=1` / `matvec_*_dp4a` identically
//!      (0.0 diff) across `M=1`, ragged `M=5`, full tile `M=8`, multi-tile `M=13`,
//!      ragged `N`, and strided outputs.

use zebra::quant::{self, Act, GgmlType, QK_K};

/// Exact emulation of GLSL `dotPacked4x8EXT(int a, int b)` (`OpSDot`).
#[inline]
fn dp4a_s32(a: i32, b: i32) -> i32 {
    let ab = a.to_le_bytes();
    let bb = b.to_le_bytes();
    (0..4).map(|k| (ab[k] as i8 as i32) * (bb[k] as i8 as i32)).sum()
}

#[inline]
fn read_u32_le(bytes: &[u8], word: usize) -> u32 {
    let i = word * 4;
    u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]])
}

#[inline]
fn bytes_to_words_padded(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.len().div_ceil(4);
    let mut buf = vec![0u8; words * 4];
    buf[..bytes.len()].copy_from_slice(bytes);
    buf.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[inline]
fn unpack_half2x16(v: u32) -> (f32, f32) {
    (
        zebra::f16::f16_to_f32((v & 0xffff) as u16),
        zebra::f16::f16_to_f32((v >> 16) as u16),
    )
}

/// Exact emulation of `kernels/vulkan/quantize_q8k.comp`.
fn sim_quantize_q8k(x: &[f32]) -> Vec<u32> {
    assert_eq!(x.len() % QK_K, 0);
    let nb = x.len() / QK_K;
    let mut out = vec![0u32; nb * 73];
    for b in 0..nb {
        let mut sval = [0f32; 256];
        let mut sabs = [0f32; 256];
        let mut sidx = [0usize; 256];
        for t in 0..256 {
            let v = x[b * 256 + t];
            sval[t] = v;
            sabs[t] = v.abs();
            sidx[t] = t;
        }
        let mut k = 128;
        while k > 0 {
            for t in 0..k {
                if sabs[t + k] > sabs[t] || (sabs[t + k] == sabs[t] && sidx[t + k] < sidx[t]) {
                    sabs[t] = sabs[t + k];
                    sidx[t] = sidx[t + k];
                }
            }
            k >>= 1;
        }
        let amax = sabs[0];
        let maxv = sval[sidx[0]];
        let iscale = if amax == 0.0 { 0.0 } else { -127.0 / maxv };
        let mut sqs = [0i32; 256];
        for t in 0..256 {
            let prod = iscale * sval[t];
            sqs[t] = if amax == 0.0 {
                0
            } else {
                (if prod >= 0.0 { (prod + 0.5) as i32 } else { (prod - 0.5) as i32 }).min(127)
            };
        }
        let base = b * 73;
        out[base] = (if amax == 0.0 { 0.0f32 } else { 1.0 / iscale }).to_bits();
        for t in 0..64 {
            let e = t * 4;
            out[base + 1 + t] = (sqs[e] as u32 & 0xff)
                | ((sqs[e + 1] as u32 & 0xff) << 8)
                | ((sqs[e + 2] as u32 & 0xff) << 16)
                | ((sqs[e + 3] as u32 & 0xff) << 24);
        }
        for t in 0..8 {
            let e0 = t * 32;
            let s0: i32 = sqs[e0..e0 + 16].iter().sum();
            let s1: i32 = sqs[e0 + 16..e0 + 32].iter().sum();
            out[base + 65 + t] = (s0 as u32 & 0xffff) | ((s1 as u32 & 0xffff) << 16);
        }
    }
    out
}

#[inline]
fn byte_at(w: &[u32], addr: usize) -> u32 {
    (w[addr >> 2] >> ((addr & 3) * 8)) & 0xff
}

#[inline]
fn u32_at(w: &[u32], addr: usize) -> u32 {
    let idx = addr >> 2;
    let sh = (addr & 3) * 8;
    let lo = w[idx] >> sh;
    if sh == 0 {
        lo
    } else {
        lo | (w[idx + 1] << (32 - sh))
    }
}

#[inline]
fn load_q6_4(w: &[u32], base: usize, n: usize, qidx: u32, k: u32) -> i32 {
    let ql4 = u32_at(w, base + 64 * n + ((qidx & 1) as usize) * 32 + k as usize);
    let qh4 = u32_at(w, base + 128 + 32 * n + k as usize);
    let lo4 = if qidx >= 2 {
        (ql4 >> 4) & 0x0f0f_0f0f
    } else {
        ql4 & 0x0f0f_0f0f
    };
    let hi4 = ((qh4 >> (2 * qidx)) & 0x0303_0303) << 4;
    let q6_4 = lo4 | hi4;
    ((q6_4.wrapping_add(0x6060_6060)) ^ 0x8080_8080) as i32
}

/// Exact emulation of `kernels/vulkan/gemm_q4k_dp4a.comp` (and `matvec_q4k_dp4a.comp`
/// when `m == 1, stride == n`).
fn sim_gemm_q4k_dp4a(w: &[u32], q8: &[u32], cols: usize, n: usize, m: usize, stride: usize) -> Vec<f32> {
    let mut o = vec![f32::NAN; m * stride];
    if n == 0 || m == 0 || cols == 0 {
        return o;
    }
    let nb = cols >> 8;
    let wg_x = n.div_ceil(8);
    let wg_y = m.div_ceil(8);
    for wgy in 0..wg_y {
        let m0 = wgy * 8;
        for wgx in 0..wg_x {
            let mut sh_q = [[0u32; 64]; 8];
            let mut sh_bs = [[0i32; 16]; 8];
            let mut sh_d = [0f32; 8];
            for sg in 0..4 {
                let n0 = wgx * 8 + sg * 2;
                let mut acc = [[0f32; 8]; 2];
                for b in 0..nb {
                    for tm in 0..8 {
                        let tok = m0 + tm;
                        if tok < m {
                            let qb = (tok * nb + b) * 73;
                            sh_q[tm].copy_from_slice(&q8[qb + 1..qb + 65]);
                            for bi in 0..8 {
                                let pw = q8[qb + 65 + bi];
                                sh_bs[tm][2 * bi] = ((pw << 16) as i32) >> 16;
                                sh_bs[tm][2 * bi + 1] = (pw as i32) >> 16;
                            }
                            sh_d[tm] = f32::from_bits(q8[qb]);
                        } else {
                            sh_q[tm].fill(0);
                            sh_bs[tm].fill(0);
                            sh_d[tm] = 0.0;
                        }
                    }
                    for r in 0..2 {
                        let row = (n0 + r).min(n - 1);
                        let base = (row * nb + b) * 36;
                        let (dm_x, dm_y) = unpack_half2x16(w[base]);
                        let (u0, u1, u2) = (w[base + 1], w[base + 2], w[base + 3]);
                        for tm in 0..8 {
                            let mut blk_sumi = 0i32;
                            let mut blk_summ = 0i32;
                            for lane in 0..32u32 {
                                let j = lane >> 3;
                                let off = lane & 7;
                                let shift = 16 * (j & 1);
                                let (sc_lo, sc_hi, mn_lo, mn_hi) = if j < 2 {
                                    (
                                        (u0 >> shift) & 63,
                                        (u0 >> (shift + 8)) & 63,
                                        (u1 >> shift) & 63,
                                        (u1 >> (shift + 8)) & 63,
                                    )
                                } else {
                                    (
                                        ((u2 >> shift) & 0xf) | (((u0 >> (shift + 6)) & 3) << 4),
                                        ((u2 >> (shift + 8)) & 0xf) | (((u0 >> (shift + 14)) & 3) << 4),
                                        ((u2 >> (shift + 4)) & 0xf) | (((u1 >> (shift + 6)) & 3) << 4),
                                        ((u2 >> (shift + 12)) & 0xf) | (((u1 >> (shift + 14)) & 3) << 4),
                                    )
                                };
                                let qw = w[base + 4 + lane as usize];
                                let lo4 = (qw & 0x0f0f_0f0f) as i32;
                                let hi4 = ((qw >> 4) & 0x0f0f_0f0f) as i32;
                                let qidx_lo = (16 * j + off) as usize;
                                let qidx_hi = qidx_lo + 8;
                                let sumi = sc_lo as i32 * dp4a_s32(lo4, sh_q[tm][qidx_lo] as i32)
                                    + sc_hi as i32 * dp4a_s32(hi4, sh_q[tm][qidx_hi] as i32);
                                let b0 = (4 * j) as usize;
                                let summ = if off == 0 {
                                    mn_lo as i32 * (sh_bs[tm][b0] + sh_bs[tm][b0 + 1])
                                        + mn_hi as i32 * (sh_bs[tm][b0 + 2] + sh_bs[tm][b0 + 3])
                                } else {
                                    0
                                };
                                blk_sumi += sumi;
                                blk_summ += summ;
                            }
                            acc[r][tm] += sh_d[tm] * (dm_x * blk_sumi as f32 - dm_y * blk_summ as f32);
                        }
                    }
                }
                for r in 0..2 {
                    let row = n0 + r;
                    if row < n {
                        for tm in 0..8 {
                            let tok = m0 + tm;
                            if tok < m {
                                o[tok * stride + row] = acc[r][tm];
                            }
                        }
                    }
                }
            }
        }
    }
    o
}

/// Exact emulation of `kernels/vulkan/gemm_q6k_dp4a.comp` (and `matvec_q6k_dp4a.comp`
/// when `m == 1, stride == n`).
fn sim_gemm_q6k_dp4a(w: &[u32], q8: &[u32], cols: usize, n: usize, m: usize, stride: usize) -> Vec<f32> {
    let mut o = vec![f32::NAN; m * stride];
    if n == 0 || m == 0 || cols == 0 {
        return o;
    }
    let nb = cols >> 8;
    let wg_x = n.div_ceil(8);
    let wg_y = m.div_ceil(8);
    for wgy in 0..wg_y {
        let m0 = wgy * 8;
        for wgx in 0..wg_x {
            let mut sh_q = [[0u32; 64]; 8];
            let mut sh_d = [0f32; 8];
            for sg in 0..4 {
                let n0 = wgx * 8 + sg * 2;
                let mut acc = [[0f32; 8]; 2];
                for b in 0..nb {
                    for tm in 0..8 {
                        let tok = m0 + tm;
                        if tok < m {
                            let qb = (tok * nb + b) * 73;
                            sh_q[tm].copy_from_slice(&q8[qb + 1..qb + 65]);
                            sh_d[tm] = f32::from_bits(q8[qb]);
                        } else {
                            sh_q[tm].fill(0);
                            sh_d[tm] = 0.0;
                        }
                    }
                    for r in 0..2 {
                        let row = (n0 + r).min(n - 1);
                        let base = (row * nb + b) * 210;
                        let d = zebra::f16::f16_to_f32((byte_at(w, base + 208) | (byte_at(w, base + 209) << 8)) as u16);
                        for tm in 0..8 {
                            let mut blk_sumi = 0i32;
                            for lane in 0..32u32 {
                                let qidx = lane >> 3;
                                let k = (lane & 7) * 4;
                                let is = k >> 4;
                                let sc0 = ((byte_at(w, base + 192 + (is + 2 * qidx) as usize) << 24) as i32) >> 24;
                                let sc1 = ((byte_at(w, base + 200 + (is + 2 * qidx) as usize) << 24) as i32) >> 24;
                                let qs0 = load_q6_4(w, base, 0, qidx, k);
                                let qs1 = load_q6_4(w, base, 1, qidx, k);
                                blk_sumi += sc0 * dp4a_s32(qs0, sh_q[tm][lane as usize] as i32)
                                    + sc1 * dp4a_s32(qs1, sh_q[tm][32 + lane as usize] as i32);
                            }
                            acc[r][tm] += sh_d[tm] * d * blk_sumi as f32;
                        }
                    }
                }
                for r in 0..2 {
                    let row = n0 + r;
                    if row < n {
                        for tm in 0..8 {
                            let tok = m0 + tm;
                            if tok < m {
                                o[tok * stride + row] = acc[r][tm];
                            }
                        }
                    }
                }
            }
        }
    }
    o
}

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

fn make_weights(ty: GgmlType, rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    let bb = ty.block_bytes();
    let nb = cols / ty.block_elems();
    let mut data: Vec<u8> = (0..rows * nb * bb).map(|_| rng.next() as u8).collect();
    let f16 = |v: f32| zebra::f16::f32_to_f16(v).to_le_bytes();
    for b in data.chunks_exact_mut(bb) {
        match ty {
            GgmlType::Q4_K => {
                b[0..2].copy_from_slice(&f16(0.01 + 0.02 * rng.f().abs()));
                b[2..4].copy_from_slice(&f16(0.005 + 0.01 * rng.f().abs()));
            }
            GgmlType::Q6_K => b[208..210].copy_from_slice(&f16(0.01 + 0.02 * rng.f().abs())),
            _ => unreachable!(),
        }
    }
    data
}

#[test]
fn quantize_q8k_shader_matches_cpu_exact() {
    let mut rng = Rng(0x2026_1227);
    // Block 0: random, Block 1: all zeros, Block 2: exact magnitude tie (+3.0 vs -3.0).
    let mut x: Vec<f32> = (0..3 * QK_K).map(|_| rng.f() * 4.0).collect();
    x[QK_K..2 * QK_K].fill(0.0);
    x[2 * QK_K + 17] = 3.0;
    x[2 * QK_K + 200] = -3.0;
    for v in &mut x[2 * QK_K..] {
        *v = v.clamp(-3.0, 3.0);
    }

    let got = sim_quantize_q8k(&x);
    let mut cpu = quant::Q8::default();
    quant::quantize_q8_k(&x, &mut cpu);

    for b in 0..3 {
        let base = b * 73;
        assert_eq!(f32::from_bits(got[base]).to_bits(), cpu.d[b].to_bits(), "block {b} scale");
        for i in 0..256 {
            let byte = ((got[base + 1 + (i >> 2)] >> ((i & 3) * 8)) & 0xff) as u8 as i8;
            assert_eq!(byte, cpu.qs[b * 256 + i], "block {b} qs[{i}]");
        }
        for s in 0..16 {
            let word = got[base + 65 + (s >> 1)];
            let sum = if s & 1 == 0 {
                ((word << 16) as i32) >> 16
            } else {
                (word as i32) >> 16
            };
            assert_eq!(sum, cpu.sums[b * 16 + s], "block {b} bsums[{s}]");
        }
    }
}

#[test]
fn dp4a_matvec_matches_committed_vulkan_fixtures() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels/vulkan/fixtures");
    let read_f32 = |name: &str| {
        let b = std::fs::read(dir.join(name)).unwrap();
        (0..b.len() / 4).map(|i| f32::from_bits(read_u32_le(&b, i))).collect::<Vec<f32>>()
    };

    for (name, ty, q4) in [
        ("matvec_q4k", GgmlType::Q4_K, true),
        ("matvec_q6k", GgmlType::Q6_K, false),
    ] {
        let w_bytes = std::fs::read(dir.join(format!("{name}.w.in.bin"))).unwrap();
        let x = read_f32(&format!("{name}.x.in.bin"));
        let f32_ref = read_f32(&format!("{name}.out.bin"));
        let rows = f32_ref.len();
        let cols = x.len();
        let w_words = bytes_to_words_padded(&w_bytes);
        let q8 = sim_quantize_q8k(&x);
        let got = if q4 {
            sim_gemm_q4k_dp4a(&w_words, &q8, cols, rows, 1, rows)
        } else {
            sim_gemm_q6k_dp4a(&w_words, &q8, cols, rows, 1, rows)
        };
        let mut act = Act::new(cols);
        act.set(&x);
        act.prepare(ty.act());
        let rb = ty.row_bytes(cols);
        let mut max_vs_f32 = 0f32;
        for r in 0..rows {
            let ref_q8 = quant::vec_dot_ref(ty, &w_bytes[r * rb..(r + 1) * rb], &act);
            assert_eq!(
                got[r].to_bits(),
                ref_q8.to_bits(),
                "{name} row {r}: DP4A {} vs vec_dot_ref {ref_q8}",
                got[r]
            );
            let mag: f32 = {
                let mut deq = vec![0f32; cols];
                quant::dequant_row(ty, &w_bytes[r * rb..(r + 1) * rb], &mut deq);
                deq.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum()
            };
            let rel = (got[r] - f32_ref[r]).abs() / mag.max(1e-3);
            max_vs_f32 = max_vs_f32.max(rel);
            assert!(rel <= 2e-2, "{name} row {r}: DP4A {} vs f32-acts {} (rel {rel})", got[r], f32_ref[r]);
        }
        eprintln!("{name}: DP4A vs vec_dot_ref 0 ULP exact, max rel vs f32-acts = {max_vs_f32:.6}");
    }
}

#[test]
fn dp4a_gemm_m8_matches_m1_and_f32_ref() {
    let mut rng = Rng(0x9e37_79b9);
    let cols = 512;
    let m_cases = [1usize, 5, 8, 13];
    let n_cases = [6usize, 11, 16];

    for (label, ty, q4) in [("Q4_K", GgmlType::Q4_K, true), ("Q6_K", GgmlType::Q6_K, false)] {
        for &n in &n_cases {
            let w_bytes = make_weights(ty, n, cols, &mut rng);
            let w_words = bytes_to_words_padded(&w_bytes);
            let rb = ty.row_bytes(cols);
            for &m in &m_cases {
                let xs: Vec<Vec<f32>> = (0..m)
                    .map(|_| (0..cols).map(|_| rng.f() * 3.0).collect())
                    .collect();
                let flat_x: Vec<f32> = xs.iter().flat_map(|v| v.iter().copied()).collect();
                let q8 = sim_quantize_q8k(&flat_x);
                let stride = n + 3;
                let gemm = if q4 {
                    sim_gemm_q4k_dp4a(&w_words, &q8, cols, n, m, stride)
                } else {
                    sim_gemm_q6k_dp4a(&w_words, &q8, cols, n, m, stride)
                };
                // Check every token matches M=1 matvec bit-for-bit, padding stays NaN,
                // and f32-acts scalar dequant dot agrees within Q8_K rounding tolerance.
                for (tok, x) in xs.iter().enumerate() {
                    let q8_one = sim_quantize_q8k(x);
                    let m1 = if q4 {
                        sim_gemm_q4k_dp4a(&w_words, &q8_one, cols, n, 1, n)
                    } else {
                        sim_gemm_q6k_dp4a(&w_words, &q8_one, cols, n, 1, n)
                    };
                    let mut deq = vec![0f32; cols];
                    for r in 0..n {
                        let got = gemm[tok * stride + r];
                        assert_eq!(
                            got.to_bits(),
                            m1[r].to_bits(),
                            "{label} N={n} M={m} tok={tok} row={r}: gemm {got} vs M=1 {}",
                            m1[r]
                        );
                        quant::dequant_row(ty, &w_bytes[r * rb..(r + 1) * rb], &mut deq);
                        let f32_want: f32 = deq.iter().zip(x).map(|(a, b)| a * b).sum();
                        let mag: f32 = deq.iter().zip(x).map(|(a, b)| (a * b).abs()).sum();
                        let tol = 2e-2 * mag.max(1e-3);
                        assert!(
                            (got - f32_want).abs() <= tol,
                            "{label} N={n} M={m} tok={tok} row={r}: {got} vs f32 {f32_want}"
                        );
                    }
                    for pad in n..stride {
                        assert!(gemm[tok * stride + pad].is_nan(), "{label} stride padding modified");
                    }
                }
            }
        }
    }
}
