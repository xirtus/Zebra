// SPDX-License-Identifier: GPL-3.0-only
//! AVX-512 VNNI dot products (Ice Lake / Tiger Lake and newer Intel, Zen 4 and newer).
//!
//! `vpdpbusd` multiplies unsigned bytes by signed bytes and adds groups of four into
//! i32 lanes in one instruction, which is exactly the shape of a quantised weight
//! (unsigned nibbles or 6-bit values, with the offset taken out through the Q8 block
//! sums) times a Q8 activation. Integer sums are scaled into one f32 accumulator per
//! row, so the only horizontal add is at the end of the row.

use crate::quant::{Act, GgmlType, QK_K};
use core::arch::x86_64::*;

#[inline]
fn h(b: &[u8], at: usize) -> f32 {
    crate::f16::f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// `None` when this type has no AVX-512 path (the caller tries AVX2, then scalar).
///
/// # Safety
/// The CPU must have AVX-512 F/BW/VL/VNNI, AVX2, FMA and F16C (`cpu::features()`), and
/// `a` must be prepared for `ty` with as many values as `row` holds.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
pub unsafe fn vec_dot(ty: GgmlType, row: &[u8], a: &Act) -> Option<f32> {
    Some(match ty {
        GgmlType::Q4_K => qk45::<1, 1, false>([row], [a])[0][0],
        GgmlType::Q5_K => qk45::<1, 1, true>([row], [a])[0][0],
        GgmlType::Q6_K => q6k::<1, 1>([row], [a])[0][0],
        GgmlType::TQ2_0 => tq2(row, a),
        _ => return None,
    })
}

/// TQ2_0 (ternary, two bits): one 64-byte load per block; field `l` of the bytes
/// lines up with activation elements `32l..` (first 32 bytes) and `128+32l..` (last
/// 32), so each field is one `vpdpbusd`. The -1 offset comes off via the Q8_K sums.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
unsafe fn tq2(row: &[u8], a: &Act) -> f32 {
    let m3 = _mm512_set1_epi8(3);
    let q8 = &a.q8_k;
    let mut accf = _mm512_setzero_ps();
    let mut off = 0f32;
    for (i, b) in row.chunks_exact(66).enumerate() {
        let qs = _mm512_loadu_si512(b.as_ptr() as *const _);
        let y = q8.qs.as_ptr().add(i * QK_K);
        let mut acc = _mm512_setzero_si512();
        let fields = [qs, _mm512_srli_epi16::<2>(qs), _mm512_srli_epi16::<4>(qs), _mm512_srli_epi16::<6>(qs)];
        for (l, f) in fields.iter().enumerate() {
            let w = _mm512_and_si512(*f, m3);
            let lo = _mm256_loadu_si256(y.add(32 * l) as *const __m256i);
            let hi = _mm256_loadu_si256(y.add(128 + 32 * l) as *const __m256i);
            let av = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
            acc = _mm512_dpbusd_epi32(acc, w, av);
        }
        let dd = h(b, 64) * q8.d[i];
        accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(dd), accf);
        let ysum = _mm512_reduce_add_epi32(_mm512_loadu_si512(q8.sums.as_ptr().add(i * 16) as *const _));
        off += dd * ysum as f32;
    }
    _mm512_reduce_add_ps(accf) - off
}

/// Two f16 values (`d`, `dmin`) at `p`, converted with F16C.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
unsafe fn h2(p: *const u8) -> (f32, f32) {
    let v = _mm_cvtph_ps(_mm_cvtsi32_si128((p as *const i32).read_unaligned()));
    (_mm_cvtss_f32(v), _mm_cvtss_f32(_mm_movehdup_ps(v)))
}

/// Q4_K / Q5_K's twelve scale bytes as eight 6-bit scales (low u64) and eight 6-bit
/// mins (high u64): ggml's mask trick, three u32 loads instead of sixteen byte picks.
#[inline]
unsafe fn scales_mins(sc: *const u8) -> (u64, u64) {
    const K1: u32 = 0x3f3f3f3f;
    const K2: u32 = 0x0f0f0f0f;
    const K3: u32 = 0x03030303;
    let u = |i: usize| (sc.add(4 * i) as *const u32).read_unaligned();
    let (u0, u1, u2) = (u(0), u(1), u(2));
    let s0 = u0 & K1;
    let s1 = (u2 & K2) | (((u0 >> 6) & K3) << 4);
    let m0 = u1 & K1;
    let m1 = ((u2 >> 4) & K2) | (((u1 >> 6) & K3) << 4);
    (s0 as u64 | (s1 as u64) << 32, m0 as u64 | (m1 as u64) << 32)
}

/// Shuffle controls that pick i16 scale 2j into the low 256 bits and 2j+1 into the
/// high 256 bits of a register holding the eight i16 scales in every 128-bit lane.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
unsafe fn pick_ctl() -> [__m512i; 4] {
    let mut out = [_mm512_setzero_si512(); 4];
    for (j, o) in out.iter_mut().enumerate() {
        let (a, b) = ((4 * j) as i8, (4 * j + 2) as i8);
        let lo = _mm_setr_epi8(a, a + 1, a, a + 1, a, a + 1, a, a + 1, a, a + 1, a, a + 1, a, a + 1, a, a + 1);
        let hi = _mm_setr_epi8(b, b + 1, b, b + 1, b, b + 1, b, b + 1, b, b + 1, b, b + 1, b, b + 1, b, b + 1);
        let v = _mm512_inserti32x4(_mm512_castsi128_si512(lo), lo, 1);
        let v = _mm512_inserti32x4(v, hi, 2);
        *o = _mm512_inserti32x4(v, hi, 3);
    }
    out
}

/// Q4_K / Q5_K for `R` rows against `N` activations: everything that depends only on
/// the weights (unpacked values, scales, mins) is done once per block and reused for
/// each token, and each activation load is reused for each row. That reuse is what
/// makes batched prompt reading cheaper per token than decoding.
///
/// Each 32-byte group j holds elements 64j.. (low nibbles) and 64j+32.. (high), so one
/// 256-bit load broadcast to both halves, shifted by 0 and 4, lines up with one
/// contiguous 64-byte activation load. `maddubs` makes u8·i8 pairs (at most 31·127·2,
/// no saturation) and `vpdpwssd` applies the 6-bit scale while accumulating. The mins
/// go against the Q8_K 16-element sums, lane by lane.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
unsafe fn qk45<const R: usize, const N: usize, const FIVE: bool>(rows: [&[u8]; R], acts: [&Act; N]) -> [[f32; N]; R] {
    let bb = if FIVE { 176 } else { 144 };
    let qs_at = if FIVE { 48 } else { 16 };
    let m4 = _mm512_set1_epi8(0xf);
    let one = _mm512_set1_epi8(1);
    let sh = _mm512_set_epi64(4, 4, 4, 4, 0, 0, 0, 0);
    let ctl = pick_ctl();
    // Lane pairs (2j, 2j+1) of the sixteen Q8_K sums share min j.
    let pairs = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    let mut acc = [[_mm512_setzero_ps(); N]; R];
    for i in 0..rows[0].len() / bb {
        let mut sc16 = [_mm512_setzero_si512(); R];
        let mut mn32 = [_mm512_setzero_si512(); R];
        let mut qh = [_mm512_setzero_si512(); R];
        let mut dd = [(0f32, 0f32); R];
        for r in 0..R {
            let b = rows[r].as_ptr().add(i * bb);
            let (sc, mn) = scales_mins(b.add(4));
            sc16[r] = _mm512_broadcast_i32x4(_mm_cvtepu8_epi16(_mm_cvtsi64_si128(sc as i64)));
            // Mins widened to i32, each repeated for its two 16-element sums.
            mn32[r] = _mm512_permutexvar_epi32(pairs, _mm512_cvtepu8_epi32(_mm_cvtsi64_si128(mn as i64)));
            if FIVE {
                qh[r] = _mm512_broadcast_i64x4(_mm256_loadu_si256(b.add(16) as *const __m256i));
            }
            dd[r] = h2(b);
        }
        let mut sumi = [[_mm512_setzero_si512(); N]; R];
        for j in 0..4 {
            let mut w = [_mm512_setzero_si512(); R];
            let mut scl = [_mm512_setzero_si512(); R];
            for r in 0..R {
                let b = rows[r].as_ptr().add(i * bb);
                let bits = _mm512_broadcast_i64x4(_mm256_loadu_si256(b.add(qs_at + 32 * j) as *const __m256i));
                let mut v = _mm512_and_si512(_mm512_srlv_epi64(bits, sh), m4);
                if FIVE {
                    let c = _mm512_set_epi64(2 * j as i64 + 1, 2 * j as i64 + 1, 2 * j as i64 + 1, 2 * j as i64 + 1, 2 * j as i64, 2 * j as i64, 2 * j as i64, 2 * j as i64);
                    v = _mm512_or_si512(v, _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi64(qh[r], c), one), 4));
                }
                w[r] = v;
                scl[r] = _mm512_shuffle_epi8(sc16[r], ctl[j]);
            }
            for t in 0..N {
                let y = _mm512_loadu_si512(acts[t].q8_k.qs.as_ptr().add(i * QK_K + 64 * j) as *const _);
                for r in 0..R {
                    sumi[r][t] = _mm512_dpwssd_epi32(sumi[r][t], _mm512_maddubs_epi16(w[r], y), scl[r]);
                }
            }
        }
        for t in 0..N {
            let q = &acts[t].q8_k;
            let dy = *q.d.get_unchecked(i);
            let bs = _mm512_loadu_si512(q.sums.as_ptr().add(i * 16) as *const _);
            for r in 0..R {
                let (d, dmin) = dd[r];
                acc[r][t] = _mm512_fmadd_ps(_mm512_set1_ps(dy * d), _mm512_cvtepi32_ps(sumi[r][t]), acc[r][t]);
                acc[r][t] = _mm512_fnmadd_ps(_mm512_set1_ps(dy * dmin), _mm512_cvtepi32_ps(_mm512_mullo_epi32(bs, mn32[r])), acc[r][t]);
            }
        }
    }
    let mut out = [[0f32; N]; R];
    for r in 0..R {
        for t in 0..N {
            out[r][t] = _mm512_reduce_add_ps(acc[r][t]);
        }
    }
    out
}

/// Q6_K for `R` rows against `N` activations: per half n, `ql` is 64 bytes and `qh`
/// 32. Values 0..63 (the -32 comes out through the Q8_K sums); 63·127·2 still fits
/// `maddubs`' i16.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
unsafe fn q6k<const R: usize, const N: usize>(rows: [&[u8]; R], acts: [&Act; N]) -> [[f32; N]; R] {
    let m4 = _mm512_set1_epi8(0xf);
    let m2 = _mm512_set1_epi8(3);
    let c01 = _mm512_set_epi64(2, 2, 2, 2, 0, 0, 0, 0);
    let c23 = _mm512_set_epi64(6, 6, 6, 6, 4, 4, 4, 4);
    // Four scales, each over 16 values = eight i16 lanes.
    let rep = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    let mut acc = [[_mm512_setzero_ps(); N]; R];
    for i in 0..rows[0].len() / 210 {
        let mut sc32 = [_mm512_setzero_si512(); R];
        let mut d6 = [0f32; R];
        for r in 0..R {
            let b = rows[r].as_ptr().add(i * 210);
            sc32[r] = _mm512_cvtepi8_epi32(_mm_loadu_si128(b.add(192) as *const __m128i));
            d6[r] = h(core::slice::from_raw_parts(b, 210), 208);
        }
        let mut sumi = [[_mm512_setzero_si512(); N]; R];
        for k in 0..4 {
            let (n, hi) = (k / 2, k % 2 == 1);
            let mut v = [_mm512_setzero_si512(); R];
            let mut s = [_mm512_setzero_si512(); R];
            for r in 0..R {
                let b = rows[r].as_ptr().add(i * 210);
                let l = _mm512_loadu_si512(b.add(64 * n) as *const _);
                let qh = _mm512_broadcast_i64x4(_mm256_loadu_si256(b.add(128 + 32 * n) as *const __m256i));
                let sc = b.add(192 + 8 * n + if hi { 4 } else { 0 });
                if hi {
                    let h23 = _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi64(qh, c23), m2), 4);
                    v[r] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(l, 4), m4), h23);
                } else {
                    let h01 = _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi64(qh, c01), m2), 4);
                    v[r] = _mm512_or_si512(_mm512_and_si512(l, m4), h01);
                }
                s[r] = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(_mm256_set1_epi32((sc as *const i32).read_unaligned()), rep));
            }
            for t in 0..N {
                let y = _mm512_loadu_si512(acts[t].q8_k.qs.as_ptr().add(i * QK_K + 64 * k) as *const _);
                for r in 0..R {
                    sumi[r][t] = _mm512_dpwssd_epi32(sumi[r][t], _mm512_maddubs_epi16(v[r], y), s[r]);
                }
            }
        }
        for t in 0..N {
            let q = &acts[t].q8_k;
            let dy = *q.d.get_unchecked(i);
            let bs = _mm512_loadu_si512(q.sums.as_ptr().add(i * 16) as *const _);
            for r in 0..R {
                let d = dy * d6[r];
                acc[r][t] = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi[r][t]), acc[r][t]);
                acc[r][t] = _mm512_fnmadd_ps(_mm512_set1_ps(32.0 * d), _mm512_cvtepi32_ps(_mm512_mullo_epi32(bs, sc32[r])), acc[r][t]);
            }
        }
    }
    let mut out = [[0f32; N]; R];
    for r in 0..R {
        for t in 0..N {
            out[r][t] = _mm512_reduce_add_ps(acc[r][t]);
        }
    }
    out
}

/// Two rows against four activations (prompt prefill). `None` when this type has no
/// batched path.
///
/// # Safety
/// As [`vec_dot`], for each row and activation; both rows have the same length.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
pub unsafe fn tile_2x4(ty: GgmlType, rows: [&[u8]; 2], a: [&Act; 4]) -> Option<[[f32; 4]; 2]> {
    Some(match ty {
        GgmlType::Q4_K => qk45::<2, 4, false>(rows, a),
        GgmlType::Q5_K => qk45::<2, 4, true>(rows, a),
        GgmlType::Q6_K => q6k::<2, 4>(rows, a),
        _ => return None,
    })
}

/// One row against four activations. `None` when this type has no batched path.
///
/// # Safety
/// As [`vec_dot`], for each activation.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
pub unsafe fn vec_dot4(ty: GgmlType, row: &[u8], a: [&Act; 4]) -> Option<[f32; 4]> {
    Some(match ty {
        GgmlType::Q4_K => qk45::<1, 4, false>([row], a)[0],
        GgmlType::Q5_K => qk45::<1, 4, true>([row], a)[0],
        GgmlType::Q6_K => q6k::<1, 4>([row], a)[0],
        _ => return None,
    })
}

/// Packed Q4_K (see [`crate::pack`]): one panel of sixteen rows against `N` tokens.
/// Per four weights of sixteen rows: one 64-byte line feeds two `vpdpbusd` per
/// token with the activation's four bytes broadcast, so the inner loop is nothing
/// but VNNI. Scales apply per 32-element sub-block in f32, mins against the Q8_K sums.
///
/// # Safety
/// AVX-512 F/BW/VL/VNNI and F16C; `panel` holds `nb` packed blocks and every
/// activation's Q8_K form covers `nb` blocks.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
pub unsafe fn q4k_panel<const N: usize>(panel: &[u8], nb: usize, acts: &[&Act; N]) -> [[f32; 16]; N] {
    use crate::pack::PANEL_BLOCK;
    debug_assert!(panel.len() >= nb * PANEL_BLOCK);
    let m4 = _mm512_set1_epi8(0xf);
    let mut acc = [_mm512_setzero_ps(); N];
    for i in 0..nb {
        let b = panel.as_ptr().add(i * PANEL_BLOCK);
        let d = _mm512_loadu_ps(b.add(2304) as *const f32);
        let dmin = _mm512_loadu_ps(b.add(2368) as *const f32);
        let mut bacc = [_mm512_setzero_ps(); N];
        for s in 0..8 {
            let u8x16 = |at: usize| _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(b.add(at) as *const __m128i)));
            let scf = _mm512_mul_ps(d, u8x16(2048 + 16 * s));
            let mnf = _mm512_mul_ps(dmin, u8x16(2176 + 16 * s));
            let mut sub = [_mm512_setzero_si512(); N];
            for c in 0..4 {
                let w = _mm512_loadu_si512(b.add(s * 256 + c * 64) as *const _);
                let lo = _mm512_and_si512(w, m4);
                let hi = _mm512_and_si512(_mm512_srli_epi16(w, 4), m4);
                for t in 0..N {
                    let q = acts[t].q8_k.qs.as_ptr().add(i * QK_K + 32 * s) as *const u8;
                    let a0 = _mm512_set1_epi32((q.add(4 * c) as *const i32).read_unaligned());
                    let a1 = _mm512_set1_epi32((q.add(4 * (c + 4)) as *const i32).read_unaligned());
                    sub[t] = _mm512_dpbusd_epi32(sub[t], lo, a0);
                    sub[t] = _mm512_dpbusd_epi32(sub[t], hi, a1);
                }
            }
            for t in 0..N {
                let sums = acts[t].q8_k.sums.as_ptr().add(i * 16 + 2 * s);
                let bs = (*sums + *sums.add(1)) as f32;
                bacc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sub[t]), scf, bacc[t]);
                bacc[t] = _mm512_fnmadd_ps(mnf, _mm512_set1_ps(bs), bacc[t]);
            }
        }
        for t in 0..N {
            acc[t] = _mm512_fmadd_ps(bacc[t], _mm512_set1_ps(*acts[t].q8_k.d.as_ptr().add(i)), acc[t]);
        }
    }
    let mut out = [[0f32; 16]; N];
    for t in 0..N {
        _mm512_storeu_ps(out[t].as_mut_ptr(), acc[t]);
    }
    out
}

/// Packed Q6_K: like [`q4k_panel`], with the two high bits merged in from their own
/// lines and the -32 bias started in the accumulator from the Q8_K 16-element sums.
///
/// # Safety
/// As [`q4k_panel`], with Q6_K panel blocks.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
pub unsafe fn q6k_panel<const N: usize>(panel: &[u8], nb: usize, acts: &[&Act; N]) -> [[f32; 16]; N] {
    use crate::pack::Q6_PANEL_BLOCK;
    debug_assert!(panel.len() >= nb * Q6_PANEL_BLOCK);
    let m4 = _mm512_set1_epi8(0xf);
    let m30 = _mm512_set1_epi8(0x30);
    let mut acc = [_mm512_setzero_ps(); N];
    for i in 0..nb {
        let b = panel.as_ptr().add(i * Q6_PANEL_BLOCK);
        let d = _mm512_loadu_ps(b.add(3328) as *const f32);
        let mut bacc = [_mm512_setzero_ps(); N];
        for s in 0..8 {
            for half in 0..2 {
                let j = 2 * s + half;
                let scf = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(b.add(3072 + 16 * j) as *const __m128i))));
                let mut sub = [_mm512_setzero_si512(); N];
                for t in 0..N {
                    sub[t] = _mm512_set1_epi32(-32 * *acts[t].q8_k.sums.as_ptr().add(i * 16 + j));
                }
                let hl = _mm512_loadu_si512(b.add(2048 + s * 128 + half * 64) as *const _);
                for c in 0..4 {
                    let w = _mm512_loadu_si512(b.add(s * 256 + c * 64) as *const _);
                    let lo = if half == 0 { _mm512_and_si512(w, m4) } else { _mm512_and_si512(_mm512_srli_epi16(w, 4), m4) };
                    // Bits 2c..2c+2 of the high line up to bits 4..6.
                    let hb = match c {
                        0 => _mm512_slli_epi16(hl, 4),
                        1 => _mm512_slli_epi16(hl, 2),
                        2 => hl,
                        _ => _mm512_srli_epi16(hl, 2),
                    };
                    let v = _mm512_or_si512(lo, _mm512_and_si512(hb, m30));
                    for t in 0..N {
                        let q = acts[t].q8_k.qs.as_ptr().add(i * QK_K + 16 * j + 4 * c) as *const i32;
                        sub[t] = _mm512_dpbusd_epi32(sub[t], v, _mm512_set1_epi32(q.read_unaligned()));
                    }
                }
                for t in 0..N {
                    bacc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sub[t]), scf, bacc[t]);
                }
            }
        }
        for t in 0..N {
            acc[t] = _mm512_fmadd_ps(bacc[t], _mm512_set1_ps(*acts[t].q8_k.d.as_ptr().add(i)), acc[t]);
        }
    }
    let mut out = [[0f32; 16]; N];
    for t in 0..N {
        _mm512_storeu_ps(out[t].as_mut_ptr(), acc[t]);
    }
    out
}

/// Sixteen `exp` at once (the AVX2 `exp8` constants and clamps).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
unsafe fn exp16(x: __m512) -> __m512 {
    let x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.7)), _mm512_set1_ps(-87.3));
    let n = _mm512_roundscale_ps::<0x09>(_mm512_fmadd_ps(x, _mm512_set1_ps(core::f32::consts::LOG2_E), _mm512_set1_ps(0.5)));
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693_359_4), x);
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.121_944_4e-4), r);
    let z = _mm512_mul_ps(r, r);
    let mut p = _mm512_set1_ps(1.987_569_1e-4);
    for c in [1.398_199_9e-3f32, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    }
    let p = _mm512_add_ps(_mm512_fmadd_ps(p, z, r), _mm512_set1_ps(1.0));
    let e = _mm512_slli_epi32::<23>(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)));
    _mm512_mul_ps(p, _mm512_castsi512_ps(e))
}

/// Causal attention for up to sixteen consecutive queries of one head (prompt
/// reading), flash style: queries sit across the lanes, so scores for a key are
/// plain FMAs with the key broadcast (no horizontal sums), and keys go sixteen at a
/// time with an online softmax. Query `i` is at position `pos0 + i` and sees keys
/// `0..=pos0+i`. Query `i`, element `d` at `q[i*qs + d]`; key/value `j` at
/// `k/v[j*kvs ..]`; output `o[i*os + d]`.
///
/// # Safety
/// AVX-512 F; `1 <= nq <= 16`; every index above is in bounds.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
pub unsafe fn attend_tile<const HD: usize>(q: *const f32, qs: usize, k: *const u16, v: *const u16, kvs: usize, nq: usize, pos0: usize, scale: f32, o: *mut f32, os: usize) {
    let lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let live: __mmask16 = if nq >= 16 { 0xffff } else { ((1u32 << nq) - 1) as __mmask16 };
    let qidx = _mm512_mullo_epi32(lanes, _mm512_set1_epi32(qs as i32));
    let sc = _mm512_set1_ps(scale);
    let mut qt = [_mm512_setzero_ps(); HD];
    for d in 0..HD {
        let g = _mm512_mask_i32gather_ps::<4>(_mm512_setzero_ps(), live, qidx, q.add(d));
        qt[d] = _mm512_mul_ps(g, sc);
    }
    let qpos = _mm512_add_epi32(_mm512_set1_epi32(pos0 as i32), lanes);
    let ninf = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut ot = [_mm512_setzero_ps(); HD];
    let mut m = ninf;
    let mut l = _mm512_setzero_ps();
    let nk = pos0 + nq;
    // This block's keys and values, widened from the cached halves once.
    let mut kb = [[0f32; HD]; 16];
    let mut vb = [[0f32; HD]; 16];
    let widen = |src: *const u16, dst: &mut [f32; HD]| {
        for d in (0..HD).step_by(16) {
            _mm512_storeu_ps(dst.as_mut_ptr().add(d), _mm512_cvtph_ps(_mm256_loadu_si256(src.add(d) as *const __m256i)));
        }
    };
    let mut j0 = 0;
    while j0 < nk {
        let jn = (nk - j0).min(16);
        let key = |kk: usize| (j0 + kk).min(nk - 1);
        for kk in 0..jn {
            widen(k.add(key(kk) * kvs), &mut kb[kk]);
            widen(v.add(key(kk) * kvs), &mut vb[kk]);
        }
        let mut s = [ninf; 16];
        for g in 0..2 {
            if 8 * g >= jn {
                break;
            }
            let mut acc = [_mm512_setzero_ps(); 8];
            let rows: [*const f32; 8] = core::array::from_fn(|kk| kb[(8 * g + kk).min(jn - 1)].as_ptr());
            for d in 0..HD {
                let qd = qt[d];
                for kk in 0..8 {
                    acc[kk] = _mm512_fmadd_ps(qd, _mm512_set1_ps(*rows[kk].add(d)), acc[kk]);
                }
            }
            s[8 * g..8 * g + 8].copy_from_slice(&acc);
        }
        for (kk, sk) in s.iter_mut().enumerate() {
            let j = j0 + kk;
            if kk >= jn {
                *sk = ninf;
            } else if j > pos0 {
                let future = _mm512_cmpgt_epi32_mask(_mm512_set1_epi32(j as i32), qpos);
                *sk = _mm512_mask_mov_ps(*sk, future, ninf);
            }
        }
        let mut mx = m;
        for sk in &s {
            mx = _mm512_max_ps(mx, *sk);
        }
        let corr = exp16(_mm512_sub_ps(m, mx));
        m = mx;
        let mut psum = _mm512_setzero_ps();
        for (kk, sk) in s.iter_mut().enumerate() {
            *sk = if kk < jn { exp16(_mm512_sub_ps(*sk, mx)) } else { _mm512_setzero_ps() };
            // Masked keys: exactly zero, not exp's clamped floor.
            if j0 + kk > pos0 && kk < jn {
                let future = _mm512_cmpgt_epi32_mask(_mm512_set1_epi32((j0 + kk) as i32), qpos);
                *sk = _mm512_maskz_mov_ps(!future, *sk);
            }
            psum = _mm512_add_ps(psum, *sk);
        }
        l = _mm512_fmadd_ps(l, corr, psum);
        let vrows: [*const f32; 16] = core::array::from_fn(|kk| vb[kk.min(jn - 1)].as_ptr());
        let mut d0 = 0;
        while d0 < HD {
            let mut a: [__m512; 8] = core::array::from_fn(|dd| _mm512_mul_ps(ot[d0 + dd], corr));
            for kk in 0..jn {
                let p = s[kk];
                for dd in 0..8 {
                    a[dd] = _mm512_fmadd_ps(p, _mm512_set1_ps(*vrows[kk].add(d0 + dd)), a[dd]);
                }
            }
            ot[d0..d0 + 8].copy_from_slice(&a);
            d0 += 8;
        }
        j0 += 16;
    }
    let inv = _mm512_div_ps(_mm512_set1_ps(1.0), l);
    let oidx = _mm512_mullo_epi32(lanes, _mm512_set1_epi32(os as i32));
    for d in 0..HD {
        _mm512_mask_i32scatter_ps::<4>(o.add(d), live, oidx, _mm512_mul_ps(ot[d], inv));
    }
}

/// `quant::quantize_q8_k` for one 256-element block, same results: the scale comes
/// from the element of largest magnitude (first one on ties), rounding is half away
/// from zero, and the 16-element sums are taken from the i32 values.
///
/// # Safety
/// AVX-512 F/BW; `x` has 256 elements, `qs` 256, `sums` 16.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
pub unsafe fn quantize_q8_k_block(x: &[f32], qs: &mut [i8], sums: &mut [i32]) -> f32 {
    let p = x.as_ptr();
    let absmask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fff_ffff));
    let mut am = _mm512_setzero_ps();
    for i in 0..16 {
        am = _mm512_max_ps(am, _mm512_and_ps(_mm512_loadu_ps(p.add(16 * i)), absmask));
    }
    let amax = _mm512_reduce_max_ps(am);
    if amax == 0.0 {
        qs[..256].fill(0);
        sums[..16].fill(0);
        return 0.0;
    }
    let max = *x.iter().find(|v| v.abs() == amax).unwrap_or(&amax);
    let iscale = -127.0 / max;
    let is = _mm512_set1_ps(iscale);
    let half = _mm512_set1_ps(0.5);
    let sign = _mm512_castsi512_ps(_mm512_set1_epi32(i32::MIN));
    for i in 0..16 {
        let v = _mm512_mul_ps(is, _mm512_loadu_ps(p.add(16 * i)));
        let h = _mm512_or_ps(half, _mm512_and_ps(v, sign));
        let q = _mm512_min_epi32(_mm512_cvttps_epi32(_mm512_add_ps(v, h)), _mm512_set1_epi32(127));
        _mm_storeu_si128(qs.as_mut_ptr().add(16 * i) as *mut __m128i, _mm512_cvtepi32_epi8(q));
        sums[i] = _mm512_reduce_add_epi32(q);
    }
    1.0 / iscale
}
