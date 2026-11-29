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
        _ => return None,
    })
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
