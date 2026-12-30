// SPDX-License-Identifier: GPL-3.0-only
//! What this CPU (and the kernel's XCR0) lets Zebra use, and the SIMD dot products.
//!
//! SexOS programs are compiled for baseline x86_64 (SSE2), so every wide path is a
//! `#[target_feature]` function chosen at run time. A path is only taken when CPUID has
//! the instructions and XCR0 shows the kernel saves their registers (OSXSAVE + YMM,
//! and the three AVX-512 state components for ZMM).

use core::sync::atomic::{AtomicU32, Ordering};

#[derive(Clone, Copy, Debug, Default)]
pub struct Features {
    pub avx2_fma: bool,
    pub f16c: bool,
    pub avx512: bool,
    pub avx512_vnni: bool,
    /// AArch64 Advanced SIMD (always there on AArch64).
    pub neon: bool,
    /// AArch64 SDOT (Armv8.2 dot product: Apple M1+, Cortex-A76+, Graviton 2+).
    pub dotprod: bool,
    /// AArch64 SME with a 512-bit streaming vector (Apple M4 and later): the matrix
    /// unit runs prompt prefill as f32 outer products, see [`sme`].
    pub sme: bool,
}

static CACHE: AtomicU32 = AtomicU32::new(0);
static FORCE_SCALAR: AtomicU32 = AtomicU32::new(0);

/// Makes every later call use the scalar reference paths (for tests and A/B runs).
pub fn force_scalar(on: bool) {
    FORCE_SCALAR.store(on as u32, Ordering::Relaxed);
}

static EXACT: AtomicU32 = AtomicU32::new(0);

/// Makes every dot product dequantise against the f32 activation (no Q8 rounding of
/// activations): slower, for checking a model against a float reference.
pub fn set_exact(on: bool) {
    EXACT.store(on as u32, Ordering::Relaxed);
}

#[inline]
pub fn exact() -> bool {
    EXACT.load(Ordering::Relaxed) != 0
}

static MOE_PER_TOKEN: AtomicU32 = AtomicU32::new(0);

/// Runs prompt passes of mixture-of-experts layers token by token (the old path:
/// every chosen expert read once per token) instead of grouped by expert. For A/B
/// runs and tests.
pub fn set_moe_per_token(on: bool) {
    MOE_PER_TOKEN.store(on as u32, Ordering::Relaxed);
}

#[inline]
pub fn moe_per_token() -> bool {
    MOE_PER_TOKEN.load(Ordering::Relaxed) != 0
}

static NO_AVX512: AtomicU32 = AtomicU32::new(0);
static NO_SME: AtomicU32 = AtomicU32::new(0);

/// Hides SME so prefill runs on the NEON tiles (for A/B runs).
pub fn no_sme(on: bool) {
    NO_SME.store(on as u32, Ordering::Relaxed);
}

/// Hides AVX-512 so the AVX2 paths run (for A/B runs: `zebra bench`).
pub fn no_avx512(on: bool) {
    NO_AVX512.store(on as u32, Ordering::Relaxed);
}

#[inline]
pub fn features() -> Features {
    if FORCE_SCALAR.load(Ordering::Relaxed) != 0 {
        return Features::default();
    }
    let mut c = CACHE.load(Ordering::Relaxed);
    if c == 0 {
        c = detect() | 0x8000_0000;
        CACHE.store(c, Ordering::Relaxed);
    }
    if NO_AVX512.load(Ordering::Relaxed) != 0 {
        c &= !(4 | 8);
    }
    if NO_SME.load(Ordering::Relaxed) != 0 {
        c &= !64;
    }
    Features { avx2_fma: c & 1 != 0, f16c: c & 2 != 0, avx512: c & 4 != 0, avx512_vnni: c & 8 != 0, neon: c & 16 != 0, dotprod: c & 32 != 0, sme: c & 64 != 0 }
}

#[cfg(target_arch = "x86_64")]
fn detect() -> u32 {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    let l1 = __cpuid(1);
    let osxsave = l1.ecx & (1 << 27) != 0;
    if !osxsave {
        return 0;
    }
    let (xcr0, _hi): (u32, u32);
    unsafe { core::arch::asm!("xgetbv", in("ecx") 0, out("eax") xcr0, out("edx") _hi, options(nomem, nostack)) };
    let ymm = xcr0 & 0b110 == 0b110;
    let zmm = ymm && xcr0 & 0b1110_0000 == 0b1110_0000;
    let l7 = __cpuid_count(7, 0);
    let avx = l1.ecx & (1 << 28) != 0;
    let fma = l1.ecx & (1 << 12) != 0;
    let f16c = l1.ecx & (1 << 29) != 0;
    let avx2 = l7.ebx & (1 << 5) != 0;
    let avx512f = l7.ebx & (1 << 16) != 0;
    let avx512bw = l7.ebx & (1 << 30) != 0;
    let avx512vl = l7.ebx & (1 << 31) != 0;
    let vnni = l7.ecx & (1 << 11) != 0;
    let mut r = 0;
    if ymm && avx && avx2 && fma {
        r |= 1;
        if f16c {
            r |= 2;
        }
        if zmm && avx512f && avx512bw && avx512vl {
            r |= 4;
            if vnni {
                r |= 8;
            }
        }
    }
    r
}

#[cfg(target_arch = "aarch64")]
fn detect() -> u32 {
    #[cfg(feature = "std")]
    let dot = std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(not(feature = "std"))]
    let dot = cfg!(any(target_feature = "dotprod", target_os = "macos"));
    16 | if dot { 32 } else { 0 } | if sme::detect() { 64 } else { 0 }
}

#[cfg(target_arch = "aarch64")]
#[path = "cpu_sme.rs"]
pub mod sme;

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn detect() -> u32 {
    0
}

#[cfg(target_arch = "x86_64")]
#[path = "cpu_avx512.rs"]
pub mod avx512;

#[cfg(target_arch = "aarch64")]
#[path = "cpu_neon_panel.rs"]
pub mod neon_panel;

#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    //! AVX2 + FMA dot products for the formats real models are mostly made of.
    use crate::quant::{scale_min_k4, Act, GgmlType, QK, QK_K};
    use core::arch::x86_64::*;

    #[inline]
    fn h(b: &[u8], at: usize) -> f32 {
        crate::f16::f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
    }

    /// `None` when this type has no AVX2 path (the caller falls back to scalar).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn vec_dot(ty: GgmlType, row: &[u8], a: &Act) -> Option<f32> {
        Some(match ty {
            GgmlType::Q8_0 => q8_0(row, a),
            GgmlType::Q4_0 => q4_0(row, a),
            GgmlType::Q4_K => q4_k(row, a),
            GgmlType::Q6_K => q6_k(row, a),
            GgmlType::Q5_K => q5_k(row, a),
            GgmlType::BF16 => bf16_dot(row, &a.f),
            GgmlType::F32 => f32_dot(row, &a.f),
            _ => return None,
        })
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_movehdup_ps(s));
        _mm_cvtss_f32(s)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum_i32(v: __m256i) -> i32 {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
        _mm_cvtsi128_si32(s)
    }

    /// Signed i8 x i8 dot of 32 lanes into eight i32 sums.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn mul_sum_i8(x: __m256i, y: __m256i) -> __m256i {
        let ax = _mm256_sign_epi8(x, x);
        let sy = _mm256_sign_epi8(y, x);
        _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), _mm256_set1_epi16(1))
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn q8_0(row: &[u8], a: &Act) -> f32 {
        let q = &a.q8_0;
        let mut acc = _mm256_setzero_ps();
        for (i, b) in row.chunks_exact(34).enumerate() {
            let x = _mm256_loadu_si256(b.as_ptr().add(2) as *const __m256i);
            let y = _mm256_loadu_si256(q.qs.as_ptr().add(i * QK) as *const __m256i);
            let d = _mm256_set1_ps(h(b, 0) * q.d[i]);
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(mul_sum_i8(x, y)), acc);
        }
        hsum(acc)
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn q4_0(row: &[u8], a: &Act) -> f32 {
        let q = &a.q8_0;
        let mut acc = _mm256_setzero_ps();
        let m4 = _mm256_set1_epi8(0xf);
        let off = _mm256_set1_epi8(8);
        for (i, b) in row.chunks_exact(18).enumerate() {
            let t = _mm_loadu_si128(b.as_ptr().add(2) as *const __m128i);
            let x = _mm256_insertf128_si256(_mm256_castsi128_si256(t), _mm_srli_epi16(t, 4), 1);
            let x = _mm256_sub_epi8(_mm256_and_si256(x, m4), off);
            let y = _mm256_loadu_si256(q.qs.as_ptr().add(i * QK) as *const __m256i);
            let d = _mm256_set1_ps(h(b, 0) * q.d[i]);
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(mul_sum_i8(x, y)), acc);
        }
        hsum(acc)
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn q4_k(row: &[u8], a: &Act) -> f32 {
        let q = &a.q8_k;
        let m4 = _mm256_set1_epi8(0xf);
        let mut total = 0f32;
        for (i, b) in row.chunks_exact(144).enumerate() {
            let sc = &b[4..16];
            let qs = b.as_ptr().add(16);
            let y = q.qs.as_ptr().add(i * QK_K);
            let bs = &q.sums[i * 16..i * 16 + 16];
            let mut sumi = _mm256_setzero_si256();
            let mut summ = 0i32;
            for j in 0..4 {
                let (s1, m1) = scale_min_k4(2 * j, sc);
                let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                summ += m1 as i32 * (bs[4 * j] + bs[4 * j + 1]) + m2 as i32 * (bs[4 * j + 2] + bs[4 * j + 3]);
                let bits = _mm256_loadu_si256(qs.add(32 * j) as *const __m256i);
                let lo = _mm256_and_si256(bits, m4);
                let hi = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                let ylo = _mm256_loadu_si256(y.add(64 * j) as *const __m256i);
                let yhi = _mm256_loadu_si256(y.add(64 * j + 32) as *const __m256i);
                let plo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, ylo), _mm256_set1_epi16(s1 as i16));
                let phi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, yhi), _mm256_set1_epi16(s2 as i16));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(plo, phi));
            }
            total += q.d[i] * (h(b, 0) * hsum_i32(sumi) as f32 - h(b, 2) * summ as f32);
        }
        total
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn q6_k(row: &[u8], a: &Act) -> f32 {
        let q = &a.q8_k;
        let m4 = _mm256_set1_epi8(0xf);
        let m2 = _mm256_set1_epi8(3);
        let mut total = 0f32;
        for (i, b) in row.chunks_exact(210).enumerate() {
            let y = q.qs.as_ptr().add(i * QK_K);
            let bs = &q.sums[i * 16..i * 16 + 16];
            let sc = &b[192..208];
            // The -32 bias, taken out once through the 16-element sums.
            let mut bias = 0i32;
            for k in 0..16 {
                bias += sc[k] as i8 as i32 * bs[k];
            }
            let mut sumi = _mm256_setzero_si256();
            for n in 0..2 {
                let ql = b.as_ptr().add(64 * n);
                let qh = _mm256_loadu_si256(b.as_ptr().add(128 + 32 * n) as *const __m256i);
                let l1 = _mm256_loadu_si256(ql as *const __m256i);
                let l2 = _mm256_loadu_si256(ql.add(32) as *const __m256i);
                let hb = |s: i32| match s {
                    0 => _mm256_slli_epi16(_mm256_and_si256(qh, m2), 4),
                    2 => _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m2), 4),
                    4 => _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m2), 4),
                    _ => _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m2), 4),
                };
                let qv = [
                    _mm256_or_si256(_mm256_and_si256(l1, m4), hb(0)),
                    _mm256_or_si256(_mm256_and_si256(l2, m4), hb(2)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4), hb(4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l2, 4), m4), hb(6)),
                ];
                let sc = &sc[8 * n..];
                for k in 0..4 {
                    let yv = _mm256_loadu_si256(y.add(128 * n + 32 * k) as *const __m256i);
                    let p = _mm256_maddubs_epi16(qv[k], yv);
                    let s = _mm256_set_m128i(_mm_set1_epi16(sc[2 * k + 1] as i8 as i16), _mm_set1_epi16(sc[2 * k] as i8 as i16));
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p, s));
                }
            }
            total += q.d[i] * h(b, 208) * (hsum_i32(sumi) - 32 * bias) as f32;
        }
        total
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn q5_k(row: &[u8], a: &Act) -> f32 {
        let q = &a.q8_k;
        let m4 = _mm256_set1_epi8(0xf);
        let one = _mm256_set1_epi8(1);
        let mut total = 0f32;
        for (i, b) in row.chunks_exact(176).enumerate() {
            let sc = &b[4..16];
            let qh = _mm256_loadu_si256(b.as_ptr().add(16) as *const __m256i);
            let qs = b.as_ptr().add(48);
            let y = q.qs.as_ptr().add(i * QK_K);
            let bs = &q.sums[i * 16..i * 16 + 16];
            let mut sumi = _mm256_setzero_si256();
            let mut summ = 0i32;
            for j in 0..4 {
                let (s1, m1) = scale_min_k4(2 * j, sc);
                let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                summ += m1 as i32 * (bs[4 * j] + bs[4 * j + 1]) + m2 as i32 * (bs[4 * j + 2] + bs[4 * j + 3]);
                let bits = _mm256_loadu_si256(qs.add(32 * j) as *const __m256i);
                let hl = _mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * j as i32)), one);
                let hh = _mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * j as i32 + 1)), one);
                let lo = _mm256_or_si256(_mm256_and_si256(bits, m4), _mm256_slli_epi16(hl, 4));
                let hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), _mm256_slli_epi16(hh, 4));
                let ylo = _mm256_loadu_si256(y.add(64 * j) as *const __m256i);
                let yhi = _mm256_loadu_si256(y.add(64 * j + 32) as *const __m256i);
                let plo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, ylo), _mm256_set1_epi16(s1 as i16));
                let phi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, yhi), _mm256_set1_epi16(s2 as i16));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(plo, phi));
            }
            total += q.d[i] * (h(b, 0) * hsum_i32(sumi) as f32 - h(b, 2) * summ as f32);
        }
        total
    }

    /// Half-precision weights (F16C converts eight at a time).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn f16_dot(row: &[u8], x: &[f32]) -> f32 {
        let n = x.len().min(row.len() / 2);
        let p = row.as_ptr();
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut i = 0;
        while i + 16 <= n {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(p.add(2 * i) as *const __m128i));
            let w1 = _mm256_cvtph_ps(_mm_loadu_si128(p.add(2 * i + 16) as *const __m128i));
            a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x.as_ptr().add(i)), a0);
            a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x.as_ptr().add(i + 8)), a1);
            i += 16;
        }
        let mut s = hsum(_mm256_add_ps(a0, a1));
        while i < n {
            s += h(row, 2 * i) * x[i];
            i += 1;
        }
        s
    }

    /// bfloat16 weights: widen by shifting into the top half of an f32.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn bf16_dot(row: &[u8], x: &[f32]) -> f32 {
        let n = x.len().min(row.len() / 2);
        let p = row.as_ptr();
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            let w = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(2 * i) as *const __m128i)), 16);
            acc = _mm256_fmadd_ps(_mm256_castsi256_ps(w), _mm256_loadu_ps(x.as_ptr().add(i)), acc);
            i += 8;
        }
        let mut s = hsum(acc);
        while i < n {
            s += crate::f16::bf16_to_f32(u16::from_le_bytes([row[2 * i], row[2 * i + 1]])) * x[i];
            i += 1;
        }
        s
    }

    /// Eight `ops::exp` at once (same constants, same clamps).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp8(x: __m256) -> __m256 {
        let x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.7)), _mm256_set1_ps(-87.3));
        let n = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(core::f32::consts::LOG2_E), _mm256_set1_ps(0.5)));
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), x);
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
        let z = _mm256_mul_ps(r, r);
        let mut p = _mm256_set1_ps(1.987_569_1e-4);
        for c in [1.398_199_9e-3f32, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
        }
        let p = _mm256_add_ps(_mm256_fmadd_ps(p, z, r), _mm256_set1_ps(1.0));
        let e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
        _mm256_mul_ps(p, _mm256_castsi256_ps(e))
    }

    /// `a = silu(a) * b`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn silu_mul(a: &mut [f32], b: &[f32]) {
        let n = a.len().min(b.len());
        let one = _mm256_set1_ps(1.0);
        let mut i = 0;
        while i + 8 <= n {
            let p = a.as_mut_ptr().add(i);
            let x = _mm256_loadu_ps(p);
            let s = _mm256_div_ps(x, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), x))));
            _mm256_storeu_ps(p, _mm256_mul_ps(s, _mm256_loadu_ps(b.as_ptr().add(i))));
            i += 8;
        }
        while i < n {
            a[i] = crate::ops::silu(a[i]) * b[i];
            i += 1;
        }
    }

    /// In-place softmax.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn softmax(x: &mut [f32]) {
        let n = x.len();
        let mut max = f32::NEG_INFINITY;
        for &v in x.iter() {
            max = max.max(v);
        }
        let m = _mm256_set1_ps(max);
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            let p = x.as_mut_ptr().add(i);
            let e = exp8(_mm256_sub_ps(_mm256_loadu_ps(p), m));
            _mm256_storeu_ps(p, e);
            acc = _mm256_add_ps(acc, e);
            i += 8;
        }
        let mut sum = hsum(acc);
        while i < n {
            x[i] = crate::ops::exp(x[i] - max);
            sum += x[i];
            i += 1;
        }
        let inv = _mm256_set1_ps(1.0 / sum);
        let mut i = 0;
        while i + 8 <= n {
            let p = x.as_mut_ptr().add(i);
            _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), inv));
            i += 8;
        }
        while i < n {
            x[i] *= 1.0 / sum;
            i += 1;
        }
    }

    /// One attention head over `n` cached keys: `sc[j] = scale·q·k_j`, softmax, then
    /// `o = Σ sc[j]·v_j`. `k` and `v` start at this head's KV slice; key j is at
    /// `j * stride`. The head is `8·C` floats wide. Scores come four keys per pass
    /// (one `q` load serves four keys, one horizontal reduction serves four scores);
    /// the output stays in registers, eight floats per register, while every value
    /// row is added in.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn attend<const C: usize>(q: &[f32], k: &[u16], v: &[u16], stride: usize, n: usize, scale: f32, sc: &mut [f32], o: &mut [f32]) {
        let (qp, kp, vp) = (q.as_ptr(), k.as_ptr(), v.as_ptr());
        // Keys and values are cached as halves.
        #[inline(always)]
        unsafe fn ldh(p: *const u16) -> __m256 {
            _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i))
        }
        let mut j = 0;
        while j + 4 <= n {
            let mut a = [_mm256_setzero_ps(); 4];
            for c in 0..C {
                let qv = _mm256_loadu_ps(qp.add(8 * c));
                for (r, a) in a.iter_mut().enumerate() {
                    *a = _mm256_fmadd_ps(qv, ldh(kp.add((j + r) * stride + 8 * c)), *a);
                }
            }
            let h01 = _mm256_hadd_ps(a[0], a[1]);
            let h23 = _mm256_hadd_ps(a[2], a[3]);
            let h = _mm256_hadd_ps(h01, h23);
            let s4 = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
            _mm_storeu_ps(sc.as_mut_ptr().add(j), _mm_mul_ps(s4, _mm_set1_ps(scale)));
            j += 4;
        }
        while j < n {
            let mut a = _mm256_setzero_ps();
            for c in 0..C {
                a = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(8 * c)), ldh(kp.add(j * stride + 8 * c)), a);
            }
            sc[j] = hsum(a) * scale;
            j += 1;
        }
        softmax(&mut sc[..n]);
        // Eight registers of output at a time.
        let mut c0 = 0;
        while c0 < C {
            let w = (C - c0).min(8);
            let mut acc = [_mm256_setzero_ps(); 8];
            for j in 0..n {
                let s = _mm256_set1_ps(*sc.get_unchecked(j));
                let row = vp.add(j * stride + 8 * c0);
                for (c, acc) in acc.iter_mut().enumerate().take(w) {
                    *acc = _mm256_fmadd_ps(s, ldh(row.add(8 * c)), *acc);
                }
            }
            for (c, acc) in acc.iter().enumerate().take(w) {
                _mm256_storeu_ps(o.as_mut_ptr().add(8 * (c0 + c)), *acc);
            }
            c0 += w;
        }
    }

    /// Converts the first multiple of eight of `n` floats to halves (round to
    /// nearest even); returns how many were done.
    #[target_feature(enable = "avx2,f16c")]
    pub unsafe fn to_f16(dst: *mut u16, src: *const f32, n: usize) -> usize {
        let mut i = 0;
        while i + 8 <= n {
            _mm_storeu_si128(dst.add(i) as *mut __m128i, _mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(_mm256_loadu_ps(src.add(i))));
            i += 8;
        }
        i
    }

    /// `o += w * v` (attention's weighted sum of values).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy(o: &mut [f32], w: f32, v: &[f32]) {
        let n = o.len().min(v.len());
        let wv = _mm256_set1_ps(w);
        let mut i = 0;
        while i + 8 <= n {
            let p = o.as_mut_ptr().add(i);
            _mm256_storeu_ps(p, _mm256_fmadd_ps(wv, _mm256_loadu_ps(v.as_ptr().add(i)), _mm256_loadu_ps(p)));
            i += 8;
        }
        while i < n {
            o[i] += w * v[i];
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn f32_dot(row: &[u8], x: &[f32]) -> f32 {
        let n = x.len().min(row.len() / 4);
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let p = row.as_ptr() as *const f32;
        let mut i = 0;
        while i + 16 <= n {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p.add(i)), _mm256_loadu_ps(x.as_ptr().add(i)), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p.add(i + 8)), _mm256_loadu_ps(x.as_ptr().add(i + 8)), a1);
            i += 16;
        }
        let mut s = hsum(_mm256_add_ps(a0, a1));
        while i < n {
            s += p.add(i).read_unaligned() * x[i];
            i += 1;
        }
        s
    }
}

#[cfg(target_arch = "aarch64")]
pub mod neon {
    //! NEON dot products (every AArch64 CPU has NEON: Apple Silicon, Snapdragon,
    //! Ampere, Graviton). i8 products widen to i16 and pair-add to i32.
    use crate::quant::{Act, GgmlType, QK, QK_K};
    use core::arch::aarch64::*;

    #[inline]
    fn h(b: &[u8], at: usize) -> f32 {
        crate::f16::f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
    }

    pub fn vec_dot(ty: GgmlType, row: &[u8], a: &Act) -> Option<f32> {
        let dot = super::features().dotprod;
        // SAFETY: NEON is part of the AArch64 baseline; SDOT paths run only when the
        // CPU has it; loads stay inside the slices.
        unsafe {
            Some(match ty {
                GgmlType::Q8_0 => q8_0(row, a),
                GgmlType::Q4_0 => q4_0(row, a),
                GgmlType::Q4_K if dot => q4_k_dot(row, a, false),
                GgmlType::Q5_K if dot => q4_k_dot(row, a, true),
                GgmlType::Q6_K if dot => q6_k_dot(row, a),
                GgmlType::Q4_K => q4_k(row, a, false),
                GgmlType::Q5_K => q4_k(row, a, true),
                GgmlType::Q6_K => q6_k(row, a),
                GgmlType::F32 => f32_dot(row, &a.f),
                _ => return None,
            })
        }
    }

    /// Sixteen i8 x i8 products summed into four i32 lanes.
    #[inline(always)]
    unsafe fn dot16(a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
        let p1 = vmull_high_s8(a, b);
        vpaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1))
    }

    #[inline(always)]
    unsafe fn ld(p: *const i8) -> int8x16_t {
        vld1q_s8(p)
    }

    unsafe fn q8_0(row: &[u8], a: &Act) -> f32 {
        let q = &a.q8_0;
        let mut acc = 0f32;
        for (i, b) in row.chunks_exact(34).enumerate() {
            let x = b.as_ptr().add(2) as *const i8;
            let y = q.qs.as_ptr().add(i * QK);
            let s = vaddq_s32(dot16(ld(x), ld(y)), dot16(ld(x.add(16)), ld(y.add(16))));
            acc += h(b, 0) * q.d[i] * vaddvq_s32(s) as f32;
        }
        acc
    }

    unsafe fn q4_0(row: &[u8], a: &Act) -> f32 {
        let q = &a.q8_0;
        let m4 = vdupq_n_u8(0xf);
        let eight = vdupq_n_s8(8);
        let mut acc = 0f32;
        for (i, b) in row.chunks_exact(18).enumerate() {
            let v = vld1q_u8(b.as_ptr().add(2));
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, m4)), eight);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), eight);
            let y = q.qs.as_ptr().add(i * QK);
            let s = vaddq_s32(dot16(lo, ld(y)), dot16(hi, ld(y.add(16))));
            acc += h(b, 0) * q.d[i] * vaddvq_s32(s) as f32;
        }
        acc
    }

    /// SDOT: sixteen i8 x i8 products added into four i32 lanes of `acc`.
    #[inline(always)]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        core::arch::asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) acc, in(vreg) a, in(vreg) b, options(pure, nomem, nostack));
        acc
    }

    /// Q4_K / Q5_K's twelve scale bytes as eight 6-bit scales and eight 6-bit mins,
    /// one byte each (the same values as `scale_min_k4(0..8)`).
    #[inline(always)]
    fn k4_scales(sc: &[u8]) -> (u64, u64) {
        const M1: u32 = 0x3f3f_3f3f;
        const M2: u32 = 0x0f0f_0f0f;
        const M3: u32 = 0x0303_0303;
        let u = |i: usize| u32::from_le_bytes([sc[i], sc[i + 1], sc[i + 2], sc[i + 3]]);
        let (u0, u1, u2) = (u(0), u(4), u(8));
        let s_lo = u0 & M1;
        let s_hi = (u2 & M2) | (((u0 >> 6) & M3) << 4);
        let m_lo = u1 & M1;
        let m_hi = ((u2 >> 4) & M2) | (((u1 >> 6) & M3) << 4);
        (s_lo as u64 | (s_hi as u64) << 32, m_lo as u64 | (m_hi as u64) << 32)
    }

    /// Q4_K, and Q5_K when `five` (its extra high bit per quant from `qh`).
    #[inline(always)]
    unsafe fn q4_k_body<const DOT: bool>(row: &[u8], a: &Act, five: bool) -> f32 {
        let q = &a.q8_k;
        let bb = if five { 176 } else { 144 };
        let m4 = vdupq_n_u8(0xf);
        let one = vdupq_n_u8(1);
        let mut total = 0f32;
        for (i, b) in row.chunks_exact(bb).enumerate() {
            let sc = &b[4..16];
            let qs = b.as_ptr().add(if five { 48 } else { 16 });
            let y = q.qs.as_ptr().add(i * QK_K);
            let bs = &q.sums[i * 16..i * 16 + 16];
            let (scales, mins) = k4_scales(sc);
            // Σ_k min_k · (sum of activation sub-block k): the 16 sixteen-sums pair up.
            let bsp = bs.as_ptr();
            let s01 = vpaddq_s32(vld1q_s32(bsp), vld1q_s32(bsp.add(4)));
            let s23 = vpaddq_s32(vld1q_s32(bsp.add(8)), vld1q_s32(bsp.add(12)));
            let mw = vmovl_u8(vcreate_u8(mins));
            let m_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(mw)));
            let m_hi = vreinterpretq_s32_u32(vmovl_high_u16(mw));
            let summ = vaddvq_s32(vaddq_s32(vmulq_s32(s01, m_lo), vmulq_s32(s23, m_hi)));
            let scb = scales.to_le_bytes();
            let mut acc = vdupq_n_s32(0);
            for j in 0..4 {
                let (s1, s2) = (scb[2 * j], scb[2 * j + 1]);
                let mut d1 = vdupq_n_s32(0);
                let mut d2 = vdupq_n_s32(0);
                for half in 0..2 {
                    let bits = vld1q_u8(qs.add(32 * j + 16 * half));
                    let mut lo = vandq_u8(bits, m4);
                    let mut hi = vshrq_n_u8(bits, 4);
                    if five {
                        let qh = vld1q_u8(b.as_ptr().add(16 + 16 * half));
                        let s0 = vdupq_n_s8(-(2 * j as i8));
                        let s1 = vdupq_n_s8(-(2 * j as i8 + 1));
                        lo = vorrq_u8(lo, vshlq_n_u8(vandq_u8(vshlq_u8(qh, s0), one), 4));
                        hi = vorrq_u8(hi, vshlq_n_u8(vandq_u8(vshlq_u8(qh, s1), one), 4));
                    }
                    let (ylo, yhi) = (ld(y.add(64 * j + 16 * half)), ld(y.add(64 * j + 32 + 16 * half)));
                    if DOT {
                        d1 = sdot(d1, vreinterpretq_s8_u8(lo), ylo);
                        d2 = sdot(d2, vreinterpretq_s8_u8(hi), yhi);
                    } else {
                        d1 = vaddq_s32(d1, dot16(vreinterpretq_s8_u8(lo), ylo));
                        d2 = vaddq_s32(d2, dot16(vreinterpretq_s8_u8(hi), yhi));
                    }
                }
                acc = vmlaq_n_s32(acc, d1, s1 as i32);
                acc = vmlaq_n_s32(acc, d2, s2 as i32);
            }
            total += q.d[i] * (h(b, 0) * vaddvq_s32(acc) as f32 - h(b, 2) * summ as f32);
        }
        total
    }

    unsafe fn q4_k(row: &[u8], a: &Act, five: bool) -> f32 {
        q4_k_body::<false>(row, a, five)
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn q4_k_dot(row: &[u8], a: &Act, five: bool) -> f32 {
        q4_k_body::<true>(row, a, five)
    }

    #[inline(always)]
    unsafe fn q6_k_body<const DOT: bool>(row: &[u8], a: &Act) -> f32 {
        let q = &a.q8_k;
        let m4 = vdupq_n_u8(0xf);
        let m3 = vdupq_n_u8(3);
        let mut total = 0f32;
        for (i, b) in row.chunks_exact(210).enumerate() {
            let y = q.qs.as_ptr().add(i * QK_K);
            let bs = &q.sums[i * 16..i * 16 + 16];
            let sc = &b[192..208];
            // Σ_k scale_k · (sum of activation sub-block k), sixteen lanes at once.
            let s16 = vmovl_s8(vld1_s8(sc.as_ptr() as *const i8));
            let s16h = vmovl_s8(vld1_s8(sc.as_ptr().add(8) as *const i8));
            let bsp = bs.as_ptr();
            let bias = vaddvq_s32(vaddq_s32(
                vaddq_s32(vmulq_s32(vmovl_s16(vget_low_s16(s16)), vld1q_s32(bsp)), vmulq_s32(vmovl_high_s16(s16), vld1q_s32(bsp.add(4)))),
                vaddq_s32(vmulq_s32(vmovl_s16(vget_low_s16(s16h)), vld1q_s32(bsp.add(8))), vmulq_s32(vmovl_high_s16(s16h), vld1q_s32(bsp.add(12)))),
            ));
            let mut acc = vdupq_n_s32(0);
            for n in 0..2 {
                for half in 0..2 {
                    let l1 = vld1q_u8(b.as_ptr().add(64 * n + 16 * half));
                    let l2 = vld1q_u8(b.as_ptr().add(64 * n + 32 + 16 * half));
                    let qh = vld1q_u8(b.as_ptr().add(128 + 32 * n + 16 * half));
                    let hb = |sh: i8| vshlq_n_u8(vandq_u8(vshlq_u8(qh, vdupq_n_s8(-sh)), m3), 4);
                    let qv = [
                        vorrq_u8(vandq_u8(l1, m4), hb(0)),
                        vorrq_u8(vandq_u8(l2, m4), hb(2)),
                        vorrq_u8(vshrq_n_u8(l1, 4), hb(4)),
                        vorrq_u8(vshrq_n_u8(l2, 4), hb(6)),
                    ];
                    for k in 0..4 {
                        // Elements 128n + 32k + 16half .. +16 share one scale.
                        let e = 128 * n + 32 * k + 16 * half;
                        let d = if DOT {
                            sdot(vdupq_n_s32(0), vreinterpretq_s8_u8(qv[k]), ld(y.add(e)))
                        } else {
                            dot16(vreinterpretq_s8_u8(qv[k]), ld(y.add(e)))
                        };
                        acc = vmlaq_n_s32(acc, d, sc[e / 16] as i8 as i32);
                    }
                }
            }
            total += q.d[i] * h(b, 208) * (vaddvq_s32(acc) - 32 * bias) as f32;
        }
        total
    }

    unsafe fn q6_k(row: &[u8], a: &Act) -> f32 {
        q6_k_body::<false>(row, a)
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn q6_k_dot(row: &[u8], a: &Act) -> f32 {
        q6_k_body::<true>(row, a)
    }

    /// `R` weight rows against `N` activations (prompt prefill, and decode with
    /// `N = 1`), SDOT only. Each row's nibbles are unpacked once per block and reused
    /// for every activation; the result is bit-identical to `R * N` [`vec_dot`] calls
    /// (integer sums, same float order).
    pub fn tile<const R: usize, const N: usize>(ty: GgmlType, rows: [&[u8]; R], acts: [&Act; N]) -> Option<[[f32; N]; R]> {
        if !super::features().dotprod {
            return None;
        }
        // SAFETY: SDOT is present (checked above); every load stays inside a row of
        // `ty.block_bytes()`-sized blocks or inside the activation's Q8_K arrays.
        unsafe {
            Some(match ty {
                GgmlType::Q4_K => q4k_tile::<R, N, false>(rows, acts),
                GgmlType::Q5_K => q4k_tile::<R, N, true>(rows, acts),
                GgmlType::Q6_K => q6k_tile::<R, N>(rows, acts),
                _ => return None,
            })
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn q4k_tile<const R: usize, const N: usize, const FIVE: bool>(rows: [&[u8]; R], acts: [&Act; N]) -> [[f32; N]; R] {
        let bb = if FIVE { 176 } else { 144 };
        let nb = rows[0].len() / bb;
        let m4 = vdupq_n_u8(0xf);
        let one = vdupq_n_u8(1);
        let zero = vdupq_n_s32(0);
        let mut out = [[0f32; N]; R];
        for i in 0..nb {
            let mut sc = [[0u8; 8]; R];
            let mut mn = [(zero, zero); R];
            let mut dw = [0f32; R];
            let mut dm = [0f32; R];
            for r in 0..R {
                let b = rows[r].get_unchecked(i * bb..(i + 1) * bb);
                dw[r] = h(b, 0);
                dm[r] = h(b, 2);
                let (s8, m8) = k4_scales(&b[4..16]);
                sc[r] = s8.to_le_bytes();
                let mw = vmovl_u8(vcreate_u8(m8));
                mn[r] = (vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(mw))), vreinterpretq_s32_u32(vmovl_high_u16(mw)));
            }
            let mut acc = [[zero; N]; R];
            for j in 0..4 {
                let mut w = [[vdupq_n_s8(0); 4]; R];
                for r in 0..R {
                    let b = rows[r].as_ptr().add(i * bb);
                    let qs = b.add(if FIVE { 48 } else { 16 });
                    for half in 0..2 {
                        let bits = vld1q_u8(qs.add(32 * j + 16 * half));
                        let mut lo = vandq_u8(bits, m4);
                        let mut hi = vshrq_n_u8(bits, 4);
                        if FIVE {
                            let qh = vld1q_u8(b.add(16 + 16 * half));
                            let s0 = vdupq_n_s8(-(2 * j as i8));
                            let s1 = vdupq_n_s8(-(2 * j as i8 + 1));
                            lo = vorrq_u8(lo, vshlq_n_u8(vandq_u8(vshlq_u8(qh, s0), one), 4));
                            hi = vorrq_u8(hi, vshlq_n_u8(vandq_u8(vshlq_u8(qh, s1), one), 4));
                        }
                        w[r][half] = vreinterpretq_s8_u8(lo);
                        w[r][2 + half] = vreinterpretq_s8_u8(hi);
                    }
                }
                for n in 0..N {
                    let y = acts[n].q8_k.qs.as_ptr().add(i * QK_K + 64 * j);
                    let (y0, y1, y2, y3) = (ld(y), ld(y.add(16)), ld(y.add(32)), ld(y.add(48)));
                    for r in 0..R {
                        let d1 = sdot(sdot(zero, w[r][0], y0), w[r][1], y1);
                        let d2 = sdot(sdot(zero, w[r][2], y2), w[r][3], y3);
                        acc[r][n] = vmlaq_n_s32(vmlaq_n_s32(acc[r][n], d1, sc[r][2 * j] as i32), d2, sc[r][2 * j + 1] as i32);
                    }
                }
            }
            for n in 0..N {
                let q = &acts[n].q8_k;
                let bsp = q.sums.as_ptr().add(i * 16);
                let s01 = vpaddq_s32(vld1q_s32(bsp), vld1q_s32(bsp.add(4)));
                let s23 = vpaddq_s32(vld1q_s32(bsp.add(8)), vld1q_s32(bsp.add(12)));
                for r in 0..R {
                    let summ = vaddvq_s32(vaddq_s32(vmulq_s32(s01, mn[r].0), vmulq_s32(s23, mn[r].1)));
                    out[r][n] += q.d[i] * (dw[r] * vaddvq_s32(acc[r][n]) as f32 - dm[r] * summ as f32);
                }
            }
        }
        out
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn q6k_tile<const R: usize, const N: usize>(rows: [&[u8]; R], acts: [&Act; N]) -> [[f32; N]; R] {
        let nb = rows[0].len() / 210;
        let m4 = vdupq_n_u8(0xf);
        let m3 = vdupq_n_u8(3);
        let zero = vdupq_n_s32(0);
        let mut out = [[0f32; N]; R];
        for i in 0..nb {
            let mut acc = [[zero; N]; R];
            for n6 in 0..2 {
                for half in 0..2 {
                    let mut qv = [[vdupq_n_s8(0); 4]; R];
                    for r in 0..R {
                        let b = rows[r].as_ptr().add(i * 210);
                        let l1 = vld1q_u8(b.add(64 * n6 + 16 * half));
                        let l2 = vld1q_u8(b.add(64 * n6 + 32 + 16 * half));
                        let qh = vld1q_u8(b.add(128 + 32 * n6 + 16 * half));
                        let hb = |sh: i8| vshlq_n_u8(vandq_u8(vshlq_u8(qh, vdupq_n_s8(-sh)), m3), 4);
                        qv[r] = [
                            vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4), hb(0))),
                            vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l2, m4), hb(2))),
                            vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), hb(4))),
                            vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l2, 4), hb(6))),
                        ];
                    }
                    for n in 0..N {
                        let y = acts[n].q8_k.qs.as_ptr().add(i * QK_K);
                        for k in 0..4 {
                            let e = 128 * n6 + 32 * k + 16 * half;
                            let yk = ld(y.add(e));
                            for r in 0..R {
                                let s = *rows[r].get_unchecked(i * 210 + 192 + e / 16) as i8 as i32;
                                acc[r][n] = vmlaq_n_s32(acc[r][n], sdot(zero, qv[r][k], yk), s);
                            }
                        }
                    }
                }
            }
            for n in 0..N {
                let q = &acts[n].q8_k;
                let bs = &q.sums[i * 16..i * 16 + 16];
                for r in 0..R {
                    let b = &rows[r][i * 210..(i + 1) * 210];
                    let mut bias = 0i32;
                    for k in 0..16 {
                        bias += b[192 + k] as i8 as i32 * bs[k];
                    }
                    out[r][n] += q.d[i] * h(b, 208) * (vaddvq_s32(acc[r][n]) - 32 * bias) as f32;
                }
            }
        }
        out
    }

    /// Four cached halves as f32 (`fcvtl`; half conversion is baseline on AArch64).
    #[inline(always)]
    pub unsafe fn ldh(p: *const u16) -> float32x4_t {
        let raw = vld1_u16(p);
        let out: float32x4_t;
        core::arch::asm!("fcvtl {0:v}.4s, {1:v}.4h", out(vreg) out, in(vreg) raw, options(pure, nomem, nostack));
        out
    }

    /// Four f32 to halves, round to nearest even (`fcvtn`).
    #[inline(always)]
    pub unsafe fn sth(p: *mut u16, x: float32x4_t) {
        let out: uint16x4_t;
        core::arch::asm!("fcvtn {0:v}.4h, {1:v}.4s", out(vreg) out, in(vreg) x, options(pure, nomem, nostack));
        vst1_u16(p, out);
    }

    /// One attention head (see [`crate::ops::attend`]) for `hd = 4 * C`: scores four
    /// keys per pass, softmax, then the weighted sum of values held in registers.
    ///
    /// # Safety
    /// The caller's asserts bound every access (`ops::attend`).
    pub unsafe fn attend<const C: usize>(q: &[f32], k: &[u16], v: &[u16], stride: usize, n: usize, scale: f32, sc: &mut [f32], o: &mut [f32]) {
        let (qp, kp, vp) = (q.as_ptr(), k.as_ptr(), v.as_ptr());
        let mut j = 0;
        while j + 4 <= n {
            let mut a = [vdupq_n_f32(0.0); 4];
            for c in 0..C {
                let qv = vld1q_f32(qp.add(4 * c));
                for (r, a) in a.iter_mut().enumerate() {
                    *a = vfmaq_f32(*a, qv, ldh(kp.add((j + r) * stride + 4 * c)));
                }
            }
            for (r, a) in a.iter().enumerate() {
                *sc.get_unchecked_mut(j + r) = vaddvq_f32(*a) * scale;
            }
            j += 4;
        }
        while j < n {
            let mut a = vdupq_n_f32(0.0);
            for c in 0..C {
                a = vfmaq_f32(a, vld1q_f32(qp.add(4 * c)), ldh(kp.add(j * stride + 4 * c)));
            }
            *sc.get_unchecked_mut(j) = vaddvq_f32(a) * scale;
            j += 1;
        }
        crate::ops::softmax(&mut sc[..n]);
        let mut c0 = 0;
        while c0 < C {
            let w = (C - c0).min(16);
            let mut acc = [vdupq_n_f32(0.0); 16];
            for j in 0..n {
                let s = *sc.get_unchecked(j);
                let row = vp.add(j * stride + 4 * c0);
                for (c, acc) in acc.iter_mut().enumerate().take(w) {
                    *acc = vfmaq_n_f32(*acc, ldh(row.add(4 * c)), s);
                }
            }
            for (c, acc) in acc.iter().enumerate().take(w) {
                vst1q_f32(o.as_mut_ptr().add(4 * (c0 + c)), *acc);
            }
            c0 += w;
        }
    }

    /// Four `ops::exp` at once (same Cephes constants and underflow/overflow clamps).
    #[inline(always)]
    unsafe fn exp4(x: float32x4_t) -> float32x4_t {
        let lo = vdupq_n_f32(-87.3);
        let hi = vdupq_n_f32(88.7);
        let under = vcltq_f32(x, lo);
        let over = vcgtq_f32(x, hi);
        let xc = vminq_f32(vmaxq_f32(x, lo), hi);
        let n = vrndmq_f32(vfmaq_f32(vdupq_n_f32(0.5), xc, vdupq_n_f32(core::f32::consts::LOG2_E)));
        let r = vfmsq_f32(xc, n, vdupq_n_f32(0.693_359_4));
        let r = vfmsq_f32(r, n, vdupq_n_f32(-2.121_944_4e-4));
        let z = vmulq_f32(r, r);
        let mut p = vdupq_n_f32(1.987_569_1e-4);
        for c in [1.398_199_9e-3f32, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
            p = vfmaq_f32(vdupq_n_f32(c), p, r);
        }
        let p = vaddq_f32(vfmaq_f32(r, p, z), vdupq_n_f32(1.0));
        let e = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)));
        let res = vmulq_f32(p, vreinterpretq_f32_s32(e));
        let res = vbslq_f32(under, vdupq_n_f32(0.0), res);
        vbslq_f32(over, vdupq_n_f32(f32::INFINITY), res)
    }

    /// `a[i] = silu(a[i]) * b[i]` with 2x unrolled NEON `exp4`.
    pub unsafe fn silu_mul(a: &mut [f32], b: &[f32]) {
        let n = a.len().min(b.len());
        let one = vdupq_n_f32(1.0);
        let ap = a.as_mut_ptr();
        let bp = b.as_ptr();
        let mut i = 0;
        while i + 8 <= n {
            let x0 = vld1q_f32(ap.add(i));
            let x1 = vld1q_f32(ap.add(i + 4));
            let s0 = vdivq_f32(x0, vaddq_f32(one, exp4(vnegq_f32(x0))));
            let s1 = vdivq_f32(x1, vaddq_f32(one, exp4(vnegq_f32(x1))));
            vst1q_f32(ap.add(i), vmulq_f32(s0, vld1q_f32(bp.add(i))));
            vst1q_f32(ap.add(i + 4), vmulq_f32(s1, vld1q_f32(bp.add(i + 4))));
            i += 8;
        }
        while i + 4 <= n {
            let x = vld1q_f32(ap.add(i));
            let s = vdivq_f32(x, vaddq_f32(one, exp4(vnegq_f32(x))));
            vst1q_f32(ap.add(i), vmulq_f32(s, vld1q_f32(bp.add(i))));
            i += 4;
        }
        while i < n {
            *ap.add(i) = crate::ops::silu(*ap.add(i)) * *bp.add(i);
            i += 1;
        }
    }

    /// In-place softmax with NEON max reduction, 2x unrolled `exp4`, and scaled store.
    pub unsafe fn softmax(x: &mut [f32]) {
        let n = x.len();
        if n == 0 {
            return;
        }
        let xp = x.as_mut_ptr();
        let mut m0 = vdupq_n_f32(f32::NEG_INFINITY);
        let mut m1 = m0;
        let mut i = 0;
        while i + 8 <= n {
            m0 = vmaxq_f32(m0, vld1q_f32(xp.add(i)));
            m1 = vmaxq_f32(m1, vld1q_f32(xp.add(i + 4)));
            i += 8;
        }
        let mut max = vmaxvq_f32(vmaxq_f32(m0, m1));
        while i < n {
            max = max.max(*xp.add(i));
            i += 1;
        }
        let mv = vdupq_n_f32(max);
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = acc0;
        i = 0;
        while i + 8 <= n {
            let e0 = exp4(vsubq_f32(vld1q_f32(xp.add(i)), mv));
            let e1 = exp4(vsubq_f32(vld1q_f32(xp.add(i + 4)), mv));
            vst1q_f32(xp.add(i), e0);
            vst1q_f32(xp.add(i + 4), e1);
            acc0 = vaddq_f32(acc0, e0);
            acc1 = vaddq_f32(acc1, e1);
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            let e = crate::ops::exp(*xp.add(i) - max);
            *xp.add(i) = e;
            sum += e;
            i += 1;
        }
        let inv_s = 1.0 / sum;
        let inv = vdupq_n_f32(inv_s);
        i = 0;
        while i + 8 <= n {
            vst1q_f32(xp.add(i), vmulq_f32(vld1q_f32(xp.add(i)), inv));
            vst1q_f32(xp.add(i + 4), vmulq_f32(vld1q_f32(xp.add(i + 4)), inv));
            i += 8;
        }
        while i < n {
            *xp.add(i) *= inv_s;
            i += 1;
        }
    }

    /// Rounds four floats with half away from zero, matching `quant::round`.
    #[inline(always)]
    unsafe fn round_away4(v: float32x4_t) -> int32x4_t {
        let half = vreinterpretq_u32_f32(vdupq_n_f32(0.5));
        let sign = vdupq_n_u32(0x8000_0000);
        let h = vreinterpretq_f32_u32(vorrq_u32(half, vandq_u32(vreinterpretq_u32_f32(v), sign)));
        vcvtq_s32_f32(vaddq_f32(v, h))
    }

    /// Bit-exact NEON Q8_K quantiser for one 256-element block (matches scalar and AVX-512).
    ///
    /// # Safety
    /// `x` has 256 elements, `qs` 256, `sums` 16.
    pub unsafe fn quantize_q8_k_block(x: &[f32], qs: &mut [i8], sums: &mut [i32]) -> f32 {
        let p = x.as_ptr();
        let mut am0 = vdupq_n_f32(0.0);
        let mut am1 = am0;
        let mut i = 0;
        while i < QK_K {
            am0 = vmaxq_f32(am0, vabsq_f32(vld1q_f32(p.add(i))));
            am1 = vmaxq_f32(am1, vabsq_f32(vld1q_f32(p.add(i + 4))));
            i += 8;
        }
        let amax = vmaxvq_f32(vmaxq_f32(am0, am1));
        if amax == 0.0 {
            qs[..QK_K].fill(0);
            sums[..16].fill(0);
            return 0.0;
        }
        let max = *x.iter().find(|v| v.abs() == amax).unwrap_or(&amax);
        let iscale = -127.0 / max;
        let is = vdupq_n_f32(iscale);
        let cap = vdupq_n_s32(127);
        let qp = qs.as_mut_ptr();
        for g in 0..16 {
            let base = g * 16;
            let q0 = vminq_s32(round_away4(vmulq_f32(is, vld1q_f32(p.add(base)))), cap);
            let q1 = vminq_s32(round_away4(vmulq_f32(is, vld1q_f32(p.add(base + 4)))), cap);
            let q2 = vminq_s32(round_away4(vmulq_f32(is, vld1q_f32(p.add(base + 8)))), cap);
            let q3 = vminq_s32(round_away4(vmulq_f32(is, vld1q_f32(p.add(base + 12)))), cap);
            let s01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            let s23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            vst1q_s8(qp.add(base), vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
            sums[g] = vaddvq_s32(vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3)));
        }
        1.0 / iscale
    }

    /// Bit-exact NEON Q8_0 quantiser for one 32-element block (matches scalar `quantize_q8_0`).
    ///
    /// # Safety
    /// `x` has 32 elements, `qs` 32.
    pub unsafe fn quantize_q8_0_block(x: &[f32], qs: &mut [i8]) -> (f32, i32) {
        let p = x.as_ptr();
        let mut am0 = vdupq_n_f32(0.0);
        let mut am1 = am0;
        let mut i = 0;
        while i < QK {
            am0 = vmaxq_f32(am0, vabsq_f32(vld1q_f32(p.add(i))));
            am1 = vmaxq_f32(am1, vabsq_f32(vld1q_f32(p.add(i + 4))));
            i += 8;
        }
        let amax = vmaxvq_f32(vmaxq_f32(am0, am1));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let idv = vdupq_n_f32(id);
        let qp = qs.as_mut_ptr();
        let mut s_acc = vdupq_n_s32(0);
        for half in 0..2 {
            let base = half * 16;
            let q0 = round_away4(vmulq_f32(vld1q_f32(p.add(base)), idv));
            let q1 = round_away4(vmulq_f32(vld1q_f32(p.add(base + 4)), idv));
            let q2 = round_away4(vmulq_f32(vld1q_f32(p.add(base + 8)), idv));
            let q3 = round_away4(vmulq_f32(vld1q_f32(p.add(base + 12)), idv));
            let s01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            let s23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            vst1q_s8(qp.add(base), vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
            s_acc = vaddq_s32(s_acc, vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3)));
        }
        (crate::f16::f16_to_f32(crate::f16::f32_to_f16(d)), vaddvq_s32(s_acc))
    }

    unsafe fn f32_dot(row: &[u8], x: &[f32]) -> f32 {
        let n = x.len().min(row.len() / 4);
        let p = row.as_ptr() as *const f32;
        let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0;
        while i + 8 <= n {
            a0 = vfmaq_f32(a0, vld1q_f32(p.add(i)), vld1q_f32(x.as_ptr().add(i)));
            a1 = vfmaq_f32(a1, vld1q_f32(p.add(i + 4)), vld1q_f32(x.as_ptr().add(i + 4)));
            i += 8;
        }
        let mut s = vaddvq_f32(vaddq_f32(a0, a1));
        while i < n {
            s += p.add(i).read_unaligned() * x[i];
            i += 1;
        }
        s
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub mod avx2 {
    use crate::quant::{Act, GgmlType};
    pub unsafe fn vec_dot(_: GgmlType, _: &[u8], _: &Act) -> Option<f32> {
        None
    }
    pub unsafe fn f16_dot(_: &[u8], _: &[f32]) -> f32 {
        unreachable!()
    }
}
