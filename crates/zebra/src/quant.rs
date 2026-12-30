// SPDX-License-Identifier: GPL-3.0-only
//! The ggml block formats, read from their on-disk bytes.
//!
//! The layouts follow ggml's `block_*` structs (ggml is MIT; this is our own code, checked
//! against gguf-py's numpy dequantisers in tests). Dot products work the way ggml's do:
//! the activation vector is quantised once per matrix-vector product (Q8_0 for the
//! 32-element formats, Q8_K for the 256-element K formats), then each weight row is an
//! integer dot product with one float multiply per block. Formats without an integer
//! path (Q2_K, Q3_K, Q5_0, Q5_1, F16, BF16, F32) dequantise a block at a time against
//! the float activation instead.

use crate::cpu;
use crate::f16::{bf16_to_f32, f16_to_f32, f32_to_f16};
use alloc::vec;
use alloc::vec::Vec;

pub const QK: usize = 32;
pub const QK_K: usize = 256;

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    /// Ternary (BitNet b1.58 style): weights in {-1, 0, 1}, five per byte in base 3.
    TQ1_0,
    /// Ternary, two bits per weight: decodes faster than TQ1_0.
    TQ2_0,
    /// Affine 4-bit in groups of 64 (MLX's 4-bit layout, 4.5 bits a weight): a half
    /// scale, a half bias, then 64 nibbles; a weight is `scale * q + bias`. Not a
    /// ggml type: `zebra import` writes it (private type id [`A4_64_ID`]).
    A4_64,
    /// Affine at any width MLX writes (see [`Affine`]): what a mixed-bit MLX model
    /// (Fnords' output) holds wherever a matrix is not 4 bits in groups of 64 with
    /// half scales. Not a ggml type: `zebra import` writes it.
    Affine(Affine),
}

/// The GGUF tensor type id Zebra uses for [`GgmlType::A4_64`].
pub const A4_64_ID: u32 = 0x5A34;

/// How an affine block stores its scale and its bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    F16,
    BF16,
    F32,
}

/// MLX's affine quantisation in general: `group` weights share a scale and a bias
/// (stored as the model stored them, so nothing is rounded on import), and each
/// weight is `scale * q + bias` with `q` a `bits`-bit unsigned number. A block is
/// the scale, the bias, then the `q` as one little-endian bit stream (weight `i` at
/// bits `bits * i`), which is how MLX packs them at every width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Affine {
    /// 2, 3, 4, 5, 6 or 8.
    pub bits: u8,
    /// 32, 64 or 128.
    pub group: u8,
    pub head: Head,
}

impl Affine {
    /// `None` for a width, group or header MLX does not write.
    pub fn new(bits: usize, group: usize, head: Head) -> Option<Affine> {
        (matches!(bits, 2..=6 | 8) && matches!(group, 32 | 64 | 128)).then_some(Affine { bits: bits as u8, group: group as u8, head })
    }
    /// The private GGUF tensor type id: `0x5A` in the top byte, then the header
    /// kind, the group size and the bits, a byte each.
    pub fn id(self) -> u32 {
        0x5A00_0000 | (self.head as u32) << 16 | (self.group as u32) << 8 | self.bits as u32
    }
    fn from_id(v: u32) -> Option<Affine> {
        if v >> 24 != 0x5A {
            return None;
        }
        let head = match (v >> 16) & 0xff {
            0 => Head::F16,
            1 => Head::BF16,
            2 => Head::F32,
            _ => return None,
        };
        Affine::new((v & 0xff) as usize, ((v >> 8) & 0xff) as usize, head)
    }
    /// Bytes of scale and bias at the start of a block.
    pub fn head_bytes(self) -> usize {
        if self.head == Head::F32 { 8 } else { 4 }
    }
    pub fn block_bytes(self) -> usize {
        self.head_bytes() + self.group as usize * self.bits as usize / 8
    }
    /// A block's scale and bias.
    #[inline]
    pub fn scale_bias(self, b: &[u8]) -> (f32, f32) {
        let half = |at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
        match self.head {
            Head::F16 => (f16_to_f32(half(0)), f16_to_f32(half(2))),
            Head::BF16 => (bf16_to_f32(half(0)), bf16_to_f32(half(2))),
            Head::F32 => (f32::from_le_bytes([b[0], b[1], b[2], b[3]]), f32::from_le_bytes([b[4], b[5], b[6], b[7]])),
        }
    }
    /// Weight `e` of a block as stored (`0..2^bits`); `qs` is the block past its header.
    #[inline]
    pub fn q(self, qs: &[u8], e: usize) -> u32 {
        let at = e * self.bits as usize;
        let (byte, shift) = (at / 8, at % 8);
        let lo = qs[byte] as u32;
        // A weight spans at most two bytes (8 bits at any shift below 8).
        let hi = if shift + self.bits as usize > 8 { qs[byte + 1] as u32 } else { 0 };
        ((lo | hi << 8) >> shift) & ((1 << self.bits) - 1)
    }
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Option<GgmlType> {
        use GgmlType::*;
        Some(match v {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            3 => Q4_1,
            6 => Q5_0,
            7 => Q5_1,
            8 => Q8_0,
            10 => Q2_K,
            11 => Q3_K,
            12 => Q4_K,
            13 => Q5_K,
            14 => Q6_K,
            30 => BF16,
            34 => TQ1_0,
            35 => TQ2_0,
            A4_64_ID => A4_64,
            other => return self::Affine::from_id(other).map(GgmlType::Affine),
        })
    }
    pub fn block_elems(self) -> usize {
        use GgmlType::*;
        match self {
            F32 | F16 | BF16 => 1,
            Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 => QK,
            A4_64 => 64,
            Affine(a) => a.group as usize,
            Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | TQ1_0 | TQ2_0 => QK_K,
        }
    }
    pub fn block_bytes(self) -> usize {
        use GgmlType::*;
        match self {
            F32 => 4,
            F16 | BF16 => 2,
            Q4_0 => 18,
            Q4_1 => 20,
            Q5_0 => 22,
            Q5_1 => 24,
            Q8_0 => 34,
            Q2_K => 84,
            Q3_K => 110,
            Q4_K => 144,
            Q5_K => 176,
            Q6_K => 210,
            TQ1_0 => 54,
            TQ2_0 => 66,
            A4_64 => 36,
            Affine(a) => a.block_bytes(),
        }
    }
    pub fn row_bytes(self, n: usize) -> usize {
        n / self.block_elems() * self.block_bytes()
    }
    /// Which activation form this type's dot product wants.
    pub fn act(self) -> ActKind {
        use GgmlType::*;
        match self {
            Q4_0 | Q4_1 | Q8_0 => ActKind::Q8_0,
            Q4_K | Q5_K | Q6_K | TQ1_0 | TQ2_0 => ActKind::Q8_K,
            _ => ActKind::F32,
        }
    }
}

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActKind {
    F32,
    Q8_0,
    Q8_K,
}

#[inline]
fn h(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// Q4_K and Q5_K pack eight 6-bit scales and eight 6-bit mins in 12 bytes.
#[inline]
pub fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Q3_K's sixteen 6-bit scales, biased by 32.
fn q3k_scales(s: &[u8]) -> [i8; 16] {
    let mut out = [0i8; 16];
    for i in 0..16 {
        let lo = if i < 8 { s[i] & 0xf } else { s[i - 8] >> 4 };
        let hi = (s[8 + (i % 4)] >> (2 * (i / 4))) & 3;
        out[i] = ((lo | (hi << 4)) as i8).wrapping_sub(32);
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dequant_a4_64_neon(b: &[u8], y: &mut [f32]) {
    use core::arch::aarch64::*;
    debug_assert!(b.len() >= 36 && y.len() >= 64);
    let vs = vdupq_n_f32(h(b, 0));
    let vb = vdupq_n_f32(h(b, 2));
    let mask = vdupq_n_u8(0x0f);
    let bp = b.as_ptr().add(4);
    let yp = y.as_mut_ptr();
    for half in 0..2 {
        // 16 bytes -> 32 nibbles: byte i holds element 2*i (lo) and 2*i+1 (hi).
        let raw = vld1q_u8(bp.add(half * 16));
        let lo = vandq_u8(raw, mask);
        let hi = vshrq_n_u8::<4>(raw);
        let q0 = vzip1q_u8(lo, hi); // elems 0..16
        let q1 = vzip2q_u8(lo, hi); // elems 16..32
        let base = yp.add(half * 32);
        for (off, q) in [(0usize, q0), (16usize, q1)] {
            let u16_lo = vmovl_u8(vget_low_u8(q));
            let u16_hi = vmovl_high_u8(q);
            let f0 = vaddq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_lo))), vs), vb);
            let f1 = vaddq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(u16_lo)), vs), vb);
            let f2 = vaddq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_hi))), vs), vb);
            let f3 = vaddq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(u16_hi)), vs), vb);
            vst1q_f32(base.add(off), f0);
            vst1q_f32(base.add(off + 4), f1);
            vst1q_f32(base.add(off + 8), f2);
            vst1q_f32(base.add(off + 12), f3);
        }
    }
}

/// Dequantises one block of `ty` (its `block_bytes()` bytes) into `y` (`block_elems()`).
pub fn dequant_block(ty: GgmlType, b: &[u8], y: &mut [f32]) {
    use GgmlType::*;
    match ty {
        F32 => y[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        F16 => y[0] = h(b, 0),
        BF16 => y[0] = bf16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        Q4_0 => {
            let d = h(b, 0);
            for j in 0..16 {
                y[j] = ((b[2 + j] & 0xf) as i32 - 8) as f32 * d;
                y[j + 16] = ((b[2 + j] >> 4) as i32 - 8) as f32 * d;
            }
        }
        Q4_1 => {
            let (d, m) = (h(b, 0), h(b, 2));
            for j in 0..16 {
                y[j] = (b[4 + j] & 0xf) as f32 * d + m;
                y[j + 16] = (b[4 + j] >> 4) as f32 * d + m;
            }
        }
        Q5_0 | Q5_1 => {
            let (d, m, at) = if ty == Q5_0 { (h(b, 0), 0.0, 2) } else { (h(b, 0), h(b, 2), 4) };
            let qh = u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
            let qs = &b[at + 4..];
            let bias = if ty == Q5_0 { 16 } else { 0 };
            for j in 0..16 {
                let h0 = ((qh >> j) << 4) & 0x10;
                let h1 = (qh >> (j + 12)) & 0x10;
                y[j] = (((qs[j] & 0xf) as u32 | h0) as i32 - bias) as f32 * d + m;
                y[j + 16] = (((qs[j] >> 4) as u32 | h1) as i32 - bias) as f32 * d + m;
            }
        }
        Q8_0 => {
            let d = h(b, 0);
            for j in 0..32 {
                y[j] = b[2 + j] as i8 as f32 * d;
            }
        }
        TQ1_0 => {
            let d = h(b, 52);
            for (e, y) in y.iter_mut().enumerate().take(QK_K) {
                *y = (tq1_trit(b, e) as i32 - 1) as f32 * d;
            }
        }
        A4_64 => {
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: NEON is mandatory on AArch64; `b` holds 36 bytes (4B header +
                // 32B nibbles) and `y` holds 64 f32 elements (asserted by callers).
                unsafe {
                    dequant_a4_64_neon(b, y);
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let (scale, bias) = (h(b, 0), h(b, 2));
                for (e, y) in y.iter_mut().enumerate().take(64) {
                    *y = scale * ((b[4 + e / 2] >> (4 * (e & 1))) & 0xf) as f32 + bias;
                }
            }
        }
        Affine(a) => {
            let (scale, bias) = a.scale_bias(b);
            let qs = &b[a.head_bytes()..];
            for (e, y) in y.iter_mut().enumerate().take(a.group as usize) {
                *y = scale * a.q(qs, e) as f32 + bias;
            }
        }
        TQ2_0 => {
            let d = h(b, 64);
            for (e, y) in y.iter_mut().enumerate().take(QK_K) {
                *y = (tq2_q(b, e) as i32 - 1) as f32 * d;
            }
        }
        Q2_K => {
            let (sc, qs) = (&b[0..16], &b[16..80]);
            let (d, dmin) = (h(b, 80), h(b, 82));
            let mut o = 0;
            for n in 0..2 {
                let q = &qs[32 * n..];
                for j in 0..4 {
                    let shift = 2 * j;
                    for half in 0..2 {
                        let s = sc[8 * n + 2 * j + half];
                        let (dl, ml) = (d * (s & 0xf) as f32, dmin * (s >> 4) as f32);
                        for l in 0..16 {
                            y[o] = dl * ((q[16 * half + l] >> shift) & 3) as f32 - ml;
                            o += 1;
                        }
                    }
                }
            }
        }
        Q3_K => {
            let (hm, qs) = (&b[0..32], &b[32..96]);
            let sc = q3k_scales(&b[96..108]);
            let d = h(b, 108);
            let mut o = 0;
            for n in 0..2 {
                let q = &qs[32 * n..];
                for j in 0..4 {
                    let shift = 2 * j;
                    let m = 1u8 << (4 * n + j);
                    for half in 0..2 {
                        let dl = d * sc[8 * n + 2 * j + half] as f32;
                        for l in 0..16 {
                            let i = 16 * half + l;
                            let lo = ((q[i] >> shift) & 3) as i32;
                            let hb = if hm[i] & m != 0 { 0 } else { 4 };
                            y[o] = dl * (lo - hb) as f32;
                            o += 1;
                        }
                    }
                }
            }
        }
        Q4_K | Q5_K => {
            let (d, dmin) = (h(b, 0), h(b, 2));
            let sc = &b[4..16];
            let (qh, ql) = if ty == Q5_K { (&b[16..48], &b[48..176]) } else { (&b[0..0], &b[16..144]) };
            for j in 0..4 {
                let (s1, m1) = scale_min_k4(2 * j, sc);
                let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                let (d1, m1, d2, m2) = (d * s1 as f32, dmin * m1 as f32, d * s2 as f32, dmin * m2 as f32);
                let q = &ql[32 * j..];
                for l in 0..32 {
                    let (mut lo, mut hi) = ((q[l] & 0xf) as u32, (q[l] >> 4) as u32);
                    if ty == Q5_K {
                        lo |= (((qh[l] >> (2 * j)) & 1) as u32) << 4;
                        hi |= (((qh[l] >> (2 * j + 1)) & 1) as u32) << 4;
                    }
                    y[64 * j + l] = d1 * lo as f32 - m1;
                    y[64 * j + 32 + l] = d2 * hi as f32 - m2;
                }
            }
        }
        Q6_K => {
            let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
            let d = h(b, 208);
            for n in 0..2 {
                let (ql, qh, sc) = (&ql[64 * n..], &qh[32 * n..], &sc[8 * n..]);
                let y = &mut y[128 * n..];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                    y[l] = d * sc[is] as i8 as f32 * q1 as f32;
                    y[l + 32] = d * sc[is + 2] as i8 as f32 * q2 as f32;
                    y[l + 64] = d * sc[is + 4] as i8 as f32 * q3 as f32;
                    y[l + 96] = d * sc[is + 6] as i8 as f32 * q4 as f32;
                }
            }
        }
    }
}

/// Dequantises a whole row (`y.len()` elements) of `ty`.
pub fn dequant_row(ty: GgmlType, src: &[u8], y: &mut [f32]) {
    let (be, bb) = (ty.block_elems(), ty.block_bytes());
    match ty {
        GgmlType::F32 => {
            for (o, c) in y.iter_mut().zip(src.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        _ => {
            for (i, out) in y.chunks_exact_mut(be).enumerate() {
                dequant_block(ty, &src[i * bb..(i + 1) * bb], out);
            }
        }
    }
}

/// An activation vector quantised for the integer dot products.
#[derive(Default, Clone)]
pub struct Q8 {
    /// One scale per block (32 for Q8_0, 256 for Q8_K).
    pub d: Vec<f32>,
    pub qs: Vec<i8>,
    /// Q8_0: sum of each block's 32 quants. Q8_K: sum of each 16 quants.
    pub sums: Vec<i32>,
}

/// ggml's roundf: halves away from zero.
#[inline]
fn round(x: f32) -> i32 {
    if x >= 0.0 { (x + 0.5) as i32 } else { (x - 0.5) as i32 }
}

/// Q8_0 as ggml's `quantize_row_q8_0_ref`, with the scale rounded to f16 as stored.
pub fn quantize_q8_0(x: &[f32], out: &mut Q8) {
    let nb = x.len() / QK;
    out.d.clear();
    out.qs.clear();
    out.sums.clear();
    #[cfg(target_arch = "aarch64")]
    if crate::cpu::features().neon && !crate::cpu::exact() {
        out.qs.resize(nb * QK, 0);
        out.d.reserve(nb);
        out.sums.reserve(nb);
        for (i, blk) in x.chunks_exact(QK).take(nb).enumerate() {
            // SAFETY: NEON checked; each slice is one whole 32-element block.
            let (d, s) = unsafe { crate::cpu::neon::quantize_q8_0_block(blk, &mut out.qs[i * QK..(i + 1) * QK]) };
            out.d.push(d);
            out.sums.push(s);
        }
        return;
    }
    for blk in x.chunks_exact(QK).take(nb) {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut s = 0;
        for v in blk {
            let q = round(v * id) as i8;
            s += q as i32;
            out.qs.push(q);
        }
        out.d.push(f16_to_f32(f32_to_f16(d)));
        out.sums.push(s);
    }
}

/// Q8_K as ggml's `quantize_row_q8_K_ref`.
pub fn quantize_q8_k(x: &[f32], out: &mut Q8) {
    out.d.clear();
    out.qs.clear();
    out.sums.clear();
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::features().avx512 && !crate::cpu::exact() {
        let nb = x.len() / QK_K;
        out.qs.resize(nb * QK_K, 0);
        out.sums.resize(nb * 16, 0);
        for (i, blk) in x.chunks_exact(QK_K).enumerate() {
            // SAFETY: AVX-512 checked; each slice is one whole block.
            let d = unsafe { crate::cpu::avx512::quantize_q8_k_block(blk, &mut out.qs[i * QK_K..(i + 1) * QK_K], &mut out.sums[i * 16..(i + 1) * 16]) };
            out.d.push(d);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::cpu::features().neon && !crate::cpu::exact() {
        let nb = x.len() / QK_K;
        out.qs.resize(nb * QK_K, 0);
        out.sums.resize(nb * 16, 0);
        out.d.reserve(nb);
        for (i, blk) in x.chunks_exact(QK_K).enumerate() {
            // SAFETY: NEON checked; each slice is one whole 256-element block.
            let d = unsafe { crate::cpu::neon::quantize_q8_k_block(blk, &mut out.qs[i * QK_K..(i + 1) * QK_K], &mut out.sums[i * 16..(i + 1) * 16]) };
            out.d.push(d);
        }
        return;
    }
    for blk in x.chunks_exact(QK_K) {
        let (mut amax, mut max) = (0f32, 0f32);
        for &v in blk {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        if amax == 0.0 {
            out.d.push(0.0);
            out.qs.extend(core::iter::repeat_n(0i8, QK_K));
            out.sums.extend(core::iter::repeat_n(0, QK_K / 16));
            continue;
        }
        let iscale = -127.0 / max;
        let start = out.qs.len();
        for &v in blk {
            out.qs.push(round(iscale * v).min(127) as i8);
        }
        for c in out.qs[start..].chunks_exact(16) {
            out.sums.push(c.iter().map(|&q| q as i32).sum());
        }
        out.d.push(1.0 / iscale);
    }
}

/// The activation in every form a matrix might want; filled on demand.
pub struct Act {
    pub f: Vec<f32>,
    pub q8_0: Q8,
    pub q8_k: Q8,
    have_q8_0: bool,
    have_q8_k: bool,
}

impl Act {
    pub fn new(n: usize) -> Act {
        Act { f: vec![0.0; n], q8_0: Q8::default(), q8_k: Q8::default(), have_q8_0: false, have_q8_k: false }
    }
    /// Takes a new value; forms are requantised lazily.
    pub fn set(&mut self, x: &[f32]) {
        self.f.clear();
        self.f.extend_from_slice(x);
        self.have_q8_0 = false;
        self.have_q8_k = false;
    }
    pub fn prepare(&mut self, kind: ActKind) {
        match kind {
            ActKind::F32 => {}
            ActKind::Q8_0 if !self.have_q8_0 => {
                quantize_q8_0(&self.f, &mut self.q8_0);
                self.have_q8_0 = true;
            }
            ActKind::Q8_K if !self.have_q8_k => {
                quantize_q8_k(&self.f, &mut self.q8_k);
                self.have_q8_k = true;
            }
            _ => {}
        }
    }
}

/// Dot product of one weight row with a prepared activation. Picks the fastest path
/// this CPU runs; [`vec_dot_ref`] is the scalar reference it must agree with.
#[inline]
pub fn vec_dot(ty: GgmlType, row: &[u8], a: &Act) -> f32 {
    if cpu::exact() {
        return dot_dequant(ty, row, &a.f);
    }
    let f = cpu::features();
    if ty == GgmlType::F16 && f.f16c {
        return unsafe { cpu::avx2::f16_dot(row, &a.f) };
    }
    #[cfg(target_arch = "x86_64")]
    if f.avx512_vnni {
        if let Some(v) = unsafe { cpu::avx512::vec_dot(ty, row, a) } {
            return v;
        }
    }
    if f.avx2_fma {
        if let Some(v) = unsafe { cpu::avx2::vec_dot(ty, row, a) } {
            return v;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if f.neon {
        if let Some(v) = cpu::neon::vec_dot(ty, row, a) {
            return v;
        }
    }
    vec_dot_ref(ty, row, a)
}

/// One weight row against four activations (prompt prefill): the weight block is
/// unpacked once and used for all four. Same results as four [`vec_dot`] calls.
#[inline]
pub fn vec_dot4(ty: GgmlType, row: &[u8], a: [&Act; 4]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if !cpu::exact() && cpu::features().avx512_vnni {
        if let Some(v) = unsafe { cpu::avx512::vec_dot4(ty, row, a) } {
            return v;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if !cpu::exact() {
        if let Some([v]) = cpu::neon::tile::<1, 4>(ty, [row], a) {
            return v;
        }
    }
    a.map(|a| vec_dot(ty, row, a))
}

/// Two weight rows against four activations (prompt prefill): each activation load
/// serves both rows. Same results as eight [`vec_dot`] calls.
#[inline]
pub fn tile_2x4(ty: GgmlType, rows: [&[u8]; 2], a: [&Act; 4]) -> [[f32; 4]; 2] {
    #[cfg(target_arch = "x86_64")]
    if !cpu::exact() && cpu::features().avx512_vnni && rows[0].len() == rows[1].len() {
        if let Some(v) = unsafe { cpu::avx512::tile_2x4(ty, rows, a) } {
            return v;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if !cpu::exact() && rows[0].len() == rows[1].len() {
        if let Some(v) = cpu::neon::tile::<2, 4>(ty, rows, a) {
            return v;
        }
    }
    rows.map(|r| vec_dot4(ty, r, a))
}

/// TQ2_0 element `e` (0..256) as stored, 0..=3 (the weight is this minus one):
/// bytes `j..j+32` (j = 0, 32) hold elements `4j + 32l + m` in bits `2l`.
#[inline]
pub fn tq2_q(b: &[u8], e: usize) -> u8 {
    let (j, r) = (e / 128 * 32, e % 128);
    (b[j + r % 32] >> (2 * (r / 32))) & 3
}

/// TQ1_0 element `e` (0..256) as a trit 0..=2: byte `x` holds five trits as the
/// fraction x/256 in base 3, so trit `n` is the top digit of `x·3^n`.
#[inline]
pub fn tq1_trit(b: &[u8], e: usize) -> u8 {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let (byte, n) = if e < 160 {
        (b[e % 32], e / 32)
    } else if e < 240 {
        (b[32 + (e - 160) % 16], (e - 160) / 16)
    } else {
        (b[48 + (e - 240) % 4], (e - 240) / 4)
    };
    let q = byte.wrapping_mul(POW3[n]);
    ((q as u16 * 3) >> 8) as u8
}

/// Scalar dot products: the definition every SIMD path is tested against.
pub fn vec_dot_ref(ty: GgmlType, row: &[u8], a: &Act) -> f32 {
    use GgmlType::*;
    let bb = ty.block_bytes();
    match ty {
        Q8_0 | Q4_0 | Q4_1 => {
            let q = &a.q8_0;
            let mut acc = 0f32;
            for (i, b) in row.chunks_exact(bb).enumerate() {
                let y = &q.qs[i * QK..(i + 1) * QK];
                let dy = q.d[i];
                match ty {
                    Q8_0 => {
                        let s: i32 = (0..32).map(|j| b[2 + j] as i8 as i32 * y[j] as i32).sum();
                        acc += h(b, 0) * dy * s as f32;
                    }
                    Q4_0 => {
                        let mut s = 0i32;
                        for j in 0..16 {
                            s += ((b[2 + j] & 0xf) as i32 - 8) * y[j] as i32;
                            s += ((b[2 + j] >> 4) as i32 - 8) * y[j + 16] as i32;
                        }
                        acc += h(b, 0) * dy * s as f32;
                    }
                    _ => {
                        let mut s = 0i32;
                        for j in 0..16 {
                            s += (b[4 + j] & 0xf) as i32 * y[j] as i32;
                            s += (b[4 + j] >> 4) as i32 * y[j + 16] as i32;
                        }
                        acc += h(b, 0) * dy * s as f32 + h(b, 2) * dy * q.sums[i] as f32;
                    }
                }
            }
            acc
        }
        Q4_K | Q5_K => {
            let q = &a.q8_k;
            let mut acc = 0f32;
            for (i, b) in row.chunks_exact(bb).enumerate() {
                let y = &q.qs[i * QK_K..(i + 1) * QK_K];
                let bs = &q.sums[i * 16..(i + 1) * 16];
                let sc = &b[4..16];
                let (qh, ql) = if ty == Q5_K { (&b[16..48], &b[48..176]) } else { (&b[0..0], &b[16..144]) };
                let (mut sumi, mut summ) = (0i32, 0i32);
                for j in 0..4 {
                    let (s1, m1) = scale_min_k4(2 * j, sc);
                    let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                    let (mut d1, mut d2) = (0i32, 0i32);
                    for l in 0..32 {
                        let (mut lo, mut hi) = ((ql[32 * j + l] & 0xf) as i32, (ql[32 * j + l] >> 4) as i32);
                        if ty == Q5_K {
                            lo |= (((qh[l] >> (2 * j)) & 1) as i32) << 4;
                            hi |= (((qh[l] >> (2 * j + 1)) & 1) as i32) << 4;
                        }
                        d1 += lo * y[64 * j + l] as i32;
                        d2 += hi * y[64 * j + 32 + l] as i32;
                    }
                    sumi += s1 as i32 * d1 + s2 as i32 * d2;
                    summ += m1 as i32 * (bs[4 * j] + bs[4 * j + 1]) + m2 as i32 * (bs[4 * j + 2] + bs[4 * j + 3]);
                }
                acc += q.d[i] * (h(b, 0) * sumi as f32 - h(b, 2) * summ as f32);
            }
            acc
        }
        Q6_K => {
            let q = &a.q8_k;
            let mut acc = 0f32;
            for (i, b) in row.chunks_exact(bb).enumerate() {
                let y = &q.qs[i * QK_K..(i + 1) * QK_K];
                let mut sumi = 0i32;
                for n in 0..2 {
                    let (ql, qh, sc) = (&b[64 * n..], &b[128 + 32 * n..], &b[192 + 8 * n..]);
                    let y = &y[128 * n..];
                    let mut part = [0i32; 8];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        part[is] += q1 * y[l] as i32;
                        part[is + 2] += q2 * y[l + 32] as i32;
                        part[is + 4] += q3 * y[l + 64] as i32;
                        part[is + 6] += q4 * y[l + 96] as i32;
                    }
                    for k in 0..8 {
                        sumi += sc[k] as i8 as i32 * part[k];
                    }
                }
                acc += q.d[i] * h(b, 208) * sumi as f32;
            }
            acc
        }
        TQ1_0 | TQ2_0 => {
            // Σ (q-1)·y = Σ q·y - Σ y, with Σ y from the Q8_K sums.
            let q = &a.q8_k;
            let mut acc = 0f32;
            for (i, b) in row.chunks_exact(bb).enumerate() {
                let y = &q.qs[i * QK_K..(i + 1) * QK_K];
                let mut s = 0i32;
                for (e, &y) in y.iter().enumerate() {
                    let w = if ty == TQ1_0 { tq1_trit(b, e) } else { tq2_q(b, e) };
                    s += w as i32 * y as i32;
                }
                let ysum: i32 = q.sums[i * 16..(i + 1) * 16].iter().sum();
                let d = if ty == TQ1_0 { h(b, 52) } else { h(b, 64) };
                acc += q.d[i] * d * (s - ysum) as f32;
            }
            acc
        }
        F32 => {
            let mut acc = 0f32;
            for (c, x) in row.chunks_exact(4).zip(&a.f) {
                acc += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * x;
            }
            acc
        }
        F16 => row.chunks_exact(2).zip(&a.f).map(|(c, x)| crate::f16::f16_to_f32_fast(u16::from_le_bytes([c[0], c[1]])) * x).sum(),
        BF16 => row.chunks_exact(2).zip(&a.f).map(|(c, x)| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) * x).sum(),
        _ => dot_dequant(ty, row, &a.f),
    }
}

/// Dequantise-then-multiply against the f32 activation: no activation rounding.
pub fn dot_dequant(ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {
    let (be, bb) = (ty.block_elems(), ty.block_bytes());
    let mut tmp = [0f32; QK_K];
    let mut acc = 0f32;
    for (i, b) in row.chunks_exact(bb).enumerate() {
        dequant_block(ty, b, &mut tmp[..be]);
        let x = &x[i * be..(i + 1) * be];
        for j in 0..be {
            acc += tmp[j] * x[j];
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dequant_a4_64_matches_scalar_bits() {
        let mut seed = 0x51a7_3f92_c4d1_8e6bu64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        let mut block = [0u8; 36];
        for (sc, bi) in [(0.0f32, 0.0f32), (-0.0, 0.0), (0.03125, -0.25), (-1.5, 3.25), (1e-4, -1e-4), (0.125, 0.0)] {
            block[0..2].copy_from_slice(&f32_to_f16(sc).to_le_bytes());
            block[2..4].copy_from_slice(&f32_to_f16(bi).to_le_bytes());
            for byte in &mut block[4..] {
                *byte = next() as u8;
            }
            let mut got = [0f32; 64];
            dequant_block(GgmlType::A4_64, &block, &mut got);
            let (scale, bias) = (h(&block, 0), h(&block, 2));
            for (e, &g) in got.iter().enumerate() {
                let want = scale * ((block[4 + e / 2] >> (4 * (e & 1))) & 0xf) as f32 + bias;
                assert_eq!(g.to_bits(), want.to_bits(), "mismatch at elem {e} for scale={sc} bias={bi}: got {g} want {want}");
            }
        }
        // Also cover all 16 nibble values 0..=15 explicitly across both halves.
        block[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        block[2..4].copy_from_slice(&f32_to_f16(-3.75).to_le_bytes());
        for (i, byte) in block[4..].iter_mut().enumerate() {
            let lo = (i * 2) as u8 & 0xf;
            let hi = (i * 2 + 1) as u8 & 0xf;
            *byte = lo | (hi << 4);
        }
        let mut got = [0f32; 64];
        dequant_block(GgmlType::A4_64, &block, &mut got);
        for (e, &g) in got.iter().enumerate() {
            let want = 0.5f32 * (e & 0xf) as f32 - 3.75f32;
            assert_eq!(g.to_bits(), want.to_bits(), "nibble elem {e}");
        }
    }
}
