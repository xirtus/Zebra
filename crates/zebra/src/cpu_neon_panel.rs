// SPDX-License-Identifier: GPL-3.0-only
//! Packed-panel kernels for AArch64 with SDOT (Apple M-series, recent Cortex and
//! Neoverse). Same panel layout as the AVX-512 kernels: a 64-byte line is four
//! vectors of four rows x four consecutive weights, so `sdot v.4s, w.16b, a.4b[c]`
//! multiplies four rows by four activation bytes picked out of one loaded vector.
//! Each weight line is unpacked once and used for every token in the batch.

use crate::pack::{PANEL_BLOCK, Q6_PANEL_BLOCK};
use crate::quant::{Act, QK_K};
use core::arch::aarch64::*;

/// `acc += w · a.4b[L]` per 32-bit lane.
#[inline(always)]
unsafe fn sdot_lane<const L: i32>(acc: int32x4_t, w: int8x16_t, a: int8x16_t) -> int32x4_t {
    let mut acc = acc;
    core::arch::asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.4b[{l}]", inout(vreg) acc, in(vreg) w, in(vreg) a, l = const L, options(pure, nomem, nostack));
    acc
}

#[inline(always)]
unsafe fn lane(acc: int32x4_t, w: int8x16_t, a: int8x16_t, c: usize) -> int32x4_t {
    match c {
        0 => sdot_lane::<0>(acc, w, a),
        1 => sdot_lane::<1>(acc, w, a),
        2 => sdot_lane::<2>(acc, w, a),
        _ => sdot_lane::<3>(acc, w, a),
    }
}

/// Sixteen bytes at `p` as four f32x4 (rows 0-3, 4-7, 8-11, 12-15).
#[inline(always)]
unsafe fn u8x16_f32(p: *const u8) -> [float32x4_t; 4] {
    let v = vld1q_u8(p);
    let (l, h) = (vmovl_u8(vget_low_u8(v)), vmovl_high_u8(v));
    [
        vcvtq_f32_u32(vmovl_u16(vget_low_u16(l))),
        vcvtq_f32_u32(vmovl_high_u16(l)),
        vcvtq_f32_u32(vmovl_u16(vget_low_u16(h))),
        vcvtq_f32_u32(vmovl_high_u16(h)),
    ]
}

#[inline(always)]
unsafe fn i8x16_f32(p: *const u8) -> [float32x4_t; 4] {
    let v = vld1q_s8(p as *const i8);
    let (l, h) = (vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v));
    [
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(l))),
        vcvtq_f32_s32(vmovl_high_s16(l)),
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(h))),
        vcvtq_f32_s32(vmovl_high_s16(h)),
    ]
}

#[inline(always)]
unsafe fn ld4f(p: *const u8) -> [float32x4_t; 4] {
    let p = p as *const f32;
    [vld1q_f32(p), vld1q_f32(p.add(4)), vld1q_f32(p.add(8)), vld1q_f32(p.add(12))]
}

/// Packed Q4_K: sixteen rows against `N` activations.
///
/// # Safety
/// The CPU has SDOT; `panel` holds `nb` packed blocks and every activation's Q8_K
/// form covers `nb` blocks.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn q4k_panel<const N: usize>(panel: &[u8], nb: usize, acts: &[&Act; N]) -> [[f32; 16]; N] {
    debug_assert!(panel.len() >= nb * PANEL_BLOCK);
    let m4 = vdupq_n_u8(0xf);
    let z = vdupq_n_f32(0.0);
    let mut acc = [[z; 4]; N];
    for i in 0..nb {
        let b = panel.as_ptr().add(i * PANEL_BLOCK);
        let d = ld4f(b.add(2304));
        let dmin = ld4f(b.add(2368));
        let mut bacc = [[z; 4]; N];
        for s in 0..8 {
            let sc = u8x16_f32(b.add(2048 + 16 * s));
            let mn = u8x16_f32(b.add(2176 + 16 * s));
            let mut sub = [[vdupq_n_s32(0); 4]; N];
            let qa: [(int8x16_t, int8x16_t); N] = core::array::from_fn(|t| {
                let q = acts[t].q8_k.qs.as_ptr().add(i * QK_K + 32 * s);
                (vld1q_s8(q), vld1q_s8(q.add(16)))
            });
            for c in 0..4 {
                let line = b.add(s * 256 + c * 64);
                for g in 0..4 {
                    let w = vld1q_u8(line.add(16 * g));
                    let lo = vreinterpretq_s8_u8(vandq_u8(w, m4));
                    let hi = vreinterpretq_s8_u8(vshrq_n_u8(w, 4));
                    for t in 0..N {
                        sub[t][g] = lane(sub[t][g], lo, qa[t].0, c);
                        sub[t][g] = lane(sub[t][g], hi, qa[t].1, c);
                    }
                }
            }
            for t in 0..N {
                let sums = acts[t].q8_k.sums.as_ptr().add(i * 16 + 2 * s);
                let bs = vdupq_n_f32((*sums + *sums.add(1)) as f32);
                for g in 0..4 {
                    let scf = vmulq_f32(d[g], sc[g]);
                    let mnf = vmulq_f32(dmin[g], mn[g]);
                    bacc[t][g] = vfmaq_f32(bacc[t][g], vcvtq_f32_s32(sub[t][g]), scf);
                    bacc[t][g] = vfmsq_f32(bacc[t][g], mnf, bs);
                }
            }
        }
        for t in 0..N {
            let da = vdupq_n_f32(*acts[t].q8_k.d.as_ptr().add(i));
            for g in 0..4 {
                acc[t][g] = vfmaq_f32(acc[t][g], bacc[t][g], da);
            }
        }
    }
    let mut out = [[0f32; 16]; N];
    for t in 0..N {
        for g in 0..4 {
            vst1q_f32(out[t].as_mut_ptr().add(4 * g), acc[t][g]);
        }
    }
    out
}

/// Packed Q6_K: unsigned 6-bit weights (stored + 32) with the -32 bias started from
/// the Q8_K 16-element sums, as in the AVX-512 kernel.
///
/// # Safety
/// As [`q4k_panel`], with Q6_K panel blocks.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn q6k_panel<const N: usize>(panel: &[u8], nb: usize, acts: &[&Act; N]) -> [[f32; 16]; N] {
    debug_assert!(panel.len() >= nb * Q6_PANEL_BLOCK);
    let m4 = vdupq_n_u8(0xf);
    let m30 = vdupq_n_u8(0x30);
    let z = vdupq_n_f32(0.0);
    let mut acc = [[z; 4]; N];
    for i in 0..nb {
        let b = panel.as_ptr().add(i * Q6_PANEL_BLOCK);
        let d = ld4f(b.add(3328));
        let mut bacc = [[z; 4]; N];
        for s in 0..8 {
            for half in 0..2 {
                let j = 2 * s + half;
                let sc = i8x16_f32(b.add(3072 + 16 * j));
                let mut sub: [[int32x4_t; 4]; N] = core::array::from_fn(|t| [vdupq_n_s32(-32 * *acts[t].q8_k.sums.as_ptr().add(i * 16 + j)); 4]);
                let qa: [int8x16_t; N] = core::array::from_fn(|t| vld1q_s8(acts[t].q8_k.qs.as_ptr().add(i * QK_K + 16 * j)));
                let hl = b.add(2048 + s * 128 + half * 64);
                for c in 0..4 {
                    let line = b.add(s * 256 + c * 64);
                    for g in 0..4 {
                        let w = vld1q_u8(line.add(16 * g));
                        let lo = if half == 0 { vandq_u8(w, m4) } else { vshrq_n_u8(w, 4) };
                        let h = vld1q_u8(hl.add(16 * g));
                        // Bits 2c..2c+2 of the high line up to bits 4..6.
                        let hb = match c {
                            0 => vshlq_n_u8(h, 4),
                            1 => vshlq_n_u8(h, 2),
                            2 => h,
                            _ => vshrq_n_u8(h, 2),
                        };
                        let v = vreinterpretq_s8_u8(vorrq_u8(lo, vandq_u8(hb, m30)));
                        for t in 0..N {
                            sub[t][g] = lane(sub[t][g], v, qa[t], c);
                        }
                    }
                }
                for t in 0..N {
                    for g in 0..4 {
                        bacc[t][g] = vfmaq_f32(bacc[t][g], vcvtq_f32_s32(sub[t][g]), vmulq_f32(d[g], sc[g]));
                    }
                }
            }
        }
        for t in 0..N {
            let da = vdupq_n_f32(*acts[t].q8_k.d.as_ptr().add(i));
            for g in 0..4 {
                acc[t][g] = vfmaq_f32(acc[t][g], bacc[t][g], da);
            }
        }
    }
    let mut out = [[0f32; 16]; N];
    for t in 0..N {
        for g in 0..4 {
            vst1q_f32(out[t].as_mut_ptr().add(4 * g), acc[t][g]);
        }
    }
    out
}
