// SPDX-License-Identifier: GPL-3.0-only
//! Weights rearranged once at load for batched reading (prompts, speculative
//! checks): sixteen rows interleaved so one VNNI `vpdpbusd` multiplies four weights
//! of each of sixteen rows by four broadcast activation values. The file layout
//! instead keeps each row's block together, which suits one token at a time.
//!
//! Q4_K panel: rows `16p..16p+16`, for each 256-element block, `PANEL_BLOCK` bytes:
//! - `[0, 2048)`: quants. Sub-block `s` (elements 32s..32s+32) is four 64-byte lines;
//!   line `c` holds byte `4r+e` = element `32s+4c+e` of row `r` (low nibble) and
//!   element `32s+4(c+4)+e` (high nibble).
//! - `[2048, 2176)`: scale of sub-block `s` for row `r` at `s*16+r` (6 bits).
//! - `[2176, 2304)`: mins, the same way.
//! - `[2304, 2368)`: `d` per row (f32); `[2368, 2432)`: `dmin` per row.
//!
//! Q6_K panel, `Q6_PANEL_BLOCK` bytes per block:
//! - `[0, 2048)`: low four bits, laid out exactly like the Q4_K quants.
//! - `[2048, 3072)`: high two bits. Group `s` (elements 32s..) has two lines; line
//!   `h` byte `4r+e` holds, in bits `2c..2c+2`, element `32s+4(4h+c)+e` of row `r`.
//! - `[3072, 3328)`: scale (i8) of 16-element sub-block `j` for row `r` at `j*16+r`.
//! - `[3328, 3392)`: `d` per row (f32).
//!
//! Rows past the end of the matrix are zero.

use crate::quant::{scale_min_k4, GgmlType, QK_K};
use alloc::vec::Vec;

pub const ROWS: usize = 16;
pub const PANEL_BLOCK: usize = 2432;
pub const Q6_PANEL_BLOCK: usize = 3392;

/// 64-byte aligned storage.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Line(pub [u8; 64]);

pub struct Packed {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    /// Bytes per panel per 256-element block.
    pub block: usize,
    buf: Vec<Line>,
}

impl Packed {
    pub fn panels(&self) -> usize {
        self.rows.div_ceil(ROWS)
    }
    pub fn blocks(&self) -> usize {
        self.cols / QK_K
    }
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: Line is 64 plain bytes.
        unsafe { core::slice::from_raw_parts(self.buf.as_ptr() as *const u8, self.buf.len() * 64) }
    }
    /// Panel `p`'s bytes (all its blocks).
    pub fn panel(&self, p: usize) -> &[u8] {
        let n = self.blocks() * self.block;
        &self.bytes()[p * n..(p + 1) * n]
    }
    pub fn heap_bytes(&self) -> usize {
        self.buf.len() * 64
    }
}

/// Whether `ty` has a packed form (and this CPU a kernel for it).
pub fn supported(ty: GgmlType) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        matches!(ty, GgmlType::Q4_K | GgmlType::Q6_K) && crate::cpu::features().avx512_vnni
    }
    #[cfg(target_arch = "aarch64")]
    {
        // With SME the matrix unit reads prompts straight from the file layout and
        // is far faster than these panels, so they are not built there.
        let f = crate::cpu::features();
        matches!(ty, GgmlType::Q4_K | GgmlType::Q6_K) && f.dotprod && !f.sme
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = ty;
        false
    }
}

fn f16(b: &[u8], at: usize) -> f32 {
    crate::f16::f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// Rearranges a Q4_K matrix (`data` as in the file) into panels.
pub fn pack_q4k(data: &[u8], rows: usize, cols: usize) -> Packed {
    assert!(cols % QK_K == 0);
    let nb = cols / QK_K;
    let rb = nb * 144;
    assert!(data.len() >= rows * rb);
    let panels = rows.div_ceil(ROWS);
    let total = panels * nb * PANEL_BLOCK;
    let mut buf = alloc::vec![Line([0; 64]); total / 64];
    // SAFETY: as in `bytes`.
    let out = unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, total) };
    for p in 0..panels {
        for i in 0..nb {
            let o = &mut out[(p * nb + i) * PANEL_BLOCK..(p * nb + i + 1) * PANEL_BLOCK];
            for r in 0..ROWS.min(rows - p * ROWS) {
                let b = &data[(p * ROWS + r) * rb + i * 144..][..144];
                let q = &b[16..];
                let nib = |e: usize| {
                    let (j, w) = (e / 64, e % 64);
                    if w < 32 { q[32 * j + w] & 15 } else { q[32 * j + w - 32] >> 4 }
                };
                for s in 0..8 {
                    for c in 0..4 {
                        for e in 0..4 {
                            let lo = nib(32 * s + 4 * c + e);
                            let hi = nib(32 * s + 4 * (c + 4) + e);
                            o[s * 256 + c * 64 + 4 * r + e] = lo | (hi << 4);
                        }
                    }
                    let (sc, mn) = scale_min_k4(s, &b[4..16]);
                    o[2048 + s * 16 + r] = sc;
                    o[2176 + s * 16 + r] = mn;
                }
                o[2304 + 4 * r..2308 + 4 * r].copy_from_slice(&f16(b, 0).to_le_bytes());
                o[2368 + 4 * r..2372 + 4 * r].copy_from_slice(&f16(b, 2).to_le_bytes());
            }
        }
    }
    Packed { ty: GgmlType::Q4_K, rows, cols, block: PANEL_BLOCK, buf }
}

/// Rearranges a Q6_K matrix into panels.
pub fn pack_q6k(data: &[u8], rows: usize, cols: usize) -> Packed {
    assert!(cols % QK_K == 0);
    let nb = cols / QK_K;
    let rb = nb * 210;
    assert!(data.len() >= rows * rb);
    let panels = rows.div_ceil(ROWS);
    let total = panels * nb * Q6_PANEL_BLOCK;
    let mut buf = alloc::vec![Line([0; 64]); total / 64];
    // SAFETY: as in `bytes`.
    let out = unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, total) };
    for p in 0..panels {
        for i in 0..nb {
            let o = &mut out[(p * nb + i) * Q6_PANEL_BLOCK..(p * nb + i + 1) * Q6_PANEL_BLOCK];
            for r in 0..ROWS.min(rows - p * ROWS) {
                let b = &data[(p * ROWS + r) * rb + i * 210..][..210];
                let (ql, qh) = (&b[0..128], &b[128..192]);
                // Element e's unsigned 6-bit value (the stored value + 32).
                let u = |e: usize| {
                    let (n, w) = (e / 128, e % 128);
                    let (quarter, l) = (w / 32, w % 32);
                    let (ql, qh) = (&ql[64 * n..], &qh[32 * n..]);
                    let lo = match quarter {
                        0 => ql[l] & 0xf,
                        1 => ql[l + 32] & 0xf,
                        2 => ql[l] >> 4,
                        _ => ql[l + 32] >> 4,
                    };
                    lo | (((qh[l] >> (2 * quarter)) & 3) << 4)
                };
                for s in 0..8 {
                    for c in 0..4 {
                        for e in 0..4 {
                            let lo = u(32 * s + 4 * c + e) & 15;
                            let hi = u(32 * s + 4 * (c + 4) + e) & 15;
                            o[s * 256 + c * 64 + 4 * r + e] = lo | (hi << 4);
                        }
                    }
                    for k in 0..8 {
                        let (h, c) = (k / 4, k % 4);
                        for e in 0..4 {
                            o[2048 + s * 128 + h * 64 + 4 * r + e] |= (u(32 * s + 4 * k + e) >> 4) << (2 * c);
                        }
                    }
                }
                for j in 0..16 {
                    o[3072 + j * 16 + r] = b[192 + j];
                }
                o[3328 + 4 * r..3332 + 4 * r].copy_from_slice(&f16(b, 208).to_le_bytes());
            }
        }
    }
    Packed { ty: GgmlType::Q6_K, rows, cols, block: Q6_PANEL_BLOCK, buf }
}

/// Packs `data` if this type has a packed form on this CPU.
pub fn pack(ty: GgmlType, data: &[u8], rows: usize, cols: usize) -> Option<Packed> {
    if !supported(ty) || cols % QK_K != 0 {
        return None;
    }
    match ty {
        GgmlType::Q4_K => Some(pack_q4k(data, rows, cols)),
        GgmlType::Q6_K => Some(pack_q6k(data, rows, cols)),
        _ => None,
    }
}

/// One panel against up to eight prepared (Q8_K) activations; row results per token.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub fn run(ty: GgmlType, panel: &[u8], nb: usize, acts: &[crate::quant::Act], res: &mut [[f32; 16]; 8]) {
    #[cfg(target_arch = "x86_64")]
    use crate::cpu::avx512::{q4k_panel, q6k_panel};
    #[cfg(target_arch = "aarch64")]
    use crate::cpu::neon_panel::{q4k_panel, q6k_panel};
    let six = ty == GgmlType::Q6_K;
    assert!(panel.len() >= nb * if six { Q6_PANEL_BLOCK } else { PANEL_BLOCK } && !acts.is_empty() && acts.len() <= 8);
    for a in acts {
        assert!(a.q8_k.qs.len() >= nb * QK_K && a.q8_k.sums.len() >= nb * 16 && a.q8_k.d.len() >= nb);
    }
    macro_rules! go {
        ($n:literal) => {{
            let a: [&crate::quant::Act; $n] = core::array::from_fn(|i| &acts[i]);
            // SAFETY: a panel exists only where `supported` saw AVX-512 VNNI (x86-64) or
            // SDOT (AArch64); sizes checked above.
            let r = unsafe { if six { q6k_panel::<$n>(panel, nb, &a) } else { q4k_panel::<$n>(panel, nb, &a) } };
            res[..$n].copy_from_slice(&r);
        }};
    }
    match acts.len() {
        1 => go!(1),
        2 => go!(2),
        3 => go!(3),
        4 => go!(4),
        5 => go!(5),
        6 => go!(6),
        7 => go!(7),
        _ => go!(8),
    }
}
