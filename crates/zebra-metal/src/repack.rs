// SPDX-License-Identifier: GPL-3.0-only
//! Weight layouts the GPU kernels read (`kernels/metal/zebra.metal`), and the same
//! arithmetic in plain Rust so the layouts are checked on every OS.
//!
//! K-quant rows keep their bits (4.6 and 6.6 bits a weight); only the order changes
//! so that thread `t` of a 32-thread SIMD group finds its 8 columns of every 256 in
//! one 32-bit word. MLX's 4-bit blocks (A4_64) stay as they are. Other formats
//! become halves (or stay floats).

use zebra::f16::{bf16_to_f32, f16_to_f32, f32_to_f16};
use zebra::quant::{self, GgmlType};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// 37 words per 256 columns.
    Q4k,
    /// 53 words per 256 columns.
    Q6k,
    /// MLX 4-bit, unchanged: 9 words per 64 columns (word 0: scale and bias halves;
    /// words 1..8: weight i of the block at bits 4 * (i % 8) of word 1 + i / 8).
    A4,
    F16,
    F32,
}

pub const Q4K_WORDS: usize = 37;
pub const Q6K_WORDS: usize = 53;
pub const A4_WORDS: usize = 9;

impl Kind {
    pub fn of(ty: GgmlType) -> Kind {
        match ty {
            GgmlType::Q4_K => Kind::Q4k,
            GgmlType::Q6_K => Kind::Q6k,
            GgmlType::A4_64 => Kind::A4,
            GgmlType::F32 => Kind::F32,
            _ => Kind::F16,
        }
    }

    /// Bytes one row of `cols` columns takes on the GPU.
    pub fn row_bytes(self, cols: usize) -> usize {
        match self {
            Kind::Q4k => cols / 256 * Q4K_WORDS * 4,
            Kind::Q6k => cols / 256 * Q6K_WORDS * 4,
            Kind::A4 => cols / 64 * A4_WORDS * 4,
            Kind::F16 => cols * 2,
            Kind::F32 => cols * 4,
        }
    }

    /// 32-bit words per row (K-quants; 0 otherwise).
    pub fn row_words(self, cols: usize) -> usize {
        match self {
            Kind::Q4k | Kind::Q6k | Kind::A4 => self.row_bytes(cols) / 4,
            _ => 0,
        }
    }
}

fn put(out: &mut [u8], word: usize, v: u32) {
    out[word * 4..word * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

/// One Q4_K block (144 bytes) to 37 words.
fn q4k_block(b: &[u8], out: &mut [u8]) {
    put(out, 0, u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let sc = &b[4..16];
    for j in 0..4 {
        let (s0, m0) = quant::scale_min_k4(2 * j, sc);
        let (s1, m1) = quant::scale_min_k4(2 * j + 1, sc);
        put(out, 1 + j, u32::from_le_bytes([s0, s1, m0, m1]));
    }
    out[20..148].copy_from_slice(&b[16..144]);
}

/// One Q6_K block (210 bytes) to 53 words.
fn q6k_block(b: &[u8], out: &mut [u8]) {
    let (ql, qh, sc) = (&b[..128], &b[128..192], &b[192..208]);
    let d = f16_to_f32(u16::from_le_bytes([b[208], b[209]]));
    put(out, 0, d.to_bits());
    out[4..20].copy_from_slice(sc);
    let mut q = [0u8; 256];
    for half in 0..2 {
        let (ql, qh, y) = (&ql[half * 64..], &qh[half * 32..], half * 128);
        for l in 0..32 {
            q[y + l] = (ql[l] & 0xf) | ((qh[l] & 3) << 4);
            q[y + l + 32] = (ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4);
            q[y + l + 64] = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            q[y + l + 96] = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        }
    }
    for w in 0..32 {
        let mut lo = 0u32;
        for i in 0..8 {
            lo |= ((q[w * 8 + i] & 0xf) as u32) << (4 * i);
        }
        put(out, 5 + w, lo);
    }
    for w in 0..16 {
        let mut hi = 0u32;
        for i in 0..16 {
            hi |= ((q[w * 16 + i] >> 4) as u32) << (2 * i);
        }
        put(out, 37 + w, hi);
    }
}

/// Rewrites rows of `ty` (`src`, whole rows) into `out` in the layout of `Kind::of(ty)`.
pub fn repack_rows(ty: GgmlType, cols: usize, src: &[u8], out: &mut [u8]) {
    let kind = Kind::of(ty);
    match kind {
        Kind::Q4k => {
            for (b, o) in src.chunks_exact(144).zip(out.chunks_exact_mut(Q4K_WORDS * 4)) {
                q4k_block(b, o);
            }
        }
        Kind::Q6k => {
            for (b, o) in src.chunks_exact(210).zip(out.chunks_exact_mut(Q6K_WORDS * 4)) {
                q6k_block(b, o);
            }
        }
        Kind::F32 | Kind::A4 => out.copy_from_slice(src),
        Kind::F16 => match ty {
            GgmlType::F16 => out.copy_from_slice(src),
            GgmlType::BF16 => {
                for (s, o) in src.chunks_exact(2).zip(out.chunks_exact_mut(2)) {
                    o.copy_from_slice(&f32_to_f16(bf16_to_f32(u16::from_le_bytes([s[0], s[1]]))).to_le_bytes());
                }
            }
            _ => {
                let rb = ty.row_bytes(cols);
                let mut row = vec![0f32; cols];
                for (s, o) in src.chunks_exact(rb).zip(out.chunks_exact_mut(cols * 2)) {
                    quant::dequant_row(ty, s, &mut row);
                    for (v, o) in row.iter().zip(o.chunks_exact_mut(2)) {
                        o.copy_from_slice(&f32_to_f16(*v).to_le_bytes());
                    }
                }
            }
        },
    }
}

/// Repacks a whole matrix across `threads` threads.
pub fn repack(ty: GgmlType, cols: usize, rows: usize, src: &[u8], out: &mut [u8], threads: usize) {
    let kind = Kind::of(ty);
    let (rb_in, rb_out) = (ty.row_bytes(cols), kind.row_bytes(cols));
    assert!(src.len() >= rows * rb_in && out.len() >= rows * rb_out);
    let per = rows.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|sc| {
        for (s, o) in src[..rows * rb_in].chunks(per * rb_in).zip(out[..rows * rb_out].chunks_mut(per * rb_out)) {
            sc.spawn(move || repack_rows(ty, cols, s, o));
        }
    });
}

fn word(row: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([row[i * 4], row[i * 4 + 1], row[i * 4 + 2], row[i * 4 + 3]])
}

/// `row · x` on a repacked row, thread by thread the way the kernels do it: the
/// reference the GPU results are compared with, and the proof the layout is right.
pub fn dot(kind: Kind, row: &[u8], x: &[f32]) -> f32 {
    let cols = x.len();
    let mut acc = 0f32;
    match kind {
        Kind::Q4k => {
            for b in 0..cols / 256 {
                let w0 = b * Q4K_WORDS;
                let h = word(row, w0);
                let (d, dmin) = (f16_to_f32(h as u16), f16_to_f32((h >> 16) as u16));
                for lid in 0..32 {
                    let j = lid >> 3;
                    let c0 = b * 256 + j * 64 + (lid & 7) * 4;
                    let sc = word(row, w0 + 1 + j);
                    let (s_lo, s_hi) = (d * (sc & 0xff) as f32, d * ((sc >> 8) & 0xff) as f32);
                    let (b_lo, b_hi) = (-dmin * ((sc >> 16) & 0xff) as f32, -dmin * (sc >> 24) as f32);
                    let q = word(row, w0 + 5 + lid);
                    for i in 0..4 {
                        let (xl, xh) = (x[c0 + i], x[c0 + 32 + i]);
                        acc += s_lo * xl * ((q >> (8 * i)) & 15) as f32 + b_lo * xl;
                        acc += s_hi * xh * ((q >> (8 * i + 4)) & 15) as f32 + b_hi * xh;
                    }
                }
            }
        }
        Kind::Q6k => {
            for b in 0..cols / 256 {
                let w0 = b * Q6K_WORDS;
                let d = f32::from_bits(word(row, w0));
                for lid in 0..32 {
                    let sw = word(row, w0 + 1 + (lid >> 3));
                    let s = d * ((sw >> (((lid >> 1) & 3) * 8)) as u8 as i8) as f32;
                    let lo = word(row, w0 + 5 + lid);
                    let hi = (word(row, w0 + 37 + (lid >> 1)) >> ((lid & 1) * 16)) & 0xffff;
                    for i in 0..8 {
                        let q = ((lo >> (4 * i)) & 15) | (((hi >> (2 * i)) & 3) << 4);
                        acc += s * x[b * 256 + lid * 8 + i] * (q as f32 - 32.0);
                    }
                }
            }
        }
        Kind::A4 => {
            for g in 0..cols / 64 {
                let h = word(row, g * A4_WORDS);
                let (scale, bias) = (f16_to_f32(h as u16), f16_to_f32((h >> 16) as u16));
                for w in 0..8 {
                    let q = word(row, g * A4_WORDS + 1 + w);
                    for i in 0..8 {
                        acc += x[g * 64 + w * 8 + i] * (scale * ((q >> (4 * i)) & 15) as f32 + bias);
                    }
                }
            }
        }
        Kind::F16 => {
            for (c, xv) in x.iter().enumerate() {
                acc += xv * f16_to_f32(u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]));
            }
        }
        Kind::F32 => {
            for (c, xv) in x.iter().enumerate() {
                acc += xv * f32::from_bits(word(row, c));
            }
        }
    }
    acc
}
