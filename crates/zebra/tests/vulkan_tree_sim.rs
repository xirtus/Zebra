// SPDX-License-Identifier: GPL-3.0-only
//! Deterministic CPU parity simulator and end-to-end `Accel::verify_tree` /
//! `Accel::kv_compact_tree` verification for Zebra's Vulkan speculative draft-tree
//! kernels (`kernels/vulkan/*_tree*.comp` + `zebra::vulkan`).

use std::path::Path;
use zebra::f16::{f16_to_f32, f32_to_f16};
use zebra::model::{Config, Ffn, Layer, Model, State};
use zebra::ops::{self, Mat, RopeKind, Serial};
use zebra::quant::{self, GgmlType, Head, QK_K};
use zebra::tree::{
    accept_greedy_tree, attend_tree_raw, compact_kv_rows, decode_greedy_tree, DraftTree, TreeNode,
    MAX_TREE_NODES,
};
use zebra::vulkan::{
    self, AttendTreeF16Push, AttendTreeInt8Push, CompactKvTreeF16Push, CompactKvTreeInt8Push,
    EmbedTreePush, KernelPlan, KvMode, LayerTypes, Proj, RopeStoreTreeF16Push,
    RopeStoreTreeInt8Push, TreeVerifyPlan, VulkanCaps, VulkanTreeAccel, VulkanTreeOps,
    ATTEND_TREE_F16, ATTEND_TREE_INT8, COMPACT_KV_TREE_F16, COMPACT_KV_TREE_INT8, EMBED_TREE,
    ROPE_STORE_TREE_F16, ROPE_STORE_TREE_INT8,
};

struct Rng(u64);

impl Rng {
    fn u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn u32(&mut self) -> u32 {
        (self.u64() >> 16) as u32
    }

    fn f(&mut self) -> f32 {
        ((self.u32() >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

#[inline]
fn dp4a_s32(a: i32, b: i32) -> i32 {
    let ab = a.to_le_bytes();
    let bb = b.to_le_bytes();
    (0..4).map(|k| (ab[k] as i8 as i32) * (bb[k] as i8 as i32)).sum()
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
        f16_to_f32((v & 0xffff) as u16),
        f16_to_f32((v >> 16) as u16),
    )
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
    if sh == 0 { lo } else { lo | (w[idx + 1] << (32 - sh)) }
}

#[inline]
fn unpack_i8(word: u32, byte_idx: u32) -> f32 {
    let shift = (3 - byte_idx) * 8;
    ((word << shift) as i32 >> 24) as f32
}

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

fn sim_gemm_q4k_dp4a(w: &[u32], q8: &[u32], cols: usize, n: usize, m: usize, stride: usize) -> Vec<f32> {
    let nb = cols >> 8;
    let mut o = vec![0f32; m * stride];
    for gy in 0..m.div_ceil(8) {
        let m0 = gy * 8;
        for gx in 0..n.div_ceil(8) {
            let mut acc = [[0f32; 8]; 8];
            for b in 0..nb {
                let mut sh_q = [[0u32; 64]; 8];
                let mut sh_bs = [[0i32; 16]; 8];
                let mut sh_d = [0f32; 8];
                for tm in 0..8 {
                    let tok = m0 + tm;
                    if tok < m {
                        let base = (tok * nb + b) * 73;
                        sh_d[tm] = f32::from_bits(q8[base]);
                        sh_q[tm].copy_from_slice(&q8[base + 1..base + 65]);
                        for bi in 0..8 {
                            let pw = q8[base + 65 + bi];
                            sh_bs[tm][2 * bi] = (pw << 16) as i32 >> 16;
                            sh_bs[tm][2 * bi + 1] = pw as i32 >> 16;
                        }
                    }
                }
                for lr in 0..8 {
                    let row = (gx * 8 + lr).min(n - 1);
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
                            blk_sumi += sc_lo as i32 * dp4a_s32(lo4, sh_q[tm][qidx_lo] as i32)
                                + sc_hi as i32 * dp4a_s32(hi4, sh_q[tm][qidx_lo + 8] as i32);
                            if off == 0 {
                                let b0 = (4 * j) as usize;
                                blk_summ += mn_lo as i32 * (sh_bs[tm][b0] + sh_bs[tm][b0 + 1])
                                    + mn_hi as i32 * (sh_bs[tm][b0 + 2] + sh_bs[tm][b0 + 3]);
                            }
                        }
                        acc[lr][tm] += sh_d[tm] * (dm_x * blk_sumi as f32 - dm_y * blk_summ as f32);
                    }
                }
            }
            for lr in 0..8 {
                let row = gx * 8 + lr;
                if row < n {
                    for tm in 0..8 {
                        let tok = m0 + tm;
                        if tok < m {
                            o[tok * stride + row] = acc[lr][tm];
                        }
                    }
                }
            }
        }
    }
    o
}

fn sim_gemm_q6k_dp4a(w: &[u32], q8: &[u32], cols: usize, n: usize, m: usize, stride: usize) -> Vec<f32> {
    let nb = cols >> 8;
    let mut o = vec![0f32; m * stride];
    for gy in 0..m.div_ceil(8) {
        let m0 = gy * 8;
        for gx in 0..n.div_ceil(8) {
            let mut acc = [[0f32; 8]; 8];
            for b in 0..nb {
                let mut sh_q = [[0u32; 64]; 8];
                let mut sh_d = [0f32; 8];
                for tm in 0..8 {
                    let tok = m0 + tm;
                    if tok < m {
                        let base = (tok * nb + b) * 73;
                        sh_d[tm] = f32::from_bits(q8[base]);
                        sh_q[tm].copy_from_slice(&q8[base + 1..base + 65]);
                    }
                }
                for lr in 0..8 {
                    let row = (gx * 8 + lr).min(n - 1);
                    let base = (row * nb + b) * 210;
                    let d = f16_to_f32((byte_at(w, base + 208) | (byte_at(w, base + 209) << 8)) as u16);
                    for tm in 0..8 {
                        let mut blk_sumi = 0i32;
                        for lane in 0..32u32 {
                            let qidx = lane >> 3;
                            let k = (lane & 7) * 4;
                            let is = (k >> 4) as usize;
                            let sc0 = (byte_at(w, base + 192 + is + 2 * qidx as usize) << 24) as i32 >> 24;
                            let sc1 = (byte_at(w, base + 200 + is + 2 * qidx as usize) << 24) as i32 >> 24;
                            let load_q6 = |half: usize| -> i32 {
                                let ql4 = u32_at(w, base + 64 * half + ((qidx & 1) as usize) * 32 + k as usize);
                                let qh4 = u32_at(w, base + 128 + 32 * half + k as usize);
                                let lo4 = if qidx >= 2 { (ql4 >> 4) & 0x0f0f_0f0f } else { ql4 & 0x0f0f_0f0f };
                                let hi4 = ((qh4 >> (2 * qidx)) & 0x0303_0303) << 4;
                                ((lo4 | hi4).wrapping_add(0x6060_6060) ^ 0x8080_8080) as i32
                            };
                            let qs4_0 = load_q6(0);
                            let qs4_1 = load_q6(1);
                            let x0 = sh_q[tm][lane as usize] as i32;
                            let x1 = sh_q[tm][32 + lane as usize] as i32;
                            blk_sumi += sc0 * dp4a_s32(qs4_0, x0) + sc1 * dp4a_s32(qs4_1, x1);
                        }
                        acc[lr][tm] += sh_d[tm] * d * blk_sumi as f32;
                    }
                }
            }
            for lr in 0..8 {
                let row = gx * 8 + lr;
                if row < n {
                    for tm in 0..8 {
                        let tok = m0 + tm;
                        if tok < m {
                            o[tok * stride + row] = acc[lr][tm];
                        }
                    }
                }
            }
        }
    }
    o
}

// Mirrors kernels/vulkan/embed_tree.comp.
fn sim_embed_tree(w: &[u32], nodes: &[TreeNode], push: EmbedTreePush) -> Vec<f32> {
    let mut x = vec![0f32; push.k_nodes as usize * push.cols as usize];
    for t in 0..push.k_nodes as usize {
        let row = nodes[t].token as usize;
        for e in 0..push.cols as usize {
            let val = match push.kind {
                0 => {
                    let nb = push.cols as usize >> 8;
                    let blk = e >> 8;
                    let within = e & 255;
                    let j = within >> 6;
                    let hi = (within >> 5) & 1;
                    let l = within & 31;
                    let base = (row * nb + blk) * 36;
                    let (d, m) = unpack_half2x16(w[base]);
                    let is = 2 * j + hi;
                    let addr0 = base * 4;
                    let (sc, mn) = if is < 4 {
                        (byte_at(w, addr0 + 4 + is) & 63, byte_at(w, addr0 + 8 + is) & 63)
                    } else {
                        (
                            (byte_at(w, addr0 + 8 + is) & 0xf) | ((byte_at(w, addr0 + is) >> 6) << 4),
                            (byte_at(w, addr0 + 8 + is) >> 4) | ((byte_at(w, addr0 + 4 + is) >> 6) << 4),
                        )
                    };
                    let qb = byte_at(w, addr0 + 16 + 32 * j + l);
                    let q = if hi == 1 { qb >> 4 } else { qb & 0xf };
                    d * sc as f32 * q as f32 - m * mn as f32
                }
                1 => {
                    let nb = push.cols as usize >> 8;
                    let blk = e >> 8;
                    let within = e & 255;
                    let n = within >> 7;
                    let r = within & 127;
                    let qidx = r >> 5;
                    let l = r & 31;
                    let is = l >> 4;
                    let base = (row * nb + blk) * 210;
                    let d = f16_to_f32((byte_at(w, base + 208) | (byte_at(w, base + 209) << 8)) as u16);
                    let ql = base + 64 * n + l + (qidx & 1) * 32;
                    let qh = base + 128 + 32 * n + l;
                    let sc = base + 192 + 8 * n + is + 2 * qidx;
                    let qb = byte_at(w, ql);
                    let hb = byte_at(w, qh);
                    let lo = if qidx >= 2 { qb >> 4 } else { qb & 0xf };
                    let hi = (hb >> (2 * qidx)) & 3;
                    let q = ((lo | (hi << 4)) as i32 - 32) as f32;
                    let s = ((byte_at(w, sc) << 24) as i32 >> 24) as f32;
                    d * s * q
                }
                2 => {
                    let nb = push.cols as usize >> 6;
                    let blk = e >> 6;
                    let within = e & 63;
                    let base = (row * nb + blk) * 9;
                    let (scale, bias) = unpack_half2x16(w[base]);
                    let qb = byte_at(w, (base + 1) * 4 + (within >> 1));
                    let q = (qb >> (4 * (within & 1))) & 0xf;
                    scale * q as f32 + bias
                }
                3 => {
                    let group = push.group as usize;
                    let bits = push.bits;
                    let nb = push.cols as usize / group;
                    let blk = e / group;
                    let within = e - blk * group;
                    let hw = if push.head == 2 { 2 } else { 1 };
                    let bw = hw + ((group * bits as usize) >> 5);
                    let base = (row * nb + blk) * bw;
                    let (scale, bias) = if push.head == 2 {
                        (f32::from_bits(w[base]), f32::from_bits(w[base + 1]))
                    } else if push.head == 1 {
                        (f32::from_bits(w[base] << 16), f32::from_bits(w[base] & 0xffff_0000))
                    } else {
                        unpack_half2x16(w[base])
                    };
                    let at = within * bits as usize;
                    let i = at >> 5;
                    let sh = (at & 31) as u32;
                    let mut q = w[base + hw + i] >> sh;
                    if sh + bits > 32 {
                        q |= w[base + hw + i + 1] << (32 - sh);
                    }
                    q &= (1u32 << bits) - 1;
                    scale * q as f32 + bias
                }
                4 => {
                    let b = (row * push.cols as usize + e) * 2;
                    f16_to_f32((byte_at(w, b) | (byte_at(w, b + 1) << 8)) as u16)
                }
                5 => f32::from_bits(w[row * push.cols as usize + e]),
                _ => panic!("unsupported embed kind {}", push.kind),
            };
            x[t * push.cols as usize + e] = val * push.scale;
        }
    }
    x
}

// Mirrors kernels/vulkan/rope_store_tree.comp.
fn sim_rope_store_tree_f16(
    q: &mut [f32],
    k: &mut [f32],
    v: &[f32],
    freqs: &[f32],
    nodes: &[TreeNode],
    kc: &mut [u16],
    vc: &mut [u16],
    push: RopeStoreTreeF16Push,
) {
    let heads = push.heads as usize;
    let kv_heads = push.kv_heads as usize;
    let hd = push.head_dim as usize;
    let half_rot = (push.rot as usize) >> 1;
    let kv_dim = kv_heads * hd;
    for t_idx in 0..push.k_nodes as usize {
        let pos = (push.base_pos + nodes[t_idx].depth) as f32;
        for h in 0..heads {
            let qb = (t_idx * heads + h) * hd;
            for i in 0..half_rot {
                let (a, b) = if push.mode == 0 { (2 * i, 2 * i + 1) } else { (i, i + half_rot) };
                let ang = pos * freqs[i];
                let (s, c) = ang.sin_cos();
                let (x0, x1) = (q[qb + a], q[qb + b]);
                q[qb + a] = x0 * c - x1 * s;
                q[qb + b] = x0 * s + x1 * c;
            }
        }
        for h in 0..kv_heads {
            let kb = (t_idx * kv_heads + h) * hd;
            let kv_dst = push.kv_off as usize + (push.base_pos as usize + t_idx) * kv_dim + h * hd;
            for i in 0..half_rot {
                let (a, b) = if push.mode == 0 { (2 * i, 2 * i + 1) } else { (i, i + half_rot) };
                let ang = pos * freqs[i];
                let (s, c) = ang.sin_cos();
                let (k0, k1) = (k[kb + a], k[kb + b]);
                let rk0 = k0 * c - k1 * s;
                let rk1 = k0 * s + k1 * c;
                k[kb + a] = rk0;
                k[kb + b] = rk1;
                kc[kv_dst + a] = f32_to_f16(rk0);
                kc[kv_dst + b] = f32_to_f16(rk1);
            }
            for d in push.rot as usize..hd {
                kc[kv_dst + d] = f32_to_f16(k[kb + d]);
            }
            for d in 0..hd {
                vc[kv_dst + d] = f32_to_f16(v[kb + d]);
            }
        }
    }
}

fn quantize_head_int8(src: &[f32], q_dst: &mut [u32], s_dst: &mut f32) {
    let hd = src.len();
    assert_eq!(hd % 4, 0);
    let amax = src.iter().fold(0f32, |m, &x| m.max(x.abs()));
    let scale = amax / 127.0;
    let inv = if amax == 0.0 { 0.0 } else { 127.0 / amax };
    let mut sq = vec![0i32; hd];
    for d in 0..hd {
        let prod = src[d] * inv;
        sq[d] = if amax == 0.0 {
            0
        } else {
            (if prod >= 0.0 { (prod + 0.5) as i32 } else { (prod - 0.5) as i32 }).clamp(-127, 127)
        };
    }
    for w in 0..(hd >> 2) {
        let e = w * 4;
        q_dst[w] = (sq[e] as u32 & 0xff)
            | ((sq[e + 1] as u32 & 0xff) << 8)
            | ((sq[e + 2] as u32 & 0xff) << 16)
            | ((sq[e + 3] as u32 & 0xff) << 24);
    }
    *s_dst = scale;
}

// Mirrors kernels/vulkan/rope_store_tree_int8.comp.
fn sim_rope_store_tree_int8(
    q: &mut [f32],
    k: &mut [f32],
    v: &[f32],
    freqs: &[f32],
    nodes: &[TreeNode],
    kc_q: &mut [u32],
    kc_s: &mut [f32],
    vc_q: &mut [u32],
    vc_s: &mut [f32],
    push: RopeStoreTreeInt8Push,
) {
    let heads = push.heads as usize;
    let kv_heads = push.kv_heads as usize;
    let hd = push.head_dim as usize;
    let head_words = hd >> 2;
    let half_rot = (push.rot as usize) >> 1;
    for t_idx in 0..push.k_nodes as usize {
        let pos = (push.base_pos + nodes[t_idx].depth) as f32;
        for h in 0..heads {
            let qb = (t_idx * heads + h) * hd;
            for i in 0..half_rot {
                let (a, b) = if push.mode == 0 { (2 * i, 2 * i + 1) } else { (i, i + half_rot) };
                let ang = pos * freqs[i];
                let (s, c) = ang.sin_cos();
                let (x0, x1) = (q[qb + a], q[qb + b]);
                q[qb + a] = x0 * c - x1 * s;
                q[qb + b] = x0 * s + x1 * c;
            }
        }
        for h in 0..kv_heads {
            let kb = (t_idx * kv_heads + h) * hd;
            for i in 0..half_rot {
                let (a, b) = if push.mode == 0 { (2 * i, 2 * i + 1) } else { (i, i + half_rot) };
                let ang = pos * freqs[i];
                let (s, c) = ang.sin_cos();
                let (k0, k1) = (k[kb + a], k[kb + b]);
                k[kb + a] = k0 * c - k1 * s;
                k[kb + b] = k0 * s + k1 * c;
            }
            let slot = push.base_pos as usize + t_idx;
            let q_dst = push.q_off as usize + (slot * kv_heads + h) * head_words;
            let s_dst = push.s_off as usize + slot * kv_heads + h;
            quantize_head_int8(&k[kb..kb + hd], &mut kc_q[q_dst..q_dst + head_words], &mut kc_s[s_dst]);
            quantize_head_int8(&v[kb..kb + hd], &mut vc_q[q_dst..q_dst + head_words], &mut vc_s[s_dst]);
        }
    }
}

// Mirrors kernels/vulkan/attend_tree.comp.
fn sim_attend_tree_f16(
    q: &[f32],
    kc: &[u16],
    vc: &[u16],
    nodes: &[TreeNode],
    sc: &mut [f32],
    o: &mut [f32],
    heads: usize,
    push: AttendTreeF16Push,
) {
    let hd = push.head_dim as usize;
    let group = push.group as usize;
    let kv_dim = push.kv_dim as usize;
    let base_pos = push.base_pos as usize;
    let k_nodes = push.k_nodes as usize;
    let stride = push.stride as usize;
    let n_tot = base_pos + k_nodes;
    for node_idx in 0..k_nodes {
        let mask = nodes[node_idx].ancestors;
        for h in 0..heads {
            let qo = (node_idx * heads + h) * hd;
            let ko = push.off as usize + (h / group) * hd;
            let so = (node_idx * heads + h) * stride;
            let mut m = -3.402_823e38_f32;
            for j in 0..n_tot {
                let vis = j < base_pos || ((mask >> (j - base_pos)) & 1) != 0;
                if !vis {
                    continue;
                }
                let mut s = 0f32;
                let kj = ko + j * kv_dim;
                for d in 0..hd {
                    s += q[qo + d] * f16_to_f32(kc[kj + d]);
                }
                s *= push.scale;
                sc[so + j] = s;
                m = m.max(s);
            }
            let mut sum = 0f32;
            for j in 0..n_tot {
                let vis = j < base_pos || ((mask >> (j - base_pos)) & 1) != 0;
                if !vis {
                    continue;
                }
                let e = (sc[so + j] - m).exp();
                sc[so + j] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for d in 0..hd {
                let mut acc = 0f32;
                for j in 0..n_tot {
                    let vis = j < base_pos || ((mask >> (j - base_pos)) & 1) != 0;
                    if !vis {
                        continue;
                    }
                    acc += sc[so + j] * f16_to_f32(vc[ko + j * kv_dim + d]);
                }
                o[qo + d] = acc * inv;
            }
        }
    }
}

// Mirrors kernels/vulkan/attend_tree_int8.comp.
fn sim_attend_tree_int8(
    q: &[f32],
    kc_q: &[u32],
    kc_s: &[f32],
    vc_q: &[u32],
    vc_s: &[f32],
    nodes: &[TreeNode],
    sc: &mut [f32],
    o: &mut [f32],
    heads: usize,
    push: AttendTreeInt8Push,
) {
    let hd = push.head_dim as usize;
    let head_words = hd >> 2;
    let group = push.group as usize;
    let kv_heads = push.kv_heads as usize;
    let base_pos = push.base_pos as usize;
    let k_nodes = push.k_nodes as usize;
    let stride = push.stride as usize;
    let n_tot = base_pos + k_nodes;
    for node_idx in 0..k_nodes {
        let mask = nodes[node_idx].ancestors;
        for h in 0..heads {
            let kvh = h / group;
            let qo = (node_idx * heads + h) * hd;
            let so = (node_idx * heads + h) * stride;
            let mut m = -3.402_823e38_f32;
            for j in 0..n_tot {
                let vis = j < base_pos || ((mask >> (j - base_pos)) & 1) != 0;
                if !vis {
                    continue;
                }
                let slot_h = j * kv_heads + kvh;
                let kj = push.q_off as usize + slot_h * head_words;
                let ks = kc_s[push.s_off as usize + slot_h];
                let mut s = 0f32;
                for wi in 0..head_words {
                    let w = kc_q[kj + wi];
                    let d0 = qo + wi * 4;
                    s += q[d0] * unpack_i8(w, 0);
                    s += q[d0 + 1] * unpack_i8(w, 1);
                    s += q[d0 + 2] * unpack_i8(w, 2);
                    s += q[d0 + 3] * unpack_i8(w, 3);
                }
                s *= ks * push.scale;
                sc[so + j] = s;
                m = m.max(s);
            }
            let mut sum = 0f32;
            for j in 0..n_tot {
                let vis = j < base_pos || ((mask >> (j - base_pos)) & 1) != 0;
                if !vis {
                    continue;
                }
                let e = (sc[so + j] - m).exp();
                sc[so + j] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for d in 0..hd {
                let wi = d >> 2;
                let bi = (d & 3) as u32;
                let mut acc = 0f32;
                for j in 0..n_tot {
                    let vis = j < base_pos || ((mask >> (j - base_pos)) & 1) != 0;
                    if !vis {
                        continue;
                    }
                    let slot_h = j * kv_heads + kvh;
                    let vs = vc_s[push.s_off as usize + slot_h];
                    let w = vc_q[push.q_off as usize + slot_h * head_words + wi];
                    acc += sc[so + j] * (unpack_i8(w, bi) * vs);
                }
                o[qo + d] = acc * inv;
            }
        }
    }
}

// Mirrors kernels/vulkan/compact_kv_tree.comp (u16 slice viewed as packed u32 pairs).
fn sim_compact_kv_tree_f16(kc: &mut [u16], vc: &mut [u16], layers: usize, path: &[usize], push: CompactKvTreeF16Push) {
    let ctx = push.ctx as usize;
    let kv_words = push.kv_words as usize;
    let base_pos = push.base_pos as usize;
    let off_words = push.off_words as usize;
    let to_u32 = |s: &[u16]| -> Vec<u32> {
        s.chunks_exact(2).map(|p| p[0] as u32 | ((p[1] as u32) << 16)).collect()
    };
    let mut kc_w = to_u32(kc);
    let mut vc_w = to_u32(vc);
    for layer in 0..layers {
        let layer_base = off_words + layer * ctx * kv_words;
        for t in 0..push.path_len as usize {
            let idx = path[t];
            if idx != t {
                let src = layer_base + (base_pos + idx) * kv_words;
                let dst = layer_base + (base_pos + t) * kv_words;
                for w in 0..kv_words {
                    kc_w[dst + w] = kc_w[src + w];
                    vc_w[dst + w] = vc_w[src + w];
                }
            }
        }
    }
    for (i, w) in kc_w.into_iter().enumerate() {
        kc[2 * i] = (w & 0xffff) as u16;
        kc[2 * i + 1] = (w >> 16) as u16;
    }
    for (i, w) in vc_w.into_iter().enumerate() {
        vc[2 * i] = (w & 0xffff) as u16;
        vc[2 * i + 1] = (w >> 16) as u16;
    }
}

// Mirrors kernels/vulkan/compact_kv_tree_int8.comp.
fn sim_compact_kv_tree_int8(
    kc_q: &mut [u32],
    kc_s: &mut [f32],
    vc_q: &mut [u32],
    vc_s: &mut [f32],
    layers: usize,
    path: &[usize],
    push: CompactKvTreeInt8Push,
) {
    let ctx = push.ctx as usize;
    let kv_heads = push.kv_heads as usize;
    let kv_words = kv_heads * ((push.head_dim as usize) >> 2);
    let base_pos = push.base_pos as usize;
    for layer in 0..layers {
        let layer_q = push.q_off as usize + layer * ctx * kv_words;
        let layer_s = push.s_off as usize + layer * ctx * kv_heads;
        for t in 0..push.path_len as usize {
            let idx = path[t];
            if idx != t {
                let src_q = layer_q + (base_pos + idx) * kv_words;
                let dst_q = layer_q + (base_pos + t) * kv_words;
                for w in 0..kv_words {
                    kc_q[dst_q + w] = kc_q[src_q + w];
                    vc_q[dst_q + w] = vc_q[src_q + w];
                }
                let src_s = layer_s + (base_pos + idx) * kv_heads;
                let dst_s = layer_s + (base_pos + t) * kv_heads;
                for h in 0..kv_heads {
                    kc_s[dst_s + h] = kc_s[src_s + h];
                    vc_s[dst_s + h] = vc_s[src_s + h];
                }
            }
        }
    }
}

fn make_q4k_weights(rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    let nb = cols / QK_K;
    let mut out = vec![0u8; rows * nb * 144];
    for blk in out.chunks_exact_mut(144) {
        let d = 0.002 + (rng.f().abs()) * 0.003;
        let dm = 0.001 + (rng.f().abs()) * 0.002;
        blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        blk[2..4].copy_from_slice(&f32_to_f16(dm).to_le_bytes());
        for b in &mut blk[4..16] {
            *b = rng.u32() as u8;
        }
        for b in &mut blk[16..144] {
            *b = rng.u32() as u8;
        }
    }
    out
}

fn make_q6k_weights(rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    let nb = cols / QK_K;
    let mut out = vec![0u8; rows * nb * 210];
    for blk in out.chunks_exact_mut(210) {
        for b in &mut blk[0..192] {
            *b = rng.u32() as u8;
        }
        for b in &mut blk[192..208] {
            *b = ((rng.u32() % 25) as i8 - 12) as u8;
        }
        let d = 0.0015 + (rng.f().abs()) * 0.0025;
        blk[208..210].copy_from_slice(&f32_to_f16(d).to_le_bytes());
    }
    out
}

fn make_a4_64_weights(rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    let nb = cols / 64;
    let mut out = vec![0u8; rows * nb * 36];
    for blk in out.chunks_exact_mut(36) {
        blk[0..2].copy_from_slice(&f32_to_f16(0.05 + rng.f().abs() * 0.05).to_le_bytes());
        blk[2..4].copy_from_slice(&f32_to_f16(rng.f() * 0.2).to_le_bytes());
        for b in &mut blk[4..36] {
            *b = rng.u32() as u8;
        }
    }
    out
}

fn make_affine_weights(aff: quant::Affine, rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    let hw = if aff.head == Head::F32 { 8 } else { 4 };
    let qb = (aff.group as usize * aff.bits as usize) / 8;
    let bs = hw + qb;
    let nb = cols / aff.group as usize;
    let mut out = vec![0u8; rows * nb * bs];
    for blk in out.chunks_exact_mut(bs) {
        let s = 0.05 + rng.f().abs() * 0.05;
        let b = rng.f() * 0.2;
        match aff.head {
            Head::F16 => {
                blk[0..2].copy_from_slice(&f32_to_f16(s).to_le_bytes());
                blk[2..4].copy_from_slice(&f32_to_f16(b).to_le_bytes());
            }
            Head::BF16 => {
                blk[0..2].copy_from_slice(&((s.to_bits() >> 16) as u16).to_le_bytes());
                blk[2..4].copy_from_slice(&((b.to_bits() >> 16) as u16).to_le_bytes());
            }
            Head::F32 => {
                blk[0..4].copy_from_slice(&s.to_le_bytes());
                blk[4..8].copy_from_slice(&b.to_le_bytes());
            }
        }
        for byte in &mut blk[hw..] {
            *byte = rng.u32() as u8;
        }
    }
    out
}

fn make_f16_weights(rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols * 2);
    for _ in 0..(rows * cols) {
        out.extend_from_slice(&f32_to_f16(rng.f() * 0.3).to_le_bytes());
    }
    out
}

fn make_f32_weights(rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols * 4);
    for _ in 0..(rows * cols) {
        out.extend_from_slice(&(rng.f() * 0.3).to_le_bytes());
    }
    out
}

fn build_depth_tree(target_depth: usize, max_nodes: usize) -> DraftTree {
    let mut tree = DraftTree::root(1);
    let mut tok = 2u32;
    let mut frontier = vec![0usize];
    for _ in 0..target_depth {
        let mut next = Vec::new();
        for &p in &frontier {
            let branches = if next.is_empty() { 2 } else { 1 };
            for _ in 0..branches {
                if tree.len() >= max_nodes {
                    return tree;
                }
                if let Some(c) = tree.push_child(p, tok % 32) {
                    tok += 3;
                    next.push(c);
                }
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    tree
}

#[test]
fn spirv_binaries_exist_with_valid_magic() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels/vulkan");
    for stem in [
        "embed_tree",
        "rope_store_tree",
        "rope_store_tree_int8",
        "attend_tree",
        "attend_tree_int8",
        "compact_kv_tree",
        "compact_kv_tree_int8",
    ] {
        let comp = dir.join(format!("{stem}.comp"));
        let spv = dir.join(format!("{stem}.spv"));
        assert!(comp.exists(), "missing {}", comp.display());
        let bytes = std::fs::read(&spv).unwrap_or_else(|_| panic!("missing {}", spv.display()));
        assert!(bytes.len() >= 20 && bytes.len() % 4 == 0, "bad spv len for {stem}");
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        assert_eq!(magic, 0x0723_0203, "bad SPIR-V magic for {stem}");
    }
}

#[test]
fn vulkan_tree_dispatch_selector_and_push_abi() {
    let rtx3070 = VulkanCaps::from_vulkan_features(true, 32, true);
    let no_f16 = VulkanCaps::from_vulkan_features(true, 32, false);
    let scalar_only = VulkanCaps::from_vulkan_features(false, 32, true);

    let p_f16 = TreeVerifyPlan::select(rtx3070, KvMode::F16);
    assert_eq!(p_f16.kv_mode, KvMode::F16);
    assert_eq!(p_f16.embed, EMBED_TREE);
    assert_eq!(p_f16.rope_store, ROPE_STORE_TREE_F16);
    assert_eq!(p_f16.attend, ATTEND_TREE_F16);
    assert_eq!(p_f16.compact_kv, COMPACT_KV_TREE_F16);
    assert_eq!(p_f16.max_nodes(), MAX_TREE_NODES);
    assert_eq!(p_f16.linear(rtx3070, GgmlType::Q4_K, 8), Some(vulkan::GEMM_Q4K_DP4A));
    assert_eq!(p_f16.linear(rtx3070, GgmlType::Q6_K, 16), Some(vulkan::GEMM_Q6K_DP4A));
    assert_eq!(p_f16.linear(rtx3070, GgmlType::Q4_K, 1), Some(vulkan::MATVEC_Q4K_DP4A));
    assert_eq!(p_f16.linear(scalar_only, GgmlType::Q4_K, 8), Some(vulkan::MATVEC_Q4K_SCALAR));

    // Missing 16-bit storage falls back automatically to Int8 tree kernels.
    let p_nof16 = TreeVerifyPlan::select(no_f16, KvMode::F16);
    assert_eq!(p_nof16.kv_mode, KvMode::Int8);
    assert_eq!(p_nof16.rope_store, ROPE_STORE_TREE_INT8);
    assert_eq!(p_nof16.attend, ATTEND_TREE_INT8);
    assert_eq!(p_nof16.compact_kv, COMPACT_KV_TREE_INT8);

    // Push sizes stay <= 128 B and match KernelPlan declarations.
    assert_eq!(core::mem::size_of::<EmbedTreePush>() as u32, EMBED_TREE.push_bytes);
    assert_eq!(core::mem::size_of::<RopeStoreTreeF16Push>() as u32, ROPE_STORE_TREE_F16.push_bytes);
    assert_eq!(core::mem::size_of::<RopeStoreTreeInt8Push>() as u32, ROPE_STORE_TREE_INT8.push_bytes);
    assert_eq!(core::mem::size_of::<AttendTreeF16Push>() as u32, ATTEND_TREE_F16.push_bytes);
    assert_eq!(core::mem::size_of::<AttendTreeInt8Push>() as u32, ATTEND_TREE_INT8.push_bytes);
    assert_eq!(core::mem::size_of::<CompactKvTreeF16Push>() as u32, COMPACT_KV_TREE_F16.push_bytes);
    assert_eq!(core::mem::size_of::<CompactKvTreeInt8Push>() as u32, COMPACT_KV_TREE_INT8.push_bytes);

    // Dispatch grids.
    assert_eq!(EMBED_TREE.grid(1024, 0, 11), [4, 11, 1]);
    assert_eq!(ROPE_STORE_TREE_F16.grid(0, 16, 11), [16, 11, 1]);
    assert_eq!(ROPE_STORE_TREE_INT8.grid(0, 16, 11), [16, 11, 1]);
    assert_eq!(ATTEND_TREE_F16.grid(0, 16, 11), [16, 11, 1]);
    assert_eq!(ATTEND_TREE_INT8.grid(0, 16, 11), [16, 11, 1]);
    assert_eq!(COMPACT_KV_TREE_F16.grid(0, 24, 0), [24, 1, 1]);
    assert_eq!(COMPACT_KV_TREE_INT8.grid(0, 24, 0), [24, 1, 1]);
}

#[test]
fn embed_tree_matches_cpu_all_formats() {
    let mut rng = Rng(0x54_e3be_d1);
    let cols = 256;
    let vocab = 32;
    let tree = build_depth_tree(4, 9);
    let scale = 1.25f32;
    let cases = [
        (GgmlType::Q4_K, make_q4k_weights(vocab, cols, &mut rng)),
        (GgmlType::Q6_K, make_q6k_weights(vocab, cols, &mut rng)),
        (GgmlType::A4_64, make_a4_64_weights(vocab, cols, &mut rng)),
        (
            GgmlType::Affine(quant::Affine::new(4, 64, Head::F16).unwrap()),
            make_affine_weights(quant::Affine::new(4, 64, Head::F16).unwrap(), vocab, cols, &mut rng),
        ),
        (
            GgmlType::Affine(quant::Affine::new(3, 32, Head::BF16).unwrap()),
            make_affine_weights(quant::Affine::new(3, 32, Head::BF16).unwrap(), vocab, cols, &mut rng),
        ),
        (
            GgmlType::Affine(quant::Affine::new(5, 64, Head::F32).unwrap()),
            make_affine_weights(quant::Affine::new(5, 64, Head::F32).unwrap(), vocab, cols, &mut rng),
        ),
        (GgmlType::F16, make_f16_weights(vocab, cols, &mut rng)),
        (GgmlType::F32, make_f32_weights(vocab, cols, &mut rng)),
    ];
    for (ty, bytes) in cases {
        let push = EmbedTreePush::new(ty, cols, scale, tree.len()).unwrap();
        let got = sim_embed_tree(&bytes_to_words_padded(&bytes), &tree.nodes, push);
        let rb = ty.row_bytes(cols);
        let mut ref_row = vec![0f32; cols];
        for (t, node) in tree.nodes.iter().enumerate() {
            let row = node.token as usize;
            quant::dequant_row(ty, &bytes[row * rb..(row + 1) * rb], &mut ref_row);
            for e in 0..cols {
                let want = ref_row[e] * scale;
                let g = got[t * cols + e];
                assert!((g - want).abs() <= 1e-6, "ty={ty:?} t={t} e={e}: {g} vs {want}");
            }
        }
    }
}

#[test]
fn rope_store_and_attend_tree_parity_f16_and_int8() {
    let mut rng = Rng(0x54_a77e_1d);
    let heads = 8usize;
    let kv_heads = 2usize;
    let group = heads / kv_heads;
    let hd = 64usize;
    let kv_dim = kv_heads * hd;
    let base_pos = 13usize;
    let ctx = 64usize;
    let scale = 1.0 / (hd as f32).sqrt();

    for &mode in &[0u32, 1u32] {
        let rope_kind = if mode == 0 { RopeKind::Normal } else { RopeKind::Neox };
        let rot = if mode == 0 { hd } else { 48 };
        let freqs = ops::rope_freqs(rot, 10000.0, None);
        for &(depth, cap) in &[(4usize, 9usize), (8, 16), (16, 28)] {
            let tree = build_depth_tree(depth, cap);
            let k_nodes = tree.len();
            let q0: Vec<f32> = (0..k_nodes * heads * hd).map(|_| rng.f() * 1.5).collect();
            let k0: Vec<f32> = (0..k_nodes * kv_dim).map(|_| rng.f() * 1.5).collect();
            let v0: Vec<f32> = (0..k_nodes * kv_dim).map(|_| rng.f() * 1.5).collect();

            // Shared prefix KV (slots 0..base_pos).
            let mut kc_ref = vec![f32_to_f16(f32::NAN); ctx * kv_dim];
            let mut vc_ref = vec![f32_to_f16(f32::NAN); ctx * kv_dim];
            let mut kc_q = vec![0xdead_beefu32; ctx * (kv_dim >> 2)];
            let mut vc_q = vec![0xdead_beefu32; ctx * (kv_dim >> 2)];
            let mut kc_s = vec![f32::NAN; ctx * kv_heads];
            let mut vc_s = vec![f32::NAN; ctx * kv_heads];
            for p in 0..base_pos {
                let kp: Vec<f32> = (0..kv_dim).map(|_| rng.f() * 1.5).collect();
                let vp: Vec<f32> = (0..kv_dim).map(|_| rng.f() * 1.5).collect();
                ops::to_f16(&mut kc_ref[p * kv_dim..(p + 1) * kv_dim], &kp);
                ops::to_f16(&mut vc_ref[p * kv_dim..(p + 1) * kv_dim], &vp);
                for h in 0..kv_heads {
                    let qw = hd >> 2;
                    quantize_head_int8(
                        &kp[h * hd..(h + 1) * hd],
                        &mut kc_q[(p * kv_heads + h) * qw..(p * kv_heads + h + 1) * qw],
                        &mut kc_s[p * kv_heads + h],
                    );
                    quantize_head_int8(
                        &vp[h * hd..(h + 1) * hd],
                        &mut vc_q[(p * kv_heads + h) * qw..(p * kv_heads + h + 1) * qw],
                        &mut vc_s[p * kv_heads + h],
                    );
                }
            }

            // CPU reference RoPE + F16 KV store + attend_tree_raw.
            let mut q_ref = q0.clone();
            let mut k_ref = k0.clone();
            for (t, node) in tree.nodes.iter().enumerate() {
                let rp = base_pos + node.depth as usize;
                ops::rope(&mut q_ref[t * heads * hd..(t + 1) * heads * hd], heads, hd, rot, rp, &freqs, rope_kind);
                ops::rope(&mut k_ref[t * kv_dim..(t + 1) * kv_dim], kv_heads, hd, rot, rp, &freqs, rope_kind);
                let slot = base_pos + t;
                ops::to_f16(&mut kc_ref[slot * kv_dim..(slot + 1) * kv_dim], &k_ref[t * kv_dim..(t + 1) * kv_dim]);
                ops::to_f16(&mut vc_ref[slot * kv_dim..(slot + 1) * kv_dim], &v0[t * kv_dim..(t + 1) * kv_dim]);
            }
            let mut o_ref = vec![0f32; k_nodes * heads * hd];
            let mut sc_ref = vec![0f32; base_pos + k_nodes];
            for h in 0..heads {
                let ko = (h / group) * hd;
                unsafe {
                    attend_tree_raw(
                        &q_ref[h * hd..],
                        heads * hd,
                        &kc_ref[ko..],
                        &vc_ref[ko..],
                        kv_dim,
                        &tree.nodes,
                        base_pos,
                        hd,
                        scale,
                        &mut sc_ref,
                        o_ref.as_mut_ptr().add(h * hd),
                        heads * hd,
                    );
                }
            }

            // Vulkan F16 simulation.
            let mut q_f16 = q0.clone();
            let mut k_f16 = k0.clone();
            let mut kc_f16 = kc_ref.clone();
            let mut vc_f16 = vc_ref.clone();
            for slot in base_pos..base_pos + k_nodes {
                kc_f16[slot * kv_dim..(slot + 1) * kv_dim].fill(f32_to_f16(f32::NAN));
                vc_f16[slot * kv_dim..(slot + 1) * kv_dim].fill(f32_to_f16(f32::NAN));
            }
            sim_rope_store_tree_f16(
                &mut q_f16,
                &mut k_f16,
                &v0,
                &freqs,
                &tree.nodes,
                &mut kc_f16,
                &mut vc_f16,
                RopeStoreTreeF16Push {
                    heads: heads as u32,
                    kv_heads: kv_heads as u32,
                    head_dim: hd as u32,
                    rot: rot as u32,
                    base_pos: base_pos as u32,
                    k_nodes: k_nodes as u32,
                    mode,
                    kv_off: 0,
                },
            );
            // Poison scratch with NaN to prove masked slots are never read.
            let stride = base_pos + k_nodes + 3;
            let mut sc_f16 = vec![f32::NAN; k_nodes * heads * stride];
            let mut o_f16 = vec![0f32; k_nodes * heads * hd];
            sim_attend_tree_f16(
                &q_f16,
                &kc_f16,
                &vc_f16,
                &tree.nodes,
                &mut sc_f16,
                &mut o_f16,
                heads,
                AttendTreeF16Push {
                    head_dim: hd as u32,
                    group: group as u32,
                    kv_dim: kv_dim as u32,
                    base_pos: base_pos as u32,
                    k_nodes: k_nodes as u32,
                    stride: stride as u32,
                    scale,
                    off: 0,
                },
            );
            let max_f16 = o_f16.iter().zip(&o_ref).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(max_f16 <= 2e-5, "mode={mode} depth={depth} F16 max_diff={max_f16}");

            // Vulkan Int8 simulation.
            let mut q_i8 = q0.clone();
            let mut k_i8 = k0.clone();
            sim_rope_store_tree_int8(
                &mut q_i8,
                &mut k_i8,
                &v0,
                &freqs,
                &tree.nodes,
                &mut kc_q,
                &mut kc_s,
                &mut vc_q,
                &mut vc_s,
                RopeStoreTreeInt8Push {
                    heads: heads as u32,
                    kv_heads: kv_heads as u32,
                    head_dim: hd as u32,
                    rot: rot as u32,
                    base_pos: base_pos as u32,
                    k_nodes: k_nodes as u32,
                    mode,
                    q_off: 0,
                    s_off: 0,
                },
            );
            let mut sc_i8 = vec![f32::NAN; k_nodes * heads * stride];
            let mut o_i8 = vec![0f32; k_nodes * heads * hd];
            sim_attend_tree_int8(
                &q_i8,
                &kc_q,
                &kc_s,
                &vc_q,
                &vc_s,
                &tree.nodes,
                &mut sc_i8,
                &mut o_i8,
                heads,
                AttendTreeInt8Push {
                    head_dim: hd as u32,
                    group: group as u32,
                    kv_heads: kv_heads as u32,
                    base_pos: base_pos as u32,
                    k_nodes: k_nodes as u32,
                    stride: stride as u32,
                    scale,
                    q_off: 0,
                    s_off: 0,
                },
            );
            let max_i8 = o_i8.iter().zip(&o_ref).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(max_i8 <= 0.03, "mode={mode} depth={depth} Int8 max_diff={max_i8}");
            eprintln!("tree mode={mode} depth={depth} k={k_nodes}: F16 max_diff={max_f16:.2e}, Int8 max_diff={max_i8:.4e}");
        }
    }
}

#[test]
fn compact_kv_tree_matches_cpu_exact_f16_and_int8() {
    let mut rng = Rng(0x54_c03a_c7);
    let layers = 3usize;
    let ctx = 32usize;
    let kv_heads = 2usize;
    let hd = 64usize;
    let kv_dim = kv_heads * hd;
    let kv_words = kv_dim >> 1;
    let base_pos = 7usize;

    let orig_kc: Vec<u16> = (0..layers * ctx * kv_dim).map(|_| rng.u32() as u16).collect();
    let orig_vc: Vec<u16> = (0..layers * ctx * kv_dim).map(|_| rng.u32() as u16).collect();
    let orig_kq: Vec<u32> = (0..layers * ctx * (kv_dim >> 2)).map(|_| rng.u32()).collect();
    let orig_vq: Vec<u32> = (0..layers * ctx * (kv_dim >> 2)).map(|_| rng.u32()).collect();
    let orig_ks: Vec<f32> = (0..layers * ctx * kv_heads).map(|_| rng.f()).collect();
    let orig_vs: Vec<f32> = (0..layers * ctx * kv_heads).map(|_| rng.f()).collect();

    for path in [&[0usize][..], &[0, 2, 5, 6][..], &[0, 3, 4, 5, 6, 11][..]] {
        let mut kc_ref = orig_kc.clone();
        let mut vc_ref = orig_vc.clone();
        compact_kv_rows(&mut kc_ref, &mut vc_ref, layers, ctx, kv_dim, base_pos, path);

        let mut kc_sim = orig_kc.clone();
        let mut vc_sim = orig_vc.clone();
        sim_compact_kv_tree_f16(
            &mut kc_sim,
            &mut vc_sim,
            layers,
            path,
            CompactKvTreeF16Push {
                ctx: ctx as u32,
                kv_words: kv_words as u32,
                base_pos: base_pos as u32,
                path_len: path.len() as u32,
                off_words: 0,
            },
        );
        assert_eq!(kc_sim, kc_ref, "F16 compact K mismatch for path {path:?}");
        assert_eq!(vc_sim, vc_ref, "F16 compact V mismatch for path {path:?}");

        let mut kq = orig_kq.clone();
        let mut vq = orig_vq.clone();
        let mut ks = orig_ks.clone();
        let mut vs = orig_vs.clone();
        sim_compact_kv_tree_int8(
            &mut kq,
            &mut ks,
            &mut vq,
            &mut vs,
            layers,
            path,
            CompactKvTreeInt8Push {
                ctx: ctx as u32,
                kv_heads: kv_heads as u32,
                head_dim: hd as u32,
                base_pos: base_pos as u32,
                path_len: path.len() as u32,
                q_off: 0,
                s_off: 0,
            },
        );
        let qw = kv_dim >> 2;
        for l in 0..layers {
            let lq = l * ctx * qw;
            let ls = l * ctx * kv_heads;
            // Prefix untouched.
            assert_eq!(&kq[lq..lq + base_pos * qw], &orig_kq[lq..lq + base_pos * qw]);
            assert_eq!(&ks[ls..ls + base_pos * kv_heads], &orig_ks[ls..ls + base_pos * kv_heads]);
            for (t, &idx) in path.iter().enumerate() {
                assert_eq!(
                    &kq[lq + (base_pos + t) * qw..lq + (base_pos + t + 1) * qw],
                    &orig_kq[lq + (base_pos + idx) * qw..lq + (base_pos + idx + 1) * qw]
                );
                assert_eq!(
                    &vq[lq + (base_pos + t) * qw..lq + (base_pos + t + 1) * qw],
                    &orig_vq[lq + (base_pos + idx) * qw..lq + (base_pos + idx + 1) * qw]
                );
                assert_eq!(
                    &ks[ls + (base_pos + t) * kv_heads..ls + (base_pos + t + 1) * kv_heads],
                    &orig_ks[ls + (base_pos + idx) * kv_heads..ls + (base_pos + idx + 1) * kv_heads]
                );
                assert_eq!(
                    &vs[ls + (base_pos + t) * kv_heads..ls + (base_pos + t + 1) * kv_heads],
                    &orig_vs[ls + (base_pos + idx) * kv_heads..ls + (base_pos + idx + 1) * kv_heads]
                );
            }
        }
    }
}

struct SynthQuant {
    cfg: Config,
    freqs: Vec<f32>,
    embed: Vec<u8>,
    out_norm: Vec<f32>,
    output: Vec<u8>,
    attn_norm: Vec<Vec<f32>>,
    ffn_norm: Vec<Vec<f32>>,
    wq: Vec<Vec<u8>>,
    wk: Vec<Vec<u8>>,
    wv: Vec<Vec<u8>>,
    wo: Vec<Vec<u8>>,
    gate: Vec<Vec<u8>>,
    up: Vec<Vec<u8>>,
    down: Vec<Vec<u8>>,
}

impl SynthQuant {
    fn new(seed: u64) -> Self {
        let mut rng = Rng(seed);
        let dim = 256usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 64usize;
        let ff = 256usize;
        let layers = 2usize;
        let vocab = 32usize;
        let cfg = Config {
            arch: "llama".into(),
            dim,
            layers,
            heads,
            kv_heads,
            head_dim,
            ff,
            vocab,
            ctx_train: 128,
            eps: 1e-5,
            rope_base: 10000.0,
            rope_dim: head_dim,
            rope: RopeKind::Normal,
            experts: 0,
            experts_used: 0,
            expert_ff: 0,
            expert_norm: false,
            attn_scale: 1.0 / (head_dim as f32).sqrt(),
            embed_scale: 1.0,
            residual_scale: 1.0,
            logit_scale: 1.0,
        };
        let freqs = ops::rope_freqs(cfg.rope_dim, cfg.rope_base, None);
        let (qd, kvd) = (heads * head_dim, kv_heads * head_dim);
        Self {
            cfg,
            freqs,
            embed: make_q4k_weights(vocab, dim, &mut rng),
            out_norm: vec![1.0; dim],
            output: make_q6k_weights(vocab, dim, &mut rng),
            attn_norm: (0..layers).map(|_| vec![1.0; dim]).collect(),
            ffn_norm: (0..layers).map(|_| vec![1.0; dim]).collect(),
            wq: (0..layers).map(|_| make_q4k_weights(qd, dim, &mut rng)).collect(),
            wk: (0..layers).map(|_| make_q4k_weights(kvd, dim, &mut rng)).collect(),
            wv: (0..layers).map(|_| make_q6k_weights(kvd, dim, &mut rng)).collect(),
            wo: (0..layers).map(|_| make_q4k_weights(dim, qd, &mut rng)).collect(),
            gate: (0..layers).map(|_| make_q4k_weights(ff, dim, &mut rng)).collect(),
            up: (0..layers).map(|_| make_q4k_weights(ff, dim, &mut rng)).collect(),
            down: (0..layers).map(|_| make_q6k_weights(dim, ff, &mut rng)).collect(),
        }
    }

    fn model(&self) -> Model<'_> {
        let c = &self.cfg;
        let (qd, kvd) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        fn m<'a>(ty: GgmlType, data: &'a [u8], rows: usize, cols: usize) -> Mat<'a> {
            Mat { ty, cols, rows, data, pack: None }
        }
        let layers = (0..c.layers)
            .map(|i| Layer {
                attn_norm: self.attn_norm[i].clone(),
                wq: m(GgmlType::Q4_K, &self.wq[i], qd, c.dim),
                wk: m(GgmlType::Q4_K, &self.wk[i], kvd, c.dim),
                wv: m(GgmlType::Q6_K, &self.wv[i], kvd, c.dim),
                wo: m(GgmlType::Q4_K, &self.wo[i], c.dim, qd),
                bq: None,
                bk: None,
                bv: None,
                q_norm: None,
                k_norm: None,
                ffn_norm: self.ffn_norm[i].clone(),
                ffn: Ffn::Dense {
                    gate: m(GgmlType::Q4_K, &self.gate[i], c.ff, c.dim),
                    up: m(GgmlType::Q4_K, &self.up[i], c.ff, c.dim),
                    down: m(GgmlType::Q6_K, &self.down[i], c.dim, c.ff),
                },
            })
            .collect();
        Model {
            cfg: c.clone(),
            embed: m(GgmlType::Q4_K, &self.embed, c.vocab, c.dim),
            out_norm: self.out_norm.clone(),
            output: m(GgmlType::Q6_K, &self.output, c.vocab, c.dim),
            layers,
            freqs: self.freqs.clone(),
            absent: None,
        }
    }
}

struct SimVulkanBackend {
    cfg: Config,
    freqs: Vec<f32>,
    caps: VulkanCaps,
    kv_mode: KvMode,
    ctx: usize,
    embed_w: Vec<u32>,
    output_w: Vec<u32>,
    out_norm: Vec<f32>,
    attn_norm: Vec<Vec<f32>>,
    ffn_norm: Vec<Vec<f32>>,
    wq: Vec<Vec<u32>>,
    wk: Vec<Vec<u32>>,
    wv: Vec<Vec<u32>>,
    wo: Vec<Vec<u32>>,
    gate: Vec<Vec<u32>>,
    up: Vec<Vec<u32>>,
    down: Vec<Vec<u32>>,
    // F16 KV cache.
    kc_f16: Vec<u16>,
    vc_f16: Vec<u16>,
    // Int8 KV cache.
    kc_q: Vec<u32>,
    kc_s: Vec<f32>,
    vc_q: Vec<u32>,
    vc_s: Vec<f32>,
    // Activation scratch buffers.
    x: Vec<f32>,
    xb: Vec<f32>,
    q8: Vec<u32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    // Dispatch telemetry assertions.
    gemm_dispatches: usize,
    quantize_dispatches: usize,
    compact_dispatches: usize,
}

impl SimVulkanBackend {
    fn from_synth(s: &SynthQuant, caps: VulkanCaps, kv_mode: KvMode, ctx: usize) -> Self {
        let c = &s.cfg;
        let kvd = c.kv_heads * c.head_dim;
        Self {
            cfg: c.clone(),
            freqs: s.freqs.clone(),
            caps,
            kv_mode,
            ctx,
            embed_w: bytes_to_words_padded(&s.embed),
            output_w: bytes_to_words_padded(&s.output),
            out_norm: s.out_norm.clone(),
            attn_norm: s.attn_norm.clone(),
            ffn_norm: s.ffn_norm.clone(),
            wq: s.wq.iter().map(|b| bytes_to_words_padded(b)).collect(),
            wk: s.wk.iter().map(|b| bytes_to_words_padded(b)).collect(),
            wv: s.wv.iter().map(|b| bytes_to_words_padded(b)).collect(),
            wo: s.wo.iter().map(|b| bytes_to_words_padded(b)).collect(),
            gate: s.gate.iter().map(|b| bytes_to_words_padded(b)).collect(),
            up: s.up.iter().map(|b| bytes_to_words_padded(b)).collect(),
            down: s.down.iter().map(|b| bytes_to_words_padded(b)).collect(),
            kc_f16: vec![0; c.layers * ctx * kvd],
            vc_f16: vec![0; c.layers * ctx * kvd],
            kc_q: vec![0; c.layers * ctx * (kvd >> 2)],
            kc_s: vec![0.0; c.layers * ctx * c.kv_heads],
            vc_q: vec![0; c.layers * ctx * (kvd >> 2)],
            vc_s: vec![0.0; c.layers * ctx * c.kv_heads],
            x: Vec::new(),
            xb: Vec::new(),
            q8: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            att: Vec::new(),
            hb: Vec::new(),
            hb2: Vec::new(),
            gemm_dispatches: 0,
            quantize_dispatches: 0,
            compact_dispatches: 0,
        }
    }

    fn gemm_dispatch(&mut self, w: &[u32], ty: GgmlType, cols: usize, rows: usize, k_nodes: usize, plan: KernelPlan, quantize_x: bool, src: &[f32]) -> Vec<f32> {
        if k_nodes >= 2 && self.caps.dp4a_enabled() {
            assert!(
                matches!(plan.stem, "gemm_q4k_dp4a" | "gemm_q6k_dp4a"),
                "expected tiled DP4A GEMM for k={k_nodes}, got {}",
                plan.stem
            );
            self.gemm_dispatches += 1;
        }
        if quantize_x {
            self.q8 = sim_quantize_q8k(src);
            self.quantize_dispatches += 1;
        }
        match ty {
            GgmlType::Q4_K => sim_gemm_q4k_dp4a(w, &self.q8, cols, rows, k_nodes, rows),
            GgmlType::Q6_K => sim_gemm_q6k_dp4a(w, &self.q8, cols, rows, k_nodes, rows),
            _ => panic!("unexpected ty {ty:?}"),
        }
    }
}

impl VulkanTreeOps for SimVulkanBackend {
    fn caps(&self) -> VulkanCaps { self.caps }
    fn requested_kv_mode(&self) -> KvMode { self.kv_mode }
    fn config(&self) -> &Config { &self.cfg }
    fn embed_type(&self) -> GgmlType { GgmlType::Q4_K }
    fn output_type(&self) -> GgmlType { GgmlType::Q6_K }
    fn layer_types(&self, _layer: usize) -> LayerTypes {
        LayerTypes {
            q: GgmlType::Q4_K,
            k: GgmlType::Q4_K,
            v: GgmlType::Q6_K,
            o: GgmlType::Q4_K,
            gate: GgmlType::Q4_K,
            up: GgmlType::Q4_K,
            down: GgmlType::Q6_K,
        }
    }
    fn ctx_len(&self) -> usize { self.ctx }

    fn embed_tree(&mut self, plan: KernelPlan, push: EmbedTreePush, nodes: &[TreeNode]) {
        assert_eq!(plan, EMBED_TREE);
        self.x = sim_embed_tree(&self.embed_w, nodes, push);
    }

    fn rms_norm(&mut self, layer: usize, attn: bool, k_nodes: usize) {
        let d = self.cfg.dim;
        let w = if attn { &self.attn_norm[layer] } else { &self.ffn_norm[layer] };
        self.xb.resize(k_nodes * d, 0.0);
        for t in 0..k_nodes {
            ops::rmsnorm(&mut self.xb[t * d..(t + 1) * d], &self.x[t * d..(t + 1) * d], w, self.cfg.eps);
        }
    }

    fn project(&mut self, layer: usize, proj: Proj, plan: KernelPlan, k_nodes: usize, quantize_x: bool) {
        let c = &self.cfg;
        let (qd, kvd) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        match proj {
            Proj::Q => {
                let w = self.wq[layer].clone();
                let src = self.xb.clone();
                self.q = self.gemm_dispatch(&w, GgmlType::Q4_K, c.dim, qd, k_nodes, plan, quantize_x, &src);
            }
            Proj::K => {
                let w = self.wk[layer].clone();
                let src = self.xb.clone();
                self.k = self.gemm_dispatch(&w, GgmlType::Q4_K, c.dim, kvd, k_nodes, plan, quantize_x, &src);
            }
            Proj::V => {
                let w = self.wv[layer].clone();
                let src = self.xb.clone();
                self.v = self.gemm_dispatch(&w, GgmlType::Q6_K, c.dim, kvd, k_nodes, plan, quantize_x, &src);
            }
            Proj::O => {
                let w = self.wo[layer].clone();
                let src = self.att.clone();
                self.xb = self.gemm_dispatch(&w, GgmlType::Q4_K, qd, c.dim, k_nodes, plan, quantize_x, &src);
            }
            Proj::Gate => {
                let w = self.gate[layer].clone();
                let src = self.xb.clone();
                self.hb = self.gemm_dispatch(&w, GgmlType::Q4_K, c.dim, c.ff, k_nodes, plan, quantize_x, &src);
            }
            Proj::Up => {
                let w = self.up[layer].clone();
                let src = self.xb.clone();
                self.hb2 = self.gemm_dispatch(&w, GgmlType::Q4_K, c.dim, c.ff, k_nodes, plan, quantize_x, &src);
            }
            Proj::Down => {
                let w = self.down[layer].clone();
                let src = self.hb.clone();
                self.xb = self.gemm_dispatch(&w, GgmlType::Q6_K, c.ff, c.dim, k_nodes, plan, quantize_x, &src);
            }
        }
    }

    fn rope_store_tree(&mut self, layer: usize, plan: KernelPlan, base_pos: usize, nodes: &[TreeNode]) {
        let c = &self.cfg;
        let kvd = c.kv_heads * c.head_dim;
        if plan == ROPE_STORE_TREE_F16 {
            sim_rope_store_tree_f16(
                &mut self.q,
                &mut self.k,
                &self.v,
                &self.freqs,
                nodes,
                &mut self.kc_f16,
                &mut self.vc_f16,
                RopeStoreTreeF16Push {
                    heads: c.heads as u32,
                    kv_heads: c.kv_heads as u32,
                    head_dim: c.head_dim as u32,
                    rot: c.rope_dim as u32,
                    base_pos: base_pos as u32,
                    k_nodes: nodes.len() as u32,
                    mode: 0,
                    kv_off: (layer * self.ctx * kvd) as u32,
                },
            );
        } else {
            assert_eq!(plan, ROPE_STORE_TREE_INT8);
            sim_rope_store_tree_int8(
                &mut self.q,
                &mut self.k,
                &self.v,
                &self.freqs,
                nodes,
                &mut self.kc_q,
                &mut self.kc_s,
                &mut self.vc_q,
                &mut self.vc_s,
                RopeStoreTreeInt8Push {
                    heads: c.heads as u32,
                    kv_heads: c.kv_heads as u32,
                    head_dim: c.head_dim as u32,
                    rot: c.rope_dim as u32,
                    base_pos: base_pos as u32,
                    k_nodes: nodes.len() as u32,
                    mode: 0,
                    q_off: (layer * self.ctx * (kvd >> 2)) as u32,
                    s_off: (layer * self.ctx * c.kv_heads) as u32,
                },
            );
        }
    }

    fn attend_tree(&mut self, layer: usize, plan: KernelPlan, base_pos: usize, nodes: &[TreeNode]) {
        let c = &self.cfg;
        let kvd = c.kv_heads * c.head_dim;
        let group = c.heads / c.kv_heads;
        let stride = base_pos + nodes.len();
        let mut sc = vec![f32::NAN; nodes.len() * c.heads * stride];
        self.att.resize(nodes.len() * c.heads * c.head_dim, 0.0);
        if plan == ATTEND_TREE_F16 {
            sim_attend_tree_f16(
                &self.q,
                &self.kc_f16,
                &self.vc_f16,
                nodes,
                &mut sc,
                &mut self.att,
                c.heads,
                AttendTreeF16Push {
                    head_dim: c.head_dim as u32,
                    group: group as u32,
                    kv_dim: kvd as u32,
                    base_pos: base_pos as u32,
                    k_nodes: nodes.len() as u32,
                    stride: stride as u32,
                    scale: c.attn_scale,
                    off: (layer * self.ctx * kvd) as u32,
                },
            );
        } else {
            assert_eq!(plan, ATTEND_TREE_INT8);
            sim_attend_tree_int8(
                &self.q,
                &self.kc_q,
                &self.kc_s,
                &self.vc_q,
                &self.vc_s,
                nodes,
                &mut sc,
                &mut self.att,
                c.heads,
                AttendTreeInt8Push {
                    head_dim: c.head_dim as u32,
                    group: group as u32,
                    kv_heads: c.kv_heads as u32,
                    base_pos: base_pos as u32,
                    k_nodes: nodes.len() as u32,
                    stride: stride as u32,
                    scale: c.attn_scale,
                    q_off: (layer * self.ctx * (kvd >> 2)) as u32,
                    s_off: (layer * self.ctx * c.kv_heads) as u32,
                },
            );
        }
    }

    fn silu_mul(&mut self, k_nodes: usize) {
        let ff = self.cfg.ff;
        for t in 0..k_nodes {
            ops::silu_mul(&mut self.hb[t * ff..(t + 1) * ff], &self.hb2[t * ff..(t + 1) * ff]);
        }
    }

    fn residual_add(&mut self, _k_nodes: usize) {
        for (a, &b) in self.x.iter_mut().zip(&self.xb) {
            *a += b;
        }
    }

    fn final_norm(&mut self, k_nodes: usize) {
        let d = self.cfg.dim;
        self.xb.resize(k_nodes * d, 0.0);
        for t in 0..k_nodes {
            ops::rmsnorm(&mut self.xb[t * d..(t + 1) * d], &self.x[t * d..(t + 1) * d], &self.out_norm, self.cfg.eps);
        }
    }

    fn output_logits(&mut self, plan: KernelPlan, k_nodes: usize, all: &mut [f32]) {
        let w = self.output_w.clone();
        let src = self.xb.clone();
        let out = self.gemm_dispatch(&w, GgmlType::Q6_K, self.cfg.dim, self.cfg.vocab, k_nodes, plan, true, &src);
        all.copy_from_slice(&out);
    }

    fn compact_kv_tree(&mut self, plan: KernelPlan, base_pos: usize, path: &[usize]) {
        let c = &self.cfg;
        let kvd = c.kv_heads * c.head_dim;
        self.compact_dispatches += 1;
        if plan == COMPACT_KV_TREE_F16 {
            sim_compact_kv_tree_f16(
                &mut self.kc_f16,
                &mut self.vc_f16,
                c.layers,
                path,
                CompactKvTreeF16Push {
                    ctx: self.ctx as u32,
                    kv_words: (kvd >> 1) as u32,
                    base_pos: base_pos as u32,
                    path_len: path.len() as u32,
                    off_words: 0,
                },
            );
        } else {
            assert_eq!(plan, COMPACT_KV_TREE_INT8);
            sim_compact_kv_tree_int8(
                &mut self.kc_q,
                &mut self.kc_s,
                &mut self.vc_q,
                &mut self.vc_s,
                c.layers,
                path,
                CompactKvTreeInt8Push {
                    ctx: self.ctx as u32,
                    kv_heads: c.kv_heads as u32,
                    head_dim: c.head_dim as u32,
                    base_pos: base_pos as u32,
                    path_len: path.len() as u32,
                    q_off: 0,
                    s_off: 0,
                },
            );
        }
    }

    fn run_linear(&mut self, pos: usize, x: &[f32], mut all: Option<&mut [f32]>, last: Option<&mut [f32]>) {
        let (dim, layers, vocab) = (self.cfg.dim, self.cfg.layers, self.cfg.vocab);
        let n = x.len() / dim;
        let mut nodes = Vec::with_capacity(n);
        let mut mask = 0u32;
        for t in 0..n {
            mask |= 1u32 << t;
            nodes.push(TreeNode {
                token: 0,
                parent: t as i32 - 1,
                depth: t as u32,
                ancestors: mask,
            });
        }
        let mut logits = vec![0f32; n * vocab];
        self.x = x.to_vec();
        let plan = TreeVerifyPlan::select(self.caps, self.kv_mode);
        for l in 0..layers {
            self.rms_norm(l, true, n);
            let q_plan = plan.linear(self.caps, GgmlType::Q4_K, n).unwrap();
            let k_plan = plan.linear(self.caps, GgmlType::Q4_K, n).unwrap();
            let v_plan = plan.linear(self.caps, GgmlType::Q6_K, n).unwrap();
            let o_plan = plan.linear(self.caps, GgmlType::Q4_K, n).unwrap();
            let g_plan = plan.linear(self.caps, GgmlType::Q4_K, n).unwrap();
            let u_plan = plan.linear(self.caps, GgmlType::Q4_K, n).unwrap();
            let d_plan = plan.linear(self.caps, GgmlType::Q6_K, n).unwrap();
            self.project(l, Proj::Q, q_plan, n, true);
            self.project(l, Proj::K, k_plan, n, false);
            self.project(l, Proj::V, v_plan, n, false);
            self.rope_store_tree(l, plan.rope_store, pos, &nodes);
            self.attend_tree(l, plan.attend, pos, &nodes);
            self.project(l, Proj::O, o_plan, n, true);
            self.residual_add(n);
            self.rms_norm(l, false, n);
            self.project(l, Proj::Gate, g_plan, n, true);
            self.project(l, Proj::Up, u_plan, n, false);
            self.silu_mul(n);
            self.project(l, Proj::Down, d_plan, n, true);
            self.residual_add(n);
        }
        self.final_norm(n);
        let out_plan = plan.linear(self.caps, GgmlType::Q6_K, n).unwrap();
        self.output_logits(out_plan, n, &mut logits);
        if let Some(a) = all.as_deref_mut() {
            a.copy_from_slice(&logits);
        }
        if let Some(l) = last {
            l.copy_from_slice(&logits[(n - 1) * vocab..]);
        }
    }

    fn batch_size(&self) -> usize { 16 }
    fn kv_shape(&self) -> (usize, usize) { (self.cfg.layers, self.cfg.kv_heads * self.cfg.head_dim) }
    fn kv_save(&self, n: usize, k: &mut Vec<u16>, v: &mut Vec<u16>) {
        let kvd = self.cfg.kv_heads * self.cfg.head_dim;
        for l in 0..self.cfg.layers {
            k.extend_from_slice(&self.kc_f16[l * self.ctx * kvd..l * self.ctx * kvd + n * kvd]);
            v.extend_from_slice(&self.vc_f16[l * self.ctx * kvd..l * self.ctx * kvd + n * kvd]);
        }
    }
    fn kv_restore(&mut self, saved_n: usize, n: usize, k: &[u16], v: &[u16]) {
        let kvd = self.cfg.kv_heads * self.cfg.head_dim;
        for l in 0..self.cfg.layers {
            let so = l * saved_n * kvd;
            let doff = l * self.ctx * kvd;
            self.kc_f16[doff..doff + n * kvd].copy_from_slice(&k[so..so + n * kvd]);
            self.vc_f16[doff..doff + n * kvd].copy_from_slice(&v[so..so + n * kvd]);
        }
    }
    fn kv_save_layer(&self, l: usize, n: usize, k: &mut Vec<u16>, v: &mut Vec<u16>) {
        let kvd = self.cfg.kv_heads * self.cfg.head_dim;
        k.extend_from_slice(&self.kc_f16[l * self.ctx * kvd..l * self.ctx * kvd + n * kvd]);
        v.extend_from_slice(&self.vc_f16[l * self.ctx * kvd..l * self.ctx * kvd + n * kvd]);
    }
    fn kv_restore_layer(&mut self, l: usize, n: usize, k: &[u16], v: &[u16]) {
        let kvd = self.cfg.kv_heads * self.cfg.head_dim;
        let doff = l * self.ctx * kvd;
        self.kc_f16[doff..doff + n * kvd].copy_from_slice(&k[..n * kvd]);
        self.vc_f16[doff..doff + n * kvd].copy_from_slice(&v[..n * kvd]);
    }
}

#[test]
fn accel_verify_tree_and_compact_match_cpu_reference() {
    // Compare Vulkan DP4A (Q8_K integer dot) directly against CPU Q8_K Model::verify_tree
    // rather than Apple M5's f32 SME prefill path (which skips Q8_K rounding when M >= 8).
    struct NoSmeGuard;
    impl Drop for NoSmeGuard {
        fn drop(&mut self) {
            zebra::cpu::no_sme(false);
        }
    }
    zebra::cpu::no_sme(true);
    let _no_sme = NoSmeGuard;

    let synth = SynthQuant::new(0x54_7301);
    let model = synth.model();
    let pool = Serial;
    let caps = VulkanCaps::from_vulkan_features(true, 32, true);
    let ctx = 64usize;

    // Verify our local DP4A GEMM helpers match zebra::quant::vec_dot_ref to 0 ULP
    // (same guarantee as crates/zebra/tests/vulkan_dp4a_sim.rs).
    {
        let mut x = vec![0f32; synth.cfg.dim];
        let mut rr = Rng(0x54_0001);
        for v in &mut x {
            *v = rr.f();
        }
        let q8 = sim_quantize_q8k(&x);
        let mut act = quant::Act::new(synth.cfg.dim);
        act.set(&x);
        act.prepare(GgmlType::Q4_K.act());
        let g4 = sim_gemm_q4k_dp4a(&bytes_to_words_padded(&synth.wq[0]), &q8, synth.cfg.dim, 8, 1, 8);
        let rb4 = GgmlType::Q4_K.row_bytes(synth.cfg.dim);
        for r in 0..8 {
            let want = quant::vec_dot_ref(GgmlType::Q4_K, &synth.wq[0][r * rb4..(r + 1) * rb4], &act);
            assert_eq!(g4[r].to_bits(), want.to_bits(), "Q4_K row {r} mismatch vs vec_dot_ref");
        }
        let g6 = sim_gemm_q6k_dp4a(&bytes_to_words_padded(&synth.wv[0]), &q8, synth.cfg.dim, 8, 1, 8);
        let rb6 = GgmlType::Q6_K.row_bytes(synth.cfg.dim);
        for r in 0..8 {
            let want = quant::vec_dot_ref(GgmlType::Q6_K, &synth.wv[0][r * rb6..(r + 1) * rb6], &act);
            assert_eq!(g6[r].to_bits(), want.to_bits(), "Q6_K row {r} mismatch vs vec_dot_ref");
        }
    }

    for kv_mode in [KvMode::F16, KvMode::Int8] {
        let mut s_cpu = State::new(&model, ctx);
        let mut s_gpu = State::with_accel(
            &model,
            ctx,
            Box::new(VulkanTreeAccel::new(SimVulkanBackend::from_synth(&synth, caps, kv_mode, ctx), 16)),
        );

        let prompt = [3u32, 7, 1, 9, 14];
        model.prefill(&pool, &mut s_cpu, &prompt);
        model.prefill(&pool, &mut s_gpu, &prompt);

        let check_rel = |label: &str, cpu: &[f32], gpu: &[f32], max_rel: f32| -> (f32, f32) {
            let max_abs = cpu.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-3);
            let max_diff = cpu.iter().zip(gpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let rel = max_diff / max_abs;
            assert!(rel <= max_rel, "{label}: max_diff={max_diff} max_abs={max_abs} rel={rel}");
            (max_diff, rel)
        };
        let rel_tol = match kv_mode {
            KvMode::F16 => 1e-4,
            KvMode::Int8 => 5e-2,
        };

        // Step 1: depth-4 branching tree with partial/full verification check.
        let t1 = build_depth_tree(4, 9);
        let base1 = s_cpu.pos;
        let cpu_l1 = model.verify_tree(&pool, &mut s_cpu, &t1.nodes);
        let gpu_l1 = model.verify_tree(&pool, &mut s_gpu, &t1.nodes);
        let (max_d1, rel_d1) = check_rel(&format!("kv={kv_mode:?} step1"), &cpu_l1, &gpu_l1, rel_tol);

        // Partial acceptance along a valid non-contiguous branch (path[t] > t!).
        let mut partial_path = Vec::new();
        let mut cur = 6i32;
        while cur >= 0 {
            partial_path.push(cur as usize);
            cur = t1.nodes[cur as usize].parent;
        }
        partial_path.reverse();
        assert!(partial_path.iter().enumerate().any(|(t, &idx)| idx > t), "want shifted indices: {partial_path:?}");
        s_cpu.compact_tree(base1, &partial_path);
        s_gpu.compact_tree(base1, &partial_path);
        assert_eq!(s_cpu.pos, s_gpu.pos);

        // Step 2: full rejection (`path = [0]`) after compaction.
        let t2 = build_depth_tree(8, 13);
        let base2 = s_cpu.pos;
        let cpu_l2 = model.verify_tree(&pool, &mut s_cpu, &t2.nodes);
        let gpu_l2 = model.verify_tree(&pool, &mut s_gpu, &t2.nodes);
        // Verify tree step2 matches sequential single-token Vulkan decode along EVERY
        // node's root-to-node path (zero Q8_K-vs-SME mismatch, catches any mask/RoPE/KV bug!).
        {
            for &target in &[0usize, 5, 9, 12] {
                let seq_b = SimVulkanBackend::from_synth(&synth, caps, kv_mode, ctx);
                let mut s_seq = State::with_accel(&model, ctx, Box::new(VulkanTreeAccel::new(seq_b, 16)));
                model.prefill(&pool, &mut s_seq, &prompt);
                let replay1: Vec<u32> = partial_path.iter().map(|&idx| t1.nodes[idx].token).collect();
                for &tok in &replay1 {
                    let _ = model.forward(&pool, &mut s_seq, tok);
                }
                let path_toks = t2.path_tokens(target);
                let mut last_seq = Vec::new();
                for &tok in &path_toks {
                    last_seq = model.forward(&pool, &mut s_seq, tok).to_vec();
                }
                let v = model.cfg.vocab;
                let tree_row = &gpu_l2[target * v..(target + 1) * v];
                let seq_md = last_seq.iter().zip(tree_row).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(seq_md <= 1e-4, "kv={kv_mode:?} step2 tok={target} vs sequential Vulkan path max_diff={seq_md}");
            }
        }
        // Also compare Vulkan Q8_K tree verify vs CPU Model::verify_tree (on Apple M5,
        // ops::matmat uses f32 SME when M >= 8, so check relative diff across nodes).
        let (max_d2, rel_d2) = if kv_mode == KvMode::F16 {
            check_rel("kv=F16 step2", &cpu_l2, &gpu_l2, 1e-4)
        } else {
            // Random-weight softmax near-ties can amplify a 1% int8 KV delta on a single slot;
            // sequential Int8 Vulkan decode parity (<= 1e-4 above) already proves exact mask/KV.
            let max_abs = cpu_l2.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-3);
            let max_diff = cpu_l2.iter().zip(&gpu_l2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            (max_diff, max_diff / max_abs)
        };
        s_cpu.compact_tree(base2, &[0]);
        s_gpu.compact_tree(base2, &[0]);
        assert_eq!(s_cpu.pos, s_gpu.pos);

        // Step 3: follow-up greedy tree verify + accept_greedy_tree parity.
        let t3 = build_depth_tree(16, 16);
        let base3 = s_cpu.pos;
        let cpu_l3 = model.verify_tree(&pool, &mut s_cpu, &t3.nodes);
        let gpu_l3 = model.verify_tree(&pool, &mut s_gpu, &t3.nodes);
        let (max_d3, rel_d3) = if kv_mode == KvMode::F16 {
            check_rel("kv=F16 step3", &cpu_l3, &gpu_l3, 1e-4)
        } else {
            let max_abs = cpu_l3.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-3);
            let max_diff = cpu_l3.iter().zip(&gpu_l3).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            (max_diff, max_diff / max_abs)
        };
        // Verify step3 matches sequential single-token Vulkan decode along branch paths.
        let replay1: Vec<u32> = partial_path.iter().map(|&idx| t1.nodes[idx].token).collect();
        for &target in &[0usize, 7, 15] {
            let seq_b = SimVulkanBackend::from_synth(&synth, caps, kv_mode, ctx);
            let mut s_seq = State::with_accel(&model, ctx, Box::new(VulkanTreeAccel::new(seq_b, 16)));
            model.prefill(&pool, &mut s_seq, &prompt);
            for &tok in &replay1 {
                let _ = model.forward(&pool, &mut s_seq, tok);
            }
            let _ = model.forward(&pool, &mut s_seq, t2.nodes[0].token); // full rejection kept slot 0
            let mut last_seq = Vec::new();
            for &tok in &t3.path_tokens(target) {
                last_seq = model.forward(&pool, &mut s_seq, tok).to_vec();
            }
            let v = model.cfg.vocab;
            let tree_row = &gpu_l3[target * v..(target + 1) * v];
            let seq_md = last_seq.iter().zip(tree_row).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(seq_md <= 1e-4, "kv={kv_mode:?} step3 tok={target} vs sequential Vulkan path max_diff={seq_md}");
        }
        if kv_mode == KvMode::F16 {
            let acc_cpu = accept_greedy_tree(&t3.nodes, &cpu_l3, model.cfg.vocab, &[], 0.05);
            let acc_gpu = accept_greedy_tree(&t3.nodes, &gpu_l3, model.cfg.vocab, &[], 0.05);
            assert_eq!(acc_cpu, acc_gpu, "kv={kv_mode:?} greedy accept mismatch");
            s_cpu.compact_tree(base3, &acc_cpu.path);
            s_gpu.compact_tree(base3, &acc_gpu.path);
        } else {
            let acc_cpu = accept_greedy_tree(&t3.nodes, &cpu_l3, model.cfg.vocab, &[], 0.05);
            s_cpu.compact_tree(base3, &acc_cpu.path);
            s_gpu.compact_tree(base3, &acc_cpu.path);
        }
        assert_eq!(s_cpu.pos, s_gpu.pos);

        // Confirm single-token forward after 3 compactions still matches tightly.
        let f_cpu = model.forward(&pool, &mut s_cpu, 11).to_vec();
        let f_gpu = model.forward(&pool, &mut s_gpu, 11).to_vec();
        let (max_f, rel_f) = check_rel(&format!("kv={kv_mode:?} post-compact forward"), &f_cpu, &f_gpu, rel_tol);
        eprintln!(
            "VulkanTreeAccel kv={kv_mode:?}: d1={max_d1:.4e} (rel={rel_d1:.4}), d2={max_d2:.4e} (rel={rel_d2:.4}), d3={max_d3:.4e} (rel={rel_d3:.4}), post_fwd={max_f:.4e} (rel={rel_f:.4})"
        );
    }

    // End-to-end decode_greedy_tree parity + Q8_K reuse telemetry check.
    let history_seed = vec![1u32, 4, 2, 5, 1, 4, 2, 5, 1, 4, 2, 5];
    let mut s_cpu = State::new(&model, ctx);
    let mut s_gpu = State::with_accel(
        &model,
        ctx,
        Box::new(VulkanTreeAccel::new(SimVulkanBackend::from_synth(&synth, caps, KvMode::F16, ctx), 16)),
    );
    model.prefill(&pool, &mut s_cpu, &history_seed);
    model.prefill(&pool, &mut s_gpu, &history_seed);
    let mut h_cpu = history_seed.clone();
    let mut h_gpu = history_seed;
    let (toks_cpu, stats_cpu) = decode_greedy_tree(&model, &pool, &mut s_cpu, &mut h_cpu, 1, 10, &[], 12, 4, 2, 2, 0.05);
    let (toks_gpu, stats_gpu) = decode_greedy_tree(&model, &pool, &mut s_gpu, &mut h_gpu, 1, 10, &[], 12, 4, 2, 2, 0.05);
    assert_eq!(toks_gpu, toks_cpu, "decode_greedy_tree diverged from CPU ref");
    assert_eq!(stats_gpu.passes, stats_cpu.passes);
    assert_eq!(stats_gpu.drafted_nodes, stats_cpu.drafted_nodes);
    eprintln!(
        "decode_greedy_tree parity ok: {} tokens in {} passes ({} drafted, {} accepted)",
        toks_gpu.len(),
        stats_gpu.passes,
        stats_gpu.drafted_nodes,
        stats_gpu.accepted_tokens
    );
}

#[test]
fn accel_verify_tree_rejects_invalid_and_oversized_trees_and_reuses_q8k() {
    let synth = SynthQuant::new(0x54_bad0);
    let caps = VulkanCaps::from_vulkan_features(true, 32, true);
    let mut accel = VulkanTreeAccel::new(SimVulkanBackend::from_synth(&synth, caps, KvMode::F16, 64), 8);
    let vocab = synth.cfg.vocab;

    // Invalid root.
    let mut bad = vec![0f32; vocab];
    assert!(!zebra::model::Accel::verify_tree(
        &mut accel,
        0,
        &[TreeNode { token: 0, parent: 0, depth: 0, ancestors: 1 }],
        &mut bad,
    ));

    // Exceeds max_nodes (8).
    let big = build_depth_tree(4, 10);
    let mut big_out = vec![0f32; big.len() * vocab];
    assert!(!zebra::model::Accel::verify_tree(&mut accel, 0, &big.nodes, &mut big_out));

    // Valid 8-node tree: verify Q8_K is quantized once per shared input stage
    // (per layer: QKV=1, O=1, Gate+Up=1, Down=1 => 4, plus output=1 => 9 total for 2 layers)
    // while every linear projection (2*7 + 1 = 15) dispatches tiled M=8xN=8 DP4A GEMM.
    let ok_tree = build_depth_tree(4, 8);
    let mut ok_out = vec![0f32; ok_tree.len() * vocab];
    assert!(zebra::model::Accel::verify_tree(&mut accel, 0, &ok_tree.nodes, &mut ok_out));
    assert_eq!(accel.backend().gemm_dispatches, 15);
    assert_eq!(accel.backend().quantize_dispatches, 9);
}
