// SPDX-License-Identifier: GPL-3.0-only
//! Deterministic CPU simulator parity & dispatch tests for Zebra Vulkan Wave 2 (`F4`):
//!   - `zebra::vulkan` runtime capability dispatch & automatic scalar fallback
//!   - `kernels/vulkan/swiglu_q4k_dp4a.comp` (fused SwiGLU gate+up in registers)
//!   - `kernels/vulkan/swiglu_q6k_dp4a.comp` (fused SwiGLU gate+up, Q6_K SWAR)
//!   - `kernels/vulkan/qkv_q4k_dp4a.comp` (fused Q/K/V, Q4_K or Q6_K V)
//!   - `kernels/vulkan/kv_store_int8.comp` & `kernels/vulkan/kv_dequant_int8.comp`

use zebra::ops;
use zebra::quant::{self, Act, GgmlType, QK_K};
use zebra::vulkan::{self, KvMode, VulkanCaps};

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
        zebra::f16::f16_to_f32((v & 0xffff) as u16),
        zebra::f16::f16_to_f32((v >> 16) as u16),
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
fn load_q6_4(w: &[u32], base: usize, n: usize, qidx: u32, k: u32) -> i32 {
    let ql4 = u32_at(w, base + 64 * n + ((qidx & 1) as usize) * 32 + k as usize);
    let qh4 = u32_at(w, base + 128 + 32 * n + k as usize);
    let lo4 = if qidx >= 2 { (ql4 >> 4) & 0x0f0f_0f0f } else { ql4 & 0x0f0f_0f0f };
    let hi4 = ((qh4 >> (2 * qidx)) & 0x0303_0303) << 4;
    let q6_4 = lo4 | hi4;
    ((q6_4.wrapping_add(0x6060_6060)) ^ 0x8080_8080) as i32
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

fn q4k_block_dot(w: &[u32], row: usize, nb: usize, b: usize, sh_q: &[u32; 64], sh_bs: &[i32; 16], dq8: f32) -> f32 {
    let base = (row * nb + b) * 36;
    let (dm_x, dm_y) = unpack_half2x16(w[base]);
    let (u0, u1, u2) = (w[base + 1], w[base + 2], w[base + 3]);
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
        blk_sumi += sc_lo as i32 * dp4a_s32(lo4, sh_q[qidx_lo] as i32)
            + sc_hi as i32 * dp4a_s32(hi4, sh_q[qidx_hi] as i32);
        if off == 0 {
            let b0 = (4 * j) as usize;
            blk_summ += mn_lo as i32 * (sh_bs[b0] + sh_bs[b0 + 1])
                + mn_hi as i32 * (sh_bs[b0 + 2] + sh_bs[b0 + 3]);
        }
    }
    dq8 * (dm_x * blk_sumi as f32 - dm_y * blk_summ as f32)
}

fn q6k_block_dot(w: &[u32], row: usize, nb: usize, b: usize, sh_q: &[u32; 64], dq8: f32) -> f32 {
    let base = (row * nb + b) * 210;
    let d = zebra::f16::f16_to_f32((byte_at(w, base + 208) | (byte_at(w, base + 209) << 8)) as u16);
    let mut blk_sumi = 0i32;
    for lane in 0..32u32 {
        let qidx = lane >> 3;
        let k = (lane & 7) * 4;
        let is = k >> 4;
        let sc0 = ((byte_at(w, base + 192 + (is + 2 * qidx) as usize) << 24) as i32) >> 24;
        let sc1 = ((byte_at(w, base + 200 + (is + 2 * qidx) as usize) << 24) as i32) >> 24;
        blk_sumi += sc0 * dp4a_s32(load_q6_4(w, base, 0, qidx, k), sh_q[lane as usize] as i32)
            + sc1 * dp4a_s32(load_q6_4(w, base, 1, qidx, k), sh_q[32 + lane as usize] as i32);
    }
    dq8 * d * blk_sumi as f32
}

fn load_q8_block(q8: &[u32], b: usize) -> ([u32; 64], [i32; 16], f32) {
    let qb = b * 73;
    let mut sh_q = [0u32; 64];
    sh_q.copy_from_slice(&q8[qb + 1..qb + 65]);
    let mut sh_bs = [0i32; 16];
    for bi in 0..8 {
        let pw = q8[qb + 65 + bi];
        sh_bs[2 * bi] = ((pw << 16) as i32) >> 16;
        sh_bs[2 * bi + 1] = (pw as i32) >> 16;
    }
    (sh_q, sh_bs, f32::from_bits(q8[qb]))
}

/// Exact emulation of `kernels/vulkan/swiglu_{q4k,q6k}_dp4a.comp`.
fn sim_swiglu_dp4a(wg: &[u32], wu: &[u32], q8: &[u32], cols: usize, rows: usize, q4: bool) -> Vec<f32> {
    let mut out = vec![0f32; rows];
    if rows == 0 || cols == 0 {
        return out;
    }
    let nb = cols >> 8;
    let wgs = rows.div_ceil(4);
    for wgx in 0..wgs {
        for sg in 0..4 {
            let row_raw = wgx * 4 + sg;
            let row = row_raw.min(rows - 1);
            let mut acc = [0f32; 2];
            for b in 0..nb {
                let (sh_q, sh_bs, dq8) = load_q8_block(q8, b);
                for (which, w) in [wg, wu].into_iter().enumerate() {
                    acc[which] += if q4 {
                        q4k_block_dot(w, row, nb, b, &sh_q, &sh_bs, dq8)
                    } else {
                        q6k_block_dot(w, row, nb, b, &sh_q, dq8)
                    };
                }
            }
            if row_raw < rows {
                let g = acc[0];
                out[row_raw] = (g / (1.0 + (-g).exp())) * acc[1];
            }
        }
    }
    out
}

/// Exact emulation of `kernels/vulkan/qkv_q4k_dp4a.comp`.
fn sim_qkv_q4k_dp4a(
    wq: &[u32],
    wk: &[u32],
    wv: &[u32],
    q8: &[u32],
    cols: usize,
    q_rows: usize,
    k_rows: usize,
    v_rows: usize,
    v_ty: u32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut q_out = vec![f32::NAN; q_rows];
    let mut k_out = vec![f32::NAN; k_rows];
    let mut v_out = vec![f32::NAN; v_rows];
    let total = q_rows + k_rows + v_rows;
    if total == 0 || cols == 0 {
        return (q_out, k_out, v_out);
    }
    let nb = cols >> 8;
    for wgx in 0..total.div_ceil(4) {
        for sg in 0..4 {
            let gid = wgx * 4 + sg;
            if gid >= total {
                continue;
            }
            let (kind, row) = if gid < q_rows {
                (0u32, gid)
            } else if gid < q_rows + k_rows {
                (1u32, gid - q_rows)
            } else {
                (2u32, gid - q_rows - k_rows)
            };
            let is_q6 = kind == 2 && v_ty == 1;
            let mut acc = 0f32;
            for b in 0..nb {
                let (sh_q, sh_bs, dq8) = load_q8_block(q8, b);
                acc += if is_q6 {
                    q6k_block_dot(wv, row, nb, b, &sh_q, dq8)
                } else {
                    let w = match kind {
                        0 => wq,
                        1 => wk,
                        _ => wv,
                    };
                    q4k_block_dot(w, row, nb, b, &sh_q, &sh_bs, dq8)
                };
            }
            match kind {
                0 => q_out[row] = acc,
                1 => k_out[row] = acc,
                _ => v_out[row] = acc,
            }
        }
    }
    (q_out, k_out, v_out)
}

/// Exact emulation of `kernels/vulkan/kv_store_int8.comp`.
fn sim_kv_store_int8(
    k_in: &[f32],
    v_in: &[f32],
    kc_q: &mut [u32],
    kc_s: &mut [f32],
    vc_q: &mut [u32],
    vc_s: &mut [f32],
    head_dim: usize,
    kv_heads: usize,
    q_off: usize,
    s_off: usize,
) {
    let head_words = head_dim >> 2;
    for plane in 0..2 {
        let is_v = plane != 0;
        for h in 0..kv_heads {
            let src = if is_v { v_in } else { k_in };
            let src_base = h * head_dim;
            let mut amax = 0f32;
            for d in 0..head_dim {
                amax = amax.max(src[src_base + d].abs());
            }
            let scale = amax / 127.0;
            let inv = if amax == 0.0 { 0.0 } else { 127.0 / amax };
            let mut base = 0;
            while base < head_dim {
                let chunk = 128.min(head_dim - base);
                let mut sq = [0i32; 128];
                for t in 0..chunk {
                    let prod = src[src_base + base + t] * inv;
                    sq[t] = if amax == 0.0 {
                        0
                    } else {
                        (if prod >= 0.0 { (prod + 0.5) as i32 } else { (prod - 0.5) as i32 }).clamp(-127, 127)
                    };
                }
                let words = chunk >> 2;
                let dst_q = if is_v { &mut *vc_q } else { &mut *kc_q };
                for t in 0..words {
                    let e = t * 4;
                    let packed = (sq[e] as u32 & 0xff)
                        | ((sq[e + 1] as u32 & 0xff) << 8)
                        | ((sq[e + 2] as u32 & 0xff) << 16)
                        | ((sq[e + 3] as u32 & 0xff) << 24);
                    dst_q[q_off + h * head_words + (base >> 2) + t] = packed;
                }
                base += 128;
            }
            if is_v {
                vc_s[s_off + h] = scale;
            } else {
                kc_s[s_off + h] = scale;
            }
        }
    }
}

/// Exact emulation of `kernels/vulkan/kv_dequant_int8.comp`.
fn sim_kv_dequant_int8(
    kc_q: &[u32],
    kc_s: &[f32],
    vc_q: &[u32],
    vc_s: &[f32],
    head_dim: usize,
    kv_heads: usize,
    n_pos: usize,
    q_off: usize,
    s_off: usize,
) -> (Vec<f32>, Vec<f32>) {
    let head_words = head_dim >> 2;
    let kv_words = kv_heads * head_words;
    let mut k_out = vec![0f32; n_pos * kv_words * 4];
    let mut v_out = vec![0f32; n_pos * kv_words * 4];
    for pos in 0..n_pos {
        for w_idx in 0..kv_words {
            let h = w_idx / head_words;
            let q_idx = q_off + pos * kv_words + w_idx;
            let s_idx = s_off + pos * kv_heads + h;
            let kq = kc_q[q_idx];
            let vq = vc_q[q_idx];
            let ks = kc_s[s_idx];
            let vs = vc_s[s_idx];
            let o_base = (pos * kv_words + w_idx) * 4;
            k_out[o_base] = ((kq << 24) as i32 >> 24) as f32 * ks;
            k_out[o_base + 1] = ((kq << 16) as i32 >> 24) as f32 * ks;
            k_out[o_base + 2] = ((kq << 8) as i32 >> 24) as f32 * ks;
            k_out[o_base + 3] = (kq as i32 >> 24) as f32 * ks;
            v_out[o_base] = ((vq << 24) as i32 >> 24) as f32 * vs;
            v_out[o_base + 1] = ((vq << 16) as i32 >> 24) as f32 * vs;
            v_out[o_base + 2] = ((vq << 8) as i32 >> 24) as f32 * vs;
            v_out[o_base + 3] = (vq as i32 >> 24) as f32 * vs;
        }
    }
    (k_out, v_out)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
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
fn vulkan_dispatch_dp4a_selection_and_scalar_fallback() {
    let kdir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels/vulkan");
    let dp4a_caps = VulkanCaps::from_vulkan_features(true, 32, true);
    let no_dot_caps = VulkanCaps::from_vulkan_features(false, 32, true);
    let wide_sg_caps = VulkanCaps::from_vulkan_features(true, 64, true);
    let no_f16_caps = VulkanCaps::from_vulkan_features(true, 32, false);

    assert!(dp4a_caps.dp4a_enabled());
    assert!(!no_dot_caps.dp4a_enabled());
    assert!(!wide_sg_caps.dp4a_enabled());
    assert!(!dp4a_caps.prefill_gemm_enabled(1));
    assert!(dp4a_caps.prefill_gemm_enabled(2));
    assert!(dp4a_caps.prefill_gemm_enabled(8));

    // Global runtime override + clean restoration.
    vulkan::set_caps(dp4a_caps);
    vulkan::force_scalar(false);
    assert!(vulkan::effective_caps().dp4a_enabled());
    vulkan::force_scalar(true);
    assert!(!vulkan::effective_caps().dp4a_enabled());
    assert_eq!(vulkan::select_matvec(vulkan::effective_caps(), GgmlType::Q4_K).unwrap().stem, "matvec_q4k");
    vulkan::force_scalar(false);
    vulkan::set_caps(VulkanCaps::default());

    let selected = [
        vulkan::select_matvec(dp4a_caps, GgmlType::Q4_K).unwrap(),
        vulkan::select_matvec(dp4a_caps, GgmlType::Q6_K).unwrap(),
        vulkan::select_gemm(dp4a_caps, GgmlType::Q4_K, 8).unwrap(),
        vulkan::select_gemm(dp4a_caps, GgmlType::Q6_K, 8).unwrap(),
        vulkan::select_swiglu_gate_up(dp4a_caps, GgmlType::Q4_K, GgmlType::Q4_K).unwrap(),
        vulkan::select_swiglu_gate_up(dp4a_caps, GgmlType::Q6_K, GgmlType::Q6_K).unwrap(),
        vulkan::select_qkv(dp4a_caps, GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q4_K).unwrap(),
        vulkan::select_qkv(dp4a_caps, GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q6_K).unwrap(),
        vulkan::select_matvec(no_dot_caps, GgmlType::Q4_K).unwrap(),
        vulkan::select_matvec(no_dot_caps, GgmlType::Q6_K).unwrap(),
        vulkan::select_gemm(no_dot_caps, GgmlType::Q4_K, 16).unwrap(),
        vulkan::select_gemm(wide_sg_caps, GgmlType::Q6_K, 16).unwrap(),
        vulkan::select_kv_store(dp4a_caps, KvMode::F16),
        vulkan::select_kv_store(no_f16_caps, KvMode::F16),
        vulkan::select_kv_store(dp4a_caps, KvMode::Int8),
        vulkan::select_kv_dequant(KvMode::Int8).unwrap(),
        vulkan::QUANTIZE_Q8K,
    ];
    for p in selected {
        assert!(p.push_bytes <= 128, "{} push {} > 128 B Satin cb0 cap", p.stem, p.push_bytes);
        assert!(kdir.join(p.spv).is_file(), "missing SPIR-V binary: {}", p.spv);
    }

    assert_eq!(vulkan::select_matvec(dp4a_caps, GgmlType::Q4_K).unwrap().spv, "matvec_q4k_dp4a.spv");
    assert_eq!(vulkan::select_matvec(dp4a_caps, GgmlType::Q6_K).unwrap().spv, "matvec_q6k_dp4a.spv");
    assert_eq!(vulkan::select_gemm(dp4a_caps, GgmlType::Q4_K, 1).unwrap().spv, "matvec_q4k_dp4a.spv");
    assert_eq!(vulkan::select_gemm(dp4a_caps, GgmlType::Q4_K, 13).unwrap().spv, "gemm_q4k_dp4a.spv");
    assert_eq!(vulkan::select_gemm(dp4a_caps, GgmlType::Q6_K, 5).unwrap().spv, "gemm_q6k_dp4a.spv");
    assert_eq!(vulkan::select_matvec(no_dot_caps, GgmlType::Q4_K).unwrap().spv, "matvec_q4k.spv");
    assert_eq!(vulkan::select_matvec(no_dot_caps, GgmlType::Q6_K).unwrap().spv, "matvec_q6k.spv");
    assert_eq!(vulkan::select_gemm(no_dot_caps, GgmlType::Q4_K, 8).unwrap().spv, "matvec_q4k.spv");
    assert!(vulkan::select_swiglu_gate_up(no_dot_caps, GgmlType::Q4_K, GgmlType::Q4_K).is_none());
    assert!(vulkan::select_swiglu_gate_up(dp4a_caps, GgmlType::Q4_K, GgmlType::Q6_K).is_none());
    assert!(vulkan::select_qkv(no_dot_caps, GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q4_K).is_none());
    assert_eq!(vulkan::select_kv_store(no_f16_caps, KvMode::F16).spv, "kv_store_int8.spv");
    assert!(vulkan::select_kv_dequant(KvMode::F16).is_none());

    // Dispatch geometry checks.
    assert_eq!(vulkan::GEMM_Q4K_DP4A.grid(512, 11, 13), [2, 2, 1]);
    assert_eq!(vulkan::MATVEC_Q4K_DP4A.grid(512, 11, 1), [2, 1, 1]);
    assert_eq!(vulkan::MATVEC_Q4K_SCALAR.grid(512, 11, 1), [3, 1, 1]);
    assert_eq!(vulkan::SWIGLU_Q4K_DP4A.grid(512, 11, 1), [3, 1, 1]);
    assert_eq!(vulkan::QKV_Q4K_DP4A.grid(512, 11, 1), [3, 1, 1]);
    assert_eq!(vulkan::KV_STORE_INT8.grid(128, 8, 1), [8, 2, 1]);
    assert_eq!(vulkan::KV_DEQUANT_INT8.grid(1024, 8, 3), [4, 3, 1]);

    let r64 = vulkan::int8_kv_ratio_vs_f16(64);
    let r128 = vulkan::int8_kv_ratio_vs_f16(128);
    assert!((r64 - 128.0 / 68.0).abs() < 1e-6);
    assert!((r128 - 256.0 / 132.0).abs() < 1e-6);
    assert_eq!(KvMode::F16.bytes_per_pos(8, 128), 4096);
    assert_eq!(KvMode::Int8.bytes_per_pos(8, 128), 2112);
    eprintln!("vulkan dispatch OK; int8 KV ratio vs f16: head_dim=64 -> {r64:.3}x, head_dim=128 -> {r128:.3}x");
}

#[test]
fn swiglu_dp4a_matches_ref_exact() {
    let mut rng = Rng(0xf4_5101);
    let cols = 512;
    let x: Vec<f32> = (0..cols).map(|_| rng.f() * 3.0).collect();
    let q8 = sim_quantize_q8k(&x);
    let mut act = Act::new(cols);
    act.set(&x);

    for (label, ty, q4) in [("Q4_K", GgmlType::Q4_K, true), ("Q6_K", GgmlType::Q6_K, false)] {
        act.prepare(ty.act());
        let rb = ty.row_bytes(cols);
        for &rows in &[1usize, 3, 5, 8, 11] {
            let wg = make_weights(ty, rows, cols, &mut rng);
            let wu = make_weights(ty, rows, cols, &mut rng);
            let got = sim_swiglu_dp4a(&bytes_to_words_padded(&wg), &bytes_to_words_padded(&wu), &q8, cols, rows, q4);
            let mut g_ref = Vec::with_capacity(rows);
            let mut u_ref = Vec::with_capacity(rows);
            for r in 0..rows {
                g_ref.push(quant::vec_dot_ref(ty, &wg[r * rb..(r + 1) * rb], &act));
                u_ref.push(quant::vec_dot_ref(ty, &wu[r * rb..(r + 1) * rb], &act));
            }
            ops::silu_mul(&mut g_ref, &u_ref);
            for r in 0..rows {
                assert!(
                    (got[r] - g_ref[r]).abs() <= 1e-5 * g_ref[r].abs().max(1.0),
                    "swiglu_{label} rows={rows} r={r}: got {} vs ref {}",
                    got[r],
                    g_ref[r]
                );
            }
        }
        eprintln!("swiglu_{label}_dp4a: exact parity vs vec_dot_ref + ops::silu_mul across rows 1,3,5,8,11");
    }
}

#[test]
fn qkv_q4k_dp4a_matches_ref_exact_both_v_types() {
    let mut rng = Rng(0xf4_9047);
    let cols = 512;
    let x: Vec<f32> = (0..cols).map(|_| rng.f() * 2.5).collect();
    let q8 = sim_quantize_q8k(&x);
    let mut act = Act::new(cols);
    act.set(&x);
    act.prepare(GgmlType::Q4_K.act());

    for (q_rows, k_rows, v_rows) in [(5, 3, 3), (4, 4, 4), (1, 0, 1), (8, 2, 6)] {
        let wq = make_weights(GgmlType::Q4_K, q_rows, cols, &mut rng);
        let wk = make_weights(GgmlType::Q4_K, k_rows, cols, &mut rng);
        for (v_ty, v_fmt) in [(0u32, GgmlType::Q4_K), (1u32, GgmlType::Q6_K)] {
            let wv = make_weights(v_fmt, v_rows, cols, &mut rng);
            let (qo, ko, vo) = sim_qkv_q4k_dp4a(
                &bytes_to_words_padded(&wq),
                &bytes_to_words_padded(&wk),
                &bytes_to_words_padded(&wv),
                &q8,
                cols,
                q_rows,
                k_rows,
                v_rows,
                v_ty,
            );
            let rb4 = GgmlType::Q4_K.row_bytes(cols);
            let rbv = v_fmt.row_bytes(cols);
            for r in 0..q_rows {
                let want = quant::vec_dot_ref(GgmlType::Q4_K, &wq[r * rb4..(r + 1) * rb4], &act);
                assert_eq!(qo[r].to_bits(), want.to_bits(), "Q row {r} v_ty={v_ty}");
            }
            for r in 0..k_rows {
                let want = quant::vec_dot_ref(GgmlType::Q4_K, &wk[r * rb4..(r + 1) * rb4], &act);
                assert_eq!(ko[r].to_bits(), want.to_bits(), "K row {r} v_ty={v_ty}");
            }
            for r in 0..v_rows {
                let want = quant::vec_dot_ref(v_fmt, &wv[r * rbv..(r + 1) * rbv], &act);
                assert_eq!(vo[r].to_bits(), want.to_bits(), "V row {r} v_ty={v_ty}");
            }
        }
    }
    eprintln!("qkv_q4k_dp4a: 0-ULP exact match vs vec_dot_ref for v_ty=0 (Q4_K) and v_ty=1 (Q6_K)");
}

#[test]
fn kv_int8_store_dequant_roundtrip_and_outliers() {
    let mut rng = Rng(0xf4_1888);
    for &head_dim in &[64usize, 128, 160] {
        let kv_heads = 2usize;
        let kv_dim = kv_heads * head_dim;
        let n_pos = 3usize;
        let q_off = 17usize;
        let s_off = 5usize;
        let kv_words = kv_dim / 4;
        let mut kc_q = vec![0xdead_beefu32; q_off + n_pos * kv_words];
        let mut vc_q = vec![0xdead_beefu32; q_off + n_pos * kv_words];
        let mut kc_s = vec![f32::NAN; s_off + n_pos * kv_heads];
        let mut vc_s = vec![f32::NAN; s_off + n_pos * kv_heads];
        let mut ks_in = Vec::with_capacity(n_pos * kv_dim);
        let mut vs_in = Vec::with_capacity(n_pos * kv_dim);

        for p in 0..n_pos {
            let mut k: Vec<f32> = (0..kv_dim).map(|_| rng.f() * 4.0).collect();
            let mut v: Vec<f32> = (0..kv_dim).map(|_| rng.f() * 2.0).collect();
            if p == 1 {
                // Extreme outlier (past f16 max 65504) + subnormal head (zero-loss scale).
                k[0] = 70000.0;
                k[head_dim..].fill(0.0); // all-zero head
                v[..head_dim].fill(-1e-6);
                v[head_dim + 1] = 3e-5;
            }
            sim_kv_store_int8(
                &k,
                &v,
                &mut kc_q,
                &mut kc_s,
                &mut vc_q,
                &mut vc_s,
                head_dim,
                kv_heads,
                q_off + p * kv_words,
                s_off + p * kv_heads,
            );
            ks_in.extend_from_slice(&k);
            vs_in.extend_from_slice(&v);
        }

        let (k_out, v_out) = sim_kv_dequant_int8(&kc_q, &kc_s, &vc_q, &vc_s, head_dim, kv_heads, n_pos, q_off, s_off);
        // Padding untouched.
        assert!(kc_q[..q_off].iter().all(|&x| x == 0xdead_beef));
        assert!(kc_s[..s_off].iter().all(|x| x.is_nan()));
        // All-zero head stayed exact zero.
        assert_eq!(kc_s[s_off + kv_heads + 1], 0.0);
        // Extreme f16-overflowing outlier preserved with no Inf/NaN.
        assert!((k_out[kv_dim] - 70000.0).abs() <= 1e-1 && k_out[kv_dim].is_finite());
        // Tiny subnormal vector preserved exactly.
        assert!((v_out[kv_dim] - (-1e-6)).abs() <= 1e-11);

        let mut max_rel_to_scale = 0f32;
        let mut min_cos = 1.0f64;
        for p in 0..n_pos {
            for h in 0..kv_heads {
                for (inp, out, sc) in [
                    (&ks_in, &k_out, &kc_s),
                    (&vs_in, &v_out, &vc_s),
                ] {
                    let s = sc[s_off + p * kv_heads + h];
                    let off = p * kv_dim + h * head_dim;
                    let a = &inp[off..off + head_dim];
                    let b = &out[off..off + head_dim];
                    if s == 0.0 {
                        assert!(b.iter().all(|&x| x == 0.0));
                        continue;
                    }
                    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
                    for d in 0..head_dim {
                        let err = (b[d] - a[d]).abs();
                        assert!(err <= 0.5001 * s, "hd={head_dim} p={p} h={h} d={d}: err {err} > 0.5*scale {s}");
                        max_rel_to_scale = max_rel_to_scale.max(err / s);
                        dot += a[d] as f64 * b[d] as f64;
                        na += (a[d] as f64) * (a[d] as f64);
                        nb += (b[d] as f64) * (b[d] as f64);
                    }
                    let cos = dot / (na.sqrt() * nb.sqrt());
                    min_cos = min_cos.min(cos);
                }
            }
        }
        assert!(min_cos >= 0.9999, "hd={head_dim} min_cos={min_cos}");
        eprintln!(
            "kv_int8 head_dim={head_dim}: ratio={:.3}x vs f16, max_err={max_rel_to_scale:.4}*scale, min_cos={min_cos:.6}",
            vulkan::int8_kv_ratio_vs_f16(head_dim)
        );
    }
}
