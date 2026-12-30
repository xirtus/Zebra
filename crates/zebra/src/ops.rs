// SPDX-License-Identifier: GPL-3.0-only
//! The handful of operations a transformer step needs, plus the parallel matvec.

use crate::quant::{self, Act, GgmlType};
use alloc::vec::Vec;

/// Runs `f(0..n)` across the caller's threads. `f` must be safe to run concurrently.
pub trait Pool: Sync {
    fn threads(&self) -> usize;
    fn for_each(&self, n: usize, f: &(dyn Fn(usize) + Sync));
}

/// One thread, in order.
pub struct Serial;
impl Pool for Serial {
    fn threads(&self) -> usize {
        1
    }
    fn for_each(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        for i in 0..n {
            f(i)
        }
    }
}

/// A 2-D weight matrix in its file bytes: `rows` rows of `cols` elements each.
#[derive(Clone)]
pub struct Mat<'a> {
    pub ty: GgmlType,
    pub cols: usize,
    pub rows: usize,
    pub data: &'a [u8],
    /// The same weights rearranged for batched reading, when that pays on this CPU.
    pub pack: Option<alloc::sync::Arc<crate::pack::Packed>>,
}

impl core::fmt::Debug for Mat<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Mat({:?} {}x{}{})", self.ty, self.rows, self.cols, if self.pack.is_some() { " packed" } else { "" })
    }
}

impl<'a> Mat<'a> {
    pub fn row_bytes(&self) -> usize {
        self.ty.row_bytes(self.cols)
    }
    pub fn row(&self, r: usize) -> &'a [u8] {
        let rb = self.row_bytes();
        &self.data[r * rb..(r + 1) * rb]
    }
    /// One row as f32 (embedding lookup).
    pub fn row_f32(&self, r: usize, out: &mut [f32]) {
        quant::dequant_row(self.ty, self.row(r), &mut out[..self.cols]);
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[derive(Clone, Copy)]
struct SendAct(*mut Act);
unsafe impl Send for SendAct {}
unsafe impl Sync for SendAct {}

/// Rows per task: big enough to amortise the hand-off, small enough to balance.
const CHUNK: usize = 16;

/// Asks for row `r` ahead of use: decode streams every weight once from RAM, so
/// the loads should be in flight while the previous rows are being multiplied.
#[inline(always)]
fn prefetch_row(w: &Mat<'_>, r: usize) {
    #[cfg(target_arch = "x86_64")]
    if r < w.rows {
        let rb = w.row_bytes();
        let p = w.data.as_ptr().wrapping_add(r * rb);
        let mut o = 0;
        while o < rb {
            // SAFETY: a prefetch is only a hint; the address is inside `w.data`.
            unsafe { core::arch::x86_64::_mm_prefetch(p.wrapping_add(o) as *const i8, core::arch::x86_64::_MM_HINT_T0) };
            o += 64;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if r < w.rows {
        let rb = w.row_bytes();
        let p = w.data.as_ptr().wrapping_add(r * rb);
        let mut o = 0;
        while o < rb {
            // SAFETY: a prefetch is only a hint; the address is inside `w.data`.
            unsafe { core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p.wrapping_add(o), options(nostack, readonly, preserves_flags)) };
            o += 64;
        }
    }
}

/// `out = W x`. `a` must hold `x` (`Act::set`); it is prepared here for `W`'s type.
pub fn matvec(pool: &dyn Pool, w: &Mat<'_>, a: &mut Act, out: &mut [f32]) {
    assert_eq!(a.f.len(), w.cols, "matvec: activation length");
    assert!(out.len() >= w.rows);
    a.prepare(w.ty.act());
    let a: &Act = a;
    let p = SendPtr(out.as_mut_ptr());
    // Packed weights serve one token too, so the file copy need not stay in memory.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if let Some(pk) = w.pack.as_ref().filter(|_| !crate::cpu::exact()) {
        return matvec_packed(pool, pk, a, p);
    }
    let tasks = w.rows.div_ceil(CHUNK);
    let f = |t: usize| {
        let p = p;
        let end = ((t + 1) * CHUNK).min(w.rows);
        #[cfg(target_arch = "aarch64")]
        let start = {
            // Four rows per pass share each activation load and its block sums.
            let mut r = t * CHUNK;
            while r + 4 <= end && !crate::cpu::exact() {
                let Some([v0, v1, v2, v3]) = crate::cpu::neon::tile::<4, 1>(w.ty, [w.row(r), w.row(r + 1), w.row(r + 2), w.row(r + 3)], [a]) else { break };
                // SAFETY: each task writes only its own rows, inside `out`.
                unsafe {
                    *p.0.add(r) = v0[0];
                    *p.0.add(r + 1) = v1[0];
                    *p.0.add(r + 2) = v2[0];
                    *p.0.add(r + 3) = v3[0];
                }
                r += 4;
            }
            r
        };
        #[cfg(not(target_arch = "aarch64"))]
        let start = t * CHUNK;
        for r in start..end {
            prefetch_row(w, r + 2);
            let v = quant::vec_dot(w.ty, w.row(r), a);
            // SAFETY: each task writes only its own rows, inside `out`.
            unsafe { *p.0.add(r) = v };
        }
    };
    if tasks == 1 || pool.threads() == 1 {
        for t in 0..tasks {
            f(t)
        }
    } else {
        pool.for_each(tasks, &f);
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn matvec_packed(pool: &dyn Pool, pk: &crate::pack::Packed, a: &Act, p: SendPtr) {
    let (panels, nb) = (pk.panels(), pk.blocks());
    let acts = core::slice::from_ref(a);
    let f = |pi: usize| {
        let p = p;
        if pi + 1 < panels {
            prefetch_bytes(&pk.panel(pi + 1)[..(nb * pk.block).min(4096)]);
        }
        let mut res = [[0f32; 16]; 8];
        crate::pack::run(pk.ty, pk.panel(pi), nb, acts, &mut res);
        for (r, &v) in res[0].iter().enumerate().take((pk.rows - pi * 16).min(16)) {
            // SAFETY: panel `pi` writes only its own rows, inside `out`.
            unsafe { *p.0.add(pi * 16 + r) = v };
        }
    };
    if panels == 1 || pool.threads() == 1 { (0..panels).for_each(f) } else { pool.for_each(panels, &f) }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn prefetch_bytes(b: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        let mut o = 0;
        while o < b.len() {
            // SAFETY: a prefetch is only a hint; the address is inside `b`.
            unsafe { core::arch::x86_64::_mm_prefetch(b.as_ptr().add(o) as *const i8, core::arch::x86_64::_MM_HINT_T0) };
            o += 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = b;
}

/// `outs[t] = W xs[t]` for a batch of activations (prompt prefill). Each weight row is
/// read once and used for every token while it is still in cache. `outs` is
/// `acts.len()` rows of `stride` floats.
pub fn matmat(pool: &dyn Pool, w: &Mat<'_>, acts: &mut [Act], outs: &mut [f32], stride: usize) {
    for a in acts.iter() {
        assert_eq!(a.f.len(), w.cols, "matmat: activation length");
    }
    #[cfg(target_arch = "aarch64")]
    if !crate::cpu::exact() && crate::cpu::features().sme && acts.len() >= 8 {
        return crate::cpu::sme::matmat(pool, w, acts, outs, stride);
    }
    // Quantising the activations is per token: spread it over the pool too.
    let kind = w.ty.act();
    let ap = SendAct(acts.as_mut_ptr());
    let prep = |k: usize| {
        let ap = ap;
        // SAFETY: each task prepares only activation `k`.
        unsafe { (*ap.0.add(k)).prepare(kind) };
    };
    if pool.threads() == 1 {
        (0..acts.len()).for_each(prep)
    } else {
        pool.for_each(acts.len(), &prep)
    }
    assert!(stride >= w.rows && outs.len() >= acts.len() * stride);
    let acts: &[Act] = acts;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    // Exact mode wants dequantised weights against f32 activations: file layout only.
    if let Some(pk) = w.pack.as_ref().filter(|_| !crate::cpu::exact()) {
        return matmat_packed(pool, pk, acts, outs, stride);
    }
    let p = SendPtr(outs.as_mut_ptr());
    let tasks = w.rows.div_ceil(CHUNK);
    let f = |t: usize| {
        let p = p;
        let end = ((t + 1) * CHUNK).min(w.rows);
        let mut r = t * CHUNK;
        while r < end {
            let two = r + 1 < end;
            prefetch_row(w, r + 2);
            prefetch_row(w, r + 3);
            let mut k = 0;
            while k + 4 <= acts.len() {
                let a4 = [&acts[k], &acts[k + 1], &acts[k + 2], &acts[k + 3]];
                let v = if two { quant::tile_2x4(w.ty, [w.row(r), w.row(r + 1)], a4) } else { [quant::vec_dot4(w.ty, w.row(r), a4), [0.0; 4]] };
                for (dr, v) in v.iter().enumerate().take(if two { 2 } else { 1 }) {
                    for (j, &v) in v.iter().enumerate() {
                        // SAFETY: task `t` writes only rows t*CHUNK..end of each output.
                        unsafe { *p.0.add((k + j) * stride + r + dr) = v };
                    }
                }
                k += 4;
            }
            for (k, a) in acts.iter().enumerate().skip(k) {
                for dr in 0..if two { 2 } else { 1 } {
                    let v = quant::vec_dot(w.ty, w.row(r + dr), a);
                    // SAFETY: as above.
                    unsafe { *p.0.add(k * stride + r + dr) = v };
                }
            }
            r += if two { 2 } else { 1 };
        }
    };
    if pool.threads() == 1 {
        (0..tasks).for_each(f)
    } else {
        pool.for_each(tasks, &f)
    }
}

/// `matmat` on packed weights: sixteen rows by up to eight tokens per kernel call.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn matmat_packed(pool: &dyn Pool, pk: &crate::pack::Packed, acts: &[Act], outs: &mut [f32], stride: usize) {
    let (panels, nb) = (pk.panels(), pk.blocks());
    let p = SendPtr(outs.as_mut_ptr());
    const PER_TASK: usize = 2;
    let f = |t: usize| {
        let p = p;
        for pi in t * PER_TASK..((t + 1) * PER_TASK).min(panels) {
            let panel = pk.panel(pi);
            let valid = (pk.rows - pi * 16).min(16);
            let mut t0 = 0;
            while t0 < acts.len() {
                let n = (acts.len() - t0).min(8);
                let mut res = [[0f32; 16]; 8];
                crate::pack::run(pk.ty, panel, nb, &acts[t0..t0 + n], &mut res);
                for (j, row) in res.iter().enumerate().take(n) {
                    for (r, &v) in row.iter().enumerate().take(valid) {
                        // SAFETY: task `t` writes only its panels' rows of each output.
                        unsafe { *p.0.add((t0 + j) * stride + pi * 16 + r) = v };
                    }
                }
                t0 += n;
            }
        }
    };
    let tasks = panels.div_ceil(PER_TASK);
    if pool.threads() == 1 { (0..tasks).for_each(f) } else { pool.for_each(tasks, &f) }
}

/// `a · b` in f32 (attention scores).
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::features().avx2_fma {
        let n = a.len().min(b.len());
        // SAFETY: AVX2+FMA checked; the byte view covers exactly `n` floats of `a`.
        return unsafe { crate::cpu::avx2::f32_dot(core::slice::from_raw_parts(a.as_ptr() as *const u8, n * 4), &b[..n]) };
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on AArch64; loads stay inside both slices.
    unsafe {
        use core::arch::aarch64::*;
        let n = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        while i + 16 <= n {
            for (k, acc) in acc.iter_mut().enumerate() {
                *acc = vfmaq_f32(*acc, vld1q_f32(pa.add(i + 4 * k)), vld1q_f32(pb.add(i + 4 * k)));
            }
            i += 16;
        }
        while i + 4 <= n {
            acc[0] = vfmaq_f32(acc[0], vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            i += 4;
        }
        let mut s = vaddvq_f32(vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3])));
        while i < n {
            s += a[i] * b[i];
            i += 1;
        }
        s
    }
    #[cfg(not(target_arch = "aarch64"))]
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Causal attention for `nq` consecutive queries of one head at positions
/// `pos0..pos0+nq` (prompt reading): query `i` at `q[i*qs..]`, output at `o[i*os..]`,
/// keys/values as in [`attend`]. `sc` is scratch for the one-query path.
pub fn attend_many(q: &[f32], qs: usize, k: &[u16], v: &[u16], stride: usize, nq: usize, pos0: usize, hd: usize, scale: f32, sc: &mut [f32], o: &mut [f32], os: usize) {
    assert!(nq >= 1 && o.len() >= (nq - 1) * os + hd);
    // SAFETY: `o` covers every row written, and is exclusively ours.
    unsafe { attend_many_raw(q, qs, k, v, stride, nq, pos0, hd, scale, sc, o.as_mut_ptr(), os) }
}

/// [`attend_many`] writing through a raw pointer, so threads can each fill one
/// head's strided columns of a shared output without overlapping `&mut` slices.
///
/// # Safety
/// `o.add(i*os + d)` for `i < nq`, `d < hd` must be valid for writes and not be
/// accessed by anyone else during the call.
pub unsafe fn attend_many_raw(q: &[f32], qs: usize, k: &[u16], v: &[u16], stride: usize, nq: usize, pos0: usize, hd: usize, scale: f32, sc: &mut [f32], o: *mut f32, os: usize) {
    assert!(nq >= 1 && q.len() >= (nq - 1) * qs + hd);
    let nk = pos0 + nq;
    assert!(k.len() >= (nk - 1) * stride + hd && v.len() >= (nk - 1) * stride + hd);
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::features().avx512 && crate::cpu::features().f16c && (hd == 64 || hd == 128) {
        let mut i = 0;
        while i < nq {
            let n = (nq - i).min(16);
            // SAFETY: AVX-512 checked; the asserts bound every query, key and value
            // index, and the caller every output index.
            let (qp, op) = (q.as_ptr().add(i * qs), o.add(i * os));
            if hd == 64 {
                crate::cpu::avx512::attend_tile::<64>(qp, qs, k.as_ptr(), v.as_ptr(), stride, n, pos0 + i, scale, op, os)
            } else {
                crate::cpu::avx512::attend_tile::<128>(qp, qs, k.as_ptr(), v.as_ptr(), stride, n, pos0 + i, scale, op, os)
            }
            i += n;
        }
        return;
    }
    for i in 0..nq {
        // SAFETY: row i's hd outputs are the caller's to write.
        let out = core::slice::from_raw_parts_mut(o.add(i * os), hd);
        attend(&q[i * qs..i * qs + hd], k, v, stride, pos0 + i + 1, scale, sc, out);
    }
}

/// One attention head: `sc[j] = scale·q·k_j` for `n` keys (key j at `k[j*stride..]`),
/// softmax over them, and `o = Σ sc[j]·v_j`. `sc` keeps the probabilities. Keys and
/// values are halves (the KV cache stores f16: half the memory and half the reading
/// per token, the same as llama.cpp's default).
pub fn attend(q: &[f32], k: &[u16], v: &[u16], stride: usize, n: usize, scale: f32, sc: &mut [f32], o: &mut [f32]) {
    let hd = q.len();
    assert!(n >= 1 && sc.len() >= n && o.len() >= hd);
    assert!(k.len() >= (n - 1) * stride + hd && v.len() >= (n - 1) * stride + hd);
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::features().avx2_fma && crate::cpu::features().f16c && hd % 8 == 0 {
        // SAFETY: AVX2+FMA+F16C checked; the asserts above bound every load and store.
        unsafe {
            match hd / 8 {
                8 => return crate::cpu::avx2::attend::<8>(q, k, v, stride, n, scale, sc, o),
                16 => return crate::cpu::avx2::attend::<16>(q, k, v, stride, n, scale, sc, o),
                _ => {}
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    if hd % 4 == 0 {
        // SAFETY: NEON is baseline on AArch64; the asserts above bound every access.
        unsafe {
            match hd / 4 {
                16 => return crate::cpu::neon::attend::<16>(q, k, v, stride, n, scale, sc, o),
                32 => return crate::cpu::neon::attend::<32>(q, k, v, stride, n, scale, sc, o),
                _ => {}
            }
        }
    }
    let h = crate::f16::f16_to_f32;
    for j in 0..n {
        let kj = &k[j * stride..j * stride + hd];
        sc[j] = q.iter().zip(kj).map(|(&a, &b)| a * h(b)).sum::<f32>() * scale;
    }
    softmax(&mut sc[..n]);
    o[..hd].fill(0.0);
    for j in 0..n {
        for (o, &b) in o[..hd].iter_mut().zip(&v[j * stride..j * stride + hd]) {
            *o += sc[j] * h(b);
        }
    }
}

/// `dst = src` as halves, rounded to nearest even (bit-identical on every path).
pub fn to_f16(dst: &mut [u16], src: &[f32]) {
    let n = dst.len().min(src.len());
    let mut i = 0;
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::features().f16c {
        // SAFETY: F16C checked; every access is below `n`.
        unsafe { i = crate::cpu::avx2::to_f16(dst.as_mut_ptr(), src.as_ptr(), n) };
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: half conversion is baseline on AArch64; every access is below `n`.
    unsafe {
        while i + 4 <= n {
            crate::cpu::neon::sth(dst.as_mut_ptr().add(i), core::arch::aarch64::vld1q_f32(src.as_ptr().add(i)));
            i += 4;
        }
    }
    while i < n {
        dst[i] = crate::f16::f32_to_f16(src[i]);
        i += 1;
    }
}

/// `o += w * v`.
#[inline]
pub fn axpy(o: &mut [f32], w: f32, v: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::features().avx2_fma {
        // SAFETY: AVX2+FMA checked.
        return unsafe { crate::cpu::avx2::axpy(o, w, v) };
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on AArch64; loads and stores stay inside the slices.
    unsafe {
        use core::arch::aarch64::*;
        let n = o.len().min(v.len());
        let (po, pv) = (o.as_mut_ptr(), v.as_ptr());
        let wv = vdupq_n_f32(w);
        let mut i = 0;
        while i + 4 <= n {
            vst1q_f32(po.add(i), vfmaq_f32(vld1q_f32(po.add(i)), vld1q_f32(pv.add(i)), wv));
            i += 4;
        }
        while i < n {
            o[i] += w * v[i];
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (o, v) in o.iter_mut().zip(v) {
        *o += w * v;
    }
}

pub fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / libm_sqrt(ss + eps);
    for i in 0..x.len() {
        out[i] = x[i] * s * w[i];
    }
}

pub fn rmsnorm_in_place(x: &mut [f32], w: &[f32], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / libm_sqrt(ss + eps);
    for i in 0..x.len() {
        x[i] *= s * w[i];
    }
}

pub fn softmax(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::features().avx2_fma {
        // SAFETY: AVX2+FMA checked.
        return unsafe { crate::cpu::avx2::softmax(x) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::cpu::features().neon {
        // SAFETY: NEON checked (baseline on AArch64, respects `force_scalar`).
        return unsafe { crate::cpu::neon::softmax(x) };
    }
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = exp(*v - max);
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}

/// How a model pairs the dimensions it rotates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeKind {
    /// Adjacent pairs (2i, 2i+1): Llama, Mistral (GGUF stores q/k permuted for this).
    Normal,
    /// Halves (i, i + d/2): Qwen, Phi-3, Gemma, GPT-NeoX.
    Neox,
}

/// Per-dimension inverse frequencies for one head, `rot/2` of them.
pub fn rope_freqs(rot: usize, base: f32, factors: Option<&[f32]>) -> Vec<f32> {
    (0..rot / 2)
        .map(|i| {
            let f = powf(base, -((2 * i) as f32) / rot as f32);
            match factors {
                Some(ff) => f / ff[i],
                None => f,
            }
        })
        .collect()
}

/// Rotates every head in `x` (`heads * hd` values) for position `pos`.
pub fn rope(x: &mut [f32], heads: usize, hd: usize, rot: usize, pos: usize, freqs: &[f32], kind: RopeKind) {
    for i in 0..rot / 2 {
        let t = pos as f32 * freqs[i];
        let (s, c) = (sin(t), cos(t));
        for hh in 0..heads {
            let v = &mut x[hh * hd..(hh + 1) * hd];
            let (a, b) = match kind {
                RopeKind::Normal => (2 * i, 2 * i + 1),
                RopeKind::Neox => (i, i + rot / 2),
            };
            let (x0, x1) = (v[a], v[b]);
            v[a] = x0 * c - x1 * s;
            v[b] = x0 * s + x1 * c;
        }
    }
}

// Float maths without std: f64 where precision matters (RoPE angles get large).
#[inline]
pub fn libm_sqrt(x: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)))
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on AArch64.
    unsafe {
        use core::arch::aarch64::*;
        vget_lane_f32::<0>(vsqrt_f32(vdup_n_f32(x)))
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let mut g = x;
        for _ in 0..20 {
            g = 0.5 * (g + x / g);
        }
        g
    }
}

/// e^x, accurate to about 1 ulp over the range softmax and SiLU use.
#[inline]
pub fn exp(x: f32) -> f32 {
    if x < -87.3 {
        return 0.0;
    }
    if x > 88.7 {
        return f32::INFINITY;
    }
    // Cephes expf: x = n·ln2 + r with |r| <= ln2/2, a degree-6 polynomial for e^r
    // (about 1 ulp), and 2^n put straight into the exponent bits.
    let n = floor(x * core::f32::consts::LOG2_E + 0.5);
    let r = x - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let z = r * r;
    let p = (((((1.987_569_1e-4 * r + 1.398_199_9e-3) * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r + 0.166_666_65) * r + 0.5) * z + r + 1.0;
    p * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

fn floor(x: f32) -> f32 {
    let t = x as i32 as f32;
    if t > x { t - 1.0 } else { t }
}

/// `a[i] = silu(a[i]) * b[i]` (SwiGLU's gate).
pub fn silu_mul(a: &mut [f32], b: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::features().avx2_fma {
        // SAFETY: AVX2+FMA checked.
        return unsafe { crate::cpu::avx2::silu_mul(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::cpu::features().neon {
        // SAFETY: NEON checked (baseline on AArch64, respects `force_scalar`).
        return unsafe { crate::cpu::neon::silu_mul(a, b) };
    }
    for (a, b) in a.iter_mut().zip(b) {
        *a = silu(*a) * b;
    }
}

/// Natural log for positive finite x (series; used off the hot path).
pub fn ln(x: f64) -> f64 {
    // x = m * 2^e with m in [1,2); ln m by atanh series.
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut term = s;
    let mut sum = 0.0;
    let mut n = 1.0;
    for _ in 0..30 {
        sum += term / n;
        term *= s2;
        n += 2.0;
    }
    2.0 * sum + e as f64 * core::f64::consts::LN_2
}

fn exp64(x: f64) -> f64 {
    const LN2: f64 = core::f64::consts::LN_2;
    let k = (x / LN2).round_ties_even_compat();
    let r = x - k * LN2;
    let mut term = 1.0f64;
    let mut sum = 1.0f64;
    for n in 1..20 {
        term *= r / n as f64;
        sum += term;
    }
    sum * f64::from_bits(((k as i64 + 1023) as u64) << 52)
}

trait RoundCompat {
    fn round_ties_even_compat(self) -> f64;
}
impl RoundCompat for f64 {
    fn round_ties_even_compat(self) -> f64 {
        let t = self as i64 as f64;
        let f = self - t;
        if f >= 0.5 { t + 1.0 } else if f <= -0.5 { t - 1.0 } else { t }
    }
}

pub fn powf(b: f32, e: f32) -> f32 {
    exp64(e as f64 * ln(b as f64)) as f32
}

fn reduce(t: f64) -> f64 {
    const TAU: f64 = core::f64::consts::TAU;
    let k = (t / TAU) as i64 as f64;
    let mut r = t - k * TAU;
    if r > core::f64::consts::PI {
        r -= TAU;
    } else if r < -core::f64::consts::PI {
        r += TAU;
    }
    r
}

fn sin64(r: f64) -> f64 {
    let r2 = r * r;
    let mut term = r;
    let mut sum = r;
    for n in 1..12 {
        term *= -r2 / ((2 * n) as f64 * (2 * n + 1) as f64);
        sum += term;
    }
    sum
}

fn cos64(r: f64) -> f64 {
    let r2 = r * r;
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..12 {
        term *= -r2 / ((2 * n - 1) as f64 * (2 * n) as f64);
        sum += term;
    }
    sum
}

pub fn sin(t: f32) -> f32 {
    sin64(reduce(t as f64)) as f32
}
pub fn cos(t: f32) -> f32 {
    cos64(reduce(t as f64)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn maths_close_to_std() {
        for i in -800..800 {
            let x = i as f32 * 0.1;
            let r = exp(x);
            let e = (x as f64).exp() as f32;
            assert!((r - e).abs() <= e * 2e-7, "exp({x}) {r} vs {e}");
        }
        for i in 0..4000 {
            let t = i as f32 * 1.37;
            assert!((sin(t) as f64 - (t as f64).sin()).abs() < 1e-6, "sin {t}");
            assert!((cos(t) as f64 - (t as f64).cos()).abs() < 1e-6, "cos {t}");
        }
        assert!((powf(10000.0, -0.5) - 0.01).abs() < 1e-9);
        assert!((powf(500000.0, -0.25) as f64 - 500000f64.powf(-0.25)).abs() < 1e-9);
    }
}
