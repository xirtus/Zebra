// SPDX-License-Identifier: GPL-3.0-only
//! The model on a Metal device: weights uploaded once (still quantised), and one
//! command buffer per pass that runs every layer on the GPU.
//!
//! Apple Silicon memory is unified, so every buffer here is shared: the CPU writes
//! the embeddings and reads the logits and the key/value cache in place, with no
//! copies between "host" and "device".

use crate::objc::{self, error_text, msg, nsstring, sel, Id, MtlSize, Obj, Sel};
use crate::repack::{self, Kind};
use std::ffi::c_void;
use std::sync::Arc;
use zebra::model::{Accel, Ffn, Model};
use zebra::ops::{self, Mat, RopeKind};

/// A shared-storage Metal buffer and its CPU address.
struct Buf {
    obj: Obj,
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the memory is owned by the Metal buffer; access is coordinated by the
// owner (written by the CPU only while no command buffer is in flight).
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    fn new(dev: Id, len: usize) -> Result<Buf, String> {
        let len = len.max(16);
        // SAFETY: a plain allocation call; options 0 = shared storage, zero-filled.
        let obj = unsafe { msg!(Id; dev, sel("newBufferWithLength:options:"), usize: len, usize: 0) };
        if obj.is_null() {
            return Err(format!("Metal could not allocate {} MiB", len >> 20));
        }
        // SAFETY: shared buffers have a CPU address for their whole life.
        let ptr = unsafe { msg!(*mut c_void; obj, sel("contents")) } as *mut u8;
        Ok(Buf { obj: Obj(obj), ptr, len })
    }
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: `ptr..ptr+len` is this buffer's storage.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    fn f32s(&self) -> &[f32] {
        // SAFETY: Metal buffer storage is page-aligned.
        unsafe { std::slice::from_raw_parts(self.ptr as *const f32, self.len / 4) }
    }
    fn f32s_mut(&mut self) -> &mut [f32] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut f32, self.len / 4) }
    }
    fn u16s(&self) -> &[u16] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u16, self.len / 2) }
    }
    fn u16s_mut(&mut self) -> &mut [u16] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u16, self.len / 2) }
    }
}

/// One weight matrix on the device.
struct Wt {
    buf: Buf,
    kind: Kind,
    rows: usize,
    cols: usize,
}

struct LayerW {
    q: Wt,
    k: Wt,
    v: Wt,
    o: Wt,
    gate: Wt,
    up: Wt,
    down: Wt,
}

/// Pipelines: `[kind][0]` one token, `[kind][1]` four tokens a thread.
struct Pipes {
    mat: [[Obj; 2]; 4],
    rmsnorm: Obj,
    rope_store: Obj,
    attend: Obj,
}

/// Selectors used on every pass, looked up once.
struct Sels {
    set_pipeline: Sel,
    set_buffer: Sel,
    set_bytes: Sel,
    dispatch: Sel,
}

// SAFETY: selectors are interned, immutable runtime constants.
unsafe impl Send for Sels {}
unsafe impl Sync for Sels {}

/// The weights and kernels of one model on the default Metal device. Shared by every
/// sequence that runs it.
pub struct MetalModel {
    dev: Obj,
    queue: Obj,
    pipes: Pipes,
    sels: Sels,
    layers: Vec<LayerW>,
    output: Wt,
    /// `[attn_norm, ffn_norm]` per layer, then the output norm, `dim` floats each.
    norms: Buf,
    freqs: Vec<f32>,
    dim: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    ff: usize,
    vocab: usize,
    eps: f32,
    rot: usize,
    neox: bool,
    name: String,
    weight_bytes: usize,
}

#[repr(C)]
struct MatArgs {
    cols: u32,
    rows: u32,
    n_tok: u32,
    acc: u32,
    row_words: u32,
    silu: u32,
    pad: [u32; 2],
}

#[repr(C)]
struct NormArgs {
    n: u32,
    eps: f32,
    pad: [u32; 2],
}

#[repr(C)]
struct RopeArgs {
    heads: u32,
    kv_heads: u32,
    hd: u32,
    rot: u32,
    neox: u32,
    pos0: u32,
    kvd: u32,
    pad: u32,
}

#[repr(C)]
struct AttArgs {
    heads: u32,
    group: u32,
    hd: u32,
    kvd: u32,
    pos0: u32,
    ctx: u32,
    scale: f32,
    pad: u32,
}

fn kind_index(k: Kind) -> usize {
    match k {
        Kind::Q4k => 0,
        Kind::Q6k => 1,
        Kind::F32 => 2,
        Kind::F16 => 3,
    }
}

impl MetalModel {
    /// Uploads `m` to the default Metal device. `Err` says why this model or this
    /// machine cannot use the GPU (the caller then stays on the CPU).
    pub fn new(m: &Model<'_>) -> Result<Arc<MetalModel>, String> {
        let c = &m.cfg;
        for l in &m.layers {
            if l.bq.is_some() || l.bk.is_some() || l.bv.is_some() {
                return Err("attention biases are not on the GPU yet".into());
            }
            if l.q_norm.is_some() || l.k_norm.is_some() {
                return Err("per-head q/k norms are not on the GPU yet".into());
            }
            if matches!(l.ffn, Ffn::Moe { .. }) {
                return Err("mixture-of-experts layers are not on the GPU yet".into());
            }
        }
        if c.head_dim % 4 != 0 {
            return Err("head width is not a multiple of 4".into());
        }
        objc::pool(|| {
            // SAFETY: plain Metal calls with checked results; objects are owned by `Obj`.
            unsafe {
                let dev = MTLCreateSystemDefaultDevice_checked()?;
                let queue = Obj(msg!(Id; dev.0, sel("newCommandQueue")));
                if queue.0.is_null() {
                    return Err("Metal: no command queue".into());
                }
                let name = {
                    let n: Id = msg!(Id; dev.0, sel("name"));
                    let p = msg!(*const std::ffi::c_char; n, sel("UTF8String"));
                    if p.is_null() { String::from("Metal device") } else { std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned() }
                };
                let pipes = Pipes::build(dev.0)?;
                let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
                let mut weight_bytes = 0;
                let mut up = |w: &Mat<'_>| -> Result<Wt, String> {
                    let kind = Kind::of(w.ty);
                    if matches!(kind, Kind::Q4k | Kind::Q6k) && w.cols % 256 != 0 {
                        return Err("a K-quant matrix whose width is not a multiple of 256".into());
                    }
                    let mut buf = Buf::new(dev.0, kind.row_bytes(w.cols) * w.rows)?;
                    repack::repack(w.ty, w.cols, w.rows, w.data, buf.bytes_mut(), threads);
                    weight_bytes += buf.len;
                    Ok(Wt { buf, kind, rows: w.rows, cols: w.cols })
                };
                let mut layers = Vec::with_capacity(m.layers.len());
                for l in &m.layers {
                    let Ffn::Dense { gate, up: fup, down } = &l.ffn else { unreachable!() };
                    layers.push(LayerW { q: up(&l.wq)?, k: up(&l.wk)?, v: up(&l.wv)?, o: up(&l.wo)?, gate: up(gate)?, up: up(fup)?, down: up(down)? });
                }
                let output = up(&m.output)?;
                let d = c.dim;
                let mut norms = Buf::new(dev.0, (2 * m.layers.len() + 1) * d * 4)?;
                {
                    let n = norms.f32s_mut();
                    for (i, l) in m.layers.iter().enumerate() {
                        n[2 * i * d..(2 * i + 1) * d].copy_from_slice(&l.attn_norm);
                        n[(2 * i + 1) * d..(2 * i + 2) * d].copy_from_slice(&l.ffn_norm);
                    }
                    let at = 2 * m.layers.len() * d;
                    n[at..at + d].copy_from_slice(&m.out_norm);
                }
                Ok(Arc::new(MetalModel {
                    dev,
                    queue,
                    pipes,
                    sels: Sels {
                        set_pipeline: sel("setComputePipelineState:"),
                        set_buffer: sel("setBuffer:offset:atIndex:"),
                        set_bytes: sel("setBytes:length:atIndex:"),
                        dispatch: sel("dispatchThreadgroups:threadsPerThreadgroup:"),
                    },
                    layers,
                    output,
                    norms,
                    freqs: m.freqs.clone(),
                    dim: d,
                    heads: c.heads,
                    kv_heads: c.kv_heads,
                    hd: c.head_dim,
                    ff: c.ff,
                    vocab: c.vocab,
                    eps: c.eps,
                    rot: c.rope_dim,
                    neox: c.rope == RopeKind::Neox,
                    name,
                    weight_bytes,
                }))
            }
        })
    }

    /// The device's name ("Apple M5", ...).
    pub fn device(&self) -> &str {
        &self.name
    }

    /// Bytes of weights held on the device.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// A sequence with room for `ctx` positions.
    pub fn seq(self: &Arc<Self>, ctx: usize) -> Result<MetalSeq, String> {
        MetalSeq::new(self.clone(), ctx)
    }
}

#[allow(non_snake_case)]
unsafe fn MTLCreateSystemDefaultDevice_checked() -> Result<Obj, String> {
    let d = objc::MTLCreateSystemDefaultDevice();
    if d.is_null() {
        return Err("no Metal device on this machine".into());
    }
    Ok(Obj(d))
}

impl Pipes {
    unsafe fn build(dev: Id) -> Result<Pipes, String> {
        let src = nsstring(crate::KERNELS);
        let mut err: Id = std::ptr::null_mut();
        let lib = Obj(msg!(Id; dev, sel("newLibraryWithSource:options:error:"), Id: src.0, Id: std::ptr::null_mut(), *mut Id: &mut err));
        if lib.0.is_null() {
            return Err(format!("Metal kernels did not compile: {}", error_text(err)));
        }
        let pipe = |name: &str| -> Result<Obj, String> {
            let n = nsstring(name);
            let f = Obj(msg!(Id; lib.0, sel("newFunctionWithName:"), Id: n.0));
            if f.0.is_null() {
                return Err(format!("Metal kernel {name} is missing"));
            }
            let mut err: Id = std::ptr::null_mut();
            let p = Obj(msg!(Id; dev, sel("newComputePipelineStateWithFunction:error:"), Id: f.0, *mut Id: &mut err));
            if p.0.is_null() {
                return Err(format!("Metal kernel {name}: {}", error_text(err)));
            }
            Ok(p)
        };
        Ok(Pipes {
            mat: [
                [pipe("mat_q4k_1")?, pipe("mat_q4k_4")?],
                [pipe("mat_q6k_1")?, pipe("mat_q6k_4")?],
                [pipe("mat_f32_1")?, pipe("mat_f32_4")?],
                [pipe("mat_f16_1")?, pipe("mat_f16_4")?],
            ],
            rmsnorm: pipe("rmsnorm")?,
            rope_store: pipe("rope_store")?,
            attend: pipe("attend")?,
        })
    }
}

/// One sequence on the device: its activations, scratch and key/value cache.
pub struct MetalSeq {
    m: Arc<MetalModel>,
    ctx: usize,
    batch: usize,
    x: Buf,
    xb: Buf,
    q: Buf,
    kt: Buf,
    vt: Buf,
    att: Buf,
    hb: Buf,
    hb2: Buf,
    scores: Buf,
    tab: Buf,
    logits: Buf,
    /// Rows `logits` holds (grown the first time every token's logits are asked for).
    logit_rows: usize,
    kc: Buf,
    vc: Buf,
}

/// An encoder plus the cached selectors: the handful of calls a pass is made of.
struct Enc<'a> {
    enc: Id,
    s: &'a Sels,
}

impl Enc<'_> {
    fn pipeline(&self, p: &Obj) {
        // SAFETY: a live encoder and pipeline state.
        unsafe { msg!((); self.enc, self.s.set_pipeline, Id: p.0) }
    }
    fn buf(&self, index: usize, b: &Buf, offset: usize) {
        debug_assert!(offset < b.len && offset % 4 == 0);
        // SAFETY: a live encoder and buffer; the offset is inside the buffer.
        unsafe { msg!((); self.enc, self.s.set_buffer, Id: b.obj.0, usize: offset, usize: index) }
    }
    fn args<T>(&self, index: usize, a: &T) {
        // SAFETY: Metal copies `size_of::<T>()` bytes before returning.
        unsafe { msg!((); self.enc, self.s.set_bytes, *const c_void: a as *const T as *const c_void, usize: std::mem::size_of::<T>(), usize: index) }
    }
    fn dispatch(&self, groups: (usize, usize, usize), threads: (usize, usize, usize)) {
        let g = MtlSize { w: groups.0, h: groups.1, d: groups.2 };
        let t = MtlSize { w: threads.0, h: threads.1, d: threads.2 };
        // SAFETY: a live encoder with pipeline and buffers set.
        unsafe { msg!((); self.enc, self.s.dispatch, MtlSize: g, MtlSize: t) }
    }
}

impl MetalSeq {
    fn new(m: Arc<MetalModel>, ctx: usize) -> Result<MetalSeq, String> {
        let ctx = ctx.max(1);
        let (d, qd, kvd) = (m.dim, m.heads * m.hd, m.kv_heads * m.hd);
        // The attention scratch is [token][head][ctx] floats: keep it under 256 MiB.
        let fit = (256usize << 20) / (m.heads * ctx * 4).max(1);
        let want = std::env::var("ZEBRA_METAL_BATCH").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(64);
        let mut batch = want.min(fit).min(ctx).max(1);
        if batch >= 4 {
            batch -= batch % 4;
        }
        let dev = m.dev.0;
        let f = |n: usize| Buf::new(dev, n * 4);
        Ok(MetalSeq {
            x: f(batch * d)?,
            xb: f(batch * d)?,
            q: f(batch * qd)?,
            kt: f(batch * kvd)?,
            vt: f(batch * kvd)?,
            att: f(batch * qd)?,
            hb: f(batch * m.ff)?,
            hb2: f(batch * m.ff)?,
            scores: f(batch * m.heads * ctx)?,
            tab: f(batch * m.hd)?,
            logits: f(m.vocab)?,
            logit_rows: 1,
            kc: Buf::new(dev, m.layers.len() * ctx * kvd * 2)?,
            vc: Buf::new(dev, m.layers.len() * ctx * kvd * 2)?,
            ctx,
            batch,
            m,
        })
    }

    fn mat(&self, e: &Enc<'_>, w: &Wt, x: &Buf, x_off: usize, gate: Option<&Buf>, y: &Buf, n: usize, acc: bool) {
        let m = &self.m;
        let many = n > 1;
        let nt = if many { 4 } else { 1 };
        e.pipeline(&m.pipes.mat[kind_index(w.kind)][many as usize]);
        e.buf(0, &w.buf, 0);
        // With a gate the input is silu(gate) * x (the feed-forward's middle).
        match gate {
            Some(g) => {
                e.buf(1, g, 0);
                e.buf(2, x, x_off);
            }
            None => {
                e.buf(1, x, x_off);
                e.buf(2, x, x_off);
            }
        }
        e.buf(3, y, 0);
        e.args(4, &MatArgs { cols: w.cols as u32, rows: w.rows as u32, n_tok: n as u32, acc: acc as u32, row_words: w.kind.row_words(w.cols) as u32, silu: gate.is_some() as u32, pad: [0; 2] });
        e.dispatch((n.div_ceil(nt), w.rows.div_ceil(8), 1), (32, 2, 1));
    }

    fn norm(&self, e: &Enc<'_>, x: &Buf, x_off: usize, which: usize, y: &Buf, n: usize) {
        let m = &self.m;
        e.pipeline(&m.pipes.rmsnorm);
        e.buf(0, x, x_off);
        e.buf(1, &m.norms, which * m.dim * 4);
        e.buf(2, y, 0);
        e.args(3, &NormArgs { n: m.dim as u32, eps: m.eps, pad: [0; 2] });
        e.dispatch((n, 1, 1), (32, 1, 1));
    }

    fn encode(&mut self, e: &Enc<'_>, pos: usize, n: usize, all: bool, last: bool) {
        let m = &*self.m;
        let (d, hd, kvd) = (m.dim, m.hd, m.kv_heads * m.hd);
        let layer_bytes = self.ctx * kvd * 2;
        for (li, l) in m.layers.iter().enumerate() {
            self.norm(e, &self.x, 0, 2 * li, &self.xb, n);
            self.mat(e, &l.q, &self.xb, 0, None, &self.q, n, false);
            self.mat(e, &l.k, &self.xb, 0, None, &self.kt, n, false);
            self.mat(e, &l.v, &self.xb, 0, None, &self.vt, n, false);

            e.pipeline(&m.pipes.rope_store);
            e.buf(0, &self.q, 0);
            e.buf(1, &self.kt, 0);
            e.buf(2, &self.vt, 0);
            e.buf(3, &self.kc, li * layer_bytes);
            e.buf(4, &self.vc, li * layer_bytes);
            e.buf(5, &self.tab, 0);
            e.args(6, &RopeArgs { heads: m.heads as u32, kv_heads: m.kv_heads as u32, hd: hd as u32, rot: m.rot as u32, neox: m.neox as u32, pos0: pos as u32, kvd: kvd as u32, pad: 0 });
            e.dispatch(((m.heads * hd / 2).div_ceil(32), n, 1), (32, 1, 1));

            e.pipeline(&m.pipes.attend);
            e.buf(0, &self.q, 0);
            e.buf(1, &self.kc, li * layer_bytes);
            e.buf(2, &self.vc, li * layer_bytes);
            e.buf(3, &self.scores, 0);
            e.buf(4, &self.att, 0);
            e.args(5, &AttArgs { heads: m.heads as u32, group: (m.heads / m.kv_heads) as u32, hd: hd as u32, kvd: kvd as u32, pos0: pos as u32, ctx: self.ctx as u32, scale: 1.0 / ops::libm_sqrt(hd as f32), pad: 0 });
            e.dispatch((m.heads, n, 1), (256, 1, 1));

            self.mat(e, &l.o, &self.att, 0, None, &self.x, n, true);
            self.norm(e, &self.x, 0, 2 * li + 1, &self.xb, n);
            self.mat(e, &l.gate, &self.xb, 0, None, &self.hb, n, false);
            self.mat(e, &l.up, &self.xb, 0, None, &self.hb2, n, false);
            self.mat(e, &l.down, &self.hb2, 0, Some(&self.hb), &self.x, n, true);
        }
        let out_norm = 2 * m.layers.len();
        if all {
            self.norm(e, &self.x, 0, out_norm, &self.xb, n);
            self.mat(e, &m.output, &self.xb, 0, None, &self.logits, n, false);
        } else if last {
            self.norm(e, &self.x, (n - 1) * d * 4, out_norm, &self.xb, 1);
            self.mat(e, &m.output, &self.xb, 0, None, &self.logits, 1, false);
        }
    }
}

impl Accel for MetalSeq {
    fn run(&mut self, pos: usize, x: &[f32], all: Option<&mut [f32]>, last: Option<&mut [f32]>) {
        let (d, hd, vocab) = (self.m.dim, self.m.hd, self.m.vocab);
        let n = x.len() / d;
        assert!(n >= 1 && n <= self.batch && pos + n <= self.ctx, "Metal pass out of range");
        if all.is_some() && self.logit_rows < n {
            self.logits = Buf::new(self.m.dev.0, self.batch * vocab * 4).expect("Metal: logits buffer");
            self.logit_rows = self.batch;
        }
        self.x.f32s_mut()[..n * d].copy_from_slice(x);
        // (cos, sin) of every rotated pair, the same numbers the CPU path uses.
        {
            let (rot, freqs) = (self.m.rot, &self.m.freqs);
            let tab = self.tab.f32s_mut();
            for t in 0..n {
                for p in 0..rot / 2 {
                    let a = (pos + t) as f32 * freqs[p];
                    tab[(t * (hd / 2) + p) * 2] = ops::cos(a);
                    tab[(t * (hd / 2) + p) * 2 + 1] = ops::sin(a);
                }
            }
        }
        objc::pool(|| {
            // SAFETY: Metal calls on live objects; the command buffer and encoder are
            // autoreleased into the pool around this closure.
            unsafe {
                let cb: Id = msg!(Id; self.m.queue.0, sel("commandBuffer"));
                let enc: Id = msg!(Id; cb, sel("computeCommandEncoder"));
                assert!(!cb.is_null() && !enc.is_null(), "Metal: no command buffer");
                let m = self.m.clone();
                let e = Enc { enc, s: &m.sels };
                self.encode(&e, pos, n, all.is_some(), last.is_some());
                msg!((); enc, sel("endEncoding"));
                msg!((); cb, sel("commit"));
                msg!((); cb, sel("waitUntilCompleted"));
                // 4 = completed, 5 = error
                let status: usize = msg!(usize; cb, sel("status"));
                if status != 4 {
                    let err: Id = msg!(Id; cb, sel("error"));
                    panic!("Metal pass failed (status {status}): {}", error_text(err));
                }
            }
        });
        if let Some(all) = all {
            all[..n * vocab].copy_from_slice(&self.logits.f32s()[..n * vocab]);
        } else if let Some(last) = last {
            last[..vocab].copy_from_slice(&self.logits.f32s()[..vocab]);
        }
    }

    fn batch(&self) -> usize {
        self.batch
    }

    fn kv(&self) -> (&[u16], &[u16]) {
        let n = self.m.layers.len() * self.ctx * self.m.kv_heads * self.m.hd;
        (&self.kc.u16s()[..n], &self.vc.u16s()[..n])
    }

    fn kv_mut(&mut self) -> (&mut [u16], &mut [u16]) {
        let n = self.m.layers.len() * self.ctx * self.m.kv_heads * self.m.hd;
        (&mut self.kc.u16s_mut()[..n], &mut self.vc.u16s_mut()[..n])
    }
}

/// Runs one matrix kernel alone: `y[t] = W x[t]` for `x.len() / cols` tokens, with
/// the gated input `silu(x) * gate` when `gate` is given. For the kernel tests.
pub fn probe_mat(ty: zebra::quant::GgmlType, cols: usize, rows: usize, data: &[u8], x: &[f32], gate: Option<&[f32]>) -> Result<Vec<f32>, String> {
    let n = x.len() / cols;
    objc::pool(|| {
        // SAFETY: plain Metal calls with checked results.
        unsafe {
            let dev = MTLCreateSystemDefaultDevice_checked()?;
            let queue = Obj(msg!(Id; dev.0, sel("newCommandQueue")));
            let pipes = Pipes::build(dev.0)?;
            let kind = Kind::of(ty);
            let mut w = Buf::new(dev.0, kind.row_bytes(cols) * rows)?;
            repack::repack(ty, cols, rows, data, w.bytes_mut(), 2);
            let mut xb = Buf::new(dev.0, x.len() * 4)?;
            xb.f32s_mut()[..x.len()].copy_from_slice(x);
            let mut gb = Buf::new(dev.0, x.len() * 4)?;
            if let Some(g) = gate {
                gb.f32s_mut()[..g.len()].copy_from_slice(g);
            }
            let y = Buf::new(dev.0, n * rows * 4)?;
            let sels = Sels {
                set_pipeline: sel("setComputePipelineState:"),
                set_buffer: sel("setBuffer:offset:atIndex:"),
                set_bytes: sel("setBytes:length:atIndex:"),
                dispatch: sel("dispatchThreadgroups:threadsPerThreadgroup:"),
            };
            let cb: Id = msg!(Id; queue.0, sel("commandBuffer"));
            let enc: Id = msg!(Id; cb, sel("computeCommandEncoder"));
            let e = Enc { enc, s: &sels };
            let many = n > 1;
            let nt = if many { 4 } else { 1 };
            e.pipeline(&pipes.mat[kind_index(kind)][many as usize]);
            e.buf(0, &w, 0);
            e.buf(1, &xb, 0);
            e.buf(2, &gb, 0);
            e.buf(3, &y, 0);
            e.args(4, &MatArgs { cols: cols as u32, rows: rows as u32, n_tok: n as u32, acc: 0, row_words: kind.row_words(cols) as u32, silu: gate.is_some() as u32, pad: [0; 2] });
            e.dispatch((n.div_ceil(nt), rows.div_ceil(8), 1), (32, 2, 1));
            msg!((); enc, sel("endEncoding"));
            msg!((); cb, sel("commit"));
            msg!((); cb, sel("waitUntilCompleted"));
            let status: usize = msg!(usize; cb, sel("status"));
            if status != 4 {
                return Err(format!("Metal pass failed (status {status}): {}", error_text(msg!(Id; cb, sel("error")))));
            }
            Ok(y.f32s()[..n * rows].to_vec())
        }
    })
}
