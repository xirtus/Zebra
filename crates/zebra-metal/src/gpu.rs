// SPDX-License-Identifier: GPL-3.0-only
//! The model on a Metal device: weights uploaded once (still quantised), and one
//! command buffer per pass that runs every layer on the GPU.
//!
//! Apple Silicon memory is unified, so every buffer here is shared: the CPU writes
//! the embeddings and reads the logits and the key/value cache in place, with no
//! copies between "host" and "device".

use crate::objc::{self, error_text, msg, nsstring, sel, Id, MtlSize, Obj, Sel};
use crate::repack::{self, Kind};
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::time::Instant;
use std::sync::Arc;
use zebra::lora::{Adapter, Mount, Target};
use zebra::model::{Accel, Ffn, GreedyBatchOutcome, Model, StepTiming, GREEDY_BATCH};
use zebra::ops::{Mat, RopeKind};
use zebra::tree::{validate_tree, TreeNode, MAX_TREE_NODES};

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
    fn i8s(&self) -> &[i8] {
        // SAFETY: Metal buffer storage is page-aligned.
        unsafe { std::slice::from_raw_parts(self.ptr as *const i8, self.len) }
    }
    fn i8s_mut(&mut self) -> &mut [i8] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut i8, self.len) }
    }
    fn u16s(&self) -> &[u16] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u16, self.len / 2) }
    }
    fn u16s_mut(&mut self) -> &mut [u16] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u16, self.len / 2) }
    }
    fn u32s(&self) -> &[u32] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u32, self.len / 4) }
    }
    fn u32s_mut(&mut self) -> &mut [u32] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u32, self.len / 4) }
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
    /// Attention biases (q, k, v one after another), the q and k head norms, and
    /// the `qkv_prep` flags: only layers that have any (Qwen 2 and 3).
    prep: Option<(Buf, Buf, u32)>,
    /// Mixture of experts: the router and the choice; `gate`, `up` and `down` then
    /// hold every expert one after another (`rows` is one expert's).
    moe: Option<MoeW>,
}

struct MoeW {
    router: Wt,
    experts: usize,
    used: usize,
    norm: bool,
}

/// Weight elements one expert of `w` takes (words, halves or floats).
fn expert_stride(w: &Wt) -> u32 {
    let elem = if w.kind == Kind::F16 { 2 } else { 4 };
    (w.kind.row_bytes(w.cols) * w.rows / elem) as u32
}

/// Where one matrix's LoRA factors are in an adapter's buffer (bytes).
#[derive(Clone, Copy)]
struct Factors {
    a: usize,
    b: usize,
    rank: usize,
    cols: usize,
    rows: usize,
}

/// A LoRA adapter on the device: its factors as floats in one buffer, uploaded
/// once and shared by every sequence that mounts it.
struct GpuAdapter {
    buf: Buf,
    /// The buffer's GPU address, for `lora_mix`'s table.
    addr: u64,
    /// `[layer][target]`.
    at: Vec<[Option<Factors>; 7]>,
}

/// The adapters a sequence runs with, each with its scale (the adapter's own
/// times the mount's).
type Mounted = Vec<(Arc<GpuAdapter>, f32)>;

/// Most ranks the `lora` kernel takes (LORA_RANK in the kernel source).
const LORA_RANK: usize = 256;

/// One token's adapter in `lora_mix`'s table (`LoraEnt` in the kernel source).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LoraEnt {
    a: u64,
    b: u64,
    rank: u32,
    scale: f32,
}

#[repr(C)]
struct LoraMixArgs {
    cols: u32,
    rows: u32,
    silu: u32,
    per: u32,
}

#[repr(C)]
struct LoraArgs {
    cols: u32,
    rows: u32,
    rank: u32,
    silu: u32,
    scale: f32,
    pad: [u32; 3],
}

/// Pipelines: `[kind][0]` one token, `[kind][1]` four tokens a thread.
struct Pipes {
    mat: [[Obj; 2]; 5],
    /// Tiled prompt kernels for Q4_K and Q6_K.
    gemm: [Obj; 3],
    /// The same on Metal 4's matrix units (MetalPerformancePrimitives), where the
    /// system compiles them; ZEBRA_METAL_MPP=0 turns them off.
    mpp: Option<[Obj; 3]>,
    /// The same with 16-token tiles, for short passes (drafting's check pass).
    mpp_small: Option<[Obj; 3]>,
    /// The long-pass Metal 4 kernels with the unpacking overlapped: eight SIMD groups.
    mppw: Option<[Obj; 3]>,
    /// Fast A4_64 kernels tuned on Apple M5: direct zero-barrier `n <= 8`, two-block
    /// contiguous `MN=16` double-buffered `MM=16` (`n = 9..=16`) and `MM=32` (`n = 17..=32`).
    a4_hb_8: Option<Obj>,
    mpp_a4_p2_16: Option<Obj>,
    mpp_a4_p2_32: Option<Obj>,
    mpp_a4_p2_16_sk4: Option<Obj>,
    mpp_a4_p2_32_sk4: Option<Obj>,
    reduce_sk4: Option<Obj>,
    rmsnorm: Obj,
    rope_store: Obj,
    rope_store_i8: Obj,
    qkv_prep: Obj,
    /// Mixture of experts: routed products per kind, the router's choice, the sum.
    moe: [Obj; 5],
    moe_route: Obj,
    moe_sum: Obj,
    /// Prompt passes grouped by expert (see `experts_grouped`): the sort, the gather
    /// of inputs, the 4-entry products per kind, the sum.
    moe_plan: Obj,
    moe_gather: Obj,
    moe_grp: [Obj; 5],
    moe_sum_grp: Obj,
    /// The same products on the tiled prompt kernels, a tile's entries through its
    /// expert: 32-entry `gemm` tiles, or 16-entry Metal 4 matrix-unit tiles.
    moe_gemm: [Obj; 3],
    moe_mpp: Option<[Obj; 3]>,
    silu_mul: Obj,
    to_half: Obj,
    /// A LoRA adapter's side path after a product: `y += scale * B (A x)`.
    lora: Obj,
    /// The same for a shared step whose tokens carry different adapters.
    lora_mix: Obj,
    /// One token through two K-quant matrices of one kind in one dispatch: Q4_K, Q6_K.
    pair: [Obj; 3],
    /// The same for three matrices (query, key, value).
    triple: [Obj; 3],
    /// Two tokens with the one-token arithmetic (exact drafting's check passes).
    exact: [Obj; 3],
    /// Greedy chain: first largest logit, and the tied embedding row of a token.
    argmax: Obj,
    argmax_top2_rows: Obj,
    gather_q6k: Obj,
    gather_a4: Obj,
    gather_q6k_tree: Obj,
    gather_a4_tree: Obj,
    attend: Obj,
    attend_i8: Obj,
    attend_tree: Obj,
    attend_tree_i8: Obj,
    /// A prompt pass's attention on the Metal 4 matrix units: heads 64, 128 wide.
    attend_tile: Option<[Obj; 2]>,
    attend_tile_i8: Option<[Obj; 2]>,
    /// One token's attention in chunks of keys, then the chunks added.
    attend_part: Obj,
    attend_part_i8: Obj,
    attend_part_i8_g3: Obj,
    attend_join: Obj,
    attend_join_i8: Obj,
    /// A shared step's rope and chunked attention for every sequence in one dispatch
    /// each (rope_store_m, attend_part_m, attend_join_m); ZEBRA_STEP_BATCH=0 is off.
    members: Option<[Obj; 3]>,
}

/// The tile of the Metal 4 prompt kernels: `MN` and `MM` in the kernel source.
/// Rows a thread group of the matrix-vector kernels covers and its SIMD groups
/// (ROWS * SGS and SGS in the kernel source).
const MV_ROWS: usize = 8;
const MV_SGS: usize = 4;
/// The same for the several-token kernels (ROWS_MULTI * SGS).
const MV_ROWS_MULTI: usize = 8;

/// Grouped prompt passes of mixture-of-experts layers (`experts_grouped`): entries a
/// tile (MOE_TILE in the kernels), most experts the sort takes (MOE_PLAN_MAX), and
/// the fewest tokens a pass that is grouped (shorter ones stay token by token).
const MOE_TILE: usize = 4;
const MOE_PLAN_MAX: usize = 512;
const MOE_GROUP_MIN: usize = 4;
/// Entries a tile of the tiled expert kernels: `moe_gemm_*` (GM in the kernels) and
/// the Metal 4 `moe_mpp_*`.
const MOE_GEMM_TILE: usize = 32;
const MOE_MPP_TILE: usize = 16;
/// Fewest entries an expert gets on average (tokens * k / experts) for the tiled
/// kernels; fewer would mostly multiply padding.
const MOE_TILED_MIN: usize = 8;

/// Room for the sorted (token, slot) entries of `n` tokens with tiles of `tile`:
/// each expert's run is padded to whole tiles. `shape`: (experts, experts a token, _).
fn moe_cap_tile(n: usize, shape: (usize, usize, usize), tile: usize) -> usize {
    (n * shape.1 + shape.0 * (tile - 1)).next_multiple_of(tile)
}

/// Room for any tile size (buffers).
fn moe_cap(n: usize, shape: (usize, usize, usize)) -> usize {
    moe_cap_tile(n, shape, MOE_GEMM_TILE)
}

/// ZEBRA_MOE_PER_TOKEN=1 (or `zebra::cpu::set_moe_per_token`) keeps prompt passes of
/// mixture-of-experts layers token by token: the old path, for A/B runs.
fn moe_per_token() -> bool {
    zebra::cpu::moe_per_token() || std::env::var("ZEBRA_MOE_PER_TOKEN").as_deref() == Ok("1")
}

/// Keys a thread group of `attend_part` takes (DCH in the kernel source).
const DCH: usize = 256;
/// Keys a thread group of `attend_part_i8` takes (`DCH_I8` in the kernel source),
/// matching `f16` `DCH = 256` bytes per threadgroup.
const DCH_I8: usize = 512;
const MPP_ROWS: usize = 32;
const MPP_TOKENS: usize = 128;
/// Tokens a tile of the short-pass kernels (`mpp_*_s`).
const MPP_SMALL_TOKENS: usize = 16;

/// Top-1 minus top-2 logit under which a shared step's faster products are not
/// trusted. Measured on Llama 3.2 3B (MLX 4-bit), the faster products' logits differ
/// from the exact ones by at most 0.0009, so 0.01 leaves ten times that; it redoes a
/// sixth as many tokens as drafting's 0.05 did. ZEBRA_NEAR_TIE sets another bound.
const NEAR_TIE: f32 = 0.01;

fn near_tie() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ZEBRA_NEAR_TIE").ok().and_then(|v| v.parse().ok()).unwrap_or(NEAR_TIE))
}

fn top2_margin(l: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &v in l {
        if v > a {
            b = a;
            a = v;
        } else if v > b {
            b = v;
        }
    }
    a - b
}

impl Pipes {
    /// The tiled prompt kernel for `kind` and the rows and tokens one of its thread
    /// groups (128 threads) owns.
    /// ... and the SIMD groups of a thread group.
    fn tiled(&self, kind: Kind, n: usize) -> (&Obj, (usize, usize, usize)) {
        match (&self.mpp, &self.mpp_small, &self.mppw) {
            (Some(_), Some(p), _) if n <= MPP_SMALL_TOKENS => (&p[kind_index(kind)], (MPP_ROWS, MPP_SMALL_TOKENS, 4)),
            (Some(_), _, Some(p)) => (&p[kind_index(kind)], (MPP_ROWS, MPP_TOKENS, 8)),
            (Some(p), _, _) => (&p[kind_index(kind)], (MPP_ROWS, MPP_TOKENS, 4)),
            _ => (&self.gemm[kind_index(kind)], (32, 32, 4)),
        }
    }

    /// Fewest tokens a pass needs for the tiled kernels: 4 with the Metal 4 ones (the
    /// check pass of drafting reads every weight once instead of once per 4 tokens:
    /// M5, 9-token checks, 60.7 -> 69.9 tok/s), 16 with the others.
    fn gemm_min(&self) -> usize {
        std::env::var("ZEBRA_METAL_GEMM_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(if self.mpp.is_some() { 4 } else { 16 })
    }
}

/// Selectors used on every pass, looked up once (avoids `CString` allocation and
/// `sel_registerName` lookups on the hot path).
struct Sels {
    set_pipeline: Sel,
    set_buffer: Sel,
    set_bytes: Sel,
    dispatch: Sel,
    cmd_buf_unretained: Sel,
    compute_enc: Sel,
    end_enc: Sel,
    commit: Sel,
    retain: Sel,
    wait_completed: Sel,
    status: Sel,
    error: Sel,
    gpu_start: Sel,
    gpu_end: Sel,
    use_resource: Sel,
}

impl Sels {
    fn new() -> Sels {
        Sels {
            set_pipeline: sel("setComputePipelineState:"),
            set_buffer: sel("setBuffer:offset:atIndex:"),
            set_bytes: sel("setBytes:length:atIndex:"),
            dispatch: sel("dispatchThreadgroups:threadsPerThreadgroup:"),
            cmd_buf_unretained: sel("commandBufferWithUnretainedReferences"),
            compute_enc: sel("computeCommandEncoder"),
            end_enc: sel("endEncoding"),
            commit: sel("commit"),
            retain: sel("retain"),
            wait_completed: sel("waitUntilCompleted"),
            status: sel("status"),
            error: sel("error"),
            gpu_start: sel("GPUStartTime"),
            gpu_end: sel("GPUEndTime"),
            use_resource: sel("useResource:usage:"),
        }
    }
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
    /// Exact drafting: check passes (passes that return every token's logits) use
    /// the one-token arithmetic, so drafted text always equals plain decoding's.
    exact: std::sync::atomic::AtomicBool,
    /// Sequences that may generate at the same time (zebra serve --parallel); above 1
    /// their single-token passes are shared (`Steps`).
    parallel: std::sync::atomic::AtomicUsize,
    steps: Steps,
    /// The output matrix is the embedding table (Q6_K or A4), so the GPU can look
    /// up the next token's embedding itself (greedy chain, greedy batch, verify_tree).
    tied: bool,
    /// Same condition as `tied`, ignoring `ZEBRA_METAL_CHAIN=0` (for `verify_tree`).
    has_tied_embed: bool,
    /// The adapters uploaded so far, by the adapter they came from; one whose
    /// adapter is gone is dropped at the next upload.
    adapters: std::sync::Mutex<Vec<(std::sync::Weak<Adapter>, Arc<GpuAdapter>)>>,
    /// Experts, experts a token and an expert's feed-forward width (zeros: none).
    moe_shape: (usize, usize, usize),
    /// Attention logits are `attn_scale * q.k` (see `Config::attn_scale`).
    attn_scale: f32,
}

#[repr(C)]
struct HalfArgs {
    n: u32,
    silu: u32,
}

/// The activations of `n` tokens of a tiled Metal 4 product as halves in `xh`
/// (`silu(gate) * x` with a gate). `xh` has room for whole tiles of tokens.
fn to_half(e: &Enc<'_>, pipes: &Pipes, x: &Buf, x_off: usize, gate: Option<&Buf>, xh: &Buf, len: usize) {
    e.pipeline(&pipes.to_half);
    match gate {
        Some(g) => {
            e.buf(0, g, 0);
            e.buf(1, x, x_off);
        }
        None => {
            e.buf(0, x, x_off);
            e.buf(1, x, x_off);
        }
    }
    e.buf(2, xh, 0);
    e.args(3, &HalfArgs { n: len as u32, silu: gate.is_some() as u32 });
    e.dispatch((len.div_ceil(256), 1, 1), (256, 1, 1));
}

#[repr(C)]
struct GatherArgs {
    cols: u32,
    row_words: u32,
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
struct PrepArgs {
    heads: u32,
    kv_heads: u32,
    hd: u32,
    flags: u32,
    eps: f32,
    pad: [u32; 3],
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

/// Each sequence's position and cache rows in a shared step (`Members` in the kernels).
#[repr(C)]
#[derive(Default)]
struct MembersArgs {
    pos0: [u32; 4],
    ctx: [u32; 4],
    n: u32,
    pad: [u32; 3],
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
    /// Tokens in the pass (attend_tile).
    ntok: u32,
}

/// Index of a kind in the pipeline tables: the block formats first (the tiled and
/// pair tables hold only those three), then the plain ones.
fn kind_index(k: Kind) -> usize {
    match k {
        Kind::Q4k => 0,
        Kind::Q6k => 1,
        Kind::A4 => 2,
        Kind::F32 => 3,
        Kind::F16 => 4,
    }
}

impl MetalModel {
    /// Uploads `m` to the default Metal device. `Err` says why this model or this
    /// machine cannot use the GPU (the caller then stays on the CPU).
    pub fn new(m: &Model<'_>) -> Result<Arc<MetalModel>, String> {
        let c = &m.cfg;
        for l in &m.layers {
            if matches!(l.ffn, Ffn::Moe { .. }) && !(1..=8).contains(&c.experts_used) {
                return Err("more than 8 experts a token is not on the GPU yet".into());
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
                    if matches!(kind, Kind::Q4k | Kind::Q6k | Kind::A4) && w.cols % 256 != 0 {
                        return Err("a K-quant or 4-bit matrix whose width is not a multiple of 256".into());
                    }
                    let mut buf = Buf::new(dev.0, kind.row_bytes(w.cols) * w.rows)?;
                    repack::repack(w.ty, w.cols, w.rows, w.data, buf.bytes_mut(), threads);
                    weight_bytes += buf.len;
                    Ok(Wt { buf, kind, rows: w.rows, cols: w.cols })
                };
                let mut layers = Vec::with_capacity(m.layers.len());
                // Every expert of one matrix in one buffer, one after another.
                let stack = |ws: &[Mat<'_>]| -> Result<Wt, String> {
                    let (ty, cols, rows) = (ws[0].ty, ws[0].cols, ws[0].rows);
                    let kind = Kind::of(ty);
                    if matches!(kind, Kind::Q4k | Kind::Q6k | Kind::A4) && cols % 256 != 0 {
                        return Err("a K-quant or 4-bit matrix whose width is not a multiple of 256".into());
                    }
                    let one = kind.row_bytes(cols) * rows;
                    let mut buf = Buf::new(dev.0, one * ws.len())?;
                    for (i, w) in ws.iter().enumerate() {
                        if w.ty != ty || w.cols != cols || w.rows != rows {
                            return Err("experts of one layer differ in shape or type".into());
                        }
                        repack::repack(w.ty, cols, rows, w.data, &mut buf.bytes_mut()[i * one..(i + 1) * one], threads);
                    }
                    Ok(Wt { buf, kind, rows, cols })
                };
                let mut moe_bytes = 0;
                let mut ffns = Vec::with_capacity(m.layers.len());
                for l in &m.layers {
                    if let Ffn::Moe { router, gate, up, down } = &l.ffn {
                        let (g, u, dn) = (stack(gate)?, stack(up)?, stack(down)?);
                        moe_bytes += g.buf.len + u.buf.len + dn.buf.len;
                        ffns.push(Some((g, u, dn, router)));
                    } else {
                        ffns.push(None);
                    }
                }
                for (l, moe) in m.layers.iter().zip(ffns) {
                    let (hd, qd, kvd) = (c.head_dim, c.heads * c.head_dim, c.kv_heads * c.head_dim);
                    let biased = l.bq.is_some() || l.bk.is_some() || l.bv.is_some();
                    let flags = biased as u32 | (l.q_norm.is_some() as u32) << 1 | (l.k_norm.is_some() as u32) << 2;
                    let prep = if flags == 0 {
                        None
                    } else {
                        // A missing bias stays zero; a missing norm is never read.
                        let mut b = Buf::new(dev.0, (qd + 2 * kvd) * 4)?;
                        let mut nw = Buf::new(dev.0, 2 * hd * 4)?;
                        for (at, src) in [(0, &l.bq), (qd, &l.bk), (qd + kvd, &l.bv)] {
                            if let Some(src) = src {
                                b.f32s_mut()[at..at + src.len()].copy_from_slice(src);
                            }
                        }
                        for (at, src) in [(0, &l.q_norm), (hd, &l.k_norm)] {
                            if let Some(src) = src {
                                nw.f32s_mut()[at..at + hd].copy_from_slice(src);
                            }
                        }
                        Some((b, nw, flags))
                    };
                    let (gate, fup, down, moe) = match (&l.ffn, moe) {
                        (Ffn::Dense { gate, up: fup, down }, _) => (up(gate)?, up(fup)?, up(down)?, None),
                        (Ffn::Moe { .. }, Some((g, u, dn, router))) => {
                            let moe = MoeW { router: up(router)?, experts: c.experts, used: c.experts_used, norm: c.expert_norm };
                            (g, u, dn, Some(moe))
                        }
                        (Ffn::Moe { .. }, None) => unreachable!(),
                    };
                    layers.push(LayerW { q: up(&l.wq)?, k: up(&l.wk)?, v: up(&l.wv)?, o: up(&l.wo)?, gate, up: fup, down, prep, moe });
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
                let has_tied_embed = core::ptr::eq(m.output.data.as_ptr(), m.embed.data.as_ptr())
                    && m.output.ty == m.embed.ty
                    && c.embed_scale == 1.0
                    && matches!(Kind::of(m.output.ty), Kind::Q6k | Kind::A4);
                Ok(Arc::new(MetalModel {
                    tied: has_tied_embed && std::env::var("ZEBRA_METAL_CHAIN").as_deref() != Ok("0"),
                    has_tied_embed,
                    parallel: std::sync::atomic::AtomicUsize::new(1),
                    steps: Steps::default(),
                    adapters: std::sync::Mutex::new(Vec::new()),
                    exact: std::sync::atomic::AtomicBool::new(std::env::var("ZEBRA_DRAFT_EXACT").as_deref() == Ok("1")),
                    dev,
                    queue,
                    pipes,
                    sels: Sels::new(),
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
                    attn_scale: c.attn_scale,
                    rot: c.rope_dim,
                    neox: c.rope == RopeKind::Neox,
                    name,
                    weight_bytes: weight_bytes + moe_bytes,
                    moe_shape: if c.experts > 0 { (c.experts, c.experts_used, c.expert_ff) } else { (0, 0, 0) },
                }))
            }
        })
    }

    /// The device's name ("Apple M5", ...).
    pub fn device(&self) -> &str {
        &self.name
    }

    /// Exact drafting on or off (ZEBRA_DRAFT_EXACT=1 at start-up turns it on): check
    /// passes then run the one-token kernels' arithmetic, two tokens a dispatch,
    /// instead of the faster half-precision matrix units.
    /// How many sequences may generate at the same time; above 1 their one-token
    /// passes are run together (see `Steps`) and the greedy chain is off.
    pub fn set_parallel(&self, n: usize) {
        self.parallel.store(n.max(1), std::sync::atomic::Ordering::Relaxed);
    }

    pub fn set_exact_drafting(&self, on: bool) {
        self.exact.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Bytes of weights held on the device.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// `ad` on the device: uploaded at its first use, the same buffer after that.
    fn adapter(&self, ad: &Arc<Adapter>) -> Result<Arc<GpuAdapter>, &'static str> {
        let mut held = self.adapters.lock().unwrap_or_else(|e| e.into_inner());
        held.retain(|(w, _)| w.strong_count() > 0);
        if let Some((_, g)) = held.iter().find(|(w, _)| std::ptr::eq(w.as_ptr(), Arc::as_ptr(ad))) {
            return Ok(g.clone());
        }
        if ad.layers() > self.layers.len() {
            return Err("the adapter has more layers than the model");
        }
        let mut at: Vec<[Option<Factors>; 7]> = Vec::with_capacity(ad.layers());
        let mut floats = 0usize;
        for (li, l) in self.layers.iter().enumerate().take(ad.layers()) {
            let mut row = [None; 7];
            for t in Target::ALL {
                let Some(d) = ad.get(li, t) else { continue };
                let w = match t {
                    Target::Q => &l.q,
                    Target::K => &l.k,
                    Target::V => &l.v,
                    Target::O => &l.o,
                    Target::Gate => &l.gate,
                    Target::Up => &l.up,
                    Target::Down => &l.down,
                };
                if d.cols != w.cols || d.rows != w.rows {
                    return Err("an adapter's matrix does not have the model's widths");
                }
                if d.rank == 0 || d.rank > LORA_RANK {
                    return Err("adapters of rank above 256 are not on the GPU yet (start with --cpu)");
                }
                let a = floats * 4;
                floats += d.rank * d.cols;
                let b = floats * 4;
                floats += d.rows * d.rank;
                row[t as usize] = Some(Factors { a, b, rank: d.rank, cols: d.cols, rows: d.rows });
            }
            at.push(row);
        }
        let mut buf = Buf::new(self.dev.0, floats * 4).map_err(|_| "Metal could not allocate the adapter")?;
        let f = buf.f32s_mut();
        for (li, row) in at.iter().enumerate() {
            for t in Target::ALL {
                if let (Some(p), Some(d)) = (row[t as usize], ad.get(li, t)) {
                    f[p.a / 4..p.a / 4 + d.a().len()].copy_from_slice(d.a());
                    f[p.b / 4..p.b / 4 + d.b().len()].copy_from_slice(d.b());
                }
            }
        }
        // SAFETY: a live buffer; `gpuAddress` (macOS 13) is a plain property read.
        let addr = unsafe { msg!(u64; buf.obj.0, sel("gpuAddress")) };
        let g = Arc::new(GpuAdapter { buf, addr, at });
        held.push((Arc::downgrade(ad), g.clone()));
        Ok(g)
    }

    /// Bytes of adapter factors held on the device now.
    pub fn adapter_bytes(&self) -> usize {
        self.adapters.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|(_, g)| g.buf.len).sum()
    }

    /// A sequence with room for `ctx` positions (`ZEBRA_METAL_KV=i8` selects
    /// symmetric per-head int8 KV cache when supported).
    pub fn seq(self: &Arc<Self>, ctx: usize) -> Result<MetalSeq, String> {
        let i8 = std::env::var("ZEBRA_METAL_KV").as_deref() == Ok("i8");
        MetalSeq::new(self.clone(), ctx, 1024, i8)
    }

    /// A sequence using symmetric per-head int8 KV cache (`~1.94x` smaller at
    /// `head_dim=128`, requires `head_dim % 4 == 0 && head_dim <= 128`).
    pub fn seq_kv_i8(self: &Arc<Self>, ctx: usize) -> Result<MetalSeq, String> {
        MetalSeq::new(self.clone(), ctx, 1024, true)
    }

    /// Runs two throwaway passes (64 tokens, then 1) so that the first real one does
    /// not pay for the GPU's first use of the weights and pipelines (and its clock
    /// ramp): on an M5 the first 128-token pass of a prompt took 380-400 ms against
    /// 100-110 ms for the next ones.
    pub fn warm(self: &Arc<Self>) -> Result<(), String> {
        let mut s = MetalSeq::new(self.clone(), 256, 256, false)?;
        let mut logits = vec![0f32; self.vocab];
        let n = MPP_TOKENS.min(s.batch);
        s.run(0, &vec![0f32; n * self.dim], None, Some(&mut logits));
        s.run(n, &vec![0f32; self.dim], None, Some(&mut logits));
        Ok(())
    }

    /// Like `seq`, starting with room for `first` positions (it grows from there).
    pub fn seq_sized(self: &Arc<Self>, ctx: usize, first: usize) -> Result<MetalSeq, String> {
        let i8 = std::env::var("ZEBRA_METAL_KV").as_deref() == Ok("i8");
        MetalSeq::new(self.clone(), ctx, first, i8)
    }

    /// Like `seq_sized`, explicitly selecting symmetric per-head int8 KV cache.
    pub fn seq_sized_kv_i8(self: &Arc<Self>, ctx: usize, first: usize) -> Result<MetalSeq, String> {
        MetalSeq::new(self.clone(), ctx, first, true)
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
                [pipe("mat_a4_1")?, pipe("mat_a4_4")?],
                [pipe("mat_f32_1")?, pipe("mat_f32_4")?],
                [pipe("mat_f16_1")?, pipe("mat_f16_4")?],
            ],
            gemm: [pipe("gemm_q4k")?, pipe("gemm_q6k")?, pipe("gemm_a4")?],
            mpp: match (std::env::var("ZEBRA_METAL_MPP").as_deref() != Ok("0"), pipe("mpp_q4k"), pipe("mpp_q6k"), pipe("mpp_a4")) {
                (true, Ok(a), Ok(b), Ok(c)) => Some([a, b, c]),
                _ => None,
            },
            mppw: match (std::env::var("ZEBRA_METAL_MPPW").as_deref() != Ok("0"), pipe("mppw_q4k"), pipe("mppw_q6k"), pipe("mppw_a4")) {
                (true, Ok(a), Ok(b), Ok(c)) => Some([a, b, c]),
                _ => None,
            },
            mpp_small: match (std::env::var("ZEBRA_METAL_MPP").as_deref() != Ok("0"), pipe("mpp_q4k_s"), pipe("mpp_q6k_s"), pipe("mpp_a4_s")) {
                (true, Ok(a), Ok(b), Ok(c)) => Some([a, b, c]),
                _ => None,
            },
            a4_hb_8: if std::env::var("ZEBRA_METAL_MPP").as_deref() != Ok("0") { pipe("a4_hb_8").ok() } else { None },
            mpp_a4_p2_16: if std::env::var("ZEBRA_METAL_MPP").as_deref() != Ok("0") { pipe("mpp_a4_p2_16").ok() } else { None },
            mpp_a4_p2_32: if std::env::var("ZEBRA_METAL_MPP").as_deref() != Ok("0") { pipe("mpp_a4_p2_32").ok() } else { None },
            mpp_a4_p2_16_sk4: if std::env::var("ZEBRA_METAL_MPP").as_deref() != Ok("0") { pipe("mpp_a4_p2_16_sk4").ok() } else { None },
            mpp_a4_p2_32_sk4: if std::env::var("ZEBRA_METAL_MPP").as_deref() != Ok("0") { pipe("mpp_a4_p2_32_sk4").ok() } else { None },
            reduce_sk4: if std::env::var("ZEBRA_METAL_MPP").as_deref() != Ok("0") { pipe("reduce_sk4").ok() } else { None },
            rmsnorm: pipe("rmsnorm")?,
            rope_store: pipe("rope_store")?,
            rope_store_i8: pipe("rope_store_i8")?,
            qkv_prep: pipe("qkv_prep")?,
            moe: [pipe("moe_q4k")?, pipe("moe_q6k")?, pipe("moe_a4")?, pipe("moe_f32")?, pipe("moe_f16")?],
            moe_route: pipe("moe_route")?,
            moe_sum: pipe("moe_sum")?,
            moe_plan: pipe("moe_plan")?,
            moe_gather: pipe("moe_gather")?,
            moe_grp: [pipe("moe_grp_q4k")?, pipe("moe_grp_q6k")?, pipe("moe_grp_a4")?, pipe("moe_grp_f32")?, pipe("moe_grp_f16")?],
            moe_sum_grp: pipe("moe_sum_grp")?,
            moe_gemm: [pipe("moe_gemm_q4k")?, pipe("moe_gemm_q6k")?, pipe("moe_gemm_a4")?],
            moe_mpp: match (std::env::var("ZEBRA_METAL_MPP").as_deref() != Ok("0"), pipe("moe_mpp_q4k"), pipe("moe_mpp_q6k"), pipe("moe_mpp_a4")) {
                (true, Ok(a), Ok(b), Ok(c)) => Some([a, b, c]),
                _ => None,
            },
            silu_mul: pipe("silu_mul")?,
            to_half: pipe("to_half")?,
            lora: pipe("lora")?,
            lora_mix: pipe("lora_mix")?,
            pair: [pipe("pair_q4k_1")?, pipe("pair_q6k_1")?, pipe("pair_a4_1")?],
            triple: [pipe("triple_q4k_1")?, pipe("triple_q6k_1")?, pipe("triple_a4_1")?],
            exact: [pipe("mat_q4k_x2")?, pipe("mat_q6k_x2")?, pipe("mat_a4_x2")?],
            argmax: pipe("argmax")?,
            argmax_top2_rows: pipe("argmax_top2_rows")?,
            gather_q6k: pipe("gather_q6k")?,
            gather_a4: pipe("gather_a4")?,
            gather_q6k_tree: pipe("gather_q6k_tree")?,
            gather_a4_tree: pipe("gather_a4_tree")?,
            attend: pipe("attend")?,
            attend_i8: pipe("attend_i8")?,
            attend_tree: pipe("attend_tree")?,
            attend_tree_i8: pipe("attend_tree_i8")?,
            attend_part: pipe("attend_part")?,
            attend_part_i8: pipe("attend_part_i8")?,
            attend_part_i8_g3: pipe("attend_part_i8_g3")?,
            attend_join: pipe("attend_join")?,
            attend_join_i8: pipe("attend_join_i8")?,
            members: if std::env::var("ZEBRA_STEP_BATCH").as_deref() == Ok("0") {
                None
            } else {
                Some([pipe("rope_store_m")?, pipe("attend_part_m")?, pipe("attend_join_m")?])
            },
            attend_tile: match (std::env::var("ZEBRA_METAL_ATT_TILE").as_deref() != Ok("0"), pipe("attend_tile_64"), pipe("attend_tile_128")) {
                (true, Ok(a), Ok(b)) => Some([a, b]),
                _ => None,
            },
            attend_tile_i8: match (std::env::var("ZEBRA_METAL_ATT_TILE").as_deref() != Ok("0"), pipe("attend_tile_i8_64"), pipe("attend_tile_i8_128")) {
                (true, Ok(a), Ok(b)) => Some([a, b]),
                _ => None,
            },
        })
    }
}

/// Key/value cache storage on Metal: either standard FP16 halves or symmetric
/// per-head int8 values plus one f32 scale per `(pos, kv_head)` (`~1.94x` smaller
/// at `head_dim = 128`, matching Vulkan's `kv_store_int8.comp` format).
enum KvCache {
    F16 { kc: Buf, vc: Buf },
    I8 { kc_q: Buf, vc_q: Buf, kc_s: Buf, vc_s: Buf },
}

impl KvCache {
    fn alloc(dev: Id, layers: usize, cap: usize, kv_heads: usize, hd: usize, i8_kv: bool) -> Result<Self, String> {
        let kvd = kv_heads * hd;
        if i8_kv {
            Ok(KvCache::I8 {
                kc_q: Buf::new(dev, layers * cap * kvd)?,
                vc_q: Buf::new(dev, layers * cap * kvd)?,
                kc_s: Buf::new(dev, layers * cap * kv_heads * 4)?,
                vc_s: Buf::new(dev, layers * cap * kv_heads * 4)?,
            })
        } else {
            Ok(KvCache::F16 {
                kc: Buf::new(dev, layers * cap * kvd * 2)?,
                vc: Buf::new(dev, layers * cap * kvd * 2)?,
            })
        }
    }

    fn bytes_now(&self) -> usize {
        match self {
            KvCache::F16 { kc, vc } => kc.len + vc.len,
            KvCache::I8 { kc_q, vc_q, kc_s, vc_s } => kc_q.len + vc_q.len + kc_s.len + vc_s.len,
        }
    }

    fn bytes_for_ctx(&self, layers: usize, ctx: usize, kv_heads: usize, hd: usize) -> usize {
        let kvd = kv_heads * hd;
        match self {
            KvCache::F16 { .. } => layers * ctx * kvd * 2 * 2,
            KvCache::I8 { .. } => layers * ctx * (kvd + kv_heads * 4) * 2,
        }
    }

    fn f16_objs(&self) -> (Id, Id) {
        match self {
            KvCache::F16 { kc, vc } => (kc.obj.0, vc.obj.0),
            KvCache::I8 { .. } => panic!("int8 KV cache is not yet supported with parallel shared steps"),
        }
    }
}

/// Quantizes `n` positions of FP16 `[pos][kv_heads][hd]` into symmetric per-head int8 + f32 scale.
fn pack_f16_to_i8(src: &[u16], dst_q: &mut [i8], dst_s: &mut [f32], n: usize, kv_heads: usize, hd: usize) {
    let kvd = kv_heads * hd;
    for pos in 0..n {
        for h in 0..kv_heads {
            let s_off = pos * kvd + h * hd;
            let mut amax = 0.0f32;
            for i in 0..hd {
                amax = amax.max(zebra::f16::f16_to_f32(src[s_off + i]).abs());
            }
            let scale = amax / 127.0;
            let inv = if amax == 0.0 { 0.0 } else { 127.0 / amax };
            dst_s[pos * kv_heads + h] = scale;
            for i in 0..hd {
                let p = zebra::f16::f16_to_f32(src[s_off + i]) * inv;
                let q = if amax == 0.0 {
                    0
                } else {
                    (if p >= 0.0 { (p + 0.5) as i32 } else { (p - 0.5) as i32 }).clamp(-127, 127)
                };
                dst_q[s_off + i] = q as i8;
            }
        }
    }
}

/// Dequantizes `n` positions of symmetric per-head int8 + f32 scale to FP16 halves.
fn unpack_i8_to_f16(src_q: &[i8], src_s: &[f32], out: &mut Vec<u16>, n: usize, kv_heads: usize, hd: usize) {
    let kvd = kv_heads * hd;
    out.reserve(n * kvd);
    for pos in 0..n {
        for h in 0..kv_heads {
            let scale = src_s[pos * kv_heads + h];
            let s_off = pos * kvd + h * hd;
            for i in 0..hd {
                out.push(zebra::f16::f32_to_f16(src_q[s_off + i] as f32 * scale));
            }
        }
    }
}

/// One sequence on the device: its activations, scratch and key/value cache.
pub struct MetalSeq {
    m: Arc<MetalModel>,
    ctx: usize,
    /// Positions the key/value cache and the attention scratch have room for now;
    /// grown as the text gets longer, so a short chat does not pay for a long context.
    cap: usize,
    batch: usize,
    /// Fewest tokens a pass needs to use the tiled prompt kernels.
    gemm_min: usize,
    /// Whether one token's attention runs in chunks of keys (attend_part/join).
    split: bool,
    /// Whether one token's query, key and value run in one dispatch when they can.
    triple: bool,
    /// This pass is an exact-drafting check pass.
    exact_now: bool,
    /// Shared-step tokens this sequence (as the stepping one) redid alone.
    rechecks: usize,
    /// While a pass for several sequences is encoded: each token's sequence.
    members: Vec<Member>,
    /// This sequence is generating in a shared step (see `Steps`).
    stepping: bool,
    /// When its last shared step returned (ZEBRA_STEP_PROF).
    stepped: Option<Instant>,
    /// Redoing a near-tie token alone (not counted as a step).
    redoing: bool,
    /// Seconds spent per kernel class when ZEBRA_METAL_PROFILE is set.
    profile: Option<Box<Profile>>,
    x: Buf,
    xb: Buf,
    q: Buf,
    kt: Buf,
    vt: Buf,
    att: Buf,
    hb: Buf,
    hb2: Buf,
    /// Mixture of experts: router logits, the choice (expert, weight) per token and
    /// slot, and the experts' gate, up and down outputs ([slot][token][width], or
    /// [sorted entry][width] when grouped by expert).
    rl: Buf,
    sel: Buf,
    wt: Buf,
    mh: Buf,
    mh2: Buf,
    mo: Buf,
    /// Grouped by expert: the sorted entries, each entry's sorted position, each
    /// tile's expert and the inputs in sorted order (see `experts_grouped`).
    perm: Buf,
    spos: Buf,
    tile_e: Buf,
    xs: Buf,
    /// `xs` (or the down projection's input) as halves for the Metal 4 tiles.
    xsh: Buf,
    /// Halves of the activations of a tiled Metal 4 product (whole tiles of tokens).
    xh: Buf,
    scores: Buf,
    tab: Buf,
    /// Logits of the last pass (one token's, or every token's when asked for).
    logits: Buf,
    kv: KvCache,
    /// Greedy chain (see `chain_greedy`): on, the spare rope table and logits the
    /// pass after the running one uses, the chosen token, the embedding the GPU
    /// looked up for it, and the pass already committed for the next position.
    chain: bool,
    /// Greedy chaining allowed for this completion (`chain` says whether the next pass
    /// may be started ahead).
    chaining: bool,
    tab2: Buf,
    logits2: Buf,
    tok: Buf,
    batch_toks: Buf,
    tree_buf: Buf,
    top2_buf: Buf,
    /// Scratch planes for deterministic Split-K=4 A4_64 (`4 * 32 * 8192 * 4 B = 4 MiB`).
    sk_buf: Buf,
    tree_now: bool,
    greedy_batch_on: bool,
    timing_on: bool,
    timing: StepTiming,
    emb: [Buf; 2],
    /// Passes committed ahead, oldest first (at most two).
    ahead: Cell<Option<Ahead>>,
    ahead2: Cell<Option<Ahead>>,
    /// Which rope table and logits buffer the pass being encoded uses: 0 `tab` and
    /// `logits`, 1 `tab2` and `logits2` (greedy chain: by parity of the position, so
    /// two passes in flight and the logits being read never share one).
    set: usize,
    /// Byte offset inside the active rope table (used by batched greedy decode).
    tab_off: usize,
    /// The adapters this sequence runs with (see `Accel::mount`).
    lora: Mounted,
    /// A shared step's adapter table for `lora_mix`: `[layer][target][token][per]`
    /// entries, entries a token, and which (layer, target) any token has; `per` 0:
    /// no token of the step has adapters.
    mix: Buf,
    mix_per: usize,
    mix_any: Vec<bool>,
}

/// One token's sequence in a pass for several: its cache, scratch and position.
#[derive(Clone, Copy)]
struct Member {
    kc: Id,
    vc: Id,
    scores: Id,
    cap: usize,
    pos: usize,
    /// Its sequence's adapters.
    lora: *const Mounted,
}

// SAFETY: plain handles of buffers their sequences keep alive during the pass.
unsafe impl Send for Member {}

/// A sequence's request to generate one token in a shared step.
struct StepReq {
    seq: *mut MetalSeq,
    pos: usize,
    x: *const f32,
    out: *mut f32,
    done: Arc<std::sync::atomic::AtomicBool>,
    /// When the request was queued (ZEBRA_STEP_PROF).
    at: Instant,
}

// SAFETY: the requesting thread blocks until `done`, so its sequence and slices are
// used by the stepping thread alone meanwhile.
unsafe impl Send for StepReq {}

/// Several sequences generating at the same moment (zebra serve --parallel) share
/// one pass: their next tokens go through the matrices together, so the weights
/// are read once for all of them. A sequence that asks for one token joins the
/// queue; when every generating sequence has asked (or 2 ms have passed) the one
/// that completes the queue runs the pass for all.
#[derive(Default)]
pub struct Steps {
    q: std::sync::Mutex<StepQueue>,
    cv: std::sync::Condvar,
    /// ZEBRA_STEP_PROF: where a shared step's wall time goes.
    prof: std::sync::Mutex<StepProf>,
}

/// Seconds summed over shared steps (ZEBRA_STEP_PROF=1 prints them every 256 steps).
#[derive(Default)]
struct StepProf {
    on: Option<bool>,
    steps: usize,
    toks: usize,
    /// Start of one pass to the start of the next.
    wall: f64,
    last: Option<Instant>,
    /// Per request: queued to its pass starting (waiting for the others / a running pass).
    gather: f64,
    /// Embeddings, rope tables and encoding until the commit.
    encode: f64,
    /// Commit to completion.
    gpu: f64,
    /// Logits copied out and the near-tie check.
    copy: f64,
    /// Near-tie tokens redone alone.
    redo: f64,
    /// Per request: pass end to the requester's thread running again.
    wake: f64,
    end: Option<Instant>,
    /// Per sequence: its step returned to its next request (sampling, text, stream).
    outside: f64,
}

impl Steps {
    fn prof_on(&self) -> bool {
        let mut p = self.prof.lock().unwrap_or_else(|e| e.into_inner());
        *p.on.get_or_insert_with(|| std::env::var_os("ZEBRA_STEP_PROF").is_some_and(|v| v != "0"))
    }
    fn prof(&self, f: impl FnOnce(&mut StepProf)) {
        if self.prof_on() {
            f(&mut self.prof.lock().unwrap_or_else(|e| e.into_inner()));
        }
    }
}

#[derive(Default)]
struct StepQueue {
    /// Sequences generating now (they come back for their next token soon).
    active: usize,
    reqs: Vec<StepReq>,
    /// A shared pass is running: the next one waits for it, so steps never overlap
    /// (overlapping steps split the sequences into smaller groups for good).
    running: bool,
    /// When the last shared pass ended: the 2 ms wait for the others counts from
    /// then, so a request that queued during a pass does not go alone right after it.
    ended: Option<Instant>,
}

/// A pass committed before it was asked for (greedy chain).
struct Ahead {
    cb: Obj,
    pos: usize,
}

/// Waits for a committed command buffer and checks it ran.
fn wait(cb: &Obj, s: &Sels) {
    // SAFETY: a live, committed command buffer.
    unsafe {
        msg!((); cb.0, s.wait_completed);
        check_cb_status(cb, s);
    }
}

/// Verifies a completed command buffer succeeded (status == 4).
fn check_cb_status(cb: &Obj, s: &Sels) {
    // SAFETY: a completed command buffer.
    unsafe {
        let status: usize = msg!(usize; cb.0, s.status);
        if status != 4 {
            let err: Id = msg!(Id; cb.0, s.error);
            panic!("Metal pass failed (status {status}): {}", error_text(err));
        }
    }
}

/// GPU execution seconds reported by a completed command buffer.
fn cb_gpu_secs(cb: &Obj, s: &Sels) -> f64 {
    // SAFETY: `cb` completed cleanly.
    unsafe {
        let start: f64 = msg!(f64; cb.0, s.gpu_start);
        let end: f64 = msg!(f64; cb.0, s.gpu_end);
        (end - start).max(0.0)
    }
}

/// With ZEBRA_METAL_PROFILE=1 every kernel class runs in command buffers of its own
/// and is timed (slower overall; only the shares mean something).
#[derive(Default)]
struct Profile {
    passes: usize,
    tokens: usize,
    secs: [f64; CLASSES.len()],
}

const CLASSES: [&str; 8] = ["norm", "q/k/v", "rope+store", "attention", "out proj", "gate/up", "down", "logits"];

/// Max buffer/bytes binding slots tracked by `Enc` state deduplication.
const ENC_SLOTS: usize = 24;
/// Max inline `setBytes:` payload size deduplicated by `Enc`.
const ENC_ARG_MAX: usize = 32;

/// An encoder plus cached selectors and per-encoder state deduplication.
///
/// Uses `commandBufferWithUnretainedReferences` so Metal skips per-dispatch buffer
/// retain/release atomics; every caller keeps `MetalModel`, `MetalSeq`, any `Member`
/// buffers, and mounted `GpuAdapter` buffers alive until the command buffer finishes.
struct Enc<'a> {
    queue: Id,
    cb: Cell<Id>,
    enc: Cell<Id>,
    s: &'a Sels,
    /// Pending pipeline requested via `pipeline()`; flushed lazily on `dispatch()` so
    /// overwritten binds (e.g. `attend` -> `attend_part`) emit zero Metal calls.
    pending_pipe: Cell<Id>,
    bound_pipe: Cell<Id>,
    /// Bitmask of slots holding a valid cached buffer binding or inline `setBytes:` value.
    buf_mask: Cell<u32>,
    bufs: std::cell::UnsafeCell<[(Id, usize); ENC_SLOTS]>,
    arg_mask: Cell<u32>,
    arg_len: std::cell::UnsafeCell<[u8; ENC_SLOTS]>,
    args_val: std::cell::UnsafeCell<[[u8; ENC_ARG_MAX]; ENC_SLOTS]>,
    /// When profiling: the class being encoded, when its buffer started, the totals.
    timing: Option<RefCell<(usize, Instant, [f64; CLASSES.len()])>>,
}

impl<'a> Enc<'a> {
    /// Opens a command buffer on `queue`. Must run inside an autorelease pool.
    fn begin(queue: Id, s: &'a Sels, profile: bool) -> Enc<'a> {
        let e = Enc {
            queue,
            cb: Cell::new(std::ptr::null_mut()),
            enc: Cell::new(std::ptr::null_mut()),
            s,
            pending_pipe: Cell::new(std::ptr::null_mut()),
            bound_pipe: Cell::new(std::ptr::null_mut()),
            buf_mask: Cell::new(0),
            bufs: std::cell::UnsafeCell::new([(std::ptr::null_mut(), 0); ENC_SLOTS]),
            arg_mask: Cell::new(0),
            arg_len: std::cell::UnsafeCell::new([0; ENC_SLOTS]),
            args_val: std::cell::UnsafeCell::new([[0; ENC_ARG_MAX]; ENC_SLOTS]),
            timing: profile.then(|| RefCell::new((0, Instant::now(), [0.0; CLASSES.len()]))),
        };
        e.open();
        e
    }

    fn open(&self) {
        // SAFETY: a live queue; both objects are autoreleased into the caller's pool.
        unsafe {
            let cb: Id = msg!(Id; self.queue, self.s.cmd_buf_unretained);
            let enc: Id = msg!(Id; cb, self.s.compute_enc);
            assert!(!cb.is_null() && !enc.is_null(), "Metal: no command buffer");
            self.cb.set(cb);
            self.enc.set(enc);
        }
        self.pending_pipe.set(std::ptr::null_mut());
        self.bound_pipe.set(std::ptr::null_mut());
        self.buf_mask.set(0);
        self.arg_mask.set(0);
    }

    /// Ends the encoder, runs the buffer and waits for it.
    /// Ends, commits and waits for the open command buffer; returns the seconds the
    /// GPU spent on it.
    fn flush(&self) -> f64 {
        // SAFETY: the buffer and encoder opened by `open`.
        unsafe {
            msg!((); self.enc.get(), self.s.end_enc);
            msg!((); self.cb.get(), self.s.commit);
            msg!((); self.cb.get(), self.s.wait_completed);
            let status: usize = msg!(usize; self.cb.get(), self.s.status);
            if status != 4 {
                let err: Id = msg!(Id; self.cb.get(), self.s.error);
                panic!("Metal pass failed (status {status}): {}", error_text(err));
            }
            let start: f64 = msg!(f64; self.cb.get(), self.s.gpu_start);
            let end: f64 = msg!(f64; self.cb.get(), self.s.gpu_end);
            end - start
        }
    }

    /// Says which kernel class comes next (only matters when profiling: each class
    /// then runs, and is timed, in buffers of its own).
    fn class(&self, c: usize) {
        if let Some(t) = &self.timing {
            let mut t = t.borrow_mut();
            if t.0 != c {
                let old = t.0;
                t.2[old] += self.flush();
                self.open();
                t.0 = c;
                t.1 = Instant::now();
            }
        }
    }

    /// Ends and commits the command buffer without waiting; returns it (retained).
    fn commit(self) -> Obj {
        // SAFETY: the buffer and encoder opened by `open`.
        unsafe {
            msg!((); self.enc.get(), self.s.end_enc);
            msg!((); self.cb.get(), self.s.commit);
            Obj(msg!(Id; self.cb.get(), self.s.retain))
        }
    }

    fn finish(self) -> Option<[f64; CLASSES.len()]> {
        let gpu = self.flush();
        self.timing.map(|t| {
            let mut t = t.into_inner();
            t.2[t.0] += gpu;
            t.2
        })
    }

    #[inline]
    fn pipeline(&self, p: &Obj) {
        self.pending_pipe.set(p.0);
    }

    #[inline]
    fn buf_id(&self, index: usize, obj: Id, offset: usize) {
        if index < ENC_SLOTS {
            let bit = 1u32 << index;
            // SAFETY: `Enc` is `!Sync` and single-threaded; no aliasing refs escape.
            let slot = unsafe { &mut (*self.bufs.get())[index] };
            if (self.buf_mask.get() & bit) != 0 && *slot == (obj, offset) {
                return;
            }
            *slot = (obj, offset);
            self.buf_mask.set(self.buf_mask.get() | bit);
            self.arg_mask.set(self.arg_mask.get() & !bit);
        }
        // SAFETY: a live encoder and a buffer kept alive by its owner for this pass.
        unsafe { msg!((); self.enc.get(), self.s.set_buffer, Id: obj, usize: offset, usize: index) }
    }

    #[inline]
    fn buf(&self, index: usize, b: &Buf, offset: usize) {
        debug_assert!(offset < b.len && offset % 4 == 0);
        self.buf_id(index, b.obj.0, offset);
    }

    /// Makes a buffer the pass reaches only by address (`lora_mix`) resident.
    fn resident(&self, b: &Buf) {
        // SAFETY: a live encoder and buffer; 1 = MTLResourceUsageRead.
        unsafe { msg!((); self.enc.get(), self.s.use_resource, Id: b.obj.0, usize: 1) }
    }

    #[inline]
    fn args<T>(&self, index: usize, a: &T) {
        let len = std::mem::size_of::<T>();
        if index < ENC_SLOTS && len <= ENC_ARG_MAX {
            let bit = 1u32 << index;
            // SAFETY: `a` is valid for `len` readable bytes; `Enc` is single-threaded.
            let bytes = unsafe { std::slice::from_raw_parts(a as *const T as *const u8, len) };
            let (cur_len, cur_val) = unsafe { (&mut (*self.arg_len.get())[index], &mut (*self.args_val.get())[index]) };
            if (self.arg_mask.get() & bit) != 0 && *cur_len as usize == len && &cur_val[..len] == bytes {
                return;
            }
            *cur_len = len as u8;
            cur_val[..len].copy_from_slice(bytes);
            self.arg_mask.set(self.arg_mask.get() | bit);
            self.buf_mask.set(self.buf_mask.get() & !bit);
        } else if index < ENC_SLOTS {
            let bit = 1u32 << index;
            self.arg_mask.set(self.arg_mask.get() & !bit);
            self.buf_mask.set(self.buf_mask.get() & !bit);
        }
        // SAFETY: Metal copies `size_of::<T>()` bytes before returning.
        unsafe { msg!((); self.enc.get(), self.s.set_bytes, *const c_void: a as *const T as *const c_void, usize: len, usize: index) }
    }

    #[inline]
    fn dispatch(&self, groups: (usize, usize, usize), threads: (usize, usize, usize)) {
        let pp = self.pending_pipe.get();
        if pp != self.bound_pipe.get() {
            // SAFETY: a live encoder and pipeline state.
            unsafe { msg!((); self.enc.get(), self.s.set_pipeline, Id: pp) }
            self.bound_pipe.set(pp);
        }
        let g = MtlSize { w: groups.0, h: groups.1, d: groups.2 };
        let t = MtlSize { w: threads.0, h: threads.1, d: threads.2 };
        // SAFETY: a live encoder with pipeline and buffers set.
        unsafe { msg!((); self.enc.get(), self.s.dispatch, MtlSize: g, MtlSize: t) }
    }
}

impl MetalSeq {
    fn new(m: Arc<MetalModel>, ctx: usize, first: usize, want_i8: bool) -> Result<MetalSeq, String> {
        let ctx = ctx.max(1);
        let (d, qd, kvd) = (m.dim, m.heads * m.hd, m.kv_heads * m.hd);
        let kv_i8 = want_i8
            && m.hd % 4 == 0
            && m.hd <= 128
            && m.parallel.load(std::sync::atomic::Ordering::Relaxed) <= 1;
        // The attention scratch is [token][head][ctx] floats: keep it under 256 MiB.
        let fit = (256usize << 20) / (m.heads * ctx * 4).max(1);
        // Tokens a pass: 128 with the Metal 4 prompt kernels (M5: 716 against 663 tok/s
        // at 64), 64 with the others.
        let dflt = if m.pipes.mpp.is_some() { 128 } else { 64 };
        let want = std::env::var("ZEBRA_METAL_BATCH").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(dflt);
        let cap = ctx.min(first.max(1));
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
            rl: f(batch * m.moe_shape.0)?,
            sel: f(batch * m.moe_shape.1)?,
            wt: f(batch * m.moe_shape.1)?,
            mh: f(moe_cap(batch, m.moe_shape) * m.moe_shape.2)?,
            mh2: f(moe_cap(batch, m.moe_shape) * m.moe_shape.2)?,
            mo: f(moe_cap(batch, m.moe_shape) * d)?,
            perm: f(moe_cap(batch, m.moe_shape))?,
            spos: f(batch * m.moe_shape.1)?,
            tile_e: f(moe_cap(batch, m.moe_shape) / MOE_TILE)?,
            xs: f(moe_cap(batch, m.moe_shape) * d)?,
            xsh: Buf::new(dev, moe_cap(batch, m.moe_shape) * d.max(m.moe_shape.2) * 2)?,
            xh: Buf::new(dev, batch.next_multiple_of(MPP_TOKENS) * d.max(qd).max(m.ff) * 2)?,
            scores: f(batch * m.heads * cap)?,
            tab: f(batch * m.hd)?,
            logits: f(m.vocab)?,
            kv: KvCache::alloc(dev, m.layers.len(), cap, m.kv_heads, m.hd, kv_i8)?,
            ctx,
            cap,
            batch,
            gemm_min: m.pipes.gemm_min(),
            split: std::env::var("ZEBRA_METAL_SPLIT").as_deref() != Ok("0"),
            triple: std::env::var("ZEBRA_METAL_TRIPLE").as_deref() != Ok("0"),
            exact_now: false,
            rechecks: 0,
            members: Vec::new(),
            stepping: false,
            stepped: None,
            redoing: false,
            chain: false,
            chaining: false,
            tab2: f(batch * m.hd)?,
            logits2: f(m.vocab)?,
            tok: Buf::new(dev, 16)?,
            batch_toks: Buf::new(dev, (GREEDY_BATCH + 1) * 4)?,
            tree_buf: Buf::new(dev, MAX_TREE_NODES * std::mem::size_of::<TreeNode>())?,
            top2_buf: Buf::new(dev, MAX_TREE_NODES * 8)?,
            sk_buf: Buf::new(dev, 4 * 32 * 8192 * 4)?,
            tree_now: false,
            greedy_batch_on: std::env::var("ZEBRA_METAL_GREEDY_BATCH").as_deref() != Ok("0"),
            timing_on: false,
            timing: StepTiming::default(),
            emb: [f(d)?, f(d)?],
            ahead: Cell::new(None),
            ahead2: Cell::new(None),
            set: 0,
            tab_off: 0,
            lora: Vec::new(),
            mix: Buf::new(dev, 16).map_err(|e| format!("Metal: {e}"))?,
            mix_per: 0,
            mix_any: Vec::new(),
            profile: std::env::var_os("ZEBRA_METAL_PROFILE").map(|_| Box::default()),
            m,
        })
    }

    /// Whether `n` tokens through `w` take the tiled prompt kernels.
    fn tiled(&self, w: &Wt, n: usize) -> bool {
        // Shared steps keep to the four-token kernels: on an M5 a four-sequence step took
        // 24.9 ms on them against 32.6 ms on the matrix units' small tiles.
        self.members.is_empty() && !self.exact_now && n >= self.gemm_min && matches!(w.kind, Kind::Q4k | Kind::Q6k | Kind::A4)
    }

    fn mat(&self, e: &Enc<'_>, w: &Wt, x: &Buf, x_off: usize, gate: Option<&Buf>, y: &Buf, n: usize, acc: bool) {
        self.mat_inner(e, w, x, x_off, gate, y, n, acc, false);
    }

    fn mat_inner(&self, e: &Enc<'_>, w: &Wt, x: &Buf, x_off: usize, gate: Option<&Buf>, y: &Buf, n: usize, acc: bool, reuse_xh: bool) {
        let m = &self.m;
        let many = n > 1;
        // Exact drafting's check passes: two tokens a dispatch, one-token arithmetic.
        let exact = self.exact_now && many && matches!(w.kind, Kind::Q4k | Kind::Q6k | Kind::A4);
        let nt = if exact { 2 } else if many { 4 } else { 1 };
        // Long prompts take the tiled kernels (K-quants; the rest stay on the 4-token ones).
        let tiled = self.tiled(w, n);
        if self.exact_now && many && !exact {
            // Exact drafting, plain float and half rows: the one-token kernel, token by token.
            e.pipeline(&m.pipes.mat[kind_index(w.kind)][0]);
            e.buf(0, &w.buf, 0);
            for t in 0..n {
                match gate {
                    Some(g) => {
                        e.buf(1, g, t * w.cols * 4);
                        e.buf(2, x, x_off + t * w.cols * 4);
                    }
                    None => {
                        e.buf(1, x, x_off + t * w.cols * 4);
                        e.buf(2, x, x_off + t * w.cols * 4);
                    }
                }
                e.buf(3, y, t * w.rows * 4);
                e.args(4, &MatArgs { cols: w.cols as u32, rows: w.rows as u32, n_tok: 1, acc: acc as u32, row_words: w.kind.row_words(w.cols) as u32, silu: gate.is_some() as u32, pad: [0; 2] });
                e.dispatch((1, w.rows.div_ceil(MV_ROWS), 1), (32, MV_SGS, 1));
            }
            return;
        }
        // The Metal 4 ones read the activations as halves, converted here once (reused across Q/K/V and gate/up).
        let halves = tiled && m.pipes.mpp.is_some();
        if halves && !reuse_xh {
            to_half(e, &m.pipes, x, x_off, gate, &self.xh, n * w.cols);
        }
        // Deterministic Split-K=4 for small/wide A4_64 matrices (`Q/K/V/O/down`, where MN=16
        // under-occupies M5 cores): writes 4 planes into `self.sk_buf`, then reduces via `reduce_sk4`.
        let use_sk4 = tiled
            && w.kind == Kind::A4
            && (9..=32).contains(&n)
            && w.cols % 512 == 0
            && w.rows % 4 == 0
            && (w.rows <= 4096 || (w.rows <= 8192 && std::env::var("ZEBRA_METAL_SK_GU").as_deref() != Ok("0")))
            && n * w.rows * 4 <= self.sk_buf.len / 4
            && m.pipes.reduce_sk4.is_some()
            && if n <= 16 { m.pipes.mpp_a4_p2_16_sk4.is_some() } else { m.pipes.mpp_a4_p2_32_sk4.is_some() };
        if use_sk4 {
            let p = if n <= 16 { m.pipes.mpp_a4_p2_16_sk4.as_ref().unwrap() } else { m.pipes.mpp_a4_p2_32_sk4.as_ref().unwrap() };
            e.pipeline(p);
            e.buf(0, &w.buf, 0);
            e.buf(1, &self.xh, 0);
            e.buf(3, &self.sk_buf, 0);
            e.args(4, &MatArgs { cols: w.cols as u32, rows: w.rows as u32, n_tok: n as u32, acc: 0, row_words: w.kind.row_words(w.cols) as u32, silu: 0, pad: [0; 2] });
            e.dispatch((w.rows.div_ceil(16), 1, 4), (32, 2, 1));
            let len4 = (n * w.rows) / 4;
            e.pipeline(m.pipes.reduce_sk4.as_ref().unwrap());
            e.buf(0, &self.sk_buf, 0);
            e.buf(1, y, 0);
            e.args(2, &[len4 as u32, acc as u32, 0, 0]);
            e.dispatch((len4.div_ceil(256), 1, 1), (256, 1, 1));
            return;
        }
        let tile_rows = if tiled {
            if w.kind == Kind::A4 && n <= 8 && w.cols % 64 == 0 && m.pipes.a4_hb_8.is_some() {
                e.pipeline(m.pipes.a4_hb_8.as_ref().unwrap());
                (8, n, 4)
            } else if w.kind == Kind::A4 && (9..=16).contains(&n) && w.cols % 128 == 0 && m.pipes.mpp_a4_p2_16.is_some() {
                e.pipeline(m.pipes.mpp_a4_p2_16.as_ref().unwrap());
                (16, 16, 2)
            } else if w.kind == Kind::A4 && (17..=32).contains(&n) && w.cols % 128 == 0 && m.pipes.mpp_a4_p2_32.is_some() {
                e.pipeline(m.pipes.mpp_a4_p2_32.as_ref().unwrap());
                (16, 32, 2)
            } else {
                let (tile, shape) = m.pipes.tiled(w.kind, n);
                e.pipeline(tile);
                shape
            }
        } else if exact {
            e.pipeline(&m.pipes.exact[kind_index(w.kind)]);
            (0, 0, 0)
        } else {
            e.pipeline(&m.pipes.mat[kind_index(w.kind)][many as usize]);
            (0, 0, 0)
        };
        e.buf(0, &w.buf, 0);
        // With a gate the input is silu(gate) * x (the feed-forward's middle).
        match (halves, gate) {
            (true, _) => e.buf(1, &self.xh, 0),
            (false, Some(g)) => {
                e.buf(1, g, 0);
                e.buf(2, x, x_off);
            }
            (false, None) => {
                e.buf(1, x, x_off);
                e.buf(2, x, x_off);
            }
        }
        e.buf(3, y, 0);
        e.args(4, &MatArgs { cols: w.cols as u32, rows: w.rows as u32, n_tok: n as u32, acc: acc as u32, row_words: w.kind.row_words(w.cols) as u32, silu: (gate.is_some() && !halves) as u32, pad: [0; 2] });
        if tiled {
            e.dispatch((w.rows.div_ceil(tile_rows.0), n.div_ceil(tile_rows.1), 1), (32, tile_rows.2, 1));
        } else {
            e.dispatch((n.div_ceil(nt), w.rows.div_ceil(if nt == 1 { MV_ROWS } else { MV_ROWS_MULTI }), 1), (32, MV_SGS, 1));
        }
    }

    /// The mounted adapters' term for matrix `target` of layer `li`, after its
    /// product: `y += scale * B (A x)` for the `n` tokens of `x` (`silu(x) * gate`
    /// with a gate, the feed-forward's middle). In a pass for several sequences
    /// every token takes its own sequence's adapters. The same kernel for every
    /// kind of pass, a thread group a token, so a token's term is the same in all.
    fn lora(&self, e: &Enc<'_>, li: usize, target: Target, x: &Buf, gate: Option<&Buf>, y: &Buf, n: usize) {
        let one = |set: &Mounted, t0: usize, n: usize| {
            for (ad, scale) in set {
                let Some(Some(f)) = ad.at.get(li).map(|l| l[target as usize]) else { continue };
                if *scale == 0.0 {
                    continue;
                }
                e.pipeline(&self.m.pipes.lora);
                match gate {
                    Some(g) => {
                        e.buf(0, g, t0 * f.cols * 4);
                        e.buf(1, x, t0 * f.cols * 4);
                    }
                    None => {
                        e.buf(0, x, t0 * f.cols * 4);
                        e.buf(1, x, t0 * f.cols * 4);
                    }
                }
                e.buf(2, &ad.buf, f.a);
                e.buf(3, &ad.buf, f.b);
                e.buf(4, y, t0 * f.rows * 4);
                e.args(5, &LoraArgs { cols: f.cols as u32, rows: f.rows as u32, rank: f.rank as u32, silu: gate.is_some() as u32, scale: *scale, pad: [0; 3] });
                e.dispatch((n, 1, 1), (1024, 1, 1));
            }
        };
        if self.members.is_empty() {
            one(&self.lora, 0, n);
        } else if self.mix_per > 0 {
            let slot = li * 7 + target as usize;
            if !self.mix_any[slot] {
                return;
            }
            let (cols, rows) = self.widths(li, target);
            let per = self.mix_per;
            e.pipeline(&self.m.pipes.lora_mix);
            match gate {
                Some(g) => {
                    e.buf(0, g, 0);
                    e.buf(1, x, 0);
                }
                None => {
                    e.buf(0, x, 0);
                    e.buf(1, x, 0);
                }
            }
            e.buf(2, &self.mix, slot * n * per * std::mem::size_of::<LoraEnt>());
            e.buf(3, y, 0);
            e.args(4, &LoraMixArgs { cols: cols as u32, rows: rows as u32, silu: gate.is_some() as u32, per: per as u32 });
            e.dispatch((n, 1, 1), (1024, 1, 1));
        }
    }

    /// The input and output widths of matrix `target` of layer `li`.
    fn widths(&self, li: usize, target: Target) -> (usize, usize) {
        let l = &self.m.layers[li];
        let w = match target {
            Target::Q => &l.q,
            Target::K => &l.k,
            Target::V => &l.v,
            Target::O => &l.o,
            Target::Gate => &l.gate,
            Target::Up => &l.up,
            Target::Down => &l.down,
        };
        (w.cols, w.rows)
    }

    /// Fills the adapter table of a shared step (see `lora_mix`) from its members,
    /// and makes every adapter buffer it names resident for the pass. Returns the
    /// buffers, which must stay alive until the pass is done.
    fn fill_mix(&mut self) -> Vec<Arc<GpuAdapter>> {
        let n = self.members.len();
        // SAFETY: each member's sequence waits for this pass (see `StepReq`).
        let sets: Vec<&Mounted> = self.members.iter().map(|mb| unsafe { &*mb.lora }).collect();
        let per = sets.iter().map(|s| s.iter().filter(|(_, sc)| *sc != 0.0).count()).max().unwrap_or(0);
        self.mix_per = per;
        if per == 0 {
            return Vec::new();
        }
        let layers = self.m.layers.len();
        let slots = layers * 7;
        let need = slots * n * per * std::mem::size_of::<LoraEnt>();
        if self.mix.len < need {
            self.mix = Buf::new(self.m.dev.0, need.next_power_of_two()).expect("Metal: adapter table");
        }
        self.mix_any.clear();
        self.mix_any.resize(slots, false);
        let mut used: Vec<Arc<GpuAdapter>> = Vec::new();
        // SAFETY: the table is ours and no pass reading it is in flight.
        let tab = unsafe { std::slice::from_raw_parts_mut(self.mix.ptr as *mut LoraEnt, need / std::mem::size_of::<LoraEnt>()) };
        tab.fill(LoraEnt::default());
        for (t, set) in sets.iter().enumerate() {
            for (j, (ad, scale)) in set.iter().filter(|(_, sc)| *sc != 0.0).enumerate() {
                if !used.iter().any(|u| Arc::ptr_eq(u, ad)) {
                    used.push(ad.clone());
                }
                for (li, row) in ad.at.iter().enumerate().take(layers) {
                    for (ti, f) in row.iter().enumerate() {
                        let Some(f) = f else { continue };
                        let slot = li * 7 + ti;
                        self.mix_any[slot] = true;
                        tab[(slot * n + t) * per + j] = LoraEnt { a: ad.addr + f.a as u64, b: ad.addr + f.b as u64, rank: f.rank as u32, scale: *scale };
                    }
                }
            }
        }
        used
    }

    /// Makes room for positions `0..need`, keeping the first `keep`.
    fn reserve(&mut self, need: usize, keep: usize) {
        if need <= self.cap {
            return;
        }
        let m = self.m.clone();
        let kvd = m.kv_heads * m.hd;
        let cap = need.max(self.cap * 2).min(self.ctx);
        let dev = m.dev.0;
        let keep_pos = keep.min(self.cap);
        match &mut self.kv {
            KvCache::F16 { kc, vc } => {
                let mut nkc = Buf::new(dev, m.layers.len() * cap * kvd * 2).expect("Metal: key cache");
                let mut nvc = Buf::new(dev, m.layers.len() * cap * kvd * 2).expect("Metal: value cache");
                let keep_elems = keep_pos * kvd;
                for l in 0..m.layers.len() {
                    let (from, to) = (l * self.cap * kvd, l * cap * kvd);
                    nkc.u16s_mut()[to..to + keep_elems].copy_from_slice(&kc.u16s()[from..from + keep_elems]);
                    nvc.u16s_mut()[to..to + keep_elems].copy_from_slice(&vc.u16s()[from..from + keep_elems]);
                }
                *kc = nkc;
                *vc = nvc;
            }
            KvCache::I8 { kc_q, vc_q, kc_s, vc_s } => {
                let mut nkc_q = Buf::new(dev, m.layers.len() * cap * kvd).expect("Metal: key int8 cache");
                let mut nvc_q = Buf::new(dev, m.layers.len() * cap * kvd).expect("Metal: value int8 cache");
                let mut nkc_s = Buf::new(dev, m.layers.len() * cap * m.kv_heads * 4).expect("Metal: key scale cache");
                let mut nvc_s = Buf::new(dev, m.layers.len() * cap * m.kv_heads * 4).expect("Metal: value scale cache");
                let kq = keep_pos * kvd;
                let ks = keep_pos * m.kv_heads;
                for l in 0..m.layers.len() {
                    let (fq, tq) = (l * self.cap * kvd, l * cap * kvd);
                    let (fs, ts) = (l * self.cap * m.kv_heads, l * cap * m.kv_heads);
                    nkc_q.i8s_mut()[tq..tq + kq].copy_from_slice(&kc_q.i8s()[fq..fq + kq]);
                    nvc_q.i8s_mut()[tq..tq + kq].copy_from_slice(&vc_q.i8s()[fq..fq + kq]);
                    nkc_s.f32s_mut()[ts..ts + ks].copy_from_slice(&kc_s.f32s()[fs..fs + ks]);
                    nvc_s.f32s_mut()[ts..ts + ks].copy_from_slice(&vc_s.f32s()[fs..fs + ks]);
                }
                *kc_q = nkc_q;
                *vc_q = nvc_q;
                *kc_s = nkc_s;
                *vc_s = nvc_s;
            }
        }
        self.scores = Buf::new(dev, self.batch * m.heads * cap * 4).expect("Metal: attention scratch");
        self.cap = cap;
    }

    /// `y0 = w0 x` and `y1 = w1 x` for one token: one dispatch when both are K-quants
    /// of one kind (fewer, fuller dispatches while generating), else two.
    /// A mixture-of-experts feed-forward for `n` tokens of `xb`, added to `x`.
    fn experts(&self, e: &Enc<'_>, l: &LayerW, mo: &MoeW, n: usize) {
        let m = &self.m;
        e.class(5);
        self.mat(e, &mo.router, &self.xb, 0, None, &self.rl, n, false);
        e.pipeline(&m.pipes.moe_route);
        e.buf(0, &self.rl, 0);
        e.buf(1, &self.sel, 0);
        e.buf(2, &self.wt, 0);
        e.args(3, &[mo.experts as u32, mo.used as u32, mo.norm as u32, 0]);
        e.dispatch((n, 1, 1), (32, 1, 1));
        if self.group_experts(mo, n) {
            self.experts_grouped(e, l, mo, n);
            return;
        }
        self.routed(e, &l.gate, &self.xb, None, &self.mh, n, mo.used);
        self.routed(e, &l.up, &self.xb, None, &self.mh2, n, mo.used);
        e.class(6);
        self.routed(e, &l.down, &self.mh, Some(&self.mh2), &self.mo, n, mo.used);
        e.pipeline(&m.pipes.moe_sum);
        e.buf(0, &self.x, 0);
        e.buf(1, &self.mo, 0);
        e.buf(2, &self.wt, 0);
        e.args(3, &[m.dim as u32, mo.used as u32, n as u32, 0]);
        e.dispatch((m.dim.div_ceil(256), n, 1), (256, 1, 1));
    }

    /// Grouped by expert (prompt passes): long enough, not exact drafting (whose
    /// check passes must equal one-token passes bit for bit), not a shared step, and
    /// not turned off (ZEBRA_MOE_PER_TOKEN=1).
    fn group_experts(&self, mo: &MoeW, n: usize) -> bool {
        n >= MOE_GROUP_MIN && !self.exact_now && self.members.is_empty() && mo.experts <= MOE_PLAN_MAX && !moe_per_token()
    }

    /// The routed products of a prompt pass grouped by expert, so each expert's
    /// weights are read once per tile of 4 (token, slot) entries that picked it, not
    /// once per entry: sort the entries by expert (each expert's run padded to whole
    /// tiles), gather their inputs in that order, run gate, up and down a tile at a
    /// time on the tile's expert, and add each token's outputs back in pick order.
    fn experts_grouped(&self, e: &Enc<'_>, l: &LayerW, mo: &MoeW, n: usize) {
        let m = &self.m;
        let (d, k) = (m.dim, mo.used);
        let tiled = [&l.gate, &l.up, &l.down].iter().all(|w| matches!(w.kind, Kind::Q4k | Kind::Q6k | Kind::A4))
            && n * k >= mo.experts * MOE_TILED_MIN
            && std::env::var("ZEBRA_MOE_TILED").as_deref() != Ok("0");
        let tile = match (tiled, m.pipes.moe_mpp.is_some()) {
            (false, _) => MOE_TILE,
            (true, true) => MOE_MPP_TILE,
            (true, false) => MOE_GEMM_TILE,
        };
        let cap = moe_cap_tile(n, (mo.experts, k, 0), tile);
        e.pipeline(&m.pipes.moe_plan);
        e.buf(0, &self.sel, 0);
        e.buf(1, &self.perm, 0);
        e.buf(2, &self.spos, 0);
        e.buf(3, &self.tile_e, 0);
        e.args(4, &[(n * k) as u32, mo.experts as u32, cap as u32, tile as u32]);
        e.dispatch((1, 1, 1), (256, 1, 1));
        e.pipeline(&m.pipes.moe_gather);
        e.buf(0, &self.xb, 0);
        e.buf(1, &self.xs, 0);
        e.buf(2, &self.perm, 0);
        e.args(3, &[d as u32, k as u32, 0, 0]);
        e.dispatch((d.div_ceil(256), cap, 1), (256, 1, 1));
        if tile == MOE_MPP_TILE {
            to_half(e, &m.pipes, &self.xs, 0, None, &self.xsh, cap * d);
        }
        self.grouped(e, &l.gate, &self.xs, None, &self.mh, cap, tile);
        self.grouped(e, &l.up, &self.xs, None, &self.mh2, cap, tile);
        e.class(6);
        if tile == MOE_MPP_TILE {
            // silu(gate) * up, as halves.
            to_half(e, &m.pipes, &self.mh2, 0, Some(&self.mh), &self.xsh, cap * l.down.cols);
        }
        self.grouped(e, &l.down, &self.mh, Some(&self.mh2), &self.mo, cap, tile);
        e.pipeline(&m.pipes.moe_sum_grp);
        e.buf(0, &self.x, 0);
        e.buf(1, &self.mo, 0);
        e.buf(2, &self.wt, 0);
        e.buf(3, &self.spos, 0);
        e.args(4, &[d as u32, k as u32, n as u32, 0]);
        e.dispatch((d.div_ceil(256), n, 1), (256, 1, 1));
    }

    /// `y = w_e x` for the `cap` sorted rows of `x` (silu(x) * up with `up`), each
    /// tile of `tile` rows through its own expert `e`: the 4-token kernels (tile 4),
    /// the tiled `gemm` ones (32) or the Metal 4 ones (16, input already in `xsh`).
    #[allow(clippy::too_many_arguments)]
    fn grouped(&self, e: &Enc<'_>, w: &Wt, x: &Buf, up: Option<&Buf>, y: &Buf, cap: usize, tile: usize) {
        let pipes = &self.m.pipes;
        let mpp = tile == MOE_MPP_TILE;
        match tile {
            MOE_TILE => e.pipeline(&pipes.moe_grp[kind_index(w.kind)]),
            MOE_MPP_TILE => e.pipeline(&pipes.moe_mpp.as_ref().expect("Metal 4 expert kernels")[kind_index(w.kind)]),
            _ => e.pipeline(&pipes.moe_gemm[kind_index(w.kind)]),
        }
        e.buf(0, &w.buf, 0);
        if mpp {
            e.buf(1, &self.xsh, 0);
        } else {
            e.buf(1, x, 0);
            e.buf(2, up.unwrap_or(x), 0);
        }
        e.buf(3, y, 0);
        e.args(4, &MatArgs { cols: w.cols as u32, rows: w.rows as u32, n_tok: cap as u32, acc: 0, row_words: w.kind.row_words(w.cols) as u32, silu: (up.is_some() && !mpp) as u32, pad: [0; 2] });
        e.buf(5, &self.tile_e, 0);
        e.args(6, &[0u32, expert_stride(w), 0, 0]);
        match tile {
            MOE_TILE => e.dispatch((cap / MOE_TILE, w.rows.div_ceil(MV_ROWS_MULTI), 1), (32, MV_SGS, 1)),
            MOE_MPP_TILE => e.dispatch((w.rows.div_ceil(MPP_ROWS), cap / MOE_MPP_TILE, 1), (32, 4, 1)),
            _ => e.dispatch((w.rows.div_ceil(32), cap / MOE_GEMM_TILE, 1), (32, 4, 1)),
        }
    }

    /// Each token's `k` routed experts of `w` in one dispatch. With `up` the input is
    /// silu(x) * up, one row a token and slot; without, `x` is one row a token.
    fn routed(&self, e: &Enc<'_>, w: &Wt, x: &Buf, up: Option<&Buf>, y: &Buf, n: usize, k: usize) {
        e.pipeline(&self.m.pipes.moe[kind_index(w.kind)]);
        e.buf(0, &w.buf, 0);
        e.buf(1, x, 0);
        e.buf(2, up.unwrap_or(x), 0);
        e.buf(3, y, 0);
        e.args(4, &MatArgs { cols: w.cols as u32, rows: w.rows as u32, n_tok: n as u32, acc: 0, row_words: w.kind.row_words(w.cols) as u32, silu: up.is_some() as u32, pad: [0; 2] });
        e.buf(5, &self.sel, 0);
        e.args(6, &[k as u32, expert_stride(w), up.is_some() as u32, 0]);
        e.dispatch((n, w.rows.div_ceil(MV_ROWS), k), (32, MV_SGS, 1));
    }

    fn mat_pair(&self, e: &Enc<'_>, w0: &Wt, w1: &Wt, x: &Buf, y0: &Buf, y1: &Buf, n: usize) {
        let same = w0.kind == w1.kind && w0.cols == w1.cols && matches!(w0.kind, Kind::Q4k | Kind::Q6k | Kind::A4);
        if n != 1 || !same {
            let share = self.m.pipes.mpp.is_some() && self.tiled(w0, n) && self.tiled(w1, n) && w0.cols == w1.cols;
            self.mat_inner(e, w0, x, 0, None, y0, n, false, false);
            self.mat_inner(e, w1, x, 0, None, y1, n, false, share);
            return;
        }
        let args = |w: &Wt| MatArgs { cols: w.cols as u32, rows: w.rows as u32, n_tok: 1, acc: 0, row_words: w.kind.row_words(w.cols) as u32, silu: 0, pad: [0; 2] };
        e.pipeline(&self.m.pipes.pair[kind_index(w0.kind)]);
        e.buf(0, &w0.buf, 0);
        e.buf(1, x, 0);
        e.buf(2, x, 0);
        e.buf(3, y0, 0);
        e.args(4, &args(w0));
        e.buf(5, &w1.buf, 0);
        e.buf(6, y1, 0);
        e.args(7, &args(w1));
        e.dispatch((1, w0.rows.div_ceil(MV_ROWS) + w1.rows.div_ceil(MV_ROWS), 1), (32, MV_SGS, 1));
    }

    /// `y[i] = w[i] x` for one token through three block-format matrices of one kind
    /// and width in one dispatch (query, key and value).
    fn mat_triple(&self, e: &Enc<'_>, w: [&Wt; 3], x: &Buf, y: [&Buf; 3]) {
        let args = |w: &Wt| MatArgs { cols: w.cols as u32, rows: w.rows as u32, n_tok: 1, acc: 0, row_words: w.kind.row_words(w.cols) as u32, silu: 0, pad: [0; 2] };
        e.pipeline(&self.m.pipes.triple[kind_index(w[0].kind)]);
        e.buf(1, x, 0);
        e.buf(2, x, 0);
        for (i, (wi, yi)) in w.iter().zip(y).enumerate() {
            let at = if i == 0 { 0 } else { 2 + 3 * i };
            e.buf(at, &wi.buf, 0);
            e.buf(if i == 0 { 3 } else { at + 1 }, yi, 0);
            e.args(if i == 0 { 4 } else { at + 2 }, &args(wi));
        }
        e.dispatch((1, w.iter().map(|w| w.rows.div_ceil(MV_ROWS)).sum(), 1), (32, MV_SGS, 1));
    }

    fn norm(&self, e: &Enc<'_>, x: &Buf, x_off: usize, which: usize, y: &Buf, n: usize) {
        let m = &self.m;
        e.pipeline(&m.pipes.rmsnorm);
        e.buf(0, x, x_off);
        e.buf(1, &m.norms, which * m.dim * 4);
        e.buf(2, y, 0);
        e.args(3, &NormArgs { n: m.dim as u32, eps: m.eps, pad: [0; 2] });
        e.dispatch((n, 1, 1), (256, 1, 1));
    }

    /// (cos, sin) of every rotated pair of the `n` tokens from `pos` into the active
    /// rope table, using `f64::sin_cos` (single libm call, matches `ops::sin`/`cos`).
    fn fill_tab(&mut self, pos: usize, n: usize) {
        let (rot, hd, freqs) = (self.m.rot, self.m.hd, &self.m.freqs);
        let tab = if self.set == 0 { self.tab.f32s_mut() } else { self.tab2.f32s_mut() };
        let stride = hd;
        let pairs = rot / 2;
        for t in 0..n {
            let p_f = (pos + t) as f32;
            let row = &mut tab[t * stride..t * stride + pairs * 2];
            for (p, &freq) in freqs[..pairs].iter().enumerate() {
                let (s, c) = ((p_f * freq) as f64).sin_cos();
                row[p * 2] = c as f32;
                row[p * 2 + 1] = s as f32;
            }
        }
    }

    /// Fills the active rope table for draft-tree node `t` using `pos + nodes[t].depth`.
    fn fill_tab_tree(&mut self, pos: usize, nodes: &[TreeNode]) {
        let (rot, hd, freqs) = (self.m.rot, self.m.hd, &self.m.freqs);
        let tab = if self.set == 0 { self.tab.f32s_mut() } else { self.tab2.f32s_mut() };
        let pairs = rot / 2;
        for (t, node) in nodes.iter().enumerate() {
            let p_f = (pos + node.depth as usize) as f32;
            let row = &mut tab[t * hd..t * hd + pairs * 2];
            for (p, &freq) in freqs[..pairs].iter().enumerate() {
                let (s, c) = ((p_f * freq) as f64).sin_cos();
                row[p * 2] = c as f32;
                row[p * 2 + 1] = s as f32;
            }
        }
    }

    /// Gathers all `n` draft-tree node embeddings from the tied output/embed matrix on GPU.
    fn encode_gather_tree(&self, e: &Enc<'_>, n: usize) {
        let out = &self.m.output;
        e.pipeline(if out.kind == Kind::A4 { &self.m.pipes.gather_a4_tree } else { &self.m.pipes.gather_q6k_tree });
        e.buf(0, &out.buf, 0);
        e.buf(1, &self.tree_buf, 0);
        e.buf(2, &self.x, 0);
        e.args(3, &GatherArgs { cols: out.cols as u32, row_words: out.kind.row_words(out.cols) as u32 });
        e.dispatch((n, 1, 1), (256, 1, 1));
    }

    /// The first largest logit of `self.logits` into `tok_buf` at `tok_off`.
    fn encode_argmax_at(&self, e: &Enc<'_>, tok_buf: &Buf, tok_off: usize) {
        e.pipeline(&self.m.pipes.argmax);
        e.buf(0, self.logits_now(), 0);
        e.buf(1, tok_buf, tok_off);
        e.args(2, &(self.m.vocab as u32));
        e.dispatch((1, 1, 1), (1024, 1, 1));
    }

    /// The first largest logit of `self.logits` into `self.tok`.
    fn encode_argmax(&self, e: &Enc<'_>) {
        self.encode_argmax_at(e, &self.tok, 0);
    }

    /// Looks up the tied output row for the token in `tok_buf` at `tok_off` into `self.x`
    /// and `self.emb[emb_slot]`.
    fn encode_gather_at(&self, e: &Enc<'_>, tok_buf: &Buf, tok_off: usize, emb_slot: usize) {
        let out = &self.m.output;
        e.pipeline(if out.kind == Kind::A4 { &self.m.pipes.gather_a4 } else { &self.m.pipes.gather_q6k });
        e.buf(0, &out.buf, 0);
        e.buf(1, tok_buf, tok_off);
        e.buf(2, &self.x, 0);
        e.buf(3, &self.emb[emb_slot], 0);
        e.args(4, &GatherArgs { cols: out.cols as u32, row_words: out.kind.row_words(out.cols) as u32 });
        e.dispatch((1, 1, 1), (256, 1, 1));
    }

    /// Top-1 token index and (top1 - top2) logit margin per row into `self.top2_buf`.
    fn encode_argmax_top2(&self, e: &Enc<'_>, n: usize) {
        e.pipeline(&self.m.pipes.argmax_top2_rows);
        e.buf(0, self.logits_now(), 0);
        e.buf(1, &self.top2_buf, 0);
        e.args(2, &(self.m.vocab as u32));
        e.dispatch((n, 1, 1), (1024, 1, 1));
    }

    /// Bytes this sequence holds on the GPU now (scratch, logits, key/value cache),
    /// and what its key/value cache takes at its full context.
    pub fn bytes(&self) -> (usize, usize) {
        let base: usize = [&self.x, &self.xb, &self.q, &self.kt, &self.vt, &self.att, &self.hb, &self.hb2, &self.rl, &self.sel, &self.wt, &self.mh, &self.mh2, &self.mo, &self.perm, &self.spos, &self.tile_e, &self.xs, &self.xsh, &self.xh, &self.scores, &self.tab, &self.logits, &self.tab2, &self.logits2, &self.tok, &self.batch_toks, &self.tree_buf, &self.top2_buf, &self.sk_buf, &self.emb[0], &self.emb[1]]
            .iter()
            .map(|b| b.len)
            .sum();
        let now = base + self.kv.bytes_now();
        (now, self.kv.bytes_for_ctx(self.m.layers.len(), self.ctx, self.m.kv_heads, self.m.hd))
    }

    /// One token at `pos` in a step shared with the other generating sequences.
    fn run_step(&mut self, pos: usize, x: &[f32], last: &mut [f32]) {
        use std::sync::atomic::Ordering::{Acquire, Release};
        self.settle();
        self.reserve(pos + 1, pos);
        let m = self.m.clone();
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let start = Instant::now();
        if let Some(t) = self.stepped.take() {
            m.steps.prof(|p| p.outside += t.elapsed().as_secs_f64());
        }
        let wait = std::time::Duration::from_millis(2);
        let mut q = m.steps.q.lock().unwrap_or_else(|e| e.into_inner());
        if !self.stepping {
            self.stepping = true;
            q.active += 1;
        }
        q.reqs.push(StepReq { seq: self as *mut MetalSeq, pos, x: x.as_ptr(), out: last.as_mut_ptr(), done: done.clone(), at: start });
        loop {
            if done.load(Acquire) {
                drop(q);
                m.steps.prof(|p| p.wake += p.end.map_or(0.0, |e| e.elapsed().as_secs_f64()));
                self.stepped = Some(Instant::now());
                return;
            }
            let mine = q.reqs.iter().any(|r| Arc::ptr_eq(&r.done, &done));
            let since = q.ended.map_or(start, |e| e.max(start));
            if mine && !q.running && (q.reqs.len() >= q.active || since.elapsed() >= wait) {
                let reqs = std::mem::take(&mut q.reqs);
                q.running = true;
                drop(q);
                self.step_all(&reqs);
                for r in &reqs {
                    r.done.store(true, Release);
                }
                let mut g = m.steps.q.lock().unwrap_or_else(|e| e.into_inner());
                g.running = false;
                g.ended = Some(Instant::now());
                drop(g);
                m.steps.cv.notify_all();
                self.stepped = Some(Instant::now());
                return;
            }
            let since = q.ended.map_or(start, |e| e.max(start));
            let left = wait.saturating_sub(since.elapsed()).max(std::time::Duration::from_micros(100));
            q = m.steps.cv.wait_timeout(q, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// Runs one pass for every request: token t is request t's, through the matrices
    /// together (the two-token kernels with the one-token arithmetic, so each text is
    /// the one its sequence makes alone), rope, cache and attention each against its
    /// own sequence.
    fn step_all(&mut self, reqs: &[StepReq]) {
        let t0 = Instant::now();
        let top = !self.redoing;
        if top {
            self.m.steps.prof(|p| {
                for r in reqs {
                    p.gather += t0.duration_since(r.at).as_secs_f64();
                }
                if let Some(l) = p.last.replace(t0) {
                    p.wall += t0.duration_since(l).as_secs_f64();
                }
                p.steps += 1;
                p.toks += reqs.len();
            });
        }
        let (d, hd, vocab) = (self.m.dim, self.m.hd, self.m.vocab);
        let me = self as *mut MetalSeq;
        let k = reqs.len();
        self.members = reqs
            .iter()
            .map(|r| {
                // SAFETY: the other requesters are blocked until `done`; `me` is self.
                let sq: &MetalSeq = if r.seq == me { &*self } else { unsafe { &*r.seq } };
                let (kc, vc) = sq.kv.f16_objs();
                Member { kc, vc, scores: sq.scores.obj.0, cap: sq.cap, pos: r.pos, lora: &sq.lora }
            })
            .collect();
        for (t, r) in reqs.iter().enumerate() {
            // SAFETY: `x` is the requester's embedding, alive while it waits.
            let src = unsafe { std::slice::from_raw_parts(r.x, d) };
            self.x.f32s_mut()[t * d..(t + 1) * d].copy_from_slice(src);
        }
        {
            let (rot, freqs) = (self.m.rot, &self.m.freqs);
            let tab = self.tab.f32s_mut();
            let pairs = rot / 2;
            for (t, r) in reqs.iter().enumerate() {
                let p_f = r.pos as f32;
                let row = &mut tab[t * hd..t * hd + pairs * 2];
                for (p, &freq) in freqs[..pairs].iter().enumerate() {
                    let (s, c) = ((p_f * freq) as f64).sin_cos();
                    row[p * 2] = c as f32;
                    row[p * 2 + 1] = s as f32;
                }
            }
        }
        if self.logits.len < k * vocab * 4 {
            self.logits = Buf::new(self.m.dev.0, self.batch * vocab * 4).expect("Metal: logits buffer");
        }
        self.set = 0;
        // Steps of one or two sequences, and every step with exact arithmetic on, use
        // the kernels whose results equal a sequence's solo run; three or four take the
        // faster products (matrix units in halves), like drafting's check passes.
        let exact = k <= 2 || self.redoing || self.m.exact.load(std::sync::atomic::Ordering::Relaxed);
        self.exact_now = exact;
        let used = self.fill_mix();
        objc::pool(|| {
            let m = self.m.clone();
            let e = Enc::begin(m.queue.0, &m.sels, false);
            for ad in &used {
                e.resident(&ad.buf);
            }
            // `pos` matters only for one token (its attention); several use `members`.
            self.encode(&e, reqs[0].pos, k, true, false);
            let t1 = Instant::now();
            let cb = e.commit();
            wait(&cb, &m.sels);
            let t2 = Instant::now();
            if top {
                self.m.steps.prof(|p| {
                    p.encode += t1.duration_since(t0).as_secs_f64();
                    p.gpu += t2.duration_since(t1).as_secs_f64();
                });
            }
        });
        let t3 = Instant::now();
        self.exact_now = false;
        self.members.clear();
        self.mix_per = 0;
        drop(used);
        let mut redo = Vec::new();
        for (t, r) in reqs.iter().enumerate() {
            // SAFETY: `out` is the requester's logits, alive while it waits.
            let dst = unsafe { std::slice::from_raw_parts_mut(r.out, vocab) };
            dst.copy_from_slice(&self.logits.f32s()[t * vocab..(t + 1) * vocab]);
            // Near-tie guard: where the two best tokens are this close, the faster
            // products might pick the other one; those sequences' tokens are redone
            // with the exact arithmetic (their keys and values are rewritten too).
            if !exact && top2_margin(dst) < near_tie() {
                redo.push(t);
            }
        }
        let t4 = Instant::now();
        if top {
            self.m.steps.prof(|p| p.copy += t4.duration_since(t3).as_secs_f64());
        }
        let any = !redo.is_empty();
        self.redoing = true;
        // All of a step's near-tie tokens redone together, exactly.
        if any {
            let again: Vec<StepReq> = redo
                .iter()
                .map(|&t| {
                    let r = &reqs[t];
                    StepReq { seq: r.seq, pos: r.pos, x: r.x, out: r.out, done: r.done.clone(), at: r.at }
                })
                .collect();
            self.step_all(&again);
            self.rechecks += again.len();
        }
        self.redoing = !top;
        if any && top {
            self.m.steps.prof(|p| p.redo += t4.elapsed().as_secs_f64());
        }
        if top {
            self.m.steps.prof(|p| {
                p.end = Some(Instant::now());
                if p.steps >= 256 {
                    let (n, k) = (p.steps as f64, p.toks as f64 / p.steps as f64);
                    let ms = |v: f64| v * 1e3 / n;
                    eprintln!(
                        "step prof: {:.2} seqs/step, per step ms: wall {:.2} encode {:.2} gpu {:.2} copy {:.2} redo {:.2}; per seq-step ms: gather {:.2} wake {:.2} outside {:.2}",
                        k, ms(p.wall), ms(p.encode), ms(p.gpu), ms(p.copy), ms(p.redo), ms(p.gather) / k, ms(p.wake) / k, ms(p.outside) / k
                    );
                    let on = p.on;
                    *p = StepProf { on, ..StepProf::default() };
                }
            });
        }
    }

    /// This sequence stops generating in shared steps (its completion ended).
    fn leave_steps(&mut self) {
        self.stepped = None;
        if self.stepping {
            self.stepping = false;
            let mut q = self.m.steps.q.lock().unwrap_or_else(|e| e.into_inner());
            q.active = q.active.saturating_sub(1);
            drop(q);
            self.m.steps.cv.notify_all();
        }
    }

    fn logits_now(&self) -> &Buf {
        if self.set == 0 { &self.logits } else { &self.logits2 }
    }

    /// Finishes every pass committed ahead.
    fn settle(&self) {
        for a in [self.ahead.take(), self.ahead2.take()].into_iter().flatten() {
            wait(&a.cb, &self.m.sels);
        }
    }

    /// Greedy chain: one token at `pos` whose logits go to `last`. Before anything
    /// is waited for, the pass for `pos + 1` is committed on the token the GPU itself
    /// picks from `pos`'s logits, so the GPU never idles between tokens. A pass the
    /// GPU started ahead for `pos` is used only if the embedding it looked up is, bit
    /// for bit, the `x` asked for; otherwise it and everything after it is dropped
    /// and `pos` runs now. Rope tables, logits and looked-up embeddings alternate by
    /// position, so the two passes in flight never share them.
    fn run_chained(&mut self, pos: usize, x: &[f32], last: &mut [f32]) {
        let (d, vocab) = (self.m.dim, self.m.vocab);
        let p = pos % 2;
        if let Some(a) = self.ahead.take() {
            if a.pos == pos {
                // The pass after it, on the GPU's own choice, before waiting.
                if self.ahead2.get_mut().is_none() {
                    let b = self.launch_ahead(pos + 1);
                    self.ahead2.set(b);
                }
                wait(&a.cb, &self.m.sels);
                if self.emb[p].f32s()[..d] == x[..d] {
                    self.ahead.set(self.ahead2.take());
                    let src = if p == 0 { &self.logits } else { &self.logits2 };
                    last[..vocab].copy_from_slice(&src.f32s()[..vocab]);
                    return;
                }
            } else {
                wait(&a.cb, &self.m.sels);
            }
            if let Some(b) = self.ahead2.take() {
                wait(&b.cb, &self.m.sels);
            }
        }
        self.reserve(pos + 1, pos);
        self.exact_now = false;
        self.set = p;
        self.x.f32s_mut()[..d].copy_from_slice(x);
        self.fill_tab(pos, 1);
        let cb = objc::pool(|| {
            let m = self.m.clone();
            let e = Enc::begin(m.queue.0, &m.sels, false);
            self.encode(&e, pos, 1, false, true);
            self.encode_argmax(&e);
            e.commit()
        });
        let next = self.launch_ahead(pos + 1);
        self.ahead.set(next);
        wait(&cb, &self.m.sels);
        let src = if p == 0 { &self.logits } else { &self.logits2 };
        last[..vocab].copy_from_slice(&src.f32s()[..vocab]);
        self.set = 0;
    }

    /// Commits the pass for `pos` on the token the GPU chose last, with the rope
    /// table, logits and embedding of `pos`'s parity. `None` when the key/value cache
    /// would have to grow first or the context is full.
    fn launch_ahead(&mut self, pos: usize) -> Option<Ahead> {
        if !self.chain || pos + 1 > self.cap || pos + 1 > self.ctx {
            return None;
        }
        self.set = pos % 2;
        self.fill_tab(pos, 1);
        let cb = objc::pool(|| {
            let m = self.m.clone();
            let e = Enc::begin(m.queue.0, &m.sels, false);
            self.encode_gather_at(&e, &self.tok, 0, pos % 2);
            self.encode(&e, pos, 1, false, true);
            self.encode_argmax(&e);
            e.commit()
        });
        self.set = 0;
        Some(Ahead { cb, pos })
    }

    fn encode(&mut self, e: &Enc<'_>, pos: usize, n: usize, all: bool, last: bool) {
        let m = &*self.m;
        let (d, hd, kvd) = (m.dim, m.hd, m.kv_heads * m.hd);
        let layer_bytes = self.cap * kvd * 2;
        for (li, l) in m.layers.iter().enumerate() {
            e.class(0);
            self.norm(e, &self.x, 0, 2 * li, &self.xb, n);
            e.class(1);
            let blocks = matches!(l.q.kind, Kind::Q4k | Kind::Q6k | Kind::A4);
            if n == 1 && blocks && l.v.kind == l.q.kind && l.k.kind == l.q.kind && l.k.cols == l.q.cols && l.v.cols == l.q.cols && self.triple {
                self.mat_triple(e, [&l.q, &l.k, &l.v], &self.xb, [&self.q, &self.kt, &self.vt]);
            } else {
                self.mat_pair(e, &l.q, &l.k, &self.xb, &self.q, &self.kt, n);
                let share_v = m.pipes.mpp.is_some() && self.tiled(&l.q, n) && self.tiled(&l.v, n) && l.v.cols == l.q.cols;
                self.mat_inner(e, &l.v, &self.xb, 0, None, &self.vt, n, false, share_v);
            }
            self.lora(e, li, Target::Q, &self.xb, None, &self.q, n);
            self.lora(e, li, Target::K, &self.xb, None, &self.kt, n);
            self.lora(e, li, Target::V, &self.xb, None, &self.vt, n);

            if let Some((bias, nw, flags)) = &l.prep {
                e.pipeline(&m.pipes.qkv_prep);
                e.buf(0, &self.q, 0);
                e.buf(1, &self.kt, 0);
                e.buf(2, &self.vt, 0);
                e.buf(3, bias, 0);
                e.buf(4, nw, 0);
                e.args(5, &PrepArgs { heads: m.heads as u32, kv_heads: m.kv_heads as u32, hd: hd as u32, flags: *flags, eps: m.eps, pad: [0; 3] });
                e.dispatch((m.heads, n, 1), (32, 1, 1));
            }

            e.class(2);
            match &self.kv {
                KvCache::I8 { kc_q, vc_q, kc_s, vc_s } => {
                    let q_layer_bytes = self.cap * kvd;
                    let s_layer_bytes = self.cap * m.kv_heads * 4;
                    e.pipeline(&m.pipes.rope_store_i8);
                    e.buf(0, &self.q, 0);
                    e.buf(1, &self.kt, 0);
                    e.buf(2, &self.vt, 0);
                    e.buf(3, kc_q, li * q_layer_bytes);
                    e.buf(4, vc_q, li * q_layer_bytes);
                    e.buf(5, if self.set == 0 { &self.tab } else { &self.tab2 }, self.tab_off);
                    e.args(6, &RopeArgs { heads: m.heads as u32, kv_heads: m.kv_heads as u32, hd: hd as u32, rot: m.rot as u32, neox: m.neox as u32, pos0: pos as u32, kvd: kvd as u32, pad: 0 });
                    e.buf(7, kc_s, li * s_layer_bytes);
                    e.buf(8, vc_s, li * s_layer_bytes);
                    e.dispatch((m.heads, n, 1), (32, 1, 1));

                    e.class(3);
                    e.buf(0, &self.q, 0);
                    e.buf(1, kc_q, li * q_layer_bytes);
                    e.buf(2, vc_q, li * q_layer_bytes);
                    e.buf(3, &self.scores, 0);
                    e.buf(4, &self.att, 0);
                    let att = AttArgs { heads: m.heads as u32, group: (m.heads / m.kv_heads) as u32, hd: hd as u32, kvd: kvd as u32, pos0: pos as u32, ctx: self.cap as u32, scale: m.attn_scale, ntok: n as u32 };
                    e.args(5, &att);
                    e.buf(6, kc_s, li * s_layer_bytes);
                    e.buf(7, vc_s, li * s_layer_bytes);
                    match &m.pipes.attend_tile_i8 {
                        _ if self.tree_now => {
                            e.pipeline(&m.pipes.attend_tree_i8);
                            e.buf(8, &self.tree_buf, 0);
                            e.dispatch((m.heads, n, 1), (256, 1, 1));
                        }
                        _ if self.exact_now && n > 1 => {
                            for t in 0..n {
                                let p = pos + t;
                                let a1 = AttArgs { pos0: p as u32, ntok: 1, ..att };
                                e.buf(0, &self.q, t * m.heads * hd * 4);
                                e.buf(4, &self.att, t * m.heads * hd * 4);
                                e.args(5, &a1);
                                if p + 1 > DCH_I8 && hd % 32 == 0 && hd <= 128 && self.split {
                                    let part_pipe = if m.heads / m.kv_heads == 3 { &m.pipes.attend_part_i8_g3 } else { &m.pipes.attend_part_i8 };
                                    e.pipeline(part_pipe);
                                    e.dispatch((m.kv_heads, (p + 1).div_ceil(DCH_I8), 1), (256, 1, 1));
                                    e.pipeline(&m.pipes.attend_join_i8);
                                    e.dispatch((m.heads, 1, 1), (256, 1, 1));
                                } else {
                                    e.pipeline(&m.pipes.attend_i8);
                                    e.dispatch((m.heads, 1, 1), (256, 1, 1));
                                }
                            }
                        }
                        Some(p) if n >= 16 && (hd == 64 || hd == 128) => {
                            e.pipeline(&p[(hd == 128) as usize]);
                            e.dispatch((m.heads, n.div_ceil(32), 1), (32, 4, 1));
                        }
                        _ if n == 1 && pos + 1 > DCH_I8 && hd % 32 == 0 && hd <= 128 && self.split => {
                            let part_pipe = if m.heads / m.kv_heads == 3 { &m.pipes.attend_part_i8_g3 } else { &m.pipes.attend_part_i8 };
                            e.pipeline(part_pipe);
                            e.dispatch((m.kv_heads, (pos + 1).div_ceil(DCH_I8), 1), (256, 1, 1));
                            e.pipeline(&m.pipes.attend_join_i8);
                            e.dispatch((m.heads, 1, 1), (256, 1, 1));
                        }
                        _ => {
                            e.pipeline(&m.pipes.attend_i8);
                            e.dispatch((m.heads, n, 1), (256, 1, 1));
                        }
                    }
                }
                KvCache::F16 { kc, vc } => {
            e.pipeline(&m.pipes.rope_store);
            let batched = match &m.pipes.members {
                Some(p) if self.members.len() <= 4 => Some(p),
                _ => None,
            };
            if let (Some(p), false) = (batched, self.members.is_empty()) {
                // All of them in one dispatch, each exactly as its own would do.
                let mut ma = MembersArgs { n: self.members.len() as u32, ..Default::default() };
                for (t, mb) in self.members.iter().enumerate() {
                    let lb = mb.cap * kvd * 2;
                    ma.pos0[t] = mb.pos as u32;
                    ma.ctx[t] = mb.cap as u32;
                    e.buf_id(10 + t, mb.kc, li * lb);
                    e.buf_id(14 + t, mb.vc, li * lb);
                }
                for t in self.members.len()..4 {
                    // Unused slots: any live buffer.
                    e.buf_id(10 + t, self.members[0].kc, 0);
                    e.buf_id(14 + t, self.members[0].vc, 0);
                }
                e.pipeline(&p[0]);
                e.buf(0, &self.q, 0);
                e.buf(1, &self.kt, 0);
                e.buf(2, &self.vt, 0);
                e.buf(5, &self.tab, 0);
                e.args(6, &RopeArgs { heads: m.heads as u32, kv_heads: m.kv_heads as u32, hd: hd as u32, rot: m.rot as u32, neox: m.neox as u32, pos0: 0, kvd: kvd as u32, pad: 0 });
                e.args(7, &ma);
                e.dispatch(((m.heads * hd / 2).div_ceil(32), self.members.len(), 1), (32, 1, 1));
            } else if !self.members.is_empty() {
                // Several sequences in one pass: each token's keys and values go to its
                // own sequence's cache at its own position.
                for (t, mb) in self.members.iter().enumerate() {
                    let lb = mb.cap * kvd * 2;
                    e.buf(0, &self.q, t * m.heads * hd * 4);
                    e.buf(1, &self.kt, t * kvd * 4);
                    e.buf(2, &self.vt, t * kvd * 4);
                    e.buf_id(3, mb.kc, li * lb);
                    e.buf_id(4, mb.vc, li * lb);
                    e.buf(5, &self.tab, t * hd * 4);
                    e.args(6, &RopeArgs { heads: m.heads as u32, kv_heads: m.kv_heads as u32, hd: hd as u32, rot: m.rot as u32, neox: m.neox as u32, pos0: mb.pos as u32, kvd: kvd as u32, pad: 0 });
                    e.dispatch(((m.heads * hd / 2).div_ceil(32), 1, 1), (32, 1, 1));
                }
            } else {
            e.buf(0, &self.q, 0);
            e.buf(1, &self.kt, 0);
            e.buf(2, &self.vt, 0);
            e.buf(3, kc, li * layer_bytes);
            e.buf(4, vc, li * layer_bytes);
            e.buf(5, if self.set == 0 { &self.tab } else { &self.tab2 }, self.tab_off);
            e.args(6, &RopeArgs { heads: m.heads as u32, kv_heads: m.kv_heads as u32, hd: hd as u32, rot: m.rot as u32, neox: m.neox as u32, pos0: pos as u32, kvd: kvd as u32, pad: 0 });
            e.dispatch(((m.heads * hd / 2).div_ceil(32), n, 1), (32, 1, 1));
            }

            e.class(3);
            e.pipeline(&m.pipes.attend);
            e.buf(0, &self.q, 0);
            e.buf(1, kc, li * layer_bytes);
            e.buf(2, vc, li * layer_bytes);
            e.buf(3, &self.scores, 0);
            e.buf(4, &self.att, 0);
            let att = AttArgs { heads: m.heads as u32, group: (m.heads / m.kv_heads) as u32, hd: hd as u32, kvd: kvd as u32, pos0: pos as u32, ctx: self.cap as u32, scale: m.attn_scale, ntok: n as u32 };
            e.args(5, &att);
            match &m.pipes.attend_tile {
                _ if self.tree_now => {
                    e.pipeline(&m.pipes.attend_tree);
                    e.buf(8, &self.tree_buf, 0);
                    e.dispatch((m.heads, n, 1), (256, 1, 1));
                }
                // Exact drafting's check pass: each token exactly as a one-token pass at
                // its position would do it.
                // Several sequences, every one past one chunk: one dispatch for all.
                _ if batched.is_some() && !self.members.is_empty() && hd % 32 == 0 && hd <= 128 && self.split && self.members.iter().all(|mb| mb.pos + 1 > DCH) => {
                    let p = batched.unwrap();
                    let mut ma = MembersArgs { n: self.members.len() as u32, ..Default::default() };
                    let mut chunks = 0;
                    for (t, mb) in self.members.iter().enumerate() {
                        let lb = mb.cap * kvd * 2;
                        ma.pos0[t] = mb.pos as u32;
                        ma.ctx[t] = mb.cap as u32;
                        chunks = chunks.max((mb.pos + 1).div_ceil(DCH));
                        e.buf_id(10 + t, mb.kc, li * lb);
                        e.buf_id(14 + t, mb.vc, li * lb);
                        e.buf_id(18 + t, mb.scores, 0);
                    }
                    for t in self.members.len()..4 {
                        e.buf_id(10 + t, self.members[0].kc, 0);
                        e.buf_id(14 + t, self.members[0].vc, 0);
                        e.buf_id(18 + t, self.members[0].scores, 0);
                    }
                    e.buf(0, &self.q, 0);
                    e.buf(4, &self.att, 0);
                    e.args(5, &att);
                    e.args(7, &ma);
                    e.pipeline(&p[1]);
                    e.dispatch((m.kv_heads, chunks, self.members.len()), (256, 1, 1));
                    e.pipeline(&p[2]);
                    e.dispatch((m.heads, 1, self.members.len()), (256, 1, 1));
                }
                _ if (self.exact_now && n > 1) || !self.members.is_empty() => {
                    for t in 0..n {
                        let mut p = pos + t;
                        let mut a1 = AttArgs { pos0: p as u32, ntok: 1, ..att };
                        if let Some(mb) = self.members.get(t) {
                            // Several sequences: this token's own keys, values and scratch.
                            p = mb.pos;
                            let lb = mb.cap * kvd * 2;
                            e.buf_id(1, mb.kc, li * lb);
                            e.buf_id(2, mb.vc, li * lb);
                            e.buf_id(3, mb.scores, 0);
                            a1 = AttArgs { pos0: p as u32, ctx: mb.cap as u32, ntok: 1, ..att };
                        }
                        e.buf(0, &self.q, t * m.heads * hd * 4);
                        e.buf(4, &self.att, t * m.heads * hd * 4);
                        e.args(5, &a1);
                        if p + 1 > DCH && hd % 32 == 0 && hd <= 128 && self.split {
                            e.pipeline(&m.pipes.attend_part);
                            e.dispatch((m.kv_heads, (p + 1).div_ceil(DCH), 1), (256, 1, 1));
                            e.pipeline(&m.pipes.attend_join);
                            e.dispatch((m.heads, 1, 1), (256, 1, 1));
                        } else {
                            e.pipeline(&m.pipes.attend);
                            e.dispatch((m.heads, 1, 1), (256, 1, 1));
                        }
                    }
                }
                // Prompt passes: query tiles of 32 on the matrix units.
                Some(p) if n >= 16 && (hd == 64 || hd == 128) => {
                    e.pipeline(&p[(hd == 128) as usize]);
                    e.dispatch((m.heads, n.div_ceil(32), 1), (32, 4, 1));
                }
                // One token after a long context: chunks of DCH keys grouped by KV head
                // so each key/value is loaded once per query group. The parts
                // (heads * chunks * (hd + 2) floats) fit the scores' scratch (heads * cap).
                // ZEBRA_METAL_SPLIT=0 keeps one group a head.
                _ if n == 1 && pos + 1 > DCH && hd % 32 == 0 && hd <= 128 && self.split => {
                    e.pipeline(&m.pipes.attend_part);
                    e.dispatch((m.kv_heads, (pos + 1).div_ceil(DCH), 1), (256, 1, 1));
                    e.pipeline(&m.pipes.attend_join);
                    e.dispatch((m.heads, 1, 1), (256, 1, 1));
                }
                _ => e.dispatch((m.heads, n, 1), (256, 1, 1)),
            }
                }
            }

            e.class(4);
            self.mat(e, &l.o, &self.att, 0, None, &self.x, n, true);
            self.lora(e, li, Target::O, &self.att, None, &self.x, n);
            e.class(0);
            self.norm(e, &self.x, 0, 2 * li + 1, &self.xb, n);
            if let Some(mo) = &l.moe {
                self.experts(e, l, mo, n);
                continue;
            }
            e.class(5);
            self.mat_pair(e, &l.gate, &l.up, &self.xb, &self.hb, &self.hb2, n);
            self.lora(e, li, Target::Gate, &self.xb, None, &self.hb, n);
            self.lora(e, li, Target::Up, &self.xb, None, &self.hb2, n);
            e.class(6);
            if (self.tiled(&l.down, n) && m.pipes.mpp.is_none()) || (n >= 3 && !self.exact_now && !self.tiled(&l.down, n)) {
                // The tiled kernels would redo silu for every tile of rows: do it once.
                let len = (n * m.ff) as u32;
                e.pipeline(&m.pipes.silu_mul);
                e.buf(0, &self.hb, 0);
                e.buf(1, &self.hb2, 0);
                e.args(2, &len);
                e.dispatch(((len as usize).div_ceil(256), 1, 1), (256, 1, 1));
                self.mat(e, &l.down, &self.hb, 0, None, &self.x, n, true);
                self.lora(e, li, Target::Down, &self.hb, None, &self.x, n);
            } else {
                self.mat(e, &l.down, &self.hb2, 0, Some(&self.hb), &self.x, n, true);
                self.lora(e, li, Target::Down, &self.hb2, Some(&self.hb), &self.x, n);
            }
        }
        let out_norm = 2 * m.layers.len();
        e.class(7);
        if all {
            self.norm(e, &self.x, 0, out_norm, &self.xb, n);
            self.mat(e, &m.output, &self.xb, 0, None, self.logits_now(), n, false);
        } else if last {
            self.norm(e, &self.x, (n - 1) * d * 4, out_norm, &self.xb, 1);
            self.mat(e, &m.output, &self.xb, 0, None, self.logits_now(), 1, false);
        }
    }
}

impl Accel for MetalSeq {
    fn run(&mut self, pos: usize, x: &[f32], all: Option<&mut [f32]>, last: Option<&mut [f32]>) {
        let (d, vocab) = (self.m.dim, self.m.vocab);
        let n = x.len() / d;
        assert!(n >= 1 && n <= self.batch && pos + n <= self.ctx, "Metal pass out of range");
        if self.m.parallel.load(std::sync::atomic::Ordering::Relaxed) > 1 && n == 1 && all.is_none() && self.profile.is_none() {
            if let Some(last) = last {
                return self.run_step(pos, x, last);
            }
        }
        let pending = matches!(self.ahead.get_mut(), Some(a) if a.pos == pos);
        if (self.chain || pending) && n == 1 && all.is_none() && self.profile.is_none() {
            if let Some(last) = last {
                return self.run_chained(pos, x, last);
            }
        }
        // Anything else: a pass committed ahead (greedy chain) is finished first.
        self.settle();
        self.reserve(pos + n, pos);
        // A pass that wants every token's logits is a check pass (drafting).
        self.exact_now = all.is_some() && self.m.exact.load(std::sync::atomic::Ordering::Relaxed);
        // By size, not by a count: the greedy chain swaps `logits` with `logits2`.
        if all.is_some() && self.logits.len < n * vocab * 4 {
            self.logits = Buf::new(self.m.dev.0, self.batch * vocab * 4).expect("Metal: logits buffer");
        }
        self.x.f32s_mut()[..n * d].copy_from_slice(x);
        self.set = 0;
        self.fill_tab(pos, n);
        let times = objc::pool(|| {
            let m = self.m.clone();
            let e = Enc::begin(m.queue.0, &m.sels, self.profile.is_some());
            self.encode(&e, pos, n, all.is_some(), last.is_some());
            e.finish()
        });
        if let (Some(p), Some(t)) = (self.profile.as_mut(), times) {
            p.passes += 1;
            p.tokens += n;
            for (a, b) in p.secs.iter_mut().zip(t) {
                *a += b;
            }
        }
        if let Some(all) = all {
            all[..n * vocab].copy_from_slice(&self.logits.f32s()[..n * vocab]);
        } else if let Some(last) = last {
            last[..vocab].copy_from_slice(&self.logits.f32s()[..vocab]);
        }
    }

    fn batch(&self) -> usize {
        self.batch
    }

    fn chain_greedy(&mut self, on: bool) {
        self.chaining = on && self.m.tied && self.profile.is_none() && self.m.parallel.load(std::sync::atomic::Ordering::Relaxed) <= 1;
        if !on {
            self.leave_steps();
        }
        self.chain = self.chaining;
        if !on {
            self.settle();
        }
    }

    fn chain_next(&mut self, on: bool) {
        self.chain = on && self.chaining;
    }

    fn greedy_batch(&self) -> usize {
        if self.greedy_batch_on
            && self.m.tied
            && self.profile.is_none()
            && self.members.is_empty()
            && self.m.parallel.load(std::sync::atomic::Ordering::Relaxed) <= 1
        {
            GREEDY_BATCH.min(self.batch)
        } else {
            0
        }
    }

    fn run_greedy_batch(&mut self, pos: usize, first: u32, steps: usize, stop_ids: &[u32], out: &mut Vec<u32>) -> Option<GreedyBatchOutcome> {
        let cap = self.greedy_batch();
        if cap == 0 {
            return None;
        }
        let steps = steps.min(cap).min(self.ctx.saturating_sub(pos));
        if steps == 0 {
            return Some(GreedyBatchOutcome { ran: 0, stopped: false });
        }
        self.settle();
        self.reserve(pos + steps, pos);
        self.exact_now = false;
        self.set = 0;
        let t_start = self.timing_on.then(Instant::now);
        self.batch_toks.u32s_mut()[0] = first;
        self.fill_tab(pos, steps);
        let split_cb = steps > 1 && std::env::var("ZEBRA_METAL_BATCH_SPLIT").as_deref() != Ok("0");
        let (cb_first, cb_last) = objc::pool(|| {
            let m = self.m.clone();
            let e = Enc::begin(m.queue.0, &m.sels, false);
            self.encode_gather_at(&e, &self.batch_toks, 0, 0);
            self.tab_off = 0;
            self.encode(&e, pos, 1, false, true);
            self.encode_argmax_at(&e, &self.batch_toks, 4);
            let (cb0, cb1) = if split_cb {
                // Commit step 0 immediately so the GPU starts working while the CPU
                // encodes steps 1..steps into the second command buffer (FIFO ordered).
                let first_cb = e.commit();
                let e2 = Enc::begin(m.queue.0, &m.sels, false);
                for k in 1..steps {
                    self.encode_gather_at(&e2, &self.batch_toks, k * 4, 0);
                    self.tab_off = k * m.hd * 4;
                    self.encode(&e2, pos + k, 1, false, true);
                    self.encode_argmax_at(&e2, &self.batch_toks, (k + 1) * 4);
                }
                (Some(first_cb), e2.commit())
            } else {
                for k in 1..steps {
                    self.encode_gather_at(&e, &self.batch_toks, k * 4, 0);
                    self.tab_off = k * m.hd * 4;
                    self.encode(&e, pos + k, 1, false, true);
                    self.encode_argmax_at(&e, &self.batch_toks, (k + 1) * 4);
                }
                (None, e.commit())
            };
            self.tab_off = 0;
            (cb0, cb1)
        });
        let t_submitted = self.timing_on.then(Instant::now);
        wait(&cb_last, &self.m.sels);
        if let Some(cb0) = &cb_first {
            check_cb_status(cb0, &self.m.sels);
        }
        let t_waited = self.timing_on.then(Instant::now);
        let mut outcome = GreedyBatchOutcome { ran: steps, stopped: false };
        for (k, &tok) in self.batch_toks.u32s()[1..=steps].iter().enumerate() {
            if stop_ids.contains(&tok) {
                outcome = GreedyBatchOutcome { ran: k + 1, stopped: true };
                break;
            }
            out.push(tok);
        }
        if let (Some(t0), Some(t1), Some(t2)) = (t_start, t_submitted, t_waited) {
            let t3 = Instant::now();
            let gpu_s = cb_first.as_ref().map_or(0.0, |c| cb_gpu_secs(c, &self.m.sels)) + cb_gpu_secs(&cb_last, &self.m.sels);
            self.timing.add(StepTiming {
                submit_ns: t1.duration_since(t0).as_nanos() as u64,
                kernel_ns: (gpu_s * 1e9) as u64,
                wait_ns: t2.duration_since(t1).as_nanos() as u64,
                sample_ns: t3.duration_since(t2).as_nanos() as u64,
                tokens: outcome.ran,
                batches: 1,
            });
        }
        Some(outcome)
    }

    fn set_timing(&mut self, on: bool) {
        self.timing_on = on;
    }

    fn take_timing(&mut self) -> StepTiming {
        std::mem::take(&mut self.timing)
    }

    fn tree_batch(&self) -> usize {
        if self.m.has_tied_embed
            && self.m.hd % 4 == 0
            && self.m.hd <= 128
            && self.profile.is_none()
            && self.members.is_empty()
            && self.m.parallel.load(std::sync::atomic::Ordering::Relaxed) <= 1
        {
            MAX_TREE_NODES.min(self.batch)
        } else {
            0
        }
    }

    fn verify_tree(&mut self, pos: usize, nodes: &[TreeNode], all: &mut [f32]) -> bool {
        let n = nodes.len();
        if !self.m.has_tied_embed
            || self.m.hd % 4 != 0
            || self.m.hd > 128
            || n == 0
            || n > MAX_TREE_NODES
            || n > self.batch
            || pos + n > self.ctx
            || self.profile.is_some()
            || !self.members.is_empty()
            || self.m.parallel.load(std::sync::atomic::Ordering::Relaxed) > 1
            || validate_tree(nodes).is_err()
        {
            return false;
        }
        let vocab = self.m.vocab;
        assert_eq!(all.len(), n * vocab, "verify_tree output buffer length mismatch");
        self.settle();
        self.reserve(pos + n, pos);
        if self.logits.len < n * vocab * 4 {
            self.logits = Buf::new(self.m.dev.0, self.batch.max(n) * vocab * 4).expect("Metal: logits buffer");
        }
        // Upload flat topological TreeNode array (<= 512 B).
        let bytes_len = n * std::mem::size_of::<TreeNode>();
        // SAFETY: `TreeNode` is `#[repr(C)]` plain integers and fits in `tree_buf`.
        let src = unsafe { std::slice::from_raw_parts(nodes.as_ptr() as *const u8, bytes_len) };
        self.tree_buf.bytes_mut()[..bytes_len].copy_from_slice(src);
        self.exact_now = self.m.exact.load(std::sync::atomic::Ordering::Relaxed);
        self.set = 0;
        self.tab_off = 0;
        self.fill_tab_tree(pos, nodes);
        self.tree_now = true;
        objc::pool(|| {
            let m = self.m.clone();
            let e = Enc::begin(m.queue.0, &m.sels, false);
            self.encode_gather_tree(&e, n);
            self.encode(&e, pos, n, true, false);
            let cb = e.commit();
            wait(&cb, &m.sels);
        });
        self.tree_now = false;
        self.exact_now = false;
        all.copy_from_slice(&self.logits.f32s()[..n * vocab]);
        true
    }

    fn verify_tree_greedy(&mut self, pos: usize, nodes: &[TreeNode], out: &mut [(u32, f32)]) -> bool {
        let n = nodes.len();
        if !self.m.has_tied_embed
            || self.m.hd % 4 != 0
            || self.m.hd > 128
            || n == 0
            || n > MAX_TREE_NODES
            || n > self.batch
            || pos + n > self.ctx
            || self.profile.is_some()
            || !self.members.is_empty()
            || self.m.parallel.load(std::sync::atomic::Ordering::Relaxed) > 1
            || validate_tree(nodes).is_err()
        {
            return false;
        }
        let vocab = self.m.vocab;
        assert_eq!(out.len(), n, "verify_tree_greedy output buffer length mismatch");
        self.settle();
        self.reserve(pos + n, pos);
        if self.logits.len < n * vocab * 4 {
            self.logits = Buf::new(self.m.dev.0, self.batch.max(n) * vocab * 4).expect("Metal: logits buffer");
        }
        let bytes_len = n * std::mem::size_of::<TreeNode>();
        // SAFETY: `TreeNode` is `#[repr(C)]` plain integers and fits in `tree_buf`.
        let src = unsafe { std::slice::from_raw_parts(nodes.as_ptr() as *const u8, bytes_len) };
        self.tree_buf.bytes_mut()[..bytes_len].copy_from_slice(src);
        self.exact_now = self.m.exact.load(std::sync::atomic::Ordering::Relaxed);
        self.set = 0;
        self.tab_off = 0;
        self.fill_tab_tree(pos, nodes);
        self.tree_now = true;
        objc::pool(|| {
            let m = self.m.clone();
            let e = Enc::begin(m.queue.0, &m.sels, false);
            self.encode_gather_tree(&e, n);
            self.encode(&e, pos, n, true, false);
            self.encode_argmax_top2(&e, n);
            let cb = e.commit();
            wait(&cb, &m.sels);
        });
        self.tree_now = false;
        self.exact_now = false;
        let raw = self.top2_buf.bytes_mut();
        for (i, dst) in out.iter_mut().enumerate() {
            let base = i * 8;
            let idx = u32::from_ne_bytes(raw[base..base + 4].try_into().unwrap());
            let margin = f32::from_ne_bytes(raw[base + 4..base + 8].try_into().unwrap());
            *dst = (idx, margin);
        }
        true
    }

    fn kv_compact_tree(&mut self, pos: usize, path: &[usize]) {
        self.settle();
        let mut prev: Option<usize> = None;
        for (t, &idx) in path.iter().enumerate() {
            assert!(idx >= t, "kv_compact_tree: path[{t}]={idx} violates path[t] >= t");
            if let Some(p) = prev {
                assert!(idx > p, "kv_compact_tree: path must be strictly increasing");
            }
            assert!(pos + idx < self.cap, "kv_compact_tree: slot out of bounds");
            prev = Some(idx);
        }
        let layers = self.m.layers.len();
        let kv_heads = self.m.kv_heads;
        let kvd = kv_heads * self.m.hd;
        let cap = self.cap;
        match &mut self.kv {
            KvCache::F16 { kc, vc } => {
                for l in 0..layers {
                    let base = l * cap * kvd;
                    for (t, &idx) in path.iter().enumerate() {
                        if idx == t {
                            continue;
                        }
                        let src = base + (pos + idx) * kvd;
                        let dst = base + (pos + t) * kvd;
                        kc.u16s_mut().copy_within(src..src + kvd, dst);
                        vc.u16s_mut().copy_within(src..src + kvd, dst);
                    }
                }
            }
            KvCache::I8 { kc_q, vc_q, kc_s, vc_s } => {
                for l in 0..layers {
                    let bq = l * cap * kvd;
                    let bs = l * cap * kv_heads;
                    for (t, &idx) in path.iter().enumerate() {
                        if idx == t {
                            continue;
                        }
                        let sq = bq + (pos + idx) * kvd;
                        let dq = bq + (pos + t) * kvd;
                        kc_q.i8s_mut().copy_within(sq..sq + kvd, dq);
                        vc_q.i8s_mut().copy_within(sq..sq + kvd, dq);
                        let ss = bs + (pos + idx) * kv_heads;
                        let ds = bs + (pos + t) * kv_heads;
                        kc_s.f32s_mut().copy_within(ss..ss + kv_heads, ds);
                        vc_s.f32s_mut().copy_within(ss..ss + kv_heads, ds);
                    }
                }
            }
        }
    }

    /// Passes committed ahead ran with the set before: they are finished and
    /// dropped, so none of them answers for a token of the new set.
    fn mount(&mut self, set: &[Mount]) -> Result<(), &'static str> {
        self.settle();
        let mut lora = Vec::with_capacity(set.len());
        for m in set {
            lora.push((self.m.adapter(&m.adapter)?, m.adapter.scale * m.scale));
        }
        self.lora = lora;
        Ok(())
    }

    fn kv_save(&self, n: usize, k: &mut Vec<u16>, v: &mut Vec<u16>) {
        self.settle();
        let (kv_heads, hd) = (self.m.kv_heads, self.m.hd);
        let kvd = kv_heads * hd;
        let n = n.min(self.cap);
        match &self.kv {
            KvCache::F16 { kc, vc } => {
                for l in 0..self.m.layers.len() {
                    let at = l * self.cap * kvd;
                    k.extend_from_slice(&kc.u16s()[at..at + n * kvd]);
                    v.extend_from_slice(&vc.u16s()[at..at + n * kvd]);
                }
            }
            KvCache::I8 { kc_q, vc_q, kc_s, vc_s } => {
                for l in 0..self.m.layers.len() {
                    let (aq, as_) = (l * self.cap * kvd, l * self.cap * kv_heads);
                    unpack_i8_to_f16(&kc_q.i8s()[aq..], &kc_s.f32s()[as_..], k, n, kv_heads, hd);
                    unpack_i8_to_f16(&vc_q.i8s()[aq..], &vc_s.f32s()[as_..], v, n, kv_heads, hd);
                }
            }
        }
    }

    fn kv_shape(&self) -> (usize, usize) {
        (self.m.layers.len(), self.m.kv_heads * self.m.hd)
    }

    fn kv_save_layer(&self, l: usize, n: usize, k: &mut Vec<u16>, v: &mut Vec<u16>) {
        if l == 0 {
            self.settle();
        }
        let (kv_heads, hd) = (self.m.kv_heads, self.m.hd);
        let kvd = kv_heads * hd;
        let n = n.min(self.cap);
        match &self.kv {
            KvCache::F16 { kc, vc } => {
                let at = l * self.cap * kvd;
                k.extend_from_slice(&kc.u16s()[at..at + n * kvd]);
                v.extend_from_slice(&vc.u16s()[at..at + n * kvd]);
            }
            KvCache::I8 { kc_q, vc_q, kc_s, vc_s } => {
                let (aq, as_) = (l * self.cap * kvd, l * self.cap * kv_heads);
                unpack_i8_to_f16(&kc_q.i8s()[aq..], &kc_s.f32s()[as_..], k, n, kv_heads, hd);
                unpack_i8_to_f16(&vc_q.i8s()[aq..], &vc_s.f32s()[as_..], v, n, kv_heads, hd);
            }
        }
    }

    fn kv_restore_layer(&mut self, l: usize, n: usize, k: &[u16], v: &[u16]) {
        let (kv_heads, hd) = (self.m.kv_heads, self.m.hd);
        let kvd = kv_heads * hd;
        if l == 0 {
            self.settle();
            // Room to go on as well (see `kv_restore`); nothing held is kept.
            if n >= self.cap {
                self.reserve((2 * n).clamp(n, self.ctx), 0);
            }
        }
        match &mut self.kv {
            KvCache::F16 { kc, vc } => {
                let at = l * self.cap * kvd;
                kc.u16s_mut()[at..at + n * kvd].copy_from_slice(&k[..n * kvd]);
                vc.u16s_mut()[at..at + n * kvd].copy_from_slice(&v[..n * kvd]);
            }
            KvCache::I8 { kc_q, vc_q, kc_s, vc_s } => {
                let (aq, as_) = (l * self.cap * kvd, l * self.cap * kv_heads);
                pack_f16_to_i8(&k[..n * kvd], &mut kc_q.i8s_mut()[aq..], &mut kc_s.f32s_mut()[as_..], n, kv_heads, hd);
                pack_f16_to_i8(&v[..n * kvd], &mut vc_q.i8s_mut()[aq..], &mut vc_s.f32s_mut()[as_..], n, kv_heads, hd);
            }
        }
    }

    fn kv_restore(&mut self, saved_n: usize, n: usize, k: &[u16], v: &[u16]) {
        self.settle();
        let (kv_heads, hd) = (self.m.kv_heads, self.m.hd);
        let kvd = kv_heads * hd;
        // Room to go on as well: sized for `n` alone, the next token would grow the
        // cache again and copy all `n` positions over a second time.
        if n >= self.cap {
            self.reserve((2 * n).clamp(n, self.ctx), 0);
        }
        let cap = self.cap;
        match &mut self.kv {
            KvCache::F16 { kc, vc } => {
                for l in 0..self.m.layers.len() {
                    let (at, from) = (l * cap * kvd, l * saved_n * kvd);
                    kc.u16s_mut()[at..at + n * kvd].copy_from_slice(&k[from..from + n * kvd]);
                    vc.u16s_mut()[at..at + n * kvd].copy_from_slice(&v[from..from + n * kvd]);
                }
            }
            KvCache::I8 { kc_q, vc_q, kc_s, vc_s } => {
                for l in 0..self.m.layers.len() {
                    let (aq, as_, from) = (l * cap * kvd, l * cap * kv_heads, l * saved_n * kvd);
                    pack_f16_to_i8(&k[from..from + n * kvd], &mut kc_q.i8s_mut()[aq..], &mut kc_s.f32s_mut()[as_..], n, kv_heads, hd);
                    pack_f16_to_i8(&v[from..from + n * kvd], &mut vc_q.i8s_mut()[aq..], &mut vc_s.f32s_mut()[as_..], n, kv_heads, hd);
                }
            }
        }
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
            let xh = Buf::new(dev.0, n.next_multiple_of(MPP_TOKENS) * cols * 2)?;
            let sels = Sels::new();
            let e = Enc::begin(queue.0, &sels, false);
            let many = n > 1;
            let nt = if many { 4 } else { 1 };
            let tiled = n >= pipes.gemm_min() && matches!(kind, Kind::Q4k | Kind::Q6k | Kind::A4);
            let halves = tiled && pipes.mpp.is_some();
            if halves {
                // Here `x` is the silu side and the gate the multiplier.
                match gate {
                    Some(_) => to_half(&e, &pipes, &gb, 0, Some(&xb), &xh, n * cols),
                    None => to_half(&e, &pipes, &xb, 0, None, &xh, n * cols),
                }
            }
            let tile_rows = if tiled {
                let (tile, shape) = pipes.tiled(kind, n);
                e.pipeline(tile);
                shape
            } else {
                e.pipeline(&pipes.mat[kind_index(kind)][many as usize]);
                (0, 0, 0)
            };
            e.buf(0, &w, 0);
            e.buf(1, if halves { &xh } else { &xb }, 0);
            e.buf(2, &gb, 0);
            e.buf(3, &y, 0);
            e.args(4, &MatArgs { cols: cols as u32, rows: rows as u32, n_tok: n as u32, acc: 0, row_words: kind.row_words(cols) as u32, silu: (gate.is_some() && !halves) as u32, pad: [0; 2] });
            if tiled {
                e.dispatch((rows.div_ceil(tile_rows.0), n.div_ceil(tile_rows.1), 1), (32, tile_rows.2, 1));
            } else {
                e.dispatch((n.div_ceil(nt), rows.div_ceil(if nt == 1 { MV_ROWS } else { MV_ROWS_MULTI }), 1), (32, MV_SGS, 1));
            }
            e.finish();
            Ok(y.f32s()[..n * rows].to_vec())
        }
    })
}

/// Runs the `lora` kernel alone: `y[t] += scale * B (A x[t])` for `x.len() / cols`
/// tokens (`a` is `rank` rows of `cols`, `b` `rows` rows of `rank`), on the input
/// `silu(x) * gate` when `gate` is given. For the kernel tests.
#[allow(clippy::too_many_arguments)]
pub fn probe_lora(rank: usize, cols: usize, rows: usize, a: &[f32], b: &[f32], scale: f32, x: &[f32], gate: Option<&[f32]>, y: &[f32]) -> Result<Vec<f32>, String> {
    let n = x.len() / cols;
    assert!(rank <= LORA_RANK && a.len() == rank * cols && b.len() == rows * rank && y.len() == n * rows);
    objc::pool(|| {
        // SAFETY: plain Metal calls with checked results.
        unsafe {
            let dev = MTLCreateSystemDefaultDevice_checked()?;
            let queue = Obj(msg!(Id; dev.0, sel("newCommandQueue")));
            let pipes = Pipes::build(dev.0)?;
            let up = |v: &[f32]| -> Result<Buf, String> {
                let mut buf = Buf::new(dev.0, v.len() * 4)?;
                buf.f32s_mut()[..v.len()].copy_from_slice(v);
                Ok(buf)
            };
            let (ab, bb, xb, yb) = (up(a)?, up(b)?, up(x)?, up(y)?);
            let gb = up(gate.unwrap_or(x))?;
            let sels = Sels::new();
            let e = Enc::begin(queue.0, &sels, false);
            e.pipeline(&pipes.lora);
            // As in the passes: the silu side first, then its multiplier.
            e.buf(0, if gate.is_some() { &gb } else { &xb }, 0);
            e.buf(1, &xb, 0);
            e.buf(2, &ab, 0);
            e.buf(3, &bb, 0);
            e.buf(4, &yb, 0);
            e.args(5, &LoraArgs { cols: cols as u32, rows: rows as u32, rank: rank as u32, silu: gate.is_some() as u32, scale, pad: [0; 3] });
            e.dispatch((n, 1, 1), (1024, 1, 1));
            e.finish();
            Ok(yb.f32s()[..n * rows].to_vec())
        }
    })
}

impl Drop for MetalSeq {
    fn drop(&mut self) {
        self.leave_steps();
        self.settle();
        if let Some(p) = &self.profile {
            let total: f64 = p.secs.iter().sum();
            if p.passes > 0 && total > 0.0 {
                eprintln!("[zebra] Metal profile: {} passes, {} tokens, {:.3} s of GPU time (each class in its own command buffers)", p.passes, p.tokens, total);
                for (name, s) in CLASSES.iter().zip(p.secs) {
                    eprintln!("[zebra]   {name:<11} {:>8.1} ms  {:>5.1}%", s * 1e3, s / total * 100.0);
                }
            }
        }
    }
}
