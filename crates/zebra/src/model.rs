// SPDX-License-Identifier: GPL-3.0-only
//! The llama family of decoder-only transformers, read straight from a GGUF.
//!
//! Covered: `llama` (Llama 2/3, Mistral, Mixtral-style MoE), `qwen2` (q/k/v biases),
//! `qwen3` (per-head q/k RMSNorm) and `qwen3moe`. Weights stay in the file's bytes;
//! only the small norm vectors are copied out as f32.

use crate::gguf::Gguf;
use crate::lora::{self, Mount, Target};
use crate::ops::{self, Mat, Pool, RopeKind};
use crate::quant::{self, Act, GgmlType};
use crate::{Error, Result};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::boxed::Box;
use alloc::vec::Vec;

#[derive(Clone, Debug)]
pub struct Config {
    pub arch: String,
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ff: usize,
    pub vocab: usize,
    pub ctx_train: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub rope_dim: usize,
    pub rope: RopeKind,
    pub experts: usize,
    pub experts_used: usize,
    pub expert_ff: usize,
    pub expert_norm: bool,
    /// Attention logits are `scale * q.k`: `1/sqrt(head_dim)`, or the file's
    /// `attention.scale` (Granite).
    pub attn_scale: f32,
    /// Token embeddings are multiplied by this (1 for most models). Granite's
    /// `embedding_scale` divided by its `residual_scale`, see `residual_scale`.
    pub embed_scale: f32,
    /// Granite adds each block's output times this. Zebra runs the residual stream
    /// divided by it instead (RMS norms see the same direction; `eps` is divided by
    /// its square), so no pass needs it: kept for information. 1 for other models.
    pub residual_scale: f32,
    /// Granite divides the logits by this; folded into the output norm at load. 1
    /// for other models.
    pub logit_scale: f32,
}

pub enum Ffn<'a> {
    Dense { gate: Mat<'a>, up: Mat<'a>, down: Mat<'a> },
    /// One view per expert, so each can live wherever the tiering layer puts it.
    Moe { router: Mat<'a>, gate: Vec<Mat<'a>>, up: Vec<Mat<'a>>, down: Vec<Mat<'a>> },
}

pub struct Layer<'a> {
    pub attn_norm: Vec<f32>,
    pub wq: Mat<'a>,
    pub wk: Mat<'a>,
    pub wv: Mat<'a>,
    pub wo: Mat<'a>,
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub ffn: Ffn<'a>,
}

pub struct Model<'a> {
    pub cfg: Config,
    pub embed: Mat<'a>,
    pub out_norm: Vec<f32>,
    pub output: Mat<'a>,
    pub layers: Vec<Layer<'a>>,
    pub freqs: Vec<f32>,
    /// A host that left the big matrices in the file (a GPU reads them there) says here
    /// how to bring them into memory. Called before anything on the CPU reads them, any
    /// number of times and from any thread; returns once they are all there. The token
    /// embedding is always in memory.
    pub absent: Option<alloc::boxed::Box<dyn Fn() + Send + Sync + 'a>>,
}

fn key_u(g: &Gguf<'_>, k: &str) -> Result<usize> {
    g.get(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| Error::Key(k.into()))
}
fn key_u_or(g: &Gguf<'_>, k: &str, d: usize) -> usize {
    g.get(k).and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(d)
}
fn key_f_or(g: &Gguf<'_>, k: &str, d: f32) -> f32 {
    g.get(k).and_then(|v| v.as_f32()).unwrap_or(d)
}

impl Config {
    pub fn from_gguf(g: &Gguf<'_>) -> Result<Config> {
        let arch = g.get("general.architecture").and_then(|v| v.as_str()).ok_or_else(|| Error::Key("general.architecture".into()))?;
        let rope = match arch {
            "llama" | "granite" | "granitemoe" => RopeKind::Normal,
            "qwen2" | "qwen3" | "qwen3moe" => RopeKind::Neox,
            other => return Err(Error::Key(format!("general.architecture = {other} (not supported yet)"))),
        };
        // Files Zebra imported from other layouts say how they pair rotated
        // dimensions (GGUF llama files are permuted for adjacent pairs; the
        // original checkpoints rotate halves).
        let rope = match g.get("zebra.rope.pairs").and_then(|v| v.as_str()) {
            Some("halves") => RopeKind::Neox,
            Some("adjacent") => RopeKind::Normal,
            _ => rope,
        };
        let p = |s: &str| format!("{arch}.{s}");
        let dim = key_u(g, &p("embedding_length"))?;
        let heads = key_u(g, &p("attention.head_count"))?;
        let kv_heads = key_u_or(g, &p("attention.head_count_kv"), heads);
        let head_dim = key_u_or(g, &p("attention.key_length"), dim / heads);
        let experts = key_u_or(g, &p("expert_count"), 0);
        let vocab = g
            .tensor("token_embd.weight")
            .map(|t| t.dims[1] as usize)
            .ok_or_else(|| Error::Tensor("token_embd.weight".into()))?;
        let granite = matches!(arch, "granite" | "granitemoe");
        let gf = |k: &str| if granite { key_f_or(g, &p(k), 1.0) } else { 1.0 };
        let residual_scale = gf("residual_scale");
        let eps = key_f_or(g, &p("attention.layer_norm_rms_epsilon"), 1e-5) / (residual_scale * residual_scale);
        Ok(Config {
            arch: arch.into(),
            dim,
            layers: key_u(g, &p("block_count"))?,
            heads,
            kv_heads,
            head_dim,
            ff: key_u_or(g, &p("feed_forward_length"), 0),
            vocab,
            ctx_train: key_u_or(g, &p("context_length"), 2048),
            eps,
            rope_base: key_f_or(g, &p("rope.freq_base"), 10000.0),
            rope_dim: key_u_or(g, &p("rope.dimension_count"), head_dim),
            rope,
            experts,
            experts_used: key_u_or(g, &p("expert_used_count"), 0),
            expert_ff: key_u_or(g, &p("expert_feed_forward_length"), key_u_or(g, &p("feed_forward_length"), 0)),
            expert_norm: g.get(&p("expert_weights_norm")).and_then(|v| v.as_bool()).unwrap_or(true),
            attn_scale: match g.get(&p("attention.scale")).and_then(|v| v.as_f32()) {
                Some(v) if granite => v,
                _ => 1.0 / ops::libm_sqrt(head_dim as f32),
            },
            embed_scale: gf("embedding_scale") / residual_scale,
            residual_scale,
            logit_scale: gf("logit_scale"),
        })
    }
}

fn mat<'a>(g: &Gguf<'a>, name: &str, cols: usize, rows: usize) -> Result<Mat<'a>> {
    let t = g.tensor(name).ok_or_else(|| Error::Tensor(name.into()))?;
    if t.dims[0] as usize != cols || t.dims[1] as usize != rows || t.dims[2] != 1 {
        return Err(Error::Tensor(format!("{name}: dims {:?}, want [{cols}, {rows}]", &t.dims[..t.n_dims])));
    }
    Ok(Mat { ty: t.ty, cols, rows, data: g.data(t), pack: None })
}

fn experts<'a>(g: &Gguf<'a>, name: &str, cols: usize, rows: usize, n: usize) -> Result<Vec<Mat<'a>>> {
    let t = g.tensor(name).ok_or_else(|| Error::Tensor(name.into()))?;
    if t.dims[0] as usize != cols || t.dims[1] as usize != rows || t.dims[2] as usize != n {
        return Err(Error::Tensor(format!("{name}: dims {:?}, want [{cols}, {rows}, {n}]", &t.dims[..t.n_dims])));
    }
    let data = g.data(t);
    let each = t.ty.row_bytes(cols) * rows;
    Ok((0..n).map(|e| Mat { ty: t.ty, cols, rows, data: &data[e * each..(e + 1) * each], pack: None }).collect())
}

fn vecf(g: &Gguf<'_>, name: &str, n: usize) -> Result<Vec<f32>> {
    let t = g.tensor(name).ok_or_else(|| Error::Tensor(name.into()))?;
    if t.elements() as usize != n {
        return Err(Error::Tensor(format!("{name}: {} elements, want {n}", t.elements())));
    }
    let mut v = vec![0.0; n];
    quant::dequant_row(t.ty, g.data(t), &mut v);
    Ok(v)
}

fn opt_vecf(g: &Gguf<'_>, name: &str, n: usize) -> Result<Option<Vec<f32>>> {
    if g.tensor(name).is_some() { vecf(g, name, n).map(Some) } else { Ok(None) }
}

impl<'a> Model<'a> {
    pub fn load(g: &Gguf<'a>) -> Result<Model<'a>> {
        let cfg = Config::from_gguf(g)?;
        let (d, hd) = (cfg.dim, cfg.head_dim);
        let (qd, kvd) = (cfg.heads * hd, cfg.kv_heads * hd);
        let embed = mat(g, "token_embd.weight", d, cfg.vocab)?;
        let output = if g.tensor("output.weight").is_some() { mat(g, "output.weight", d, cfg.vocab)? } else { embed.clone() };
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let n = |s: &str| format!("blk.{l}.{s}");
            let ffn = if g.tensor(&n("ffn_gate_inp.weight")).is_some() {
                let (ne, ef) = (cfg.experts, cfg.expert_ff);
                Ffn::Moe {
                    router: mat(g, &n("ffn_gate_inp.weight"), d, ne)?,
                    gate: experts(g, &n("ffn_gate_exps.weight"), d, ef, ne)?,
                    up: experts(g, &n("ffn_up_exps.weight"), d, ef, ne)?,
                    down: experts(g, &n("ffn_down_exps.weight"), ef, d, ne)?,
                }
            } else {
                Ffn::Dense {
                    gate: mat(g, &n("ffn_gate.weight"), d, cfg.ff)?,
                    up: mat(g, &n("ffn_up.weight"), d, cfg.ff)?,
                    down: mat(g, &n("ffn_down.weight"), cfg.ff, d)?,
                }
            };
            layers.push(Layer {
                attn_norm: vecf(g, &n("attn_norm.weight"), d)?,
                wq: mat(g, &n("attn_q.weight"), d, qd)?,
                wk: mat(g, &n("attn_k.weight"), d, kvd)?,
                wv: mat(g, &n("attn_v.weight"), d, kvd)?,
                wo: mat(g, &n("attn_output.weight"), qd, d)?,
                bq: opt_vecf(g, &n("attn_q.bias"), qd)?,
                bk: opt_vecf(g, &n("attn_k.bias"), kvd)?,
                bv: opt_vecf(g, &n("attn_v.bias"), kvd)?,
                q_norm: opt_vecf(g, &n("attn_q_norm.weight"), hd)?,
                k_norm: opt_vecf(g, &n("attn_k_norm.weight"), hd)?,
                ffn_norm: vecf(g, &n("ffn_norm.weight"), d)?,
                ffn,
            });
        }
        let factors = opt_vecf(g, "rope_freqs.weight", cfg.rope_dim / 2)?;
        let freqs = ops::rope_freqs(cfg.rope_dim, cfg.rope_base, factors.as_deref());
        let mut out_norm = vecf(g, "output_norm.weight", d)?;
        if cfg.logit_scale != 1.0 {
            out_norm.iter_mut().for_each(|w| *w /= cfg.logit_scale);
        }
        if cfg.residual_scale != 1.0 && layers.iter().any(|l| l.q_norm.is_some() || l.k_norm.is_some()) {
            // q/k norms are not on the residual stream: they would need the plain eps.
            return Err(Error::Key("residual_scale with q/k norms (not supported yet)".into()));
        }
        Ok(Model { embed, out_norm, output, layers, freqs, cfg, absent: None })
    }

    /// Every matrix is in memory from here on (see [`Model::absent`]).
    pub fn present(&self) {
        if let Some(bring) = &self.absent {
            bring();
        }
    }

    /// Rearranges the dense matrices for batched reading (prompts, speculative
    /// checks) and for single tokens, where this CPU has a kernel for it. The file
    /// copy is then unused (see [`Model::packed_file_views`]); returns the packed size
    /// in bytes.
    pub fn pack(&mut self, pool: &dyn Pool) -> usize {
        self.present();
        let mut mats: Vec<&mut Mat<'a>> = Vec::new();
        for l in self.layers.iter_mut() {
            mats.extend([&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo]);
            match &mut l.ffn {
                Ffn::Dense { gate, up, down } => mats.extend([gate, up, down]),
                Ffn::Moe { gate, up, down, .. } => mats.extend(gate.iter_mut().chain(up.iter_mut()).chain(down.iter_mut())),
            }
        }
        mats.push(&mut self.output);
        let todo: Vec<(GgmlType, &[u8], usize, usize)> = mats.iter().map(|m| (m.ty, m.data, m.rows, m.cols)).collect();
        let mut done: Vec<Option<crate::pack::Packed>> = (0..todo.len()).map(|_| None).collect();
        let dp = Slots(done.as_mut_ptr());
        let job = |i: usize| {
            let dp = &dp;
            let (ty, data, rows, cols) = todo[i];
            // SAFETY: job `i` alone writes slot `i`; `done` outlives the pool run.
            unsafe { *dp.0.add(i) = crate::pack::pack(ty, data, rows, cols) };
        };
        if pool.threads() > 1 { pool.for_each(todo.len(), &job) } else { (0..todo.len()).for_each(job) }
        let mut bytes = 0;
        for (m, slot) in mats.into_iter().zip(done) {
            if let Some(p) = slot {
                bytes += p.heap_bytes();
                m.pack = Some(alloc::sync::Arc::new(p));
            }
        }
        bytes
    }

    /// The file bytes of every packed matrix, which nothing reads any more (both one
    /// token and batches use the packed copy). A host that mapped the file can drop
    /// these pages so the weights are in memory once. The token embedding is left
    /// out even when the output layer shares it, since lookups read its rows.
    pub fn packed_file_views(&self) -> Vec<&'a [u8]> {
        self.file_views(false)
    }

    /// The file bytes of every dense matrix (`all`), or of the packed ones only: what
    /// a host can drop once the weights live elsewhere (packed, or on a GPU). Never
    /// the token embedding.
    pub fn file_views(&self, all: bool) -> Vec<&'a [u8]> {
        let mut v = Vec::new();
        let mut take = |m: &Mat<'a>| {
            let e = self.embed.data.as_ptr_range();
            let d = m.data.as_ptr_range();
            if (all || m.pack.is_some()) && (d.end <= e.start || d.start >= e.end) {
                v.push(m.data);
            }
        };
        for l in &self.layers {
            for m in [&l.wq, &l.wk, &l.wv, &l.wo] {
                take(m);
            }
            match &l.ffn {
                Ffn::Dense { gate, up, down } => [gate, up, down].into_iter().for_each(&mut take),
                // Experts too (the router stays: it is small and read by the CPU's
                // routing either way).
                Ffn::Moe { gate, up, down, .. } => gate.iter().chain(up).chain(down).for_each(&mut take),
            }
        }
        take(&self.output);
        v
    }

    /// Bytes of weights the model views (what a full residency would cost).
    pub fn weight_bytes(&self) -> usize {
        let m = |m: &Mat<'_>| m.data.len();
        let mut n = m(&self.embed) + if core::ptr::eq(self.output.data, self.embed.data) { 0 } else { m(&self.output) };
        for l in &self.layers {
            n += m(&l.wq) + m(&l.wk) + m(&l.wv) + m(&l.wo);
            n += match &l.ffn {
                Ffn::Dense { gate, up, down } => m(gate) + m(up) + m(down),
                Ffn::Moe { router, gate, up, down } => {
                    m(router) + gate.iter().chain(up).chain(down).map(m).sum::<usize>()
                }
            };
        }
        n
    }
}

/// Default number of greedy decode steps handed to [`Accel::run_greedy_batch`] at once.
pub const GREEDY_BATCH: usize = 16;

/// Outcome of [`Accel::run_greedy_batch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GreedyBatchOutcome {
    /// Forward steps executed (`first` plus the generated tokens that were fed back).
    /// Equals `out.len()` when `!stopped`, and `out.len() + 1` when `stopped`.
    pub ran: usize,
    /// `true` when a token in `stop_ids` ended the batch early (that stop token is
    /// not pushed into `out`).
    pub stopped: bool,
}

/// Nanosecond breakdown of device decode steps (all zero when timing is off or a
/// backend does not report timings).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepTiming {
    /// Host-side command encoding and submission time (ns).
    pub submit_ns: u64,
    /// Device kernel dispatch / execution time (ns).
    pub kernel_ns: u64,
    /// Time waiting for device completion / fence (ns).
    pub wait_ns: u64,
    /// Logit readback and token selection time (ns).
    pub sample_ns: u64,
    /// Decode steps / tokens accounted for.
    pub tokens: usize,
    /// Device submissions / batches accounted for.
    pub batches: usize,
}

impl StepTiming {
    pub fn total_ns(&self) -> u64 {
        self.submit_ns
            .saturating_add(self.kernel_ns)
            .saturating_add(self.wait_ns)
            .saturating_add(self.sample_ns)
    }

    pub fn add(&mut self, other: StepTiming) {
        self.submit_ns = self.submit_ns.saturating_add(other.submit_ns);
        self.kernel_ns = self.kernel_ns.saturating_add(other.kernel_ns);
        self.wait_ns = self.wait_ns.saturating_add(other.wait_ns);
        self.sample_ns = self.sample_ns.saturating_add(other.sample_ns);
        self.tokens = self.tokens.saturating_add(other.tokens);
        self.batches = self.batches.saturating_add(other.batches);
    }
}

/// A device that runs the model's passes in place of the CPU code: a GPU back end
/// (Metal on a Mac, Satin on SexOS). It owns the keys and values of its sequence
/// and hands out and takes back a prompt's start in the form [`Saved`] keeps.
pub trait Accel: Send {
    /// Runs the tokens whose embeddings are `x` (`dim` floats each) at positions
    /// `pos..`. `all` gets every token's logits (`tokens * vocab`), `last` the last
    /// token's; with neither the output layer is skipped.
    fn run(&mut self, pos: usize, x: &[f32], all: Option<&mut [f32]>, last: Option<&mut [f32]>);
    /// Most tokens one `run` takes.
    fn batch(&self) -> usize;
    /// Appends the keys and the values of positions `0..n` to `k` and `v`, layer by
    /// layer (`n * kv_dim` halves a layer).
    fn kv_save(&self, n: usize, k: &mut Vec<u16>, v: &mut Vec<u16>);
    /// Puts back the first `n` positions of what `kv_save` took for `saved_n`.
    fn kv_restore(&mut self, saved_n: usize, n: usize, k: &[u16], v: &[u16]);
    /// Layers, and halves per position in one layer's keys (as many in its values).
    fn kv_shape(&self) -> (usize, usize);
    /// Appends layer `l`'s keys and values of positions `0..n` to `k` and `v`.
    fn kv_save_layer(&self, l: usize, n: usize, k: &mut Vec<u16>, v: &mut Vec<u16>);
    /// Puts positions `0..n` of layer `l` back (`n` the same for every layer of one
    /// restore, layer 0 first).
    fn kv_restore_layer(&mut self, l: usize, n: usize, k: &[u16], v: &[u16]);
    /// Plain greedy decoding is about to run (`on`) or has ended: a device may then
    /// pick each next token itself and start its pass before the caller asks for
    /// it, as long as `run` still returns exactly what it would have.
    fn chain_greedy(&mut self, _on: bool) {}
    /// While greedy chaining is on: whether the next token's pass may be started
    /// ahead (`false` when the caller may check guesses next instead).
    fn chain_next(&mut self, _on: bool) {}
    /// Most greedy decode steps one [`Accel::run_greedy_batch`] call accepts (`0`
    /// when this device does not support batched greedy decode).
    fn greedy_batch(&self) -> usize {
        0
    }
    /// Runs up to `steps` plain greedy decode steps starting at `pos` with token
    /// `first`, choosing each next token by argmax (lowest id on ties, matching
    /// [`crate::sampler::Sampler`]) on the device without returning logits between
    /// steps.
    ///
    /// For step `k` in `0..steps`:
    /// - Runs `first` (for `k == 0`) or `out[k - 1]` (for `k > 0`) at position `pos + k`.
    /// - Picks `tok = argmax(logits)` (lowest id on ties).
    /// - If `stop_ids.contains(&tok)`, returns `Some(GreedyBatchOutcome { ran: k + 1, stopped: true })`
    ///   without pushing `tok` to `out`.
    /// - Otherwise pushes `tok` to `out`.
    ///
    /// When all `steps` finish without hitting a stop token, returns
    /// `Some(GreedyBatchOutcome { ran: steps, stopped: false })` with `out.len() == steps`
    /// (`first` and `out[..steps - 1]` executed at `pos..pos + steps`; `out[steps - 1]`
    /// is ready to be passed as `first` to the next batch).
    ///
    /// Returns `None` when unsupported; the caller falls back to single-token `run`.
    fn run_greedy_batch(&mut self, _pos: usize, _first: u32, _steps: usize, _stop_ids: &[u32], _out: &mut Vec<u32>) -> Option<GreedyBatchOutcome> {
        None
    }
    /// Enables or disables per-step timing collection on this device.
    fn set_timing(&mut self, _on: bool) {}
    /// Returns and clears accumulated per-step device timings.
    fn take_timing(&mut self) -> StepTiming {
        StepTiming::default()
    }
    /// Most draft-tree nodes one [`Accel::verify_tree`] call accepts (`0` when unsupported).
    fn tree_batch(&self) -> usize {
        0
    }
    /// Verifies up to `nodes.len()` flat topological draft-tree nodes at `pos` in one
    /// pass (ABI: `docs/SPECULATIVE_TREE_VERIFY.md`). Writes `nodes.len() * vocab`
    /// logits to `all` and returns `true` when handled by the device.
    fn verify_tree(&mut self, _pos: usize, _nodes: &[crate::tree::TreeNode], _all: &mut [f32]) -> bool {
        false
    }
    /// Like [`Accel::verify_tree`], reducing logits on-device to `(top1_token,
    /// top1_minus_top2_margin)` per node (`8 * nodes.len()` bytes instead of
    /// `4 * vocab * nodes.len()` bytes). Returns `false` when unsupported.
    fn verify_tree_greedy(&mut self, _pos: usize, _nodes: &[crate::tree::TreeNode], _out: &mut [(u32, f32)]) -> bool {
        false
    }
    /// Compacts accepted draft-tree KV scratch rows `pos + path[t] -> pos + t`.
    fn kv_compact_tree(&mut self, _pos: usize, _path: &[usize]) {}
    /// Runs the passes that follow with `set` of adapters (empty: the bare model):
    /// after every corrected matrix's product the device adds
    /// `adapter.scale * mount.scale * B (A x)`, as the CPU passes do. The keys and
    /// values the device holds came from the set before; the caller starts the
    /// sequence again. A device without a side path refuses a set that is not empty.
    fn mount(&mut self, set: &[Mount]) -> core::result::Result<(), &'static str> {
        if set.is_empty() { Ok(()) } else { Err("this device takes no adapters (start with --cpu)") }
    }
}

/// Everything one sequence's decoding needs between tokens.
pub struct State {
    /// CPU prompt chunks are this many times `Model::batch()` (at most 512): experts
    /// over experts a token for mixture-of-experts models, else 1.
    moe_chunk: usize,
    pub ctx: usize,
    pub pos: usize,
    x: Vec<f32>,
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att_out: Vec<f32>,
    scores: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    moe_acc: Vec<f32>,
    router: Vec<f32>,
    a_dim: Act,
    a_q: Act,
    a_ff: Act,
    /// Keys and values, `[layer][pos][kv_dim]`.
    /// Keys and values as halves.
    kc: Vec<u16>,
    vc: Vec<u16>,
    pub logits: Vec<f32>,
    /// How often each `[layer][expert]` was picked: the tiering planner's input.
    pub expert_hits: Vec<u32>,
    /// Set by [`State::with_accel`]: the device that runs this sequence.
    accel: Option<Box<dyn Accel>>,
    /// The adapters this sequence runs with (see [`State::mount`]).
    lora: Vec<Mount>,
    /// Scratch for the adapters' side path.
    lora_z: Vec<f32>,
}

impl State {
    pub fn new(m: &Model<'_>, ctx: usize) -> State {
        State::build(m, ctx, None)
    }

    /// A state whose passes run on `accel`, which also holds its keys and values.
    pub fn with_accel(m: &Model<'_>, ctx: usize, accel: Box<dyn Accel>) -> State {
        State::build(m, ctx, Some(accel))
    }

    pub fn accelerated(&self) -> bool {
        self.accel.is_some()
    }

    /// Tells the device that plain greedy decoding starts (`on`) or ends.
    pub fn chain_greedy(&mut self, on: bool) {
        if let Some(a) = self.accel.as_mut() {
            a.chain_greedy(on);
        }
    }

    /// Whether the device may start the next token's pass ahead (see `Accel::chain_next`).
    pub fn chain_next(&mut self, on: bool) {
        if let Some(a) = self.accel.as_mut() {
            a.chain_next(on);
        }
    }

    /// Most greedy decode steps the device runs in one [`State::run_greedy_batch`] submit
    /// (`0` on CPU or when the device does not support it).
    pub fn greedy_batch(&self) -> usize {
        self.accel.as_ref().map_or(0, |a| a.greedy_batch())
    }

    /// Runs up to `steps` plain greedy decode steps on the device without CPU round-trips
    /// between tokens (see [`Accel::run_greedy_batch`]).
    pub fn run_greedy_batch(&mut self, pos: usize, first: u32, steps: usize, stop_ids: &[u32], out: &mut Vec<u32>) -> Option<GreedyBatchOutcome> {
        self.accel.as_mut()?.run_greedy_batch(pos, first, steps, stop_ids, out)
    }

    /// Enables or disables per-step device timing collection.
    pub fn set_timing(&mut self, on: bool) {
        if let Some(a) = self.accel.as_mut() {
            a.set_timing(on);
        }
    }

    /// Returns and clears accumulated per-step device timings.
    pub fn take_timing(&mut self) -> StepTiming {
        self.accel.as_mut().map_or_else(StepTiming::default, |a| a.take_timing())
    }

    /// Most draft-tree nodes one [`State::verify_tree_into`] call accepts (`0` when unsupported).
    pub fn tree_batch(&self) -> usize {
        self.accel.as_ref().map_or(0, |a| a.tree_batch())
    }

    /// Compacts accepted draft-tree KV scratch slots `base_pos + path[t] -> base_pos + t`
    /// and sets `self.pos = base_pos + path.len()`.
    pub fn compact_tree(&mut self, base_pos: usize, path: &[usize]) {
        assert!(base_pos + path.len() <= self.ctx, "compact_tree out of bounds");
        if let Some(a) = self.accel.as_mut() {
            a.kv_compact_tree(base_pos, path);
        } else {
            let (layers, kvd) = self.kv_shape();
            crate::tree::compact_kv_rows(&mut self.kc, &mut self.vc, layers, self.ctx, kvd, base_pos, path);
        }
        self.pos = base_pos + path.len();
    }

    /// Prompt tokens read per pass.
    pub fn batch(&self) -> usize {
        // Mixture of experts: longer chunks, so each expert's grouped product (see
        // `Model::moe_rows`) still gets about a plain chunk's worth of tokens.
        self.accel.as_ref().map_or_else(|| (Model::batch() * self.moe_chunk).min(512).max(Model::batch()), |a| a.batch())
    }

    fn build(m: &Model<'_>, ctx: usize, accel: Option<Box<dyn Accel>>) -> State {
        let c = &m.cfg;
        let own = if accel.is_some() { 0 } else { ctx };
        let (qd, kvd) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let ff = c.ff.max(c.expert_ff);
        State {
            moe_chunk: if c.experts > 0 { (c.experts / c.experts_used.max(1)).max(1) } else { 1 },
            ctx,
            pos: 0,
            x: vec![0.0; c.dim],
            xb: vec![0.0; c.dim],
            q: vec![0.0; qd],
            k: vec![0.0; kvd],
            v: vec![0.0; kvd],
            att_out: vec![0.0; qd],
            scores: vec![0.0; c.heads * ctx],
            hb: vec![0.0; ff],
            hb2: vec![0.0; ff],
            moe_acc: vec![0.0; c.dim],
            router: vec![0.0; c.experts],
            a_dim: Act::new(c.dim),
            a_q: Act::new(qd),
            a_ff: Act::new(ff),
            kc: vec![0; c.layers * own * kvd],
            vc: vec![0; c.layers * own * kvd],
            logits: vec![0.0; c.vocab],
            expert_hits: vec![0; c.layers * c.experts],
            accel,
            lora: Vec::new(),
            lora_z: Vec::new(),
        }
    }

    /// Runs this sequence with `set` (empty: the bare model) from the next token
    /// on. Keys and values computed under another set are another model's: the
    /// caller starts the sequence again (`reset`) when the set changes, as
    /// [`crate::session::Session::mount`] does. A sequence that runs on a device
    /// hands the set to it; `Err` (the set before stays) when the device cannot
    /// run it.
    pub fn mount(&mut self, set: Vec<Mount>) -> core::result::Result<(), &'static str> {
        if let Some(a) = self.accel.as_mut() {
            a.mount(&set)?;
        }
        self.lora = set;
        Ok(())
    }

    /// The adapters this sequence runs with.
    pub fn mounted(&self) -> &[Mount] {
        &self.lora
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Layers, and halves per position in one layer's keys (as many in its values).
    pub fn kv_shape(&self) -> (usize, usize) {
        if let Some(a) = &self.accel {
            return a.kv_shape();
        }
        let per = self.k.len();
        (self.kc.len() / (self.ctx * per).max(1), per)
    }

    /// Appends layer `l`'s keys and values of positions `0..n` to `k` and `v`: a
    /// prompt's start one layer at a time, for a store that writes as it goes.
    pub fn save_layer(&self, l: usize, n: usize, k: &mut Vec<u16>, v: &mut Vec<u16>) {
        let n = n.min(self.pos).min(self.ctx);
        if let Some(a) = &self.accel {
            return a.kv_save_layer(l, n, k, v);
        }
        let per = self.k.len();
        let base = l * self.ctx * per;
        k.extend_from_slice(&self.kc[base..base + n * per]);
        v.extend_from_slice(&self.vc[base..base + n * per]);
    }

    /// Puts positions `0..n` of layer `l` back (layer 0 first, the same `n` for
    /// every layer). After the last layer, [`State::set_pos`] makes them count.
    pub fn restore_layer(&mut self, l: usize, n: usize, k: &[u16], v: &[u16]) {
        if let Some(a) = &mut self.accel {
            return a.kv_restore_layer(l, n, k, v);
        }
        let per = self.k.len();
        let base = l * self.ctx * per;
        self.kc[base..base + n * per].copy_from_slice(&k[..n * per]);
        self.vc[base..base + n * per].copy_from_slice(&v[..n * per]);
    }

    /// The next token goes at `n` (after [`State::restore_layer`] filled `0..n`).
    pub fn set_pos(&mut self, n: usize) {
        self.pos = n.min(self.ctx);
    }

    /// The keys and values of positions `0..n`, every layer, for [`State::restore`].
    pub fn save(&self, n: usize) -> Saved {
        let n = n.min(self.pos).min(self.ctx);
        let per = self.k.len();
        if let Some(a) = &self.accel {
            let (mut k, mut v) = (Vec::new(), Vec::new());
            a.kv_save(n, &mut k, &mut v);
            return Saved { n, per, k, v };
        }
        let (kc, vc) = (&self.kc[..], &self.vc[..]);
        let layers = kc.len() / (self.ctx * per).max(1);
        let (mut k, mut v) = (Vec::with_capacity(layers * n * per), Vec::with_capacity(layers * n * per));
        for l in 0..layers {
            let base = l * self.ctx * per;
            k.extend_from_slice(&kc[base..base + n * per]);
            v.extend_from_slice(&vc[base..base + n * per]);
        }
        Saved { n, per, k, v }
    }

    /// Puts back what [`State::save`] took: positions `0..saved.n` hold it, and the
    /// next token goes at `saved.n`.
    pub fn restore(&mut self, saved: &Saved) {
        let per = saved.per;
        let n = saved.n.min(self.ctx);
        if n == 0 {
            self.pos = 0;
            return;
        }
        let ctx = self.ctx;
        if let Some(a) = &mut self.accel {
            a.kv_restore(saved.n, n, &saved.k, &saved.v);
            self.pos = n;
            return;
        }
        let (kc, vc) = (&mut self.kc[..], &mut self.vc[..]);
        for (l, (k, v)) in saved.k.chunks(saved.n * per).zip(saved.v.chunks(saved.n * per)).enumerate() {
            let base = l * ctx * per;
            kc[base..base + n * per].copy_from_slice(&k[..n * per]);
            vc[base..base + n * per].copy_from_slice(&v[..n * per]);
        }
        self.pos = n;
    }
}

/// Keys and values of a prompt's start, kept apart from a [`State`] (a shared system
/// prompt, read once and put back for every request that starts with it).
pub struct Saved {
    n: usize,
    per: usize,
    k: Vec<u16>,
    v: Vec<u16>,
}

impl Saved {
    /// Positions held.
    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        (self.k.len() + self.v.len()) * 2
    }

    /// What is held, for a store outside the engine (a file, say): positions, halves
    /// per position in one layer's keys, then keys and values, each layer after the
    /// other (`layers * n * (k.len() / layers / n)` halves).
    pub fn parts(&self) -> (usize, usize, &[u16], &[u16]) {
        (self.n, self.per, &self.k, &self.v)
    }

    /// The reverse of [`Saved::parts`]. `None` when the lengths cannot be `n`
    /// positions of whole layers.
    pub fn from_parts(n: usize, per: usize, k: Vec<u16>, v: Vec<u16>) -> Option<Saved> {
        if n == 0 || per == 0 || k.len() != v.len() || k.is_empty() || k.len() % n != 0 {
            return None;
        }
        Some(Saved { n, per, k, v })
    }
}

/// `out[t] = rmsnorm(x[t]) * w` for every row, across the pool.
fn norm_rows(pool: &dyn Pool, out: &mut [f32], x: &[f32], d: usize, w: &[f32], eps: f32) {
    let op = P(out.as_mut_ptr());
    let n = x.len() / d;
    let f = |t: usize| {
        let op = &op;
        // SAFETY: row `t` of `out` belongs to task `t`.
        let o = unsafe { core::slice::from_raw_parts_mut(op.0.add(t * d), d) };
        ops::rmsnorm(o, &x[t * d..(t + 1) * d], w, eps);
    };
    if pool.threads() > 1 && n > 1 { pool.for_each(n, &f) } else { (0..n).for_each(f) }
}

/// `x += y`, row by row across the pool.
fn add_rows(pool: &dyn Pool, x: &mut [f32], y: &[f32], d: usize) {
    let xp = P(x.as_mut_ptr());
    let n = y.len() / d;
    let f = |t: usize| {
        let xp = &xp;
        // SAFETY: row `t` of `x` belongs to task `t`.
        let r = unsafe { core::slice::from_raw_parts_mut(xp.0.add(t * d), d) };
        for (a, b) in r.iter_mut().zip(&y[t * d..(t + 1) * d]) {
            *a += b;
        }
    };
    if pool.threads() > 1 && n > 1 { pool.for_each(n, &f) } else { (0..n).for_each(f) }
}

struct Slots(*mut Option<crate::pack::Packed>);
unsafe impl Sync for Slots {}

#[derive(Clone, Copy)]
struct P(*mut f32);
unsafe impl Send for P {}
unsafe impl Sync for P {}

#[derive(Clone, Copy)]
struct PH(*mut u16);
unsafe impl Send for PH {}
unsafe impl Sync for PH {}

fn add_bias(x: &mut [f32], b: &Option<Vec<f32>>) {
    if let Some(b) = b {
        for (v, b) in x.iter_mut().zip(b) {
            *v += b;
        }
    }
}

impl Model<'_> {
    /// Token `tok`'s embedding (times `cfg.embed_scale`) in `out`.
    pub fn embed_row(&self, tok: u32, out: &mut [f32]) {
        self.embed.row_f32(tok as usize, out);
        if self.cfg.embed_scale != 1.0 {
            out.iter_mut().for_each(|v| *v *= self.cfg.embed_scale);
        }
    }

    /// Runs one token at `s.pos` and advances; logits land in `s.logits`.
    pub fn forward<'s>(&self, pool: &dyn Pool, s: &'s mut State, token: u32) -> &'s [f32] {
        let c = &self.cfg;
        assert!(s.pos < s.ctx, "context full");
        if let Some(a) = s.accel.as_mut() {
            self.embed_row(token, &mut s.x);
            a.run(s.pos, &s.x, None, Some(&mut s.logits));
            s.pos += 1;
            return &s.logits;
        }
        self.present();
        let (hd, kvd) = (c.head_dim, c.kv_heads * c.head_dim);
        let group = c.heads / c.kv_heads;
        let pos = s.pos;
        self.embed_row(token, &mut s.x);
        for (li, l) in self.layers.iter().enumerate() {
            // Attention.
            ops::rmsnorm(&mut s.xb, &s.x, &l.attn_norm, c.eps);
            s.a_dim.set(&s.xb);
            ops::matvec(pool, &l.wq, &mut s.a_dim, &mut s.q);
            ops::matvec(pool, &l.wk, &mut s.a_dim, &mut s.k);
            ops::matvec(pool, &l.wv, &mut s.a_dim, &mut s.v);
            if !s.lora.is_empty() {
                lora::add(&s.lora, li, Target::Q, &s.a_dim.f, &mut s.q, &mut s.lora_z);
                lora::add(&s.lora, li, Target::K, &s.a_dim.f, &mut s.k, &mut s.lora_z);
                lora::add(&s.lora, li, Target::V, &s.a_dim.f, &mut s.v, &mut s.lora_z);
            }
            add_bias(&mut s.q, &l.bq);
            add_bias(&mut s.k, &l.bk);
            add_bias(&mut s.v, &l.bv);
            if let Some(w) = &l.q_norm {
                for hq in s.q.chunks_exact_mut(hd) {
                    ops::rmsnorm_in_place(hq, w, c.eps);
                }
            }
            if let Some(w) = &l.k_norm {
                for hk in s.k.chunks_exact_mut(hd) {
                    ops::rmsnorm_in_place(hk, w, c.eps);
                }
            }
            ops::rope(&mut s.q, c.heads, hd, c.rope_dim, pos, &self.freqs, c.rope);
            ops::rope(&mut s.k, c.kv_heads, hd, c.rope_dim, pos, &self.freqs, c.rope);
            let base = li * s.ctx * kvd;
            ops::to_f16(&mut s.kc[base + pos * kvd..base + (pos + 1) * kvd], &s.k);
            ops::to_f16(&mut s.vc[base + pos * kvd..base + (pos + 1) * kvd], &s.v);
            {
                let (kc, vc, q) = (&s.kc[base..], &s.vc[base..], &s.q);
                let scores = P(s.scores.as_mut_ptr());
                let out = P(s.att_out.as_mut_ptr());
                let ctx = s.ctx;
                let scale = c.attn_scale;
                let head = |h: usize| {
                    let (scores, out) = (scores, out);
                    // SAFETY: head `h` owns scores[h*ctx..] and att_out[h*hd..].
                    let sc = unsafe { core::slice::from_raw_parts_mut(scores.0.add(h * ctx), pos + 1) };
                    let o = unsafe { core::slice::from_raw_parts_mut(out.0.add(h * hd), hd) };
                    let qh = &q[h * hd..(h + 1) * hd];
                    let ko = (h / group) * hd;
                    ops::attend(qh, &kc[ko..], &vc[ko..], kvd, pos + 1, scale, sc, o);
                };
                if pool.threads() > 1 { pool.for_each(c.heads, &head) } else { (0..c.heads).for_each(head) }
            }
            s.a_q.set(&s.att_out);
            ops::matvec(pool, &l.wo, &mut s.a_q, &mut s.xb);
            lora::add(&s.lora, li, Target::O, &s.a_q.f, &mut s.xb, &mut s.lora_z);
            for i in 0..c.dim {
                s.x[i] += s.xb[i];
            }
            // Feed-forward.
            ops::rmsnorm(&mut s.xb, &s.x, &l.ffn_norm, c.eps);
            s.a_dim.set(&s.xb);
            match &l.ffn {
                Ffn::Dense { gate, up, down } => {
                    self.swiglu(pool, s, gate, up, down, c.ff, Some(li));
                    for i in 0..c.dim {
                        s.x[i] += s.xb[i];
                    }
                }
                Ffn::Moe { .. } => {
                    self.moe_ffn(pool, s, li, l);
                    for i in 0..c.dim {
                        s.x[i] += s.moe_acc[i];
                    }
                }
            }
        }
        ops::rmsnorm(&mut s.xb, &s.x, &self.out_norm, c.eps);
        s.a_dim.set(&s.xb);
        ops::matvec(pool, &self.output, &mut s.a_dim, &mut s.logits);
        s.pos += 1;
        &s.logits
    }

    /// Runs a whole prompt chunk at once (positions `s.pos..s.pos + tokens.len()`),
    /// reading each weight once per chunk instead of once per token. Leaves the last
    /// token's logits in `s.logits`; same results as calling `forward` per token.
    pub fn prefill<'s>(&self, pool: &dyn Pool, s: &'s mut State, tokens: &[u32]) -> &'s [f32] {
        if tokens.is_empty() {
            return &s.logits;
        }
        let batch = s.batch();
        let last = (tokens.len() - 1) / batch;
        for (i, chunk) in tokens.chunks(batch).enumerate() {
            self.prefill_chunk(pool, s, chunk, None, i == last);
        }
        &s.logits
    }

    /// Prompt tokens read per pass. The matrix unit (SME) dequantises each weight
    /// block once per chunk, so it wants long chunks; the integer tiles stay
    /// cache-sized.
    pub fn batch() -> usize {
        if crate::cpu::features().sme && !crate::cpu::exact() { 512 } else { 64 }
    }

    /// Like `prefill` but leaves `s.logits` alone: for prompt parts whose next-token
    /// guess nobody reads (all but the last), it skips the output layer, which on
    /// small models is a large share of the weights.
    pub fn prefill_part(&self, pool: &dyn Pool, s: &mut State, tokens: &[u32]) {
        for chunk in tokens.chunks(s.batch()) {
            self.prefill_chunk(pool, s, chunk, None, false);
        }
    }

    /// Runs `tokens` like `prefill` but returns the logits after every one of them
    /// (`tokens.len() * vocab`, row `i` predicting the token after `tokens[i]`): the
    /// check pass of speculative decoding. The caller rolls back by lowering `s.pos`.
    pub fn verify(&self, pool: &dyn Pool, s: &mut State, tokens: &[u32]) -> Vec<f32> {
        let mut all = vec![0f32; tokens.len() * self.cfg.vocab];
        if s.accel.is_some() {
            // The device takes `batch()` tokens a pass; a long draft goes in parts.
            let (b, v) = (s.batch(), self.cfg.vocab);
            for (toks, out) in tokens.chunks(b).zip(all.chunks_mut(b * v)) {
                self.prefill_chunk(pool, s, toks, Some(out), true);
            }
            return all;
        }
        self.prefill_chunk(pool, s, tokens, Some(&mut all), true);
        all
    }

    /// Verifies a flat topological draft tree (`docs/SPECULATIVE_TREE_VERIFY.md`) in
    /// one batched weight pass, returning `nodes.len() * vocab` logits (row `i`
    /// predicts the token following `nodes[i]`). Caller commits the accepted path via
    /// [`State::compact_tree`].
    pub fn verify_tree(&self, pool: &dyn Pool, s: &mut State, nodes: &[crate::tree::TreeNode]) -> Vec<f32> {
        let mut all = Vec::new();
        self.verify_tree_into(pool, s, nodes, &mut all);
        all
    }

    /// Like [`Model::verify_tree`], reusing `all` to avoid per-step allocation and
    /// zero-fill of `nodes.len() * vocab` logits (8.2 MiB/pass at `K=16, V=128k`).
    pub fn verify_tree_into(&self, pool: &dyn Pool, s: &mut State, nodes: &[crate::tree::TreeNode], all: &mut Vec<f32>) {
        crate::tree::validate_tree(nodes).expect("invalid draft tree");
        let n = nodes.len();
        assert!(s.pos + n <= s.ctx, "context full");
        let need = n * self.cfg.vocab;
        all.clear();
        all.reserve(need);
        if let Some(a) = s.accel.as_mut() {
            all.resize(need, 0.0);
            if a.verify_tree(s.pos, nodes, all) {
                s.logits.copy_from_slice(&all[(n - 1) * self.cfg.vocab..]);
                s.pos += n;
                return;
            }
            panic!("verify_tree is not implemented on this accelerator backend yet");
        }
        all.resize(need, 0.0);
        let tokens: Vec<u32> = nodes.iter().map(|node| node.token).collect();
        self.chunk_inner(pool, s, &tokens, Some(nodes), Some(all), true, None);
    }

    /// Runs [`Accel::verify_tree_greedy`] when supported, filling `out` with
    /// `(argmax_token, top1_minus_top2_margin)` per node and advancing `s.pos` without
    /// copying full logits back to the host. Returns `false` when unsupported.
    pub fn verify_tree_greedy_into(&self, _pool: &dyn Pool, s: &mut State, nodes: &[crate::tree::TreeNode], out: &mut Vec<(u32, f32)>) -> bool {
        crate::tree::validate_tree(nodes).expect("invalid draft tree");
        let n = nodes.len();
        assert!(s.pos + n <= s.ctx, "context full");
        out.clear();
        out.resize(n, (0, 0.0));
        if let Some(a) = s.accel.as_mut() {
            if a.verify_tree_greedy(s.pos, nodes, out) {
                s.pos += n;
                return true;
            }
        }
        false
    }

    /// Runs `tokens` like `prefill` and returns what the last layer leaves for every
    /// one of them, after the output norm (`tokens.len() * dim`): the vectors text
    /// embeddings are pooled from. The output layer is not run, so `s.logits` keeps
    /// what it had. On the CPU only: `None` for a state that runs on a device, which
    /// hands out logits and nothing before them.
    pub fn hidden(&self, pool: &dyn Pool, s: &mut State, tokens: &[u32]) -> Option<Vec<f32>> {
        if s.accel.is_some() {
            return None;
        }
        let d = self.cfg.dim;
        let mut out = vec![0f32; tokens.len() * d];
        for (toks, o) in tokens.chunks(Model::batch()).zip(out.chunks_mut(Model::batch() * d)) {
            self.chunk(pool, s, toks, None, false, Some(o));
        }
        Some(out)
    }

    fn prefill_chunk(&self, pool: &dyn Pool, s: &mut State, tokens: &[u32], all: Option<&mut [f32]>, logits: bool) {
        self.chunk(pool, s, tokens, all, logits, None)
    }

    /// One pass over `tokens`. `all`: every token's logits; `logits`: the last
    /// token's, in `s.logits`; `hidden`: every token's normed last-layer vector (CPU).
    fn chunk(&self, pool: &dyn Pool, s: &mut State, tokens: &[u32], all: Option<&mut [f32]>, logits: bool, hidden: Option<&mut [f32]>) {
        self.chunk_inner(pool, s, tokens, None, all, logits, hidden);
    }

    fn chunk_inner(&self, pool: &dyn Pool, s: &mut State, tokens: &[u32], tree: Option<&[crate::tree::TreeNode]>, all: Option<&mut [f32]>, logits: bool, hidden: Option<&mut [f32]>) {
        let c = &self.cfg;
        let n = tokens.len();
        if let Some(a) = s.accel.as_mut() {
            assert!(s.pos + n <= s.ctx, "context full");
            let d = c.dim;
            let mut x = vec![0f32; n * d];
            for (t, &tok) in tokens.iter().enumerate() {
                self.embed_row(tok, &mut x[t * d..(t + 1) * d]);
            }
            match all {
                Some(all) => {
                    a.run(s.pos, &x, Some(&mut *all), None);
                    s.logits.copy_from_slice(&all[(n - 1) * c.vocab..]);
                }
                None => a.run(s.pos, &x, None, if logits { Some(&mut s.logits) } else { None }),
            }
            s.pos += n;
            return;
        }
        if n == 1 && tree.is_none() && hidden.is_none() {
            self.forward(pool, s, tokens[0]);
            if let Some(all) = all {
                all.copy_from_slice(&s.logits);
            }
            return;
        }
        assert!(s.pos + n <= s.ctx, "context full");
        self.present();
        let (d, hd) = (c.dim, c.head_dim);
        let (qd, kvd) = (c.heads * hd, c.kv_heads * hd);
        let group = c.heads / c.kv_heads;
        let p0 = s.pos;
        let mut x = vec![0f32; n * d];
        for (t, &tok) in tokens.iter().enumerate() {
            self.embed_row(tok, &mut x[t * d..(t + 1) * d]);
        }
        let mut xb = vec![0f32; n * d];
        let mut q = vec![0f32; n * qd];
        let mut k = vec![0f32; n * kvd];
        let mut v = vec![0f32; n * kvd];
        let mut att = vec![0f32; n * qd];
        let ff = c.ff;
        let mut hb = vec![0f32; n * ff];
        let mut hb2 = vec![0f32; n * ff];
        let mut acts: Vec<Act> = (0..n).map(|_| Act::new(d)).collect();
        let mut acts_q: Vec<Act> = (0..n).map(|_| Act::new(qd)).collect();
        let mut acts_ff: Vec<Act> = (0..n).map(|_| Act::new(ff)).collect();
        let set = |acts: &mut [Act], src: &[f32], w: usize| {
            for (t, a) in acts.iter_mut().enumerate() {
                a.set(&src[t * w..(t + 1) * w]);
            }
        };
        let mut scores = vec![0f32; c.heads * (p0 + n)];
        let mut moe = if c.experts > 0 { Some(MoeScratch::new(c, n)) } else { None };
        for (li, l) in self.layers.iter().enumerate() {
            norm_rows(pool, &mut xb, &x, d, &l.attn_norm, c.eps);
            set(&mut acts, &xb, d);
            ops::matmat(pool, &l.wq, &mut acts, &mut q, qd);
            ops::matmat(pool, &l.wk, &mut acts, &mut k, kvd);
            ops::matmat(pool, &l.wv, &mut acts, &mut v, kvd);
            lora::add_rows(pool, &s.lora, li, Target::Q, &acts, &mut q, qd);
            lora::add_rows(pool, &s.lora, li, Target::K, &acts, &mut k, kvd);
            lora::add_rows(pool, &s.lora, li, Target::V, &acts, &mut v, kvd);
            let base = li * s.ctx * kvd;
            {
                let (qp, kp, vp) = (P(q.as_mut_ptr()), P(k.as_mut_ptr()), P(v.as_mut_ptr()));
                let (kcp, vcp) = (PH(s.kc.as_mut_ptr()), PH(s.vc.as_mut_ptr()));
                let tok = |t: usize| {
                    let (qp, kp, vp, kcp, vcp) = (&qp, &kp, &vp, &kcp, &vcp);
                    // SAFETY: token `t` owns its rows of q, k, v and its KV cache slot.
                    let (qt, kt, vt) = unsafe {
                        (
                            core::slice::from_raw_parts_mut(qp.0.add(t * qd), qd),
                            core::slice::from_raw_parts_mut(kp.0.add(t * kvd), kvd),
                            core::slice::from_raw_parts_mut(vp.0.add(t * kvd), kvd),
                        )
                    };
                    add_bias(qt, &l.bq);
                    add_bias(kt, &l.bk);
                    add_bias(vt, &l.bv);
                    if let Some(w) = &l.q_norm {
                        qt.chunks_exact_mut(hd).for_each(|h| ops::rmsnorm_in_place(h, w, c.eps));
                    }
                    if let Some(w) = &l.k_norm {
                        kt.chunks_exact_mut(hd).for_each(|h| ops::rmsnorm_in_place(h, w, c.eps));
                    }
                    let rope_pos = tree.map_or(p0 + t, |nodes| p0 + nodes[t].depth as usize);
                    ops::rope(qt, c.heads, hd, c.rope_dim, rope_pos, &self.freqs, c.rope);
                    ops::rope(kt, c.kv_heads, hd, c.rope_dim, rope_pos, &self.freqs, c.rope);
                    let at = base + (p0 + t) * kvd;
                    unsafe {
                        ops::to_f16(core::slice::from_raw_parts_mut(kcp.0.add(at), kvd), kt);
                        ops::to_f16(core::slice::from_raw_parts_mut(vcp.0.add(at), kvd), vt);
                    }
                };
                if pool.threads() > 1 { pool.for_each(n, &tok) } else { (0..n).for_each(tok) }
            }
            {
                let (kc, vc, q) = (&s.kc[base..], &s.vc[base..], &q);
                let width = p0 + n;
                let sp = P(scores.as_mut_ptr());
                let op = P(att.as_mut_ptr());
                let scale = c.attn_scale;
                let head = |h: usize| {
                    let (sp, op) = (sp, op);
                    // SAFETY: head `h` owns scores[h*width..] and att[t*qd + h*hd..] for every t.
                    let sc = unsafe { core::slice::from_raw_parts_mut(sp.0.add(h * width), width) };
                    let ko = (h / group) * hd;
                    // SAFETY: head `h` alone writes att[t*qd + h*hd .. +hd] for every t,
                    // all inside att (n*qd floats).
                    unsafe {
                        match tree {
                            Some(nodes) => crate::tree::attend_tree_raw(&q[h * hd..], qd, &kc[ko..], &vc[ko..], kvd, nodes, p0, hd, scale, sc, op.0.add(h * hd), qd),
                            None => ops::attend_many_raw(&q[h * hd..], qd, &kc[ko..], &vc[ko..], kvd, n, p0, hd, scale, sc, op.0.add(h * hd), qd),
                        }
                    };
                };
                if pool.threads() > 1 { pool.for_each(c.heads, &head) } else { (0..c.heads).for_each(head) }
            }
            set(&mut acts_q, &att, qd);
            ops::matmat(pool, &l.wo, &mut acts_q, &mut xb, d);
            lora::add_rows(pool, &s.lora, li, Target::O, &acts_q, &mut xb, d);
            add_rows(pool, &mut x, &xb, d);
            norm_rows(pool, &mut xb, &x, d, &l.ffn_norm, c.eps);
            match &l.ffn {
                Ffn::Dense { gate, up, down } => {
                    set(&mut acts, &xb, d);
                    ops::matmat(pool, gate, &mut acts, &mut hb, ff);
                    ops::matmat(pool, up, &mut acts, &mut hb2, ff);
                    lora::add_rows(pool, &s.lora, li, Target::Gate, &acts, &mut hb, ff);
                    lora::add_rows(pool, &s.lora, li, Target::Up, &acts, &mut hb2, ff);
                    {
                        // Per token, across the pool.
                        let hp = P(hb.as_mut_ptr());
                        let h2 = &hb2;
                        let g = |t: usize| {
                            let hp = hp;
                            // SAFETY: task `t` owns hb[t*ff..(t+1)*ff].
                            let a = unsafe { core::slice::from_raw_parts_mut(hp.0.add(t * ff), ff) };
                            ops::silu_mul(a, &h2[t * ff..(t + 1) * ff]);
                        };
                        if pool.threads() > 1 { pool.for_each(n, &g) } else { (0..n).for_each(g) }
                    }
                    set(&mut acts_ff, &hb, ff);
                    ops::matmat(pool, down, &mut acts_ff, &mut xb, d);
                    lora::add_rows(pool, &s.lora, li, Target::Down, &acts_ff, &mut xb, d);
                    add_rows(pool, &mut x, &xb, d);
                }
                Ffn::Moe { .. } if !crate::cpu::moe_per_token() => {
                    self.moe_rows(pool, s, li, l, &xb, &mut x, n, &mut acts, &mut moe);
                }
                Ffn::Moe { .. } => {
                    // The old path: the routed FFN token by token.
                    for t in 0..n {
                        s.a_dim.set(&xb[t * d..(t + 1) * d]);
                        let add = self.moe_ffn(pool, s, li, l);
                        for i in 0..d {
                            x[t * d + i] += add[i];
                        }
                    }
                }
            }
        }
        if let Some(h) = hidden {
            for t in 0..n {
                ops::rmsnorm(&mut h[t * d..(t + 1) * d], &x[t * d..(t + 1) * d], &self.out_norm, c.eps);
            }
        }
        if let Some(all) = all {
            for t in 0..n {
                ops::rmsnorm(&mut xb[t * d..(t + 1) * d], &x[t * d..(t + 1) * d], &self.out_norm, c.eps);
            }
            set(&mut acts, &xb, d);
            ops::matmat(pool, &self.output, &mut acts, all, c.vocab);
            s.logits.copy_from_slice(&all[(n - 1) * c.vocab..]);
        } else if logits {
            let last = &x[(n - 1) * d..n * d];
            ops::rmsnorm(&mut s.xb, last, &self.out_norm, c.eps);
            s.a_dim.set(&s.xb);
            ops::matvec(pool, &self.output, &mut s.a_dim, &mut s.logits);
        }
        s.pos += n;
    }

    /// A prompt pass's routed experts, grouped by expert: every token of `xb` (rows
    /// of `dim`) picks its experts, then each picked expert reads its weights once for
    /// all the tokens that chose it (one batched product per matrix) instead of once a
    /// token. Each token's sum is taken in its own pick order, as [`Self::moe_ffn`]
    /// does, and added to `x`.
    #[allow(clippy::too_many_arguments)]
    fn moe_rows(&self, pool: &dyn Pool, s: &mut State, li: usize, l: &Layer<'_>, xb: &[f32], x: &mut [f32], n: usize, acts: &mut [Act], scratch: &mut Option<MoeScratch>) {
        let c = &self.cfg;
        let Ffn::Moe { router, gate, up, down } = &l.ffn else { unreachable!() };
        let m = scratch.as_mut().expect("MoE scratch");
        let (d, ne, k, ef) = (c.dim, c.experts, c.experts_used, c.expert_ff);
        for (t, a) in acts.iter_mut().enumerate().take(n) {
            a.set(&xb[t * d..(t + 1) * d]);
        }
        ops::matmat(pool, router, &mut acts[..n], &mut m.logits, ne);
        // Each token's choice; then the (token, slot) pairs of each expert.
        for list in m.by_expert.iter_mut() {
            list.clear();
        }
        for t in 0..n {
            let picked = pick_experts(&mut m.logits[t * ne..(t + 1) * ne], k);
            let total: f32 = picked.iter().map(|p| p.1).sum();
            for (j, &(e, w)) in picked.iter().enumerate() {
                s.expert_hits[li * ne + e] += 1;
                m.weight[t * k + j] = if c.expert_norm { w / total } else { w };
                m.by_expert[e].push((t * k + j) as u32);
            }
        }
        for e in 0..ne {
            let cnt = m.by_expert[e].len();
            if cnt == 0 {
                continue;
            }
            for (i, &slot) in m.by_expert[e].iter().enumerate() {
                let t = slot as usize / k;
                m.acts[i].set(&xb[t * d..(t + 1) * d]);
            }
            ops::matmat(pool, &gate[e], &mut m.acts[..cnt], &mut m.hb, ef);
            ops::matmat(pool, &up[e], &mut m.acts[..cnt], &mut m.hb2, ef);
            for i in 0..cnt {
                ops::silu_mul(&mut m.hb[i * ef..(i + 1) * ef], &m.hb2[i * ef..(i + 1) * ef]);
                m.acts_ff[i].set(&m.hb[i * ef..(i + 1) * ef]);
            }
            ops::matmat(pool, &down[e], &mut m.acts_ff[..cnt], &mut m.down, d);
            for (i, &slot) in m.by_expert[e].iter().enumerate() {
                let slot = slot as usize;
                m.out[slot * d..(slot + 1) * d].copy_from_slice(&m.down[i * d..(i + 1) * d]);
            }
        }
        for t in 0..n {
            let acc = &mut s.moe_acc;
            acc.fill(0.0);
            for j in 0..k {
                let (w, o) = (m.weight[t * k + j], &m.out[(t * k + j) * d..(t * k + j + 1) * d]);
                for i in 0..d {
                    acc[i] += w * o[i];
                }
            }
            for i in 0..d {
                x[t * d + i] += acc[i];
            }
        }
    }

    /// The routed experts for `s.a_dim`; returns the weighted sum (in `s.moe_acc`).
    fn moe_ffn<'s>(&self, pool: &dyn Pool, s: &'s mut State, li: usize, l: &Layer<'_>) -> &'s [f32] {
        let c = &self.cfg;
        let Ffn::Moe { router, gate, up, down } = &l.ffn else { unreachable!() };
        ops::matvec(pool, router, &mut s.a_dim, &mut s.router);
        let picked = pick_experts(&mut s.router, c.experts_used);
        let total: f32 = picked.iter().map(|p| p.1).sum();
        s.moe_acc.fill(0.0);
        for &(e, w) in &picked {
            s.expert_hits[li * c.experts + e] += 1;
            let w = if c.expert_norm { w / total } else { w };
            self.swiglu(pool, s, &gate[e], &up[e], &down[e], c.expert_ff, None);
            for i in 0..c.dim {
                s.moe_acc[i] += w * s.xb[i];
            }
        }
        &s.moe_acc
    }

    /// `xb = down(silu(gate a) * up a)` with `a = s.a_dim`; `layer` is the dense
    /// layer whose mounted adapters apply (experts take none).
    fn swiglu(&self, pool: &dyn Pool, s: &mut State, gate: &Mat<'_>, up: &Mat<'_>, down: &Mat<'_>, ff: usize, layer: Option<usize>) {
        let li = layer.filter(|_| !s.lora.is_empty());
        ops::matvec(pool, gate, &mut s.a_dim, &mut s.hb[..ff]);
        ops::matvec(pool, up, &mut s.a_dim, &mut s.hb2[..ff]);
        if let Some(li) = li {
            lora::add(&s.lora, li, Target::Gate, &s.a_dim.f, &mut s.hb[..ff], &mut s.lora_z);
            lora::add(&s.lora, li, Target::Up, &s.a_dim.f, &mut s.hb2[..ff], &mut s.lora_z);
        }
        ops::silu_mul(&mut s.hb[..ff], &s.hb2[..ff]);
        s.a_ff.set(&s.hb[..ff]);
        ops::matvec(pool, down, &mut s.a_ff, &mut s.xb);
        if let Some(li) = li {
            lora::add(&s.lora, li, Target::Down, &s.a_ff.f, &mut s.xb, &mut s.lora_z);
        }
    }
}

/// Softmaxes router logits in place and picks the `k` heaviest experts, heaviest
/// first (ties: the lower index), as (expert, probability).
fn pick_experts(router: &mut [f32], k: usize) -> Vec<(usize, f32)> {
    ops::softmax(router);
    let mut picked: Vec<(usize, f32)> = Vec::with_capacity(k);
    for _ in 0..k {
        let (mut best, mut bw) = (0, f32::NEG_INFINITY);
        for (e, &w) in router.iter().enumerate() {
            if w > bw && !picked.iter().any(|p| p.0 == e) {
                best = e;
                bw = w;
            }
        }
        picked.push((best, bw));
    }
    picked
}

/// Buffers for one prompt pass's grouped experts (see [`Model::moe_rows`]).
struct MoeScratch {
    /// Router logits, then probabilities: [token][expert].
    logits: Vec<f32>,
    /// Each (token, slot)'s weight in its token's sum: [token][slot].
    weight: Vec<f32>,
    /// Per expert, the (token * k + slot) indices that picked it, in token order.
    by_expert: Vec<Vec<u32>>,
    /// One expert's batch: inputs, gate and up outputs, ff inputs, down outputs.
    acts: Vec<Act>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    acts_ff: Vec<Act>,
    down: Vec<f32>,
    /// Every (token, slot)'s expert output: [token][slot][dim].
    out: Vec<f32>,
}

impl MoeScratch {
    fn new(c: &Config, n: usize) -> Self {
        let (d, ne, k, ef) = (c.dim, c.experts, c.experts_used, c.expert_ff);
        MoeScratch {
            logits: vec![0.0; n * ne],
            weight: vec![0.0; n * k],
            by_expert: (0..ne).map(|_| Vec::with_capacity(n)).collect(),
            acts: (0..n).map(|_| Act::new(d)).collect(),
            hb: vec![0.0; n * ef],
            hb2: vec![0.0; n * ef],
            acts_ff: (0..n).map(|_| Act::new(ef)).collect(),
            down: vec![0.0; n * d],
            out: vec![0.0; n * k * d],
        }
    }
}
