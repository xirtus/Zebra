// SPDX-License-Identifier: GPL-3.0-only
//! LoRA adapters, kept apart from the weights ("unfused").
//!
//! An adapter gives some of a model's matrices a low-rank correction:
//! `y = W x + scale * B (A x)`, with `A` of `rank x in` and `B` of `out x rank`.
//! Zebra never writes the correction into `W`: the quantised weights stay as they
//! are in the file (mapped once, shared by every conversation), and the side path
//! is computed in f32 next to them. So adapters mount and unmount at once, several
//! can be mounted together, and two conversations on one model can use different
//! ones.
//!
//! [`Adapter::from_mlx`] reads what mlx-lm's LoRA training writes
//! (`adapters.safetensors` and `adapter_config.json`).
//!
//! A [`crate::model::State`] that runs on a device hands its adapters to the
//! device ([`crate::model::Accel::mount`]), which computes the same side path next
//! to its own products.

use crate::json::Json;
use crate::model::{Ffn, Model};
use crate::ops::{self, Pool, RopeKind};
use crate::quant::Act;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

/// The matrices of a layer an adapter may correct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Q = 0,
    K = 1,
    V = 2,
    O = 3,
    Gate = 4,
    Up = 5,
    Down = 6,
}

const TARGETS: usize = 7;

impl Target {
    /// Every target, in the order of their numbers.
    pub const ALL: [Target; TARGETS] = [Target::Q, Target::K, Target::V, Target::O, Target::Gate, Target::Up, Target::Down];
}

/// One matrix's correction.
pub struct Delta {
    pub rank: usize,
    /// Input width (the matrix's columns).
    pub cols: usize,
    /// Output width (the matrix's rows).
    pub rows: usize,
    /// `rank` rows of `cols`.
    a: Vec<f32>,
    /// `rows` rows of `rank`.
    b: Vec<f32>,
}

impl Delta {
    /// `a` is `rank x cols`, `b` is `rows x rank`, both row by row.
    pub fn new(rank: usize, cols: usize, rows: usize, a: Vec<f32>, b: Vec<f32>) -> Delta {
        assert!(a.len() == rank * cols && b.len() == rows * rank, "LoRA factor sizes");
        Delta { rank, cols, rows, a, b }
    }

    /// `A`: `rank` rows of `cols`.
    pub fn a(&self) -> &[f32] {
        &self.a
    }

    /// `B`: `rows` rows of `rank`.
    pub fn b(&self) -> &[f32] {
        &self.b
    }

    /// `out += scale * B (A x)`; `z` is scratch.
    pub fn add(&self, scale: f32, x: &[f32], out: &mut [f32], z: &mut Vec<f32>) {
        z.clear();
        z.extend(self.a.chunks_exact(self.cols).map(|a| scale * ops::dot(a, &x[..self.cols])));
        for (o, b) in out[..self.rows].iter_mut().zip(self.b.chunks_exact(self.rank)) {
            *o += ops::dot(b, z);
        }
    }
}

/// A whole adapter: for every layer, the corrections it holds.
pub struct Adapter {
    /// The name requests mount it by (Soma passes a craft's hash).
    pub id: String,
    /// The scale its training used; a mount multiplies it by its own.
    pub scale: f32,
    layers: Vec<[Option<Delta>; TARGETS]>,
}

impl Adapter {
    /// An adapter with no corrections yet, for a model of `layers` layers.
    pub fn empty(id: &str, scale: f32, layers: usize) -> Adapter {
        Adapter { id: id.into(), scale, layers: (0..layers).map(|_| Default::default()).collect() }
    }

    pub fn set(&mut self, layer: usize, target: Target, delta: Delta) {
        self.layers[layer][target as usize] = Some(delta);
    }

    pub fn get(&self, layer: usize, target: Target) -> Option<&Delta> {
        self.layers.get(layer).and_then(|l| l[target as usize].as_ref())
    }

    /// Layers the adapter was made for.
    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    /// Matrices corrected.
    pub fn deltas(&self) -> usize {
        self.layers.iter().map(|l| l.iter().flatten().count()).sum()
    }

    /// Bytes of factors held.
    pub fn bytes(&self) -> usize {
        self.layers.iter().flat_map(|l| l.iter().flatten()).map(|d| (d.a.len() + d.b.len()) * 4).sum()
    }

    /// Reads an mlx-lm LoRA adapter for `model`: `weights` is the bytes of
    /// `adapters.safetensors`, `config` the text of `adapter_config.json` (its
    /// `lora_parameters.scale`; mlx-lm's default of 20 when absent).
    ///
    /// Every tensor must be a `lora_a` (`in x rank`) or `lora_b` (`rank x out`) of
    /// an attention or feed-forward projection of a layer the model has, with the
    /// model's widths; anything else (DoRA magnitudes, embeddings, the output
    /// layer, MoE experts) is refused, not skipped, so an adapter either runs
    /// whole or not at all.
    ///
    /// Checkpoints rotate the two halves of each head's query and key; a GGUF
    /// `llama` file has those rows rearranged so that neighbours rotate. The
    /// adapter's query and key rows are rearranged the same way for such a model.
    pub fn from_mlx(id: &str, weights: &[u8], config: Option<&str>, model: &Model<'_>) -> Result<Adapter, String> {
        let mut scale = 20.0f32;
        if let Some(text) = config {
            let c = Json::parse(text).map_err(|e| format!("adapter_config.json: {e}"))?;
            if let Some(kind) = c.get("fine_tune_type").and_then(|v| v.str()) {
                if kind != "lora" {
                    return Err(format!("fine_tune_type {kind}: only lora adapters are supported"));
                }
            }
            if let Some(s) = c.get("lora_parameters").and_then(|p| p.get("scale")).and_then(|v| v.num()) {
                scale = s as f32;
            }
        }
        let tensors = safetensors(weights)?;
        let cfg = &model.cfg;
        let mut ad = Adapter::empty(id, scale, cfg.layers);
        // (layer, target) -> its two factors as they come.
        let mut halves: Vec<(usize, Target, Option<&Tensor<'_>>, Option<&Tensor<'_>>)> = Vec::new();
        for t in &tensors {
            let (module, is_a) = match (t.name.strip_suffix(".lora_a"), t.name.strip_suffix(".lora_b")) {
                (Some(m), _) => (m, true),
                (_, Some(m)) => (m, false),
                _ => return Err(format!("{}: not a LoRA factor (only lora_a and lora_b are supported)", t.name)),
            };
            let (layer, target) = place(module).ok_or_else(|| format!("{}: not a projection of a layer", t.name))?;
            if layer >= cfg.layers {
                return Err(format!("{}: the model has {} layers", t.name, cfg.layers));
            }
            let at = match halves.iter().position(|h| h.0 == layer && h.1 == target) {
                Some(i) => i,
                None => {
                    halves.push((layer, target, None, None));
                    halves.len() - 1
                }
            };
            if is_a { halves[at].2 = Some(t) } else { halves[at].3 = Some(t) }
        }
        if halves.is_empty() {
            return Err("no LoRA factors in the file".into());
        }
        for (layer, target, a, b) in halves {
            let name = || format!("layer {layer} {target:?}");
            let (Some(a), Some(b)) = (a, b) else { return Err(format!("{}: lora_a or lora_b is missing", name())) };
            let l = &model.layers[layer];
            let w = match (target, &l.ffn) {
                (Target::Q, _) => &l.wq,
                (Target::K, _) => &l.wk,
                (Target::V, _) => &l.wv,
                (Target::O, _) => &l.wo,
                (Target::Gate, Ffn::Dense { gate, .. }) => gate,
                (Target::Up, Ffn::Dense { up, .. }) => up,
                (Target::Down, Ffn::Dense { down, .. }) => down,
                (_, Ffn::Moe { .. }) => return Err(format!("{}: adapters on MoE experts are not supported", name())),
            };
            if a.shape.len() != 2 || b.shape.len() != 2 || a.shape[1] != b.shape[0] || a.shape[1] == 0 {
                return Err(format!("{}: shapes {:?} and {:?} are not in x rank and rank x out", name(), a.shape, b.shape));
            }
            let (cols, rank, rows) = (a.shape[0], a.shape[1], b.shape[1]);
            if cols != w.cols || rows != w.rows {
                return Err(format!("{}: adapter is {rows} x {cols}, the model's matrix is {} x {}", name(), w.rows, w.cols));
            }
            let (af, bf) = (a.f32s()?, b.f32s()?);
            // To row-major rank x in and out x rank.
            let mut ra = vec![0f32; rank * cols];
            for c in 0..cols {
                for r in 0..rank {
                    ra[r * cols + c] = af[c * rank + r];
                }
            }
            let mut rb = vec![0f32; rows * rank];
            let pairs = matches!(target, Target::Q | Target::K) && cfg.rope == RopeKind::Normal;
            if pairs && cfg.rope_dim != cfg.head_dim {
                return Err(format!("{}: this model rotates only part of each head; adapters on its queries and keys are not supported", name()));
            }
            let (hd, half) = (cfg.head_dim, cfg.head_dim / 2);
            for o in 0..rows {
                // Where the checkpoint keeps the row this model has at `o`.
                let from = if pairs { o - o % hd + (o % hd % 2) * half + o % hd / 2 } else { o };
                for r in 0..rank {
                    rb[o * rank + r] = bf[r * rows + from];
                }
            }
            ad.set(layer, target, Delta::new(rank, cols, rows, ra, rb));
        }
        Ok(ad)
    }
}

/// An adapter in use, at some strength.
#[derive(Clone)]
pub struct Mount {
    pub adapter: Arc<Adapter>,
    /// Multiplies the adapter's own scale (1 = as trained).
    pub scale: f32,
}

/// Whether two sets of mounts compute the same thing.
pub fn same(a: &[Mount], b: &[Mount]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| Arc::ptr_eq(&x.adapter, &y.adapter) && x.scale == y.scale)
}

/// Adds every mounted correction of (`layer`, `target`) for input `x` to `out`.
pub(crate) fn add(set: &[Mount], layer: usize, target: Target, x: &[f32], out: &mut [f32], z: &mut Vec<f32>) {
    for m in set {
        if let Some(d) = m.adapter.get(layer, target) {
            d.add(m.adapter.scale * m.scale, x, out, z);
        }
    }
}

#[derive(Clone, Copy)]
struct P(*mut f32);
unsafe impl Send for P {}
unsafe impl Sync for P {}

/// [`add`] for a chunk of tokens: `acts[t]` in, row `t` of `outs` (`stride` wide) out.
pub(crate) fn add_rows(pool: &dyn Pool, set: &[Mount], layer: usize, target: Target, acts: &[Act], outs: &mut [f32], stride: usize) {
    if !set.iter().any(|m| m.adapter.get(layer, target).is_some()) {
        return;
    }
    let op = P(outs.as_mut_ptr());
    let f = |t: usize| {
        let op = &op;
        // SAFETY: row `t` of `outs` belongs to task `t`.
        let o = unsafe { core::slice::from_raw_parts_mut(op.0.add(t * stride), stride) };
        add(set, layer, target, &acts[t].f, o, &mut Vec::new());
    };
    if pool.threads() > 1 && acts.len() > 1 { pool.for_each(acts.len(), &f) } else { (0..acts.len()).for_each(f) }
}

/// `…layers.N.self_attn.q_proj` and the like: the layer and the matrix.
fn place(module: &str) -> Option<(usize, Target)> {
    let rest = &module[module.rfind("layers.")? + 7..];
    let (n, rest) = rest.split_once('.')?;
    let target = match rest {
        "self_attn.q_proj" => Target::Q,
        "self_attn.k_proj" => Target::K,
        "self_attn.v_proj" => Target::V,
        "self_attn.o_proj" => Target::O,
        "mlp.gate_proj" => Target::Gate,
        "mlp.up_proj" => Target::Up,
        "mlp.down_proj" => Target::Down,
        _ => return None,
    };
    Some((n.parse().ok()?, target))
}

struct Tensor<'a> {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    data: &'a [u8],
}

impl Tensor<'_> {
    fn f32s(&self) -> Result<Vec<f32>, String> {
        let n: usize = self.shape.iter().product();
        let width = match self.dtype.as_str() {
            "F32" => 4,
            "F16" | "BF16" => 2,
            other => return Err(format!("{}: dtype {other} is not supported (F32, F16, BF16)", self.name)),
        };
        if self.data.len() != n * width {
            return Err(format!("{}: {} bytes for shape {:?}", self.name, self.data.len(), self.shape));
        }
        Ok(match self.dtype.as_str() {
            "F32" => self.data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            "F16" => self.data.chunks_exact(2).map(|b| crate::f16::f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
            _ => self.data.chunks_exact(2).map(|b| crate::f16::bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
        })
    }
}

/// The tensors of a safetensors file: an 8-byte header length, a JSON header of
/// `name: {dtype, shape, data_offsets}`, then the data.
fn safetensors(bytes: &[u8]) -> Result<Vec<Tensor<'_>>, String> {
    let bad = || String::from("not a safetensors file");
    let len = u64::from_le_bytes(bytes.get(..8).ok_or_else(bad)?.try_into().unwrap()) as usize;
    let head = bytes.get(8..8usize.checked_add(len).ok_or_else(bad)?).ok_or_else(bad)?;
    let data = &bytes[8 + len..];
    let head = Json::parse(core::str::from_utf8(head).map_err(|_| bad())?).map_err(|_| bad())?;
    let Json::Obj(entries) = head else { return Err(bad()) };
    let mut out = Vec::new();
    for (name, t) in &entries {
        if name == "__metadata__" {
            continue;
        }
        let dtype = t.get("dtype").and_then(|v| v.str()).ok_or_else(bad)?;
        let shape: Vec<usize> = t.get("shape").and_then(|v| v.arr()).ok_or_else(bad)?.iter().map(|v| v.num().unwrap_or(0.0) as usize).collect();
        let off = t.get("data_offsets").and_then(|v| v.arr()).ok_or_else(bad)?;
        let (s, e) = (off.first().and_then(|v| v.num()).ok_or_else(bad)? as usize, off.get(1).and_then(|v| v.num()).ok_or_else(bad)? as usize);
        let d = data.get(s..e).ok_or_else(|| format!("{name}: data runs past the end of the file"))?;
        out.push(Tensor { name: name.to_string(), dtype: dtype.into(), shape, data: d });
    }
    Ok(out)
}
