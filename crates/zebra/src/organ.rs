// SPDX-License-Identifier: GPL-3.0-only
//! EGM organs: small energy models that run beside the LLM and settle its answers.
//!
//! An organ is an Equilibrium Graph Machine (EGM, see xirtus/soma `egm/`) trained on
//! one structured world. The LLM proposes an answer; the organ treats the parts the
//! LLM was unsure of as free variables, clamps everything that is known, and moves the
//! free variables downhill on its energy until the answer is consistent. A hard
//! verifier (the real rules) then says yes or no, so the organ can only make an answer
//! better or leave it marked as failed: it never turns a verified answer into a wrong
//! one.
//!
//! The first organ is `struct_layout`: C/Rust struct layout under `repr(C)`,
//! `repr(packed)` and `repr(packed(2))`. Its graph is a chain:
//!
//! - one STATE node per field boundary (R^d), a PAD node per field (8 logits: padding
//!   inserted before the field, 0..7) and TAIL (8) and ALIGN (4, log2 bytes) nodes;
//! - typed factors `FIELD<repr, type>` with ports (prev state, next state, pad) and
//!   `END<repr>` with ports (state, tail, align), weights shared by every instance.
//!
//! On a chain the energy minimum over the hidden states is reached exactly by one sweep
//! in port order, so a forward pass gives every node's prediction. The energy of an
//! observation (a layout) given field types is then the negative log-likelihood of the
//! observed paddings, tail and alignment under those predictions. Settling the unknown
//! field types is coordinate descent over that energy with random restarts, the method
//! measured in soma's `egm/inverse_bench.py` (round 4): 96.7% of 64-128 byte structs
//! with three hidden types recovered, against 28.5% for a model trained on the inverse.
//!
//! Two file formats hold the same organ:
//!
//! - `.egm.safetensors` (`StructOrgan::from_egm`): a plain safetensors file whose
//!   metadata carries the graph (node types, factor types and their ports, settling,
//!   verifier id, vocabulary). The tensors are the full-precision masters, so the
//!   file Zebra runs is the file soma's `egm/` trains, with no export step
//!   (soma `egm/egm/format.py`, contract draft `soma.egm/0.3`).
//! - GGUF (`general.architecture = "egm"`, `StructOrgan::from_gguf`), written by
//!   `scripts/egm/export_struct_organ.py`: the format of contract v0.2 organ crafts.
//!
//! `StructOrgan::from_bytes` picks by the file's first bytes.

use crate::gguf::Gguf;
use crate::json::Json;
use crate::ops::{exp, ln};
use crate::{Error, Result};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

const N_PAD: usize = 8;
const N_ALIGN: usize = 4;

/// The `struct_layout` organ, weights copied out of the GGUF file (about 0.5 MB).
pub struct StructOrgan {
    pub d: usize,
    pub type_names: Vec<String>,
    pub type_sizes: Vec<u64>,
    pub type_aligns: Vec<u64>,
    pub repr_names: Vec<String>,
    pub repr_caps: Vec<u64>,
    /// What the exporter measured on held-out structs (forward task, whole-struct exact).
    pub receipt: Vec<(String, f32)>,
    w: Vec<f32>,
    b: Vec<f32>,
    v: Vec<f32>,
    c: Vec<f32>,
    vt: Vec<f32>,
    ct: Vec<f32>,
    va: Vec<f32>,
    ca: Vec<f32>,
}

/// A struct's layout under the real rules (the verifier), or as observed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub offsets: Vec<u64>,
    pub pads: Vec<u64>,
    pub tail: u64,
    pub size: u64,
    pub align: u64,
}

/// What is known about the struct whose field types are being settled.
#[derive(Clone, Debug)]
pub enum Observed {
    /// Byte offset of every field, total size and alignment in bytes (e.g. from
    /// debug info, a hex dump or `offsetof`).
    Offsets { offsets: Vec<u64>, size: u64, align: u64 },
    /// Padding before every field, tail padding and alignment in bytes.
    Pads { pads: Vec<u64>, tail: u64, align: u64 },
}

/// A settle request.
#[derive(Clone, Debug)]
pub struct Settle {
    pub repr: usize,
    pub observed: Observed,
    /// One entry per field: `Some(type)` is known and clamped, `None` is free.
    pub fields: Vec<Option<usize>>,
    /// The LLM's guess for every field (used for the first restart and as a tie-break).
    /// Entries for clamped fields are ignored.
    pub proposal: Option<Vec<usize>>,
    /// Extra energy per free field that differs from the proposal (0 = tie-break only).
    pub prior: f32,
    pub restarts: usize,
    pub rounds: usize,
    pub seed: u64,
}

/// A settle result.
#[derive(Clone, Debug)]
pub struct Settled {
    pub types: Vec<usize>,
    pub energy: f32,
    /// The answer reproduces the observed layout exactly under the real rules.
    pub verified: bool,
    /// The proposal, completed with its own free entries, already verified.
    pub proposal_verified: Option<bool>,
    /// Free fields whose type differs from the proposal.
    pub changed: Vec<usize>,
    /// Forward sweeps spent.
    pub sweeps: usize,
}

fn tanh(x: f32) -> f32 {
    if x > 9.0 {
        return 1.0;
    }
    if x < -9.0 {
        return -1.0;
    }
    let e = exp(2.0 * x);
    (e - 1.0) / (e + 1.0)
}

fn log_softmax_at(z: &[f32], k: usize) -> f32 {
    let m = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let s: f32 = z.iter().map(|v| exp(v - m)).sum();
    z[k] - m - ln(s as f64) as f32
}

fn argmax(z: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..z.len() {
        if z[i] > z[best] {
            best = i;
        }
    }
    best
}

/// out = M x + bias, M row-major [rows, cols].
fn affine(m: &[f32], x: &[f32], bias: &[f32], out: &mut [f32]) {
    let cols = x.len();
    for (r, o) in out.iter_mut().enumerate() {
        let row = &m[r * cols..(r + 1) * cols];
        let mut s = bias[r];
        for j in 0..cols {
            s += row[j] * x[j];
        }
        *o = s;
    }
}

/// Small deterministic generator for restarts (xorshift64*).
struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % n
    }
}

/// The organ's per-node predictions for one struct.
pub struct Logits {
    pub pads: Vec<[f32; N_PAD]>,
    pub tail: [f32; N_PAD],
    pub align: [f32; N_ALIGN],
}

impl StructOrgan {
    pub fn from_gguf(g: &Gguf<'_>) -> Result<StructOrgan> {
        let key = |k: &str| Error::Key(k.to_string());
        if g.get("general.architecture").and_then(|v| v.as_str()) != Some("egm") {
            return Err(Error::Format("not an EGM organ (general.architecture != egm)"));
        }
        if g.get("egm.task").and_then(|v| v.as_str()) != Some("struct_layout") {
            return Err(key("egm.task = struct_layout"));
        }
        let d = g.get("egm.d").and_then(|v| v.as_u64()).ok_or_else(|| key("egm.d"))? as usize;
        let strs = |k: &str| -> Result<Vec<String>> {
            Ok(g.get(k).and_then(|v| v.as_array()).ok_or_else(|| key(k))?.strings().map(|s| s.to_string()).collect())
        };
        let ints = |k: &str| -> Result<Vec<u64>> { Ok(g.get(k).and_then(|v| v.as_array()).ok_or_else(|| key(k))?.u64s().collect()) };
        let type_names = strs("egm.type_names")?;
        let repr_names = strs("egm.repr_names")?;
        let (nt, nr) = (type_names.len(), repr_names.len());
        let f32s = |name: &str, n: usize| -> Result<Vec<f32>> {
            let t = g.tensor(name).ok_or_else(|| Error::Tensor(name.to_string()))?;
            if t.ty != crate::quant::GgmlType::F32 || t.elements() != n as u64 {
                return Err(Error::Tensor(format!("{name}: want {n} f32")));
            }
            Ok(g.data(t).chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
        };
        let nf = nr * nt;
        let receipt = g
            .kv
            .iter()
            .filter(|(k, _)| k.starts_with("egm.receipt."))
            .filter_map(|(k, v)| Some((k["egm.receipt.".len()..].to_string(), v.as_f32()?)))
            .collect();
        Ok(StructOrgan {
            d,
            type_sizes: ints("egm.type_sizes")?,
            type_aligns: ints("egm.type_aligns")?,
            repr_caps: ints("egm.repr_align_caps")?,
            type_names,
            repr_names,
            receipt,
            w: f32s("W", nf * d * d)?,
            b: f32s("b", nf * d)?,
            v: f32s("V", nf * N_PAD * d)?,
            c: f32s("c", nf * N_PAD)?,
            vt: f32s("Vt", nr * N_PAD * d)?,
            ct: f32s("ct", nr * N_PAD)?,
            va: f32s("Va", nr * N_ALIGN * d)?,
            ca: f32s("ca", nr * N_ALIGN)?,
        })
    }

    /// GGUF or `.egm.safetensors`, by the first bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<StructOrgan> {
        if bytes.starts_with(b"GGUF") {
            StructOrgan::from_gguf(&Gguf::parse(bytes)?)
        } else {
            StructOrgan::from_egm(bytes)
        }
    }

    /// An `.egm.safetensors` file (`soma.egm/0.3`, a draft version of the Soma contract). The graph in the metadata
    /// must describe the struct-layout chain this runtime implements, and every
    /// tensor must have the shape its factor type's ports say: a file whose graph
    /// and tensors disagree is refused, not guessed at.
    pub fn from_egm(bytes: &[u8]) -> Result<StructOrgan> {
        let file = crate::safetensors::parse(bytes).map_err(|_| Error::Format("neither GGUF nor safetensors"))?;
        let key = |k: &str| Error::Key(k.to_string());
        let graph = file.meta("egm").ok_or_else(|| key("__metadata__.egm"))?;
        let graph = Json::parse(graph).map_err(|_| key("__metadata__.egm (not JSON)"))?;
        let text = |j: &Json, k: &str| -> Result<String> { Ok(j.get(k).and_then(|v| v.str()).ok_or_else(|| key(k))?.to_string()) };
        // "soma.egm/0.3" is the contract's draft version (soma CONTRACT.md, "v0.3 draft");
        // files written before the graph had a contract schema say "0.3-draft".
        if !["soma.egm/0.3", "soma.egm/0.3-draft"].contains(&text(&graph, "schema")?.as_str()) {
            return Err(key("schema = soma.egm/0.3"));
        }
        if text(&graph, "task")? != "struct_layout" || text(&graph, "topology")? != "chain" {
            return Err(key("task = struct_layout, topology = chain"));
        }
        let list = |j: &Json, k: &str| -> Result<Vec<Json>> { Ok(j.get(k).and_then(|v| v.arr()).ok_or_else(|| key(k))?.to_vec()) };
        let uint = |j: &Json, k: &str| -> Result<usize> {
            match j.get(k).and_then(|v| v.num()) {
                Some(n) if n >= 0.0 && n < 1e9 && (n as usize) as f64 == n => Ok(n as usize),
                _ => Err(key(k)),
            }
        };
        // node types: name -> dimension
        let mut dims: Vec<(String, usize)> = Vec::new();
        for n in list(&graph, "nodes")? {
            dims.push((text(&n, "type")?, uint(&n, "dim")?));
        }
        let dim = |name: &str| -> Result<usize> { dims.iter().find(|(n, _)| n == name).map(|(_, d)| *d).ok_or_else(|| key(name)) };
        let d = dim("STATE")?;
        if dim("PAD")? != N_PAD || dim("TAIL")? != N_PAD || dim("ALIGN")? != N_ALIGN || d == 0 {
            return Err(key("nodes: PAD 8, TAIL 8, ALIGN 4"));
        }
        let vocab = graph.get("vocab").ok_or_else(|| key("vocab"))?;
        let (ft, rp) = (vocab.get("field_type").ok_or_else(|| key("vocab.field_type"))?, vocab.get("repr").ok_or_else(|| key("vocab.repr"))?);
        let strs = |j: &Json, k: &str| -> Result<Vec<String>> { list(j, k)?.iter().map(|v| v.str().map(|s| s.to_string()).ok_or_else(|| key(k))).collect() };
        let ints = |j: &Json, k: &str| -> Result<Vec<u64>> {
            list(j, k)?.iter().map(|v| v.num().filter(|n| *n >= 1.0 && *n < 1e9 && (*n as u64) as f64 == *n).map(|n| n as u64).ok_or_else(|| key(k))).collect()
        };
        let (type_names, type_sizes, type_aligns) = (strs(ft, "names")?, ints(ft, "sizes")?, ints(ft, "aligns")?);
        let (repr_names, repr_caps) = (strs(rp, "names")?, ints(rp, "align_caps")?);
        let (nt, nr) = (type_names.len(), repr_names.len());
        if nt == 0 || nr == 0 || type_sizes.len() != nt || type_aligns.len() != nt || repr_caps.len() != nr {
            return Err(key("vocab: one size and alignment per type, one cap per repr"));
        }
        // factor types: (type, instance count, ports after the first as (node, weight, bias))
        let want: [(&str, usize, [(&str, &str, &str); 2]); 2] = [
            ("FIELD", nr * nt, [("STATE", "W", "b"), ("PAD", "V", "c")]),
            ("END", nr, [("TAIL", "Vt", "ct"), ("ALIGN", "Va", "ca")]),
        ];
        let factors = list(&graph, "factors")?;
        let mut got: Vec<Vec<f32>> = Vec::new();
        for (ty, count, ports) in want {
            let f = factors.iter().find(|f| f.get("type").and_then(|v| v.str()) == Some(ty)).ok_or_else(|| key(ty))?;
            if uint(f, "count")? != count || text(f, "energy")? != "pc_affine" {
                return Err(Error::Key(format!("factor {ty}: count {count}, energy pc_affine")));
            }
            let fp = list(f, "ports")?;
            if fp.len() != 3 || text(&fp[0], "node")? != "STATE" {
                return Err(Error::Key(format!("factor {ty}: three ports, the first a STATE")));
            }
            for (port, (node, w, b)) in fp[1..].iter().zip(ports) {
                if text(port, "node")? != node || text(port, "weight")? != w || text(port, "bias")? != b {
                    return Err(Error::Key(format!("factor {ty}: port {node} reads {w}, {b}")));
                }
                let out = dim(node)?;
                for (name, shape) in [(w, vec![count, out, d]), (b, vec![count, out])] {
                    let t = file.tensor(name).ok_or_else(|| Error::Tensor(name.to_string()))?;
                    if t.shape != shape || t.dtype != "F32" {
                        return Err(Error::Tensor(format!("{name}: want F32 {shape:?}")));
                    }
                    got.push(t.f32s().map_err(Error::Tensor)?);
                }
            }
        }
        let receipt = match graph.get("receipt") {
            Some(Json::Obj(kv)) => kv.iter().filter_map(|(k, v)| Some((k.clone(), v.num()? as f32))).collect(),
            _ => Vec::new(),
        };
        let mut t = got.into_iter();
        let mut next = || t.next().unwrap();
        Ok(StructOrgan {
            d,
            type_names,
            type_sizes,
            type_aligns,
            repr_names,
            repr_caps,
            receipt,
            w: next(),
            b: next(),
            v: next(),
            c: next(),
            vt: next(),
            ct: next(),
            va: next(),
            ca: next(),
        })
    }

    pub fn n_types(&self) -> usize {
        self.type_names.len()
    }

    /// Type id by name (`u32`, `[u8;3]`, ...), spaces ignored.
    pub fn type_id(&self, name: &str) -> Option<usize> {
        let n: String = name.chars().filter(|c| !c.is_whitespace()).collect();
        self.type_names.iter().position(|t| *t == n)
    }

    pub fn repr_id(&self, name: &str) -> Option<usize> {
        let n: String = name.chars().filter(|c| !c.is_whitespace()).collect();
        let n = n.trim_start_matches("repr(").trim_end_matches(')');
        self.repr_names.iter().position(|r| r == n || (r == "packed(2)" && n == "packed(2"))
    }

    /// The verifier: the real layout rules.
    pub fn layout(&self, types: &[usize], repr: usize) -> Layout {
        let cap = self.repr_caps[repr];
        let (mut off, mut max_a) = (0u64, 1u64);
        let (mut offsets, mut pads) = (Vec::new(), Vec::new());
        for &t in types {
            let a = self.type_aligns[t].min(cap);
            let pad = (a - off % a) % a;
            pads.push(pad);
            offsets.push(off + pad);
            off += pad + self.type_sizes[t];
            max_a = max_a.max(a);
        }
        let tail = (max_a - off % max_a) % max_a;
        Layout { offsets, pads, tail, size: off + tail, align: max_a }
    }

    /// One sweep in port order: the exact energy minimum over the hidden states.
    pub fn forward(&self, types: &[usize], repr: usize) -> Logits {
        let (d, nt) = (self.d, self.n_types());
        let mut h = vec![0.0f32; d];
        let mut r = vec![0.0f32; d];
        let mut pads = Vec::with_capacity(types.len());
        for &t in types {
            let f = repr * nt + t;
            for j in 0..d {
                r[j] = tanh(h[j]);
            }
            let mut y = [0.0f32; N_PAD];
            affine(&self.v[f * N_PAD * d..(f + 1) * N_PAD * d], &r, &self.c[f * N_PAD..(f + 1) * N_PAD], &mut y);
            pads.push(y);
            affine(&self.w[f * d * d..(f + 1) * d * d], &r, &self.b[f * d..(f + 1) * d], &mut h);
        }
        for j in 0..d {
            r[j] = tanh(h[j]);
        }
        let mut tail = [0.0f32; N_PAD];
        let mut align = [0.0f32; N_ALIGN];
        affine(&self.vt[repr * N_PAD * d..(repr + 1) * N_PAD * d], &r, &self.ct[repr * N_PAD..(repr + 1) * N_PAD], &mut tail);
        affine(&self.va[repr * N_ALIGN * d..(repr + 1) * N_ALIGN * d], &r, &self.ca[repr * N_ALIGN..(repr + 1) * N_ALIGN], &mut align);
        Logits { pads, tail, align }
    }

    /// The organ's own layout guess (argmax of every node), for comparison with the rules.
    pub fn predict(&self, types: &[usize], repr: usize) -> Layout {
        let l = self.forward(types, repr);
        let pads: Vec<u64> = l.pads.iter().map(|p| argmax(p) as u64).collect();
        let tail = argmax(&l.tail) as u64;
        let align = 1u64 << argmax(&l.align);
        let mut off = 0;
        let mut offsets = Vec::new();
        for (&t, &p) in types.iter().zip(&pads) {
            offsets.push(off + p);
            off += p + self.type_sizes[t];
        }
        Layout { offsets, pads, tail, size: off + tail, align }
    }

    /// Observed paddings for these candidate types, or None if the candidate cannot
    /// produce the observation at all (negative or out-of-range padding).
    fn observed_pads(&self, types: &[usize], obs: &Observed) -> Option<(Vec<u64>, u64, u64)> {
        match obs {
            Observed::Pads { pads, tail, align } => Some((pads.clone(), *tail, *align)),
            Observed::Offsets { offsets, size, align } => {
                let mut end = 0u64;
                let mut pads = Vec::with_capacity(types.len());
                for (&t, &o) in types.iter().zip(offsets) {
                    if o < end || o - end >= N_PAD as u64 {
                        return None;
                    }
                    pads.push(o - end);
                    end = o + self.type_sizes[t];
                }
                if *size < end || size - end >= N_PAD as u64 {
                    return None;
                }
                Some((pads, size - end, *align))
            }
        }
    }

    /// Energy of the observation given these field types: the negative log-likelihood
    /// of the observed paddings, tail and alignment under the organ's sweep.
    /// Infinite when the types cannot produce the observation.
    pub fn energy(&self, types: &[usize], repr: usize, obs: &Observed) -> f32 {
        let Some((pads, tail, align)) = self.observed_pads(types, obs) else { return f32::INFINITY };
        if !align.is_power_of_two() || align.trailing_zeros() as usize >= N_ALIGN {
            return f32::INFINITY;
        }
        let l = self.forward(types, repr);
        let mut e = 0.0;
        for (z, &p) in l.pads.iter().zip(&pads) {
            e -= log_softmax_at(z, p as usize);
        }
        e - log_softmax_at(&l.tail, tail as usize) - log_softmax_at(&l.align, align.trailing_zeros() as usize)
    }

    /// Does `types` reproduce the observation exactly under the real rules?
    pub fn verify(&self, types: &[usize], repr: usize, obs: &Observed) -> bool {
        let l = self.layout(types, repr);
        match obs {
            Observed::Offsets { offsets, size, align } => l.offsets == *offsets && l.size == *size && l.align == *align,
            Observed::Pads { pads, tail, align } => l.pads == *pads && l.tail == *tail && l.align == *align,
        }
    }

    fn n_fields(obs: &Observed) -> usize {
        match obs {
            Observed::Offsets { offsets, .. } => offsets.len(),
            Observed::Pads { pads, .. } => pads.len(),
        }
    }

    /// Settle the free field types: coordinate descent on the energy, best restart wins.
    /// Restart 0 starts from the proposal when there is one.
    pub fn settle(&self, s: &Settle) -> core::result::Result<Settled, String> {
        let n = Self::n_fields(&s.observed);
        if s.fields.len() != n {
            return Err(format!("{} fields but {} observed positions", s.fields.len(), n));
        }
        if s.repr >= self.repr_names.len() {
            return Err("unknown repr".into());
        }
        let nt = self.n_types();
        if s.fields.iter().flatten().any(|&t| t >= nt) {
            return Err("unknown field type".into());
        }
        if let Some(p) = &s.proposal {
            if p.len() != n || p.iter().any(|&t| t >= nt) {
                return Err("proposal must name a known type for every field".into());
            }
        }
        let free: Vec<usize> = (0..n).filter(|&i| s.fields[i].is_none()).collect();
        let base: Vec<usize> = s.fields.iter().map(|f| f.unwrap_or(0)).collect();
        let prop: Option<Vec<usize>> = s.proposal.as_ref().map(|p| (0..n).map(|i| s.fields[i].unwrap_or(p[i])).collect());
        let mut sweeps = 0usize;
        let mut score = |x: &[usize]| -> f32 {
            sweeps += 1;
            let mut e = self.energy(x, s.repr, &s.observed);
            if let Some(p) = &prop {
                e += s.prior * free.iter().filter(|&&i| x[i] != p[i]).count() as f32;
            }
            e
        };
        let mut rng = Rng(s.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut best: Option<(f32, Vec<usize>)> = None;
        for restart in 0..s.restarts.max(1) {
            let mut x = base.clone();
            match (&prop, restart) {
                (Some(p), 0) => x.clone_from(p),
                _ => {
                    for &i in &free {
                        x[i] = rng.below(nt);
                    }
                }
            }
            let mut e = score(&x);
            for _ in 0..s.rounds.max(1) {
                let mut changed = false;
                for &i in &free {
                    let keep = x[i];
                    let (mut bt, mut be) = (keep, e);
                    for t in 0..nt {
                        if t == keep {
                            continue;
                        }
                        x[i] = t;
                        let et = score(&x);
                        // Strictly lower only, so ties keep the current (proposal) value.
                        if et < be {
                            (bt, be) = (t, et);
                        }
                    }
                    x[i] = bt;
                    if bt != keep {
                        changed = true;
                        e = be;
                    }
                }
                if !changed {
                    break;
                }
            }
            if best.as_ref().map_or(true, |(be, _)| e < *be) {
                best = Some((e, x));
            }
        }
        let (energy, types) = best.unwrap();
        let changed = prop.as_ref().map(|p| free.iter().copied().filter(|&i| types[i] != p[i]).collect()).unwrap_or_default();
        Ok(Settled {
            verified: self.verify(&types, s.repr, &s.observed),
            proposal_verified: prop.as_ref().map(|p| self.verify(p, s.repr, &s.observed)),
            types,
            energy,
            changed,
            sweeps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tanh_matches_reference_points() {
        for (x, want) in [(0.0f32, 0.0f32), (0.5, 0.462_117_16), (-1.0, -0.761_594_2), (3.0, 0.995_054_75), (20.0, 1.0)] {
            assert!((tanh(x) - want).abs() < 1e-6, "tanh({x})");
        }
    }

    #[test]
    fn log_softmax_is_normalised() {
        let z = [0.3f32, -1.0, 2.0, 0.0];
        let s: f32 = (0..4).map(|k| exp(log_softmax_at(&z, k))).sum();
        assert!((s - 1.0).abs() < 1e-5);
    }
}
