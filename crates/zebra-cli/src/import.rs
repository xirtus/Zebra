// SPDX-License-Identifier: GPL-3.0-only
//! `zebra import DIR OUT.gguf`: turns an MLX model folder (config.json,
//! tokenizer.json, *.safetensors, as mlx-lm writes them and mlx-community publishes
//! them) into a GGUF that Zebra runs.
//!
//! Nothing is requantised. MLX's 4-bit weights (a `uint32` array of nibbles plus a
//! scale and a bias per 64 weights) become [`GgmlType::A4_64`] blocks, which hold the
//! same numbers in the same 4.5 bits a weight, so the model computes what it
//! computes in MLX. Every other affine layout MLX writes (2, 3, 4, 5, 6 or 8 bits in
//! groups of 32, 64 or 128, with half, bfloat or float scales) becomes a
//! [`GgmlType::Affine`] block of the same bits, and each matrix is read on its own,
//! so a folder may mix widths layer by layer (Fnords' mixed-bit models) and keep
//! some layers in float. Llama-family and Qwen 3 (dense) models.

use std::collections::BTreeMap;
use std::io::{self, Write};
use zebra::f16::f16_to_f32;
use zebra::json::Json;
use zebra::quant::{Affine, Head, A4_64_ID};

type Res<T> = Result<T, String>;

/// One array in a safetensors file.
struct Entry {
    file: usize,
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

struct Tensors {
    files: Vec<crate::blob::Blob>,
    by_name: BTreeMap<String, Entry>,
}

impl Tensors {
    fn open(dir: &std::path::Path) -> Res<Tensors> {
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(format!("{}: no .safetensors files", dir.display()));
        }
        let (mut files, mut by_name) = (Vec::new(), BTreeMap::new());
        for (fi, p) in paths.iter().enumerate() {
            let blob = crate::blob::Blob::open(&p.to_string_lossy()).map_err(|e| format!("{}: {e}", p.display()))?;
            let bad = || format!("{}: not a safetensors file", p.display());
            if blob.len() < 8 {
                return Err(bad());
            }
            let n = u64::from_le_bytes(blob[..8].try_into().unwrap()) as usize;
            let head = blob.get(8..8 + n).ok_or_else(bad)?;
            let json = Json::parse(std::str::from_utf8(head).map_err(|_| bad())?).map_err(|_| bad())?;
            let Json::Obj(items) = &json else { return Err(bad()) };
            for (name, v) in items {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = v.get("dtype").and_then(|d| d.str()).ok_or_else(bad)?.to_string();
                let shape = v.get("shape").and_then(|s| s.arr()).ok_or_else(bad)?.iter().map(|d| d.num().unwrap_or(0.0) as usize).collect();
                let off = v.get("data_offsets").and_then(|s| s.arr()).ok_or_else(bad)?;
                let (a, b) = (off.first().and_then(|x| x.num()).ok_or_else(bad)? as usize, off.get(1).and_then(|x| x.num()).ok_or_else(bad)? as usize);
                if a > b || 8 + n + b > blob.len() {
                    return Err(bad());
                }
                by_name.insert(name.clone(), Entry { file: fi, dtype, shape, start: 8 + n + a, end: 8 + n + b });
            }
            files.push(blob);
        }
        Ok(Tensors { files, by_name })
    }

    fn get(&self, name: &str) -> Option<(&Entry, &[u8])> {
        self.by_name.get(name).map(|e| (e, &self.files[e.file][e.start..e.end]))
    }
}

/// A GGUF being written: metadata first, then tensors whose bytes are produced on
/// demand so a multi-gigabyte model is never held in memory twice.
#[derive(Default)]
struct Writer {
    kv: Vec<u8>,
    kv_count: u64,
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

impl Writer {
    fn key(&mut self, k: &str, ty: u32) {
        put_str(&mut self.kv, k);
        self.kv.extend_from_slice(&ty.to_le_bytes());
        self.kv_count += 1;
    }
    fn u32(&mut self, k: &str, v: u32) {
        self.key(k, 4);
        self.kv.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, k: &str, v: f32) {
        self.key(k, 6);
        self.kv.extend_from_slice(&v.to_le_bytes());
    }
    fn bool(&mut self, k: &str, v: bool) {
        self.key(k, 7);
        self.kv.push(v as u8);
    }
    fn str(&mut self, k: &str, v: &str) {
        self.key(k, 8);
        put_str(&mut self.kv, v);
    }
    fn strs(&mut self, k: &str, v: &[String]) {
        self.key(k, 9);
        self.kv.extend_from_slice(&8u32.to_le_bytes());
        self.kv.extend_from_slice(&(v.len() as u64).to_le_bytes());
        for s in v {
            put_str(&mut self.kv, s);
        }
    }
    fn i32s(&mut self, k: &str, v: &[i32]) {
        self.key(k, 9);
        self.kv.extend_from_slice(&5u32.to_le_bytes());
        self.kv.extend_from_slice(&(v.len() as u64).to_le_bytes());
        for x in v {
            self.kv.extend_from_slice(&x.to_le_bytes());
        }
    }
}

/// What one output tensor is made from.
enum Source<'a> {
    /// A norm vector, written as floats.
    Vector(&'a Entry, &'a [u8]),
    /// Floats computed here (the rope frequency factors of Llama 3).
    Floats(Vec<f32>),
    /// A float or half matrix, written as it is.
    Plain(&'a [u8]),
    /// MLX affine weights: the packed words, scales and biases, block by block.
    /// `words` and `head` are the bytes of one group's weights and of one scale.
    Affine { w: &'a [u8], scales: &'a [u8], biases: &'a [u8], groups: usize, words: usize, head: usize },
}

struct Out<'a> {
    name: String,
    dims: Vec<u64>,
    ty: u32,
    len: usize,
    src: Source<'a>,
}

fn floats(e: &Entry, data: &[u8]) -> Res<Vec<f32>> {
    match e.dtype.as_str() {
        "F32" => Ok(data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
        "F16" => Ok(data.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()),
        "BF16" => Ok(data.chunks_exact(2).map(|c| zebra::f16::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()),
        other => Err(format!("a {other} vector (expected F32, F16 or BF16)")),
    }
}

/// A matrix of `cols` columns (0: whatever a float matrix has; a quantised one
/// needs the number, since its shape is in packed words).
fn matrix<'a>(t: &'a Tensors, from: &str, to: &str, cols: usize) -> Res<Out<'a>> {
    let (e, w) = t.get(&format!("{from}.weight")).ok_or_else(|| format!("{from}.weight is missing"))?;
    if e.shape.len() != 2 {
        return Err(format!("{from}.weight: {} dimensions, want 2", e.shape.len()));
    }
    let rows = e.shape[0];
    if let Some((se, scales)) = t.get(&format!("{from}.scales")) {
        // Affine is the only mode with biases (mxfp4 and the like have none).
        let (be, biases) = t.get(&format!("{from}.biases")).ok_or_else(|| format!("{from}: scales without biases; only affine quantisation is read so far"))?;
        let groups = se.shape.get(1).copied().unwrap_or(0);
        let bad = || {
            format!(
                "{from}: not an affine layout Zebra reads (2, 3, 4, 5, 6 or 8 bits in groups of 32, 64 or 128) for {cols} columns: weight {} {:?}, scales {} {:?}",
                e.dtype, e.shape, se.dtype, se.shape
            )
        };
        if e.dtype != "U32" || cols == 0 || groups == 0 || cols % groups != 0 || se.shape.len() != 2 || se.shape[0] != rows || be.shape != se.shape || be.dtype != se.dtype {
            return Err(bad());
        }
        // The packed words say the width: `cols * bits` bits a row.
        let (group, bits32) = (cols / groups, e.shape[1] * 32);
        if bits32 % cols != 0 {
            return Err(bad());
        }
        let head = match se.dtype.as_str() {
            "F16" => Head::F16,
            "BF16" => Head::BF16,
            "F32" => Head::F32,
            _ => return Err(bad()),
        };
        let a = Affine::new(bits32 / cols, group, head).ok_or_else(bad)?;
        let (words, head_one) = (group * a.bits as usize / 8, a.head_bytes() / 2);
        // The layout every MLX 4-bit model on the hub has keeps its own type (and
        // its kernels); it is the same bytes either way.
        let ty = if (a.bits, a.group, a.head) == (4, 64, Head::F16) { A4_64_ID } else { a.id() };
        return Ok(Out {
            name: to.into(),
            dims: vec![cols as u64, rows as u64],
            ty,
            len: rows * groups * a.block_bytes(),
            src: Source::Affine { w, scales, biases, groups: rows * groups, words, head: head_one },
        });
    }
    if cols != 0 && e.shape[1] != cols {
        return Err(format!("{from}.weight: {} columns, want {cols}", e.shape[1]));
    }
    let ty = match e.dtype.as_str() {
        "F32" => 0,
        "F16" => 1,
        "BF16" => 30,
        other => return Err(format!("{from}.weight: {other} is not read yet")),
    };
    Ok(Out { name: to.into(), dims: vec![e.shape[1] as u64, rows as u64], ty, len: w.len(), src: Source::Plain(w) })
}

fn vector<'a>(t: &'a Tensors, from: &str, to: &str) -> Res<Out<'a>> {
    let (e, d) = t.get(from).ok_or_else(|| format!("{from} is missing"))?;
    let n: usize = e.shape.iter().product();
    Ok(Out { name: to.into(), dims: vec![n as u64], ty: 0, len: n * 4, src: Source::Vector(e, d) })
}

fn emit(o: &Out<'_>, out: &mut impl Write) -> Res<()> {
    let io = |e: io::Error| e.to_string();
    match &o.src {
        Source::Plain(d) => out.write_all(d).map_err(io),
        Source::Vector(e, d) => {
            for v in floats(e, d)? {
                out.write_all(&v.to_le_bytes()).map_err(io)?;
            }
            Ok(())
        }
        Source::Floats(v) => {
            for x in v {
                out.write_all(&x.to_le_bytes()).map_err(io)?;
            }
            Ok(())
        }
        Source::Affine { w, scales, biases, groups, words, head } => {
            // Scale, bias, then the group's weights: MLX's little-endian words are
            // already the bit stream (weight i at bits `bits * i`).
            let mut buf = Vec::with_capacity(1 << 16);
            for g in 0..*groups {
                buf.extend_from_slice(&scales[g * head..(g + 1) * head]);
                buf.extend_from_slice(&biases[g * head..(g + 1) * head]);
                buf.extend_from_slice(&w[g * words..(g + 1) * words]);
                if buf.len() >= 1 << 16 {
                    out.write_all(&buf).map_err(io)?;
                    buf.clear();
                }
            }
            out.write_all(&buf).map_err(io)
        }
    }
}

fn read_json(path: &std::path::Path) -> Res<Json> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Json::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// The tokenizer.json vocabulary as GGUF's byte-level BPE keys.
fn tokenizer(dir: &std::path::Path, cfg: &Json, w: &mut Writer, pre: &str) -> Res<()> {
    let tj = read_json(&dir.join("tokenizer.json"))?;
    let model = tj.get("model").ok_or("tokenizer.json: no model")?;
    if model.get("type").and_then(|t| t.str()) != Some("BPE") {
        return Err("tokenizer.json: only BPE tokenizers are read so far".into());
    }
    let Some(Json::Obj(vocab)) = model.get("vocab") else { return Err("tokenizer.json: no vocab".into()) };
    let mut size = vocab.len();
    let added: &[Json] = tj.get("added_tokens").and_then(|a| a.arr()).unwrap_or(&[]);
    for a in added {
        size = size.max(a.get("id").and_then(|i| i.num()).unwrap_or(0.0) as usize + 1);
    }
    for (_, id) in vocab {
        size = size.max(id.num().unwrap_or(0.0) as usize + 1);
    }
    let mut tokens = vec![String::new(); size];
    // 1 = normal, 3 = control, 4 = user defined.
    let mut types = vec![1i32; size];
    for (tok, id) in vocab {
        tokens[id.num().unwrap_or(0.0) as usize] = tok.clone();
    }
    for a in added {
        let id = a.get("id").and_then(|i| i.num()).unwrap_or(0.0) as usize;
        tokens[id] = a.get("content").and_then(|c| c.str()).unwrap_or("").to_string();
        types[id] = if a.get("special").and_then(|s| s.bool()).unwrap_or(false) { 3 } else { 4 };
    }
    let mut merges = Vec::new();
    for m in model.get("merges").and_then(|m| m.arr()).unwrap_or(&[]) {
        match m {
            Json::Str(s) => merges.push(s.clone()),
            Json::Arr(p) if p.len() == 2 => merges.push(format!("{} {}", p[0].str().unwrap_or(""), p[1].str().unwrap_or(""))),
            _ => return Err("tokenizer.json: a merge that is neither a string nor a pair".into()),
        }
    }
    w.str("tokenizer.ggml.model", "gpt2");
    w.str("tokenizer.ggml.pre", pre);
    w.strs("tokenizer.ggml.tokens", &tokens);
    w.i32s("tokenizer.ggml.token_type", &types);
    w.strs("tokenizer.ggml.merges", &merges);
    let first = |k: &str| match cfg.get(k) {
        Some(Json::Num(n)) => Some(*n as u32),
        Some(Json::Arr(a)) => a.first().and_then(|n| n.num()).map(|n| n as u32),
        _ => None,
    };
    if let Some(b) = first("bos_token_id") {
        w.u32("tokenizer.ggml.bos_token_id", b);
    }
    if let Some(e) = first("eos_token_id") {
        w.u32("tokenizer.ggml.eos_token_id", e);
    }
    // The chat template: its own file in newer exports, else in tokenizer_config.json.
    let template = std::fs::read_to_string(dir.join("chat_template.jinja")).ok().or_else(|| {
        read_json(&dir.join("tokenizer_config.json")).ok().and_then(|c| c.get("chat_template").and_then(|t| t.str()).map(String::from))
    });
    if let Some(t) = template {
        w.str("tokenizer.chat_template", &t);
    }
    Ok(())
}

/// The frequency factors of `rope_scaling` with `rope_type` "llama3" (Llama 3.1 and
/// 3.2), as GGUF files carry them in `rope_freqs.weight`: each rotation frequency is
/// divided by its factor. `None` without such scaling.
fn llama3_rope_factors(cfg: &Json, head_dim: usize) -> Res<Option<Vec<f32>>> {
    let Some(rs) = cfg.get("rope_scaling") else { return Ok(None) };
    if rs.get("rope_type").and_then(|v| v.str()) != Some("llama3") {
        return match rs.get("rope_type").and_then(|v| v.str()) {
            None | Some("default") => Ok(None),
            Some(other) => Err(format!("rope_scaling of type \"{other}\" is not read yet")),
        };
    }
    let get = |k: &str| rs.get(k).and_then(|v| v.num()).ok_or_else(|| format!("rope_scaling.{k} is missing"));
    let (factor, low, high, old) = (get("factor")?, get("low_freq_factor")?, get("high_freq_factor")?, get("original_max_position_embeddings")?);
    let base = cfg.get("rope_theta").and_then(|v| v.num()).unwrap_or(10000.0);
    let dim = cfg.get("head_dim").and_then(|v| v.num()).map_or(head_dim, |v| v as usize);
    let (low_wavelen, high_wavelen) = (old / low, old / high);
    Ok(Some(
        (0..dim / 2)
            .map(|i| {
                let freq = 1.0 / base.powf((2 * i) as f64 / dim as f64);
                let wavelen = 2.0 * std::f64::consts::PI / freq;
                if wavelen < high_wavelen {
                    1.0
                } else if wavelen > low_wavelen {
                    factor as f32
                } else {
                    let smooth = (old / wavelen - low) / (high - low);
                    (1.0 / ((1.0 - smooth) / factor + smooth)) as f32
                }
            })
            .collect(),
    ))
}

pub fn import(dir: &str, out_path: &str) -> Res<()> {
    let dir = std::path::Path::new(dir);
    let cfg = read_json(&dir.join("config.json"))?;
    let kind = cfg.get("model_type").and_then(|m| m.str()).unwrap_or("");
    // The GGUF architecture name, which is also the prefix of its keys.
    let arch = match kind {
        "llama" => "llama",
        "qwen3" => "qwen3",
        _ => return Err(format!("model_type \"{kind}\": only llama-family and qwen3 folders are imported so far")),
    };
    let qwen3 = arch == "qwen3";
    if let Some(mode) = cfg.get("quantization").and_then(|q| q.get("mode")).and_then(|m| m.str()) {
        if mode != "affine" {
            return Err(format!("quantization mode \"{mode}\": only affine quantisation is read so far"));
        }
    }
    let num = |k: &str| cfg.get(k).and_then(|v| v.num()).ok_or_else(|| format!("config.json: {k} is missing"));
    let layers = num("num_hidden_layers")? as usize;
    let heads = num("num_attention_heads")? as usize;
    let kv_heads = cfg.get("num_key_value_heads").and_then(|v| v.num()).map_or(heads, |v| v as usize);
    let (dim, ff) = (num("hidden_size")? as usize, num("intermediate_size")? as usize);
    // Qwen 3 states the head size (it need not be dim / heads).
    let head_dim = if qwen3 { num("head_dim")? as usize } else { dim / heads };
    // Newer transformers configs nest the rope settings.
    let rope_theta = cfg.get("rope_theta").and_then(|v| v.num()).or_else(|| cfg.get("rope_parameters").and_then(|r| r.get("rope_theta")).and_then(|v| v.num())).unwrap_or(if qwen3 { 1e6 } else { 1e4 });
    let t = Tensors::open(dir)?;

    let mut w = Writer::default();
    w.str("general.architecture", arch);
    let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into());
    w.str("general.name", &name);
    let key = |s: &str| format!("{arch}.{s}");
    w.u32(&key("block_count"), layers as u32);
    w.u32(&key("embedding_length"), dim as u32);
    w.u32(&key("feed_forward_length"), ff as u32);
    w.u32(&key("attention.head_count"), heads as u32);
    w.u32(&key("attention.head_count_kv"), kv_heads as u32);
    if qwen3 {
        w.u32(&key("attention.key_length"), head_dim as u32);
        w.u32(&key("attention.value_length"), head_dim as u32);
    }
    w.u32(&key("context_length"), cfg.get("max_position_embeddings").and_then(|v| v.num()).unwrap_or(2048.0) as u32);
    w.f32(&key("attention.layer_norm_rms_epsilon"), cfg.get("rms_norm_eps").and_then(|v| v.num()).unwrap_or(1e-5) as f32);
    w.f32(&key("rope.freq_base"), rope_theta as f32);
    // These checkpoints rotate halves of each head; GGUF llama files are permuted
    // for adjacent pairs instead. Say which, so the weights can stay as they are.
    w.str("zebra.rope.pairs", "halves");
    // Llama prompts start with BOS; Qwen's tokenizer adds none.
    w.bool("tokenizer.ggml.add_bos_token", !qwen3);
    tokenizer(dir, &cfg, &mut w, if qwen3 { "qwen2" } else { "llama-bpe" })?;

    let mut outs = vec![matrix(&t, "model.embed_tokens", "token_embd.weight", dim)?, vector(&t, "model.norm.weight", "output_norm.weight")?];
    let rope_factors = if qwen3 {
        match cfg.get("rope_scaling") {
            None | Some(Json::Null) => None,
            Some(_) => return Err("rope_scaling on a qwen3 model is not read yet".into()),
        }
    } else {
        llama3_rope_factors(&cfg, head_dim)?
    };
    if let Some(f) = rope_factors {
        outs.push(Out { name: "rope_freqs.weight".into(), dims: vec![f.len() as u64], ty: 0, len: f.len() * 4, src: Source::Floats(f) });
    }
    // Without its own output matrix the model reads the embedding (tied weights).
    if t.get("lm_head.weight").is_some() {
        outs.push(matrix(&t, "lm_head", "output.weight", dim)?);
    }
    let qd = heads * head_dim;
    for l in 0..layers {
        let (f, b) = (format!("model.layers.{l}"), format!("blk.{l}"));
        outs.push(vector(&t, &format!("{f}.input_layernorm.weight"), &format!("{b}.attn_norm.weight"))?);
        outs.push(vector(&t, &format!("{f}.post_attention_layernorm.weight"), &format!("{b}.ffn_norm.weight"))?);
        if qwen3 {
            outs.push(vector(&t, &format!("{f}.self_attn.q_norm.weight"), &format!("{b}.attn_q_norm.weight"))?);
            outs.push(vector(&t, &format!("{f}.self_attn.k_norm.weight"), &format!("{b}.attn_k_norm.weight"))?);
        }
        for (from, to, cols) in [
            ("self_attn.q_proj", "attn_q", dim),
            ("self_attn.k_proj", "attn_k", dim),
            ("self_attn.v_proj", "attn_v", dim),
            ("self_attn.o_proj", "attn_output", qd),
            ("mlp.gate_proj", "ffn_gate", dim),
            ("mlp.up_proj", "ffn_up", dim),
            ("mlp.down_proj", "ffn_down", ff),
        ] {
            if t.get(&format!("{f}.{from}.bias")).is_some() {
                return Err(format!("{f}.{from}.bias: biases on these layers are not imported yet"));
            }
            outs.push(matrix(&t, &format!("{f}.{from}"), &format!("{b}.{to}.weight"), cols)?);
        }
    }
    // How the weights are stored, by layout: a mixed-bit folder shows as several.
    let mut by_type: BTreeMap<String, usize> = BTreeMap::new();
    for o in outs.iter().filter(|o| o.dims.len() == 2) {
        let what = match zebra::quant::GgmlType::from_u32(o.ty) {
            Some(zebra::quant::GgmlType::A4_64) => "4-bit/64".to_string(),
            Some(zebra::quant::GgmlType::Affine(a)) => format!("{}-bit/{}", a.bits, a.group),
            _ => "float".to_string(),
        };
        *by_type.entry(what).or_default() += 1;
    }
    let mix: Vec<String> = by_type.iter().map(|(k, n)| format!("{n} x {k}")).collect();
    eprintln!("[zebra] {arch}, {layers} layers; matrices: {}", mix.join(", "));

    // Header, metadata, tensor table (offsets from the start of the data, 32-aligned).
    const ALIGN: usize = 32;
    let mut head = Vec::new();
    head.extend_from_slice(b"GGUF");
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(outs.len() as u64).to_le_bytes());
    head.extend_from_slice(&w.kv_count.to_le_bytes());
    head.extend_from_slice(&w.kv);
    let mut at = 0usize;
    for o in &outs {
        put_str(&mut head, &o.name);
        head.extend_from_slice(&(o.dims.len() as u32).to_le_bytes());
        for d in &o.dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&o.ty.to_le_bytes());
        head.extend_from_slice(&(at as u64).to_le_bytes());
        at += o.len.next_multiple_of(ALIGN);
    }
    head.resize(head.len().next_multiple_of(ALIGN), 0);

    let io = |e: io::Error| format!("{out_path}: {e}");
    let mut out = io::BufWriter::with_capacity(1 << 20, std::fs::File::create(out_path).map_err(io)?);
    out.write_all(&head).map_err(io)?;
    for o in &outs {
        emit(o, &mut out).map_err(|e| format!("{}: {e}", o.name))?;
        let pad = o.len.next_multiple_of(ALIGN) - o.len;
        out.write_all(&[0u8; ALIGN][..pad]).map_err(io)?;
    }
    out.flush().map_err(io)?;
    eprintln!("[zebra] imported {} tensors, {} MiB of weights, into {out_path}", outs.len(), at >> 20);
    Ok(())
}
