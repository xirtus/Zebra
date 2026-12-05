// SPDX-License-Identifier: GPL-3.0-only
//! `zebra import DIR OUT.gguf`: turns an MLX model folder (config.json,
//! tokenizer.json, *.safetensors, as mlx-lm writes them and mlx-community publishes
//! them) into a GGUF that Zebra runs.
//!
//! Nothing is requantised. MLX's 4-bit weights (a `uint32` array of nibbles plus a
//! scale and a bias per 64 weights) become [`GgmlType::A4_64`] blocks, which hold the
//! same numbers in the same 4.5 bits a weight, so the model computes what it
//! computes in MLX. Llama-family models with 4-bit groups of 64 for now.

use std::collections::BTreeMap;
use std::io::{self, Write};
use zebra::f16::f16_to_f32;
use zebra::json::Json;
use zebra::quant::A4_64_ID;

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
    /// MLX 4-bit: nibbles, scales, biases.
    Affine4 { w: &'a [u8], scales: &'a [u8], biases: &'a [u8], rows: usize, cols: usize },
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

fn matrix<'a>(t: &'a Tensors, from: &str, to: &str) -> Res<Out<'a>> {
    let (e, w) = t.get(&format!("{from}.weight")).ok_or_else(|| format!("{from}.weight is missing"))?;
    if e.shape.len() != 2 {
        return Err(format!("{from}.weight: {} dimensions, want 2", e.shape.len()));
    }
    let rows = e.shape[0];
    if let Some((se, scales)) = t.get(&format!("{from}.scales")) {
        let (be, biases) = t.get(&format!("{from}.biases")).ok_or_else(|| format!("{from}.biases is missing"))?;
        let groups = se.shape.get(1).copied().unwrap_or(0);
        let cols = groups * 64;
        // 4 bits a weight: 8 weights per 32-bit word.
        if e.dtype != "U32" || se.dtype != "F16" || be.dtype != "F16" || e.shape[1] * 8 != cols || se.shape[0] != rows || be.shape != se.shape {
            return Err(format!(
                "{from}: only 4-bit weights in groups of 64 with half scales are read so far (weight {} {:?}, scales {} {:?})",
                e.dtype, e.shape, se.dtype, se.shape
            ));
        }
        return Ok(Out { name: to.into(), dims: vec![cols as u64, rows as u64], ty: A4_64_ID, len: rows * groups * 36, src: Source::Affine4 { w, scales, biases, rows, cols } });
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
        Source::Affine4 { w, scales, biases, rows, cols } => {
            let groups = cols / 64;
            let mut row = vec![0u8; groups * 36];
            for r in 0..*rows {
                for g in 0..groups {
                    let b = &mut row[g * 36..(g + 1) * 36];
                    let at = (r * groups + g) * 2;
                    b[0..2].copy_from_slice(&scales[at..at + 2]);
                    b[2..4].copy_from_slice(&biases[at..at + 2]);
                    // Little-endian words with weight i at bits 4i are bytes with
                    // weight i in the low nibble (even i) or the high one.
                    let wa = (r * groups + g) * 32;
                    b[4..36].copy_from_slice(&w[wa..wa + 32]);
                }
                out.write_all(&row).map_err(io)?;
            }
            Ok(())
        }
    }
}

fn read_json(path: &std::path::Path) -> Res<Json> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Json::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// The tokenizer.json vocabulary as GGUF's byte-level BPE keys.
fn tokenizer(dir: &std::path::Path, cfg: &Json, w: &mut Writer) -> Res<()> {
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
    w.str("tokenizer.ggml.pre", "llama-bpe");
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
    if kind != "llama" {
        return Err(format!("model_type \"{kind}\": only llama-family folders are imported so far"));
    }
    let num = |k: &str| cfg.get(k).and_then(|v| v.num()).ok_or_else(|| format!("config.json: {k} is missing"));
    let layers = num("num_hidden_layers")? as usize;
    let heads = num("num_attention_heads")? as u32;
    let t = Tensors::open(dir)?;

    let mut w = Writer::default();
    w.str("general.architecture", "llama");
    let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into());
    w.str("general.name", &name);
    w.u32("llama.block_count", layers as u32);
    w.u32("llama.embedding_length", num("hidden_size")? as u32);
    w.u32("llama.feed_forward_length", num("intermediate_size")? as u32);
    w.u32("llama.attention.head_count", heads);
    w.u32("llama.attention.head_count_kv", cfg.get("num_key_value_heads").and_then(|v| v.num()).map_or(heads, |v| v as u32));
    w.u32("llama.context_length", cfg.get("max_position_embeddings").and_then(|v| v.num()).unwrap_or(2048.0) as u32);
    w.f32("llama.attention.layer_norm_rms_epsilon", cfg.get("rms_norm_eps").and_then(|v| v.num()).unwrap_or(1e-5) as f32);
    w.f32("llama.rope.freq_base", cfg.get("rope_theta").and_then(|v| v.num()).unwrap_or(10000.0) as f32);
    // These checkpoints rotate halves of each head; GGUF llama files are permuted
    // for adjacent pairs instead. Say which, so the weights can stay as they are.
    w.str("zebra.rope.pairs", "halves");
    w.bool("tokenizer.ggml.add_bos_token", true);
    tokenizer(dir, &cfg, &mut w)?;

    let mut outs = vec![matrix(&t, "model.embed_tokens", "token_embd.weight")?, vector(&t, "model.norm.weight", "output_norm.weight")?];
    if let Some(f) = llama3_rope_factors(&cfg, num("hidden_size")? as usize / heads as usize)? {
        outs.push(Out { name: "rope_freqs.weight".into(), dims: vec![f.len() as u64], ty: 0, len: f.len() * 4, src: Source::Floats(f) });
    }
    if t.get("lm_head.weight").is_some() {
        outs.push(matrix(&t, "lm_head", "output.weight")?);
    }
    for l in 0..layers {
        let (f, b) = (format!("model.layers.{l}"), format!("blk.{l}"));
        outs.push(vector(&t, &format!("{f}.input_layernorm.weight"), &format!("{b}.attn_norm.weight"))?);
        outs.push(vector(&t, &format!("{f}.post_attention_layernorm.weight"), &format!("{b}.ffn_norm.weight"))?);
        for (from, to) in [("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v"), ("self_attn.o_proj", "attn_output"), ("mlp.gate_proj", "ffn_gate"), ("mlp.up_proj", "ffn_up"), ("mlp.down_proj", "ffn_down")] {
            outs.push(matrix(&t, &format!("{f}.{from}"), &format!("{b}.{to}.weight"))?);
        }
    }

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
