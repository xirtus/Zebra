// SPDX-License-Identifier: GPL-3.0-only
//! EGM organs over JSON: `zebra serve --organ ID=FILE` and `zebra organ FILE [REQUEST.json]`.
//!
//! `POST /v1/organs/ID/settle` takes the LLM's answer and the known facts, settles the
//! fields the LLM was unsure of, and says whether the result passes the real rules:
//!
//! ```json
//! {"repr": "C",
//!  "fields":   ["u8", null, "[u8;3]", null, "u16"],      // null or "?" = settle this one
//!  "proposal": ["u8", "u32", "[u8;3]", "u64", "u16"],    // the LLM's guess (optional)
//!  "offsets": [0, 8, 16, 20, 24], "size": 32, "align": 8 // or "pads", "tail", "align"
//! }
//! ```
//!
//! answer: `{"types": [...], "verified": true, "proposal_verified": false,
//! "changed": [1, 3], "layout": {...}, "energy": 0.03, "sweeps": 57}`.
//!
//! `POST /v1/organs/ID/layout` with `{"repr", "types"}` gives the real layout and the
//! organ's own prediction of it. `GET /v1/organs` lists the loaded organs.

use zebra::json::Json;
use zebra::organ::{Layout, Observed, Settle, StructOrgan};

pub struct Organ {
    pub id: String,
    pub path: String,
    pub organ: StructOrgan,
}

pub fn load(id: &str, path: &str) -> Result<Organ, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    // GGUF or .egm.safetensors (the trainable master file), by the first bytes.
    let organ = StructOrgan::from_bytes(&bytes).map_err(|e| format!("{path}: {e}"))?;
    Ok(Organ { id: id.into(), path: path.into(), organ })
}

fn uint(b: &Json, k: &str) -> Result<u64, String> {
    match b.get(k).and_then(|v| v.num()) {
        Some(n) if n >= 0.0 && n.fract() == 0.0 => Ok(n as u64),
        _ => Err(format!("{k} must be a non-negative integer")),
    }
}

fn uints(b: &Json, k: &str) -> Result<Vec<u64>, String> {
    let a = b.get(k).and_then(|v| v.arr()).ok_or_else(|| format!("{k} must be an array"))?;
    a.iter()
        .map(|v| match v.num() {
            Some(n) if n >= 0.0 && n.fract() == 0.0 => Ok(n as u64),
            _ => Err(format!("{k} must hold non-negative integers")),
        })
        .collect()
}

fn repr(o: &StructOrgan, b: &Json) -> Result<usize, String> {
    match b.get("repr") {
        None | Some(Json::Null) => Ok(0),
        Some(Json::Str(s)) => o.repr_id(s).ok_or_else(|| format!("unknown repr {s:?}; known: {:?}", o.repr_names)),
        _ => Err("repr must be a string".into()),
    }
}

fn types(o: &StructOrgan, b: &Json, k: &str, free_ok: bool) -> Result<Vec<Option<usize>>, String> {
    let a = b.get(k).and_then(|v| v.arr()).ok_or_else(|| format!("{k} must be an array"))?;
    a.iter()
        .map(|v| match v {
            Json::Null if free_ok => Ok(None),
            Json::Str(s) if free_ok && s.trim() == "?" => Ok(None),
            Json::Str(s) => o.type_id(s).map(Some).ok_or_else(|| format!("unknown type {s:?}; known: {:?}", o.type_names)),
            _ => Err(format!("{k} must hold type names{}", if free_ok { " or null" } else { "" })),
        })
        .collect()
}

fn layout_json(l: &Layout) -> Json {
    let a = |v: &[u64]| Json::Arr(v.iter().map(|&x| (x as usize).into()).collect());
    Json::obj(vec![("offsets", a(&l.offsets)), ("pads", a(&l.pads)), ("tail", (l.tail as usize).into()), ("size", (l.size as usize).into()), ("align", (l.align as usize).into())])
}

fn names(o: &StructOrgan, t: &[usize]) -> Json {
    Json::Arr(t.iter().map(|&i| Json::s(&o.type_names[i])).collect())
}

pub fn settle(o: &StructOrgan, b: &Json) -> Result<Json, String> {
    let repr = repr(o, b)?;
    let fields = types(o, b, "fields", true)?;
    let proposal = match b.get("proposal") {
        None | Some(Json::Null) => None,
        Some(_) => Some(types(o, b, "proposal", false)?.into_iter().map(|t| t.unwrap()).collect::<Vec<_>>()),
    };
    let observed = if b.get("offsets").is_some() {
        Observed::Offsets { offsets: uints(b, "offsets")?, size: uint(b, "size")?, align: uint(b, "align")? }
    } else if b.get("pads").is_some() {
        Observed::Pads { pads: uints(b, "pads")?, tail: uint(b, "tail")?, align: uint(b, "align")? }
    } else {
        return Err("give offsets + size + align, or pads + tail + align".into());
    };
    let opt = |k: &str, d: f64| b.get(k).and_then(|v| v.num()).unwrap_or(d);
    let free = fields.iter().filter(|f| f.is_none()).count();
    if free > 12 {
        return Err("at most 12 free fields per request".into());
    }
    let s = Settle {
        repr,
        observed,
        fields,
        proposal,
        prior: opt("prior", 0.0) as f32,
        restarts: (opt("restarts", 3.0) as usize).clamp(1, 16),
        rounds: (opt("rounds", 4.0) as usize).clamp(1, 16),
        seed: opt("seed", 0.0) as u64,
    };
    let r = o.settle(&s)?;
    Ok(Json::obj(vec![
        ("types", names(o, &r.types)),
        ("verified", r.verified.into()),
        ("proposal_verified", r.proposal_verified.map_or(Json::Null, Json::Bool)),
        ("changed", Json::Arr(r.changed.iter().map(|&i| i.into()).collect())),
        ("layout", layout_json(&o.layout(&r.types, repr))),
        ("energy", if r.energy.is_finite() { (r.energy as f64).into() } else { Json::Null }),
        ("sweeps", r.sweeps.into()),
    ]))
}

pub fn layout(o: &StructOrgan, b: &Json) -> Result<Json, String> {
    let repr = repr(o, b)?;
    let t: Vec<usize> = types(o, b, "types", false)?.into_iter().map(|t| t.unwrap()).collect();
    Ok(Json::obj(vec![("rules", layout_json(&o.layout(&t, repr))), ("organ", layout_json(&o.predict(&t, repr)))]))
}

pub fn describe(x: &Organ) -> Json {
    let o = &x.organ;
    Json::obj(vec![
        ("id", Json::s(&x.id)),
        ("object", Json::s("organ")),
        ("task", Json::s("struct_layout")),
        ("types", names(o, &(0..o.n_types()).collect::<Vec<_>>())),
        ("reprs", Json::Arr(o.repr_names.iter().map(|r| Json::s(r)).collect())),
        ("receipt", Json::Obj(o.receipt.iter().map(|(k, v)| (k.clone(), (*v as f64).into())).collect())),
    ])
}

/// `zebra organ FILE [REQUEST.json]`: one settle (or layout, if the request has
/// `types`) from a file or stdin, printed as JSON. No LLM needed.
pub fn cli(path: &str, req: Option<&str>) {
    use std::io::Read;
    let x = load("organ", path).unwrap_or_else(|e| {
        eprintln!("zebra: organ: {e}");
        std::process::exit(1)
    });
    let mut text = String::new();
    match req {
        Some(p) => text = std::fs::read_to_string(p).unwrap_or_else(|e| { eprintln!("zebra: {p}: {e}"); std::process::exit(1) }),
        None => {
            let _ = std::io::stdin().read_to_string(&mut text);
        }
    }
    if text.trim().is_empty() {
        println!("{}", describe(&x).to_string());
        return;
    }
    let b = Json::parse(&text).unwrap_or_else(|e| { eprintln!("zebra: bad JSON: {e}"); std::process::exit(1) });
    let r = if b.get("types").is_some() { layout(&x.organ, &b) } else { settle(&x.organ, &b) };
    match r {
        Ok(j) => println!("{}", j.to_string()),
        Err(e) => {
            eprintln!("zebra: organ: {e}");
            std::process::exit(1)
        }
    }
}
