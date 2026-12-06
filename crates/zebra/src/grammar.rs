// SPDX-License-Identifier: GPL-3.0-only
//! Constrained decoding: replies that must be JSON, of a JSON Schema when one is given.
//!
//! A schema is compiled once into a small graph of [`Node`]s. A [`State`] is where a
//! reply is in that graph after the bytes so far: one or more stacks of frames (more
//! than one only while `anyOf` alternatives still agree). The sampler asks [`Live`]
//! which tokens may come next and gets a bit mask over the vocabulary.
//!
//! Three things keep that cheap and sure:
//! - The token the sampler would pick anyway is checked first, alone; the full mask is
//!   made only when it is refused (as llama.cpp does).
//! - Inside a string, every token of plain text (no quote, backslash or control byte,
//!   whole UTF-8 characters) is allowed at once from a bitmap made with the vocabulary;
//!   only the few tokens with a quote or backslash are walked. Elsewhere the vocabulary
//!   is walked in sorted order, so tokens that share a refused start are skipped
//!   together.
//! - A budget: a token is allowed only if the value can still be finished in the
//!   tokens left (`max_tokens`, the context). [`Schema`] knows the fewest bytes that
//!   finish any state, and every byte has a token of its own, so a reply cut by
//!   `max_tokens` is still complete, valid JSON whenever the limit leaves room for the
//!   schema's smallest value.
//!
//! The schema subset: `type` (one or a list), `properties` (written in the order the
//! schema gives them; optional ones may be left out), `required`,
//! `additionalProperties` (as the value schema of an object with no `properties`),
//! `items`, `minItems`, `maxItems`, `minLength`, `maxLength`, `enum`, `const`,
//! `anyOf`, `oneOf` (as `anyOf`), `allOf` with one member, `$ref` into `$defs` or
//! `definitions` (recursion allowed), and `minimum >= 0` on numbers (no minus sign).
//! `pattern`, `format` and other numeric bounds are accepted and not enforced.

use crate::json::{self, Json};
use crate::tokenizer::Tokenizer;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

const INF: u32 = u32::MAX / 4;
/// Longest run of whitespace between two tokens of JSON: enough for pretty printing,
/// not enough for a model to loop on newlines.
const WS_MAX: u8 = 32;
const INT_DIGITS: u32 = 15;
const FRAC_DIGITS: u32 = 15;
/// Two digits: a number never overflows to infinity (which JSON cannot write).
const EXP_DIGITS: u32 = 2;
/// Most properties one object may declare (candidate keys are a 64-bit set).
const PROPS_MAX: usize = 64;

#[derive(Clone, Debug)]
enum Node {
    /// The whole reply: optional leading whitespace, then the value.
    Root(u32),
    /// Exactly these bytes (`true`, `null`, a `const` or `enum` value as JSON).
    Lit(Vec<u8>),
    /// A string of `min..=max` characters.
    Str { min: u32, max: u32 },
    Num { int: bool, neg: bool },
    /// With `props`: those keys in that order, `required` ones not skipped. Without:
    /// any keys, each value of `extra` (`None`: only `{}`).
    Obj { props: Vec<Prop>, extra: Option<u32> },
    Arr { item: u32, min: u32, max: u32 },
    Alt(Vec<u32>),
}

#[derive(Clone, Debug)]
struct Prop {
    /// The key as JSON (quotes included).
    key: Vec<u8>,
    node: u32,
    req: bool,
}

/// A compiled schema.
#[derive(Debug)]
pub struct Schema {
    nodes: Vec<Node>,
    /// Fewest bytes of a value of each node.
    min: Vec<u32>,
    root: u32,
    /// The string node free object keys are read with.
    free_key: u32,
}

struct Compiler<'a> {
    doc: &'a Json,
    nodes: Vec<Node>,
    refs: Vec<(String, u32)>,
    any: Option<u32>,
    depth: usize,
}

fn num_of(s: &Json, k: &str) -> Option<f64> {
    s.get(k).and_then(|v| v.num())
}

fn count(s: &Json, k: &str, default: u32) -> Result<u32, String> {
    match num_of(s, k) {
        None => Ok(default),
        Some(n) if n >= 0.0 && n == (n as u64) as f64 => Ok(if n > 1e6 { INF } else { n as u32 }),
        Some(_) => Err(format!("{k} must be a whole number")),
    }
}

impl<'a> Compiler<'a> {
    fn push(&mut self, n: Node) -> u32 {
        self.nodes.push(n);
        (self.nodes.len() - 1) as u32
    }

    /// Any JSON value.
    fn any(&mut self) -> u32 {
        if let Some(a) = self.any {
            return a;
        }
        let a = self.push(Node::Alt(Vec::new()));
        self.any = Some(a);
        let obj = self.push(Node::Obj { props: Vec::new(), extra: Some(a) });
        let arr = self.push(Node::Arr { item: a, min: 0, max: INF });
        let s = self.push(Node::Str { min: 0, max: INF });
        let n = self.push(Node::Num { int: false, neg: true });
        let t = self.push(Node::Lit(b"true".to_vec()));
        let f = self.push(Node::Lit(b"false".to_vec()));
        let z = self.push(Node::Lit(b"null".to_vec()));
        self.nodes[a as usize] = Node::Alt(vec![obj, arr, s, n, t, f, z]);
        a
    }

    fn lit(&mut self, v: &Json) -> u32 {
        self.push(Node::Lit(v.to_string().into_bytes()))
    }

    fn reference(&mut self, r: &str) -> Result<u32, String> {
        if let Some(&(_, n)) = self.refs.iter().find(|(k, _)| k == r) {
            return Ok(n);
        }
        let path = r.strip_prefix('#').ok_or_else(|| format!("$ref {r}: only references inside the schema (#/...) are supported"))?;
        let mut at = self.doc;
        for part in path.split('/').filter(|p| !p.is_empty()) {
            let key = part.replace("~1", "/").replace("~0", "~");
            at = at.get(&key).ok_or_else(|| format!("$ref {r}: {key} not found"))?;
        }
        // Placed first, so a schema that refers to itself finds it.
        let n = self.push(Node::Alt(Vec::new()));
        self.refs.push((r.into(), n));
        let target = self.schema(at)?;
        self.nodes[n as usize] = Node::Alt(vec![target]);
        Ok(n)
    }

    fn schema(&mut self, s: &Json) -> Result<u32, String> {
        self.depth += 1;
        if self.depth > 64 {
            return Err("schema is nested too deeply".into());
        }
        let r = self.schema_inner(s);
        self.depth -= 1;
        r
    }

    fn schema_inner(&mut self, s: &Json) -> Result<u32, String> {
        match s {
            Json::Bool(true) => return Ok(self.any()),
            Json::Bool(false) => return Err("a schema of false allows nothing".into()),
            Json::Obj(_) => {}
            _ => return Err("a schema must be an object".into()),
        }
        if let Some(r) = s.get("$ref") {
            return self.reference(r.str().ok_or("$ref must be a string")?);
        }
        if let Some(v) = s.get("const") {
            return Ok(self.lit(v));
        }
        if let Some(e) = s.get("enum") {
            let vals = e.arr().ok_or("enum must be a list")?;
            if vals.is_empty() {
                return Err("enum must not be empty".into());
            }
            let alts = vals.iter().map(|v| self.lit(v)).collect();
            return Ok(self.push(Node::Alt(alts)));
        }
        for k in ["anyOf", "oneOf"] {
            if let Some(list) = s.get(k) {
                let list = list.arr().ok_or_else(|| format!("{k} must be a list"))?;
                if list.is_empty() {
                    return Err(format!("{k} must not be empty"));
                }
                let mut alts = Vec::new();
                for x in list {
                    alts.push(self.schema(x)?);
                }
                return Ok(self.push(Node::Alt(alts)));
            }
        }
        if let Some(list) = s.get("allOf") {
            return match list.arr() {
                Some([one]) => self.schema(one),
                _ => Err("allOf is supported with one schema only".into()),
            };
        }
        let ty = match s.get("type") {
            Some(Json::Str(t)) => t.as_str(),
            Some(Json::Arr(ts)) => {
                let mut alts = Vec::new();
                for t in ts {
                    let t = t.str().ok_or("type must be a string or a list of strings")?;
                    alts.push(self.typed(s, t)?);
                }
                if alts.is_empty() {
                    return Err("type must not be an empty list".into());
                }
                return Ok(self.push(Node::Alt(alts)));
            }
            None if s.get("properties").is_some() => "object",
            None if s.get("items").is_some() => "array",
            None => return Ok(self.any()),
            Some(_) => return Err("type must be a string or a list of strings".into()),
        };
        self.typed(s, ty)
    }

    fn typed(&mut self, s: &Json, ty: &str) -> Result<u32, String> {
        Ok(match ty {
            "null" => self.push(Node::Lit(b"null".to_vec())),
            "boolean" => {
                let t = self.push(Node::Lit(b"true".to_vec()));
                let f = self.push(Node::Lit(b"false".to_vec()));
                self.push(Node::Alt(vec![t, f]))
            }
            "integer" | "number" => {
                let floor = num_of(s, "minimum").or_else(|| num_of(s, "exclusiveMinimum"));
                self.push(Node::Num { int: ty == "integer", neg: !floor.is_some_and(|m| m >= 0.0) })
            }
            "string" => {
                let (min, max) = (count(s, "minLength", 0)?, count(s, "maxLength", INF)?);
                if min > max {
                    return Err("minLength is more than maxLength".into());
                }
                self.push(Node::Str { min, max })
            }
            "array" => {
                let item = match s.get("items") {
                    None => self.any(),
                    Some(i) => self.schema(i)?,
                };
                let (min, max) = (count(s, "minItems", 0)?, count(s, "maxItems", INF)?);
                if min > max {
                    return Err("minItems is more than maxItems".into());
                }
                self.push(Node::Arr { item, min, max })
            }
            "object" => {
                let required: Vec<&str> = s.get("required").and_then(|r| r.arr()).map(|a| a.iter().filter_map(|v| v.str()).collect()).unwrap_or_default();
                let props = match s.get("properties") {
                    Some(Json::Obj(kv)) if !kv.is_empty() => kv,
                    Some(Json::Obj(_)) | None => {
                        let extra = match s.get("additionalProperties") {
                            None | Some(Json::Bool(true)) => Some(self.any()),
                            Some(Json::Bool(false)) => None,
                            Some(x) => Some(self.schema(x)?),
                        };
                        return Ok(self.push(Node::Obj { props: Vec::new(), extra }));
                    }
                    Some(_) => return Err("properties must be an object".into()),
                };
                if props.len() > PROPS_MAX {
                    return Err(format!("an object may declare at most {PROPS_MAX} properties"));
                }
                if let Some(r) = required.iter().find(|r| !props.iter().any(|(k, _)| k == *r)) {
                    return Err(format!("required property {r} is not among the properties"));
                }
                let mut out = Vec::new();
                for (k, v) in props {
                    let node = self.schema(v)?;
                    let mut key = String::new();
                    json::quote(k, &mut key);
                    out.push(Prop { key: key.into_bytes(), node, req: required.contains(&k.as_str()) });
                }
                self.push(Node::Obj { props: out, extra: None })
            }
            other => return Err(format!("type {other} is not a JSON Schema type")),
        })
    }
}

impl Schema {
    /// Compiles a JSON Schema (a `Json` object, or `true` for any value).
    pub fn compile(s: &Json) -> Result<Schema, String> {
        let mut c = Compiler { doc: s, nodes: Vec::new(), refs: Vec::new(), any: None, depth: 0 };
        let value = c.schema(s)?;
        Schema::finish(c, value)
    }

    /// Any JSON object (`response_format: {"type": "json_object"}`).
    pub fn any_object() -> Schema {
        let mut c = Compiler { doc: &Json::Null, nodes: Vec::new(), refs: Vec::new(), any: None, depth: 0 };
        let a = c.any();
        let value = c.push(Node::Obj { props: Vec::new(), extra: Some(a) });
        Schema::finish(c, value).expect("objects are finite")
    }

    /// A tool call: `{"name": NAME, ARGS_KEY: arguments}` for one of `tools`
    /// (OpenAI's `{"type": "function", "function": {name, parameters}}` or the bare
    /// function), its arguments of that tool's `parameters` schema.
    pub fn tool_call(tools: &[Json], args_key: &str) -> Result<Schema, String> {
        let doc = Json::Arr(tools.to_vec());
        let mut c = Compiler { doc: &doc, nodes: Vec::new(), refs: Vec::new(), any: None, depth: 0 };
        let mut alts = Vec::new();
        for t in tools {
            let f = t.get("function").unwrap_or(t);
            let name = f.get("name").and_then(|n| n.str()).ok_or("every tool needs a function name")?;
            // References inside a tool's parameters resolve against those parameters.
            let params = f.get("parameters");
            let args = match params {
                None => {
                    let a = c.any();
                    c.push(Node::Obj { props: Vec::new(), extra: Some(a) })
                }
                Some(p) => {
                    let mut inner = Compiler { doc: p, nodes: core::mem::take(&mut c.nodes), refs: Vec::new(), any: c.any, depth: 0 };
                    let r = inner.schema(p);
                    c.nodes = inner.nodes;
                    c.any = inner.any;
                    r.map_err(|e| format!("tool {name}: {e}"))?
                }
            };
            let mut key = String::new();
            json::quote(name, &mut key);
            let name_node = c.push(Node::Lit(key.into_bytes()));
            let props = vec![Prop { key: b"\"name\"".to_vec(), node: name_node, req: true }, Prop { key: format!("\"{args_key}\"").into_bytes(), node: args, req: true }];
            alts.push(c.push(Node::Obj { props, extra: None }));
        }
        if alts.is_empty() {
            return Err("no tools to call".into());
        }
        let value = c.push(Node::Alt(alts));
        Schema::finish(c, value)
    }

    fn finish(mut c: Compiler<'_>, value: u32) -> Result<Schema, String> {
        let root = c.push(Node::Root(value));
        let free_key = c.push(Node::Str { min: 0, max: INF });
        let n = c.nodes.len();
        let mut min = vec![INF; n];
        loop {
            let mut changed = false;
            for i in 0..n {
                let v = calc_min(&c.nodes[i], &min);
                if v < min[i] {
                    min[i] = v;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if min[root as usize] >= INF {
            return Err("the schema allows no value of finite size".into());
        }
        // An alternative that refers back to itself before taking a byte would loop.
        for i in 0..n {
            if let Node::Alt(_) = c.nodes[i] {
                let mut seen = vec![false; n];
                if alt_cycle(&c.nodes, i as u32, &mut seen, 0) {
                    return Err("the schema refers to itself without taking any text in between".into());
                }
            }
        }
        Ok(Schema { nodes: c.nodes, min, root, free_key })
    }

    fn cost_after(&self, props: &[Prop], i: usize) -> u32 {
        // `}`, with every required property from `i` on (comma, key, colon, value).
        let mut c = 1u32;
        for p in &props[i.min(props.len())..] {
            if p.req {
                c = c.saturating_add(2 + p.key.len() as u32).saturating_add(self.min[p.node as usize]);
            }
        }
        c
    }

    fn member_cost(&self, props: &[Prop], k: usize) -> u32 {
        (props[k].key.len() as u32 + 1).saturating_add(self.min[props[k].node as usize]).saturating_add(self.cost_after(props, k + 1))
    }

    /// Fewest bytes that finish `f`, given that whatever is above it is finished.
    fn rest(&self, f: &Frame) -> u32 {
        let st = f.st;
        match &self.nodes[f.node as usize] {
            Node::Root(c) => {
                if st == 0 {
                    self.min[*c as usize]
                } else {
                    0
                }
            }
            Node::Lit(b) => b.len() as u32 - f.a,
            Node::Str { min, .. } => match st {
                0 => 2 + min,
                1 => f.u as u32 + 1 + min.saturating_sub(f.a),
                2 => 2 + min.saturating_sub(f.a + 1),
                _ => (7 - st as u32) + 1 + min.saturating_sub(f.a + 1),
            },
            Node::Num { .. } => match st {
                2 | 3 | 5 | 8 => 0,
                _ => 1,
            },
            Node::Obj { props, extra } => {
                if st == OPEN {
                    return self.min[f.node as usize];
                }
                if props.is_empty() {
                    let v = extra.map_or(INF, |x| self.min[x as usize]);
                    return match st {
                        FIRST | NEXT => 1,
                        COLON => (2u32).saturating_add(v),
                        VALUE => v.saturating_add(1),
                        _ => (4u32).saturating_add(v),
                    };
                }
                let cands = |c: usize| {
                    let mut best = INF;
                    for k in c..props.len() {
                        best = best.min(self.member_cost(props, k));
                        if props[k].req {
                            break;
                        }
                    }
                    best
                };
                let c = f.c as usize;
                match st {
                    FIRST => {
                        let close = if props[c..].iter().any(|p| p.req) { INF } else { 1 };
                        close.min(cands(c))
                    }
                    COMMA => cands(c),
                    KEY => {
                        let mut best = INF;
                        for k in 0..props.len() {
                            if f.b >> k & 1 == 1 {
                                let left = props[k].key.len() as u32 - f.a;
                                best = best.min((left + 1).saturating_add(self.min[props[k].node as usize]).saturating_add(self.cost_after(props, k + 1)));
                            }
                        }
                        best
                    }
                    COLON => (1u32).saturating_add(self.min[props[c].node as usize]).saturating_add(self.cost_after(props, c + 1)),
                    VALUE => self.min[props[c].node as usize].saturating_add(self.cost_after(props, c + 1)),
                    _ => self.cost_after(props, c),
                }
            }
            Node::Arr { item, min, .. } => {
                let e = self.min[*item as usize];
                let per = e.saturating_add(1);
                match st {
                    OPEN => self.min[f.node as usize],
                    FIRST => {
                        if *min == 0 {
                            1
                        } else {
                            per.saturating_mul(*min)
                        }
                    }
                    NEXT => (1u32).saturating_add(per.saturating_mul(min.saturating_sub(f.a))),
                    _ => per.saturating_add(per.saturating_mul(min.saturating_sub(f.a + 1))),
                }
            }
            Node::Alt(_) => INF,
        }
    }

    fn act(&self, f: &mut Frame, byte: u8) -> Act {
        let ws = is_ws(byte);
        let eat_ws = |f: &mut Frame| {
            if f.ws < WS_MAX {
                f.ws += 1;
                Act::Eat
            } else {
                Act::Fail
            }
        };
        match &self.nodes[f.node as usize] {
            Node::Root(c) => {
                if f.st != 0 {
                    Act::Fail
                } else if ws {
                    eat_ws(f)
                } else {
                    f.st = 1;
                    Act::Enter(*c)
                }
            }
            Node::Lit(b) => {
                if b[f.a as usize] == byte {
                    f.a += 1;
                    if f.a as usize == b.len() {
                        Act::Done
                    } else {
                        Act::Eat
                    }
                } else {
                    Act::Fail
                }
            }
            Node::Str { min, max } => match f.st {
                0 if byte == b'"' => {
                    f.st = 1;
                    Act::Eat
                }
                0 => Act::Fail,
                1 if f.u > 0 => {
                    // The next byte's range: tighter after some lead bytes (no overlong
                    // forms, no surrogates, nothing past U+10FFFF), else 80..BF.
                    let (lo, hi) = if f.b == 0 { (0x80, 0xbf) } else { (f.b as u8, (f.b >> 8) as u8) };
                    if (lo..=hi).contains(&byte) {
                        f.u -= 1;
                        f.b = 0;
                        Act::Eat
                    } else {
                        Act::Fail
                    }
                }
                1 => match byte {
                    b'"' if f.a >= *min => Act::Done,
                    b'"' => Act::Fail,
                    0..=0x1f => Act::Fail,
                    _ if f.a >= *max => Act::Fail,
                    // Free keys are written plainly, so that equal keys are equal bytes.
                    b'\\' if f.node == self.free_key => Act::Fail,
                    b'\\' => {
                        f.st = 2;
                        Act::Eat
                    }
                    0x20..=0x7f => {
                        f.a += 1;
                        Act::Eat
                    }
                    0xc2..=0xdf | 0xe0..=0xef | 0xf0..=0xf4 => {
                        f.a += 1;
                        f.u = if byte < 0xe0 { 1 } else if byte < 0xf0 { 2 } else { 3 };
                        let (lo, hi): (u64, u64) = match byte {
                            0xe0 => (0xa0, 0xbf),
                            0xed => (0x80, 0x9f),
                            0xf0 => (0x90, 0xbf),
                            0xf4 => (0x80, 0x8f),
                            _ => (0, 0),
                        };
                        f.b = lo | hi << 8;
                        Act::Eat
                    }
                    _ => Act::Fail,
                },
                2 => match byte {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        f.a += 1;
                        f.st = 1;
                        Act::Eat
                    }
                    b'u' => {
                        f.st = 3;
                        Act::Eat
                    }
                    _ => Act::Fail,
                },
                _ => {
                    if byte.is_ascii_hexdigit() {
                        f.st += 1;
                        if f.st == 7 {
                            f.st = 1;
                            f.a += 1;
                        }
                        Act::Eat
                    } else {
                        Act::Fail
                    }
                }
            },
            Node::Num { int, neg } => {
                let digit = byte.is_ascii_digit();
                let (dot, exp) = (byte == b'.' && !int, (byte == b'e' || byte == b'E') && !int);
                let to = |f: &mut Frame, st: u8, a: u32| {
                    f.st = st;
                    f.a = a;
                    Act::Eat
                };
                match f.st {
                    0 if byte == b'-' && *neg => to(f, 1, 0),
                    0 | 1 if byte == b'0' => to(f, 2, 1),
                    0 | 1 if digit => to(f, 3, 1),
                    0 | 1 => Act::Fail,
                    2 | 3 if dot => to(f, 4, 0),
                    2 | 3 | 5 if exp => to(f, 6, 0),
                    3 if digit && f.a < INT_DIGITS => to(f, 3, f.a + 1),
                    4 if digit => to(f, 5, 1),
                    4 => Act::Fail,
                    5 if digit && f.a < FRAC_DIGITS => to(f, 5, f.a + 1),
                    6 if byte == b'+' || byte == b'-' => to(f, 7, 0),
                    6 | 7 if digit => to(f, 8, 1),
                    6 | 7 => Act::Fail,
                    8 if digit && f.a < EXP_DIGITS => to(f, 8, f.a + 1),
                    // A complete number ends at the first byte that is not part of it.
                    _ => Act::Pass,
                }
            }
            Node::Obj { props, extra } => {
                if ws && f.st != OPEN && f.st != KEY {
                    return eat_ws(f);
                }
                f.ws = 0;
                let free = props.is_empty();
                let cands = |c: usize| {
                    let mut m = 0u64;
                    for k in c..props.len() {
                        m |= 1 << k;
                        if props[k].req {
                            break;
                        }
                    }
                    m
                };
                let may_close = |c: usize| !props[c.min(props.len())..].iter().any(|p| p.req);
                match (f.st, byte) {
                    (OPEN, b'{') => {
                        f.st = FIRST;
                        f.c = 0;
                        Act::Eat
                    }
                    (FIRST, b'}') if free || may_close(0) => Act::Done,
                    (FIRST | COMMA, b'"') if free => {
                        if extra.is_none() {
                            return Act::Fail;
                        }
                        f.st = COLON;
                        Act::Enter(self.free_key)
                    }
                    (FIRST | COMMA, b'"') => {
                        let m = cands(f.c as usize);
                        if m == 0 {
                            return Act::Fail;
                        }
                        f.st = KEY;
                        f.a = 1;
                        f.b = m;
                        Act::Eat
                    }
                    (KEY, _) => {
                        let a = f.a as usize;
                        let mut m = 0u64;
                        let mut whole = None;
                        for k in 0..props.len() {
                            if f.b >> k & 1 == 1 && props[k].key.get(a) == Some(&byte) {
                                m |= 1 << k;
                                if props[k].key.len() == a + 1 {
                                    whole = Some(k);
                                }
                            }
                        }
                        if m == 0 {
                            return Act::Fail;
                        }
                        f.a += 1;
                        f.b = m;
                        if let Some(k) = whole {
                            f.st = COLON;
                            f.c = k as u32;
                        }
                        Act::Eat
                    }
                    (COLON, b':') => {
                        f.st = VALUE;
                        Act::Eat
                    }
                    (VALUE, _) => {
                        f.st = NEXT;
                        if free {
                            f.c += 1;
                            Act::Enter(extra.expect("free keys only with a value schema"))
                        } else {
                            let k = f.c as usize;
                            f.c += 1;
                            Act::Enter(props[k].node)
                        }
                    }
                    (NEXT, b',') if if free { f.b.count_ones() < 24 } else { cands(f.c as usize) != 0 } => {
                        f.st = COMMA;
                        Act::Eat
                    }
                    (NEXT, b'}') if free || may_close(f.c as usize) => Act::Done,
                    _ => Act::Fail,
                }
            }
            Node::Arr { item, min, max } => {
                if ws && f.st != OPEN {
                    return eat_ws(f);
                }
                f.ws = 0;
                match (f.st, byte) {
                    (OPEN, b'[') => {
                        f.st = FIRST;
                        Act::Eat
                    }
                    (OPEN, _) => Act::Fail,
                    (FIRST, b']') if *min == 0 => Act::Done,
                    (NEXT, b']') if f.a >= *min => Act::Done,
                    (NEXT, b',') if f.a < *max => {
                        f.st = COMMA;
                        Act::Eat
                    }
                    (NEXT, _) => Act::Fail,
                    (FIRST | COMMA, b']' | b',') => Act::Fail,
                    (FIRST | COMMA, _) if f.a < *max => {
                        f.st = NEXT;
                        f.a += 1;
                        Act::Enter(*item)
                    }
                    _ => Act::Fail,
                }
            }
            Node::Alt(_) => Act::Fail,
        }
    }

    /// Feeds `byte` to one stack (taken over and changed), adding what follows to `out`.
    fn feed_stack(&self, stack: &mut Vec<Frame>, byte: u8, out: &mut State) {
        loop {
            let Some(top) = stack.last_mut() else { return };
            let key = top.node == self.free_key;
            match self.act(top, byte) {
                Act::Eat => {
                    if key {
                        // A hash of the key's bytes so far.
                        top.c = top.c.wrapping_mul(0x0100_0193) ^ byte as u32;
                    }
                    return out.add(stack);
                }
                Act::Done => {
                    let done = stack.pop().expect("a top frame");
                    if key {
                        // No key twice in one object: each key's hash takes one of 64
                        // bits (a key whose bit is taken must be written longer).
                        let parent = stack.last_mut().expect("keys are inside objects");
                        let bit = 1u64 << (done.c.wrapping_mul(0x9e37_79b9) >> 26);
                        if parent.b & bit != 0 {
                            return;
                        }
                        parent.b |= bit;
                    }
                    return out.add(stack);
                }
                Act::Pass => {
                    stack.pop();
                }
                Act::Fail => return,
                Act::Enter(n) => return self.enter(stack, n, byte, out),
            }
        }
    }

    fn enter(&self, stack: &mut Vec<Frame>, n: u32, byte: u8, out: &mut State) {
        match &self.nodes[n as usize] {
            Node::Alt(alts) => {
                for &a in alts {
                    let mut s = stack.clone();
                    self.enter(&mut s, a, byte, out);
                }
            }
            _ => {
                stack.push(Frame::new(n));
                self.feed_stack(stack, byte, out)
            }
        }
    }

    /// `out` = `from` after `byte` (empty: the byte is not allowed).
    fn feed(&self, from: &State, byte: u8, out: &mut State, scratch: &mut Vec<Frame>) {
        out.clear();
        for s in from.stacks() {
            scratch.clear();
            scratch.extend_from_slice(s);
            self.feed_stack(scratch, byte, out);
        }
    }

    fn feed_all(&self, st: &mut State, bytes: &[u8], tmp: &mut State, scratch: &mut Vec<Frame>) -> bool {
        for &b in bytes {
            self.feed(st, b, tmp, scratch);
            core::mem::swap(st, tmp);
            if st.is_empty() {
                return false;
            }
        }
        true
    }

    /// Fewest bytes that finish the value from `st`.
    fn rest_of(&self, st: &State) -> u32 {
        st.stacks().map(|s| s.iter().fold(0u32, |acc, f| acc.saturating_add(self.rest(f)))).min().unwrap_or(INF)
    }

    /// The value is whole: nothing more is needed (a number may still go on).
    fn complete(&self, st: &State) -> bool {
        st.stacks().any(|s| match s {
            [r] => r.st == 1,
            [r, n] => r.st == 1 && matches!(self.nodes[n.node as usize], Node::Num { .. }) && matches!(n.st, 2 | 3 | 5 | 8),
            _ => false,
        })
    }

    /// The value is whole and nothing more can be added to it.
    fn closed(&self, st: &State) -> bool {
        st.stacks().any(|s| matches!(s, [r] if r.st == 1))
    }

    fn start(&self) -> State {
        let mut st = State::default();
        st.add(&[Frame::new(self.root)]);
        st
    }

    /// Whether `text` is (a start of) a value of this schema: for tests and checks.
    pub fn accepts(&self, text: &[u8], whole: bool) -> bool {
        let mut st = self.start();
        let (mut tmp, mut scratch) = (State::default(), Vec::new());
        self.feed_all(&mut st, text, &mut tmp, &mut scratch) && (!whole || self.complete(&st))
    }
}

fn calc_min(n: &Node, min: &[u32]) -> u32 {
    let m = |i: &u32| min[*i as usize];
    match n {
        Node::Root(c) => m(c),
        Node::Lit(b) => b.len() as u32,
        Node::Str { min: lo, .. } => 2 + lo,
        Node::Num { .. } => 1,
        Node::Obj { props, .. } => {
            let mut c = 2u32;
            let mut n = 0u32;
            for p in props.iter().filter(|p| p.req) {
                c = c.saturating_add(p.key.len() as u32 + 1).saturating_add(m(&p.node));
                n += 1;
            }
            c.saturating_add(n.saturating_sub(1))
        }
        Node::Arr { item, min: lo, .. } => (2u32).saturating_add(m(item).saturating_add(1).saturating_mul(*lo)).saturating_sub(if *lo > 0 { 1 } else { 0 }),
        Node::Alt(v) => v.iter().map(m).min().unwrap_or(INF),
    }
}

fn alt_cycle(nodes: &[Node], n: u32, seen: &mut [bool], depth: usize) -> bool {
    if depth > 0 && seen[n as usize] {
        return true;
    }
    let Node::Alt(v) = &nodes[n as usize] else { return false };
    seen[n as usize] = true;
    let r = v.iter().any(|&a| alt_cycle(nodes, a, seen, depth + 1));
    seen[n as usize] = false;
    r
}

const OPEN: u8 = 0;
const FIRST: u8 = 1;
const KEY: u8 = 2;
const COLON: u8 = 3;
const VALUE: u8 = 4;
const NEXT: u8 = 5;
const COMMA: u8 = 6;

enum Act {
    /// The byte was taken; the frame goes on.
    Eat,
    /// The byte was taken and ends the frame.
    Done,
    /// The frame is over without the byte: its parent gets it.
    Pass,
    Fail,
    /// The byte starts a value of this node, above this frame.
    Enter(u32),
}

/// Where one value is: its node and how far into it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Frame {
    node: u32,
    st: u8,
    /// Whitespace bytes in a row.
    ws: u8,
    /// Continuation bytes still due in a string's current character.
    u: u8,
    /// Bytes of a literal or key, characters of a string, digits, array items.
    a: u32,
    /// An object's next property (or the chosen one, before its value).
    c: u32,
    /// An object's candidate keys while one is read.
    b: u64,
}

impl Frame {
    fn new(node: u32) -> Frame {
        Frame { node, st: 0, ws: 0, u: 0, a: 0, c: 0, b: 0 }
    }
}

/// The stacks a reply may be in (several only while alternatives agree so far).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct State {
    frames: Vec<Frame>,
    ends: Vec<u32>,
}

impl State {
    fn clear(&mut self) {
        self.frames.clear();
        self.ends.clear();
    }
    fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }
    fn stacks(&self) -> impl Iterator<Item = &[Frame]> {
        let mut start = 0usize;
        self.ends.iter().map(move |&e| {
            let s = &self.frames[start..e as usize];
            start = e as usize;
            s
        })
    }
    fn add(&mut self, s: &[Frame]) {
        if self.stacks().any(|x| x == s) {
            return;
        }
        self.frames.extend_from_slice(s);
        self.ends.push(self.frames.len() as u32);
    }
    fn assign(&mut self, other: &State) {
        self.frames.clear();
        self.frames.extend_from_slice(&other.frames);
        self.ends.clear();
        self.ends.extend_from_slice(&other.ends);
    }
}

/// A tokenizer's vocabulary as the mask needs it. Made once per model.
pub struct Vocab {
    n: usize,
    off: Vec<u32>,
    bytes: Vec<u8>,
    /// Tokens that may be part of a value (text, not markup), sorted by their bytes,
    /// with how many leading bytes each shares with the one before.
    sorted: Vec<u32>,
    lcp: Vec<u16>,
    usable: Vec<u64>,
    stops: Vec<u32>,
    /// Usable tokens that are plain string text: whole UTF-8 characters, no quote,
    /// backslash or control byte.
    plain: Vec<u64>,
    /// Usable tokens a string must look at byte by byte: those not plain whose first
    /// quote, backslash or control byte is not a control byte.
    str_check: Vec<u32>,
    /// The plain tokens, with how many characters each is (for strings of bounded
    /// length).
    plain_list: Vec<u32>,
    chars: Vec<u16>,
}

fn utf8_whole(b: &[u8]) -> bool {
    core::str::from_utf8(b).is_ok()
}

impl Vocab {
    pub fn new(tok: &Tokenizer<'_>) -> Vocab {
        let n = tok.vocab();
        let words = n.div_ceil(64);
        let (mut off, mut bytes) = (Vec::with_capacity(n + 1), Vec::new());
        off.push(0u32);
        let mut usable = vec![0u64; words];
        let mut plain = vec![0u64; words];
        let mut str_check = Vec::new();
        let mut plain_list = Vec::new();
        let mut chars = vec![0u16; n];
        let mut sorted = Vec::new();
        let mut special = vec![false; n];
        for (i, s) in special.iter_mut().enumerate() {
            *s = tok.is_special(i as u32);
        }
        for id in 0..n {
            let p = tok.piece(id as u32);
            bytes.extend_from_slice(&p);
            off.push(bytes.len() as u32);
            if p.is_empty() || special[id] {
                continue;
            }
            usable[id / 64] |= 1 << (id % 64);
            sorted.push(id as u32);
            let first = p.iter().position(|&b| b == b'"' || b == b'\\' || b < 0x20);
            match first {
                None if utf8_whole(&p) => {
                    plain[id / 64] |= 1 << (id % 64);
                    plain_list.push(id as u32);
                    chars[id] = core::str::from_utf8(&p).map_or(0, |s| s.chars().count()).min(u16::MAX as usize) as u16;
                }
                Some(i) if p[i] < 0x20 => {}
                _ => str_check.push(id as u32),
            }
        }
        let piece = |id: u32| &bytes[off[id as usize] as usize..off[id as usize + 1] as usize];
        sorted.sort_unstable_by(|&a, &b| piece(a).cmp(piece(b)));
        let mut lcp = Vec::with_capacity(sorted.len());
        for i in 0..sorted.len() {
            let l = if i == 0 { 0 } else { piece(sorted[i - 1]).iter().zip(piece(sorted[i])).take_while(|(x, y)| x == y).count() };
            lcp.push(l.min(u16::MAX as usize) as u16);
        }
        let mut stops = tok.stops.clone();
        stops.sort_unstable();
        stops.dedup();
        Vocab { n, off, bytes, sorted, lcp, usable, stops, plain, str_check, plain_list, chars }
    }

    fn piece(&self, id: u32) -> &[u8] {
        let i = id as usize;
        if i >= self.n {
            return &[];
        }
        &self.bytes[self.off[i] as usize..self.off[i + 1] as usize]
    }

    fn usable(&self, id: u32) -> bool {
        (id as usize) < self.n && self.usable[id as usize / 64] >> (id % 64) & 1 == 1
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

/// Where the value starts in the reply.
#[derive(Clone, Debug)]
pub enum Start {
    /// At the first token.
    Now,
    /// After `text` (markup such as `<tool_call>`); free text before it.
    After(String),
    /// The reply is the value if it starts (after whitespace) with `text`, which is
    /// the value's own start (Llama 3's `{` for a tool call); any other start leaves
    /// the reply free.
    Lead(String),
    /// After an optional leading block (`<think>` .. `</think>`), else at once.
    Block(String, String),
}

/// What may follow the value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Then {
    /// Only the end of the reply.
    Stop,
    /// Free text again, and another value after the trigger (several tool calls).
    Free,
}

/// A constraint on one reply: compiled once per request, the vocabulary once per model.
#[derive(Clone)]
pub struct Constraint {
    pub schema: Arc<Schema>,
    pub vocab: Arc<Vocab>,
    pub start: Start,
    pub then: Then,
}

impl core::fmt::Debug for Constraint {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Constraint {{ start: {:?}, then: {:?} }}", self.start, self.then)
    }
}

enum Seen {
    /// Still free text: keep `s[from..]` as the text to look in next time.
    Wait { from: usize, in_block: bool },
    /// The value starts at `s[at..]`.
    Value(usize),
    /// The reply will not hold a value.
    Free,
}

/// JSON's whitespace.
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

fn find(s: &[u8], t: &[u8]) -> Option<usize> {
    if t.is_empty() || s.len() < t.len() {
        return None;
    }
    s.windows(t.len()).position(|w| w == t)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Waiting,
    On,
    Off,
}

/// One reply's place in its constraint, and the mask it allows next.
pub struct Live {
    c: Constraint,
    mode: Mode,
    /// Text since the constraint last waited for its trigger.
    tail: Vec<u8>,
    /// Inside a `Start::Block`'s block.
    in_block: bool,
    state: State,
    tmp: State,
    probe: State,
    scratch: Vec<Frame>,
    walk: Vec<State>,
    mask: Vec<u64>,
    /// Full masks made (the sampler's own pick was refused).
    pub masks: usize,
}

impl Live {
    pub fn new(c: &Constraint) -> Live {
        let mode = if matches!(c.start, Start::Now) { Mode::On } else { Mode::Waiting };
        let state = c.schema.start();
        Live { c: c.clone(), mode, tail: Vec::new(), in_block: false, state, tmp: State::default(), probe: State::default(), scratch: Vec::new(), walk: Vec::new(), mask: Vec::new(), masks: 0 }
    }

    /// Whether a value is being written now (its tokens are constrained).
    pub fn engaged(&self) -> bool {
        self.mode == Mode::On
    }

    /// The value is whole, nothing may follow it and nothing can be added to it: the
    /// reply is over.
    pub fn finished(&self) -> bool {
        self.mode == Mode::On && self.c.then == Then::Stop && self.c.schema.closed(&self.state)
    }

    fn is_stop(&self, id: u32) -> bool {
        self.c.vocab.stops.binary_search(&id).is_ok()
    }

    /// Fewest tokens before a value is whole, while waiting with `tail` kept: only a
    /// value after a thinking block is due in any case (`Start::Block`); the others
    /// may never come.
    fn wait_cost(&self, tail: &[u8], in_block: bool) -> usize {
        let Start::Block(open, close) = &self.c.start else { return 0 };
        let value = self.c.schema.min[self.c.schema.root as usize] as usize;
        // How much of `t` the end of `tail` already wrote.
        let done = |t: &[u8]| (0..=t.len().min(tail.len())).rev().find(|&k| tail.ends_with(&t[..k])).unwrap_or(0);
        if in_block {
            return close.len() - done(close.as_bytes()) + value;
        }
        match tail.iter().position(|b| !is_ws(*b)) {
            // Whitespace before the value: no more than inside it.
            None if tail.len() > WS_MAX as usize => usize::MAX,
            None => value,
            Some(f) => open.len() - (tail.len() - f) + close.len() + value,
        }
    }

    /// What the free text `s` (since the last wait began) says about the value.
    fn seen(&self, s: &[u8]) -> Seen {
        let first = s.iter().position(|b| !is_ws(*b));
        let after = |t: &str, from: usize| match find(&s[from..], t.as_bytes()) {
            Some(at) => Seen::Value(from + at + t.len()),
            // Keep what may still be the start of `t`.
            None => Seen::Wait { from: s.len().saturating_sub(t.len()).max(from), in_block: self.in_block },
        };
        match &self.c.start {
            Start::Now => Seen::Value(0),
            Start::After(t) => after(t, 0),
            Start::Lead(t) => match first {
                None => Seen::Wait { from: 0, in_block: false },
                Some(f) if s[f..].starts_with(t.as_bytes()) => Seen::Value(f),
                Some(f) if t.as_bytes().starts_with(&s[f..]) => Seen::Wait { from: 0, in_block: false },
                Some(_) => Seen::Free,
            },
            Start::Block(_, close) if self.in_block => after(close, 0),
            Start::Block(open, close) => match first {
                None => Seen::Wait { from: 0, in_block: false },
                Some(f) if s[f..].starts_with(open.as_bytes()) => match after(close, f + open.len()) {
                    Seen::Wait { from, .. } => Seen::Wait { from, in_block: true },
                    v => v,
                },
                Some(f) if open.as_bytes().starts_with(&s[f..]) => Seen::Wait { from: 0, in_block: false },
                Some(f) => Seen::Value(f),
            },
        }
    }

    /// Whether `bytes` may follow `from` (`None`: the value's start) while the
    /// constraint is on, and still leave a finish within `left` tokens. With
    /// `Then::Free`, bytes after a whole value are free text.
    fn run(&mut self, from: Option<&State>, bytes: &[u8], left: usize) -> bool {
        let s = self.c.schema.clone();
        let mut st = core::mem::take(&mut self.probe);
        match from {
            Some(f) => st.assign(f),
            None => st = s.start(),
        }
        let mut ok = true;
        for &b in bytes {
            if self.c.then == Then::Free && s.closed(&st) {
                break;
            }
            s.feed(&st, b, &mut self.tmp, &mut self.scratch);
            core::mem::swap(&mut st, &mut self.tmp);
            if st.is_empty() {
                ok = false;
                break;
            }
        }
        let ok = ok && s.rest_of(&st) as usize <= left;
        self.probe = st;
        ok
    }

    /// Whether token `id` may come next, with `left` tokens allowed after it.
    pub fn allows(&mut self, id: u32, left: usize) -> bool {
        match self.mode {
            Mode::Off => true,
            Mode::Waiting => {
                let v = self.c.vocab.clone();
                let p = v.piece(id);
                // Waiting for a text: only a token with its last byte can finish it.
                let last = match &self.c.start {
                    Start::After(t) => t.as_bytes().last(),
                    Start::Block(_, t) if self.in_block => t.as_bytes().last(),
                    _ => None,
                };
                let budget = matches!(self.c.start, Start::Block(..));
                // After a thinking block the value is due: the reply may not end first.
                if budget && self.is_stop(id) {
                    return false;
                }
                if p.is_empty() && !budget || last.is_some_and(|b| !p.contains(b)) && !budget {
                    return true;
                }
                let mut s = core::mem::take(&mut self.tail);
                let n = s.len();
                s.extend_from_slice(p);
                let ok = match self.seen(&s) {
                    Seen::Value(at) => {
                        let rem = s[at..].to_vec();
                        self.run(None, &rem, left)
                    }
                    Seen::Wait { from, in_block } => self.wait_cost(&s[from..], in_block) <= left,
                    Seen::Free => true,
                };
                s.truncate(n);
                self.tail = s;
                ok
            }
            Mode::On => {
                let v = self.c.vocab.clone();
                if !v.usable(id) {
                    return self.is_stop(id) && self.c.schema.complete(&self.state);
                }
                let st = core::mem::take(&mut self.state);
                let ok = self.run(Some(&st), v.piece(id), left);
                self.state = st;
                ok
            }
        }
    }

    /// Token `id` was chosen: moves past it.
    pub fn accept(&mut self, id: u32) {
        let v = self.c.vocab.clone();
        let p = v.piece(id);
        match self.mode {
            Mode::Off => {}
            Mode::Waiting => {
                self.tail.extend_from_slice(p);
                match self.seen(&self.tail) {
                    Seen::Value(at) => {
                        let rem = self.tail[at..].to_vec();
                        self.tail.clear();
                        self.in_block = false;
                        self.mode = Mode::On;
                        self.state = self.c.schema.start();
                        self.take(&rem);
                    }
                    Seen::Free => self.mode = Mode::Off,
                    Seen::Wait { from, in_block } => {
                        self.tail.drain(..from);
                        self.in_block = in_block;
                    }
                }
            }
            Mode::On => {
                if !v.usable(id) {
                    return;
                }
                self.take(p);
            }
        }
    }

    fn take(&mut self, bytes: &[u8]) {
        let s = self.c.schema.clone();
        for (i, &b) in bytes.iter().enumerate() {
            if self.c.then == Then::Free && s.closed(&self.state) {
                self.mode = Mode::Waiting;
                self.tail = bytes[i..].to_vec();
                return;
            }
            s.feed(&self.state, b, &mut self.tmp, &mut self.scratch);
            if self.tmp.is_empty() {
                // Not allowed: only reached if the caller ignored the mask. Stop
                // constraining rather than refuse everything after it.
                #[cfg(feature = "std")]
                if std::env::var("ZEBRA_GRAMMAR_DEBUG").is_ok() {
                    std::eprintln!("[grammar] refused byte {:?} of {:?}", b as char, core::str::from_utf8(bytes));
                }
                self.mode = Mode::Off;
                return;
            }
            core::mem::swap(&mut self.state, &mut self.tmp);
        }
        if self.c.then == Then::Free && s.closed(&self.state) {
            self.mode = Mode::Waiting;
            self.tail.clear();
        }
    }

    /// The tokens allowed next (bit `id` of the words), `left` tokens allowed after
    /// it. Never empty: if the budget left no way (`max_tokens` below the schema's
    /// smallest value), it is dropped for this step.
    pub fn mask(&mut self, left: usize) -> &[u64] {
        self.masks += 1;
        let v = self.c.vocab.clone();
        let words = v.n.div_ceil(64);
        self.mask.clear();
        self.mask.resize(words, 0);
        let set = |m: &mut Vec<u64>, id: u32| m[id as usize / 64] |= 1 << (id % 64);
        match self.mode {
            Mode::Off => self.mask.iter_mut().for_each(|w| *w = !0),
            Mode::Waiting => {
                for id in 0..v.n as u32 {
                    if self.allows(id, left) {
                        set(&mut self.mask, id);
                    }
                }
            }
            Mode::On => {
                self.mask_on(&v, left);
                if self.mask.iter().all(|&w| w == 0) {
                    self.mask_on(&v, usize::MAX / 2);
                }
            }
        }
        if self.mask.iter().all(|&w| w == 0) {
            for &s in &v.stops {
                if (s as usize) < v.n {
                    set(&mut self.mask, s);
                }
            }
        }
        &self.mask
    }

    fn mask_on(&mut self, v: &Vocab, left: usize) {
        let s = self.c.schema.clone();
        let set = |m: &mut Vec<u64>, id: u32| m[id as usize / 64] |= 1 << (id % 64);
        if s.complete(&self.state) {
            for &t in &v.stops {
                if (t as usize) < v.n {
                    set(&mut self.mask, t);
                }
            }
        }
        // Inside a string: plain text in bulk (by length when the string has a
        // most), the rest one by one.
        let room = match self.state.stacks().collect::<Vec<_>>().as_slice() {
            [stack] => stack.last().and_then(|f| match s.nodes[f.node as usize] {
                Node::Str { max, .. } if f.st == 1 && f.u == 0 => Some(max.saturating_sub(f.a)),
                _ => None,
            }),
            _ => None,
        };
        if let Some(room) = room.filter(|_| (s.rest_of(&self.state) as usize) <= left) {
            if room >= INF / 2 {
                for (m, p) in self.mask.iter_mut().zip(&v.plain) {
                    *m |= p;
                }
            } else {
                for &id in &v.plain_list {
                    if v.chars[id as usize] as u32 <= room {
                        set(&mut self.mask, id);
                    }
                }
            }
            let st = core::mem::take(&mut self.state);
            for &id in &v.str_check {
                if self.run(Some(&st), v.piece(id), left) {
                    set(&mut self.mask, id);
                }
            }
            self.state = st;
            return;
        }
        // Everything else: the sorted vocabulary, sharing work between tokens with the
        // same start and skipping all tokens whose start was refused.
        let free = self.c.then == Then::Free;
        if self.walk.is_empty() {
            self.walk.push(State::default());
        }
        self.walk[0].assign(&self.state);
        let mut valid = 0usize;
        let mut i = 0usize;
        let n = v.sorted.len();
        while i < n {
            let id = v.sorted[i];
            let p = v.piece(id);
            let mut d = (v.lcp[i] as usize).min(valid).min(p.len());
            let mut ok = true;
            let mut closed_early = false;
            while d < p.len() {
                if free && s.closed(&self.walk[d]) {
                    closed_early = true;
                    break;
                }
                if self.walk.len() <= d + 1 {
                    self.walk.push(State::default());
                }
                let (a, b) = self.walk.split_at_mut(d + 1);
                s.feed(&a[d], p[d], &mut b[0], &mut self.scratch);
                if b[0].is_empty() {
                    ok = false;
                    break;
                }
                d += 1;
            }
            valid = d;
            if ok {
                if closed_early || s.rest_of(&self.walk[d]) as usize <= left {
                    set(&mut self.mask, id);
                }
                i += 1;
            } else {
                // Every later token that starts with these d + 1 bytes is refused too.
                i += 1;
                while i < n && v.lcp[i] as usize > d {
                    i += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema(s: &str) -> Schema {
        Schema::compile(&Json::parse(s).unwrap()).unwrap()
    }

    #[test]
    fn objects_in_order_with_optional_keys() {
        let s = schema(r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"},"c":{"type":"boolean"}},"required":["a","c"]}"#);
        assert!(s.accepts(br#"{"a":1,"c":true}"#, true));
        assert!(s.accepts(" { \"a\" : -12 , \"b\" : \"x\\\"y\\u00e9\u{e9}\" , \"c\" : false }".as_bytes(), true));
        assert!(!s.accepts(br#"{"a":1}"#, true));
        assert!(!s.accepts(br#"{"c":true,"a":1}"#, false));
        assert!(!s.accepts(br#"{"a":1.5"#, false));
        assert!(!s.accepts(br#"{"a":01"#, false));
        assert!(s.accepts(br#"{"a":1,"c":true}"#, true));
        assert!(!s.accepts(br#"{"a":1,"c":true} "#, false));
    }

    #[test]
    fn enums_arrays_refs_and_any() {
        let s = schema(r##"{"$defs":{"t":{"type":"object","properties":{"v":{"enum":["x","y",3]},"kids":{"type":"array","items":{"$ref":"#/$defs/t"},"maxItems":2}},"required":["v"]}},"$ref":"#/$defs/t"}"##);
        assert!(s.accepts(br#"{"v":"x","kids":[{"v":3},{"v":"y","kids":[]}]}"#, true));
        assert!(!s.accepts(br#"{"v":"z"#, false));
        assert!(!s.accepts(br#"{"v":"x","kids":[{"v":3},{"v":3},"#, false));
        let any = Schema::any_object();
        assert!(any.accepts(br#"{"k":[1,{"x":null},"s",-0.5e+3,true]}"#, true));
        assert!(!any.accepts(b"[1]", false));
        let st = schema(r#"{"type":"string","minLength":2,"maxLength":3}"#);
        assert!(st.accepts(br#""ab""#, true) && st.accepts("\"\u{e9}\u{e9}\u{e9}\"".as_bytes(), true));
        assert!(!st.accepts(br#""a""#, true) && !st.accepts(br#""abcd"#, false));
        assert!(!st.accepts(b"\"a\xff", false));
        // Only well-formed UTF-8: no overlong forms, surrogates or lone continuations.
        for bad in [&b"\"\xe0\x80\x80"[..], b"\"\xed\xa0\x80", b"\"\xf4\x90\x80\x80", b"\"\x80", b"\"\xc0\xaf"] {
            assert!(!Schema::any_object().accepts(&[b"{\"k\":", bad].concat(), false), "{bad:?}");
        }
        assert!(Schema::any_object().accepts("{\"k\":\"\u{e9}\u{fffd}\u{10ffff}\u{1f600}\"}".as_bytes(), true));
        let n = schema(r#"{"type":["integer","null"],"minimum":0}"#);
        assert!(n.accepts(b"12", true) && n.accepts(b"null", true) && !n.accepts(b"-1", false));
    }

    #[test]
    fn rest_is_the_shortest_finish() {
        let s = schema(r#"{"type":"object","properties":{"a":{"type":"string","minLength":2},"b":{"type":"array","items":{"type":"integer"},"minItems":2},"o":{"type":"null"}},"required":["a","b"]}"#);
        let shortest = br#"{"a":"xx","b":[0,0]}"#;
        assert_eq!(s.min[s.root as usize] as usize, shortest.len());
        // After every prefix of a long value, the shortest finish has that many bytes.
        let long = br#"{ "a" : "hello", "b" : [ 12, 3, 4 ] , "o": null }"#;
        let (mut st, mut tmp, mut sc) = (s.start(), State::default(), Vec::new());
        for (i, &b) in long.iter().enumerate() {
            let r = s.rest_of(&st);
            assert!(r < INF, "at {i}");
            s.feed(&st, b, &mut tmp, &mut sc);
            core::mem::swap(&mut st, &mut tmp);
            assert!(!st.is_empty(), "refused at {i}");
        }
        assert_eq!(s.rest_of(&st), 0);
    }
}
