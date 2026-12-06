// SPDX-License-Identifier: GPL-3.0-only
//! Constrained decoding over HTTP: the 200 requests of tests/data/toolcalls.json
//! (tools with `tool_choice` required, named or auto, and `response_format`
//! `json_schema`), streamed and not, greedy and sampled, with and without drafting, on
//! two tiny random-weight chat models (ChatML and Llama 3 templates). A random model
//! tries every way out of the schema; every tool call and every JSON reply must still
//! be valid. The check is a JSON Schema validator written here, apart from the mask's
//! own code. On a Mac the server samples from GPU logits, elsewhere from the CPU's.
//!
//! Fixtures: `python3 scripts/make_chat_fixtures.py`.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use zebra::json::Json;

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn post(port: u16, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(s, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    let mut rest = out.as_str();
    loop {
        let code: u16 = rest.split_whitespace().nth(1).and_then(|c| c.parse().ok()).expect("status line");
        let at = rest.find("\r\n\r\n").expect("no body") + 4;
        if code != 102 {
            return (code, rest[at..].to_string());
        }
        rest = &rest[at..];
    }
}

fn serve(model: &str, flags: &[&str]) -> Option<(Server, u16)> {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../zebra/tests/fixtures");
    let model = fixtures.join(model);
    if !model.exists() {
        assert!(std::env::var("ZEBRA_FIXTURES_REQUIRED").as_deref() != Ok("1"), "{} missing: run scripts/make_chat_fixtures.py", model.display());
        return None;
    }
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let runner = std::env::vars().find(|(k, _)| k.starts_with("CARGO_TARGET_") && k.ends_with("_RUNNER")).map(|(_, v)| v);
    let mut cmd = match &runner {
        Some(r) => {
            let mut parts = r.split_whitespace();
            let mut c = Command::new(parts.next().expect("empty runner"));
            c.args(parts).arg(env!("CARGO_BIN_EXE_zebra"));
            c
        }
        None => Command::new(env!("CARGO_BIN_EXE_zebra")),
    };
    let child = cmd.args(["serve", model.to_str().unwrap(), "--port", &port.to_string(), "-c", "4096", "--no-cache"]).args(flags).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    let server = Server(child);
    let t = Instant::now();
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(t.elapsed() < Duration::from_secs(60), "server did not start");
        std::thread::sleep(Duration::from_millis(50));
    }
    Some((server, port))
}

/// A JSON Schema validator for the keywords the fixture uses, written from the spec.
fn valid(v: &Json, s: &Json, root: &Json) -> Result<(), String> {
    if let Some(r) = s.get("$ref").and_then(|r| r.str()) {
        let mut at = root;
        for part in r.trim_start_matches('#').split('/').filter(|p| !p.is_empty()) {
            at = at.get(part).ok_or(format!("bad $ref {r}"))?;
        }
        return valid(v, at, root);
    }
    if let Some(c) = s.get("const") {
        if !same(v, c) {
            return Err(format!("{} is not the const {}", v.to_string(), c.to_string()));
        }
    }
    if let Some(e) = s.get("enum").and_then(|e| e.arr()) {
        if !e.iter().any(|x| same(v, x)) {
            return Err(format!("{} is not in the enum", v.to_string()));
        }
    }
    if let Some(list) = s.get("anyOf").and_then(|a| a.arr()) {
        if !list.iter().any(|x| valid(v, x, root).is_ok()) {
            return Err(format!("{} matches no anyOf", v.to_string()));
        }
    }
    if let Some(list) = s.get("oneOf").and_then(|a| a.arr()) {
        let n = list.iter().filter(|x| valid(v, x, root).is_ok()).count();
        if n != 1 {
            return Err(format!("{} matches {n} of oneOf", v.to_string()));
        }
    }
    let types: Vec<&str> = match s.get("type") {
        Some(Json::Str(t)) => vec![t.as_str()],
        Some(Json::Arr(a)) => a.iter().filter_map(|t| t.str()).collect(),
        _ => vec![],
    };
    let is = |t: &str| match (t, v) {
        ("null", Json::Null) | ("boolean", Json::Bool(_)) | ("number", Json::Num(_)) | ("string", Json::Str(_)) | ("array", Json::Arr(_)) | ("object", Json::Obj(_)) => true,
        ("integer", Json::Num(n)) => n.fract() == 0.0,
        _ => false,
    };
    if !types.is_empty() && !types.iter().any(|t| is(t)) {
        return Err(format!("{} is not of type {types:?}", v.to_string()));
    }
    let num = |k: &str| s.get(k).and_then(|x| x.num());
    match v {
        Json::Num(n) => {
            if num("minimum").is_some_and(|m| *n < m) {
                return Err(format!("{n} is below the minimum"));
            }
        }
        Json::Str(t) => {
            let len = t.chars().count() as f64;
            if num("minLength").is_some_and(|m| len < m) || num("maxLength").is_some_and(|m| len > m) {
                return Err(format!("{t:?} has the wrong length"));
            }
        }
        Json::Arr(a) => {
            let len = a.len() as f64;
            if num("minItems").is_some_and(|m| len < m) || num("maxItems").is_some_and(|m| len > m) {
                return Err(format!("{} items is the wrong count", a.len()));
            }
            if let Some(items) = s.get("items") {
                for x in a {
                    valid(x, items, root)?;
                }
            }
        }
        Json::Obj(kv) => {
            for r in s.get("required").and_then(|r| r.arr()).unwrap_or(&[]) {
                let r = r.str().unwrap();
                if !kv.iter().any(|(k, _)| k == r) {
                    return Err(format!("required {r} missing"));
                }
            }
            let props = s.get("properties");
            for (i, (k, x)) in kv.iter().enumerate() {
                if kv[..i].iter().any(|(k2, _)| k2 == k) {
                    return Err(format!("key {k} twice"));
                }
                match props.and_then(|p| p.get(k)) {
                    Some(ps) => valid(x, ps, root)?,
                    None => match s.get("additionalProperties") {
                        Some(Json::Bool(false)) => return Err(format!("key {k} not allowed")),
                        Some(ap @ Json::Obj(_)) => valid(x, ap, root)?,
                        _ => {}
                    },
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn same(a: &Json, b: &Json) -> bool {
    match (a, b) {
        (Json::Num(x), Json::Num(y)) => x == y,
        _ => a == b,
    }
}

/// (content, tool calls as (name, arguments text), finish reason) of a reply,
/// streamed or not.
fn reply(body: &str, streamed: bool) -> (String, Vec<(String, String)>, String) {
    let calls_of = |c: &Json| -> Vec<(String, String)> {
        c.arr()
            .unwrap_or(&[])
            .iter()
            .map(|t| {
                let f = t.get("function").unwrap();
                (f.get("name").unwrap().str().unwrap().to_string(), f.get("arguments").unwrap().str().unwrap().to_string())
            })
            .collect()
    };
    if !streamed {
        let v = Json::parse(body).unwrap_or_else(|e| panic!("{e}: {body}"));
        let c = &v.get("choices").unwrap().arr().unwrap()[0];
        let m = c.get("message").unwrap();
        let content = m.get("content").and_then(|t| t.str()).unwrap_or("").to_string();
        let calls = m.get("tool_calls").map(calls_of).unwrap_or_default();
        return (content, calls, c.get("finish_reason").unwrap().str().unwrap().to_string());
    }
    let (mut content, mut calls, mut finish) = (String::new(), Vec::new(), String::new());
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else { continue };
        if data == "[DONE]" {
            break;
        }
        let v = Json::parse(data).unwrap();
        let c = &v.get("choices").unwrap().arr().unwrap()[0];
        let d = c.get("delta").unwrap();
        if let Some(t) = d.get("content").and_then(|t| t.str()) {
            content.push_str(t);
        }
        if let Some(t) = d.get("tool_calls") {
            calls.extend(calls_of(t));
        }
        if let Some(f) = c.get("finish_reason").and_then(|f| f.str()) {
            finish = f.into();
        }
    }
    (content, calls, finish)
}

fn tool_schema<'a>(req: &'a Json, name: &str) -> Option<Option<&'a Json>> {
    let tools = req.get("tools")?.arr()?;
    let f = tools.iter().map(|t| t.get("function").unwrap()).find(|f| f.get("name").and_then(|n| n.str()) == Some(name))?;
    Some(f.get("parameters"))
}

fn run_cases(model: &str, flags: &[&str]) {
    let Some((_server, port)) = serve(model, flags) else { return };
    let text = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/toolcalls.json")).unwrap();
    let cases = Json::parse(&text).unwrap();
    let cases = cases.arr().unwrap();
    assert_eq!(cases.len(), 200);
    let (mut checked, mut calls_seen, mut bad) = (0, 0, Vec::new());
    for (i, req) in cases.iter().enumerate() {
        let streamed = req.get("stream").and_then(|s| s.bool()).unwrap_or(false);
        let (code, body) = post(port, &req.to_string());
        assert_eq!(code, 200, "case {i}: {body}");
        let (content, calls, finish) = reply(&body, streamed);
        let choice = req.get("tool_choice");
        let forced = matches!(choice, Some(Json::Str(s)) if s == "required") || matches!(choice, Some(Json::Obj(_)));
        let mut fail = |why: String| bad.push(format!("case {i} ({model}): {why}\n  content {content:?}\n  calls {calls:?}"));
        if let Some(rf) = req.get("response_format") {
            let schema = rf.get("json_schema").unwrap().get("schema").unwrap();
            match Json::parse(content.trim()) {
                Ok(v) => {
                    if let Err(e) = valid(&v, schema, schema) {
                        fail(e)
                    }
                }
                Err(e) => fail(format!("content is not JSON: {e}")),
            }
            checked += 1;
            continue;
        }
        if forced && (calls.is_empty() || finish != "tool_calls") {
            fail(format!("no tool call (finish {finish})"));
            continue;
        }
        if let Some(n) = choice.and_then(|c| c.get("function")).and_then(|f| f.get("name")).and_then(|n| n.str()) {
            if calls.iter().any(|(name, _)| name != n) {
                fail(format!("called another tool than {n}"));
            }
        }
        for (name, args) in &calls {
            calls_seen += 1;
            let Some(schema) = tool_schema(req, name) else {
                fail(format!("no tool {name}"));
                continue;
            };
            match Json::parse(args) {
                Ok(v @ Json::Obj(_)) => {
                    if let Some(s) = schema {
                        if let Err(e) = valid(&v, s, s) {
                            fail(format!("{name}: {e}"));
                        }
                    }
                }
                Ok(_) => fail(format!("{name}: arguments are not an object")),
                Err(e) => fail(format!("{name}: arguments are not JSON: {e}")),
            }
        }
        checked += 1;
    }
    assert!(bad.is_empty(), "{} of 200 invalid:\n{}", bad.len(), bad.join("\n"));
    assert_eq!(checked, 200);
    assert!(calls_seen >= 160, "only {calls_seen} tool calls made");
    eprintln!("{model} {flags:?}: 200 of 200 replies valid, {calls_seen} tool calls");
}

#[test]
fn chatml_tool_calls_are_valid() {
    run_cases("tiny-chatml.gguf", &[]);
}

#[test]
fn llama3_tool_calls_are_valid() {
    run_cases("tiny-llama3.gguf", &[]);
}

/// On a Mac the default device is the GPU: the CPU's sampling path as well.
#[cfg(target_os = "macos")]
#[test]
fn chatml_tool_calls_are_valid_on_the_cpu() {
    run_cases("tiny-chatml.gguf", &["--cpu"]);
}

#[test]
fn bad_schemas_are_refused() {
    let Some((_server, port)) = serve("tiny-chatml.gguf", &[]) else { return };
    let ask = |extra: &str| post(port, &format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":8{extra}}}"#));
    assert_eq!(ask(r#","response_format":{"type":"json_schema","json_schema":{"schema":{"type":"strange"}}}"#).0, 400);
    assert_eq!(ask(r#","response_format":{"type":"yaml"}"#).0, 400);
    assert_eq!(ask(r#","tool_choice":"required""#).0, 400);
    assert_eq!(ask(r#","tools":[{"type":"function","function":{"name":"a"}}],"tool_choice":{"type":"function","function":{"name":"b"}}"#).0, 400);
    let (code, body) = ask(r#","response_format":{"type":"json_object"},"temperature":1.5,"max_tokens":40"#);
    assert_eq!(code, 200);
    let (content, _, _) = reply(&body, false);
    assert!(matches!(Json::parse(content.trim()), Ok(Json::Obj(_))), "{content:?}");
}
