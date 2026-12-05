// SPDX-License-Identifier: GPL-3.0-only
//! `zebra serve MODEL.gguf [--host 127.0.0.1] [--port 8080] [-c CTX] [-t THREADS]`
//!
//! An OpenAI-compatible HTTP/1.1 server over std only:
//!   GET  /health, /v1/models
//!   POST /v1/chat/completions   (messages, tools, stream, temperature, top_p, top_k,
//!                                max_tokens / max_completion_tokens, stop, seed)
//!   POST /v1/completions        (prompt, same sampling fields)
//! Both take `"crafts": ["ID", {"id": "ID", "scale": 0.5}]`: the LoRA adapters,
//! of those the server was started with (`--craft ID=DIR`, `--crafts DIR`), that
//! this request runs with. A request without the field runs the bare model.
//! One model, one generation at a time (requests queue); the KV cache is reused when
//! a request extends the previous conversation. Every connection has its own thread.
//! A client that hangs up (while queued, while its prompt is read, or while the reply
//! is made) is noticed and its work is dropped, so it never holds up the next one;
//! each request also has a time limit (`--timeout SECS`, default 600). One log line
//! per request goes to stderr.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, TryLockError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use zebra::chat::{self, Family, Message};
use zebra::host::Threads;
use zebra::json::Json;
use zebra::lora::{Adapter, Mount};
use zebra::session::{Finish, Params, Session};

pub struct Server {
    /// One session per request that may run at the same time (--parallel).
    pub sessions: Vec<Mutex<Session<'static, 'static>>>,
    pub pool: Threads,
    pub family: Family,
    pub model_id: String,
    /// Tokens of context (prompt plus answer), reported in /v1/models.
    pub ctx: usize,
    /// Longest a request may take, queueing included.
    pub timeout: Duration,
    pub served: AtomicUsize,
    /// Whether ChatML models may think when a request does not say (`--no-think` sets false).
    pub think: bool,
    /// The adapters requests may mount, by id.
    pub crafts: Vec<std::sync::Arc<Adapter>>,
    /// Crafts mounted for requests that send no `crafts` field (`--mount ID[=SCALE]`).
    pub mount_default: Vec<Mount>,
    /// EGM organs (`--organ`), reached at /v1/organs.
    pub organs: Vec<crate::organs::Organ>,
}

/// Watches whether the client is still there, without blocking or taking data.
///
/// A read EOF alone is not proof: a client may half-close (shut down its sending side)
/// and still wait for the reply. So on EOF we write something harmless — a
/// `102 Processing` interim response before the reply's headers, an SSE comment after
/// them — at most once a second; a client that really left answers with a reset, and
/// the write or the next look fails.
struct Probe {
    s: TcpStream,
    headers_sent: std::cell::Cell<bool>,
    last_ping: std::cell::Cell<Option<Instant>>,
    /// The last keep-alive comment on a stream (see `gone`).
    last_keep: std::cell::Cell<Instant>,
}

/// How often a stream says something while the model reads the prompt or holds back
/// text that may be a tool call. Some network stacks drop a connection that hears
/// nothing for 30 s (SexOS's does, and so do many proxies); a comment line keeps it.
const KEEP_ALIVE: Duration = Duration::from_secs(10);

impl Probe {
    fn new(s: &TcpStream) -> Option<Probe> {
        Some(Probe { s: s.try_clone().ok()?, headers_sent: std::cell::Cell::new(false), last_ping: std::cell::Cell::new(None), last_keep: std::cell::Cell::new(Instant::now()) })
    }

    fn gone(&self) -> bool {
        if self.headers_sent.get() && self.last_keep.get().elapsed() >= KEEP_ALIVE {
            self.last_keep.set(Instant::now());
            if (&self.s).write_all(b": keep-alive\n\n").is_err() {
                return true;
            }
        }
        if self.s.set_nonblocking(true).is_err() {
            return true;
        }
        let mut b = [0u8; 1];
        let r = self.s.peek(&mut b);
        let _ = self.s.set_nonblocking(false);
        match r {
            Ok(0) => {
                if self.last_ping.get().is_some_and(|t| t.elapsed() < Duration::from_secs(1)) {
                    return false;
                }
                self.last_ping.set(Some(Instant::now()));
                let ping: &[u8] = if self.headers_sent.get() { b": ping\n\n" } else { b"HTTP/1.1 102 Processing\r\n\r\n" };
                (&self.s).write_all(ping).is_err()
            }
            Ok(_) => false,
            Err(e) => !matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted),
        }
    }
}

/// What one request did, for its log line.
#[derive(Default)]
struct Note {
    status: u16,
    prompt: usize,
    cached: usize,
    made: usize,
    finish: &'static str,
    queued_ms: u128,
}

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_request(stream: &mut BufReader<TcpStream>) -> Option<Request> {
    let mut line = String::new();
    stream.read_line(&mut line).ok()?;
    let mut parts = line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        if stream.read_line(&mut h).ok()? == 0 {
            return None;
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().ok()?;
            }
        }
    }
    if len > 64 << 20 {
        return None;
    }
    let mut body = vec![0u8; len];
    stream.read_exact(&mut body).ok()?;
    Some(Request { method, path, body })
}

fn respond(s: &mut TcpStream, code: u16, body: &str) {
    let reason = match code {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let _ = write!(
        s,
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
}

fn error(s: &mut TcpStream, code: u16, msg: &str) {
    let e = Json::obj(vec![("error", Json::obj(vec![("message", Json::s(msg)), ("type", Json::s("invalid_request_error"))]))]);
    respond(s, code, &e.to_string());
}

fn now() -> usize {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as usize).unwrap_or(0)
}

fn params(b: &Json) -> Params {
    let mut p = Params::default();
    let f = |k: &str| b.get(k).and_then(|v| v.num());
    if let Some(v) = f("temperature") {
        p.temperature = v as f32;
    }
    if let Some(v) = f("top_p") {
        p.top_p = v as f32;
    }
    if let Some(v) = f("top_k") {
        p.top_k = v as usize;
    }
    if let Some(v) = f("min_p") {
        p.min_p = v as f32;
    }
    if let Some(v) = f("repeat_penalty") {
        p.repeat_penalty = v as f32;
    }
    if let Some(v) = f("seed") {
        p.seed = v as u64;
    }
    // Zebra extension: most guessed tokens per check pass (0 = no speculative decoding).
    if let Some(v) = f("draft") {
        p.draft = (v as usize).min(32);
    }
    if let Some(v) = f("max_completion_tokens").or_else(|| f("max_tokens")) {
        p.max_tokens = v as usize;
    }
    match b.get("stop") {
        Some(Json::Str(s)) => p.stop.push(s.clone()),
        Some(Json::Arr(a)) => p.stop.extend(a.iter().filter_map(|v| v.str()).map(String::from)),
        _ => {}
    }
    p
}

fn finish_str(f: Finish, tools: bool) -> &'static str {
    match f {
        // Cancelled here means the time limit ran out: the reply was cut short.
        Finish::Length | Finish::Cancelled => "length",
        _ if tools => "tool_calls",
        _ => "stop",
    }
}

fn usage(o: &zebra::session::Outcome) -> Json {
    Json::obj(vec![
        ("prompt_tokens", o.prompt_tokens.into()),
        ("completion_tokens", o.completion_tokens.into()),
        ("total_tokens", (o.prompt_tokens + o.completion_tokens).into()),
        ("prompt_tokens_details", Json::obj(vec![("cached_tokens", o.cached_tokens.into())])),
    ])
}

fn tool_calls_json(calls: &[chat::ToolCall], with_index: bool) -> Json {
    Json::Arr(
        calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut v = vec![
                    ("id", Json::s(&c.id)),
                    ("type", Json::s("function")),
                    ("function", Json::obj(vec![("name", Json::s(&c.name)), ("arguments", Json::s(&c.arguments))])),
                ];
                if with_index {
                    v.insert(0, ("index", i.into()));
                }
                Json::obj(v)
            })
            .collect(),
    )
}

impl Server {
    /// The adapters a request asks for: `"crafts"` is a list of ids, or of
    /// `{"id", "scale"}` (scale 1 = as trained). An id the server does not hold
    /// is an error, never the bare model in its place.
    fn mounts(&self, b: &Json) -> Result<Vec<Mount>, String> {
        let list = match b.get("crafts") {
            None | Some(Json::Null) => return Ok(self.mount_default.clone()),
            Some(Json::Arr(a)) => a,
            Some(_) => return Err("crafts must be a list".into()),
        };
        let mut out: Vec<Mount> = Vec::new();
        for c in list {
            let (id, scale) = match c {
                Json::Str(s) => (s.as_str(), 1.0),
                _ => (c.get("id").and_then(|v| v.str()).ok_or("each craft is an id or {\"id\", \"scale\"}")?, c.get("scale").and_then(|v| v.num()).unwrap_or(1.0) as f32),
            };
            let adapter = self.crafts.iter().find(|a| a.id == id).ok_or_else(|| format!("craft {id} is not loaded on this server"))?;
            if out.iter().any(|m| m.adapter.id == id) {
                return Err(format!("craft {id} is listed twice"));
            }
            if !scale.is_finite() {
                return Err(format!("craft {id}: scale must be a number"));
            }
            out.push(Mount { adapter: adapter.clone(), scale });
        }
        Ok(out)
    }

    fn handle(&self, mut stream: TcpStream) {
        let n = self.served.fetch_add(1, Ordering::Relaxed) + 1;
        let peer = stream.peer_addr().map(|a| a.to_string()).unwrap_or_else(|_| "?".into());
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
        let _ = stream.set_nodelay(true);
        let Ok(clone) = stream.try_clone() else { return };
        let mut reader = BufReader::new(clone);
        let Some(req) = read_request(&mut reader) else {
            eprintln!("[zebra] #{n} {peer} unreadable request, closed");
            return;
        };
        let start = Instant::now();
        let path = req.path.split('?').next().unwrap_or("").to_string();
        let mut note = Note { status: 200, finish: "", ..Note::default() };
        match (req.method.as_str(), path.as_str()) {
            ("OPTIONS", _) => {
                note.status = 204;
                respond(&mut stream, 204, "")
            }
            ("GET", "/health") => respond(&mut stream, 200, "{\"status\":\"ok\"}"),
            ("GET", "/v1/models") | ("GET", "/models") => {
                let m = Json::obj(vec![
                    ("object", Json::s("list")),
                    ("data", Json::Arr(vec![Json::obj(vec![("id", Json::s(&self.model_id)), ("object", Json::s("model")), ("created", now().into()), ("owned_by", Json::s("zebra")), ("context_length", self.ctx.into()), ("crafts", Json::Arr(self.crafts.iter().map(|c| Json::s(&c.id)).collect()))])])),
                ]);
                respond(&mut stream, 200, &m.to_string());
            }
            ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => self.chat(&mut stream, &req.body, true, start, &mut note),
            ("POST", "/v1/completions") | ("POST", "/completions") => self.chat(&mut stream, &req.body, false, start, &mut note),
            ("GET", "/v1/organs") => {
                let data = Json::Arr(self.organs.iter().map(crate::organs::describe).collect());
                respond(&mut stream, 200, &Json::obj(vec![("object", Json::s("list")), ("data", data)]).to_string());
            }
            ("POST", p) if p.starts_with("/v1/organs/") => self.organ(&mut stream, &p["/v1/organs/".len()..], &req.body, &mut note),
            _ => {
                note.status = 404;
                error(&mut stream, 404, "no such endpoint")
            }
        }
        let ms = start.elapsed().as_millis();
        if note.finish.is_empty() {
            eprintln!("[zebra] #{n} {peer} {} {path} -> {} in {ms} ms", req.method, note.status);
        } else {
            let gen_ms = ms.saturating_sub(note.queued_ms).max(1);
            eprintln!(
                "[zebra] #{n} {peer} {} {path} -> {} {}: prompt {} (cached {}), reply {} tokens, queued {} ms, total {ms} ms ({:.1} tok/s)",
                req.method,
                note.status,
                note.finish,
                note.prompt,
                note.cached,
                note.made,
                note.queued_ms,
                note.made as f64 * 1000.0 / gen_ms as f64
            );
        }
    }

    /// `POST /v1/organs/ID/settle` or `/v1/organs/ID/layout` (see `organs.rs`). Organs
    /// are small and run on the request's own thread, beside any chat in progress.
    fn organ(&self, stream: &mut TcpStream, rest: &str, body: &[u8], note: &mut Note) {
        let Some((id, op)) = rest.split_once('/') else {
            note.status = 404;
            return error(stream, 404, "use /v1/organs/ID/settle or /v1/organs/ID/layout");
        };
        let Some(x) = self.organs.iter().find(|o| o.id == id) else {
            note.status = 404;
            return error(stream, 404, &format!("no organ {id:?} (start zebra serve with --organ {id}=FILE)"));
        };
        let b = match std::str::from_utf8(body).ok().map(Json::parse) {
            Some(Ok(b)) => b,
            _ => {
                note.status = 400;
                return error(stream, 400, "body must be JSON");
            }
        };
        let r = match op {
            "settle" => crate::organs::settle(&x.organ, &b),
            "layout" => crate::organs::layout(&x.organ, &b),
            _ => {
                note.status = 404;
                return error(stream, 404, "use settle or layout");
            }
        };
        match r {
            Ok(j) => respond(stream, 200, &j.to_string()),
            Err(e) => {
                note.status = 400;
                error(stream, 400, &e)
            }
        }
    }

    fn chat(&self, stream: &mut TcpStream, body: &[u8], is_chat: bool, start: Instant, note: &mut Note) {
        note.status = 400;
        let Ok(text) = std::str::from_utf8(body) else { return error(stream, 400, "body is not UTF-8") };
        let b = match Json::parse(text) {
            Ok(b) => b,
            Err(e) => return error(stream, 400, &format!("bad JSON: {e}")),
        };
        let tools: Vec<Json> = b.get("tools").and_then(|t| t.arr()).map(|a| a.to_vec()).unwrap_or_default();
        let tools_off = matches!(b.get("tool_choice"), Some(Json::Str(s)) if s == "none");
        let tools: &[Json] = if tools_off { &[] } else { &tools };
        let prompt = if is_chat {
            let Some(msgs) = b.get("messages").and_then(|m| m.arr()) else { return error(stream, 400, "messages is required") };
            let msgs: Vec<Message> = msgs.iter().map(Message::from_json).collect();
            // Same switch as the Qwen3 template and vLLM/mlx-lm servers:
            // chat_template_kwargs.enable_thinking (or a top-level enable_thinking).
            let think = b
                .get("chat_template_kwargs")
                .and_then(|k| k.get("enable_thinking"))
                .or_else(|| b.get("enable_thinking"))
                .and_then(|v| v.bool())
                .unwrap_or(self.think);
            let mut p = chat::render(self.family, &msgs, tools, true);
            if !think && self.family == Family::ChatMl {
                p.push_str(chat::NO_THINK);
            }
            p
        } else {
            match b.get("prompt") {
                Some(Json::Str(s)) => s.clone(),
                _ => return error(stream, 400, "prompt is required"),
            }
        };
        let p = params(&b);
        let mounts = match self.mounts(&b) {
            Ok(m) => m,
            Err(e) => return error(stream, 400, &e),
        };
        let streaming = b.get("stream").and_then(|v| v.bool()).unwrap_or(false);
        let id = format!("chatcmpl-{}", now());
        let (object, chunk_object) = if is_chat { ("chat.completion", "chat.completion.chunk") } else { ("text_completion", "text_completion") };
        // Wait our turn, but not for a client that has left or past the time limit.
        let deadline = start + self.timeout;
        let Some(probe) = Probe::new(stream) else { return };
        let mut session = 'got: loop {
            for slot in &self.sessions {
                match slot.try_lock() {
                    Ok(g) => break 'got g,
                    Err(TryLockError::Poisoned(e)) => break 'got e.into_inner(),
                    Err(TryLockError::WouldBlock) => {}
                }
            }
            if probe.gone() {
                note.status = 499;
                note.finish = "client left while queued";
                return;
            }
            if Instant::now() >= deadline {
                note.status = 503;
                note.finish = "timed out while queued";
                return error(stream, 503, "server busy: timed out waiting for the model");
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        note.queued_ms = start.elapsed().as_millis();
        if let Err(e) = session.mount(mounts) {
            return error(stream, 400, e);
        }
        note.status = 200;
        let why = std::cell::Cell::new("");
        let alive = || {
            if probe.gone() {
                why.set("client left");
                false
            } else if Instant::now() >= deadline {
                why.set("timed out");
                false
            } else {
                true
            }
        };
        let mut record = |o: &zebra::session::Outcome| {
            note.prompt = o.prompt_tokens;
            note.cached = o.cached_tokens;
            note.made = o.completion_tokens;
            // A cancel noticed only in the final flush still counts as one.
            note.finish = match why.get() {
                "" if o.finish == Finish::Cancelled => "cancelled",
                "" => finish_str(o.finish, false),
                w => {
                    if w == "client left" {
                        note.status = 499;
                    }
                    w
                }
            };
        };
        if !streaming {
            let o = session.complete_while(&self.pool, &prompt, &p, |_| alive(), &mut || alive());
            record(&o);
            if why.get() == "client left" {
                return;
            }
            let choice = if is_chat {
                let r = chat::parse_reply(&o.text, !tools.is_empty());
                let mut msg = vec![("role", Json::s("assistant")), ("content", if r.content.is_empty() && !r.tool_calls.is_empty() { Json::Null } else { Json::s(&r.content) })];
                if !r.reasoning.is_empty() {
                    msg.push(("reasoning_content", Json::s(&r.reasoning)));
                }
                let has_calls = !r.tool_calls.is_empty();
                if has_calls {
                    msg.push(("tool_calls", tool_calls_json(&r.tool_calls, false)));
                }
                Json::obj(vec![("index", 0usize.into()), ("message", Json::obj(msg)), ("finish_reason", Json::s(finish_str(o.finish, has_calls)))])
            } else {
                Json::obj(vec![("index", 0usize.into()), ("text", Json::s(&o.text)), ("finish_reason", Json::s(finish_str(o.finish, false)))])
            };
            let out = Json::obj(vec![
                ("id", Json::s(&id)),
                ("object", Json::s(object)),
                ("created", now().into()),
                ("model", Json::s(&self.model_id)),
                ("choices", Json::Arr(vec![choice])),
                ("usage", usage(&o)),
            ]);
            return respond(stream, 200, &out.to_string());
        }
        probe.headers_sent.set(true);
        probe.last_keep.set(Instant::now());
        let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
        let created = now();
        let model_id = self.model_id.clone();
        let chunk = |delta: Json, finish: Option<&str>, usage: Option<Json>| {
            let choice = if is_chat {
                Json::obj(vec![("index", 0usize.into()), ("delta", delta), ("finish_reason", finish.map(Json::s).unwrap_or(Json::Null))])
            } else {
                let text = delta.get("content").cloned().unwrap_or(Json::s(""));
                Json::obj(vec![("index", 0usize.into()), ("text", text), ("finish_reason", finish.map(Json::s).unwrap_or(Json::Null))])
            };
            let mut v = vec![("id", Json::s(&id)), ("object", Json::s(chunk_object)), ("created", created.into()), ("model", Json::s(&model_id)), ("choices", Json::Arr(vec![choice]))];
            if let Some(u) = usage {
                v.push(("usage", u));
            }
            format!("data: {}\n\n", Json::obj(v).to_string())
        };
        if is_chat && stream.write_all(chunk(Json::obj(vec![("role", Json::s("assistant")), ("content", Json::s(""))]), None, None).as_bytes()).is_err() {
            return;
        }
        // With tools offered, text that may be a tool call is held until the end.
        let offered = !tools.is_empty() && is_chat;
        let mut so_far = String::new();
        let mut streamed = 0usize;
        let mut think = false;
        let o = session.complete_while(&self.pool, &prompt, &p, |piece| {
            if !alive() {
                return false;
            }
            so_far.push_str(piece);
            let t = so_far.trim_start();
            if offered && (t.is_empty() || t.starts_with('{') || "<tool_call>".starts_with(t) || t.starts_with("<tool_call>")) {
                return true;
            }
            if so_far.contains("<tool_call>") && offered {
                return true;
            }
            let mut out = &so_far[streamed..];
            // Thinking goes out as reasoning_content.
            if out.contains("<think>") {
                think = true;
            }
            let (key, text): (&str, String) = if think {
                if let Some(e) = out.find("</think>") {
                    let r = out[..e].replace("<think>", "");
                    streamed += e + 8;
                    think = false;
                    ("reasoning_content", r)
                } else {
                    let r = out.replace("<think>", "");
                    streamed = so_far.len();
                    ("reasoning_content", r)
                }
            } else {
                // Don't stream a partial "<tool_call>" or "<think>" tag.
                if let Some(lt) = out.rfind('<') {
                    if !out[lt..].contains('>') {
                        out = &out[..lt];
                    }
                }
                streamed += out.len();
                ("content", out.to_string())
            };
            if text.is_empty() {
                return true;
            }
            if stream.write_all(chunk(Json::obj(vec![(key, Json::s(&text))]), None, None).as_bytes()).is_err() {
                why.set("client left");
                return false;
            }
            true
        }, &mut || alive());
        record(&o);
        if why.get() == "client left" {
            return;
        }
        let r = chat::parse_reply(&o.text, offered);
        let has_calls = !r.tool_calls.is_empty();
        if has_calls {
            let _ = stream.write_all(chunk(Json::obj(vec![("tool_calls", tool_calls_json(&r.tool_calls, true))]), None, None).as_bytes());
        } else if streamed < so_far.len() {
            // Whatever was held back and turned out not to be a call.
            let rest = so_far[streamed..].replace("<think>", "").replace("</think>", "");
            if !rest.is_empty() {
                let _ = stream.write_all(chunk(Json::obj(vec![("content", Json::s(&rest))]), None, None).as_bytes());
            }
        }
        let _ = stream.write_all(chunk(Json::obj(vec![]), Some(finish_str(o.finish, has_calls)), Some(usage(&o))).as_bytes());
        let _ = stream.write_all(b"data: [DONE]\n\n");
    }
}

pub fn serve(server: &'static Server, host: &str, port: u16) {
    let listener = TcpListener::bind((host, port)).unwrap_or_else(|e| {
        eprintln!("zebra: cannot listen on {host}:{port}: {e}");
        std::process::exit(1)
    });
    eprintln!("[zebra] serving {} on http://{host}:{port}/v1 ({:?} template)", server.model_id, server.family);
    for conn in listener.incoming() {
        let Ok(conn) = conn else { continue };
        std::thread::spawn(move || server.handle(conn));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::TcpListener;

    #[test]
    fn stream_keep_alive() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (server, _) = l.accept().unwrap();
        let p = Probe::new(&server).unwrap();
        // Before the reply's headers nothing is written (a status line has to come first).
        p.last_keep.set(Instant::now() - KEEP_ALIVE);
        assert!(!p.gone());
        // On a stream, a quiet 10 s draws one comment line, and the next look stays quiet.
        p.headers_sent.set(true);
        assert!(!p.gone());
        assert!(!p.gone());
        client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut b = [0u8; 64];
        let n = client.read(&mut b).unwrap();
        assert_eq!(&b[..n], b": keep-alive\n\n");
    }
}
