// SPDX-License-Identifier: GPL-3.0-only
//! `zebra serve` over HTTP: log-probabilities in OpenAI's two shapes (chat and
//! completions, streamed too), prompt scoring with `echo`, and `/v1/embeddings`.
//! The numbers themselves are checked against numpy in crates/zebra/tests/logprobs.rs;
//! here it is the wire format and that the endpoints agree with each other.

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

/// Status code and body.
fn post(port: u16, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(s, "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    // Interim `102 Processing` lines may come first: the last header block counts.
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

fn ok(port: u16, path: &str, body: &str) -> Json {
    let (code, text) = post(port, path, body);
    assert_eq!(code, 200, "{path} {body}: {text}");
    Json::parse(&text).unwrap()
}

fn refused(port: u16, path: &str, body: &str) {
    let (code, text) = post(port, path, body);
    assert_eq!(code, 400, "{path} {body}: {text}");
    assert!(Json::parse(&text).unwrap().get("error").is_some(), "{text}");
}

fn at<'a>(v: &'a Json, path: &[&str]) -> &'a Json {
    path.iter().fold(v, |v, k| match k.parse::<usize>() {
        Ok(i) => &v.arr().unwrap_or_else(|| panic!("{k}: not a list"))[i],
        Err(_) => v.get(k).unwrap_or_else(|| panic!("{k} missing")),
    })
}

fn nums(v: &Json) -> Vec<f64> {
    v.arr().unwrap().iter().map(|x| x.num().unwrap()).collect()
}

fn base64(s: &str) -> Vec<u8> {
    let val = |c: u8| match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => panic!("not base64"),
    } as u32;
    let mut out = Vec::new();
    for q in s.as_bytes().chunks(4) {
        let pad = q.iter().filter(|&&c| c == b'=').count();
        let n = q.iter().fold(0u32, |n, &c| n << 6 | if c == b'=' { 0 } else { val(c) });
        out.extend_from_slice(&n.to_be_bytes()[1..4 - pad]);
    }
    out
}

fn start() -> Option<(Server, u16)> {
    let fix = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../zebra/tests/fixtures/tiny-llama.gguf");
    if !fix.exists() {
        assert!(std::env::var("ZEBRA_FIXTURES_REQUIRED").as_deref() != Ok("1"), "{} missing: run scripts/make_fixtures.py", fix.display());
        return None;
    }
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    // Under a cross runner (CI's qemu-aarch64) the server binary needs the same
    // runner the test itself was started with; the kernel cannot run it directly.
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
    // The CPU, so every machine runs the same code; no prompt cache on disk.
    let child = cmd.args(["serve", fix.to_str().unwrap(), "--port", &port.to_string(), "--cpu", "--no-cache", "-c", "64"]).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    let server = Server(child);
    let t = Instant::now();
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(t.elapsed() < Duration::from_secs(60), "server did not start");
        std::thread::sleep(Duration::from_millis(50));
    }
    Some((server, port))
}

#[test]
fn logprobs_and_embeddings_over_http() {
    let Some((_server, port)) = start() else { return };

    // Completions: `logprobs: N` gives parallel lists, one place per token made.
    let v = ok(port, "/v1/completions", r#"{"prompt": "hello world", "max_tokens": 8, "temperature": 0, "logprobs": 3}"#);
    let made = at(&v, &["usage", "completion_tokens"]).num().unwrap() as usize;
    assert!(made > 0);
    let lp = at(&v, &["choices", "0", "logprobs"]);
    let scores = nums(at(lp, &["token_logprobs"]));
    assert_eq!(scores.len(), made);
    assert_eq!(at(lp, &["tokens"]).arr().unwrap().len(), made);
    assert_eq!(at(lp, &["token_ids"]).arr().unwrap().len(), made);
    assert!(scores.iter().all(|&s| s <= 0.0 && s.is_finite()), "{scores:?}");
    let offsets = nums(at(lp, &["text_offset"]));
    assert_eq!(offsets[0], 0.0);
    assert!(offsets.windows(2).all(|w| w[0] <= w[1]), "{offsets:?}");
    for (i, top) in at(lp, &["top_logprobs"]).arr().unwrap().iter().enumerate() {
        let Json::Obj(kv) = top else { panic!("top_logprobs[{i}] is not an object") };
        assert!(!kv.is_empty() && kv.len() <= 3);
        let best = kv.iter().map(|(_, v)| v.num().unwrap()).fold(f64::NEG_INFINITY, f64::max);
        // Greedy: the token made is the likeliest, so its score is the best listed.
        assert!((best - scores[i]).abs() < 1e-6, "place {i}: best {best}, made {}", scores[i]);
        assert!(kv.iter().map(|(_, v)| v.num().unwrap().exp()).sum::<f64>() <= 1.0 + 1e-6);
    }
    // Not asked for: the field is null.
    let v = ok(port, "/v1/completions", r#"{"prompt": "hello world", "max_tokens": 2, "temperature": 0}"#);
    assert_eq!(at(&v, &["choices", "0", "logprobs"]), &Json::Null);

    // Scoring a text: echo, no reply. The first token follows nothing.
    let v = ok(port, "/v1/completions", r#"{"prompt": "hello world zebra", "max_tokens": 0, "logprobs": 0, "echo": true}"#);
    assert_eq!(at(&v, &["choices", "0", "text"]).str(), Some("hello world zebra"));
    assert_eq!(at(&v, &["usage", "completion_tokens"]).num(), Some(0.0));
    let lp = at(&v, &["choices", "0", "logprobs"]);
    let ids = nums(at(lp, &["token_ids"]));
    assert_eq!(ids, [1.0, 263.0, 268.0, 273.0], "<s> hello world zebra");
    let scored = at(lp, &["token_logprobs"]).arr().unwrap();
    assert_eq!(scored[0], Json::Null);
    assert!(scored[1..].iter().all(|s| s.num().is_some_and(|s| s < 0.0)));
    assert_eq!(at(lp, &["top_logprobs"]), &Json::Null);
    assert_eq!(nums(at(lp, &["text_offset"])), [0.0, 0.0, 6.0, 12.0]);
    // The same text scored again: the same numbers. As the start of a longer one: close.
    let again = ok(port, "/v1/completions", r#"{"prompt": "hello world zebra", "max_tokens": 0, "logprobs": 2, "echo": true}"#);
    assert_eq!(at(&again, &["choices", "0", "logprobs", "token_logprobs"]), at(lp, &["token_logprobs"]));
    let longer = ok(port, "/v1/completions", r#"{"prompt": "hello world zebra hello", "max_tokens": 3, "temperature": 0, "logprobs": 1, "echo": true}"#);
    let l = at(&longer, &["choices", "0", "logprobs", "token_logprobs"]).arr().unwrap();
    assert_eq!(l.len(), 5 + at(&longer, &["usage", "completion_tokens"]).num().unwrap() as usize);
    for i in 1..4 {
        // Close, not equal: a pass over five tokens may round unlike one over four.
        assert!((l[i].num().unwrap() - scored[i].num().unwrap()).abs() < 0.1, "token {i}");
    }
    assert!(at(&longer, &["choices", "0", "text"]).str().unwrap().starts_with("hello world zebra hello"));

    // Chat: `logprobs: true` with `top_logprobs: N` gives one object per token.
    let chat = r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 6, "temperature": 0, "logprobs": true, "top_logprobs": 2"#;
    let v = ok(port, "/v1/chat/completions", &format!("{chat}}}"));
    let made = at(&v, &["usage", "completion_tokens"]).num().unwrap() as usize;
    let content = at(&v, &["choices", "0", "logprobs", "content"]).arr().unwrap();
    assert_eq!(content.len(), made);
    for e in content {
        let lp = at(e, &["logprob"]).num().unwrap();
        assert!(lp <= 0.0);
        assert!(at(e, &["token"]).str().is_some() && at(e, &["id"]).num().is_some());
        assert!(nums(at(e, &["bytes"])).iter().all(|&b| (0.0..256.0).contains(&b)));
        let top = at(e, &["top_logprobs"]).arr().unwrap();
        assert_eq!(top.len(), 2);
        assert_eq!(at(&top[0], &["id"]), at(e, &["id"]), "greedy makes the likeliest token");
        assert!((at(&top[0], &["logprob"]).num().unwrap() - lp).abs() < 1e-6);
        assert!(at(&top[0], &["logprob"]).num() >= at(&top[1], &["logprob"]).num());
    }
    let v = ok(port, "/v1/chat/completions", r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2, "logprobs": true}"#);
    assert!(at(&v, &["choices", "0", "logprobs", "content"]).arr().unwrap().iter().all(|e| at(e, &["top_logprobs"]).arr().unwrap().is_empty()));
    // Streamed: the same entries, in the chunk that ends the reply.
    let (code, sse) = post(port, "/v1/chat/completions", &format!("{chat}, \"stream\": true}}"));
    assert_eq!(code, 200);
    let chunks: Vec<Json> = sse.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]").map(|d| Json::parse(d).unwrap()).collect();
    let last = chunks.last().unwrap();
    assert_eq!(at(last, &["choices", "0", "finish_reason"]).str().is_some(), true);
    // (Entry for entry the same shape; the numbers are not compared, because this
    // request finds its prompt in the cache and reads only the last token again,
    // which the fast kernels round differently from a whole prompt: a near-tie
    // between two tokens may then fall the other way.)
    let streamed = at(last, &["choices", "0", "logprobs", "content"]).arr().unwrap();
    assert_eq!(streamed.len(), at(last, &["usage", "completion_tokens"]).num().unwrap() as usize);
    for e in streamed {
        assert!(at(e, &["logprob"]).num().unwrap() <= 0.0 && at(e, &["token"]).str().is_some());
        let top = at(e, &["top_logprobs"]).arr().unwrap();
        assert_eq!(top.len(), 2);
        assert_eq!(at(&top[0], &["id"]), at(e, &["id"]));
    }
    assert!(chunks[..chunks.len() - 1].iter().all(|c| at(c, &["choices", "0", "logprobs"]) == &Json::Null));

    // Requests that cannot be met say so.
    refused(port, "/v1/chat/completions", r#"{"messages": [], "logprobs": true, "top_logprobs": 21}"#);
    refused(port, "/v1/chat/completions", r#"{"messages": [], "top_logprobs": 2}"#);
    refused(port, "/v1/chat/completions", r#"{"messages": [], "logprobs": 2}"#);
    refused(port, "/v1/completions", r#"{"prompt": "a", "logprobs": 99}"#);
    refused(port, "/v1/completions", r#"{"prompt": "a", "logprobs": 1.5}"#);
    // A prompt that would be cut to fit the context (64 here) is not scored.
    let long = "hello world ".repeat(40);
    refused(port, "/v1/completions", &format!(r#"{{"prompt": "{long}", "max_tokens": 0, "logprobs": 0, "echo": true}}"#));

    // Embeddings: unit length, the model's width, the same for the same text.
    let v = ok(port, "/v1/embeddings", r#"{"input": "hello world zebra"}"#);
    assert_eq!(at(&v, &["object"]).str(), Some("list"));
    assert_eq!(at(&v, &["data", "0", "object"]).str(), Some("embedding"));
    assert_eq!(at(&v, &["usage", "prompt_tokens"]).num(), Some(4.0));
    assert_eq!(at(&v, &["usage", "total_tokens"]).num(), Some(4.0));
    let one = nums(at(&v, &["data", "0", "embedding"]));
    assert_eq!(one.len(), 256);
    let len = one.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!((len - 1.0).abs() < 1e-5, "length {len}");
    // A list of texts, with the first one again; token ids; base64.
    let v = ok(port, "/v1/embeddings", r#"{"input": ["hello world zebra", "zebra", [1, 263, 268, 273]]}"#);
    let data = at(&v, &["data"]).arr().unwrap();
    assert_eq!(data.len(), 3);
    assert_eq!(data.iter().map(|d| at(d, &["index"]).num().unwrap()).collect::<Vec<_>>(), [0.0, 1.0, 2.0]);
    assert_eq!(nums(at(&data[0], &["embedding"])), one);
    assert_eq!(nums(at(&data[2], &["embedding"])), one, "token ids of the same text");
    assert_ne!(nums(at(&data[1], &["embedding"])), one);
    assert_eq!(at(&v, &["usage", "prompt_tokens"]).num(), Some(10.0));
    let v = ok(port, "/v1/embeddings", r#"{"input": [1, 263, 268, 273], "encoding_format": "base64"}"#);
    let bytes = base64(at(&v, &["data", "0", "embedding"]).str().unwrap());
    let floats: Vec<f64> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect();
    assert_eq!(floats.len(), 256);
    assert!(floats.iter().zip(&one).all(|(a, b)| (a - b).abs() < 1e-6), "base64 holds the same floats");
    // The last token's vector is another one.
    let v = ok(port, "/v1/embeddings", r#"{"input": "hello world zebra", "pooling": "last"}"#);
    let last = nums(at(&v, &["data", "0", "embedding"]));
    assert_ne!(last, one);
    assert!((last.iter().map(|x| x * x).sum::<f64>().sqrt() - 1.0).abs() < 1e-5);
    // Generation still works after embeddings (they use a state of their own).
    ok(port, "/v1/completions", r#"{"prompt": "hello", "max_tokens": 2}"#);
    for bad in [r#"{}"#, r#"{"input": []}"#, r#"{"input": [[]]}"#, r#"{"input": 3}"#, r#"{"input": [1, 99999]}"#, r#"{"input": "a", "pooling": "max"}"#, r#"{"input": "a", "encoding_format": "hex"}"#, r#"{"input": "a", "dimensions": 8}"#] {
        refused(port, "/v1/embeddings", bad);
    }
    refused(port, "/v1/embeddings", &format!(r#"{{"input": "{long}"}}"#));
}
