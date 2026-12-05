// SPDX-License-Identifier: GPL-3.0-only
//! `zebra serve --craft ID=DIR`: a request that names a craft runs with its
//! adapter, one that names none runs the bare model (whatever the request before
//! it used), and one that names a craft the server does not hold is refused.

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

/// The status code and the JSON body.
fn call(port: u16, method: &str, path: &str, body: &str) -> (u16, Json) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(s, "{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    let code = out.split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, Json::parse(&out[out.find("\r\n\r\n").expect("no body") + 4..]).unwrap())
}

fn text(v: &Json) -> String {
    v.get("choices").and_then(|c| c.arr()).and_then(|a| a.first()).and_then(|c| c.get("text")).and_then(|t| t.str()).unwrap().to_string()
}

#[test]
fn requests_pick_their_crafts() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../zebra/tests/fixtures");
    let model = fixtures.join("tiny-llama.gguf");
    if !model.exists() {
        assert!(std::env::var("ZEBRA_FIXTURES_REQUIRED").as_deref() != Ok("1"), "{} missing: run scripts/make_fixtures.py", model.display());
        return;
    }
    // A craft folder as Soma lays it out: the mlx-lm adapter under adapters/.
    let craft = std::env::temp_dir().join(format!("zebra-craft-test-{}", std::process::id())).join("demo.craft");
    std::fs::create_dir_all(craft.join("adapters")).unwrap();
    std::fs::copy(fixtures.join("tiny-llama.lora.safetensors"), craft.join("adapters/adapters.safetensors")).unwrap();
    std::fs::copy(fixtures.join("tiny-llama.lora.json"), craft.join("adapters/adapter_config.json")).unwrap();

    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    // Under a cross runner (CI's qemu-aarch64) the server binary needs the same
    // runner the test itself was started with.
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
    // Two ids for the one folder: by hand, and by the folder's name.
    let child = cmd
        .args(["serve", model.to_str().unwrap(), "--port", &port.to_string(), "--cpu", "--exact", "-c", "64"])
        .args(["--craft", &format!("blake3:abc={}", craft.display()), "--crafts", craft.parent().unwrap().to_str().unwrap()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _server = Server(child);
    let t = Instant::now();
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(t.elapsed() < Duration::from_secs(60), "server did not start");
        std::thread::sleep(Duration::from_millis(50));
    }

    let (_, models) = call(port, "GET", "/v1/models", "");
    let listed: Vec<&str> = models.get("data").and_then(|d| d.arr()).unwrap()[0].get("crafts").and_then(|c| c.arr()).unwrap().iter().filter_map(|c| c.str()).collect();
    assert_eq!(listed, ["blake3:abc", "demo"]);

    let ask = |crafts: &str| call(port, "POST", "/v1/completions", &format!(r#"{{"prompt": "the cat sat on the", "max_tokens": 16, "temperature": 0, "draft": 0{crafts}}}"#));
    let (code, bare) = ask("");
    assert_eq!(code, 200);
    let (code, with) = ask(r#", "crafts": ["blake3:abc"]"#);
    assert_eq!(code, 200);
    assert_ne!(text(&bare), text(&with), "the craft changed nothing");
    // The reply read nothing from the bare request's cache.
    let cached = |v: &Json| v.get("usage").and_then(|u| u.get("prompt_tokens_details")).and_then(|d| d.get("cached_tokens")).and_then(|n| n.num()).unwrap();
    assert_eq!(cached(&with), 0.0);
    // The same adapter under its other id, as an object with a scale.
    assert_eq!(text(&ask(r#", "crafts": [{"id": "demo", "scale": 1.0}]"#).1), text(&with));
    assert_eq!(text(&ask(r#", "crafts": [{"id": "demo", "scale": 0}]"#).1), text(&bare));
    // Without the field: the bare model again, not the last request's craft.
    assert_eq!(text(&ask("").1), text(&bare));
    // An empty list is the bare model too, so the last request's cache is kept.
    // (Its words are not compared: a reply continued from the cache may differ from
    // a fresh one at a near-tie on this random model, with or without crafts.)
    let (code, again) = ask(r#", "crafts": []"#);
    assert_eq!(code, 200);
    assert!(cached(&again) > 0.0, "the same set must keep the cache");

    for (bad, why) in [(r#", "crafts": ["nope"]"#, "not loaded"), (r#", "crafts": "demo""#, "must be a list"), (r#", "crafts": ["demo", "demo"]"#, "twice"), (r#", "crafts": [{"scale": 1}]"#, "each craft")] {
        let (code, v) = ask(bad);
        let msg = v.get("error").and_then(|e| e.get("message")).and_then(|m| m.str()).unwrap_or("").to_string();
        assert!(code == 400 && msg.contains(why), "{bad}: {code} {msg}");
    }
    let _ = std::fs::remove_dir_all(craft.parent().unwrap());
}
