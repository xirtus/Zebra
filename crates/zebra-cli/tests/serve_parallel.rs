// SPDX-License-Identifier: GPL-3.0-only
//! `zebra serve --parallel 4 --exact`: four requests at the same time get, word for
//! word, the replies they get one after another (on a Mac's GPU their tokens share
//! passes; without --exact steps of three or four may differ at near-ties).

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

fn post(port: u16, body: &str) -> String {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(s, "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    let json = &out[out.find("\r\n\r\n").expect("no body") + 4..];
    let v = Json::parse(json).unwrap();
    v.get("choices").and_then(|c| c.arr()).and_then(|a| a.first()).and_then(|c| c.get("text")).and_then(|t| t.str()).unwrap().to_string()
}

#[test]
fn parallel_requests_answer_as_they_do_alone() {
    let fix = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../zebra/tests/fixtures/tiny-llama.gguf");
    if !fix.exists() {
        assert!(std::env::var("ZEBRA_FIXTURES_REQUIRED").as_deref() != Ok("1"), "{} missing: run scripts/make_fixtures.py", fix.display());
        return;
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
    let child = cmd
        .args(["serve", fix.to_str().unwrap(), "--port", &port.to_string(), "--parallel", "4", "--exact", "-c", "64"])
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
    let prompts = ["the cat sat", "a b c d e f", "once upon a time there", "zebra"];
    let body = |p: &str| format!(r#"{{"prompt": "{p}", "max_tokens": 24, "temperature": 0, "draft": 0}}"#);
    let alone: Vec<String> = prompts.iter().map(|p| post(port, &body(p))).collect();
    for round in 0..3 {
        let together: Vec<String> = std::thread::scope(|sc| {
            let hs: Vec<_> = prompts.iter().map(|p| sc.spawn(move || post(port, &body(p)))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (i, (a, b)) in alone.iter().zip(&together).enumerate() {
            assert_eq!(a, b, "round {round}, request {i}: different reply side by side");
        }
    }
}
