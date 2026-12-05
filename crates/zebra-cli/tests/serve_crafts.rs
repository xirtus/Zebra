// SPDX-License-Identifier: GPL-3.0-only
//! `zebra serve --craft ID=DIR`: a request that names a craft runs with its
//! adapter, one that names none runs the bare model (whatever the request before
//! it used), and one that names a craft the server does not hold is refused: on
//! the CPU and on the device the server picks by default (a Mac's GPU). With
//! `--parallel 3 --exact`, requests that name different crafts at the same time
//! get, word for word, the replies they get alone.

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

/// A craft folder as Soma lays it out (the mlx-lm adapter under adapters/) and a
/// server started with it under two ids, by hand and by the folder's name, plus
/// `flags`. `None` without the fixtures.
fn serve(tag: &str, flags: &[&str]) -> Option<(Server, u16, std::path::PathBuf)> {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../zebra/tests/fixtures");
    let model = fixtures.join("tiny-llama.gguf");
    if !model.exists() {
        assert!(std::env::var("ZEBRA_FIXTURES_REQUIRED").as_deref() != Ok("1"), "{} missing: run scripts/make_fixtures.py", model.display());
        return None;
    }
    let craft = std::env::temp_dir().join(format!("zebra-craft-test-{tag}-{}", std::process::id())).join("demo.craft");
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
    let child = cmd
        .args(["serve", model.to_str().unwrap(), "--port", &port.to_string(), "--exact", "-c", "64"])
        .args(flags)
        .args(["--craft", &format!("blake3:abc={}", craft.display()), "--crafts", craft.parent().unwrap().to_str().unwrap()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let server = Server(child);
    let t = Instant::now();
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(t.elapsed() < Duration::from_secs(60), "server did not start");
        std::thread::sleep(Duration::from_millis(50));
    }
    Some((server, port, craft.parent().unwrap().to_path_buf()))
}

fn requests_pick_their_crafts(tag: &str, flags: &[&str]) {
    let Some((_server, port, dir)) = serve(tag, flags) else { return };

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
    // An empty list is the bare model too: it answers from the bare request's
    // cache, as a bare request does. (Compared with a bare request in the same
    // state: a prompt read from the cache runs only its last token again, in the
    // one-token arithmetic, and a reply may differ from the one after a prompt
    // read at once: on an M5 the CPU's does, with or without crafts.)
    let warm = ask("").1;
    let empty = ask(r#", "crafts": []"#).1;
    assert_eq!(text(&empty), text(&warm));
    assert!(cached(&empty) > 0.0, "an empty list did not use the bare model's cache");

    for (bad, why) in [(r#", "crafts": ["nope"]"#, "not loaded"), (r#", "crafts": "demo""#, "must be a list"), (r#", "crafts": ["demo", "demo"]"#, "twice"), (r#", "crafts": [{"scale": 1}]"#, "each craft")] {
        let (code, v) = ask(bad);
        let msg = v.get("error").and_then(|e| e.get("message")).and_then(|m| m.str()).unwrap_or("").to_string();
        assert!(code == 400 && msg.contains(why), "{bad}: {code} {msg}");
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn requests_pick_their_crafts_on_the_cpu() {
    requests_pick_their_crafts("cpu", &["--cpu"]);
}

/// The device the server picks by default: the GPU on a Mac, the CPU elsewhere.
#[test]
fn requests_pick_their_crafts_on_the_default_device() {
    requests_pick_their_crafts("dev", &[]);
}

/// Three requests at once, each with its own crafts (one, none, one at half
/// strength, then swapped around the slots): on a Mac's GPU their tokens share
/// passes, and with --exact every reply is the one the request gets alone.
#[test]
fn parallel_requests_keep_their_own_crafts() {
    let Some((_server, port, dir)) = serve("par", &["--parallel", "3"]) else { return };
    let ask = |prompt: &str, crafts: &str| text(&call(port, "POST", "/v1/completions", &format!(r#"{{"prompt": "{prompt}", "max_tokens": 24, "temperature": 0, "draft": 0{crafts}}}"#)).1);
    // Prompts of one length class (17 to 128 tokens: one prompt kernel for all).
    let prompts = ["the cat sat on the mat", "a b c d e f g h i j k", "once upon a time there"];
    let sets = [r#", "crafts": ["demo"]"#, "", r#", "crafts": [{"id": "blake3:abc", "scale": 0.5}]"#];
    // Every prompt with every set, alone, twice: after a prompt read at once, and
    // from the cache the first left (only the last prompt token runs again, in the
    // one-token arithmetic, so that reply may differ). Side by side a request finds
    // its slot in one of the two states.
    let alone: Vec<Vec<[String; 2]>> = prompts.iter().map(|p| sets.iter().map(|c| [ask(p, c), ask(p, c)]).collect()).collect();
    assert_ne!(alone[0][0][0], alone[0][1][0], "the craft changed nothing");
    assert_ne!(alone[0][2][0], alone[0][1][0], "the craft at half strength changed nothing");
    assert_ne!(alone[0][2][0], alone[0][0][0], "half strength is full strength");
    for round in 0..6 {
        // Prompt i with set (i + round) % 3: the slots change sets between rounds.
        let together: Vec<String> = std::thread::scope(|sc| {
            let ask = &ask;
            let hs: Vec<_> = prompts.iter().enumerate().map(|(i, p)| sc.spawn(move || ask(p, sets[(i + round) % 3]))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (i, got) in together.iter().enumerate() {
            let want = &alone[i][(i + round) % 3];
            assert!(want.contains(got), "round {round}, request {i}: side by side {got:?}, alone {want:?}");
        }
    }
    let _ = std::fs::remove_dir_all(dir);
}
