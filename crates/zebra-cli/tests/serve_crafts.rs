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

/// The server binary. Under a cross runner (CI's qemu-aarch64) it needs the same
/// runner the test itself was started with.
fn zebra_cmd() -> Command {
    let runner = std::env::vars().find(|(k, _)| k.starts_with("CARGO_TARGET_") && k.ends_with("_RUNNER")).map(|(_, v)| v);
    match &runner {
        Some(r) => {
            let mut parts = r.split_whitespace();
            let mut c = Command::new(parts.next().expect("empty runner"));
            c.args(parts).arg(env!("CARGO_BIN_EXE_zebra"));
            c
        }
        None => Command::new(env!("CARGO_BIN_EXE_zebra")),
    }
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
    let mut cmd = zebra_cmd();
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

/// A running server takes a new craft (`POST /v1/crafts`) and the next request can
/// name it; `DELETE /v1/crafts/ID` drops it again. A folder outside the server's
/// `--crafts DIR` is refused.
#[test]
fn a_running_server_loads_and_drops_crafts() {
    let Some((_server, port, dir)) = serve("hot", &["--cpu"]) else { return };
    let ask = |crafts: &str| call(port, "POST", "/v1/completions", &format!(r#"{{"prompt": "the cat sat on the", "max_tokens": 16, "temperature": 0, "draft": 0{crafts}}}"#));
    let ids = |v: &Json| v.get("data").and_then(|d| d.arr()).unwrap().iter().filter_map(|c| c.str().map(String::from)).collect::<Vec<_>>();
    let msg = |v: &Json| v.get("error").and_then(|e| e.get("message")).and_then(|m| m.str()).unwrap_or("").to_string();
    let with = text(&ask(r#", "crafts": ["demo"]"#).1);
    let bare = text(&ask("").1);

    // A craft that arrives after the server started: a copy of the folder, as a new epoch would bring.
    let fresh = dir.join("fresh.craft");
    std::fs::create_dir_all(fresh.join("adapters")).unwrap();
    for f in ["adapters.safetensors", "adapter_config.json"] {
        std::fs::copy(dir.join("demo.craft/adapters").join(f), fresh.join("adapters").join(f)).unwrap();
    }
    assert_eq!(ask(r#", "crafts": ["blake3:new"]"#).0, 400);
    let load = |id: &str, dir: &std::path::Path| call(port, "POST", "/v1/crafts", &Json::obj(vec![("id", Json::s(id)), ("dir", Json::s(dir.to_str().unwrap()))]).to_string());
    let (code, v) = load("blake3:new", &fresh);
    assert_eq!(code, 200, "{}", msg(&v));
    assert_eq!(v.get("loaded").and_then(|b| b.bool()), Some(true));
    assert_eq!(ids(&v), ["blake3:abc", "demo", "blake3:new"]);
    assert_eq!(ids(&call(port, "GET", "/v1/crafts", "").1), ["blake3:abc", "demo", "blake3:new"]);
    let (code, new) = ask(r#", "crafts": ["blake3:new"]"#);
    assert_eq!((code, text(&new)), (200, with.clone()));
    // Loading the same id again changes nothing.
    assert_eq!(load("blake3:new", &fresh).1.get("loaded").and_then(|b| b.bool()), Some(false));

    // Outside the --crafts folder, the folder itself, a folder with no adapter, a bad body.
    let outside = dir.parent().unwrap().join(format!("zebra-craft-outside-{}", std::process::id()));
    std::fs::create_dir_all(&outside).unwrap();
    for (id, d, why) in [("x", outside.as_path(), "not inside"), ("x", dir.as_path(), "not inside"), ("x", dir.join("missing").as_path(), "missing")] {
        let (code, v) = load(id, d);
        assert!(code == 400 && msg(&v).contains(why), "{}: {code} {}", d.display(), msg(&v));
    }
    std::fs::create_dir_all(dir.join("empty.craft")).unwrap();
    let (code, v) = load("x", &dir.join("empty.craft"));
    assert!(code == 400 && msg(&v).contains("no adapters.safetensors"), "{code} {}", msg(&v));
    assert_eq!(call(port, "POST", "/v1/crafts", "{}").0, 400);

    // Dropped: a request that names it is refused again, the others still answer.
    let (code, v) = call(port, "DELETE", "/v1/crafts/blake3:new", "");
    assert_eq!((code, ids(&v)), (200, vec!["blake3:abc".to_string(), "demo".to_string()]));
    assert_eq!(ask(r#", "crafts": ["blake3:new"]"#).0, 400);
    assert_eq!(call(port, "DELETE", "/v1/crafts/blake3:new", "").0, 404);
    assert_eq!(text(&ask(r#", "crafts": ["demo"]"#).1), with);
    assert_eq!(text(&ask("").1), bare);
    let _ = std::fs::remove_dir_all(outside);
    let _ = std::fs::remove_dir_all(dir);
}

/// A server started without `--crafts DIR` loads nothing while running.
#[test]
fn hot_loading_needs_a_crafts_folder() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../zebra/tests/fixtures");
    let model = fixtures.join("tiny-llama.gguf");
    if !model.exists() {
        return;
    }
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let child = zebra_cmd().args(["serve", model.to_str().unwrap(), "--port", &port.to_string(), "--cpu", "-c", "64"]).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    let _server = Server(child);
    let t = Instant::now();
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(t.elapsed() < Duration::from_secs(60), "server did not start");
        std::thread::sleep(Duration::from_millis(50));
    }
    let (code, v) = call(port, "POST", "/v1/crafts", r#"{"id": "x", "dir": "/tmp"}"#);
    assert_eq!(code, 400);
    assert!(v.get("error").and_then(|e| e.get("message")).and_then(|m| m.str()).unwrap().contains("--crafts"));
}
