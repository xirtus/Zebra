// SPDX-License-Identifier: GPL-3.0-only
//! A start that requests share (a client's system prompt and tools) is read once: after
//! another conversation took the cache, a request with that start reads it from the kept
//! copy, and the reply is the one a fresh session gives.

use zebra::gguf::Gguf;
use zebra::model::Model;
use zebra::session::{Params, Session};
use zebra::tokenizer::Tokenizer;

fn fixture(name: &str) -> Option<Vec<u8>> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    match std::fs::read(&p) {
        Ok(b) => Some(b),
        Err(_) if std::env::var("ZEBRA_FIXTURES_REQUIRED").as_deref() == Ok("1") => {
            panic!("{} missing: run scripts/make_fixtures.py", p.display())
        }
        Err(_) => None,
    }
}

#[test]
fn shared_start_survives_another_conversation() {
    zebra::cpu::set_exact(true);
    let Some(bytes) = fixture("tiny-llama.gguf") else { return };
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let pool = zebra::host::Threads::new(3);
    let p = Params { max_tokens: 12, temperature: 0.0, ..Params::default() };
    let system = "you are a helpful zebra with tools: search, read, write, open, close, list. ".repeat(3);
    let ask = |q: &str| format!("{system}user: {q}\nassistant:");
    let shared = tok.encode(&system, true).len();

    let mut s = Session::new(&m, &tok, 512);
    s.keep_min = 8;
    s.complete(&pool, &ask("hello there"), &p, |_| true);
    s.complete(&pool, &ask("what is a stripe"), &p, |_| true);
    assert!(s.kept() >= shared - 1, "kept {} of a {shared}-token shared start", s.kept());
    // Another conversation takes the cache.
    let other = s.complete(&pool, "a completely different text about rivers and stones", &p, |_| true);
    assert!(other.cached_tokens < shared / 4, "the other text shares only its first tokens");
    // Back to the shared start: read from the kept copy.
    let o = s.complete(&pool, &ask("tell me a story"), &p, |_| true);
    assert!(o.cached_tokens >= shared - 1, "cached {} of {shared}", o.cached_tokens);

    let mut fresh = Session::new(&m, &tok, 512);
    let want = fresh.complete(&pool, &ask("tell me a story"), &p, |_| true);
    assert_eq!(o.text, want.text, "the kept start gives the same reply");
    assert_eq!(o.completion_tokens, want.completion_tokens);
}
