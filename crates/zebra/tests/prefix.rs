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

/// A store that keeps every offered start in memory, layer by layer, the way the
/// CLI's disk store keeps them in files.
type Held = (Vec<u32>, usize, Vec<(Vec<u16>, Vec<u16>)>);

#[derive(Clone, Default)]
struct MemStore(std::sync::Arc<std::sync::Mutex<(Vec<Held>, Option<usize>)>>);

impl zebra::session::PrefixStore for MemStore {
    fn find(&mut self, ids: &[u32], have: usize, layers: usize, per: usize) -> Option<usize> {
        let mut g = self.0.lock().unwrap();
        let limit = ids.len().saturating_sub(1);
        let (i, n) = g.0.iter().enumerate().filter(|(_, h)| h.1 == per && h.2.len() == layers).map(|(i, h)| (i, h.0.iter().zip(ids).take_while(|(a, b)| a == b).count().min(limit))).max_by_key(|&(_, n)| n)?;
        if n <= have {
            return None;
        }
        g.1 = Some(i);
        Some(n)
    }

    fn load(&mut self, n: usize, put: &mut dyn FnMut(usize, &[u16], &[u16])) -> bool {
        let mut g = self.0.lock().unwrap();
        let Some(i) = g.1.take() else { return false };
        let (_, per, layers) = &g.0[i];
        // Only the first `n` positions of every layer, as a file read would give.
        for (l, (k, v)) in layers.iter().enumerate() {
            put(l, &k[..n * per], &v[..n * per]);
        }
        true
    }

    fn offer(&mut self, toks: &[u32], layers: usize, per: usize, get: &mut dyn FnMut(usize, usize, &mut Vec<u16>, &mut Vec<u16>)) {
        let mut g = self.0.lock().unwrap();
        if g.0.iter().any(|h| h.0.starts_with(toks)) {
            return;
        }
        let held = (0..layers)
            .map(|l| {
                let (mut k, mut v) = (Vec::new(), Vec::new());
                get(l, toks.len(), &mut k, &mut v);
                assert_eq!((k.len(), v.len()), (toks.len() * per, toks.len() * per));
                (k, v)
            })
            .collect();
        g.0.push((toks.to_vec(), per, held));
    }
}

#[test]
fn a_store_outside_gives_a_long_start_back() {
    zebra::cpu::set_exact(true);
    let Some(bytes) = fixture("tiny-llama.gguf") else { return };
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let pool = zebra::host::Threads::new(3);
    let p = Params { max_tokens: 12, temperature: 0.0, ..Params::default() };
    let doc = "the zebra walked to the river and the river walked to the sea and the sea sat still. ".repeat(4);
    let ask = |q: &str| format!("{doc}question: {q}\nanswer:");
    let doc_tokens = tok.encode(&doc, true).len();
    let store = MemStore::default();
    let with_store = |s: &mut Session| {
        s.keep_min = 0;
        s.store = Some(Box::new(store.clone()));
        s.store_min = 16;
    };
    let fresh = |prompt: &str| {
        let mut s = Session::new(&m, &tok, 512);
        s.keep_min = 0;
        s.complete(&pool, prompt, &p, |_| true)
    };

    // One run reads the document.
    let mut a = Session::new(&m, &tok, 512);
    with_store(&mut a);
    let first = a.complete(&pool, &ask("where did the zebra walk"), &p, |_| true);
    assert_eq!(first.cached_tokens, 0);
    assert_eq!(store.0.lock().unwrap().0.len(), 1, "a long read is offered");
    drop(a);

    // A later run (a new session) asks something else about it: only the question is read.
    let mut b = Session::new(&m, &tok, 512);
    with_store(&mut b);
    let o = b.complete(&pool, &ask("what sat still"), &p, |_| true);
    assert!(o.cached_tokens >= doc_tokens - 1, "cached {} of a {doc_tokens}-token document", o.cached_tokens);
    let want = fresh(&ask("what sat still"));
    assert_eq!(o.text, want.text, "a start from the store gives the same reply");

    // Another long conversation takes the cache; what it replaces goes to the store,
    // reply and all, so the first conversation continues from there.
    let turn2 = format!("{}{}\nquestion: and then\nanswer:", ask("what sat still"), o.text);
    let other = "stones and rivers and hills and roads and trees and clouds and rain. ".repeat(4);
    let x = b.complete(&pool, &other, &p, |_| true);
    assert!(x.cached_tokens < 4);
    let back = b.complete(&pool, &turn2, &p, |_| true);
    let asked = tok.encode(&ask("what sat still"), true).len();
    assert!(back.cached_tokens >= asked, "cached {} of the {asked} tokens the conversation had", back.cached_tokens);
    assert_eq!(back.text, fresh(&turn2).text);
}
