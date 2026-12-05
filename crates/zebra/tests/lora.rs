// SPDX-License-Identifier: GPL-3.0-only
//! LoRA adapters kept apart from the weights give what the numpy reference gives
//! with the adapter folded into them (scripts/make_fixtures.py writes both), one
//! token at a time and a prompt at once; a session that changes adapters forgets
//! what it cached under the others; adapters that do not fit are refused.

use std::sync::{Arc, Mutex};
use zebra::gguf::Gguf;
use zebra::lora::{Adapter, Mount};
use zebra::model::{Model, State};
use zebra::ops::Serial;
use zebra::session::{Params, Session};
use zebra::tokenizer::Tokenizer;

const TOKENS: [u32; 8] = [1, 300, 301, 7, 42, 299, 3, 260];

/// Exact mode is one switch for the process.
static MODE: Mutex<()> = Mutex::new(());

fn fixture(name: &str) -> Option<Vec<u8>> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    match std::fs::read(&p) {
        Ok(b) => Some(b),
        Err(_) if std::env::var("ZEBRA_FIXTURES_REQUIRED").as_deref() == Ok("1") => {
            panic!("{} missing: run scripts/make_fixtures.py", p.display())
        }
        Err(_) => {
            eprintln!("skipping: {} missing (run scripts/make_fixtures.py)", p.display());
            None
        }
    }
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn adapter(name: &str, m: &Model<'_>) -> Arc<Adapter> {
    let weights = fixture(&format!("{name}.lora.safetensors")).unwrap();
    let config = String::from_utf8(fixture(&format!("{name}.lora.json")).unwrap()).unwrap();
    Arc::new(Adapter::from_mlx("test", &weights, Some(&config), m).unwrap())
}

fn diff(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max)
}

fn matches_folded(name: &str, matrices: usize) {
    let _g = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(bytes) = fixture(&format!("{name}.gguf")) else { return };
    zebra::cpu::set_exact(true);
    let bare = f32s(&fixture(&format!("{name}.logits")).unwrap());
    let want = f32s(&fixture(&format!("{name}.lora.logits")).unwrap());
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let ad = adapter(name, &m);
    assert_eq!(ad.deltas(), matrices);
    assert_eq!(ad.scale, 2.5);
    let vocab = m.cfg.vocab;
    assert!(diff(&bare, &want) > 0.05, "{name}: the adapter must change the logits for this test to mean anything");
    for (pool_name, pool) in [("serial", &Serial as &dyn zebra::ops::Pool), ("threads", &zebra::host::Threads::new(4))] {
        // One token at a time.
        let mut s = State::new(&m, 16);
        s.mount(vec![Mount { adapter: ad.clone(), scale: 1.0 }]).unwrap();
        for (p, &tok) in TOKENS.iter().enumerate() {
            let got = m.forward(pool, &mut s, tok).to_vec();
            let err = diff(&got, &want[p * vocab..(p + 1) * vocab]);
            assert!(err < 1e-3, "{name} {pool_name} pos {p}: logits off by {err}");
        }
        // The prompt at once, then one more token.
        let mut s = State::new(&m, 16);
        s.mount(vec![Mount { adapter: ad.clone(), scale: 1.0 }]).unwrap();
        let got = m.prefill(pool, &mut s, &TOKENS[..7]).to_vec();
        assert!(diff(&got, &want[6 * vocab..7 * vocab]) < 1e-3, "{name} {pool_name}: prefill logits differ");
        let got = m.forward(pool, &mut s, TOKENS[7]).to_vec();
        assert!(diff(&got, &want[7 * vocab..]) < 1e-3, "{name} {pool_name}: decode after prefill differs");
        // Every position's logits (the check pass of speculative decoding).
        let mut s = State::new(&m, 16);
        s.mount(vec![Mount { adapter: ad.clone(), scale: 1.0 }]).unwrap();
        let all = m.verify(pool, &mut s, &TOKENS);
        assert!(diff(&all, &want) < 1e-3, "{name} {pool_name}: verify logits differ");
        // Strength 0 and no adapter are the bare model; two halves are the whole.
        let mut s = State::new(&m, 16);
        s.mount(vec![Mount { adapter: ad.clone(), scale: 0.0 }]).unwrap();
        let all = m.verify(pool, &mut s, &TOKENS);
        assert!(diff(&all, &bare) < 1e-3, "{name} {pool_name}: strength 0 is not the bare model");
        let mut s = State::new(&m, 16);
        s.mount(vec![Mount { adapter: ad.clone(), scale: 0.5 }, Mount { adapter: ad.clone(), scale: 0.5 }]).unwrap();
        let all = m.verify(pool, &mut s, &TOKENS);
        assert!(diff(&all, &want) < 1e-3, "{name} {pool_name}: two half-strength mounts are not the whole");
    }
    zebra::cpu::set_exact(false);
}

#[test]
fn llama_matches_folded_weights() {
    // Seven matrices in layer 0, five in layer 1 (the fixture skips two).
    matches_folded("tiny-llama", 12);
}

#[test]
fn moe_attention_matches_folded_weights() {
    matches_folded("tiny-moe", 7);
}

/// With the packed weights and Q8 activations (the default), the side path still
/// runs in f32: prompt-at-once and token-by-token agree as closely as they do
/// without an adapter.
#[test]
fn packed_prefill_matches_forward() {
    let _g = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(bytes) = fixture("tiny-llama.gguf") else { return };
    zebra::cpu::set_exact(false);
    let g = Gguf::parse(&bytes).unwrap();
    let mut m = Model::load(&g).unwrap();
    let pool = zebra::host::Threads::new(3);
    m.pack(&pool);
    let ad = adapter("tiny-llama", &m);
    let mount = || vec![Mount { adapter: ad.clone(), scale: 1.0 }];
    let mut a = State::new(&m, 16);
    a.mount(mount()).unwrap();
    for &t in &TOKENS[..7] {
        m.forward(&pool, &mut a, t);
    }
    let mut b = State::new(&m, 16);
    b.mount(mount()).unwrap();
    let pre = m.prefill(&pool, &mut b, &TOKENS[..7]).to_vec();
    assert!(diff(&a.logits, &pre) < 0.1, "prefill differs by {}", diff(&a.logits, &pre));
    let mut bare = State::new(&m, 16);
    let base = m.prefill(&pool, &mut bare, &TOKENS[..7]).to_vec();
    assert!(diff(&base, &pre) > 0.2, "the adapter changed nothing");
}

#[test]
fn session_forgets_other_adapters_cache() {
    let _g = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(bytes) = fixture("tiny-llama.gguf") else { return };
    zebra::cpu::set_exact(true);
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ad = adapter("tiny-llama", &m);
    let p = Params { max_tokens: 6, temperature: 0.0, draft: 0, ..Params::default() };
    let prompt = "hello world hello";
    let run = |s: &mut Session<'_, '_>| {
        let o = s.complete(&Serial, prompt, &p, |_| true);
        (o.text, o.cached_tokens)
    };
    let mut fresh = Session::new(&m, &tok, 48);
    let (bare, _) = run(&mut fresh);
    let mut fresh = Session::new(&m, &tok, 48);
    fresh.mount(vec![Mount { adapter: ad.clone(), scale: 1.0 }]).unwrap();
    let (with, _) = run(&mut fresh);
    assert_ne!(bare, with, "the adapter must change the reply for this test to mean anything");

    // One session, back and forth: each reply is what a fresh session gives, and
    // nothing cached under the other set is used.
    let mut s = Session::new(&m, &tok, 48);
    assert_eq!(run(&mut s).0, bare);
    s.mount(vec![Mount { adapter: ad.clone(), scale: 1.0 }]).unwrap();
    let (text, cached) = run(&mut s);
    assert_eq!((text.as_str(), cached), (with.as_str(), 0));
    // The same set again keeps the cache.
    s.mount(vec![Mount { adapter: ad.clone(), scale: 1.0 }]).unwrap();
    let (text, cached) = run(&mut s);
    assert_eq!(text, with);
    assert!(cached > 0, "an unchanged set must keep the cache");
    // Another strength is another set.
    s.mount(vec![Mount { adapter: ad.clone(), scale: 0.5 }]).unwrap();
    assert_eq!(run(&mut s).1, 0);
    s.mount(Vec::new()).unwrap();
    let (text, cached) = run(&mut s);
    assert_eq!((text.as_str(), cached), (bare.as_str(), 0));
    zebra::cpu::set_exact(false);
}

/// A safetensors file of f32 tensors.
fn file(tensors: &[(&str, [usize; 2])]) -> Vec<u8> {
    let (mut head, mut at) = (String::from("{"), 0);
    for (name, shape) in tensors {
        let n = shape[0] * shape[1] * 4;
        head += &format!("\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{},{}],\"data_offsets\":[{at},{}]}},", shape[0], shape[1], at + n);
        at += n;
    }
    head += "\"__metadata__\":{}}";
    let mut out = (head.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(head.as_bytes());
    out.resize(out.len() + at, 0);
    out
}

#[test]
fn refuses_what_does_not_fit() {
    let Some(llama) = fixture("tiny-llama.gguf") else { return };
    let g = Gguf::parse(&llama).unwrap();
    let m = Model::load(&g).unwrap();
    let load = |m: &Model<'_>, tensors: &[(&str, [usize; 2])], config: Option<&str>| Adapter::from_mlx("x", &file(tensors), config, m).err().unwrap_or_default();
    let q = "model.layers.0.self_attn.q_proj";
    let (qa, qb) = (format!("{q}.lora_a"), format!("{q}.lora_b"));
    // A good one loads, with mlx-lm's default scale when no config says otherwise.
    let ok = Adapter::from_mlx("x", &file(&[(&qa, [256, 4]), (&qb, [4, 256])]), None, &m).unwrap();
    assert_eq!((ok.deltas(), ok.scale), (1, 20.0));
    assert!(load(&m, &[(&qa, [256, 4]), (&qb, [4, 256])], Some("{\"fine_tune_type\":\"dora\"}")).contains("only lora"));
    assert!(load(&m, &[(&qa, [128, 4]), (&qb, [4, 256])], None).contains("the model's matrix is"));
    assert!(load(&m, &[(&qa, [256, 4]), (&qb, [8, 256])], None).contains("rank"));
    assert!(load(&m, &[(&qa, [256, 4])], None).contains("missing"));
    assert!(load(&m, &[("model.layers.9.self_attn.q_proj.lora_a", [256, 4])], None).contains("2 layers"));
    assert!(load(&m, &[("model.layers.0.self_attn.q_proj.m", [1, 256])], None).contains("not a LoRA factor"));
    assert!(load(&m, &[("lm_head.lora_a", [256, 4])], None).contains("not a projection"));
    assert!(load(&m, &[], None).contains("no LoRA factors"));
    assert!(Adapter::from_mlx("x", b"nope", None, &m).is_err());
    let Some(moe) = fixture("tiny-moe.gguf") else { return };
    let g = Gguf::parse(&moe).unwrap();
    let m = Model::load(&g).unwrap();
    assert!(load(&m, &[("model.layers.0.mlp.up_proj.lora_a", [256, 4]), ("model.layers.0.mlp.up_proj.lora_b", [4, 256])], None).contains("MoE"));
}

/// Counts what a session asks of the store outside it, and keeps what it is offered.
struct Counting {
    calls: Arc<Mutex<(usize, usize)>>,
    /// The tokens, and each layer's keys and values.
    held: Option<(Vec<u32>, Vec<(Vec<u16>, Vec<u16>)>)>,
}

impl zebra::session::PrefixStore for Counting {
    fn find(&mut self, ids: &[u32], have: usize, _layers: usize, _per: usize) -> Option<usize> {
        self.calls.lock().unwrap().0 += 1;
        let (toks, _) = self.held.as_ref()?;
        (toks.len() > have && ids.starts_with(toks)).then_some(toks.len())
    }
    fn load(&mut self, _n: usize, put: &mut dyn FnMut(usize, &[u16], &[u16])) -> bool {
        let Some((_, layers)) = self.held.take() else { return false };
        for (l, (k, v)) in layers.iter().enumerate() {
            put(l, k, v);
        }
        true
    }
    fn offer(&mut self, toks: &[u32], layers: usize, _per: usize, get: &mut dyn FnMut(usize, usize, &mut Vec<u16>, &mut Vec<u16>)) {
        self.calls.lock().unwrap().1 += 1;
        let mut held = Vec::new();
        for l in 0..layers {
            let (mut k, mut v) = (Vec::new(), Vec::new());
            get(l, toks.len(), &mut k, &mut v);
            held.push((k, v));
        }
        self.held = Some((toks.to_vec(), held));
    }
}

/// The store outside a session (the prompt cache on disk) holds the bare model's
/// keys and values: a session with adapters neither reads it nor writes to it.
#[test]
fn outside_store_is_for_the_bare_model_only() {
    let _g = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(bytes) = fixture("tiny-llama.gguf") else { return };
    zebra::cpu::set_exact(true);
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ad = adapter("tiny-llama", &m);
    let p = Params { max_tokens: 4, temperature: 0.0, draft: 0, ..Params::default() };
    let prompt = "hello world hello world hello";
    let calls = Arc::new(Mutex::new((0, 0)));
    let mut s = Session::new(&m, &tok, 48);
    s.store = Some(Box::new(Counting { calls: calls.clone(), held: None }));
    s.store_min = 2;

    // Bare: the store is asked, and offered the prompt once it was read.
    let bare = s.complete(&Serial, prompt, &p, |_| true).text;
    assert_eq!(*calls.lock().unwrap(), (1, 1));
    // With an adapter: neither, and the bare prompt the store holds is not used.
    s.mount(vec![Mount { adapter: ad.clone(), scale: 1.0 }]).unwrap();
    let o = s.complete(&Serial, prompt, &p, |_| true);
    assert_eq!(*calls.lock().unwrap(), (1, 1));
    assert_eq!(o.cached_tokens, 0);
    assert_ne!(o.text, bare, "the adapter must change the reply for this test to mean anything");
    // Bare again: the store's copy comes back, and the reply is the bare one.
    s.mount(Vec::new()).unwrap();
    let o = s.complete(&Serial, prompt, &p, |_| true);
    assert_eq!(calls.lock().unwrap().0, 2);
    assert!(o.cached_tokens > 0, "the bare prompt should come back from the store");
    assert_eq!(o.text, bare);
    zebra::cpu::set_exact(false);
}
