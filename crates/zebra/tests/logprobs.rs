// SPDX-License-Identifier: GPL-3.0-only
//! Log-probabilities and embeddings against the numpy oracle (scripts/make_fixtures.py
//! writes `*.logprobs` and `*.embed` from its own f64 forward pass), and the session's
//! reports against a plain replay of the same tokens.
//!
//! The gate: in exact mode every log-probability is within 1e-3 of numpy's.

use zebra::gguf::Gguf;
use zebra::logprob::{self, Pooling};
use zebra::model::{Model, State};
use zebra::ops::Serial;
use zebra::session::{Params, Session};
use zebra::tokenizer::Tokenizer;

/// `cpu::set_exact` is process-wide, so the tests here take turns.
static MODE: std::sync::Mutex<()> = std::sync::Mutex::new(());

const TOKENS: [u32; 8] = [1, 300, 301, 7, 42, 299, 3, 260];
const MODELS: [&str; 3] = ["tiny-llama", "tiny-moe", "tiny-qwen"];
const GATE: f32 = 1e-3;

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

fn diff(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max)
}

/// numpy's top `k` of one row: most likely first, ties to the lower id.
fn top_of(row: &[f32], k: usize) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..row.len() as u32).collect();
    ids.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
    ids.truncate(k);
    ids
}

/// The gate. Token by token and as one batched pass, serial and threaded: every
/// token's log-probability, and the top five with their values, as numpy has them.
#[test]
fn logprobs_match_numpy() {
    let _g = MODE.lock().unwrap_or_else(|e| e.into_inner());
    zebra::cpu::set_exact(true);
    for name in MODELS {
        let Some(bytes) = fixture(&format!("{name}.gguf")) else { return };
        let want = f32s(&fixture(&format!("{name}.logprobs")).unwrap());
        let g = Gguf::parse(&bytes).unwrap();
        let m = Model::load(&g).unwrap();
        let vocab = m.cfg.vocab;
        assert_eq!(want.len(), TOKENS.len() * vocab);
        for (pool_name, pool) in [("serial", &Serial as &dyn zebra::ops::Pool), ("threads", &zebra::host::Threads::new(4))] {
            let mut s = State::new(&m, 16);
            let mut rows: Vec<f32> = Vec::new();
            for &t in &TOKENS {
                rows.extend_from_slice(m.forward(pool, &mut s, t));
            }
            let mut b = State::new(&m, 16);
            let batched = m.verify(pool, &mut b, &TOKENS);
            let mut worst = 0f32;
            for (how, logits) in [("forward", &rows), ("verify", &batched)] {
                for p in 0..TOKENS.len() {
                    let (row, w) = (&logits[p * vocab..(p + 1) * vocab], &want[p * vocab..(p + 1) * vocab]);
                    let err = diff(&logprob::log_softmax(row), w);
                    worst = worst.max(err);
                    assert!(err < GATE, "{name} {pool_name} {how} pos {p}: log-probabilities off by {err}");
                    // The token that came next in the fixture (or any, at the end).
                    let next = TOKENS.get(p + 1).copied().unwrap_or(5);
                    let t = logprob::of(row, next, 5);
                    assert!((t.logprob.unwrap() - w[next as usize]).abs() < GATE, "{name} {how} pos {p}: token {next}");
                    let ids: Vec<u32> = t.top.iter().map(|x| x.0).collect();
                    assert_eq!(ids, top_of(w, 5), "{name} {pool_name} {how} pos {p}: top five");
                    for &(id, lp) in &t.top {
                        assert!((lp - w[id as usize]).abs() < GATE, "{name} {how} pos {p}: top token {id}");
                    }
                }
            }
            eprintln!("{name} {pool_name}: max |log-probability error| {worst:.2e} (gate {GATE:.0e})");
        }
    }
    zebra::cpu::set_exact(false);
}

/// The fast paths (8-bit activations) against numpy with the same rounding of
/// activations (`*.q8.logits`). As for the logits in oracle.rs, one rounding that
/// falls the other way moves a logit by a few hundredths on these random weights, so
/// the bound is looser there; exact mode is what the gate is on.
#[test]
fn fast_path_logprobs_stay_close() {
    let _g = MODE.lock().unwrap_or_else(|e| e.into_inner());
    zebra::cpu::set_exact(false);
    for name in MODELS {
        let Some(bytes) = fixture(&format!("{name}.gguf")) else { return };
        let q8 = f32s(&fixture(&format!("{name}.q8.logits")).unwrap());
        let g = Gguf::parse(&bytes).unwrap();
        let m = Model::load(&g).unwrap();
        let vocab = m.cfg.vocab;
        let mut s = State::new(&m, 16);
        let mut worst = 0f32;
        for (p, &t) in TOKENS.iter().enumerate() {
            let lp = logprob::log_softmax(m.forward(&Serial, &mut s, t));
            // numpy's logits, to log-probabilities in f64 with std's exp and ln.
            let row = &q8[p * vocab..(p + 1) * vocab];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let z = max + row.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln();
            let want: Vec<f32> = row.iter().map(|&v| (v as f64 - z) as f32).collect();
            worst = worst.max(diff(&lp, &want));
        }
        eprintln!("{name} fast path: max |log-probability error| {worst:.4}");
        // Twice the bound on a logit: one for the token, one for the normaliser.
        assert!(worst < 0.1, "{name}: fast-path log-probabilities off by {worst}");
    }
}

#[test]
fn embeddings_match_numpy() {
    let _g = MODE.lock().unwrap_or_else(|e| e.into_inner());
    zebra::cpu::set_exact(true);
    for name in MODELS {
        let Some(bytes) = fixture(&format!("{name}.gguf")) else { return };
        let want = f32s(&fixture(&format!("{name}.embed")).unwrap());
        let g = Gguf::parse(&bytes).unwrap();
        let m = Model::load(&g).unwrap();
        let d = m.cfg.dim;
        assert_eq!(want.len(), 2 * d);
        for (pool_name, pool) in [("serial", &Serial as &dyn zebra::ops::Pool), ("threads", &zebra::host::Threads::new(4))] {
            let mut s = State::new(&m, 16);
            for (i, pooling) in [Pooling::Mean, Pooling::Last].into_iter().enumerate() {
                let got = logprob::embed(&m, pool, &mut s, &TOKENS, pooling).unwrap();
                let err = diff(&got, &want[i * d..(i + 1) * d]);
                let len: f32 = got.iter().map(|v| v * v).sum::<f32>().sqrt();
                eprintln!("{name} {pool_name} {pooling:?}: max |error| {err:.2e}, length {len}");
                assert!(err < GATE, "{name} {pool_name} {pooling:?}: embedding off by {err}");
                assert!((len - 1.0).abs() < 1e-5, "{name} {pooling:?}: length {len}");
            }
            // One token at a time gives the vectors a batch gives.
            let mut a = State::new(&m, 16);
            let whole = m.hidden(pool, &mut a, &TOKENS).unwrap();
            let mut b = State::new(&m, 16);
            let mut single = Vec::new();
            for &t in &TOKENS {
                single.extend(m.hidden(pool, &mut b, &[t]).unwrap());
            }
            assert!(diff(&whole, &single) < 1e-4, "{name} {pool_name}: hidden vectors differ by {}", diff(&whole, &single));
            // Too long for the state, or empty: no vector.
            let mut small = State::new(&m, 4);
            assert!(logprob::embed(&m, pool, &mut small, &TOKENS, Pooling::Mean).is_none());
            assert!(logprob::embed(&m, pool, &mut small, &[], Pooling::Mean).is_none());
        }
    }
    zebra::cpu::set_exact(false);
}

/// What a session reports is what a plain replay of the same tokens gives: for the
/// reply's tokens with drafting off and on (guessed tokens get theirs from the check
/// pass), and for the prompt's own tokens with `echo`.
#[test]
fn session_reports_match_a_replay() {
    let _g = MODE.lock().unwrap_or_else(|e| e.into_inner());
    zebra::cpu::set_exact(true);
    for name in ["tiny-llama", "tiny-moe"] {
        let Some(bytes) = fixture(&format!("{name}.gguf")) else { return };
        let g = Gguf::parse(&bytes).unwrap();
        let m = Model::load(&g).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let pool = zebra::host::Threads::new(3);
        let prompt = "hello world zebra hello world zebra hello world zebra hello world";
        let ids = tok.encode(prompt, true);
        let replay = |toks: &[u32]| -> Vec<Vec<f32>> {
            let mut s = State::new(&m, 256);
            toks.iter().map(|&t| logprob::log_softmax(m.forward(&pool, &mut s, t))).collect()
        };
        let mut first: Option<Vec<u32>> = None;
        for (draft, temperature, echo) in [(0, 0.0, false), (8, 0.0, false), (3, 0.0, true), (0, 0.9, false), (8, 0.9, true)] {
            let mut s = Session::new(&m, &tok, 256);
            let p = Params { max_tokens: 48, temperature, draft, logprobs: Some(4), echo, ..Params::default() };
            let o = s.complete(&pool, prompt, &p, |_| true);
            let what = format!("{name} draft {draft} temperature {temperature} echo {echo}");
            assert_eq!(o.echoed, if echo { ids.len() } else { 0 }, "{what}");
            assert_eq!(o.logprobs.len(), o.echoed + o.completion_tokens, "{what}: one entry per token");
            assert!(o.completion_tokens > 0, "{what}: made tokens");
            let made: Vec<u32> = o.logprobs[o.echoed..].iter().map(|t| t.token).collect();
            if temperature == 0.0 {
                // Greedy: the chosen token is the most likely one, and drafting or
                // scoring the prompt changes nothing.
                assert_eq!(first.get_or_insert(made.clone()), &made, "{what}: tokens changed");
                assert!(o.logprobs[o.echoed..].iter().all(|t| t.top[0].0 == t.token), "{what}: greedy picks the top token");
            }
            let all: Vec<u32> = ids.iter().chain(&made).copied().collect();
            let rows = replay(&all);
            if echo {
                assert_eq!(o.logprobs[0].logprob, None, "{what}: the first token follows nothing");
                assert!(o.logprobs[0].top.is_empty());
                assert_eq!(o.logprobs[..o.echoed].iter().map(|t| t.token).collect::<Vec<_>>(), ids, "{what}: echoed tokens");
            }
            let from = if echo { 1 } else { ids.len() };
            let mut worst = 0f32;
            for (i, t) in o.logprobs.iter().enumerate().skip(if echo { 1 } else { 0 }) {
                // Entry `i` is token `at` of the whole text, scored after `at - 1`.
                let at = if echo { i } else { ids.len() + i };
                assert!(at >= from);
                let row = &rows[at - 1];
                assert_eq!(t.token, all[at], "{what}: entry {i}");
                worst = worst.max((t.logprob.unwrap() - row[t.token as usize]).abs());
                assert_eq!(t.top.len(), 4, "{what}: entry {i}");
                for &(id, lp) in &t.top {
                    worst = worst.max((lp - row[id as usize]).abs());
                }
                assert!(t.top.windows(2).all(|w| w[0].1 >= w[1].1), "{what}: entry {i} is ordered");
            }
            eprintln!("{what}: {} entries, max |difference from replay| {worst:.2e}", o.logprobs.len());
            assert!(worst < GATE, "{what}: off by {worst}");
            // Not asked for: nothing reported.
            let o = s.complete(&pool, prompt, &Params { max_tokens: 4, temperature: 0.0, ..Params::default() }, |_| true);
            assert!(o.logprobs.is_empty() && o.echoed == 0);
        }
        // Scoring only: no reply, the prompt's tokens scored.
        let mut s = Session::new(&m, &tok, 256);
        let o = s.complete(&pool, prompt, &Params { max_tokens: 0, logprobs: Some(0), echo: true, ..Params::default() }, |_| true);
        assert_eq!((o.completion_tokens, o.echoed, o.logprobs.len()), (0, ids.len(), ids.len()), "{name}: scoring only");
        assert!(o.logprobs.iter().all(|t| t.top.is_empty()));
        // A stop string that cuts the reply short still leaves one entry per token made.
        let o = s.complete(&pool, prompt, &Params { max_tokens: 48, temperature: 0.0, logprobs: Some(1), stop: vec!["o".into()], ..Params::default() }, |_| true);
        assert_eq!(o.logprobs.len(), o.completion_tokens, "{name}: stop string");
    }
    zebra::cpu::set_exact(false);
}
