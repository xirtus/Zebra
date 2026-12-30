// SPDX-License-Identifier: GPL-3.0-only
//! Speculative decoding must not change the reply: with greedy sampling the text is
//! the same with drafting on or off, and the check pass matches token-by-token runs.

use zebra::gguf::Gguf;
use zebra::model::{Model, State};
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

fn diff(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max)
}

#[test]
fn verify_matches_forward() {
    // Exact mode: see oracle.rs prefill_matches_forward on Q8 rounding flips.
    zebra::cpu::set_exact(true);
    for name in ["tiny-llama", "tiny-moe"] {
        let Some(bytes) = fixture(&format!("{name}.gguf")) else { return };
        let g = Gguf::parse(&bytes).unwrap();
        let m = Model::load(&g).unwrap();
        let pool = zebra::host::Threads::new(3);
        let toks = [1u32, 300, 301, 7, 42, 299, 3, 260];
        let mut a = State::new(&m, 32);
        let mut rows = Vec::new();
        for &t in &toks {
            rows.extend_from_slice(m.forward(&pool, &mut a, t));
        }
        let mut b = State::new(&m, 32);
        m.prefill(&pool, &mut b, &toks[..3]);
        let all = m.verify(&pool, &mut b, &toks[3..]);
        let v = m.cfg.vocab;
        assert!(diff(&all, &rows[3 * v..]) < 1e-4, "{name}: verify rows differ by {}", diff(&all, &rows[3 * v..]));
        // Roll back two tokens and redo them: same as never having guessed.
        b.pos -= 2;
        let again = m.verify(&pool, &mut b, &toks[6..]).to_vec();
        assert!(diff(&again, &rows[6 * v..]) < 1e-4, "{name}: rollback differs");
    }
}

#[test]
fn greedy_reply_is_unchanged() {
    zebra::cpu::set_exact(true);
    for name in ["tiny-llama", "tiny-moe"] {
        let Some(bytes) = fixture(&format!("{name}.gguf")) else { return };
        let g = Gguf::parse(&bytes).unwrap();
        let m = Model::load(&g).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let pool = zebra::host::Threads::new(3);
        let prompt = "hello world zebra hello world zebra hello world zebra hello world";
        let run = |draft: usize| {
            let mut s = Session::new(&m, &tok, 256);
            let p = Params { max_tokens: 96, temperature: 0.0, draft, ..Params::default() };
            let mut streamed = String::new();
            let o = s.complete(&pool, prompt, &p, |piece| {
                streamed.push_str(piece);
                true
            });
            assert_eq!(streamed, o.text, "{name}: streamed text matches the reply");
            (o.text, o.completion_tokens, s.spec_stats())
        };
        let (plain, n0, _) = run(0);
        for draft in [1, 3, 8] {
            let (spec, n1, st) = run(draft);
            assert_eq!(spec, plain, "{name}: draft {draft} changed the reply");
            assert_eq!(n1, n0, "{name}: draft {draft} changed the token count");
            eprintln!("{name} draft {draft}: {st:?}");
        }
        // `draft_tree: true` must also produce identical greedy text (cleanly falling back on CPU).
        let mut s_tree = Session::new(&m, &tok, 256);
        let pt = Params { max_tokens: 96, temperature: 0.0, draft: 16, draft_tree: true, ..Params::default() };
        let ot = s_tree.complete(&pool, prompt, &pt, |_| true);
        assert_eq!(ot.text, plain, "{name}: draft_tree changed the reply");
        assert_eq!(ot.completion_tokens, n0, "{name}: draft_tree changed the token count");
    }
}
