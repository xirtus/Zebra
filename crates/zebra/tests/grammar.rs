// SPDX-License-Identifier: GPL-3.0-only
//! Constrained decoding, token by token, on the tiny chat fixture's vocabulary: where
//! the value starts (now, after `<tool_call>`, a leading `{`, after an optional
//! thinking block), what the mask allows on the way, the budget that keeps a cut reply
//! whole, and that the mask and the one-token check always agree.

use std::sync::Arc;
use zebra::gguf::Gguf;
use zebra::grammar::{Constraint, Live, Schema, Start, Then, Vocab};
use zebra::json::Json;
use zebra::tokenizer::Tokenizer;

fn fixture(name: &str) -> Option<Vec<u8>> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    match std::fs::read(&p) {
        Ok(b) => Some(b),
        Err(_) if std::env::var("ZEBRA_FIXTURES_REQUIRED").as_deref() == Ok("1") => {
            panic!("{} missing: run scripts/make_chat_fixtures.py", p.display())
        }
        Err(_) => None,
    }
}

struct Fx<'a> {
    tok: Tokenizer<'a>,
    vocab: Arc<Vocab>,
}

impl Fx<'_> {
    fn id(&self, text: &str) -> u32 {
        (0..self.tok.vocab() as u32).find(|&i| self.tok.piece(i) == text.as_bytes() && !self.tok.is_special(i)).or_else(|| (0..self.tok.vocab() as u32).find(|&i| self.tok.tokens[i as usize] == text)).unwrap_or_else(|| panic!("no token {text:?}"))
    }
    fn live(&self, schema: &str, start: Start, then: Then) -> Live {
        let schema = Arc::new(Schema::compile(&Json::parse(schema).unwrap()).unwrap());
        Live::new(&Constraint { schema, vocab: self.vocab.clone(), start, then })
    }
    /// Takes the tokens one by one, each checked to be allowed (and in the mask).
    fn feed(&self, g: &mut Live, toks: &[&str]) {
        for t in toks {
            let id = self.id(t);
            assert!(g.allows(id, 1000), "{t:?} refused");
            assert!(bit(g.mask(1000), id), "{t:?} allowed alone but not in the mask");
            g.accept(id);
        }
    }
}

fn bit(m: &[u64], id: u32) -> bool {
    m[id as usize / 64] >> (id % 64) & 1 == 1
}

const ARGS: &str = r#"{"type":"object","properties":{"city":{"type":"string"},"unit":{"enum":["celsius","fahrenheit"]}},"required":["city","unit"]}"#;

fn with_fixture(f: impl FnOnce(&Fx)) {
    let Some(bytes) = fixture("tiny-chatml.gguf") else { return };
    let g = Gguf::parse(&bytes).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let vocab = Arc::new(Vocab::new(&tok));
    f(&Fx { tok, vocab });
}

#[test]
fn value_after_a_tool_call_tag_then_free_again() {
    with_fixture(|fx| {
        let mut g = fx.live(ARGS, Start::After("<tool_call>".into()), Then::Free);
        // Free text first: anything goes, the end of the reply too.
        fx.feed(&mut g, &["hello", " weather", "\n"]);
        assert!(!g.engaged());
        assert!(g.allows(fx.id("<|im_end|>"), 1000));
        fx.feed(&mut g, &["<tool_call>"]);
        assert!(g.engaged());
        // Now JSON of the schema only: no words, no ending the reply.
        assert!(!g.allows(fx.id("hello"), 1000));
        assert!(!g.allows(fx.id("<|im_end|>"), 1000));
        fx.feed(&mut g, &["\n", "{\"", "city", "\":", " \"", "Paris", "\",", " \"", "unit", "\":", " \"", "celsius", "\"}"]);
        // Whole: free text again, and another call may follow.
        assert!(!g.engaged());
        assert!(g.allows(fx.id("hello"), 1000) && g.allows(fx.id("<|im_end|>"), 1000));
        fx.feed(&mut g, &["\n", "</tool_call>", "\n", "<tool_call>"]);
        assert!(g.engaged());
    });
}

#[test]
fn a_tag_split_over_tokens_still_starts_the_value() {
    with_fixture(|fx| {
        let mut g = fx.live(ARGS, Start::After("<tool_call>".into()), Then::Free);
        fx.feed(&mut g, &["<tool", "_call", ">"]);
        assert!(g.engaged());
        assert!(!g.allows(fx.id("tool"), 1000));
        assert!(g.allows(fx.id("{\""), 1000));
    });
}

#[test]
fn a_leading_brace_makes_the_reply_a_value() {
    with_fixture(|fx| {
        let schema = r#"{"type":"object","properties":{"name":{"const":"get_weather"},"parameters":{"type":"object"}},"required":["name","parameters"]}"#;
        let mut g = fx.live(schema, Start::Lead("{".into()), Then::Stop);
        fx.feed(&mut g, &["  ", "{\""]);
        assert!(g.engaged());
        assert!(!g.allows(fx.id("city"), 1000));
        fx.feed(&mut g, &["name", "\":", "\"", "get_weather", "\",", "\"", "parameters", "\":", "{}", "}"]);
        assert!(g.finished());
        // A reply that starts with words is left alone.
        let mut g = fx.live(schema, Start::Lead("{".into()), Then::Stop);
        fx.feed(&mut g, &[" the", " weather", "{\"", "hello"]);
        assert!(!g.engaged());
    });
}

#[test]
fn thinking_first_then_the_value_is_due() {
    with_fixture(|fx| {
        let start = || Start::Block("<think>".into(), "</think>".into());
        let stop = fx.id("<|im_end|>");
        // Thoughts are free, but the reply may not end before the value.
        let mut g = fx.live(ARGS, start(), Then::Stop);
        fx.feed(&mut g, &["<think>", "hello", "}}"]);
        assert!(!g.engaged() && !g.allows(stop, 1000));
        fx.feed(&mut g, &["</think>", "\n\n"]);
        assert!(g.engaged() && !g.allows(fx.id("hello"), 1000));
        // Without a thinking block the value starts at once (form feed is not JSON).
        let mut g = fx.live(ARGS, start(), Then::Stop);
        assert!(!g.allows(fx.id("hello"), 1000) && !g.allows(stop, 1000));
        assert!(!g.allows(fx.tok.tokens.iter().position(|t| *t == "Č").unwrap() as u32, 1000), "form feed");
        fx.feed(&mut g, &["\n", "{\""]);
        assert!(g.engaged());
        // Thinking that runs long is closed in time to write the value: the shortest
        // value is 28 bytes ({"city":"","unit":"celsius"}), `</think>` 8 more; with
        // 35 tokens left the tag must start now.
        let mut g = fx.live(ARGS, start(), Then::Stop);
        fx.feed(&mut g, &["<think>", "hello"]);
        let m = g.mask(35).to_vec();
        assert!(bit(&m, fx.id("</think>")) && !bit(&m, fx.id("hello")));
        assert!(bit(g.mask(1000), fx.id("hello")));
    });
}

/// From any place in a value, with exactly as many tokens left as the value needs
/// bytes, the mask still finds a way to finish it, and the one-token check agrees
/// with the mask on every token of the vocabulary.
#[test]
fn budget_and_mask_agree_everywhere() {
    with_fixture(|fx| {
        let schema = r#"{"type":"object","properties":{"a":{"type":"array","items":{"type":"number"},"minItems":2},"s":{"type":"string","maxLength":5},"o":{"anyOf":[{"type":"null"},{"type":"object","properties":{"k":{"enum":[true,"x"]}},"required":["k"]}]}},"required":["a","o"]}"#;
        let text: [&str; 20] = ["{\"", "a", "\":", "[", "1", "2", ",", "-", "0", ".5", "],", "\"", "s", "\":", "\"", "日本", "\",", "\"", "o", "\":{\"k\":true}}"];
        let mut g = fx.live(schema, Start::Now, Then::Stop);
        let n = fx.tok.vocab() as u32;
        for (step, t) in text.iter().enumerate() {
            for left in [2usize, 8, 40, 1000] {
                let mask = g.mask(left).to_vec();
                assert!(mask.iter().any(|&w| w != 0), "empty mask at step {step}, {left} left");
                let alone: Vec<bool> = (0..n).map(|id| g.allows(id, left)).collect();
                // Too few tokens for any finish: the mask drops the budget.
                let want = if alone.contains(&true) { alone } else { (0..n).map(|id| g.allows(id, 1 << 30)).collect() };
                for id in 0..n {
                    assert_eq!(bit(&mask, id), want[id as usize], "step {step}, {left} left, token {:?}", fx.tok.tokens[id as usize]);
                }
            }
            if let Some(i) = t.find("\":{") {
                // The last piece is several tokens of the fixture's vocabulary.
                let _ = i;
                for b in t.bytes() {
                    let id = (0..n).find(|&i| fx.tok.piece(i) == [b] && !fx.tok.is_special(i)).unwrap();
                    assert!(g.allows(id, 1000));
                    g.accept(id);
                }
            } else {
                fx.feed(&mut g, &[t]);
            }
        }
        assert!(g.finished());
    });
}

/// Time of a full mask at a few kinds of place, on a real model's vocabulary:
/// `ZEBRA_GRAMMAR_MODEL=model.gguf cargo test --release --features std --test grammar -- --ignored --nocapture`.
#[test]
#[ignore]
fn mask_timing() {
    let Ok(path) = std::env::var("ZEBRA_GRAMMAR_MODEL") else { return };
    let bytes = std::fs::read(path).unwrap();
    let g = Gguf::parse(&bytes).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let t = std::time::Instant::now();
    let vocab = Arc::new(Vocab::new(&tok));
    println!("vocabulary of {} tokens indexed in {:.1} ms", tok.vocab(), t.elapsed().as_secs_f64() * 1e3);
    let schema = Arc::new(Schema::compile(&Json::parse(r#"{"type":"object","properties":{"name":{"type":"string"},"unit":{"enum":["celsius","fahrenheit"]},"n":{"type":"number"},"tags":{"type":"array","items":{"type":"string","maxLength":8}}},"required":["name","unit","n","tags"]}"#).unwrap()).unwrap());
    let at = |prefix: &str| {
        let mut g = Live::new(&Constraint { schema: schema.clone(), vocab: vocab.clone(), start: Start::Now, then: Then::Stop });
        // Byte tokens exist for every byte in byte-level BPE vocabularies.
        for b in prefix.bytes() {
            let id = (0..tok.vocab() as u32).find(|&i| tok.piece(i) == [b] && !tok.is_special(i)).unwrap();
            g.accept(id);
        }
        g
    };
    for (what, prefix) in [("start", ""), ("after {", "{"), ("free string", "{\"name\": \"Ann"), ("enum value", "{\"name\": \"A\", \"unit\": \"c"), ("number", "{\"name\": \"A\", \"unit\": \"celsius\", \"n\": 12"), ("short string", "{\"name\": \"A\", \"unit\": \"celsius\", \"n\": 1, \"tags\": [\"ab")] {
        let mut g = at(prefix);
        let t = std::time::Instant::now();
        let n = 20;
        let mut allowed = 0;
        for _ in 0..n {
            allowed = g.mask(1000).iter().map(|w| w.count_ones()).sum::<u32>();
        }
        println!("{what:>13}: {:7.1} us per full mask, {allowed} tokens allowed", t.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
}
