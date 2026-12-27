// SPDX-License-Identifier: GPL-3.0-only
//! Verifies that batched greedy decode (`Accel::run_greedy_batch`, up to 16 tokens
//! per submit) matches sequential single-token decoding bit-for-bit across full
//! batches, multi-batch runs, mid-batch stop tokens, step-0 stop tokens, context
//! boundaries, mid-batch cancellation, argmax tie-breaking, and `StepTiming` accounting.

use std::sync::{Arc, Mutex};
use zebra::gguf::Gguf;
use zebra::model::{Accel, GreedyBatchOutcome, Model, State, StepTiming, GREEDY_BATCH};
use zebra::session::{Finish, Params, Session};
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

#[derive(Default)]
struct Log {
    batch_calls: Vec<(usize, u32, usize)>,
}

/// Deterministic mock where `pick_from_pos` matches `run` strictly by `(pos)` so
/// sequential `run` (which receives `x` embeddings instead of raw token IDs) and
/// `run_greedy_batch` (which receives raw token IDs) produce identical logits.
struct PosMockAccel {
    dim: usize,
    vocab: usize,
    kv_dim: usize,
    batch_cap: usize,
    stop_at_pos: Option<(usize, u32)>,
    tie_at_pos: Option<(usize, u32, u32)>,
    timing_on: bool,
    timing: StepTiming,
    log: Arc<Mutex<Log>>,
}

impl PosMockAccel {
    fn new(m: &Model<'_>, batch_cap: usize, stop_at_pos: Option<(usize, u32)>, tie_at_pos: Option<(usize, u32, u32)>, log: Arc<Mutex<Log>>) -> Self {
        Self { dim: m.cfg.dim, vocab: m.cfg.vocab, kv_dim: m.cfg.kv_heads * m.cfg.head_dim, batch_cap, stop_at_pos, tie_at_pos, timing_on: false, timing: StepTiming::default(), log }
    }

    fn fill_logits(&self, pos: usize, out: &mut [f32]) {
        out.fill(-10.0);
        if let Some((sp, stop_id)) = self.stop_at_pos {
            if pos == sp {
                out[stop_id as usize] = 100.0;
                return;
            }
        }
        if let Some((tp, id_a, id_b)) = self.tie_at_pos {
            if pos == tp {
                out[id_a as usize] = 42.0;
                out[id_b as usize] = 42.0;
                return;
            }
        }
        let id = 10 + ((pos.wrapping_mul(37).wrapping_add(13)) % (self.vocab - 20).max(1));
        out[id] = 25.0;
    }

    fn argmax(&self, pos: usize) -> u32 {
        let mut l = vec![0f32; self.vocab];
        self.fill_logits(pos, &mut l);
        let mut best = (f32::NEG_INFINITY, 0u32);
        for (i, &v) in l.iter().enumerate() {
            if v > best.0 {
                best = (v, i as u32);
            }
        }
        best.1
    }

    fn record_timing(&mut self, tokens: usize, batches: usize) {
        if self.timing_on {
            self.timing.add(StepTiming {
                submit_ns: 1_000 * batches as u64,
                kernel_ns: 5_000 * tokens as u64,
                wait_ns: 500 * batches as u64,
                sample_ns: 200 * tokens as u64,
                tokens,
                batches,
            });
        }
    }
}

impl Accel for PosMockAccel {
    fn run(&mut self, pos: usize, x: &[f32], all: Option<&mut [f32]>, last: Option<&mut [f32]>) {
        let n = x.len() / self.dim;
        if let Some(all) = all {
            for t in 0..n {
                self.fill_logits(pos + t, &mut all[t * self.vocab..(t + 1) * self.vocab]);
            }
        } else if let Some(last) = last {
            self.fill_logits(pos + n - 1, last);
        }
        self.record_timing(n, 1);
    }

    fn batch(&self) -> usize {
        32
    }

    fn kv_save(&self, _n: usize, _k: &mut Vec<u16>, _v: &mut Vec<u16>) {}
    fn kv_restore(&mut self, _saved_n: usize, _n: usize, _k: &[u16], _v: &[u16]) {}
    fn kv_shape(&self) -> (usize, usize) {
        (1, self.kv_dim)
    }
    fn kv_save_layer(&self, _l: usize, _n: usize, _k: &mut Vec<u16>, _v: &mut Vec<u16>) {}
    fn kv_restore_layer(&mut self, _l: usize, _n: usize, _k: &[u16], _v: &[u16]) {}

    fn greedy_batch(&self) -> usize {
        self.batch_cap
    }

    fn run_greedy_batch(&mut self, pos: usize, first: u32, steps: usize, stop_ids: &[u32], out: &mut Vec<u32>) -> Option<GreedyBatchOutcome> {
        if self.batch_cap == 0 {
            return None;
        }
        self.log.lock().unwrap().batch_calls.push((pos, first, steps));
        for k in 0..steps {
            let tok = self.argmax(pos + k);
            if stop_ids.contains(&tok) {
                self.record_timing(k + 1, 1);
                return Some(GreedyBatchOutcome { ran: k + 1, stopped: true });
            }
            out.push(tok);
        }
        self.record_timing(steps, 1);
        Some(GreedyBatchOutcome { ran: steps, stopped: false })
    }

    fn set_timing(&mut self, on: bool) {
        self.timing_on = on;
    }

    fn take_timing(&mut self) -> StepTiming {
        core::mem::take(&mut self.timing)
    }
}

fn run_case(m: &Model<'_>, tok: &Tokenizer<'_>, ctx: usize, max_tokens: usize, batch_cap: usize, stop_at: Option<(usize, u32)>, tie_at: Option<(usize, u32, u32)>, timing: bool, cancel_after: Option<usize>) -> (zebra::session::Outcome, Log, StepTiming, usize) {
    let pool = zebra::host::Threads::new(1);
    let log = Arc::new(Mutex::new(Log::default()));
    let accel = PosMockAccel::new(m, batch_cap, stop_at, tie_at, log.clone());
    let mut s = Session::with_state(m, tok, State::with_accel(m, ctx, Box::new(accel)));
    s.set_timing(timing);
    let p = Params { max_tokens, temperature: 0.0, draft: 0, ..Params::default() };
    let mut seen = 0usize;
    let out = s.complete(&pool, "hello", &p, |_| {
        seen += 1;
        cancel_after.map_or(true, |limit| seen < limit)
    });
    let t = s.step_timing();
    let pos = s.state.pos;
    drop(s);
    let lg = Arc::try_unwrap(log).ok().unwrap().into_inner().unwrap();
    (out, lg, t, pos)
}

#[test]
fn greedy_batch_16_matches_sequential() {
    let Some(bytes) = fixture("tiny-llama.gguf") else { return };
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let stop_id = *tok.stop_ids().first().expect("fixture has a stop token");
    let prompt_len = tok.encode("hello", true).len();

    // 1. Exact 16-token single batch.
    let (seq, seq_log, seq_t, _) = run_case(&m, &tok, 128, 16, 0, None, None, true, None);
    let (bat, bat_log, bat_t, _) = run_case(&m, &tok, 128, 16, GREEDY_BATCH, None, None, true, None);
    assert_eq!(bat.text, seq.text);
    assert_eq!(bat.finish, seq.finish);
    assert_eq!(bat.completion_tokens, seq.completion_tokens);
    assert_eq!(bat_log.batch_calls.len(), 1, "16 tokens fit in one batched submit");
    assert_eq!(bat_log.batch_calls[0].2, 15, "first token already picked from prefill logits");
    assert!(seq_log.batch_calls.is_empty());
    assert_eq!(bat_t.batches, 2, "prefill + 1 greedy batch");
    assert_eq!(bat_t.tokens, prompt_len + 15);
    assert!(bat_t.total_ns() > 0 && seq_t.total_ns() > 0);
    assert!(bat_t.batches < seq_t.batches);

    // 2. Multi-batch (40 tokens: 1 + 16 + 16 + 7).
    let (seq, _, _, _) = run_case(&m, &tok, 128, 40, 0, None, None, false, None);
    let (bat, bat_log, bat_t, _) = run_case(&m, &tok, 128, 40, GREEDY_BATCH, None, None, false, None);
    assert_eq!(bat.text, seq.text);
    assert_eq!(bat.finish, seq.finish);
    assert_eq!(bat.completion_tokens, 40);
    assert_eq!(bat_log.batch_calls.len(), 3);
    assert_eq!(bat_t, StepTiming::default(), "timing stays zero when disabled");

    // 3. Stop token mid-batch.
    let stop_pos = prompt_len + 5;
    let (seq, _, _, seq_pos) = run_case(&m, &tok, 128, 32, 0, Some((stop_pos, stop_id)), None, false, None);
    let (bat, _, _, bat_pos) = run_case(&m, &tok, 128, 32, GREEDY_BATCH, Some((stop_pos, stop_id)), None, false, None);
    assert_eq!(bat.text, seq.text);
    assert_eq!(bat.finish, Finish::Stop);
    assert_eq!(bat.finish, seq.finish);
    assert_eq!(bat.completion_tokens, seq.completion_tokens);
    assert_eq!(bat_pos, seq_pos);

    // 4. Stop token at step 0 of a batch.
    let stop_pos0 = prompt_len;
    let (seq, _, _, seq_pos) = run_case(&m, &tok, 128, 16, 0, Some((stop_pos0, stop_id)), None, false, None);
    let (bat, _, _, bat_pos) = run_case(&m, &tok, 128, 16, GREEDY_BATCH, Some((stop_pos0, stop_id)), None, false, None);
    assert_eq!(bat.text, seq.text);
    assert_eq!(bat.finish, Finish::Stop);
    assert_eq!(bat.completion_tokens, seq.completion_tokens);
    assert_eq!(bat_pos, seq_pos);

    // 5. Context boundary stop inside a batch.
    let ctx = prompt_len + 5;
    let (seq, _, _, seq_pos) = run_case(&m, &tok, ctx, 20, 0, None, None, false, None);
    let (bat, _, _, bat_pos) = run_case(&m, &tok, ctx, 20, GREEDY_BATCH, None, None, false, None);
    assert_eq!(bat.text, seq.text);
    assert_eq!(bat.finish, Finish::Length);
    assert_eq!(bat.completion_tokens, seq.completion_tokens);
    assert_eq!(bat_pos, seq_pos);

    // 6. Argmax tie-breaking: lowest token ID must win on both paths.
    let tie = Some((prompt_len + 3, 25, 19));
    let (seq, _, _, _) = run_case(&m, &tok, 128, 12, 0, None, tie, false, None);
    let (bat, _, _, _) = run_case(&m, &tok, 128, 12, GREEDY_BATCH, None, tie, false, None);
    assert_eq!(bat.text, seq.text);
    assert_eq!(bat.completion_tokens, seq.completion_tokens);

    // 7. Cancel mid-batch truncates position and returns Cancelled cleanly.
    let (seq, _, _, seq_pos) = run_case(&m, &tok, 128, 20, 0, None, None, false, Some(4));
    let (bat, _, _, bat_pos) = run_case(&m, &tok, 128, 20, GREEDY_BATCH, None, None, false, Some(4));
    assert_eq!(bat.finish, Finish::Cancelled);
    assert_eq!(bat.finish, seq.finish);
    assert_eq!(bat.completion_tokens, seq.completion_tokens);
    assert_eq!(bat_pos, seq_pos);
}
