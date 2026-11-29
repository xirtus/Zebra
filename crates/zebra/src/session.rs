// SPDX-License-Identifier: GPL-3.0-only
//! One conversation's generation loop, shared by the HTTP server, the CLI and SexOS
//! programs that link Zebra in-process.
//!
//! The KV cache is kept between requests: a new prompt that starts with the tokens
//! of the last one (the usual chat case) only prefills what is new.

use crate::model::{Model, State};
use crate::ops::Pool;
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Debug)]
pub struct Params {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
    /// Generation ends when the text contains any of these (they are not returned).
    pub stop: Vec<String>,
}

impl Default for Params {
    fn default() -> Params {
        Params { max_tokens: 512, temperature: 0.8, top_p: 0.95, top_k: 40, min_p: 0.05, repeat_penalty: 1.0, seed: 0x5eed, stop: Vec::new() }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// An end-of-turn token or a stop string.
    Stop,
    /// `max_tokens` or the context ran out.
    Length,
    /// The caller's callback asked to stop.
    Cancelled,
}

#[derive(Clone, Debug)]
pub struct Outcome {
    pub text: String,
    pub finish: Finish,
    pub prompt_tokens: usize,
    /// Prompt tokens that came from the cache instead of being computed.
    pub cached_tokens: usize,
    pub completion_tokens: usize,
}

pub struct Session<'m, 'a> {
    pub model: &'m Model<'a>,
    pub tok: &'m Tokenizer<'a>,
    pub state: State,
    /// The tokens whose keys and values are in `state` (positions 0..len).
    history: Vec<u32>,
}

impl<'m, 'a> Session<'m, 'a> {
    pub fn new(model: &'m Model<'a>, tok: &'m Tokenizer<'a>, ctx: usize) -> Session<'m, 'a> {
        Session { model, tok, state: State::new(model, ctx), history: Vec::new() }
    }

    pub fn ctx(&self) -> usize {
        self.state.ctx
    }

    /// Generates a reply to `prompt` (already templated). `on_text` gets each new
    /// piece of visible text as it is decided; returning `false` cancels.
    pub fn complete(&mut self, pool: &dyn Pool, prompt: &str, p: &Params, mut on_text: impl FnMut(&str) -> bool) -> Outcome {
        let mut ids = self.tok.encode(prompt, true);
        let ctx = self.state.ctx;
        if ids.len() >= ctx {
            // Keep the start (system prompt) and the newest end.
            let keep_tail = ctx / 2;
            let head = ctx - keep_tail - 1;
            let tail = ids.split_off(ids.len() - keep_tail);
            ids.truncate(head);
            ids.extend(tail);
        }
        let prompt_tokens = ids.len();
        // Reuse the cached prefix; always recompute at least the last prompt token.
        let mut same = self.history.iter().zip(&ids).take_while(|(a, b)| a == b).count();
        same = same.min(ids.len().saturating_sub(1));
        self.history.truncate(same);
        self.state.pos = same;
        let mut logits = self.model.prefill(pool, &mut self.state, &ids[same..]).to_vec();
        self.history.extend_from_slice(&ids[same..]);

        let mut sampler = Sampler::new(p.temperature, p.seed);
        sampler.top_p = p.top_p;
        sampler.top_k = p.top_k;
        sampler.min_p = p.min_p;
        sampler.repeat_penalty = p.repeat_penalty;
        let mut bytes: Vec<u8> = Vec::new();
        let mut sent = 0usize; // bytes of `bytes` already handed to on_text
        let mut made = 0;
        let hold = p.stop.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut finish = Finish::Length;
        while made < p.max_tokens && self.state.pos < ctx {
            let next = sampler.sample(&logits, &self.history);
            if self.tok.is_stop(next) {
                finish = Finish::Stop;
                break;
            }
            made += 1;
            bytes.extend(self.tok.piece(next));
            logits = self.model.forward(pool, &mut self.state, next).to_vec();
            self.history.push(next);
            // Stop strings.
            let text = String::from_utf8_lossy(&bytes);
            if let Some(at) = p.stop.iter().filter_map(|s| text.find(s.as_str())).min() {
                let cut = at.min(text.len());
                let text: String = text[..cut].into();
                if text.len() > sent {
                    on_text(&text[sent..]);
                }
                return Outcome { text, finish: Finish::Stop, prompt_tokens, cached_tokens: same, completion_tokens: made };
            }
            // Hand out whole characters, holding back what could still start a stop string.
            let valid = match core::str::from_utf8(&bytes) {
                Ok(s) => s.len(),
                Err(e) => e.valid_up_to(),
            };
            let mut upto = valid.saturating_sub(hold.saturating_sub(1));
            while upto > sent && !is_char_boundary(&bytes, upto) {
                upto -= 1;
            }
            if upto > sent {
                let piece = core::str::from_utf8(&bytes[sent..upto]).unwrap_or("");
                if !on_text(piece) {
                    finish = Finish::Cancelled;
                    sent = upto;
                    break;
                }
                sent = upto;
            }
        }
        let text: String = String::from_utf8_lossy(&bytes).into_owned();
        if finish != Finish::Cancelled && text.len() > sent && text.is_char_boundary(sent) {
            on_text(&text[sent..]);
        }
        Outcome { text, finish, prompt_tokens, cached_tokens: same, completion_tokens: made }
    }
}

fn is_char_boundary(b: &[u8], i: usize) -> bool {
    i >= b.len() || (b[i] as i8) >= -0x40
}
