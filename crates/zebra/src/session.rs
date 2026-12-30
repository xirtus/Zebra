// SPDX-License-Identifier: GPL-3.0-only
//! One conversation's generation loop, shared by the HTTP server, the CLI and SexOS
//! programs that link Zebra in-process.
//!
//! The KV cache is kept between requests: a new prompt that starts with the tokens
//! of the last one (the usual chat case) only prefills what is new.

use crate::draft_tree::SuffixTreeDrafter;
use crate::grammar::{Constraint, Live};
use crate::logprob::{self, TokenLogprob};
use crate::lora::{self, Mount};
use crate::model::{Model, Saved, State, StepTiming};
use crate::ops::Pool;
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;
use crate::tree::{accept_greedy_tree, accept_greedy_tree_pairs, TreeNode, MAX_TREE_NODES};
use alloc::boxed::Box;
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
    /// Speculative decoding: the most guessed tokens checked per pass (0 turns it
    /// off). The reply is the same either way; only the speed changes.
    pub draft: usize,
    /// Opt-in multi-branch draft-tree verification using [`SuffixTreeDrafter`] when
    /// running plain greedy decode on a device that supports `tree_batch() > 0`.
    pub draft_tree: bool,
    /// Report every reply token's log-probability, with this many of the most
    /// likely tokens at its place (0: the chosen token's only). They are the
    /// model's own distribution, before the sampling settings reshape it.
    pub logprobs: Option<usize>,
    /// With `logprobs`: score the prompt's tokens too (how likely each was after
    /// the ones before it). The prompt is then read from its first token, without
    /// the caches, since those hold no logits.
    pub echo: bool,
    /// The reply must be JSON of a schema (all of it, or the parts after a trigger
    /// such as `<tool_call>`): tokens that would break it are masked in the sampler.
    pub constraint: Option<Constraint>,
}

impl Default for Params {
    fn default() -> Params {
        Params { max_tokens: 512, temperature: 0.8, top_p: 0.95, top_k: 40, min_p: 0.05, repeat_penalty: 1.0, seed: 0x5eed, stop: Vec::new(), draft: 8, draft_tree: false, logprobs: None, echo: false, constraint: None }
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
    /// With `Params::logprobs`: one entry per token, the prompt's first when
    /// `Params::echo` asked for them (`echoed` of them), then the reply's.
    pub logprobs: Vec<TokenLogprob>,
    pub echoed: usize,
}

pub struct Session<'m, 'a> {
    pub model: &'m Model<'a>,
    pub tok: &'m Tokenizer<'a>,
    pub state: State,
    /// The tokens whose keys and values are in `state` (positions 0..len).
    history: Vec<u32>,
    last_spec: SpecStats,
    /// The start that requests share (a client's system prompt and tools), kept apart
    /// so that a request starting with it reads it from here even after another
    /// conversation took the cache.
    kept: Option<(Vec<u32>, Saved)>,
    /// The previous request's prompt, to find what requests share.
    last_prompt: Vec<u32>,
    /// Shortest shared start worth keeping, in tokens (0 keeps nothing).
    pub keep_min: usize,
    /// A store of prompt starts outside this session (on disk, say), asked before a
    /// prompt is read and offered what was read.
    pub store: Option<Box<dyn PrefixStore + Send>>,
    /// A prompt whose newly read part is at least this long is offered to `store`,
    /// and so is a cache this long that another conversation is about to replace.
    pub store_min: usize,
    /// A prompt read in full by this request, offered to `store` when it is done.
    to_offer: Vec<u32>,
    /// The request's log-probabilities so far, and how many are the prompt's.
    lps: Vec<TokenLogprob>,
    echoed: usize,
    /// Opt-in device timing breakdown for the last `complete` call.
    timing: bool,
    last_timing: StepTiming,
    /// Lazily allocated suffix-tree drafter and reusable verify scratch buffers.
    drafter: Option<SuffixTreeDrafter>,
    tree_nodes: Vec<TreeNode>,
    tree_logits: Vec<f32>,
    tree_pairs: Vec<(u32, f32)>,
}

/// Prompt starts kept outside a [`Session`]: read once, put back whenever a prompt
/// begins the same way, also after the cache went to another conversation or the
/// program restarted.
pub trait PrefixStore {
    /// The longest start of `ids` held, when longer than `have` tokens and made by
    /// a state of this shape (`layers`, halves per position in a layer): how many
    /// tokens.
    fn find(&mut self, ids: &[u32], have: usize, layers: usize, per: usize) -> Option<usize>;
    /// Hands over the first `n` positions of the start `find` just named, one layer
    /// at a time, layer 0 first: `put(layer, keys, values)`. `false` when it could
    /// not all be read (the caller's cache then holds nothing it can use).
    fn load(&mut self, n: usize, put: &mut dyn FnMut(usize, &[u16], &[u16])) -> bool;
    /// `toks` are in the cache now. If the store wants them (it may hold a start of
    /// `toks` already) it calls `get(layer, n, keys, values)` for every layer, which
    /// appends that layer's first `n` positions.
    fn offer(&mut self, toks: &[u32], layers: usize, per: usize, get: &mut dyn FnMut(usize, usize, &mut Vec<u16>, &mut Vec<u16>));
}

impl<'m, 'a> Session<'m, 'a> {
    pub fn new(model: &'m Model<'a>, tok: &'m Tokenizer<'a>, ctx: usize) -> Session<'m, 'a> {
        Session { model, tok, state: State::new(model, ctx), history: Vec::new(), last_spec: SpecStats::default(), kept: None, last_prompt: Vec::new(), keep_min: 64, store: None, store_min: 1024, to_offer: Vec::new(), lps: Vec::new(), echoed: 0, timing: false, last_timing: StepTiming::default(), drafter: None, tree_nodes: Vec::new(), tree_logits: Vec::new(), tree_pairs: Vec::new() }
    }

    /// Enables or disables opt-in per-step device timing collection for subsequent calls.
    pub fn set_timing(&mut self, on: bool) {
        self.timing = on;
        self.state.set_timing(on);
    }

    /// Per-step device timing breakdown from the last `complete` call.
    pub fn step_timing(&self) -> StepTiming {
        self.last_timing
    }

    /// A session over a state made elsewhere (one that runs on a GPU, say).
    pub fn with_state(model: &'m Model<'a>, tok: &'m Tokenizer<'a>, state: State) -> Session<'m, 'a> {
        Session { state, ..Session::new(model, tok, 0) }
    }

    pub fn ctx(&self) -> usize {
        self.state.ctx
    }

    /// Runs the following requests with `set` of adapters (empty: the bare model).
    /// A change of set forgets the cached conversation and the kept shared start:
    /// their keys and values came from another set, which is another model. For
    /// the same reason the outside store (`store`) is used by the bare model only.
    pub fn mount(&mut self, set: Vec<Mount>) -> Result<(), &'static str> {
        if lora::same(self.state.mounted(), &set) {
            return Ok(());
        }
        self.state.mount(set)?;
        self.state.reset();
        self.history.clear();
        self.last_prompt.clear();
        self.to_offer.clear();
        self.kept = None;
        Ok(())
    }

    /// Tokens of the kept shared start (0 when none).
    pub fn kept(&self) -> usize {
        self.kept.as_ref().map_or(0, |k| k.0.len())
    }

    /// After a prompt was read: keeps the start it shares with the previous request,
    /// unless the start kept already begins this prompt. Within one conversation the
    /// shared part grows every turn, and the cache holds it anyway; what is worth
    /// keeping apart is the part that different conversations share, which is what
    /// survives here.
    fn keep_shared(&mut self, ids: &[u32]) {
        let shared = common(&self.last_prompt, ids).min(self.state.pos).min(self.state.ctx * 3 / 4);
        self.last_prompt.clear();
        self.last_prompt.extend_from_slice(ids);
        if self.keep_min == 0 || shared < self.keep_min {
            return;
        }
        if self.kept.as_ref().is_some_and(|(toks, _)| ids.starts_with(toks)) {
            return;
        }
        let saved = self.state.save(shared);
        self.kept = Some((ids[..shared].to_vec(), saved));
    }

    /// Generates a reply to `prompt` (already templated). `on_text` gets each new
    /// piece of visible text as it is decided; returning `false` cancels.
    pub fn complete(&mut self, pool: &dyn Pool, prompt: &str, p: &Params, on_text: impl FnMut(&str) -> bool) -> Outcome {
        self.complete_while(pool, prompt, p, on_text, &mut || true)
    }

    /// Like `complete`, but also asks `alive` between prompt chunks (64 tokens), so a
    /// long prompt can be given up part way (the reply is then `Cancelled` and empty;
    /// the part already read stays cached for the next request).
    pub fn complete_while(&mut self, pool: &dyn Pool, prompt: &str, p: &Params, mut on_text: impl FnMut(&str) -> bool, alive: &mut dyn FnMut() -> bool) -> Outcome {
        let mut ids = self.tok.encode(prompt, true);
        let ctx = self.state.ctx;
        // Room to answer: what was asked for, at most a quarter of the context.
        let room = p.max_tokens.clamp(1, (ctx / 4).max(1));
        if ids.len() + room > ctx {
            // Keep the start (system prompt) and the newest end, and room to answer.
            let fit = ctx.saturating_sub(room).max(2);
            let keep_tail = fit / 2;
            let head = fit - keep_tail;
            let tail = ids.split_off(ids.len() - keep_tail);
            ids.truncate(head);
            ids.extend(tail);
        }
        let prompt_tokens = ids.len();
        self.lps.clear();
        self.echoed = 0;
        self.last_timing = StepTiming::default();
        self.state.set_timing(self.timing);
        // Scoring the prompt needs the logits after every one of its tokens.
        let scoring = p.echo && p.logprobs.is_some();
        // Reuse the cached prefix; always recompute at least the last prompt token.
        let mut same = if scoring { 0 } else { common(&self.history, &ids) };
        if let Some((toks, saved)) = self.kept.as_ref().filter(|_| !scoring) {
            if toks.len() > same && ids.len() > toks.len() && ids.starts_with(toks) {
                self.state.restore(saved);
                self.history.clear();
                self.history.extend_from_slice(toks);
                same = toks.len();
            }
        }
        // A start held outside (another conversation's, or one from before a restart).
        // The store holds the bare model's keys and values only: with adapters
        // mounted it is neither read nor written.
        let bare = self.state.mounted().is_empty();
        if let Some(store) = self.store.as_mut().filter(|_| bare && !scoring) {
            let (layers, per) = self.state.kv_shape();
            let found = store.find(&ids, same, layers, per).filter(|&n| n > same && n <= ids.len() && n <= ctx);
            // What the cache holds now goes to the store first, if it is long and
            // this request does not continue it.
            if self.history.len() >= self.store_min && same < self.history.len() / 2 {
                let state = &self.state;
                store.offer(&self.history, layers, per, &mut |l, n, k, v| state.save_layer(l, n, k, v));
            }
            if let Some(n) = found {
                let state = &mut self.state;
                if store.load(n, &mut |l, k, v| state.restore_layer(l, n, k, v)) {
                    self.state.set_pos(n);
                    self.history.clear();
                    self.history.extend_from_slice(&ids[..n]);
                    same = n;
                } else {
                    // Part of another prompt is in the cache now: nothing to reuse.
                    self.history.clear();
                    same = 0;
                }
            }
        }
        same = same.min(ids.len().saturating_sub(1));
        self.history.truncate(same);
        self.state.pos = same;
        let rest = &ids[same..];
        let read_now = rest.len();
        let batch = self.state.batch();
        let chunks = rest.len().div_ceil(batch);
        let vocab = self.model.cfg.vocab;
        if scoring && !ids.is_empty() {
            let top = p.logprobs.unwrap_or(0);
            self.lps.push(TokenLogprob { token: ids[0], logprob: None, top: Vec::new() });
            // Every position's logits are kept for a moment: short passes.
            for chunk in ids.chunks(batch.min(32)) {
                if !alive() {
                    self.lps.clear();
                    return self.done(String::new(), Finish::Cancelled, prompt_tokens, 0, 0, SpecStats::default());
                }
                let all = self.model.verify(pool, &mut self.state, chunk);
                self.history.extend_from_slice(chunk);
                // Row `i` is the model's guess at the token after `chunk[i]`.
                for (row, &tok) in all.chunks_exact(vocab).zip(&ids[self.history.len() - chunk.len() + 1..]) {
                    self.lps.push(logprob::of(row, tok, top));
                }
            }
            self.echoed = self.lps.len();
        }
        for (i, chunk) in rest.chunks(batch).enumerate().filter(|_| !scoring) {
            if !alive() {
                return self.done(String::new(), Finish::Cancelled, prompt_tokens, same, 0, SpecStats::default());
            }
            // Only the last chunk's logits are read.
            if i + 1 < chunks {
                self.model.prefill_part(pool, &mut self.state, chunk);
            } else {
                self.model.prefill(pool, &mut self.state, chunk);
            }
            self.history.extend_from_slice(chunk);
        }
        let mut logits = self.state.logits.to_vec();
        self.keep_shared(&ids);
        // A long read is worth keeping outside: the next program run, or the request
        // after another conversation's, gets it back without reading it again. It is
        // written once the reply is done, so writing does not hold up the first token.
        if bare && read_now >= self.store_min && self.store.is_some() {
            self.to_offer = ids.clone();
        }

        let mut live = p.constraint.as_ref().map(Live::new);
        let mut sampler = Sampler::new(p.temperature, p.seed);
        sampler.top_p = p.top_p;
        sampler.top_k = p.top_k;
        sampler.min_p = p.min_p;
        sampler.repeat_penalty = p.repeat_penalty;
        let mut out = Emitter::new(p.stop.iter().map(|s| s.len()).max().unwrap_or(0));
        let mut made = 0;
        let mut finish = Finish::Length;
        // A token the model already chose (while checking a draft) but has not run
        // yet, with its log-probability when those are asked for.
        let mut pending: Option<(u32, Option<TokenLogprob>)> = None;
        let want_lp = p.logprobs;
        // Draft length adapts: grows while guesses land, shrinks when they miss.
        let mut want = p.draft.min(4);
        let mut stats = SpecStats::default();
        // After guesses that all missed, plain decoding for a while (doubling each
        // time), so text the guesser cannot predict costs almost nothing extra.
        let (mut rest, mut cool) = (0usize, 1usize);
        // Shortest match that may guess: grows by one after guesses that all missed
        // (original text repeats two-token phrases that predict nothing), back to 2
        // when guesses land.
        let mut min_gram = 2usize;
        // Near-tie guard: greedy decoding on a device whose check passes round
        // differently from its single-token passes.
        let guard = self.state.accelerated() && p.temperature <= 0.0;
        // Greedy decoding: a GPU can choose each next token itself and start its pass
        // ahead. With drafting only while no guesses can be checked next (cool-down).
        // A constrained reply picks every token on the host, after the mask.
        self.state.chain_greedy(p.temperature <= 0.0 && p.repeat_penalty == 1.0 && live.is_none());
        self.state.chain_next(p.draft == 0);
        // Opt-in multi-branch draft-tree verification via `SuffixTreeDrafter`.
        let tree_cap = if p.draft_tree
            && p.draft > 0
            && p.temperature <= 0.0
            && p.repeat_penalty == 1.0
            && live.is_none()
            && want_lp.is_none()
        {
            self.state.tree_batch()
        } else {
            0
        };
        if tree_cap > 0 {
            let mut cfg = crate::draft_tree::DraftTreeConfig::default();
            cfg.max_nodes = p.draft.clamp(1, MAX_TREE_NODES);
            cfg.initial_budget = cfg.initial_budget.min(cfg.max_nodes);
            cfg.max_depth = (MAX_TREE_NODES - 1).min(cfg.max_nodes.max(15));
            let d = self.drafter.get_or_insert_with(|| SuffixTreeDrafter::new(cfg));
            if d.config().max_nodes != cfg.max_nodes {
                *d = SuffixTreeDrafter::new(cfg);
            } else {
                d.clear();
            }
            d.extend(&self.history);
        }
        // When a device supports batched greedy decode, hand it up to `greedy_batch()`
        // tokens per submit without CPU round-trips between steps.
        let greedy_batch_cap = if tree_cap == 0
            && p.draft == 0
            && p.temperature <= 0.0
            && p.repeat_penalty == 1.0
            && live.is_none()
            && want_lp.is_none()
            && p.stop.is_empty()
        {
            self.state.greedy_batch()
        } else {
            0
        };
        'gen: while made < p.max_tokens && self.state.pos < ctx {
            // Asked every step, so a cancel lands even while the emitter holds text back.
            if !alive() {
                finish = Finish::Cancelled;
                break;
            }
            let (next, lp) = match pending.take() {
                Some(t) => t,
                None => {
                    let left = (p.max_tokens - made - 1).min(ctx - self.state.pos - 1);
                    let t = pick(&mut sampler, &logits, &self.history, live.as_mut(), left);
                    (t, want_lp.map(|k| logprob::of(&logits, t, k)))
                }
            };
            if self.tok.is_stop(next) {
                finish = Finish::Stop;
                break;
            }
            made += 1;
            self.lps.extend(lp);
            match out.push(&self.tok.piece(next), &p.stop, &mut on_text) {
                Emit::Go => {}
                Emit::Stop(text) => {
                    stats.masks = live.as_ref().map_or(0, |g| g.masks);
                    return self.done(text, Finish::Stop, prompt_tokens, same, made, stats);
                }
                Emit::Cancel => {
                    finish = Finish::Cancelled;
                    break;
                }
            }
            // A finished constrained value ends the reply (no stop token to wait for).
            if live.as_ref().is_some_and(|g| g.finished()) {
                finish = Finish::Stop;
                break;
            }
            if greedy_batch_cap > 0 {
                if made >= p.max_tokens {
                    break;
                }
                let steps = greedy_batch_cap.min(ctx - self.state.pos).min(p.max_tokens - made);
                if steps > 0 {
                    let base_pos = self.state.pos;
                    let base_hist = self.history.len();
                    let mut batch_out = Vec::with_capacity(steps);
                    if let Some(res) = self.state.run_greedy_batch(base_pos, next, steps, self.tok.stop_ids(), &mut batch_out) {
                        self.history.push(next);
                        if res.stopped {
                            debug_assert_eq!(res.ran, batch_out.len() + 1);
                            self.history.extend_from_slice(&batch_out);
                            self.state.pos = base_pos + res.ran;
                            for (i, &t) in batch_out.iter().enumerate() {
                                made += 1;
                                match out.push(&self.tok.piece(t), &p.stop, &mut on_text) {
                                    Emit::Go => {}
                                    Emit::Stop(text) => {
                                        self.history.truncate(base_hist + 1 + i);
                                        self.state.pos = base_pos + 1 + i;
                                        stats.masks = live.as_ref().map_or(0, |g| g.masks);
                                        return self.done(text, Finish::Stop, prompt_tokens, same, made, stats);
                                    }
                                    Emit::Cancel => {
                                        self.history.truncate(base_hist + 1 + i);
                                        self.state.pos = base_pos + 1 + i;
                                        finish = Finish::Cancelled;
                                        break 'gen;
                                    }
                                }
                            }
                            finish = Finish::Stop;
                            break 'gen;
                        }
                        debug_assert_eq!(res.ran, steps);
                        debug_assert_eq!(batch_out.len(), steps);
                        let ran_tail = &batch_out[..res.ran - 1];
                        self.history.extend_from_slice(ran_tail);
                        self.state.pos = base_pos + res.ran;
                        for (i, &t) in ran_tail.iter().enumerate() {
                            made += 1;
                            match out.push(&self.tok.piece(t), &p.stop, &mut on_text) {
                                Emit::Go => {}
                                Emit::Stop(text) => {
                                    self.history.truncate(base_hist + 1 + i);
                                    self.state.pos = base_pos + 1 + i;
                                    stats.masks = live.as_ref().map_or(0, |g| g.masks);
                                    return self.done(text, Finish::Stop, prompt_tokens, same, made, stats);
                                }
                                Emit::Cancel => {
                                    self.history.truncate(base_hist + 1 + i);
                                    self.state.pos = base_pos + 1 + i;
                                    finish = Finish::Cancelled;
                                    break 'gen;
                                }
                            }
                        }
                        pending = Some((batch_out[res.ran - 1], None));
                        continue 'gen;
                    }
                }
            }
            if tree_cap > 0 {
                let drafter = self.drafter.as_mut().expect("drafter initialized");
                let room_nodes = p.draft.clamp(1, MAX_TREE_NODES).min(tree_cap).min(ctx - self.state.pos);
                let room_depth = (p.max_tokens - made).min(ctx - self.state.pos - 1).min(MAX_TREE_NODES - 1);
                drafter.build_adaptive_into(next, room_nodes, room_depth, &mut self.tree_nodes);
                if self.tree_nodes.len() == 1 {
                    self.state.chain_next(drafter.in_cooldown());
                    logits = self.model.forward(pool, &mut self.state, next).to_vec();
                    drafter.observe(0, 0);
                    drafter.push(next);
                    self.history.push(next);
                    continue 'gen;
                }
                let base_pos = self.state.pos;
                let base_hist = self.history.len();
                let offered = self.tree_nodes.len() - 1;
                let near_tie = if guard { NEAR_TIE } else { 0.0 };
                let acc = if self.model.verify_tree_greedy_into(pool, &mut self.state, &self.tree_nodes, &mut self.tree_pairs) {
                    accept_greedy_tree_pairs(&self.tree_nodes, &self.tree_pairs, self.tok.stop_ids(), near_tie)
                } else {
                    self.model.verify_tree_into(pool, &mut self.state, &self.tree_nodes, &mut self.tree_logits);
                    accept_greedy_tree(&self.tree_nodes, &self.tree_logits, vocab, self.tok.stop_ids(), near_tie)
                };
                self.state.compact_tree(base_pos, &acc.path);
                self.history.push(next);
                drafter.push(next);
                let take = acc.tokens.len().min(p.max_tokens - made);
                self.history.extend_from_slice(&acc.tokens[..take]);
                drafter.extend(&acc.tokens[..take]);
                stats.checks += 1;
                stats.drafted += offered;
                stats.accepted += take;
                drafter.observe(offered, take);
                for (i, &t) in acc.tokens[..take].iter().enumerate() {
                    made += 1;
                    match out.push(&self.tok.piece(t), &p.stop, &mut on_text) {
                        Emit::Go => {}
                        Emit::Stop(text) => {
                            self.history.truncate(base_hist + 1 + i);
                            self.state.pos = base_pos + 1 + i;
                            stats.masks = live.as_ref().map_or(0, |g| g.masks);
                            return self.done(text, Finish::Stop, prompt_tokens, same, made, stats);
                        }
                        Emit::Cancel => {
                            self.history.truncate(base_hist + 1 + i);
                            self.state.pos = base_pos + 1 + i;
                            finish = Finish::Cancelled;
                            break 'gen;
                        }
                    }
                }
                if let Some(recheck_t) = acc.recheck_at {
                    if recheck_t == acc.path.len() - 1 && take == acc.tokens.len() && made < p.max_tokens {
                        let last_tok = self.tree_nodes[acc.path[recheck_t]].token;
                        self.state.pos -= 1;
                        logits = self.model.forward(pool, &mut self.state, last_tok).to_vec();
                        stats.rechecks += 1;
                        continue 'gen;
                    }
                }
                if let Some(end) = tree_finish_after_accept(
                    acc.stopped,
                    take,
                    acc.tokens.len(),
                    made,
                    p.max_tokens,
                    self.state.pos,
                    ctx,
                ) {
                    finish = end;
                    break 'gen;
                }
                match acc.bonus {
                    Some(tok) => {
                        pending = Some((tok, None));
                        continue 'gen;
                    }
                    None => break 'gen,
                }
            }
            // Room left for guessed tokens: context, and the tokens still allowed.
            let room = (ctx - self.state.pos - 1).min(p.max_tokens - made).min(want);
            let draft = if room > 0 && rest == 0 { lookup(&self.history, next, room, min_gram) } else { Vec::new() };
            rest = rest.saturating_sub(1);
            if draft.is_empty() {
                if p.draft > 0 {
                    // The step after this one checks no guesses while cooling down, or
                    // when the history's last tokens never occurred before.
                    let quiet = rest > 0 || !may_guess(&self.history, next, min_gram);
                    self.state.chain_next(quiet);
                }
                logits = self.model.forward(pool, &mut self.state, next).to_vec();
                self.history.push(next);
                continue;
            }
            // Check `next` and every guess in one pass over the weights.
            let base = self.state.pos;
            let mut toks = Vec::with_capacity(draft.len() + 1);
            toks.push(next);
            toks.extend_from_slice(&draft);
            let all = self.model.verify(pool, &mut self.state, &toks);
            self.history.push(next);
            let mut took = 0;
            let mut stop_hit = false;
            // A GPU check pass rounds differently from one token at a time (halves on
            // the matrix units): where its top two logits are this close, plain
            // decoding might pick the other one, so that position is redone the way
            // plain decoding does it.
            let mut recheck = false;
            for (i, &guess) in draft.iter().enumerate() {
                let row = &all[i * vocab..(i + 1) * vocab];
                if guard && top2_margin(row) < NEAR_TIE {
                    recheck = true;
                    break;
                }
                // Exactly what plain decoding would pick after toks[..=i].
                let left = p.max_tokens.saturating_sub(made + i + 1).min(ctx.saturating_sub(base + i + 2));
                let x = pick(&mut sampler, row, &self.history, live.as_mut(), left);
                if x != guess {
                    pending = Some((x, want_lp.map(|k| logprob::of(row, x, k))));
                    break;
                }
                if self.tok.is_stop(x) {
                    stop_hit = true;
                    break;
                }
                if let Some(k) = want_lp {
                    self.lps.push(logprob::of(row, x, k));
                }
                self.history.push(x);
                took += 1;
            }
            stats.drafted += draft.len();
            stats.accepted += took;
            stats.checks += 1;
            want = if took == draft.len() { (want * 2).min(p.draft) } else { took + 1 };
            if took == 0 {
                rest = cool;
                cool = (cool * 2).min(32);
                min_gram = (min_gram + 1).min(4);
            } else if took >= 2 {
                cool = 1;
                min_gram = 2;
            }
            // Keep the keys and values of `next` and the accepted guesses only.
            self.state.pos = base + 1 + took;
            if recheck {
                // The last kept token again, alone: its logits as plain decoding has them.
                self.state.pos -= 1;
                logits = self.model.forward(pool, &mut self.state, toks[took]).to_vec();
                stats.rechecks += 1;
            } else if pending.is_none() && !stop_hit {
                logits = all[took * vocab..(took + 1) * vocab].to_vec();
            }
            let accepted_from = self.history.len() - took;
            for k in 0..took {
                let t = self.history[accepted_from + k];
                made += 1;
                match out.push(&self.tok.piece(t), &p.stop, &mut on_text) {
                    Emit::Go => {}
                    Emit::Stop(text) => {
                        stats.masks = live.as_ref().map_or(0, |g| g.masks);
                        return self.done(text, Finish::Stop, prompt_tokens, same, made, stats);
                    }
                    Emit::Cancel => {
                        finish = Finish::Cancelled;
                        break 'gen;
                    }
                }
            }
            // (A pick still pending was taken into the constraint, not yet into the text.)
            if pending.is_none() && live.as_ref().is_some_and(|g| g.finished()) {
                finish = Finish::Stop;
                break;
            }
            if stop_hit {
                finish = Finish::Stop;
                break;
            }
        }
        let text = out.finish(finish != Finish::Cancelled, &mut on_text);
        stats.masks = live.as_ref().map_or(0, |g| g.masks);
        self.done(text, finish, prompt_tokens, same, made, stats)
    }

    fn done(&mut self, text: String, finish: Finish, prompt_tokens: usize, cached: usize, made: usize, stats: SpecStats) -> Outcome {
        self.state.chain_greedy(false);
        self.last_timing = if self.timing { self.state.take_timing() } else { StepTiming::default() };
        self.last_spec = stats;
        // The prompt's positions are as they were read; the reply only came after them.
        let toks = core::mem::take(&mut self.to_offer);
        if let (false, Some(store)) = (toks.is_empty(), self.store.as_mut()) {
            let state = &self.state;
            let (layers, per) = state.kv_shape();
            store.offer(&toks, layers, per, &mut |l, n, k, v| state.save_layer(l, n, k, v));
        }
        // A stop string can end the reply before the last tokens checked were used.
        let echoed = core::mem::take(&mut self.echoed);
        let mut logprobs = core::mem::take(&mut self.lps);
        logprobs.truncate(echoed + made);
        Outcome { text, finish, prompt_tokens, cached_tokens: cached, completion_tokens: made, logprobs, echoed }
    }

    /// How speculative decoding went in the last `complete` call.
    pub fn spec_stats(&self) -> SpecStats {
        self.last_spec
    }
}

/// Speculative decoding counters for one reply.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpecStats {
    /// Check passes run.
    pub checks: usize,
    /// Guessed tokens offered, and how many of them the model agreed with.
    pub drafted: usize,
    pub accepted: usize,
    /// Check-pass positions redone one token at a time (near-ties on a GPU).
    pub rechecks: usize,
    /// Constrained replies: steps where the sampler's own pick broke the constraint
    /// and the full mask was made.
    pub masks: usize,
}

/// The next token: the sampler's own pick when the constraint allows it (the usual
/// case, and cheap to check), else a pick among the tokens the constraint allows.
/// `left`: tokens that may still come after this one.
fn pick(sampler: &mut Sampler, logits: &[f32], history: &[u32], live: Option<&mut Live>, left: usize) -> u32 {
    let t = sampler.sample(logits, history);
    let Some(g) = live else { return t };
    let t = if g.allows(t, left) { t } else { sampler.sample_masked(logits, history, g.mask(left)) };
    g.accept(t);
    t
}

/// Prompt lookup: finds the latest earlier place where the text ended the way it
/// ends now (`history` + `next`) and guesses that what followed then follows again.
/// Free to compute, and right surprisingly often: code, edits, quoting, lists.
/// Top-1 minus top-2 logit below which a GPU check pass's choice is not trusted. The
/// largest difference measured between check-pass and single-token logits (Llama 3.2
/// 3B, Q4_K_M and MLX 4-bit, two prompts, Apple M5) was 0.012 on a margin and 0.010
/// on a logit; two of those can meet, and 0.05 leaves more than twice that again.
const NEAR_TIE: f32 = 0.05;

fn top2_margin(l: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &v in l {
        if v > a {
            b = a;
            a = v;
        } else if v > b {
            b = v;
        }
    }
    a - b
}

/// Whether the step after `next` can find guesses at all: the last `min_gram - 1`
/// tokens up to `next` must have occurred earlier.
fn may_guess(history: &[u32], next: u32, min_gram: usize) -> bool {
    let k = min_gram - 1;
    let len = history.len() + 1;
    if len < k + 1 {
        return false;
    }
    let at = |i: usize| if i == history.len() { next } else { history[i] };
    let tail = len - k;
    (0..tail).any(|start| (0..k).all(|j| at(start + j) == at(tail + j)))
}

/// Guesses after the latest earlier occurrence of the last `min_gram`..4 tokens.
fn lookup(history: &[u32], next: u32, max: usize, min_gram: usize) -> Vec<u32> {
    const NGRAM_MAX: usize = 4;
    let ngram_min = min_gram;
    let len = history.len() + 1;
    let at = |i: usize| if i == history.len() { next } else { history[i] };
    for g in (ngram_min..=NGRAM_MAX.min(len.saturating_sub(1))).rev() {
        let tail = len - g;
        // Latest match first; the match must end before the current tail starts.
        let mut start = tail;
        while start > 0 {
            start -= 1;
            if (0..g).all(|j| at(start + j) == at(tail + j)) {
                // What followed then; past the end, the repeat carries on by itself
                // (a match close to the end means a short loop: keep looping).
                let from = start + g;
                let mut draft = Vec::with_capacity(max);
                for k in 0..max {
                    let i = from + k;
                    draft.push(if i < len { at(i) } else { draft[i - len] });
                }
                return draft;
            }
        }
    }
    Vec::new()
}

enum Emit {
    Go,
    Stop(String),
    Cancel,
}

/// Turns token bytes into streamed text, cutting at stop strings and holding back
/// anything that could still be the start of one. Bytes that can never be valid
/// UTF-8 become U+FFFD as they arrive, so one bad byte never stalls the stream;
/// an unfinished character waits for its next bytes.
struct Emitter {
    text: String,
    /// The start of a character still missing bytes.
    partial: Vec<u8>,
    /// Bytes of `text` already handed out.
    sent: usize,
    hold: usize,
}

impl Emitter {
    fn new(hold: usize) -> Emitter {
        Emitter { text: String::new(), partial: Vec::new(), sent: 0, hold }
    }

    fn decode(&mut self, piece: &[u8]) {
        self.partial.extend_from_slice(piece);
        let mut at = 0;
        loop {
            match core::str::from_utf8(&self.partial[at..]) {
                Ok(s) => {
                    self.text.push_str(s);
                    at = self.partial.len();
                    break;
                }
                Err(e) => {
                    let good = at + e.valid_up_to();
                    // SAFETY: from_utf8 vouched for these bytes.
                    self.text.push_str(unsafe { core::str::from_utf8_unchecked(&self.partial[at..good]) });
                    match e.error_len() {
                        Some(bad) => {
                            self.text.push('\u{fffd}');
                            at = good + bad;
                        }
                        None => {
                            at = good;
                            break;
                        }
                    }
                }
            }
        }
        self.partial.drain(..at);
    }

    fn push(&mut self, piece: &[u8], stop: &[String], on_text: &mut impl FnMut(&str) -> bool) -> Emit {
        self.decode(piece);
        if let Some(at) = stop.iter().filter_map(|s| self.text.find(s.as_str())).min() {
            let text: String = self.text[..at].into();
            if text.len() > self.sent {
                on_text(&text[self.sent..]);
            }
            return Emit::Stop(text);
        }
        let mut upto = self.text.len().saturating_sub(self.hold.saturating_sub(1));
        while upto > self.sent && !self.text.is_char_boundary(upto) {
            upto -= 1;
        }
        if upto > self.sent {
            let go = on_text(&self.text[self.sent..upto]);
            self.sent = upto;
            if !go {
                return Emit::Cancel;
            }
        }
        Emit::Go
    }

    fn finish(mut self, flush: bool, on_text: &mut impl FnMut(&str) -> bool) -> String {
        if !self.partial.is_empty() {
            let rest = core::mem::take(&mut self.partial);
            self.text.push_str(&String::from_utf8_lossy(&rest));
        }
        if flush && self.text.len() > self.sent {
            on_text(&self.text[self.sent..]);
        }
        self.text
    }
}


/// How many leading tokens `a` and `b` share.
fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Termination decision after accepting a speculative draft-tree path.
/// Token/context exhaustion must win over `acc.stopped` so tree decoding matches
/// plain decoding, which exits before predicting a stop token past the budget.
fn tree_finish_after_accept(
    acc_stopped: bool,
    take: usize,
    acc_len: usize,
    made: usize,
    max_tokens: usize,
    pos: usize,
    ctx: usize,
) -> Option<Finish> {
    if take < acc_len || made >= max_tokens || pos >= ctx {
        return Some(Finish::Length);
    }
    if acc_stopped {
        return Some(Finish::Stop);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(pieces: &[&[u8]], stop: &[&str]) -> (Vec<String>, String) {
        let stop: Vec<String> = stop.iter().map(|s| (*s).into()).collect();
        let mut e = Emitter::new(stop.iter().map(|s| s.len()).max().unwrap_or(0));
        let mut got = Vec::new();
        let mut sink = |s: &str| {
            got.push(s.to_string());
            true
        };
        for p in pieces {
            if let Emit::Stop(t) = e.push(p, &stop, &mut sink) {
                return (got, t);
            }
        }
        let t = e.finish(true, &mut sink);
        (got, t)
    }

    #[test]
    fn bad_byte_does_not_stall_the_stream() {
        let (got, text) = stream(&[b"a", &[0xff], b"b", b"c"], &[]);
        assert_eq!(got, ["a", "\u{fffd}", "b", "c"]);
        assert_eq!(text, "a\u{fffd}bc");
    }

    #[test]
    fn split_character_waits_for_its_bytes() {
        let (got, text) = stream(&[b"h", &[0xc3], &[0xa9], b"!"], &[]);
        assert_eq!(got, ["h", "\u{e9}", "!"]);
        assert_eq!(text, "h\u{e9}!");
    }

    #[test]
    fn stop_string_is_cut_and_held_back() {
        let (got, text) = stream(&[b"hi <", b"/s", b"> more"], &["</s>"]);
        assert_eq!(got.concat(), "hi ");
        assert_eq!(text, "hi ");
    }

    #[test]
    fn tree_accept_budget_exhaustion_beats_stop_flag() {
        assert_eq!(tree_finish_after_accept(true, 2, 2, 4, 4, 7, 16), Some(Finish::Length));
        assert_eq!(tree_finish_after_accept(true, 2, 2, 3, 4, 16, 16), Some(Finish::Length));
        assert_eq!(tree_finish_after_accept(true, 1, 2, 4, 4, 7, 16), Some(Finish::Length));
        assert_eq!(tree_finish_after_accept(true, 2, 2, 3, 4, 7, 16), Some(Finish::Stop));
        assert_eq!(tree_finish_after_accept(false, 2, 2, 4, 4, 7, 16), Some(Finish::Length));
        assert_eq!(tree_finish_after_accept(false, 2, 2, 3, 4, 7, 16), None);
    }
}
