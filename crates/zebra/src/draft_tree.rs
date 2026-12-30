// SPDX-License-Identifier: GPL-3.0-only
//! Zero-weight, `#![no_std]` + `alloc` multi-branch speculative draft-tree generator
//! (`SuffixTreeDrafter`) combining prompt lookup and rolling output multi-order
//! n-gram/suffix indexing (`g = 1..=4` hashed, extended backwards up to `g = 31`).
//!
//! Unlike linear lookup (`session.rs::lookup`) or O(|history| * K) scans
//! (`tree::build_ngram_tree`), each order keeps a compact power-of-two open-addressed
//! head table plus a bounded recency ring (`prev`). Ingest is O(1) per token, queries
//! probe at most `max_probes` recent occurrences per order with zero per-step heap
//! allocations, and best-first expected-acceptance expansion packs either deep verbatim
//! chains (code edits, RAG quotes) or multi-branch trees (ambiguous JSON/tool calls)
//! strictly in topological order (`parent < idx`).
//!
//! Combined with greedy verification (`tree::decode_greedy_tree_with_drafter`),
//! output is 100% lossless (token-for-token identical to sequential greedy decode).

use crate::tree::{DraftTree, TreeNode, MAX_TREE_NODES};
use alloc::vec;
use alloc::vec::Vec;

const NUM_ORDERS: usize = 4;
const EXT_CAP: usize = MAX_TREE_NODES - 1;
const MAX_CANDS: usize = 24;
const MAX_FRONTIER: usize = 96;
const EMPTY: u32 = u32::MAX;

/// Configuration for [`SuffixTreeDrafter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftTreeConfig {
    /// Recency window tracked per n-gram order (rounded up to a power of two, >= 64).
    pub window: usize,
    /// Hash bucket count per n-gram order (rounded up to a power of two, >= 64).
    pub hash_buckets: usize,
    /// Shortest n-gram order (`1..=4`) allowed to propose draft roots when hot.
    pub min_gram: usize,
    /// Longest hashed n-gram order (`1..=4`). Matches of order 4 extend up to 31.
    pub max_gram: usize,
    /// Maximum distinct candidate children expanded from root node `0`.
    pub max_branch_root: usize,
    /// Maximum distinct candidate children expanded from depth `>= 1` nodes.
    pub max_branch_inner: usize,
    /// Hard cap on recency-chain probes per order per node (bounds adversarial inputs).
    pub max_probes: usize,
    /// Maximum cooldown steps after consecutive total misses (`accepted == 0`).
    pub max_cooldown: usize,
    /// Starting adaptive node budget (clamped to `1..=max_nodes`).
    pub initial_budget: usize,
    /// Hard upper bound on tree nodes (`1..=MAX_TREE_NODES`).
    pub max_nodes: usize,
    /// Hard upper bound on tree depth (`1..=MAX_TREE_NODES - 1`).
    pub max_depth: usize,
    /// Minimum winning root score required to trigger a draft verify pass.
    pub min_root_score: u32,
    /// Permit `g = 1` continuations to fill secondary branches or dominant repeats.
    pub allow_unigram_fill: bool,
}

impl Default for DraftTreeConfig {
    fn default() -> Self {
        Self {
            window: 16_384,
            hash_buckets: 16_384,
            min_gram: 2,
            max_gram: 4,
            max_branch_root: 4,
            max_branch_inner: 2,
            max_probes: 24,
            max_cooldown: 16,
            initial_budget: 8,
            max_nodes: 16,
            max_depth: 15,
            min_root_score: 64,
            allow_unigram_fill: true,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Cand {
    token: u32,
    score: u32,
    freq: u16,
    best_order: u8,
}

#[derive(Clone, Copy, Default)]
struct FrontierEdge {
    token: u32,
    parent: u8,
    /// Expected-acceptance path score in fixed-point Q10 (`0..=1024`).
    path_q: u16,
    order: u8,
}

#[inline]
fn round_pow2_min64(n: usize) -> usize {
    n.max(64).next_power_of_two()
}

#[inline]
fn hash_tail(slice: &[u32], order: usize) -> u32 {
    let n = slice.len();
    match order {
        1 => slice[n - 1].wrapping_mul(0x9E37_79B9),
        2 => {
            let a = slice[n - 2].wrapping_mul(0x9E37_79B9);
            a.rotate_left(7) ^ slice[n - 1].wrapping_mul(0x85EB_CA6B)
        }
        3 => {
            let a = slice[n - 3].wrapping_mul(0x9E37_79B9);
            let b = a.rotate_left(7) ^ slice[n - 2].wrapping_mul(0x85EB_CA6B);
            b.rotate_left(9) ^ slice[n - 1].wrapping_mul(0xC2B2_AE35)
        }
        _ => {
            let a = slice[n - 4].wrapping_mul(0x9E37_79B9);
            let b = a.rotate_left(7) ^ slice[n - 3].wrapping_mul(0x85EB_CA6B);
            let c = b.rotate_left(9) ^ slice[n - 2].wrapping_mul(0xC2B2_AE35);
            c.rotate_left(11) ^ slice[n - 1].wrapping_mul(0x27D4_EB2F)
        }
    }
}

#[inline]
fn hash_mix(h: u32) -> u32 {
    let x = h ^ (h >> 16);
    x.wrapping_mul(0x7FEB_352D) ^ (x >> 15)
}

#[inline]
fn order_base_and_step(order: usize) -> (u32, u32) {
    match order {
        1 => (8, 2),
        2 => (64, 16),
        3 => (256, 48),
        4 => (1024, 128),
        extra => {
            let bonus = (extra.saturating_sub(4) as u32).min(EXT_CAP.saturating_sub(4) as u32) * 1024;
            (1024 + bonus, 128)
        }
    }
}

#[inline]
fn recency_bonus(dist: usize) -> u32 {
    if dist <= 128 {
        48
    } else if dist <= 512 {
        24
    } else if dist <= 2048 {
        12
    } else {
        4
    }
}

#[inline]
fn order_decay_q(order: usize) -> u32 {
    match order {
        0 | 1 => 420,
        2 => 740,
        3 => 880,
        4..=5 => 950,
        6..=11 => 984,
        _ => 996,
    }
}

#[inline]
fn order_unmatched_div(order: usize) -> u32 {
    match order {
        0 | 1 => 1, // heavy prior toward unmatched on lone unigrams
        2 => 3,
        3 => 8,
        4..=5 => 32,
        _ => 64,
    }
}

/// Fixed-footprint multi-order suffix / prompt-lookup draft-tree generator.
///
/// Tracks `history` plus delayed n-gram occurrence chains (`pos` is indexed only once
/// `history[pos + 1]` exists, eliminating bounds checks in the hot query loop).
pub struct SuffixTreeDrafter {
    cfg: DraftTreeConfig,
    win: usize,
    win_mask: usize,
    bucket_mask: usize,
    /// Flat `[NUM_ORDERS][buckets]` table of newest ending index `pos` (or `EMPTY`).
    heads: Vec<u32>,
    /// Flat `[NUM_ORDERS][window]` linked-list pointers to earlier ending indices.
    prev: Vec<u32>,
    history: Vec<u32>,
    /// Adaptive node budget (`1..=cfg.max_nodes`).
    budget: usize,
    /// Remaining steps to return a 1-node tree after misses (`g >= 4` may override).
    cooldown: usize,
    /// Next cooldown duration on miss (doubles up to `cfg.max_cooldown`).
    cool_step: usize,
    /// Dynamic minimum n-gram order (`cfg.min_gram..=3`).
    min_gram_dyn: usize,
    /// Consecutive steps with at least one accepted drafted token.
    hot_streak: usize,
}

impl SuffixTreeDrafter {
    /// Creates an empty drafter with pre-allocated index tables.
    pub fn new(mut cfg: DraftTreeConfig) -> Self {
        let win = round_pow2_min64(cfg.window);
        let buckets = round_pow2_min64(cfg.hash_buckets);
        cfg.window = win;
        cfg.hash_buckets = buckets;
        cfg.max_gram = cfg.max_gram.clamp(1, NUM_ORDERS);
        cfg.min_gram = cfg.min_gram.clamp(1, cfg.max_gram);
        cfg.max_nodes = cfg.max_nodes.clamp(1, MAX_TREE_NODES);
        cfg.max_depth = cfg.max_depth.clamp(1, MAX_TREE_NODES - 1);
        cfg.initial_budget = cfg.initial_budget.clamp(1, cfg.max_nodes);
        cfg.max_branch_root = cfg.max_branch_root.max(1);
        cfg.max_branch_inner = cfg.max_branch_inner.max(1);
        cfg.max_probes = cfg.max_probes.max(1);
        let heads = vec![EMPTY; NUM_ORDERS * buckets];
        let prev = vec![EMPTY; NUM_ORDERS * win];
        Self {
            cfg,
            win,
            win_mask: win - 1,
            bucket_mask: buckets - 1,
            heads,
            prev,
            history: Vec::new(),
            budget: cfg.initial_budget,
            cooldown: 0,
            cool_step: 1,
            min_gram_dyn: cfg.min_gram,
            hot_streak: 0,
        }
    }

    /// Creates a drafter with [`DraftTreeConfig::default`].
    pub fn with_defaults() -> Self {
        Self::new(DraftTreeConfig::default())
    }

    /// Approximate heap footprint in bytes (index tables + history buffer).
    pub fn memory_bytes(&self) -> usize {
        (self.heads.len() + self.prev.len() + self.history.capacity()) * core::mem::size_of::<u32>()
    }

    /// Active configuration (with rounded power-of-two table dimensions).
    pub fn config(&self) -> DraftTreeConfig {
        self.cfg
    }

    /// Reserves space in the internal token history buffer.
    pub fn reserve_history(&mut self, additional: usize) {
        self.history.reserve(additional);
    }

    /// Tokens ingested so far.
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Current adaptive tree node budget (`1..=max_nodes`).
    pub fn current_budget(&self) -> usize {
        self.budget
    }

    /// Whether the drafter is currently cooling down after consecutive misses.
    pub fn in_cooldown(&self) -> bool {
        self.cooldown > 0
    }

    /// Dynamic minimum n-gram order currently used in adaptive mode.
    pub fn min_gram_active(&self) -> usize {
        self.min_gram_dyn
    }

    /// Clears history, hash tables, and adaptive telemetry without freeing buffers.
    pub fn clear(&mut self) {
        self.heads.fill(EMPTY);
        self.prev.fill(EMPTY);
        self.history.clear();
        self.budget = self.cfg.initial_budget;
        self.cooldown = 0;
        self.cool_step = 1;
        self.min_gram_dyn = self.cfg.min_gram;
        self.hot_streak = 0;
    }

    /// Appends one token to history and indexes all n-grams ending at `len - 2`.
    #[inline]
    pub fn push(&mut self, token: u32) {
        self.history.push(token);
        let len = self.history.len();
        if len < 2 {
            return;
        }
        // Index `end = len - 2` now that its continuation `history[len - 1]` exists.
        // Wrapping `slot = end & (win - 1)` only overwrites `end - win < len - win = min_pos`,
        // so no live entry (`>= min_pos`) ever loses its `prev` link.
        let end = len - 2;
        let slot = end & self.win_mask;
        let buckets = self.bucket_mask + 1;
        let max_g = self.cfg.max_gram.min(end + 1);
        let prefix = &self.history[..=end];
        for g in 1..=max_g {
            let h = (hash_mix(hash_tail(prefix, g)) as usize) & self.bucket_mask;
            let o = g - 1;
            let h_idx = o * buckets + h;
            let old = self.heads[h_idx];
            self.prev[o * self.win + slot] = old;
            self.heads[h_idx] = end as u32;
        }
    }

    /// Appends a slice of tokens in order.
    pub fn extend(&mut self, tokens: &[u32]) {
        self.history.reserve(tokens.len());
        for &t in tokens {
            self.push(t);
        }
    }

    /// Updates adaptive budget, cooldown, and dynamic `min_gram` after a step.
    pub fn observe(&mut self, drafted_nodes: usize, accepted_tokens: usize) {
        if drafted_nodes == 0 {
            self.cooldown = self.cooldown.saturating_sub(1);
            return;
        }
        if accepted_tokens == 0 {
            self.hot_streak = 0;
            self.cooldown = self.cool_step;
            self.cool_step = (self.cool_step * 2).min(self.cfg.max_cooldown.max(1));
            self.budget = (self.budget / 2).max(4.min(self.cfg.max_nodes));
            self.min_gram_dyn = (self.min_gram_dyn + 1).min(3).min(self.cfg.max_gram);
        } else {
            self.hot_streak = self.hot_streak.saturating_add(1);
            self.cooldown = 0;
            self.cool_step = 1;
            self.min_gram_dyn = self.cfg.min_gram;
            if accepted_tokens >= 3 {
                self.budget = self.cfg.max_nodes;
            } else if accepted_tokens == 2 {
                self.budget = (self.budget * 2).clamp(8.min(self.cfg.max_nodes), self.cfg.max_nodes);
            } else {
                self.budget = (self.budget + 2).clamp(6.min(self.cfg.max_nodes), self.cfg.max_nodes);
            }
        }
    }

    /// Builds a tree up to `max_nodes` / `max_depth` ignoring cooldown/budget state.
    pub fn build_into(&self, next: u32, max_nodes: usize, max_depth: usize, out: &mut Vec<TreeNode>) {
        self.build_core(next, max_nodes, max_depth, self.cfg.min_gram, false, out);
    }

    /// Convenience wrapper returning an owned [`DraftTree`].
    pub fn build(&self, next: u32, max_nodes: usize, max_depth: usize) -> DraftTree {
        let mut nodes = Vec::with_capacity(max_nodes.min(MAX_TREE_NODES));
        self.build_into(next, max_nodes, max_depth, &mut nodes);
        DraftTree { nodes }
    }

    /// Builds a tree using adaptive budget, dynamic `min_gram`, and cooldown gating.
    ///
    /// During cooldown, cold `g <= 3` matches return a 1-node tree (`K = 1`) for zero
    /// wasted verify overhead, while exact `g >= 4` hits override cooldown immediately
    /// so sudden verbatim quotes/code blocks are caught on the very first token.
    pub fn build_adaptive_into(&self, next: u32, room_nodes: usize, room_depth: usize, out: &mut Vec<TreeNode>) {
        let cap = room_nodes.min(self.budget).min(self.cfg.max_nodes).min(MAX_TREE_NODES);
        let depth = room_depth.min(self.cfg.max_depth).min(MAX_TREE_NODES - 1);
        self.build_core(next, cap, depth, self.min_gram_dyn, self.cooldown > 0, out);
    }

    /// Convenience wrapper returning an owned adaptive [`DraftTree`].
    pub fn build_adaptive(&self, next: u32, room_nodes: usize, room_depth: usize) -> DraftTree {
        let mut nodes = Vec::with_capacity(room_nodes.min(self.budget).min(MAX_TREE_NODES));
        self.build_adaptive_into(next, room_nodes, room_depth, &mut nodes);
        DraftTree { nodes }
    }

    fn gather_cands(
        &self,
        tail: &[u32],
        min_gram: usize,
        allow_unigram: bool,
        cands: &mut [Cand; MAX_CANDS],
    ) -> (usize, u8, u32) {
        let h_len = self.history.len();
        if h_len < 2 || tail.is_empty() {
            return (0, 0, 0);
        }
        let min_pos = h_len.saturating_sub(self.win);
        let buckets = self.bucket_mask + 1;
        let max_g = self.cfg.max_gram.min(tail.len());
        let floor_g = if allow_unigram { 1 } else { min_gram.max(1) };
        let mut n_cands = 0usize;
        let mut best_order = 0u8;
        let mut best_score = 0u32;

        // Probe longest order down to `floor_g` (skip low-order noise once a strong
        // higher-order match exists so unrelated bigrams/trigrams don't steal trunk budget).
        for g in (floor_g..=max_g).rev() {
            if g == 1 && (n_cands >= 2 || best_order >= 3) {
                break;
            }
            if g < 4 && best_order >= 5 && n_cands >= 1 {
                break;
            }
            let h = (hash_mix(hash_tail(tail, g)) as usize) & self.bucket_mask;
            let o = g - 1;
            let mut cur = self.heads[o * buckets + h];
            let mut probes = 0usize;
            while cur != EMPTY && probes < self.cfg.max_probes {
                let end = cur as usize;
                if end < min_pos {
                    break;
                }
                if end + 1 >= g && end + 1 < h_len {
                    let match_start = end + 1 - g;
                    let tail_start = tail.len() - g;
                    let mut exact = true;
                    for j in 0..g {
                        if self.history[match_start + j] != tail[tail_start + j] {
                            exact = false;
                            break;
                        }
                    }
                    if exact {
                        // Extend matches beyond `max_gram` directly against `history`.
                        let mut eff_g = g;
                        if g == self.cfg.max_gram {
                            let max_ext = EXT_CAP.min(tail.len()).min(end + 1);
                            while eff_g < max_ext
                                && self.history[end - eff_g] == tail[tail.len() - 1 - eff_g]
                            {
                                eff_g += 1;
                            }
                        }
                        let cont = self.history[end + 1];
                        let (base, step) = order_base_and_step(eff_g);
                        let rec = recency_bonus(h_len - end);
                        let mut found = None;
                        for (ci, c) in cands[..n_cands].iter().enumerate() {
                            if c.token == cont {
                                found = Some(ci);
                                break;
                            }
                        }
                        let slot = match found {
                            Some(ci) => {
                                let c = &mut cands[ci];
                                c.freq = c.freq.saturating_add(1);
                                if eff_g as u8 > c.best_order {
                                    c.best_order = eff_g as u8;
                                    c.score = c.score.saturating_add(base + rec);
                                } else {
                                    c.score = c.score.saturating_add(step + (rec >> 2));
                                }
                                c.score
                            }
                            None => {
                                if n_cands < MAX_CANDS {
                                    cands[n_cands] = Cand {
                                        token: cont,
                                        score: base + rec,
                                        freq: 1,
                                        best_order: eff_g as u8,
                                    };
                                    let sc = cands[n_cands].score;
                                    n_cands += 1;
                                    sc
                                } else {
                                    0
                                }
                            }
                        };
                        if eff_g as u8 > best_order {
                            best_order = eff_g as u8;
                        }
                        if slot > best_score {
                            best_score = slot;
                        }
                    }
                }
                let next_cur = self.prev[o * self.win + (end & self.win_mask)];
                if next_cur == EMPTY || next_cur >= cur {
                    break;
                }
                cur = next_cur;
                probes += 1;
            }
        }
        (n_cands, best_order, best_score)
    }

    fn build_tail(&self, nodes: &[TreeNode], node_idx: usize, tail: &mut [u32; EXT_CAP]) -> usize {
        // Walk ancestors backwards into `tail` (max `EXT_CAP` tokens), then reverse.
        let mut len = 0usize;
        let mut cur = node_idx as i32;
        while cur >= 0 && len < EXT_CAP {
            let n = nodes[cur as usize];
            tail[len] = n.token;
            len += 1;
            cur = n.parent;
        }
        let need_hist = EXT_CAP - len;
        let h_len = self.history.len();
        let take_hist = need_hist.min(h_len);
        for i in 0..take_hist {
            tail[len + i] = self.history[h_len - 1 - i];
        }
        let total = len + take_hist;
        tail[..total].reverse();
        total
    }

    fn push_children(
        &self,
        nodes: &[TreeNode],
        node_idx: usize,
        parent_q: u32,
        branch_cap: usize,
        min_gram: usize,
        allow_unigram: bool,
        frontier: &mut [FrontierEdge; MAX_FRONTIER],
        f_len: &mut usize,
    ) -> (u8, u32) {
        let mut tail = [0u32; EXT_CAP];
        let t_len = self.build_tail(nodes, node_idx, &mut tail);
        let mut cands = [Cand::default(); MAX_CANDS];
        let (n_cands, best_order, best_score) =
            self.gather_cands(&tail[..t_len], min_gram, allow_unigram, &mut cands);
        if n_cands == 0 {
            return (0, 0);
        }
        // Sort descending by (score, best_order, token) using tiny insertion sort.
        for i in 1..n_cands {
            let key = cands[i];
            let mut j = i;
            while j > 0
                && (cands[j - 1].score < key.score
                    || (cands[j - 1].score == key.score && cands[j - 1].best_order < key.best_order))
            {
                cands[j] = cands[j - 1];
                j -= 1;
            }
            cands[j] = key;
        }
        let total_score: u32 = cands[..n_cands].iter().map(|c| c.score).sum();
        let unmatched = total_score / order_unmatched_div(best_order as usize);
        let denom = total_score.saturating_add(unmatched).max(1);
        let decay = order_decay_q(best_order as usize);
        let take = n_cands.min(branch_cap);
        for c in &cands[..take] {
            if c.score == 0 {
                continue;
            }
            let edge_q = (c.score as u64 * 1024 / denom as u64).min(1024) as u32;
            let q = ((parent_q as u64 * edge_q as u64 / 1024) * decay as u64 / 1024) as u16;
            if q == 0 {
                continue;
            }
            let edge = FrontierEdge {
                token: c.token,
                parent: node_idx as u8,
                path_q: q,
                order: c.best_order,
            };
            if *f_len < MAX_FRONTIER {
                frontier[*f_len] = edge;
                *f_len += 1;
            } else {
                // Replace the lowest-priority edge if the new edge beats it.
                let mut min_i = 0usize;
                for i in 1..MAX_FRONTIER {
                    if frontier[i].path_q < frontier[min_i].path_q {
                        min_i = i;
                    }
                }
                if edge.path_q > frontier[min_i].path_q {
                    frontier[min_i] = edge;
                }
            }
        }
        (best_order, best_score)
    }

    fn build_core(
        &self,
        next: u32,
        max_nodes: usize,
        max_depth: usize,
        min_gram: usize,
        cooldown_active: bool,
        out: &mut Vec<TreeNode>,
    ) {
        out.clear();
        out.push(TreeNode {
            token: next,
            parent: -1,
            depth: 0,
            ancestors: 1,
        });
        let cap = max_nodes.min(self.cfg.max_nodes).min(MAX_TREE_NODES);
        let d_cap = max_depth.min(self.cfg.max_depth).min(MAX_TREE_NODES - 1);
        if cap <= 1 || d_cap == 0 || self.history.len() < 2 {
            return;
        }
        let mut frontier = [FrontierEdge::default(); MAX_FRONTIER];
        let mut f_len = 0usize;
        let root_allow_uni = self.cfg.min_gram == 1
            && !cooldown_active
            && (self.hot_streak >= 2 || self.cfg.min_root_score <= 16);
        let (root_order, root_score) = self.push_children(
            out,
            0,
            1024,
            self.cfg.max_branch_root,
            min_gram,
            root_allow_uni,
            &mut frontier,
            &mut f_len,
        );
        if f_len == 0 {
            return;
        }
        // Cooldown gate: skip verify unless an exact >=4-gram hit overrides cooldown.
        if cooldown_active && root_order < 4 {
            return;
        }
        // Cold root gate: refuse noisy lone matches below configured score threshold.
        if root_score < self.cfg.min_root_score && !(root_order >= 2 && self.hot_streak >= 2) {
            return;
        }
        // Cap weak-order trees so accidental bigram hits stay inside the fast n<=8 band
        // while exact >=4-gram hits unlock the full 16..=32 node depth budget.
        let eff_cap = match root_order {
            0..=2 => cap.min(8),
            3 if self.hot_streak < 2 => cap.min(16),
            _ => cap,
        };
        // Best-first expected-acceptance expansion: drives deep on high-confidence
        // verbatim chains while automatically splitting on ambiguous multi-branch hits.
        while out.len() < eff_cap && f_len > 0 {
            let mut best_i = 0usize;
            for i in 1..f_len {
                if frontier[i].path_q > frontier[best_i].path_q
                    || (frontier[i].path_q == frontier[best_i].path_q
                        && frontier[i].order > frontier[best_i].order)
                {
                    best_i = i;
                }
            }
            let edge = frontier[best_i];
            f_len -= 1;
            frontier[best_i] = frontier[f_len];
            let idx = out.len();
            let p_idx = edge.parent as usize;
            let p = out[p_idx];
            out.push(TreeNode {
                token: edge.token,
                parent: edge.parent as i32,
                depth: p.depth + 1,
                ancestors: p.ancestors | (1u32 << idx),
            });
            let depth = p.depth as usize + 1;
            if out.len() < eff_cap && depth < d_cap {
                self.push_children(
                    out,
                    idx,
                    edge.path_q as u32,
                    self.cfg.max_branch_inner,
                    min_gram,
                    self.cfg.allow_unigram_fill,
                    &mut frontier,
                    &mut f_len,
                );
            }
        }
    }
}
