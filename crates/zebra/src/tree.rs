// SPDX-License-Identifier: GPL-3.0-only
//! Multi-branch speculative draft-tree construction, verification, acceptance, and
//! in-place KV cache compaction (ABI defined in `docs/SPECULATIVE_TREE_VERIFY.md`).
//!
//! Every tree stores `1..=MAX_TREE_NODES` nodes in strict topological order
//! (`parent < idx`), with root at index `0`. Because `ancestors` fits in a `u32`,
//! arbitrary branching and depths up to 32 share one linear weight pass without
//! allocating a second KV cache: node `i` writes scratch slot `base_pos + i`,
//! attends strictly to `0..base_pos` plus its ancestor bitmask, and accepted
//! slots compact in place ascending (`path[t] >= t` guarantees no unread overwrite).

use crate::draft_tree::SuffixTreeDrafter;
use crate::f16::f16_to_f32;
use crate::model::{Model, State};
use crate::ops::{self, Pool};
use alloc::vec;
use alloc::vec::Vec;

pub use crate::draft_tree::DraftTreeConfig;

/// Maximum nodes supported by the 32-bit `TreeNode::ancestors` mask.
pub const MAX_TREE_NODES: usize = 32;

/// One node of a flat topological BFS draft tree (16 B, std430-compatible).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeNode {
    /// Token id to embed and feed at this node.
    pub token: u32,
    /// `-1` for root (`idx == 0`), else strict ancestor index (`< idx`).
    pub parent: i32,
    /// Depth from root (`0` for root); RoPE position is `base_pos + depth`.
    pub depth: u32,
    /// Bit `j` is set iff node `j` lies on the path `root..=self`.
    pub ancestors: u32,
}

const _: () = assert!(core::mem::size_of::<TreeNode>() == 16);

/// Validates topological order, depth, and ancestor bitmask invariants.
pub fn validate_tree(nodes: &[TreeNode]) -> Result<(), &'static str> {
    if nodes.is_empty() {
        return Err("draft tree is empty");
    }
    if nodes.len() > MAX_TREE_NODES {
        return Err("draft tree exceeds MAX_TREE_NODES (32)");
    }
    let root = nodes[0];
    if root.parent != -1 || root.depth != 0 || root.ancestors != 1 {
        return Err("draft tree root must have parent=-1, depth=0, ancestors=1");
    }
    for (i, n) in nodes.iter().enumerate().skip(1) {
        if n.parent < 0 || n.parent as usize >= i {
            return Err("draft tree parent must satisfy 0 <= parent < idx");
        }
        let p = nodes[n.parent as usize];
        if n.depth != p.depth + 1 {
            return Err("draft tree node depth must equal parent depth + 1");
        }
        let want_mask = p.ancestors | (1u32 << i);
        if n.ancestors != want_mask {
            return Err("draft tree node ancestors mask does not match parent path");
        }
    }
    Ok(())
}

/// Safe builder for a valid topological [`TreeNode`] array.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftTree {
    pub nodes: Vec<TreeNode>,
}

impl DraftTree {
    /// Creates a tree containing only the verified root token at index `0`.
    pub fn root(token: u32) -> Self {
        Self {
            nodes: vec![TreeNode {
                token,
                parent: -1,
                depth: 0,
                ancestors: 1,
            }],
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Appends a child of `parent` if capacity permits; returns the new node index.
    pub fn push_child(&mut self, parent: usize, token: u32) -> Option<usize> {
        let idx = self.nodes.len();
        if idx >= MAX_TREE_NODES || parent >= idx {
            return None;
        }
        let p = self.nodes[parent];
        self.nodes.push(TreeNode {
            token,
            parent: parent as i32,
            depth: p.depth + 1,
            ancestors: p.ancestors | (1u32 << idx),
        });
        Some(idx)
    }

    /// Reconstructs the token sequence along the path `root..=node_idx`.
    pub fn path_tokens(&self, node_idx: usize) -> Vec<u32> {
        let mut out = Vec::new();
        let mut cur = node_idx as i32;
        while cur >= 0 {
            let n = self.nodes[cur as usize];
            out.push(n.token);
            cur = n.parent;
        }
        out.reverse();
        out
    }
}

/// Builds a multi-branch BFS n-gram draft tree rooted at `next` from `history`.
///
/// Unlike single-chain lookup, ambiguous earlier matches branch up to `max_branch`
/// distinct continuations per node (latest match first, preferring longer n-grams),
/// packing up to `max_nodes` candidates within `max_depth` into one verify pass.
pub fn build_ngram_tree(
    history: &[u32],
    next: u32,
    max_nodes: usize,
    max_depth: usize,
    max_branch: usize,
    min_gram: usize,
) -> DraftTree {
    const NGRAM_MAX: usize = 4;
    let mut tree = DraftTree::root(next);
    let cap = max_nodes.min(MAX_TREE_NODES);
    if cap <= 1 || max_depth == 0 || max_branch == 0 || min_gram == 0 {
        return tree;
    }
    let mut cursor = 0usize;
    // Per-node prefix cache avoids walking parent chains on every match probe.
    let mut prefixes: Vec<Vec<u32>> = vec![vec![next]];
    while cursor < tree.nodes.len() && tree.nodes.len() < cap {
        let depth = tree.nodes[cursor].depth as usize;
        if depth >= max_depth {
            cursor += 1;
            continue;
        }
        let branch = if cursor == 0 { max_branch } else { max_branch.min(2) };
        let path_tail = prefixes[cursor].clone();
        let total = history.len() + path_tail.len();
        let at = |i: usize| {
            if i < history.len() {
                history[i]
            } else {
                path_tail[i - history.len()]
            }
        };
        let mut added: Vec<u32> = Vec::new();
        for g in (min_gram..=NGRAM_MAX.min(total.saturating_sub(1))).rev() {
            let tail = total - g;
            let mut start = tail;
            while start > 0 && added.len() < branch && tree.nodes.len() < cap {
                start -= 1;
                if (0..g).all(|j| at(start + j) == at(tail + j)) {
                    let cand_pos = start + g;
                    let cand = if cand_pos < total {
                        at(cand_pos)
                    } else {
                        continue;
                    };
                    if !added.contains(&cand) {
                        added.push(cand);
                        if let Some(child_idx) = tree.push_child(cursor, cand) {
                            let mut cp = path_tail.clone();
                            cp.push(cand);
                            prefixes.push(cp);
                            debug_assert_eq!(child_idx, prefixes.len() - 1);
                        }
                    }
                }
            }
            if !added.is_empty() {
                break;
            }
        }
        cursor += 1;
    }
    tree
}

/// Result of greedy verification over a [`DraftTree`]'s logits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeAccept {
    /// Accepted node indices starting at `0` (strictly increasing, `path[t] >= t`).
    pub path: Vec<usize>,
    /// Accepted drafted tokens (`nodes[path[1..]].token`), excluding root and bonus.
    pub tokens: Vec<u32>,
    /// Next verified token emitted after `path`, or `None` on stop / near-tie recheck.
    pub bonus: Option<u32>,
    /// `true` when the greedy token after the accepted path is in `stop_ids`.
    pub stopped: bool,
    /// When `near_tie > 0.0` triggers on step `t` of `path`, callers redo that node
    /// with single-token decode to prevent half/DP4A tie flips.
    pub recheck_at: Option<usize>,
}

fn argmax_and_margin(logits: &[f32]) -> (u32, f32) {
    let mut best = 0usize;
    let mut a = f32::NEG_INFINITY;
    let mut b = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > a {
            b = a;
            a = v;
            best = i;
        } else if v > b {
            b = v;
        }
    }
    (best as u32, a - b)
}

/// Like [`accept_greedy_tree`], consuming precomputed `(argmax_tok, top1_minus_top2_margin)`
/// pairs (e.g. from GPU `argmax_top2_rows`, avoiding multi-megabyte logit readbacks).
pub fn accept_greedy_tree_pairs(
    nodes: &[TreeNode],
    pairs: &[(u32, f32)],
    stop_ids: &[u32],
    near_tie: f32,
) -> TreeAccept {
    debug_assert_eq!(pairs.len(), nodes.len());
    let mut path = vec![0usize];
    let mut tokens = Vec::new();
    let mut cur = 0usize;
    loop {
        let (best, margin) = pairs[cur];
        if near_tie > 0.0 && margin < near_tie {
            let recheck_at = Some(path.len() - 1);
            return TreeAccept {
                path,
                tokens,
                bonus: None,
                stopped: false,
                recheck_at,
            };
        }
        if stop_ids.contains(&best) {
            return TreeAccept {
                path,
                tokens,
                bonus: None,
                stopped: true,
                recheck_at: None,
            };
        }
        let child = nodes
            .iter()
            .enumerate()
            .skip(cur + 1)
            .find(|(_, n)| n.parent == cur as i32 && n.token == best)
            .map(|(idx, _)| idx);
        match child {
            Some(c) => {
                path.push(c);
                tokens.push(best);
                cur = c;
            }
            None => {
                return TreeAccept {
                    path,
                    tokens,
                    bonus: Some(best),
                    stopped: false,
                    recheck_at: None,
                };
            }
        }
    }
}

/// Walks `nodes` greedily from root `0` using `all_logits` (`nodes.len() * vocab`).
pub fn accept_greedy_tree(
    nodes: &[TreeNode],
    all_logits: &[f32],
    vocab: usize,
    stop_ids: &[u32],
    near_tie: f32,
) -> TreeAccept {
    debug_assert_eq!(all_logits.len(), nodes.len() * vocab);
    let pairs: Vec<(u32, f32)> = (0..nodes.len())
        .map(|i| argmax_and_margin(&all_logits[i * vocab..(i + 1) * vocab]))
        .collect();
    accept_greedy_tree_pairs(nodes, &pairs, stop_ids, near_tie)
}

/// Compacts accepted KV scratch rows `base_pos + path[t] -> base_pos + t` in place.
///
/// Safe with zero scratch allocation because topological ordering guarantees `path`
/// is strictly increasing with `path[t] >= t`, so ascending copies never overwrite an
/// unread source slot.
pub fn compact_kv_rows(
    kc: &mut [u16],
    vc: &mut [u16],
    layers: usize,
    ctx: usize,
    kvd: usize,
    base_pos: usize,
    path: &[usize],
) {
    let mut prev: Option<usize> = None;
    for (t, &idx) in path.iter().enumerate() {
        assert!(idx >= t, "compact_kv_rows: path[{t}]={idx} violates path[t] >= t");
        if let Some(p) = prev {
            assert!(idx > p, "compact_kv_rows: path must be strictly increasing");
        }
        assert!(base_pos + idx < ctx, "compact_kv_rows: slot out of bounds");
        prev = Some(idx);
    }
    for l in 0..layers {
        let base = l * ctx * kvd;
        for (t, &idx) in path.iter().enumerate() {
            if idx == t {
                continue;
            }
            let src = base + (base_pos + idx) * kvd;
            let dst = base + (base_pos + t) * kvd;
            kc.copy_within(src..src + kvd, dst);
            vc.copy_within(src..src + kvd, dst);
        }
    }
}

/// Tree-masked attention for one head across all `nodes.len()` candidate queries.
///
/// Query `i` attends unconditionally to prefix `0..base_pos` and to candidate slots
/// `base_pos + j` where `(nodes[i].ancestors >> j) & 1 != 0`, matching sequential
/// `ops::attend` along each node's root-to-node path.
///
/// # Safety
/// `o.add(i * os + d)` for `i < nodes.len()`, `d < hd` must be valid for exclusive writes.
pub unsafe fn attend_tree_raw(
    q: &[f32],
    qs: usize,
    k: &[u16],
    v: &[u16],
    stride: usize,
    nodes: &[TreeNode],
    base_pos: usize,
    hd: usize,
    scale: f32,
    sc: &mut [f32],
    o: *mut f32,
    os: usize,
) {
    let n = nodes.len();
    assert!(n >= 1 && q.len() >= (n - 1) * qs + hd);
    let nk = base_pos + n;
    assert!(k.len() >= (nk - 1) * stride + hd && v.len() >= (nk - 1) * stride + hd);
    assert!(sc.len() >= nk);
    let mut vis = Vec::with_capacity(nk);
    for (i, node) in nodes.iter().enumerate() {
        vis.clear();
        for p in 0..base_pos {
            vis.push(p);
        }
        let mask = node.ancestors;
        for j in 0..n {
            if (mask >> j) & 1 != 0 {
                vis.push(base_pos + j);
            }
        }
        let qi = &q[i * qs..i * qs + hd];
        for (s_idx, &slot) in vis.iter().enumerate() {
            let kj = &k[slot * stride..slot * stride + hd];
            let dot: f32 = qi.iter().zip(kj).map(|(&a, &b)| a * f16_to_f32(b)).sum();
            sc[s_idx] = dot * scale;
        }
        ops::softmax(&mut sc[..vis.len()]);
        let out = core::slice::from_raw_parts_mut(o.add(i * os), hd);
        out.fill(0.0);
        for (&prob, &slot) in sc[..vis.len()].iter().zip(&vis) {
            let vj = &v[slot * stride..slot * stride + hd];
            for (dst, &b) in out.iter_mut().zip(vj) {
                *dst += prob * f16_to_f32(b);
            }
        }
    }
}

/// Telemetry for [`decode_greedy_tree`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeStats {
    /// Forward/verify invocations executed.
    pub passes: usize,
    /// Candidate draft nodes offered (excluding root node `0`).
    pub drafted_nodes: usize,
    /// Drafted tokens accepted from those candidate nodes.
    pub accepted_tokens: usize,
    /// Nodes redone individually after triggering `near_tie`.
    pub rechecks: usize,
}

impl TreeStats {
    /// Fraction of drafted nodes that landed on the greedy path.
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted_nodes == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.drafted_nodes as f64
        }
    }

    /// Average committed output tokens per model forward/verify pass.
    pub fn tokens_per_pass(&self) -> f64 {
        if self.passes == 0 {
            0.0
        } else {
            (self.passes + self.accepted_tokens) as f64 / self.passes as f64
        }
    }
}

/// Greedy multi-branch draft-tree decode starting with `first` at `state.pos`.
///
/// Reuses `Model::verify_tree` when `build_ngram_tree` finds at least one draft
/// branch, compacting accepted KV rows in place (`state.compact_tree`) and falling
/// back cleanly to `Model::forward` when no candidate matches or on near-tie.
pub fn decode_greedy_tree(
    model: &Model<'_>,
    pool: &dyn Pool,
    state: &mut State,
    history: &mut Vec<u32>,
    first: u32,
    max_tokens: usize,
    stop_ids: &[u32],
    max_nodes: usize,
    max_depth: usize,
    max_branch: usize,
    min_gram: usize,
    near_tie: f32,
) -> (Vec<u32>, TreeStats) {
    let mut out = Vec::new();
    let mut stats = TreeStats::default();
    let mut cur = first;
    let vocab = model.cfg.vocab;
    while out.len() < max_tokens && state.pos < state.ctx {
        if stop_ids.contains(&cur) {
            break;
        }
        out.push(cur);
        if out.len() >= max_tokens || state.pos >= state.ctx {
            break;
        }
        let room_nodes = max_nodes.min(state.ctx - state.pos).min(MAX_TREE_NODES);
        let room_depth = max_depth.min(max_tokens - out.len()).min(state.ctx - state.pos - 1);
        let tree = build_ngram_tree(history, cur, room_nodes, room_depth, max_branch, min_gram);
        if tree.len() == 1 {
            let logits = model.forward(pool, state, cur);
            stats.passes += 1;
            history.push(cur);
            cur = argmax_and_margin(logits).0;
            continue;
        }
        let base_pos = state.pos;
        let all = model.verify_tree(pool, state, &tree.nodes);
        stats.passes += 1;
        stats.drafted_nodes += tree.len() - 1;
        let acc = accept_greedy_tree(&tree.nodes, &all, vocab, stop_ids, near_tie);
        state.compact_tree(base_pos, &acc.path);
        history.push(cur);
        let take = acc.tokens.len().min(max_tokens - out.len());
        history.extend_from_slice(&acc.tokens[..take]);
        out.extend_from_slice(&acc.tokens[..take]);
        stats.accepted_tokens += take;
        if let Some(recheck_t) = acc.recheck_at {
            if recheck_t == acc.path.len() - 1 && out.len() < max_tokens {
                let last_node = tree.nodes[acc.path[recheck_t]];
                state.pos -= 1;
                let logits = model.forward(pool, state, last_node.token);
                stats.rechecks += 1;
                cur = argmax_and_margin(logits).0;
                continue;
            }
        }
        if acc.stopped || take < acc.tokens.len() {
            break;
        }
        match acc.bonus {
            Some(tok) => cur = tok,
            None => break,
        }
    }
    (out, stats)
}

/// Greedy multi-branch draft-tree decode driven by an indexed [`SuffixTreeDrafter`].
///
/// Reuses a single `Vec<TreeNode>` buffer across steps (zero per-step tree heap churn),
/// feeds accepted tokens and miss feedback into `drafter`, and produces output
/// token-for-token identical to sequential greedy decoding.
pub fn decode_greedy_tree_with_drafter(
    model: &Model<'_>,
    pool: &dyn Pool,
    state: &mut State,
    drafter: &mut SuffixTreeDrafter,
    first: u32,
    max_tokens: usize,
    stop_ids: &[u32],
    max_nodes: usize,
    max_depth: usize,
    near_tie: f32,
) -> (Vec<u32>, TreeStats) {
    let mut out = Vec::new();
    let mut stats = TreeStats::default();
    let mut nodes_buf = Vec::with_capacity(max_nodes.min(MAX_TREE_NODES));
    let mut cur = first;
    let vocab = model.cfg.vocab;
    while out.len() < max_tokens && state.pos < state.ctx {
        if stop_ids.contains(&cur) {
            break;
        }
        out.push(cur);
        if out.len() >= max_tokens || state.pos >= state.ctx {
            break;
        }
        let room_nodes = max_nodes.min(state.ctx - state.pos).min(MAX_TREE_NODES);
        let room_depth = max_depth.min(max_tokens - out.len()).min(state.ctx - state.pos - 1);
        drafter.build_adaptive_into(cur, room_nodes, room_depth, &mut nodes_buf);
        if nodes_buf.len() == 1 {
            let logits = model.forward(pool, state, cur);
            stats.passes += 1;
            drafter.observe(0, 0);
            drafter.push(cur);
            cur = argmax_and_margin(logits).0;
            continue;
        }
        let base_pos = state.pos;
        let offered = nodes_buf.len() - 1;
        let all = model.verify_tree(pool, state, &nodes_buf);
        stats.passes += 1;
        stats.drafted_nodes += offered;
        let acc = accept_greedy_tree(&nodes_buf, &all, vocab, stop_ids, near_tie);
        state.compact_tree(base_pos, &acc.path);
        drafter.push(cur);
        let take = acc.tokens.len().min(max_tokens - out.len());
        drafter.extend(&acc.tokens[..take]);
        out.extend_from_slice(&acc.tokens[..take]);
        stats.accepted_tokens += take;
        drafter.observe(offered, take);
        if let Some(recheck_t) = acc.recheck_at {
            if recheck_t == acc.path.len() - 1 && out.len() < max_tokens {
                let last_node = nodes_buf[acc.path[recheck_t]];
                state.pos -= 1;
                let logits = model.forward(pool, state, last_node.token);
                stats.rechecks += 1;
                cur = argmax_and_margin(logits).0;
                continue;
            }
        }
        if acc.stopped || take < acc.tokens.len() {
            break;
        }
        match acc.bonus {
            Some(tok) => cur = tok,
            None => break,
        }
    }
    (out, stats)
}
