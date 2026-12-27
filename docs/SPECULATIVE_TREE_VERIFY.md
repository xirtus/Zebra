# Speculative Draft-Tree Verify Interface Spec (Vulkan / Satin)

Status: **design spec** — pairs with the DP4A `matvec_*_dp4a` and `gemm_*_dp4a`
kernels in `kernels/vulkan/` and targets the SexOS RTX 3070 runtime path once
`Xaebia/sexos#1976` lands on x17. This document defines the ABI only; it does not
modify `#1976` or the existing linear `Session::complete_while` check path.

## Why DP4A + Tiled GEMM + Draft-Tree Verify

On an RTX 3070 Laptop GPU (256-bit GDDR6, 448 GB/s theoretical, ~380–420 GB/s
practical streaming bandwidth), single-token decode is strictly weight-bandwidth
bound while prompt prefill is compute- and weight-reuse bound:

| stage | bottleneck | model ~1.0 GB (1B–1.5B Q4_K_M) | model ~2.0 GB (3B Q4_K_M) |
|---|---|---|---|
| Scalar-warp `matvec_q4k` baseline | LSU + uncoalesced reads + no `x` sharing | ~26.5 tok/s measured floor | ~15–25 tok/s |
| DP4A 8-row/WG + shared `Q8_K` (`matvec_*_dp4a`) | GDDR6 streaming BW (1 pass/tok) | ~350–420 tok/s (est.) | ~180–210 tok/s (est.) |
| Tiled prefill GEMM (`gemm_*_dp4a`, `M=8 x N=8`) | 8x weight reuse + DP4A throughput | >= 1,000+ tok/s prefill (est.) | >= 1,000+ tok/s prefill (est.) |
| Draft-tree verify (3–4 accepted tok/pass) | GDDR6 streaming BW / accepted tok | ~1,050–1,680 eff. tok/s (est.) | ~540–840 eff. tok/s (est.) |

Estimates above assume ~85–94% of peak GDDR6 bandwidth once Bobbin lowers `OpSDot`
to `dp4a.s32.s32.s32` and Satin keeps weights resident in VRAM. Actual numbers
must be measured on x17 with `zebra run --timing` after `#1976` lands.

## Tree Layout (Flat BFS Node Array)

A draft tree holds `K` candidate nodes (`1 <= K <= 16`, fitting in two `M=8`
tiles of `gemm_*_dp4a` with zero new linear kernels). Node `0` is always the
root token (the verified token ready to execute at `base_pos`).

```c
// 16 bytes per node, std430 aligned, <= 256 B for K = 16.
struct VerifyNode {
    uint token;     // token id for embed_row
    int  parent;    // -1 for root (index 0), else strict ancestor index (< node_idx)
    uint depth;     // 0 for root; RoPE position is base_pos + depth
    uint ancestors; // bit j == 1 iff node j is on the path root..=self (K <= 32)
};
```

Topological ordering (`parent < i`) guarantees:
- Node `i`'s KV slot during verification is `base_pos + i` (scratch suffix inside
  the existing KV cache, no second KV allocation).
- Tree attention reads keys/values at `0 .. base_pos` unconditionally plus
  scratch slots `base_pos + j` where `(node[i].ancestors >> j) & 1u != 0u`.
- The linear projections (`WQ/WK/WV/WO/gate/up/down/output`) are **completely
  tree-agnostic**: they run directly via `quantize_q8k` + `gemm_{q4k,q6k}_dp4a`
  with `m = K`, reusing every weight byte once across all `K` tree candidates.

## Required Compute Kernels (Satin root-table cb0 ABI)

All buffers live in `set = 0`; push constants stay well under the 128 B cap.

1. **`embed_tree`** (extension of `embed_row.comp` or batched dispatch):
   - Reads `VerifyNode[i].token` for `i in 0..K`, writes `x[i * dim .. +dim]`.
   - Bindings: `0: Emb`, `1: VerifyNode[]`, `2: X`.
   - Push: `{ uint cols; uint kind; uint bits; uint group; uint head; float scale; uint k; }` (28 B).
2. **`rope_tree`** (position-per-token variant of `rope.comp`):
   - Rotates token `i` at `pos = base_pos + nodes[i].depth` instead of `base_pos + i`.
   - Push adds `base_pos` and reads `nodes[i].depth` from binding `2: VerifyNode[]`.
3. **`attention_tree`** (masked multi-token attention):
   - Grid: `gl_WorkGroupID.x = head`, `gl_WorkGroupID.y = node_idx (0..K-1)`.
   - Reads `q[node_idx]` against cached prefix `0 .. base_pos` (always visible)
     and candidate slots `base_pos + j` for `j in 0..K` where
     `(nodes[node_idx].ancestors >> j) & 1u != 0u`.
   - Push: `{ uint head_dim; uint group; uint kv_dim; uint base_pos; uint k; uint stride; float scale; uint off; }` (32 B).
4. **`argmax_tree` / `tree_accept` (optional device-side compaction)**:
   - For greedy decode (`temperature <= 0.0`, no constraints, no logprobs):
     - Computes `best[i] = argmax(logits[i])` (lowest id tie-break, matching `argmax.comp`).
     - Walks greedily from `cur = 0`: looks for a child `c` with `nodes[c].parent == cur && nodes[c].token == best[cur]`; if found, accepts `c` and continues; else appends `best[cur]` as the bonus token and stops.
     - Compacts accepted KV rows `base_pos + path[t]` into contiguous `base_pos + t` in-place (ascending `t`, safe because `path[t] >= t` under topological order!).
     - Writes `accepted_len` and `out_tokens[0..accepted_len]` for a single tiny readback (<= 64 B).

## Host Trait Extension (Proposed, Not Yet Wired)

```rust
pub struct TreeNode {
    pub token: u32,
    pub parent: i32,
    pub depth: u32,
    pub ancestors: u32,
}

/// Optional method on `zebra::model::Accel`:
/// Verifies up to `tree_batch()` nodes (root at index 0) at `pos` in one weight
/// pass. Writes `nodes.len() * vocab` logits into `all` (row `i` predicts the
/// token following `nodes[i]`). Caller keeps the accepted path and compacts or
/// rolls back KV via `kv_compact_tree(pos, &accepted_indices)`.
fn verify_tree(&mut self, pos: usize, nodes: &[TreeNode], all: &mut [f32]) -> bool {
    false
}
```

Interaction with existing guards in `crates/zebra/src/session.rs`:
- **Exactness / near-tie guard**: When `Session` runs greedy decoding on an
  accelerated device, keep `NEAR_TIE = 0.05` (`top2_margin(row) < NEAR_TIE`) on
  each accepted row's logits so DP4A / f16 rounding flips near ties never
  diverge from single-token decode.
- **Draft sources**: Prompt n-gram lookup (already in `session.rs::lookup`), or
  a tiny resident draft model running in VRAM alongside the target model (zero
  PCIe/DDR4 round-trips).
- **Acceptance metric**: Add `tree_nodes` and `tree_accepted` to `SpecStats`
  only when `verify_tree` is implemented.
- **Fallback**: Devices returning `false` from `verify_tree` continue using the
  existing linear `Accel::run` verify path (`Model::verify`) unchanged.
- **KV safety**: Because `path[t]` is strictly increasing and `path[t] >= t`
  whenever `parent < idx`, in-place compaction copying `base_pos + path[t] -> base_pos + t`
  for `t = 0..accepted` never overwrites an unread source row.

## Milestone Gate (After `Xaebia/sexos#1976`)

1. Wire runtime dispatch for `quantize_q8k` + `{matvec,gemm}_{q4k,q6k}_dp4a`
   behind Vulkan 1.3 `shaderIntegerDotProduct` capability check (keeping
   `matvec_{q4k,q6k}.comp` scalar fallback).
2. Measure 1-pass decode (`zebra run --timing`) and `M=8` prefill on x17 RTX 3070
   and verify logits match `crates/zebra/tests/vulkan_dp4a_sim.rs` tolerances.
3. Implement `embed_tree` / `rope_tree` / `attention_tree` / `verify_tree` with
   CPU parity test mirroring `crates/zebra/tests/speculative.rs`, then record
   accepted-tokens-per-pass and effective tok/s past the 1-pass GDDR6 BW floor.
