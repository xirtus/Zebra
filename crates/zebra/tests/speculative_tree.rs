// SPDX-License-Identifier: GPL-3.0-only
//! Self-contained parity and benchmark tests for multi-branch speculative draft-tree
//! verification (`zebra::tree`, ABI in `docs/SPECULATIVE_TREE_VERIFY.md`).

use zebra::f16::f32_to_f16;
use zebra::model::{Config, Ffn, Layer, Model, State};
use zebra::ops::{Mat, RopeKind};
use zebra::quant::GgmlType;
use zebra::tree::{
    accept_greedy_tree, build_ngram_tree, compact_kv_rows, decode_greedy_tree, validate_tree,
    DraftTree, TreeNode, MAX_TREE_NODES,
};

struct SynthF32 {
    dim: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    ff: usize,
    layers: usize,
    vocab: usize,
    embed: Vec<u8>,
    wq: Vec<Vec<u8>>,
    wk: Vec<Vec<u8>>,
    wv: Vec<Vec<u8>>,
    wo: Vec<Vec<u8>>,
    gate: Vec<Vec<u8>>,
    up: Vec<Vec<u8>>,
    down: Vec<Vec<u8>>,
    output: Vec<u8>,
}

impl SynthF32 {
    fn new(dim: usize, heads: usize, kv_heads: usize, head_dim: usize, ff: usize, layers: usize, vocab: usize, seed0: u64) -> Self {
        let mut s = seed0;
        let mut next_f = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u32 << 31) as f32);
            (u - 0.5) * 0.25
        };
        let mut mk = |len: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(len * 4);
            for _ in 0..len {
                out.extend_from_slice(&next_f().to_le_bytes());
            }
            out
        };
        let (qd, kvd) = (heads * head_dim, kv_heads * head_dim);
        Self {
            dim,
            heads,
            kv_heads,
            head_dim,
            ff,
            layers,
            vocab,
            embed: mk(vocab * dim),
            wq: (0..layers).map(|_| mk(qd * dim)).collect(),
            wk: (0..layers).map(|_| mk(kvd * dim)).collect(),
            wv: (0..layers).map(|_| mk(kvd * dim)).collect(),
            wo: (0..layers).map(|_| mk(dim * qd)).collect(),
            gate: (0..layers).map(|_| mk(ff * dim)).collect(),
            up: (0..layers).map(|_| mk(ff * dim)).collect(),
            down: (0..layers).map(|_| mk(dim * ff)).collect(),
            output: mk(vocab * dim),
        }
    }

    fn model(&self) -> Model<'_> {
        fn mat(data: &[u8], rows: usize, cols: usize) -> Mat<'_> {
            Mat { ty: GgmlType::F32, cols, rows, data, pack: None }
        }
        let layers = (0..self.layers)
            .map(|i| Layer {
                attn_norm: vec![1.0; self.dim],
                wq: mat(&self.wq[i], self.heads * self.head_dim, self.dim),
                wk: mat(&self.wk[i], self.kv_heads * self.head_dim, self.dim),
                wv: mat(&self.wv[i], self.kv_heads * self.head_dim, self.dim),
                wo: mat(&self.wo[i], self.dim, self.heads * self.head_dim),
                bq: None,
                bk: None,
                bv: None,
                q_norm: None,
                k_norm: None,
                ffn_norm: vec![1.0; self.dim],
                ffn: Ffn::Dense {
                    gate: mat(&self.gate[i], self.ff, self.dim),
                    up: mat(&self.up[i], self.ff, self.dim),
                    down: mat(&self.down[i], self.dim, self.ff),
                },
            })
            .collect();
        let cfg = Config {
            arch: "llama".into(),
            dim: self.dim,
            layers: self.layers,
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            ff: self.ff,
            vocab: self.vocab,
            ctx_train: 256,
            eps: 1e-5,
            rope_base: 10000.0,
            rope_dim: self.head_dim,
            rope: RopeKind::Normal,
            experts: 0,
            experts_used: 0,
            expert_ff: 0,
            expert_norm: false,
            attn_scale: 1.0 / (self.head_dim as f32).sqrt(),
            embed_scale: 1.0,
            residual_scale: 1.0,
            logit_scale: 1.0,
        };
        let freqs = zebra::ops::rope_freqs(cfg.rope_dim, cfg.rope_base, None);
        Model {
            cfg,
            embed: mat(&self.embed, self.vocab, self.dim),
            out_norm: vec![1.0; self.dim],
            output: mat(&self.output, self.vocab, self.dim),
            layers,
            freqs,
            absent: None,
        }
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best as u32
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn tree_validation_and_multi_branch_ngram() {
    assert_eq!(std::mem::size_of::<TreeNode>(), 16);
    assert!(validate_tree(&[]).is_err());
    assert!(validate_tree(&[TreeNode { token: 0, parent: 0, depth: 0, ancestors: 1 }]).is_err());
    assert!(validate_tree(&[
        TreeNode { token: 1, parent: -1, depth: 0, ancestors: 1 },
        TreeNode { token: 2, parent: 1, depth: 1, ancestors: 3 },
    ])
    .is_err());
    assert!(validate_tree(&[
        TreeNode { token: 1, parent: -1, depth: 0, ancestors: 1 },
        TreeNode { token: 2, parent: 0, depth: 2, ancestors: 3 },
    ])
    .is_err());
    assert!(validate_tree(&[
        TreeNode { token: 1, parent: -1, depth: 0, ancestors: 1 },
        TreeNode { token: 2, parent: 0, depth: 1, ancestors: 2 },
    ])
    .is_err());
    let mut full = DraftTree::root(0);
    for i in 1..MAX_TREE_NODES {
        assert_eq!(full.push_child(i - 1, i as u32), Some(i));
    }
    assert!(validate_tree(&full.nodes).is_ok());
    assert!(full.push_child(0, 99).is_none());

    // Ambiguous continuation: [10, 20] followed by 30 -> 31, later followed by 40 -> 41.
    let hist = [10u32, 20, 30, 31, 99, 10, 20, 40, 41, 10];
    let tree = build_ngram_tree(&hist, 20, 12, 4, 2, 2);
    assert!(validate_tree(&tree.nodes).is_ok());
    let root_children: Vec<u32> = tree
        .nodes
        .iter()
        .filter(|n| n.parent == 0)
        .map(|n| n.token)
        .collect();
    assert_eq!(root_children, vec![40, 30], "expected both ambiguous branches under root");
    let paths: Vec<Vec<u32>> = (0..tree.len()).map(|i| tree.path_tokens(i)).collect();
    assert!(paths.contains(&vec![20, 40, 41]));
    assert!(paths.contains(&vec![20, 30, 31]));
}

#[test]
fn verify_tree_matches_sequential_forward_every_branch() {
    zebra::cpu::set_exact(true);
    let synth = SynthF32::new(64, 4, 2, 16, 128, 2, 48, 0x9e37_79b9_7f4a_7c15);
    let m = synth.model();
    let pool = zebra::ops::Serial;
    let prefix = [1u32, 5, 9, 13, 17];
    let v = m.cfg.vocab;

    // Build a 10-node, 3-branch, depth-4 tree (non-contiguous ancestors).
    let mut tree = DraftTree::root(2);
    let b1 = tree.push_child(0, 3).unwrap();
    let b2 = tree.push_child(0, 4).unwrap();
    let b3 = tree.push_child(0, 5).unwrap();
    let b1_a = tree.push_child(b1, 6).unwrap();
    let b1_b = tree.push_child(b1, 7).unwrap();
    let b2_a = tree.push_child(b2, 8).unwrap();
    let _b3_a = tree.push_child(b3, 9).unwrap();
    let _b1_a1 = tree.push_child(b1_a, 10).unwrap();
    let _b2_a1 = tree.push_child(b2_a, 11).unwrap();
    let _ = b1_b;
    assert_eq!(tree.len(), 10);
    assert!(validate_tree(&tree.nodes).is_ok());

    let mut st = State::new(&m, 64);
    m.prefill(&pool, &mut st, &prefix);
    let base_pos = st.pos;
    let all = m.verify_tree(&pool, &mut st, &tree.nodes);
    assert_eq!(st.pos, base_pos + tree.len());

    // Every single tree node must match sequential forward() along its ancestor path.
    for idx in 0..tree.len() {
        let mut sref = State::new(&m, 64);
        m.prefill(&pool, &mut sref, &prefix);
        let path_toks = tree.path_tokens(idx);
        let mut want = Vec::new();
        for &tok in &path_toks {
            want = m.forward(&pool, &mut sref, tok).to_vec();
        }
        let got = &all[idx * v..(idx + 1) * v];
        let d = max_abs_diff(got, &want);
        assert!(d < 1e-4, "node {idx} (path {path_toks:?}) max diff {d}");
    }

    // Verify greedy acceptance + in-place compaction on a non-contiguous branch (node 0 -> b2 -> b2_a -> 9).
    let mut fake = vec![0f32; tree.len() * v];
    fake[4] = 5.0; // root predicts b2 (token 4)
    fake[b2 * v + 8] = 5.0; // b2 predicts b2_a (token 8)
    fake[b2_a * v + 11] = 5.0; // b2_a predicts _b2_a1 (token 11, idx 9)
    fake[9 * v + 42] = 5.0; // idx 9 predicts bonus token 42
    let acc = accept_greedy_tree(&tree.nodes, &fake, v, &[47], 0.0);
    assert_eq!(acc.path, vec![0, b2, b2_a, 9]);
    assert_eq!(acc.tokens, vec![4, 8, 11]);
    assert_eq!(acc.bonus, Some(42));
    assert!(!acc.stopped);
    assert_eq!(acc.recheck_at, None);

    // Near-tie check fires at b2 when top two logits differ by < 0.05.
    fake[b2 * v + 7] = 4.98;
    let acc_nt = accept_greedy_tree(&tree.nodes, &fake, v, &[47], 0.05);
    assert_eq!(acc_nt.path, vec![0, b2]);
    assert_eq!(acc_nt.tokens, vec![4]);
    assert_eq!(acc_nt.recheck_at, Some(1));

    // Stop token stops without emitting itself.
    fake[b2 * v + 7] = 0.0;
    fake[b2 * v + 8] = 0.0;
    fake[b2 * v + 47] = 9.0;
    let acc_stop = accept_greedy_tree(&tree.nodes, &fake, v, &[47], 0.0);
    assert_eq!(acc_stop.path, vec![0, b2]);
    assert_eq!(acc_stop.tokens, vec![4]);
    assert_eq!(acc_stop.bonus, None);
    assert!(acc_stop.stopped);

    // In-place KV compaction preserves exact slot contents for non-contiguous indices.
    let (layers, ctx, kvd) = (2, 16, 4);
    let mut kc: Vec<u16> = (0..layers * ctx * kvd).map(|i| f32_to_f16((i % 256) as f32)).collect();
    let mut vc: Vec<u16> = (0..layers * ctx * kvd).map(|i| f32_to_f16(((i * 3) % 256) as f32)).collect();
    let kc_orig = kc.clone();
    let vc_orig = vc.clone();
    compact_kv_rows(&mut kc, &mut vc, layers, ctx, kvd, 5, &[0, 2, 6, 9]);
    for l in 0..layers {
        let base = l * ctx * kvd;
        for (t, &idx) in [0usize, 2, 6, 9].iter().enumerate() {
            assert_eq!(&kc[base + (5 + t) * kvd..base + (5 + t + 1) * kvd], &kc_orig[base + (5 + idx) * kvd..base + (5 + idx + 1) * kvd]);
            assert_eq!(&vc[base + (5 + t) * kvd..base + (5 + t + 1) * kvd], &vc_orig[base + (5 + idx) * kvd..base + (5 + idx + 1) * kvd]);
        }
    }
}

#[test]
fn greedy_tree_decode_matches_sequential_exact() {
    zebra::cpu::set_exact(true);
    let synth = SynthF32::new(64, 4, 2, 16, 128, 2, 32, 0xdead_beef_cafe_babe);
    let m = synth.model();
    let pool = zebra::ops::Serial;
    let prompt = [1u32, 2, 3, 4, 2, 3, 5, 6, 2, 3, 4];

    // Reference sequential greedy decode.
    let mut s_ref = State::new(&m, 160);
    let mut tok = argmax(m.prefill(&pool, &mut s_ref, &prompt));
    let mut want = Vec::new();
    for _ in 0..48 {
        want.push(tok);
        tok = argmax(m.forward(&pool, &mut s_ref, tok));
    }

    // Seed history with both the prompt and repeated fragments to force branching.
    let mut s_tree = State::new(&m, 160);
    let first = argmax(m.prefill(&pool, &mut s_tree, &prompt));
    let mut hist = prompt.to_vec();
    let (got, stats) = decode_greedy_tree(&m, &pool, &mut s_tree, &mut hist, first, 48, &[], 12, 5, 3, 2, 0.0);
    assert_eq!(got, want, "draft-tree greedy decode diverged from sequential forward");
    assert!(stats.passes > 0);
    // Also verify early stop_ids handling matches truncated sequential output.
    // Find a token that appears after index 0 (and test stop at its first occurrence).
    let stop_tok = want[17];
    let first_stop_idx = want.iter().position(|&t| t == stop_tok).unwrap();
    let mut s_stop = State::new(&m, 160);
    let first_s = argmax(m.prefill(&pool, &mut s_stop, &prompt));
    let mut hist_s = prompt.to_vec();
    let (got_s, _) = decode_greedy_tree(&m, &pool, &mut s_stop, &mut hist_s, first_s, 48, &[stop_tok], 12, 5, 3, 2, 0.0);
    assert_eq!(got_s, want[..first_stop_idx]);

    // Also verify stop_tok never appearing before index 10 when testing a mid-stream token.
    let mut stop_mid = None;
    for (i, &t) in want.iter().enumerate().skip(1) {
        if !want[..i].contains(&t) {
            stop_mid = Some((i, t));
            break;
        }
    }
    if let Some((mid_idx, mid_tok)) = stop_mid {
        let mut s_mid = State::new(&m, 160);
        let first_m = argmax(m.prefill(&pool, &mut s_mid, &prompt));
        let mut hist_m = prompt.to_vec();
        let (got_m, _) = decode_greedy_tree(&m, &pool, &mut s_mid, &mut hist_m, first_m, 48, &[mid_tok], 12, 5, 3, 2, 0.0);
        assert_eq!(got_m, want[..mid_idx]);
    }
    // Verify stop at index 0 returns empty output immediately.
    let mut s_zero = State::new(&m, 160);
    let first_z = argmax(m.prefill(&pool, &mut s_zero, &prompt));
    let mut hist_z = prompt.to_vec();
    let (got_z, _) = decode_greedy_tree(&m, &pool, &mut s_zero, &mut hist_z, first_z, 48, &[want[0]], 12, 5, 3, 2, 0.0);
    assert!(got_z.is_empty());
}

#[test]
#[ignore]
fn bench_tree_decode_synthetic() {
    // Run the real SME2/packed batched path (exact=false) so multi-branch tree
    // verification (nodes >= 8) hits FMOPA 32x32 tiles just like real decoding.
    zebra::cpu::set_exact(false);
    let synth = SynthF32::new(512, 8, 4, 64, 1536, 6, 256, 0x1234_5678_9abc_def0);
    let m = synth.model();
    #[cfg(feature = "std")]
    let pool = zebra::host::Threads::new(4);
    #[cfg(not(feature = "std"))]
    let pool = zebra::ops::Serial;
    let prompt: Vec<u32> = (0..64u32).map(|i| (i * 7 + 3) % 256).collect();
    let steps = 64usize;

    let mut s_seq = State::new(&m, 256);
    let first = argmax(m.prefill(&pool, &mut s_seq, &prompt));
    let t0 = std::time::Instant::now();
    let mut cur = first;
    let mut seq_out = Vec::with_capacity(steps);
    for _ in 0..steps {
        seq_out.push(cur);
        cur = argmax(m.forward(&pool, &mut s_seq, cur));
    }
    let dt_seq = t0.elapsed().as_secs_f64();

    // Seed an oracle-like history containing the real greedy sequence (best-case lookup)
    // alongside decoy branches to simulate high-acceptance multi-branch drafting.
    let mut hist = prompt.clone();
    hist.extend_from_slice(&seq_out);
    let mut s_tree = State::new(&m, 256);
    let first_t = argmax(m.prefill(&pool, &mut s_tree, &prompt));
    let t1 = std::time::Instant::now();
    let (tree_out, st) = decode_greedy_tree(&m, &pool, &mut s_tree, &mut hist, first_t, steps, &[], 12, 8, 3, 2, 0.0);
    let dt_tree = t1.elapsed().as_secs_f64();
    assert_eq!(tree_out, seq_out);
    eprintln!(
        "[tree-bench 6L-512 F32 CPU exact=false] seq={:.1} tok/s ({:.2}ms) | tree={:.1} tok/s ({:.2}ms) | speedup={:.2}x | passes={} drafted={} accepted={} ({:.1}%) tok/pass={:.2}",
        steps as f64 / dt_seq,
        dt_seq * 1e3,
        steps as f64 / dt_tree,
        dt_tree * 1e3,
        dt_seq / dt_tree,
        st.passes,
        st.drafted_nodes,
        st.accepted_tokens,
        st.acceptance_rate() * 100.0,
        st.tokens_per_pass(),
    );
}
