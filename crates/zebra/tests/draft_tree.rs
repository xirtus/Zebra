// SPDX-License-Identifier: GPL-3.0-only
//! Correctness, lossless greedy parity, and latency/acceptance benchmarks for
//! [`zebra::draft_tree::SuffixTreeDrafter`].

use zebra::draft_tree::{DraftTreeConfig, SuffixTreeDrafter};
use zebra::model::{Config, Ffn, Layer, Model, State};
use zebra::ops::{Mat, RopeKind};
use zebra::quant::GgmlType;
use zebra::tree::{
    build_ngram_tree, decode_greedy_tree_with_drafter, validate_tree, TreeNode, MAX_TREE_NODES,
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
    fn new(
        dim: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        ff: usize,
        layers: usize,
        vocab: usize,
        seed0: u64,
    ) -> Self {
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
            ctx_train: 512,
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

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn tok(&mut self, mod_n: u32) -> u32 {
        ((self.next() >> 33) as u32) % mod_n
    }
}

/// Simulates a lossless target oracle verifying any `DraftTree` step-by-step against
/// a pre-recorded `target` sequence (zero model overhead, exact acceptance length).
fn simulate_oracle_tree(
    drafter: &mut SuffixTreeDrafter,
    target: &[u32],
    max_nodes: usize,
    max_depth: usize,
) -> (usize, usize, usize) {
    let mut nodes = Vec::with_capacity(MAX_TREE_NODES);
    let mut pos = 0usize;
    let mut passes = 0usize;
    let mut drafted = 0usize;
    let mut accepted = 0usize;
    while pos < target.len() {
        let cur = target[pos];
        let room_nodes = max_nodes.min(MAX_TREE_NODES);
        let room_depth = max_depth.min(target.len().saturating_sub(pos + 1));
        drafter.build_adaptive_into(cur, room_nodes, room_depth, &mut nodes);
        passes += 1;
        if nodes.len() == 1 {
            drafter.observe(0, 0);
            drafter.push(cur);
            pos += 1;
            continue;
        }
        let offered = nodes.len() - 1;
        drafted += offered;
        // Walk the drafted tree following `target[pos + 1..]`.
        let mut node_i = 0usize;
        let mut took = 0usize;
        while pos + 1 + took < target.len() {
            let want = target[pos + 1 + took];
            let child = nodes
                .iter()
                .enumerate()
                .skip(node_i + 1)
                .find(|(_, n)| n.parent == node_i as i32 && n.token == want)
                .map(|(idx, _)| idx);
            match child {
                Some(c) => {
                    node_i = c;
                    took += 1;
                }
                None => break,
            }
        }
        drafter.push(cur);
        drafter.extend(&target[pos + 1..pos + 1 + took]);
        drafter.observe(offered, took);
        accepted += took;
        pos += 1 + took;
    }
    (passes, drafted, accepted)
}

/// Tokenizes simple word/punctuation strings into deterministic synthetic IDs.
fn synth_tokenize(s: &str, vocab_map: &mut std::collections::HashMap<String, u32>) -> Vec<u32> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else {
            if !cur.is_empty() {
                let next_id = vocab_map.len() as u32 + 1;
                let id = *vocab_map.entry(std::mem::take(&mut cur)).or_insert(next_id);
                out.push(id);
            }
            if !ch.is_whitespace() || ch == '\n' {
                let key = ch.to_string();
                let next_id = vocab_map.len() as u32 + 1;
                let id = *vocab_map.entry(key).or_insert(next_id);
                out.push(id);
            }
        }
    }
    if !cur.is_empty() {
        let next_id = vocab_map.len() as u32 + 1;
        let id = *vocab_map.entry(cur).or_insert(next_id);
        out.push(id);
    }
    out
}

fn corpus_cases() -> Vec<(&'static str, Vec<u32>, Vec<u32>)> {
    let mut vmap = std::collections::HashMap::new();

    // 1. Code edit: modify two identifiers inside an existing Rust impl block.
    let code_prompt = r#"
pub struct BufferPool {
    cap: usize,
    stride: usize,
    slots: Vec<u32>,
}
impl BufferPool {
    pub fn allocate(&mut self, count: usize) -> Option<usize> {
        if self.slots.len() + count > self.cap {
            return None;
        }
        let start = self.slots.len();
        self.slots.resize(start + count, 0);
        Some(start)
    }
    pub fn release(&mut self, count: usize) {
        let keep = self.slots.len().saturating_sub(count);
        self.slots.truncate(keep);
    }
}
"#;
    let code_target = r#"
pub struct BufferPool {
    cap: usize,
    stride: usize,
    align: usize,
    slots: Vec<u32>,
}
impl BufferPool {
    pub fn allocate(&mut self, count: usize) -> Option<usize> {
        if self.slots.len() + count > self.cap {
            return None;
        }
        let start = self.slots.len();
        self.slots.resize(start + count, 0);
        Some(start)
    }
    pub fn release_checked(&mut self, count: usize) {
        let keep = self.slots.len().saturating_sub(count);
        self.slots.truncate(keep);
    }
}
"#;

    // 2. JSON tool calls: repeated tool schema + prior calls, output picks branch 2.
    let json_prompt = r#"
{"name": "read_file", "arguments": {"path": "/workspace/src/main.rs", "start_line": 1, "end_line": 120}}
{"name": "edit_file", "arguments": {"path": "/workspace/src/lib.rs", "target": "fn old()", "replacement": "fn new()"}}
{"name": "run_command", "arguments": {"command": "cargo test --release", "wait_ms": 5000}}
{"name": "read_file", "arguments": {"path": "/workspace/src/tree.rs", "start_line": 1, "end_line": 120}}
{"name": "edit_file", "arguments": {"path": "/workspace/src/tree.rs", "target": "cap", "replacement": "budget"}}
"#;
    let json_target = r#"
{"name": "edit_file", "arguments": {"path": "/workspace/src/main.rs", "target": "old", "replacement": "new"}}
{"name": "read_file", "arguments": {"path": "/workspace/src/lib.rs", "start_line": 1, "end_line": 120}}
{"name": "run_command", "arguments": {"command": "cargo test --release", "wait_ms": 5000}}
"#;

    // 2b. JSON tool-branch miss for recency-only linear lookup: picks the oldest branch.
    let json_older = r#"
{"name": "run_command", "arguments": {"command": "cargo test --release", "wait_ms": 5000}}
"#;

    // 3. RAG summary: quotes spans from 3 retrieved passages with brief connectives.
    let rag_prompt = r#"
Passage 1: The adaptive scheduler tracks memory pressure across unified pools and shifts idle workers into low power sleep states within four milliseconds.
Passage 2: Zero copy rings map shared slabs directly into device queues without stalling the command encoder during long decode windows.
Passage 3: Deterministic replay records fixed step input frames and hashes checkpoint digests after every sixty simulation ticks to verify parity.
"#;
    let rag_target = r#"
Summary: The adaptive scheduler tracks memory pressure across unified pools and shifts idle workers into low power sleep states within four milliseconds. Meanwhile, zero copy rings map shared slabs directly into device queues without stalling the command encoder during long decode windows. Finally, deterministic replay records fixed step input frames and hashes checkpoint digests after every sixty simulation ticks to verify parity.
"#;

    // 4. Cold novel prose: high-entropy Zipf-like token stream with repeating function words only.
    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    let cold_base = 10_000u32;
    let func_words = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let mut gen_cold = |n: usize| -> Vec<u32> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if rng.tok(10) < 2 {
                out.push(func_words[rng.tok(func_words.len() as u32) as usize]);
            } else {
                out.push(cold_base + rng.tok(4096));
            }
        }
        out
    };
    let cold_prompt = gen_cold(1024);
    let cold_target = gen_cold(256);

    vec![
        ("code_edit", synth_tokenize(code_prompt, &mut vmap), synth_tokenize(code_target, &mut vmap)),
        ("json_tool", synth_tokenize(json_prompt, &mut vmap), synth_tokenize(json_target, &mut vmap)),
        ("json_older", synth_tokenize(json_prompt, &mut vmap), synth_tokenize(json_older, &mut vmap)),
        ("rag_summary", synth_tokenize(rag_prompt, &mut vmap), synth_tokenize(rag_target, &mut vmap)),
        ("cold_prose", cold_prompt, cold_target),
    ]
}

#[test]
fn multi_branch_packing_dedup_and_extension() {
    let mut drafter = SuffixTreeDrafter::new(DraftTreeConfig {
        window: 256,
        hash_buckets: 256,
        max_branch_root: 3,
        max_branch_inner: 2,
        ..DraftTreeConfig::default()
    });
    // Ambiguous continuation after [10, 20]: 30->31->32 (2x) and 40->41->42 (2x) and 50->51->52 (1x).
    let hist = [
        10u32, 20, 30, 31, 32, 99, 10, 20, 40, 41, 42, 98, 10, 20, 30, 31, 32, 97,
        10, 20, 40, 41, 42, 96, 10, 20, 50, 51, 52, 95, 10,
    ];
    drafter.extend(&hist);
    let tree = drafter.build(20, 12, 5);
    assert!(validate_tree(&tree.nodes).is_ok());
    let root_children: Vec<u32> = tree.nodes.iter().filter(|n| n.parent == 0).map(|n| n.token).collect();
    // Siblings must be unique and include at least branches 30 and 40.
    let mut uniq = root_children.clone();
    uniq.sort_unstable();
    uniq.dedup();
    assert_eq!(uniq.len(), root_children.len(), "duplicate sibling tokens in draft tree");
    assert!(root_children.contains(&30), "missing branch 30 in {root_children:?}");
    assert!(root_children.contains(&40), "missing branch 40 in {root_children:?}");
    let paths: Vec<Vec<u32>> = (0..tree.len()).map(|i| tree.path_tokens(i)).collect();
    assert!(paths.contains(&vec![20, 30, 31, 32]), "missing path 30->31->32: {paths:?}");
    assert!(paths.contains(&vec![20, 40, 41, 42]), "missing path 40->41->42: {paths:?}");

    // Long verbatim 8-gram match must pack a deep chain reaching > 6 tokens.
    let mut long_d = SuffixTreeDrafter::with_defaults();
    let seq: Vec<u32> = (100..130u32).collect();
    long_d.extend(&seq);
    long_d.extend(&[999, 100, 101, 102, 103, 104, 105]);
    let deep = long_d.build(106, 16, 15);
    assert!(validate_tree(&deep.nodes).is_ok());
    let max_depth = deep.nodes.iter().map(|n| n.depth).max().unwrap_or(0);
    assert!(max_depth >= 10, "expected deep verbatim chain, got depth {max_depth}");
    assert_eq!(deep.nodes[1].token, 107);
    assert_eq!(deep.nodes[2].token, 108);
}

#[test]
fn adaptive_cooldown_and_g4_override() {
    let mut d = SuffixTreeDrafter::with_defaults();
    d.extend(&[10, 20, 30, 40, 50, 60, 70, 80, 10]);
    // Hot 2-gram match works before misses.
    let t0 = d.build_adaptive(20, 16, 15);
    assert!(t0.len() > 1, "expected initial match");
    // Total miss triggers cooldown and shrinks budget.
    d.observe(t0.len() - 1, 0);
    assert!(d.in_cooldown());
    // Cold 2-gram during cooldown returns K=1 (zero wasted verify pass).
    let t1 = d.build_adaptive(20, 16, 15);
    assert_eq!(t1.len(), 1, "expected K=1 fallback during cooldown");
    // Exact >=4-gram hit overrides cooldown immediately.
    d.extend(&[10, 20, 30]);
    let t2 = d.build_adaptive(40, 16, 15);
    assert!(t2.len() > 1, "expected >=4-gram cooldown override");
    // Accepting >=3 tokens clears cooldown and jumps budget to max_nodes (16).
    d.observe(t2.len() - 1, 3);
    assert!(!d.in_cooldown());
    assert_eq!(d.current_budget(), d.config().max_nodes);
}

#[test]
fn window_wrap_and_adversarial_repeat_stay_valid() {
    let mut d = SuffixTreeDrafter::new(DraftTreeConfig {
        window: 64,
        hash_buckets: 64,
        max_probes: 16,
        ..DraftTreeConfig::default()
    });
    // Push 20x the window of repeating tokens to force ring wrap & hash collisions.
    for i in 0..1280u32 {
        d.push(if i % 3 == 0 { 7 } else { 7 + (i % 2) });
    }
    let tree = d.build(7, 16, 15);
    assert!(validate_tree(&tree.nodes).is_ok());
    // Pure constant sequence (worst-case hash chain collision): must terminate & dedup.
    let mut mono = SuffixTreeDrafter::new(DraftTreeConfig {
        window: 64,
        hash_buckets: 64,
        max_probes: 8,
        ..DraftTreeConfig::default()
    });
    for _ in 0..512 {
        mono.push(42);
    }
    let mt = mono.build(42, 16, 15);
    assert!(validate_tree(&mt.nodes).is_ok());
    for parent in 0..mt.len() {
        let mut kids: Vec<u32> = mt
            .nodes
            .iter()
            .filter(|n| n.parent == parent as i32)
            .map(|n| n.token)
            .collect();
        let before = kids.len();
        kids.sort_unstable();
        kids.dedup();
        assert_eq!(before, kids.len(), "duplicate children under parent {parent}");
    }
}

#[test]
fn lossless_exact_parity_across_prompt_classes() {
    zebra::cpu::set_exact(true);
    let synth = SynthF32::new(64, 4, 2, 16, 128, 2, 48, 0xfeed_face_cafe_0001);
    let m = synth.model();
    let pool = zebra::ops::Serial;

    let prompts: Vec<(&str, Vec<u32>, Vec<u32>)> = vec![
        ("repetitive_code", vec![1, 2, 3, 4, 5, 2, 3, 4, 6, 2, 3, 4, 5], vec![]),
        ("branching_json", vec![10, 11, 12, 13, 14, 10, 11, 15, 16, 10, 11, 17], vec![]),
        ("adversarial_mono", vec![7; 40], vec![]),
        ("non_matching_ramp", (0..32u32).collect(), vec![]),
        ("with_stop_id", vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2], vec![0]),
    ];

    for (name, prompt, mut stop_ids) in prompts {
        let mut s_ref = State::new(&m, 160);
        let first = argmax(m.prefill(&pool, &mut s_ref, &prompt));
        let mut want = Vec::new();
        let mut tok = first;
        for _ in 0..48 {
            if stop_ids.contains(&tok) {
                break;
            }
            want.push(tok);
            tok = argmax(m.forward(&pool, &mut s_ref, tok));
        }
        // For the stop test, pick a token emitted midway if 0 didn't appear.
        if name == "with_stop_id" && want.len() > 10 {
            let s_tok = want[12];
            stop_ids = vec![s_tok];
            let cut = want.iter().position(|&t| t == s_tok).unwrap();
            want.truncate(cut);
        }

        let mut s_tree = State::new(&m, 160);
        let first_t = argmax(m.prefill(&pool, &mut s_tree, &prompt));
        let mut drafter = SuffixTreeDrafter::with_defaults();
        drafter.extend(&prompt);
        let (got, stats) = decode_greedy_tree_with_drafter(
            &m,
            &pool,
            &mut s_tree,
            &mut drafter,
            first_t,
            48,
            &stop_ids,
            16,
            15,
            0.0,
        );
        assert_eq!(got, want, "case {name} diverged from sequential greedy decode");
        assert!(stats.passes > 0 || want.is_empty());
    }

    // Extra random prompt sweep (5 seeds).
    let mut rng = Rng(0x1357_9bdf_2468_ace0);
    for seed in 0..5u32 {
        let prompt: Vec<u32> = (0..24).map(|_| rng.tok(48)).collect();
        let mut s_ref = State::new(&m, 160);
        let first = argmax(m.prefill(&pool, &mut s_ref, &prompt));
        let mut want = Vec::with_capacity(36);
        let mut tok = first;
        for _ in 0..36 {
            want.push(tok);
            tok = argmax(m.forward(&pool, &mut s_ref, tok));
        }
        let mut s_tree = State::new(&m, 160);
        let first_t = argmax(m.prefill(&pool, &mut s_tree, &prompt));
        let mut drafter = SuffixTreeDrafter::with_defaults();
        drafter.extend(&prompt);
        let (got, _) = decode_greedy_tree_with_drafter(
            &m,
            &pool,
            &mut s_tree,
            &mut drafter,
            first_t,
            36,
            &[],
            16,
            15,
            0.0,
        );
        assert_eq!(got, want, "random seed {seed} diverged");
    }

    // Also verify `Model::verify_tree_into` matches `verify_tree` and reuses capacity.
    let mut s_a = State::new(&m, 160);
    let mut s_b = State::new(&m, 160);
    let p_in = [1u32, 2, 3, 4];
    m.prefill(&pool, &mut s_a, &p_in);
    m.prefill(&pool, &mut s_b, &p_in);
    let mut d = SuffixTreeDrafter::with_defaults();
    d.extend(&p_in);
    let tree = d.build(1, 8, 4);
    let want_v = m.verify_tree(&pool, &mut s_a, &tree.nodes);
    let mut buf = Vec::with_capacity(tree.len() * m.cfg.vocab);
    let cap_before = buf.capacity();
    let ptr_before = buf.as_ptr();
    m.verify_tree_into(&pool, &mut s_b, &tree.nodes, &mut buf);
    assert_eq!(buf, want_v);
    assert_eq!(buf.capacity(), cap_before);
    assert_eq!(buf.as_ptr(), ptr_before);
}

#[test]
fn acceptance_rate_across_four_prompt_classes() {
    let cases = corpus_cases();
    for (name, prompt, target) in &cases {
        let mut drafter = SuffixTreeDrafter::with_defaults();
        drafter.extend(prompt);
        let (passes, drafted, accepted) = simulate_oracle_tree(&mut drafter, target, 16, 15);
        let tpp = target.len() as f64 / passes.max(1) as f64;
        eprintln!(
            "[draft-class {name:11}] len={} passes={} drafted={} accepted={} tok/pass={:.2}",
            target.len(),
            passes,
            drafted,
            accepted,
            tpp
        );
        match *name {
            "code_edit" | "rag_summary" => {
                assert!(tpp >= 3.0, "{name}: expected >= 3.0 tok/pass, got {tpp:.2}");
            }
            "json_tool" | "json_older" => {
                assert!(tpp >= 2.5, "{name}: expected >= 2.5 tok/pass, got {tpp:.2}");
            }
            "cold_prose" => {
                // Cooldown must keep wasted drafted nodes low on cold entropy.
                let waste_per_tok = drafted as f64 / target.len() as f64;
                assert!(
                    waste_per_tok <= 1.0,
                    "{name}: too many wasted draft nodes ({waste_per_tok:.2}/tok)"
                );
            }
            _ => unreachable!(),
        }
    }
}

#[test]
#[ignore]
fn bench_suffix_tree_drafter() {
    // 1. Latency micro-benchmark (us/tree) at 4k and 16k histories vs naive scan.
    let mut nodes_buf: Vec<TreeNode> = Vec::with_capacity(MAX_TREE_NODES);
    for &(label, hlen) in &[("4k-hot", 4_096usize), ("16k-hot", 16_384usize), ("16k-cold", 16_384usize), ("16k-mono", 16_384usize)] {
        let mut rng = Rng(0xabcd_ef01_2345_6789 ^ hlen as u64);
        let mut hist = Vec::with_capacity(hlen);
        for i in 0..hlen {
            let tok = match label {
                "16k-mono" => 42,
                "16k-cold" => rng.tok(32_000),
                _ => {
                    // Mix repeated 16-token multi-branch blocks with background prose.
                    if (i / 64) % 4 == 0 {
                        let off = (i % 64) as u32 % 16;
                        if off < 4 {
                            100 + off
                        } else if (i / 256) % 2 == 0 {
                            200 + off
                        } else {
                            300 + off
                        }
                    } else {
                        500 + rng.tok(4096)
                    }
                }
            };
            hist.push(tok);
        }
        // End hot histories with `[100, 101, 102]` so probing `103` hits true multi-branch K=16.
        if label.ends_with("-hot") {
            let n = hist.len();
            hist[n - 3..n].copy_from_slice(&[100, 101, 102]);
        }
        let mut drafter = SuffixTreeDrafter::with_defaults();
        let t_ing = std::time::Instant::now();
        drafter.extend(&hist);
        let ing_us = t_ing.elapsed().as_secs_f64() * 1e6;

        let probe_tok = match label {
            "16k-mono" => 42,
            "16k-cold" => 99_999,
            _ => 103,
        };
        let iters = 1_000usize;
        let mut samples = Vec::with_capacity(iters);
        let mut checksum = 0usize;
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            drafter.build_into(probe_tok, 16, 15, &mut nodes_buf);
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
            checksum = checksum.wrapping_add(nodes_buf.len());
        }
        if label.ends_with("-hot") || label == "16k-mono" {
            assert_eq!(
                nodes_buf.len(),
                16,
                "{label}: expected full K=16 tree, got {}",
                nodes_buf.len()
            );
        } else {
            assert_eq!(nodes_buf.len(), 1, "{label}: expected K=1 cold miss");
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = samples[iters / 2];
        let p99 = samples[iters * 99 / 100];

        // Compare against naive O(|hist|*K) build_ngram_tree (50 iters).
        let n_iters = 50usize;
        let t_naive = std::time::Instant::now();
        let mut n_chk = 0usize;
        for _ in 0..n_iters {
            let dt = build_ngram_tree(&hist, probe_tok, 16, 15, 4, 2);
            n_chk = n_chk.wrapping_add(dt.len());
        }
        let naive_us = t_naive.elapsed().as_secs_f64() * 1e6 / n_iters as f64;

        eprintln!(
            "[drafter-lat {label:8}] ingest={:.1}us mem={}KiB | med={:.2}us p99={:.2}us (nodes_sum={}) | naive={:.1}us (speedup={:.1}x, chk={})",
            ing_us,
            drafter.memory_bytes() / 1024,
            med,
            p99,
            checksum,
            naive_us,
            naive_us / med.max(0.01),
            n_chk
        );
    }

    // 2. Acceptance across the 4 realistic prompt classes (linear vs multi-branch).
    for (name, prompt, target) in corpus_cases() {
        let mut drafter = SuffixTreeDrafter::with_defaults();
        drafter.extend(&prompt);
        let (passes, drafted, accepted) = simulate_oracle_tree(&mut drafter, &target, 16, 15);
        let tpp = target.len() as f64 / passes.max(1) as f64;
        // Linear chain baseline (max_branch_root = 1, max_branch_inner = 1).
        let mut lin = SuffixTreeDrafter::new(DraftTreeConfig {
            max_branch_root: 1,
            max_branch_inner: 1,
            ..DraftTreeConfig::default()
        });
        lin.extend(&prompt);
        let (l_passes, l_drafted, l_accepted) = simulate_oracle_tree(&mut lin, &target, 16, 15);
        let l_tpp = target.len() as f64 / l_passes.max(1) as f64;
        eprintln!(
            "[accept {name:11}] tree: passes={} drafted={} acc={} tok/pass={:.2} | linear: passes={} drafted={} acc={} tok/pass={:.2}",
            passes, drafted, accepted, tpp, l_passes, l_drafted, l_accepted, l_tpp
        );
    }

    // 3. End-to-end model timing (6L-512 F32 CPU exact=false SME2/packed).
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

    // Seed realistic prior output + prompt so drafter finds multi-branch hits.
    let mut drafter = SuffixTreeDrafter::with_defaults();
    drafter.extend(&prompt);
    drafter.extend(&seq_out);
    let mut s_tree = State::new(&m, 256);
    let first_t = argmax(m.prefill(&pool, &mut s_tree, &prompt));
    let t1 = std::time::Instant::now();
    let (tree_out, st) = decode_greedy_tree_with_drafter(
        &m,
        &pool,
        &mut s_tree,
        &mut drafter,
        first_t,
        steps,
        &[],
        16,
        15,
        0.0,
    );
    let dt_tree = t1.elapsed().as_secs_f64();
    assert_eq!(tree_out, seq_out);
    eprintln!(
        "[e2e 6L-512 F32 CPU exact=false] seq={:.1} tok/s ({:.2}ms) | tree={:.1} tok/s ({:.2}ms) | speedup={:.2}x | passes={} drafted={} accepted={} ({:.1}%) tok/pass={:.2}",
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

#[test]
fn ext31_deep_trunk_and_weak_root_cap() {
    // 1. An unambiguous long verbatim match (20+ tokens) must extend up to full depth 31
    //    without being preempted by stale bigram/trigram distractors in history.
    let mut d = SuffixTreeDrafter::new(DraftTreeConfig {
        max_nodes: MAX_TREE_NODES,
        max_depth: MAX_TREE_NODES - 1,
        ..DraftTreeConfig::default()
    });
    // Plant noisy bigram distractors matching the end of the repeated span.
    for x in 500..506u32 {
        d.extend(&[118, 119, x, x + 100]);
    }
    let verbatim: Vec<u32> = (100..160u32).collect();
    d.extend(&verbatim);
    // Repeat the first 20 tokens (100..120), probing 119 -> should lock onto 120..150 (depth 31!).
    d.extend(&[999]);
    d.extend(&verbatim[..19]);
    let tree = d.build(verbatim[19], MAX_TREE_NODES, MAX_TREE_NODES - 1);
    assert!(validate_tree(&tree.nodes).is_ok());
    assert_eq!(tree.len(), MAX_TREE_NODES);
    let max_depth = tree.nodes.iter().map(|n| n.depth).max().unwrap_or(0);
    assert!(
        max_depth >= 24,
        "expected EXT_CAP=31 trunk depth >= 24, got {max_depth}"
    );
    let deepest = tree
        .nodes
        .iter()
        .enumerate()
        .max_by_key(|(_, n)| n.depth)
        .unwrap()
        .0;
    let path = tree.path_tokens(deepest);
    assert_eq!(
        &path[..],
        &verbatim[19..19 + path.len()],
        "deep trunk diverged onto distractor"
    );

    // 2. Weak lone bigram match must stay capped to <= 8 nodes (fast n<=8 band) even when
    //    max_nodes=32, while a >=4-gram match unlocks the full 32-node budget.
    let mut w = SuffixTreeDrafter::new(DraftTreeConfig {
        max_nodes: MAX_TREE_NODES,
        max_depth: MAX_TREE_NODES - 1,
        initial_budget: MAX_TREE_NODES,
        ..DraftTreeConfig::default()
    });
    w.extend(&(200..240u32).collect::<Vec<_>>());
    w.extend(&[888, 200]); // only a 2-gram [200, 201]
    let t_bi = w.build_adaptive(201, MAX_TREE_NODES, MAX_TREE_NODES - 1);
    assert!(t_bi.len() <= 8, "expected weak bigram cap <= 8, got {}", t_bi.len());
    w.extend(&[201, 202, 203]); // now a 4-gram [200, 201, 202, 203]
    let t_q = w.build_adaptive(204, MAX_TREE_NODES, MAX_TREE_NODES - 1);
    assert_eq!(t_q.len(), MAX_TREE_NODES, "expected >=4-gram full 32-node budget, got {}", t_q.len());
}
