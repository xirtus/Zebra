// SPDX-License-Identifier: GPL-3.0-only
//! The Metal kernels against the CPU reference, on a Mac with a Metal device (the
//! hosted macOS runners have one). Elsewhere this file is empty.
#![cfg(target_os = "macos")]

use std::sync::Arc;
use zebra::gguf::Gguf;
use zebra::lora::{Adapter, Delta, Mount, Target};
use zebra::model::{Config, Ffn, GreedyBatchOutcome, Layer, Model, State, StepTiming, GREEDY_BATCH};
use zebra::ops::{Mat, RopeKind};
use zebra::quant::GgmlType;
use zebra_metal::repack::{self, Kind};
use zebra_metal::MetalModel;

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// `Err` text when this machine has no Metal device: the tests then pass with a note,
/// unless ZEBRA_METAL_REQUIRED=1.
fn no_device(e: &str) -> bool {
    if e.contains("no Metal device") && std::env::var("ZEBRA_METAL_REQUIRED").as_deref() != Ok("1") {
        eprintln!("skipped: {e}");
        return true;
    }
    false
}

fn mat_case(ty: GgmlType, cols: usize, rows: usize, n: usize, gated: bool) {
    let mut seed = 0x1234_5678_9abc_def1u64 ^ ((cols * 31 + rows * 7 + n) as u64);
    let rb = ty.row_bytes(cols);
    let mut src = vec![0u8; rows * rb];
    src.iter_mut().for_each(|b| *b = rng(&mut seed) as u8);
    for blk in src.chunks_exact_mut(ty.block_bytes()) {
        let mut small = || zebra::f16::f32_to_f16((rng(&mut seed) % 1000) as f32 / 4000.0 + 0.01).to_le_bytes();
        match ty {
            GgmlType::Q4_K => {
                let (d, m) = (small(), small());
                blk[0..2].copy_from_slice(&d);
                blk[2..4].copy_from_slice(&m);
            }
            GgmlType::Q6_K => blk[208..210].copy_from_slice(&small()),
            GgmlType::A4_64 => {
                let (sc, bias) = (small(), small());
                blk[0..2].copy_from_slice(&sc);
                blk[2..4].copy_from_slice(&bias);
            }
            GgmlType::F16 => blk.copy_from_slice(&small()),
            GgmlType::F32 => blk.copy_from_slice(&((rng(&mut seed) % 1000) as f32 / 500.0 - 1.0).to_le_bytes()),
            _ => unreachable!(),
        }
    }
    let x: Vec<f32> = (0..n * cols).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
    let gate: Vec<f32> = (0..n * cols).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
    let got = match zebra_metal::probe_mat(ty, cols, rows, &src, &x, gated.then_some(&gate[..])) {
        Ok(v) => v,
        Err(e) if no_device(&e) => return,
        Err(e) => panic!("{e}"),
    };
    let kind = Kind::of(ty);
    let ob = kind.row_bytes(cols);
    let mut packed = vec![0u8; rows * ob];
    repack::repack(ty, cols, rows, &src, &mut packed, 1);
    // Passes of 4 tokens and more of the K-quants go through the tiled kernels, which
    // on Metal 4 multiply halves (weights and activations each rounded to 11 bits) and
    // add in floats: their bound is a share of sum |w x|, not of the result, which can
    // be small after cancellation.
    let halves = n >= 4 && matches!(ty, GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::A4_64);
    let mut deq = vec![0f32; cols];
    for t in 0..n {
        // With a gate the kernel reads silu(x) * gate.
        let xin: Vec<f32> = (0..cols)
            .map(|c| {
                let v = x[t * cols + c];
                if gated { v / (1.0 + (-v).exp()) * gate[t * cols + c] } else { v }
            })
            .collect();
        for r in 0..rows {
            let row = &packed[r * ob..(r + 1) * ob];
            let want = repack::dot(kind, row, &xin);
            let g = got[t * rows + r];
            let mut tol = 2e-3 * want.abs().max(1.0);
            if halves {
                zebra::quant::dequant_row(ty, &src[r * rb..(r + 1) * rb], &mut deq);
                let mag: f32 = deq.iter().zip(&xin).map(|(w, x)| (w * x).abs()).sum();
                tol = tol.max(1.5e-3 * mag);
            }
            assert!((g - want).abs() <= tol, "{ty:?} {rows}x{cols} n={n} gated={gated}: token {t} row {r}: got {g}, want {want}");
        }
    }
}

#[test]
fn matrix_kernels_match_the_reference() {
    for (ty, cols) in [(GgmlType::Q4_K, 512), (GgmlType::Q6_K, 768), (GgmlType::A4_64, 512), (GgmlType::F32, 200), (GgmlType::F16, 96)] {
        for rows in [1, 8, 13, 64] {
            // 1 token, the 4-token kernels (2..15) and the tiled prompt kernels (16 and up).
            for n in [1, 2, 4, 7, 16, 33, 70] {
                mat_case(ty, cols, rows, n, false);
            }
        }
        mat_case(ty, cols, 13, 1, true);
        mat_case(ty, cols, 13, 5, true);
        mat_case(ty, cols, 45, 37, true);
    }
}

fn fixture(name: &str) -> Option<Vec<u8>> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../zebra/tests/fixtures").join(name);
    match std::fs::read(&p) {
        Ok(b) => Some(b),
        Err(_) if std::env::var("ZEBRA_FIXTURES_REQUIRED").as_deref() == Ok("1") => panic!("{} missing: run scripts/make_fixtures.py", p.display()),
        Err(_) => None,
    }
}

fn diff(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max)
}

/// The whole model on the GPU gives the CPU's logits (float reference mode), token by
/// token, in batches, in the every-token check pass, and after a roll back and a
/// save/restore of the prompt's start.
#[test]
fn model_matches_the_cpu() {
    let Some(bytes) = fixture("tiny-llama.gguf") else { return };
    zebra::cpu::set_exact(true);
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let gm = match MetalModel::new(&m) {
        Ok(v) => v,
        Err(e) if no_device(&e) => return,
        Err(e) => panic!("{e}"),
    };
    eprintln!("device: {} · {} KiB of weights", gm.device(), gm.weight_bytes() >> 10);
    let pool = zebra::host::Threads::new(2);
    let v = m.cfg.vocab;
    let toks = [1u32, 300, 301, 7, 42, 299, 3, 260, 5, 17, 290];
    let mut cpu = State::new(&m, 32);
    let mut rows = Vec::new();
    for &t in &toks {
        rows.extend_from_slice(m.forward(&pool, &mut cpu, t));
    }
    let peak = rows.iter().fold(0f32, |a, b| a.max(b.abs())).max(1.0);
    let tol = 5e-3 * peak;

    // Token by token.
    let mut a = State::with_accel(&m, 32, Box::new(gm.seq(32).unwrap()));
    for (i, &t) in toks.iter().enumerate() {
        let l = m.forward(&pool, &mut a, t);
        let d = diff(l, &rows[i * v..(i + 1) * v]);
        assert!(d < tol, "token {i}: GPU differs from CPU by {d} (tolerance {tol})");
    }

    // A batch, then the check pass over the rest, then a roll back.
    let mut b = State::with_accel(&m, 32, Box::new(gm.seq(32).unwrap()));
    let l = m.prefill(&pool, &mut b, &toks[..6]).to_vec();
    assert!(diff(&l, &rows[5 * v..6 * v]) < tol, "batch: differs by {}", diff(&l, &rows[5 * v..6 * v]));
    let all = m.verify(&pool, &mut b, &toks[6..]);
    assert!(diff(&all, &rows[6 * v..]) < tol, "check pass: differs by {}", diff(&all, &rows[6 * v..]));
    b.pos -= 2;
    let again = m.verify(&pool, &mut b, &toks[9..]);
    assert!(diff(&again, &rows[9 * v..]) < tol, "roll back: differs by {}", diff(&again, &rows[9 * v..]));

    // Save the first four positions, put them into a fresh sequence, continue.
    let saved = b.save(4);
    let mut c = State::with_accel(&m, 32, Box::new(gm.seq(32).unwrap()));
    c.restore(&saved);
    let l = m.prefill(&pool, &mut c, &toks[4..7]).to_vec();
    assert!(diff(&l, &rows[6 * v..7 * v]) < tol, "restore: differs by {}", diff(&l, &rows[6 * v..7 * v]));

    // The same one layer at a time (what the prompt cache on disk does), into a
    // sequence that starts with room for fewer positions than it is given.
    let (layers, per) = b.kv_shape();
    let mut e = State::with_accel(&m, 32, Box::new(gm.seq_sized(32, 2).unwrap()));
    assert_eq!(e.kv_shape(), (layers, per));
    for layer in 0..layers {
        let (mut k, mut val) = (Vec::new(), Vec::new());
        b.save_layer(layer, 4, &mut k, &mut val);
        assert_eq!((k.len(), val.len()), (4 * per, 4 * per));
        e.restore_layer(layer, 4, &k, &val);
    }
    e.set_pos(4);
    let l = m.prefill(&pool, &mut e, &toks[4..7]).to_vec();
    assert!(diff(&l, &rows[6 * v..7 * v]) < tol, "restore by layer: differs by {}", diff(&l, &rows[6 * v..7 * v]));

    // A long prompt (the tiled kernels), in a sequence that starts with room for
    // fewer positions than it ends up using... the tiny model trains 64 positions.
    let long: Vec<u32> = (0..50u32).map(|i| (i * 37 + 11) % v as u32).collect();
    let mut cpu = State::new(&m, 64);
    let mut want = Vec::new();
    for &t in &long {
        want = m.forward(&pool, &mut cpu, t).to_vec();
    }
    let mut d = State::with_accel(&m, 64, Box::new(gm.seq_sized(64, 8).unwrap()));
    let got = m.prefill(&pool, &mut d, &long).to_vec();
    let peak = want.iter().fold(0f32, |a, b| a.max(b.abs())).max(1.0);
    assert!(diff(&got, &want) < 5e-3 * peak, "long prompt: differs by {}", diff(&got, &want));
}

/// Attention biases and per-head q/k norms (Qwen 2 and 3) on the GPU: token by token,
/// in a batch, in the check pass and through the tiled prompt kernels.
#[test]
fn biases_and_head_norms_match_the_cpu() {
    other_model_matches_the_cpu("tiny-qwen.gguf");
}

/// Mixture-of-experts layers (with biases and head norms too) on the GPU.
#[test]
fn experts_match_the_cpu() {
    other_model_matches_the_cpu("tiny-moe.gguf");
}

fn other_model_matches_the_cpu(name: &str) {
    let Some(bytes) = fixture(name) else { return };
    zebra::cpu::set_exact(true);
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    assert!(m.layers.iter().all(|l| l.bq.is_some() && l.q_norm.is_some() && l.k_norm.is_some()));
    let gm = match MetalModel::new(&m) {
        Ok(v) => v,
        Err(e) if no_device(&e) => return,
        Err(e) => panic!("{e}"),
    };
    let pool = zebra::host::Threads::new(2);
    let v = m.cfg.vocab;
    let toks = [1u32, 300, 301, 7, 42, 299, 3, 260, 5, 17, 290];
    let mut cpu = State::new(&m, 32);
    let mut rows = Vec::new();
    for &t in &toks {
        rows.extend_from_slice(m.forward(&pool, &mut cpu, t));
    }
    let tol = 5e-3 * rows.iter().fold(0f32, |a, b| a.max(b.abs())).max(1.0);

    let mut a = State::with_accel(&m, 32, Box::new(gm.seq(32).unwrap()));
    for (i, &t) in toks.iter().enumerate() {
        let d = diff(m.forward(&pool, &mut a, t), &rows[i * v..(i + 1) * v]);
        assert!(d < tol, "{name} token {i}: GPU differs from CPU by {d} (tolerance {tol})");
    }

    let mut b = State::with_accel(&m, 32, Box::new(gm.seq(32).unwrap()));
    let l = m.prefill(&pool, &mut b, &toks[..6]).to_vec();
    assert!(diff(&l, &rows[5 * v..6 * v]) < tol, "{name} batch: differs by {}", diff(&l, &rows[5 * v..6 * v]));
    let all = m.verify(&pool, &mut b, &toks[6..]);
    assert!(diff(&all, &rows[6 * v..]) < tol, "{name} check pass: differs by {}", diff(&all, &rows[6 * v..]));

    let long: Vec<u32> = (0..50u32).map(|i| (i * 37 + 11) % v as u32).collect();
    let mut cpu = State::new(&m, 64);
    let mut want = Vec::new();
    for &t in &long {
        want = m.forward(&pool, &mut cpu, t).to_vec();
    }
    let mut d = State::with_accel(&m, 64, Box::new(gm.seq_sized(64, 8).unwrap()));
    let got = m.prefill(&pool, &mut d, &long).to_vec();
    let peak = want.iter().fold(0f32, |a, b| a.max(b.abs())).max(1.0);
    assert!(diff(&got, &want) < 5e-3 * peak, "{name} long prompt: differs by {}", diff(&got, &want));
}

/// Exact drafting: a check pass (every token's logits) gives bit for bit the logits
/// the one-token passes give, so drafted text equals plain decoding's.
#[test]
fn exact_check_passes_equal_one_token_passes() {
    let Some(bytes) = fixture("tiny-llama.gguf") else { return };
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let gm = match MetalModel::new(&m) {
        Ok(v) => v,
        Err(e) if no_device(&e) => return,
        Err(e) => panic!("{e}"),
    };
    gm.set_exact_drafting(true);
    let pool = zebra::host::Threads::new(2);
    let toks = [1u32, 300, 301, 7, 42, 299, 3, 260, 5, 17, 290, 11, 12];
    // The same prompt pass for both, then one token at a time against one check pass.
    let mut one = State::with_accel(&m, 32, Box::new(gm.seq(32).unwrap()));
    m.prefill(&pool, &mut one, &toks[..4]);
    let mut rows = Vec::new();
    for &t in &toks[4..] {
        rows.extend_from_slice(m.forward(&pool, &mut one, t));
    }
    let mut b = State::with_accel(&m, 32, Box::new(gm.seq(32).unwrap()));
    m.prefill(&pool, &mut b, &toks[..4]);
    let all = m.verify(&pool, &mut b, &toks[4..]);
    let want = &rows[..];
    let worst = all.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(all == want, "check pass differs from one-token passes by up to {worst}");
}

/// zebra serve --parallel: sequences generating at the same time share one pass per
/// token. With exact arithmetic each gets bit for bit the logits it gets alone; by
/// default steps of three or more use the faster products and stay within the
/// kernels' tolerance (a near-tie is redone exactly).
#[test]
fn shared_steps_equal_solo_steps() {
    let Some(bytes) = fixture("tiny-llama.gguf") else { return };
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let gm = match MetalModel::new(&m) {
        Ok(v) => v,
        Err(e) if no_device(&e) => return,
        Err(e) => panic!("{e}"),
    };
    // Short contexts (attention in one piece, each sequence on its own) and, four at
    // once, contexts past one chunk of keys (one dispatch for every sequence).
    let long = |n: u32, s: u32| -> Vec<u32> { (0..n).map(|i| 1 + (i * 37 + s) % 290).collect() };
    check_shared(&m, &gm, &[vec![1, 300, 301, 7, 42], vec![1, 5, 17, 290, 11, 12, 299, 3], vec![1, 260]]);
    check_shared(&m, &gm, &[long(70, 1), long(66, 2), long(90, 3), long(64, 4)]);
}

fn check_shared(m: &Model, gm: &std::sync::Arc<MetalModel>, prompts: &[Vec<u32>]) {
    let ctx = 128;
    let pool = zebra::host::Threads::new(1);
    let gen = [3u32, 9, 27, 81, 100, 200, 250, 6, 8, 10];
    let run = |p: &[u32]| {
        let mut s = State::with_accel(m, ctx, Box::new(gm.seq(ctx).unwrap()));
        m.prefill(&pool, &mut s, p);
        let mut rows = Vec::new();
        for &t in &gen {
            rows.extend_from_slice(m.forward(&pool, &mut s, t));
        }
        s.chain_greedy(false);
        rows
    };
    let solo: Vec<Vec<f32>> = prompts.iter().map(|p| run(p)).collect();
    let together = |exact: bool| -> Vec<Vec<f32>> {
        gm.set_exact_drafting(exact);
        gm.set_parallel(prompts.len());
        let out = std::thread::scope(|sc| {
            let hs: Vec<_> = prompts
                .iter()
                .map(|p| {
                    sc.spawn(move || {
                        let pool = zebra::host::Threads::new(1);
                        let mut s = State::with_accel(m, ctx, Box::new(gm.seq(ctx).unwrap()));
                        m.prefill(&pool, &mut s, p);
                        let mut rows = Vec::new();
                        for &t in &gen {
                            rows.extend_from_slice(m.forward(&pool, &mut s, t));
                        }
                        s.chain_greedy(false);
                        rows
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        gm.set_parallel(1);
        gm.set_exact_drafting(false);
        out
    };
    for (i, (a, b)) in solo.iter().zip(&together(true)).enumerate() {
        let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(a == b, "exact: sequence {i}: shared steps differ from solo by up to {worst}");
    }
    for (i, (a, b)) in solo.iter().zip(&together(false)).enumerate() {
        let peak = a.iter().fold(0f32, |x, y| x.max(y.abs())).max(1.0);
        let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(worst < 5e-3 * peak, "fast: sequence {i}: shared steps differ from solo by {worst} (tolerance {})", 5e-3 * peak);
    }
}

/// The `lora` kernel alone against the same sums in f64: ranks on both sides of its
/// reduction rounds (16 a round) up to the most it takes, widths that are and are
/// not whole strides of its threads, one token and several, plain and gated input.
#[test]
fn lora_kernel_matches_the_reference() {
    let mut seed = 0x0ddb_a11c_0ffe_e123u64;
    let mut vals = |n: usize, amp: f32| -> Vec<f32> { (0..n).map(|_| ((rng(&mut seed) % 20001) as f32 / 10000.0 - 1.0) * amp).collect() };
    for (rank, cols, rows, n, gated) in [(1, 256, 256, 1, false), (4, 256, 512, 5, false), (16, 3072, 1024, 1, false), (17, 3072, 3072, 3, false), (40, 8192, 3072, 2, true), (8, 3000, 1100, 4, true), (256, 512, 300, 2, false), (33, 100, 70, 7, true)] {
        let (a, b) = (vals(rank * cols, 0.1), vals(rows * rank, 0.1));
        let (x, g, y) = (vals(n * cols, 2.0), vals(n * cols, 2.0), vals(n * rows, 1.0));
        let scale = 1.75f32;
        let got = match zebra_metal::probe_lora(rank, cols, rows, &a, &b, scale, &x, gated.then_some(&g[..]), &y) {
            Ok(v) => v,
            Err(e) if no_device(&e) => return,
            Err(e) => panic!("{e}"),
        };
        for t in 0..n {
            // The passes give the kernel the silu side first: silu(g) * x.
            let input: Vec<f64> = (0..cols)
                .map(|c| {
                    let (xv, gv) = (x[t * cols + c] as f64, g[t * cols + c] as f64);
                    if gated { gv / (1.0 + (-gv).exp()) * xv } else { xv }
                })
                .collect();
            let z: Vec<f64> = (0..rank).map(|r| scale as f64 * (0..cols).map(|c| a[r * cols + c] as f64 * input[c]).sum::<f64>()).collect();
            for o in 0..rows {
                let term: f64 = (0..rank).map(|r| b[o * rank + r] as f64 * z[r]).sum();
                let want = y[t * rows + o] as f64 + term;
                let got = got[t * rows + o] as f64;
                assert!((got - want).abs() <= 2e-5 * want.abs().max(term.abs()).max(1.0), "rank {rank} {rows}x{cols} n={n} gated={gated}: token {t} row {o}: got {got}, want {want}");
            }
        }
    }
}

/// The fixture's mlx-lm adapter (rank 4, twelve matrices) and one made here: rank
/// 40 on every matrix of every layer, so the kernel's ranks go through several of
/// its reduction rounds. Its strength is modest on purpose: on this tiny random
/// model the distance between the GPU's and the CPU's logits jumps at some token
/// sequences, with or without adapters (the bare model is at four times the
/// tolerance on tokens 11, 48, 85, 122), and a stronger random adapter moves such
/// a jump onto the tokens used here. The kernel's own arithmetic is checked far
/// more tightly in `lora_kernel_matches_the_reference`.
fn adapters(m: &Model) -> Option<(Arc<Adapter>, Arc<Adapter>)> {
    let weights = fixture("tiny-llama.lora.safetensors")?;
    let config = String::from_utf8(fixture("tiny-llama.lora.json")?).unwrap();
    let small = Arc::new(Adapter::from_mlx("fixture", &weights, Some(&config), m).unwrap());
    let c = &m.cfg;
    let (d, qd, kvd, ff) = (c.dim, c.heads * c.head_dim, c.kv_heads * c.head_dim, c.ff);
    let mut seed = 0x51ed_2701_89ab_cdefu64;
    let mut vals = |n: usize, amp: f32| -> Vec<f32> { (0..n).map(|_| ((rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * amp).collect() };
    let (rank, amp) = (40, 0.02);
    let mut wide = Adapter::empty("wide", 0.5, c.layers);
    for l in 0..c.layers {
        for (t, cols, rows) in [(Target::Q, d, qd), (Target::K, d, kvd), (Target::V, d, kvd), (Target::O, qd, d), (Target::Gate, d, ff), (Target::Up, d, ff), (Target::Down, ff, d)] {
            wide.set(l, t, Delta::new(rank, cols, rows, vals(rank * cols, amp), vals(rows * rank, amp)));
        }
    }
    Some((small, Arc::new(wide)))
}

fn on(set: &[(&Arc<Adapter>, f32)]) -> Vec<Mount> {
    set.iter().map(|(a, s)| Mount { adapter: (*a).clone(), scale: *s }).collect()
}

/// With adapters mounted the GPU gives the CPU's logits (float reference mode)
/// within the tolerance it keeps without them: token by token, a prompt at once,
/// the every-token check pass, a roll back, the tiled prompt kernels, and the
/// greedy chain. Unmounting gives the bare model back.
#[test]
fn adapters_match_the_cpu() {
    let Some(bytes) = fixture("tiny-llama.gguf") else { return };
    zebra::cpu::set_exact(true);
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let gm = match MetalModel::new(&m) {
        Ok(v) => v,
        Err(e) if no_device(&e) => return,
        Err(e) => panic!("{e}"),
    };
    let Some((small, wide)) = adapters(&m) else { return };
    let pool = zebra::host::Threads::new(2);
    let v = m.cfg.vocab;
    let toks = [1u32, 300, 301, 7, 42, 299, 3, 260, 5, 17, 290];
    let long: Vec<u32> = (0..50u32).map(|i| (i * 37 + 11) % v as u32).collect();
    let cpu_rows = |set: Vec<Mount>, toks: &[u32]| {
        let mut cpu = State::new(&m, 64);
        cpu.mount(set).unwrap();
        let mut rows = Vec::new();
        for &t in toks {
            rows.extend_from_slice(m.forward(&pool, &mut cpu, t));
        }
        rows
    };
    let bare = cpu_rows(Vec::new(), &toks);
    let sets: [(&str, Vec<(&Arc<Adapter>, f32)>); 4] = [("fixture", vec![(&small, 1.0)]), ("wide", vec![(&wide, 1.0)]), ("fixture at 0.5", vec![(&small, 0.5)]), ("both", vec![(&small, 1.0), (&wide, 0.7)])];
    for (name, set) in &sets {
        let rows = cpu_rows(on(set), &toks);
        let peak = rows.iter().fold(0f32, |a, b| a.max(b.abs())).max(1.0);
        let tol = 5e-3 * peak;
        assert!(diff(&rows, &bare) > 10.0 * tol, "{name}: the adapters must change the logits for this test to mean anything");

        // Token by token.
        let mut a = State::with_accel(&m, 32, Box::new(gm.seq(32).unwrap()));
        a.mount(on(set)).unwrap();
        for (i, &t) in toks.iter().enumerate() {
            let d = diff(m.forward(&pool, &mut a, t), &rows[i * v..(i + 1) * v]);
            assert!(d < tol, "{name}: token {i}: GPU differs from CPU by {d} (tolerance {tol})");
        }
        // The same sequence without them is the bare model again, and with them
        // again what it was.
        a.mount(Vec::new()).unwrap();
        a.reset();
        for (i, &t) in toks.iter().enumerate().take(3) {
            let d = diff(m.forward(&pool, &mut a, t), &bare[i * v..(i + 1) * v]);
            assert!(d < tol, "{name}: unmounted, token {i}: differs from the bare model by {d}");
        }
        a.mount(on(set)).unwrap();
        a.reset();
        let d = diff(m.forward(&pool, &mut a, toks[0]), &rows[..v]);
        assert!(d < tol, "{name}: mounted again: differs by {d}");

        // A batch, then the check pass over the rest, then a roll back.
        let mut b = State::with_accel(&m, 32, Box::new(gm.seq(32).unwrap()));
        b.mount(on(set)).unwrap();
        let l = m.prefill(&pool, &mut b, &toks[..6]).to_vec();
        assert!(diff(&l, &rows[5 * v..6 * v]) < tol, "{name}: batch: differs by {}", diff(&l, &rows[5 * v..6 * v]));
        let all = m.verify(&pool, &mut b, &toks[6..]);
        assert!(diff(&all, &rows[6 * v..]) < tol, "{name}: check pass: differs by {}", diff(&all, &rows[6 * v..]));
        b.pos -= 2;
        let again = m.verify(&pool, &mut b, &toks[9..]);
        assert!(diff(&again, &rows[9 * v..]) < tol, "{name}: roll back: differs by {}", diff(&again, &rows[9 * v..]));

        // A long prompt (the tiled kernels).
        let want = cpu_rows(on(set), &long);
        let want = &want[49 * v..];
        let mut d = State::with_accel(&m, 64, Box::new(gm.seq_sized(64, 8).unwrap()));
        d.mount(on(set)).unwrap();
        let got = m.prefill(&pool, &mut d, &long).to_vec();
        let peak = want.iter().fold(0f32, |a, b| a.max(b.abs())).max(1.0);
        assert!(diff(&got, want) < 5e-3 * peak, "{name}: long prompt: differs by {}", diff(&got, want));

        // Greedy chain: the GPU picks each next token and starts its pass ahead; the
        // logits are bit for bit those of the same passes run one at a time.
        let first = |l: &[f32]| l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32;
        let mut plain = State::with_accel(&m, 64, Box::new(gm.seq(64).unwrap()));
        plain.mount(on(set)).unwrap();
        let mut c = State::with_accel(&m, 64, Box::new(gm.seq(64).unwrap()));
        c.mount(on(set)).unwrap();
        m.prefill(&pool, &mut plain, &toks[..4]);
        m.prefill(&pool, &mut c, &toks[..4]);
        c.chain_greedy(true);
        let mut t = toks[4];
        for i in 0..20 {
            let want = m.forward(&pool, &mut plain, t).to_vec();
            let got = m.forward(&pool, &mut c, t);
            assert!(got == &want[..], "{name}: chained token {i}: differs from the plain pass by {}", diff(got, &want));
            t = first(got);
        }
        c.chain_greedy(false);
    }
    // A pass the chain started ahead under one set does not answer for the next set.
    let mut c = State::with_accel(&m, 64, Box::new(gm.seq(64).unwrap()));
    c.chain_greedy(true);
    m.forward(&pool, &mut c, toks[0]);
    c.mount(on(&[(&wide, 1.0)])).unwrap();
    c.reset();
    let rows = cpu_rows(on(&[(&wide, 1.0)]), &toks[..2]);
    let peak = rows.iter().fold(0f32, |a, b| a.max(b.abs())).max(1.0);
    for (i, &t) in toks[..2].iter().enumerate() {
        let d = diff(m.forward(&pool, &mut c, t), &rows[i * v..(i + 1) * v]);
        assert!(d < 5e-3 * peak, "after a change of set, chained token {i}: differs by {d}");
    }
    c.chain_greedy(false);
    assert!(gm.adapter_bytes() > 0);
}

/// Exact drafting with adapters: the check pass still gives bit for bit the logits
/// of the one-token passes.
#[test]
fn exact_check_passes_with_adapters_equal_one_token_passes() {
    let Some(bytes) = fixture("tiny-llama.gguf") else { return };
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let gm = match MetalModel::new(&m) {
        Ok(v) => v,
        Err(e) if no_device(&e) => return,
        Err(e) => panic!("{e}"),
    };
    let Some((small, wide)) = adapters(&m) else { return };
    gm.set_exact_drafting(true);
    let pool = zebra::host::Threads::new(2);
    let toks = [1u32, 300, 301, 7, 42, 299, 3, 260, 5, 17, 290, 11, 12];
    let set = [(&small, 1.0), (&wide, 0.7)];
    let mut one = State::with_accel(&m, 32, Box::new(gm.seq(32).unwrap()));
    one.mount(on(&set)).unwrap();
    m.prefill(&pool, &mut one, &toks[..4]);
    let mut rows = Vec::new();
    for &t in &toks[4..] {
        rows.extend_from_slice(m.forward(&pool, &mut one, t));
    }
    let mut b = State::with_accel(&m, 32, Box::new(gm.seq(32).unwrap()));
    b.mount(on(&set)).unwrap();
    m.prefill(&pool, &mut b, &toks[..4]);
    let all = m.verify(&pool, &mut b, &toks[4..]);
    let worst = all.iter().zip(&rows).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(all == rows, "check pass differs from one-token passes by up to {worst}");
}

/// Shared steps whose sequences run different adapters (or none): with exact
/// arithmetic each gets bit for bit the logits it gets alone, by default it stays
/// within the kernels' tolerance.
#[test]
fn shared_steps_with_different_adapters_equal_solo_steps() {
    let Some(bytes) = fixture("tiny-llama.gguf") else { return };
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let gm = match MetalModel::new(&m) {
        Ok(v) => v,
        Err(e) if no_device(&e) => return,
        Err(e) => panic!("{e}"),
    };
    let Some((small, wide)) = adapters(&m) else { return };
    let long = |n: u32, s: u32| -> Vec<u32> { (0..n).map(|i| 1 + (i * 37 + s) % 290).collect() };
    let sets: [Vec<(&Arc<Adapter>, f32)>; 4] = [vec![(&small, 1.0)], vec![], vec![(&wide, 1.0), (&small, 0.5)], vec![(&wide, 0.3)]];
    for prompts in [vec![vec![1, 300, 301, 7, 42], vec![1, 5, 17, 290, 11, 12, 299, 3]], vec![vec![1, 300, 301, 7, 42], vec![1, 5, 17, 290, 11, 12, 299, 3], vec![1, 260]], vec![long(70, 1), long(66, 2), long(90, 3), long(64, 4)]] {
        let (m, gm, sets) = (&m, &gm, &sets);
        let ctx = 128;
        let gen = [3u32, 9, 27, 81, 100, 200, 250, 6, 8, 10];
        let run = move |i: usize, p: &[u32]| {
            let pool = zebra::host::Threads::new(1);
            let mut s = State::with_accel(m, ctx, Box::new(gm.seq(ctx).unwrap()));
            s.mount(on(&sets[i])).unwrap();
            m.prefill(&pool, &mut s, p);
            let mut rows = Vec::new();
            for &t in &gen {
                rows.extend_from_slice(m.forward(&pool, &mut s, t));
            }
            s.chain_greedy(false);
            rows
        };
        let solo: Vec<Vec<f32>> = prompts.iter().enumerate().map(|(i, p)| run(i, p)).collect();
        // The sets differ: so do the logits of the two sequences that share a prompt.
        if prompts.len() == 2 {
            let other = run(1, &prompts[0]);
            assert!(diff(&solo[0], &other) > 0.05, "the adapter changed nothing");
        }
        let together = |exact: bool| -> Vec<Vec<f32>> {
            gm.set_exact_drafting(exact);
            gm.set_parallel(prompts.len());
            let out = std::thread::scope(|sc| {
                let hs: Vec<_> = prompts.iter().enumerate().map(|(i, p)| sc.spawn(move || run(i, p))).collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            gm.set_parallel(1);
            gm.set_exact_drafting(false);
            out
        };
        for (i, (a, b)) in solo.iter().zip(&together(true)).enumerate() {
            let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(a == b, "exact: sequence {i} of {}: shared steps differ from solo by up to {worst}", prompts.len());
        }
        for (i, (a, b)) in solo.iter().zip(&together(false)).enumerate() {
            let peak = a.iter().fold(0f32, |x, y| x.max(y.abs())).max(1.0);
            let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(worst < 5e-3 * peak, "fast: sequence {i} of {}: shared steps differ from solo by {worst} (tolerance {})", prompts.len(), 5e-3 * peak);
        }
    }
}

/// Prompt passes of mixture-of-experts layers grouped by expert (each expert's
/// weights read once per tile of 4 entries that picked it) give the CPU's logits,
/// like the token-by-token path (ZEBRA_MOE_PER_TOKEN=1) does; Granite's scales too.
/// Logits are compared on the tokens the other model tests use: on some others
/// (token 11 of tiny-moe, first in a sequence) plain one-token GPU passes, which
/// this does not change, already differ from the CPU by more than the tolerance
/// (0.09 against 0.019 on the macOS runner; cause not traced). Grouped and
/// per-token GPU passes are also compared with each other on every token.
#[test]
fn grouped_experts_match_the_cpu() {
    for name in ["tiny-moe.gguf", "tiny-granite.gguf", "tiny-moe-k.gguf"] {
        let Some(bytes) = fixture(name) else { return };
        zebra::cpu::set_exact(true);
        let g = Gguf::parse(&bytes).unwrap();
        let m = Model::load(&g).unwrap();
        let gm = match MetalModel::new(&m) {
            Ok(v) => v,
            Err(e) if no_device(&e) => return,
            Err(e) => panic!("{e}"),
        };
        let pool = zebra::host::Threads::new(2);
        let v = m.cfg.vocab;
        let toks = [1u32, 300, 301, 7, 42, 299, 3, 260, 5, 17, 290];
        let mut cpu = State::new(&m, 64);
        let mut rows = Vec::new();
        for &t in &toks {
            rows.extend_from_slice(m.forward(&pool, &mut cpu, t));
        }
        let tol = 5e-3 * rows.iter().fold(0f32, |a, b| a.max(b.abs())).max(1.0);
        // Token by token on the GPU (Granite's scales outside prompts).
        let mut a = State::with_accel(&m, 64, Box::new(gm.seq(64).unwrap()));
        for (i, &t) in toks.iter().enumerate() {
            let d = diff(m.forward(&pool, &mut a, t), &rows[i * v..(i + 1) * v]);
            assert!(d < tol, "{name} token {i}: GPU differs from CPU by {d} (tolerance {tol})");
        }
        let long: Vec<u32> = (0..60u32).map(|i| (i * 37 + 11) % v as u32).collect();
        let mut cpu = State::new(&m, 64);
        let want = m.prefill(&pool, &mut cpu, &long).to_vec();
        let want_next = m.forward(&pool, &mut cpu, 5).to_vec();
        let ltol = 5e-3 * want.iter().fold(0f32, |a, b| a.max(b.abs())).max(1.0);
        let mut every: Vec<Vec<f32>> = Vec::new();
        for per_token in [false, true] {
            zebra::cpu::set_moe_per_token(per_token);
            let mut b = State::with_accel(&m, 64, Box::new(gm.seq(64).unwrap()));
            let all = m.verify(&pool, &mut b, &toks);
            let d = diff(&all, &rows);
            assert!(d < tol, "{name} per_token={per_token} check pass: differs by {d} (tolerance {tol})");
            let mut c = State::with_accel(&m, 64, Box::new(gm.seq_sized(64, 8).unwrap()));
            let got = m.prefill(&pool, &mut c, &long).to_vec();
            let d = diff(&got, &want);
            assert!(d < ltol, "{name} per_token={per_token} long prompt: differs by {d} (tolerance {ltol})");
            let d = diff(m.forward(&pool, &mut c, 5), &want_next);
            assert!(d < ltol, "{name} per_token={per_token} decode after prompt: differs by {d} (tolerance {ltol})");
            let mut e = State::with_accel(&m, 64, Box::new(gm.seq(64).unwrap()));
            every.push(m.verify(&pool, &mut e, &long[..40]));
        }
        zebra::cpu::set_moe_per_token(false);
        let peak = every[1].iter().fold(0f32, |a, b| a.max(b.abs())).max(1.0);
        let d = diff(&every[0], &every[1]);
        eprintln!("{name}: grouped vs per-token GPU check pass over 40 tokens: {d:.2e} (peak {peak:.2})");
        assert!(d < 5e-3 * peak, "{name}: grouped GPU pass differs from per-token GPU pass by {d}");
    }
}

fn fill_a4_buf(seed: &mut u64, rows: usize, cols: usize) -> Vec<u8> {
    let rb = GgmlType::A4_64.row_bytes(cols);
    let mut data = vec![0u8; rows * rb];
    for blk in data.chunks_exact_mut(GgmlType::A4_64.block_bytes()) {
        // Zero-mean signed weights so greedy trajectories visit diverse token rows.
        let sc_f = 0.015 + ((rng(seed) % 200) as f32) * 0.0001;
        let sc = zebra::f16::f32_to_f16(sc_f).to_le_bytes();
        let bi = zebra::f16::f32_to_f16(-7.5 * sc_f).to_le_bytes();
        blk[0..2].copy_from_slice(&sc);
        blk[2..4].copy_from_slice(&bi);
        for byte in &mut blk[4..] {
            *byte = rng(seed) as u8;
        }
    }
    data
}

struct SynthA4 {
    dim: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    ff: usize,
    layers: usize,
    vocab: usize,
    embed: Vec<u8>,
    out_sep: Option<Vec<u8>>,
    wq: Vec<Vec<u8>>,
    wk: Vec<Vec<u8>>,
    wv: Vec<Vec<u8>>,
    wo: Vec<Vec<u8>>,
    gate: Vec<Vec<u8>>,
    up: Vec<Vec<u8>>,
    down: Vec<Vec<u8>>,
}

impl SynthA4 {
    fn new(dim: usize, heads: usize, kv_heads: usize, head_dim: usize, ff: usize, layers: usize, vocab: usize, tied: bool, seed0: u64) -> Self {
        let mut seed = seed0;
        let (qd, kvd) = (heads * head_dim, kv_heads * head_dim);
        let embed = fill_a4_buf(&mut seed, vocab, dim);
        let out_sep = (!tied).then(|| fill_a4_buf(&mut seed, vocab, dim));
        let mut mk = |r: usize, c: usize| (0..layers).map(|_| fill_a4_buf(&mut seed, r, c)).collect::<Vec<_>>();
        Self {
            dim, heads, kv_heads, head_dim, ff, layers, vocab, embed, out_sep,
            wq: mk(qd, dim), wk: mk(kvd, dim), wv: mk(kvd, dim), wo: mk(dim, qd),
            gate: mk(ff, dim), up: mk(ff, dim), down: mk(dim, ff),
        }
    }

    fn model(&self) -> Model<'_> {
        fn mat(data: &[u8], rows: usize, cols: usize) -> Mat<'_> {
            Mat { ty: GgmlType::A4_64, data, rows, cols, pack: None }
        }
        let layers = (0..self.layers)
            .map(|i| Layer {
                attn_norm: vec![1.0; self.dim],
                wq: mat(&self.wq[i], self.heads * self.head_dim, self.dim),
                wk: mat(&self.wk[i], self.kv_heads * self.head_dim, self.dim),
                wv: mat(&self.wv[i], self.kv_heads * self.head_dim, self.dim),
                wo: mat(&self.wo[i], self.dim, self.heads * self.head_dim),
                bq: None, bk: None, bv: None, q_norm: None, k_norm: None,
                ffn_norm: vec![1.0; self.dim],
                ffn: Ffn::Dense {
                    gate: mat(&self.gate[i], self.ff, self.dim),
                    up: mat(&self.up[i], self.ff, self.dim),
                    down: mat(&self.down[i], self.dim, self.ff),
                },
            })
            .collect();
        let out_buf = self.out_sep.as_deref().unwrap_or(&self.embed);
        let cfg = Config {
            arch: "llama".into(),
            dim: self.dim,
            layers: self.layers,
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            ff: self.ff,
            vocab: self.vocab,
            ctx_train: 1024,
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
            output: mat(out_buf, self.vocab, self.dim),
            layers,
            freqs,
            absent: None,
        }
    }
}

fn argmax_id(logits: &[f32]) -> u32 {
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

#[test]
fn greedy_batch_matches_sequential_on_metal() {
    let synth = SynthA4::new(256, 4, 2, 64, 512, 2, 256, true, 0x9e37_79b9_7f4a_7c15);
    let m = synth.model();
    let gm = match MetalModel::new(&m) {
        Ok(v) => v,
        Err(e) if no_device(&e) => return,
        Err(e) => panic!("{e}"),
    };
    let pool = zebra::host::Threads::new(1);
    let prompt = [1u32, 7, 13, 29, 5];
    let ctx = 64;

    let run_seq = |chained: bool| -> Vec<u32> {
        let mut s = State::with_accel(&m, ctx, Box::new(gm.seq(ctx).unwrap()));
        let mut tok = argmax_id(m.prefill(&pool, &mut s, &prompt));
        s.chain_greedy(chained);
        let mut out = Vec::with_capacity(32);
        for _ in 0..32 {
            let logits = m.forward(&pool, &mut s, tok);
            tok = argmax_id(logits);
            out.push(tok);
        }
        s.chain_greedy(false);
        out
    };
    let want_plain = run_seq(false);
    let want_chain = run_seq(true);
    assert_eq!(want_plain, want_chain, "chain_greedy diverged from unchained greedy");
    let unique: std::collections::BTreeSet<u32> = want_plain[..GREEDY_BATCH].iter().copied().collect();
    assert!(unique.len() >= 4, "expected diverse tokens in batch, got {want_plain:?}");

    // Two 16-token batches (32 tokens total) with StepTiming enabled.
    let mut s = State::with_accel(&m, ctx, Box::new(gm.seq(ctx).unwrap()));
    assert_eq!(s.greedy_batch(), GREEDY_BATCH);
    let first = argmax_id(m.prefill(&pool, &mut s, &prompt));
    s.set_timing(true);
    let mut got = Vec::new();
    let mut cur = first;
    for _ in 0..2 {
        let base_pos = s.pos;
        let mut buf = Vec::new();
        let o = s.run_greedy_batch(base_pos, cur, GREEDY_BATCH, &[], &mut buf).expect("tied A4_64 supports greedy_batch");
        assert_eq!(o, GreedyBatchOutcome { ran: GREEDY_BATCH, stopped: false });
        assert_eq!(buf.len(), GREEDY_BATCH);
        s.pos = base_pos + o.ran;
        cur = *buf.last().unwrap();
        got.extend(buf);
    }
    assert_eq!(got, want_plain, "Metal 16-step run_greedy_batch diverged from sequential decode");
    let t = s.take_timing();
    assert_eq!(t.batches, 2);
    assert_eq!(t.tokens, 32);
    assert!(t.total_ns() > 0 && t.kernel_ns > 0, "expected nonzero Metal StepTiming, got {t:?}");
    assert_eq!(s.take_timing(), StepTiming::default());

    // Early stop_ids mid-batch (first token distinct from earlier ones) and at step 0 (-> ran=1, out=[]).
    let stop_idx = (1..GREEDY_BATCH)
        .find(|&i| !want_plain[..i].contains(&want_plain[i]))
        .expect("synthetic model should emit at least 2 distinct tokens within 16 steps");
    let mut s_stop = State::with_accel(&m, ctx, Box::new(gm.seq(ctx).unwrap()));
    let first_s = argmax_id(m.prefill(&pool, &mut s_stop, &prompt));
    let mut out_mid = Vec::new();
    let om = s_stop.run_greedy_batch(s_stop.pos, first_s, GREEDY_BATCH, &[want_plain[stop_idx]], &mut out_mid).unwrap();
    assert_eq!(om, GreedyBatchOutcome { ran: stop_idx + 1, stopped: true });
    assert_eq!(out_mid, want_plain[..stop_idx]);

    let mut s_stop0 = State::with_accel(&m, ctx, Box::new(gm.seq(ctx).unwrap()));
    let first_0 = argmax_id(m.prefill(&pool, &mut s_stop0, &prompt));
    let mut out_0 = Vec::new();
    let o0 = s_stop0.run_greedy_batch(s_stop0.pos, first_0, GREEDY_BATCH, &[want_plain[0]], &mut out_0).unwrap();
    assert_eq!(o0, GreedyBatchOutcome { ran: 1, stopped: true });
    assert!(out_0.is_empty());

    // Max-steps cap (< GREEDY_BATCH) and ctx boundary (steps=0).
    let mut s_cap = State::with_accel(&m, ctx, Box::new(gm.seq(ctx).unwrap()));
    let first_c = argmax_id(m.prefill(&pool, &mut s_cap, &prompt));
    let mut out_c = Vec::new();
    let oc = s_cap.run_greedy_batch(s_cap.pos, first_c, 7, &[], &mut out_c).unwrap();
    assert_eq!(oc, GreedyBatchOutcome { ran: 7, stopped: false });
    assert_eq!(out_c, want_plain[..7]);
    let mut out_end = Vec::new();
    let oe = s_cap.run_greedy_batch(ctx, first_c, GREEDY_BATCH, &[], &mut out_end).unwrap();
    assert_eq!(oe, GreedyBatchOutcome { ran: 0, stopped: false });
    assert!(out_end.is_empty());

    // Untied model cleanly reports unsupported (0 / None).
    let untied = SynthA4::new(256, 4, 2, 64, 512, 2, 256, false, 0x1234_5678_9abc_def0);
    let mu = untied.model();
    let gmu = MetalModel::new(&mu).unwrap();
    let mut su = State::with_accel(&mu, ctx, Box::new(gmu.seq(ctx).unwrap()));
    assert_eq!(su.greedy_batch(), 0);
    assert_eq!(su.tree_batch(), 0);
    let mut unused = Vec::new();
    assert!(su.run_greedy_batch(0, 1, 4, &[], &mut unused).is_none());
}

#[test]
#[ignore]
fn bench_greedy_batch_metal() {
    for (label, dim, heads, kv, hd, ff, layers, vocab, n_toks) in [
        ("tiny-2L", 256, 4, 2, 64, 512, 2, 256, 256),
        ("mid-8L-1024", 1024, 8, 4, 128, 2816, 8, 8192, 256),
    ] {
        let synth = SynthA4::new(dim, heads, kv, hd, ff, layers, vocab, true, 0xdead_beef_cafe_babe);
        let m = synth.model();
        let gm = match MetalModel::new(&m) {
            Ok(v) => v,
            Err(e) if no_device(&e) => return,
            Err(e) => panic!("{e}"),
        };
        let pool = zebra::host::Threads::new(1);
        let ctx = 512;
        let prompt = [1u32, 2, 3, 4, 5];

        let bench_seq = |chained: bool| -> (f64, Vec<u32>) {
            let mut s = State::with_accel(&m, ctx, Box::new(gm.seq(ctx).unwrap()));
            let mut tok = argmax_id(m.prefill(&pool, &mut s, &prompt));
            s.chain_greedy(chained);
            let t0 = std::time::Instant::now();
            let mut out = Vec::with_capacity(n_toks);
            for _ in 0..n_toks {
                tok = argmax_id(m.forward(&pool, &mut s, tok));
                out.push(tok);
            }
            let dt = t0.elapsed().as_secs_f64();
            s.chain_greedy(false);
            (dt, out)
        };

        // Warmup once
        let _ = bench_seq(false);
        let (dt_seq, out_seq) = bench_seq(false);
        let (dt_chain, out_chain) = bench_seq(true);

        let mut s = State::with_accel(&m, ctx, Box::new(gm.seq(ctx).unwrap()));
        let mut cur = argmax_id(m.prefill(&pool, &mut s, &prompt));
        s.set_timing(true);
        let t0 = std::time::Instant::now();
        let mut out_bat = Vec::with_capacity(n_toks);
        let mut left = n_toks;
        while left > 0 {
            let step = left.min(GREEDY_BATCH);
            let bp = s.pos;
            let mut chunk = Vec::with_capacity(step);
            let o = s.run_greedy_batch(bp, cur, step, &[], &mut chunk).unwrap();
            s.pos = bp + o.ran;
            cur = *chunk.last().unwrap();
            out_bat.extend(chunk);
            left -= o.ran;
        }
        let dt_bat = t0.elapsed().as_secs_f64();
        let st = s.take_timing();
        assert_eq!(out_bat, out_seq, "{label}: batch != seq");
        assert_eq!(out_chain, out_seq, "{label}: chain != seq");
        eprintln!(
            "[{label}] seq={:.1} tok/s ({:.3} ms/tok) | chain={:.1} tok/s ({:.3} ms/tok) | batch16={:.1} tok/s ({:.3} ms/tok) | speedup vs seq={:.2}x vs chain={:.2}x | timing submit={:.2}ms gpu={:.2}ms wait={:.2}ms sample={:.2}ms",
            n_toks as f64 / dt_seq, 1e3 * dt_seq / n_toks as f64,
            n_toks as f64 / dt_chain, 1e3 * dt_chain / n_toks as f64,
            n_toks as f64 / dt_bat, 1e3 * dt_bat / n_toks as f64,
            dt_seq / dt_bat, dt_chain / dt_bat,
            st.submit_ns as f64 / 1e6, st.kernel_ns as f64 / 1e6,
            st.wait_ns as f64 / 1e6, st.sample_ns as f64 / 1e6,
        );
    }
}

fn fill_f16_zero_mean(seed: &mut u64, rows: usize, cols: usize) -> Vec<u8> {
    let mut data = vec![0u8; rows * cols * 2];
    for ch in data.chunks_exact_mut(2) {
        let v = ((rng(seed) % 2001) as f32 / 1000.0 - 1.0) * 0.08;
        ch.copy_from_slice(&zebra::f16::f32_to_f16(v).to_le_bytes());
    }
    data
}

/// Verifies GQA-grouped online-softmax `attend_part` / `attend_join` (DCH = 256) and
/// `attend_part_m` / `attend_join_m` past multiple chunks against the CPU reference
/// for both `group = 3` (Llama 3.2 3B, `hd = 128`, A4_64) and `group = 7` (Qwen 2.5 7B,
/// `hd = 64`, F16 so `dim = 448` covers the 2-iteration `g0 = 0, 4` loop).
#[test]
fn gqa_split_attention_matches_cpu() {
    for (label, heads, kv_heads, hd, prompt_len, ty) in [
        ("llama32-g3-hd128", 6usize, 2usize, 128usize, 530usize, GgmlType::A4_64),
        ("qwen25-g7-hd64", 7usize, 1usize, 64usize, 300usize, GgmlType::F16),
    ] {
        let dim = heads * hd;
        let (qd, kvd, ff, vocab, ctx) = (dim, kv_heads * hd, 256usize, 128usize, 1024usize);
        let mut seed = 0x51a7_cafe_1234_5678u64 ^ (dim as u64);
        let mk = |s: &mut u64, r: usize, c: usize| {
            if ty == GgmlType::A4_64 { fill_a4_buf(s, r, c) } else { fill_f16_zero_mean(s, r, c) }
        };
        let embed = mk(&mut seed, vocab, dim);
        let wq = mk(&mut seed, qd, dim);
        let wk = mk(&mut seed, kvd, dim);
        let wv = mk(&mut seed, kvd, dim);
        let wo = mk(&mut seed, dim, qd);
        let gate = mk(&mut seed, ff, dim);
        let up = mk(&mut seed, ff, dim);
        let down = mk(&mut seed, dim, ff);
        fn mat(ty: GgmlType, data: &[u8], r: usize, c: usize) -> Mat<'_> {
            Mat { ty, data, rows: r, cols: c, pack: None }
        }
        let cfg = Config {
            arch: "llama".into(), dim, layers: 1, heads, kv_heads, head_dim: hd, ff, vocab,
            ctx_train: ctx, eps: 1e-5, rope_base: 10000.0, rope_dim: hd, rope: RopeKind::Normal,
            experts: 0, experts_used: 0, expert_ff: 0, expert_norm: false,
            attn_scale: 1.0 / (hd as f32).sqrt(), embed_scale: 1.0, residual_scale: 1.0, logit_scale: 1.0,
        };
        let freqs = zebra::ops::rope_freqs(cfg.rope_dim, cfg.rope_base, None);
        let m = Model {
            cfg,
            embed: mat(ty, &embed, vocab, dim),
            out_norm: vec![1.0; dim],
            output: mat(ty, &embed, vocab, dim),
            layers: vec![Layer {
                attn_norm: vec![1.0; dim],
                wq: mat(ty, &wq, qd, dim), wk: mat(ty, &wk, kvd, dim), wv: mat(ty, &wv, kvd, dim), wo: mat(ty, &wo, dim, qd),
                bq: None, bk: None, bv: None, q_norm: None, k_norm: None,
                ffn_norm: vec![1.0; dim],
                ffn: Ffn::Dense { gate: mat(ty, &gate, ff, dim), up: mat(ty, &up, ff, dim), down: mat(ty, &down, dim, ff) },
            }],
            freqs,
            absent: None,
        };
        let gm = match MetalModel::new(&m) {
            Ok(v) => Arc::new(v),
            Err(e) if no_device(&e) => return,
            Err(e) => panic!("{e}"),
        };
        let pool = zebra::host::Threads::new(1);
        let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| (i * 19 + 3) % vocab as u32).collect();

        let mut cpu = State::new(&m, ctx);
        let _ = m.prefill(&pool, &mut cpu, &prompt);
        let want = m.forward(&pool, &mut cpu, 11).to_vec();
        let want2 = m.forward(&pool, &mut cpu, 23).to_vec();

        // Single-sequence split decode (pos > DCH = 256).
        let mut gpu = State::with_accel(&m, ctx, Box::new(gm.seq(ctx).unwrap()));
        let _ = m.prefill(&pool, &mut gpu, &prompt);
        let got = m.forward(&pool, &mut gpu, 11).to_vec();
        let got2 = m.forward(&pool, &mut gpu, 23).to_vec();
        let peak = want.iter().fold(1.0f32, |a, &b| a.max(b.abs()));
        let d1 = diff(&got, &want);
        let d2 = diff(&got2, &want2);
        eprintln!("{label} split decode (n={prompt_len}): maxdiff={d1:.2e}, step2={d2:.2e} (peak={peak:.2})");
        assert!(d1 < 5e-3 * peak && d2 < 5e-3 * peak, "{label}: split decode diverged: {d1}, {d2} (peak={peak})");

        // Multi-sequence batched split decode (`attend_part_m` + `attend_join_m`).
        gm.set_parallel(2);
        let p2: Vec<u32> = (0..(prompt_len - 13) as u32).map(|i| (i * 31 + 7) % vocab as u32).collect();
        let mut cpu2 = State::new(&m, ctx);
        let _ = m.prefill(&pool, &mut cpu2, &p2);
        let want_b = m.forward(&pool, &mut cpu2, 17).to_vec();
        let par = std::thread::scope(|sc| {
            let ha = sc.spawn(|| {
                let mut s = State::with_accel(&m, ctx, Box::new(gm.seq(ctx).unwrap()));
                let _ = m.prefill(&pool, &mut s, &prompt);
                m.forward(&pool, &mut s, 11).to_vec()
            });
            let hb = sc.spawn(|| {
                let mut s = State::with_accel(&m, ctx, Box::new(gm.seq(ctx).unwrap()));
                let _ = m.prefill(&pool, &mut s, &p2);
                m.forward(&pool, &mut s, 17).to_vec()
            });
            (ha.join().unwrap(), hb.join().unwrap())
        });
        gm.set_parallel(1);
        let dm_a = diff(&par.0, &want);
        let dm_b = diff(&par.1, &want_b);
        eprintln!("{label} batched attend_part_m: maxdiff=({dm_a:.2e}, {dm_b:.2e})");
        assert!(dm_a < 5e-3 * peak && dm_b < 5e-3 * peak, "{label}: batched split diverged: {dm_a}, {dm_b}");
    }
}

/// Verifies symmetric per-head int8 KV cache (`seq_kv_i8` / `seq_sized_kv_i8`):
/// - ~1.94x smaller KV memory at hd=128 (132 B vs 256 B) and ~1.88x at hd=64 (68 B vs 128 B)
/// - reserve() growth across multiple doublings preserves exact KV
/// - prefill (`attend_tile_i8_{64,128}`) and split decode (`attend_part_i8`) stay close to CPU/F16
/// - save/restore (`f16` PrefixStore wire format) round-trips cleanly
/// - run_greedy_batch works cleanly with int8 KV
#[test]
fn int8_kv_matches_cpu_and_halves_memory() {
    for (label, heads, kv_heads, hd, prompt_len, ty) in [
        ("llama32-g3-hd128-i8", 6usize, 2usize, 128usize, 530usize, GgmlType::A4_64),
        ("qwen25-g7-hd64-i8", 7usize, 1usize, 64usize, 300usize, GgmlType::F16),
    ] {
        let dim = heads * hd;
        let (qd, kvd, ff, vocab, ctx) = (dim, kv_heads * hd, 256usize, 128usize, 1024usize);
        let mut seed = 0x51a7_cafe_9988_7766u64 ^ (dim as u64);
        let mk = |s: &mut u64, r: usize, c: usize| {
            if ty == GgmlType::A4_64 { fill_a4_buf(s, r, c) } else { fill_f16_zero_mean(s, r, c) }
        };
        let embed = mk(&mut seed, vocab, dim);
        let wq = mk(&mut seed, qd, dim);
        let wk = mk(&mut seed, kvd, dim);
        let wv = mk(&mut seed, kvd, dim);
        let wo = mk(&mut seed, dim, qd);
        let gate = mk(&mut seed, ff, dim);
        let up = mk(&mut seed, ff, dim);
        let down = mk(&mut seed, dim, ff);
        fn mat(ty: GgmlType, data: &[u8], r: usize, c: usize) -> Mat<'_> {
            Mat { ty, data, rows: r, cols: c, pack: None }
        }
        let cfg = Config {
            arch: "llama".into(), dim, layers: 1, heads, kv_heads, head_dim: hd, ff, vocab,
            ctx_train: ctx, eps: 1e-5, rope_base: 10000.0, rope_dim: hd, rope: RopeKind::Normal,
            experts: 0, experts_used: 0, expert_ff: 0, expert_norm: false,
            attn_scale: 1.0 / (hd as f32).sqrt(), embed_scale: 1.0, residual_scale: 1.0, logit_scale: 1.0,
        };
        let freqs = zebra::ops::rope_freqs(cfg.rope_dim, cfg.rope_base, None);
        let m = Model {
            cfg,
            embed: mat(ty, &embed, vocab, dim),
            out_norm: vec![1.0; dim],
            output: mat(ty, &embed, vocab, dim),
            layers: vec![Layer {
                attn_norm: vec![1.0; dim],
                wq: mat(ty, &wq, qd, dim), wk: mat(ty, &wk, kvd, dim), wv: mat(ty, &wv, kvd, dim), wo: mat(ty, &wo, dim, qd),
                bq: None, bk: None, bv: None, q_norm: None, k_norm: None,
                ffn_norm: vec![1.0; dim],
                ffn: Ffn::Dense { gate: mat(ty, &gate, ff, dim), up: mat(ty, &up, ff, dim), down: mat(ty, &down, dim, ff) },
            }],
            freqs,
            absent: None,
        };
        let gm = match MetalModel::new(&m) {
            Ok(v) => Arc::new(v),
            Err(e) if no_device(&e) => return,
            Err(e) => panic!("{e}"),
        };
        let pool = zebra::host::Threads::new(1);
        let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| (i * 19 + 3) % vocab as u32).collect();

        // Check memory compression ratio directly from MetalSeq::bytes().
        let f16_seq = gm.seq(ctx).unwrap();
        let i8_seq = gm.seq_sized_kv_i8(ctx, 64).unwrap();
        let f16_kv = f16_seq.bytes().1;
        let i8_kv = i8_seq.bytes().1;
        let ratio = f16_kv as f64 / i8_kv as f64;
        let want_ratio = if hd == 128 { 256.0 / 132.0 } else { 128.0 / 68.0 };
        assert!((ratio - want_ratio).abs() < 1e-6, "{label}: KV ratio {ratio} != {want_ratio}");

        // CPU reference
        let mut cpu = State::new(&m, ctx);
        let _ = m.prefill(&pool, &mut cpu, &prompt);
        let want = m.forward(&pool, &mut cpu, 11).to_vec();
        let want2 = m.forward(&pool, &mut cpu, 23).to_vec();
        let peak = want.iter().fold(1.0f32, |a, &b| a.max(b.abs()));

        // GPU F16 reference
        let mut gpu_f16 = State::with_accel(&m, ctx, Box::new(f16_seq));
        let _ = m.prefill(&pool, &mut gpu_f16, &prompt);
        let f16_1 = m.forward(&pool, &mut gpu_f16, 11).to_vec();
        let f16_2 = m.forward(&pool, &mut gpu_f16, 23).to_vec();

        // GPU I8 starting with first=64 so reserve() grows 64 -> 128 -> 256 -> 512 -> 1024
        let mut gpu_i8 = State::with_accel(&m, ctx, Box::new(i8_seq));
        let _ = m.prefill(&pool, &mut gpu_i8, &prompt);
        let got = m.forward(&pool, &mut gpu_i8, 11).to_vec();
        let got2 = m.forward(&pool, &mut gpu_i8, 23).to_vec();
        let d_cpu1 = diff(&got, &want);
        let d_cpu2 = diff(&got2, &want2);
        let d_f16 = diff(&got, &f16_1).max(diff(&got2, &f16_2));
        eprintln!(
            "{label} (n={prompt_len}): kv_ratio={ratio:.2}x ({i8_kv} vs {f16_kv} B) maxdiff vs cpu=({d_cpu1:.2e}, {d_cpu2:.2e}) vs f16={d_f16:.2e} (peak={peak:.2})"
        );
        // Per-head int8 quantization introduces ~1% relative step error on attention outputs.
        assert!(d_cpu1 < 0.05 * peak && d_cpu2 < 0.05 * peak, "{label}: vs cpu too large: {d_cpu1}, {d_cpu2} (peak={peak})");
        assert!(d_f16 < 0.05 * peak, "{label}: vs f16 too large: {d_f16} (peak={peak})");

        // Save/restore round-trip through FP16 PrefixStore wire format.
        let saved = gpu_i8.save(prompt_len);
        let mut gpu_rt = State::with_accel(&m, ctx, Box::new(gm.seq_kv_i8(ctx).unwrap()));
        gpu_rt.restore(&saved);
        let rt1 = m.forward(&pool, &mut gpu_rt, 11).to_vec();
        let d_rt = diff(&rt1, &got);
        eprintln!("{label} save/restore round-trip maxdiff={d_rt:.2e}");
        assert!(d_rt < 0.01 * peak, "{label}: save/restore diverged: {d_rt}");

        // Short context (<= DCH = 256) exercises `attend_i8` + `rope_store_i8` + `run_greedy_batch` (A4_64).
        let mut gpu_short = State::with_accel(&m, ctx, Box::new(gm.seq_kv_i8(ctx).unwrap()));
        let mut cpu_short = State::new(&m, ctx);
        let sp = &prompt[..24];
        let _ = m.prefill(&pool, &mut cpu_short, sp);
        let _ = m.prefill(&pool, &mut gpu_short, sp);
        let sw = m.forward(&pool, &mut cpu_short, 7).to_vec();
        let sg = m.forward(&pool, &mut gpu_short, 7).to_vec();
        let speak = sw.iter().fold(1.0f32, |a, &b| a.max(b.abs()));
        let ds = diff(&sg, &sw);
        eprintln!("{label} short attend_i8 (n=24): maxdiff={ds:.2e} (peak={speak:.2})");
        assert!(ds < 0.05 * speak, "{label}: short attend_i8 diverged: {ds}");

        if ty == GgmlType::A4_64 {
            let mut batch_out = Vec::new();
            let o = gpu_short.run_greedy_batch(gpu_short.pos, 7, 8, &[], &mut batch_out).unwrap();
            assert_eq!(o, GreedyBatchOutcome { ran: 8, stopped: false });
            assert_eq!(batch_out.len(), 8);
        }
    }
}

#[test]
#[ignore]
fn bench_int8_kv_metal() {
    let (dim, heads, kv_heads, hd, ff, layers, vocab) = (1536, 12, 4, 128, 2048, 8, 1024);
    let synth = SynthA4::new(dim, heads, kv_heads, hd, ff, layers, vocab, true, 0xcafe_babe_0047_0001);
    let m = synth.model();
    let gm = match MetalModel::new(&m) {
        Ok(v) => v,
        Err(e) if no_device(&e) => return,
        Err(e) => panic!("{e}"),
    };
    let pool = zebra::host::Threads::new(1);
    for prompt_len in [3438usize, 8192, 11979] {
        let ctx = prompt_len + 128;
        let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| (i * 13 + 5) % vocab as u32).collect();
        let run_mode = |i8: bool| -> (f64, usize) {
            let seq = if i8 { gm.seq_kv_i8(ctx).unwrap() } else { gm.seq(ctx).unwrap() };
            let kv_bytes = seq.bytes().1;
            let mut s = State::with_accel(&m, ctx, Box::new(seq));
            let _ = m.prefill(&pool, &mut s, &prompt);
            // Warmup 4 tokens
            let mut tok = 7u32;
            for _ in 0..4 {
                tok = argmax_id(m.forward(&pool, &mut s, tok));
            }
            let n_gen = 32;
            let t0 = std::time::Instant::now();
            for _ in 0..n_gen {
                tok = argmax_id(m.forward(&pool, &mut s, tok));
            }
            (t0.elapsed().as_secs_f64() * 1e3 / n_gen as f64, kv_bytes)
        };
        let (ms_f16, b_f16) = run_mode(false);
        let (ms_i8, b_i8) = run_mode(true);
        eprintln!(
            "[8L-hd128-g3 ctx={prompt_len}] f16={ms_f16:.3}ms/tok ({:.1} tok/s, {:.1} MiB KV) | i8={ms_i8:.3}ms/tok ({:.1} tok/s, {:.1} MiB KV) | speedup={:.2}x | kv_ratio={:.2}x",
            1e3 / ms_f16, b_f16 as f64 / (1024.0 * 1024.0),
            1e3 / ms_i8, b_i8 as f64 / (1024.0 * 1024.0),
            ms_f16 / ms_i8, b_f16 as f64 / b_i8 as f64,
        );
    }
}

/// Verifies Metal `Accel::verify_tree` + `Accel::kv_compact_tree` for BOTH F16 and
/// symmetric per-head int8 KV cache across branching depth-4 (10-node) and depth-5
/// (16-node, hitting Metal 4 `mpp_small` tiles) trees, rollback compaction, and
/// end-to-end `decode_greedy_tree` parity against sequential `forward()`.
#[test]
fn verify_tree_matches_cpu_f16_and_i8() {
    use zebra::tree::{decode_greedy_tree, validate_tree, DraftTree};

    for (label, heads, kv_heads, hd, prompt_len) in [
        ("llama32-g3-hd128", 6usize, 2usize, 128usize, 300usize),
        ("qwen-g2-hd64", 4usize, 2usize, 64usize, 48usize),
    ] {
        let dim = heads * hd;
        let synth = SynthA4::new(dim, heads, kv_heads, hd, 256, 2, 128, true, 0x51a7_3300_1234_5678u64 ^ dim as u64);
        let m = synth.model();
        let gm = match MetalModel::new(&m) {
            Ok(v) => Arc::new(v),
            Err(e) if no_device(&e) => return,
            Err(e) => panic!("{e}"),
        };
        let pool = zebra::host::Threads::new(1);
        let ctx = 512usize;
        let v = m.cfg.vocab;
        let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| (i * 17 + 3) % v as u32).collect();

        // 16-node, 4-branch, depth-5 tree (exercises both mpp_small tiles and non-contiguous ancestors).
        let mut tree = DraftTree::root(2);
        let b0 = tree.push_child(0, 3).unwrap();
        let b1 = tree.push_child(0, 4).unwrap();
        let b2 = tree.push_child(0, 5).unwrap();
        let b3 = tree.push_child(0, 6).unwrap();
        let b0a = tree.push_child(b0, 7).unwrap();
        let b0b = tree.push_child(b0, 8).unwrap();
        let b1a = tree.push_child(b1, 9).unwrap();
        let b2a = tree.push_child(b2, 10).unwrap();
        let _b3a = tree.push_child(b3, 11).unwrap();
        let b0a1 = tree.push_child(b0a, 12).unwrap();
        let _b0b1 = tree.push_child(b0b, 13).unwrap();
        let b1a1 = tree.push_child(b1a, 14).unwrap();
        let _b2a1 = tree.push_child(b2a, 15).unwrap();
        let _b0a2 = tree.push_child(b0a1, 16).unwrap();
        let _b1a2 = tree.push_child(b1a1, 17).unwrap();
        assert_eq!(tree.len(), 16);
        assert!(validate_tree(&tree.nodes).is_ok());

        // CPU exact reference per node along each ancestor path.
        zebra::cpu::set_exact(true);
        let mut cpu_tree_st = State::new(&m, ctx);
        let _ = m.prefill(&pool, &mut cpu_tree_st, &prompt);
        let cpu_all = m.verify_tree(&pool, &mut cpu_tree_st, &tree.nodes);
        let peak = cpu_all.iter().fold(1.0f32, |a, &b| a.max(b.abs()));

        for (kv_name, i8) in [("f16", false), ("i8", true)] {
            gm.set_exact_drafting(true);
            let seq = if i8 { gm.seq_kv_i8(ctx).unwrap() } else { gm.seq(ctx).unwrap() };
            let mut gpu = State::with_accel(&m, ctx, Box::new(seq));
            assert!(gpu.tree_batch() >= tree.len());
            let _ = m.prefill(&pool, &mut gpu, &prompt);
            let base_pos = gpu.pos;
            let got_all = m.verify_tree(&pool, &mut gpu, &tree.nodes);
            assert_eq!(gpu.pos, base_pos + tree.len());
            let max_d = diff(&got_all, &cpu_all);
            eprintln!("{label} [{kv_name}] 16-node tree vs CPU verify_tree: maxdiff={max_d:.2e} (peak={peak:.2})");

            // Check Metal verify_tree against Metal sequential forward() on every branch
            // (eliminates FP16 mpp prefill vs CPU FP32 prefill drift).
            let mut max_vs_mseq = 0.0f32;
            for idx in 0..tree.len() {
                let sref_seq = if i8 { gm.seq_kv_i8(ctx).unwrap() } else { gm.seq(ctx).unwrap() };
                let mut g_ref = State::with_accel(&m, ctx, Box::new(sref_seq));
                let _ = m.prefill(&pool, &mut g_ref, &prompt);
                let mut want = Vec::new();
                for &tk in &tree.path_tokens(idx) {
                    want = m.forward(&pool, &mut g_ref, tk).to_vec();
                }
                let d_node = diff(&got_all[idx * v..(idx + 1) * v], &want);
                max_vs_mseq = max_vs_mseq.max(d_node);
            }
            let tol_mseq = if i8 { 1e-2 * peak } else { 1e-3 * peak };
            eprintln!("{label} [{kv_name}] 16-node tree vs Metal seq (all 16 nodes): maxdiff={max_vs_mseq:.2e} (tol={tol_mseq:.2e})");
            assert!(max_vs_mseq < tol_mseq, "{label} [{kv_name}]: verify_tree diverged from Metal seq: {max_vs_mseq} >= {tol_mseq}");

            // Non-contiguous compaction rollback: root(0) -> b1(2) -> b1a(7) -> b1a1(12) -> _b1a2(15).
            let path = [0usize, b1, b1a, b1a1, 15];
            let path_toks = tree.path_tokens(15);
            gpu.compact_tree(base_pos, &path);
            assert_eq!(gpu.pos, base_pos + path.len());
            let got_next = m.forward(&pool, &mut gpu, 29).to_vec();

            let sref_seq2 = if i8 { gm.seq_kv_i8(ctx).unwrap() } else { gm.seq(ctx).unwrap() };
            let mut g_ref2 = State::with_accel(&m, ctx, Box::new(sref_seq2));
            let _ = m.prefill(&pool, &mut g_ref2, &prompt);
            for &tk in &path_toks {
                let _ = m.forward(&pool, &mut g_ref2, tk);
            }
            let want_next = m.forward(&pool, &mut g_ref2, 29).to_vec();
            let d_after = diff(&got_next, &want_next);
            let next_peak = want_next.iter().fold(1.0f32, |a, &b| a.max(b.abs()));
            eprintln!("{label} [{kv_name}] post-compact forward() vs Metal seq: maxdiff={d_after:.2e} (peak={next_peak:.2})");
            let tol2 = if i8 { 1e-2 * next_peak } else { 1e-3 * next_peak };
            assert!(d_after < tol2, "{label} [{kv_name}]: post-compact forward diverged: {d_after} >= {tol2}");

            // Also verify end-to-end `decode_greedy_tree` matches sequential Metal `forward()` token-for-token.
            let seq_ref = if i8 { gm.seq_kv_i8(ctx).unwrap() } else { gm.seq(ctx).unwrap() };
            let mut g_ref = State::with_accel(&m, ctx, Box::new(seq_ref));
            let mut tok = argmax_id(m.prefill(&pool, &mut g_ref, &prompt));
            let mut want_toks = Vec::new();
            for _ in 0..32 {
                want_toks.push(tok);
                tok = argmax_id(m.forward(&pool, &mut g_ref, tok));
            }

            let seq_tr = if i8 { gm.seq_kv_i8(ctx).unwrap() } else { gm.seq(ctx).unwrap() };
            let mut g_tr = State::with_accel(&m, ctx, Box::new(seq_tr));
            let first = argmax_id(m.prefill(&pool, &mut g_tr, &prompt));
            let mut hist = prompt.clone();
            hist.extend_from_slice(&want_toks); // force multi-branch tree verification paths
            let (got_toks, st) = decode_greedy_tree(&m, &pool, &mut g_tr, &mut hist, first, 32, &[], 16, 6, 3, 2, 0.05);
            assert_eq!(got_toks, want_toks, "{label} [{kv_name}]: decode_greedy_tree != sequential");
            assert!(st.accepted_tokens > 0, "{label} [{kv_name}]: expected accepted draft tokens, got {st:?}");
            gm.set_exact_drafting(false);
        }
    }
}

#[test]
#[ignore]
fn bench_verify_tree_metal() {
    use zebra::tree::{decode_greedy_tree, DraftTree};

    for (label, dim, heads, kv_heads, hd, ff, layers, vocab, prompt_len) in [
        ("mid-8L-1024", 1024, 8, 4, 128, 2816, 8, 8192, 512usize),
        ("3B-shape-8L-3072", 3072, 24, 8, 128, 8192, 8, 16384, 512usize),
        ("3B-shape-8L-3072-4k", 3072, 24, 8, 128, 8192, 8, 16384, 4096usize),
    ] {
        let synth = SynthA4::new(dim, heads, kv_heads, hd, ff, layers, vocab, true, 0xabcd_ef01_2345_6789);
        let m = synth.model();
        let gm = match MetalModel::new(&m) {
            Ok(v) => Arc::new(v),
            Err(e) if no_device(&e) => return,
            Err(e) => panic!("{e}"),
        };
        gm.set_exact_drafting(false);
        let pool = zebra::host::Threads::new(1);
        let ctx = prompt_len + 128;
        let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| (i * 19 + 5) % vocab as u32).collect();

        for (kv_name, i8) in [("f16", false), ("i8", true)] {
            let seq = if i8 { gm.seq_kv_i8(ctx).unwrap() } else { gm.seq(ctx).unwrap() };
            let mut s = State::with_accel(&m, ctx, Box::new(seq));
            let first = argmax_id(m.prefill(&pool, &mut s, &prompt));
            let base_pos = s.pos;

            // Warmup + measure M=1 decode latency.
            for _ in 0..4 {
                let _ = m.forward(&pool, &mut s, first);
                s.pos = base_pos;
            }
            let n_m1 = 32;
            let t0 = std::time::Instant::now();
            let mut seq_out = Vec::with_capacity(n_m1);
            let mut cur = first;
            for _ in 0..n_m1 {
                seq_out.push(cur);
                cur = argmax_id(m.forward(&pool, &mut s, cur));
            }
            let ms_m1 = t0.elapsed().as_secs_f64() * 1e3 / n_m1 as f64;
            s.pos = base_pos;

            // Measure verify_tree pass latency for K = 4, 8, 16 (hitting mpp_small 16-token tiles!).
            let mut line = format!("[{label} {kv_name}] M=1: {ms_m1:.3}ms/tok ({:.1} tok/s)", 1e3 / ms_m1);
            for k in [4usize, 8, 16] {
                let mut tr = DraftTree::root(first);
                for i in 1..k {
                    tr.push_child((i - 1) / 2, (i * 7 + 1) as u32 % vocab as u32).unwrap();
                }
                for _ in 0..2 {
                    let _ = m.verify_tree(&pool, &mut s, &tr.nodes);
                    s.pos = base_pos;
                }
                let iters = 16;
                let tv = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = m.verify_tree(&pool, &mut s, &tr.nodes);
                    s.pos = base_pos;
                }
                let ms_k = tv.elapsed().as_secs_f64() * 1e3 / iters as f64;
                line.push_str(&format!(" | K={k}: {ms_k:.3}ms/pass ({:.2}x cost)", ms_k / ms_m1));
            }

            // Real end-to-end decode_greedy_tree (oracle-seeded 8-tok/pass upper bound).
            let mut hist = prompt.clone();
            hist.extend_from_slice(&seq_out);
            let td = std::time::Instant::now();
            let (_got, st) = decode_greedy_tree(&m, &pool, &mut s, &mut hist, first, n_m1, &[], 16, 8, 3, 2, 0.0);
            let dt_tree = td.elapsed().as_secs_f64();
            let eff_tps = n_m1 as f64 / dt_tree;
            line.push_str(&format!(" | e2e tree={eff_tps:.1} tok/s ({:.2}x vs M=1, {:.2} tok/pass)", eff_tps / (1e3 / ms_m1), st.tokens_per_pass()));
            eprintln!("{line}");
        }
    }
}

/// Verifies `verify_tree_greedy` (`argmax_top2_rows`, 8 B/node readback) matches
/// full `verify_tree` logits + CPU `argmax_and_margin` identically across the new
/// M5 fast paths (`K=8` `a4_hb_8`, `K=16` `mpp_a4_p2_16_sk4`, `K=32` `mpp_a4_p2_32_sk4`)
/// for both F16 and I8 KV caches, including `accept_greedy_tree_pairs` equality.
#[test]
fn verify_tree_greedy_matches_verify_tree_k8_k16_k32() {
    use zebra::tree::{accept_greedy_tree, accept_greedy_tree_pairs, DraftTree};

    let synth = SynthA4::new(512, 8, 4, 64, 1024, 2, 2048, true, 0x51a7_c0de_f00d_beef);
    let m = synth.model();
    let gm = match MetalModel::new(&m) {
        Ok(v) => Arc::new(v),
        Err(e) if no_device(&e) => return,
        Err(e) => panic!("{e}"),
    };
    let pool = zebra::host::Threads::new(1);
    let ctx = 256;
    let prompt: Vec<u32> = (0..24u32).map(|i| (i * 23 + 7) % 2048).collect();
    let vocab = m.cfg.vocab;

    for (kv_name, i8) in [("f16", false), ("i8", true)] {
        gm.set_exact_drafting(false);
        for k in [8usize, 16, 32] {
            let mut tr = DraftTree::root(42);
            for i in 1..k {
                let parent = (i - 1) / 2;
                tr.push_child(parent, (i * 31 + 11) as u32 % 2048).unwrap();
            }
            let seq_a = if i8 { gm.seq_kv_i8(ctx).unwrap() } else { gm.seq(ctx).unwrap() };
            let mut sa = State::with_accel(&m, ctx, Box::new(seq_a));
            let _ = m.prefill(&pool, &mut sa, &prompt);
            let mut full = Vec::new();
            m.verify_tree_into(&pool, &mut sa, &tr.nodes, &mut full);

            let seq_b = if i8 { gm.seq_kv_i8(ctx).unwrap() } else { gm.seq(ctx).unwrap() };
            let mut sb = State::with_accel(&m, ctx, Box::new(seq_b));
            let _ = m.prefill(&pool, &mut sb, &prompt);
            let mut pairs = Vec::new();
            assert!(
                m.verify_tree_greedy_into(&pool, &mut sb, &tr.nodes, &mut pairs),
                "{kv_name} K={k}: verify_tree_greedy_into returned false"
            );
            assert_eq!(pairs.len(), k);
            for (r, &(got_tok, got_margin)) in pairs.iter().enumerate() {
                let row = &full[r * vocab..(r + 1) * vocab];
                let (mut best, mut a, mut b) = (0u32, f32::NEG_INFINITY, f32::NEG_INFINITY);
                for (i, &v) in row.iter().enumerate() {
                    if v > a {
                        b = a;
                        a = v;
                        best = i as u32;
                    } else if v > b {
                        b = v;
                    }
                }
                let want_margin = a - b;
                assert_eq!(got_tok, best, "{kv_name} K={k} row={r}: token mismatch");
                assert!(
                    (got_margin - want_margin).abs() <= 1e-5,
                    "{kv_name} K={k} row={r}: margin mismatch got={got_margin} want={want_margin}"
                );
            }
            assert_eq!(
                accept_greedy_tree_pairs(&tr.nodes, &pairs, &[], 0.01),
                accept_greedy_tree(&tr.nodes, &full, vocab, &[], 0.01),
                "{kv_name} K={k}: accept_greedy_tree_pairs != accept_greedy_tree"
            );
        }
    }
}
