// SPDX-License-Identifier: GPL-3.0-only
//! The Metal kernels against the CPU reference, on a Mac with a Metal device (the
//! hosted macOS runners have one). Elsewhere this file is empty.
#![cfg(target_os = "macos")]

use zebra::gguf::Gguf;
use zebra::model::{Model, State};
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
    mat_case_with(None, ty, cols, rows, n, gated)
}

fn mat_case_with(choice: Option<&str>, ty: GgmlType, cols: usize, rows: usize, n: usize, gated: bool) {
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
    let got = match zebra_metal::probe_mat_with(choice, ty, cols, rows, &src, &x, gated.then_some(&gate[..])) {
        Ok(v) => v,
        Err(e) if no_device(&e) => return,
        Err(e) if e.contains("prefill.metal did not compile") && std::env::var("ZEBRA_METAL4_REQUIRED").as_deref() != Ok("1") => {
            eprintln!("skipped: {e}");
            return;
        }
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

/// The staged long-pass kernels of MLX 4-bit products (prefill.metal): edge tiles of
/// tokens, several tiles of rows and tokens, the gated input and adding to y.
#[test]
fn staged_prompt_kernels_match_the_reference() {
    for choice in ["s64", "s128"] {
        for (cols, rows) in [(512, 64), (256, 192), (1024, 128)] {
            for n in [17, 64, 70, 130, 257] {
                mat_case_with(Some(choice), GgmlType::A4_64, cols, rows, n, false);
            }
        }
        mat_case_with(Some(choice), GgmlType::A4_64, 512, 128, 100, true);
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
