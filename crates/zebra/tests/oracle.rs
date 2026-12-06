// SPDX-License-Identifier: GPL-3.0-only
//! Zebra against an independent oracle: gguf-py's dequantisers and a numpy forward
//! pass (scripts/make_fixtures.py writes the fixtures). Without fixtures the
//! tests skip, unless ZEBRA_FIXTURES_REQUIRED=1 (CI) makes that a failure.

use zebra::gguf::Gguf;
use zebra::model::{Model, State};
use zebra::ops::Serial;
use zebra::quant::{self, Act, GgmlType};
use zebra::tokenizer::Tokenizer;

/// `cpu::set_exact` is process-wide, so tests that depend on it take turns.
static MODE: std::sync::Mutex<()> = std::sync::Mutex::new(());

const TOKENS: [u32; 8] = [1, 300, 301, 7, 42, 299, 3, 260];

fn fixture(name: &str) -> Option<Vec<u8>> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    match std::fs::read(&p) {
        Ok(b) => Some(b),
        Err(_) if std::env::var("ZEBRA_FIXTURES_REQUIRED").as_deref() == Ok("1") => {
            panic!("{} missing: run scripts/make_fixtures.py", p.display())
        }
        Err(_) => {
            eprintln!("skipping: {} missing (run scripts/make_fixtures.py)", p.display());
            None
        }
    }
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn dequant_matches_gguf_py() {
    let Some(bytes) = fixture("quants.gguf") else { return };
    let g = Gguf::parse(&bytes).unwrap();
    let mut checked = 0;
    for t in g.tensors.iter().filter(|t| !t.name.ends_with(".expect")) {
        let e = g.tensor(&format!("{}.expect", t.name)).unwrap();
        let want = f32s(g.data(e));
        let cols = t.dims[0] as usize;
        let mut got = vec![0f32; want.len()];
        let rb = t.ty.row_bytes(cols);
        for r in 0..t.dims[1] as usize {
            quant::dequant_row(t.ty, &g.data(t)[r * rb..(r + 1) * rb], &mut got[r * cols..(r + 1) * cols]);
        }
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!(a == b || (a - b).abs() <= 1e-6 * b.abs().max(1e-3), "{} [{i}]: zebra {a} gguf-py {b}", t.name);
        }
        checked += 1;
    }
    assert_eq!(checked, 14);
}

/// Every SIMD dot product equals the scalar reference, and both track the f32 dot of
/// the dequantised row within activation-quantisation error.
#[test]
fn dot_products_agree() {
    let _g = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(bytes) = fixture("quants.gguf") else { return };
    let g = Gguf::parse(&bytes).unwrap();
    let mut seed = 7u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    };
    let x: Vec<f32> = (0..512).map(|_| rnd()).collect();
    for t in g.tensors.iter().filter(|t| !t.name.ends_with(".expect")) {
        let rb = t.ty.row_bytes(512);
        let deq = f32s(g.data(g.tensor(&format!("{}.expect", t.name)).unwrap()));
        let mut a = Act::new(512);
        a.set(&x);
        a.prepare(t.ty.act());
        for r in 0..4 {
            let row = &g.data(t)[r * rb..(r + 1) * rb];
            let exact: f32 = deq[r * 512..(r + 1) * 512].iter().zip(&x).map(|(w, x)| w * x).sum();
            let scale: f32 = deq[r * 512..(r + 1) * 512].iter().zip(&x).map(|(w, x)| (w * x).abs()).sum();
            let reference = quant::vec_dot_ref(t.ty, row, &a);
            let fast = quant::vec_dot(t.ty, row, &a);
            assert!((fast - reference).abs() <= 1e-5 * scale.max(1e-6), "{} row {r}: simd {fast} scalar {reference}", t.name);
            // The AVX2 path too, where AVX-512 would otherwise be picked.
            zebra::cpu::no_avx512(true);
            let avx2 = quant::vec_dot(t.ty, row, &a);
            zebra::cpu::no_avx512(false);
            assert!((avx2 - reference).abs() <= 1e-5 * scale.max(1e-6), "{} row {r}: avx2 {avx2} scalar {reference}", t.name);
            // Batched (prefill): four different activations against the same row.
            let xs: Vec<Vec<f32>> = (0..4).map(|k| x.iter().enumerate().map(|(i, v)| if (i + k) % 3 == 0 { -v } else { v * (1.0 + k as f32) }).collect()).collect();
            let mut acts: Vec<Act> = xs.iter().map(|_| Act::new(512)).collect();
            for (a, x) in acts.iter_mut().zip(&xs) {
                a.set(x);
                a.prepare(t.ty.act());
            }
            let four = quant::vec_dot4(t.ty, row, [&acts[0], &acts[1], &acts[2], &acts[3]]);
            // Two rows at once (prefill tiles): this row and the next one round.
            let r2 = (r + 1) % 4;
            let row2 = &g.data(t)[r2 * rb..(r2 + 1) * rb];
            let tile = quant::tile_2x4(t.ty, [row, row2], [&acts[0], &acts[1], &acts[2], &acts[3]]);
            for k in 0..4 {
                for (dr, rw, rr) in [(0, row, r), (1, row2, r2)] {
                    let one = quant::vec_dot_ref(t.ty, rw, &acts[k]);
                    let sc: f32 = deq[rr * 512..(rr + 1) * 512].iter().zip(&xs[k]).map(|(w, x)| (w * x).abs()).sum();
                    assert!((tile[dr][k] - one).abs() <= 1e-5 * sc.max(1e-6), "{} rows {r},{r2} act {k}: tile {} scalar {one}", t.name, tile[dr][k]);
                }
            }
            for k in 0..4 {
                let one = quant::vec_dot_ref(t.ty, row, &acts[k]);
                let sc: f32 = deq[r * 512..(r + 1) * 512].iter().zip(&xs[k]).map(|(w, x)| (w * x).abs()).sum();
                assert!((four[k] - one).abs() <= 1e-5 * sc.max(1e-6), "{} row {r} act {k}: batched {} scalar {one}", t.name, four[k]);
            }
            let tol = if t.ty.act() == quant::ActKind::F32 { 1e-5 } else { 2e-2 };
            assert!((reference - exact).abs() <= tol * scale, "{} row {r}: q8 {reference} exact {exact} (scale {scale})", t.name);
        }
    }
    let _ = GgmlType::Q4_0;
}

fn run_model(name: &str) {
    let _g = MODE.lock().unwrap_or_else(|e| e.into_inner());
    // Exact mode first: the forward pass itself must match numpy closely.
    run_model_mode(name, true);
    run_model_mode(name, false);
}

fn run_model_mode(name: &str, exact: bool) {
    zebra::cpu::set_exact(exact);
    let Some(bytes) = fixture(&format!("{name}.gguf")) else { return };
    let want = f32s(&fixture(&format!("{name}{}.logits", if exact { "" } else { ".q8" })).unwrap());
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let vocab = m.cfg.vocab;
    for (pool_name, pool) in [("serial", &Serial as &dyn zebra::ops::Pool), ("threads", &zebra::host::Threads::new(4))] {
        let mut s = State::new(&m, 16);
        for (p, &tok) in TOKENS.iter().enumerate() {
            let got = m.forward(pool, &mut s, tok).to_vec();
            let w = &want[p * vocab..(p + 1) * vocab];
            let max_err = got.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let std = (w.iter().map(|v| v * v).sum::<f32>() / vocab as f32).sqrt();
            let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            eprintln!("{name} exact={exact} {pool_name} pos {p}: max |err| {max_err:.4} (logit rms {std:.3}) argmax {} vs {}", argmax(&got), argmax(w));
            // Q8 activations: a last-bit difference before a quantisation (f32 sums
            // in another order than numpy's) can flip one rounding, which on these
            // random weights moves logits by a few hundredths. Exact mode stays tight.
            let tol = if exact { 1e-3 } else { 0.05 };
            assert!(max_err < tol, "{name} exact={exact} pos {p}: logits off by {max_err}");
        }
    }
}

/// A prompt run through `prefill` in one go leaves the same logits and KV cache as
/// token-by-token `forward`, so decoding continues identically. Checked in exact
/// mode (f32 activations): with Q8 activations a last-bit difference in attention
/// (prompt attention sums in another order) can flip one activation's rounding,
/// which on these random weights moves logits by a few hundredths.
fn prefill_matches_forward(name: &str) {
    let _g = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(bytes) = fixture(&format!("{name}.gguf")) else { return };
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let pool = zebra::host::Threads::new(3);
    for (exact, tol) in [(true, 1e-4f32), (false, 0.1)] {
        zebra::cpu::set_exact(exact);
        let mut a = State::new(&m, 16);
        for &t in &TOKENS[..7] {
            m.forward(&pool, &mut a, t);
        }
        let mut b = State::new(&m, 16);
        let pre = m.prefill(&pool, &mut b, &TOKENS[..7]).to_vec();
        let diff = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
        assert!(diff(&a.logits, &pre) < tol, "{name} exact={exact}: prefill logits differ by {}", diff(&a.logits, &pre));
        let la = m.forward(&pool, &mut a, TOKENS[7]).to_vec();
        let lb = m.forward(&pool, &mut b, TOKENS[7]).to_vec();
        assert!(diff(&la, &lb) < tol, "{name} exact={exact}: decode after prefill differs by {}", diff(&la, &lb));
    }
    zebra::cpu::set_exact(false);
}

#[test]
fn prefill_llama() {
    prefill_matches_forward("tiny-llama");
}

#[test]
fn prefill_moe() {
    prefill_matches_forward("tiny-moe");
}

/// MoE prompt passes grouped by expert (each expert's weights read once per layer
/// for all the tokens that picked it) give what the token-by-token path gives:
/// same experts picked, same logits for every token, same cache for decoding on.
#[test]
fn moe_grouped_prefill_matches_per_token() {
    for name in ["tiny-moe", "tiny-granite", "tiny-moe-k"] {
        moe_grouped_matches(name);
    }
}

fn moe_grouped_matches(name: &str) {
    let _g = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(bytes) = fixture(&format!("{name}.gguf")) else { return };
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let vocab = m.cfg.vocab as u32;
    let mut r = 0x9e37_79b9u32;
    let toks: Vec<u32> = (0..160)
        .map(|_| {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            r % vocab
        })
        .collect();
    for (pool_name, pool) in [("serial", &Serial as &dyn zebra::ops::Pool), ("threads", &zebra::host::Threads::new(3))] {
        for (exact, tol) in [(true, 1e-4f32), (false, 0.05)] {
            zebra::cpu::set_exact(exact);
            // With Q8 activations the SME prefill (f32 outer products, taken for 8+
            // tokens) is another arithmetic than the one-token Q8 dot products, which
            // on these random weights moves logits by tenths (as for dense prefill):
            // compare the grouped path on the Q8 tiles, whose sums are the same.
            zebra::cpu::no_sme(!exact);
            let run = |per_token: bool| {
                zebra::cpu::set_moe_per_token(per_token);
                let mut st = State::new(&m, 192);
                // Two passes, so the second one attends to a cache the first wrote.
                let (a, b) = toks.split_at(100);
                let mut all = m.verify(pool, &mut st, a);
                all.extend(m.verify(pool, &mut st, b));
                let next = m.forward(pool, &mut st, 5).to_vec();
                zebra::cpu::set_moe_per_token(false);
                (all, next, st.expert_hits.clone())
            };
            let (all_a, next_a, hits_a) = run(true);
            let (all_b, next_b, hits_b) = run(false);
            assert_eq!(hits_a, hits_b, "{name} {pool_name} exact={exact}: experts picked differ");
            let diff = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
            let (da, dn) = (diff(&all_a, &all_b), diff(&next_a, &next_b));
            eprintln!("{name} grouped vs per-token, {pool_name} exact={exact}: prompt logits {da:.2e}, next {dn:.2e}");
            assert!(da < tol && dn < tol, "{name} {pool_name} exact={exact}: grouped MoE prefill differs by {da} / {dn}");
        }
    }
    zebra::cpu::no_sme(false);
    zebra::cpu::set_exact(false);
}

#[test]
fn tiny_llama_matches_numpy() {
    run_model("tiny-llama");
}

#[test]
fn tiny_moe_matches_numpy() {
    run_model("tiny-moe");
}

#[test]
fn tiny_granite_matches_numpy() {
    run_model("tiny-granite");
}

#[test]
fn tiny_moe_k_matches_numpy() {
    run_model("tiny-moe-k");
}

#[test]
fn prefill_granite() {
    prefill_matches_forward("tiny-granite");
}

#[test]
fn prefill_qwen() {
    prefill_matches_forward("tiny-qwen");
}

#[test]
fn tiny_qwen_matches_numpy() {
    run_model("tiny-qwen");
}

#[test]
fn spm_tokenizer() {
    let Some(bytes) = fixture("tiny-llama.gguf") else { return };
    let g = Gguf::parse(&bytes).unwrap();
    let t = Tokenizer::from_gguf(&g).unwrap();
    let ids = t.encode("hello world zebra", true);
    let names: Vec<&str> = ids.iter().map(|&i| t.tokens[i as usize]).collect();
    assert_eq!(names, ["<s>", "\u{2581}hello", "\u{2581}world", "\u{2581}zebra"]);
    let ids = t.encode("hé", false);
    let names: Vec<&str> = ids.iter().map(|&i| t.tokens[i as usize]).collect();
    assert_eq!(names, ["\u{2581}h", "<0xC3>", "<0xA9>"]);
    assert_eq!(t.decode(&t.encode("hello wé<extra301>zebra", true)), " hello wé<extra301>zebra");
    assert_eq!(t.encode("a<extra301>b", false).iter().filter(|&&i| i == 301).count(), 1);
}

/// Packed weights (batched prompt reading) give the same dot products as the file
/// layout, for every token count the kernels specialise on and a partial panel.
#[test]
fn packed_matmat_agrees() {
    let _g = MODE.lock().unwrap_or_else(|e| e.into_inner());
    zebra::cpu::set_exact(false);
    let Some(bytes) = fixture("quants.gguf") else { return };
    let g = Gguf::parse(&bytes).unwrap();
    let mut seed = 11u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    };
    let mut tested = 0;
    for t in g.tensors.iter().filter(|t| !t.name.ends_with(".expect")) {
        let rows = 4;
        let Some(pk) = zebra::pack::pack(t.ty, g.data(t), rows, 512) else { continue };
        tested += 1;
        let mat = zebra::ops::Mat { ty: t.ty, cols: 512, rows, data: g.data(t), pack: Some(std::sync::Arc::new(pk)) };
        for n in [1usize, 3, 8, 11] {
            let xs: Vec<Vec<f32>> = (0..n).map(|_| (0..512).map(|_| rnd()).collect()).collect();
            let mut acts: Vec<Act> = xs.iter().map(|x| {
                let mut a = Act::new(512);
                a.set(x);
                a
            }).collect();
            let mut out = vec![0f32; n * rows];
            zebra::ops::matmat(&Serial, &mat, &mut acts, &mut out, rows);
            if n == 1 {
                // One token (generation) reads the packed copy too.
                let mut one = vec![0f32; rows];
                zebra::ops::matvec(&Serial, &mat, &mut acts[0], &mut one);
                for r in 0..rows {
                    assert!((one[r] - out[r]).abs() <= 1e-4 * out[r].abs().max(1.0), "{} matvec row {r}: {} vs matmat {}", t.name, one[r], out[r]);
                }
            }
            for k in 0..n {
                for r in 0..rows {
                    let row = &mat.data[r * t.ty.row_bytes(512)..(r + 1) * t.ty.row_bytes(512)];
                    let want = quant::vec_dot_ref(t.ty, row, &acts[k]);
                    let got = out[k * rows + r];
                    assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "{} n {n} act {k} row {r}: packed {got} file layout {want}", t.name);
                }
            }
        }
    }
    if zebra::pack::supported(GgmlType::Q4_K) {
        assert!(tested >= 2, "Q4_K and Q6_K fixtures packed");
    }
    // Exact mode ignores the packed copy: dequantised weights against f32 activations.
    zebra::cpu::set_exact(true);
    for t in g.tensors.iter().filter(|t| !t.name.ends_with(".expect")) {
        let Some(pk) = zebra::pack::pack(t.ty, g.data(t), 4, 512) else { continue };
        let mat = zebra::ops::Mat { ty: t.ty, cols: 512, rows: 4, data: g.data(t), pack: Some(std::sync::Arc::new(pk)) };
        let x: Vec<f32> = (0..512).map(|_| rnd()).collect();
        let mut acts = vec![Act::new(512), Act::new(512)];
        acts.iter_mut().for_each(|a| a.set(&x));
        let mut out = vec![0f32; 8];
        zebra::ops::matmat(&Serial, &mat, &mut acts, &mut out, 4);
        for r in 0..4 {
            let want = quant::dot_dequant(t.ty, &mat.data[r * t.ty.row_bytes(512)..(r + 1) * t.ty.row_bytes(512)], &x);
            assert_eq!(out[r], want, "{} exact mode row {r}", t.name);
        }
    }
    zebra::cpu::set_exact(false);
}

/// The SIMD Q8_K quantiser gives exactly the scalar one's bytes, sums and scales.
#[test]
fn q8_k_quantiser_matches_scalar() {
    let _g = MODE.lock().unwrap_or_else(|e| e.into_inner());
    let mut seed = 5u64;
    let mut x: Vec<f32> = (0..2048)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 6.0 - 3.0
        })
        .collect();
    // A zero block, a tie between +m and -m, and exact halves.
    x[256..512].fill(0.0);
    x[600] = 9.0;
    x[700] = -9.0;
    for (i, v) in x[1024..1280].iter_mut().enumerate() {
        *v = (i as f32 - 128.0) * 0.5;
    }
    let mut fast = quant::Q8::default();
    let mut slow = quant::Q8::default();
    zebra::cpu::set_exact(false);
    quant::quantize_q8_k(&x, &mut fast);
    zebra::cpu::set_exact(true);
    quant::quantize_q8_k(&x, &mut slow);
    zebra::cpu::set_exact(false);
    assert_eq!(fast.qs, slow.qs);
    assert_eq!(fast.sums, slow.sums);
    assert_eq!(fast.d, slow.d);
}
