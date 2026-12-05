// SPDX-License-Identifier: GPL-3.0-only
//! `zebra import` on mixed-bit MLX folders (what Fnords writes), against mlx_lm.
//!
//! `scripts/make_mlx_fixtures.py` makes tiny Qwen 3 folders in which every matrix
//! has its own width (2, 3, 4, 5, 6 or 8 bits in groups of 32, 64 or 128; float,
//! bfloat16 or half scales; some layers left in float), and records what mlx_lm
//! generates from them greedily. Imported, Zebra must tokenize the prompts the same
//! way and generate the same tokens and the same text. Without the fixtures the
//! test skips, unless ZEBRA_MLX_FIXTURES_REQUIRED=1 (CI) makes that a failure.

use zebra::gguf::Gguf;
use zebra::json::Json;
use zebra::model::{Model, State};
use zebra::quant::GgmlType;
use zebra::sampler::Sampler;
use zebra::tokenizer::Tokenizer;

fn fixture(name: &str) -> Option<std::path::PathBuf> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mlx").join(name);
    if dir.join("expected.json").exists() {
        return Some(dir);
    }
    assert!(std::env::var("ZEBRA_MLX_FIXTURES_REQUIRED").as_deref() != Ok("1"), "{} missing: run scripts/make_mlx_fixtures.py", dir.display());
    eprintln!("skipping: {} missing (run scripts/make_mlx_fixtures.py)", dir.display());
    None
}

fn ids(j: &Json) -> Vec<u32> {
    j.arr().unwrap().iter().map(|v| v.num().unwrap() as u32).collect()
}

/// Imports the folder and compares greedy generation with mlx_lm's, prompt by
/// prompt; `logit_tol` bounds the logits after the first prompt (0: not compared).
fn same_as_mlx_lm(name: &str, logit_tol: f32, native_tol: f32) {
    let Some(dir) = fixture(name) else { return };
    let out = std::env::temp_dir().join(format!("zebra-{name}-{}.gguf", std::process::id()));
    zebra_cli::import::import(&dir.to_string_lossy(), &out.to_string_lossy()).unwrap();
    let bytes = std::fs::read(&out).unwrap();
    std::fs::remove_file(&out).ok();
    let g = Gguf::parse(&bytes).unwrap();
    let expected = Json::parse(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();

    // Every matrix arrived at the width mlx_lm gave it, the rest as floats.
    let Some(Json::Obj(widths)) = expected.get("widths") else { panic!("expected.json: no widths") };
    let mut layouts = std::collections::BTreeSet::new();
    for (path, w) in widths {
        let (bits, group) = (w.arr().unwrap()[0].num().unwrap() as u8, w.arr().unwrap()[1].num().unwrap() as u8);
        let to = match path.as_str() {
            "model.embed_tokens" => "token_embd.weight".to_string(),
            "lm_head" => "output.weight".to_string(),
            p => {
                let mut parts = p.split('.').skip(2);
                let (l, m) = (parts.next().unwrap(), parts.last().unwrap());
                let m = match m {
                    "q_proj" => "attn_q",
                    "k_proj" => "attn_k",
                    "v_proj" => "attn_v",
                    "o_proj" => "attn_output",
                    "gate_proj" => "ffn_gate",
                    "up_proj" => "ffn_up",
                    "down_proj" => "ffn_down",
                    other => panic!("{other}"),
                };
                format!("blk.{l}.{m}.weight")
            }
        };
        match g.tensor(&to).unwrap().ty {
            GgmlType::A4_64 => assert_eq!((bits, group), (4, 64), "{to}"),
            GgmlType::Affine(a) => assert_eq!((a.bits, a.group), (bits, group), "{to}"),
            other => panic!("{to}: {other:?}, want {bits} bits in groups of {group}"),
        }
        layouts.insert((bits, group));
    }
    assert!(layouts.len() >= 12, "{name}: only {} layouts", layouts.len());

    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let pool = zebra::host::Threads::new(2);
    let mut worst = 0f32;
    let n = expected.get("new_tokens").unwrap().num().unwrap() as usize;
    for (i, case) in expected.get("cases").unwrap().arr().unwrap().iter().enumerate() {
        let prompt = case.get("prompt").unwrap().str().unwrap();
        let prompt_ids = ids(case.get("prompt_ids").unwrap());
        assert_eq!(tok.encode(prompt, false), prompt_ids, "{name}: tokens of prompt {i}");
        let want = ids(case.get("ids").unwrap());
        // The prompt in one batch, then a token at a time, as `zebra run` does.
        let mut s = State::new(&m, prompt_ids.len() + n);
        let mut logits = m.prefill(&pool, &mut s, &prompt_ids).to_vec();
        if let (Some(l), true) = (case.get("logits"), logit_tol > 0.0) {
            let d = l.arr().unwrap().iter().zip(&logits).map(|(a, b)| (a.num().unwrap() as f32 - b).abs()).fold(0f32, f32::max);
            assert!(d < logit_tol, "{name}: logits differ from mlx_lm's by {d}");
        }
        let after_prompt = logits.clone();
        let mut sampler = Sampler::greedy();
        let mut got = Vec::new();
        for _ in 0..n {
            let t = sampler.sample(&logits, &got);
            got.push(t);
            logits = m.forward(&pool, &mut s, t).to_vec();
        }
        assert_eq!(got, want, "{name}: greedy tokens of prompt {i}");
        assert_eq!(tok.decode(&got), case.get("text").unwrap().str().unwrap(), "{name}: text of prompt {i}");

        // mlx_lm in the folder's own dtype (half or bfloat16 arithmetic): led along
        // its tokens, Zebra picks the same one at every step, or mlx_lm's pick is a
        // near tie with Zebra's (its rounding decided).
        let native = ids(case.get("ids_native").unwrap());
        let mut s = State::new(&m, prompt_ids.len() + n);
        m.prefill(&pool, &mut s, &prompt_ids);
        let mut logits = after_prompt;
        for (step, &t) in native.iter().enumerate() {
            let top = logits.iter().cloned().fold(f32::MIN, f32::max);
            let gap = top - logits[t as usize];
            worst = worst.max(gap);
            assert!(gap <= native_tol, "{name}: prompt {i}, step {step}: mlx_lm picked token {t}, {gap} below Zebra's best");
            logits = m.forward(&pool, &mut s, t).to_vec();
        }
    }
    eprintln!("{name}: mlx_lm's native picks are at most {worst} below Zebra's best");
}

#[test]
fn mixed_bits_with_float_scales() {
    same_as_mlx_lm("qwen3-mixed-f32", 2e-2, 0.0);
}

#[test]
fn mixed_bits_with_bfloat_scales() {
    same_as_mlx_lm("qwen3-mixed-bf16", 2e-2, 0.25);
}

#[test]
fn mixed_bits_with_half_scales() {
    same_as_mlx_lm("qwen3-mixed-f16", 2e-2, 0.05);
}
