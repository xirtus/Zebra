// SPDX-License-Identifier: GPL-3.0-only
//! `zebra import`: a tiny MLX-style folder becomes a GGUF whose weights are the same
//! numbers (scale * q + bias), which loads and runs.

use zebra::f16::{f16_to_f32, f32_to_f16};
use zebra::gguf::Gguf;
use zebra::model::{Model, State};
use zebra::quant::{self, GgmlType};
use zebra::tokenizer::Tokenizer;

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

struct St {
    head: Vec<String>,
    data: Vec<u8>,
}

impl St {
    fn add(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: Vec<u8>) {
        let a = self.data.len();
        self.data.extend_from_slice(&bytes);
        let shape: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        self.head.push(format!("\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{a},{}]}}", shape.join(","), self.data.len()));
    }
    fn halves(seed: &mut u64, n: usize, lo: f32, hi: f32) -> Vec<u8> {
        (0..n).flat_map(|_| f32_to_f16(lo + (rng(seed) % 1000) as f32 / 1000.0 * (hi - lo)).to_le_bytes()).collect()
    }
    /// A 4-bit matrix the way MLX stores it; returns the words, scales and biases too.
    fn quantised(&mut self, seed: &mut u64, name: &str, rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let w: Vec<u8> = (0..rows * cols / 2).map(|_| rng(seed) as u8).collect();
        let s = St::halves(seed, rows * cols / 64, 0.002, 0.02);
        let b = St::halves(seed, rows * cols / 64, -0.15, -0.01);
        self.add(&format!("{name}.weight"), "U32", &[rows, cols / 8], w.clone());
        self.add(&format!("{name}.scales"), "F16", &[rows, cols / 64], s.clone());
        self.add(&format!("{name}.biases"), "F16", &[rows, cols / 64], b.clone());
        (w, s, b)
    }
}

#[test]
fn mlx_folder_becomes_a_running_gguf() {
    let dir = std::env::temp_dir().join(format!("zebra-import-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (dim, ff, heads, vocab) = (64usize, 128usize, 2usize, 24usize);
    let mut seed = 0x51ed_2705_1234_9876u64;
    let mut st = St { head: vec!["\"__metadata__\":{\"format\":\"mlx\"}".into()], data: Vec::new() };
    st.quantised(&mut seed, "model.embed_tokens", vocab, dim);
    st.add("model.norm.weight", "F16", &[dim], St::halves(&mut seed, dim, 0.8, 1.2));
    let l = "model.layers.0";
    st.add(&format!("{l}.input_layernorm.weight"), "F16", &[dim], St::halves(&mut seed, dim, 0.8, 1.2));
    st.add(&format!("{l}.post_attention_layernorm.weight"), "F16", &[dim], St::halves(&mut seed, dim, 0.8, 1.2));
    let (qw, qs, qb) = st.quantised(&mut seed, &format!("{l}.self_attn.q_proj"), dim, dim);
    st.quantised(&mut seed, &format!("{l}.self_attn.k_proj"), dim / 2, dim);
    st.quantised(&mut seed, &format!("{l}.self_attn.v_proj"), dim / 2, dim);
    st.quantised(&mut seed, &format!("{l}.self_attn.o_proj"), dim, dim);
    st.quantised(&mut seed, &format!("{l}.mlp.gate_proj"), ff, dim);
    st.quantised(&mut seed, &format!("{l}.mlp.up_proj"), ff, dim);
    st.quantised(&mut seed, &format!("{l}.mlp.down_proj"), dim, ff);
    let head = format!("{{{}}}", st.head.join(","));
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(head.as_bytes());
    file.extend_from_slice(&st.data);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    std::fs::write(
        dir.join("config.json"),
        format!("{{\"model_type\":\"llama\",\"hidden_size\":{dim},\"intermediate_size\":{ff},\"num_hidden_layers\":1,\"num_attention_heads\":{heads},\"num_key_value_heads\":1,\"max_position_embeddings\":64,\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0,\"bos_token_id\":22,\"eos_token_id\":[23,21],\"quantization\":{{\"group_size\":64,\"bits\":4}}}}"),
    )
    .unwrap();
    // 20 single letters, one merged pair, and two special tokens.
    let letters: Vec<String> = (0..20).map(|i| format!("\"{}\":{i}", (b'a' + i as u8) as char)).collect();
    std::fs::write(
        dir.join("tokenizer.json"),
        format!("{{\"added_tokens\":[{{\"id\":22,\"content\":\"<|begin_of_text|>\",\"special\":true}},{{\"id\":23,\"content\":\"<|eot_id|>\",\"special\":true}}],\"model\":{{\"type\":\"BPE\",\"vocab\":{{{},\"ab\":20,\"abc\":21}},\"merges\":[\"a b\",[\"ab\",\"c\"]]}}}}", letters.join(",")),
    )
    .unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), "{\"chat_template\":\"{{ messages }}\"}").unwrap();

    let out = dir.join("out.gguf");
    zebra_cli::import::import(&dir.to_string_lossy(), &out.to_string_lossy()).unwrap();
    let bytes = std::fs::read(&out).unwrap();
    let g = Gguf::parse(&bytes).unwrap();
    assert_eq!(g.get("tokenizer.chat_template").and_then(|v| v.as_str()), Some("{{ messages }}"));

    // The q matrix holds scale * q + bias, row by row.
    let t = g.tensor("blk.0.attn_q.weight").unwrap();
    assert_eq!(t.ty, GgmlType::A4_64);
    let data = g.data(t);
    let mut row = vec![0f32; dim];
    for r in [0usize, 17, 63] {
        quant::dequant_row(GgmlType::A4_64, &data[r * 36..(r + 1) * 36], &mut row);
        let s = f16_to_f32(u16::from_le_bytes([qs[r * 2], qs[r * 2 + 1]]));
        let b = f16_to_f32(u16::from_le_bytes([qb[r * 2], qb[r * 2 + 1]]));
        for c in 0..dim {
            // MLX: weight c of a row is bits 4c.. of its little-endian words.
            let q = (qw[r * 32 + c / 2] >> (4 * (c & 1))) & 0xf;
            assert_eq!(row[c], s * q as f32 + b, "row {r} col {c}");
        }
    }

    let m = Model::load(&g).unwrap();
    assert_eq!((m.cfg.dim, m.cfg.heads, m.cfg.kv_heads, m.cfg.ff, m.cfg.vocab), (dim, heads, 1, ff, vocab));
    assert_eq!(m.cfg.rope, zebra::ops::RopeKind::Neox);
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("abcab", false);
    assert_eq!(ids, vec![21, 20]);
    let pool = zebra::host::Threads::new(1);
    let mut s = State::new(&m, 8);
    let logits = m.prefill(&pool, &mut s, &[22, 21, 20]).to_vec();
    assert!(logits.iter().all(|v| v.is_finite()) && logits.iter().any(|v| *v != 0.0));
    // Batched and token-by-token agree on the new weight type (float reference mode).
    zebra::cpu::set_exact(true);
    let mut a = State::new(&m, 8);
    let mut one = Vec::new();
    for t in [22u32, 21, 20] {
        one = m.forward(&pool, &mut a, t).to_vec();
    }
    let mut b = State::new(&m, 8);
    let many = m.prefill(&pool, &mut b, &[22, 21, 20]).to_vec();
    let d = one.iter().zip(&many).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(d < 1e-3, "batched differs by {d}");
    std::fs::remove_dir_all(&dir).ok();
}
