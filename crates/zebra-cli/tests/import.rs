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

/// `n` numbers of `bits` bits as MLX packs them: one little-endian bit stream.
fn pack_bits(q: &[u32], bits: usize) -> Vec<u8> {
    let mut out = vec![0u8; q.len() * bits / 8];
    for (i, v) in q.iter().enumerate() {
        for b in 0..bits {
            if v >> b & 1 == 1 {
                out[(i * bits + b) / 8] |= 1 << ((i * bits + b) % 8);
            }
        }
    }
    out
}

/// Every width, group size and scale type MLX writes, a different one per matrix
/// of a Qwen 3 folder (some left in float): each arrives as the same numbers.
#[test]
fn mixed_bit_qwen3_folder_keeps_every_weight() {
    use zebra::quant::Head;
    let dir = std::env::temp_dir().join(format!("zebra-import-mixed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // head_dim is not dim / heads, as in Qwen 3 0.6B.
    let (dim, ff, heads, kv, hd, vocab, layers) = (128usize, 256usize, 4usize, 2usize, 48usize, 24usize, 10usize);
    let mut seed = 0x0f0f_1234_5678_9abcu64;
    let mut st = St { head: vec!["\"__metadata__\":{\"format\":\"mlx\"}".into()], data: Vec::new() };
    let layouts: Vec<(usize, usize, Head)> = [2, 3, 4, 5, 6, 8]
        .iter()
        .flat_map(|&b| [32, 64, 128].into_iter().flat_map(move |g| [Head::F16, Head::BF16, Head::F32].map(|h| (b, g, h))))
        .collect();
    // name in the GGUF -> (rows, cols, layout or float, the weights as f32).
    let mut want: Vec<(String, usize, usize, Option<(usize, usize, Head)>, Vec<f32>)> = Vec::new();
    let mut queue = layouts.clone();
    let mut matrix = |st: &mut St, seed: &mut u64, from: &str, to: &str, rows: usize, cols: usize, float: bool| {
        if float {
            let v: Vec<f32> = (0..rows * cols).map(|_| (rng(seed) % 2000) as f32 / 1000.0 - 1.0).collect();
            st.add(&format!("{from}.weight"), "F32", &[rows, cols], v.iter().flat_map(|x| x.to_le_bytes()).collect());
            want.push((to.into(), rows, cols, None, v));
            return;
        }
        // The next layout not used yet that divides the columns (192, the attention
        // output's, take groups of 32 and 64 only).
        if !queue.iter().any(|l| cols % l.1 == 0) {
            queue.extend(layouts.iter().copied());
        }
        let (bits, group, head) = queue.remove(queue.iter().position(|l| cols % l.1 == 0).unwrap());
        let q: Vec<u32> = (0..rows * cols).map(|_| (rng(seed) >> 20) as u32 & ((1 << bits) - 1)).collect();
        let n = rows * cols / group;
        let (mut sb, mut bb, mut sv, mut bv) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..n {
            let (s, b) = (0.002 + (rng(seed) % 1000) as f32 * 2e-5, -0.15 + (rng(seed) % 1000) as f32 * 1e-4);
            let (dtype_s, dtype_b): (f32, f32) = match head {
                Head::F16 => {
                    sb.extend(f32_to_f16(s).to_le_bytes());
                    bb.extend(f32_to_f16(b).to_le_bytes());
                    (f16_to_f32(f32_to_f16(s)), f16_to_f32(f32_to_f16(b)))
                }
                // bfloat16 is the top half of a float.
                Head::BF16 => {
                    let (hs, hb) = ((s.to_bits() >> 16) as u16, (b.to_bits() >> 16) as u16);
                    sb.extend(hs.to_le_bytes());
                    bb.extend(hb.to_le_bytes());
                    (f32::from_bits((hs as u32) << 16), f32::from_bits((hb as u32) << 16))
                }
                Head::F32 => {
                    sb.extend(s.to_le_bytes());
                    bb.extend(b.to_le_bytes());
                    (s, b)
                }
            };
            sv.push(dtype_s);
            bv.push(dtype_b);
        }
        let dtype = ["F16", "BF16", "F32"][head as usize];
        st.add(&format!("{from}.weight"), "U32", &[rows, cols * bits / 32], pack_bits(&q, bits));
        st.add(&format!("{from}.scales"), dtype, &[rows, cols / group], sb);
        st.add(&format!("{from}.biases"), dtype, &[rows, cols / group], bb);
        let v = q.iter().enumerate().map(|(i, &q)| sv[i / group] * q as f32 + bv[i / group]).collect();
        want.push((to.into(), rows, cols, Some((bits, group, head)), v));
    };
    matrix(&mut st, &mut seed, "model.embed_tokens", "token_embd.weight", vocab, dim, false);
    st.add("model.norm.weight", "BF16", &[dim], vec![0x80, 0x3f].repeat(dim));
    for l in 0..layers {
        let (f, b) = (format!("model.layers.{l}"), format!("blk.{l}"));
        st.add(&format!("{f}.input_layernorm.weight"), "F16", &[dim], St::halves(&mut seed, dim, 0.8, 1.2));
        st.add(&format!("{f}.post_attention_layernorm.weight"), "F16", &[dim], St::halves(&mut seed, dim, 0.8, 1.2));
        st.add(&format!("{f}.self_attn.q_norm.weight"), "F16", &[hd], St::halves(&mut seed, hd, 0.8, 1.2));
        st.add(&format!("{f}.self_attn.k_norm.weight"), "F16", &[hd], St::halves(&mut seed, hd, 0.8, 1.2));
        for (from, to, rows, cols) in [
            ("self_attn.q_proj", "attn_q", heads * hd, dim),
            ("self_attn.k_proj", "attn_k", kv * hd, dim),
            ("self_attn.v_proj", "attn_v", kv * hd, dim),
            ("self_attn.o_proj", "attn_output", dim, heads * hd),
            ("mlp.gate_proj", "ffn_gate", ff, dim),
            ("mlp.up_proj", "ffn_up", ff, dim),
            ("mlp.down_proj", "ffn_down", dim, ff),
        ] {
            // The middle layer's feed-forward stays in float (a `skip` rule).
            let float = l == 1 && from.starts_with("mlp.");
            matrix(&mut st, &mut seed, &format!("{f}.{from}"), &format!("{b}.{to}.weight"), rows, cols, float);
        }
    }
    let head = format!("{{{}}}", st.head.join(","));
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(head.as_bytes());
    file.extend_from_slice(&st.data);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    std::fs::write(
        dir.join("config.json"),
        format!("{{\"model_type\":\"qwen3\",\"hidden_size\":{dim},\"intermediate_size\":{ff},\"num_hidden_layers\":{layers},\"num_attention_heads\":{heads},\"num_key_value_heads\":{kv},\"head_dim\":{hd},\"max_position_embeddings\":64,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000,\"tie_word_embeddings\":true,\"eos_token_id\":23,\"quantization\":{{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"}}}}"),
    )
    .unwrap();
    let letters: Vec<String> = (0..22).map(|i| format!("\"{}\":{i}", (b'a' + i as u8) as char)).collect();
    std::fs::write(
        dir.join("tokenizer.json"),
        format!("{{\"added_tokens\":[{{\"id\":22,\"content\":\"<|im_start|>\",\"special\":true}},{{\"id\":23,\"content\":\"<|im_end|>\",\"special\":true}}],\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[]}}}}", letters.join(",")),
    )
    .unwrap();

    let out = dir.join("out.gguf");
    zebra_cli::import::import(&dir.to_string_lossy(), &out.to_string_lossy()).unwrap();
    let bytes = std::fs::read(&out).unwrap();
    let g = Gguf::parse(&bytes).unwrap();
    assert_eq!(g.get("general.architecture").and_then(|v| v.as_str()), Some("qwen3"));
    assert_eq!(g.get("tokenizer.ggml.pre").and_then(|v| v.as_str()), Some("qwen2"));
    let mut seen = std::collections::BTreeSet::new();
    for (name, rows, cols, layout, v) in &want {
        let t = g.tensor(name).unwrap();
        match (layout, t.ty) {
            (None, GgmlType::F32) => {}
            (Some((4, 64, Head::F16)), GgmlType::A4_64) => {}
            (Some((bits, group, head)), GgmlType::Affine(a)) => assert_eq!((a.bits as usize, a.group as usize, a.head), (*bits, *group, *head), "{name}"),
            (l, ty) => panic!("{name}: {ty:?} for {l:?}"),
        }
        seen.insert(layout.map(|l| (l.0, l.1, l.2 as u8)));
        let (data, rb) = (g.data(t), t.ty.row_bytes(*cols));
        let mut row = vec![0f32; *cols];
        for r in 0..*rows {
            quant::dequant_row(t.ty, &data[r * rb..(r + 1) * rb], &mut row);
            assert_eq!(row, v[r * cols..(r + 1) * cols], "{name} row {r}");
        }
    }
    // All 54 layouts were used, and float.
    assert_eq!(seen.len(), 55);

    // It loads as Qwen 3 (per-head norms, its own head size, tied output) and runs,
    // batched and token by token alike.
    let m = Model::load(&g).unwrap();
    assert_eq!((m.cfg.dim, m.cfg.heads, m.cfg.kv_heads, m.cfg.head_dim, m.cfg.ff, m.cfg.vocab), (dim, heads, kv, hd, ff, vocab));
    assert!(m.layers[0].q_norm.is_some() && m.layers[0].k_norm.is_some());
    let tok = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(tok.encode("ab", true), vec![0, 1]);
    let pool = zebra::host::Threads::new(1);
    zebra::cpu::set_exact(true);
    let mut a = State::new(&m, 8);
    let mut one = Vec::new();
    for t in [22u32, 3, 20] {
        one = m.forward(&pool, &mut a, t).to_vec();
    }
    let mut b = State::new(&m, 8);
    let many = m.prefill(&pool, &mut b, &[22, 3, 20]).to_vec();
    assert!(one.iter().all(|v| v.is_finite()) && one.iter().any(|v| *v != 0.0));
    let d = one.iter().zip(&many).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(d < 1e-3, "batched differs by {d}");
    std::fs::remove_dir_all(&dir).ok();
}
