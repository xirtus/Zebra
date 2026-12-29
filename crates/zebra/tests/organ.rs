// SPDX-License-Identifier: GPL-3.0-only
//! The struct-layout EGM organ: Rust sweep == the Python reference (logits written by
//! scripts/egm/export_struct_organ.py), the verifier == the real rules, and settling
//! recovers hidden field types, starting from a wrong proposal.

use zebra::gguf::Gguf;
use zebra::json::Json;
use zebra::organ::{Observed, Settle, StructOrgan};

fn organ_bytes() -> Vec<u8> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/organs/struct_layout.gguf");
    std::fs::read(p).expect("assets/organs/struct_layout.gguf")
}

fn nums(j: &Json) -> Vec<f64> {
    j.arr().unwrap().iter().map(|v| v.num().unwrap()).collect()
}

#[test]
fn sweep_matches_python_reference() {
    let bytes = organ_bytes();
    let o = StructOrgan::from_gguf(&Gguf::parse(&bytes).unwrap()).unwrap();
    assert_eq!(o.type_names.len(), 8);
    let text = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/egm_parity.json")).unwrap();
    let j = Json::parse(&text).unwrap();
    let cases = j.get("cases").unwrap().arr().unwrap();
    assert!(cases.len() >= 8);
    let mut worst = 0f64;
    for c in cases {
        let types: Vec<usize> = nums(c.get("types").unwrap()).iter().map(|&t| t as usize).collect();
        let l = o.forward(&types, 0);
        for (row, want) in l.pads.iter().zip(c.get("pads").unwrap().arr().unwrap()) {
            for (a, b) in row.iter().zip(nums(want)) {
                worst = worst.max((*a as f64 - b).abs());
            }
        }
        for (a, b) in l.tail.iter().zip(nums(c.get("tail").unwrap())) {
            worst = worst.max((*a as f64 - b).abs());
        }
        for (a, b) in l.align.iter().zip(nums(c.get("align").unwrap())) {
            worst = worst.max((*a as f64 - b).abs());
        }
        // verifier == Python's rules
        let lay = c.get("layout").unwrap();
        let r = o.layout(&types, 0);
        assert_eq!(r.offsets, nums(lay.get("offsets").unwrap()).iter().map(|&v| v as u64).collect::<Vec<_>>());
        assert_eq!(r.size, lay.get("size").unwrap().num().unwrap() as u64);
        assert_eq!(r.align, lay.get("align").unwrap().num().unwrap() as u64);
    }
    eprintln!("max |rust - python| logit = {worst}");
    assert!(worst < 1e-4, "max |rust - python| logit = {worst}");
}

#[test]
fn settling_fixes_a_wrong_proposal() {
    let bytes = organ_bytes();
    let o = StructOrgan::from_gguf(&Gguf::parse(&bytes).unwrap()).unwrap();
    let id = |n: &str| o.type_id(n).unwrap();
    // struct { u8, u64, [u8;3], u32, u16, [u32;3], u8 }  repr(C)
    let truth = [id("u8"), id("u64"), id("[u8;3]"), id("u32"), id("u16"), id("[u32;3]"), id("u8")];
    let l = o.layout(&truth, 0);
    let obs = Observed::Offsets { offsets: l.offsets.clone(), size: l.size, align: l.align };
    let mut fields: Vec<Option<usize>> = truth.iter().map(|&t| Some(t)).collect();
    for i in [1, 3, 5] {
        fields[i] = None;
    }
    // an LLM-style guess that gets every hidden field wrong
    let mut proposal = truth.to_vec();
    proposal[1] = id("u32");
    proposal[3] = id("u64");
    proposal[5] = id("u16");
    assert!(!o.verify(&proposal, 0, &obs));
    let s = o
        .settle(&Settle { repr: 0, observed: obs.clone(), fields, proposal: Some(proposal), prior: 0.0, restarts: 3, rounds: 4, seed: 1 })
        .unwrap();
    assert!(s.verified, "settled to {:?}", s.types);
    assert_eq!(s.proposal_verified, Some(false));
    assert!(!s.changed.is_empty());
    assert!(o.verify(&s.types, 0, &obs));
}

#[test]
fn a_verified_proposal_is_kept() {
    let bytes = organ_bytes();
    let o = StructOrgan::from_gguf(&Gguf::parse(&bytes).unwrap()).unwrap();
    let truth = [3usize, 0, 2, 1, 7];
    let l = o.layout(&truth, 0);
    let obs = Observed::Pads { pads: l.pads, tail: l.tail, align: l.align };
    let s = o
        .settle(&Settle { repr: 0, observed: obs, fields: vec![None; 5], proposal: Some(truth.to_vec()), prior: 0.5, restarts: 1, rounds: 4, seed: 0 })
        .unwrap();
    assert!(s.verified);
    assert_eq!(s.proposal_verified, Some(true));
}

fn egm_bytes() -> Vec<u8> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/organs/struct_layout.egm.safetensors");
    std::fs::read(p).expect("assets/organs/struct_layout.egm.safetensors")
}

/// The trainable master file (`.egm.safetensors`) and the GGUF export hold the same
/// organ: every logit is bit-identical, so is every settle.
#[test]
fn egm_safetensors_is_the_same_organ_as_the_gguf() {
    let (g, e) = (organ_bytes(), egm_bytes());
    let a = StructOrgan::from_gguf(&Gguf::parse(&g).unwrap()).unwrap();
    let b = StructOrgan::from_bytes(&e).unwrap();
    assert_eq!((a.d, &a.type_names, &a.type_sizes, &a.type_aligns), (b.d, &b.type_names, &b.type_sizes, &b.type_aligns));
    assert_eq!((&a.repr_names, &a.repr_caps), (&b.repr_names, &b.repr_caps));
    assert_eq!(a.receipt.len(), 2);
    assert_eq!(a.receipt, b.receipt);
    let mut seed = 7u64;
    let mut next = |n: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize % n
    };
    for case in 0..50 {
        let types: Vec<usize> = (0..3 + next(20)).map(|_| next(8)).collect();
        let repr = case % 3;
        let (x, y) = (a.forward(&types, repr), b.forward(&types, repr));
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(x.pads.len(), y.pads.len());
        for (p, q) in x.pads.iter().zip(&y.pads) {
            assert_eq!(bits(p), bits(q));
        }
        assert_eq!((bits(&x.tail), bits(&x.align)), (bits(&y.tail), bits(&y.align)));
        let l = a.layout(&types, repr);
        let obs = Observed::Offsets { offsets: l.offsets, size: l.size, align: l.align };
        let mut fields: Vec<Option<usize>> = types.iter().map(|&t| Some(t)).collect();
        fields[0] = None;
        fields[2] = None;
        let s = Settle { repr, observed: obs, fields, proposal: None, prior: 0.0, restarts: 2, rounds: 3, seed: case as u64 };
        let (sa, sb) = (a.settle(&s).unwrap(), b.settle(&s).unwrap());
        assert_eq!((sa.types, sa.energy.to_bits(), sa.verified), (sb.types, sb.energy.to_bits(), sb.verified));
    }
    // GGUF bytes through the same entry point
    assert_eq!(StructOrgan::from_bytes(&g).unwrap().d, a.d);
}

/// A file whose graph and tensors disagree is refused.
#[test]
fn egm_safetensors_with_a_wrong_graph_is_refused() {
    let e = egm_bytes();
    let n = u64::from_le_bytes(e[..8].try_into().unwrap()) as usize;
    let head = std::str::from_utf8(&e[8..8 + n]).unwrap();
    let rebuild = |head: String| {
        let mut out = (head.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(head.as_bytes());
        out.extend_from_slice(&e[8 + n..]);
        out
    };
    // sanity: an unchanged header still loads
    assert!(StructOrgan::from_bytes(&rebuild(head.to_string())).is_ok());
    for (from, to) in [
        (r#"\"count\":24"#, r#"\"count\":25"#),                    // more factor types than tensors
        (r#"\"weight\":\"V\""#, r#"\"weight\":\"W\""#),          // a port reading another port's tensor
        (r#"\"energy\":\"pc_affine\""#, r#"\"energy\":\"other\""#), // an energy this runtime does not implement
        (r#"\"schema\":\"soma.egm/0.3\""#, r#"\"schema\":\"soma.egm/9.9\""#),
        (r#""shape":[24,64,64]"#, r#""shape":[24,64,63]"#),
    ] {
        assert!(head.contains(from), "fixture no longer contains {from}");
        let bad = rebuild(head.replacen(from, to, 1));
        assert!(StructOrgan::from_bytes(&bad).is_err(), "{to} was accepted");
    }
    // files written before the graph had a contract schema still load
    let old = rebuild(head.replacen(r#"\"schema\":\"soma.egm/0.3\""#, r#"\"schema\":\"soma.egm/0.3-draft\""#, 1));
    assert!(StructOrgan::from_bytes(&old).is_ok());
    assert!(StructOrgan::from_bytes(b"not a model").is_err());
    assert!(StructOrgan::from_bytes(&e[..e.len() - 9]).is_err());
}
