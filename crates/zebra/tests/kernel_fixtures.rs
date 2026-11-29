// SPDX-License-Identifier: GPL-3.0-only
//! Expected outputs for the GPU kernels, from the CPU reference in `quant.rs`.
//! kernels/vulkan/fixtures/dequant_q4k.in.bin holds two Q4_K blocks (288 bytes) and
//! dequant_q4k.out.bin their 512 f32 little-endian values. `ZEBRA_BLESS=1` rewrites them.

use zebra::quant::{dequant_row, GgmlType};

fn blocks() -> Vec<u8> {
    let mut b = vec![0u8; 288];
    let mut r = 0x9e37_79b9u32;
    for x in b.iter_mut() {
        r ^= r << 13;
        r ^= r >> 17;
        r ^= r << 5;
        *x = r as u8;
    }
    // d = 0.0123, dmin = 0.0456 and 0.5 / 0.25 for the second block: finite, readable.
    for (blk, d, m) in [(0usize, 0x224Cu16, 0x29D6u16), (1, 0x3800, 0x3400)] {
        b[blk * 144..blk * 144 + 2].copy_from_slice(&d.to_le_bytes());
        b[blk * 144 + 2..blk * 144 + 4].copy_from_slice(&m.to_le_bytes());
    }
    b
}

#[test]
fn dequant_q4k_fixture() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels/vulkan/fixtures");
    let input = blocks();
    let mut out = vec![0f32; 512];
    dequant_row(GgmlType::Q4_K, &input, &mut out);
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    if std::env::var("ZEBRA_BLESS").as_deref() == Ok("1") {
        std::fs::write(dir.join("dequant_q4k.in.bin"), &input).unwrap();
        std::fs::write(dir.join("dequant_q4k.out.bin"), &bytes).unwrap();
    }
    assert_eq!(std::fs::read(dir.join("dequant_q4k.in.bin")).unwrap(), input, "fixture input stale: ZEBRA_BLESS=1");
    assert_eq!(std::fs::read(dir.join("dequant_q4k.out.bin")).unwrap(), bytes, "fixture output stale: ZEBRA_BLESS=1");
}

/// rope.comp: heads 4, head_dim 64, rot 64, pos 37. `rope.x.in.bin` (256 f32),
/// `rope.freq.bin` (32 f32, base 10000), and the rotated outputs for mode 0
/// (adjacent pairs) and mode 1 (halves): `rope.mode0.out.bin`, `rope.mode1.out.bin`.
/// The CPU reduces angles in f64, so a GPU MUFU sin/cos should match within ~1e-5.
#[test]
fn rope_fixture() {
    use zebra::ops::{rope, rope_freqs, RopeKind};
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels/vulkan/fixtures");
    let mut r = 0x2545_f491u32;
    let x: Vec<f32> = (0..256)
        .map(|_| {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            (r >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect();
    let freqs = rope_freqs(64, 10000.0, None);
    let le = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
    let mut files = vec![("rope.x.in.bin", le(&x)), ("rope.freq.bin", le(&freqs))];
    for (name, kind) in [("rope.mode0.out.bin", RopeKind::Normal), ("rope.mode1.out.bin", RopeKind::Neox)] {
        let mut y = x.clone();
        rope(&mut y, 4, 64, 64, 37, &freqs, kind);
        files.push((name, le(&y)));
    }
    for (name, bytes) in files {
        if std::env::var("ZEBRA_BLESS").as_deref() == Ok("1") {
            std::fs::write(dir.join(name), &bytes).unwrap();
        }
        assert_eq!(std::fs::read(dir.join(name)).unwrap(), bytes, "{name} stale: ZEBRA_BLESS=1");
    }
}

fn rand_f32(n: usize, seed: u32) -> Vec<f32> {
    let mut r = seed;
    (0..n)
        .map(|_| {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            (r >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

/// Inputs must match exactly. Outputs (`*.out.bin`, f32) may differ in the last bits
/// on another CPU, where sums vectorise in a different order.
fn check(name: &str, bytes: Vec<u8>) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels/vulkan/fixtures");
    if std::env::var("ZEBRA_BLESS").as_deref() == Ok("1") {
        std::fs::write(dir.join(name), &bytes).unwrap();
    }
    let have = std::fs::read(dir.join(name)).unwrap();
    if !name.ends_with(".out.bin") {
        assert_eq!(have, bytes, "{name} stale: ZEBRA_BLESS=1");
        return;
    }
    assert_eq!(have.len(), bytes.len(), "{name} length");
    let f = |b: &[u8]| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>();
    for (i, (a, b)) in f(&have).iter().zip(f(&bytes)).enumerate() {
        assert!((a - b).abs() <= 1e-5 * a.abs().max(1e-3), "{name}[{i}]: fixture {a}, computed {b} (ZEBRA_BLESS=1 if intended)");
    }
}

fn le(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// rms_norm.comp: 2 vectors of n = 1000 (one workgroup each), eps 1e-5.
/// `rms_norm.x.in.bin` (2000 f32), `rms_norm.w.in.bin` (1000 f32), `rms_norm.out.bin`.
#[test]
fn rms_norm_fixture() {
    let x = rand_f32(2000, 0x1111_2222);
    let w = rand_f32(1000, 0x3333_4444);
    let mut y = vec![0f32; 2000];
    for v in 0..2 {
        zebra::ops::rmsnorm(&mut y[v * 1000..(v + 1) * 1000], &x[v * 1000..(v + 1) * 1000], &w, 1e-5);
    }
    check("rms_norm.x.in.bin", le(&x));
    check("rms_norm.w.in.bin", le(&w));
    check("rms_norm.out.bin", le(&y));
}

/// softmax.comp: 3 rows, len 700, stride 768 (padding left as input).
/// `softmax.in.bin` (2304 f32, scaled to +-8), `softmax.out.bin`.
#[test]
fn softmax_fixture() {
    let mut s: Vec<f32> = rand_f32(3 * 768, 0x5555_6666).iter().map(|v| v * 8.0).collect();
    check("softmax.in.bin", le(&s));
    for r in 0..3 {
        zebra::ops::softmax(&mut s[r * 768..r * 768 + 700]);
    }
    check("softmax.out.bin", le(&s));
}

/// matvec_q4k.comp: rows 6, cols 512 (2 blocks per row). `matvec_q4k.w.in.bin` (6 x 288
/// bytes of Q4_K), `matvec_q4k.x.in.bin` (512 f32), `matvec_q4k.out.bin` (6 f32): the
/// f32-activation dot (`dot_dequant`), as the kernel computes it.
#[test]
fn matvec_q4k_fixture() {
    use zebra::quant::{dot_dequant, GgmlType};
    let mut w = vec![0u8; 6 * 288];
    let mut r = 0x7777_8888u32;
    for b in w.iter_mut() {
        r ^= r << 13;
        r ^= r >> 17;
        r ^= r << 5;
        *b = r as u8;
    }
    for blk in 0..12 {
        w[blk * 144..blk * 144 + 2].copy_from_slice(&0x1A00u16.to_le_bytes()); // d ~ 0.0039
        w[blk * 144 + 2..blk * 144 + 4].copy_from_slice(&0x1E00u16.to_le_bytes()); // dmin ~ 0.0059
    }
    let x = rand_f32(512, 0x9999_aaaa);
    let out: Vec<f32> = (0..6).map(|row| dot_dequant(GgmlType::Q4_K, &w[row * 288..(row + 1) * 288], &x)).collect();
    check("matvec_q4k.w.in.bin", w);
    check("matvec_q4k.x.in.bin", le(&x));
    check("matvec_q4k.out.bin", le(&out));
}
