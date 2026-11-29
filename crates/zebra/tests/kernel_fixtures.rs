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
