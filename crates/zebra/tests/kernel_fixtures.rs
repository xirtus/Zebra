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
