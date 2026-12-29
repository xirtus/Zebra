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
    check_with_floor(name, bytes, 1e-3);
}

fn check_with_floor(name: &str, bytes: Vec<u8>, floor: f32) {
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
        assert!((a - b).abs() <= 1e-5 * a.abs().max(floor), "{name}[{i}]: fixture {a}, computed {b} (ZEBRA_BLESS=1 if intended)");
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

fn rand_bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut r = seed;
    (0..n)
        .map(|_| {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            r as u8
        })
        .collect()
}

/// matvec_q6k.comp: rows 6, cols 512 (2 blocks per row, 210 bytes each, so rows and
/// blocks are not word aligned). `matvec_q6k.w.in.bin` (6 x 420 bytes),
/// `matvec_q6k.x.in.bin` (512 f32), `matvec_q6k.out.bin` (6 f32), from `dot_dequant`.
#[test]
fn matvec_q6k_fixture() {
    use zebra::quant::{dot_dequant, GgmlType};
    let mut w = rand_bytes(6 * 420, 0xbbbb_cccc);
    for blk in 0..12 {
        w[blk * 210 + 208..blk * 210 + 210].copy_from_slice(&0x1C00u16.to_le_bytes()); // d ~ 0.0039
    }
    let x = rand_f32(512, 0xdddd_eeee);
    let out: Vec<f32> = (0..6).map(|row| dot_dequant(GgmlType::Q6_K, &w[row * 420..(row + 1) * 420], &x)).collect();
    check("matvec_q6k.w.in.bin", w);
    check("matvec_q6k.x.in.bin", le(&x));
    check("matvec_q6k.out.bin", le(&out));
}

/// matvec_a4.comp: rows 6, cols 512 (8 A4_64 blocks of 36 bytes per row).
/// `matvec_a4.w.in.bin` (6 x 288 bytes), `matvec_a4.x.in.bin` (512 f32),
/// `matvec_a4.out.bin` (6 f32), from `dot_dequant`.
#[test]
fn matvec_a4_fixture() {
    use zebra::quant::{dot_dequant, GgmlType};
    let mut w = rand_bytes(6 * 288, 0x4a4a_6464);
    for blk in 0..48 {
        w[blk * 36..blk * 36 + 2].copy_from_slice(&0x1C00u16.to_le_bytes()); // scale ~ 0.0039
        w[blk * 36 + 2..blk * 36 + 4].copy_from_slice(&0xA7AEu16.to_le_bytes()); // bias ~ -0.03
    }
    let x = rand_f32(512, 0x5151_6262);
    let out: Vec<f32> = (0..6).map(|row| dot_dequant(GgmlType::A4_64, &w[row * 288..(row + 1) * 288], &x)).collect();
    check("matvec_a4.w.in.bin", w);
    check("matvec_a4.x.in.bin", le(&x));
    check("matvec_a4.out.bin", le(&out));
}

/// matvec_affine.comp: rows 6, cols 512, one weight file per layout in `AFFINE`
/// (`matvec_affine.<bits>_<group>_<head>.w.in.bin`, rows of Affine blocks with a
/// sensible scale and bias), shared `matvec_affine.x.in.bin` (512 f32), and
/// `matvec_affine.<...>.out.bin` (6 f32) from `dot_dequant`.
const AFFINE: [(usize, usize, usize); 6] = [(4, 64, 1), (6, 64, 0), (3, 32, 2), (8, 128, 1), (2, 32, 0), (5, 128, 0)];

#[test]
fn matvec_affine_fixture() {
    use zebra::quant::{dot_dequant, Affine, GgmlType, Head};
    let x = rand_f32(512, 0x7373_8484);
    check("matvec_affine.x.in.bin", le(&x));
    for (i, &(bits, group, head)) in AFFINE.iter().enumerate() {
        let h = [Head::F16, Head::BF16, Head::F32][head];
        let a = Affine::new(bits, group, h).unwrap();
        let (bb, nb) = (a.block_bytes(), 512 / group);
        let mut w = rand_bytes(6 * nb * bb, 0x1000_0001 + i as u32);
        let (scale, bias) = (0.06 / (1u32 << bits) as f32, -0.03f32);
        for blk in 0..6 * nb {
            let at = blk * bb;
            match h {
                Head::F16 => {
                    w[at..at + 2].copy_from_slice(&zebra::f16::f32_to_f16(scale).to_le_bytes());
                    w[at + 2..at + 4].copy_from_slice(&zebra::f16::f32_to_f16(bias).to_le_bytes());
                }
                Head::BF16 => {
                    w[at..at + 2].copy_from_slice(&((scale.to_bits() >> 16) as u16).to_le_bytes());
                    w[at + 2..at + 4].copy_from_slice(&((bias.to_bits() >> 16) as u16).to_le_bytes());
                }
                Head::F32 => {
                    w[at..at + 4].copy_from_slice(&scale.to_le_bytes());
                    w[at + 4..at + 8].copy_from_slice(&bias.to_le_bytes());
                }
            }
        }
        let rb = nb * bb;
        let out: Vec<f32> = (0..6).map(|r| dot_dequant(GgmlType::Affine(a), &w[r * rb..(r + 1) * rb], &x)).collect();
        let name = format!("matvec_affine.{bits}_{group}_{head}");
        check(&format!("{name}.w.in.bin"), w);
        check(&format!("{name}.out.bin"), le(&out));
    }
}

fn halves(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|h| h.to_le_bytes()).collect()
}

/// kv_store.comp: kv_dim 128 at half offset 256 of a 512-half cache (zero elsewhere).
/// `kv_store.k.in.bin`, `kv_store.v.in.bin` (128 f32 each, some past half range and
/// some subnormal), `kv_store.kc.exact.bin`, `kv_store.vc.exact.bin` (512 halves each,
/// rounded to nearest even as `ops::to_f16`). Exact.
#[test]
fn kv_store_fixture() {
    let mut k: Vec<f32> = rand_f32(128, 0x0102_0304).iter().map(|v| v * 4.0).collect();
    let mut v = rand_f32(128, 0x0506_0708);
    k[0] = 70000.0;
    k[1] = -1e-6;
    v[2] = 3e-5;
    let mut kc = vec![0u16; 512];
    let mut vc = vec![0u16; 512];
    zebra::ops::to_f16(&mut kc[256..384], &k);
    zebra::ops::to_f16(&mut vc[256..384], &v);
    check("kv_store.k.in.bin", le(&k));
    check("kv_store.v.in.bin", le(&v));
    check("kv_store.kc.exact.bin", halves(&kc));
    check("kv_store.vc.exact.bin", halves(&vc));
}

/// attention.comp: heads 4, kv_heads 2 (group 2), head_dim 64, n = 300 positions,
/// scale 1/8, layer offset 64 halves into the cache, scratch stride 320.
/// `attention.q.in.bin` (256 f32), `attention.kc.in.bin`, `attention.vc.in.bin`
/// (64 + 300 * 128 halves), `attention.out.bin` (256 f32) from `ops::attend`.
#[test]
fn attention_fixture() {
    let (heads, group, hd, n, off) = (4usize, 2usize, 64usize, 300usize, 64usize);
    let kvd = heads / group * hd;
    let q = rand_f32(heads * hd, 0x1357_2468);
    let mut kc = vec![0u16; off + n * kvd];
    let mut vc = vec![0u16; off + n * kvd];
    zebra::ops::to_f16(&mut kc[off..], &rand_f32(n * kvd, 0x2468_1357));
    zebra::ops::to_f16(&mut vc[off..], &rand_f32(n * kvd, 0x3141_5926));
    let mut out = vec![0f32; heads * hd];
    let mut sc = vec![0f32; n];
    for h in 0..heads {
        let ko = off + (h / group) * hd;
        zebra::ops::attend(&q[h * hd..(h + 1) * hd], &kc[ko..], &vc[ko..], kvd, n, 0.125, &mut sc, &mut out[h * hd..(h + 1) * hd]);
    }
    check("attention.q.in.bin", le(&q));
    check("attention.kc.in.bin", halves(&kc));
    check("attention.vc.in.bin", halves(&vc));
    // Each output cancels 300 weighted values with L1 norm ~0.5 down to as little
    // as ~4.5e-4 (index 101: 0.00045062686 vs 0.00045064552, delta 1.866e-8;
    // max across all 256 elements is 9.686e-8 AVX2+FMA vs NEON, 8.196e-8 vs scalar,
    // 5.535e-8 vs f64). Use a 1e-1 magnitude floor (1e-6 abs tolerance) so FP32
    // rounding across SIMD reduction orders and exp paths never flakes.
    check_with_floor("attention.out.bin", le(&out), 1e-1);
}

/// silu_mul.comp: n = 1000. `silu_mul.g.in.bin`, `silu_mul.u.in.bin` (scaled to +-6),
/// `silu_mul.out.bin` from `ops::silu_mul`.
#[test]
fn silu_mul_fixture() {
    let mut g: Vec<f32> = rand_f32(1000, 0x2718_2818).iter().map(|v| v * 6.0).collect();
    let u = rand_f32(1000, 0x1618_0339);
    check("silu_mul.g.in.bin", le(&g));
    check("silu_mul.u.in.bin", le(&u));
    zebra::ops::silu_mul(&mut g, &u);
    check("silu_mul.out.bin", le(&g));
}

/// argmax.comp: vocab 700 with an exact tie for the maximum at indices 123 and 511.
/// Lowest token id (123) must win, matching `zebra::sampler::Sampler`.
#[test]
fn argmax_fixture() {
    let mut v = rand_f32(700, 0x3141_5927);
    v[123] = 2.5;
    v[511] = 2.5;
    let mut s = zebra::sampler::Sampler::greedy();
    let pick = s.sample(&v, &[]);
    assert_eq!(pick, 123);
    check("argmax.in.bin", le(&v));
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels/vulkan/fixtures");
    let out = pick.to_le_bytes().to_vec();
    if std::env::var("ZEBRA_BLESS").as_deref() == Ok("1") {
        std::fs::write(dir.join("argmax.out.bin"), &out).unwrap();
    }
    assert_eq!(std::fs::read(dir.join("argmax.out.bin")).unwrap(), out, "argmax.out.bin stale: ZEBRA_BLESS=1");
}

/// embed_row.comp: row 3 (`tok_cur = [3]`) dequantized from the existing 6x512
/// `matvec_*` weight fixtures for Q4_K (kind 0), Q6_K (kind 1), A4_64 (kind 2),
/// and Affine 4/64/1 (kind 3). Outputs are bit-exact against `dequant_row`.
#[test]
fn embed_row_fixture() {
    use zebra::quant::{dequant_row, Affine, GgmlType, Head};
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels/vulkan/fixtures");
    let cases = [
        ("matvec_q4k.w.in.bin", "embed_row.q4k.out.bin", GgmlType::Q4_K),
        ("matvec_q6k.w.in.bin", "embed_row.q6k.out.bin", GgmlType::Q6_K),
        ("matvec_a4.w.in.bin", "embed_row.a4.out.bin", GgmlType::A4_64),
        ("matvec_affine.4_64_1.w.in.bin", "embed_row.affine_4_64_1.out.bin", GgmlType::Affine(Affine::new(4, 64, Head::BF16).unwrap())),
    ];
    for (src, dst, ty) in cases {
        let w = std::fs::read(dir.join(src)).unwrap();
        let rb = ty.row_bytes(512);
        let mut out = vec![0f32; 512];
        dequant_row(ty, &w[3 * rb..4 * rb], &mut out);
        let bytes = le(&out);
        if std::env::var("ZEBRA_BLESS").as_deref() == Ok("1") {
            std::fs::write(dir.join(dst), &bytes).unwrap();
        }
        assert_eq!(std::fs::read(dir.join(dst)).unwrap(), bytes, "{dst} stale: ZEBRA_BLESS=1");
    }
}
