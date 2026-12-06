// SPDX-License-Identifier: GPL-3.0-only
//! Times each prompt-attention kernel for Llama 3.2 3B's shape (24 heads on 8 key
//! heads, width 128): 512 queries after 0, 3072 and 11264 keys, one layer.
//!
//!     cargo run --release -p zebra-metal --example prefill_att
//!
//! Prints GPU milliseconds, TFLOPS (causal work only), the pipeline's most threads a
//! thread group (below 1024 means many registers) and the largest difference from
//! attend_tile_128's output.

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("prefill_att needs a Mac with a Metal device");
}

#[cfg(target_os = "macos")]
fn main() {
    let names = ["attend_tile_128", "attend_tile64_128", "attend_nax_128", "attend_naxb_128", "attend_naxf_128", "attend_naxbf_128", "attend_naxs_128"];
    let n = 512;
    println!("kernel              keys before  GPU ms   TFLOPS  max threads  max|diff|");
    for pos0 in [0usize, 3072, 11264] {
        let mut base: Option<Vec<f32>> = None;
        for name in names {
            match zebra_metal::bench_att(name, 24, 8, 128, pos0, n, 9) {
                Ok((s, mt, out)) => {
                    let flops = 4.0 * 24.0 * 128.0 * n as f64 * (pos0 as f64 + n as f64 / 2.0);
                    let diff = base.as_ref().map_or(0.0, |b| b.iter().zip(&out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max));
                    if base.is_none() {
                        base = Some(out);
                    }
                    println!("{name:<19} {pos0:>11} {:>8.3} {:>8.2} {mt:>12}  {diff:.4}", s * 1e3, flops / s / 1e12);
                }
                Err(e) => println!("{name:<19} {pos0:>11}  error: {e}"),
            }
        }
    }
}
