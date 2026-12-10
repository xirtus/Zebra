// SPDX-License-Identifier: GPL-3.0-only
//! Times the long-prompt products of Llama 3.2 3B's shapes (MLX 4-bit, random
//! weights) with each long-pass kernel, on the Mac's GPU:
//!
//!     cargo run --release -p zebra-metal --example prefill_gemm [-- N... ]
//!
//! For every pass size N (default 128 512 2048) and kernel (mppw, s64, s128) it prints
//! GPU milliseconds and TFLOPS per matrix shape, the largest difference from mppw's
//! result, and the product time of one 28-layer pass in tokens a second (attention,
//! norms and the rest left out). ZEBRA_BENCH_REPS sets the timed runs (default 7).

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("prefill_gemm needs a Mac with a Metal device");
}

#[cfg(target_os = "macos")]
fn main() {
    use zebra::quant::GgmlType;
    let ns: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let ns = if ns.is_empty() { vec![128, 512, 2048] } else { ns };
    let reps: usize = std::env::var("ZEBRA_BENCH_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    // (name, cols, rows, matrices of this shape a layer)
    let shapes = [("q,o", 3072usize, 3072usize, 2usize), ("k,v", 3072, 1024, 2), ("gate,up", 3072, 8192, 2), ("down", 8192, 3072, 1)];
    let layers = 28.0;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rng = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut weights = Vec::new();
    for &(_, cols, rows, _) in &shapes {
        let ty = GgmlType::A4_64;
        let mut src = vec![0u8; rows * ty.row_bytes(cols)];
        src.iter_mut().for_each(|b| *b = rng() as u8);
        for blk in src.chunks_exact_mut(ty.block_bytes()) {
            let sc = zebra::f16::f32_to_f16((rng() % 1000) as f32 / 40000.0 + 0.001).to_le_bytes();
            let bi = zebra::f16::f32_to_f16(-((rng() % 1000) as f32) / 5000.0).to_le_bytes();
            blk[0..2].copy_from_slice(&sc);
            blk[2..4].copy_from_slice(&bi);
        }
        weights.push(src);
    }
    println!("kernel  N     shape     GPU ms   TFLOPS  max|diff| vs mppw");
    for &n in &ns {
        let xs: Vec<Vec<f32>> = shapes.iter().map(|&(_, cols, _, _)| (0..n * cols).map(|_| (rng() % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
        let mut base: Vec<Vec<f32>> = Vec::new();
        for choice in ["mppw", "s64", "s128"] {
            let mut layer_secs = 0.0;
            let mut ok = true;
            for (i, &(name, cols, rows, count)) in shapes.iter().enumerate() {
                let ty = GgmlType::A4_64;
                let y = match zebra_metal::probe_mat_with(Some(choice), ty, cols, rows, &weights[i], &xs[i], None) {
                    Ok(y) => y,
                    Err(e) => {
                        println!("{choice:<7} {n:<5} {name:<8}  error: {e}");
                        ok = false;
                        break;
                    }
                };
                let diff = if choice == "mppw" {
                    base.push(y);
                    0.0
                } else {
                    base[i].iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
                };
                let secs = zebra_metal::bench_mat(Some(choice), ty, cols, rows, &weights[i], &xs[i], reps).unwrap_or(f64::NAN);
                let flops = 2.0 * (n * cols * rows) as f64;
                println!("{choice:<7} {n:<5} {name:<8} {:>8.3} {:>8.2}  {diff:.4}", secs * 1e3, flops / secs / 1e12);
                layer_secs += secs * count as f64;
            }
            if ok {
                println!("{choice:<7} {n:<5} products of a pass: {:.1} ms -> {:.0} tok/s ceiling", layer_secs * layers * 1e3, n as f64 / (layer_secs * layers));
            }
        }
    }
}
