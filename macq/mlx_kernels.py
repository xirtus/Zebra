"""GPU time of mlx's prompt kernels at Llama 3.2 3B shapes, for comparing with
Zebra's ZEBRA_PASS_LOG and examples/prefill_gemm (Z1). Run with the mlx-lm venv."""
import time
import mlx.core as mx


def bench(f, reps=10):
    for _ in range(3):
        mx.eval(f())
    t = []
    for _ in range(reps):
        s = time.perf_counter()
        mx.eval(f())
        t.append(time.perf_counter() - s)
    t.sort()
    return t[len(t) // 2]


print("mlx", mx.__version__)
# Products: 512 tokens through 4-bit (group 64) matrices.
for n in (512, 2048):
    for name, cols, rows in (("q,o", 3072, 3072), ("k,v", 3072, 1024), ("gate,up", 3072, 8192), ("down", 8192, 3072)):
        w = mx.random.normal((rows, cols)).astype(mx.float16) * 0.02
        wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
        x = mx.random.normal((n, cols)).astype(mx.float16)
        s = bench(lambda: mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4))
        print(f"qmm   n={n:<5} {name:<8} {s*1e3:8.3f} ms {2*n*cols*rows/s/1e12:6.2f} TFLOPS")
# Attention: 512 queries after `off` keys, 24 heads on 8 key heads, width 128, causal.
for off in (0, 3072, 11264):
    L = off + 512
    q = mx.random.normal((1, 24, 512, 128)).astype(mx.float16)
    k = mx.random.normal((1, 8, L, 128)).astype(mx.float16)
    v = mx.random.normal((1, 8, L, 128)).astype(mx.float16)
    s = bench(lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=128 ** -0.5, mask="causal"))
    fl = 4 * 24 * 128 * 512 * (off + 256)
    print(f"sdpa  512 q at {off:<6} {s*1e3:8.3f} ms ({s*28*1e3:7.1f} ms for 28 layers) {fl/s/1e12:6.2f} TFLOPS")
