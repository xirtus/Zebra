# Z2: Granite 3.1 1B-A400M Q4_K_M prompt speed, grouped vs per-token experts

commit d3cea7157166a0b6957a3510433f6384e71cf00c, Apple M5

## GPU (Metal)
```
moe-bench granitemoe · 32 experts, 8 a token · gpu · 6 threads
 tokens  per-token tok/s    grouped tok/s  speedup max |dlogit|
    512            846.0           1090.3    1.29x      8.26e-2
   4096            702.5            872.5    1.24x      3.10e-2
```
          1898381312  maximum resident set size

## CPU
```
moe-bench granitemoe · 32 experts, 8 a token · cpu · 6 threads
 tokens  per-token tok/s    grouped tok/s  speedup max |dlogit|
    512             54.4            103.0    1.89x      9.15e-1
   4096             39.2             68.4    1.74x      5.79e-1
```
          1077313536  maximum resident set size

## Text check (GPU, greedy)
```

Paris is the capital of France.

[zebra] prompt 5 tokens in 0.02s (262.9 tok/s) · generated 23 in 0.08s (276.3 tok/s) · guesses 9/12 accepted in 4 checks, 0 near-ties redone
```

## Notes (Z2 thread)

- GPU: grouped is 1.24-1.29x on the M5 (4-entry tiles on the existing 4-token kernels). A tiled
  GEMM per expert (the s64 prompt kernels of Z1) is the next step for Metal.
- CPU logit differences of 0.6-0.9 are expected: on the M5 (SME) a grouped expert batch of 8+
  tokens runs the f32 SME outer products, while the token-by-token path runs Q8 dot products
  (the same split as dense prefill vs decoding). On machines without SME the two paths are
  bit-identical (CI: max |dlogit| 0). Granite's logits are also unusually sensitive to Q8
  activations (rmse up to 1.3 against an f64 reference at attention-sink tokens).
