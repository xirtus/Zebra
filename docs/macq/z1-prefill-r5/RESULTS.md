# Z1 round 5 (2026-12-06T09:35:41Z)
commit: 3eb7a4b
machine: Apple M5, 27.0.1, 16 GB

## Kernel check (prefill.metal must compile; 512-token products)
```
kernel  N     shape     GPU ms   TFLOPS  max|diff| vs mppw
mppw    512   q,o         2.430     3.98  0.0000
mppw    512   k,v         0.551     5.84  0.0000
mppw    512   gate,up     2.605     9.89  0.0000
mppw    512   down        2.577    10.00  0.0000
mppw    512   products of a pass: 385.0 ms -> 1330 tok/s ceiling
s64     512   q,o         0.638    15.15  0.0000
s64     512   k,v         0.214    15.04  0.0000
s64     512   gate,up     1.741    14.80  0.0000
s64     512   down        1.826    14.11  0.0000
s64     512   products of a pass: 196.4 ms -> 2607 tok/s ceiling
s128    512   q,o         0.961    10.06  0.0000
s128    512   k,v         0.350     9.21  0.0000
s128    512   gate,up     2.603     9.90  0.0000
s128    512   down        2.735     9.42  0.0000
s128    512   products of a pass: 295.7 ms -> 1731 tok/s ceiling
```

## Metal tests
- tile: test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 4.84s

mlx: /Users/xmacbookm5/Projects/Sex/sexwork/zebra-lora-venv/bin (mlx 0.32.5 mlx-lm 0.32.2); model: /Users/xmacbookm5/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e/

## Same text: greedy 48 tokens, against round 4
- ~4000: same text as round 4
- ~14000: same text as round 4

## mlx's kernels at the same shapes
```
mlx 0.32.5
qmm   n=512   q,o         0.940 ms  10.28 TFLOPS
qmm   n=512   k,v         0.488 ms   6.60 TFLOPS
qmm   n=512   gate,up     2.149 ms  11.99 TFLOPS
qmm   n=512   down        2.193 ms  11.75 TFLOPS
qmm   n=2048  q,o         3.316 ms  11.66 TFLOPS
qmm   n=2048  k,v         1.248 ms  10.32 TFLOPS
qmm   n=2048  gate,up     8.749 ms  11.78 TFLOPS
qmm   n=2048  down        8.708 ms  11.84 TFLOPS
sdpa  512 q at 0         0.426 ms (   11.9 ms for 28 layers)   3.78 TFLOPS
sdpa  512 q at 3072      2.151 ms (   60.2 ms for 28 layers)   9.73 TFLOPS
sdpa  512 q at 11264     7.336 ms (  205.4 ms for 28 layers)   9.88 TFLOPS
```

## Pass timeline at ~14k (ZEBRA_PASS_LOG=1, default settings, no profiling)
```
[zebra] pass at 0, 128 tokens: encode 1.80 ms, gpu 73.17 ms, wall 125.22 ms (+0.00 ms before)
[zebra] pass at 0, 512 tokens: encode 0.69 ms, gpu 259.31 ms, wall 357.60 ms (+127.77 ms before)
[zebra] pass at 512, 512 tokens: encode 0.64 ms, gpu 280.15 ms, wall 281.60 ms (+8.01 ms before)
[zebra] pass at 1024, 512 tokens: encode 0.46 ms, gpu 294.43 ms, wall 295.67 ms (+5.64 ms before)
[zebra] pass at 1536, 512 tokens: encode 0.65 ms, gpu 304.90 ms, wall 306.31 ms (+8.17 ms before)
[zebra] pass at 2048, 512 tokens: encode 0.33 ms, gpu 316.26 ms, wall 316.86 ms (+5.51 ms before)
[zebra] pass at 2560, 512 tokens: encode 0.60 ms, gpu 331.25 ms, wall 332.41 ms (+6.27 ms before)
[zebra] pass at 3072, 512 tokens: encode 0.67 ms, gpu 342.17 ms, wall 343.62 ms (+8.03 ms before)
[zebra] pass at 3584, 512 tokens: encode 0.68 ms, gpu 357.11 ms, wall 358.56 ms (+5.24 ms before)
[zebra] pass at 4096, 512 tokens: encode 0.29 ms, gpu 370.58 ms, wall 371.19 ms (+3.47 ms before)
[zebra] pass at 4608, 512 tokens: encode 0.68 ms, gpu 380.62 ms, wall 382.10 ms (+7.10 ms before)
[zebra] pass at 5120, 512 tokens: encode 0.61 ms, gpu 393.67 ms, wall 394.63 ms (+8.29 ms before)
[zebra] pass at 5632, 512 tokens: encode 0.67 ms, gpu 407.65 ms, wall 409.11 ms (+7.99 ms before)
[zebra] pass at 6144, 512 tokens: encode 0.70 ms, gpu 420.75 ms, wall 422.28 ms (+8.46 ms before)
[zebra] pass at 6656, 512 tokens: encode 0.63 ms, gpu 436.63 ms, wall 438.06 ms (+8.13 ms before)
[zebra] pass at 7168, 512 tokens: encode 0.26 ms, gpu 451.63 ms, wall 452.57 ms (+2.57 ms before)
[zebra] pass at 7680, 512 tokens: encode 0.46 ms, gpu 468.27 ms, wall 469.50 ms (+2.63 ms before)
[zebra] pass at 8192, 512 tokens: encode 0.64 ms, gpu 479.30 ms, wall 480.30 ms (+8.09 ms before)
[zebra] pass at 8704, 512 tokens: encode 0.42 ms, gpu 497.96 ms, wall 499.07 ms (+6.30 ms before)
[zebra] pass at 9216, 512 tokens: encode 0.61 ms, gpu 510.66 ms, wall 511.63 ms (+8.34 ms before)
[zebra] pass at 9728, 512 tokens: encode 0.23 ms, gpu 529.21 ms, wall 529.76 ms (+2.72 ms before)
[zebra] pass at 10240, 512 tokens: encode 0.28 ms, gpu 541.38 ms, wall 541.91 ms (+4.20 ms before)
[zebra] pass at 10752, 512 tokens: encode 0.40 ms, gpu 556.80 ms, wall 557.89 ms (+2.67 ms before)
[zebra] pass at 11264, 512 tokens: encode 0.22 ms, gpu 577.48 ms, wall 577.90 ms (+2.87 ms before)
[zebra] pass at 11776, 203 tokens: encode 0.21 ms, gpu 265.12 ms, wall 269.18 ms (+1.26 ms before)
[zebra] prompt 11979 tokens in 10.07s (1189.5 tok/s) · generated 0 in 0.05s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
```

## GPU profile per kernel class (one prompt pass, -n 1)

### ~4000 tokens, tile
```
[zebra] prompt 3438 tokens in 2.51s (1369.2 tok/s) · generated 0 in 0.07s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 8 passes, 3439 tokens, 2.095 s of GPU time (each class in its own command buffers)
[zebra]   norm            41.4 ms    2.0%
[zebra]   q/k/v          268.0 ms   12.8%
[zebra]   rope+store      25.3 ms    1.2%
[zebra]   attention      289.3 ms   13.8%
[zebra]   out proj       163.1 ms    7.8%
[zebra]   gate/up        825.7 ms   39.4%
[zebra]   down           478.5 ms   22.8%
[zebra]   logits           3.8 ms    0.2%
```

### ~14000 tokens, tile
```
[zebra] prompt 11979 tokens in 11.29s (1061.4 tok/s) · generated 0 in 0.10s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 25 passes, 11980 tokens, 9.664 s of GPU time (each class in its own command buffers)
[zebra]   norm           142.2 ms    1.5%
[zebra]   q/k/v          918.5 ms    9.5%
[zebra]   rope+store      92.2 ms    1.0%
[zebra]   attention     3478.8 ms   36.0%
[zebra]   out proj       570.4 ms    5.9%
[zebra]   gate/up       2830.1 ms   29.3%
[zebra]   down          1628.3 ms   16.8%
[zebra]   logits           4.1 ms    0.0%
```

## Scorecard cells (Zebra vs mlx-lm, medians of 3 each)

### tile-b512
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.86 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.86 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.90 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.90 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.91 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1598.7 | 1782.1 | 0.90 | **SLOWER 10%** |
|  | Generation tok/s | 43.4 | 47.8 | 0.91 | **SLOWER 9%** |

done 2026-12-06T09:40:50Z
