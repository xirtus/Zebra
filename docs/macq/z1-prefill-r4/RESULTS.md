# Z1 round 4 (2026-12-06T08:43:04Z)
commit: 5cc5cd8
machine: Apple M5, 27.0.1, 16 GB

## Kernel check (prefill.metal must compile; 512-token products)
```
kernel  N     shape     GPU ms   TFLOPS  max|diff| vs mppw
mppw    512   q,o         1.865     5.18  0.0000
mppw    512   k,v         0.364     8.85  0.0000
mppw    512   gate,up     2.248    11.47  0.0000
mppw    512   down        2.653     9.71  0.0000
mppw    512   products of a pass: 325.0 ms -> 1575 tok/s ceiling
s64     512   q,o         0.618    15.64  0.0000
s64     512   k,v         0.215    14.96  0.0000
s64     512   gate,up     1.639    15.72  0.0000
s64     512   down        1.667    15.45  0.0000
s64     512   products of a pass: 185.1 ms -> 2765 tok/s ceiling
s128    512   q,o         0.991     9.76  0.0000
s128    512   k,v         0.367     8.78  0.0000
s128    512   gate,up     2.516    10.24  0.0000
s128    512   down        2.625     9.82  0.0000
s128    512   products of a pass: 290.4 ms -> 1763 tok/s ceiling
```

## Metal tests
- tile: test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 4.51s
- tile64: test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.67s
- nax: test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.71s

mlx: /Users/xmacbookm5/Projects/Sex/sexwork/zebra-lora-venv/bin (mlx 0.32.5 mlx-lm 0.32.2); model: /Users/xmacbookm5/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e/

## Same text: greedy 48 tokens, tile vs tile64 vs nax
- ~4000: tile64 same text as tile
- ~4000: nax same text
- ~14000: tile64 same text as tile
- ~14000: nax same text

## Pass timeline at ~14k (ZEBRA_PASS_LOG=1, default settings, no profiling)
```
[zebra] pass at 0, 128 tokens: encode 1.54 ms, gpu 66.91 ms, wall 140.02 ms (+0.00 ms before)
[zebra] pass at 0, 512 tokens: encode 0.68 ms, gpu 250.16 ms, wall 539.37 ms (+136.13 ms before)
[zebra] pass at 512, 512 tokens: encode 1.01 ms, gpu 257.72 ms, wall 259.72 ms (+30.77 ms before)
[zebra] pass at 1024, 512 tokens: encode 0.79 ms, gpu 272.17 ms, wall 273.90 ms (+12.04 ms before)
[zebra] pass at 1536, 512 tokens: encode 0.80 ms, gpu 285.55 ms, wall 287.22 ms (+11.25 ms before)
[zebra] pass at 2048, 512 tokens: encode 0.79 ms, gpu 299.35 ms, wall 301.05 ms (+8.11 ms before)
[zebra] pass at 2560, 512 tokens: encode 0.76 ms, gpu 312.55 ms, wall 314.20 ms (+9.75 ms before)
[zebra] pass at 3072, 512 tokens: encode 0.80 ms, gpu 325.52 ms, wall 327.26 ms (+8.19 ms before)
[zebra] pass at 3584, 512 tokens: encode 0.80 ms, gpu 338.86 ms, wall 340.60 ms (+8.24 ms before)
[zebra] pass at 4096, 512 tokens: encode 0.79 ms, gpu 351.60 ms, wall 353.34 ms (+8.22 ms before)
[zebra] pass at 4608, 512 tokens: encode 0.86 ms, gpu 365.49 ms, wall 367.27 ms (+8.48 ms before)
[zebra] pass at 5120, 512 tokens: encode 0.79 ms, gpu 378.55 ms, wall 380.23 ms (+8.15 ms before)
[zebra] pass at 5632, 512 tokens: encode 0.79 ms, gpu 392.35 ms, wall 394.13 ms (+8.34 ms before)
[zebra] pass at 6144, 512 tokens: encode 0.80 ms, gpu 405.20 ms, wall 406.95 ms (+8.12 ms before)
[zebra] pass at 6656, 512 tokens: encode 0.30 ms, gpu 418.74 ms, wall 419.74 ms (+2.62 ms before)
[zebra] pass at 7168, 512 tokens: encode 0.79 ms, gpu 433.45 ms, wall 435.23 ms (+8.18 ms before)
[zebra] pass at 7680, 512 tokens: encode 0.78 ms, gpu 447.97 ms, wall 449.69 ms (+8.22 ms before)
[zebra] pass at 8192, 512 tokens: encode 0.79 ms, gpu 462.11 ms, wall 463.85 ms (+8.35 ms before)
[zebra] pass at 8704, 512 tokens: encode 0.78 ms, gpu 476.76 ms, wall 478.48 ms (+8.36 ms before)
[zebra] pass at 9216, 512 tokens: encode 0.79 ms, gpu 491.58 ms, wall 493.30 ms (+8.22 ms before)
[zebra] pass at 9728, 512 tokens: encode 0.80 ms, gpu 506.45 ms, wall 508.10 ms (+8.32 ms before)
[zebra] pass at 10240, 512 tokens: encode 0.80 ms, gpu 521.90 ms, wall 523.56 ms (+8.26 ms before)
[zebra] pass at 10752, 512 tokens: encode 0.79 ms, gpu 538.44 ms, wall 540.19 ms (+8.14 ms before)
[zebra] pass at 11264, 512 tokens: encode 0.79 ms, gpu 552.96 ms, wall 554.66 ms (+8.33 ms before)
[zebra] pass at 11776, 203 tokens: encode 0.90 ms, gpu 252.66 ms, wall 261.42 ms (+8.35 ms before)
[zebra] prompt 11979 tokens in 9.93s (1206.8 tok/s) · generated 0 in 0.05s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
```

## GPU profile per kernel class (one prompt pass, -n 1)

### ~4000 tokens, tile
```
[zebra] prompt 3438 tokens in 2.40s (1431.4 tok/s) · generated 0 in 0.06s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 8 passes, 3439 tokens, 1.963 s of GPU time (each class in its own command buffers)
[zebra]   norm            26.5 ms    1.3%
[zebra]   q/k/v          266.4 ms   13.6%
[zebra]   rope+store      20.8 ms    1.1%
[zebra]   attention      302.7 ms   15.4%
[zebra]   out proj       149.8 ms    7.6%
[zebra]   gate/up        761.2 ms   38.8%
[zebra]   down           431.7 ms   22.0%
[zebra]   logits           4.2 ms    0.2%
```

### ~4000 tokens, tile64
```
[zebra] prompt 3438 tokens in 2.51s (1369.7 tok/s) · generated 0 in 0.06s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 8 passes, 3439 tokens, 2.077 s of GPU time (each class in its own command buffers)
[zebra]   norm            25.6 ms    1.2%
[zebra]   q/k/v          257.5 ms   12.4%
[zebra]   rope+store      20.1 ms    1.0%
[zebra]   attention      472.9 ms   22.8%
[zebra]   out proj       143.5 ms    6.9%
[zebra]   gate/up        735.9 ms   35.4%
[zebra]   down           417.8 ms   20.1%
[zebra]   logits           3.6 ms    0.2%
```

### ~4000 tokens, nax
```
[zebra] prompt 3438 tokens in 2.63s (1305.5 tok/s) · generated 0 in 0.06s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 8 passes, 3439 tokens, 2.198 s of GPU time (each class in its own command buffers)
[zebra]   norm            26.5 ms    1.2%
[zebra]   q/k/v          256.1 ms   11.7%
[zebra]   rope+store      20.8 ms    0.9%
[zebra]   attention      608.8 ms   27.7%
[zebra]   out proj       142.8 ms    6.5%
[zebra]   gate/up        726.6 ms   33.1%
[zebra]   down           412.5 ms   18.8%
[zebra]   logits           3.5 ms    0.2%
```

### ~14000 tokens, tile
```
[zebra] prompt 11979 tokens in 10.66s (1123.2 tok/s) · generated 0 in 0.09s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 25 passes, 11980 tokens, 9.092 s of GPU time (each class in its own command buffers)
[zebra]   norm            92.1 ms    1.0%
[zebra]   q/k/v          882.0 ms    9.7%
[zebra]   rope+store      72.1 ms    0.8%
[zebra]   attention     3561.7 ms   39.2%
[zebra]   out proj       497.3 ms    5.5%
[zebra]   gate/up       2525.8 ms   27.8%
[zebra]   down          1457.0 ms   16.0%
[zebra]   logits           4.0 ms    0.0%
```

### ~14000 tokens, tile64
```
[zebra] prompt 11979 tokens in 12.48s (959.8 tok/s) · generated 0 in 0.09s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 25 passes, 11980 tokens, 10.803 s of GPU time (each class in its own command buffers)
[zebra]   norm            91.1 ms    0.8%
[zebra]   q/k/v          881.0 ms    8.2%
[zebra]   rope+store      69.1 ms    0.6%
[zebra]   attention     5320.5 ms   49.2%
[zebra]   out proj       492.1 ms    4.6%
[zebra]   gate/up       2509.6 ms   23.2%
[zebra]   down          1436.6 ms   13.3%
[zebra]   logits           3.4 ms    0.0%
```

### ~14000 tokens, nax
```
[zebra] prompt 11979 tokens in 17.90s (669.1 tok/s) · generated 0 in 0.09s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 25 passes, 11980 tokens, 16.119 s of GPU time (each class in its own command buffers)
[zebra]   norm            92.6 ms    0.6%
[zebra]   q/k/v          863.4 ms    5.4%
[zebra]   rope+store      69.6 ms    0.4%
[zebra]   attention    10750.6 ms   66.7%
[zebra]   out proj       472.9 ms    2.9%
[zebra]   gate/up       2460.3 ms   15.3%
[zebra]   down          1405.8 ms    8.7%
[zebra]   logits           3.9 ms    0.0%
```

## Scorecard cells (Zebra vs mlx-lm, medians of 3 each)

### tile-b512
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.80 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.80 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.87 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.87 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1708.7 | 1963.9 | 0.87 | **SLOWER 13%** |
|  | Generation tok/s | 47.4 | 52.5 | 0.90 | **SLOWER 10%** |

### tile64-b512
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.68 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.68 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.80 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.80 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1601.2 | 1997.9 | 0.80 | **SLOWER 20%** |
|  | Generation tok/s | 47.5 | 52.7 | 0.90 | **SLOWER 10%** |

### tile-b1024
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.79 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.79 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.87 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.87 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1716.4 | 1965.9 | 0.87 | **SLOWER 13%** |
|  | Generation tok/s | 47.6 | 52.7 | 0.90 | **SLOWER 10%** |

done 2026-12-06T08:57:00Z
