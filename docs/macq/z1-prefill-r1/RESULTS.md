# Z1 round 1 (2026-12-05T22:09:23Z)
commit: 9c5d110
machine: Apple M5, 27.0.1, 16 GB

## Metal tests
- default: test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 5.38s
- s64: test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.54s
- s128: test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.55s

## Kernel benchmark (GPU time of one product, Llama 3.2 3B shapes, random MLX 4-bit weights)
```
kernel  N     shape     GPU ms   TFLOPS  max|diff| vs mppw
mppw    128   q,o         1.016     2.38  0.0000
mppw    128   k,v         0.375     2.15  0.0000
mppw    128   gate,up     2.409     2.67  0.0000
mppw    128   down        2.531     2.55  0.0000
mppw    128   products of a pass: 283.7 ms -> 451 tok/s ceiling
s64     128   q,o         0.546     4.43  0.0000
s64     128   k,v         0.311     2.59  0.0000
s64     128   gate,up     1.399     4.61  0.0000
s64     128   down        1.525     4.23  0.0000
s64     128   products of a pass: 169.0 ms -> 757 tok/s ceiling
s128    128   q,o         1.005     2.40  0.0000
s128    128   k,v         0.456     1.76  0.0000
s128    128   gate,up     3.118     2.07  0.0000
s128    128   down        1.829     3.52  0.0000
s128    128   products of a pass: 307.6 ms -> 416 tok/s ceiling
mppw    512   q,o         2.442     3.96  0.0000
mppw    512   k,v         0.547     5.89  0.0000
mppw    512   gate,up     2.975     8.66  0.0000
mppw    512   down        2.689     9.58  0.0000
mppw    512   products of a pass: 409.3 ms -> 1251 tok/s ceiling
s64     512   q,o         0.620    15.60  0.0000
s64     512   k,v         0.213    15.10  0.0000
s64     512   gate,up     1.616    15.94  0.0000
s64     512   down        1.642    15.69  0.0000
s64     512   products of a pass: 183.1 ms -> 2796 tok/s ceiling
s128    512   q,o         0.960    10.07  0.0000
s128    512   k,v         0.354     9.09  0.0000
s128    512   gate,up     2.460    10.48  0.0000
s128    512   down        2.560    10.07  0.0000
s128    512   products of a pass: 283.0 ms -> 1809 tok/s ceiling
mppw    2048  q,o         3.635    10.63  0.0000
mppw    2048  k,v         1.114    11.57  0.0000
mppw    2048  gate,up     8.471    12.17  0.0000
mppw    2048  down       10.108    10.20  0.0000
mppw    2048  products of a pass: 1023.3 ms -> 2001 tok/s ceiling
s64     2048  q,o         2.446    15.80  0.0000
s64     2048  k,v         0.819    15.73  0.0000
s64     2048  gate,up     6.783    15.20  0.0000
s64     2048  down        6.783    15.20  0.0000
s64     2048  products of a pass: 752.7 ms -> 2721 tok/s ceiling
s128    2048  q,o         3.670    10.53  0.0000
s128    2048  k,v         1.284    10.03  0.0000
s128    2048  gate,up     9.657    10.67  0.0000
s128    2048  down       10.000    10.31  0.0000
s128    2048  products of a pass: 1098.2 ms -> 1865 tok/s ceiling
```

mlx: /Users/xmacbookm5/Projects/Sex/sexwork/zebra-lora-venv/bin (mlx 0.32.5 mlx-lm 0.32.2); model: /Users/xmacbookm5/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e/

## GPU profile per kernel class (one prompt pass, -n 1)

### ~4000 tokens, mppw
```
[zebra]   down            63.1 ms   25.3%
[zebra]   logits           6.6 ms    2.6%
[zebra] GPU: Apple M5 · 1723 MiB of weights uploaded and warmed in 3.04s; 1508 MiB of the file handed back
[zebra] llama · 28 layers · dim 3072 · 6 threads · cpu Features { avx2_fma: false, f16c: false, avx512: false, avx512_vnni: false, neon: true, dotprod: true, sme: true } · loaded in 3.47s
[zebra] prompt 3438 tokens in 5.85s (587.3 tok/s) · generated 0 in 0.09s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 28 passes, 3439 tokens, 3.827 s of GPU time (each class in its own command buffers)
[zebra]   norm            36.0 ms    0.9%
[zebra]   q/k/v          565.3 ms   14.8%
[zebra]   rope+store      23.5 ms    0.6%
[zebra]   attention      551.2 ms   14.4%
[zebra]   out proj       323.6 ms    8.5%
[zebra]   gate/up       1463.4 ms   38.2%
[zebra]   down           858.9 ms   22.4%
[zebra]   logits           5.0 ms    0.1%
```

### ~4000 tokens, s64
```
[zebra]   down            77.8 ms   24.7%
[zebra]   logits           9.1 ms    2.9%
[zebra] GPU: Apple M5 · 1723 MiB of weights uploaded and warmed in 1.13s; 1508 MiB of the file handed back
[zebra] llama · 28 layers · dim 3072 · 6 threads · cpu Features { avx2_fma: false, f16c: false, avx512: false, avx512_vnni: false, neon: true, dotprod: true, sme: true } · loaded in 1.54s
[zebra] prompt 3438 tokens in 5.51s (623.6 tok/s) · generated 0 in 0.08s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 28 passes, 3439 tokens, 3.485 s of GPU time (each class in its own command buffers)
[zebra]   norm            38.4 ms    1.1%
[zebra]   q/k/v          486.9 ms   14.0%
[zebra]   rope+store      24.5 ms    0.7%
[zebra]   attention      615.2 ms   17.6%
[zebra]   out proj       273.1 ms    7.8%
[zebra]   gate/up       1291.5 ms   37.1%
[zebra]   down           751.3 ms   21.6%
[zebra]   logits           4.5 ms    0.1%
```

### ~14000 tokens, mppw
```
[zebra]   down            75.6 ms   24.4%
[zebra]   logits           6.7 ms    2.2%
[zebra] GPU: Apple M5 · 1723 MiB of weights uploaded and warmed in 1.00s; 1508 MiB of the file handed back
[zebra] llama · 28 layers · dim 3072 · 6 threads · cpu Features { avx2_fma: false, f16c: false, avx512: false, avx512_vnni: false, neon: true, dotprod: true, sme: true } · loaded in 1.39s
[zebra] prompt 11979 tokens in 17.95s (667.5 tok/s) · generated 0 in 0.09s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 95 passes, 11980 tokens, 12.028 s of GPU time (each class in its own command buffers)
[zebra]   norm            92.2 ms    0.8%
[zebra]   q/k/v         1385.3 ms   11.5%
[zebra]   rope+store      61.7 ms    0.5%
[zebra]   attention     4059.7 ms   33.8%
[zebra]   out proj       784.4 ms    6.5%
[zebra]   gate/up       3534.0 ms   29.4%
[zebra]   down          2107.6 ms   17.5%
[zebra]   logits           3.4 ms    0.0%
```

### ~14000 tokens, s64
```
[zebra]   down            82.9 ms   25.2%
[zebra]   logits           9.2 ms    2.8%
[zebra] GPU: Apple M5 · 1723 MiB of weights uploaded and warmed in 1.16s; 1508 MiB of the file handed back
[zebra] llama · 28 layers · dim 3072 · 6 threads · cpu Features { avx2_fma: false, f16c: false, avx512: false, avx512_vnni: false, neon: true, dotprod: true, sme: true } · loaded in 1.56s
[zebra] prompt 11979 tokens in 18.24s (656.8 tok/s) · generated 0 in 0.09s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 95 passes, 11980 tokens, 12.042 s of GPU time (each class in its own command buffers)
[zebra]   norm           102.9 ms    0.9%
[zebra]   q/k/v         1302.9 ms   10.8%
[zebra]   rope+store      67.7 ms    0.6%
[zebra]   attention     4440.7 ms   36.9%
[zebra]   out proj       716.4 ms    5.9%
[zebra]   gate/up       3412.9 ms   28.3%
[zebra]   down          1995.0 ms   16.6%
[zebra]   logits           3.9 ms    0.0%
```

## Scorecard cells (Zebra vs mlx-lm, medians of 3 each)

### mppw
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.66 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.66 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.70 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.70 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1404.1 | 2001.3 | 0.70 | **SLOWER 30%** |
|  | Generation tok/s | 48.1 | 53.2 | 0.90 | **SLOWER 10%** |

### s64
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.59 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.71 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.71 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.78 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.78 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1527.2 | 1969.6 | 0.78 | **SLOWER 22%** |
|  | Generation tok/s | 47.7 | 53.0 | 0.90 | **SLOWER 10%** |

### s128
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.53 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.53 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.53 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.53 |
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.59 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1044.0 | 1966.7 | 0.53 | **SLOWER 47%** |
|  | Generation tok/s | 47.5 | 53.0 | 0.90 | **SLOWER 10%** |

### s64-b256
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.73 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.73 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.79 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.79 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1575.6 | 1999.6 | 0.79 | **SLOWER 21%** |
|  | Generation tok/s | 47.6 | 53.1 | 0.90 | **SLOWER 10%** |

### s64-b512
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.74 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.74 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.81 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.81 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1621.4 | 2004.3 | 0.81 | **SLOWER 19%** |
|  | Generation tok/s | 47.2 | 52.7 | 0.90 | **SLOWER 10%** |

done 2026-12-05T22:29:32Z
