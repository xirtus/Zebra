# Z1 round 3 (2026-12-06T06:43:04Z)
commit: 0649275
machine: Apple M5, 27.0.1, 16 GB

## Kernel check (prefill.metal must compile; 512-token products)
```
kernel  N     shape     GPU ms   TFLOPS  max|diff| vs mppw
mppw    512   q,o         1.624     5.95  0.0000
mppw    512   k,v         0.499     6.46  0.0000
mppw    512   gate,up     2.822     9.13  0.0000
mppw    512   down        2.553    10.09  0.0000
mppw    512   products of a pass: 348.4 ms -> 1470 tok/s ceiling
s64     512   q,o         0.618    15.63  0.0000
s64     512   k,v         0.213    15.13  0.0000
s64     512   gate,up     1.613    15.97  0.0000
s64     512   down        1.635    15.76  0.0000
s64     512   products of a pass: 182.7 ms -> 2803 tok/s ceiling
s128    512   q,o         0.962    10.05  0.0000
s128    512   k,v         0.353     9.12  0.0000
s128    512   gate,up     2.464    10.46  0.0000
s128    512   down        2.567    10.04  0.0000
s128    512   products of a pass: 283.5 ms -> 1806 tok/s ceiling
```

## Metal tests
- tile: test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 3.33s
- nax: test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.64s
- mppw-nax: test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.52s

mlx: /Users/xmacbookm5/Projects/Sex/sexwork/zebra-lora-venv/bin (mlx 0.32.5 mlx-lm 0.32.2); model: /Users/xmacbookm5/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e/

## Same text: greedy 48 tokens, tile vs nax
- ~4000: same text
- ~14000: same text

## GPU profile per kernel class (one prompt pass, -n 1)

### ~4000 tokens, tile
```
[zebra] prompt 3438 tokens in 2.41s (1426.0 tok/s) · generated 0 in 0.06s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 8 passes, 3439 tokens, 1.811 s of GPU time (each class in its own command buffers)
[zebra]   norm            27.4 ms    1.5%
[zebra]   q/k/v          242.8 ms   13.4%
[zebra]   rope+store      23.3 ms    1.3%
[zebra]   attention      274.7 ms   15.2%
[zebra]   out proj       135.2 ms    7.5%
[zebra]   gate/up        705.1 ms   38.9%
[zebra]   down           399.2 ms   22.0%
[zebra]   logits           3.4 ms    0.2%
```

### ~4000 tokens, nax
```
[zebra] prompt 3438 tokens in 2.71s (1268.7 tok/s) · generated 0 in 0.06s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 8 passes, 3439 tokens, 2.105 s of GPU time (each class in its own command buffers)
[zebra]   norm            27.1 ms    1.3%
[zebra]   q/k/v          237.5 ms   11.3%
[zebra]   rope+store      21.2 ms    1.0%
[zebra]   attention      603.2 ms   28.7%
[zebra]   out proj       135.2 ms    6.4%
[zebra]   gate/up        686.5 ms   32.6%
[zebra]   down           390.7 ms   18.6%
[zebra]   logits           4.0 ms    0.2%
```

### ~14000 tokens, tile
```
[zebra] prompt 11979 tokens in 11.02s (1086.6 tok/s) · generated 0 in 0.09s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 25 passes, 11980 tokens, 8.738 s of GPU time (each class in its own command buffers)
[zebra]   norm            92.2 ms    1.1%
[zebra]   q/k/v          845.8 ms    9.7%
[zebra]   rope+store      72.2 ms    0.8%
[zebra]   attention     3435.8 ms   39.3%
[zebra]   out proj       464.9 ms    5.3%
[zebra]   gate/up       2432.4 ms   27.8%
[zebra]   down          1390.7 ms   15.9%
[zebra]   logits           3.6 ms    0.0%
```

### ~14000 tokens, nax
```
[zebra] prompt 11979 tokens in 18.39s (651.3 tok/s) · generated 0 in 0.09s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 25 passes, 11980 tokens, 15.997 s of GPU time (each class in its own command buffers)
[zebra]   norm            93.7 ms    0.6%
[zebra]   q/k/v          826.5 ms    5.2%
[zebra]   rope+store      72.1 ms    0.5%
[zebra]   attention    10795.2 ms   67.5%
[zebra]   out proj       463.1 ms    2.9%
[zebra]   gate/up       2370.4 ms   14.8%
[zebra]   down          1371.9 ms    8.6%
[zebra]   logits           3.6 ms    0.0%
```

## Scorecard cells (Zebra vs mlx-lm, medians of 3 each)

### tile-b512
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.76 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.76 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.84 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.84 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1642.5 | 1966.8 | 0.84 | **SLOWER 16%** |
|  | Generation tok/s | 46.8 | 51.8 | 0.90 | **SLOWER 10%** |

### nax-b512
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.45 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.45 |
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.73 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.73 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1417.3 | 1946.5 | 0.73 | **SLOWER 27%** |
|  | Generation tok/s | 46.9 | 52.0 | 0.90 | **SLOWER 10%** |

### nax-b1024
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.44 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.44 |
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.71 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.71 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.91 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1361.3 | 1920.3 | 0.71 | **SLOWER 29%** |
|  | Generation tok/s | 46.8 | 51.4 | 0.91 | **SLOWER 9%** |

### nax-b2048
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.42 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.42 |
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.69 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.69 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1358.5 | 1972.5 | 0.69 | **SLOWER 31%** |
|  | Generation tok/s | 46.9 | 51.9 | 0.90 | **SLOWER 10%** |

done 2026-12-06T07:00:44Z
