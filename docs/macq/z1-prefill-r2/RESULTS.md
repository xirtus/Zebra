# Z1 round 2 (2026-12-06T04:50:34Z)
commit: cb22d2f
machine: Apple M5, 27.0.1, 16 GB

## Metal tests
- tile: test result: FAILED. 6 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 70.73s
thread 'staged_prompt_kernels_match_the_reference' (140165948) panicked at crates/zebra-metal/tests/metal.rs:66:19:
- nax: test result: FAILED. 6 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 67.48s
thread 'staged_prompt_kernels_match_the_reference' (140168641) panicked at crates/zebra-metal/tests/metal.rs:66:19:
- mppw-nax: test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 56.61s
skipped: s64: prefill.metal did not compile on this system (run with ZEBRA_METAL_GEMM=s64 to see why)
skipped: s64: prefill.metal did not compile on this system (run with ZEBRA_METAL_GEMM=s64 to see why)
skipped: s64: prefill.metal did not compile on this system (run with ZEBRA_METAL_GEMM=s64 to see why)
skipped: s64: prefill.metal did not compile on this system (run with ZEBRA_METAL_GEMM=s64 to see why)
skipped: s64: prefill.metal did not compile on this system (run with ZEBRA_METAL_GEMM=s64 to see why)

mlx: /Users/xmacbookm5/Projects/Sex/sexwork/zebra-lora-venv/bin (mlx 0.32.5 mlx-lm 0.32.2); model: /Users/xmacbookm5/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e/

## Same text: greedy 48 tokens, tile vs nax
- ~4000: same text
- ~14000: same text

## GPU profile per kernel class (one prompt pass, -n 1)

### ~4000 tokens, tile
```
[zebra] prompt 3438 tokens in 5.27s (652.3 tok/s) · generated 0 in 0.08s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 28 passes, 3439 tokens, 3.378 s of GPU time (each class in its own command buffers)
[zebra]   norm            33.6 ms    1.0%
[zebra]   q/k/v          503.3 ms   14.9%
[zebra]   rope+store      22.1 ms    0.7%
[zebra]   attention      479.7 ms   14.2%
[zebra]   out proj       286.2 ms    8.5%
[zebra]   gate/up       1289.7 ms   38.2%
[zebra]   down           759.1 ms   22.5%
[zebra]   logits           4.6 ms    0.1%
```

### ~4000 tokens, nax
```
[zebra] prompt 3438 tokens in 5.57s (617.1 tok/s) · generated 0 in 0.09s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 28 passes, 3439 tokens, 3.656 s of GPU time (each class in its own command buffers)
[zebra]   norm            36.0 ms    1.0%
[zebra]   q/k/v          546.2 ms   14.9%
[zebra]   rope+store      23.6 ms    0.6%
[zebra]   attention      501.5 ms   13.7%
[zebra]   out proj       313.2 ms    8.6%
[zebra]   gate/up       1403.1 ms   38.4%
[zebra]   down           826.9 ms   22.6%
[zebra]   logits           5.3 ms    0.1%
```

### ~14000 tokens, tile
```
[zebra] prompt 11979 tokens in 18.09s (662.3 tok/s) · generated 0 in 0.09s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 95 passes, 11980 tokens, 11.975 s of GPU time (each class in its own command buffers)
[zebra]   norm            93.7 ms    0.8%
[zebra]   q/k/v         1382.4 ms   11.5%
[zebra]   rope+store      63.1 ms    0.5%
[zebra]   attention     4047.7 ms   33.8%
[zebra]   out proj       782.9 ms    6.5%
[zebra]   gate/up       3515.1 ms   29.4%
[zebra]   down          2086.9 ms   17.4%
[zebra]   logits           3.5 ms    0.0%
```

### ~14000 tokens, nax
```
[zebra] prompt 11979 tokens in 18.52s (646.9 tok/s) · generated 0 in 0.09s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
[zebra] Metal profile: 95 passes, 11980 tokens, 12.382 s of GPU time (each class in its own command buffers)
[zebra]   norm            94.1 ms    0.8%
[zebra]   q/k/v         1428.2 ms   11.5%
[zebra]   rope+store      62.7 ms    0.5%
[zebra]   attention     4157.0 ms   33.6%
[zebra]   out proj       811.1 ms    6.6%
[zebra]   gate/up       3651.3 ms   29.5%
[zebra]   down          2173.7 ms   17.6%
[zebra]   logits           3.4 ms    0.0%
```

## Scorecard cells (Zebra vs mlx-lm, medians of 3 each)

### tile-b512
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.65 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.65 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.70 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.70 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1403.1 | 2017.7 | 0.70 | **SLOWER 30%** |
|  | Generation tok/s | 47.4 | 52.8 | 0.90 | **SLOWER 10%** |

### nax-b512
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.66 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.66 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.69 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.69 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1377.2 | 1989.9 | 0.69 | **SLOWER 31%** |
|  | Generation tok/s | 47.5 | 52.8 | 0.90 | **SLOWER 10%** |

### nax-b1024
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.67 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.67 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.69 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.69 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1368.3 | 1973.7 | 0.69 | **SLOWER 31%** |
|  | Generation tok/s | 47.6 | 52.7 | 0.90 | **SLOWER 10%** |

### nax-b2048
| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.65 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.65 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.68 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.68 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1338.6 | 1965.1 | 0.68 | **SLOWER 32%** |
|  | Generation tok/s | 47.2 | 52.7 | 0.90 | **SLOWER 10%** |

done 2026-12-06T05:11:15Z
