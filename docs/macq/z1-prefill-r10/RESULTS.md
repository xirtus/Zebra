# Z1 round 10 (2026-12-06T15:55:38Z)
commit: af433ef; swap: total = 8192.00M  used = 6806.31M  free = 1385.69M  (encrypted)

## Pass timeline ~4k (ZEBRA_PASS_LOG=1)
```
[zebra] pass at 0, 128 tokens: encode 1.86 ms, gpu 62.99 ms, wall 198.37 ms (+0.00 ms before)
[zebra] pass at 0, 512 tokens: encode 0.65 ms, gpu 211.05 ms, wall 248.21 ms (+78.52 ms before)
[zebra] pass at 512, 512 tokens: encode 0.63 ms, gpu 215.05 ms, wall 216.70 ms (+7.89 ms before)
[zebra] pass at 1024, 512 tokens: encode 0.61 ms, gpu 226.68 ms, wall 228.24 ms (+7.89 ms before)
[zebra] pass at 1536, 512 tokens: encode 0.62 ms, gpu 236.29 ms, wall 237.90 ms (+7.88 ms before)
[zebra] pass at 2048, 512 tokens: encode 0.65 ms, gpu 246.01 ms, wall 247.59 ms (+8.20 ms before)
[zebra] pass at 2560, 512 tokens: encode 0.61 ms, gpu 255.76 ms, wall 257.26 ms (+8.16 ms before)
[zebra] pass at 3072, 366 tokens: encode 0.64 ms, gpu 196.62 ms, wall 206.41 ms (+5.89 ms before)
[zebra] prompt 3438 tokens in 1.70s (2022.7 tok/s) · generated 0 in 0.02s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
```

## Scorecard 4k / 14k (before: swap total = 8192.00M  used = 6806.31M  free = 1385.69M  (encrypted); free pages 368578.)
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1966.9 | 2048.9 | 0.96 | **SLOWER 4%** |
|  | Generation tok/s | 48.4 | 53.2 | 0.91 | **SLOWER 9%** |
|  | First token, s | 1.748 | 1.678 | 0.96 | **SLOWER 4%** |
|  | Peak memory, GiB | 2.240 | 3.059 | 1.37 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 1408.9 | 1568.3 | 0.90 | **SLOWER 10%** |
|  | Generation tok/s | 22.4 | 37.4 | 0.60 | **SLOWER 40%** |
|  | First token, s | 8.502 | 7.638 | 0.90 | **SLOWER 10%** |
|  | Peak memory, GiB | 3.167 | 4.671 | 1.47 |  |

done 2026-12-06T15:59:33Z
