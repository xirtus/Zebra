# Z1 round 8 (2026-12-06T14:13:08Z)
commit: 76f648c; swap: total = 6144.00M  used = 4405.88M  free = 1738.12M  (encrypted)

## Attention kernels alone (512 queries, 24/8 heads, width 128, one layer)
```
kernel              keys before  GPU ms   TFLOPS  max threads  max|diff|
attend_tile_128               0    1.130     1.43         1024  0.0000
attend_naxs_128               0    0.883     1.82         1024  0.0001
attend_tile_128            3072    2.268     9.23         1024  0.0000
attend_naxs_128            3072    2.010    10.42         1024  0.0000
attend_tile_128           11264    8.737     8.30         1024  0.0000
attend_naxs_128           11264    7.017    10.33         1024  0.0000
```

## Metal tests
- tile: test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 5.59s
- naxs: test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 3.00s

## Same text: greedy 48 tokens, tile vs naxs
- ~4000: same text
- ~14000: same text

## Pass timelines at ~14k (ZEBRA_PASS_LOG=1)

### naxs
```
[zebra] pass at 0, 128 tokens: encode 3.08 ms, gpu 65.68 ms, wall 194.41 ms (+0.00 ms before)
[zebra] pass at 0, 512 tokens: encode 0.28 ms, gpu 243.54 ms, wall 541.51 ms (+91.97 ms before)
[zebra] pass at 512, 512 tokens: encode 0.35 ms, gpu 249.14 ms, wall 250.29 ms (+13.21 ms before)
[zebra] pass at 1024, 512 tokens: encode 0.67 ms, gpu 260.46 ms, wall 262.14 ms (+12.67 ms before)
[zebra] pass at 1536, 512 tokens: encode 0.65 ms, gpu 271.25 ms, wall 272.83 ms (+8.52 ms before)
[zebra] pass at 2048, 512 tokens: encode 0.69 ms, gpu 281.91 ms, wall 283.47 ms (+8.12 ms before)
[zebra] pass at 2560, 512 tokens: encode 0.68 ms, gpu 292.10 ms, wall 293.78 ms (+10.93 ms before)
[zebra] pass at 3072, 512 tokens: encode 0.67 ms, gpu 302.67 ms, wall 304.16 ms (+8.21 ms before)
[zebra] pass at 3584, 512 tokens: encode 0.27 ms, gpu 313.49 ms, wall 314.44 ms (+2.62 ms before)
[zebra] pass at 4096, 512 tokens: encode 0.66 ms, gpu 323.15 ms, wall 324.70 ms (+7.89 ms before)
[zebra] pass at 4608, 512 tokens: encode 0.69 ms, gpu 334.33 ms, wall 335.99 ms (+7.94 ms before)
[zebra] pass at 5120, 512 tokens: encode 0.68 ms, gpu 343.88 ms, wall 345.53 ms (+8.03 ms before)
[zebra] pass at 5632, 512 tokens: encode 0.69 ms, gpu 353.78 ms, wall 355.31 ms (+7.92 ms before)
[zebra] pass at 6144, 512 tokens: encode 0.25 ms, gpu 364.83 ms, wall 365.76 ms (+2.67 ms before)
[zebra] pass at 6656, 512 tokens: encode 0.68 ms, gpu 375.11 ms, wall 376.74 ms (+7.89 ms before)
[zebra] pass at 7168, 512 tokens: encode 0.68 ms, gpu 385.54 ms, wall 387.21 ms (+7.90 ms before)
[zebra] pass at 7680, 512 tokens: encode 0.68 ms, gpu 395.07 ms, wall 396.69 ms (+7.92 ms before)
[zebra] pass at 8192, 512 tokens: encode 0.27 ms, gpu 408.17 ms, wall 409.18 ms (+2.61 ms before)
[zebra] pass at 8704, 512 tokens: encode 0.69 ms, gpu 417.00 ms, wall 418.53 ms (+7.94 ms before)
[zebra] pass at 9216, 512 tokens: encode 0.67 ms, gpu 428.26 ms, wall 429.87 ms (+5.17 ms before)
[zebra] pass at 9728, 512 tokens: encode 0.66 ms, gpu 436.99 ms, wall 438.64 ms (+8.35 ms before)
[zebra] pass at 10240, 512 tokens: encode 0.69 ms, gpu 449.13 ms, wall 450.81 ms (+7.92 ms before)
[zebra] pass at 10752, 512 tokens: encode 0.69 ms, gpu 460.19 ms, wall 461.84 ms (+7.95 ms before)
[zebra] pass at 11264, 512 tokens: encode 0.69 ms, gpu 471.64 ms, wall 473.28 ms (+7.97 ms before)
[zebra] pass at 11776, 203 tokens: encode 0.69 ms, gpu 224.14 ms, wall 235.00 ms (+8.11 ms before)
[zebra] prompt 11979 tokens in 8.92s (1342.6 tok/s) · generated 0 in 0.05s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
```

### tile
```
[zebra] pass at 0, 128 tokens: encode 1.79 ms, gpu 66.88 ms, wall 191.55 ms (+0.00 ms before)
[zebra] pass at 0, 512 tokens: encode 0.74 ms, gpu 247.66 ms, wall 540.88 ms (+131.42 ms before)
[zebra] pass at 512, 512 tokens: encode 0.97 ms, gpu 255.32 ms, wall 257.26 ms (+23.27 ms before)
[zebra] pass at 1024, 512 tokens: encode 0.69 ms, gpu 268.31 ms, wall 269.97 ms (+11.85 ms before)
[zebra] pass at 1536, 512 tokens: encode 0.68 ms, gpu 279.65 ms, wall 281.26 ms (+10.95 ms before)
[zebra] pass at 2048, 512 tokens: encode 0.69 ms, gpu 291.45 ms, wall 293.13 ms (+7.87 ms before)
[zebra] pass at 2560, 512 tokens: encode 0.68 ms, gpu 303.05 ms, wall 304.70 ms (+10.43 ms before)
[zebra] pass at 3072, 512 tokens: encode 0.68 ms, gpu 315.35 ms, wall 317.02 ms (+7.89 ms before)
[zebra] pass at 3584, 512 tokens: encode 0.64 ms, gpu 327.81 ms, wall 329.13 ms (+7.88 ms before)
[zebra] pass at 4096, 512 tokens: encode 0.68 ms, gpu 339.59 ms, wall 341.19 ms (+8.08 ms before)
[zebra] pass at 4608, 512 tokens: encode 0.68 ms, gpu 351.83 ms, wall 353.43 ms (+7.24 ms before)
[zebra] pass at 5120, 512 tokens: encode 0.68 ms, gpu 363.98 ms, wall 365.63 ms (+7.95 ms before)
[zebra] pass at 5632, 512 tokens: encode 0.40 ms, gpu 376.97 ms, wall 378.35 ms (+7.82 ms before)
[zebra] pass at 6144, 512 tokens: encode 0.68 ms, gpu 388.97 ms, wall 390.54 ms (+7.91 ms before)
[zebra] pass at 6656, 512 tokens: encode 0.68 ms, gpu 401.89 ms, wall 403.56 ms (+7.89 ms before)
[zebra] pass at 7168, 512 tokens: encode 0.23 ms, gpu 416.39 ms, wall 417.15 ms (+6.78 ms before)
[zebra] pass at 7680, 512 tokens: encode 0.69 ms, gpu 428.23 ms, wall 429.87 ms (+8.98 ms before)
[zebra] pass at 8192, 512 tokens: encode 0.70 ms, gpu 442.28 ms, wall 443.85 ms (+8.12 ms before)
[zebra] pass at 8704, 512 tokens: encode 0.69 ms, gpu 456.06 ms, wall 457.65 ms (+8.03 ms before)
[zebra] pass at 9216, 512 tokens: encode 0.68 ms, gpu 469.59 ms, wall 471.24 ms (+7.91 ms before)
[zebra] pass at 9728, 512 tokens: encode 0.69 ms, gpu 483.48 ms, wall 485.05 ms (+5.20 ms before)
[zebra] pass at 10240, 512 tokens: encode 0.69 ms, gpu 498.19 ms, wall 500.09 ms (+7.93 ms before)
[zebra] pass at 10752, 512 tokens: encode 0.33 ms, gpu 513.12 ms, wall 514.25 ms (+5.30 ms before)
[zebra] pass at 11264, 512 tokens: encode 0.69 ms, gpu 528.44 ms, wall 530.11 ms (+7.92 ms before)
[zebra] pass at 11776, 203 tokens: encode 0.39 ms, gpu 241.88 ms, wall 247.48 ms (+6.28 ms before)
[zebra] prompt 11979 tokens in 9.56s (1252.6 tok/s) · generated 0 in 0.05s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
```

## Scorecard 4k / 14k (swap now: total = 6144.00M  used = 4405.88M  free = 1738.12M  (encrypted))

### naxs
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1721.5 | 1943.9 | 0.89 | **SLOWER 11%** |
|  | Generation tok/s | 47.0 | 52.5 | 0.89 | **SLOWER 11%** |
|  | First token, s | 1.997 | 1.769 | 0.89 | **SLOWER 11%** |
|  | Peak memory, GiB | 2.240 | 3.055 | 1.36 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 1368.2 | 1567.0 | 0.87 | **SLOWER 13%** |
|  | Generation tok/s | 22.1 | 37.3 | 0.59 | **SLOWER 41%** |
|  | First token, s | 8.755 | 7.644 | 0.87 | **SLOWER 13%** |
|  | Peak memory, GiB | 3.167 | 4.679 | 1.48 |  |

### tile
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1770.2 | 1912.7 | 0.93 | **SLOWER 7%** |
|  | Generation tok/s | 47.3 | 52.4 | 0.90 | **SLOWER 10%** |
|  | First token, s | 1.942 | 1.797 | 0.93 | **SLOWER 7%** |
|  | Peak memory, GiB | 2.240 | 3.059 | 1.37 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 1306.6 | 1567.3 | 0.83 | **SLOWER 17%** |
|  | Generation tok/s | 22.2 | 37.0 | 0.60 | **SLOWER 40%** |
|  | First token, s | 9.168 | 7.643 | 0.83 | **SLOWER 17%** |
|  | Peak memory, GiB | 3.167 | 4.674 | 1.48 |  |

done 2026-12-06T14:22:03Z
