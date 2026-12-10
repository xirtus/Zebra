# Z1 round 9 (2026-12-06T14:36:37Z)
commit: 2da6ed7; swap: total = 11264.00M  used = 10258.94M  free = 1005.06M  (encrypted)

## Metal tests
- fuse=1: test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 3.79s
- fuse=0: test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 3.01s

## Same text: greedy 48 tokens, fused vs not (should be identical: same arithmetic)
- ~4000: same text
- ~14000: same text

## GPU time per kernel class, ~4k prompt (ZEBRA_METAL_PROFILE=1: each class in its own command buffers)

### fuse=1
```
[zebra] Metal profile: 2 passes, 129 tokens, 0.244 s of GPU time (each class in its own command buffers)
[zebra]   norm             3.1 ms    1.3%
[zebra]   q/k/v           38.1 ms   15.6%
[zebra]   rope+store       1.4 ms    0.6%
[zebra]   attention        3.9 ms    1.6%
[zebra]   out proj        23.3 ms    9.6%
[zebra]   gate/up        107.3 ms   44.0%
[zebra]   down            58.9 ms   24.1%
[zebra]   logits           8.0 ms    3.3%
[zebra] Metal profile: 8 passes, 3439 tokens, 1.785 s of GPU time (each class in its own command buffers)
[zebra]   norm            25.0 ms    1.4%
[zebra]   q/k/v          244.4 ms   13.7%
[zebra]   rope+store      18.2 ms    1.0%
[zebra]   attention      231.6 ms   13.0%
[zebra]   out proj       148.3 ms    8.3%
[zebra]   gate/up        740.5 ms   41.5%
[zebra]   down           373.8 ms   20.9%
[zebra]   logits           3.5 ms    0.2%
```

### fuse=0
```
[zebra] Metal profile: 2 passes, 129 tokens, 0.261 s of GPU time (each class in its own command buffers)
[zebra]   norm             3.3 ms    1.2%
[zebra]   q/k/v           40.6 ms   15.5%
[zebra]   rope+store       1.5 ms    0.6%
[zebra]   attention        4.2 ms    1.6%
[zebra]   out proj        23.3 ms    8.9%
[zebra]   gate/up        114.3 ms   43.7%
[zebra]   down            65.9 ms   25.2%
[zebra]   logits           8.4 ms    3.2%
[zebra] Metal profile: 8 passes, 3439 tokens, 1.919 s of GPU time (each class in its own command buffers)
[zebra]   norm            25.1 ms    1.3%
[zebra]   q/k/v          253.8 ms   13.2%
[zebra]   rope+store      18.1 ms    0.9%
[zebra]   attention      243.0 ms   12.7%
[zebra]   out proj       154.7 ms    8.1%
[zebra]   gate/up        778.8 ms   40.6%
[zebra]   down           441.7 ms   23.0%
[zebra]   logits           3.4 ms    0.2%
```

## Pass timelines (ZEBRA_PASS_LOG=1)

### ~4000 fuse1
```
[zebra] pass at 0, 128 tokens: encode 1.68 ms, gpu 65.84 ms, wall 130.86 ms (+0.00 ms before)
[zebra] pass at 0, 512 tokens: encode 0.63 ms, gpu 245.17 ms, wall 278.42 ms (+93.28 ms before)
[zebra] pass at 512, 512 tokens: encode 0.62 ms, gpu 252.41 ms, wall 254.00 ms (+8.10 ms before)
[zebra] pass at 1024, 512 tokens: encode 0.62 ms, gpu 264.58 ms, wall 266.14 ms (+8.10 ms before)
[zebra] pass at 1536, 512 tokens: encode 0.61 ms, gpu 276.26 ms, wall 277.87 ms (+8.19 ms before)
[zebra] pass at 2048, 512 tokens: encode 0.61 ms, gpu 286.63 ms, wall 288.15 ms (+8.19 ms before)
[zebra] pass at 2560, 512 tokens: encode 0.62 ms, gpu 297.56 ms, wall 299.07 ms (+8.18 ms before)
[zebra] pass at 3072, 366 tokens: encode 0.57 ms, gpu 227.89 ms, wall 235.59 ms (+5.89 ms before)
[zebra] prompt 3438 tokens in 1.97s (1745.0 tok/s) · generated 0 in 0.02s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
```

### ~4000 fuse0
```
[zebra] pass at 0, 128 tokens: encode 1.73 ms, gpu 67.47 ms, wall 131.21 ms (+0.00 ms before)
[zebra] pass at 0, 512 tokens: encode 0.71 ms, gpu 252.67 ms, wall 287.81 ms (+81.37 ms before)
[zebra] pass at 512, 512 tokens: encode 0.69 ms, gpu 258.84 ms, wall 260.41 ms (+8.09 ms before)
[zebra] pass at 1024, 512 tokens: encode 0.66 ms, gpu 270.58 ms, wall 272.17 ms (+8.29 ms before)
[zebra] pass at 1536, 512 tokens: encode 0.68 ms, gpu 281.23 ms, wall 282.78 ms (+8.10 ms before)
[zebra] pass at 2048, 512 tokens: encode 0.68 ms, gpu 292.09 ms, wall 293.73 ms (+8.08 ms before)
[zebra] pass at 2560, 512 tokens: encode 0.68 ms, gpu 302.28 ms, wall 303.90 ms (+8.29 ms before)
[zebra] pass at 3072, 366 tokens: encode 0.69 ms, gpu 231.12 ms, wall 238.91 ms (+5.85 ms before)
[zebra] prompt 3438 tokens in 2.01s (1714.2 tok/s) · generated 0 in 0.02s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
```

### ~4000 fuse1-noreserve
```
[zebra] pass at 0, 128 tokens: encode 0.72 ms, gpu 65.42 ms, wall 108.69 ms (+0.00 ms before)
[zebra] pass at 0, 512 tokens: encode 0.22 ms, gpu 236.29 ms, wall 240.44 ms (+49.62 ms before)
[zebra] pass at 512, 512 tokens: encode 0.31 ms, gpu 252.29 ms, wall 253.46 ms (+3.19 ms before)
[zebra] pass at 1024, 512 tokens: encode 0.24 ms, gpu 260.04 ms, wall 265.65 ms (+44.20 ms before)
[zebra] pass at 1536, 512 tokens: encode 0.24 ms, gpu 274.25 ms, wall 275.22 ms (+2.84 ms before)
[zebra] pass at 2048, 512 tokens: encode 0.24 ms, gpu 287.14 ms, wall 311.13 ms (+75.18 ms before)
[zebra] pass at 2560, 512 tokens: encode 0.61 ms, gpu 292.60 ms, wall 294.09 ms (+8.17 ms before)
[zebra] pass at 3072, 366 tokens: encode 0.63 ms, gpu 224.77 ms, wall 232.38 ms (+5.89 ms before)
[zebra] prompt 3438 tokens in 2.02s (1703.6 tok/s) · generated 0 in 0.04s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
```

### ~14000 fuse1
```
[zebra] pass at 0, 128 tokens: encode 0.71 ms, gpu 65.33 ms, wall 101.58 ms (+0.00 ms before)
[zebra] pass at 0, 512 tokens: encode 0.63 ms, gpu 239.13 ms, wall 342.57 ms (+126.52 ms before)
[zebra] pass at 512, 512 tokens: encode 0.57 ms, gpu 247.10 ms, wall 248.46 ms (+8.12 ms before)
[zebra] pass at 1024, 512 tokens: encode 0.61 ms, gpu 259.96 ms, wall 261.52 ms (+8.26 ms before)
[zebra] pass at 1536, 512 tokens: encode 0.21 ms, gpu 275.23 ms, wall 276.01 ms (+2.78 ms before)
[zebra] pass at 2048, 512 tokens: encode 0.64 ms, gpu 283.20 ms, wall 284.74 ms (+8.33 ms before)
[zebra] pass at 2560, 512 tokens: encode 0.63 ms, gpu 292.98 ms, wall 294.57 ms (+8.47 ms before)
[zebra] pass at 3072, 512 tokens: encode 0.31 ms, gpu 303.20 ms, wall 304.40 ms (+8.17 ms before)
[zebra] pass at 3584, 512 tokens: encode 0.61 ms, gpu 313.81 ms, wall 315.30 ms (+8.25 ms before)
[zebra] pass at 4096, 512 tokens: encode 0.62 ms, gpu 324.24 ms, wall 325.76 ms (+8.26 ms before)
[zebra] pass at 4608, 512 tokens: encode 0.61 ms, gpu 334.14 ms, wall 335.65 ms (+8.17 ms before)
[zebra] pass at 5120, 512 tokens: encode 0.60 ms, gpu 344.66 ms, wall 346.14 ms (+8.30 ms before)
[zebra] pass at 5632, 512 tokens: encode 0.60 ms, gpu 355.32 ms, wall 356.77 ms (+8.14 ms before)
[zebra] pass at 6144, 512 tokens: encode 0.24 ms, gpu 368.12 ms, wall 369.11 ms (+2.66 ms before)
[zebra] pass at 6656, 512 tokens: encode 0.62 ms, gpu 377.04 ms, wall 378.56 ms (+8.15 ms before)
[zebra] pass at 7168, 512 tokens: encode 0.59 ms, gpu 386.98 ms, wall 388.47 ms (+8.13 ms before)
[zebra] pass at 7680, 512 tokens: encode 0.61 ms, gpu 397.17 ms, wall 398.75 ms (+8.22 ms before)
[zebra] pass at 8192, 512 tokens: encode 0.61 ms, gpu 408.05 ms, wall 409.52 ms (+8.11 ms before)
[zebra] pass at 8704, 512 tokens: encode 0.30 ms, gpu 419.14 ms, wall 420.26 ms (+3.16 ms before)
[zebra] pass at 9216, 512 tokens: encode 0.62 ms, gpu 431.23 ms, wall 432.79 ms (+8.16 ms before)
[zebra] pass at 9728, 512 tokens: encode 0.66 ms, gpu 439.46 ms, wall 441.05 ms (+8.29 ms before)
[zebra] pass at 10240, 512 tokens: encode 0.61 ms, gpu 451.54 ms, wall 453.14 ms (+8.13 ms before)
[zebra] pass at 10752, 512 tokens: encode 0.62 ms, gpu 462.34 ms, wall 463.96 ms (+8.09 ms before)
[zebra] pass at 11264, 512 tokens: encode 0.62 ms, gpu 473.55 ms, wall 475.15 ms (+8.35 ms before)
[zebra] pass at 11776, 203 tokens: encode 0.61 ms, gpu 227.33 ms, wall 235.13 ms (+3.80 ms before)
[zebra] prompt 11979 tokens in 8.76s (1366.9 tok/s) · generated 0 in 0.05s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
```

### ~14000 fuse0
```
[zebra] pass at 0, 128 tokens: encode 1.73 ms, gpu 68.16 ms, wall 123.81 ms (+0.00 ms before)
[zebra] pass at 0, 512 tokens: encode 0.67 ms, gpu 250.40 ms, wall 357.10 ms (+122.74 ms before)
[zebra] pass at 512, 512 tokens: encode 0.32 ms, gpu 258.94 ms, wall 260.06 ms (+2.99 ms before)
[zebra] pass at 1024, 512 tokens: encode 0.64 ms, gpu 271.65 ms, wall 273.07 ms (+8.10 ms before)
[zebra] pass at 1536, 512 tokens: encode 0.56 ms, gpu 282.49 ms, wall 283.97 ms (+4.85 ms before)
[zebra] pass at 2048, 512 tokens: encode 0.68 ms, gpu 292.40 ms, wall 294.01 ms (+8.33 ms before)
[zebra] pass at 2560, 512 tokens: encode 0.68 ms, gpu 303.16 ms, wall 304.76 ms (+8.19 ms before)
[zebra] pass at 3072, 512 tokens: encode 0.32 ms, gpu 314.84 ms, wall 315.95 ms (+3.01 ms before)
[zebra] pass at 3584, 512 tokens: encode 0.71 ms, gpu 324.50 ms, wall 326.17 ms (+8.13 ms before)
[zebra] pass at 4096, 512 tokens: encode 0.69 ms, gpu 335.00 ms, wall 336.63 ms (+8.19 ms before)
[zebra] pass at 4608, 512 tokens: encode 0.30 ms, gpu 346.49 ms, wall 347.65 ms (+3.57 ms before)
[zebra] pass at 5120, 512 tokens: encode 0.67 ms, gpu 356.42 ms, wall 358.02 ms (+8.33 ms before)
[zebra] pass at 5632, 512 tokens: encode 0.67 ms, gpu 365.83 ms, wall 367.39 ms (+8.11 ms before)
[zebra] pass at 6144, 512 tokens: encode 0.68 ms, gpu 377.75 ms, wall 379.41 ms (+8.12 ms before)
[zebra] pass at 6656, 512 tokens: encode 0.68 ms, gpu 386.95 ms, wall 388.58 ms (+8.31 ms before)
[zebra] pass at 7168, 512 tokens: encode 0.69 ms, gpu 397.30 ms, wall 398.94 ms (+8.54 ms before)
[zebra] pass at 7680, 512 tokens: encode 0.35 ms, gpu 408.15 ms, wall 409.35 ms (+4.38 ms before)
[zebra] pass at 8192, 512 tokens: encode 0.68 ms, gpu 419.76 ms, wall 421.41 ms (+8.14 ms before)
[zebra] pass at 8704, 512 tokens: encode 0.68 ms, gpu 431.38 ms, wall 432.98 ms (+8.15 ms before)
[zebra] pass at 9216, 512 tokens: encode 0.26 ms, gpu 440.42 ms, wall 441.34 ms (+2.68 ms before)
[zebra] pass at 9728, 512 tokens: encode 0.26 ms, gpu 451.03 ms, wall 452.02 ms (+2.67 ms before)
[zebra] pass at 10240, 512 tokens: encode 0.69 ms, gpu 463.51 ms, wall 465.17 ms (+8.23 ms before)
[zebra] pass at 10752, 512 tokens: encode 0.69 ms, gpu 471.52 ms, wall 473.17 ms (+8.12 ms before)
[zebra] pass at 11264, 512 tokens: encode 0.67 ms, gpu 483.23 ms, wall 484.82 ms (+8.39 ms before)
[zebra] pass at 11776, 203 tokens: encode 0.66 ms, gpu 230.84 ms, wall 238.38 ms (+3.72 ms before)
[zebra] prompt 11979 tokens in 9.00s (1331.1 tok/s) · generated 0 in 0.05s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
```

### ~14000 fuse1-noreserve
```
[zebra] pass at 0, 128 tokens: encode 1.69 ms, gpu 66.67 ms, wall 130.06 ms (+0.00 ms before)
[zebra] pass at 0, 512 tokens: encode 0.64 ms, gpu 247.78 ms, wall 259.05 ms (+126.85 ms before)
[zebra] pass at 512, 512 tokens: encode 0.60 ms, gpu 257.00 ms, wall 258.50 ms (+8.17 ms before)
[zebra] pass at 1024, 512 tokens: encode 0.62 ms, gpu 273.01 ms, wall 287.60 ms (+53.91 ms before)
[zebra] pass at 1536, 512 tokens: encode 0.61 ms, gpu 278.44 ms, wall 280.05 ms (+8.32 ms before)
[zebra] pass at 2048, 512 tokens: encode 0.23 ms, gpu 292.43 ms, wall 307.56 ms (+68.26 ms before)
[zebra] pass at 2560, 512 tokens: encode 0.62 ms, gpu 298.83 ms, wall 300.34 ms (+8.32 ms before)
[zebra] pass at 3072, 512 tokens: encode 0.63 ms, gpu 308.34 ms, wall 309.94 ms (+8.17 ms before)
[zebra] pass at 3584, 512 tokens: encode 0.62 ms, gpu 319.15 ms, wall 320.75 ms (+8.11 ms before)
[zebra] pass at 4096, 512 tokens: encode 0.63 ms, gpu 330.08 ms, wall 360.62 ms (+161.98 ms before)
[zebra] pass at 4608, 512 tokens: encode 0.62 ms, gpu 337.99 ms, wall 339.57 ms (+8.15 ms before)
[zebra] pass at 5120, 512 tokens: encode 0.66 ms, gpu 350.38 ms, wall 351.95 ms (+8.16 ms before)
[zebra] pass at 5632, 512 tokens: encode 0.54 ms, gpu 359.66 ms, wall 361.10 ms (+8.08 ms before)
[zebra] pass at 6144, 512 tokens: encode 0.60 ms, gpu 370.85 ms, wall 372.46 ms (+8.15 ms before)
[zebra] pass at 6656, 512 tokens: encode 0.62 ms, gpu 380.05 ms, wall 381.63 ms (+8.15 ms before)
[zebra] pass at 7168, 512 tokens: encode 0.37 ms, gpu 392.18 ms, wall 393.35 ms (+5.53 ms before)
[zebra] pass at 7680, 512 tokens: encode 0.57 ms, gpu 403.36 ms, wall 404.69 ms (+8.14 ms before)
[zebra] pass at 8192, 512 tokens: encode 0.63 ms, gpu 406.58 ms, wall 510.07 ms (+280.48 ms before)
[zebra] pass at 8704, 512 tokens: encode 0.41 ms, gpu 417.79 ms, wall 419.12 ms (+5.22 ms before)
[zebra] pass at 9216, 512 tokens: encode 0.61 ms, gpu 430.18 ms, wall 431.78 ms (+8.25 ms before)
[zebra] pass at 9728, 512 tokens: encode 0.63 ms, gpu 442.60 ms, wall 444.20 ms (+8.20 ms before)
[zebra] pass at 10240, 512 tokens: encode 0.61 ms, gpu 451.58 ms, wall 453.18 ms (+8.14 ms before)
[zebra] pass at 10752, 512 tokens: encode 0.58 ms, gpu 459.47 ms, wall 460.82 ms (+8.09 ms before)
[zebra] pass at 11264, 512 tokens: encode 0.58 ms, gpu 473.48 ms, wall 474.87 ms (+8.16 ms before)
[zebra] pass at 11776, 203 tokens: encode 0.58 ms, gpu 228.46 ms, wall 237.73 ms (+3.75 ms before)
[zebra] prompt 11979 tokens in 9.47s (1265.2 tok/s) · generated 0 in 0.09s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
```

## Scorecard 4k / 14k

### fuse=1 (before: swap total = 8192.00M  used = 7455.12M  free = 736.88M  (encrypted); free pages 319767.)
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1838.8 | 1994.9 | 0.92 | **SLOWER 8%** |
|  | Generation tok/s | 47.9 | 52.8 | 0.91 | **SLOWER 9%** |
|  | First token, s | 1.870 | 1.723 | 0.92 | **SLOWER 8%** |
|  | Peak memory, GiB | 2.240 | 3.055 | 1.36 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 1412.6 | 1537.6 | 0.92 | **SLOWER 8%** |
|  | Generation tok/s | 22.3 | 37.4 | 0.60 | **SLOWER 40%** |
|  | First token, s | 8.480 | 7.791 | 0.92 | **SLOWER 8%** |
|  | Peak memory, GiB | 3.167 | 4.672 | 1.48 |  |

### fuse=0 (before: swap total = 8192.00M  used = 7295.12M  free = 896.88M  (encrypted); free pages 324114.)
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1803.7 | 1992.3 | 0.91 | **SLOWER 9%** |
|  | Generation tok/s | 47.9 | 53.1 | 0.90 | **SLOWER 10%** |
|  | First token, s | 1.906 | 1.726 | 0.91 | **SLOWER 9%** |
|  | Peak memory, GiB | 2.240 | 3.059 | 1.37 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 1381.6 | 1547.1 | 0.89 | **SLOWER 11%** |
|  | Generation tok/s | 22.4 | 37.3 | 0.60 | **SLOWER 40%** |
|  | First token, s | 8.670 | 7.743 | 0.89 | **SLOWER 11%** |
|  | Peak memory, GiB | 3.167 | 4.672 | 1.48 |  |

done 2026-12-06T14:45:18Z
