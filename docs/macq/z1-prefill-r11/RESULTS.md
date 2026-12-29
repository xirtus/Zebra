# Z1 round 11 (2026-12-10T09:12:28Z)
commit: a192e82; swap: total = 5120.00M  used = 4052.75M  free = 1067.25M  (encrypted)

## Attention kernels alone (512 queries, 24/8 heads, width 128, one layer)
```
kernel              keys before  GPU ms   TFLOPS  max threads  max|diff|
attend_tile_128               0    1.115     1.44         1024  0.0000
attend_naxs_128               0    0.890     1.81         1024  0.0001
attend_naxg_128               0    0.947     1.70         1024  0.0001
attend_tile_128            3072    2.745     7.63         1024  0.0000
attend_naxs_128            3072    2.708     7.73         1024  0.0000
attend_naxg_128            3072    2.643     7.92         1024  0.0000
attend_tile_128           11264   10.512     6.90         1024  0.0000
attend_naxs_128           11264    9.510     7.62         1024  0.0000
attend_naxg_128           11264    9.060     8.00         1024  0.0000
```

## Metal tests
- naxs: test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 6.70s
- naxg: test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 3.23s

## Same text: greedy 48 tokens, naxs vs naxg
- ~4000: same text
- ~14000: same text

## Pass timelines at ~14k (ZEBRA_PASS_LOG=1)

### naxg
```
[zebra] pass at 0, 128 tokens: encode 0.93 ms, gpu 78.07 ms, wall 137.16 ms (+0.00 ms before)
[zebra] pass at 0, 512 tokens: encode 0.25 ms, gpu 304.29 ms, wall 492.14 ms (+57.31 ms before)
[zebra] pass at 512, 512 tokens: encode 0.38 ms, gpu 312.51 ms, wall 315.15 ms (+34.78 ms before)
[zebra] pass at 1024, 512 tokens: encode 0.24 ms, gpu 367.52 ms, wall 452.52 ms (+5.46 ms before)
[zebra] pass at 1536, 512 tokens: encode 0.23 ms, gpu 325.10 ms, wall 343.26 ms (+4.92 ms before)
[zebra] pass at 2048, 512 tokens: encode 0.58 ms, gpu 345.03 ms, wall 361.07 ms (+6.57 ms before)
[zebra] pass at 2560, 512 tokens: encode 1.19 ms, gpu 364.16 ms, wall 366.23 ms (+30.27 ms before)
[zebra] pass at 3072, 512 tokens: encode 0.20 ms, gpu 378.65 ms, wall 379.05 ms (+3.23 ms before)
[zebra] pass at 3584, 512 tokens: encode 0.21 ms, gpu 429.12 ms, wall 465.57 ms (+2.66 ms before)
[zebra] pass at 4096, 512 tokens: encode 28.73 ms, gpu 392.80 ms, wall 430.04 ms (+15.71 ms before)
[zebra] pass at 4608, 512 tokens: encode 0.30 ms, gpu 398.58 ms, wall 877.13 ms (+44.10 ms before)
[zebra] pass at 5120, 512 tokens: encode 41.51 ms, gpu 415.53 ms, wall 480.83 ms (+26.11 ms before)
[zebra] pass at 5632, 512 tokens: encode 0.70 ms, gpu 420.38 ms, wall 903.46 ms (+44.61 ms before)
[zebra] pass at 6144, 512 tokens: encode 0.33 ms, gpu 436.71 ms, wall 471.02 ms (+114.55 ms before)
[zebra] pass at 6656, 512 tokens: encode 5.49 ms, gpu 450.58 ms, wall 497.36 ms (+9.45 ms before)
[zebra] pass at 7168, 512 tokens: encode 0.23 ms, gpu 463.63 ms, wall 468.43 ms (+57.45 ms before)
[zebra] pass at 7680, 512 tokens: encode 0.45 ms, gpu 484.50 ms, wall 510.41 ms (+3.20 ms before)
[zebra] pass at 8192, 512 tokens: encode 0.23 ms, gpu 491.69 ms, wall 552.58 ms (+56.18 ms before)
[zebra] pass at 8704, 512 tokens: encode 1.11 ms, gpu 492.80 ms, wall 538.17 ms (+22.23 ms before)
[zebra] pass at 9216, 512 tokens: encode 2.16 ms, gpu 522.37 ms, wall 527.22 ms (+16.43 ms before)
[zebra] pass at 9728, 512 tokens: encode 0.23 ms, gpu 565.88 ms, wall 571.65 ms (+8.71 ms before)
[zebra] pass at 10240, 512 tokens: encode 0.25 ms, gpu 533.66 ms, wall 542.58 ms (+25.22 ms before)
[zebra] pass at 10752, 512 tokens: encode 0.32 ms, gpu 549.34 ms, wall 553.45 ms (+5.79 ms before)
[zebra] pass at 11264, 512 tokens: encode 1.55 ms, gpu 582.59 ms, wall 706.68 ms (+3.31 ms before)
[zebra] pass at 11776, 203 tokens: encode 1.14 ms, gpu 258.81 ms, wall 302.56 ms (+52.96 ms before)
[zebra] prompt 11979 tokens in 12.71s (942.3 tok/s) · generated 0 in 0.20s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
```

### naxs
```
[zebra] pass at 0, 128 tokens: encode 0.83 ms, gpu 78.00 ms, wall 258.61 ms (+0.00 ms before)
[zebra] pass at 0, 512 tokens: encode 0.25 ms, gpu 311.23 ms, wall 812.04 ms (+94.54 ms before)
[zebra] pass at 512, 512 tokens: encode 0.73 ms, gpu 343.57 ms, wall 355.81 ms (+4.84 ms before)
[zebra] pass at 1024, 512 tokens: encode 0.40 ms, gpu 347.17 ms, wall 348.19 ms (+6.23 ms before)
[zebra] pass at 1536, 512 tokens: encode 0.31 ms, gpu 359.08 ms, wall 361.01 ms (+5.09 ms before)
[zebra] pass at 2048, 512 tokens: encode 0.26 ms, gpu 350.61 ms, wall 351.52 ms (+18.31 ms before)
[zebra] pass at 2560, 512 tokens: encode 0.23 ms, gpu 360.07 ms, wall 360.67 ms (+2.81 ms before)
[zebra] pass at 3072, 512 tokens: encode 0.73 ms, gpu 405.60 ms, wall 406.84 ms (+9.80 ms before)
[zebra] pass at 3584, 512 tokens: encode 0.22 ms, gpu 415.35 ms, wall 415.83 ms (+3.12 ms before)
[zebra] pass at 4096, 512 tokens: encode 0.23 ms, gpu 426.24 ms, wall 426.70 ms (+3.44 ms before)
[zebra] pass at 4608, 512 tokens: encode 0.19 ms, gpu 440.80 ms, wall 441.25 ms (+2.65 ms before)
[zebra] pass at 5120, 512 tokens: encode 0.20 ms, gpu 458.24 ms, wall 458.68 ms (+2.73 ms before)
[zebra] pass at 5632, 512 tokens: encode 0.23 ms, gpu 464.26 ms, wall 464.71 ms (+2.86 ms before)
[zebra] pass at 6144, 512 tokens: encode 0.22 ms, gpu 478.82 ms, wall 479.33 ms (+3.21 ms before)
[zebra] pass at 6656, 512 tokens: encode 0.21 ms, gpu 495.22 ms, wall 495.68 ms (+2.70 ms before)
[zebra] pass at 7168, 512 tokens: encode 0.21 ms, gpu 511.51 ms, wall 511.97 ms (+2.91 ms before)
[zebra] pass at 7680, 512 tokens: encode 0.26 ms, gpu 521.90 ms, wall 522.59 ms (+2.86 ms before)
[zebra] pass at 8192, 512 tokens: encode 0.21 ms, gpu 539.06 ms, wall 539.56 ms (+4.40 ms before)
[zebra] pass at 8704, 512 tokens: encode 0.21 ms, gpu 546.96 ms, wall 547.52 ms (+3.04 ms before)
[zebra] pass at 9216, 512 tokens: encode 0.20 ms, gpu 567.37 ms, wall 567.82 ms (+3.01 ms before)
[zebra] pass at 9728, 512 tokens: encode 0.20 ms, gpu 578.84 ms, wall 579.29 ms (+2.91 ms before)
[zebra] pass at 10240, 512 tokens: encode 0.23 ms, gpu 589.69 ms, wall 590.20 ms (+2.94 ms before)
[zebra] pass at 10752, 512 tokens: encode 0.28 ms, gpu 608.57 ms, wall 609.08 ms (+3.01 ms before)
[zebra] pass at 11264, 512 tokens: encode 0.20 ms, gpu 620.59 ms, wall 621.03 ms (+2.81 ms before)
[zebra] pass at 11776, 203 tokens: encode 0.27 ms, gpu 285.57 ms, wall 323.48 ms (+2.23 ms before)
[zebra] prompt 11979 tokens in 11.69s (1024.3 tok/s) · generated 0 in 0.06s (0.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone
```

## Scorecard 4k / 14k (swap now: total = 5120.00M  used = 4048.75M  free = 1071.25M  (encrypted))
