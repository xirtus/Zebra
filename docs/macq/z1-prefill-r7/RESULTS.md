# Z1 round 7 (2026-12-06T11:31:18Z)
commit: 35ef523; swap: total = 6144.00M  used = 5162.69M  free = 981.31M  (encrypted)

## Attention kernels alone (512 queries, 24/8 heads, width 128, one layer)
```
kernel              keys before  GPU ms   TFLOPS  max threads  max|diff|
attend_tile_128               0    1.116     1.44         1024  0.0000
attend_tile64_128             0    1.832     0.88         1024  0.0001
attend_nax_128                0    1.094     1.47         1024  0.0001
attend_naxb_128               0    1.094     1.47         1024  0.0001
attend_naxf_128               0    1.091     1.48         1024  0.0004
attend_naxbf_128              0    1.092     1.47         1024  0.0004
attend_naxs_128               0    0.857     1.88         1024  0.0001
attend_tile_128            3072    2.262     9.26         1024  0.0000
attend_tile64_128          3072    3.494     5.99         1024  0.0000
attend_nax_128             3072    7.578     2.76         1024  0.0000
attend_naxb_128            3072    7.445     2.81         1024  0.0000
attend_naxf_128            3072    7.418     2.82         1024  0.0000
attend_naxbf_128           3072    7.325     2.86         1024  0.0000
attend_naxs_128            3072    2.009    10.42         1024  0.0000
attend_tile_128           11264    9.081     7.98         1024  0.0000
attend_tile64_128         11264   11.960     6.06         1024  0.0000
attend_nax_128            11264   33.658     2.15         1024  0.0000
attend_naxb_128           11264   33.869     2.14         1024  0.0000
attend_naxf_128           11264   33.777     2.15         1024  0.0000
attend_naxbf_128          11264   33.737     2.15         1024  0.0000
attend_naxs_128           11264    6.970    10.40         1024  0.0000
```

## Metal tests
- tile: test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 4.15s
- naxs: test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.71s

## Same text: greedy 48 tokens, tile vs naxs
- ~4000: same text
- ~14000: same text

## Scorecard 4k / 14k (swap now: total = 6144.00M  used = 5162.69M  free = 981.31M  (encrypted))

### tile
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1739.8 | 1964.2 | 0.89 | **SLOWER 11%** |
|  | Generation tok/s | 47.4 | 52.8 | 0.90 | **SLOWER 10%** |
|  | First token, s | 1.976 | 1.750 | 0.89 | **SLOWER 11%** |
|  | Peak memory, GiB | 2.240 | 3.060 | 1.37 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 1305.3 | 1551.9 | 0.84 | **SLOWER 16%** |
|  | Generation tok/s | 22.3 | 37.4 | 0.60 | **SLOWER 40%** |
|  | First token, s | 9.177 | 7.719 | 0.84 | **SLOWER 16%** |
|  | Peak memory, GiB | 3.167 | 4.671 | 1.47 |  |

### naxs
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1757.6 | 1853.3 | 0.95 | **SLOWER 5%** |
|  | Generation tok/s | 45.6 | 50.6 | 0.90 | **SLOWER 10%** |
|  | First token, s | 1.956 | 1.855 | 0.95 | **SLOWER 5%** |
|  | Peak memory, GiB | 2.240 | 3.083 | 1.38 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 1247.1 | 1405.7 | 0.89 | **SLOWER 11%** |
|  | Generation tok/s | 21.8 | 36.0 | 0.61 | **SLOWER 39%** |
|  | First token, s | 9.605 | 8.522 | 0.89 | **SLOWER 11%** |
|  | Peak memory, GiB | 3.167 | 4.671 | 1.47 |  |

done 2026-12-06T11:39:28Z
