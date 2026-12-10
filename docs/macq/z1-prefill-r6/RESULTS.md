# Z1 round 6 (2026-12-06T10:01:25Z)
commit: c993769; swap: total = 6144.00M  used = 5394.69M  free = 749.31M  (encrypted)

## Attention kernels alone (512 queries, 24/8 heads, width 128, one layer)
```
kernel              keys before  GPU ms   TFLOPS  max threads  max|diff|
attend_tile_128               0    0.382     4.22         1024  0.0000
attend_tile64_128             0    0.848     1.90         1024  0.0001
attend_nax_128                0    1.144     1.41         1024  0.0001
attend_naxb_128               0    1.064     1.51         1024  0.0001
attend_naxf_128               0    1.144     1.41         1024  0.0004
attend_naxbf_128              0    1.133     1.42         1024  0.0004
attend_tile_128            3072    3.340     6.27         1024  0.0000
attend_tile64_128          3072    3.538     5.92         1024  0.0000
attend_nax_128             3072    8.073     2.59         1024  0.0000
attend_naxb_128            3072    8.106     2.58         1024  0.0000
attend_naxf_128            3072    8.164     2.56         1024  0.0000
attend_naxbf_128           3072    7.864     2.66         1024  0.0000
attend_tile_128           11264    9.487     7.64         1024  0.0000
attend_tile64_128         11264   14.645     4.95         1024  0.0000
attend_nax_128            11264   37.710     1.92         1024  0.0000
attend_naxb_128           11264   37.552     1.93         1024  0.0000
attend_naxf_128           11264   37.436     1.94         1024  0.0000
attend_naxbf_128          11264   37.086     1.95         1024  0.0000
```

## Metal tests
- test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 3.74s

## Scorecard 4k / 14k (swap now: total = 6144.00M  used = 5394.69M  free = 749.31M  (encrypted))
| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1766.0 | 1874.3 | 0.94 | **SLOWER 6%** |
|  | Generation tok/s | 43.8 | 47.9 | 0.91 | **SLOWER 9%** |
|  | First token, s | 1.947 | 1.834 | 0.94 | **SLOWER 6%** |
|  | Peak memory, GiB | 2.240 | 3.059 | 1.37 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 1226.1 | 1418.0 | 0.86 | **SLOWER 14%** |
|  | Generation tok/s | 20.3 | 33.9 | 0.60 | **SLOWER 40%** |
|  | First token, s | 9.770 | 8.448 | 0.86 | **SLOWER 14%** |
|  | Peak memory, GiB | 3.167 | 4.672 | 1.48 |  |

done 2026-12-06T10:05:37Z
