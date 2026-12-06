# Z2: Granite 3.1 1B-A400M Q4_K_M prompt speed, grouped vs per-token experts

commit d3cea7157166a0b6957a3510433f6384e71cf00c, Apple M5

## GPU (Metal)
```
moe-bench granitemoe · 32 experts, 8 a token · gpu · 6 threads
 tokens  per-token tok/s    grouped tok/s  speedup max |dlogit|
    512            846.0           1090.3    1.29x      8.26e-2
   4096            702.5            872.5    1.24x      3.10e-2
```
          1898381312  maximum resident set size

## CPU
```
moe-bench granitemoe · 32 experts, 8 a token · cpu · 6 threads
 tokens  per-token tok/s    grouped tok/s  speedup max |dlogit|
    512             54.4            103.0    1.89x      9.15e-1
   4096             39.2             68.4    1.74x      5.79e-1
```
          1077313536  maximum resident set size

## Text check (GPU, greedy)
```

Paris is the capital of France.

[zebra] prompt 5 tokens in 0.02s (262.9 tok/s) · generated 23 in 0.08s (276.3 tok/s) · guesses 9/12 accepted in 4 checks, 0 near-ties redone
```
