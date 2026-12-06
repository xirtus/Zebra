# Scorecard: Zebra against MLX

Medians of 3 alternating runs (Zebra, MLX, Zebra, MLX, ...). Ratio above 1: Zebra is better (tok/s: Zebra / MLX; seconds and memory: MLX / Zebra). **SLOWER** marks every speed number where Zebra is more than 2% behind.

First token: for `run` cells, prompt tokens / prompt tok/s (model load not counted); for `serve` cells, the mean time to the first streamed piece. Peak memory: the process's peak footprint from `/usr/bin/time -l`.

## Where Zebra is slower (worst first)

| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.66 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.66 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.70 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.70 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |

## llama32-3b

| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1404.1 | 2001.3 | 0.70 | **SLOWER 30%** |
|  | Generation tok/s | 48.1 | 53.2 | 0.90 | **SLOWER 10%** |
|  | First token, s | 2.449 | 1.718 | 0.70 | **SLOWER 30%** |
|  | Peak memory, GiB | 2.328 | 3.055 | 1.31 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 1018.7 | 1550.2 | 0.66 | **SLOWER 34%** |
|  | Generation tok/s | 22.3 | 37.3 | 0.60 | **SLOWER 40%** |
|  | First token, s | 11.8 | 7.727 | 0.66 | **SLOWER 34%** |
|  | Peak memory, GiB | 3.970 | 4.672 | 1.18 |  |
