# Scorecard: Zebra against MLX

Medians of 3 alternating runs (Zebra, MLX, Zebra, MLX, ...). Ratio above 1: Zebra is better (tok/s: Zebra / MLX; seconds and memory: MLX / Zebra). **SLOWER** marks every speed number where Zebra is more than 2% behind.

First token: for `run` cells, prompt tokens / prompt tok/s (model load not counted); for `serve` cells, the mean time to the first streamed piece. Peak memory: the process's peak footprint from `/usr/bin/time -l`.

## Where Zebra is slower (worst first)

| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.86 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.86 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.91 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.94 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.94 |

## llama32-3b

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
