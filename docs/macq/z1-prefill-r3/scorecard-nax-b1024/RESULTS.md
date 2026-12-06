# Scorecard: Zebra against MLX

Medians of 3 alternating runs (Zebra, MLX, Zebra, MLX, ...). Ratio above 1: Zebra is better (tok/s: Zebra / MLX; seconds and memory: MLX / Zebra). **SLOWER** marks every speed number where Zebra is more than 2% behind.

First token: for `run` cells, prompt tokens / prompt tok/s (model load not counted); for `serve` cells, the mean time to the first streamed piece. Peak memory: the process's peak footprint from `/usr/bin/time -l`.

## Where Zebra is slower (worst first)

| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.44 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.44 |
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.71 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.71 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.91 |

## llama32-3b

| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1361.3 | 1920.3 | 0.71 | **SLOWER 29%** |
|  | Generation tok/s | 46.8 | 51.4 | 0.91 | **SLOWER 9%** |
|  | First token, s | 2.526 | 1.790 | 0.71 | **SLOWER 29%** |
|  | Peak memory, GiB | 2.461 | 3.059 | 1.24 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 670.0 | 1524.1 | 0.44 | **SLOWER 56%** |
|  | Generation tok/s | 22.0 | 36.7 | 0.60 | **SLOWER 40%** |
|  | First token, s | 17.9 | 7.860 | 0.44 | **SLOWER 56%** |
|  | Peak memory, GiB | 3.724 | 4.674 | 1.26 |  |
