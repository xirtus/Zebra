# Scorecard: Zebra against MLX

Medians of 3 alternating runs (Zebra, MLX, Zebra, MLX, ...). Ratio above 1: Zebra is better (tok/s: Zebra / MLX; seconds and memory: MLX / Zebra). **SLOWER** marks every speed number where Zebra is more than 2% behind.

First token: for `run` cells, prompt tokens / prompt tok/s (model load not counted); for `serve` cells, the mean time to the first streamed piece. Peak memory: the process's peak footprint from `/usr/bin/time -l`.

## Where Zebra is slower (worst first)

| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.76 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.76 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.84 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.84 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |

## llama32-3b

| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1642.5 | 1966.8 | 0.84 | **SLOWER 16%** |
|  | Generation tok/s | 46.8 | 51.8 | 0.90 | **SLOWER 10%** |
|  | First token, s | 2.093 | 1.748 | 0.84 | **SLOWER 16%** |
|  | Peak memory, GiB | 2.382 | 3.058 | 1.28 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 1184.6 | 1552.3 | 0.76 | **SLOWER 24%** |
|  | Generation tok/s | 22.0 | 36.8 | 0.60 | **SLOWER 40%** |
|  | First token, s | 10.1 | 7.717 | 0.76 | **SLOWER 24%** |
|  | Peak memory, GiB | 4.024 | 4.672 | 1.16 |  |
