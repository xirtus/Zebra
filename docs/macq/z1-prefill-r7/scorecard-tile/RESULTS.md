# Scorecard: Zebra against MLX

Medians of 3 alternating runs (Zebra, MLX, Zebra, MLX, ...). Ratio above 1: Zebra is better (tok/s: Zebra / MLX; seconds and memory: MLX / Zebra). **SLOWER** marks every speed number where Zebra is more than 2% behind.

First token: for `run` cells, prompt tokens / prompt tok/s (model load not counted); for `serve` cells, the mean time to the first streamed piece. Peak memory: the process's peak footprint from `/usr/bin/time -l`.

## Where Zebra is slower (worst first)

| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.84 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.84 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.89 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.89 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |

## llama32-3b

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
