# Scorecard: Zebra against MLX

Medians of 3 alternating runs (Zebra, MLX, Zebra, MLX, ...). Ratio above 1: Zebra is better (tok/s: Zebra / MLX; seconds and memory: MLX / Zebra). **SLOWER** marks every speed number where Zebra is more than 2% behind.

First token: for `run` cells, prompt tokens / prompt tok/s (model load not counted); for `serve` cells, the mean time to the first streamed piece. Peak memory: the process's peak footprint from `/usr/bin/time -l`.

## Where Zebra is slower (worst first)

| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.59 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.87 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.87 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.89 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.89 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.89 |

## llama32-3b

| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1721.5 | 1943.9 | 0.89 | **SLOWER 11%** |
|  | Generation tok/s | 47.0 | 52.5 | 0.89 | **SLOWER 11%** |
|  | First token, s | 1.997 | 1.769 | 0.89 | **SLOWER 11%** |
|  | Peak memory, GiB | 2.240 | 3.055 | 1.36 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 1368.2 | 1567.0 | 0.87 | **SLOWER 13%** |
|  | Generation tok/s | 22.1 | 37.3 | 0.59 | **SLOWER 41%** |
|  | First token, s | 8.755 | 7.644 | 0.87 | **SLOWER 13%** |
|  | Peak memory, GiB | 3.167 | 4.679 | 1.48 |  |
