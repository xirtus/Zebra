# Scorecard: Zebra against MLX

Medians of 3 alternating runs (Zebra, MLX, Zebra, MLX, ...). Ratio above 1: Zebra is better (tok/s: Zebra / MLX; seconds and memory: MLX / Zebra). **SLOWER** marks every speed number where Zebra is more than 2% behind.

First token: for `run` cells, prompt tokens / prompt tok/s (model load not counted); for `serve` cells, the mean time to the first streamed piece. Peak memory: the process's peak footprint from `/usr/bin/time -l`.

## Where Zebra is slower (worst first)

| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.67 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.67 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.69 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.69 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |

## llama32-3b

| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1368.3 | 1973.7 | 0.69 | **SLOWER 31%** |
|  | Generation tok/s | 47.6 | 52.7 | 0.90 | **SLOWER 10%** |
|  | First token, s | 2.513 | 1.742 | 0.69 | **SLOWER 31%** |
|  | Peak memory, GiB | 2.457 | 3.058 | 1.24 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 1041.3 | 1554.7 | 0.67 | **SLOWER 33%** |
|  | Generation tok/s | 22.1 | 37.1 | 0.60 | **SLOWER 40%** |
|  | First token, s | 11.5 | 7.705 | 0.67 | **SLOWER 33%** |
|  | Peak memory, GiB | 4.098 | 4.675 | 1.14 |  |
