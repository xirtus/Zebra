# Scorecard: Zebra against MLX

Medians of 3 alternating runs (Zebra, MLX, Zebra, MLX, ...). Ratio above 1: Zebra is better (tok/s: Zebra / MLX; seconds and memory: MLX / Zebra). **SLOWER** marks every speed number where Zebra is more than 2% behind.

First token: for `run` cells, prompt tokens / prompt tok/s (model load not counted); for `serve` cells, the mean time to the first streamed piece. Peak memory: the process's peak footprint from `/usr/bin/time -l`.

## Where Zebra is slower (worst first)

| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.74 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.74 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.81 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.81 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |

## llama32-3b

| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1621.4 | 2004.3 | 0.81 | **SLOWER 19%** |
|  | Generation tok/s | 47.2 | 52.7 | 0.90 | **SLOWER 10%** |
|  | First token, s | 2.120 | 1.715 | 0.81 | **SLOWER 19%** |
|  | Peak memory, GiB | 2.527 | 3.058 | 1.21 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 1189.3 | 1601.9 | 0.74 | **SLOWER 26%** |
|  | Generation tok/s | 22.3 | 37.3 | 0.60 | **SLOWER 40%** |
|  | First token, s | 10.1 | 7.478 | 0.74 | **SLOWER 26%** |
|  | Peak memory, GiB | 4.024 | 4.671 | 1.16 |  |
