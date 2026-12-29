# Scorecard: Zebra against MLX

Medians of 3 alternating runs (Zebra, MLX, Zebra, MLX, ...). Ratio above 1: Zebra is better (tok/s: Zebra / MLX; seconds and memory: MLX / Zebra). **SLOWER** marks every speed number where Zebra is more than 2% behind.

First token: for `run` cells, prompt tokens / prompt tok/s (model load not counted); for `serve` cells, the mean time to the first streamed piece. Peak memory: the process's peak footprint from `/usr/bin/time -l`.

## Where Zebra is slower (worst first)

| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.79 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.79 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.87 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.87 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |

## llama32-3b

| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1716.4 | 1965.9 | 0.87 | **SLOWER 13%** |
|  | Generation tok/s | 47.6 | 52.7 | 0.90 | **SLOWER 10%** |
|  | First token, s | 2.003 | 1.749 | 0.87 | **SLOWER 13%** |
|  | Peak memory, GiB | 2.315 | 3.059 | 1.32 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 1241.6 | 1568.3 | 0.79 | **SLOWER 21%** |
|  | Generation tok/s | 22.2 | 37.3 | 0.60 | **SLOWER 40%** |
|  | First token, s | 9.648 | 7.638 | 0.79 | **SLOWER 21%** |
|  | Peak memory, GiB | 3.237 | 4.671 | 1.44 |  |
