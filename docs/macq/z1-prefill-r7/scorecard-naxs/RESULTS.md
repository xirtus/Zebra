# Scorecard: Zebra against MLX

Medians of 3 alternating runs (Zebra, MLX, Zebra, MLX, ...). Ratio above 1: Zebra is better (tok/s: Zebra / MLX; seconds and memory: MLX / Zebra). **SLOWER** marks every speed number where Zebra is more than 2% behind.

First token: for `run` cells, prompt tokens / prompt tok/s (model load not counted); for `serve` cells, the mean time to the first streamed piece. Peak memory: the process's peak footprint from `/usr/bin/time -l`.

## Where Zebra is slower (worst first)

| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.61 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.89 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.89 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.95 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.95 |

## llama32-3b

| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1757.6 | 1853.3 | 0.95 | **SLOWER 5%** |
|  | Generation tok/s | 45.6 | 50.6 | 0.90 | **SLOWER 10%** |
|  | First token, s | 1.956 | 1.855 | 0.95 | **SLOWER 5%** |
|  | Peak memory, GiB | 2.240 | 3.083 | 1.38 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 1247.1 | 1405.7 | 0.89 | **SLOWER 11%** |
|  | Generation tok/s | 21.8 | 36.0 | 0.61 | **SLOWER 39%** |
|  | First token, s | 9.605 | 8.522 | 0.89 | **SLOWER 11%** |
|  | Peak memory, GiB | 3.167 | 4.671 | 1.47 |  |
