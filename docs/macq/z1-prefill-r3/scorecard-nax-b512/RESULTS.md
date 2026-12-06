# Scorecard: Zebra against MLX

Medians of 3 alternating runs (Zebra, MLX, Zebra, MLX, ...). Ratio above 1: Zebra is better (tok/s: Zebra / MLX; seconds and memory: MLX / Zebra). **SLOWER** marks every speed number where Zebra is more than 2% behind.

First token: for `run` cells, prompt tokens / prompt tok/s (model load not counted); for `serve` cells, the mean time to the first streamed piece. Peak memory: the process's peak footprint from `/usr/bin/time -l`.

## Where Zebra is slower (worst first)

| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.45 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.45 |
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.60 |
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.73 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.73 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |

## llama32-3b

| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1417.3 | 1946.5 | 0.73 | **SLOWER 27%** |
|  | Generation tok/s | 46.9 | 52.0 | 0.90 | **SLOWER 10%** |
|  | First token, s | 2.426 | 1.766 | 0.73 | **SLOWER 27%** |
|  | Peak memory, GiB | 2.388 | 3.055 | 1.28 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 689.4 | 1530.4 | 0.45 | **SLOWER 55%** |
|  | Generation tok/s | 22.0 | 36.8 | 0.60 | **SLOWER 40%** |
|  | First token, s | 17.4 | 7.827 | 0.45 | **SLOWER 55%** |
|  | Peak memory, GiB | 4.030 | 4.672 | 1.16 |  |
