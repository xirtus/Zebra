# Scorecard: Zebra against MLX

Medians of 3 alternating runs (Zebra, MLX, Zebra, MLX, ...). Ratio above 1: Zebra is better (tok/s: Zebra / MLX; seconds and memory: MLX / Zebra). **SLOWER** marks every speed number where Zebra is more than 2% behind.

First token: for `run` cells, prompt tokens / prompt tok/s (model load not counted); for `serve` cells, the mean time to the first streamed piece. Peak memory: the process's peak footprint from `/usr/bin/time -l`.

## Where Zebra is slower (worst first)

| Model | Cell | Metric | Ratio |
|---|---|---|---|
| llama32-3b | run-story-4000-greedy | Prompt tok/s | 0.53 |
| llama32-3b | run-story-4000-greedy | First token, s | 0.53 |
| llama32-3b | run-story-14000-greedy | Prompt tok/s | 0.53 |
| llama32-3b | run-story-14000-greedy | First token, s | 0.53 |
| llama32-3b | run-story-14000-greedy | Generation tok/s | 0.59 |
| llama32-3b | run-story-4000-greedy | Generation tok/s | 0.90 |

## llama32-3b

| Cell | Metric | Zebra | MLX | Ratio | |
|---|---|---|---|---|---|
| run-story-4000-greedy (3438 / 3438 prompt tokens) | Prompt tok/s | 1044.0 | 1966.7 | 0.53 | **SLOWER 47%** |
|  | Generation tok/s | 47.5 | 53.0 | 0.90 | **SLOWER 10%** |
|  | First token, s | 3.293 | 1.748 | 0.53 | **SLOWER 47%** |
|  | Peak memory, GiB | 2.326 | 3.059 | 1.32 |  |
| run-story-14000-greedy (11979 / 11979 prompt tokens) | Prompt tok/s | 825.1 | 1548.6 | 0.53 | **SLOWER 47%** |
|  | Generation tok/s | 22.2 | 37.3 | 0.59 | **SLOWER 41%** |
|  | First token, s | 14.5 | 7.735 | 0.53 | **SLOWER 47%** |
|  | Peak memory, GiB | 3.968 | 4.671 | 1.18 |  |
