# Z4: mixed-bit Qwen 3 in Zebra against mlx_lm (2026-12-05T22:51:35Z)
commit: 01e8ecc
machine: Apple M5, 27.0.1, 16 GB

## Import tests on this Mac
- test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.20s

python: /Users/xmacbookm5/Projects/soma/soma-repo/.venv-fnords/bin/python (mlx 0.32.5 mlx-lm 0.32.2)
Fnords mixed-bit Qwen 3 folders found: 2

## Model 1: `/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/p40_dwq/model`
size: 295M
```
[zebra] qwen3, 28 layers; matrices: 57 x 3-bit/64, 140 x 4-bit/64
[zebra] imported 310 tensors, 284 MiB of weights, into /tmp/z4-model-1.gguf
```
scales: bfloat16; widths: {"3-bit/64": 57, "4-bit/64": 140}

| Prompt | mlx_lm native vs float32 | Zebra CPU vs mlx float32 | Zebra CPU vs mlx native | Zebra GPU vs mlx float32 | Zebra GPU vs mlx native | Zebra default flags vs mlx float32 |
|---|---|---|---|---|---|---|
| 0 (25 tokens) | same | same | same | same | same | same |
| 1 (35 tokens) | same | same | same | same | same | same |
| 2 (16 tokens) | same | same | same | same | same | same |
| 3 (39 tokens) | first 117 of 168 tokens | same | first 117 of 172 tokens | same | first 117 of 172 tokens | same |

Zebra speed lines (informational):
- prompt 0: CPU `[zebra] prompt 25 tokens in 0.87s (28.8 tok/s) · generated 199 in 115.03s (1.7 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`; GPU `[zebra] prompt 25 tokens in 0.05s (527.6 tok/s) · generated 199 in 2.28s (87.4 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`
- prompt 1: CPU `[zebra] prompt 35 tokens in 1.02s (34.3 tok/s) · generated 52 in 31.10s (1.7 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`; GPU `[zebra] prompt 35 tokens in 0.06s (600.3 tok/s) · generated 52 in 0.60s (86.7 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`
- prompt 2: CPU `[zebra] prompt 16 tokens in 0.86s (18.6 tok/s) · generated 199 in 105.47s (1.9 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`; GPU `[zebra] prompt 16 tokens in 0.03s (596.3 tok/s) · generated 199 in 2.11s (94.2 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`
- prompt 3: CPU `[zebra] prompt 39 tokens in 0.48s (81.0 tok/s) · generated 167 in 49.01s (3.4 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`; GPU `[zebra] prompt 39 tokens in 0.06s (684.0 tok/s) · generated 167 in 1.83s (91.2 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`

## Model 2: `/Users/xmacbookm5/Projects/soma/fnords-runs/compare-qwen3-0.6b/stages/p40/model`
size: 295M
```
[zebra] qwen3, 28 layers; matrices: 57 x 3-bit/64, 140 x 4-bit/64
[zebra] imported 310 tensors, 284 MiB of weights, into /tmp/z4-model-2.gguf
```
scales: bfloat16; widths: {"3-bit/64": 57, "4-bit/64": 140}

| Prompt | mlx_lm native vs float32 | Zebra CPU vs mlx float32 | Zebra CPU vs mlx native | Zebra GPU vs mlx float32 | Zebra GPU vs mlx native | Zebra default flags vs mlx float32 |
|---|---|---|---|---|---|---|
| 0 (25 tokens) | same | same | same | same | same | same |
| 1 (35 tokens) | first 78 of 82 tokens | same | first 78 of 81 tokens | same | first 78 of 81 tokens | same |
| 2 (16 tokens) | first 1 of 200 tokens | same | first 2 of 200 tokens | same | first 2 of 200 tokens | same |
| 3 (39 tokens) | first 106 of 138 tokens | same | first 106 of 159 tokens | same | first 106 of 159 tokens | same |

Zebra speed lines (informational):
- prompt 0: CPU `[zebra] prompt 25 tokens in 0.90s (27.9 tok/s) · generated 199 in 115.13s (1.7 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`; GPU `[zebra] prompt 25 tokens in 0.05s (543.3 tok/s) · generated 199 in 2.28s (87.1 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`
- prompt 1: CPU `[zebra] prompt 35 tokens in 1.07s (32.8 tok/s) · generated 81 in 49.59s (1.6 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`; GPU `[zebra] prompt 35 tokens in 0.05s (667.9 tok/s) · generated 81 in 0.95s (85.5 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`
- prompt 2: CPU `[zebra] prompt 16 tokens in 0.91s (17.6 tok/s) · generated 199 in 127.97s (1.6 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`; GPU `[zebra] prompt 16 tokens in 0.03s (509.2 tok/s) · generated 199 in 2.28s (87.4 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`
- prompt 3: CPU `[zebra] prompt 39 tokens in 1.03s (37.8 tok/s) · generated 137 in 76.56s (1.8 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`; GPU `[zebra] prompt 39 tokens in 0.06s (637.9 tok/s) · generated 137 in 1.57s (87.4 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`

## Model 3: `/tmp/z4-qwen3-0.6b-mixed`
size: 410M
```
[zebra] qwen3, 28 layers; matrices: 21 x 2-bit/32, 21 x 3-bit/32, 22 x 3-bit/64, 22 x 4-bit/32, 21 x 4-bit/64, 21 x 5-bit/128, 22 x 5-bit/64, 23 x 6-bit/64, 21 x 8-bit/128, 3 x float
[zebra] imported 310 tensors, 398 MiB of weights, into /tmp/z4-model-3.gguf
```
scales: bfloat16; widths: {"2-bit/32": 21, "3-bit/32": 21, "3-bit/64": 22, "4-bit/32": 22, "4-bit/64": 21, "5-bit/64": 22, "5-bit/128": 21, "6-bit/64": 23, "8-bit/128": 21}

| Prompt | mlx_lm native vs float32 | Zebra CPU vs mlx float32 | Zebra CPU vs mlx native | Zebra GPU vs mlx float32 | Zebra GPU vs mlx native | Zebra default flags vs mlx float32 |
|---|---|---|---|---|---|---|
| 0 (25 tokens) | first 21 of 200 tokens | same | first 22 of 200 tokens | same | first 22 of 200 tokens | same |
| 1 (35 tokens) | same | same | same | same | same | same |
| 2 (16 tokens) | first 11 of 200 tokens | same | first 11 of 200 tokens | same | first 11 of 200 tokens | same |
| 3 (39 tokens) | first 15 of 200 tokens | same | first 15 of 149 tokens | same | first 15 of 149 tokens | same |

Zebra speed lines (informational):
- prompt 0: CPU `[zebra] prompt 25 tokens in 0.89s (28.0 tok/s) · generated 199 in 123.10s (1.6 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`; GPU `[zebra] prompt 25 tokens in 0.05s (541.6 tok/s) · generated 199 in 2.26s (88.1 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`
- prompt 1: CPU `[zebra] prompt 35 tokens in 1.06s (33.0 tok/s) · generated 103 in 63.71s (1.6 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`; GPU `[zebra] prompt 35 tokens in 0.05s (661.2 tok/s) · generated 103 in 1.17s (88.0 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`
- prompt 2: CPU `[zebra] prompt 16 tokens in 0.93s (17.2 tok/s) · generated 199 in 116.27s (1.7 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`; GPU `[zebra] prompt 16 tokens in 0.03s (507.8 tok/s) · generated 199 in 2.26s (88.2 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`
- prompt 3: CPU `[zebra] prompt 39 tokens in 1.10s (35.3 tok/s) · generated 199 in 122.72s (1.6 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`; GPU `[zebra] prompt 39 tokens in 0.06s (639.1 tok/s) · generated 199 in 2.26s (88.1 tok/s) · guesses 0/0 accepted in 0 checks, 0 near-ties redone`
