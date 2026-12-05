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
