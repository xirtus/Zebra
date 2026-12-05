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
