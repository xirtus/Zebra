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
