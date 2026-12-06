# EGM organs: first measurement (Llama 3.2 3B, M5 MacBook, 2026-12-05)

`scripts/egm/organ_demo.py` against `zebra serve llama32-3b-mlx4.gguf --organ
struct_layout=assets/organs/struct_layout.gguf` on the GPU, commit ff97f4e, run by
macq (17.9 min, peak RSS 1.9 GiB). Raw rows (every LLM reply) are in the JSON files.

Task: a `#[repr(C)]` struct with k field types hidden; known are every offset, the
size and the alignment. **Consistent** = the answer reproduces that layout under the
real rules. **Exact** = every hidden type equals the original (only reachable through
the field names, e.g. `rgb`, `timestamp_ns`). 60 tasks per cell (named), 30 (plain).

## Named fields (n = 60 per cell), percent

| method | 16-32B k=1 | k=2 | k=3 | 64-128B k=1 | k=2 | k=3 |
|---|---|---|---|---|---|---|
| Llama alone, consistent | 36.7 | 21.7 | 13.3 | 20.0 | 5.0 | 3.3 |
| **Llama + organ, consistent** | **100.0** | **100.0** | **100.0** | **100.0** | **98.3** | **100.0** |
| organ alone, consistent | 100.0 | 98.3 | 91.7 | 100.0 | 96.7 | 88.3 |
| Llama alone, exact | 16.7 | 6.7 | 3.3 | 5.0 | 0.0 | 0.0 |
| **Llama + organ, exact** | **68.3** | **61.7** | **35.0** | **71.7** | **48.3** | **46.7** |
| organ alone, exact | 71.7 | 58.3 | 21.7 | 73.3 | 51.7 | 38.3 |
| random, consistent | 16.7 | 11.7 | 5.0 | 15.0 | 6.7 | 0.0 |

Plain names (`f0`, `f1`, ..., n = 30): Llama 3-33% consistent, Llama + organ 93-100%,
organ alone 90-100%; see `llama32_3b_plain.md`.

## Reading it

- **The organ turns a 3B model's 3-37% into 98-100% layout-consistent answers**, at
  2-9 ms per settle on the CPU next to 1-3 s per LLM reply.
- **Most of that is the organ's own work.** The organ with random starts already
  reaches 88-100%. Llama's guess as the starting point and prior adds 2-12 points of
  consistency at k=3, and 9-13 points of exact match at k=3 (35.0 vs 21.7, 46.7 vs
  38.3; with plain names 56.7 vs 40.0 at 16-32B). At k=1-2 the two tie within noise.
- **Llama's answers are often unusable as given:** 27-42% (small structs) and 87-93%
  (large ones) did not map onto the fields: the list had the wrong length, `[u32;3]`
  came back as `u32`, or the reply was cut at 160 tokens on 15-30 field structs. Those
  fields fell back to `u8` before settling, so the LLM's semantic prior reached the
  organ only part of the time. Better prompting (ask only for the hidden fields), a
  larger token budget or grammar-constrained output would give the organ a cleaner
  proposal; that, not the organ, is the next lever.
