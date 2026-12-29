<p align="center"><img src="assets/brand/zebra-badge.svg" width="160" alt="Zebra"></p>

# Zebra

**Zero External Binary Rust AI.** Zebra runs local LLMs and replaces Ollama: one
self-contained Rust program, no C or C++ engine inside, and the same
OpenAI-compatible API your apps already talk to.

It is the AI engine of [SexOS](https://github.com/xirtus/sexos), and it runs on
Linux, macOS and Windows too. Licence: GPL-3.0-only.

```sh
cargo build --release
./target/release/zebra serve model.gguf --port 8080   # OpenAI API on http://127.0.0.1:8080/v1
```

## At a glance: Zebra against MLX and llama.cpp

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/scorecard-dark.svg">
  <img src="assets/charts/scorecard-light.svg" alt="Zebra's speed relative to MLX on an Apple M5 GPU and to llama.cpp on the CPU. Faster: short prompts (up to 2.7 times), one chat through the server, CPU prompt reading. Slower: long prompts, several chats at once, generation after very long prompts." width="860">
</picture>

Where Zebra is ahead today, and where it is not:

- **Ahead of MLX on chat-sized prompts.** A 55-token turn is read 2.7 times faster, a
  286-token one 1.2 times faster, on the same weights and the same M5 GPU.
- **Ahead of llama.cpp at reading prompts on the CPU**: 1.5 times on an M5 (Zebra uses
  the SME2 matrix unit), 1.2 times on x86 with AVX-512.
- **Level at plain generation** with both engines: one token at a time is limited by
  memory bandwidth, and all three reach it.
- **Behind MLX on long prompts and on several chats at once.** From about 400 tokens
  up MLX reads faster (11 to 16% in the latest rounds), it batches three or four chats
  better, and after a 12,000-token prompt it generates faster. These are the open
  items, in that order; pull request 38 is the work on the first.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/prompt-length-dark.svg">
  <img src="assets/charts/prompt-length-light.svg" alt="Prompt reading speed by prompt length on an Apple M5 GPU. Zebra: 975 tokens per second at 55 tokens rising to 1,740 at 3,438 tokens. MLX: 356 at 55 tokens rising to 1,964 at 3,438 tokens. The lines cross near 400 tokens." width="860">
</picture>

How the three differ:

| | llama.cpp (Ollama) | MLX (mlx-lm) | Zebra |
|---|---|---|---|
| Written in | C and C++ (Ollama adds Go) | C++ and Metal under Python | Rust only, kernels included; the core uses no crates |
| What you install | Server, engine libraries, GPU runtimes | Python, the MLX framework, mlx-lm | One binary |
| Runs without an OS C library (SexOS) | No | No | Yes: the core is `no_std` |
| Model files | GGUF | MLX folders (safetensors) | Both: GGUF as is, MLX folders through `zebra import` |
| Speculative decoding from the prompt | Opt-in | With a second draft model | On by default, no second model |
| EGM organs (small solvers the model can call inside the engine) | No | No | Yes |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/own-kernels-dark.svg">
  <img src="assets/charts/own-kernels-light.svg" alt="Before and after in tokens per second: mixture-of-experts prompts 838 to 3,969 (4.7 times), Apple SME2 49 to 168 (3.4 times), speculative decoding on repeating text 39 to 94 (2.4 times)." width="860">
</picture>

The numbers behind every bar, with their ranges and methods, are in [Measured](#measured).
The charts are drawn from those tables by `scripts/make_charts.py`.

## Why Zebra instead of Ollama

Ollama is a Go server wrapped around llama.cpp, a C++ engine. Zebra is the whole
stack in one Rust codebase, written from the matrix kernels up.

```mermaid
flowchart LR
    subgraph Ollama
        direction TB
        A1[Your app] --> A2[Ollama server<br/>Go]
        A2 --> A3[llama.cpp / ggml<br/>C and C++]
        A3 --> A4[CPU, Metal, CUDA<br/>vendor libraries]
    end
    subgraph Zebra
        direction TB
        B1[Your app] --> B2[zebra serve<br/>Rust, std only]
        B2 --> B3[Zebra core<br/>no_std Rust, no dependencies]
        B3 --> B4[AVX-512 VNNI, AVX2,<br/>NEON SDOT, Apple SME2]
    end
```

| | Ollama | Zebra |
|---|---|---|
| Engine | llama.cpp (C/C++) | Pure Rust, no crates at all in the core |
| What you install | Server, engine libraries, GPU runtimes | One binary |
| Runs inside an OS without libc | No | Yes: the core builds `no_std` for SexOS |
| API | Ollama API and OpenAI API | OpenAI API (`/v1/chat/completions` with streaming, tools, JSON-schema output and logprobs, `/v1/completions`, `/v1/embeddings`, `/v1/models`) |
| Models | GGUF | The same GGUF files, and MLX model folders through `zebra import` (Llama and Qwen 3; any width per layer, as Fnords writes them) |
| Speculative decoding | Not by default | On by default: guessed tokens are checked in one pass (same reply on the CPU and with `--draft-exact`; see below for the Mac GPU) |
| Apple M4/M5 matrix unit (SME2) on the CPU | No | Yes, for reading prompts |
| GPU | Metal and CUDA | Metal on Apple silicon (the M5's matrix units for prompts); Vulkan compute for the RTX 3070 is in progress |

What "better" means here, today:

- **Faster prompt reading on the CPU.** On the same machine, Zebra reads prompts
  faster than llama.cpp's CPU path, which is the engine Ollama runs.
- **Faster repeats.** Speculative decoding (prompt lookup) more than doubles
  generation speed on text that repeats earlier text (code edits, quoting, JSON),
  and gives exactly the reply plain decoding would.
- **Nothing to break.** No shared libraries, no Python, no GPU runtime, no daemon.
  Every line is Rust that we can read, test and change, down to the kernels.
- **Built for its OS.** On SexOS, Zebra runs as an ordinary program, with
  no compatibility layer in between.

On a Mac Zebra runs on the GPU (Metal) by default; `--cpu` keeps it on the CPU.
Llama, Mistral, Qwen 2/3 and mixture-of-experts models (Mixtral, Qwen3-MoE) all run
there; Q4_K, Q6_K and MLX 4-bit weights stay packed, other types are held as 16-bit.
Measured on an M5 against Apple's MLX with the same weights (below): reading
prompts is level, plain generation is level to a few percent behind, and with
speculative decoding on text that repeats Zebra is well ahead.

## Measured

Every number below was measured. Ranges are several runs on shared machines.
The Apple M5 tuning record (method, final tables, kept and rejected ideas with numbers) is in [docs/perf/MAC_M5_2026_12.md](docs/perf/MAC_M5_2026_12.md).

### Apple M5 (MacBook, 16 GB), GPU

Llama 3.2 3B Instruct, a 600-token summary prompt and a 500-token original-story
prompt, 200 tokens generated, greedy. Zebra and MLX (mlx-lm 0.32.2) ran one after
the other, three rounds, on a machine doing other work; ranges, not best runs.
"MLX 4-bit" is MLX's own model (mlx-community/Llama-3.2-3B-Instruct-4bit) run by
Zebra after `zebra import`, so both engines read the same bytes; "Q4_K_M" is
Ollama's GGUF file of the same model.

| Prompt | Engine and settings | Prompt reading | Generation |
|---|---|---|---|
| Summary | MLX | 1421–1787 tok/s | 60.7–61.7 tok/s |
| Summary | Zebra, MLX 4-bit, `--draft 0` | 1375–1523 tok/s | 58.9–60.0 tok/s |
| Summary | Zebra, MLX 4-bit, default flags | 1345–1512 tok/s | 61.0–62.8 tok/s |
| Summary | Zebra, Q4_K_M, default flags | 1297–1365 tok/s | 83.4–83.9 tok/s |
| Story | MLX | 1350–1687 tok/s | 61.6–62.3 tok/s |
| Story | Zebra, MLX 4-bit, `--draft 0` | 1397–1437 tok/s | 59.5–59.9 tok/s |
| Story | Zebra, MLX 4-bit, default flags | 1390–1425 tok/s | 58.0–58.2 tok/s |
| Story | Zebra, Q4_K_M, default flags | 1278–1347 tok/s | 51.5–53.3 tok/s |

Short prompts (chat turns), prompt reading in tokens per second, same setup
(round of three, MLX first):

| Prompt length | MLX | Zebra, MLX 4-bit |
|---|---|---|
| 55 tokens | 299–412 | 935–1014 |
| 143 tokens | 729–794 | 1146–1179 |
| 286 tokens | 1028–1059 | 1211–1251 |

Several chats at once (`zebra serve --parallel 4` against `mlx_lm.server
--decode-concurrency 4`; MLX 4-bit weights, prompts of about 140 tokens, 200
tokens each, two rounds; total tokens per second over all chats):

| Chats at once | Zebra | MLX |
|---|---|---|
| 1 | 60 | 50–51 |
| 2 | 103–106 | 113 |
| 3 | 108–118 | 153–155 |
| 4 | 137–150 | 188–189 |

One chat through the server is as fast as `zebra run`. MLX batches more tokens
per read of the weights and stays ahead from two chats on. With one or two chats at once, and with `--exact`, every Zebra reply is
word for word what the request gets alone. With three or four chats Zebra uses
faster products, and a reply can then differ from the solo one where the two
best next words score almost the same (the faster products came within 0.001
of the exact scores, and a near-tie under 0.01 is redone the exact way, so this
is rare, not impossible); in these runs all replies were the same as alone.

With the same weights, Zebra's 200-token summary is the same text as MLX's,
character for character. Plain generation is level with MLX to 4% behind;
reading prompts is level. Speculative decoding wins where the reply repeats the
prompt (84 tok/s on the summary with the Q4_K_M file, whose guesses land more
often) and steps aside on original text, where it costs up to 3%. The Q4_K_M
file generates more slowly than MLX's model because it reads 1925 MiB of
weights a token against 1724 MiB (its output and some other matrices are 6-bit).

### Apple M5 (MacBook), CPU only

Llama 3.2 3B Q4_K_M, a 545-token prompt, 64 tokens generated, greedy.

| Engine | Prompt reading | Generation |
|---|---|---|
| Zebra, SME2 matrix unit | 166–170 tok/s | 30–33 tok/s |
| llama.cpp, CPU, best thread count | 88–131 tok/s | 31–35 tok/s |
| Zebra before SME2 | 49 tok/s | about 30 tok/s |
| llama.cpp on the Metal GPU (for reference) | 1032 tok/s | 55 tok/s |

Zebra reads prompts 1.3 to 1.9 times faster than llama.cpp's CPU path. Generation
is level: it is limited by memory bandwidth, and both engines reach it.

### Mixture-of-experts prompts (Apple M5, GPU)

Granite 3.1 1B-A400M Q4_K_M (32 experts, 8 used per token). Reading a prompt one token
at a time sends every token through its own experts; Zebra groups the tokens of a pass
by expert and runs each expert once over its group, in tiled kernels. Same greedy text
either way. Raw output: [docs/macq/z2b-moe-tiled](docs/macq/z2b-moe-tiled/RESULTS.md).

| Prompt | One token at a time | Grouped by expert | |
|---|---|---|---|
| 512 tokens | 838 tok/s | 3969 tok/s | 4.7× |
| 4096 tokens | 761 tok/s | 3075 tok/s | 4.0× |

This is Zebra against its own earlier path. MLX and llama.cpp have not been measured on
this model here yet.

### EGM organs (Llama 3.2 3B, Apple M5)

An organ is a small energy-based solver in a GGUF file of its own
(`zebra serve MODEL --organ struct_layout=assets/organs/struct_layout.gguf`). The
language model proposes, the organ settles the proposal against hard rules in 2 to 9 ms
on the CPU. First measurement, on working out the hidden field types of a C struct from
its offsets, size and alignment (60 tasks per row; full tables and caveats in
[docs/organs](docs/organs/README.md)):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/organ-dark.svg">
  <img src="assets/charts/organ-light.svg" alt="Share of layout-consistent answers for 16 to 32 byte structs: Llama 3.2 3B alone 37, 22 and 13 percent with one, two and three hidden fields; with the struct-layout organ 100 percent in all three." width="860">
</picture>

| Hidden fields | Llama 3.2 3B alone | With the organ | The organ alone, random start |
|---|---|---|---|
| 1 | 36.7% | 100% | 100% |
| 2 | 21.7% | 100% | 98.3% |
| 3 | 13.3% | 100% | 91.7% |

Most of the gain is the organ's own work, as the last column shows; the model's guess
adds the most where three fields are hidden.

### x86-64 with AVX-512 VNNI (4-core cloud machine)

A 1B Q4_K_M-shaped model, both engines on the same machine.

| | llama.cpp | Zebra |
|---|---|---|
| Reading a 475-token prompt | 212–231 tok/s | 262–268 tok/s |

Zebra changes measured on this machine:

| Change | Before | After |
|---|---|---|
| Speculative decoding, text that repeats | 39 tok/s | 92–95 tok/s |
| One copy of the weights in memory (679 MiB model, resident) | 1.39 GiB | 709 MiB |
| f16 memory cache, generation after a 3101-token prompt | 13.4–14.1 tok/s | 15–19 tok/s |
| Thread pool that never waits on a slow core (6 threads, 4 cores) | 15 tok/s | 22 tok/s |

## How it is fast

```mermaid
flowchart TB
    F[GGUF file] -->|mapped, not copied| L[Load]
    L -->|Q4_K / Q6_K rearranged once<br/>into 16-row panels| P[Packed weights]
    L -.->|pages of the original layout<br/>handed back to the OS| X((freed))
    P --> PR[Prompt reading<br/>16 rows x 8 tokens per kernel call]
    P --> GEN[Generation<br/>one token at a time]
    GEN --> SPEC[Speculative check<br/>guessed tokens verified in one pass]
    SPEC --> GEN
```

- **Packed panels.** At load, Q4_K and Q6_K weights are interleaved sixteen rows
  at a time. On x86 one `vpdpbusd` then multiplies four weights of sixteen rows,
  and on Arm one lane-indexed `sdot` multiplies four rows. Every weight line is
  unpacked once per batch of tokens, not once per token. The original layout is
  dropped, so the weights sit in memory once.
- **Apple SME2.** On M4 and M5, prompt reading uses the CPU's matrix unit: one
  outer-product instruction does 512 multiply-adds into tile registers, and
  prompts are read in 512-token chunks.
- **Speculative decoding.** Zebra looks for the current text earlier in the
  conversation and guesses that what followed before will follow again. One
  pass over the weights then checks every guess. Wrong guesses cost almost
  nothing. On the CPU, and on a Mac's GPU with `--draft-exact`, the output is
  identical either way. On a Mac's GPU by default the checking pass runs on the
  matrix units in half precision, which is much faster on text that repeats,
  but it rounds slightly differently from plain decoding: where the two best
  next tokens score within 0.05 of each other, Zebra redoes that token the plain
  way, yet a near-tie closer than about 0.001 can very rarely still go the
  other way later in the text.
- **Flash-style prompt attention.** Sixteen queries share every key and value
  load, with an online softmax, so long prompts do not stall on attention.
- **f16 memory cache.** Keys and values are stored as halves, which halves both
  the memory and the reading per token in long chats.
- **A thread pool that waits for the work, not the workers.** A core that is slow
  or asleep only misses work; it never holds up the token.
- **A server that cannot be wedged.** A client that hangs up is noticed while it
  is queued, while its prompt is read, or mid-reply, and its work stops at once.

## Moving from Ollama

Point your app's OpenAI base URL at Zebra instead of Ollama:

| | Ollama | Zebra |
|---|---|---|
| Base URL | `http://127.0.0.1:11434/v1` | `http://127.0.0.1:8080/v1` |
| Start | `ollama serve` | `zebra serve model.gguf` |
| Models | `ollama pull` | Any GGUF file. `zebra pull http://HOST/PATH FILE` fetches one over your network |

Ollama keeps its downloaded models as GGUF files under `~/.ollama/models/blobs/`,
and Zebra can serve those files directly.

## Use

```sh
./target/release/zebra info  model.gguf
./target/release/zebra run   model.gguf -p "The capital of France is" -n 40
./target/release/zebra serve model.gguf --host 127.0.0.1 --port 8080 -c 8192
./target/release/zebra bench
./target/release/zebra import MLX_FOLDER model.gguf
```

- `--draft N` sets how many tokens speculative decoding guesses at most (default 8;
  `0` turns it off). The API takes `"draft"` per request.
- `--cpu` runs on the CPU on a Mac (the GPU is the default there).
- `zebra serve --parallel N` (1 to 4) answers up to N requests at the same time.
  On a Mac's GPU their tokens share each pass over the weights (see the table
  above for how replies compare with solo ones); each slot holds about 142 MiB plus
  its key/value cache (up to 1.8 GiB at 16384 tokens of context for Llama 3.2
  3B). On the CPU, and with the default `--parallel 1`, requests take turns.
- `zebra import MLX_FOLDER OUT.gguf` turns an MLX 4-bit Llama folder (for example
  one from `~/.cache/huggingface/hub/`) into a GGUF file Zebra runs with the
  weights unchanged.
- `--exact` (also `--draft-exact`, or `ZEBRA_DRAFT_EXACT=1`): exact arithmetic for
  draft checks and shared steps on the GPU, so drafted replies equal `--draft 0`
  ones and side-by-side replies equal solo ones. On an M5 it is not faster than
  `--draft 0`; the default is.
- **Log-probabilities.** In OpenAI's two shapes: `"logprobs": true` with
  `"top_logprobs": N` on `/v1/chat/completions`, `"logprobs": N` on
  `/v1/completions` (N from 0 to 20). They are the model's own next-token
  distribution (natural log), before temperature, top-k, top-p or a repeat penalty
  reshape it, so they do not depend on the sampling settings. Every entry also has
  the token's id (`id` on chat, a `token_ids` list on completions). On a stream
  they come once, in the chunk that ends the reply. Drafted tokens get theirs from
  the check pass, so `"draft"` can stay on.
- **Scoring a text.** `/v1/completions` with `"echo": true` and `"logprobs": N`
  also scores the prompt's own tokens (the first is `null`: it follows nothing);
  with `"max_tokens": 0` that is all it does, which is how perplexity is measured:

  ```sh
  curl -s localhost:8080/v1/completions -d '{"prompt": "The capital of France is Paris.", "max_tokens": 0, "logprobs": 0, "echo": true}'
  ```

  Such a prompt is read from its first token without the prompt caches, and one
  that does not fit the context is refused instead of cut.
- **Embeddings.** `/v1/embeddings` takes `"input"` as a text, a list of texts, or
  token ids, and returns one vector of unit length per input, as wide as the model
  (`"encoding_format": "float"` or `"base64"`). The vector is the mean of the last
  layer's output-normed token vectors, or with `"pooling": "last"` (a Zebra
  extension) the last token's. They are read on the CPU, one request at a time,
  with a key/value cache of their own sized to the longest input so far; on a Mac
  whose weights are on the GPU that brings the file's copy of the weights back
  into memory while embeddings are in use.
- **JSON and tool calls that always parse.** `"response_format": {"type":
  "json_object"}` or `{"type": "json_schema", "json_schema": {"schema": {...}}}`
  makes the reply JSON (of that schema). With `"tools"`, every tool call's
  arguments are valid for that tool's `parameters`; `"tool_choice": "required"` or
  a named function makes the reply one such call. It is a token mask in the
  sampler (CPU and GPU logits alike): the token the sampler picks is checked
  alone, and the full mask is made only when that pick would break the JSON. A
  reply cut by `max_tokens` is still whole JSON when the limit leaves room for the
  schema's smallest value. A thinking model (Qwen 3) thinks first, then writes the
  value. Enforced: `type`, `properties` (in the schema's order; optional ones may
  be left out), `required`, `additionalProperties`, `items`, `minItems`,
  `maxItems`, `minLength`, `maxLength`, `enum`, `const`, `anyOf`, `oneOf`, `$ref`
  (recursion too), `minimum >= 0`; `pattern`, `format` and other number bounds are
  accepted but not enforced. `zebra run --schema SCHEMA.json` does the same.
  Measured on a 4-core cloud CPU with Qwen3-0.6B Q8_0: 200 of 200 replies to the
  test requests in `crates/zebra-cli/tests/data/toolcalls.json` valid (checked
  with Python's jsonschema); generation 29.2 against 30.3 tok/s unconstrained
  (28.3 against 28.8 with drafting), with 13 full masks in 535 tokens; a full mask
  over its 151,936 tokens takes 0.06 to 1 ms.
- `--craft ID=DIR` (repeatable) and `--crafts DIR` load LoRA adapters as mlx-lm
  trains them (`adapters.safetensors` and `adapter_config.json`, at the top of the
  folder or under `adapters/`, as in a Soma `.craft`). A request runs with the ones
  it names: `"crafts": ["ID"]` or `[{"id": "ID", "scale": 0.5}]`; without the field
  it runs the bare model, and an id the server does not hold is an error.
  `/v1/models` lists the ids. Adapters are never written into the weights: the
  model stays in memory once, and each request can use different ones. They run
  on the CPU and on a Mac's GPU, in every kind of pass (prompt reading, drafting,
  `--parallel` slots with different crafts each); `zebra run` takes `--craft` too.
  A running server takes more: `POST /v1/crafts {"id": "ID", "dir": "FOLDER"}`
  loads a craft folder that lies inside a `--crafts DIR` the server was started
  with (a request never makes it read anywhere else), and the next request can
  name it. `DELETE /v1/crafts/ID` drops one, `GET /v1/crafts` lists them. This is
  how a craft that Soma trained a minute ago (`soma learn`) reaches an open chat
  without a restart, and how a rollback takes it away.

  With an adapter trained by mlx-lm (rank 8 on all seven matrices of 16 layers of
  Llama 3.2 3B, MLX 4-bit), greedy replies of 200 tokens to three prompts equal
  mlx-lm's character for character, on the CPU and on the GPU, with and without
  drafting. Speed on an M5 against mlx-lm with the same adapter, unfused (tok/s,
  median of seven alternating rounds; the record and the ranges are in
  [docs/perf](docs/perf/MAC_M5_2026_12.md)):

  | | Prompt reading, 575 tokens | Prompt reading, 54 tokens | Generation |
  |---|---|---|---|
  | mlx-lm, bare | 2062 | 953 | 60.0–62.4 |
  | Zebra, bare, `--draft 0` | 1580 | 1142 | 56.3–61.5 |
  | mlx-lm, adapter | 1632 | 670 | 54.1 |
  | Zebra, adapter, `--draft 0` | 1381 | 968 | 54.0–55.4 |
  | Zebra, adapter, default (drafting) | 1392 | 1010 | 54.0–78.6 |

  The adapter costs Zebra 4–10% of generation speed and about 13–15% of prompt
  reading; it costs mlx-lm 10–13% and 21–30%.
- **Prompt cache on disk.** `zebra serve` keeps the keys and values of long
  prompts in files (macOS: `~/Library/Caches/zebra`, elsewhere `$XDG_CACHE_HOME/zebra`
  or `~/.cache/zebra`; `--cache DIR` to choose, `--cache-size GIB` for the limit,
  default 4, `--no-cache` to turn it off). A prompt that begins like one read
  before, by another conversation or before a restart, reads only what is new:
  the shared part comes back from the file, also when only part of it is shared.
  A prompt is written once 1024 or more of its tokens had to be read, and a
  conversation is written when another one takes its place. The oldest files go
  first. `zebra run --cache DIR` uses the same files. The files hold the prompts'
  token ids, so they are as private as the prompts (they are written readable by
  their owner only). Replies are the same as without the cache. The files hold the
  bare model's keys and values: a request that names crafts neither reads nor
  writes them. On an M5 (Llama
  3.2 3B, GPU), a 5,819-token prompt that took 6.4–7.0 s to its first token takes
  0.14–0.45 s from its 636 MiB file, 13,950 tokens 15–19 s → 1.1–2.3 s (1.5 GiB);
  a prompt sharing 4,731 of 6,325 tokens 6.8 → 2.0–2.4 s. Files are written after
  the reply, so the first read is not slower. `ZEBRA_CACHE_LOG=1` prints each
  read and write; details in `docs/perf/MAC_M5_2026_12.md`.
- `--timeout SECS` caps each request (default 600). Every request prints one log
  line: prompt and cached tokens, reply length, queue time and tok/s.
- `--no-pack` keeps the file layout; `ZEBRA_NO_MMAP=1` reads the file instead of
  mapping it.
- A conversation that continues the previous one reuses its cached start, so a long
  system prompt is read once.
- The start that different conversations share (a client's system prompt and tool
  list) is also kept apart, so it is read once even when other conversations come in
  between. `--keep N` sets the shortest shared start worth keeping (default 64 tokens;
  `0` turns it off). The client must send that start byte for byte the same each time.

Runs Llama 2/3, Mistral, Mixtral, Qwen 2/3 and Qwen3-MoE in F32, F16, BF16, Q4_0,
Q4_1, Q5_0, Q5_1, Q8_0, Q2_K to Q6_K, TQ1_0 and TQ2_0. Kernels:
- x86-64: AVX-512 VNNI and AVX2.
- Arm64: NEON with SDOT, plus SME2.
- Everything else: a portable fallback.

Tests compare every kernel with a numpy reference and run in CI on Linux, macOS and
Windows, plus Arm under QEMU with SME switched on and off.

Plan: [docs/PLAN.md](docs/PLAN.md). Performance ideas still ahead:
[docs/SPEEDUPS.md](docs/SPEEDUPS.md).
