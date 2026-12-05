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
| API | Ollama API and OpenAI API | OpenAI API (`/v1/chat/completions` with streaming and tools, `/v1/completions`, `/v1/models`) |
| Models | GGUF | The same GGUF files |
| Speculative decoding | Not by default | On by default: guessed tokens are checked in one pass, same reply |
| Apple M4/M5 matrix unit (SME2) on the CPU | No | Yes, for reading prompts |
| GPU | Metal and CUDA | Not yet: Vulkan compute for the RTX 3070 is in progress |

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

Where Ollama is still ahead: on a Mac, Ollama uses the GPU through Metal, which
is faster than any CPU path, Zebra's included. Zebra's GPU work comes next.

## Measured

Every number below was measured. Ranges are several runs on shared machines.

### Apple M5 (MacBook), CPU only

Llama 3.2 3B Q4_K_M, a 545-token prompt, 64 tokens generated, greedy.

```mermaid
xychart-beta
    title "Prompt reading, tokens per second (higher is better)"
    x-axis ["Zebra before SME2", "llama.cpp CPU (best)", "Zebra with SME2"]
    y-axis "tok/s" 0 --> 180
    bar [49, 131, 170]
```

| Engine | Prompt reading | Generation |
|---|---|---|
| Zebra, SME2 matrix unit | 166–170 tok/s | 30–33 tok/s |
| llama.cpp, CPU, best thread count | 88–131 tok/s | 31–35 tok/s |
| Zebra before SME2 | 49 tok/s | about 30 tok/s |
| llama.cpp on the Metal GPU (for reference) | 1032 tok/s | 55 tok/s |

Zebra reads prompts 1.3 to 1.9 times faster than llama.cpp's CPU path. Generation
is level: it is limited by memory bandwidth, and both engines reach it.

### x86-64 with AVX-512 VNNI (4-core cloud machine)

A 1B Q4_K_M-shaped model, both engines on the same machine.

```mermaid
xychart-beta
    title "475-token prompt, tokens per second (higher is better)"
    x-axis ["llama.cpp", "Zebra"]
    y-axis "tok/s" 0 --> 300
    bar [231, 268]
```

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
```

- `--draft N` sets how many tokens speculative decoding guesses at most (default 8;
  `0` turns it off). The API takes `"draft"` per request.
- `--draft-exact` (or `ZEBRA_DRAFT_EXACT=1`) makes the GPU's checking passes use
  the same arithmetic as plain decoding, so the text is always the same as with
  `--draft 0`. On an M5 it is not faster than `--draft 0`; the default is.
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
