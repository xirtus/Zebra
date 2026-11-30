<p align="center"><img src="assets/brand/zebra-badge.svg" width="160" alt="Zebra"></p>

# Zebra

**Zero External Binary Rust AI**: a local LLM engine in pure Rust, built for
[SexOS](https://github.com/xirtus/sexos) and usable on any host.

No linked C or C++ engine, no external binaries. Models are GGUF files read in
place, so loading copies nothing.

Licence: GPL-3.0-only.

## Use

```sh
cargo build --release
./target/release/zebra info  model.gguf
./target/release/zebra run   model.gguf -p "The capital of France is" -n 40
./target/release/zebra serve model.gguf --port 8080     # OpenAI-compatible API
./target/release/zebra bench
```

`zebra serve` speaks `/v1/chat/completions` (streaming, tools), `/v1/completions`
and `/v1/models`, so existing OpenAI clients work against `http://127.0.0.1:8080/v1`.
Each connection gets its own thread; requests take turns on the model. A client that
hangs up is noticed (while queued, while its prompt is read, or mid-reply) and its work
stops, so it never blocks the next request. `--timeout SECS` (default 600) caps each
request, and every request prints one log line (prompt and cached tokens, reply
length, queue time, tok/s) to stderr.

Runs Llama 2/3, Mistral, Mixtral, Qwen 2/3 and Qwen3-MoE GGUFs in F32, F16, BF16,
Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 and Q2_K to Q6_K, with AVX2 (x86-64) and NEON (ARM64)
kernels and a portable fallback everywhere else.

Generation uses speculative decoding: Zebra guesses the next few tokens from
earlier text (prompt lookup) and checks them all in one pass over the weights.
The reply is exactly what plain decoding would give; `--draft 0` (or `"draft": 0`
in the API) turns it off.

On CPUs with AVX-512 VNNI, Q4_K and Q6_K matrices are rearranged at load into a
packed layout (sixteen rows interleaved for `vpdpbusd`) that serves prompts,
guess checks and single tokens alike. On Linux and macOS the model file is mapped
rather than read, and the pages of the packed matrices are handed back to the OS,
so the weights sit in memory once (a 679 MiB model: 709 MiB resident instead of
1.39 GiB). `--no-pack` turns packing off; `ZEBRA_NO_MMAP=1` reads the file instead. Plan: [docs/PLAN.md](docs/PLAN.md).
