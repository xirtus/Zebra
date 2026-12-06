# Zebra plan

**Zebra = Zero External Binary Rust AI.** SexOS's own local LLM engine: a llama.cpp
replacement in pure Rust that takes the best ideas of the existing engines and fits
SexOS's single address space. The name is the rule: no linked C or C++ engine and no
external binaries in the engine. Test oracles (gguf-py, numpy, later llama.cpp built
in CI) check Zebra and never ship with it.

Target machine: Alienware x17 R1 (i7-11800H Tiger Lake with AVX-512 VNNI, RTX 3070
Laptop 8 GB, Samsung NVMe). It must also run on any recent x86_64 host.

## Shape

```
crates/zebra        no_std + alloc core: GGUF, quant formats, kernels, model, tokenizer, sampler
crates/zebra-cli    host runner: `zebra info | run | bench` (std)
kernels/vulkan      GLSL compute kernels -> SPIR-V for Satin/Bobbin (RTX 3070)
scripts/            oracle fixtures (gguf-py + numpy)
```

SexOS links `crates/zebra` into a program (`apps/zebra` in xirtus/sexos, as a git
dependency or submodule, the way Splicy is). Threads come in through `ops::Pool`, so
SexOS workers, std threads and one core all run the same code.

## What exists (Z1)

- GGUF v2/v3 read in place: metadata, arrays left raw until used, tensor table with
  bounds checks. Nothing is copied but the norm vectors.
- Formats: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K.
  Integer dot products like ggml (activations to Q8_0 / Q8_K once per matvec).
- CPU kernels: AVX2+FMA (+F16C) for Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32,
  picked at run time from CPUID and XCR0 (SexOS programs build for baseline SSE2).
- Models: `llama` (Llama 2/3 incl. rope_freqs, Mistral, Mixtral-style MoE), `qwen2`
  (biases), `qwen3` (q/k norms), `qwen3moe`. GQA, normal and NeoX RoPE, SwiGLU, top-k
  expert routing with per-expert views and hit counters.
- Tokenizers: SentencePiece-style (scores + byte fallback) and byte-level BPE (ranked
  merges, GPT-2 / Llama 3 / Qwen 2 pre-split), literal special tokens.
- Sampler: greedy, temperature, top-k, top-p, min-p, repeat penalty.
- Checks: every format's dequant equals gguf-py bit for bit; SIMD equals scalar; two
  tiny models (llama dense, qwen3moe) match a numpy forward pass to 1e-3, both with
  float activations and with ggml-style Q8 activations.

Bench (4 vCPU cloud Xeon, 4096x4096 matvec): Q4_K 14 GB/s, Q6_K 21 GB/s, Q8_0 21 GB/s,
F16 35 GB/s of weights. Decode speed is bound by weight bandwidth, so GB/s is the number
that matters.

## Stages

| stage | what | proof |
|---|---|---|
| Z1 | CPU core (above) | host oracle tests in CI |
| Z2 | AVX-512 VNNI kernels (`vpdpbusd`), persistent worker pool, batched prompt prefill (GEMM, not matvec), f16 / q8 KV cache | bench + oracle; tok/s on a real 7-8B Q4_K_M on the x17 |
| Z3 | SexOS program `zebra` in Spindle: `zebra run MODEL -p ...`, model read from sexfs | x17 over the Tether OTA |
| Z4 | Zero-copy model mapping: sexfiles lends a file's extents read-only into the program's address space (no read into a heap copy). **ABI change**: new file-map op in sexfiles and a kernel page-lend path (name the syscall when it lands) | x17: RSS stays flat while a 4 GB model loads |
| Z5 | GPU: kernels in `kernels/vulkan` run through Satin + Bobbin on the RTX 3070; whole layers on GPU, f16 activations, `dotEXT` int8 matvec | per-kernel parity with the CPU reference, then logits parity |
| Z6 | Tiering: experts and layers placed in VRAM, RAM or NVMe by measured hit rate (`State::expert_hits`), prefetch the next layer's likely experts, NVMe reads straight into pinned buffers through sexdrive lanes | 30B-A3B-class MoE on 8 GB VRAM + RAM |
| Z7 | OpenAI-compatible HTTP API (`/v1/chat/completions`, streaming), chat templates, multiple sequences, a Paddler-style balancer across machines later | curl + existing clients |
| Z8 | Native SexOS chat app (macOS / KDE look) and an agent layer (ideas from Goose, Jan, AnythingLLM), documents and tools | Andreas on the x17 |
| Z9 | llama.cpp parity in CI: build llama.cpp (MIT) in CI only and compare logits on real small models | CI |

Datacenter scale (vLLM as Soma's datacenter backend, Vulkan before CUDA, what it means for
crafts): [DATACENTER.md](DATACENTER.md).

Also on the list: Gemma / Phi-3 / DeepSeek architectures, IQ quant formats, speculative
decoding, LoRA, grammar-constrained sampling, embeddings read on the GPU (the
endpoint and log-probabilities are in: `crates/zebra/src/logprob.rs`).

LoRA: adapters stay apart from the weights (`crates/zebra/src/lora.rs`) and are picked per
request (`"crafts"`). Done on the CPU; the Metal passes are next.

## GPU ABI (with the Satin/Bobbin thread)

Kernels are SPIR-V compute with set 0 storage buffers and one push-constant block of at
most 128 bytes, matching Satin's root table (cb0 0x280 bytes: groups 0x00, push 0x10,
binding addresses 0x100 + 8n, sizes 0x200). Feature floor taken from Magnitude: Vulkan
1.3, buffer device address, 32-wide subgroups, integer dot product, 8/16-bit storage,
`VK_KHR_workgroup_memory_explicit_layout`. Kernel list and what each needs from Bobbin:
`kernels/vulkan/README.md`.

## References and licences

Zebra's code is our own (GPL-3.0-only). Ideas and formats come from:

| project | licence | what we take |
|---|---|---|
| ggml / llama.cpp | MIT | GGUF and block formats, dot-product scheme, logits oracle (CI only) |
| gguf-py | MIT | test oracle (dequantisers, writer) |
| candle, mistral.rs | MIT / Apache-2.0 | Rust model structure, chat templates |
| Magnitude / Seismic | Apache-2.0 | Vulkan floor, expert tiering across VRAM / RAM / NVMe |
| Paddler | Apache-2.0 | balancer design (Z7) |
| Goose, Jan, AnythingLLM, Bionic-GPT | Apache-2.0 / various | app and agent layer ideas only (Z8); check each licence before borrowing code |

MIT and Apache-2.0 code can be adapted into GPL-3 code with attribution.
