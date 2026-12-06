# Zebra at datacenter scale: build a CUDA backend, or lean on vLLM?

Study for workstream Z6, 2026-12-06. Docs only, no code. Question: how does the
Soma system (Zebra as engine, crafts as unfused LoRA, a hub that re-verifies
crafts) reach big rigs and datacenters, so that one craft format works from a
16 GB laptop to an 8-GPU node? Options weighed: a CUDA backend in Zebra, a Vulkan
backend in Zebra, vLLM (or SGLang), and MLX distributed.

## Recommendation

1. **Do not build a CUDA backend in Zebra now.** For datacenter serving and for
   hub re-verification of anything that needs NVIDIA hardware, add vLLM as a
   backend kind next to Zebra in Soma (`kind = "vllm"`, OpenAI API, one adapter
   per request through the `model` field). vLLM already does what a datacenter
   Zebra would have to rebuild: continuous batching across different adapters,
   tensor, pipeline and expert parallelism over many GPUs and nodes, and a
   batch-invariant (reproducible) mode. SGLang is the fallback with the same
   shape. Cost to us: an adapter converter and a backend kind, days not months.
2. **Zebra's next GPU backend after Metal is Vulkan, not CUDA**, scoped to one
   consumer GPU per box. It is already stage Z5 of [PLAN.md](PLAN.md), it is
   the only GPU path SexOS can use (Satin and Bobbin take SPIR-V, see
   [kernels/vulkan/README.md](../kernels/vulkan/README.md)), and it covers the
   "kid's laptop or gaming PC" tier on NVIDIA, AMD and Intel under Linux and
   Windows. It does not need to win the datacenter.
3. **Apple big rigs stay on Zebra Metal, one box at a time.** An M5 Ultra with
   256 GB holds every model this project plans to run in 2027 on one machine.
   MLX distributed is not a craft runtime as it stands: `mlx_lm.server` refuses
   adapters in distributed mode and reloads the whole model when the adapter
   changes (details below). Revisit a Zebra pipeline split over Thunderbolt 5
   only when a second Ultra exists.
4. **Make crafts runtime-neutral now** (the contract changes listed at the end),
   so a craft trained on a laptop through Fnords can be re-verified on vLLM in a
   datacenter and the receipt still means the same thing. This is the part that
   cannot wait: once crafts are published, their format is hard to change.
5. **Add a cross-runtime canary to the hub**: periodically score one craft on
   Zebra and on vLLM against the same base family and check that the two
   reports agree within the contract's tolerance (CONTRACT.md B5). That is what
   lets a hub trust receipts from runtimes it did not write.

When to revisit a CUDA backend: if a craft kind we need at datacenter scale
cannot run on vLLM (EGM organs, energy-guided decoding, a custom sampler that
vLLM's logits-processor hook can't express), or if vLLM's batch-invariant mode
turns out too slow or too narrow for hub verification. Neither is true today.

## What each scale tier needs

| Tier | Hardware | Runs | Needs from the engine |
|---|---|---|---|
| Laptop | 16 GB Mac, or a PC with an 8 GB GPU | ≤4B models, 1 user, a few crafts | Fast single-stream, low memory, per-request crafts. Zebra Metal today; Zebra Vulkan next |
| Big rig | M5 Ultra 256 GB (≈ March 2027), 512 GB Macs, multi-GPU workstations | 30B–200B (4-bit), a household or a team | One box; several chats at once; many crafts mounted |
| Datacenter / hub | Rented H100 or RTX 4090 pools, 8-GPU nodes | Up to Kimi/DeepSeek-class MoE; hub re-verification of every submitted craft; serving many users | Batching across hundreds of sequences with different adapters, multi-GPU and multi-node, reproducible scoring |

Zebra's strength is the first tier and SexOS: one Rust binary, no runtime to
install, `no_std` core. The third tier is a different product (a fleet server),
and an existing open one does it well.

## Options

| | Zebra + CUDA (new) | Zebra + Vulkan (Z5) | vLLM | SGLang | MLX distributed | llama.cpp |
|---|---|---|---|---|---|---|
| Hardware | NVIDIA | NVIDIA, AMD, Intel, SexOS RTX 3070 | NVIDIA (≥ sm_80 for batch invariance), AMD Instinct, Intel XPU | NVIDIA, AMD | Apple silicon, Thunderbolt 5 RDMA | Everything (CUDA, Vulkan, Metal, CPU) |
| Per-request LoRA, unfused | Would have to be written | Would have to be written (CPU and Metal already do it) | Yes: adapter chosen by the `model` field; loaded at start (`--lora-modules`) or at run time (`/v1/load_lora_adapter`) [1] | Yes: `lora_path` per request, GPU pool of `max_loras_per_batch` adapters, LRU eviction [2] | No: server refuses adapters in distributed mode [5] | Yes (`lora` field, id + scale), but only adapters given at start, and requests with different LoRA sets are not batched together [4] |
| Different adapters in one batch | Would have to be written (SGMV-style) | Would have to be written | Yes (S-LoRA/Punica design; `max_loras` per batch) [1][6][7] | Yes (`csgmv` / Triton backends) [2] | n/a | No [4] |
| Multi-GPU / multi-node | Would have to be written (NCCL) | Not planned | TP, PP, DP, EP; Ray or native multiprocessing across nodes [3] | Yes | TP/PP across Macs [5][8] | RPC backend, limited |
| Reproducible scoring | Ours to design | Ours to design | `VLLM_BATCH_INVARIANT=1`: output independent of batch size and order; beta; costs speed; LoRA reductions made fixed-order [9] | Deterministic mode exists (not checked here) | Not checked | Not documented |
| Weight formats | GGUF, MLX 4-bit | GGUF, MLX 4-bit | bf16/fp16, FP8, GPTQ, AWQ, MXFP4 with LoRA; GGUF + LoRA unsupported; bitsandbytes + LoRA unclear [10] | Similar to vLLM | MLX | GGUF |
| Licence | GPL-3.0 (ours) | GPL-3.0 (ours) | Apache-2.0 | Apache-2.0 | MIT | MIT |
| Fits "Zero External Binary" | Driver only (libcuda, loaded at run time, e.g. via `cudarc` [11]) | Driver only (Vulkan loader) | No: Python + PyTorch + CUDA libs, a separate process | No | No | No (C++) |

vLLM runs outside Zebra as a separate server, the same way the eval runner
already talks to any OpenAI-compatible endpoint. That keeps Zebra's own rule
(no linked C/C++ engine inside Zebra) intact: Soma picks a backend, Zebra stays
pure Rust.

## Costs

### Measured: running a verification suite on the engines we have

New measurement for this study, cloud VM, 4 vCPU Xeon with AVX-512 VNNI, Zebra
main at 7deb40f, `zebra run` with Llama 3.2 3B Instruct Q4_K_M (unsloth GGUF),
1501-token prompt, 128 tokens generated, `--draft 0`, two runs:

| Engine | Prompt reading | Generation |
|---|---|---|
| Zebra CPU, 4 vCPU cloud VM (this study) | 94.5–95.4 tok/s | 8.0–8.5 tok/s |
| Zebra Metal, M5 MacBook 16 GB (README, MLX 4-bit, with a rank-8 craft) | 1381 tok/s | 54.0–55.4 tok/s |

A hub verification of one craft is one eval run of the candidate (the baseline
report for a base and suite hash can be reused). Upper bound for the current
48-task public suite with whole-file answers: 48 × 4096 generated tokens ≈ 197k
generated, plus ≈ 3k prompt tokens a task ≈ 144k read.

| Where | Prompt | Generation | Wall time per run | Note |
|---|---|---|---|---|
| Zebra CPU, 4 vCPU (measured rates above) | ≈ 25 min | ≈ 6.6 h | ≈ 7 h | One request at a time; too slow for a hub, fine as a last-resort verifier |
| Zebra Metal, M5 16 GB (measured rates) | ≈ 2 min | ≈ 1 h | ≈ 1 h | What macq does today |
| vLLM, one H100 PCIe (estimate, not measured) | seconds | ≈ 1–4 min | a few minutes | See below |

The H100 line is an estimate from the datasheet, not a run: decoding is bound by
reading the weights, ≈ 6.4 GB for a 3B model in bf16, and an H100 PCIe reads
2 TB/s (SXM 3.35 TB/s) [12], so at most ≈ 310 decode steps a second; with all 48
tasks batched into each step, 4096 steps take ≥ 13 s at that ceiling, and a few
minutes even at a tenth of it. At $1.99–2.89 an hour for an H100 PCIe on RunPod,
or $0.34–0.89 an hour for an RTX 4090 [13] (marketplace medians quoted in
December 2026 put an H100 at $1.92–2.29 [14]), one craft verification on a 3B
base costs cents of GPU time. The code-running part of each task (cargo build
and tests in the sandbox) runs on the CPU whichever engine generated the patch,
and is likely the larger share of a verification at this scale. A first real
vLLM run should replace this estimate before anyone budgets on it.

Cost for big bases: a DeepSeek- or Kimi-class MoE needs a full 8-GPU node, about
8 × $2–3 an hour at the prices above; that is a hub's cost, not a user's.

### Engineering cost of a Zebra CUDA backend

Measured on this repository: the Metal backend is 3,308 lines of Rust
(`crates/zebra-metal`) plus 1,700 lines of Metal kernels (`kernels/metal/zebra.metal`)
and 465 more on the prefill branch, 34 commits, and it is still behind MLX at
long prompts (1580 vs 2062 tok/s at 575 tokens) and at two or more chats at once
(103–106 vs 113 tok/s at 2, 137–150 vs 188–189 at 4; README). A CUDA backend of
the same scope would cost about the same and give a single-GPU, single-node
engine. Datacenter use needs, on top of that, everything in the vLLM column:
paged key/value memory with continuous batching over hundreds of sequences,
mixed-adapter batching kernels (Punica reports 12× throughput over systems
without them, at about 2 ms a token [7]), NCCL tensor/pipeline/expert
parallelism, FP8/FP4 kernels, and a reproducible mode. Each of those is a
project of its own, for hardware nobody in this project owns until a hub
exists. That is the main argument against it.

### Vulkan: what to expect

Evidence on Vulkan against CUDA for LLM kernels on the same NVIDIA card is
mixed: NVIDIA reports llama.cpp's Vulkan backend competitive with CUDA, and
sometimes faster, when the cooperative-matrix-2 extension is available [15];
independent users report generation within about 0–25% of CUDA and prompt
reading behind, up to 3× on an RTX 4080 [16][17]. For Zebra's purpose
(single-user, single-GPU, plus SexOS) generation speed is what users feel, and
it is bandwidth-bound on both APIs. Prompt reading needs the cooperative-matrix
extensions, which is the same lesson as the M5's matrix units on Metal.

## MLX distributed, checked in the source

mlx-lm main (`mlx_lm/server.py`, mlx-lm 0.32.2 on PyPI, mlx 0.32.5), read for
this study [5]:

- `_load` raises `"Loading with adapters or draft models not supported in
  distributed mode"` when the server runs across several machines.
- An adapter is part of the model key `(model_path, adapter_path,
  draft_model_path)`; a request naming a different adapter frees the model and
  loads it again with that adapter. That is per-request in the API but not
  unfused in memory, and switching costs a model load.
- `sharded_load` supports pipeline and tensor groups, and macOS 26.2 adds RDMA
  over Thunderbolt 5 with Apple's JACCL collectives [8].

So MLX distributed can run one big base across Macs, but not a Soma epoch with
crafts. Zebra Metal on one Ultra covers the 2027 plan; the one open question is
a model above ≈ 200 GB at 4-bit, which needs two boxes. When that happens, a
pipeline split in Zebra (layers on box A, layers on box B, one activation vector
per token over Thunderbolt) is the small version to build, and adapters stay
per-request because each box mounts the craft slices for its own layers.

## Hub re-verification across runtimes

The contract already allows it: receipts are statistical, environment is not
part of the comparison key, and agreement is within two standard errors
(CONTRACT.md B1, B5). Re-verifying a laptop's Zebra receipt on a datacenter's
vLLM is legal as long as both run the same base hash (or a family member with
its own receipt, A1) and the same suite and sampling. What a hub should add:

- **Cross-runtime canary.** A small, fixed set of crafts scored on Zebra and on
  vLLM, each release of either, with the reports compared task by task. A
  disagreement beyond tolerance blocks that runtime version from producing hub
  receipts until explained. Same idea as Zebra's parity canaries on macOS CI.
- **Reproducible mode on the hub.** Run vLLM with `VLLM_BATCH_INVARIANT=1` so a
  hub's own score does not depend on what else was in the batch; Thinking
  Machines' measurement behind it: 1,000 greedy runs of one prompt on vLLM gave
  80 distinct completions by default and 1 with batch-invariant kernels, at a
  cost in speed (one task 26 s → 42 s) [18]. Zebra already gives the same reply
  alone and batched with `--exact`.
- **Runtime recorded, not keyed.** The receipt's `environment` / `ext` names the
  runtime, version and flags (already allowed), so a canary failure can find
  every receipt that runtime produced.
- **Organ crafts are Zebra-only.** EGM organs (`zebra serve --organ`) have no
  vLLM equivalent. Their receipts come from Zebra on CPU, Metal or later Vulkan,
  which is fine: they are small.

## What this means for the craft format (unfused per-request LoRA)

The format must describe the math, not one runtime's file layout, so the same
craft mounts on Zebra, vLLM, SGLang, llama.cpp and mlx-lm. Concrete points for
contract v0.2 (workstream S3):

1. **Define alpha.** `craft.toml` `[adapter]` has `rank` and `alpha` but the
   contract never says what alpha means. Fnords writes `alpha = scale × rank`
   (`packages/mlx-recover/.../package.py`, `crates/fnords-rs/src/stages/package.rs`)
   while mlx-lm's own config stores the absolute `scale` (default 20) and PEFT
   scales by `alpha / r` (or `alpha / √r` with rsLoRA). Write it down: the
   correction is `y = W x + (alpha / rank) · B (A x)`, and add `rslora = false`
   for the other case. Every runtime then derives its own number from that.
2. **Layout is a declared, convertible format.** Keep `format = "mlx-lora"` as
   the payload Fnords writes. mlx-lm stores `lora_a` as `in × rank` and
   `lora_b` as `rank × out` (`mlx_lm/tuner/lora.py`); PEFT and vLLM want
   `lora_A.weight` `rank × in` and `lora_B.weight` `out × rank`, with
   `adapter_config.json` holding `r`, `lora_alpha`, `target_modules`. The
   conversion is two transposes and a key rename, done by the host when it
   mounts (Soma's vLLM backend kind), never stored as a second payload, so the
   craft hash stays one value. The converter needs a round-trip test against
   Zebra's own reader (`crates/zebra/src/lora.rs`, `Adapter::from_mlx`).
3. **Targets limited to the seven projections** (`q k v o gate up down`). Zebra
   supports exactly those; vLLM skips embeddings and `lm_head` by default, and a
   LoRA on `lm_head` turns off vLLM's prompt log-probabilities [1], which the
   eval suite's reference-fix loss (`solution_nll.py`) needs. Hub-eligible
   crafts should not adapt embeddings or the output head.
4. **Rank fits a slot.** vLLM reserves slots at a server-wide
   `max_lora_rank` chosen from 1, 8, 16, 32, 64, 128, 256, 320, 512
   (`vllm/config/lora.py`), and SGLang likewise sizes its pool at start [2]. A
   hub should publish the maximum rank it serves; Fnords' default ranks are well
   inside it. MoE expert LoRA has its own slot rank in vLLM
   (`max_expert_lora_rank`) and two layouts (per-expert 2D and fused 3D) [1]:
   when Fnords trains expert LoRA, the contract should name which.
5. **Plain LoRA only, for now.** DoRA, LoRA on biases or norms, and other
   variants are not served alike across runtimes. Keep `kind = "lora"` meaning
   exactly the formula in point 1; anything else is a new kind with a
   `[runtime]`, like organs.
6. **Base families are required for the datacenter path.** vLLM serves bf16,
   FP8, GPTQ and AWQ bases with LoRA, not MLX 4-bit, and not GGUF with LoRA
   [10]. A craft trained on a laptop's MLX 4-bit base therefore reaches a
   datacenter only through contract A1: the same family, a different `base.hash`
   (say bf16), and its own receipt measured there. A1 already says this; the
   study confirms it is the normal case, not an edge case, so hubs should expect
   to hold one baseline per (family member, suite) pair.
7. **`[[compatible]]` should be a separate signed statement**, not inside
   `craft.toml` (open item in CONTRACT.md). A hub that verifies an old craft on
   a newly supported datacenter build has to add compatibility after
   publication, and the craft hash must not change when it does.
8. **Mixing several crafts is per-runtime.** Zebra mounts several crafts in one
   request (`"crafts": [...]` with scales); vLLM and SGLang serve one adapter per
   request. Until a hub merges crafts (study H2), a multi-craft epoch is
   verified on Zebra, or as one merged craft on vLLM. The receipt subject must
   say which.

## Sources

Checked 2026-12-06. Items marked (code) were read in the project's source.

1. vLLM, LoRA adapters: https://docs.vllm.ai/en/latest/features/lora/ ; slot ranks in `vllm/config/lora.py` (code, main)
2. SGLang, LoRA serving: https://docs.sglang.io/advanced_features/lora.html
3. vLLM, parallelism and scaling: https://docs.vllm.ai/en/latest/serving/parallelism_scaling/
4. llama.cpp server README (`lora` field, `/lora-adapters`): https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
5. mlx-lm `mlx_lm/server.py` and `mlx_lm/utils.py` `sharded_load` (code, main): https://github.com/ml-explore/mlx-lm
6. S-LoRA, Serving Thousands of Concurrent LoRA Adapters, arXiv:2311.03285
7. Punica, Multi-Tenant LoRA Serving, arXiv:2310.18547 (MLSys 2024)
8. Apple, WWDC26 session 233 (RDMA over Thunderbolt 5 from macOS 26.2, JACCL): https://developer.apple.com/videos/play/wwdc2026/233/
9. vLLM, batch invariance: https://docs.vllm.ai/en/latest/features/batch_invariance/
10. vLLM issue 29424, LoRA support per quantization method: https://github.com/vllm-project/vllm/issues/29424
11. cudarc (Rust CUDA bindings, dynamic loading by default): https://github.com/chelsea0x3b/cudarc
12. H100 memory bandwidth (secondary spec table; confirm against NVIDIA's datasheet): https://portal.mlcloud.uni-tuebingen.de/user-guide/_specs/gpu/h100/
13. RunPod pricing: https://www.runpod.io/pricing
14. Price snapshot December 2026: https://aliteq.com/runpod-vs-vast-vs-lambda-cheapest-gpu-cloud and https://klymentiev.com/blog/runpod-vs-lambda-vs-vast
15. Phoronix on NVIDIA's Vulkanised 2025 talk: https://www.phoronix.com/news/NVIDIA-Vulkan-AI-ML-Success
16. NVIDIA forum, Vulkan as an alternative backend for llama.cpp: https://forums.developer.nvidia.com/t/vulkan-as-alternative-backend-for-llama-cpp/363516
17. llama.cpp discussion 10879, Vulkan performance scoreboard: https://github.com/ggml-org/llama.cpp/discussions/10879
18. Thinking Machines, Defeating Nondeterminism in LLM Inference (Sept 2025), via https://simonwillison.net/2025/Sep/11/defeating-nondeterminism ; critique: LLM-42, arXiv:2601.17768

Not verified here: SGLang's deterministic mode, llama.cpp's RPC backend
limits, and the RTX 4080 "3× slower prompt reading" figure, which is one user's
report.
