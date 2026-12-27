# Zebra GPU kernels (Vulkan compute, GLSL 4.60 → SPIR-V)

First kernels for the RTX 3070 path through Satin (driver core) and Bobbin (SPIR-V →
sm_86) in SexOS. They follow Satin's root-table ABI (cb0, 0x280 bytes):

| cb0 offset | holds |
|---|---|
| 0x00 | workgroup counts |
| 0x10 | push constants, at most 128 B (`layout(push_constant)` below) |
| 0x100 + 8n | 64-bit address of set 0, binding n |
| 0x200 | buffer sizes |

Every kernel uses only set 0 storage buffers and one push-constant block.

| kernel | grid | needs from Bobbin |
|---|---|---|
| `dequant_q4k.comp` | one invocation per element | straight-line + `if` (V1) |
| `rope.comp` | one invocation per rotated pair | straight-line + `if`, sin/cos (V1 + transcendental) |
| `rms_norm.comp` | one workgroup of 256 per vector | loops, shared memory, barrier (V2) |
| `softmax.comp` | one workgroup of 256 per row | loops, shared memory, barrier (V2) |
| `matvec_q4k.comp` | one subgroup (32) per output row | loops, `subgroupAdd` (V2 + subgroups) |
| `matvec_q6k.comp` | one subgroup (32) per output row | as Q4_K, plus unaligned byte reads and int8 scales |
| `matvec_a4.comp` | one subgroup (32) per output row | A4_64 (`zebra import`, MLX 4-bit): f16 scale + bias per 64 weights; each lane one word of one of four blocks |
| `matvec_affine.comp` | one subgroup (32) per output row | every `Affine` layout (2-8 bits, groups 32/64/128, f16/bf16/f32 header); push `{cols, rows, bits, group, head}`; each lane whole blocks |
| `kv_store.comp` | one invocation per element | f16 stores (`float16_t`) |
| `attention.comp` | one workgroup of 256 per query head | loops, shared memory, f16 loads, exp |
| `silu_mul.comp`, `add.comp` | one invocation per element | straight-line + exp |
| `copy.comp` | one invocation per word | straight-line (uploads and read-backs) |
| `argmax.comp` | one workgroup of 256 | loops, shared memory, barrier; lowest-id tie break, writes `tok_cur[0]` and `tok_out[step]` |
| `embed_row.comp` | one invocation per element | reads `tok_cur[0]`, dequantizes/copies one row (`Q4_K`, `Q6_K`, `A4_64`, `Affine`, `F16`, `F32`) times `scale` |

Formats match `crates/zebra/src/quant.rs` (ggml's block layouts). Q4_K blocks are 144
bytes, read here as 36 little-endian `uint`s. The integer `dotEXT` (Q8_K activations)
version of the matvec comes after Bobbin has int8 dot product (V5).

Each `.spv` next to its `.comp` is the committed build (glslang 15.1.0 from Ubuntu
24.04, `-V --target-env vulkan1.3`, no optimizer). `scripts/build_kernels.sh` rebuilds
them; CI runs it with `--check` and fails on any difference.

`fixtures/` holds expected outputs from the CPU reference (`crates/zebra/src/quant.rs`,
itself checked against gguf-py), kept current by `crates/zebra/tests/kernel_fixtures.rs`:

| fixture | contents |
|---|---|
| `dequant_q4k.in.bin` | two Q4_K blocks, 288 bytes (push constant `n` = 512) |
| `dequant_q4k.out.bin` | their 512 f32 values, little-endian |
| `rope.x.in.bin`, `rope.freq.bin` | 256 f32 input (heads 4, head_dim 64, rot 64), 32 inverse frequencies (base 10000) |
| `rms_norm.x.in.bin`, `rms_norm.w.in.bin`, `rms_norm.out.bin` | 2 vectors of n = 1000 (2 workgroups), eps 1e-5 |
| `softmax.in.bin`, `softmax.out.bin` | 3 rows, len 700, stride 768 (3 workgroups); padding untouched |
| `matvec_q4k.w.in.bin`, `.x.in.bin`, `.out.bin` | 6 rows x 512 cols Q4_K (6 x 288 bytes), f32 x, 6 f32 out (2 workgroups of 4 rows) |
| `rope.mode0.out.bin`, `rope.mode1.out.bin` | rotated at pos 37, adjacent pairs / halves; match within ~1e-5 (MUFU sin/cos) |

Reductions sum in a different order on the GPU, so compare rms_norm, softmax and matvec within ~1e-5 relative.
