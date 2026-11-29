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

Formats match `crates/zebra/src/quant.rs` (ggml's block layouts). Q4_K blocks are 144
bytes, read here as 36 little-endian `uint`s. The integer `dotEXT` (Q8_K activations)
version of the matvec comes after Bobbin has int8 dot product (V5).

Build to SPIR-V with any GLSL front end (`glslangValidator -V --target-env vulkan1.3 x.comp`).
Zebra's own Rust host checks each kernel against the CPU reference in `crates/zebra`.
