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
| `quantize_q8k.comp` | one workgroup of 256 per 256-elem block | quantizes `f32[]` to `block_q8_K` (73 uints = 292 B: `d`, packed `qs[256]`, packed `bsums[16]`); matches `quant::quantize_q8_k` |
| `matvec_q4k_dp4a.comp` | 4 subgroups x 2 rows = 8 rows/WG | core SPIR-V 1.6 `OpSDot` (`GL_EXT_spirv_intrinsics` for `glslang 15.1.0`, matching `GL_EXT_integer_dot_product`), shared-mem `Q8_K` broadcast, coalesced 128 B/warp loads, exact `i32` `subgroupAdd` |
| `matvec_q6k_dp4a.comp` | 4 subgroups x 2 rows = 8 rows/WG | core SPIR-V 1.6 `OpSDot`, shared-mem `Q8_K` broadcast, SWAR branchless `q6 -> i8`, exact `i32` `subgroupAdd` |
| `gemm_q4k_dp4a.comp` | `ceil(n/8) x ceil(m/8)`, 8 rows x 8 tokens/WG | core SPIR-V 1.6 `OpSDot` tiled prefill GEMM; reads each `Q4_K` weight byte once per 8 tokens, writes `O[tok * stride + row]` |
| `gemm_q6k_dp4a.comp` | `ceil(n/8) x ceil(m/8)`, 8 rows x 8 tokens/WG | core SPIR-V 1.6 `OpSDot` tiled prefill GEMM; reads/unpacks each `Q6_K` block once per 8 tokens, writes `O[tok * stride + row]` |
| `swiglu_q4k_dp4a.comp` | 4 subgroups x 1 row = 4 rows/WG | fused `silu(Wg . x) * (Wu . x)` in registers (`Q4_K`, `OpSDot`, shared `Q8_K` read once); eliminates intermediate HBM round-trip & `silu_mul` dispatch |
| `swiglu_q6k_dp4a.comp` | 4 subgroups x 1 row = 4 rows/WG | fused `silu(Wg . x) * (Wu . x)` in registers (`Q6_K`, `OpSDot`, SWAR `q6 -> i8`) |
| `qkv_q4k_dp4a.comp` | `ceil((q+k+v)/4)`, 4 rows/WG | fused `Q/K/V` projection sharing one `Q8_K` load (`Wq/Wk` `Q4_K`, `Wv` `Q4_K` via `v_ty=0` or `Q6_K` via `v_ty=1`) |
| `kv_store_int8.comp` | `kv_heads x 2`, 128 threads/WG | symmetric per-head packed `int8` + `f32` scale KV quantizer (`1.94x` smaller vs f16 at `head_dim=128`, `1.88x` at `64`, no f16 overflow/subnormal loss) |
| `kv_dequant_int8.comp` | `ceil(kv_dim/256) x n_pos`, 64 threads/WG | unpacks `n_pos` positions of packed `int8` + `f32` scale K/V back to `f32` |
| `embed_tree.comp` | `ceil(cols/256) x k_nodes`, 256 threads/WG | batched tree embedding lookup reading `VerifyNode[t].token` (`Q4_K`, `Q6_K`, `A4_64`, `Affine`, `F16`, `F32`) |
| `rope_store_tree.comp` | `max(heads, kv_heads) x k_nodes`, 128 threads/WG | fused tree-position RoPE (`base_pos + nodes[t].depth`) + f16 KV slot store (`base_pos + t`), partial RoPE safe |
| `rope_store_tree_int8.comp` | `max(heads, kv_heads) x k_nodes`, 128 threads/WG | fused tree-position RoPE + symmetric per-head `int8` KV store (no 16-bit storage required) |
| `attend_tree.comp` | `heads x k_nodes`, 256 threads/WG | causal draft-tree attention over f16 KV (`0..base_pos` + `nodes[t].ancestors` `u32` bitmask) |
| `attend_tree_int8.comp` | `heads x k_nodes`, 256 threads/WG | causal draft-tree attention over symmetric per-head `int8` KV (no 16-bit storage required) |
| `compact_kv_tree.comp` | `layers x 1`, 256 threads/WG | in-place ascending row compaction (`base_pos + path[t] -> base_pos + t`, `uint` pairs, barrier per step) |
| `compact_kv_tree_int8.comp` | `layers x 1`, 256 threads/WG | in-place ascending `int8` KV compaction (`kc_q`/`vc_q` words + `kc_s`/`vc_s` scales, barrier per step) |

Formats match `crates/zebra/src/quant.rs` (ggml's block layouts). Q4_K blocks are 144
bytes, read here as 36 little-endian `uint`s; Q8_K blocks are 292 bytes (73 `uint`s:
`d` f32, `qs[256]` i8, `bsums[16]` i16).

Runtime dispatch contract (implemented in `no_std` `zebra::vulkan`): use
`quantize_q8k` + `{matvec,gemm}_{q4k,q6k}_dp4a`, `swiglu_{q4k,q6k}_dp4a`, and
`qkv_q4k_dp4a` when `VK_KHR_shader_integer_dot_product` (`shaderIntegerDotProduct`
in Vulkan 1.3) and 32-wide subgroups are advertised; fall back to `matvec_q4k.comp` /
`matvec_q6k.comp` (scalar f32-activation path, kept intact) whenever absent or forced
scalar via `zebra::vulkan::force_scalar(true)`. `kv_store_int8` / `kv_dequant_int8`
need no 16-bit storage extension and cut KV bytes nearly 2x vs f16.

Each `.spv` next to its `.comp` is the committed build (glslang 15.1.0 from Ubuntu
24.04, `-V --target-env vulkan1.3`, no optimizer). `scripts/build_kernels.sh` rebuilds
and runs `spirv-val --target-env vulkan1.3` when installed; CI runs both in `sexos`.

### DP4A push constants and bindings

| kernel | bindings (set 0) | push constants |
|---|---|---|
| `quantize_q8k` | `0: X (f32)`, `1: Q8 (uint)` | `{ uint n_blocks; }` (4 B) |
| `matvec_q4k_dp4a`, `matvec_q6k_dp4a` | `0: W (uint)`, `1: Q8 (uint)`, `2: O (f32)` | `{ uint cols; uint rows; }` (8 B) |
| `gemm_q4k_dp4a`, `gemm_q6k_dp4a` | `0: W (uint)`, `1: Q8 (uint)`, `2: O (f32)` | `{ uint cols; uint n; uint m; uint stride; }` (16 B) |
| `swiglu_q4k_dp4a`, `swiglu_q6k_dp4a` | `0: Wg (uint)`, `1: Wu (uint)`, `2: Q8 (uint)`, `3: O (f32)` | `{ uint cols; uint rows; }` (8 B) |
| `qkv_q4k_dp4a` | `0: Wq`, `1: Wk`, `2: Wv`, `3: Q8`, `4: Q`, `5: K`, `6: V` | `{ uint cols; uint q_rows; uint k_rows; uint v_rows; uint v_ty; }` (20 B) |
| `kv_store_int8` | `0: K`, `1: V`, `2: KC_Q`, `3: KC_S`, `4: VC_Q`, `5: VC_S` | `{ uint head_dim; uint kv_heads; uint q_off; uint s_off; }` (16 B) |
| `kv_dequant_int8` | `0: KC_Q`, `1: KC_S`, `2: VC_Q`, `3: VC_S`, `4: K_OUT`, `5: V_OUT` | `{ uint head_dim; uint kv_heads; uint n_pos; uint q_off; uint s_off; }` (20 B) |
| `embed_tree` | `0: Emb`, `1: VerifyNode[]`, `2: X` | `{ uint cols; uint kind; uint bits; uint group; uint head; float scale; uint k_nodes; }` (28 B) |
| `rope_store_tree` | `0: Q`, `1: K`, `2: V`, `3: F`, `4: VerifyNode[]`, `5: KC`, `6: VC` | `{ uint heads; uint kv_heads; uint head_dim; uint rot; uint base_pos; uint k_nodes; uint mode; uint kv_off; }` (32 B) |
| `rope_store_tree_int8` | `0: Q`, `1: K`, `2: V`, `3: F`, `4: VerifyNode[]`, `5: KC_Q`, `6: KC_S`, `7: VC_Q`, `8: VC_S` | `{ uint heads; uint kv_heads; uint head_dim; uint rot; uint base_pos; uint k_nodes; uint mode; uint q_off; uint s_off; }` (36 B) |
| `attend_tree` | `0: Q`, `1: KC`, `2: VC`, `3: VerifyNode[]`, `4: S`, `5: O` | `{ uint head_dim; uint group; uint kv_dim; uint base_pos; uint k_nodes; uint stride; float scale; uint off; }` (32 B) |
| `attend_tree_int8` | `0: Q`, `1: KC_Q`, `2: KC_S`, `3: VC_Q`, `4: VC_S`, `5: VerifyNode[]`, `6: S`, `7: O` | `{ uint head_dim; uint group; uint kv_heads; uint base_pos; uint k_nodes; uint stride; float scale; uint q_off; uint s_off; }` (36 B) |
| `compact_kv_tree` | `0: KC (uint)`, `1: VC (uint)`, `2: Path` | `{ uint ctx; uint kv_words; uint base_pos; uint path_len; uint off_words; }` (20 B) |
| `compact_kv_tree_int8` | `0: KC_Q`, `1: KC_S`, `2: VC_Q`, `3: VC_S`, `4: Path` | `{ uint ctx; uint kv_heads; uint head_dim; uint base_pos; uint path_len; uint q_off; uint s_off; }` (28 B) |

Speculative draft-tree verify (3–4 tok/pass) ABI and bandwidth roadmap:
[../../docs/SPECULATIVE_TREE_VERIFY.md](../../docs/SPECULATIVE_TREE_VERIFY.md).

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
