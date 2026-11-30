# Zebra speedup ideas (Fable review, 2026-11-30)

Read-only review of Zebra main at 2f3e96e/dcc28a0. All numbers are back-of-envelope estimates.

**Framing:** decode is bandwidth-bound; prompt reading is compute-bound. For a 3B Q4_K_M model (about 2.0 GB) on the x17, decode tops out around 20-25 tok/s from DDR4 and around 220 tok/s from VRAM. On the Mac, the gap is mostly missing AArch64 code, not tuning.

## Ranked ideas (first three = do first)

1. **AArch64 parity pack.**
   - Port the packed panels to NEON with lane-indexed SDOT. Add NEON attention and softmax, and a NEON Q8_K quantiser.
   - Expected: Mac prompt about 25 → 150-300 tok/s, generation about 30-45 tok/s.
   - Status: done (SDOT panels #11, SME2 prompt reading 166-170 tok/s on the M5).
2. **SexOS memory and scheduler pack.**
   - 1 GB pages for weights, panels and KV cache.
   - Pinned tickless workers, one per physical core, woken with UMWAIT.
   - A static contiguous row span per thread, so each core's prefetch stream runs unbroken.
   - Expected: +10-15% decode and no jitter.
3. **Compact KV cache.**
   - f16 values first, then int8 keys, laid out [layer][head][pos].
   - At 4k context the f32 cache adds about 47% to every token's memory traffic. f16 gives about +19% tok/s and 2-4x the context per GB.
   - Status: f16 done (#12); int8 keys still ahead.
4. **Speculation v2.**
   - Verify a draft tree instead of a single draft.
   - Run a small draft model on the RTX 3070, where it needs no DDR bandwidth.
   - Expected: 3-4 accepted tokens per pass. This is also the easiest first job for Satin (matvec only).
5. **SME2 SMOPA prompt GEMM on M5**, reading the existing panels.
   - Expected: possibly 300-900 tok/s prompt on CPU alone.
6. **Whole model in VRAM**, with the token loop in one address space.
   - Load NVMe straight to VRAM by DMA.
   - Poll GPU fences without a syscall.
   - Split layers between CPU and GPU for models over 8 GB.
7. **Copy-on-write KV snapshots** as a many-slot prefix cache.
   - Forks become free and caches can persist to NVMe.
   - Long system prompts then cost about 0 s.
8. **Exact logit-head screening.**
   - A 2-bit sketch of the output matrix, with exact rescoring of the surviving candidates.
   - Expected: +8-13% decode.
9. **Continuous batching in serve**, so several sequences share one weight pass.
10. **Fused q/k/v and gate/up sweeps.**

## Hot-path issues found
- **AArch64 attention / `ops::dot` are scalar.** This is likely why Mac generation drops as context grows.
- **Pool `for_each` waits for every worker, not for the tasks.** A slow or descheduled thread stalls all ~280 calls per token. This is the likely real reason efficiency cores hurt.
- **The output head runs on every 64-token prompt chunk**, though only the last chunk's logits are needed.
- **Prompt chunks and verify passes allocate fresh buffers each time** (about 10 MB of zeroed buffers per chunk).
- **RoPE sin/cos are recomputed per layer.**
- **The AArch64 sqrt uses 20 Newton steps.** Use `fsqrt`.
- **Off AVX-512, the Q8_K quantiser is scalar.**
- **F16 tensors take the scalar path on ARM.**
- **The x17 defaults to 16 threads; test `-t 8`.**
- **The file was read instead of mapped.** Fixed in PR #11.
