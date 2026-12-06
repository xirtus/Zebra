#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Writes a Llama-3.2-1B-shaped model with random weights, laid out like Q4_K_M, for
speed runs where no real model can be downloaded (the cloud CI). Its text is noise;
only the shapes, formats and byte counts are real.

  python3 scripts/make_bench_model.py OUT.gguf [--layers N] [--vocab N]

With --experts the feed-forward is a mixture of experts (Mixtral-style llama), e.g.
Granite 3.1 1B-A400M's shape, for prompt speed runs of the routed experts:

  python3 scripts/make_bench_model.py moe.gguf --dim 1024 --heads 16 --kv 8 \
      --experts 32 --used 8 --ff 512 --layers 4 --vocab 8000
"""
import argparse
import os
import sys

import numpy as np
import gguf
from gguf import GGMLQuantizationType as T

sys.path.insert(0, os.path.dirname(__file__))
from make_fixtures import SCALES  # noqa: E402

RNG = np.random.RandomState(7)


def blocks(qtype, rows, cols):
    be, bb = gguf.GGML_QUANT_SIZES[qtype]
    nb = rows * cols // be
    raw = RNG.randint(0, 256, size=(nb, bb), dtype=np.uint8)
    for at, mag in SCALES[qtype]:
        d = (RNG.uniform(0.5, 1.5, nb) * mag).astype(np.float16)
        raw[:, at:at + 2] = d.view(np.uint8).reshape(nb, 2)
    return raw.reshape(rows, cols // be * bb)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--dim", type=int, default=2048)
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--ff", type=int, default=8192)
    p.add_argument("--heads", type=int, default=32)
    p.add_argument("--kv", type=int, default=8)
    p.add_argument("--vocab", type=int, default=32000)
    p.add_argument("--experts", type=int, default=0, help="experts a layer (0: dense)")
    p.add_argument("--used", type=int, default=8, help="experts a token")
    a = p.parse_args()
    hd = a.dim // a.heads
    w = gguf.GGUFWriter(a.out, "llama")
    w.add_context_length(4096)
    w.add_embedding_length(a.dim)
    w.add_block_count(a.layers)
    w.add_feed_forward_length(a.ff)
    w.add_head_count(a.heads)
    w.add_head_count_kv(a.kv)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(500000.0)
    if a.experts:
        w.add_expert_count(a.experts)
        w.add_expert_used_count(a.used)
    pieces = ["<unk>", "<s>", "</s>"] + [f"<0x{b:02X}>" for b in range(256)]
    types = [2, 3, 3] + [6] * 256
    letters = "▁abcdefghijklmnopqrstuvwxyz"
    while len(pieces) < a.vocab:
        n = len(pieces)
        pieces.append("▁" + "".join(letters[1 + (n // 26 ** k) % 26] for k in range(4)) + str(n))
        types.append(1)
    w.add_tokenizer_model("llama")
    w.add_token_list(pieces)
    w.add_token_scores([0.0] * len(pieces))
    w.add_token_types(types)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_tensor("token_embd.weight", blocks(T.Q4_K, a.vocab, a.dim), raw_dtype=T.Q4_K)
    w.add_tensor("output_norm.weight", np.ones(a.dim, np.float32))
    w.add_tensor("output.weight", blocks(T.Q6_K, a.vocab, a.dim), raw_dtype=T.Q6_K)
    for l in range(a.layers):
        n = lambda s: f"blk.{l}.{s}"
        w.add_tensor(n("attn_norm.weight"), np.ones(a.dim, np.float32))
        w.add_tensor(n("attn_q.weight"), blocks(T.Q4_K, a.heads * hd, a.dim), raw_dtype=T.Q4_K)
        w.add_tensor(n("attn_k.weight"), blocks(T.Q4_K, a.kv * hd, a.dim), raw_dtype=T.Q4_K)
        w.add_tensor(n("attn_v.weight"), blocks(T.Q6_K, a.kv * hd, a.dim), raw_dtype=T.Q6_K)
        w.add_tensor(n("attn_output.weight"), blocks(T.Q4_K, a.dim, a.heads * hd), raw_dtype=T.Q4_K)
        w.add_tensor(n("ffn_norm.weight"), np.ones(a.dim, np.float32))
        if a.experts:
            ne = a.experts
            w.add_tensor(n("ffn_gate_inp.weight"), RNG.standard_normal((ne, a.dim)).astype(np.float32))
            w.add_tensor(n("ffn_gate_exps.weight"), blocks(T.Q4_K, ne * a.ff, a.dim).reshape(ne, a.ff, -1), raw_dtype=T.Q4_K)
            w.add_tensor(n("ffn_up_exps.weight"), blocks(T.Q4_K, ne * a.ff, a.dim).reshape(ne, a.ff, -1), raw_dtype=T.Q4_K)
            w.add_tensor(n("ffn_down_exps.weight"), blocks(T.Q6_K, ne * a.dim, a.ff).reshape(ne, a.dim, -1), raw_dtype=T.Q6_K)
            continue
        w.add_tensor(n("ffn_gate.weight"), blocks(T.Q4_K, a.ff, a.dim), raw_dtype=T.Q4_K)
        w.add_tensor(n("ffn_up.weight"), blocks(T.Q4_K, a.ff, a.dim), raw_dtype=T.Q4_K)
        w.add_tensor(n("ffn_down.weight"), blocks(T.Q6_K, a.dim, a.ff), raw_dtype=T.Q6_K)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(a.out, os.path.getsize(a.out) >> 20, "MiB", file=sys.stderr)


if __name__ == "__main__":
    main()
