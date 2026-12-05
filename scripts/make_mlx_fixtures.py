#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Writes mixed-bit MLX model folders and what mlx_lm generates from them.

The oracle for `zebra import` on Fnords-style models: tiny random Qwen 3 models,
quantised by mlx_lm with a different width per layer (every width and group size MLX
has, some layers left in float), saved the way mlx_lm saves any model, loaded back
with `mlx_lm.load`, and run greedily. Zebra's test imports each folder and must
produce the same tokens and the same text (crates/zebra-cli/tests/mlx_mixed.rs).

  pip install "mlx[cpu]" mlx-lm     # plain `mlx` on a Mac
  python3 scripts/make_mlx_fixtures.py

Outputs (crates/zebra-cli/tests/fixtures/mlx/<name>/):
  config.json, model.safetensors, tokenizer.json, ...   the MLX folder
  expected.json   prompts, their token ids, mlx_lm's greedy tokens and text (with
                  float32 arithmetic, and in the folder's own dtype), and the logits
                  after the first prompt
"""
import itertools
import json
import os
import shutil
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models import qwen3
from mlx_lm.utils import quantize_model, save_config, save_model
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

OUT = os.path.join(os.path.dirname(__file__), "..", "crates", "zebra-cli", "tests", "fixtures", "mlx")
NEW_TOKENS = 48
PROMPTS = [
    "The zebra reads every layer at its own width.",
    "fn main() {\n    println!(\"mixed bits: {}\", 3 + 5);\n}",
    "<|im_start|>user\nWhy keep the scale and the bias as stored?<|im_end|>\n<|im_start|>assistant\n",
    "A model in parts: a small spine, crafts and handbooks, shared and verified.",
]
CORPUS = PROMPTS + [
    "Every group of weights shares a scale and a bias, and each weight is a few bits.",
    "Layers that matter more get more bits; the rest get fewer, or stay in float.",
    "the quick brown fox jumps over the lazy dog 0123456789 times, then again and again",
    "let x = model.layers[3].mlp.down_proj.weight; // 2, 3, 4, 5, 6 or 8 bits",
]
# Qwen's pre-tokenizer split (the one in its tokenizer.json).
QWEN_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]

BASE = {
    "model_type": "qwen3",
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    # Not hidden_size / heads, as in the real Qwen 3 0.6B.
    "head_dim": 32,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 512,
    "eos_token_id": 2,
}
WIDTHS = [(b, g) for g in (32, 64, 128) for b in (2, 3, 4, 5, 6, 8)]


def tokenizer(path):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split(Regex(QWEN_SPLIT), "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=384, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(CORPUS, trainer)
    tok.add_special_tokens(SPECIALS)
    PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>").save_pretrained(path)
    return tok.get_vocab_size()


def build(name, dtype, tied, float_layers, seed):
    """One folder: random weights of `dtype`, a width per matrix, `float_layers` kept float."""
    path = os.path.join(OUT, name)
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    config = dict(BASE, vocab_size=tokenizer(path), tie_word_embeddings=tied)
    config["eos_token_id"] = SPECIALS.index("<|im_end|>") + config["vocab_size"] - len(SPECIALS)

    mx.random.seed(seed)
    model = qwen3.Model(qwen3.ModelArgs.from_dict(config))
    # Weights wide enough that the layers matter, and norms that are not all ones.
    def init(p):
        if p.ndim == 2:
            return mx.random.normal(p.shape) * (1.5 / p.shape[1] ** 0.5)
        return 1.0 + 0.2 * mx.random.normal(p.shape)
    model.update(tree_map(init, model.parameters()))
    model.set_dtype(dtype)

    # A different width for every matrix, in a fixed order; groups that do not
    # divide a matrix's columns are passed over.
    widths = itertools.cycle(WIDTHS)
    chosen = {}

    def predicate(layer_path, module):
        if not hasattr(module, "to_quantized") or any(layer_path.startswith(f"model.layers.{l}.") for l in float_layers):
            return False
        cols = module.weight.shape[-1]
        bits, group = next(w for w in widths if cols % w[1] == 0)
        chosen[layer_path] = (bits, group)
        return {"bits": bits, "group_size": group, "mode": "affine"}

    model, config = quantize_model(model, config, 64, 4, mode="affine", quant_predicate=predicate)
    save_model(path, model, donate_model=False)
    save_config(config, os.path.join(path, "config.json"))

    # From here on it is whatever mlx_lm makes of the folder.
    model, tok = load(path)

    def greedy(ids):
        return [int(t) for t, _ in generate_step(mx.array(ids), model, max_tokens=NEW_TOKENS)]

    prompts = [tok.encode(p, add_special_tokens=False) for p in PROMPTS]
    # mlx_lm computes in the dtype of the weights. In half or bfloat16 its own
    # rounding (3 to 4 digits a step) decides near ties, so those tokens are kept
    # apart (`ids_native`) from the ones the same weights give in float32 (`ids`).
    native = [greedy(ids) for ids in prompts]
    model.set_dtype(mx.float32)
    expected = {"new_tokens": NEW_TOKENS, "widths": {k: list(v) for k, v in chosen.items()}, "cases": []}
    for i, (prompt, ids) in enumerate(zip(PROMPTS, prompts)):
        out = greedy(ids)
        case = {"prompt": prompt, "prompt_ids": ids, "ids": out, "text": tok.decode(out, skip_special_tokens=True), "ids_native": native[i]}
        if i == 0:
            logits = model(mx.array(ids)[None])[0, -1]
            case["logits"] = [float(v) for v in np.array(logits)]
        expected["cases"].append(case)
    with open(os.path.join(path, "expected.json"), "w") as f:
        json.dump(expected, f)
    used = sorted({v for v in chosen.values()})
    distinct = len({tuple(c["ids"]) for c in expected["cases"]})
    same = sum(c["ids"] == c["ids_native"] for c in expected["cases"])
    print(f"{name}: {len(chosen)} quantised matrices, {len(used)} layouts, {distinct} distinct outputs, {same}/{len(PROMPTS)} the same in the native dtype", file=sys.stderr)


def main():
    # Float scales: the arithmetic is float32 on both sides, so the logits agree too.
    build("qwen3-mixed-f32", mx.float32, tied=True, float_layers=[2], seed=7)
    # What Fnords writes: bfloat16 weights, scales and biases.
    build("qwen3-mixed-bf16", mx.bfloat16, tied=False, float_layers=[1], seed=8)
    # Half scales, as most mlx-community models have.
    build("qwen3-mixed-f16", mx.float16, tied=True, float_layers=[], seed=9)


if __name__ == "__main__":
    main()
