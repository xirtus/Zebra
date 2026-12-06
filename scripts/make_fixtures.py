#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Writes Zebra's test fixtures with gguf-py (llama.cpp's MIT Python package) and numpy.

The oracle is independent of Zebra's Rust: gguf-py's numpy dequantisers, and a plain
numpy forward pass over the dequantised weights.

  pip install gguf numpy && python3 scripts/make_fixtures.py

Outputs (crates/zebra/tests/fixtures/):
  quants.gguf      random blocks of every format + `<type>.expect` f32 dequantisations
  tiny-llama.gguf  2-layer llama (normal RoPE, GQA, mixed quant types), SPM vocab
  tiny-moe.gguf    2-layer qwen3moe (NeoX RoPE, q/k norms, biases, 4 experts top-2)
  tiny-qwen.gguf   2-layer qwen3 (NeoX RoPE, q/k norms, biases, dense feed-forward)
  tiny-moe-k.gguf  tiny-moe with Q4_K/Q6_K experts (the GPU's tiled expert kernels)
  tiny-granite.gguf 2-layer granitemoe (normal RoPE, 4 experts top-2, Granite's attention,
                   embedding, residual and logit scales)
  *.logits         f32 LE [len(TOKENS), vocab] reference logits
  *.logprobs       f32 LE [len(TOKENS), vocab] log-softmax of the f64 logits
  *.embed          f32 LE [2, dim] unit-length embeddings of TOKENS: mean-pooled, last token
  *.lora.safetensors, *.lora.json   an mlx-lm style LoRA adapter for each model
  *.lora.logits    reference logits with the adapter folded into the weights
"""
import json
import os
import struct
import sys

import numpy as np
import gguf
from gguf import GGMLQuantizationType as T
from gguf.quants import dequantize, quantize

OUT = os.path.join(os.path.dirname(__file__), "..", "crates", "zebra", "tests", "fixtures")
TOKENS = [1, 300, 301, 7, 42, 299, 3, 260]
RNG = np.random.RandomState(1234)

# Where each format keeps its f16 scale fields, and a sensible magnitude for them.
SCALES = {
    T.Q4_0: [(0, 0.01)], T.Q4_1: [(0, 0.01), (2, 0.05)], T.Q5_0: [(0, 0.005)],
    T.Q5_1: [(0, 0.005), (2, 0.05)], T.Q8_0: [(0, 0.0008)], T.Q2_K: [(80, 0.002), (82, 0.002)],
    T.Q3_K: [(108, 0.0008)], T.Q4_K: [(0, 0.0002), (2, 0.0003)], T.Q5_K: [(0, 0.0001), (2, 0.0003)],
    T.Q6_K: [(208, 0.00003)], T.TQ1_0: [(52, 0.01)], T.TQ2_0: [(64, 0.01)],
}


def random_blocks(qtype, rows, cols):
    be, bb = gguf.GGML_QUANT_SIZES[qtype]
    nb = rows * cols // be
    raw = RNG.randint(0, 256, size=(nb, bb)).astype(np.uint8)
    for at, mag in SCALES[qtype]:
        d = (RNG.uniform(0.5, 1.5, nb) * mag).astype(np.float16)
        raw[:, at:at + 2] = d.view(np.uint8).reshape(nb, 2)
    return raw.reshape(rows, cols // be * bb)


def weight(qtype, rows, cols):
    """Returns (bytes-or-array for the writer, dequantised f32 [rows, cols])."""
    if qtype in SCALES:
        raw = random_blocks(qtype, rows, cols)
        return raw, dequantize(raw, qtype).reshape(rows, cols)
    x = (RNG.standard_normal((rows, cols)) * 0.05).astype(np.float32)
    if qtype == T.F32:
        return x, x
    q = quantize(x, qtype)
    return q, dequantize(q, qtype).reshape(rows, cols)


def add(w, name, qtype, rows, cols):
    data, deq = weight(qtype, rows, cols)
    if qtype == T.F32:
        w.add_tensor(name, data)
    else:
        w.add_tensor(name, data, raw_dtype=qtype)
    return W(deq, qtype)


def experts(w, name, qtype, n, rows, cols):
    parts = [weight(qtype, rows, cols) for _ in range(n)]
    data = np.stack([p[0] for p in parts])
    w.add_tensor(name, data, raw_dtype=qtype)
    return [W(p[1], qtype) for p in parts]


def norm(w, name, n):
    v = (1.0 + RNG.standard_normal(n) * 0.1).astype(np.float32)
    w.add_tensor(name, v)
    return v


def vocab(w):
    pieces = ["<unk>", "<s>", "</s>"] + [f"<0x{b:02X}>" for b in range(256)]
    types = [2, 3, 3] + [6] * 256
    extra = []
    for word in ["▁hello", "▁world", "▁zebra"]:
        for k in range(2, len(word) + 1):
            if word[:k] not in extra:
                extra.append(word[:k])
    for c in "abcdefghijklmnopqrstuvwxyz▁":
        if c not in extra:
            extra.append(c)
    pieces += extra
    types += [1] * len(extra)
    while len(pieces) < 302:
        pieces.append(f"<extra{len(pieces)}>")
        types.append(4 if len(pieces) == 302 else 1)
    scores = [0.0] * 259 + [float(len(p)) for p in pieces[259:]]
    w.add_tokenizer_model("llama")
    w.add_token_list(pieces)
    w.add_token_scores(scores)
    w.add_token_types(types)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    return len(pieces)


Q8_0_ACT = {T.Q4_0, T.Q4_1, T.Q8_0}
Q8_K_ACT = {T.Q4_K, T.Q5_K, T.Q6_K}


def round_away(x):
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5))


def act_round(x, qtype):
    """The activation as the integer dot products see it (ggml's Q8_0 / Q8_K)."""
    x = x.astype(np.float32)
    if qtype in Q8_0_ACT:
        b = x.reshape(-1, 32)
        d = np.abs(b).max(1, keepdims=True) / np.float32(127)
        idv = np.where(d != 0, np.float32(1) / np.where(d != 0, d, 1), 0).astype(np.float32)
        q = round_away((b * idv).astype(np.float32))
        return (q * d.astype(np.float16).astype(np.float32)).reshape(-1)
    if qtype in Q8_K_ACT:
        b = x.reshape(-1, 256)
        out = np.zeros_like(b)
        for i, blk in enumerate(b):
            j = np.argmax(np.abs(blk))
            if blk[j] == 0:
                continue
            isc = np.float32(-127) / blk[j]
            q = np.minimum(round_away((isc * blk).astype(np.float32)), 127)
            out[i] = q * (np.float32(1) / isc)
        return out.reshape(-1)
    return x


class W:
    """A dequantised matrix that remembers its format; `exact` skips act rounding."""
    exact = True

    def __init__(self, deq, qtype):
        self.deq, self.qtype = deq.astype(np.float64), qtype

    def __matmul__(self, h):
        return self.deq @ (h if W.exact else act_round(h, self.qtype).astype(np.float64))

    def __getitem__(self, i):
        return self.deq[i]

    def __mul__(self, k):
        return W(self.deq * k, self.qtype)


def rms(x, g, eps):
    return x / np.sqrt(np.mean(x * x) + eps) * g


def rope(x, heads, hd, pos, base, neox):
    x = x.reshape(heads, hd).copy()
    i = np.arange(hd // 2)
    t = pos * base ** (-2.0 * i / hd)
    c, s = np.cos(t), np.sin(t)
    if neox:
        a, b = x[:, : hd // 2].copy(), x[:, hd // 2:].copy()
        x[:, : hd // 2], x[:, hd // 2:] = a * c - b * s, a * s + b * c
    else:
        a, b = x[:, 0::2].copy(), x[:, 1::2].copy()
        x[:, 0::2], x[:, 1::2] = a * c - b * s, a * s + b * c
    return x.reshape(-1)


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def silu(x):
    return x / (1.0 + np.exp(-x))


def log_softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def forward(m, tokens, full=False):
    """f32 logits [len(tokens), vocab]; with `full`, the f64 logits and the f64
    output-normed last-layer vectors [len(tokens), dim] instead."""
    c = m["cfg"]
    hd = c["dim"] // c["heads"]
    kc = [[] for _ in m["layers"]]
    vc = [[] for _ in m["layers"]]
    out, hidden = [], []
    for pos, tok in enumerate(tokens):
        # Granite's multipliers (1 for every other architecture).
        x = m["embed"][tok].astype(np.float64) * c.get("embed_scale", 1.0)
        res = c.get("residual_scale", 1.0)
        for li, L in enumerate(m["layers"]):
            h = rms(x, L["attn_norm"], c["eps"])
            q, k, v = L["wq"] @ h, L["wk"] @ h, L["wv"] @ h
            if "bq" in L:
                q, k, v = q + L["bq"], k + L["bk"], v + L["bv"]
            if "q_norm" in L:
                q = np.concatenate([rms(qh, L["q_norm"], c["eps"]) for qh in q.reshape(-1, hd)])
                k = np.concatenate([rms(kh, L["k_norm"], c["eps"]) for kh in k.reshape(-1, hd)])
            q = rope(q, c["heads"], hd, pos, c["base"], c["neox"])
            k = rope(k, c["kv"], hd, pos, c["base"], c["neox"])
            # The KV cache holds halves (as in Zebra and llama.cpp's default).
            kc[li].append(k.astype(np.float16).astype(np.float32))
            vc[li].append(v.astype(np.float16).astype(np.float32))
            K, V = np.stack(kc[li]), np.stack(vc[li])
            att = np.zeros(c["heads"] * hd)
            g = c["heads"] // c["kv"]
            for hh in range(c["heads"]):
                kv = hh // g
                sc = softmax(K[:, kv * hd:(kv + 1) * hd] @ q[hh * hd:(hh + 1) * hd] * c.get("attn_scale", 1 / np.sqrt(hd)))
                att[hh * hd:(hh + 1) * hd] = sc @ V[:, kv * hd:(kv + 1) * hd]
            x = x + res * (L["wo"] @ att)
            h = rms(x, L["ffn_norm"], c["eps"])
            if "router" in L:
                p = softmax(L["router"] @ h)
                top = np.argsort(-p, kind="stable")[: c["used"]]
                wts = p[top] / p[top].sum()
                acc = np.zeros_like(x)
                for e, wt in zip(top, wts):
                    acc += wt * (L["down"][e] @ (silu(L["gate"][e] @ h) * (L["up"][e] @ h)))
                x = x + res * acc
            else:
                x = x + res * (L["down"] @ (silu(L["gate"] @ h) * (L["up"] @ h)))
        hidden.append(rms(x, m["out_norm"], c["eps"]))
        out.append(m["output"] @ hidden[-1] / c.get("logit_scale", 1.0))
    if full:
        return np.stack(out), np.stack(hidden)
    return np.stack(out).astype(np.float32)


def model(path, arch, moe, extras=None, expert_types=None):
    extras = moe if extras is None else extras
    dim, heads, kv, ff, nl = 256, 4, 2, 512, 2
    eps, base = 1e-5, 10000.0
    w = gguf.GGUFWriter(path, arch)
    w.add_context_length(64)
    w.add_embedding_length(dim)
    w.add_block_count(nl)
    w.add_feed_forward_length(ff)
    w.add_head_count(heads)
    w.add_head_count_kv(kv)
    w.add_layer_norm_rms_eps(eps)
    w.add_rope_freq_base(base)
    if moe:
        w.add_expert_count(4)
        w.add_expert_used_count(2)
        w.add_expert_feed_forward_length(256)
    nv = vocab(w)
    m = {"cfg": dict(dim=dim, heads=heads, kv=kv, eps=eps, base=base, neox=arch not in ("llama", "granitemoe"), used=2), "layers": []}
    if arch == "granitemoe":
        scales = dict(attn_scale=0.09, embed_scale=3.0, residual_scale=0.5, logit_scale=2.5)
        m["cfg"].update(scales)
        for key, v in (("attention.scale", "attn_scale"), ("embedding_scale", "embed_scale"), ("residual_scale", "residual_scale"), ("logit_scale", "logit_scale")):
            w.add_float32(f"{arch}.{key}", scales[v])
    m["embed"] = add(w, "token_embd.weight", T.Q8_0, nv, dim)
    m["out_norm"] = norm(w, "output_norm.weight", dim)
    m["output"] = add(w, "output.weight", T.Q6_K, nv, dim)
    kinds = [
        dict(q=T.Q4_K, k=T.Q6_K, v=T.Q8_0, o=T.Q4_0, g=T.Q5_K, u=T.Q4_K, d=T.Q6_K),
        dict(q=T.Q2_K, k=T.Q3_K, v=T.Q5_0, o=T.Q4_1, g=T.F16, u=T.Q5_1, d=T.BF16),
    ]
    for l in range(nl):
        t = kinds[l]
        n = lambda s: f"blk.{l}.{s}"
        L = {"attn_norm": norm(w, n("attn_norm.weight"), dim)}
        L["wq"] = add(w, n("attn_q.weight"), t["q"], heads * 64, dim)
        L["wk"] = add(w, n("attn_k.weight"), t["k"], kv * 64, dim)
        L["wv"] = add(w, n("attn_v.weight"), t["v"], kv * 64, dim)
        L["wo"] = add(w, n("attn_output.weight"), t["o"], dim, heads * 64)
        if extras:
            for b, sz in (("bq", heads * 64), ("bk", kv * 64), ("bv", kv * 64)):
                L[b] = (RNG.standard_normal(sz) * 0.02).astype(np.float32)
                w.add_tensor(n(f"attn_{b[1]}.bias"), L[b])
            L["q_norm"] = norm(w, n("attn_q_norm.weight"), 64)
            L["k_norm"] = norm(w, n("attn_k_norm.weight"), 64)
        L["ffn_norm"] = norm(w, n("ffn_norm.weight"), dim)
        if moe:
            r = (RNG.standard_normal((4, dim)) * 1.0).astype(np.float32)
            w.add_tensor(n("ffn_gate_inp.weight"), r)
            L["router"] = W(r, T.F32)
            g, u, dn = expert_types or (t["g"] if t["g"] in SCALES else T.Q8_0, t["u"], t["d"] if t["d"] in SCALES else T.Q8_0)
            L["gate"] = experts(w, n("ffn_gate_exps.weight"), g, 4, 256, dim)
            L["up"] = experts(w, n("ffn_up_exps.weight"), u, 4, 256, dim)
            L["down"] = experts(w, n("ffn_down_exps.weight"), dn, 4, dim, 256)
        else:
            L["gate"] = add(w, n("ffn_gate.weight"), t["g"], ff, dim)
            L["up"] = add(w, n("ffn_up.weight"), t["u"], ff, dim)
            L["down"] = add(w, n("ffn_down.weight"), t["d"], dim, ff)
        m["layers"].append(L)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    W.exact = True
    logits64, hidden = forward(m, TOKENS, full=True)
    logits = logits64.astype(np.float32)
    logits.tofile(path.replace(".gguf", ".logits"))
    log_softmax(logits64).astype(np.float32).tofile(path.replace(".gguf", ".logprobs"))
    unit = lambda v: v / np.sqrt((v * v).sum())
    np.stack([unit(hidden.mean(axis=0)), unit(hidden[-1])]).astype(np.float32).tofile(path.replace(".gguf", ".embed"))
    W.exact = False
    forward(m, TOKENS).tofile(path.replace(".gguf", ".q8.logits"))
    W.exact = True
    lora(path, m, moe)
    return logits


LORA_SCALE = 2.5
LORA_RNG = np.random.RandomState(4321)  # its own stream: the models' weights stay as they were


def lora(path, m, moe):
    """An adapter as mlx-lm saves it (lora_a [in, rank], lora_b [rank, out], rows in
    the checkpoint's order) and the logits of the model with it folded in.

    A GGUF `llama` file has each head's query and key rows rearranged so that
    neighbours rotate (llama.cpp's convert script: reshape(heads, 2, hd/2, ...)
    .swapaxes(1, 2)); the fold applies that to the adapter's rows too."""
    c = m["cfg"]
    names = {"wq": "self_attn.q_proj", "wk": "self_attn.k_proj", "wv": "self_attn.v_proj", "wo": "self_attn.o_proj"}
    if not moe:
        names.update({"gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"})
    tensors = {}
    for li, L in enumerate(m["layers"]):
        for i, (key, mod) in enumerate(names.items()):
            if li == 1 and key in ("wv", "up"):
                continue  # an adapter need not cover every matrix
            rows, cols = L[key].deq.shape
            rank = 3 + (i + li) % 3
            half = (i + li) % 2 == 0
            a = (LORA_RNG.standard_normal((cols, rank)) * 0.08).astype(np.float16 if half else np.float32)
            b = (LORA_RNG.standard_normal((rank, rows)) * 0.08).astype(np.float32 if half else np.float16)
            tensors[f"model.layers.{li}.{mod}.lora_a"] = a
            tensors[f"model.layers.{li}.{mod}.lora_b"] = b
            delta = LORA_SCALE * (a.astype(np.float64) @ b.astype(np.float64)).T
            if key in ("wq", "wk") and not c["neox"]:
                heads = c["heads"] if key == "wq" else c["kv"]
                delta = delta.reshape(heads, 2, rows // heads // 2, cols).swapaxes(1, 2).reshape(rows, cols)
            L[key] = W(L[key].deq + delta, L[key].qtype)
    head, blob = {"__metadata__": {"format": "mlx"}}, b""
    for name, t in tensors.items():
        raw = t.tobytes()
        head[name] = {"dtype": "F16" if t.dtype == np.float16 else "F32", "shape": list(t.shape), "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    hj = json.dumps(head).encode()
    hj += b" " * (-len(hj) % 8)
    with open(path.replace(".gguf", ".lora.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hj)) + hj + blob)
    with open(path.replace(".gguf", ".lora.json"), "w") as f:
        json.dump({"fine_tune_type": "lora", "num_layers": len(m["layers"]), "lora_parameters": {"rank": 4, "scale": LORA_SCALE, "dropout": 0.0}}, f)
    forward(m, TOKENS).tofile(path.replace(".gguf", ".lora.logits"))


def quants(path):
    w = gguf.GGUFWriter(path, "zebra-quants")
    for qt in [T.Q4_0, T.Q4_1, T.Q5_0, T.Q5_1, T.Q8_0, T.Q2_K, T.Q3_K, T.Q4_K, T.Q5_K, T.Q6_K, T.TQ1_0, T.TQ2_0, T.F16, T.BF16]:
        data, deq = weight(qt, 4, 512)
        w.add_tensor(qt.name, data, raw_dtype=qt)
        w.add_tensor(qt.name + ".expect", deq.astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    quants(os.path.join(OUT, "quants.gguf"))
    # New models go last: the random stream decides every earlier file.
    for name, arch, moe in (("tiny-llama", "llama", False), ("tiny-moe", "qwen3moe", True), ("tiny-qwen", "qwen3", False), ("tiny-granite", "granitemoe", True)):
        lg = model(os.path.join(OUT, name + ".gguf"), arch, moe, extras=arch not in ("llama", "granitemoe"))
        print(name, "logits", lg.shape, "argmax", lg.argmax(1).tolist(), "std", float(lg.std()), file=sys.stderr)
    # Experts in the GPU's tiled kinds (Q4_K, Q6_K), so grouped prompt passes take the
    # tiled expert kernels.
    lg = model(os.path.join(OUT, "tiny-moe-k.gguf"), "qwen3moe", True, expert_types=(T.Q4_K, T.Q4_K, T.Q6_K))
    print("tiny-moe-k logits", lg.shape, "argmax", lg.argmax(1).tolist(), "std", float(lg.std()), file=sys.stderr)
