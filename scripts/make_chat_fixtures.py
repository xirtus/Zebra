#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Writes two tiny chat models with random weights for constrained-decoding tests.

  pip install gguf numpy && python3 scripts/make_chat_fixtures.py

Outputs (crates/zebra/tests/fixtures/):
  tiny-chatml.gguf  2-layer llama, byte-level BPE vocab, ChatML template (Qwen-style
                    <tool_call> tags)
  tiny-llama3.gguf  the same weights and vocab under a Llama 3 template

Their text is noise, which is the point: a random model picks tokens a trained one
would not, so the mask has to stop every way out of the schema. The vocabulary is
small (about 1200 tokens) but full of the tokens that make JSON hard: quotes fused
with braces and commas, escapes, whitespace runs, digits, literals cut in two, UTF-8
characters and lone bytes of them, and the chat and tool markup tokens.
"""
import os

import numpy as np
import gguf
from gguf import GGMLQuantizationType as T
from gguf.quants import quantize

OUT = os.path.join(os.path.dirname(__file__), "..", "crates", "zebra", "tests", "fixtures")
RNG = np.random.RandomState(int(os.environ.get("ZEBRA_FIXTURE_SEED", "2026")))


def byte_char(b):
    """GPT-2's byte-to-character table."""
    printable = lambda x: 33 <= x <= 126 or 161 <= x <= 172 or x >= 174
    if printable(b):
        return chr(b)
    return chr(256 + sum(1 for x in range(b) if not printable(x)))


def enc(text):
    return "".join(byte_char(b) for b in text.encode("utf-8"))


JSONISH = [
    '{"', '"}', '":', '": ', '":"', '": "', '","', '", "', '"},', '"}]', '"},{"', '[{', '}]', '["', '"]', '[]', '{}',
    '},', '],', ',"', ', "', ', ', '",', ' "', '\\"', '\\\\', '\\n', '\\t', '\\u', '\\u00', '\\ud83d', '\\/', '\n', '\n  ', '\n    ',
    '\n      ', '  ', '    ', '\t', '\t\t', ' \n', '\n\n', '\r\n', 'true', 'false', 'null', 'tr', 'ue', 'fal', 'se', 'nu',
    'll', 'true}', 'null,', 'false]', '0', '00', '01', '10', '12', '123', '999', '-', '-1', '-0', '.', '.5', '0.', '1.',
    'e', 'E', 'e+', 'e-', '1e5', '+', '"name"', '"arguments"', '"parameters"', 'name', 'arguments', 'parameters',
    '{"name": "', '{"name":"', '", "arguments": {', '"arguments":{', '", "parameters": {', ' {', ' {"', '{\n', '{\n  "',
    '}\n', '}}', '}}}', ']]', '"\n', '",\n', '"\n}', '"}}', '"}}\n', '}\n</', '<', '>', '</', 'tool', '_call', '<tool',
    'call>', 'é', 'ü', 'ß', '日本', '中', '文', '😀', 'ñ', '—', '…', 'city', 'unit', 'celsius', 'fahrenheit', 'Paris',
    'Berlin', 'query', 'title', 'start', 'level', 'expr', 'to', 'subject', 'body', 'text', 'priority', 'tags', 'value',
    'shape', 'radius', 'w', 'h', 'kind', 'version', 'children', 'label', 'items', 'get_weather', 'search', 'create_event',
    'set_volume', 'calc', 'send_email', 'add_todo', 'make_tree', 'set_value', 'draw', 'ping', 'tally', 'circle', 'rect',
    'hello', 'world', ' the', ' a', ' is', ' to', 'ing', 'tion', ' weather', ' please', '?', '!', ':', ';', '/', '@',
]
SPECIALS = [
    ("<|endoftext|>", 3), ("<|im_start|>", 3), ("<|im_end|>", 3), ("<|begin_of_text|>", 3), ("<|start_header_id|>", 3),
    ("<|end_header_id|>", 3), ("<|eot_id|>", 3), ("<tool_call>", 4), ("</tool_call>", 4), ("<think>", 4), ("</think>", 4),
]
VOCAB = 1216


def vocab():
    pieces = [byte_char(b) for b in range(256)]
    types = [1] * 256
    seen = set(pieces)
    for t in JSONISH:
        e = enc(t)
        if e not in seen:
            seen.add(e)
            pieces.append(e)
            types.append(1)
    letters = "abcdefghijklmnopqrstuvwxyz"
    while len(pieces) < VOCAB - len(SPECIALS):
        n = 2 + RNG.randint(3)
        w = ("Ġ" if RNG.rand() < 0.4 else "") + "".join(letters[RNG.randint(26)] for _ in range(n))
        if w not in seen:
            seen.add(w)
            pieces.append(w)
            types.append(1)
    for s, ty in SPECIALS:
        pieces.append(s)
        types.append(ty)
    return pieces, types


def q8(rows, cols, std):
    x = (RNG.standard_normal((rows, cols)) * std).astype(np.float32)
    return quantize(x, T.Q8_0), T.Q8_0


def write(path, template, pieces, types, weights):
    w = gguf.GGUFWriter(path, "llama")
    dim, heads, kv, ff, layers = 128, 2, 1, 256, 2
    w.add_context_length(2048)
    w.add_embedding_length(dim)
    w.add_block_count(layers)
    w.add_feed_forward_length(ff)
    w.add_head_count(heads)
    w.add_head_count_kv(kv)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(10000.0)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(pieces)
    w.add_token_types(types)
    w.add_bos_token_id(pieces.index("<|begin_of_text|>"))
    w.add_eos_token_id(pieces.index("<|endoftext|>"))
    w.add_add_bos_token(False)
    w.add_chat_template(template)
    for name, (data, qt) in weights.items():
        w.add_tensor(name, data, raw_dtype=qt) if qt is not None else w.add_tensor(name, data)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    pieces, types = vocab()
    nv = len(pieces)
    dim, heads, kv, ff, hd = 128, 2, 1, 256, 64
    ones = lambda n: (np.ones(n, dtype=np.float32), None)
    weights = {"token_embd.weight": q8(nv, dim, 0.5), "output_norm.weight": ones(dim), "output.weight": q8(nv, dim, 0.3)}
    for l in range(2):
        n = lambda s: f"blk.{l}.{s}"
        weights[n("attn_norm.weight")] = ones(dim)
        weights[n("attn_q.weight")] = q8(heads * hd, dim, 0.08)
        weights[n("attn_k.weight")] = q8(kv * hd, dim, 0.08)
        weights[n("attn_v.weight")] = q8(kv * hd, dim, 0.08)
        weights[n("attn_output.weight")] = q8(dim, heads * hd, 0.08)
        weights[n("ffn_norm.weight")] = ones(dim)
        weights[n("ffn_gate.weight")] = q8(ff, dim, 0.08)
        weights[n("ffn_up.weight")] = q8(ff, dim, 0.08)
        weights[n("ffn_down.weight")] = q8(dim, ff, 0.08)
    chatml = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n"
    llama3 = "{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n{{ m.content }}<|eot_id|>{% endfor %}"
    write(os.path.join(OUT, "tiny-chatml.gguf"), chatml, pieces, types, weights)
    write(os.path.join(OUT, "tiny-llama3.gguf"), llama3, pieces, types, weights)
    print("tiny-chatml.gguf, tiny-llama3.gguf:", nv, "tokens")


if __name__ == "__main__":
    main()
