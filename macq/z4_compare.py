#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Z4 on real weights: mlx_lm's greedy text against Zebra's on mixed-bit MLX folders.

  z4_compare.py find                      folders under ~/Projects/soma that are Qwen 3 with mixed widths
  z4_compare.py make HF_SNAPSHOT OUT      a mixed-bit folder from a float Qwen 3 (no download)
  z4_compare.py run FOLDER GGUF ZEBRA OUT_DIR   the comparison; prints a markdown table

mlx_lm runs twice: in the folder's own dtype (as `mlx_lm.generate` would), and with the
same weights in float32 arithmetic, which is how Zebra computes.
"""
import glob
import json
import os
import subprocess
import sys

N = 200
PROMPTS = [
    "Write a Rust function that reverses a singly linked list in place, with a short comment on each step.\n\n```rust\n",
    "<|im_start|>user\nExplain in three sentences why a small model with verified adapters can replace a much larger one for one codebase.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "The history of the zebra crossing begins in 1949, when",
    "<|im_start|>system\nYou are a careful kernel engineer.<|im_end|>\n<|im_start|>user\nWhat does a page table entry hold on x86_64?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
]


def widths(folder):
    """{(bits, group): count} over the quantised layers, or None if not a quantised Qwen 3."""
    try:
        cfg = json.load(open(os.path.join(folder, "config.json")))
    except (OSError, ValueError):
        return None
    q = cfg.get("quantization")
    if cfg.get("model_type") != "qwen3" or not isinstance(q, dict):
        return None
    out = {}
    for v in q.values():
        if isinstance(v, dict) and "bits" in v:
            k = (v["bits"], v.get("group_size", 64))
            out[k] = out.get(k, 0) + 1
    return out


def find():
    found = []
    for cfg in glob.glob(os.path.expanduser("~/Projects/soma/**/config.json"), recursive=True):
        folder = os.path.dirname(cfg)
        if "/.venv" in folder or "/node_modules/" in folder or "/.git/" in folder:
            continue
        w = widths(folder)
        if w and len(w) > 1 and glob.glob(os.path.join(folder, "*.safetensors")) and os.path.exists(os.path.join(folder, "tokenizer.json")):
            found.append((os.path.getmtime(cfg), folder))
    for _, folder in sorted(found, reverse=True):
        print(folder)


def make(src, out):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.utils import quantize_model, save

    model, tok, config = load(src, return_config=True)
    cycle = [(3, 64), (5, 64), (4, 32), (6, 64), (2, 32), (8, 128), (4, 64), (3, 32), (5, 128)]
    n = [0]

    def predicate(path, module):
        if not hasattr(module, "to_quantized"):
            return False
        if path == "model.embed_tokens":
            return {"bits": 6, "group_size": 64, "mode": "affine"}
        # The last layer's feed-forward stays in float, like a Fnords `skip` rule.
        if path.startswith(f"model.layers.{config['num_hidden_layers'] - 1}.mlp."):
            return False
        while True:
            bits, group = cycle[n[0] % len(cycle)]
            n[0] += 1
            if module.weight.shape[-1] % group == 0:
                break
        return {"bits": bits, "group_size": group, "mode": "affine"}

    model, config = quantize_model(model, config, 64, 4, mode="affine", quant_predicate=predicate)
    save(out, src, model, tok, config, donate_model=False)


def run(folder, gguf, zebra, out_dir):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step

    model, tok = load(folder)
    stops = {i for i in (tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")) if i is not None}
    scales = sorted({str(v.dtype).split(".")[-1] for k, v in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(model.parameters()) if k.endswith(".scales")})

    def mlx_text(ids):
        out = []
        for t, _ in generate_step(mx.array(ids), model, max_tokens=N):
            if int(t) in stops:
                break
            out.append(int(t))
        return out

    prompts = [tok.encode(p, add_special_tokens=False) for p in PROMPTS]
    native = [mlx_text(ids) for ids in prompts]
    model.set_dtype(mx.float32)
    f32 = [mlx_text(ids) for ids in prompts]

    def zebra_text(prompt, flags):
        r = subprocess.run([zebra, "run", gguf, "-p", prompt, "-n", str(N), "--temp", "0", "--no-cache"] + flags, capture_output=True, text=True, errors="replace")
        speed = [l for l in r.stderr.splitlines() if "tok/s" in l]
        return r.stdout, (speed[-1] if speed else r.stderr[-300:])

    def agree(z, ids):
        """How much of mlx_lm's reply Zebra's output ends with: 'same', or the tokens in common."""
        want = tok.decode(ids, skip_special_tokens=True)
        if z.rstrip("\n").endswith(want.rstrip("\n")):
            return "same"
        k = 0
        while k < len(ids) and tok.decode(ids[: k + 1], skip_special_tokens=True).rstrip("�") in z:
            k += 1
        return f"first {k} of {len(ids)} tokens"

    print(f"scales: {', '.join(scales)}; widths: {json.dumps({f'{b}-bit/{g}': n for (b, g), n in sorted(widths(folder).items())})}\n")
    print("| Prompt | mlx_lm native vs float32 | Zebra CPU vs mlx float32 | Zebra CPU vs mlx native | Zebra GPU vs mlx float32 | Zebra GPU vs mlx native | Zebra default flags vs mlx float32 |")
    print("|---|---|---|---|---|---|---|")
    speeds = []
    for i, p in enumerate(PROMPTS):
        cpu, s_cpu = zebra_text(p, ["--cpu", "--draft", "0"])
        gpu, s_gpu = zebra_text(p, ["--draft", "0"])
        dflt, _ = zebra_text(p, [])
        for name, text in (("cpu", cpu), ("gpu", gpu), ("default", dflt)):
            open(os.path.join(out_dir, f"prompt{i}-zebra-{name}.txt"), "w").write(text)
        open(os.path.join(out_dir, f"prompt{i}-mlx-native.txt"), "w").write(tok.decode(native[i], skip_special_tokens=True))
        open(os.path.join(out_dir, f"prompt{i}-mlx-float32.txt"), "w").write(tok.decode(f32[i], skip_special_tokens=True))
        same = "same" if native[i] == f32[i] else f"first {next(k for k in range(N + 1) if k >= min(len(native[i]), len(f32[i])) or native[i][k] != f32[i][k])} of {len(f32[i])} tokens"
        print(f"| {i} ({len(prompts[i])} tokens) | {same} | {agree(cpu, f32[i])} | {agree(cpu, native[i])} | {agree(gpu, f32[i])} | {agree(gpu, native[i])} | {agree(dflt, f32[i])} |")
        speeds.append(f"- prompt {i}: CPU `{s_cpu.strip()}`; GPU `{s_gpu.strip()}`")
    print("\nZebra speed lines (informational):\n" + "\n".join(speeds))


if __name__ == "__main__":
    {"find": find, "make": make, "run": run}[sys.argv[1]](*sys.argv[2:])
