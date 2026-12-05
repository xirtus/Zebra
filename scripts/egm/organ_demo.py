#!/usr/bin/env python3
"""LLM + EGM organ vs LLM alone: recover hidden field types of a C struct.

Each task is a #[repr(C)] struct with k field types hidden ("?"). Known: every
field's offset, the total size and the alignment (what debug info or a hex dump
gives you). The answer counts when it reproduces that layout exactly under the
real rules; several answers can be right.

Methods (all against one `zebra serve MODEL --organ struct_layout=...`):
  llm            the LLM's answer as is
  llm+organ      the LLM's answer, its hidden fields settled by the organ
                 (POST /v1/organs/struct_layout/settle, proposal = the LLM's answer)
  organ          the organ alone, random starts, no LLM
  random         uniform random types (floor)

Two scores: "consistent" (reproduces the layout; what the organ guarantees) and
"exact" (every hidden type equals the original; needs the name hints, which only
the LLM reads). Fields are named after their type by default (`rgb`, `pid`,
`timestamp_ns`), so the LLM brings meaning and the organ brings the arithmetic.

Standard library only, so it runs with any python3:
    python3 scripts/egm/organ_demo.py --url http://127.0.0.1:8080 --n 60 --out results.json
"""
import argparse
import json
import random
import re
import time
import urllib.request

TYPES = [("u8", 1, 1), ("u16", 2, 2), ("u32", 4, 4), ("u64", 8, 8),
         ("[u8;3]", 3, 1), ("[u8;5]", 5, 1), ("[u16;3]", 6, 2), ("[u32;3]", 12, 4)]
NAMES = [t[0] for t in TYPES]
BUCKETS = {"16-32B": (16, 32), "64-128B": (64, 128)}
# Field names that hint at the type, so an answer can be right for the layout and
# still wrong about the program: several types often fit the same offsets.
HINTS = {
    "u8": ["flags", "kind", "version", "level", "mode", "state"],
    "u16": ["port", "year", "width", "height", "opcode", "checksum16"],
    "u32": ["pid", "crc32", "length", "uid", "ipv4_addr", "frame_no"],
    "u64": ["timestamp_ns", "inode", "file_offset", "user_id64", "nonce", "addr"],
    "[u8;3]": ["rgb", "color", "oui"],
    "[u8;5]": ["magic5", "short_code", "callsign"],
    "[u16;3]": ["date_ymd", "pos_xyz16", "rgb16"],
    "[u32;3]": ["vertex_xyz", "normal3", "ids3"],
}


def layout(types):
    off, max_a, offsets = 0, 1, []
    for t in types:
        _, size, a = TYPES[t]
        pad = (-off) % a
        offsets.append(off + pad)
        off += pad + size
        max_a = max(max_a, a)
    return dict(offsets=offsets, size=off + (-off) % max_a, align=max_a)


def sample(rng, lo, hi):
    while True:
        target, types = rng.randint(lo, hi), []
        while True:
            types.append(rng.randrange(len(TYPES)))
            if layout(types)["size"] >= target:
                break
        if lo <= layout(types)["size"] <= hi:
            return types


def consistent(types, task):
    return layout(types) == task["layout"]


def post(url, body, timeout=600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def field_names(rng, types, named):
    seen, out = {}, []
    for i, t in enumerate(types):
        n = rng.choice(HINTS[NAMES[t]]) if named else f"f{i}"
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    return out


def prompt(task):
    fields = "\n".join(
        f"    {task['names'][i]}: {'?' if i in task['hidden'] else NAMES[t]},  // offset {o}"
        for i, (t, o) in enumerate(zip(task["types"], task["layout"]["offsets"])))
    return (
        "A Rust struct with #[repr(C)] has some field types missing, marked ?. "
        "The offset of every field is known from debug info. Natural alignment: "
        "u8 1, u16 2, u32 4, u64 8; arrays align like their element. "
        f"Allowed types: {', '.join(NAMES)}.\n\n"
        f"#[repr(C)]  // size_of = {task['layout']['size']}, align_of = {task['layout']['align']}\n"
        f"struct S {{\n{fields}\n}}\n\n"
        "Fill in every ? so that all offsets, the size and the alignment come out exactly as shown, "
        "and pick the type the field's name suggests. "
        'Reply with only JSON: {"types": [the type of every field, in order]}')


def parse_llm(text, task):
    """The LLM's full type list; anything unusable becomes u8 (and is counted)."""
    out, ok = list(task["types"]), True
    m = re.search(r"\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]", text.replace("\n", " "))
    got = []
    if m:
        got = re.findall(r'"([^"]+)"', m.group(0))
    for j, i in enumerate(sorted(task["hidden"])):
        name = got[i].replace(" ", "") if len(got) == len(out) else (got[j].replace(" ", "") if len(got) == len(task["hidden"]) else None)
        if name in NAMES:
            out[i] = NAMES.index(name)
        else:
            out[i], ok = 0, False
    return out, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--organ", default="struct_layout")
    ap.add_argument("--n", type=int, default=60, help="tasks per (bucket, k)")
    ap.add_argument("--ks", default="1,2,3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--out", default="organ_demo.json")
    ap.add_argument("--plain-names", action="store_true", help="name fields f0, f1, ... (no type hints)")
    ap.add_argument("--prior", type=float, default=2.0, help="organ energy per hidden field moved off the LLM's guess")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    model = post_get(args.url + "/v1/models")["data"][0]["id"]
    settle_url = f"{args.url}/v1/organs/{args.organ}/settle"
    rows, res = [], {}
    for bname, (lo, hi) in BUCKETS.items():
        for k in map(int, args.ks.split(",")):
            acc = {m: 0 for m in ("llm", "llm+organ", "organ", "random")}
            exact = {m: 0 for m in acc}
            t_llm = t_org = 0.0
            parse_fail = 0
            for n in range(args.n):
                types = sample(rng, lo, hi)
                task = dict(types=types, layout=layout(types), names=field_names(rng, types, not args.plain_names),
                            hidden=set(rng.sample(range(len(types)), min(k, len(types)))))
                t0 = time.time()
                r = post(args.url + "/v1/chat/completions", dict(
                    model=model, temperature=0, max_tokens=args.max_tokens,
                    messages=[{"role": "user", "content": prompt(task)}]))
                t_llm += time.time() - t0
                text = r["choices"][0]["message"]["content"] or ""
                guess, ok = parse_llm(text, task)
                parse_fail += not ok
                fields = [None if i in task["hidden"] else NAMES[t] for i, t in enumerate(types)]
                obs = dict(repr="C", fields=fields, **task["layout"])
                t0 = time.time()
                s = post(settle_url, dict(obs, proposal=[NAMES[t] for t in guess], prior=args.prior))
                t_org += time.time() - t0
                fixed = [NAMES.index(t) for t in s["types"]]
                alone = [NAMES.index(t) for t in post(settle_url, dict(obs, seed=n))["types"]]
                rnd = [rng.randrange(len(TYPES)) if i in task["hidden"] else t for i, t in enumerate(types)]
                acc["llm"] += consistent(guess, task)
                acc["llm+organ"] += consistent(fixed, task)
                acc["organ"] += consistent(alone, task)
                acc["random"] += consistent(rnd, task)
                for m, x in (("llm", guess), ("llm+organ", fixed), ("organ", alone), ("random", rnd)):
                    exact[m] += x == types
                assert s["verified"] == consistent(fixed, task), "organ verifier disagrees with the rules"
                rows.append(dict(bucket=bname, k=k, types=[NAMES[t] for t in types], hidden=sorted(task["hidden"]),
                                 llm_text=text, llm=[NAMES[t] for t in guess], llm_ok=consistent(guess, task),
                                 organ_fixed=s["types"], fixed_ok=consistent(fixed, task), changed=s["changed"]))
            key = f"{bname} k={k}"
            res[key] = {m: v / args.n for m, v in acc.items()}
            res[key].update({f"{m} exact": v / args.n for m, v in exact.items()})
            res[key].update(llm_unparsed=parse_fail / args.n, llm_s=t_llm / args.n, organ_ms=1000 * t_org / args.n)
            print(f"{key}: " + "  ".join(f"{m}={v:.3f}" for m, v in res[key].items()), flush=True)
            json.dump(dict(model=model, config=vars(args), results=res, rows=rows), open(args.out, "w"), indent=1)
    print("\n| method | " + " | ".join(res) + " |\n|---|" + "---|" * len(res))
    for m in ("llm", "llm+organ", "organ", "random", "llm exact", "llm+organ exact", "organ exact", "random exact"):
        print(f"| {m} | " + " | ".join(f"{100 * res[k][m]:.1f}" for k in res) + " |")


def post_get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


if __name__ == "__main__":
    main()
