#!/usr/bin/env python3
"""Train the struct-layout EGM organ and write it as a GGUF file Zebra can load.

The model and trainer live in xirtus/soma `egm/` (round 4 settings: chain EGM,
routed factor types, exact sweep gradient, per-factor spectral cap 2.5, forward
task only, structs of 16-32 bytes).  This script imports them from a checkout:

    python scripts/egm/export_struct_organ.py --egm ~/Projects/soma/egm \
        --out assets/organs/struct_layout.gguf --parity crates/zebra/tests/data/egm_parity.json

GGUF layout (all tensors F32, shapes are numpy order):
    W [F,d,d]  b [F,d]  V [F,8,d]  c [F,8]       F = n_reprs * n_types FIELD factor types
    Vt [R,8,d] ct [R,8] Va [R,4,d] ca [R,4]      one END factor type per repr
    metadata  general.architecture = "egm", egm.task = "struct_layout", egm.d,
              egm.type_names / type_sizes / type_aligns, egm.repr_names / repr_align_caps
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--egm", required=True, help="path to soma's egm/ folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--egm-out", help="also write the trainable master file (.egm.safetensors, soma egm/egm/format.py)")
    ap.add_argument("--parity", help="also write a JSON of reference outputs for Zebra's tests")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.egm).expanduser().resolve()))
    from egm.model import EGM
    from egm.structs import ALIGN_CAP, ALIGNS, N_TYPES, REPRS, SIZES, TYPES, layout, make_batch
    import gguf

    egm = EGM(d=64, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    for i in range(args.steps):
        egm.train_step(make_batch(rng, 64, 16, 32), rule="sweep", wcap=2.5)
        if (i + 1) % 500 == 0:
            print(f"step {i + 1}/{args.steps} ({time.time() - t0:.0f}s)", flush=True)

    # forward accuracy on unseen sizes, so the file carries its own receipt
    er = np.random.default_rng(10_000 + args.seed)
    acc = {}
    for name, (lo, hi) in {"16-32B": (16, 32), "64-128B": (64, 128)}.items():
        b = make_batch(er, 500, lo, hi)
        pad, tail, al = egm.predict(b)
        m = b["mask"] > 0
        ok = (((pad == b["pads"]) | ~m).all(1)) & (tail == b["tail"]) & (al == b["align"])
        acc[name] = float(ok.mean())
    print("forward whole-struct exact:", acc)

    w = gguf.GGUFWriter(args.out, "egm")
    w.add_string("egm.task", "struct_layout")
    w.add_uint32("egm.d", egm.d)
    w.add_array("egm.type_names", [t[0] for t in TYPES])
    w.add_array("egm.type_sizes", [int(s) for s in SIZES])
    w.add_array("egm.type_aligns", [int(a) for a in ALIGNS])
    w.add_array("egm.repr_names", list(REPRS))
    w.add_array("egm.repr_align_caps", list(ALIGN_CAP))
    w.add_string("egm.trained_on", f"repr(C) only, 16-32B, {args.steps} steps, sweep+wcap2.5, seed {args.seed}")
    w.add_float32("egm.receipt.forward_exact_16_32", acc["16-32B"])
    w.add_float32("egm.receipt.forward_exact_64_128", acc["64-128B"])
    for k in ("W", "b", "V", "c", "Vt", "ct", "Va", "ca"):
        w.add_tensor(k, np.ascontiguousarray(np.array(egm.p[k], dtype=np.float32)))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote", args.out)
    if args.egm_out:
        from egm.format import save_struct_egm

        save_struct_egm(egm, args.egm_out,
                        train={"rule": "sweep", "wcap": 2.5, "steps": args.steps, "seed": args.seed, "data": "repr(C) only, 16-32B"},
                        receipt={"forward_exact_16_32": acc["16-32B"], "forward_exact_64_128": acc["64-128B"]})
        print("wrote", args.egm_out)

    if args.parity:
        pr = np.random.default_rng(7)
        cases = []
        for lo, hi in ((8, 24), (64, 128)):
            b = make_batch(pr, 4, lo, hi)
            s = egm.free_phase(b)
            for i in range(4):
                n = int(b["nf"][i])
                cases.append(dict(types=[int(t) for t in b["x"][i, :n]], repr=0,
                                  pads=np.array(s["Y"])[i, :n].tolist(),
                                  tail=np.array(s["tail"])[i].tolist(),
                                  align=np.array(s["align"])[i].tolist(),
                                  layout=layout(list(b["x"][i, :n]), 0)))
        json.dump(dict(cases=cases), open(args.parity, "w"), default=int)
        print("wrote", args.parity)


if __name__ == "__main__":
    main()
