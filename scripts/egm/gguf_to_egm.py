#!/usr/bin/env python3
"""Rewrite a struct-layout organ from GGUF to `.egm.safetensors`, weights unchanged.

    python scripts/egm/gguf_to_egm.py --egm ~/Projects/soma/egm \
        assets/organs/struct_layout.gguf assets/organs/struct_layout.egm.safetensors

The `.egm.safetensors` file is the trainable master: soma's `egm.format.load_struct_egm`
reads it back into the trainer and Zebra runs it as it is. The writer lives in soma
(`egm/egm/format.py`); this script only carries the tensors and the receipt across.
"""
import argparse
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--egm", required=True, help="path to soma's egm/ folder")
    ap.add_argument("gguf")
    ap.add_argument("out")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.egm).expanduser().resolve()))
    import gguf
    from egm.format import save_struct_egm
    from egm.model import EGM

    r = gguf.GGUFReader(args.gguf)

    def kv(key):
        f = r.fields[key]
        return f.contents()

    assert kv("general.architecture") == "egm" and kv("egm.task") == "struct_layout"
    egm = EGM(d=int(kv("egm.d")), seed=0)
    tensors = {t.name: np.array(t.data, dtype=np.float32).reshape([int(n) for n in reversed(t.shape)]) for t in r.tensors}
    for k in ("W", "b", "V", "c", "Vt", "ct", "Va", "ca"):
        assert tensors[k].shape == np.array(egm.p[k]).shape, (k, tensors[k].shape)
        egm.p[k] = tensors[k]
    receipt = {k[len("egm.receipt."):]: float(kv(k)) for k in r.fields if k.startswith("egm.receipt.")}
    train = {"note": kv("egm.trained_on")} if "egm.trained_on" in r.fields else {}
    save_struct_egm(egm, args.out, train=train, receipt=receipt)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
