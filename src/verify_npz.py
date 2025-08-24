from __future__ import annotations

import argparse
import json
import pathlib
from typing import Dict, List, Tuple

import numpy as np


REQUIRED_KEYS = ["mel", "zcr", "spec_centroid", "rms", "attack_env"]


def verify_file(path: pathlib.Path, exp_mels: int = 64) -> Dict[str, object]:
    errs: List[str] = []
    with np.load(path) as d:
        keys = set(d.files)
        for k in REQUIRED_KEYS:
            if k not in keys:
                errs.append(f"missing {k}")

        if "mel" in keys:
            mel = d["mel"]
            if mel.ndim != 2:
                errs.append(f"mel ndim {mel.ndim}")
                T = None
            else:
                if mel.shape[0] != exp_mels:
                    errs.append(f"mel n_mels {mel.shape[0]} != {exp_mels}")
                T = mel.shape[1]
        else:
            mel = None
            T = None

        for name in ["zcr", "spec_centroid", "rms", "attack_env"]:
            if name in keys and T is not None:
                v = d[name]
                if v.ndim != 1 or v.shape[0] != T:
                    errs.append(f"{name} shape {v.shape} != ({T},)")

        result = {
            "path": str(path),
            "keys": sorted(list(keys)),
            "mel_shape": None if mel is None else tuple(mel.shape),
            "errors": errs,
        }
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, required=True)
    ap.add_argument("--glob", type=str, default="*.npz")
    ap.add_argument("--mels", type=int, default=64)
    args = ap.parse_args()

    root = pathlib.Path(args.dir)
    files = sorted(root.glob(args.glob))
    items: List[Dict[str, object]] = []
    ok = True
    for p in files:
        r = verify_file(p, exp_mels=args.mels)
        items.append(r)
        ok = ok and (len(r["errors"]) == 0)

    print(json.dumps({"ok": ok, "count": len(items), "items": items}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


