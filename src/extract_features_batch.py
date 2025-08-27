from __future__ import annotations

import argparse
import csv
import sys
import pathlib
from typing import Dict, List, Tuple

from tqdm import tqdm
import numpy as np


# Ensure we can import sibling module `features.py` when running as a script
CURRENT_DIR = pathlib.Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from features import extract_features  # noqa: E402


def read_manifest(manifest_path: pathlib.Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(manifest_path, "r", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            rows.append(row)
    return rows


def to_npz_path(out_root: pathlib.Path, relpath: str) -> pathlib.Path:
    rel = pathlib.Path(relpath)
    npz_rel = rel.with_suffix(".npz")
    return out_root / npz_rel


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch extract features from manifest.csv")
    parser.add_argument("--manifest", type=str, default="data/dataset/manifest.csv")
    parser.add_argument("--recordings_root", type=str, default="data/recordings")
    parser.add_argument("--out_root", type=str, default="outputs/feats")
    parser.add_argument("--cfg", type=str, default="config/feature_config.json")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Process only first N rows if > 0")
    args = parser.parse_args()

    manifest_path = pathlib.Path(args.manifest)
    recordings_root = pathlib.Path(args.recordings_root)
    out_root = pathlib.Path(args.out_root)
    cfg_path = pathlib.Path(args.cfg)

    out_root.mkdir(parents=True, exist_ok=True)

    rows = read_manifest(manifest_path)
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]

    processed = 0
    skipped = 0
    failed: List[Tuple[str, str]] = []

    index_rows: List[Dict[str, str]] = []

    for row in tqdm(rows, desc="extract", unit="file"):
        relpath = row.get("relpath", "").strip()
        if not relpath:
            failed.append(("<missing>", "relpath column missing/empty"))
            continue

        wav_path = recordings_root / relpath
        out_path = to_npz_path(out_root, relpath)

        if out_path.exists() and not args.overwrite:
            skipped += 1
            # still track index
            index_rows.append({**row, "npz_path": str(out_path)})
            continue

        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            mel_db, aux, f0 = extract_features(str(wav_path), str(cfg_path))
            np.savez_compressed(out_path, mel_db=mel_db, aux=aux, f0=f0)
            processed += 1
            index_rows.append({**row, "npz_path": str(out_path)})
        except Exception as e:  # pragma: no cover
            failed.append((str(wav_path), repr(e)))

    # write index csv next to out_root
    index_csv = out_root / "index.csv"
    if index_rows:
        fieldnames = list(index_rows[0].keys())
        with open(index_csv, "w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(index_rows)

    print(f"done. processed={processed}, skipped={skipped}, failed={len(failed)} -> {index_csv}")
    if failed:
        print("failures (first 5):")
        for p, msg in failed[:5]:
            print(" -", p, "::", msg)


if __name__ == "__main__":
    main()


