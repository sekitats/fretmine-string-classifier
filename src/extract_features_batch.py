from __future__ import annotations

import argparse
import csv
import pathlib
import tempfile
from typing import Dict, List, Tuple

from tqdm import tqdm
import numpy as np

from .feature_extractor import extract_features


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


def save_npz_atomic(out_path: pathlib.Path, **arrays) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 同一ディレクトリ内にテンポラリを書いてから置換
    with tempfile.NamedTemporaryFile("wb", delete=False, dir=str(out_path.parent)) as tf:
        np.savez_compressed(tf, **arrays)
        tmp_name = tf.name
    pathlib.Path(tmp_name).replace(out_path)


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
    skipped_existing = 0
    skipped_missing = 0
    failed: List[Tuple[str, str]] = []

    for row in tqdm(rows, desc="extract", unit="file"):
        relpath = row.get("relpath", "").strip()
        if not relpath:
            failed.append(("<missing>", "relpath column missing/empty"))
            continue

        wav_path = recordings_root / relpath
        out_path = to_npz_path(out_root, relpath)

        # 音源が無ければスキップ
        if not wav_path.exists():
            skipped_missing += 1
            continue

        # 既存ファイルは基本スキップ（--overwrite で上書き）
        if out_path.exists() and not args.overwrite:
            skipped_existing += 1
            continue

        try:
            mel_db, aux, f0 = extract_features(str(wav_path), str(cfg_path))

            # 最低限のshape検証（mel:(M,T), aux:(C,T), f0:(T,)）
            if mel_db.ndim != 2:
                raise ValueError(f"mel_db must be 2D (M,T), got {mel_db.shape}")
            if aux is not None:
                if aux.ndim != 2:
                    raise ValueError(f"aux must be 2D (C,T), got {aux.shape}")
                if aux.shape[1] != mel_db.shape[1]:
                    raise ValueError(f"T mismatch: mel T={mel_db.shape[1]} vs aux T={aux.shape[1]}")
            if f0 is not None:
                f0 = np.asarray(f0).reshape(-1)
                if f0.shape[0] != mel_db.shape[1]:
                    raise ValueError(f"T mismatch: mel T={mel_db.shape[1]} vs f0 T={f0.shape[0]}")

            save_npz_atomic(out_path, mel_db=mel_db, aux=aux, f0=f0)
            processed += 1

        except Exception as e:  # pragma: no cover
            failed.append((str(wav_path), repr(e)))

    # サマリ（index.csv の出力は廃止）
    print(
        f"done. processed={processed}, skipped_existing={skipped_existing}, "
        f"skipped_missing={skipped_missing}, failed={len(failed)}"
    )
    if failed:
        print("failures (first 5):")
        for p, msg in failed[:5]:
            print(" -", p, "::", msg)


if __name__ == "__main__":
    main()
