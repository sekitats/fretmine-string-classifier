from __future__ import annotations

import argparse
import json
import pathlib
from typing import Optional, Dict, List

import numpy as np
import torch

from .dataset import DatasetConfig, load_manifest, feats_npz_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute dataset-wide mean/std from train split")
    ap.add_argument("--out", type=str, default="outputs/feature_stats.json")
    args = ap.parse_args()

    # デフォルト設定をロード（stats_path は無効化して「生特徴量」を使う）
    ds_cfg = DatasetConfig.default()
    ds_cfg = DatasetConfig(
        feats_root=ds_cfg.feats_root,
        recordings_root=ds_cfg.recordings_root,
        manifest_csv=ds_cfg.manifest_csv,
        use_aux_features=ds_cfg.use_aux_features,
        stats_path=None
    )

    # manifest.csv をロード
    rows = load_manifest(ds_cfg.manifest_csv)

    # train split のみにフィルタ（dataset.py と同じロジック）
    def assign_split(cond: str, rel: str) -> str:
        key = cond + "_" + rel
        h = abs(hash(key)) % 10
        if h <= 7:
            return "train"
        elif h == 8:
            return "val"
        else:
            return "test"

    train_rows = [r for r in rows if assign_split(r.get("condition", ""), r.get("relpath", "")) == "train"]

    if not train_rows:
        raise ValueError("No training samples found. Check manifest.csv and feats_root.")

    mel_sum = 0.0
    mel_sq_sum = 0.0
    mel_count = 0

    aux_sum: Optional[np.ndarray] = None
    aux_sq_sum: Optional[np.ndarray] = None
    aux_count = 0 # single counter is enough

    # 1サンプル目で aux 次元を決定
    aux_dim: Optional[int] = None

    for r in train_rows:
        rel = r["relpath"]
        p = feats_npz_path(ds_cfg.feats_root, rel)
        if not p.exists():
            continue
        with np.load(p) as d:
            mel = d["mel_db"].astype(np.float64)  # (M, T)
            mel_sum += mel.sum()
            mel_sq_sum += np.square(mel).sum()
            mel_count += mel.size

            if ds_cfg.use_aux_features and "aux" in d:
                aux = d["aux"].astype(np.float64)  # (C, T)
                if aux_dim is None:
                    aux_dim = aux.shape[0]
                    aux_sum = np.zeros(aux_dim, dtype=np.float64)
                    aux_sq_sum = np.zeros(aux_dim, dtype=np.float64)
                elif aux.shape[0] != aux_dim:
                    raise ValueError(f"Aux dimension mismatch: expected {aux_dim}, got {aux.shape[0]}")
                aux_sum += aux.sum(axis=1)
                aux_sq_sum += np.square(aux).sum(axis=1)
                aux_count += aux.shape[1]

    if mel_count == 0:
        raise ValueError("No mel data found in training split")
    
    # --- mel 統計（全ビンまとめ）---
    mel_mean = mel_sum / mel_count
    mel_var = mel_sq_sum / mel_count - mel_mean * mel_mean
    mel_std = float(np.sqrt(max(1e-6, mel_var)))

    # --- aux 統計（チャネルごと）---
    if aux_sum is not None and aux_sq_sum is not None and aux_count > 0:
        aux_mean = aux_sum / max(1, aux_count)
        aux_var = aux_sq_sum / max(1, aux_count) - aux_mean * aux_mean
        aux_std = np.sqrt(np.maximum(1e-6, aux_var))
        aux_mean_list = aux_mean.astype(float).tolist()
        aux_std_list = aux_std.astype(float).tolist()
    else:
        aux_mean_list = []
        aux_std_list = []

    out = {
        "mel_db_mean": float(mel_mean),
        "mel_db_std": mel_std,
        "aux_mean": aux_mean_list,
        "aux_std": aux_std_list,
        "eps": 1e-6,
    }

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()


