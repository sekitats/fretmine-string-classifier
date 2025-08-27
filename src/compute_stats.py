from __future__ import annotations

import argparse
import json
import pathlib
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import random_split

from .dataset import DatasetConfig, StringDataset


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute dataset-wide mean/std from train split")
    ap.add_argument("--out", type=str, default="outputs/feature_stats.json")
    args = ap.parse_args()

    ds_cfg = DatasetConfig.default()
    # 統計算出時は必ず"生の特徴量"を使うため、stats_path を無効化した設定を使う
    ds_cfg_no_stats = DatasetConfig(
        feats_root=ds_cfg.feats_root,
        recordings_root=ds_cfg.recordings_root,
        manifest_csv=ds_cfg.manifest_csv,
        use_aux_features=ds_cfg.use_aux_features,
        stats_path=None,
    )
    full_ds = StringDataset(ds_cfg_no_stats, split=None, stats=None)  # raw features only
    n_total = len(full_ds)
    if n_total == 0:
        raise ValueError("No samples found under outputs/feats. Run feature extraction first.")

    n_train = max(1, int(n_total * 0.8))
    n_val = max(1, n_total - n_train)
    if n_train + n_val > n_total:
        n_val = n_total - n_train
    generator = torch.Generator().manual_seed(42)
    train_subset, _ = random_split(full_ds, [n_train, n_val], generator=generator)

    mel_sum = 0.0
    mel_sq_sum = 0.0
    mel_count = 0

    aux_dim = 15
    aux_sum = np.zeros(aux_dim, dtype=np.float64)
    aux_sq_sum = np.zeros(aux_dim, dtype=np.float64)
    aux_count = 0 # single counter is enough

    for idx in train_subset.indices if hasattr(train_subset, "indices") else range(len(train_subset)):
        # Access raw sample from full_ds
        if hasattr(train_subset, "indices"):
            mel, aux, _ = full_ds[idx]
        else:
            mel, aux, _ = train_subset[idx]

        m = mel.numpy()[0]  # (64, T)
        mel_sum += float(m.sum())
        mel_sq_sum += float((m * m).sum())
        mel_count += m.size

        if aux is not None:
            a = aux.numpy()  # (15, T)
            aux_sum += a.sum(axis=1)
            aux_sq_sum += (a * a).sum(axis=1)
            aux_count += a.shape[1]

    mel_mean = mel_sum / max(1, mel_count)
    mel_var = mel_sq_sum / max(1, mel_count) - mel_mean * mel_mean
    mel_std = float(np.sqrt(max(1e-6, mel_var)))

    aux_mean = aux_sum / max(1, aux_count)
    aux_var = aux_sq_sum / max(1, aux_count) - aux_mean * aux_mean
    aux_std = np.sqrt(np.maximum(1e-6, aux_var))

    out = {
        "mel_db_mean": float(mel_mean),
        "mel_db_std": mel_std,
        "aux_mean": aux_mean.astype(float).tolist(),
        "aux_std": aux_std.astype(float).tolist(),
        "eps": 1e-6,
    }

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()


