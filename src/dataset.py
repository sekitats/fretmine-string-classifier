from __future__ import annotations

import csv
import pathlib
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import json

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


@dataclass(frozen=True)
class DatasetConfig:
    feats_root: pathlib.Path
    recordings_root: pathlib.Path
    manifest_csv: pathlib.Path
    use_aux_features: bool = True
    stats_path: Optional[pathlib.Path] = None

    @staticmethod
    def default() -> "DatasetConfig":
        return DatasetConfig(
            feats_root=pathlib.Path("outputs/feats"),
            recordings_root=pathlib.Path("data/recordings"),
            manifest_csv=pathlib.Path("data/dataset/manifest.csv"),
            use_aux_features=True,
            stats_path=pathlib.Path("outputs/feature_stats.json"),
        )


def load_manifest(manifest_csv: pathlib.Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(manifest_csv, "r", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            rows.append(row)
    return rows


def feats_npz_path(feats_root: pathlib.Path, relpath: str) -> pathlib.Path:
    rel = pathlib.Path(relpath).with_suffix(".npz")
    return feats_root / rel


class StringDataset(Dataset):
    def __init__(self, cfg: DatasetConfig, split: Optional[str] = None, stats: Optional[Dict[str, object]] = None):
        super().__init__()
        self.cfg = cfg
        self.rows = load_manifest(cfg.manifest_csv)

        # 簡易split: 条件名でhash→8:1:1
        if split in {"train", "val", "test"}:
            def assign_split(cond: str) -> str:
                h = abs(hash(cond)) % 10
                if h <= 7:
                    return "train"
                elif h == 8:
                    return "val"
                else:
                    return "test"

            self.rows = [r for r in self.rows if assign_split(r.get("condition", "")) == split]

        # フィルタ: 特徴量が存在するものだけ
        self.index: List[Tuple[pathlib.Path, int]] = []
        for r in self.rows:
            rel = r["relpath"]
            y = int(r["string"]) - 1  # label: 0..5
            p = feats_npz_path(cfg.feats_root, rel)
            if p.exists():
                self.index.append((p, y))
        self.stats = stats
        # 統計ファイルの読み込み（新ファイル名のみ）
        if self.stats is None and self.cfg.stats_path is not None and self.cfg.stats_path.exists():
            try:
                self.stats = json.loads(self.cfg.stats_path.read_text())
            except Exception:
                self.stats = None

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        p, y = self.index[i]
        with np.load(p) as d:
            mel = d["mel"].astype(np.float32)  # (M, T)
            if self.cfg.use_aux_features:
                aux = np.stack([
                    d["zcr"], d["spec_centroid"], d["rms"], d["attack_env"],
                ], axis=0).astype(np.float32)  # (4, T)
            else:
                aux = None

        # PyTorch 期待形状: (C, M, T)
        if self.stats is not None:
            eps = float(self.stats.get("eps", 1e-6))
            m_mean = float(self.stats.get("mel_mean", 0.0))
            m_std = float(self.stats.get("mel_std", 1.0))
            mel = (mel - m_mean) / max(m_std, eps)
            if aux is not None:
                a_mean = np.asarray(self.stats.get("aux_mean", [0, 0, 0, 0]), dtype=np.float32)[:, None]
                a_std = np.asarray(self.stats.get("aux_std", [1, 1, 1, 1]), dtype=np.float32)[:, None]
                a_std = np.maximum(a_std, eps)
                aux = (aux - a_mean) / a_std

        mel_tensor = torch.from_numpy(mel[None, ...])
        aux_tensor = torch.from_numpy(aux) if aux is not None else None
        y_tensor = torch.tensor(y, dtype=torch.long)
        return mel_tensor, aux_tensor, y_tensor


def collate_fn(batch):
    # 可変長Tを右側パディング
    mels, auxs, ys = zip(*batch)
    T_max = max(x.shape[-1] for x in mels)
    C, M = mels[0].shape[0], mels[0].shape[1]

    mel_pad = torch.zeros((len(mels), C, M, T_max), dtype=mels[0].dtype)
    aux_pad = None
    if auxs[0] is not None:
        A = auxs[0].shape[0]
        aux_pad = torch.zeros((len(auxs), A, T_max), dtype=auxs[0].dtype)

    lengths = []
    for i, (mel, aux) in enumerate(zip(mels, auxs)):
        T = mel.shape[-1]
        mel_pad[i, :, :, :T] = mel
        if aux is not None:
            aux_pad[i, :, :T] = aux
        lengths.append(T)

    y_tensor = torch.stack(ys, dim=0)
    lengths_tensor = torch.tensor(lengths, dtype=torch.long)
    return mel_pad, aux_pad, y_tensor, lengths_tensor


def make_dataloader(cfg: DatasetConfig, split: Optional[str], batch_size: int = 32, shuffle: bool = True,
                    num_workers: int = 0):
    ds = StringDataset(cfg, split=split)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle if split == "train" else False,
                      num_workers=num_workers, collate_fn=collate_fn, drop_last=False)


