from __future__ import annotations

import argparse
import json
import pathlib
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import random_split, DataLoader
from sklearn.metrics import confusion_matrix, classification_report

from .dataset import DatasetConfig, StringDataset, collate_fn
from .model import StringCNN, ModelConfig


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, torch.Tensor, torch.Tensor]:
    model.eval()
    correct = 0
    total = 0
    all_pred = []
    all_true = []
    for mel, aux, y, lengths in loader:
        mel = mel.to(device)
        aux = aux.to(device) if aux is not None else None
        y = y.to(device)
        logits = model(mel, aux)
        pred = torch.argmax(logits, dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        all_pred.append(pred.cpu())
        all_true.append(y.cpu())
    acc = correct / max(total, 1)
    y_pred = torch.cat(all_pred, dim=0)
    y_true = torch.cat(all_true, dim=0)
    return acc, y_true, y_pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="outputs/ckpt.pt")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--split", type=str, default="random_val", choices=["random_val", "full", "hash_val"])  # noqa: E501
    ap.add_argument("--report", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    ckpt_path = pathlib.Path(args.ckpt)
    state = torch.load(ckpt_path, map_location="cpu")

    model = StringCNN(ModelConfig(), use_aux=True).to(device)
    model.load_state_dict(state["model_state"])

    ds_cfg = DatasetConfig.default()
    full_ds = StringDataset(ds_cfg, split=None)

    if args.split == "full":
        eval_loader = DataLoader(full_ds, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate_fn)
    elif args.split == "hash_val":
        # 元のhash分割のval相当を抽出（参考用途）
        val_ds = StringDataset(ds_cfg, split="val")
        eval_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate_fn)
    else:
        # train.py と同じくランダム分割 (seed=42) の val 部分
        n_total = len(full_ds)
        n_train = max(1, int(n_total * 0.8))
        n_val = max(1, n_total - n_train)
        if n_train + n_val > n_total:
            n_val = n_total - n_train
        generator = torch.Generator().manual_seed(42)
        train_subset, val_subset = random_split(full_ds, [n_train, n_val], generator=generator)
        eval_loader = DataLoader(val_subset, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate_fn)

    acc, y_true, y_pred = evaluate(model, eval_loader, device)
    cm = confusion_matrix(y_true.numpy(), y_pred.numpy(), labels=list(range(6)))
    report = classification_report(y_true.numpy(), y_pred.numpy(), labels=list(range(6)), digits=3)

    print(json.dumps({"acc": acc, "confusion_matrix": cm.tolist()}, ensure_ascii=False, indent=2))
    print(report)

    if args.report:
        out = pathlib.Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            f.write(json.dumps({"acc": acc, "confusion_matrix": cm.tolist()}, ensure_ascii=False, indent=2))
            f.write("\n\n")
            f.write(report)
        print(f"saved report -> {out}")


if __name__ == "__main__":
    main()


