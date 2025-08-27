from __future__ import annotations

import argparse
import pathlib
import time
from typing import Optional
import json

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from torch.utils.data import random_split, DataLoader
from .dataset import DatasetConfig, make_dataloader, StringDataset, collate_fn
from .model import StringCNN, ModelConfig


def spec_augment(mel: torch.Tensor, time_mask: int = 8, freq_mask: int = 8, p: float = 0.5) -> torch.Tensor:
    # mel: [B, 1, M, T]
    if p <= 0:
        return mel
    if torch.rand(1).item() > p:
        return mel
    B, _, M, T = mel.shape
    x = mel.clone()
    # time mask（サンプル毎に安全な範囲で開始位置を計算）
    max_t = max(1, min(time_mask, T))
    t = torch.randint(low=1, high=max_t + 1, size=(B,), device=mel.device)
    for i in range(B):
        ti = int(t[i].item())
        max_start = max(1, T - ti + 1)
        t0_i = int(torch.randint(low=0, high=max_start, size=(1,), device=mel.device).item())
        x[i, :, :, t0_i:t0_i + ti] = 0

    # freq mask（サンプル毎に安全な範囲で開始位置を計算）
    max_f = max(1, min(freq_mask, M))
    f = torch.randint(low=1, high=max_f + 1, size=(B,), device=mel.device)
    for i in range(B):
        fi = int(f[i].item())
        max_start = max(1, M - fi + 1)
        f0_i = int(torch.randint(low=0, high=max_start, size=(1,), device=mel.device).item())
        x[i, :, f0_i:f0_i + fi, :] = 0
    return x


def train_one_epoch(model, loader, criterion, optim, device, use_specaug: bool = True):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for mel, aux, y, lengths in loader:
        mel = mel.to(device)
        y = y.to(device)
        aux = aux.to(device) if aux is not None else None
        if use_specaug:
            mel = spec_augment(mel, time_mask=8, freq_mask=8, p=0.5)
        optim.zero_grad(set_to_none=True)
        logits = model(mel, aux)
        loss = criterion(logits, y)
        loss.backward()
        optim.step()

        running_loss += loss.item() * mel.size(0)
        pred = torch.argmax(logits, dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for mel, aux, y, lengths in loader:
        mel = mel.to(device)
        y = y.to(device)
        aux = aux.to(device) if aux is not None else None

        logits = model(mel, aux)
        loss = criterion(logits, y)

        running_loss += loss.item() * mel.size(0)
        pred = torch.argmax(logits, dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return running_loss / max(total, 1), correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", type=str, default="outputs")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no_aux", action="store_true")
    ap.add_argument("--no_specaug", action="store_true")
    args = ap.parse_args()

    out_root = pathlib.Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    ds_cfg = DatasetConfig.default()
    full_ds = StringDataset(ds_cfg, split=None)
    n_total = len(full_ds)
    if n_total == 0:
        raise ValueError("No samples found. Run feature extraction first or check feats_root/manifest path.")

    n_train = max(1, int(n_total * 0.8))
    n_val = max(1, n_total - n_train)
    if n_train + n_val > n_total:
        n_val = n_total - n_train
    if n_val == 0:
        # 1件しかない等の極端なケースでは同じデータで検証
        train_subset = full_ds
        val_subset = full_ds
    else:
        generator = torch.Generator().manual_seed(42)
        train_subset, val_subset = random_split(full_ds, [n_train, n_val], generator=generator)

    train_loader = DataLoader(train_subset, batch_size=args.batch, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_subset, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate_fn)

    model = StringCNN(ModelConfig(), use_aux=not args.no_aux).to(device)

    # class weights (from current train subset distribution)
    # compute once
    class_counts = torch.zeros(6, dtype=torch.float32)
    for _, _, y, _ in train_loader:
        for c in range(6):
            class_counts[c] += (y == c).sum()
    class_counts = torch.clamp(class_counts, min=1.0)
    weights = (class_counts.sum() / class_counts).to(device)
    weights = weights / weights.mean()

    criterion = nn.CrossEntropyLoss(weight=weights)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = ReduceLROnPlateau(optim, mode="min", factor=0.5, patience=3)

    best_val = float("inf")
    best_path = out_root / "ckpt.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optim, device, use_specaug=(not args.no_specaug))
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        sched.step(va_loss)
        dt = time.time() - t0

        print(f"epoch {epoch:03d} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | val loss {va_loss:.4f} acc {va_acc:.3f} | {dt:.1f}s")

        if va_loss < best_val:
            best_val = va_loss
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val_loss": va_loss,
                "val_acc": va_acc,
            }, best_path)

    print(f"done. best ckpt -> {best_path}")


if __name__ == "__main__":
    main()

