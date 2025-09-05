from __future__ import annotations

import argparse
import pathlib
import time
import json
import logging
from dataclasses import asdict, is_dataclass, replace
from typing import Optional, Dict, Any
from contextlib import nullcontext

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from .dataset import DatasetConfig, make_dataloader
from .model import StringCNN, ModelConfig

HARMONIC_DIM = 3  # adjust if using harm1 or harm2 modes
AUX_GROUP_NAMES = ("rms","attack","harm","spec4","f0dist6","wound6","eq5")

def build_aux_groups(harmonic_dim: int) -> dict[str, list[int]]:
    start = 0
    groups: dict[str, list[int]] = {}
    groups["rms"] = list(range(start, start+1)); start += 1
    groups["attack"] = list(range(start, start+1)); start += 1
    groups["harm"] = list(range(start, start+harmonic_dim)); start += harmonic_dim
    groups["spec4"] = list(range(start, start+4)); start += 4
    groups["f0dist6"] = list(range(start, start+6)); start += 6
    groups["wound6"] = list(range(start, start+6)); start += 6
    groups["eq5"] = list(range(start, start+5))
    return groups


# -----------------------------
# Utils
# -----------------------------
def maybe_to_dict(obj) -> Dict[str, Any]:
    if obj is None:
        return {}
    if is_dataclass(obj):
        return asdict(obj)
    if hasattr(obj, "__dict__"):
        # dataclassでなくてもシリアライズできる場合に備える
        try:
            json.dumps(obj.__dict__)
            return obj.__dict__
        except Exception:
            pass
    # 最後の手段：str化
    return {"repr": repr(obj)}


def set_seed(seed: Optional[int] = None) -> None:
    if seed is None:
        return
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 再現性優先（必要なら速度重視に切替可）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def amp_context(device, enabled: bool):
    if not enabled:
        return nullcontext()
    if device.type == "cuda":
        return torch.cuda.amp.autocast()
    return torch.autocast(device_type=device.type, dtype=torch.float16)


# -----------------------------
# SpecAugment
# -----------------------------
def spec_augment(
    mel: torch.Tensor,
    time_mask: int = 8,
    freq_mask: int = 8,
    p: float = 0.5,
) -> torch.Tensor:
    # mel: [B, 1, M, T]
    if p <= 0:
        return mel
    if torch.rand(1).item() > p:
        return mel
    B, _, M, T = mel.shape
    x = mel.clone()

    # time mask
    max_t = max(1, min(time_mask, T))
    t = torch.randint(low=1, high=max_t + 1, size=(B,), device=mel.device)
    for i in range(B):
        ti = int(t[i].item())
        max_start = max(1, T - ti + 1)
        t0_i = int(torch.randint(low=0, high=max_start, size=(1,), device=mel.device).item())
        x[i, :, :, t0_i : t0_i + ti] = 0

    # freq mask
    max_f = max(1, min(freq_mask, M))
    f = torch.randint(low=1, high=max_f + 1, size=(B,), device=mel.device)
    for i in range(B):
        fi = int(f[i].item())
        max_start = max(1, M - fi + 1)
        f0_i = int(torch.randint(low=0, high=max_start, size=(1,), device=mel.device).item())
        x[i, :, f0_i : f0_i + fi, :] = 0

    return x


# -----------------------------
# Train / Eval
# -----------------------------
def train_one_epoch(
    model,
    loader,
    criterion,
    optim,
    device,
    *,
    use_specaug: bool,
    time_mask: int,
    freq_mask: int,
    specaug_p: float,
    amp: bool,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    clip_norm: Optional[float] = None,
):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for mel, aux, y, lengths in loader:
        mel = mel.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if aux is not None:
            aux = aux.to(device, non_blocking=True)
        else:
            aux = None

        if use_specaug:
            mel = spec_augment(mel, time_mask=time_mask, freq_mask=freq_mask, p=specaug_p)

        optim.zero_grad(set_to_none=True)

        with amp_context(device, amp):
            logits = model(mel, aux)
            loss = criterion(logits, y)
        if scaler is not None:
            scaler.scale(loss).backward()
            if clip_norm and clip_norm > 0:
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            scaler.step(optim)
            scaler.update()
        else:
            loss.backward()
            if clip_norm and clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optim.step()

        running_loss += loss.item() * mel.size(0)
        pred = torch.argmax(logits, dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, amp: bool = False):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for mel, aux, y, lengths in loader:
        mel = mel.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if aux is not None:
            aux = aux.to(device, non_blocking=True)
        else:
            aux = None

        with amp_context(device, amp):
            logits = model(mel, aux)
            loss = criterion(logits, y)

        running_loss += loss.item() * mel.size(0)
        pred = torch.argmax(logits, dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return running_loss / max(total, 1), correct / max(total, 1)


# -----------------------------
# Main
# -----------------------------
def main():
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    # I/O
    ap.add_argument("--out", type=str, default="outputs")
    ap.add_argument("--cpu", action="store_true")

    # Train settings
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)

    # Dataloader
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--no_pin_memory", action="store_true")
    ap.add_argument("--no_persistent_workers", action="store_true")

    # Features / model
    ap.add_argument("--no_aux", action="store_true")
    ap.add_argument("--dropout", type=float, default=ModelConfig().dropout, help="Dropout rate for model (0=OFF)")

    # SpecAug
    ap.add_argument("--no_specaug", action="store_true")
    ap.add_argument("--time_mask", type=int, default=8)
    ap.add_argument("--freq_mask", type=int, default=8)
    ap.add_argument("--specaug_p", type=float, default=0.5)

    # Optimization extras
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--clip", type=float, default=0.0)  # 0=OFF
    ap.add_argument("--early_stop_patience", type=int, default=0)  # 0=OFF
    ap.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay (L2 regularization)")
    ap.add_argument("--label_smoothing", type=float, default=0.0, help="Label smoothing for CE loss")

    def _parse_drop_aux(value: str) -> list[str]:
        groups: list[str] = []
        if not value:
            return groups
        for g in value.split(","):
            g = g.strip()
            if not g:
                continue
            if g not in AUX_GROUP_NAMES:
                raise argparse.ArgumentTypeError(f"Unknown aux group: {g}")
            groups.append(g)
        return groups

    ap.add_argument(
        "--drop_aux",
        type=_parse_drop_aux,
        default=[],
        help="Comma-separated list of aux groups to drop (rms,attack,harm,spec4,f0dist6,wound6,eq5)",
    )

    args = ap.parse_args()

    set_seed(args.seed)

    aux_groups = build_aux_groups(HARMONIC_DIM)

    out_root = pathlib.Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    if (not args.cpu) and torch.cuda.is_available():
        device = torch.device("cuda")
    elif (not args.cpu) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # DataLoader params
    pin_memory = (device.type == "cuda") and (not args.no_pin_memory)
    nworkers = max(0, args.num_workers)
    persistent_workers = (not args.no_persistent_workers) and (nworkers > 0)

    drop_aux_idx: list[int] = []
    for g in args.drop_aux:
        drop_aux_idx.extend(aux_groups[g])
    drop_aux_idx = sorted(set(drop_aux_idx))

    total_aux = sum(len(v) for v in aux_groups.values())
    use_aux = (not args.no_aux) and (len(drop_aux_idx) < total_aux)
    kept_idx = [i for i in range(total_aux) if i not in drop_aux_idx] if use_aux else []

    if args.drop_aux:
        logging.info(f"dropped aux groups: {args.drop_aux}")
    else:
        logging.info("all auxiliary channels are kept")
    logging.info(f"number of kept aux channels: {len(kept_idx)}")

    logging.info(f"aux channels kept: {kept_idx} | dropped: {drop_aux_idx}")

    # Dataset / loaders (splitはdataset.pyのロジックに統一)
    ds_cfg = DatasetConfig.default()
    if not use_aux:
        ds_cfg = replace(ds_cfg, use_aux_features=False)

    train_loader = make_dataloader(
        ds_cfg,
        split="train",
        batch_size=args.batch,
        shuffle=True,
        num_workers=nworkers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_aux_idx=drop_aux_idx,
    )
    val_loader = make_dataloader(
        ds_cfg,
        split="val",
        batch_size=args.batch,
        shuffle=False,
        num_workers=nworkers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_aux_idx=drop_aux_idx,
    )

    # Model
    model_cfg = ModelConfig(dropout=args.dropout)
    model = StringCNN(model_cfg, use_aux=use_aux).to(device)

    # Class weights（簡潔に：train_loader 1周でカウント）
    num_classes = 6
    class_counts = torch.zeros(num_classes, dtype=torch.float64)
    for _, _, y, _ in train_loader:
        for c in range(num_classes):
            class_counts[c] += (y == c).sum().item()
    class_counts = torch.clamp(class_counts, min=1.0)
    weights = (class_counts.sum() / class_counts).to(torch.float32)
    weights = (weights / weights.mean()).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = ReduceLROnPlateau(optim, mode="min", factor=0.5, patience=3)

    scaler = torch.cuda.amp.GradScaler() if (device.type == "cuda" and args.amp) else None

    best_val = float("inf")
    best_acc = 0.0
    best_epoch = 0
    early_stop_counter = 0

    best_ckpt_path = out_root / "best.ckpt"
    last_ckpt_path = out_root / "last.ckpt"

    def save_ckpt(path: pathlib.Path, epoch: int, val_loss: float, val_acc: float, is_best: bool):
        payload = {
            "model_state": model.state_dict(),
            "optimizer_state": optim.state_dict(),
            "scheduler_state": sched.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "is_best": is_best,
            "class_weights": weights.detach().cpu(),
            "args": vars(args),
            "model_config": maybe_to_dict(model_cfg),
            "dataset_config": maybe_to_dict(ds_cfg),
        }
        torch.save(payload, path)

    # -----------------------------
    # Training loop
    # -----------------------------
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        tr_loss, tr_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optim,
            device,
            use_specaug=(not args.no_specaug),
            time_mask=args.time_mask,
            freq_mask=args.freq_mask,
            specaug_p=args.specaug_p,
            amp=args.amp,
            scaler=scaler,
            clip_norm=(args.clip if args.clip and args.clip > 0 else None),
        )
        va_loss, va_acc = evaluate(
            model,
            val_loader,
            criterion,
            device,
            amp=args.amp,
        )
        sched.step(va_loss)
        dt = time.time() - t0

        print(
            f"epoch {epoch:03d} | "
            f"train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.3f} | {dt:.1f}s"
        )

        # save last.ckpt every epoch
        save_ckpt(last_ckpt_path, epoch, va_loss, va_acc, is_best=False)

        # save best.ckpt
        if va_loss < best_val:
            best_val = va_loss
            best_acc = va_acc
            best_epoch = epoch
            save_ckpt(best_ckpt_path, epoch, va_loss, va_acc, is_best=True)
            early_stop_counter = 0
        else:
            early_stop_counter += 1

        # Early stopping
        if args.early_stop_patience > 0 and early_stop_counter >= args.early_stop_patience:
            print(f"Early stop at epoch {epoch} (no improvement for {early_stop_counter} epochs).")
            break

    print(f"done. best epoch={best_epoch} val_loss={best_val:.4f} acc={best_acc:.3f}")
    print(f"best -> {best_ckpt_path}")
    print(f"last -> {last_ckpt_path}")

    # -----------------------------
    # Final test evaluation
    # -----------------------------
    try:
        test_loader = make_dataloader(
            ds_cfg,
            split="test",
            batch_size=args.batch,
            shuffle=False,
            num_workers=nworkers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            drop_aux_idx=drop_aux_idx,
        )
        te_loss, te_acc = evaluate(
            model,
            test_loader,
            criterion,
            device,
            amp=args.amp,
        )
        print(f"test  | loss {te_loss:.4f} acc {te_acc:.3f}")
    except Exception as e:
        # test split が未整備でも落ちないように
        print(f"[warn] test evaluation skipped: {e}")


if __name__ == "__main__":
    main()
