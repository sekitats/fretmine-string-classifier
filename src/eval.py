from __future__ import annotations

import argparse
import json
import pathlib
from typing import Tuple, Dict, Any

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support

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

def _load_checkpoint(ckpt_path: pathlib.Path) -> Dict[str, Any]:
    if not ckpt_path.exists():
        # legacy fallback
        legacy = ckpt_path.parent / "ckpt.pt"
        if legacy.exists():
            return torch.load(legacy, map_location="cpu")
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    return torch.load(ckpt_path, map_location="cpu")


def main():
    ap = argparse.ArgumentParser(description="Evaluate string classifier and report metrics")
    ap.add_argument("--ckpt", type=str, default="outputs/best.ckpt")  # default to best.ckpt（旧: ckpt.pt）
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test", "train", "full", "random_val"],
        help='Evaluation split. "val" uses the hash split; "random_val" is 80/20 random (seed=42).',
    )
    ap.add_argument("--no_aux", action="store_true", help="Disable auxiliary features at eval")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--pin-memory", action="store_true")
    ap.add_argument("--persistent-workers", action="store_true")
    ap.add_argument("--labels", type=int, default=6, help="Number of classes")
    ap.add_argument("--report", type=str, default="", help="Path to save JSON + text report")
    ap.add_argument("--dump-preds", action="store_true", help="Include y_true/y_pred arrays in JSON")
    args = ap.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    # --- Load checkpoint (best.ckpt by default; fallback to ckpt.pt) ---
    ckpt_path = pathlib.Path(args.ckpt)
    state = _load_checkpoint(ckpt_path)

    # Build model (use_aux follows CLI; if将来CKPTに保存されていればそれを優先する実装も可)
    model = StringCNN(ModelConfig(), use_aux=not args.no_aux).to(device)
    sd = state.get("model_state") or state.get("model")
    if sd is None:
        raise KeyError("Checkpoint missing 'model_state'/'model' key")
    model.load_state_dict(sd)

    # --- Dataset & Loader ---
    ds_cfg = DatasetConfig.default()
    ds_cfg = DatasetConfig(
        feats_root=ds_cfg.feats_root,
        recordings_root=ds_cfg.recordings_root,
        manifest_csv=ds_cfg.manifest_csv,
        use_aux_features=(not args.no_aux),
        stats_path=ds_cfg.stats_path,
    )

    def make_loader_from_dataset(ds: StringDataset) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=args.batch,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
            persistent_workers=(args.persistent_workers and args.num_workers > 0),
            collate_fn=collate_fn,
            drop_last=False,
        )

    if args.split == "full":
        eval_ds = StringDataset(ds_cfg, split=None)
        eval_loader = make_loader_from_dataset(eval_ds)
    elif args.split in {"train", "val", "test"}:
        eval_ds = StringDataset(ds_cfg, split=args.split)
        eval_loader = make_loader_from_dataset(eval_ds)
    else:
        # random_val: 80/20 random split with fixed seed (for analysis only)
        full_ds = StringDataset(ds_cfg, split=None)
        n_total = len(full_ds)
        if n_total == 0:
            raise ValueError("No samples found. Check feats_root/manifest.")
        n_train = max(1, int(n_total * 0.8))
        n_val = max(1, n_total - n_train)
        if n_train + n_val > n_total:
            n_val = n_total - n_train
        g = torch.Generator().manual_seed(42)
        _, val_subset = random_split(full_ds, [n_train, n_val], generator=g)
        eval_loader = DataLoader(
            val_subset,
            batch_size=args.batch,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
            persistent_workers=(args.persistent_workers and args.num_workers > 0),
            collate_fn=collate_fn,
            drop_last=False,
        )

    # --- Evaluate ---
    acc, y_true, y_pred = evaluate(model, eval_loader, device)
    labels = list(range(args.labels))
    cm = confusion_matrix(y_true.numpy(), y_pred.numpy(), labels=labels)
    # numeric scores (not just text)
    prec_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_true.numpy(), y_pred.numpy(), labels=labels, average="weighted", zero_division=0
    )
    prec_m, recall_m, f1_m, _ = precision_recall_fscore_support(
        y_true.numpy(), y_pred.numpy(), labels=labels, average="macro", zero_division=0
    )
    report_txt = classification_report(y_true.numpy(), y_pred.numpy(), labels=labels, digits=3, zero_division=0)

    result = {
        "acc": float(acc),
        "macro_f1": float(f1_m),
        "weighted_f1": float(f1_w),
        "macro_precision": float(prec_m),
        "macro_recall": float(recall_m),
        "weighted_precision": float(prec_w),
        "weighted_recall": float(recall_w),
        "confusion_matrix": cm.astype(int).tolist(),
        "num_samples": int(len(y_true)),
        "ckpt": str(ckpt_path),
        "split": args.split,
        "use_aux": (not args.no_aux),
    }
    if args.dump_preds:
        result["y_true"] = y_true.tolist()
        result["y_pred"] = y_pred.tolist()
    # stdout
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(report_txt)

    # optional save
    if args.report:
        out = pathlib.Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            f.write(json.dumps(result, ensure_ascii=False, indent=2))
            f.write("\n\n")
            f.write(report_txt)
        print(f"saved report -> {out}")


if __name__ == "__main__":
    main()


