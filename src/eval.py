from __future__ import annotations

import argparse
import json
import pathlib
from typing import Tuple, Dict, Any, List

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
import matplotlib.pyplot as plt

from .dataset import DatasetConfig, StringDataset, collate_fn
from .model import StringCNN, ModelConfig

HARMONIC_DIM = 3  # adjust if using harm1 or harm2 modes
AUX_GROUP_NAMES = ("rms","attack","harm","spec4","f0dist6","wound6","eq5")

def build_aux_groups(harmonic_dim: int) -> Dict[str, List[int]]:
    start = 0
    groups: Dict[str, List[int]] = {}
    groups["rms"] = list(range(start, start+1)); start += 1
    groups["attack"] = list(range(start, start+1)); start += 1
    groups["harm"] = list(range(start, start+harmonic_dim)); start += harmonic_dim
    groups["spec4"] = list(range(start, start+4)); start += 4
    groups["f0dist6"] = list(range(start, start+6)); start += 6
    groups["wound6"] = list(range(start, start+6)); start += 6
    groups["eq5"] = list(range(start, start+5))
    return groups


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
            # Prefer explicit weights_only=False to allow pickled metadata (we trust local ckpt)
            try:
                return torch.load(legacy, map_location="cpu", weights_only=False)  # PyTorch >=2.4
            except TypeError:
                return torch.load(legacy, map_location="cpu")  # older PyTorch
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    try:
        return torch.load(ckpt_path, map_location="cpu", weights_only=False)  # PyTorch >=2.4
    except TypeError:
        return torch.load(ckpt_path, map_location="cpu")  # older PyTorch


def _parse_class_names(raw: str, n: int) -> List[str]:
    """Return a list of class names; default to str1..strN."""
    if raw:
        names = [s.strip() for s in raw.split(",") if s.strip()]
        if len(names) != n:
            raise ValueError(f"--class-names must have {n} items (got {len(names)})")
        return names
    return [f"str{i+1}" for i in range(n)]


def _plot_confusion_matrix(cm: torch.Tensor, class_names: List[str], out_path: pathlib.Path) -> None:
    """Save confusion matrix heatmap as an image without seaborn dependency."""
    cm_np = cm.astype(int)
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm_np, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=range(len(class_names)), yticks=range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    # annotate cells
    thresh = cm_np.max() / 2.0 if cm_np.size else 0
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm_np[i, j]
            ax.text(j, i, f"{val}", ha="center", va="center", color="white" if val > thresh else "black")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _jsonify(obj):
    """Recursively convert objects into JSON-serializable forms.
    - pathlib.Path -> str
    - numpy scalars/arrays -> python scalars/lists
    - torch tensors -> lists
    - sets/tuples -> lists
    - dict -> recursive
    Fallback to repr(...) for unknown types.
    """
    import pathlib as _pl
    import numpy as _np
    import torch as _torch

    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, _pl.Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonify(x) for x in obj]
    if isinstance(obj, _np.generic):
        return obj.item()
    if isinstance(obj, _np.ndarray):
        return obj.tolist()
    if _torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    try:
        return json.loads(json.dumps(obj))  # last resort: if it's already jsonable
    except Exception:
        return repr(obj)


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
    ap.add_argument("--class-names", type=str, default="", help="Comma-separated class names (length must match --labels)")
    ap.add_argument(
        "--report",
        type=str,
        default="outputs/eval_report.txt",
        help="Path to save JSON + text report (default: outputs/eval_report.txt)",
    )
    ap.add_argument("--dump-preds", action="store_true", help="Include y_true/y_pred arrays in JSON")
    ap.add_argument("--save-cm", type=str, default="", help="Path to save confusion matrix image (PNG)")
    # Match train.py: allow dropping aux groups by name for eval-time consistency
    def _parse_drop_aux(value: str) -> List[str]:
        groups: List[str] = []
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
        help="Comma-separated aux groups to drop (rms,attack,harm,spec4,f0dist6,wound6,eq5)",
    )
    args = ap.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    # --- Load checkpoint (best.ckpt by default; fallback to ckpt.pt) ---
    ckpt_path = pathlib.Path(args.ckpt)
    state = _load_checkpoint(ckpt_path)

    # Build model: use model_config from checkpoint if present
    cfg = ModelConfig()
    mc = state.get("model_config")
    if isinstance(mc, dict):
        try:
            cfg = ModelConfig(**mc)
        except TypeError:
            pass
    # Derive aux usage and drop list: CLI overrides, otherwise inherit from ckpt train args
    ckpt_args = state.get("args") if isinstance(state, dict) else None
    inherited_drop_aux: List[str] = []
    inherited_no_aux = False
    if isinstance(ckpt_args, dict):
        try:
            inherited_drop_aux = list(ckpt_args.get("drop_aux", []) or [])
        except Exception:
            inherited_drop_aux = []
        inherited_no_aux = bool(ckpt_args.get("no_aux", False))

    cli_specified_drop = bool(args.drop_aux)
    # effective flags
    effective_drop_aux_groups: List[str] = args.drop_aux if cli_specified_drop else inherited_drop_aux
    effective_use_aux = (not args.no_aux) and (not inherited_no_aux if not cli_specified_drop and not args.no_aux else True)
    aux_groups = build_aux_groups(HARMONIC_DIM)
    # If both CLI and ckpt say no_aux, disable
    if args.no_aux or inherited_no_aux:
        effective_use_aux = not (args.no_aux or inherited_no_aux)

    model = StringCNN(cfg, use_aux=effective_use_aux).to(device)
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
        use_aux_features=effective_use_aux,
        stats_path=ds_cfg.stats_path,
    )

    # Convert group names to channel indices
    drop_aux_idx: List[int] = []
    for g in effective_drop_aux_groups:
        drop_aux_idx.extend(aux_groups[g])
    drop_aux_idx = sorted(set(drop_aux_idx))

    # Proactive shape check: expected in_channels from ckpt vs kept channels by drop_aux
    if effective_use_aux and hasattr(model, "aux_proj"):
        try:
            expected_in = int(model.aux_proj[0].weight.shape[1])
        except Exception:
            expected_in = None
        total_aux = sum(len(v) for v in aux_groups.values())
        kept_channels = total_aux - len(drop_aux_idx)
        if expected_in is not None and expected_in != kept_channels:
            raise RuntimeError(
                "Aux channel mismatch between checkpoint and eval. "
                f"ckpt expects {expected_in} channels, but eval keeps {kept_channels}. "
                "Pass the same --drop_aux as training or omit --drop_aux to inherit from ckpt."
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
        eval_ds = StringDataset(ds_cfg, split=None, drop_aux_idx=drop_aux_idx)
        eval_loader = make_loader_from_dataset(eval_ds)
    elif args.split in {"train", "val", "test"}:
        eval_ds = StringDataset(ds_cfg, split=args.split, drop_aux_idx=drop_aux_idx)
        eval_loader = make_loader_from_dataset(eval_ds)
    else:
        # random_val: 80/20 random split with fixed seed (for analysis only)
        full_ds = StringDataset(ds_cfg, split=None, drop_aux_idx=drop_aux_idx)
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
    class_names = _parse_class_names(args.class_names, args.labels)
    cm = confusion_matrix(y_true.numpy(), y_pred.numpy(), labels=labels)
    # numeric scores (not just text)
    prec_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_true.numpy(), y_pred.numpy(), labels=labels, average="weighted", zero_division=0
    )
    prec_m, recall_m, f1_m, _ = precision_recall_fscore_support(
        y_true.numpy(), y_pred.numpy(), labels=labels, average="macro", zero_division=0
    )
    report_txt = classification_report(
        y_true.numpy(), y_pred.numpy(), labels=labels, target_names=class_names, digits=3, zero_division=0
    )
    report_dict = classification_report(
        y_true.numpy(), y_pred.numpy(), labels=labels, target_names=class_names, digits=3, zero_division=0, output_dict=True
    )

    result = {
        "acc": float(acc),
        "macro_f1": float(f1_m),
        "weighted_f1": float(f1_w),
        "macro_precision": float(prec_m),
        "macro_recall": float(recall_m),
        "weighted_precision": float(prec_w),
        "weighted_recall": float(recall_w),
        "labels": labels,
        "class_names": class_names,
        "confusion_matrix": cm.astype(int).tolist(),
        "classification_report": report_dict,
        "num_samples": int(len(y_true)),
        "ckpt": str(ckpt_path),
        "split": args.split,
        "use_aux": effective_use_aux,
        "drop_aux": effective_drop_aux_groups,
    }
    # include training-time metadata if available
    if isinstance(state, dict):
        for k in ("epoch", "val_loss", "val_acc", "is_best"):
            if k in state:
                result[k] = state[k]
        if "args" in state:
            result["train_args"] = _jsonify(state["args"])  # ensure JSONable
        if "model_config" in state:
            result["model_config"] = _jsonify(state["model_config"])  # may contain non-JSON types
        if "dataset_config" in state:
            result["dataset_config"] = _jsonify(state["dataset_config"])  # contains pathlib.Path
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

    # optional confusion matrix image
    if args.save_cm:
        try:
            cm_path = pathlib.Path(args.save_cm)
            _plot_confusion_matrix(cm, class_names, cm_path)
            print(f"saved confusion matrix -> {cm_path}")
        except Exception as e:
            print(f"[warn] failed to save confusion matrix: {e}")


if __name__ == "__main__":
    main()
