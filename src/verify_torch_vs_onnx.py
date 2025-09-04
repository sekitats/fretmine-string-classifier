from __future__ import annotations

import argparse
import csv
import json
import pathlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from sklearn.metrics import accuracy_score, confusion_matrix

from dataset import DatasetConfig, StringDataset
from src.features_v0 import (
    FeatureConfig,
    ensure_mono_resampled,
    compute_logmel,
    compute_zcr,
    compute_spectral_centroid,
    compute_rms,
    compute_attack_envelope,
    time_align_vector,
)
from model import ModelConfig, StringCNN


@dataclass
class VerifyConfig:
    ckpt_path: pathlib.Path
    onnx_path: pathlib.Path
    feature_cfg_path: pathlib.Path
    stats_path: pathlib.Path
    window_ms: float
    hop_ms: float
    use_cuda_ort: bool
    out_csv: pathlib.Path
    out_report: pathlib.Path


def load_stats(stats_path: pathlib.Path) -> Optional[Dict[str, np.ndarray]]:
    if not stats_path.exists():
        return None
    obj = json.loads(stats_path.read_text())
    stats = {
        "mel_mean": float(obj.get("mel_mean", 0.0)),
        "mel_std": float(obj.get("mel_std", 1.0)),
        "aux_mean": np.asarray(obj.get("aux_mean", [0, 0, 0, 0]), dtype=np.float32),
        "aux_std": np.asarray(obj.get("aux_std", [1, 1, 1, 1]), dtype=np.float32),
        "eps": float(obj.get("eps", 1e-6)),
    }
    return stats


def normalize_with_stats(
    mel: np.ndarray, aux: Optional[np.ndarray], stats: Optional[Dict[str, np.ndarray]]
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if stats is None:
        return mel, aux
    eps = float(stats.get("eps", 1e-6))
    mel = (mel - float(stats["mel_mean"])) / max(float(stats["mel_std"]), eps)
    if aux is not None:
        a_mean = stats["aux_mean"].reshape(-1, 1)
        a_std = np.maximum(stats["aux_std"].reshape(-1, 1), eps)
        aux = (aux - a_mean) / a_std
    return mel, aux


def pick_providers(use_cuda: bool) -> List[str]:
    if use_cuda:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def derive_relpath_from_npz(npz_path: pathlib.Path, feats_root: pathlib.Path) -> pathlib.Path:
    rel_npz = npz_path.relative_to(feats_root)
    return rel_npz.with_suffix(".wav")


def sliding_windows(y: np.ndarray, sr: int, window_ms: float, hop_ms: float) -> Sequence[Tuple[int, int]]:
    w = int(sr * (window_ms / 1000.0))
    h = int(sr * (hop_ms / 1000.0))
    if h <= 0:
        h = max(1, w // 8)
    starts: List[Tuple[int, int]] = []
    i = 0
    while i + w <= len(y):
        starts.append((i, i + w))
        i += h
    if not starts and len(y) > 0:
        starts.append((0, min(len(y), w)))
    return starts


def run_verify(cfg: VerifyConfig) -> Dict[str, object]:
    # Load configs
    feat_cfg = FeatureConfig.load(cfg.feature_cfg_path)
    stats = load_stats(cfg.stats_path)

    # Torch model
    state = torch.load(cfg.ckpt_path, map_location="cpu")
    torch_model = StringCNN(ModelConfig(), use_aux=True)
    torch_model.load_state_dict(state["model_state"])
    torch_model.eval()

    # ONNX
    providers = pick_providers(cfg.use_cuda_ort)
    sess = ort.InferenceSession(str(cfg.onnx_path), providers=providers)
    input_names = [i.name for i in sess.get_inputs()]
    want_aux = "aux" in input_names

    # Train subset reconstruction (same split as train.py: random_split seed=42)
    ds_cfg = DatasetConfig.default()
    full_ds = StringDataset(ds_cfg, split=None)

    n_total = len(full_ds)
    n_train = max(1, int(n_total * 0.8))
    # indices 0..n_total-1; train are first n_train under torch.random_split with seed=42 given torch's internal permutation
    # We replicate by using generator with same seed and sampling permutation
    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(n_total, generator=g).tolist()
    train_indices = set(perm[:n_train])

    # Map dataset index -> relpath under recordings
    feats_root = ds_cfg.feats_root
    rec_root = ds_cfg.recordings_root
    items: List[Tuple[pathlib.Path, int]] = []
    for idx in range(n_total):
        npz_path, y = full_ds.index[idx]
        if idx in train_indices:
            rel_wav = derive_relpath_from_npz(npz_path, feats_root)
            wav_path = rec_root / rel_wav
            items.append((wav_path, y))

    rows_out: List[Dict[str, object]] = []
    preds_torch: List[int] = []
    preds_onnx: List[int] = []
    trues: List[int] = []

    for wav_path, y_true in items:
        if not wav_path.exists():
            # skip missing
            continue
        y_wav, sr = sf.read(str(wav_path), always_2d=False)
        y_wav, sr = ensure_mono_resampled(y_wav, sr, feat_cfg.sample_rate)

        win_spans = sliding_windows(y_wav, sr, cfg.window_ms, cfg.hop_ms)

        logits_torch_list: List[np.ndarray] = []
        logits_onnx_list: List[np.ndarray] = []

        for s0, s1 in win_spans:
            seg = y_wav[s0:s1]

            mel = compute_logmel(seg, sr, feat_cfg)  # (M, T)
            zcr = compute_zcr(seg, frame_length=feat_cfg.win_length, hop_length=feat_cfg.hop_length)
            sc = compute_spectral_centroid(seg, sr=sr, n_fft=feat_cfg.n_fft, hop_length=feat_cfg.hop_length)
            rms = compute_rms(seg, frame_length=feat_cfg.win_length, hop_length=feat_cfg.hop_length)
            atk = compute_attack_envelope(seg, sr=sr, hop_length=feat_cfg.hop_length)

            T = mel.shape[1]
            zcr = time_align_vector(zcr, T)
            sc = time_align_vector(sc, T)
            rms = time_align_vector(rms, T)
            atk = time_align_vector(atk, T)

            aux = np.stack([zcr, sc, rms, atk], axis=0).astype(np.float32)
            mel, aux = normalize_with_stats(mel, aux, stats)

            # Torch
            with torch.no_grad():
                mel_t = torch.from_numpy(mel[np.newaxis, np.newaxis, :, :].astype(np.float32))
                aux_t = torch.from_numpy(aux[np.newaxis, :, :].astype(np.float32))
                logits_t = torch_model(mel_t, aux_t)
                logits_torch_list.append(logits_t.cpu().numpy())

            # ONNX
            feed: Dict[str, np.ndarray] = {"mel": mel[np.newaxis, np.newaxis, :, :].astype(np.float32)}
            if want_aux:
                feed["aux"] = aux[np.newaxis, :, :].astype(np.float32)
            out = sess.run(None, feed)
            logits_onnx_list.append(out[0])

        # Aggregate logits across windows by mean
        if logits_torch_list:
            logits_torch_mean = np.mean(np.concatenate(logits_torch_list, axis=0), axis=0)
        else:
            logits_torch_mean = np.zeros((ModelConfig().num_classes,), dtype=np.float32)
        if logits_onnx_list:
            logits_onnx_mean = np.mean(np.concatenate(logits_onnx_list, axis=0), axis=0)
        else:
            logits_onnx_mean = np.zeros((ModelConfig().num_classes,), dtype=np.float32)

        # Predictions and confidence (softmax max prob)
        def softmax(x: np.ndarray) -> np.ndarray:
            x = x - np.max(x)
            e = np.exp(x)
            return e / np.maximum(e.sum(), 1e-12)

        probs_torch = softmax(logits_torch_mean)
        probs_onnx = softmax(logits_onnx_mean)
        pred_torch = int(np.argmax(probs_torch))
        pred_onnx = int(np.argmax(probs_onnx))
        conf_torch = float(np.max(probs_torch))
        conf_onnx = float(np.max(probs_onnx))

        rows_out.append(
            {
                "file": str(wav_path),
                "label_true": int(y_true),
                "pred_torch": pred_torch,
                "conf_torch": conf_torch,
                "pred_onnx": pred_onnx,
                "conf_onnx": conf_onnx,
            }
        )
        preds_torch.append(pred_torch)
        preds_onnx.append(pred_onnx)
        trues.append(int(y_true))

    # Write CSV
    cfg.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.out_csv, "w", newline="") as fp:
        writer = csv.DictWriter(
            fp, fieldnames=["file", "label_true", "pred_torch", "conf_torch", "pred_onnx", "conf_onnx"]
        )
        writer.writeheader()
        writer.writerows(rows_out)

    # Metrics
    argmax_match = float(np.mean([int(a == b) for a, b in zip(preds_torch, preds_onnx)]) if preds_torch else 0.0)
    acc_torch = accuracy_score(trues, preds_torch) if trues else 0.0
    acc_onnx = accuracy_score(trues, preds_onnx) if trues else 0.0
    cm_torch = confusion_matrix(trues, preds_torch, labels=list(range(ModelConfig().num_classes))).tolist()
    cm_onnx = confusion_matrix(trues, preds_onnx, labels=list(range(ModelConfig().num_classes))).tolist()

    report = {
        "count": len(rows_out),
        "argmax_match": argmax_match,
        "acc_torch": acc_torch,
        "acc_onnx": acc_onnx,
        "confusion_matrix_torch": cm_torch,
        "confusion_matrix_onnx": cm_onnx,
    }

    cfg.out_report.parent.mkdir(parents=True, exist_ok=True)
    cfg.out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    return report


def main():
    ap = argparse.ArgumentParser(description="Verify Torch vs ONNX on train subset using WAVs")
    ap.add_argument("--ckpt", type=str, default="outputs/ckpt.pt")
    ap.add_argument("--onnx", type=str, default="outputs/string_cls.onnx")
    ap.add_argument("--cfg", type=str, default="config/feature_config.json")
    ap.add_argument("--stats", type=str, default="outputs/feature_stats.json")
    ap.add_argument("--window_ms", type=float, default=128.0)
    ap.add_argument("--hop_ms", type=float, default=16.0)
    ap.add_argument("--use_cuda_ort", action="store_true")
    ap.add_argument("--out_csv", type=str, default="outputs/verify/train_split_preds.csv")
    ap.add_argument("--out_report", type=str, default="outputs/verify/report.json")
    args = ap.parse_args()

    cfg = VerifyConfig(
        ckpt_path=pathlib.Path(args.ckpt),
        onnx_path=pathlib.Path(args.onnx),
        feature_cfg_path=pathlib.Path(args.cfg),
        stats_path=pathlib.Path(args.stats),
        window_ms=args.window_ms,
        hop_ms=args.hop_ms,
        use_cuda_ort=args.use_cuda_ort,
        out_csv=pathlib.Path(args.out_csv),
        out_report=pathlib.Path(args.out_report),
    )

    report = run_verify(cfg)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()



