from __future__ import annotations

import argparse
import json
import time
import pathlib
from typing import Dict, List, Tuple, Optional

import numpy as np
import soundfile as sf
import onnxruntime as ort

from features import (
    FeatureConfig,
    ensure_mono_resampled,
    compute_logmel,
    compute_zcr,
    compute_spectral_centroid,
    compute_rms,
    compute_attack_envelope,
    time_align_vector,
)


def load_stats(stats_path: Optional[str]) -> Optional[Dict[str, np.ndarray]]:
    if not stats_path:
        return None
    p = pathlib.Path(stats_path)
    if not p.exists():
        return None
    obj = json.loads(p.read_text())
    stats = {
        "mel_mean": float(obj.get("mel_mean", 0.0)),
        "mel_std": float(obj.get("mel_std", 1.0)),
        "aux_mean": np.asarray(obj.get("aux_mean", [0, 0, 0, 0]), dtype=np.float32),
        "aux_std": np.asarray(obj.get("aux_std", [1, 1, 1, 1]), dtype=np.float32),
        "eps": float(obj.get("eps", 1e-6)),
    }
    return stats


def normalize_with_stats(mel: np.ndarray, aux: np.ndarray, stats: Optional[Dict[str, np.ndarray]]):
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


def main():
    ap = argparse.ArgumentParser(description="Simulated streaming inference and latency benchmark")
    ap.add_argument("--wav", type=str, required=True)
    ap.add_argument("--onnx", type=str, default="outputs/string_cls.onnx")
    ap.add_argument("--cfg", type=str, default="config/feature_config.json")
    ap.add_argument("--stats", type=str, default="outputs/feature_stats.json")
    ap.add_argument("--window_ms", type=float, default=128.0)
    ap.add_argument("--hop_ms", type=float, default=16.0)
    ap.add_argument("--use_cuda", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="limit number of windows for benchmark")
    ap.add_argument("--warmup", type=int, default=3)
    # removed debug option --dump_mel_t0_json
    args = ap.parse_args()

    cfg = FeatureConfig.load(args.cfg)
    stats = load_stats(args.stats)

    y, sr = sf.read(args.wav, always_2d=False)
    y, sr = ensure_mono_resampled(y, sr, cfg.sample_rate)

    window_samples = int(sr * (args.window_ms / 1000.0))
    hop_samples = int(sr * (args.hop_ms / 1000.0))
    if hop_samples <= 0:
        hop_samples = cfg.hop_length

    providers = pick_providers(args.use_cuda)
    sess = ort.InferenceSession(args.onnx, providers=providers)
    input_names = [i.name for i in sess.get_inputs()]
    want_aux = "aux" in input_names

    feat_times: List[float] = []
    infer_times: List[float] = []
    preds: List[int] = []

    num_windows = 0
    start = 0
    while start + window_samples <= len(y):
        wav_win = y[start : start + window_samples]

        t0 = time.perf_counter()
        mel = compute_logmel(wav_win, sr, cfg)  # (M, T)
        zcr = compute_zcr(wav_win, frame_length=cfg.win_length, hop_length=cfg.hop_length, center=cfg.center)
        sc = compute_spectral_centroid(wav_win, sr=sr, n_fft=cfg.n_fft, hop_length=cfg.hop_length, center=cfg.center)
        rms = compute_rms(wav_win, frame_length=cfg.win_length, hop_length=cfg.hop_length, center=cfg.center)
        atk = compute_attack_envelope(wav_win, sr=sr, hop_length=cfg.hop_length, center=cfg.center)

        T = mel.shape[1]
        zcr = time_align_vector(zcr, T)
        sc = time_align_vector(sc, T)
        rms = time_align_vector(rms, T)
        atk = time_align_vector(atk, T)

        aux = np.stack([zcr, sc, rms, atk], axis=0).astype(np.float32)
        mel, aux = normalize_with_stats(mel, aux, stats)

        # debug dump removed

        feat_t = time.perf_counter() - t0

        feed: Dict[str, np.ndarray] = {
            "mel": mel[np.newaxis, np.newaxis, :, :].astype(np.float32)
        }
        if want_aux:
            feed["aux"] = aux[np.newaxis, :, :].astype(np.float32)

        t1 = time.perf_counter()
        out = sess.run(None, feed)
        infer_t = time.perf_counter() - t1

        logits = out[0]
        pred = int(np.argmax(logits, axis=1)[0])

        num_windows += 1
        if num_windows > args.warmup:
            feat_times.append(feat_t)
            infer_times.append(infer_t)
        preds.append(pred)

        if args.limit > 0 and num_windows >= args.limit:
            break
        start += hop_samples

    def summarize(x: List[float]) -> Dict[str, float]:
        if not x:
            return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
        arr = np.asarray(x) * 1000.0
        return {
            "mean_ms": float(arr.mean()),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "max_ms": float(arr.max()),
        }

    summary = {
        "windows": num_windows,
        "window_ms": args.window_ms,
        "hop_ms": args.hop_ms,
        "sr": sr,
        "providers": providers,
        "feature_time": summarize(feat_times),
        "inference_time": summarize(infer_times),
        "effective_rtf": float((args.hop_ms / 1000.0) / max(1e-9, (np.mean(infer_times) if infer_times else 0.0))),
        "first_preds": preds[:10],
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # debug dump removed


if __name__ == "__main__":
    main()



