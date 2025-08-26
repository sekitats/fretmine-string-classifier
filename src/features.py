from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np
import soundfile as sf
import librosa


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int
    window_ms: float
    n_fft: int
    hop_length: int
    win_length: int
    n_mels: int
    fmin: float
    fmax: float
    power: float
    top_db: float
    center: bool
    normalize: Dict[str, float | str]

    @staticmethod
    def load(path: str | pathlib.Path) -> "FeatureConfig":
        with open(path, "r") as fp:
            cfg = json.load(fp)
        # backward compatibility: default center=False if missing
        if "center" not in cfg:
            cfg["center"] = False
        return FeatureConfig(**cfg)


def ensure_mono_resampled(y: np.ndarray, sr: int, target_sr: int) -> Tuple[np.ndarray, int]:
    if y.ndim == 2:
        y = np.mean(y, axis=1)
    if sr != target_sr:
        y = librosa.resample(y=y, orig_sr=sr, target_sr=target_sr, res_type="soxr_hq")
        sr = target_sr
    return y.astype(np.float32, copy=False), sr


def compute_logmel(y: np.ndarray, sr: int, cfg: FeatureConfig) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=min(cfg.fmax, sr // 2 - 1),
        power=cfg.power,
        center=cfg.center,
        window="hann",
        pad_mode="reflect",
    )
    mel_db = librosa.power_to_db(mel, ref=np.max, top_db=cfg.top_db)
    return mel_db.astype(np.float32)


def compute_zcr(y: np.ndarray, frame_length: int, hop_length: int, *, center: bool = True) -> np.ndarray:
    z = librosa.feature.zero_crossing_rate(
        y=y,
        frame_length=frame_length,
        hop_length=hop_length,
        center=center,
    )
    return z[0].astype(np.float32)


def compute_spectral_centroid(y: np.ndarray, sr: int, n_fft: int, hop_length: int, *, center: bool = True) -> np.ndarray:
    sc = librosa.feature.spectral_centroid(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        center=center,
    )
    return sc[0].astype(np.float32)


def compute_rms(y: np.ndarray, frame_length: int, hop_length: int, *, center: bool = True) -> np.ndarray:
    rms = librosa.feature.rms(
        y=y,
        frame_length=frame_length,
        hop_length=hop_length,
        center=center,
    )
    return rms[0].astype(np.float32)


def compute_attack_envelope(y: np.ndarray, sr: int, hop_length: int, *, center: bool = True) -> np.ndarray:
    onset_env = librosa.onset.onset_strength(
        y=y,
        sr=sr,
        hop_length=hop_length,
        center=center,
    )
    return onset_env.astype(np.float32)


def time_align_vector(vec: np.ndarray, target_len: int) -> np.ndarray:
    if vec.shape[0] == target_len:
        return vec
    return librosa.util.fix_length(vec, size=target_len)


def normalize_per_sample(x: np.ndarray, eps: float) -> np.ndarray:
    mean = np.mean(x, axis=None, keepdims=True)
    std = np.std(x, axis=None, keepdims=True)
    return (x - mean) / max(std, eps)


def extract_features(
    wav_path: str | pathlib.Path,
    cfg_path: str | pathlib.Path = "config/feature_config.json",
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    cfg = FeatureConfig.load(cfg_path)
    y, sr = sf.read(str(wav_path), always_2d=False)
    y, sr = ensure_mono_resampled(y, sr, cfg.sample_rate)

    mel = compute_logmel(y, sr, cfg)  # (n_mels, T)
    zcr = compute_zcr(y, frame_length=cfg.win_length, hop_length=cfg.hop_length, center=cfg.center)
    sc = compute_spectral_centroid(y, sr=sr, n_fft=cfg.n_fft, hop_length=cfg.hop_length, center=cfg.center)
    rms = compute_rms(y, frame_length=cfg.win_length, hop_length=cfg.hop_length, center=cfg.center)
    atk = compute_attack_envelope(y, sr=sr, hop_length=cfg.hop_length, center=cfg.center)

    T = mel.shape[1]
    zcr = time_align_vector(zcr, T)
    sc = time_align_vector(sc, T)
    rms = time_align_vector(rms, T)
    atk = time_align_vector(atk, T)

    if isinstance(cfg.normalize, dict) and cfg.normalize.get("mode") == "sample":
        eps = float(cfg.normalize.get("eps", 1e-6))
        mel = normalize_per_sample(mel, eps)
        zcr = normalize_per_sample(zcr, eps)
        sc = normalize_per_sample(sc, eps)
        rms = normalize_per_sample(rms, eps)
        atk = normalize_per_sample(atk, eps)

    stats = {
        "zcr": zcr,
        "spec_centroid": sc,
        "rms": rms,
        "attack_env": atk,
    }
    return mel, stats


if __name__ == "__main__":
    import argparse
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description="Extract log-mel and auxiliary features")
    parser.add_argument("wav", type=str, help="Path to wav file")
    parser.add_argument("--cfg", type=str, default="config/feature_config.json")
    parser.add_argument("--save_npz", type=str, default="")
    parser.add_argument("--show", action="store_true", help="Plot mel and features")
    args = parser.parse_args()

    mel, stats = extract_features(args.wav, args.cfg)
    print("mel:", mel.shape, mel.dtype)
    for k, v in stats.items():
        print(f"{k}: {v.shape} {v.dtype}")

    if args.save_npz:
        out = pathlib.Path(args.save_npz)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, mel=mel, **stats)
        print(f"saved -> {out}")

    if args.show:
        T = mel.shape[1]
        fig, axes = plt.subplots(5, 1, figsize=(10, 10), sharex=True)
        im = axes[0].imshow(mel, aspect="auto", origin="lower")
        axes[0].set_ylabel("mel")
        plt.colorbar(im, ax=axes[0])
        axes[1].plot(stats["zcr"]) ; axes[1].set_ylabel("zcr")
        axes[2].plot(stats["spec_centroid"]) ; axes[2].set_ylabel("centroid")
        axes[3].plot(stats["rms"]) ; axes[3].set_ylabel("rms")
        axes[4].plot(stats["attack_env"]) ; axes[4].set_ylabel("attack")
        axes[4].set_xlabel("frames")
        plt.tight_layout()
        plt.show()
