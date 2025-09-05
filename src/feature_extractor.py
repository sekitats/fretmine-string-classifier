from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import soundfile as sf
import librosa

from src.features.eq import eq5_dispatch
from src.features.f0_distance import f0_distance6_series

from src.features import spectral, f0 as f0_module
from src.resample import ensure_mono_resampled
from src.features.builder import build_aux_features
from src.features.config import AuxConfig
# Optional: もし型を使うなら（存在しない環境でも動くよう try にする）
try:
    from .features.builder import EqConfig, ZScoreStats  # type: ignore
except Exception:
    EqConfig = object  # type: ignore
    ZScoreStats = object  # type: ignore


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int
    win_length: int
    hop_length: int
    n_fft: int
    n_mels: int
    fmin: float
    fmax: float
    power: float
    top_db: float
    center: bool
    f0_fmin: float
    f0_fmax: float
    wound_strings: List[bool]

    @staticmethod
    def load(path: str | pathlib.Path) -> "FeatureConfig":
        with open(path, "r") as fp:
            cfg = json.load(fp)

    
        # 後方互換
        cfg.setdefault("center", False)

        sr = cfg["sample_rate"]
        if "win_length" not in cfg and "window_ms" in cfg:
            cfg["win_length"] = round(sr * cfg["window_ms"] / 1000)
        if "hop_length" not in cfg and "hop_ms" in cfg:
            cfg["hop_length"] = round(sr * cfg["hop_ms"] / 1000)

        # ---- 不要キーの掃除（最後に“消す”）----
        for k in ("window_ms", "hop_ms", "normalize", "smooth"):
            cfg.pop(k, None)

        # 必須チェック（保険）
        for k in ("win_length", "hop_length"):
            if k not in cfg:
                raise KeyError(f"missing required key: {k}")

        return FeatureConfig(**cfg)


def _compute_f0_and_voiced(
    y: np.ndarray,
    sr: int,
    fmin: float,
    fmax: float,
    win_length: int,
    hop_length: int,
    center: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    f0 = f0_module.compute_f0(y, sr, fmin=fmin, fmax=fmax,
                              win_length=win_length, hop_length=hop_length, center=center)
    
        # Pitchfinder と揃える：有効 f0 の有無のみで判定
    voiced_seq = (f0 > 0.0).astype(np.float32)
    return f0, voiced_seq

# --- 3点移動平均（端はedge複製）---
def ma3(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    xp = np.pad(x, (1, 1), mode="edge")
    w = np.array([1/3, 1/3, 1/3], dtype=np.float32)
    return np.convolve(xp, w, mode="valid").astype(np.float32)


def extract_features(
    wav_path: str | pathlib.Path,
    cfg_path: str | pathlib.Path = "config/feature_config.json",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    オフライン学習用:
      - mel_db: (n_mels, T) float32
      - aux:    (N, T)      float32  # N は harmonic_mode に依存
      - f0:     (T,)        float32
    """
    cfg = FeatureConfig.load(cfg_path)

    # === 1) 读取 & リサンプル・モノラル化 ===
    y, sr = sf.read(str(wav_path), always_2d=False)
    y, sr = ensure_mono_resampled(y, sr, cfg.sample_rate)

    # === 2) f0 & voiced ===
    f0_series_hz, voiced_seq = _compute_f0_and_voiced(y, sr, fmin=cfg.f0_fmin, fmax=cfg.f0_fmax,
                              win_length=cfg.win_length, hop_length=cfg.hop_length, center=cfg.center)
    
    # === 3) パワースペクトログラム & mel ===
    S_power = spectral.compute_power_spectrogram(
        y,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        center=cfg.center,
    )  # (K, T)
    mel_db = spectral.compute_mel_spectrogram(
        S_power,
        sr=sr,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
        top_db=cfg.top_db,
    ).astype(np.float32)  # (n_mels, T)

    # === 4) 長さ整合 ===
    T = mel_db.shape[1]
    # f0/voiced を T に合わせる
    f0_series_hz = librosa.util.fix_length(f0_series_hz, size=T).astype(np.float32)
    voiced_seq = librosa.util.fix_length(voiced_seq, size=T).astype(np.float32)

    # === 5) 波形ベース RMS/Attack（STFTと同一フレーミング）===
    # フレーミング条件(center, win, hop)を必ずJSと一致させる
    rms_seq = librosa.feature.rms(
        y=y,
        frame_length=cfg.win_length,
        hop_length=cfg.hop_length,
        center=cfg.center,
    )[0].astype(np.float32)                      # (T,)
    # librosaのrmsがTと一致しているなら fix_length は不要（ズレるなら残す）
    # rms_seq = librosa.util.fix_length(rms_seq, size=T).astype(np.float32)

    T = rms_seq.shape[0]

    # --- Attack = 正の半波整流した dRMS ---
    attack_seq = np.empty_like(rms_seq, dtype=np.float32)
    attack_seq[0] = 0.0
    if T > 1:
        dr = rms_seq[1:] - rms_seq[:-1]         # dRMS
        attack_seq[1:] = np.maximum(0.0, dr)    # ← ReLU（負を潰す）

    # --- 3点移動平均（端はedge複製）---
    attack_smooth = ma3(attack_seq)  # (T,)

    # === 6) 巻弦フラグ（6->1） ===
    # cfg.wound_strings は [false, false, false, true, true, true] など
    wound_6to1 = np.asarray(cfg.wound_strings, dtype=np.float32)  # (6,)

    # === 7) (N, T) 構築：1フレームずつ builder を呼ぶ ===
    aux_list: List[np.ndarray] = []
    eq5_5T = eq5_dispatch(S_power, f0_series_hz, voiced_seq, sr=sr, n_fft=cfg.n_fft)  # (5,T)

    f0dist6_6T = f0_distance6_series(f0_series_hz).T  # (6,T)

    aux_cfg = AuxConfig()

    # 全系列（f0_series_hz, voiced_seq）は毎回渡す（内部で系列計算する想定）
    for t in range(T):
        mag_power_t = S_power[:, t].astype(np.float32)  # (K,)
        f0_t = float(f0_series_hz[t])
        rms_t = float(rms_seq[t])
        attack_t = float(attack_smooth[t])
        eq5_t = eq5_5T[:, t]  # (5,)
        f0dist6_t = f0dist6_6T[:, t]  # (6,)

        aux_t = build_aux_features(
            mag_power=mag_power_t,
            f0_hz=f0_t,
            f0_series_hz=f0_series_hz,
            voiced_seq=voiced_seq,
            rms_val=rms_t,
            attack_val=attack_t,
            wound_6to1=wound_6to1,
            sr=sr,
            n_fft=cfg.n_fft,
            eq5_t=eq5_t,
            f0dist6_t=f0dist6_t,
            cfg=aux_cfg,
        )  # 期待: (24-26,) float32
        # 安全化
        aux_t = np.asarray(aux_t, dtype=np.float32).reshape(-1)
        aux_list.append(aux_t)

    # (T, N) -> (N, T)
    aux_N_T = np.stack(aux_list, axis=0).T.astype(np.float32)

    return mel_db, aux_N_T, f0_series_hz


if __name__ == "__main__":
    import argparse
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description="Extract log-mel and auxiliary features")
    parser.add_argument("wav", type=str, help="Path to wav file")
    parser.add_argument("--cfg", type=str, default="config/feature_config.json")
    parser.add_argument("--save_npz", type=str, default="")
    parser.add_argument("--show", action="store_true", help="Plot mel and features")
    args = parser.parse_args()

    mel_db, aux_features, f0 = extract_features(args.wav, args.cfg)

    print("mel_db:", mel_db.shape, mel_db.dtype)
    print("aux:", aux_features.shape, aux_features.dtype)
    print("f0:", f0.shape, f0.dtype)

    if args.save_npz:
        out = pathlib.Path(args.save_npz)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, mel_db=mel_db, aux=aux_features, f0=f0)
        print(f"saved -> {out}")

    if args.show:
        T = mel_db.shape[1]
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

        im = axes[0].imshow(mel_db, aspect="auto", origin="lower", interpolation="none")
        axes[0].set_ylabel("mel")
        plt.colorbar(im, ax=axes[0])

        axes[1].plot(f0, label="f0", alpha=0.8)
        axes[1].set_ylabel("f0 (Hz)")
        axes[1].legend()

        # 代表可視化（例）
        axes[2].plot(aux_features[0], label="RMS", alpha=0.8)
        axes[2].plot(aux_features[1], label="Attack", alpha=0.8)
        axes[2].set_ylabel("RMS/Attack")
        axes[2].legend()

        harm_len = aux_features.shape[0] - 23
        axes[3].imshow(aux_features[2:2+harm_len], aspect="auto", origin="lower", interpolation="none")
        axes[3].set_ylabel("Harmonic block")
        axes[3].set_xlabel("frames")

        plt.tight_layout()
        plt.show()
