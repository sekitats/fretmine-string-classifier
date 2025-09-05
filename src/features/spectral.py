from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import numpy as np
import librosa
from .smoothing import SmoothConfig, smooth_series

EPS = 1e-6

@dataclass
class SpectralConfig:
    sr: int
    n_fft: int
    rolloff_percent: float = 0.85  # cfgから注入

def compute_centroid_rolloff(
    S_power: np.ndarray,  # shape=(K, T) 片側パワースペクトル
    cfg: SpectralConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """librosa互換のcentroid/rolloff（Hz）を計算して返す。"""
    freqs = librosa.fft_frequencies(sr=cfg.sr, n_fft=cfg.n_fft)
    # librosa.feature は (1, T) を返すので [0] で1次元に
    centroid = librosa.feature.spectral_centroid(
        S=S_power, sr=cfg.sr, n_fft=cfg.n_fft, freq=freqs
    )[0]
    rolloff = librosa.feature.spectral_rolloff(
        S=S_power, sr=cfg.sr, n_fft=cfg.n_fft, freq=freqs,
        roll_percent=cfg.rolloff_percent
    )[0]
    return centroid.astype(np.float32), rolloff.astype(np.float32)

# def build_spectral4(
#     S_power: np.ndarray,       # (K,T)
#     f0_hz: np.ndarray,         # (T,)
#     spec_cfg: SpectralConfig,
#     smooth_cfg: SmoothConfig,  # mode="median3" or "ema"
# ) -> np.ndarray:
#     """
#     戻り値: (4, T) = [centroid_hz, rolloff_hz, centroid_rel, rolloff_rel]
#     """
#     cen, rol = compute_centroid_rolloff(S_power, spec_cfg)  # (T,), (T,)

#     # 平滑化（Hz値に適用）
#     cen_s = smooth_series(cen, smooth_cfg)  # (T,)
#     rol_s = smooth_series(rol, smooth_cfg)  # (T,)

#     # f0相対
#     denom = np.maximum(f0_hz.astype(np.float32), EPS)
#     cen_rel = np.where(f0_hz > 0, cen_s / denom, 0.0).astype(np.float32)
#     rol_rel = np.where(f0_hz > 0, rol_s / denom, 0.0).astype(np.float32)

#     return np.stack([cen_s, rol_s, cen_rel, rol_rel], axis=0).astype(np.float32)  # (4,T)

def compute_power_spectrogram(
    y: np.ndarray,
    *,
    n_fft: int,
    hop_length: int,
    win_length: int,
    center: bool,
    window: str = "hann",
) -> np.ndarray:
    """
    STFTのパワースペクトログラムを返す: (K, T) float32
    """
    S = librosa.stft(
        y=y,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        center=center,
        window=window,
    )
    P = (np.abs(S) ** 2).astype(np.float32)
    return P

def compute_mel_spectrogram(
    S_power: np.ndarray,
    *,
    sr: int,
    n_mels: int,
    fmin: float,
    fmax: float,
    top_db: float,
    amin: float = 1e-10,
    ref: float = 1.0,
) -> np.ndarray:
    """
    Power→Mel(dB) に変換して返す: (n_mels, T) float32
    ※ JS 側と整合させたい場合は amin/ref/top_db を固定して使う
    """
    K = S_power.shape[0]               # K = 1 + n_fft//2
    n_fft = (K - 1) * 2
    mel_fb = librosa.filters.mel(
        sr=sr,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        norm="slaney",
    ).astype(np.float32)               # (n_mels, K)

    S_mel = np.dot(mel_fb, S_power).astype(np.float32)   # (n_mels, T), power
    S_mel = np.maximum(S_mel, amin).astype(np.float32)
    mel_db = librosa.power_to_db(S_mel, ref=ref, top_db=top_db).astype(np.float32)
    return mel_db

def build_spectral4(
    S_power: np.ndarray,   # (K,) 単一フレームのスペクトル
    f0_hz: float,          # 単一フレームの f0
    spec_cfg: SpectralConfig,
    smooth_cfg: SmoothConfig,  # ダミー。ここでは使わない
) -> np.ndarray:
    """
    単一フレームから Spectral4 特徴を計算する。
    戻り値: (4,) = [centroid_hz, rolloff_hz, centroid_rel, rolloff_rel]
    """
    # 周波数軸
    freqs = librosa.fft_frequencies(sr=spec_cfg.sr, n_fft=spec_cfg.n_fft)

    # centroid / rolloff
    centroid = librosa.feature.spectral_centroid(
        S=S_power[:, None], sr=spec_cfg.sr, n_fft=spec_cfg.n_fft, freq=freqs
    )[0, 0]
    rolloff = librosa.feature.spectral_rolloff(
        S=S_power[:, None], sr=spec_cfg.sr, n_fft=spec_cfg.n_fft, freq=freqs,
        roll_percent=spec_cfg.rolloff_percent
    )[0, 0]

    # f0 相対
    denom = f0_hz if f0_hz > 0 else np.nan
    cen_rel = (centroid / denom) if f0_hz > 0 else 0.0
    rol_rel = (rolloff / denom) if f0_hz > 0 else 0.0

    return np.array([centroid, rolloff, cen_rel, rol_rel], dtype=np.float32)  # (4,)
