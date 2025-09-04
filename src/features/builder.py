from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np

from .config import EqConfig
from .harmonic import compute_harmonic16
from .spectral import (
    SpectralConfig,
    build_spectral4,
)
from .smoothing import SmoothConfig, smooth_series
from .f0_distance import f0_distance6_series
from .eq import eq5_dispatch
from .wound import wound_flags_series


# ---- 例: 全体の設定（抜粋） ----
# @dataclass(frozen=True)
# class AuxConfig:
#     smooth: str = "median3"     # "median3" | "ema"
#     ema_alpha: float = 0.6
#     rolloff_percent: float = 0.85
#     use_zscore: bool = True
#     clarity_threshold: float = 0.7

# 必要なら z-score 統計
@dataclass
class ZScoreStats:
    mean: np.ndarray   # shape = (36,)
    std:  np.ndarray   # shape = (36,)

def build_aux_features(
    mag_power: np.ndarray,   # (K,)
    f0_hz: float,            # <=0 → 未検出
    f0_series_hz: np.ndarray, # (T,)
    voiced_seq: np.ndarray, # (T,) 
    rms_val: float,          # 単一フレームのRMS
    attack_val: float,       # 単一フレームのAttack
    wound_6to1: np.ndarray,  # (6,) float32 {0.0,1.0}
    *,
    sr: int,
    n_fft: int,
    eq5_t: np.ndarray,   # (5,)
    f0dist6_t: np.ndarray,   # (6,)
    rolloff_percent: float = 0.85,  
) -> np.ndarray:
    """
    1フレームから36次元Aux特徴を組み立てる。
    順序: [RMS(1), Attack(1), Harmonic16, Spectral4, F0Dist6, Wound6, EQ5]
    """
    # --- 基本 ---
    rms = np.array([rms_val], dtype=np.float32)
    attack = np.array([attack_val], dtype=np.float32)

    spec_cfg = SpectralConfig(sr=sr, n_fft=n_fft, rolloff_percent=rolloff_percent)
    smooth_cfg = SmoothConfig()

    # --- 2) Harmonic16（f0基準） ---
    harm16 = compute_harmonic16(mag_power, f0_hz, sr, n_fft) # (16,)
    
    # --- 3) Spectral4（centroid/rolloff + 相対版）---
    spec4 = build_spectral4(S_power=mag_power, f0_hz=f0_hz,
                                spec_cfg=spec_cfg, smooth_cfg=smooth_cfg) # (4,)


     # --- 5) Wound6（フレームにタイル） ---
    # wound6 = wound_flags_series(T, wound_6to1) # (6,T)

    # T = spec4.shape[1]  # フレーム数を基準にする

    # # harm16 を (16, T) に揃える
    # if harm16.ndim == 1:  # (16,)
    #     harm16 = harm16[:, None] # (16,1)
    #     harm16 = np.broadcast_to(harm16, (16, T))
    # elif harm16.shape[1] != T:
    #     raise ValueError("harm16 のフレーム数が T と一致しません")

    # # f0dist6 を (6, T) に揃える
    # if f0dist6.shape[0] == T and f0dist6.shape[1] == 6:  # (T,6)
    #     f0dist6 = f0dist6.T  # 転置 → (6, T)

    # --- 7) 連結（39,T） ---
    feats = np.concatenate([
        rms, attack,
        harm16.astype(np.float32),   # (16,)
        spec4.astype(np.float32),    # (4,)
        f0dist6_t.astype(np.float32),  # (6,)
        wound_6to1.astype(np.float32),   # (6,)
        eq5_t.astype(np.float32),      # (5,)
    ], axis=0).astype(np.float32)    # → (39,)

    # --- 8) 平滑化（median3 or EMA）---
    feats = smooth_series(feats, cfg=smooth_cfg)

    return feats
