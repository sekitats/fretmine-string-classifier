from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .harmonic_compact import HarmonicCompactCfg, compute_harmonic_compact
from .spectral import SpectralConfig, build_spectral4
from .smoothing import SmoothConfig, smooth_series
from .config import AuxConfig


# 必要なら z-score 統計
@dataclass
class ZScoreStats:
    mean: np.ndarray  # shape = (26,), (25,) or (24,)
    std: np.ndarray  # shape = (26,), (25,) or (24,)


def build_aux_features(
    mag_power: np.ndarray,  # (K,)
    f0_hz: float,  # <=0 → 未検出
    f0_series_hz: np.ndarray,  # (T,)
    voiced_seq: np.ndarray,  # (T,)
    rms_val: float,  # 単一フレームのRMS
    attack_val: float,  # 単一フレームのAttack
    wound_6to1: np.ndarray,  # (6,) float32 {0.0,1.0}
    *,
    sr: int,
    n_fft: int,
    eq5_t: np.ndarray,  # (5,)
    f0dist6_t: np.ndarray,  # (6,)
    cfg: AuxConfig = AuxConfig(),
) -> np.ndarray:
    """組み立て済みAux特徴を返す。

    Harmonicモードや平滑化などは ``cfg`` で制御する。
    順序: [RMS(1), Attack(1), Harmonic(1-3), Spectral4, F0Dist6, Wound6, EQ5]
    """
    # 基本
    rms = np.array([rms_val], dtype=np.float32)
    attack = np.array([attack_val], dtype=np.float32)

    spec_cfg = SpectralConfig(
        sr=sr, n_fft=n_fft, rolloff_percent=cfg.rolloff_percent
    )
    smooth_cfg = SmoothConfig(mode=cfg.smooth, ema_alpha=cfg.ema_alpha)

    # Harmonic (compact)
    harm_cfg = HarmonicCompactCfg(mode=cfg.harmonic_mode.upper())
    harm = compute_harmonic_compact(mag_power, f0_hz, sr, n_fft, cfg=harm_cfg)

    # Spectral4（centroid/rolloff + 相対版）
    spec4 = build_spectral4(
        S_power=mag_power,
        f0_hz=f0_hz,
        spec_cfg=spec_cfg,
        smooth_cfg=smooth_cfg,
    )

    # 連結（26/25/24,）
    feats = np.concatenate(
        [
            rms,
            attack,
            harm.astype(np.float32),  # (1/2/3,)
            spec4.astype(np.float32),  # (4,)
            f0dist6_t.astype(np.float32),  # (6,)
            wound_6to1.astype(np.float32),  # (6,)
            eq5_t.astype(np.float32),  # (5,)
        ],
        axis=0,
    ).astype(np.float32)

    # 平滑化（median3 or EMA）
    feats = smooth_series(feats, cfg=smooth_cfg)

    return feats
