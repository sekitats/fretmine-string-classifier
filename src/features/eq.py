from __future__ import annotations
import numpy as np
from typing import Optional, Sequence, Tuple

EPS_DEFAULT = 1e-6
HARMONIC_BANDS = (
    (0.9, 1.1),
    (1.9, 2.1),
    (2.9, 3.1),
    (3.8, 5.2),
    (5.3, 8.0),
)
FALLBACK_BANDS_HZ: Tuple[Tuple[float, float], ...] = (
    (60, 180),
    (180, 350),
    (350, 700),
    (700, 1500),
    (1500, 6000),
)

def _band_mean_power(
    S_power_col: np.ndarray, fmin: float, fmax: float, bin_hz: float
) -> float:
    imin = int(np.ceil(fmin / bin_hz))
    imax = int(np.floor(fmax / bin_hz))
    if imax < imin:
        return 0.0
    imin = max(0, imin)
    imax = min(len(S_power_col) - 1, imax)
    if imax < imin:
        return 0.0
    # 平均（bins数で割る）
    return float(S_power_col[imin:imax+1].mean())

def eq5_f0_locked_one(
    S_power_col: np.ndarray,
    f0_hz: float,
    *,
    sr: int,
    n_fft: int,
    eps: float = EPS_DEFAULT
) -> np.ndarray:
    """1フレーム（K,）→(5,)"""
    if not np.isfinite(f0_hz) or f0_hz <= 0:
        raise ValueError("invalid f0_hz for f0-locked EQ")
    bin_hz = sr / float(n_fft)
    logs = np.empty(5, dtype=np.float32)
    for i, (a, b) in enumerate(HARMONIC_BANDS):
        fmin, fmax = a * f0_hz, b * f0_hz
        mean_p = _band_mean_power(S_power_col, fmin, fmax, bin_hz)
        logs[i] = np.log(mean_p + eps)
    s = float(logs.sum())
    if s <= 0.0:
        return np.zeros(5, dtype=np.float32)
    return (logs / s).astype(np.float32)

def eq5_fixed_one(
    S_power_col: np.ndarray,
    *,
    sr: int,
    n_fft: int,
    bands_hz: Sequence[tuple[float,float]] = ((60,180),(180,350),(350,700),(700,1500),(1500,6000)),
    eps: float = EPS_DEFAULT
) -> np.ndarray:
    """1フレーム（K,）→(5,)"""
    bin_hz = sr / float(n_fft)
    logs = np.empty(5, dtype=np.float32)
    for i, (fmin, fmax) in enumerate(bands_hz):
        mean_p = _band_mean_power(S_power_col, fmin, fmax, bin_hz)
        logs[i] = np.log(mean_p + eps)
    s = float(logs.sum())
    if s <= 0.0:
        return np.zeros(5, dtype=np.float32)
    return (logs / s).astype(np.float32)

def eq5_dispatch_one(
    S_power_col: np.ndarray,
    f0_hz: float,
    clarity: Optional[float],
    *,
    sr: int,
    n_fft: int,
    clarity_threshold: float = 0.7,
    eps: float = EPS_DEFAULT,
    fallback_edges_hz: Sequence[tuple[float,float]] = ((60,180),(180,350),(350,700),(700,1500),(1500,6000)),
) -> np.ndarray:
    """f0ロック or 固定帯域 fallback を自動選択（1フレーム）"""
    use_locked = (f0_hz > 0) and (clarity is None or clarity >= clarity_threshold)
    if use_locked:
        return eq5_f0_locked_one(S_power_col, f0_hz, sr=sr, n_fft=n_fft, eps=eps)
    return eq5_fixed_one(S_power_col, sr=sr, n_fft=n_fft, bands_hz=fallback_edges_hz, eps=eps)

def _safe_norm_cols(logs: np.ndarray, eps: float) -> np.ndarray:
    """logs: (5, T) -> 各列で和を取って割る（極小はゼロ列）。"""
    s = logs.sum(axis=0)  # (T,)
    out = np.zeros_like(logs, dtype=np.float32)
    mask = s > 0.0
    out[:, mask] = (logs[:, mask] / s[mask])
    return out.astype(np.float32)

def eq5_fixed(
    S_power: np.ndarray, *, sr: int, n_fft: int,
    bands_hz: Sequence[Tuple[float, float]] = FALLBACK_BANDS_HZ,
    eps: float = EPS_DEFAULT,
) -> np.ndarray:
    """
    固定帯域版（系列）: S_power(K,T) -> (5,T)
    """
    K, T = S_power.shape
    bin_hz = sr / float(n_fft)

    # 周波数binインデックスをベクトル化で前計算
    logs = np.zeros((5, T), dtype=np.float32)
    for i, (fmin, fmax) in enumerate(bands_hz):
        imin = int(np.ceil(fmin / bin_hz))
        imax = int(np.floor(fmax / bin_hz))
        imin = max(0, imin); imax = min(K - 1, imax)
        if imax >= imin:
            band = S_power[imin:imax + 1, :]  # (B,T)
            mean_power = band.mean(axis=0)    # (T,)
        else:
            mean_power = np.zeros(T, dtype=np.float32)
        logs[i, :] = np.log(mean_power + eps).astype(np.float32)

    return _safe_norm_cols(logs, eps)

def eq5_f0_locked(
    S_power: np.ndarray, f0_hz_seq: np.ndarray, *,
    sr: int, n_fft: int, eps: float = EPS_DEFAULT,
) -> np.ndarray:
    """
    f0ロック版（系列）: S_power(K,T), f0(T) -> (5,T)
    ※ f0<=0 の列はここでは 0 列のまま（dispatch側でfallback推奨）
    """
    K, T = S_power.shape
    bin_hz = sr / float(n_fft)
    out = np.zeros((5, T), dtype=np.float32)

    for t in range(T):
        f0 = float(f0_hz_seq[t])
        if not np.isfinite(f0) or f0 <= 0:
            continue  # 0列（後でfallbackに差し替える想定）
        logs_t = np.empty(5, dtype=np.float32)
        for i, (a, b) in enumerate(HARMONIC_BANDS):
            fmin, fmax = a * f0, b * f0
            imin = int(np.ceil(fmin / bin_hz))
            imax = int(np.floor(fmax / bin_hz))
            imin = max(0, imin); imax = min(K - 1, imax)
            if imax >= imin:
                mean_p = float(S_power[imin:imax + 1, t].mean())
            else:
                mean_p = 0.0
            logs_t[i] = np.log(mean_p + eps)
        s = float(logs_t.sum())
        if s > 0.0:
            out[:, t] = logs_t / s  # 正規化
        # s<=0 は 0列のまま
    return out

def eq5_dispatch(
    S_power: np.ndarray,
    f0_series_hz: np.ndarray,
    voiced_seq: Optional[np.ndarray],
    *,
    sr: int,
    n_fft: int,
    bands_hz: Sequence[Tuple[float, float]] = FALLBACK_BANDS_HZ,
    eps: float = EPS_DEFAULT,
) -> np.ndarray:
    """
    f0ロック or 固定帯域 fallback を列ごとに選択して (5,T) を返す。
    """
    K, T = S_power.shape
    # 先に固定帯域の結果を全列分作っておく（f0無効列に使う）
    fixed = eq5_fixed(S_power, sr=sr, n_fft=n_fft, bands_hz=bands_hz, eps=eps)  # (5,T)

    # f0有効列のみロック版で上書き
    voiced = (np.asarray(voiced_seq, dtype=bool)
          if voiced_seq is not None else (f0_series_hz > 0.0))
    valid = (f0_series_hz > 0.0) & voiced

    # 固定帯域EQ（常に全フレーム分を先に計算）
    fixed = eq5_fixed(S_power, sr=sr, n_fft=n_fft, bands_hz=bands_hz, eps=eps)  # (5,T)

    # f0ロックEQ（必要な列が一つでもあればまとめて計算）
    if np.any(valid):
        locked = eq5_f0_locked(S_power, f0_series_hz, sr=sr, n_fft=n_fft, eps=eps)  # (5,T)
        out = fixed.astype(np.float32, copy=True)
        out[:, valid] = locked[:, valid]
        return out
    else:
        return fixed.astype(np.float32)
