# features/smoothing.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional
import numpy as np

SmoothMode = Literal["median3", "ema"]

@dataclass
class SmoothConfig:
    mode: SmoothMode = "median3"
    ema_alpha: float = 0.6
    median_window: int = 3  # 奇数を推奨

EPS = 1e-12

# -------- オフライン（一括）フィルタ --------

def median_filter_1d(x: np.ndarray, window: int = 3) -> np.ndarray:
    """
    中央値フィルタ（1D）。端は左右を複製してパディング。
    """
    if window <= 1:
        return x.astype(np.float32, copy=True)
    if window % 2 == 0:
        window += 1  # 偶数なら+1して奇数に

    x = x.astype(np.float32, copy=False)
    pad = window // 2
    xp = np.pad(x, (pad, pad), mode="edge")

    # sliding_window_view があれば高速に
    try:
        from numpy.lib.stride_tricks import sliding_window_view
        sw = sliding_window_view(xp, window_shape=window)
        med = np.median(sw, axis=-1)
        return med.astype(np.float32, copy=False)
    except Exception:
        # フォールバック：単純ループ
        out = np.empty_like(x, dtype=np.float32)
        for i in range(len(x)):
            seg = xp[i:i + window]
            out[i] = float(np.median(seg))
        return out

def ema_1d(x: np.ndarray, alpha: float = 0.6, init: Literal["first","zero"] = "first") -> np.ndarray:
    """
    指数移動平均（1D）。
    init="first": 初期EMAに x[0] を使用（推奨）
    init="zero" : 初期EMAを0で開始
    """
    x = x.astype(np.float32, copy=False)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    out = np.empty_like(x, dtype=np.float32)
    if x.size == 0:
        return out

    ema = x[0] if init == "first" else 0.0
    for i in range(x.size):
        xi = x[i]
        ema = alpha * xi + (1.0 - alpha) * ema
        out[i] = ema
    return out

def smooth_series(x: np.ndarray, cfg: Optional[SmoothConfig] = None) -> np.ndarray:
    """
    cfgに応じて median3 or EMA を適用（オフライン）。
    """
    if cfg is None:
        cfg = SmoothConfig()
    if cfg.mode == "median3":
        return median_filter_1d(x, window=max(1, cfg.median_window))
    elif cfg.mode == "ema":
        return ema_1d(x, alpha=cfg.ema_alpha)
    else:
        raise ValueError(f"Unknown smoothing mode: {cfg.mode}")

# -------- ストリーミング用（逐次更新） --------

class StreamingSmoother:
    """
    逐次処理で使う平滑化ユーティリティ。
    - mode="median3": 直近 window サンプルの中央値
    - mode="ema"    : EMA(α)
    """
    def __init__(self, mode: SmoothMode = "median3", ema_alpha: float = 0.6, median_window: int = 3):
        if median_window % 2 == 0:
            median_window += 1
        self.mode = mode
        self.alpha = float(np.clip(ema_alpha, 0.0, 1.0))
        self.win = max(1, median_window)
        self._buf: list[float] = []
        self._ema: float = 0.0
        self._ema_init = False

    def reset(self) -> None:
        self._buf.clear()
        self._ema = 0.0
        self._ema_init = False

    def update(self, x: float) -> float:
        if self.mode == "ema":
            if not self._ema_init:
                self._ema = x
                self._ema_init = True
            else:
                self._ema = self.alpha * x + (1.0 - self.alpha) * self._ema
            return float(self._ema)

        # median3
        self._buf.append(float(x))
        if len(self._buf) > self.win:
            self._buf.pop(0)
        # 中央値
        arr = np.asarray(self._buf, dtype=np.float32)
        return float(np.median(arr))

# -------- 使い方メモ --------
# オフライン:
#   y = smooth_series(centroid_hz, SmoothConfig(mode="median3", median_window=3))
#   y = smooth_series(rolloff_hz,  SmoothConfig(mode="ema", ema_alpha=0.6))
#
# ストリーミング:
#   s_c = StreamingSmoother(mode="ema", ema_alpha=0.6)
#   s_r = StreamingSmoother(mode="median3", median_window=3)
#   y_c = s_c.update(curr_centroid_hz)
#   y_r = s_r.update(curr_rolloff_hz)
