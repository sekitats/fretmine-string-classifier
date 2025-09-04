# features/f0_distance.py
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from typing import Iterable

STD_TUNING_MIDI_6TO1 = (40, 45, 50, 55, 59, 64)  # E2 A2 D3 G3 B3 E4

@dataclass(frozen=True)
class F0DistanceConfig:
    tuning_midi: tuple[int, ...] = STD_TUNING_MIDI_6TO1
    num_frets: int = 25  # 0..24
    # 出力は6→1順／0–1スケール固定仕様

def _midi_to_hz(m: np.ndarray) -> np.ndarray:
    return 440.0 * np.power(2.0, (m - 69.0) / 12.0)

# 推論で使う
def f0_distance6_single(f0_hz: float, cfg: F0DistanceConfig = F0DistanceConfig()) -> np.ndarray:
    """単一f0（Hz）→ 6次元(6→1) 0–1スケール float32"""
    if (not np.isfinite(f0_hz)) or (f0_hz <= 0.0):
        return np.ones(6, dtype=np.float32)

    tuning = np.asarray(cfg.tuning_midi, dtype=np.float64)  # (6,)
    f_open = _midi_to_hz(tuning)                            # (6,)
    cents_from_open = 1200.0 * np.log2(f0_hz / f_open)     # (6,)

    nearest_fret = np.rint(cents_from_open / 100.0)        # round
    nearest_fret = np.clip(nearest_fret, 0, cfg.num_frets - 1)
    target_cents = nearest_fret * 100.0
    diff_cents = np.abs(cents_from_open - target_cents)    # (6,)

    diff_norm = (diff_cents / 1200.0).astype(np.float32)
    return diff_norm  # 6→1

def f0_distance6_series(f0_series_hz: Iterable[float], cfg: F0DistanceConfig = F0DistanceConfig()) -> np.ndarray:
    """系列f0（T,）→ (T,6) 0–1スケール float32"""
    f0 = np.asarray(list(f0_series_hz), dtype=np.float64)  # (T,)
    T = f0.shape[0]
    out = np.ones((T, 6), dtype=np.float32)

    valid = np.isfinite(f0) & (f0 > 0.0)
    if not np.any(valid):
        return out

    tuning = np.asarray(cfg.tuning_midi, dtype=np.float64)   # (6,)
    f_open = _midi_to_hz(tuning)[np.newaxis, :]               # (1,6)
    cents_from_open = 1200.0 * np.log2(f0[valid, np.newaxis] / f_open)  # (V,6)

    nearest_fret = np.rint(cents_from_open / 100.0)
    nearest_fret = np.clip(nearest_fret, 0, cfg.num_frets - 1)
    target_cents = nearest_fret * 100.0
    diff_cents = np.abs(cents_from_open - target_cents)       # (V,6)

    out[valid, :] = (diff_cents / 1200.0).astype(np.float32)
    return out
