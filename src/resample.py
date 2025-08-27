from __future__ import annotations

from typing import Tuple

import librosa
import numpy as np


def ensure_mono_resampled(y: np.ndarray, sr: int, target_sr: int) -> Tuple[np.ndarray, int]:
    if y.ndim == 2:
        y = np.mean(y, axis=1)
    if sr != target_sr:
        y = librosa.resample(y=y, orig_sr=sr, target_sr=target_sr, res_type="soxr_hq")
        sr = target_sr
    return y.astype(np.float32, copy=False), sr
