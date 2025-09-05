from dataclasses import dataclass
import numpy as np

from .harmonic import HarmonicCfg, _peak_in_cent_window


def _clip(v: float, clip: float) -> float:
    if v > clip:
        return clip
    if v < -clip:
        return -clip
    return v


@dataclass
class HarmonicCompactCfg(HarmonicCfg):
    mode: str = "HARM3"
    clip: float = 4.0


def compute_harmonic_compact(
    mag_power: np.ndarray,
    f0_hz: float,
    sr: float,
    n_fft: int,
    cfg: HarmonicCompactCfg = HarmonicCompactCfg(),
) -> np.ndarray:
    mode = cfg.mode.upper()
    if mode == "HARM1":
        out = np.zeros(1, dtype=np.float32)
    elif mode == "HARM2":
        out = np.zeros(2, dtype=np.float32)
    elif mode == "HARM3":
        out = np.zeros(3, dtype=np.float32)
    else:
        raise ValueError(f"unknown mode: {cfg.mode}")

    if f0_hz <= 0:
        return out

    eps = cfg.eps
    H = np.zeros(6, dtype=np.float64)
    for k in range(1, 7):
        H[k - 1] = _peak_in_cent_window(
            mag_power, f0_hz * k, sr, n_fft, cfg.cent_win
        )

    # slope (OLS on log(Hk))
    xs, ys = [], []
    for k in range(1, 7):
        v = H[k - 1]
        if v > eps:
            xs.append(k)
            ys.append(np.log(v))
    if len(xs) >= 2:
        x = np.array(xs, dtype=np.float64)
        y = np.array(ys, dtype=np.float64)
        n = len(x)
        num = n * (x * y).sum() - x.sum() * y.sum()
        den = n * (x * x).sum() - (x.sum() ** 2) + eps
        slope = num / den
    else:
        slope = 0.0
    slope = _clip(slope, cfg.clip)

    # odd-even ratio in dB
    odd = H[0] + H[2] + H[4]
    even = H[1] + H[3] + H[5]
    odd_even_db = 10.0 * np.log10((odd + eps) / (even + eps))
    odd_even_db = _clip(odd_even_db, cfg.clip)

    # H1 vs H2 in dB
    h1_h2_db = 10.0 * np.log10((H[0] + eps) / (H[1] + eps))
    h1_h2_db = _clip(h1_h2_db, cfg.clip)

    out[0] = slope
    if out.size >= 2:
        out[1] = odd_even_db
    if out.size >= 3:
        out[2] = h1_h2_db
    return out
