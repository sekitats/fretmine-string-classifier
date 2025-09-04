# --- harmonic core (Py) ---
from dataclasses import dataclass
import numpy as np

def _cent_ratio(c: float) -> float:
    return 2.0 ** (c / 1200.0)

def _peak_in_cent_window(mag_power: np.ndarray, freq: float, sr: float, n_fft: int, cent_win: float) -> float:
    if freq <= 0:
        return 0.0
    r = _cent_ratio(cent_win)
    fmin, fmax = freq / r, freq * r
    bin_min = int(np.ceil(fmin * n_fft / sr))
    bin_max = int(np.floor(fmax * n_fft / sr))
    bin_min = max(0, bin_min)
    bin_max = min(len(mag_power) - 1, bin_max)
    if bin_min > bin_max:
        return 0.0
    return float(np.max(mag_power[bin_min:bin_max+1]))

@dataclass
class HarmonicCfg:
    N: int = 6
    cent_win: float = 50.0
    eps: float = 1e-6

def compute_harmonic16(
    mag_power: np.ndarray,  # (K,), power spectrum
    f0_hz: float,
    sr: float,
    n_fft: int,
    cfg: HarmonicCfg = HarmonicCfg()
) -> np.ndarray:
    out = np.zeros(16, dtype=np.float32)
    if f0_hz <= 0:
        return out

    N, eps = cfg.N, cfg.eps
    H = np.zeros(N, dtype=np.float64)

    # 1) H1..HN
    for k in range(1, N + 1):
        H[k-1] = _peak_in_cent_window(mag_power, f0_hz * k, sr, n_fft, cfg.cent_win)
        out[k-1] = H[k-1]

    # 2) Hnorm
    s = H.sum()
    if s > eps:
        out[6:12] = (H / (s + eps)).astype(np.float32)

    H1, H2, H3, H4, H5, H6 = (H.tolist() + [0, 0, 0, 0, 0, 0])[:6]

    # 3) ratios
    h1_h2 = (H1 / (H2 + eps)) if H2 > eps else 0.0
    h12_h34 = ((H1 + H2) / (H3 + H4 + eps)) if (H3 + H4) > eps else 0.0
    odd_even = ((H1 + H3 + H5) / (H2 + H4 + H6 + eps)) if (H2 + H4 + H6) > eps else 0.0

    out[12] = np.float32(h1_h2)
    out[13] = np.float32(h12_h34)
    out[14] = np.float32(odd_even)

    # 4) slope (OLS on log(Hk))
    xs, ys = [], []
    for k in range(1, N + 1):
        v = H[k-1]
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
    out[15] = np.float32(slope)

    return out
