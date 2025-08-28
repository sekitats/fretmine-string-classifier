from __future__ import annotations
from typing import Tuple
import numpy as np
import librosa

def compute_power_spectrogram(y: np.ndarray, *, n_fft: int, hop_length: int, win_length: int, center: bool) -> np.ndarray:
    S = np.abs(librosa.stft(
        y=y, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
        center=center, window="hann", pad_mode="reflect",
    ))**2
    return S

def compute_mel_spectrogram(S_power: np.ndarray, *, sr: int, n_mels: int, fmin: float, fmax: float, top_db: float) -> np.ndarray:
    mel_spec = librosa.feature.melspectrogram(
        S=S_power, sr=sr, n_mels=n_mels, fmin=fmin, fmax=min(fmax, sr // 2 - 1), power=1.0,
    )
    return librosa.power_to_db(mel_spec, ref=np.max, top_db=top_db)

def compute_harmonic_ratio(S_power: np.ndarray, f0: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """
    Computes the ratio of the first harmonic (f0) to the second harmonic (2*f0)
    by finding the peak power in a small window (+-50 cents) around the harmonic frequencies.
    """
    h1_h2_ratio = np.zeros_like(f0)
    # 50 cents is a ratio of 2**(50/1200)
    cent_ratio = 2**(50 / 1200)

    for t, f in enumerate(f0):
        if f <= 0:
            continue

        # H1 window peak search
        f1_min, f1_max = f / cent_ratio, f * cent_ratio
        h1_indices = np.where((freqs >= f1_min) & (freqs <= f1_max))[0]
        h1_power = np.max(S_power[h1_indices, t]) if h1_indices.size > 0 else 0.0

        # H2 window peak search
        f2_min, f2_max = (2 * f) / cent_ratio, (2 * f) * cent_ratio
        h2_indices = np.where((freqs >= f2_min) & (freqs <= f2_max))[0]
        h2_power = np.max(S_power[h2_indices, t]) if h2_indices.size > 0 else 0.0

        if h2_power > 1e-6:
            h1_h2_ratio[t] = h1_power / h2_power

    return h1_h2_ratio.astype(np.float32)


def compute_spectral_features(S_power: np.ndarray, *, sr: int, n_fft: int, hop_length: int, rolloff_percent: float) -> Tuple[np.ndarray, np.ndarray]:
    stft_freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    centroid = librosa.feature.spectral_centroid(S=S_power, sr=sr, n_fft=n_fft, hop_length=hop_length, freq=stft_freqs)[0]
    rolloff = librosa.feature.spectral_rolloff(S=S_power, sr=sr, n_fft=n_fft, hop_length=hop_length, freq=stft_freqs, roll_percent=rolloff_percent)[0]
    return centroid, rolloff


def compute_eq_features(S_power: np.ndarray, *, sr: int, n_fft: int) -> np.ndarray:
    """
    Computes 5-band EQ features based on spec_aux20.md.
    Returns array of shape (5, T)
    """
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Freq bands from user request
    bands = {
        "low": (60, 200),
        "low-mid": (200, 400),
        "mid": (400, 800),
        "high-mid": (800, 2000),
        "high": (2000, 6000),
    }

    T = S_power.shape[1]
    eq_features = np.zeros((len(bands), T), dtype=np.float32)

    band_indices = {
        name: np.where((freqs >= fmin) & (freqs < fmax))[0]
        for name, (fmin, fmax) in bands.items()
    }

    total_energy = np.sum(S_power, axis=0)
    total_energy[total_energy < 1e-9] = 1e-9  # avoid division by zero

    for i, name in enumerate(bands.keys()):
        band_energy = np.sum(S_power[band_indices[name], :], axis=0)
        eq_features[i, :] = band_energy / total_energy

    return eq_features
