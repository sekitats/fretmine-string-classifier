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
    Computes the ratio of the first harmonic (f0) to the second harmonic (2*f0).
    """
    h1_h2_ratio = np.zeros_like(f0)
    
    for t, f in enumerate(f0):
        if f <= 0:
            continue
            
        h1_idx = np.argmin(np.abs(freqs - f))
        h2_idx = np.argmin(np.abs(freqs - 2 * f))
        
        if h2_idx >= len(freqs):
            h2_idx = len(freqs) - 1
            
        h1_power = S_power[h1_idx, t]
        h2_power = S_power[h2_idx, t]
        
        if h2_power > 1e-6:
            h1_h2_ratio[t] = h1_power / h2_power
            
    return h1_h2_ratio.astype(np.float32)

def compute_spectral_features(S_power: np.ndarray, *, sr: int, n_fft: int, hop_length: int, rolloff_percent: float) -> Tuple[np.ndarray, np.ndarray]:
    stft_freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    centroid = librosa.feature.spectral_centroid(S=S_power, sr=sr, n_fft=n_fft, hop_length=hop_length, freq=stft_freqs)[0]
    rolloff = librosa.feature.spectral_rolloff(S=S_power, sr=sr, n_fft=n_fft, hop_length=hop_length, freq=stft_freqs, roll_percent=rolloff_percent)[0]
    return centroid, rolloff
