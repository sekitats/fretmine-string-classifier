from __future__ import annotations
from typing import Tuple
import numpy as np
import librosa

def compute_f0(y: np.ndarray, sr: int, *, fmin: float, fmax: float, win_length: int, hop_length: int, center: bool) -> np.ndarray:
    f0, _, _ = librosa.pyin(
        y,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        frame_length=win_length,
        hop_length=hop_length,
        center=center,
        pad_mode="reflect"
    )
    return np.nan_to_num(f0, nan=0.0)

# def compute_f0_to_cent_distance(f0: np.ndarray, tuning: Tuple[int, ...]) -> np.ndarray:
#     """
#     Computes the minimum cent distance from f0 to each string's theoretical frequencies.
#     Args:
#         f0: fundamental frequency contour in Hz, shape (T,)
#         tuning: MIDI note numbers for open strings, e.g., (40, 45, 50, 55, 59, 64) for EADGBe
#     Returns:
#         cent_distances: minimum cent distance for each string, shape (T, 6)
#     """
#     f0 = f0[:, np.newaxis]
    
#     # theoretical frequencies for each fret
#     num_frets = 25  # 24 frets + open string
#     midi_notes = np.array(tuning, dtype=np.float32)[np.newaxis, :] + np.arange(num_frets)[:, np.newaxis]
#     freqs = librosa.midi_to_hz(midi_notes)  # (n_frets, n_strings)
    
#     # convert f0 to cents for comparison
#     f0_cents = 1200 * np.log2(f0 / librosa.note_to_hz("C0"))
#     freqs_cents = 1200 * np.log2(freqs / librosa.note_to_hz("C0"))

#     # find min distance
#     cent_diff = np.abs(f0_cents[:, :, np.newaxis] - freqs_cents[np.newaxis, :, :])
#     min_cent_diff = np.min(cent_diff, axis=1)  # (T, 6)
    
#     # handle unvoiced frames
#     min_cent_diff[f0[:, 0] <= 0] = 1200  # max possible cent diff
#     return min_cent_diff.astype(np.float32)
