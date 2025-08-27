from __future__ import annotations
import numpy as np

def build_aux_features(
    h1_h2_ratio: np.ndarray,
    spectral_centroid: np.ndarray,
    spectral_rolloff: np.ndarray,
    f0_cent_dist: np.ndarray,
    wound_flags: np.ndarray,
) -> np.ndarray:
    aux = np.concatenate([
        h1_h2_ratio[:, np.newaxis],
        spectral_centroid[:, np.newaxis],
        spectral_rolloff[:, np.newaxis],
        f0_cent_dist,
        wound_flags,
    ], axis=1)
    return aux.astype(np.float32)
