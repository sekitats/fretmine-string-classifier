# from __future__ import annotations

# import json
# import pathlib
# from dataclasses import dataclass
# from typing import Dict, List, Tuple

# import librosa
# import numpy as np
# import soundfile as sf

# from .features import builder

# from . import f0 as f0_module, spectral, resample


# @dataclass(frozen=True)
# class FeatureConfig:
#     sample_rate: int
#     n_fft: int
#     hop_length: int
#     win_length: int
#     n_mels: int
#     fmin: float
#     fmax: float
#     power: float
#     top_db: float
#     center: bool
#     f0_fmin: float
#     f0_fmax: float
#     spectral_rolloff_percent: float
#     wound_strings: List[bool]

#     @staticmethod
#     def load(path: str | pathlib.Path) -> "FeatureConfig":
#         with open(path, "r") as fp:
#             cfg = json.load(fp)
#         if "center" not in cfg:
#             cfg["center"] = False
#         if "window_ms" in cfg:
#             del cfg["window_ms"]
#         if "normalize" in cfg:
#             del cfg["normalize"] # no longer used
#         return FeatureConfig(**cfg)


# def extract_features(
#     wav_path: str | pathlib.Path,
#     cfg_path: str | pathlib.Path = "config/feature_config.json",
#     tuning: Tuple[int, ...] = (40, 45, 50, 55, 59, 64),  # EADGBe standard
# ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
#     """
#     Extracts log-mel spectrogram and auxiliary features based on the specification.
#     """
#     cfg = FeatureConfig.load(cfg_path)
#     y, sr = sf.read(str(wav_path), always_2d=False)
#     y, sr = resample.ensure_mono_resampled(y, sr, cfg.sample_rate)

#     # 1. f0
#     f0 = f0_module.compute_f0(y, sr, fmin=cfg.f0_fmin, fmax=cfg.f0_fmax,
#                               win_length=cfg.win_length, hop_length=cfg.hop_length, center=cfg.center)

#     # 2. Spectrograms
#     S_power = spectral.compute_power_spectrogram(y, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
#                                                  win_length=cfg.win_length, center=cfg.center)
#     mel_db = spectral.compute_mel_spectrogram(S_power, sr=sr, n_mels=cfg.n_mels, fmin=cfg.fmin,
#                                               fmax=cfg.fmax, top_db=cfg.top_db)

#     # 3. Align feature lengths
#     T = mel_db.shape[1]
#     f0_series_hz = librosa.util.fix_length(f0, size=T)

#     # 4. Auxiliary features
#     stft_freqs = librosa.fft_frequencies(sr=sr, n_fft=cfg.n_fft)
#     h1_h2_ratio = spectral.compute_harmonic_ratio(S_power, f0, stft_freqs)
    
#     centroid, rolloff = spectral.compute_spectral_features(S_power, sr=sr, n_fft=cfg.n_fft,
#                                                           hop_length=cfg.hop_length,
#                                                           rolloff_percent=cfg.spectral_rolloff_percent)
#     centroid = librosa.util.fix_length(centroid, size=T)
#     rolloff = librosa.util.fix_length(rolloff, size=T)

#     f0_cent_dist = f0_module.compute_f0_to_cent_distance(f0, tuning=tuning)
#     wound_flags = np.tile(cfg.wound_strings, (T, 1)).astype(np.float32)

#     # additional spectral features
#     eq_bands = spectral.compute_eq_features(S_power, sr=sr, n_fft=cfg.n_fft).T  # (T, 5)

#     # RMS features
#     rms = librosa.feature.rms(S=S_power, frame_length=cfg.win_length, hop_length=cfg.hop_length)[0]
#     rms = librosa.util.fix_length(rms, size=T)
#     attack = np.gradient(rms)
#     attack = librosa.util.fix_length(attack, size=T)

#     # 5. Build aux array
#     aux_features = builder.build_aux_features(
#         h1_h2_ratio=h1_h2_ratio,
#         spectral_centroid=centroid,
#         spectral_rolloff=rolloff,
#         f0_cent_dist=f0_cent_dist,
#         wound_flags=wound_flags,
#         rms=rms,
#         attack=attack,
#         eq_bands=eq_bands,
#     )

#     return mel_db.astype(np.float32), aux_features, f0.astype(np.float32)


# if __name__ == "__main__":
#     import argparse
#     import matplotlib.pyplot as plt

#     parser = argparse.ArgumentParser(description="Extract log-mel and auxiliary features")
#     parser.add_argument("wav", type=str, help="Path to wav file")
#     parser.add_argument("--cfg", type=str, default="config/feature_config.json")
#     parser.add_argument("--save_npz", type=str, default="")
#     parser.add_argument("--show", action="store_true", help="Plot mel and features")
#     args = parser.parse_args()

#     mel_db, aux_features, f0 = extract_features(args.wav, args.cfg)

#     print("mel_db:", mel_db.shape, mel_db.dtype)
#     print("aux:", aux_features.shape, aux_features.dtype)
#     print("f0:", f0.shape, f0.dtype)

#     if args.save_npz:
#         out = pathlib.Path(args.save_npz)
#         out.parent.mkdir(parents=True, exist_ok=True)
#         np.savez_compressed(out, mel_db=mel_db, aux=aux_features, f0=f0)
#         print(f"saved -> {out}")

#     if args.show:
#         T = mel_db.shape[1]
#         fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

#         im = axes[0].imshow(mel_db, aspect="auto", origin="lower", interpolation="none")
#         axes[0].set_ylabel("mel")
#         plt.colorbar(im, ax=axes[0])

#         axes[1].plot(f0, label="f0", alpha=0.8)
#         axes[1].set_ylabel("f0 (Hz)")
#         axes[1].legend()

#         axes[2].plot(aux_features[:, 0], label="H1/H2", alpha=0.8)
#         axes[2].plot(aux_features[:, 1], label="Centroid", alpha=0.8)
#         axes[2].plot(aux_features[:, 2], label="Rolloff", alpha=0.8)
#         axes[2].set_ylabel("Spectral Features")
#         axes[2].legend()

#         axes[3].imshow(aux_features[:, 3:9].T, aspect="auto", origin="lower", interpolation="none")
#         axes[3].set_ylabel("Cent dist")
#         axes[3].set_xlabel("frames")

#         plt.tight_layout()
#         plt.show()
