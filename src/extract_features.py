# import json
# import numpy as np
# import librosa
# import sys

# # 使い方: python extract_features.py test.wav feature_config.json outdir

# wav_path, cfg_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]

# # 1) config 読み込み
# import json as js
# with open(cfg_path, "r") as f:
#     cfg = js.load(f)

# sr = cfg["sample_rate"]
# n_fft = cfg["n_fft"]
# hop_length = cfg["hop_length"]
# win_length = cfg.get("win_length", n_fft)
# window = cfg.get("window", "hann")
# power = cfg.get("power")
# n_mels = cfg["n_mels"]
# fmin = cfg.get("fmin")
# fmax = cfg.get("fmax")

# # 2) wav 読み込み
# y, _ = librosa.load(wav_path, sr=sr, mono=True)

# # 3) STFT
# S = librosa.stft(
#     y,
#     n_fft=n_fft,
#     hop_length=hop_length,
#     win_length=win_length,
#     window=window,
#     center=False,
#     pad_mode="reflect",
# )
# mag = np.abs(S) ** power  # power=2 → |X|^2

# # 4) mel フィルタバンク
# mel_basis = librosa.filters.mel(
#     sr=sr,
#     n_fft=n_fft,
#     n_mels=n_mels,
#     fmin=fmin,
#     fmax=fmax,
#     norm="slaney",
#     htk=False,
# )
# mel = np.dot(mel_basis, mag)

# # 5) dB 変換
# mel_db = librosa.power_to_db(mel, ref=1.0, amin=1e-10, top_db=None)

# # 6) JSON 書き出し
# def save_json(path, arr):
#     data = arr.tolist()
#     with open(path, "w") as f:
#         json.dump({"shape": list(arr.shape), "data": data}, f)

# import os
# os.makedirs(out_dir, exist_ok=True)
# save_json(os.path.join(out_dir, "mag_power.json"), mag.astype(np.float32))
# save_json(os.path.join(out_dir, "mel_db.json"), mel_db.astype(np.float32))

# frames = librosa.util.frame(y, frame_length=n_fft, hop_length=hop_length).shape[1]
# print("Frame count:", frames)

# print("Saved:", out_dir)
