from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import librosa


def main() -> None:
    ap = argparse.ArgumentParser(description="Dump librosa mel filterbank to JSON")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--n_fft", type=int, default=1024)
    ap.add_argument("--n_mels", type=int, default=64)
    ap.add_argument("--fmin", type=float, default=60.0)
    ap.add_argument("--fmax", type=float, default=2000.0)
    ap.add_argument("--norm", type=str, default="slaney", choices=["slaney", "None", "none", "1"])  # 互換性
    ap.add_argument("--htk", action="store_true", help="Use HTK mel scale (default False)")
    ap.add_argument("--out", type=str, default="outputs/mel_filterbank.json")
    args = ap.parse_args()

    # librosaの引数に合わせて正規化指定を解決
    norm_arg: str | None
    if args.norm in {"slaney", "1"}:
        norm_arg = "slaney"
    elif args.norm.lower() in {"none"}:
        norm_arg = None
    else:
        norm_arg = "slaney"

    fb = librosa.filters.mel(
        sr=args.sr,
        n_fft=args.n_fft,
        n_mels=args.n_mels,
        fmin=args.fmin,
        fmax=args.fmax,
        htk=bool(args.htk),
        norm=norm_arg,
    )  # shape: (n_mels, 1 + n_fft//2)

    out = {
        "sr": int(args.sr),
        "n_fft": int(args.n_fft),
        "n_mels": int(args.n_mels),
        "fmin": float(args.fmin),
        "fmax": float(args.fmax),
        "norm": (norm_arg if norm_arg is not None else None),
        "htk": bool(args.htk),
        "shape": [int(x) for x in fb.shape],
        # Doubleにしても良いが、サイズ節約のためfloat32へ
        "bank": np.asarray(fb, dtype=np.float32).tolist(),
    }

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False))
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()


