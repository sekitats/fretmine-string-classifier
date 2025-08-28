from __future__ import annotations

import argparse
import pathlib
import json

import numpy as np
import torch

from .model import StringCNN, ModelConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="outputs/ckpt.pt")
    ap.add_argument("--out", type=str, default="outputs/string_cls.onnx")
    ap.add_argument("--use_aux", action="store_true")
    args = ap.parse_args()

    state = torch.load(args.ckpt, map_location="cpu")
    model = StringCNN(ModelConfig(), use_aux=args.use_aux)
    model.load_state_dict(state["model_state"])
    model.eval()

    B = 1
    C = 1
    M = 64
    T = 80  # ダミー長
    mel = torch.randn(B, C, M, T)
    aux = torch.randn(B, model.cfg.aux_dim, T) if args.use_aux else None

    input_names = ["mel"]
    dynamic_axes = {"mel": {0: "B", 3: "T"}}
    inputs = (mel,)
    if args.use_aux:
        input_names.append("aux")
        dynamic_axes["aux"] = {0: "B", 2: "T"}
        inputs = (mel, aux)

    torch.onnx.export(
        model,
        inputs,
        args.out,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
    )

    # feature_config.json を同ディレクトリにコピー
    out_path = pathlib.Path(args.out)
    cfg_src = pathlib.Path("config/feature_config.json")
    cfg_dst = out_path.parent / "feature_config.json"
    cfg_dst.write_text(cfg_src.read_text())
    print(f"Exported ONNX -> {args.out}\nCopied feature_config.json -> {cfg_dst}")


if __name__ == "__main__":
    main()


