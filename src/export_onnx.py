from __future__ import annotations

import argparse
import pathlib
import json
from typing import Dict, Any, Optional

import numpy as np
import torch

# あなたのパッケージ構成に合わせて import
from .model import StringCNN, ModelConfig
from .dataset import DatasetConfig


def _load_ckpt(ckpt_path: pathlib.Path) -> Dict[str, Any]:
    if ckpt_path.exists():
        return torch.load(ckpt_path, map_location="cpu")
    legacy = ckpt_path.parent / "ckpt.pt"
    if legacy.exists():
        return torch.load(legacy, map_location="cpu")
    raise FileNotFoundError(f"checkpoint not found: {ckpt_path} (and legacy ckpt.pt)")


def _infer_shapes_from_npz(npz_path: pathlib.Path, use_aux: bool) -> tuple[int, Optional[int], int]:
    with np.load(npz_path) as d:
        mel = d["mel_db"]
        if mel.ndim != 2:
            raise ValueError(f"mel_db must be 2D (M,T). got {mel.shape}")
        M, T = int(mel.shape[0]), int(mel.shape[1])
        C = None
        if use_aux:
            if "aux" not in d:
                raise ValueError("use_aux=True but 'aux' not found in npz")
            aux = d["aux"]
            if aux.ndim != 2:
                raise ValueError(f"aux must be 2D (C,T). got {aux.shape}")
            C = int(aux.shape[0])
            # T は mel/aux で一致している前提
    return M, C, T


def main():
    ap = argparse.ArgumentParser(description="Export StringCNN to ONNX")
    ap.add_argument("--ckpt", type=str, default="outputs/best.ckpt", help="Path to best.ckpt (fallback to ckpt.pt)")
    ap.add_argument("--out", type=str, default="outputs/string_cls.onnx", help="Path to save ONNX model")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-aux", action="store_true", help="Export model without auxiliary input")
    ap.add_argument("--example-npz", type=str, default="", help="Use a real .npz to infer M/C/T")
    ap.add_argument("--mel-bins", type=int, default=64, help="Mel bins (used when --example-npz not set)")
    ap.add_argument("--aux-ch", type=int, default=36, help="Aux channels (used when --example-npz not set and use_aux)")
    ap.add_argument("--seq-len", type=int, default=512, help="Dummy T if no example is provided")
    ap.add_argument("--batch", type=int, default=1, help="Dummy batch size for export")
    ap.add_argument("--dynamic", action="store_true", help="Enable dynamic axes for batch/time")
    ap.add_argument("--verify", action="store_true", help="Run ONNX Runtime to check parity")
    ap.add_argument("--simplify", action="store_true", help="Run onnx-simplifier if available")
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    use_aux = not args.no_aux

    # --- Load checkpoint ---
    ckpt_path = pathlib.Path(args.ckpt)
    state = _load_ckpt(ckpt_path)
    sd = state.get("model_state") or state.get("model")
    if sd is None:
        raise KeyError("Checkpoint missing 'model_state'/'model' key")

    # （将来）ckptに保存した設定があれば読みたいが、無ければCLI優先
    # cfg_in_ckpt = state.get("model_config") or {}
    model = StringCNN(ModelConfig(), use_aux=use_aux).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()

    # --- Determine shapes ---
    if args.example_npz:
        M, C, T = _infer_shapes_from_npz(pathlib.Path(args.example_npz), use_aux)
        if not use_aux:
            C = None
    else:
        M = int(args.mel_bins)
        C = int(args.aux_ch) if use_aux else None
        T = int(args.seq_len)

    B = int(args.batch)

    # --- Prepare dummy inputs ---
    mel = torch.randn(B, 1, M, T, dtype=torch.float32, device=device)
    inputs = [mel]
    input_names = ["mel"]
    dynamic_axes: Dict[str, Dict[int, str]] = {}
    if args.dynamic:
        dynamic_axes["mel"] = {0: "batch", 3: "time"}

    if use_aux:
        aux = torch.randn(B, C, T, dtype=torch.float32, device=device)
        inputs.append(aux)
        input_names.append("aux")
        if args.dynamic:
            dynamic_axes["aux"] = {0: "batch", 2: "time"}

    output_names = ["logits"]

    # --- Export ---
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        tuple(inputs),
        out_path.as_posix(),
        input_names=input_names,
        output_names=output_names,
        export_params=True,
        do_constant_folding=True,
        opset_version=args.opset,
        dynamic_axes=dynamic_axes if args.dynamic else None,
    )

    print(f"[OK] Exported ONNX -> {out_path}  (B={B}, M={M}, C={C}, T={T}, dynamic={args.dynamic}, opset={args.opset})")

    # --- Optional: simplify ---
    if args.simplify:
        try:
            import onnx
            from onnxsim import simplify as onnx_simplify
            model_onnx = onnx.load(out_path.as_posix())
            model_simplified, ok = onnx_simplify(model_onnx)
            if not ok:
                print("[WARN] onnx-simplifier reported failure; keeping original graph")
            else:
                onnx.save(model_simplified, out_path.as_posix())
                print("[OK] Simplified ONNX saved:", out_path)
        except Exception as e:
            print(f"[WARN] onnx-simplifier not run: {e}")

    # --- Optional: verify with ONNX Runtime ---
    if args.verify:
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(out_path.as_posix(), providers=["CPUExecutionProvider"])
            ort_inputs = {"mel": mel.detach().cpu().numpy()}
            if use_aux:
                ort_inputs["aux"] = inputs[1].detach().cpu().numpy()

            # PyTorch forward
            with torch.no_grad():
                torch_logits = model(*inputs).detach().cpu().numpy()

            # ONNX forward
            ort_logits = sess.run(None, ort_inputs)[0]

            # Compare
            diff = np.max(np.abs(torch_logits - ort_logits))
            print(f"[VERIFY] max |torch - onnx| = {diff:.6f}")
        except Exception as e:
            print(f"[WARN] ONNX Runtime verification skipped: {e}")


if __name__ == "__main__":
    main()
