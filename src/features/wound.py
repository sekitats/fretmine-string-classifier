# features/wound.py

# from dataclasses import dataclass
import numpy as np

Array = np.ndarray

# @dataclass(frozen=True)
# class WoundSpec:
#     """6→1（LowE→HighE）での巻弦フラグ仕様。1.0=巻弦, 0.0=プレーン"""
#     # デフォルト: 6~4=巻弦, 3~1=プレーン（3弦はプレーン：仕様に一致）
#     wound_6to1: Array = np.asarray([1, 1, 1, 0, 0, 0], dtype=np.float32)

#     def __post_init__(self):
#         w = np.asarray(self.wound_6to1, dtype=np.float32)
#         if w.shape != (6,):
#             raise ValueError("wound_6to1 must have shape (6,) in 6→1 order.")
#         # 値域チェック（0/1 以外が来たら丸める）
#         if np.any((w < -1e-6) | (w > 1 + 1e-6)):
#             raise ValueError("wound_6to1 values must be 0 or 1 (float32).")

# def wound_flags_frame(spec: WoundSpec) -> Array:
#     """単フレーム用（6,）float32"""
#     return np.asarray(spec.wound_6to1, dtype=np.float32)

def wound_flags_series(T: int, wound_6to1: np.ndarray) -> Array:
    """時系列用（6, T）float32"""
    base = np.asarray(wound_6to1, dtype=np.float32).reshape(6)
    # broadcast→コピーで連続メモリを確保
    return np.broadcast_to(base[:, None], (6, T)).copy()

# 仕様に従って builder から呼ぶヘルパ（フレーム単位で36次元に結合するなら）
# def add_wound_to_aux(aux_list: list, spec: WoundSpec) -> None:
#     aux_list.extend(wound_flags_frame(spec).tolist())
