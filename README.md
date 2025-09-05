## ステップ 0: 前準備

`data/dataset/dataset.csv` を作成する

```py
python src/make_manifest.py
```

## ステップ 1: 特徴量を再生成（上書き）

```
python -m src.extract_features_batch --overwrite
extract:   0%|                                                      | 1/600 [00:01<13:21,  1.34s/file]/Users/sekitatsuhiko/work/fretmine-string-classifier/src/f0.py:36: RuntimeWarning: divide by zero encountered in log2
  f0_cents = 1200 * np.log2(f0 / librosa.note_to_hz("C0"))
extract: 100%|████████████████████████████████████████████████████| 600/600 [01:17<00:00,  7.78file/s]
done. processed=600, skipped=0, failed=0 -> outputs/feats/index.csv
```

`outputs/feats/` に `.npz` 形式のファイルが出力される

`.npz` は未正規化の生データ

##ステップ 2: 統計を再計算（学習用）

先ほど生成された `outputs/feats/index.csv` を元に統計計算が実行され、

```
python -m src.compute_stats
```

`outputs/feature_stats.json` が出力される。

## ステップ 3: 学習

```py
python -m src.train --epochs 40 --batch 32
```

`outputs/ckpt.pt` が出力される

新版

```
python -m src.train \
  --epochs 60 --early_stop_patience 8 \
  --batch 32 --lr 1e-3 \
  --clip 1.0 --seed 42 \
  --num_workers 2 \
  --time_mask 8 --freq_mask 8 --specaug_p 0.5
```

`best.ckpt`, `last.ckpt` が出力される

### M1/M2（MPS）で速めに回す

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 \
python -m src.train \
  --epochs 60 --early_stop_patience 8 \
  --batch 64 --lr 1e-3 \
  --amp --clip 1.0 --seed 42 \
  --num_workers 2 --no_pin_memory \
  --time_mask 8 --freq_mask 8 --specaug_p 0.5
```

### CPU で堅実に

```bash
python -m src.train \
  --epochs 60 --early_stop_patience 8 \
  --batch 32 --lr 1e-3 \
  --clip 1.0 --seed 42 \
  --num_workers 2 --no_pin_memory --no_persistent_workers \
  --time_mask 8 --freq_mask 8 --specaug_p 0.5
```

## ステップ 4: バリデーション評価（レポート出力）

```
python -m src.eval \
  --ckpt outputs/best.ckpt \
  --report outputs/eval_report.txt
```

`outputs/eval_report.txt` が出力される。

## ステップ 5: ONNX 書き出し

```
python -m src.export_onnx --use_aux
```

`outputs/string_cls.onnx` が出力される

##ステップ 6: ストリーミングの速度確認（任意）

```
# 128ms 窓（遅延短縮の参考）
python -m src.streaming_inference --wav data/recordings/str1_HFR_REG_NEC_STRONG_FINGER/str1_HFR_REG_NEC_STRONG_FINGER_01.wav
```
