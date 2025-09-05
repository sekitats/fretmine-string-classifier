> **Legacy note:** この文書は廃止された Harmonic16 と 39 チャネル構成についての記録です。
> 現行のコンパクト多調波モードは `harmonic_feature.md` を参照してください。

# eval.py 実行仕様書（方法1: eval 時に drop_aux を明示）

## 目的

- `train.py` で学習したときの補助特徴（aux）の利用設定を、`eval.py` 実行時にも一致させる。
- 入力チャネル数の不一致（例: expected 11 channels, but got 39 channels〈旧仕様〉）を回避する。

## 実行コマンド例

```bash
python -m src.eval \
  --ckpt outputs/best.ckpt \
  --report outputs/eval_report.json \
  --drop_aux rms,harm16,f0dist6,wound6,eq5  # harm16 = legacy harmonic block
```

- `--ckpt`: 評価対象のチェックポイント。例: `outputs/best.ckpt`
- `--report`: JSON + テキストの評価レポート出力先。
- `--drop_aux`: 学習時と同じく「使用しない aux グループ」を列挙する。
  - 例（旧仕様の本命モデル）: `rms,harm16,f0dist6,wound6,eq5` → Attack + spec4 のみ使用（計 5ch）

## サポートされる aux グループ（39-ch legacy）

- `rms`: [0]
- `attack`: [1]
- `harm16` (legacy): [2..17]
- `spec4`: [18..21]
- `f0dist6`: [22..27]
- `wound6`: [28..33]
- `eq5`: [34..38]

`--drop_aux` で指定したグループのチャネルは評価時に除外されます。

## 運用フロー

1. 学習
   ```bash
   python -m src.train --drop_aux rms,harm16,f0dist6,wound6,eq5  # harm16 = legacy harmonic block ...
   ```
   `outputs/best.ckpt` が保存される。

2. 評価
   ```bash
   python -m src.eval --ckpt outputs/best.ckpt \
    --drop_aux rms,harm16,f0dist6,wound6,eq5 \  # harm16 = legacy harmonic block
     --report outputs/eval_report.json
   ```

3. レポート確認
   - acc, macro/weighted F1, per-class precision/recall/F1
   - 混同行列（JSON）と、`--save-cm` 指定時は PNG

## 注意点

- `--drop_aux` を忘れると、学習時と aux 構成が異なり、入力チャネル不一致エラーになる可能性があります。
- `--no_aux` を付けた場合は aux 自体を使用しません（`--drop_aux` は無視されます）。

## 便利オプション（抜粋）

- `--class-names str1,str2,str3,str4,str5,str6`: レポートのクラス名
- `--save-cm outputs/eval_cm.png`: 混同行列を PNG 保存
- `--dump-preds`: 予測・正解ラベル配列を JSON に含める

---

この仕様で、train/eval 間で aux 設定を揃えた再評価が安定して実行できます。
