
# TODO 最新版（FretMine 弦分類プロジェクト）

---

## 0) 開発環境の用意（Python 学習用）

- Python 3.10 or 3.11 で新しい venv/conda を作成
- 必要ライブラリ：torch, torchaudio, librosa, numpy, scipy, scikit-learn, onnx, onnxruntime, matplotlib, tqdm, pandas, seaborn
- リポ構成（例）

```
fretmine-string-classifier/
  data/recordings/       # Logic Pro 等で分割済みの wav ファイル
  data/dataset/          # make_manifest.py で manifest.csv を生成する場所
  src/
    make_manifest.py
    features.py
    dataset.py
    model.py
    train.py
    eval.py
    export_onnx.py
  config/feature_config.json
  outputs/               # 学習済みモデル、ログ、ONNX など
```

---

## 1) データ整備

1. ディレクトリ構成  
   - `data/recordings/{condition}/str{n}_..._{fret}.wav`  
   - 各弦ごとに 0〜24F が揃っていること

2. **収録条件**  
   - テンポ 60–80 BPM、1拍目で弾き残り休符  
   - 無音 0.3–0.5s 確保 → 分割の正確性が向上  
   - 1弦ずつ 0〜24F 演奏 → Logic Pro で分割書き出し

3. **条件バリエーション（10条件セット）**  
   - PU: シングル/ハム × フロント/リア  
   - スケール: レギュラー/ミディアム  
   - ピッキング位置: ブリッジ寄り/ネック寄り  
   - 強弱: 強/弱  
   - 奏法: ピック/指

4. `manifest.csv` 生成  
   - コマンド例:  
     ```
     python src/make_manifest.py        --in_dir data/recordings        --out_root data/dataset        --guitar "Jamstik"        --session "2025-08-24"
     ```

✅ 完了条件：`data/dataset/manifest.csv` が生成され、全ファイルに対応している。

---

## 2) 特徴量パイプラインの実装

- 入力 SR: 16k に統一（学習時にリサンプル）  
- 切り出し窓: ~320ms（約 5120 サンプル）  
- 特徴量:  
  - **ログメルスペクトログラム**: n_fft=1024, hop=256, n_mels=64  
  - **補助特徴量**: ZCR, スペクトル重心, RMS, アタック形状  
- 正規化: サンプル単位の平均/分散 or 周波数次元ごと  
- `config/feature_config.json` に保存 → Electron 側と共通化

✅ 完了条件：任意の wav を入力 → (1) メル 3Dテンソル, (2) 補助ベクトル が返る関数が完成。

---

## 3) ベースラインモデルの実装

- 2D-CNN をベースラインにする：  
  Conv(32) → ReLU → Pool  
  Conv(64) → ReLU → Pool  
  Conv(128) → ReLU → GlobalAvgPool  
  FC(128) → Dropout(0.2) → FC(6)

- 補助特徴量（ZCR/SC/RMS/アタック）は FC に結合可能にしておく。

✅ 完了条件：`model.py` に forward(mel[, stats]) → logits(6) が実装済み。

---

## 4) 学習スクリプトの実装

- 目的: 弦 (1..6) の分類  
- 損失: CrossEntropyLoss  
- Optimizer: Adam(lr=1e-3) + Plateau LR scheduler  
- Batch: 32, Epoch: 30–60, EarlyStopping  
- Data Augment: ±20¢ ピッチシフト, ±6dB ゲイン, SNR 30–40dB ノイズ, 軽EQ  
- 評価: 弦分類精度 acc, 混同行列, 推論時間

✅ 完了条件：`python src/train.py` で学習・評価が回り、`outputs/ckpt.pt`, `outputs/training.log` が出力される。

---

## 5) ONNX 書き出し

- `torch.onnx.export(..., opset_version=17, input_names=["mel"], output_names=["logits"], dynamic_axes={"mel": {0:"B", 3:"T"}})`  
- 出力: `outputs/string_cls.onnx`  
- 同ディレクトリに `feature_config.json` もコピー

✅ 完了条件：onnxruntime で 1サンプル推論が通る。

---

## 6) リアルタイム要件確認 & ダミーベンチ

- 条件: n_fft=1024 (64ms), hop=256 (16ms), 推論窓 200–320ms, レイテンシ 60–120ms  
- Python 側で擬似ストリーミング処理を実装  
- Viterbi 平滑化は別関数に切り出し

✅ 完了条件：逐次推論コードが回り、推論時間統計が出る。

---

## 7) Electron 統合（準備）

- フロント: AudioWorklet で同じ特徴量をリアルタイム計算  
- バック: onnxruntime-node で `string_cls.onnx` をロード  
- 弦確率を Viterbi で平滑化し、YIN のピッチと組み合わせて「弦+ピッチ → フレット」を導出

✅ 完了条件：ブラウザ/Electron で弦番号が安定表示される。

---

## マイルストーン

- **M1: データ+特徴量** → SR/窓/メル設定で特徴量が正しく出る  
- **M2: ベースライン学習** → acc 70–80%（少量データ）  
- **M3: ONNX 化** → Python/onnxruntime で推論成功  
- **M4: リアルタイム検証** → 推論 10ms 未満/窓で60–120msレイテンシ達成  
- **M5: Electron PoC** → 実入力で弦番号がリアルタイム表示

---

## 確認事項

1. チューニング：E standard 前提でOK？ドロップ/他調弦は当面除外？  
2. 初期データ量：まず E4 の複数弦で試作 → その後拡張でOK？  
3. 学習環境：GPU利用可？CPUのみ？  
4. Electron 側：onnxruntime-node プロジェクト雛形あり？なければPoC作成から？  
5. 入出力I/F：オーディオIF入力を想定でOK？

---

## 次アクション

- `data/dataset/manifest.csv` を生成  
- `features.py` にログメル + ZCR/SC/RMS/アタック 抽出を実装  
- `dataset.py` に PyTorch Dataset クラスを実装  
- `model.py` に 2D-CNN を実装  
- `train.py` で動作確認（shape, 損失推移）  

---
