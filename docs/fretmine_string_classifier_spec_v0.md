# Fretmine String Classifier - 検証仕様書

## 概要

学習済みモデルの挙動確認のため、**学習に使用したWAVをそのまま入力**し、PyTorchとONNXで推論を比較する。Electron
実装は後回し。

------------------------------------------------------------------------

## 手順（Python内で完結）

### 1. 評価対象

-   `manifest.csv` から train に使った行だけを抽出
-   ファイルパスと弦ラベルの一覧を作成

### 2. PyTorch 推論

-   モデル: `ckpt.pt` をロード
-   前処理: 学習時と同一
    -   sr = 16000
    -   n_fft = 1024
    -   hop = 256
    -   window = Hann
    -   center = false
    -   fmin = 60
    -   fmax = 2000
    -   power → mel → dB → 標準化
-   WAV → フレーム化 → 集約（mean_logits など）
-   出力: `file, label_true, pred_torch, conf_torch` をCSVに保存

### 3. ONNX 推論

-   モデル: `string_cls.onnx`
-   設定: `feature_config.json` / `feature_stats.json` /
    `mel_filterbank.json`
-   前処理: 手順2と完全一致
-   出力: `pred_onnx, conf_onnx` をCSVに保存

### 4. 照合・判定

-   2と3のCSVを突き合わせる
-   指標: argmax一致率、精度（真ラベル基準）、混同行列

#### 結果で切り分け

-   ✅ Torch 高い × ONNX 低い → 前処理不一致（dB化/標準化/軸順/T計算）
-   ✅ Torch も ONNX も低い → データ・学習設定の問題
-   ✅ 両方高い → Electron 実装に原因あり

------------------------------------------------------------------------

## 実務メモ（ハマりどころ）

-   前処理の完全一致が必須
    -   `power→mel→dB→標準化`
    -   `power_to_db(ref=np.max, top_db=80)`
    -   `feature_stats.json` = log-mel用
    -   `mel_filterbank.json` = 64×513
-   集約方法（mean_logits or 多数決）を学習時と揃える
-   Tは `melBuffer.length` を真とする（推定せず）
-   onnxruntimeはCPUでOK

------------------------------------------------------------------------

## その後（必要なら）

-   両者OKなら Electron でもオフライン再生テストを実施
-   同一WAVで値を突き合わせ（log-mel標準化後の64次元や最終probs）を比較
-   これで「モデルが学習データを本当に識別できているか」が一発で分かる
