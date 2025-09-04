# 🎸 スペクトル特徴量仕様書

## 目的

- **弦推論モデル**の補助特徴量として、音色差やユニゾン弦の識別精度を高める。
- **f0 依存性を除去**し、弦固有の倍音分布を強調する。

---

## 入力

- `mag_power: Float32Array`

  - STFT から得られる **パワースペクトル**（振幅 ²、片側スペクトル長 = n_fft/2+1）

- `f0: number`

  - 推定された基音（Hz）

- `cfg`

  - `n_fft`（FFT サイズ）
  - `targetSr`（サンプリングレート）
  - `spectral_rolloff_percent`（通常 0.85）

---

## 出力

各フレームごとに以下の 4 値を生成し、`aux` チャンネルに追加可能：

- `centroid [Hz]`
  スペクトル重心
- `rolloff [Hz]`
  スペクトルエネルギーの累積 85%に到達する周波数
- `centroid_rel [ratio]`
  `centroid / f0` （基音で正規化）
- `rolloff_rel [ratio]`
  `rolloff / f0` （基音で正規化）

---

## 実装要件

### 1. 周波数 LUT

- 初期化時に `freqLUT[i] = i * (sr / n_fft)` を計算してキャッシュ。
- 各フレームで再計算せず、パフォーマンスを確保。

### 2. スペクトル重心

```ts
centroid = Σ(freqs[i] * power[i]) / Σ(power[i]);
```

### 3. スペクトルロールオフ

```ts
threshold = Σ(power) * rolloff_percent
rolloff = freqs[k] (累積パワー >= threshold となる最小の k)
```

### 4. f0 相対化

```ts
eps = 1e-6;
centroid_rel = centroid / max(f0, eps);
rolloff_rel = rolloff / max(f0, eps);
```

### 5. 時間平滑化

- \*\*中央値フィルタ（3 フレーム）\*\*を標準。
- オプションで **EMA (α=0.4〜0.7)** に切り替え可能。

---

## 正規化と再現性

- **学習時と推論時で必ず同一処理**を行うこと：

  - FFT サイズ (`n_fft`)
  - 窓関数とエネルギー補正
  - 片側スペクトル係数

- 一貫性が崩れると、centroid / rolloff が微妙にずれて再現性が下がる。

---

## 運用上のヒント

- **ユニゾン差分強化**：f0 相対特徴が特に効く。
- **安定化**：平滑化によりオンセット直後のブレを抑制。
- **拡張性**：多調波比特徴（H1/H2 など）と併用可能。

---

👉 この仕様をもとに、JS クラス `SpectralFeatureExtractor` を実装済み。

---

このまとめを「親チャット」に展開すれば、他の特徴量仕様と並べやすいです。

---
