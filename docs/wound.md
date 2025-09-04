了解です 👍
これまでのやり取りを踏まえて「弦推論モデルの特徴量仕様書」をまとめます。
整理された仕様としてそのまま親チャットに持っていけるようにします。

---

# 🎸 弦推論モデル 特徴量仕様書

## 1. 入力データ

- **mel スペクトログラム**

  - 形状: `[B, 1, nMels, T]`
  - 例: `[B, 1, 64, T]`
  - CNN ブロックで処理

- **aux 特徴量**

  - 形状: `[B, aux_dim, T]`
  - Conv1d → 平均プーリング → 128 次元に射影
  - 最終的にメル特徴と結合して分類へ

---

## 2. aux 特徴量の内訳

aux はフレームごとに以下を並べる。

### (A) 倍音比系

- `h1_h2_ratio` = H1 / H2
- `h12_h34_ratio` = (H1+H2) / (H3+H4)
- `odd_even_ratio` = (H1+H3+H5) / (H2+H4+H6)
- （必要に応じて追加）

### (B) スペクトル指標

- `centroid`（スペクトル重心）
- `rolloff`（エネルギの x% を超える周波数）

### (C) f0 関連

- `f0_cent_dists[6]`

  - 各弦（開放〜チューニング基準）とのセント差
  - 形状: `[6]`
  - **弦順序に注意**（LowE→HighE か、その逆かを統一）

### (D) 弦タイプフラグ

- `wound_flags[6]`

  - 各弦が **巻弦=1.0 / プレーン弦=0.0**
  - 例: `[false, false, false, true, true, true] → [0,0,0,1,1,1]`
  - 各フレームで同じ値をタイルして `[T,6]` に展開
  - **f0 距離や倍音比に組み込まず、単純に aux に追加**

### (E) EQ バンドパワー

- `eqBands[N]`

  - 例: 5 バンド（Low/Mid/High 等）

---

## 3. aux 構築例（JS 側）

```ts
const aux = [
  h1_h2_ratio,
  centroid,
  rolloff,
  ...f0_cent_dists, // [6]
  ...wound_flags, // [6]
  ...eqBands, // e.g., [5]
];
```

---

## 4. 注意点

1. **型統一**

   - Python: `np.float32`
   - JS: `Float32Array`

2. **弦順序**

   - f0 距離や wound_flags の並びを統一する（LowE→HighE or 逆）

3. **3 弦について**

   - 本仕様ではプレーン弦扱い（`wound_flags[2] = 0`）

4. **効果**

   - wound_flags は単独では弱いが、**スペクトル特徴と組み合わせることで判別補助に有効**

---

弦順序の統一 f0 距離と wound_flags を LowE→HighE (6 弦 →1 弦) で統一するかどうか。 JS/Python 両方で揃える必要あり。

---

僕のおすすめは **LowE→HighE（6 弦 →1 弦）に統一** です。理由とやることを手短に 👇

## なぜ 6→1 が良いか

- **周波数の小 → 大に一致**：FFT/メル軸（低域 → 高域）と自然に揃う
- **wound→plain の塊が連続**： `[1,1,1,0,0,0]` のように並べやすい
- すでにあなたの `f0_cent_dists` が `reverse()` で 6→1 に寄っている（余計な `reverse` を消せる）

## 決めたらやること（JS/Python 両方）

1. **設定（チューニング・巻弦）を 6→1 で保持**

   - 例：`wound_strings_6to1 = [true,true,true,false,false,false]`
   - 例：`tuning_6to1 = [E2, A2, D3, G3, B3, E4]`（周波数/ MIDI も同順）

2. **特徴生成側を 6→1 で出す**

   - `f0_cent_dists`：`reverse()` を削除し、最初から 6→1 で作る
   - `wound_flags`：そのまま（タイルは `[T,6]`）

3. **ラベル（学習ターゲット）の並びも 6→1 に揃える**

   - クラス 0..5 を `[6弦,5弦,4弦,3弦,2弦,1弦]` に確定

4. **入出力マッピングの最終チェック**

   - 推論後の `argmax` → 表示用に「弦番号」を返すときだけ `6-index` → 実世界の弦番号へ

5. **安全ガード（起動時に 1 回）**

   - 参照周波数配列が **単調増加**（低 → 高）か検証
   - `wound_flags` が `[1,1,1,0,0,0]` になっているか検証（3 弦=プレーンなら OK）

### 例：JS 健全性チェック（起動時）

```ts
function assertMonotonic(freqs6to1: number[]) {
  for (let i = 1; i < freqs6to1.length; i++) {
    if (!(freqs6to1[i] > freqs6to1[i - 1])) {
      throw new Error('TUNING freqs must be strictly increasing (LowE→HighE).');
    }
  }
}
function assertWoundFlags(flags6to1: number[]) {
  if (
    !(
      flags6to1.slice(0, 3).every((v) => v === 1) &&
      flags6to1.slice(3).every((v) => v === 0)
    )
  ) {
    console.warn(
      'wound_flags unusual: expected [1,1,1,0,0,0] for standard sets.'
    );
  }
}
```

### もし 1→6（HighE→LowE）を選ぶなら

- すべて逆順で統一すれば動作上は問題なし。ただし **FFT/メルの低 → 高** と逆行になるため、可読性・デバッグ性でやや不利。

---

### まとめ

- **6→1（LowE→HighE）で統一**が実装整合性＆可読性の面で有利。
- 設定・特徴・ラベル・表示の **4 点を一括で揃える**。
- 既存の `reverse()` は撤去し、**源流（設定）から順序を決め打ち**に。

---

弦タイプフラグの表現 [0/1] の数値で埋め込むのか、float32 で扱うのか（現状 float32 想定）。

---

結論：**float32 で 0.0 / 1.0** にしてください。

理由（手短に）

- **型を揃える**：他の aux（実数）と同じ `float32` にすると連結・Conv1d・GPU カーネルで型変換が発生せず安全。
- **学習に都合が良い**：連続値扱い（0.0/1.0）でもバイナリ情報は十分伝わる。将来スケーリングや重み付けを学習で吸収しやすい。
- **実装がシンプル**：PyTorch/TensorRT なども既定が float32。bool/int を混ぜると dtype 変換やブロードキャストで事故りやすい。

注意点

- **標準化の対象外**にするか、分母に ε を入れること。wound はデータセット内でほぼ定数なので、z-score 正規化で分散 0→ 割り算事故になりがち。

  - 例：`exclude=['wound_flags']` または `std = max(std, 1e-8)` のように扱う。

実装メモ

- Python: `np.tile(...).astype(np.float32)`（0/1→0.0/1.0）
- JS: `new Float32Array(wound_strings.map(v => v ? 1.0 : 0.0))` を `[T,6]` にタイル

これで OK です。
