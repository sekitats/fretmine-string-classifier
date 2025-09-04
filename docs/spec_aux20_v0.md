# 弦分類モデル用特徴量仕様書 (aux=22ch)

## 1. サンプリング条件

- **ターゲット SR**: 16 kHz
- **n_fft**: 1024
- **hop_length**: 256
- **win_length**: 1024
- **window**: Hann
- **center**: false
- **fmin / fmax (Mel)**: 60 Hz – 2000 Hz
- **n_mels**: 64
- **パワー → dB 変換**: `librosa.power_to_db(S, ref=np.max, top_db=80)`

---

## 2. 入力仕様 (ONNX)

- **mel**: `[1, 1, 64, T]` (float32)
- **aux**: `[1, 22, T]` (float32)
- **出力**: `logits [1, 6]` (弦分類: 0=1 弦, …, 5=6 弦)

---

## 3. aux 22ch の内訳

| Index | 特徴量名                                           | 説明                                                      |
| ----- | -------------------------------------------------- | --------------------------------------------------------- |
| 0     | h1_h2_ratio                                        | 基本周波数と第 2 倍音のパワー比                           |
| 1     | spectral_centroid                                  | スペクトル重心                                            |
| 2     | spectral_rolloff                                   | スペクトルロールオフ (90%)                                |
| 3–8   | f0_cent_dist_str6–1                                | f0 と各弦の理論音高とのセント距離 (abs, 無音は 1200 固定) |
| 9–14  | wound_flag_str6–1                                  | 巻弦フラグ (0/1 one-hot, 6ch)                             |
| 15    | rms                                                | フレームごとの RMS 値                                     |
| 16    | attack                                             | RMS 勾配（立ち上がりの速さ）                              |
| 17–21 | eq_low / eq_lowmid / eq_mid / eq_highmid / eq_high | EQ 特徴（5 帯域エネルギー比）                             |

---

## 4. EQ 特徴の定義（5 バンド）

- **low**: 60–200 Hz
- **low-mid**: 200–400 Hz
- **mid**: 400–800 Hz
- **high-mid**: 800–2000 Hz
- **high**: 2000–6000 Hz
- 各帯域のエネルギーを全体エネルギーで正規化し、**5 値 float** として aux に追加。

---

## 5. 標準化

- 学習コーパス全体から **mean/std** を計算 → `feature_stats.json` に保存。
- 推論時も同じ mean/std を適用。
- std=0 のチャンネルは `eps=1e-6` で割る。
- RMS, Attack, EQ の mean/std も再計算必須。

---

## 6. 学習・推論の流れ

1. 入力波形を 16kHz にリサンプル（soxr_hq / VHQ 同等）。
2. STFT → Mel スペクトログラム → dB 変換。
3. RMS, Attack, EQ(5 バンド), f0 距離, 巻弦フラグ等を計算。
4. aux (22ch) と mel (64ch) を構築。
5. `feature_stats.json` で標準化。
6. ONNX モデルに渡して推論。

---

## 7. 既知の制約

- チューニング: EADGBE 固定
- フレット数: 24F + 開放弦
- モデルは弦分類のみ（fret 推定は別処理）
- Attack/Decay のうち **Decay は含まれない**（リアルタイム性重視のため）

---

## 8. 今後の拡張余地

- Decay 特徴量の導入（ただし遅延を伴う）
- インハーモニシティ特徴の追加
- Contrastive Loss やセンターロスでの弦埋め分離強化
