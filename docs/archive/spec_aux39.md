# [ARCHIVED] Legacy 39-dim auxiliary specification

この文書は旧 Harmonic16 と 39 次元ベクトルの仕様を記録したアーカイブです。
現行のコンパクト多調波モードについては `../harmonic_feature.md` を参照してください。

# 全体ロードマップ（最短コース）

**Phase 0: 温存 & スナップショット**

- 既存 `features.py` を `features_v0.py` に退避（学習再現用）
- 旧 → 新の特徴量マッピング表を残す（後述）

**Phase 1: Python 学習パイプラインの分割・再設計**

- 新ファイル構成（提案）
  features/ **init**.py config.py # 仕様合意を cfg へ smoothing.py # median3, EMA(α) normalization.py # 0–1, z-score lut.py # freqLUT, 窓/係数 harmonic.py # 多調波 16 spectral.py # centroid/rolloff(Hz, rel) f0_distance.py # 6 弦 cent 距離 eq.py # f0 ロック EQ + 固定帯域 fallback wound.py # wound flags(6) builder.py # build_aux_features(36 次元)
- 主要 API（確定インタフェース）
  py # features/config.py @dataclass class AuxConfig: smooth: Literal["median3", "ema"] = "median3" ema_alpha: float = 0.6 rolloff_percent: float = 0.85 use_zscore: bool = True # 弦順序 6→1 固定、変更不可にしてよい # features/builder.py def build_aux_features( mag_power: np.ndarray, # (K,) f0_hz: float, # <=0→ 未検出 wound_6to1: np.ndarray, # (6,) float32 in {0.0,1.0} cfg: AuxConfig, stats: Optional[ZScoreStats] = None, # 学習時の統計 ) -> np.ndarray: # (36,) ...
- 次元の固定順（**これを大本の仕様**に）
  [ RMS(1), Attack(1), Harmonic16, Spectral4, F0Dist6 (0–1 化), Wound6, EQ5 (f0 ロック / fallback 固定) ]
  ※ Harmonic16 は `H1..6, Hnorm1..6, h1_h2, h12_h34, odd_even, slope`（`log_h1_h2`は採用しない）

**Phase 2: JS 推論パイプラインの合わせ込み**

- Python の関数名・順序・正規化を**完全一致**にする
- `auxFeatures.ts` へ機能分割（harmonic/spectral/f0distance/eq/wound/smoothing/normalization）
- `freqLUT` や窓エネルギ補正・片側係数も **Python と同一式**

**Phase 3: クロスチェック & フリーズ**

- 共通 FIXTURE を作る：`(frame.wav → mag_power.npy, f0.txt, aux.json)`

  - Python→ 生成した `aux.json` と、JS 出力 `aux.json` を \*\*ULP レベル（1e-5 程度）\*\*で突合

- f0 未検出時ケース/超高 f0/無音の 3 種で**境界試験**

**Phase 4: 学習・アブレーション**

- 36 次元フルでまず学習 → 特徴寄与をアブレーションで確認
- うまくいけばそのまま採用、不要なら削る

---

## 旧 → 新マッピング（抜粋）

- 旧 `features.py`（RMS/Attack/EQ 固定） → 新 `builder.py` の先頭 2 次元 + `eq.py`（ロック版 or fallback）
- 旧 EQ5 は**fallback 専用**として `eq_fixed_bands()` に実装・温存

---

## 各モジュールの要点（各チャットで使うヘッダ）

**1) harmonic.py（多調波 16）**

- f0 基準に ±50c で H1..H6 peaks（power）
- 正規化：Hnorm1..6 = Hi / (ΣH + ε)
- 派生：`h1_h2`, `h12_h34`, `odd_even`, `slope`（log(Hk)回帰傾き）
- エッジ：f0≤0 → 全 0（または NaN 回避の 0）、slope は H>0 のみで回帰

**2) spectral.py（4）**

- `centroid = Σ(freq*P)/ΣP`、`rolloff`は累積 85%
- `centroid_rel = centroid / max(f0, eps)`、`rolloff_rel`同様
- LUT: `freqLUT[i]=i*sr/n_fft` を初期化時にキャッシュ

**3) f0_distance.py（6）**

- 弦順序 6→1 固定、f0≤0 → `[1,1,1,1,1,1]`（=1200/1200）
- 高速版：開放 MIDI→Hz→centsFromOpen→nearestFret→diff(abs)→/1200

**4) eq.py（5）**

- f0 ロック帯域: H1(0.9–1.1), H2(1.9–2.1), H3(2.9–3.1), H4–5(3.8–5.2), H6–8(5.3–8.0)×f0
- `mean_power → log(ε+.) → フレーム内で和で正規化`
- **fallback**: f0 未検出時のみ固定帯域（B1..B5）で同じ正規化

**5) wound.py（6）**

- `[1,1,1,0,0,0]`（例：6〜1 弦）を `float32` で返す（フレームにタイル）

**6) smoothing.py / normalization.py**

- `median3(x_t)` デフォルト、cfg で `ema(x_t, α)` 切替
- 正規化：

  - f0 距離 → 0–1 固定
  - それ以外は **学習時 z-score** を基本（cfg で OFF 可）

**7) builder.py**

- 各モジュールを呼び出し、上記順序で**1 本の 36 次元ベクトル**に結合
- 入出力の dtype は `np.float32` を厳守

---

## CFG と統計ファイル

- `feature_config.json`（推論側）例
  json { "smooth": "median3", "ema_alpha": 0.6, "rolloff_percent": 0.85, "use_zscore": true }
- `feature_stats.json`（学習時に保存）

  - 次元ごとの mean/std を格納（36 要素 ×2）
  - 推論時も**同じ統計**で z-score

---

## テスト計画（最小）

- 単体: 各モジュールに対して

  - 定常サイン（既知 f0） → 期待どおりの帯域/倍音/距離
  - 無音/白色ノイズ → 安全値（ゼロや fallback）で落ちない

- 結合: `builder` が **36 長で固定順**を満たす
- クロス: Python vs JS の FIXTURE 突合（相関>0.999 / MAE<1e-5 目安）

---

## 各チャットへの最初の一言（貼り付け用）

> このモジュールは **36 次元 Aux の一部**（順序固定：RMS, Attack, Harmonic16, Spectral4, F0Dist6, Wound6, EQ5）。
> 弦順序は **6→1** で統一。f0 未検出時は **EQ のみ固定帯域 fallback**、f0 距離は **\[1..1]**。
> 平滑化は既定 **median3**（cfg で EMA 可）、正規化は **f0 距離のみ 0–1 固定／他は z-score（学習統計）**。
> ここでは **〈対象モジュール名〉** の実装詳細を詰めます。

---
