# phaselimiter バックエンド・オーディオ処理ロジック全調査レポート

本書は、このリポジトリのオーディオ処理バックエンド(C++)の理論・手順・手法を
コード精読に基づいて整理したものです。再利用フレームワーク
(`framework/audiokit`)の設計根拠でもあります。

## 1. 全体アーキテクチャ

```
入力 (任意フォーマット)
  │ ffmpeg で 44.1kHz / float32 / ステレオへ正規化
  ▼
[前処理]      トリム → 低域/高域カット (Kaiser FIR)
  ▼
[拡張(任意)]  enhancement (帯域別サチュレーション) / freq_expander (ERB帯域エネルギー再配分)
  ▼
[マスタリング(任意)] classic / mastering2 / mastering3 / mastering5 (後述)
  ▼
[プリコンプ]  pre_compression (ラウドネス+6dB 超を抑える事前圧縮)
  ▼
[ゲイン]      reference_mode (EBU R128 ラウドネス等) で目標レベルへ
  ▼
[リミッター]  phase_limiter コア = FISTA 最適化リミッティング (本体)
  ▼
[出力]        true peak 測定 → ceiling 調整 → ffmpeg エンコード (クリップ検出付き再試行)
```

- エントリポイント: `src/phase_limiter/main.cpp`
- DSP 基盤: `deps/bakuage/`(FFT、FIR/IIR 設計、ラウドネス、コンプレッサー、SIMD ベクトル演算)
- 解析系: `src/audio_analyzer/`(ラウドネス、マルチバンド統計、音質推定 ほか)

## 2. コア: 最適化ベースリミッター (GradCore.h / GradCalculator.h)

### 2.1 問題定式化

リミッティングを次の制約付き最適化として解く:

```
minimize   E(x) = 心理音響的歪み(x, src)
subject to |x[n]| ≤ 1
```

通常のリミッターが「ゲインリダクション曲線の設計」であるのに対し、本実装は
「振幅制約を満たす波形のうち、原音と知覚的に最も近いものを探索する」。
位相 (波形形状) を自由変数として歪みを知覚されにくい場所へ逃がすため、
"phase limiter" の名がある。

### 2.2 評価関数 (GradCore.h)

マルチ解像度 STFT 上で定義される。窓長 N = 256〜16384 (44.1kHz 時、
`fft_min_len`〜`PL_FFT_MAX_LEN`)、各解像度でホップ = N/2、Hann 窓
(1/√N 正規化)。各フレーム・各ビン k について:

```
E = Σ base_k · [ w1_k·|X_k − S_k|²  +  w2_k·(|X_k| − |S_k|)² ]

w1 比率 = 1 / (1 + f·0.008)²     … f[Hz]。約125Hzで半減する低域重視カーブ
w2 比率 = 1 − w1比率
base_k  = 1 / (noise·nw_k + |S_k| + absolute_min_noise)²
```

- 第1項(複素差): 位相込みの波形一致。低域ほど重い。低域の位相歪みは
  知覚されやすい(波形の体感)ため。
- 第2項(振幅差): 振幅スペクトラムのみの一致。高域はこちらが支配的になり、
  位相は自由になる。
- base_k はマスキングモデル。原音スペクトラム |S_k| が大きいビンの誤差は
  マスクされ聴こえにくいので重みが下がる。noise はアニーリング変数(後述)。
- ERB 重み付け(`--erb_eval_func_weighting`)有効時は全体重みに 1/(1+f/100) を
  乗じ、noise 側にも √(1/(1+f/100)) を掛けて評価関数を球に近づける
  (最適化の条件数改善という明確な意図がコメントに残る)。
- FFT の共役対称性の補正(内部ビン×2)と微分の定数項 2 を重みに畳み込む
  命令数削減トリックが施されている。

### 2.3 最適化 (GradCalculator.h)

FISTA(加速近接勾配法)+ バックトラッキング直線探索 + noise アニーリング:

1. 近接作用素 = `clip(x, −1, 1)`(制約集合への射影。ProxOperator)
2. モーメンタム: `z = prox + (iter−2)/(iter+1) · (prox − prev)`
   - 終盤(noise が `fista_enable_ratio` を超えて下がった後)はモーメンタム停止
3. 勾配ステップ + 射影: `cand = clip(z − t·∇E(z))`
4. 直線探索: `E(cand) ≤ E(z) + ⟨cand−z, ∇E⟩ + ‖cand−z‖²/(2t)` を満たすまで `t *= 0.5`
5. noise アニーリング(`noise_update_mode=linear`):
   `noise = initial·(min/initial)^(iter/max_iter1)`、既定 1 → 1e-6。
   序盤は評価関数が滑らかで大域的に動き、終盤に厳密化する連続化
   (continuation/graduated non-convexity)戦略。adaptive モードもあり
   (収束停滞を検知して noise を半減)。
6. 既定反復数: 外側 100 (`max_iter1`)、直線探索総数 400 (`max_iter2`)。

実装上の特徴:

- タスク分割: (チャンネル × 窓長 × 位相シフト0/N半) の STFT フレーム群を
  位置でグルーピングし(`fft_max_len` ストライド、半ストライドずらしの2集合)、
  TBB ワーカープールで並列実行。同一メモリ領域に競合しない設計。
- SIMD: libsimdpp による AVX/SSE 抽象化。評価関数+勾配は FMA 中心に
  手動最適化(IACA 解析コメントあり)。
- `unit_eval` 正規化: ホワイトノイズが 1dB ずれたときの評価関数値を単位として
  limiting error を正規化レポート。
- オーバーサンプリング: 外部(`Upsample`、Kaiser FIR 減衰140dB)と内部
  (評価時のみダウンサンプル)の2方式。内部版は未完成と明記。

## 3. 自動マスタリング 4 方式

| 方式 | ファイル | 手法 | パラメータ決定 |
|------|---------|------|--------------|
| classic | auto_mastering.cpp | 帯域別 LoudnessMapping コンプ + 任意リバーブ | 参照統計 JSON と一致させる閉形式 |
| mastering2 | auto_mastering2.cpp | STFT + 40 mel 帯域 (または MFCC13) のゲイン補正 | 設定 JSON の帯域statに対する写像 |
| mastering3 | auto_mastering3.cpp | マルチバンドコンプ+EQ パラメータ探索 | 焼きなまし法で音響エントロピー最大化 |
| mastering5 | auto_mastering5.cpp | 帯域別パラレルコンプ (Mid/Side 独立) | 微分進化等で音質評価 or 参照距離を最適化 |

### 3.1 classic (auto_mastering.cpp)

- `resource/mastering_reference.json`: 帯域ごとの `loudness` /
  `loudness_range` / `mid_to_side_loudness`(基準楽曲群の統計)。
- 帯域分割: Kaiser FIR バンドパス(線形位相・遅延補正)。
- 写像: `LoudnessMapping`
  - `x ≥ threshold`: `y = (x − original_mean)·inv_ratio + target_mean`
  - `x < threshold`: 上記直線の threshold 値との差を固定ゲインとして加算
  - `inv_ratio = min(1, target_stddev / original_stddev)`(ダイナミクスを
    縮める方向のみ)
  - パラレルコンプ: ドライ(平行移動のみ)とエネルギー領域で 50:50 混合
    `20·log10(0.5·10^(y/20) + 0.5·10^(z/20))`
- `mastering_matching_level` で「現状維持〜参照完全一致」を線形補間。
- リバーブ: IR 畳み込み + DRR(直接音/残響比)目標へのコンプレッション。

### 3.2 mastering3 — 知覚情報量の最大化

評価値「音響エントロピー」= 補正メルスペクトログラム(またはMFCC)系列の
共分散行列から `0.5·log2|Σ|`(多変量ガウスのエントロピー、bit)。
「ノイズ存在下(エンコード劣化や聴取環境を模す)でどれだけ情報が残るか」を
最大化しつつ、聴覚損傷ペナルティ(ear damage、高域過多の抑制)と正則化で
制約。探索は焼きなまし(温度指数減衰、受理確率 `2/(1+exp(Δ/T))`)。

### 3.3 mastering5 — 統計的参照マッチング

- 特徴量: 400ms ブロック(50%重複)× K-weighting × mel 40帯域 × Mid/Side の
  バンドラウドネスベクトル列 → 平均ベクトル + 共分散行列(= 楽曲を多変量
  ガウス分布として要約)。
- 参照: 基準楽曲群の (mean, cov)。`sound_quality2` は同じ表現での
  最近傍/分布距離による音質スコア。
- 帯域ごとの {threshold, wet_gain, dry_gain, ratio} × Mid/Side を
  微分進化(de_prmm 既定)/PSO/Nelder-Mead で探索。評価 =
  音質スコア(または参照分布への距離)+ MSE 正則化 + 境界ペナルティ。

## 4. bakuage DSP 基盤(主要モジュール)

- `dft.h`: IPP/FFTW バックエンドの Real/Complex FFT + スレッドローカルプール
- `fir_design.h`: Kaiser 窓法 FIR(`CalcKeiserFirParams` が減衰量・遷移幅から
  タップ数とαを決定)、`CalculateBandPassFir`
- `fir_filter*.h`: 直接形(SIMD)/overlap-add/IPP マルチレート/複素フィルタバンク
- `biquad_iir_filter.h` + `loudness_filter.h`: RBJ biquad と K-weighting
  (48kHz規定係数を双一次で任意レート化)
- `loudness_ebu_r128.h`: BS.1770-4 統合ラウドネス(400ms ブロック、絶対
  −70 LUFS → 相対 −10dB の2段ゲート)、LRA(EBU Tech 3342)
- `compressor_filter.h` / `ms_compressor_filter.h` /
  `channel_wise_compressor_filter.h`: 「ラウドネス写像関数」を差し替え可能な
  コンプレッサー骨格(エンベロープ: K-weighting 後 RMS の時変1次ローパス)
- `transient_filter*.h`: 長期/短期ラウドネス比によるトランジェント制御
- `mfcc.h` / `dct.h`: mel フィルタバンク、MFCC(DCT-II/III)
- `gammatone_filter.h` / `pan_detect_filter.h`: 聴覚フィルタと ITD/ILD による
  周波数別パン推定
- `statistics.h`: 多変量統計(共分散・行列式・固有値)— 楽曲のガウス要約の実体
- `nmf.h` / `lof.h` / `hnsw`: NMF、近傍探索による外れ値検出(音質DB)
- `clear_mixer_filter*.h`: マルチトラックの帯域別エネルギー競合解決
  (スパース化/エキスパンダー)
- `memory.h` / `vector_math.h`: 64B アラインメモリ、IPP/SIMD ベクトル演算

## 5. audio_analyzer(特徴量バックエンド)

単一 WAV を TBB 並列でタスク解析し JSON 出力(`single_mode.h`)。主な特徴量:

- peak / RMS / true peak(オーバーサンプル補間)/ lowpass true peak
- EBU R128 loudness、LRA、short LRA、YouTube 想定ラウドネス
- dynamics / sharpness / space(短期・長期ラウドネス統計と M/S 比)
- マルチバンドラウドネス(mean, cov)— mastering5・音質評価と共通表現
- acoustic entropy / ear damage(mastering3 と同じ理論)
- DRR(自己相関の whitening による直接音/残響比推定)
- dissonance(Sethares モデル)、bandwidth
- 可視化: スペクトログラム、NMF、リズムスペクトログラム(テンポ不変特徴)、
  ステレオ分布 PNG
- sound_quality2: 参照 DB との分布距離 + 最近傍探索による音質スコア

## 6. 設計から抽出した再利用可能パターン

1. **エフェクト = 最適化問題**(リミッター): 「制約(ハード条件)+
   知覚歪み評価関数 + 近接勾配法」。制約と評価関数を差し替えれば
   デクリッパー、トゥルーピーク制御、位相再構成等に一般化できる。
2. **ラウドネス写像関数によるダイナミクス制御**: コンプレッサーを
   「dB→dB の写像」として定義し、エンベロープ計算と分離する。
3. **楽曲のガウス要約 (mean, cov) と分布距離**: 参照マッチング・音質評価・
   類似検索を同一の統計表現で扱う。
4. **参照駆動 + matching_level 補間**: 目標を絶対値でなく
   「基準統計との距離」で与え、適用強度を連続パラメータ化する。
5. **パラメトリック効果 + ブラックボックス最適化**: 効果をパラメータ空間に
   落とし、評価関数(知覚指標)を最大化する探索(SA/DE/PSO)で自動調整。
6. **解析と変換の分離**: 解析器は JSON(統計)を出力し、変換器はそれを
   入力に取る。パイプラインの各段が疎結合。

これらの抽象を実装した再利用フレームワークが `framework/audiokit`、
他アプリへの適用方法は `docs/PORTING_GUIDE.md` を参照。
