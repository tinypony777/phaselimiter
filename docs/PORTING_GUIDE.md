# 他のオーディオアプリケーションへの設計適用ガイド

phaselimiter のバックエンド設計を別のオーディオアプリケーションで再利用する
ための実践ガイド。リファレンス実装は `framework/audiokit`(Python + numpy、
依存最小)。アルゴリズムの出典と理論は
`docs/AUDIO_PROCESSING_ANALYSIS.md` を参照。

## 1. 対応表: C++ 実装 → フレームワーク抽象

| phaselimiter (C++) | audiokit | 抽象化の内容 |
|---|---|---|
| main.cpp の固定処理チェーン | `core/pipeline.py` `Pipeline` | JSON/dict から組み立てる宣言的チェーン |
| 各処理段 (関数呼び出し) | `core/processor.py` `Processor` + `@register` | 統一 I/F + プラグイン登録 |
| 解析 JSON (audio_analyzer) | `Context` | 実行中に解析結果を共有、`report()` で JSON 化 |
| GradCore.h 評価関数 | `effects/limiter.py` `MultiResSpectralObjective` | マルチ解像度 STFT 知覚歪み + 解析的勾配 |
| GradCalculator.h FISTA | `effects/limiter.py` `FistaLimiter` | 近接勾配法 + noise アニーリング + 直線探索 |
| compressor_filter.h + LoudnessMapping | `effects/compressor.py` | 「dB→dB 写像」+ エンベロープの分離 |
| auto_mastering.cpp (classic) | `effects/mastering.py` `ReferenceMastering` | FIR バンク + 帯域別ラウドネスマッチング |
| mastering_reference.json / create_reference.py | `build_band_reference()` | 任意楽曲から参照統計を生成 |
| loudness_ebu_r128.h | `analysis/loudness.py` | BS.1770 ゲーティング付きラウドネス |
| multiband_histogram.h / sound_quality2 | `analysis/multiband.py` | 楽曲のガウス要約 (mean, cov) + 対称 KL 距離 |
| fir_design.h (Kaiser 窓法) | `dsp/fir.py` | 線形位相バンドパス設計 |
| loudness_filter.h (K-weighting) | `dsp/biquad.py` | 任意レートで直接設計 |

## 2. 基本の使い方

```python
from audiokit import AudioBuffer, Pipeline

pipeline = Pipeline.from_config({
    "pipeline": [
        {"type": "analyze_loudness"},
        {"type": "loudness_normalize", "target_lufs": -14.0},
        {"type": "fista_limiter", "ceiling_db": -1.0},
    ]
})
out, ctx = pipeline.run(AudioBuffer(samples, 44100))
print(ctx.report())   # 解析レポート (JSON 化可能)
```

独自プロセッサの追加(プラグイン機構):

```python
from audiokit import Processor, register

@register("deesser")
class DeEsser(Processor):
    def __init__(self, threshold_db=-20.0):
        self.threshold_db = threshold_db
    def process(self, buffer, ctx):
        ...  # 新しい AudioBuffer を返す
```

登録すれば設定 JSON から `{"type": "deesser", "threshold_db": -18}` で使える。

## 3. 適用レシピ

### 3.1 ポッドキャスト/配信向けノーマライザ
ラウドネス正規化 + 上限制御だけ欲しい場合:

```json
{"pipeline": [
  {"type": "analyze_loudness"},
  {"type": "pre_compression", "threshold_db": 4.0},
  {"type": "loudness_normalize", "target_lufs": -16.0},
  {"type": "fista_limiter", "ceiling_db": -1.0, "max_iter1": 50}
]}
```

### 3.2 「この曲っぽくする」リファレンスマスタリング
基準楽曲から統計を作り、ターゲットに適用:

```python
from audiokit.effects.mastering import build_band_reference, save_band_reference
refs = build_band_reference(reference_song)      # 基準楽曲の帯域統計
save_band_reference(refs, "my_reference.json")
# パイプラインで {"type": "reference_mastering", "reference": "my_reference.json",
#                "matching_level": 0.7}
```

`matching_level` は phaselimiter と同じ「現状維持(0)〜完全一致(1)」の補間。

### 3.3 楽曲類似検索 / 自動ジャンル別ターゲット
楽曲をガウス分布 (mean, cov) に要約し、分布距離で比較する:

```python
from audiokit.analysis.multiband import (
    multiband_loudness_blocks, GaussianStats, gaussian_symmetric_kl)
va, _ = multiband_loudness_blocks(song_a)
vb, _ = multiband_loudness_blocks(song_b)
d = gaussian_symmetric_kl(GaussianStats.from_blocks(va),
                          GaussianStats.from_blocks(vb))
```

sound_quality2 と同じ発想で、参照 DB の最近傍から品質スコアや
推奨ターゲットを導ける。

### 3.4 最適化型エフェクトの新設(リミッター以外への一般化)
`FistaLimiter` の構造は「制約への射影 (prox)」と「評価関数」の 2 点だけで
成立している。差し替え例:

| アプリ | prox (制約) | 評価関数 |
|---|---|---|
| デクリッパー | 観測値が非クリップ域のサンプルを固定 | 同じ知覚歪み (src=クリップ波形) |
| トゥルーピークリミッター | オーバーサンプル域で clip | 同じ |
| ドライバ保護 (小型スピーカー) | 変位モデルの上限 | 同じ |
| 位相復元 / 波形合成 | 任意の振幅マスク | 振幅項のみ (w1=0) |

`MultiResSpectralObjective` の重み (`w1`/`w2`/`base`) は心理音響モデルの
プラグインポイント。例えばラウドネスカーブ重みへの差し替えが容易。

### 3.5 リアルタイム化の指針
リファレンス実装はオフライン前提(C++ 原典もファイル単位)。実時間化する
場合は原典の構造に倣う:
- マルチ解像度を窓長上限で打ち切る(レイテンシ = max_win)
- `GradCalculator` のタスク分割(ブロック独立性)をそのままブロック処理に
- SIMD/GPU 化は評価関数+勾配(FFT と要素演算のみ)に集中すればよい

## 4. 設計原則(チェックリスト)

新しいオーディオアプリを設計するとき、このリポジトリから引き継ぐべき原則:

1. **処理段は Processor に統一し、設定はデータ(JSON)にする** —
   実験・AB比較・プリセット配布が容易になる。
2. **dB 写像とエンベロープを分離する** — コンプレッサー系は全て
   LoudnessMapping パターンで書ける。
3. **「目標」は参照統計 + 適用強度で表す** — 絶対値ハードコードを避ける。
4. **品質はハード制約、好みは評価関数** — 守るべき条件 (ピーク上限) は
   prox/制約に、知覚的な良し悪しは評価関数に置き、最適化で解く。
5. **解析結果は構造化データとして残す** — Context/JSON が UI・DB・
   後段処理の共通言語になる。
6. **検証は数値で** — 勾配は数値微分と照合 (`tests/test_grad.py`)、
   ラウドネスは規格の既知値 (997Hz 正弦波 = −3.01 LUFS) と照合。

## 5. フレームワークの制限

- リファレンス実装であり、速度は C++ 原典に劣る(実測: 6 秒ステレオの
  フルチェーンで約 40 秒、リミッター既定 max_win=4096)。
- mastering2/3/5(mel ゲイン、SA/DE 最適化)は未移植。ただし 3.4 の
  パターンと `analysis/multiband.py` の統計表現で同型に構成できる。
- 内部/外部オーバーサンプリング、true peak ceiling は未実装
  (`ceiling_mode=peak` 相当のみ)。
