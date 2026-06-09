# audiokit — phaselimiter 設計の再利用フレームワーク

phaselimiter の C++ バックエンドを精読し、そのオーディオ処理設計
(理論・手順・手法)を**他のオーディオアプリケーションでも組めるように**
抽象化したリファレンスフレームワークです。Python + numpy のみで動作します。

- 調査レポート(理論・アルゴリズムの出典): `../docs/AUDIO_PROCESSING_ANALYSIS.md`
- 他アプリへの適用ガイド(レシピ集): `../docs/PORTING_GUIDE.md`

## 構成

```
audiokit/
  core/        AudioBuffer / Processor / Context / Pipeline / プラグインレジストリ
  dsp/         窓関数、biquad + K-weighting、Kaiser FIR 設計、フレーム処理
  analysis/    EBU R128 ラウドネス、マルチバンド統計 (mean/cov) + 分布距離
  effects/     FISTA リミッター(GradCore/GradCalculator 移植)、
               LoudnessMapping コンプレッサー、リファレンスマスタリング
  presets/     宣言的パイプライン定義の例
examples/      WAV 入出力のデモ CLI
tests/         数値微分による勾配検証、規格基準値によるラウドネス検証 ほか
```

## クイックスタート

```bash
pip install numpy
cd framework
python3 examples/master_file.py ../test_data/test2.wav /tmp/out.wav
```

コードから:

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
```

## テスト

```bash
cd framework
python3 tests/test_grad.py       # 評価関数勾配 vs 数値微分
python3 tests/test_limiter.py    # 制約充足 + ハードクリップ比の品質
python3 tests/test_loudness.py   # 997Hz 正弦波 = -3.01 LUFS 等
python3 tests/test_pipeline.py   # 宣言的構成とプラグイン登録
```

(pytest でも実行可能: `pytest tests/`)

## 設計のポイント

1. **リミッター = 制約付き最適化**: `|x| ≤ ceiling` への射影を近接作用素、
   マルチ解像度 STFT 知覚歪みを評価関数とした FISTA。C++ 原典の
   noise アニーリング・モーメンタム制御・直線探索を忠実に移植し、
   勾配は数値微分で検証済み。
2. **コンプレッサー = dB→dB 写像**: LoudnessMapping(閾値・比率・パラレル
   混合)とエンベロープ(K-weighting + 1次ローパス)を分離。
3. **目標 = 参照統計 × 適用強度**: 帯域ラウドネス統計やガウス要約
   (mean, cov)を基準楽曲から生成し、matching_level で補間。
4. **パイプライン = データ**: 処理チェーンは JSON で宣言し、`@register` で
   独自プロセッサを追加できる。
