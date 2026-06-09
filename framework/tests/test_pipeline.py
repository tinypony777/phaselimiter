"""宣言的パイプライン機構と拡張 (プラグイン登録) の検証。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from audiokit import AudioBuffer, Context, Pipeline, Processor, register
from audiokit.analysis.loudness import integrated_loudness


def make_loud_signal(fs=44100, sec=1.5):
    t = np.arange(int(fs * sec)) / fs
    x = 0.9 * np.sin(2 * np.pi * 220 * t) + 0.4 * np.sin(2 * np.pi * 3000 * t)
    return AudioBuffer(np.stack([x, x * 0.9]), fs)


def test_declarative_pipeline():
    config = {
        "pipeline": [
            {"type": "analyze_loudness", "with_range": False},
            {"type": "loudness_normalize", "target_lufs": -10.0},
            {
                "type": "fista_limiter",
                "ceiling_db": -1.0,
                "min_win": 256,
                "max_win": 1024,
                "max_iter1": 20,
                "max_iter2": 80,
            },
        ]
    }
    pipeline = Pipeline.from_config(config)
    out, ctx = pipeline.run(make_loud_signal())

    assert "loudness" in ctx
    assert "normalize_gain_db" in ctx
    # 出力はシーリング以下
    assert out.peak_db() <= -1.0 + 0.01
    # 正規化後ラウドネスはターゲット近傍 (リミッターで多少下がる)
    final = integrated_loudness(out)
    assert -14.0 < final < -8.0


def test_custom_processor_plugin():
    @register("test_gain")
    class TestGain(Processor):
        def __init__(self, gain_db: float = 0.0):
            self.gain_db = gain_db

        def process(self, buffer, ctx):
            out = buffer.copy()
            out.data *= 10 ** (self.gain_db / 20.0)
            ctx["test_gain_applied"] = self.gain_db
            return out

    pipeline = Pipeline.from_config([{"type": "test_gain", "gain_db": -6.0}])
    buf = make_loud_signal()
    out, ctx = pipeline.run(buf)
    assert ctx["test_gain_applied"] == -6.0
    assert abs(out.peak() - buf.peak() * 10 ** (-6.0 / 20.0)) < 1e-12


def test_context_report_is_json_safe():
    import json

    pipeline = Pipeline.from_config([{"type": "analyze_multiband", "band_count": 8}])
    _, ctx = pipeline.run(make_loud_signal(sec=1.0))
    json.dumps(ctx.report())  # 例外が出ないこと


if __name__ == "__main__":
    test_declarative_pipeline()
    test_custom_processor_plugin()
    test_context_report_is_json_safe()
    print("OK")
