"""EBU R128 ラウドネス測定の検証。

BS.1770 の既知の基準値: 997Hz フルスケール正弦波 (片チャンネル) は
約 -3.01 LUFS になる。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from audiokit import AudioBuffer
from audiokit.analysis.loudness import integrated_loudness
from audiokit.analysis.multiband import (
    GaussianStats,
    gaussian_symmetric_kl,
    multiband_loudness_blocks,
)


def test_997hz_sine_reference_level():
    fs = 48000
    t = np.arange(int(fs * 2.0)) / fs
    sine = np.sin(2 * np.pi * 997.0 * t)
    stereo = np.stack([sine, np.zeros_like(sine)])
    lufs = integrated_loudness(AudioBuffer(stereo, fs))
    assert abs(lufs - (-3.01)) < 0.5, f"expected ~-3.01 LUFS, got {lufs}"


def test_gain_linearity():
    fs = 44100
    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.1, (2, fs * 2))
    buf = AudioBuffer(x, fs)
    l1 = integrated_loudness(buf)
    l2 = integrated_loudness(AudioBuffer(x * 10 ** (-6.0 / 20.0), fs))
    assert abs((l1 - l2) - 6.0) < 0.2  # ゲイン -6dB でラウドネスも -6


def test_multiband_stats_distance():
    fs = 44100
    rng = np.random.default_rng(3)
    n = fs * 2
    # ホワイトノイズ vs ローパス気味ノイズで分布が分かれることを確認
    white = rng.normal(0, 0.1, (2, n))
    kernel = np.ones(8) / 8.0
    lowpass = np.stack([np.convolve(white[ch], kernel, mode="same") for ch in range(2)])

    va, _ = multiband_loudness_blocks(AudioBuffer(white, fs), band_count=10)
    vb, _ = multiband_loudness_blocks(AudioBuffer(lowpass, fs), band_count=10)
    sa = GaussianStats.from_blocks(va)
    sb = GaussianStats.from_blocks(vb)

    d_self = gaussian_symmetric_kl(sa, sa)
    d_cross = gaussian_symmetric_kl(sa, sb)
    assert d_self < 1e-9
    assert d_cross > d_self + 1.0


if __name__ == "__main__":
    test_997hz_sine_reference_level()
    test_gain_linearity()
    test_multiband_stats_distance()
    print("OK")
