"""ラウドネス写像型コンプレッサー。

bakuage/compressor_filter.h + auto_mastering.cpp の LoudnessMapping の移植。

設計上のポイント (このリポジトリの圧縮系すべてに共通する型):
- ゲイン計算は「現在のラウドネス (dB) → あるべきラウドネス (dB)」の
  *写像関数* として定義する。比率・閾値・メイクアップを 1 つの関数に畳む。
- エンベロープは K-weighting 後のパワーを 1 次ローパス (時定数 mean_sec)
  で平滑化したもの。アタック/リリースを分けないシンプルな対称平滑。
- パラレルコンプレッション: 圧縮後とゲイン補正のみのドライを
  dB ドメインでエネルギー混合 20*log10(0.5*10^(y/20) + 0.5*10^(z/20))
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ..core.buffer import AudioBuffer
from ..core.processor import Context, Processor, register
from ..dsp.biquad import apply_biquad_cascade, k_weighting_filters

LOUDNESS_OFFSET = -0.691


@dataclass
class LoudnessMapping:
    """auto_mastering.cpp の LoudnessMapping と同じ折れ線写像。

    threshold 以上: y = (x - original_mean) * inv_ratio + target_mean
    threshold 未満: 上記直線の threshold での値との差を一定ゲインとして加算
    parallel=True: ドライ (単純ゲイン z = x + (target_mean - original_mean))
                   とエネルギー混合
    """

    threshold: float
    original_mean: float
    target_mean: float
    inv_ratio: float  # 1/比率。1 で無圧縮、0 で完全平坦化
    parallel: bool = True

    def __call__(self, x: float) -> float:
        if x >= self.threshold:
            y = (x - self.original_mean) * self.inv_ratio + self.target_mean
        else:
            gain = (self.threshold - self.original_mean) * self.inv_ratio + self.target_mean - self.threshold
            y = x + gain
        if self.parallel:
            z = x + (self.target_mean - self.original_mean)
            return 20.0 * np.log10(0.5 * 10.0 ** (y / 20.0) + 0.5 * 10.0 ** (z / 20.0) + 1e-37)
        return y

    def map_array(self, x: np.ndarray) -> np.ndarray:
        y = np.where(
            x >= self.threshold,
            (x - self.original_mean) * self.inv_ratio + self.target_mean,
            x + ((self.threshold - self.original_mean) * self.inv_ratio + self.target_mean - self.threshold),
        )
        if self.parallel:
            z = x + (self.target_mean - self.original_mean)
            return 20.0 * np.log10(0.5 * 10.0 ** (y / 20.0) + 0.5 * 10.0 ** (z / 20.0) + 1e-37)
        return y


def loudness_envelope(buffer: AudioBuffer, mean_sec: float = 0.2) -> np.ndarray:
    """瞬時ラウドネス (dB) エンベロープ。

    K-weighting → チャンネル合算パワー → 1 次ローパス → dB。
    CompressorFilter のエンベロープ計算に相当。
    """
    filters = k_weighting_filters(buffer.sample_rate)
    power = np.zeros(buffer.frames)
    for ch in range(buffer.channels):
        w = apply_biquad_cascade(filters, buffer.data[ch])
        power += np.square(w)
    power /= max(buffer.channels, 1)
    # 1 次ローパス (指数移動平均)。時定数 mean_sec。
    a = np.exp(-1.0 / (mean_sec * buffer.sample_rate))
    smoothed = np.empty_like(power)
    acc = power[0] if len(power) else 0.0
    for i in range(len(power)):
        acc = a * acc + (1.0 - a) * power[i]
        smoothed[i] = acc
    return LOUDNESS_OFFSET + 10.0 * np.log10(smoothed + 1e-37)


class LoudnessCompressor:
    """写像関数を受け取る汎用コンプレッサー (全チャンネル連動)。"""

    def __init__(self, mapping: Callable[[np.ndarray], np.ndarray], mean_sec: float = 0.2):
        self.mapping = mapping
        self.mean_sec = mean_sec

    def apply(self, buffer: AudioBuffer) -> AudioBuffer:
        env = loudness_envelope(buffer, self.mean_sec)
        mapped = self.mapping(env) if not isinstance(self.mapping, LoudnessMapping) else self.mapping.map_array(env)
        gain_db = mapped - env
        gain = np.power(10.0, gain_db / 20.0)
        return AudioBuffer(buffer.data * gain[np.newaxis, :], buffer.sample_rate)


@register("pre_compression")
class PreCompression(Processor):
    """リミッター前の軽い圧縮 (pre_compression.cpp 相当)。

    統合ラウドネス + threshold_db を超える部分だけ 1:inf で抑える
    LimitingLoudnessMapping を簡略化した実装。
    """

    def __init__(self, threshold_db: float = 6.0, mean_sec: float = 0.2):
        self.threshold_db = threshold_db
        self.mean_sec = mean_sec

    def process(self, buffer: AudioBuffer, ctx: Context) -> AudioBuffer:
        from ..analysis.loudness import integrated_loudness

        loudness = integrated_loudness(buffer)
        if not np.isfinite(loudness):
            return buffer
        threshold = loudness + self.threshold_db

        def limiting_mapping(x: np.ndarray) -> np.ndarray:
            return np.minimum(x, threshold)

        comp = LoudnessCompressor(limiting_mapping, mean_sec=self.mean_sec)
        ctx["pre_compression"] = {"threshold_lufs": threshold}
        return comp.apply(buffer)
