"""EBU R128 / ITU-R BS.1770 ラウドネス測定。

bakuage/loudness_ebu_r128.h の移植:
- K-weighting → 400ms ブロック (75% オーバーラップ) のパワー平均
- ブロックラウドネス = -0.691 + 10*log10(sum_ch G_i * mean_power_i)
- 2 段ゲーティング: 絶対閾値 -70 LUFS → 相対閾値 (平均 - 10dB)
- Loudness Range (EBU Tech 3342): 相対閾値 -20dB、10%〜95% パーセンタイル幅
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ..core.buffer import AudioBuffer
from ..core.processor import Context, Processor, register
from ..dsp.biquad import apply_biquad_cascade, k_weighting_filters

LOUDNESS_OFFSET = -0.691
ABSOLUTE_GATE_LUFS = -70.0
RELATIVE_GATE_DB = -10.0
BLOCK_SEC = 0.4
HOP_SEC = 0.1

# BS.1770 のチャンネル重み (L, R, C, Ls, Rs)。サラウンド後方は 1.41。
_CHANNEL_WEIGHTS = [1.0, 1.0, 1.0, 1.41, 1.41]


def k_weighted(buffer: AudioBuffer) -> np.ndarray:
    """各チャンネルに K-weighting を適用した (channels, frames) 配列。"""
    filters = k_weighting_filters(buffer.sample_rate)
    return np.stack([apply_biquad_cascade(filters, ch) for ch in buffer.data])


def block_loudness(buffer: AudioBuffer, block_sec: float = BLOCK_SEC, hop_sec: float = HOP_SEC) -> np.ndarray:
    """ブロックごとのラウドネス (LUFS) 列。"""
    weighted = k_weighted(buffer)
    block = int(round(block_sec * buffer.sample_rate))
    hop = int(round(hop_sec * buffer.sample_rate))
    n = buffer.frames
    if n < block:
        # 短すぎる場合は全体を 1 ブロックとして扱う
        starts = [0]
        block = n
    else:
        starts = range(0, n - block + 1, hop)
    values = []
    for s in starts:
        power = 0.0
        for ch in range(buffer.channels):
            g = _CHANNEL_WEIGHTS[ch] if ch < len(_CHANNEL_WEIGHTS) else 1.0
            seg = weighted[ch, s : s + block]
            power += g * float(np.mean(np.square(seg)))
        values.append(LOUDNESS_OFFSET + 10.0 * np.log10(power + 1e-37))
    return np.asarray(values)


def _gated_mean_power(blocks_lufs: np.ndarray, gate_lufs: float) -> Optional[float]:
    selected = blocks_lufs[blocks_lufs >= gate_lufs]
    if len(selected) == 0:
        return None
    return float(np.mean(np.power(10.0, (selected - LOUDNESS_OFFSET) / 10.0)))


def integrated_loudness(buffer: AudioBuffer) -> float:
    """統合ラウドネス (LUFS)。"""
    blocks = block_loudness(buffer)
    mean_power = _gated_mean_power(blocks, ABSOLUTE_GATE_LUFS)
    if mean_power is None:
        return -np.inf
    relative_gate = LOUDNESS_OFFSET + 10.0 * np.log10(mean_power + 1e-37) + RELATIVE_GATE_DB
    mean_power = _gated_mean_power(blocks, max(relative_gate, ABSOLUTE_GATE_LUFS))
    if mean_power is None:
        return -np.inf
    return LOUDNESS_OFFSET + 10.0 * np.log10(mean_power + 1e-37)


def loudness_range(buffer: AudioBuffer, block_sec: float = 3.0, hop_sec: float = 1.0) -> float:
    """LRA (EBU Tech 3342): short-term (3s) 分布の 10-95 パーセンタイル幅。"""
    blocks = block_loudness(buffer, block_sec=block_sec, hop_sec=hop_sec)
    blocks = blocks[blocks >= ABSOLUTE_GATE_LUFS]
    if len(blocks) == 0:
        return 0.0
    mean_power = float(np.mean(np.power(10.0, (blocks - LOUDNESS_OFFSET) / 10.0)))
    gate = LOUDNESS_OFFSET + 10.0 * np.log10(mean_power + 1e-37) - 20.0
    blocks = blocks[blocks >= gate]
    if len(blocks) == 0:
        return 0.0
    return float(np.percentile(blocks, 95) - np.percentile(blocks, 10))


@register("analyze_loudness")
class AnalyzeLoudness(Processor):
    """解析プロセッサ: loudness / loudness_range / peak を ctx に記録する。"""

    def __init__(self, with_range: bool = True):
        self.with_range = with_range

    def process(self, buffer: AudioBuffer, ctx: Context) -> AudioBuffer:
        ctx["loudness"] = integrated_loudness(buffer)
        ctx["peak_db"] = buffer.peak_db()
        ctx["rms_db"] = buffer.rms_db()
        if self.with_range:
            ctx["loudness_range"] = loudness_range(buffer)
        return buffer


@register("loudness_normalize")
class LoudnessNormalize(Processor):
    """統合ラウドネスを target_lufs に合わせるゲイン段。

    phaselimiter main.cpp の reference_mode="loudness" + reference に相当。
    """

    def __init__(self, target_lufs: float = -9.0):
        self.target_lufs = target_lufs

    def process(self, buffer: AudioBuffer, ctx: Context) -> AudioBuffer:
        current = integrated_loudness(buffer)
        gain_db = self.target_lufs - current if np.isfinite(current) else 0.0
        ctx["normalize_gain_db"] = gain_db
        out = buffer.copy()
        out.data *= 10.0 ** (gain_db / 20.0)
        return out


@register("peak_normalize")
class PeakNormalize(Processor):
    """サンプルピークを target_db に正規化 (main.cpp の NormalizeWave 相当)。"""

    def __init__(self, target_db: float = 0.0):
        self.target_db = target_db

    def process(self, buffer: AudioBuffer, ctx: Context) -> AudioBuffer:
        peak = buffer.peak()
        out = buffer.copy()
        if peak > 0:
            out.data *= 10.0 ** (self.target_db / 20.0) / peak
        return out
