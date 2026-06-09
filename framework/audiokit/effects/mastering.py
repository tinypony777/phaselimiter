"""リファレンスベース自動マスタリング (auto_mastering.cpp "classic" の方式)。

理屈:
1. 楽曲を線形位相 FIR バンクで周波数帯に分割する (全帯域同一タップ数なので
   群遅延が揃い、単純加算で完全再合成に近い)
2. 各帯域でブロックラウドネスの平均 (original_mean) と標準偏差を測る
3. リファレンス統計 (基準楽曲群の帯域ごとの loudness / loudness_range) と
   matching_level で線形補間したターゲットを決める:
       target_mean   = lerp(original_mean, ref_mean_adjusted, matching_level)
       inv_ratio     = min(1, target_stddev / original_stddev)
   ref_mean_adjusted は「リファレンスの帯域バランス」を「この曲の全体音量」
   に合わせて平行移動したもの (絶対音量ではなく相対バランスを合わせる)
4. 帯域ごとに LoudnessMapping コンプレッサー (パラレル) を適用して合算

リファレンス統計は build_band_reference() で任意の基準楽曲から生成できる。
これが resource/mastering_reference.json / script/create_reference.py の機構の
再利用可能版で、ジャンル別ターゲットや「この曲っぽくする」機能に転用できる。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from ..core.buffer import AudioBuffer
from ..core.processor import Context, Processor, register
from ..dsp.fir import bandpass_fir, filter_linear_phase
from .compressor import LoudnessCompressor, LoudnessMapping
from ..analysis.loudness import block_loudness


@dataclass
class BandReference:
    low_freq: float
    high_freq: float
    loudness: float        # 帯域ラウドネス平均 (基準楽曲)
    loudness_range: float  # 帯域ラウドネス標準偏差相当


DEFAULT_BAND_EDGES = [0.0, 150.0, 400.0, 1000.0, 2500.0, 6000.0, 20000.0]


def _band_buffer(buffer: AudioBuffer, low: float, high: float, taps: int) -> AudioBuffer:
    fs = buffer.sample_rate
    h = bandpass_fir(low, min(high, fs / 2 * 0.999), fs, taps)
    data = np.stack([filter_linear_phase(h, ch) for ch in buffer.data])
    return AudioBuffer(data, fs)


def _band_stats(band: AudioBuffer) -> tuple:
    blocks = block_loudness(band)
    valid = blocks[blocks > -70.0]
    if len(valid) == 0:
        valid = blocks
    return float(np.mean(valid)), float(np.std(valid) + 1e-12)


def build_band_reference(
    buffer: AudioBuffer,
    band_edges: Sequence[float] = DEFAULT_BAND_EDGES,
    taps: int = 1023,
) -> List[BandReference]:
    """基準楽曲から帯域リファレンス統計を生成する (create_reference.py 相当)。"""
    refs = []
    for low, high in zip(band_edges[:-1], band_edges[1:]):
        band = _band_buffer(buffer, low, high, taps)
        mean, std = _band_stats(band)
        refs.append(BandReference(low, high, mean, std))
    return refs


def save_band_reference(refs: List[BandReference], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump([r.__dict__ for r in refs], f, indent=2)


def load_band_reference(path: str) -> List[BandReference]:
    with open(path, "r", encoding="utf-8") as f:
        return [BandReference(**d) for d in json.load(f)]


@register("reference_mastering")
class ReferenceMastering(Processor):
    """マルチバンド・ラウドネスマッチング。

    reference: BandReference のリスト、または JSON パス。
    省略時はリファレンスなし (帯域バランス維持、ダイナミクスのみ整える)。
    """

    def __init__(
        self,
        reference=None,
        matching_level: float = 1.0,
        taps: int = 1023,
        mean_sec: float = 0.2,
        parallel: bool = True,
    ):
        if isinstance(reference, str):
            reference = load_band_reference(reference)
        elif reference and isinstance(reference[0], dict):
            reference = [BandReference(**d) for d in reference]
        self.reference: Optional[List[BandReference]] = reference
        self.matching_level = matching_level
        self.taps = taps
        self.mean_sec = mean_sec
        self.parallel = parallel

    def process(self, buffer: AudioBuffer, ctx: Context) -> AudioBuffer:
        if self.reference is None:
            edges = DEFAULT_BAND_EDGES
            refs = None
        else:
            edges = [self.reference[0].low_freq] + [r.high_freq for r in self.reference]
            refs = self.reference

        # この曲とリファレンスの全帯域平均の差 (帯域バランスを相対比較するための補正)
        band_buffers = []
        originals = []
        for low, high in zip(edges[:-1], edges[1:]):
            band = _band_buffer(buffer, low, high, self.taps)
            band_buffers.append(band)
            originals.append(_band_stats(band))
        offset = 0.0
        if refs is not None:
            offset = float(np.mean([o[0] for o in originals]) - np.mean([r.loudness for r in refs]))

        out = np.zeros_like(buffer.data)
        report = []
        for i, band in enumerate(band_buffers):
            original_mean, original_std = originals[i]
            if refs is not None:
                ref_mean = refs[i].loudness + offset
                ref_std = refs[i].loudness_range
            else:
                ref_mean, ref_std = original_mean, original_std

            target_mean = original_mean + (ref_mean - original_mean) * self.matching_level
            target_std = original_std + (ref_std - original_std) * self.matching_level
            inv_ratio = float(np.clip(target_std / original_std, 0.0, 1.0))

            mapping = LoudnessMapping(
                threshold=original_mean - 40.0,
                original_mean=original_mean,
                target_mean=target_mean,
                inv_ratio=inv_ratio,
                parallel=self.parallel,
            )
            comp = LoudnessCompressor(mapping, mean_sec=self.mean_sec)
            out += comp.apply(band).data
            report.append(
                {
                    "low_freq": edges[i],
                    "high_freq": edges[i + 1],
                    "original_mean": original_mean,
                    "target_mean": target_mean,
                    "inv_ratio": inv_ratio,
                }
            )
        ctx["mastering_bands"] = report
        return AudioBuffer(out, buffer.sample_rate)
