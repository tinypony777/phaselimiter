"""マルチバンド・ラウドネス統計 (auto_mastering5.cpp / multiband_histogram.h の方式)。

理屈:
1. K-weighting 後、400ms ブロック (50% オーバーラップ) を sqrt(Hann) 窓で STFT
2. パワースペクトラムをメル尺度の帯域にまとめ、Mid/Side それぞれ dB 化
   → ブロックごとの「バンドラウドネスベクトル」 (次元 = 2 * band_count)
3. ゲーティングして平均ベクトルと共分散行列を推定
   → 楽曲を 1 つの多変量ガウス分布として要約する

この (mean, cov) 表現が phaselimiter の音質評価 (sound_quality2) や
mastering5 の参照マッチングの基盤。距離はガウス分布間の対称 KL で測る。
他アプリでは「リファレンス楽曲 DB との類似度検索」「自動 EQ ターゲット生成」
などに転用できる。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from ..core.buffer import AudioBuffer
from ..core.processor import Context, Processor, register
from .loudness import k_weighted, LOUDNESS_OFFSET
from ..dsp.windows import sqrt_hann


def hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 1127.0 * np.log(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (np.exp(np.asarray(mel, dtype=np.float64) / 1127.0) - 1.0)


def mel_band_edges(band_count: int, fs: float, low_hz: float = 0.0, high_hz: Optional[float] = None) -> np.ndarray:
    """メル尺度で等分した band_count+1 個の境界周波数 (Hz)。"""
    if high_hz is None:
        high_hz = fs / 2.0
    mel_edges = np.linspace(hz_to_mel(low_hz), hz_to_mel(high_hz), band_count + 1)
    return mel_to_hz(mel_edges)


def multiband_loudness_blocks(
    buffer: AudioBuffer,
    band_count: int = 40,
    block_sec: float = 0.4,
    hop_sec: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """ブロックごとのバンドラウドネスベクトルを返す。

    Returns:
        (vectors, band_edges)
        vectors: (n_blocks, 2*band_count)。ステレオなら前半 Mid / 後半 Side。
                 モノラルなら (n_blocks, band_count)。
    """
    weighted = k_weighted(buffer)
    fs = buffer.sample_rate
    block = int(round(block_sec * fs))
    hop = int(round(hop_sec * fs))
    window = sqrt_hann(block)
    edges = mel_band_edges(band_count, fs)
    freqs = np.fft.rfftfreq(block, 1.0 / fs)
    band_index = np.clip(np.searchsorted(edges, freqs, side="right") - 1, 0, band_count - 1)

    if buffer.channels == 2:
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        signals = [
            (weighted[0] + weighted[1]) * inv_sqrt2,  # mid
            (weighted[0] - weighted[1]) * inv_sqrt2,  # side
        ]
    else:
        signals = [weighted[0]]

    n = buffer.frames
    starts = list(range(0, max(n - block + 1, 1), hop))
    vectors = np.empty((len(starts), band_count * len(signals)))
    norm = 1.0 / (0.5 * block)  # 窓のエネルギー補正 (sqrt(Hann)^2 の平均 = 0.5)
    for bi, s in enumerate(starts):
        for si, sig in enumerate(signals):
            seg = sig[s : s + block]
            if len(seg) < block:
                seg = np.pad(seg, (0, block - len(seg)))
            spec = np.fft.rfft(seg * window)
            power = np.square(np.abs(spec)) * norm
            band_power = np.bincount(band_index, weights=power, minlength=band_count)
            vectors[bi, si * band_count : (si + 1) * band_count] = (
                LOUDNESS_OFFSET + 10.0 * np.log10(band_power + 1e-37)
            )
    return vectors, edges


@dataclass
class GaussianStats:
    """楽曲のガウス分布要約 (mean, cov)。mastering reference の実体。"""

    mean: np.ndarray
    cov: np.ndarray

    @classmethod
    def from_blocks(cls, vectors: np.ndarray, gate_db: float = -70.0) -> "GaussianStats":
        # 全帯域合計ラウドネスが低すぎる (無音) ブロックを除外
        total = 10.0 * np.log10(np.sum(np.power(10.0, vectors / 10.0), axis=1) + 1e-37)
        selected = vectors[total >= gate_db]
        if len(selected) == 0:
            selected = vectors
        mean = np.mean(selected, axis=0)
        centered = selected - mean
        cov = centered.T @ centered / max(len(selected), 1)
        return cls(mean=mean, cov=cov)

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "covariance": self.cov.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "GaussianStats":
        return cls(mean=np.asarray(d["mean"]), cov=np.asarray(d["covariance"]))


def gaussian_symmetric_kl(a: GaussianStats, b: GaussianStats, regularization: float = 1e-3) -> float:
    """2 つのガウス分布間の対称 KL ダイバージェンス。

    sound_quality2 の距離計算に相当する音質類似度。regularization は
    共分散の悪条件対策 (対角に足す)。
    """
    dim = len(a.mean)
    eye = np.eye(dim) * regularization
    ca = a.cov + eye
    cb = b.cov + eye
    ca_inv = np.linalg.inv(ca)
    cb_inv = np.linalg.inv(cb)
    diff = (a.mean - b.mean)[:, None]
    term = 0.5 * float(
        np.trace(cb_inv @ ca) + np.trace(ca_inv @ cb) - 2 * dim + (diff.T @ (ca_inv + cb_inv) @ diff)[0, 0]
    )
    return 0.5 * term  # 対称化平均


@register("analyze_multiband")
class AnalyzeMultiband(Processor):
    """解析プロセッサ: バンド統計 (mean/cov) を ctx["multiband"] に記録する。"""

    def __init__(self, band_count: int = 40, block_sec: float = 0.4, hop_sec: float = 0.2):
        self.band_count = band_count
        self.block_sec = block_sec
        self.hop_sec = hop_sec

    def process(self, buffer: AudioBuffer, ctx: Context) -> AudioBuffer:
        vectors, edges = multiband_loudness_blocks(
            buffer, band_count=self.band_count, block_sec=self.block_sec, hop_sec=self.hop_sec
        )
        stats = GaussianStats.from_blocks(vectors)
        ctx["multiband"] = {
            "band_edges_hz": edges,
            "mean": stats.mean,
            "covariance": stats.cov,
        }
        return buffer
