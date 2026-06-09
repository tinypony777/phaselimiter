"""AudioBuffer: フレームワーク全体で受け渡す不変条件付きオーディオコンテナ。

phaselimiter の C++ コードは `std::vector<float>` のインターリーブ波形と
sample_rate を別々に引き回している。これを「波形 + サンプルレート」を 1 つの
値オブジェクトに束ね、(channels, frames) の float64 planar 配列に統一する。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AudioBuffer:
    """(channels, frames) の float64 配列 + サンプルレート。"""

    data: np.ndarray
    sample_rate: int

    def __post_init__(self):
        data = np.asarray(self.data, dtype=np.float64)
        if data.ndim == 1:
            data = data[np.newaxis, :]
        if data.ndim != 2:
            raise ValueError("data must be 1D (mono) or 2D (channels, frames)")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.data = data

    @property
    def channels(self) -> int:
        return self.data.shape[0]

    @property
    def frames(self) -> int:
        return self.data.shape[1]

    @property
    def duration(self) -> float:
        return self.frames / self.sample_rate

    def copy(self) -> "AudioBuffer":
        return AudioBuffer(self.data.copy(), self.sample_rate)

    def peak(self) -> float:
        """サンプルピークの絶対値 (線形)。"""
        if self.frames == 0:
            return 0.0
        return float(np.max(np.abs(self.data)))

    def peak_db(self) -> float:
        return 20.0 * np.log10(self.peak() + 1e-37)

    def rms_db(self) -> float:
        mean_sq = float(np.mean(np.square(self.data))) if self.frames else 0.0
        return 10.0 * np.log10(mean_sq + 1e-37)

    def to_mid_side(self) -> "AudioBuffer":
        """Mid/Side 変換 (エネルギー保存: 1/sqrt(2) 規約)。

        bakuage の各所 (ms_compressor_filter.h, multiband_histogram.h) と同じ
        mid = (L+R)/sqrt(2), side = (L-R)/sqrt(2) を使う。
        """
        if self.channels != 2:
            raise ValueError("mid/side requires stereo")
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        mid = (self.data[0] + self.data[1]) * inv_sqrt2
        side = (self.data[0] - self.data[1]) * inv_sqrt2
        return AudioBuffer(np.stack([mid, side]), self.sample_rate)

    @staticmethod
    def from_mid_side(ms: "AudioBuffer") -> "AudioBuffer":
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        left = (ms.data[0] + ms.data[1]) * inv_sqrt2
        right = (ms.data[0] - ms.data[1]) * inv_sqrt2
        return AudioBuffer(np.stack([left, right]), ms.sample_rate)
