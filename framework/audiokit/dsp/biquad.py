"""Biquad IIR フィルタと K-weighting (ITU-R BS.1770 / EBU R128)。

bakuage/biquad_iir_filter.h + loudness_filter.h 相当。
bakuage は 48kHz 規定の係数を双一次変換でサンプルレート変換するが、
ここでは RBJ Audio EQ Cookbook 式で任意レートに直接設計する
(係数パラメータは BS.1770 のアナログプロトタイプに合わせた既知の値)。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


@dataclass
class Biquad:
    """正規化済み係数 (a0=1) の 2 次 IIR。"""

    b0: float
    b1: float
    b2: float
    a1: float
    a2: float

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Direct Form II transposed。x: (frames,)"""
        y = np.empty_like(x)
        z1 = 0.0
        z2 = 0.0
        b0, b1, b2, a1, a2 = self.b0, self.b1, self.b2, self.a1, self.a2
        for i in range(len(x)):
            xi = x[i]
            yi = b0 * xi + z1
            z1 = b1 * xi - a1 * yi + z2
            z2 = b2 * xi - a2 * yi
            y[i] = yi
        return y


def high_shelf(fs: float, f0: float, gain_db: float, q: float) -> Biquad:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2.0 * q)
    cos_w0 = np.cos(w0)
    sqrt_a = np.sqrt(a)
    b0 = a * ((a + 1) + (a - 1) * cos_w0 + 2 * sqrt_a * alpha)
    b1 = -2 * a * ((a - 1) + (a + 1) * cos_w0)
    b2 = a * ((a + 1) + (a - 1) * cos_w0 - 2 * sqrt_a * alpha)
    a0 = (a + 1) - (a - 1) * cos_w0 + 2 * sqrt_a * alpha
    a1 = 2 * ((a - 1) - (a + 1) * cos_w0)
    a2 = (a + 1) - (a - 1) * cos_w0 - 2 * sqrt_a * alpha
    return Biquad(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)


def highpass(fs: float, f0: float, q: float) -> Biquad:
    w0 = 2.0 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2.0 * q)
    cos_w0 = np.cos(w0)
    b0 = (1 + cos_w0) / 2
    b1 = -(1 + cos_w0)
    b2 = (1 + cos_w0) / 2
    a0 = 1 + alpha
    a1 = -2 * cos_w0
    a2 = 1 - alpha
    return Biquad(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)


# BS.1770 の K-weighting アナログプロトタイプに対応する設計パラメータ。
# (48kHz 規定係数を任意レートへ展開する際の標準値)
_K_SHELF_F0 = 1681.974450955533
_K_SHELF_GAIN_DB = 3.999843853973347
_K_SHELF_Q = 0.7071752369554196
_K_HIGHPASS_F0 = 38.13547087602444
_K_HIGHPASS_Q = 0.5003270373238773


def k_weighting_filters(fs: float) -> List[Biquad]:
    """K-weighting = 高域シェルフ (頭部音響効果) + ハイパス (RLB)。"""
    return [
        high_shelf(fs, _K_SHELF_F0, _K_SHELF_GAIN_DB, _K_SHELF_Q),
        highpass(fs, _K_HIGHPASS_F0, _K_HIGHPASS_Q),
    ]


def apply_biquad_cascade(filters: Sequence[Biquad], x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64)
    for f in filters:
        y = f.apply(y)
    return y
