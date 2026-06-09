"""FIR 設計 (bakuage/fir_design.h 相当)。

CalculateBandPassFir と同じ「理想帯域通過の逆 FFT × Kaiser 窓」方式。
線形位相 (対称) なので、同一長のフィルタ群でバンド分割すれば
全帯域の群遅延が揃い、単純加算で再合成できる。
auto_mastering.cpp のマルチバンド処理はこの性質に依存している。
"""
from __future__ import annotations

import numpy as np


def bandpass_fir(low_freq: float, high_freq: float, fs: float, taps: int, beta: float = 7.0) -> np.ndarray:
    """理想帯域通過 (low_freq..high_freq Hz) の窓関数法 FIR。taps は奇数推奨。"""
    if taps % 2 == 0:
        taps += 1
    n = np.arange(taps) - (taps - 1) / 2.0
    f1 = low_freq / fs
    f2 = high_freq / fs
    # 理想 BPF のインパルス応答: 2*f2*sinc(2*f2*n) - 2*f1*sinc(2*f1*n)
    h = 2.0 * f2 * np.sinc(2.0 * f2 * n) - 2.0 * f1 * np.sinc(2.0 * f1 * n)
    return h * np.kaiser(taps, beta)


def filter_linear_phase(h: np.ndarray, x: np.ndarray) -> np.ndarray:
    """線形位相 FIR を群遅延補正付きで適用 (出力長 = 入力長)。"""
    delay = (len(h) - 1) // 2
    y = np.convolve(x, h)
    return y[delay : delay + len(x)]
