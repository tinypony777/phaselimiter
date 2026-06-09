"""窓関数 (bakuage/window_func.h 相当)。"""
from __future__ import annotations

import numpy as np


def hann(length: int, periodic: bool = True) -> np.ndarray:
    """Hann 窓。GradCore.h は periodic 形 0.5 - 0.5*cos(2*pi*i/N) を使う。"""
    n = np.arange(length)
    denom = length if periodic else max(length - 1, 1)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / denom)


def sqrt_hann(length: int, periodic: bool = True) -> np.ndarray:
    """sqrt(Hann) 窓。STFT 分析合成での COLA (エネルギー保存) 用。

    audio_analyzer の spectrum.h / multiband_histogram.h が使用する。
    """
    return np.sqrt(hann(length, periodic))
