"""フレーム分割 / オーバーラップ加算ユーティリティ。"""
from __future__ import annotations

import numpy as np


def frame_signal(x: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    """(n_frames, frame_len) のビューを返す (コピーなし、書き込み禁止)。

    端数は切り捨てる。呼び出し側で必要に応じてパディングすること。
    """
    if len(x) < frame_len:
        return np.empty((0, frame_len), dtype=x.dtype)
    n_frames = 1 + (len(x) - frame_len) // hop
    shape = (n_frames, frame_len)
    strides = (x.strides[0] * hop, x.strides[0])
    return np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides, writeable=False)


def overlap_add(frames: np.ndarray, hop: int, total_len: int) -> np.ndarray:
    """(n_frames, frame_len) を hop ずらしで加算合成する。"""
    n_frames, frame_len = frames.shape
    out = np.zeros(total_len, dtype=frames.dtype)
    for j in range(n_frames):
        start = j * hop
        out[start : start + frame_len] += frames[j]
    return out
