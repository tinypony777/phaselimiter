"""FISTA リミッターの動作検証。

- 出力が必ず |x| <= 1 (制約充足)
- ハードクリップよりも原音への忠実度 (評価関数値) が良いこと
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from audiokit.effects.limiter import FistaLimiter, MultiResSpectralObjective


def make_test_signal(n=8192, fs=44100):
    t = np.arange(n) / fs
    x = (
        0.9 * np.sin(2 * np.pi * 60 * t)
        + 0.5 * np.sin(2 * np.pi * 1000 * t + 0.3)
        + 0.3 * np.sin(2 * np.pi * 4000 * t + 1.1)
    )
    # ピークが 1 を超える区間を作る
    envelope = 1.0 + 0.8 * (np.sin(2 * np.pi * 2 * t) > 0)
    return (x * envelope)[np.newaxis, :]


def test_limiter_constraint_and_quality():
    fs = 44100
    src = make_test_signal(fs=fs)
    assert np.max(np.abs(src)) > 1.2

    limiter = FistaLimiter(min_win=256, max_win=2048, max_iter1=30, max_iter2=120)
    limited, result = limiter.limit(src, fs)

    # 制約: ±1 以内
    assert np.max(np.abs(limited)) <= 1.0 + 1e-9
    assert result.iterations >= 1

    # 品質: ハードクリップより評価関数値 (心理音響歪み) が小さい
    obj = MultiResSpectralObjective(src, fs, min_win=256, max_win=2048)
    noise = 1e-6
    eval_limited, _ = obj.eval_grad(limited, noise, with_grad=False)
    eval_clipped, _ = obj.eval_grad(np.clip(src, -1, 1), noise, with_grad=False)
    assert eval_limited < eval_clipped, (
        f"limited={eval_limited} should beat hard clip={eval_clipped}"
    )


def test_limiter_noop_below_ceiling():
    fs = 44100
    t = np.arange(4096) / fs
    src = (0.5 * np.sin(2 * np.pi * 440 * t))[np.newaxis, :]
    limiter = FistaLimiter(min_win=256, max_win=1024, max_iter1=10, max_iter2=40)
    limited, _ = limiter.limit(src, fs)
    # 制約を満たしている入力はほぼ変化しない
    assert np.max(np.abs(limited - src)) < 1e-3


if __name__ == "__main__":
    test_limiter_constraint_and_quality()
    test_limiter_noop_below_ceiling()
    print("OK")
