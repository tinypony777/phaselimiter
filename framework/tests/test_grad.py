"""MultiResSpectralObjective の勾配を数値微分で検証する。

GradCore の評価関数移植が正しいことの根拠となる最重要テスト。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from audiokit.effects.limiter import MultiResSpectralObjective


def test_gradient_matches_finite_difference():
    rng = np.random.default_rng(0)
    n = 1024
    fs = 44100
    src = rng.normal(0, 0.5, (1, n))
    x = np.clip(src * 1.5, -1, 1)

    obj = MultiResSpectralObjective(src, fs, min_win=256, max_win=512)
    noise = 1e-2
    eval0, grad = obj.eval_grad(x, noise, with_grad=True)
    assert np.isfinite(eval0) and eval0 > 0

    eps = 1e-6
    idx = rng.integers(0, n, size=20)
    for i in idx:
        xp = x.copy()
        xp[0, i] += eps
        ep, _ = obj.eval_grad(xp, noise, with_grad=False)
        xm = x.copy()
        xm[0, i] -= eps
        em, _ = obj.eval_grad(xm, noise, with_grad=False)
        numeric = (ep - em) / (2 * eps)
        analytic = grad[0, i]
        denom = max(abs(numeric), abs(analytic), 1e-8)
        assert abs(numeric - analytic) / denom < 1e-4, (
            f"grad mismatch at {i}: numeric={numeric} analytic={analytic}"
        )


def test_eval_zero_when_identical_and_within_limit():
    rng = np.random.default_rng(1)
    src = np.clip(rng.normal(0, 0.2, (1, 512)), -1, 1)
    obj = MultiResSpectralObjective(src, 44100, min_win=256, max_win=256)
    e, _ = obj.eval_grad(src, 1e-3, with_grad=False)
    assert e < 1e-12


if __name__ == "__main__":
    test_gradient_matches_finite_difference()
    test_eval_zero_when_identical_and_within_limit()
    print("OK")
