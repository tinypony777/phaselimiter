"""最適化ベースのリミッター (phase_limiter コアアルゴリズムの移植)。

== 理論 (GradCore.h / GradCalculator.h より) ==

リミッティングを「制約付き最適化問題」として解く:

    minimize   E(x) = 心理音響的歪み(x, src)
    subject to |x[n]| <= 1   (振幅制約 = リミッティング)

E(x) はマルチ解像度 STFT (窓長 256..16384 @44.1kHz、ホップ = 窓長/2、Hann 窓、
1/sqrt(N) 正規化) 上で、各ビン k について 2 種類の誤差を重み付き合成したもの:

    E = Σ_frames Σ_k base_k * [ w1_k |X_k - S_k|^2 + w2_k (|X_k| - |S_k|)^2 ]

  - 第 1 項 (位相込み複素差): 低域ほど重い。w1 比率 = 1 / (1 + f/125)^2
    (GradCore: evalFunc1Ratio = 1/(1 + f*0.008)^2)
    → 低域は位相歪みが知覚されやすいので波形を保ち、
      高域は振幅スペクトラムだけ合わせて位相の自由度を歪み逃しに使う
  - 第 2 項 (振幅差): w2 = 1 - w1 比率
  - base_k = 1 / (noise + |S_k| + absolute_min_noise)^2 : マスキングモデル。
    原音のスペクトラムが大きいビンほど誤差が聴こえにくいので重みを下げる

最適化は FISTA (加速近接勾配法):
  - 近接作用素 = clip(x, -1, 1) (制約集合への射影)
  - モーメンタム係数 (iter-2)/(iter+1)
  - バックトラッキング直線探索: E(prox) <= E(z) + <prox-z, g> + ||prox-z||^2/(2t)
  - noise アニーリング: noise を 1 → 1e-6 へ指数的に下げる
    (序盤は評価関数が滑らかで最適化しやすく、終盤に厳密になる連続化戦略)

C++ 実装の SIMD / スレッドプール / オーバーサンプリングは省き、
アルゴリズム構造を numpy で忠実に再現したリファレンス実装。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..core.buffer import AudioBuffer
from ..core.processor import Context, Processor, register
from ..dsp.windows import hann


@dataclass
class _Resolution:
    win_len: int
    window: np.ndarray          # Hann * (1/sqrt(N))
    w1: np.ndarray              # 位相込み誤差の重み比率 (rfft ビン数)
    w2: np.ndarray              # 振幅誤差の重み比率
    comp: np.ndarray            # 共役対称の補正 (内部ビンは 2)
    src_specs: np.ndarray = field(default=None)  # (ch, n_frames, bins) 原音スペクトラムキャッシュ
    src_mags: np.ndarray = field(default=None)


class MultiResSpectralObjective:
    """E(x) とその勾配。GradCore::calcEval23 / calcEvalGrad23 に対応する。"""

    def __init__(
        self,
        src: np.ndarray,
        sample_rate: int,
        min_win: int = 256,
        max_win: int = 4096,
        erb_weighting: bool = False,
        absolute_min_noise: float = 1e-6,
    ):
        """src: (channels, frames)。前後に max_win/2 のマージンを取り内部でパディングする。"""
        src = np.atleast_2d(np.asarray(src, dtype=np.float64))
        self.sample_rate = sample_rate
        self.absolute_min_noise = absolute_min_noise
        self.margin = max_win // 2
        self.n_channels, self.n_frames = src.shape
        # GradCalculator と同様、全フレームを窓が完全に覆うようにパディング
        padded_len = self.n_frames + 2 * self.margin
        rem = padded_len % max_win
        if rem:
            padded_len += max_win - rem
        self.padded_len = padded_len
        self.src_padded = np.zeros((self.n_channels, padded_len))
        self.src_padded[:, self.margin : self.margin + self.n_frames] = src

        self.resolutions: List[_Resolution] = []
        win = min_win
        while win <= max_win:
            self.resolutions.append(self._make_resolution(win, erb_weighting))
            win *= 2
        for res in self.resolutions:
            self._cache_src_spec(res)

    def _make_resolution(self, win_len: int, erb_weighting: bool) -> _Resolution:
        window = hann(win_len) / np.sqrt(win_len)
        freqs = np.fft.rfftfreq(win_len, 1.0 / self.sample_rate)
        ratio1 = 1.0 / np.square(1.0 + freqs * 0.008)  # = 1/(1+f/125)^2
        total = 1.0 / (1.0 + freqs / 100.0) if erb_weighting else np.ones_like(freqs)
        comp = np.full(len(freqs), 2.0)
        comp[0] = 1.0
        if win_len % 2 == 0:
            comp[-1] = 1.0
        return _Resolution(
            win_len=win_len,
            window=window,
            w1=total * ratio1,
            w2=total * (1.0 - ratio1),
            comp=comp,
        )

    def _frames(self, x_padded: np.ndarray, win_len: int) -> np.ndarray:
        hop = win_len // 2
        n_frames = (self.padded_len - win_len) // hop + 1
        idx = np.arange(win_len)[None, :] + hop * np.arange(n_frames)[:, None]
        return x_padded[idx]

    def _cache_src_spec(self, res: _Resolution) -> None:
        specs = []
        for ch in range(self.n_channels):
            frames = self._frames(self.src_padded[ch], res.win_len) * res.window
            specs.append(np.fft.rfft(frames, axis=1))
        res.src_specs = np.stack(specs)
        res.src_mags = np.abs(res.src_specs)

    def pad(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n_channels, self.padded_len))
        out[:, self.margin : self.margin + self.n_frames] = x
        return out

    def unpad(self, x_padded: np.ndarray) -> np.ndarray:
        return x_padded[:, self.margin : self.margin + self.n_frames]

    def eval_grad(self, x: np.ndarray, noise: float, with_grad: bool = True) -> Tuple[float, Optional[np.ndarray]]:
        """E(x) と dE/dx を返す。x: (channels, frames) マージンなし。"""
        x_padded = self.pad(np.atleast_2d(x))
        total_eval = 0.0
        grad_padded = np.zeros_like(x_padded) if with_grad else None
        eps = 1e-37

        for res in self.resolutions:
            hop = res.win_len // 2
            for ch in range(self.n_channels):
                frames = self._frames(x_padded[ch], res.win_len) * res.window
                spec = np.fft.rfft(frames, axis=1)
                src_spec = res.src_specs[ch]
                src_mag = res.src_mags[ch]

                base = 1.0 / np.square(noise + src_mag + self.absolute_min_noise)
                diff = spec - src_spec
                mag = np.abs(spec)
                mag_diff = mag - src_mag

                total_eval += float(
                    np.sum(res.comp * base * (res.w1 * np.abs(diff) ** 2 + res.w2 * mag_diff**2))
                )

                if with_grad:
                    # dE/dX (共役対称分は irfft が処理するので comp は掛けない)
                    g_spec = base * (res.w1 * diff + res.w2 * mag_diff * spec / (mag + eps))
                    g_time = 2.0 * res.win_len * np.fft.irfft(g_spec, n=res.win_len, axis=1)
                    g_time *= res.window
                    n_frames = g_time.shape[0]
                    # ホップ = 窓長/2 なので偶奇フレームはそれぞれ重ならない → 2 回の加算で合成
                    for parity in (0, 1):
                        sel = np.arange(parity, n_frames, 2)
                        if len(sel) == 0:
                            continue
                        starts = sel * hop
                        block = g_time[sel].reshape(-1)
                        view_len = len(sel) * res.win_len
                        target = grad_padded[ch, starts[0] : starts[0] + view_len]
                        target += block[: len(target)]

        grad = self.unpad(grad_padded) if with_grad else None
        return total_eval, grad


@dataclass
class LimiterResult:
    iterations: int
    line_search_steps: int
    final_eval: float


class FistaLimiter:
    """GradCalculator::optimizeWithProgressCallback の移植。

    パラメータ既定値は phase_limiter/main.cpp の gflags 既定に合わせている。
    """

    def __init__(
        self,
        min_win: int = 256,
        max_win: int = 4096,
        max_iter1: int = 100,
        max_iter2: int = 400,
        noise_initial: float = 1.0,
        noise_min: float = 1e-6,
        fista_enable_ratio: float = 1.0,
        absolute_min_noise: float = 1e-6,
        erb_weighting: bool = False,
    ):
        self.min_win = min_win
        self.max_win = max_win
        self.max_iter1 = max_iter1
        self.max_iter2 = max_iter2
        self.noise_initial = noise_initial
        self.noise_min = noise_min
        self.fista_enable_ratio = fista_enable_ratio
        self.absolute_min_noise = absolute_min_noise
        self.erb_weighting = erb_weighting

    def limit(self, src: np.ndarray, sample_rate: int) -> Tuple[np.ndarray, LimiterResult]:
        """|x|<=1 にリミットした波形を返す。src: (channels, frames), ±1 超の信号。"""
        src = np.atleast_2d(np.asarray(src, dtype=np.float64))
        objective = MultiResSpectralObjective(
            src,
            sample_rate,
            min_win=self.min_win,
            max_win=self.max_win,
            erb_weighting=self.erb_weighting,
            absolute_min_noise=self.absolute_min_noise,
        )

        prox = np.clip(src, -1.0, 1.0)
        prev = prox.copy()
        t = 1.0
        t_beta = 0.5
        iter2 = 1
        last_eval = 0.0
        log_total = np.log(self.noise_initial / self.noise_min)

        for it in range(1, self.max_iter1 + 1):
            if iter2 > self.max_iter2:
                break
            # noise アニーリング (noise_update_mode = "linear")
            noise = self.noise_initial * (self.noise_min / self.noise_initial) ** (it / self.max_iter1)

            # FISTA モーメンタム (終盤は無効化できる)
            beta = max(0.0, (it - 2.0) / (it + 1.0))
            if log_total > 0 and np.log(self.noise_initial / noise) > self.fista_enable_ratio * log_total:
                beta = 0.0

            z = prox + beta * (prox - prev)
            eval_z, grad = objective.eval_grad(z, noise, with_grad=True)

            # バックトラッキング直線探索
            while iter2 <= self.max_iter2:
                candidate = np.clip(z - t * grad, -1.0, 1.0)
                eval_cand, _ = objective.eval_grad(candidate, noise, with_grad=False)
                diff = candidate - z
                dot = float(np.sum(diff * grad))
                norm_sqr = float(np.sum(diff * diff))
                if eval_cand <= eval_z + dot + norm_sqr / (2.0 * t):
                    last_eval = eval_cand
                    break
                t *= t_beta
                iter2 += 1

            prev = prox
            prox = candidate

        result = LimiterResult(iterations=it, line_search_steps=iter2, final_eval=last_eval)
        return prox, result


@register("fista_limiter")
class FistaLimiterProcessor(Processor):
    """Processor ラッパー: ceiling_db を考慮して FISTA リミッターを適用する。

    main.cpp と同様、ceiling の線形値で正規化 → ±1 リミット → ceiling を掛け戻す。
    ピークが ceiling 以下なら何もしない。
    """

    def __init__(self, ceiling_db: float = -0.1, **limiter_params):
        self.ceiling_db = ceiling_db
        self.limiter_params = limiter_params

    def process(self, buffer: AudioBuffer, ctx: Context) -> AudioBuffer:
        ceiling_lin = 10.0 ** (self.ceiling_db / 20.0)
        peak = buffer.peak()
        if peak <= ceiling_lin * (1.0 + 0.5 / 65536.0):  # main.cpp の need_limiting 判定と同じ余裕
            ctx["limiter"] = {"applied": False}
            return buffer
        limiter = FistaLimiter(**self.limiter_params)
        limited, result = limiter.limit(buffer.data / ceiling_lin, buffer.sample_rate)
        ctx["limiter"] = {
            "applied": True,
            "iterations": result.iterations,
            "line_search_steps": result.line_search_steps,
            "final_eval": result.final_eval,
        }
        return AudioBuffer(limited * ceiling_lin, buffer.sample_rate)
