"""audiokit: phaselimiter のオーディオ処理設計を他アプリケーションへ再利用するための
リファレンスフレームワーク。

設計の出自:
- リミッター      : src/phase_limiter/GradCore.h / GradCalculator.h (FISTA 近接勾配法)
- コンプレッサー  : deps/bakuage/include/bakuage/compressor_filter.h + auto_mastering.cpp の LoudnessMapping
- ラウドネス      : deps/bakuage/include/bakuage/loudness_ebu_r128.h (ITU-R BS.1770 / EBU R128)
- マルチバンド統計: src/audio_analyzer/multiband_histogram.h / auto_mastering5.cpp
- パイプライン    : src/phase_limiter/main.cpp の処理チェーンを宣言的に再構成したもの
"""

from .core.buffer import AudioBuffer
from .core.processor import Processor, Context, register, create, REGISTRY
from .core.pipeline import Pipeline

__version__ = "0.1.0"

# 標準プロセッサを登録するために import する
from . import analysis  # noqa: E402,F401
from . import effects  # noqa: E402,F401

__all__ = [
    "AudioBuffer",
    "Processor",
    "Context",
    "Pipeline",
    "register",
    "create",
    "REGISTRY",
]
