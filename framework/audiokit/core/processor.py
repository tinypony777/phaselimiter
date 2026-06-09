"""Processor 抽象とプラグインレジストリ。

phaselimiter の main.cpp は「リサンプル → EQ → エンハンス → マスタリング →
プリコンプ → リミッター → 出力」という処理を手続き的に並べている。
他のアプリケーションで同じ部品を組み替えられるよう、各段を Processor として
統一インターフェース化し、名前で登録・生成できるレジストリを設ける。

- Processor.process(buffer, ctx) -> AudioBuffer  : 変換 (in-place 禁止)
- 解析系プロセッサは ctx (Context) に測定結果を書き、波形は素通しする
- @register("name") で登録すると、宣言的設定 (JSON/dict) から生成できる
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Type

from .buffer import AudioBuffer


class Context(dict):
    """パイプライン実行中の解析結果・メタ情報の共有領域。

    audio_analyzer の JSON 出力に相当するものを実行中に持ち回る。
    キーは "loudness", "peak", "bands" など処理名に準じる。
    """

    def report(self) -> Dict[str, Any]:
        """JSON 化可能な解析レポートを返す。"""
        import numpy as np

        def _clean(v):
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, (np.floating, np.integer)):
                return v.item()
            if isinstance(v, dict):
                return {k: _clean(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [_clean(x) for x in v]
            return v

        return {k: _clean(v) for k, v in self.items()}


class Processor(ABC):
    """全処理段の基底クラス。設定はコンストラクタ引数 (キーワード) で受ける。"""

    #: レジストリ登録名 (register() が設定する)
    name: str = ""

    @abstractmethod
    def process(self, buffer: AudioBuffer, ctx: Context) -> AudioBuffer:
        """新しい AudioBuffer を返す。入力 buffer を変更してはならない。"""

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{type(self).__name__}>"


REGISTRY: Dict[str, Type[Processor]] = {}


def register(name: str) -> Callable[[Type[Processor]], Type[Processor]]:
    """Processor クラスをレジストリに登録するデコレータ。

    アプリケーション側で独自プロセッサを追加する場合も同じ機構を使う::

        @register("my_effect")
        class MyEffect(Processor):
            ...
    """

    def decorator(cls: Type[Processor]) -> Type[Processor]:
        if name in REGISTRY:
            raise ValueError(f"processor name already registered: {name}")
        cls.name = name
        REGISTRY[name] = cls
        return cls

    return decorator


def create(name: str, **params: Any) -> Processor:
    """登録名からプロセッサを生成する。"""
    if name not in REGISTRY:
        raise KeyError(f"unknown processor: {name} (available: {sorted(REGISTRY)})")
    return REGISTRY[name](**params)
