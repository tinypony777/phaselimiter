"""宣言的パイプライン。

phaselimiter の main.cpp の固定チェーンを、JSON/dict の設定から組み立てられる
形にしたもの。設定例 (framework/audiokit/presets/mastering_chain.json 参照)::

    {
      "pipeline": [
        {"type": "analyze_loudness"},
        {"type": "loudness_normalize", "target_lufs": -9.0},
        {"type": "fista_limiter", "ceiling_db": -0.5}
      ]
    }
"""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .buffer import AudioBuffer
from .processor import Context, Processor, create


class Pipeline:
    def __init__(self, processors: Sequence[Processor]):
        self.processors: List[Processor] = list(processors)

    @classmethod
    def from_config(cls, config: Union[Dict[str, Any], Iterable[Dict[str, Any]]]) -> "Pipeline":
        """dict (キー "pipeline") または工程 dict のリストから構築する。"""
        if isinstance(config, dict):
            steps = config.get("pipeline", [])
        else:
            steps = list(config)
        processors = []
        for step in steps:
            params = dict(step)
            type_name = params.pop("type")
            processors.append(create(type_name, **params))
        return cls(processors)

    @classmethod
    def from_json(cls, path: str) -> "Pipeline":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_config(json.load(f))

    def run(self, buffer: AudioBuffer, ctx: Optional[Context] = None) -> Tuple[AudioBuffer, Context]:
        """全プロセッサを順に適用し、(出力バッファ, 解析コンテキスト) を返す。"""
        if ctx is None:
            ctx = Context()
        out = buffer
        for proc in self.processors:
            out = proc.process(out, ctx)
        return out, ctx
