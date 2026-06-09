#!/usr/bin/env python3
"""WAV ファイルにマスタリングチェーンを適用するサンプル CLI。

使い方:
    python master_file.py input.wav output.wav [preset.json]

16/24/32bit PCM・float の WAV を読み、プリセット (省略時は標準チェーン) を
適用して 16bit PCM WAV を書き出す。phaselimiter 本体の CLI (phase_limiter
--input ... --output ...) に対応するリファレンス。
"""
import json
import os
import struct
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from audiokit import AudioBuffer, Pipeline  # noqa: E402


def read_wav(path: str) -> AudioBuffer:
    with wave.open(path, "rb") as w:
        channels = w.getnchannels()
        rate = w.getframerate()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif width == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        ints = (
            b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        )
        ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
        data = ints.astype(np.float64) / float(1 << 23)
    else:
        raise ValueError(f"unsupported sample width: {width}")
    data = data.reshape(-1, channels).T
    return AudioBuffer(data, rate)


def write_wav(path: str, buffer: AudioBuffer) -> None:
    data = np.clip(buffer.data, -1.0, 1.0)
    interleaved = (data.T.reshape(-1) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(buffer.channels)
        w.setsampwidth(2)
        w.setframerate(buffer.sample_rate)
        w.writeframes(interleaved.tobytes())


def main() -> None:
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    input_path, output_path = sys.argv[1], sys.argv[2]
    preset_path = (
        sys.argv[3]
        if len(sys.argv) > 3
        else os.path.join(os.path.dirname(__file__), "..", "audiokit", "presets", "mastering_chain.json")
    )

    buffer = read_wav(input_path)
    pipeline = Pipeline.from_json(preset_path)
    out, ctx = pipeline.run(buffer)
    write_wav(output_path, out)
    print(json.dumps(ctx.report(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
