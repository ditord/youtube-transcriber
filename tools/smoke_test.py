#!/usr/bin/env python3
"""Smoke test: each engine loads its Armenian model from HuggingFace and transcribes one file.

Usage: .venv/bin/python tools/smoke_test.py audio.wav [engine ...]
Engines: mlx faster-whisper transformers (default: all three)
"""

import os
import resource
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from engines import ModelManager  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    audio = sys.argv[1]
    engines = sys.argv[2:] or ["mlx", "faster-whisper", "transformers"]
    for engine in engines:
        m = ModelManager(engine)
        t0 = time.time()
        m.preload("armenian")
        t1 = time.time()
        text = m.transcribe(audio, "armenian", "base", lambda _: None)
        t2 = time.time()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # macOS reports bytes
        print(f"{engine:15s} {m.describe()['loaded']}\n  load {t1 - t0:5.1f}s  transcribe {t2 - t1:5.1f}s  peak RSS so far {rss:4.1f} GB\n  {text[:120]}", flush=True)
        m.unload()


if __name__ == "__main__":
    main()
