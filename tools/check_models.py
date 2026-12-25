#!/usr/bin/env python3
"""Sanity check: do the converted models still transcribe like the original?

Transcribes N clips from a Common Voice Armenian test parquet with the original model and
each converted variant, and prints character and word error rates against the reference text.

Usage:
  .venv/bin/python tools/check_models.py --parquet test.parquet --build build/armenian --n 10
"""

import argparse
import io
import re
import time
import unicodedata

import jiwer
import librosa
import numpy as np
import pyarrow.parquet as pq

SR = 16000


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_clips(path: str, n: int):
    table = pq.read_table(path)
    cols = table.column_names
    text_col = "sentence" if "sentence" in cols else next(c for c in cols if "text" in c or "transcri" in c)
    audio_col = "audio" if "audio" in cols else next(c for c in cols if "audio" in c)
    clips = []
    for row in table.slice(0, n).to_pylist():
        audio = row[audio_col]
        data, _ = librosa.load(io.BytesIO(audio["bytes"]), sr=SR, mono=True)
        clips.append((data.astype(np.float32), row[text_col]))
    return clips


def run_original(model_id, clips):
    import torch
    from transformers import pipeline

    pipe = pipeline("automatic-speech-recognition", model=model_id, dtype=torch.float32, device="cpu")
    return [pipe({"raw": a, "sampling_rate": SR}, generate_kwargs={"language": "armenian", "task": "transcribe"})["text"] for a, _ in clips]


def run_mlx(path, clips):
    import mlx.core as mx
    import mlx_whisper

    return [mlx_whisper.transcribe(a, path_or_hf_repo=path, language="hy", task="transcribe", fp16=True, verbose=None)["text"] for a, _ in clips]


def run_ct2(path, clips):
    from faster_whisper import WhisperModel

    model = WhisperModel(path, device="cpu", compute_type="int8")
    out = []
    for a, _ in clips:
        segments, _ = model.transcribe(a, language="hy", task="transcribe", beam_size=1)
        out.append(" ".join(s.text for s in segments))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--model", default="ditord/whisper-large-v3-turbo-armenian")
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()

    clips = load_clips(args.parquet, args.n)
    refs = [normalize(t) for _, t in clips]
    variants = [
        ("original-fp32", lambda: run_original(args.model, clips)),
        ("mlx-fp16", lambda: run_mlx(f"{args.build}/mlx-fp16", clips)),
        ("mlx-q8", lambda: run_mlx(f"{args.build}/mlx-q8", clips)),
        ("mlx-q4", lambda: run_mlx(f"{args.build}/mlx-q4", clips)),
        ("ct2-int8", lambda: run_ct2(f"{args.build}/ct2-int8", clips)),
    ]
    print(f"{'variant':14s} {'CER%':>6s} {'WER%':>6s} {'seconds':>8s}")
    for name, fn in variants:
        t = time.time()
        hyps = [normalize(h) for h in fn()]
        secs = time.time() - t
        print(f"{name:14s} {100 * jiwer.cer(refs, hyps):6.1f} {100 * jiwer.wer(refs, hyps):6.1f} {secs:8.1f}", flush=True)
        if name == "original-fp32":
            print(f"   e.g. ref: {refs[0]}\n        hyp: {hyps[0]}")


if __name__ == "__main__":
    main()
