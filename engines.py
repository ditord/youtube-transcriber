"""Speech-to-text engines and a one-model-at-a-time model manager.

Engines
  mlx             Apple Silicon GPU via mlx-whisper. Default on macOS arm64.
  faster-whisper  CTranslate2 (CPU or CUDA). Default elsewhere (Linux, Docker).
  transformers    HuggingFace pipeline. Used for models with no converted copy (Russian).
  openai-whisper  Standard OpenAI Whisper (English, and the fallback).

Long audio: the fine-tuned Armenian and Russian models were trained on single short sentences
(Common Voice). Given a 30-second window with several sentences, they write the first one and
stop. So audio is cut at pauses with a voice detector (Silero VAD, from faster-whisper) into
pieces of at most ~10 s, and each piece is transcribed on its own. Pieces whose text loops
(a known Whisper failure on noise) are dropped.

Memory rule: only one model is held at a time. Loading another model drops the current one
first, and transcriptions run one at a time, so memory stays at one model's size.
"""

from __future__ import annotations

import gc
import gzip
import os
import platform
import sys
from dataclasses import dataclass
from typing import Callable, Optional

ARMENIAN_BASE = "ditord/whisper-large-v3-turbo-armenian"

# Armenian model per engine. MLX: 4-bit (default, 442 MB) or 8-bit (824 MB) via ARMENIAN_MLX_MODEL.
ARMENIAN_MODELS = {
    "mlx": os.environ.get("ARMENIAN_MLX_MODEL", f"{ARMENIAN_BASE}-mlx-4bit"),
    "faster-whisper": os.environ.get("ARMENIAN_CT2_MODEL", f"{ARMENIAN_BASE}-ct2-int8"),
    "transformers": os.environ.get("ARMENIAN_HF_MODEL", f"{ARMENIAN_BASE}-fp16"),
}

FALLBACK_WHISPER_MODEL = os.environ.get("FALLBACK_WHISPER_MODEL", "turbo")
SAMPLE_RATE = 16000
MAX_PIECE_S = float(os.environ.get("MAX_PIECE_SECONDS", "10"))


def speech_pieces(path: str) -> list:
    """Decode audio and cut it at pauses into short speech pieces (float32 arrays at 16 kHz)."""
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    audio = decode_audio(path, sampling_rate=SAMPLE_RATE)
    spans = get_speech_timestamps(
        audio,
        VadOptions(max_speech_duration_s=MAX_PIECE_S, min_speech_duration_ms=800, min_silence_duration_ms=300, speech_pad_ms=200),
    )
    return [audio[s["start"] : s["end"]] for s in spans]


def looks_like_loop(text: str) -> bool:
    """Whisper sometimes repeats a phrase over noise; repeated text compresses very well."""
    data = text.encode("utf-8")
    return len(data) > 60 and len(data) / len(gzip.compress(data)) > 2.4


def join_pieces(texts) -> str:
    return " ".join(t.strip() for t in texts if t and t.strip() and not looks_like_loop(t.strip()))


@dataclass(frozen=True)
class LanguageConfig:
    name: str
    code: str  # Whisper language code
    specialized: bool
    models: dict  # engine -> model id (specialized languages only)


LANGUAGES = {
    "english": LanguageConfig("English", "en", False, {}),
    "russian": LanguageConfig("Russian", "ru", True, {"transformers": "ditord/whisper-large-v3-russian"}),
    "armenian": LanguageConfig("Armenian", "hy", True, ARMENIAN_MODELS),
}


def _has(module: str) -> bool:
    try:
        __import__(module)
        return True
    except Exception:
        return False


def default_engine() -> str:
    forced = os.environ.get("ENGINE")
    if forced:
        return forced
    if sys.platform == "darwin" and platform.machine() == "arm64" and _has("mlx_whisper"):
        return "mlx"
    if _has("faster_whisper"):
        return "faster-whisper"
    return "transformers"


def torch_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Loaded:
    """A loaded model plus a function that transcribes a file path with it."""

    def __init__(self, key: str, transcribe: Callable[[str], str], release: Callable[[], None] = lambda: None):
        self.key = key
        self.transcribe = transcribe
        self.release = release


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def _load_mlx(model_id: str, lang: str) -> Loaded:
    import mlx.core as mx
    import mlx_whisper
    from mlx_whisper.transcribe import ModelHolder

    ModelHolder.get_model(model_id, mx.float16)  # load now, so the first job doesn't wait

    def run(path: str) -> str:
        return join_pieces(
            mlx_whisper.transcribe(
                piece,
                path_or_hf_repo=model_id,
                language=lang,
                task="transcribe",
                fp16=True,
                verbose=None,
                without_timestamps=True,
                condition_on_previous_text=False,
                temperature=(0.0, 0.2, 0.4),  # retry with some randomness if the text loops
                compression_ratio_threshold=2.4,
            )["text"]
            for piece in speech_pieces(path)
        )

    def release() -> None:
        ModelHolder.model = None
        ModelHolder.model_path = None
        mx.clear_cache()

    return Loaded(f"mlx:{model_id}", run, release)


def _load_ct2(model_id: str, lang: str) -> Loaded:
    from faster_whisper import WhisperModel

    try:
        import torch

        cuda = torch.cuda.is_available()
    except Exception:
        cuda = False
    model = WhisperModel(
        model_id,
        device="cuda" if cuda else "cpu",
        compute_type="int8_float16" if cuda else "int8",
        cpu_threads=int(os.environ.get("CPU_THREADS", "0")),
    )

    def run(path: str) -> str:
        texts = []
        for piece in speech_pieces(path):
            segments, _ = model.transcribe(
                piece, language=lang, task="transcribe", beam_size=5, without_timestamps=True, condition_on_previous_text=False
            )
            texts.append(" ".join(s.text.strip() for s in segments))
        return join_pieces(texts)

    return Loaded(f"ct2:{model_id}", run)


def _load_transformers(model_id: str, lang: str) -> Loaded:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    device = torch_device()
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True)
    model.to(device)
    processor = AutoProcessor.from_pretrained(model_id)
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        dtype=dtype,
        device=device,
        batch_size=int(os.environ.get("BATCH_SIZE", "4")),
    )

    def run(path: str) -> str:
        pieces = [{"raw": p, "sampling_rate": SAMPLE_RATE} for p in speech_pieces(path)]
        if not pieces:
            return ""
        results = pipe(pieces, generate_kwargs={"language": lang, "task": "transcribe"})
        return join_pieces(r["text"] for r in results)

    return Loaded(f"hf:{model_id}", run)


def _load_openai(size: str, lang: str) -> Loaded:
    import whisper

    model = whisper.load_model(size)

    def run(path: str) -> str:
        return model.transcribe(path, language=lang)["text"].strip()

    return Loaded(f"whisper:{size}", run)


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------


class ModelManager:
    """Owns the one loaded model. All loading and transcribing runs on a single worker thread:
    MLX ties a model to the thread that loaded it, and one thread also means one job at a time."""

    def __init__(self, engine: Optional[str] = None):
        from concurrent.futures import ThreadPoolExecutor

        self.engine = engine or default_engine()
        self._current: Optional[Loaded] = None
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="models")

    def _plan(self, language: str, whisper_size: str) -> tuple[str, Callable[[], Loaded]]:
        cfg = LANGUAGES.get(language, LANGUAGES["english"])
        if not cfg.specialized:
            return f"whisper:{whisper_size}", lambda: _load_openai(whisper_size, cfg.code)
        engine = self.engine if self.engine in cfg.models else "transformers"
        model_id = cfg.models[engine]
        loader = {"mlx": _load_mlx, "faster-whisper": _load_ct2, "transformers": _load_transformers}[engine]
        prefix = {"mlx": "mlx", "faster-whisper": "ct2", "transformers": "hf"}[engine]
        return f"{prefix}:{model_id}", lambda: loader(model_id, cfg.code)

    # -- runs on the worker thread only --------------------------------------

    def _switch(self, key: str, loader: Callable[[], Loaded]) -> Loaded:
        if self._current and self._current.key == key:
            return self._current
        self._unload()
        self._current = loader()
        return self._current

    def _unload(self) -> None:
        if self._current:
            self._current.release()
        self._current = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass

    def _transcribe(self, path: str, language: str, whisper_size: str, status: Callable[[str], None]) -> str:
        cfg = LANGUAGES.get(language, LANGUAGES["english"])
        key, loader = self._plan(language, whisper_size)
        try:
            if not (self._current and self._current.key == key):
                status(f"Loading {cfg.name} model...")
            loaded = self._switch(key, loader)
            status(f"Transcribing ({cfg.name}, {key.split(':', 1)[0]})...")
            return loaded.transcribe(path)
        except Exception as err:
            if not cfg.specialized:
                raise
            # Specialized model failed: free it first, then use standard Whisper.
            print(f"{cfg.name} model failed ({err}); falling back to Whisper {FALLBACK_WHISPER_MODEL}", flush=True)
            status(f"Specialized {cfg.name} model unavailable, using standard Whisper {FALLBACK_WHISPER_MODEL}...")
            loaded = self._switch(f"whisper:{FALLBACK_WHISPER_MODEL}", lambda: _load_openai(FALLBACK_WHISPER_MODEL, cfg.code))
            return loaded.transcribe(path)

    # -- public, callable from any thread ------------------------------------

    def preload(self, language: str, whisper_size: str = "base") -> None:
        key, loader = self._plan(language, whisper_size)
        self._worker.submit(self._switch, key, loader).result()

    def unload(self) -> None:
        self._worker.submit(self._unload).result()

    def transcribe(self, path: str, language: str, whisper_size: str, status: Callable[[str], None]) -> str:
        """Queue a transcription behind any running one and wait for its text."""
        return self._worker.submit(self._transcribe, path, language, whisper_size, status).result()

    def describe(self) -> dict:
        return {"engine": self.engine, "loaded": self._current.key if self._current else None}
