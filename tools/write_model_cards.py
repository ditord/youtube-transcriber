#!/usr/bin/env python3
"""Write a HuggingFace model card (README.md) into each converted model folder.

Usage: .venv/bin/python tools/write_model_cards.py --build build/armenian
"""

import argparse
from pathlib import Path

BASE = "ditord/whisper-large-v3-turbo-armenian"

COMMON_FOOTER = """
## Long audio: split it at pauses first

The fine-tuned model was trained on single short sentences (Common Voice). Given a 30-second
window that holds several sentences, it tends to write the first sentence and stop, so plain
long-form transcription loses text. Cut the audio at pauses into pieces of about 10 seconds
or less (for example with the Silero voice detector in faster-whisper) and transcribe each piece
without timestamps. The [youtube-transcriber](https://github.com/ditord/youtube-transcriber) app
does this in `engines.py` (`speech_pieces`).

55 seconds of speech (8 Common Voice test sentences joined), character error rate:

| Setup | CER % | Transcribe time (Apple M5) |
|---|---|---|
| original, transformers on MPS, 30 s chunks | 8.9 | 21.8 s |
| MLX 4-bit, split at pauses | 4.7 | 3.5 s |
| MLX 8-bit, split at pauses | 5.1 | 4.2 s |
| float16, transformers on MPS, split at pauses | 4.5 | 12.4 s |
| CTranslate2 int8, CPU, split at pauses | 5.5 | 42.7 s (CPU; use a GPU or x86 server) |

## Quick check against the original

20 single-sentence clips from the Common Voice 20 Armenian test split, compared with the original float32 model.
This is a small sanity check that the conversion kept the model intact, not a full evaluation.

| Version | Size | CER % | WER % |
|---|---|---|---|
| original (float32, transformers) | 3.1 GB | 3.3 | 22.0 |
| MLX float16 | 1.5 GB | 3.9 | 25.0 |
| MLX 8-bit | 824 MB | 3.9 | 26.2 |
| MLX 4-bit | 442 MB | 4.5 | 25.0 |
| CTranslate2 int8 (faster-whisper) | 780 MB | 3.8 | 24.4 |

Full test-set results of the original model are on its card: [{base}](https://huggingface.co/{base}).

## Credits and license

- Fine-tuned model: [Chillarmo/whisper-large-v3-turbo-armenian](https://huggingface.co/Chillarmo/whisper-large-v3-turbo-armenian), developed by Movses Movsesyan, Apache 2.0.
  Converted from the identical copy at [{base}](https://huggingface.co/{base}).
- Base model: [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo).
- Training data: [Chillarmo/common_voice_20_armenian](https://huggingface.co/datasets/Chillarmo/common_voice_20_armenian) (CC0).
- This repository only changes the storage format and number precision; it adds no new training.
  Converted with `tools/convert_model.py` in [ditord/youtube-transcriber](https://github.com/ditord/youtube-transcriber).
- License: Apache 2.0, the same as the fine-tuned model.
"""

VARIANTS = {
    "mlx-q8": {
        "repo_suffix": "mlx-8bit",
        "title": "Whisper Large v3 Turbo Armenian, MLX 8-bit",
        "library": "mlx",
        "tags": ["mlx", "whisper", "armenian", "speech-recognition", "8-bit"],
        "intro": "An 8-bit [MLX](https://github.com/ml-explore/mlx) copy of the Armenian Whisper model, for fast transcription on Apple Silicon Macs (M1 and later) with the GPU. 824 MB instead of 3.1 GB.",
        "usage": """```bash
pip install mlx-whisper
```

```python
import mlx_whisper

result = mlx_whisper.transcribe(
    "audio.mp3",
    path_or_hf_repo="{repo}",
    language="hy",
)
print(result["text"])
```""",
    },
    "mlx-q4": {
        "repo_suffix": "mlx-4bit",
        "title": "Whisper Large v3 Turbo Armenian, MLX 4-bit",
        "library": "mlx",
        "tags": ["mlx", "whisper", "armenian", "speech-recognition", "4-bit"],
        "intro": "A 4-bit [MLX](https://github.com/ml-explore/mlx) copy of the Armenian Whisper model, the smallest version (442 MB) for Apple Silicon Macs. Slightly less accurate than the 8-bit version; choose that one if memory allows.",
        "usage": None,  # same as 8-bit, filled below
    },
    "ct2-int8": {
        "repo_suffix": "ct2-int8",
        "title": "Whisper Large v3 Turbo Armenian, CTranslate2 int8 (faster-whisper)",
        "library": "ctranslate2",
        "tags": ["ctranslate2", "faster-whisper", "whisper", "armenian", "speech-recognition", "int8"],
        "intro": "An int8 [CTranslate2](https://github.com/OpenNMT/CTranslate2) copy of the Armenian Whisper model for [faster-whisper](https://github.com/SYSTRAN/faster-whisper): Linux servers, Docker, CPU or NVIDIA GPU. 780 MB instead of 3.1 GB.",
        "usage": """```bash
pip install faster-whisper
```

```python
from faster_whisper import WhisperModel

model = WhisperModel("{repo}", device="cpu", compute_type="int8")  # or device="cuda", compute_type="int8_float16"
segments, info = model.transcribe("audio.mp3", language="hy", vad_filter=True)
print(" ".join(s.text for s in segments))
```""",
    },
    "hf-fp16": {
        "repo_suffix": "fp16",
        "title": "Whisper Large v3 Turbo Armenian, float16",
        "library": "transformers",
        "tags": ["transformers", "whisper", "armenian", "speech-recognition", "fp16"],
        "intro": "The Armenian Whisper model stored in float16 for 🤗 Transformers: 1.5 GB instead of 3.1 GB, so it downloads and loads twice as fast. On a GPU the original was converted to float16 at load time anyway, so results there are the same.",
        "usage": """```python
import torch
from transformers import pipeline

pipe = pipeline(
    "automatic-speech-recognition",
    model="{repo}",
    dtype=torch.float16,
    device="cuda",  # or "mps" on a Mac; use dtype=torch.float32 on CPU
    chunk_length_s=30,
)
print(pipe("audio.mp3", generate_kwargs={{"language": "armenian"}})["text"])
```""",
    },
}


def card(variant: dict, repo: str) -> str:
    tags = "\n".join(f"- {t}" for t in variant["tags"])
    usage = variant["usage"] or VARIANTS["mlx-q8"]["usage"]
    return f"""---
license: apache-2.0
language:
- hy
library_name: {variant["library"]}
pipeline_tag: automatic-speech-recognition
base_model: {BASE}
datasets:
- Chillarmo/common_voice_20_armenian
tags:
{tags}
---

# {variant["title"]}

{variant["intro"]}

## Usage

{usage.format(repo=repo)}
{COMMON_FOOTER.format(base=BASE)}"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    args = ap.parse_args()
    for folder, v in VARIANTS.items():
        path = Path(args.build) / folder
        if not path.is_dir():
            continue
        repo = f"{BASE}-{v['repo_suffix']}"
        (path / "README.md").write_text(card(v, repo))
        print(f"{folder:9s} -> {repo}")


if __name__ == "__main__":
    main()
