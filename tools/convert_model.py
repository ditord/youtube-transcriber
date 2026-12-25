#!/usr/bin/env python3
"""Shrink a fine-tuned Whisper model (HuggingFace transformers format) into lighter formats.

Outputs, each a folder under --out:
  hf-fp16/    transformers, float16 safetensors          (half the size of float32)
  mlx-fp16/   MLX (Apple Silicon GPU), float16           for mlx-whisper
  mlx-q8/     MLX, 8-bit weights                          for mlx-whisper
  mlx-q4/     MLX, 4-bit weights                          for mlx-whisper
  ct2-int8/   CTranslate2, int8 weights                  for faster-whisper (Linux, Docker, CUDA or CPU)

Usage:
  .venv/bin/python tools/convert_model.py --model ditord/whisper-large-v3-turbo-armenian --out build/armenian
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import torch
from mlx.utils import tree_flatten, tree_unflatten
from transformers import WhisperForConditionalGeneration

TOKENIZER_FILES = [
    "added_tokens.json",
    "merges.txt",
    "normalizer.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def source_dir(model_id: str) -> Path:
    """Local folder holding the original tokenizer and preprocessor files."""
    if Path(model_id).is_dir():
        return Path(model_id)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id, allow_patterns=TOKENIZER_FILES + ["generation_config.json"]))


def save_hf_fp16(model, src: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    model.to(torch.float16).save_pretrained(out, safe_serialization=True)
    model.to(torch.float32)
    # Copy the original tokenizer/preprocessor files unchanged, so older transformers
    # versions (and faster-whisper) read them exactly as before.
    for name in TOKENIZER_FILES + ["generation_config.json"]:
        if (src / name).exists():
            shutil.copy2(src / name, out / name)
    stale = out / "processor_config.json"
    if stale.exists() and (out / "preprocessor_config.json").exists():
        stale.unlink()


# HuggingFace parameter names -> mlx-whisper (OpenAI layout) parameter names.
HF_TO_MLX = [
    ("model.encoder.layer_norm.", "encoder.ln_post."),
    ("model.decoder.layer_norm.", "decoder.ln."),
    ("model.encoder.layers.", "encoder.blocks."),
    ("model.decoder.layers.", "decoder.blocks."),
    ("model.encoder.conv", "encoder.conv"),
    ("model.decoder.embed_tokens.weight", "decoder.token_embedding.weight"),
    ("model.decoder.embed_positions.weight", "decoder.positional_embedding"),
    (".self_attn_layer_norm.", ".attn_ln."),
    (".encoder_attn_layer_norm.", ".cross_attn_ln."),
    (".final_layer_norm.", ".mlp_ln."),
    (".self_attn.", ".attn."),
    (".encoder_attn.", ".cross_attn."),
    (".q_proj.", ".query."),
    (".k_proj.", ".key."),
    (".v_proj.", ".value."),
    (".out_proj.", ".out."),
    (".fc1.", ".mlp1."),
    (".fc2.", ".mlp2."),
]

# Not needed by mlx-whisper: the encoder's positions are fixed sinusoids it computes itself,
# and the output projection is tied to the token embedding.
HF_SKIP = {"model.encoder.embed_positions.weight", "proj_out.weight"}


def hf_to_mlx_weights(state: dict) -> dict:
    out = {}
    for name, tensor in state.items():
        if name in HF_SKIP:
            continue
        new = name
        for a, b in HF_TO_MLX:
            new = new.replace(a, b)
        arr = tensor.detach().to(torch.float32).numpy()
        if new.startswith("encoder.conv") and new.endswith(".weight"):
            arr = arr.swapaxes(1, 2)  # torch Conv1d [out, in, k] -> MLX [out, k, in]
        out[new] = mx.array(arr).astype(mx.float16)
    return out


def mlx_config(cfg) -> dict:
    return {
        "n_mels": cfg.num_mel_bins,
        "n_audio_ctx": cfg.max_source_positions,
        "n_audio_state": cfg.d_model,
        "n_audio_head": cfg.encoder_attention_heads,
        "n_audio_layer": cfg.encoder_layers,
        "n_vocab": cfg.vocab_size,
        "n_text_ctx": cfg.max_target_positions,
        "n_text_state": cfg.d_model,
        "n_text_head": cfg.decoder_attention_heads,
        "n_text_layer": cfg.decoder_layers,
    }


def save_mlx(weights: dict, config: dict, out: Path, bits: int | None) -> None:
    from mlx_whisper import whisper as mlx_whisper_model

    out.mkdir(parents=True, exist_ok=True)
    model = mlx_whisper_model.Whisper(mlx_whisper_model.ModelDimensions(**config), mx.float16)
    # alignment_heads is a buffer mlx-whisper sets itself, not a trained weight.
    expected = {k for k, _ in tree_flatten(model.parameters()) if k != "alignment_heads"}
    missing = expected - set(weights)
    extra = set(weights) - expected
    if missing or extra:
        sys.exit(f"MLX weight mismatch. missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}")
    model.update(tree_unflatten(list(weights.items())))
    cfg = dict(config)
    if bits:
        nn.quantize(model, group_size=64, bits=bits)
        cfg["quantization"] = {"group_size": 64, "bits": bits}
    params = {k: v for k, v in tree_flatten(model.parameters()) if k != "alignment_heads"}
    mx.save_safetensors(str(out / "weights.safetensors"), params)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def save_ct2(src: Path, out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    converter = Path(sys.executable).with_name("ct2-transformers-converter")
    copy = [f for f in ("tokenizer.json", "preprocessor_config.json") if (src / f).exists()]
    subprocess.run(
        [str(converter), "--model", str(src), "--output_dir", str(out), "--quantization", "int8", "--copy_files", *copy],
        check=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HuggingFace repo id or local folder of the fine-tuned model")
    ap.add_argument("--out", required=True, help="Output folder")
    args = ap.parse_args()
    out = Path(args.out)

    print(f"Loading {args.model} ...", flush=True)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.float32)
    src = source_dir(args.model)

    print("Writing hf-fp16 ...", flush=True)
    save_hf_fp16(model, src, out / "hf-fp16")

    print("Writing MLX variants ...", flush=True)
    weights = hf_to_mlx_weights(model.state_dict())
    config = mlx_config(model.config)
    save_mlx(weights, config, out / "mlx-fp16", None)
    save_mlx(weights, config, out / "mlx-q8", 8)
    save_mlx(weights, config, out / "mlx-q4", 4)

    print("Writing ct2-int8 ...", flush=True)
    save_ct2(out / "hf-fp16", out / "ct2-int8")

    for d in sorted(p for p in out.iterdir() if p.is_dir()):
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        print(f"{d.name:10s} {size / 2**20:8.0f} MB")


if __name__ == "__main__":
    main()
