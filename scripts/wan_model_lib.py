from pathlib import Path

import torch
from diffusers import AutoencoderKLWan, WanPipeline

from project_paths import WAN_MODEL_DIR

MODEL_DIR = WAN_MODEL_DIR
REQUIRED_FILES = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model-00001-of-00005.safetensors",
    "text_encoder/model-00002-of-00005.safetensors",
    "text_encoder/model-00003-of-00005.safetensors",
    "text_encoder/model-00004-of-00005.safetensors",
    "text_encoder/model-00005-of-00005.safetensors",
    "text_encoder/model.safetensors.index.json",
    "tokenizer/special_tokens_map.json",
    "tokenizer/spiece.model",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
]

NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, many people "
    "in the background, walking backwards"
)


def check_model_files(model_dir: Path = MODEL_DIR) -> list[str]:
    missing = []
    for rel in REQUIRED_FILES:
        path = model_dir / rel
        if not path.exists() or path.stat().st_size == 0:
            missing.append(rel)
    return missing


def build_pipeline(model_dir: Path = MODEL_DIR) -> tuple[WanPipeline, str]:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vae = AutoencoderKLWan.from_pretrained(
        model_dir,
        subfolder="vae",
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    pipe = WanPipeline.from_pretrained(
        model_dir,
        vae=vae,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.to(device)
    return pipe, device
