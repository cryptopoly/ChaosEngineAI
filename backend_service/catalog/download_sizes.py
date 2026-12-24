"""What a first download of each picture and clip model fetches from Hugging Face, in decimal GB.

``downloadGb`` of a row is the figure to show beside a download: everything together, with the files that come from
other repositories (text encoder, VAE, GGUF, LoRA), also those that the first run fetches. ``sizeGb`` is another figure,
mostly the weights in memory, and the memory estimates read that one. ``scripts/measure-download-sizes.py`` measured
this table and rewrites it: run it after adding a row or changing what a row downloads.
"""
from __future__ import annotations

from typing import Any, Iterable

DOWNLOAD_GB: dict[str, float] = {
    "black-forest-labs/FLUX.1-schnell": 33.7,
    "black-forest-labs/FLUX.1-schnell-mflux": 33.7,
    "leejet/FLUX.1-schnell-gguf-q4k": 12.7,
    "black-forest-labs/FLUX.1-schnell-nunchaku-int4": 16.7,
    "black-forest-labs/FLUX.1-dev": 33.7,
    "leejet/FLUX.1-dev-gguf-q4k": 12.7,
    "black-forest-labs/FLUX.1-dev-mflux": 33.7,
    "black-forest-labs/FLUX.1-dev-hyper-sd-8step": 35.1,
    "black-forest-labs/FLUX.1-dev-turbo-alpha": 34.4,
    "black-forest-labs/FLUX.1-dev-nunchaku-int4": 16.7,
    "stabilityai/stable-diffusion-3.5-medium": 16.3,
    "stabilityai/stable-diffusion-3.5-large-turbo": 27.6,
    "stabilityai/stable-diffusion-xl-base-1.0": 13.9,
    "Qwen/Qwen-Image": 57.7,
    "lightx2v/Qwen-Image-Lightning": 58.6,
    "Qwen/Qwen-Image-2.1-mflux": 33.1,
    "Qwen/Qwen-Image-2.1-mflux-q8": 33.1,
    "Qwen/Qwen-Image-2.1-Turbo-mflux": 32.5,
    "Qwen/Qwen-Image-2.1": 33.1,
    "leejet/Qwen-Image-2.1-GGUF-q4k": 9.9,
    "unsloth/Qwen-Image-2.1-Turbo-GGUF-q4km": 9.9,
    "Tongyi-MAI/Z-Image-Turbo": 32.8,
    "speridlabs/iris-3b-mflux": 14.9,
    "black-forest-labs/FLUX.2-klein-4B": 16.0,
    "black-forest-labs/FLUX.2-klein-4B-mflux": 16.0,
    "black-forest-labs/FLUX.2-dev": 112.8,
    "OpenMOSS-Team/MOSS-Image-SFT": 27.2,
    "black-forest-labs/flux-3-image-klein-mflux": 20.3,
    "black-forest-labs/flux-3-image-klein-base-mflux": 20.3,
    "black-forest-labs/flux-3-image-klein": 20.3,
    "leejet/flux-3-image-klein-GGUF-q8": 9.0,
    "leejet/flux-3-image-klein-GGUF-q4k": 6.3,
    "leejet/Ideogram-4.6-dev-GGUF-q4km": 11.0,
    "unsloth/MiniMax-H3-Image-GGUF~pruned-q4km": 32.1,
    "Lightricks/LTX-Video": 28.4,
    "Lightricks/LTX-Video-gguf-q4km": 22.1,
    "Lightricks/LTX-Video-gguf-q6k": 22.4,
    "Lightricks/LTX-Video-gguf-q8": 22.9,
    "OzzyGT/LTX-2.3-Distilled-bnb-nf4": 30.9,
    "diffusers/LTX-2.3-Distilled-Diffusers": 94.9,
    "diffusers/LTX-2.3-Diffusers": 94.9,
    "Lightricks/LTX-2.5-Diffusers~nf4": 71.1,
    "Lightricks/LTX-2.5-Diffusers": 71.1,
    "prince-canuma/LTX-2-distilled": 93.1,
    "prince-canuma/LTX-2-dev": 93.1,
    "prince-canuma/LTX-2.3-distilled": 98.0,
    "dgrauet/ltx-2.3-mlx-q4": 28.5,
    "dgrauet/ltx-2.5-mlx-q4": 28.8,
    "prince-canuma/LTX-2.3-dev": 98.0,
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers": 28.9,
    "Wan-AI/Wan2.1-T2V-14B-Diffusers": 80.4,
    "samuelchristlie/Wan2.1-T2V-1.3B-GGUF-q4km": 24.2,
    "samuelchristlie/Wan2.1-T2V-1.3B-GGUF-q6k": 24.5,
    "samuelchristlie/Wan2.1-T2V-1.3B-GGUF-q8": 24.8,
    "city96/Wan2.1-T2V-14B-gguf-q4km": 33.4,
    "city96/Wan2.1-T2V-14B-gguf-q6k": 35.7,
    "city96/Wan2.1-T2V-14B-gguf-q8": 39.1,
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers-causvid": 29.0,
    "Wan-AI/Wan2.1-T2V-14B-Diffusers-causvid": 80.7,
    "Wan-AI/Wan2.2-TI2V-5B-Diffusers": 34.2,
    "Wan-AI/Wan2.2-T2V-A14B-Diffusers": 126.2,
    "kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers": 26.7,
    "hunyuanvideo-community/HunyuanVideo": 41.9,
    "THUDM/CogVideoX-2b": 13.8,
    "THUDM/CogVideoX-5b": 21.5,
    "THUDM/CogVideoX1.5-5B": 31.1,
    "leejet/MiniMax-H3-GGUF~fl2va-pruned-q4km": 35.5,
}


def apply_download_sizes(families: Iterable[dict[str, Any]]) -> None:
    """Add ``downloadGb`` to every variant that was measured (``tests/test_download_sizes.py`` finds one that was not)."""
    for family in families:
        for variant in family["variants"]:
            if str(variant.get("id")) in DOWNLOAD_GB:
                variant["downloadGb"] = DOWNLOAD_GB[str(variant["id"])]
