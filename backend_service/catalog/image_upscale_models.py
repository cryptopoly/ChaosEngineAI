"""The image upscaler: Kandinsky ImageSR 2.0 through stable-diffusion.cpp (2x and 4x with the same weights).

Shaped like the other catalogs (families with variants) so the download helpers, the licence check and
``scripts/audit-catalog-repos.py`` read it the same way. It is not part of ``IMAGE_MODEL_FAMILIES``: it makes no
image from a prompt, so it must not show up in the Image Studio model picker.

The GGUF repo is the maker's own and open. Its file name says "x1", but the card (read 2026-12-14) gives it for both
scales. The VAE in the same repo is the Apache-2.0 FLUX.1 schnell one.
"""

from __future__ import annotations

from typing import Any

from backend_service.catalog import licences

UPSCALE_REPO = "kandinskylab/Kandinsky-ImageSR-2.0-GGUF"
UPSCALE_MODEL_FILE = "Kandinsky-ImageSR-2.0-x1-Q8_0.gguf"  # 4,243,504,000 bytes
UPSCALE_VAE_FILE = "vae/diffusion_pytorch_model.safetensors"  # 167,666,902 bytes
UPSCALE_MODEL_ID = "kandinsky-imagesr-2-0"

IMAGE_UPSCALE_FAMILIES: list[dict[str, Any]] = [
    {
        "id": "kandinsky-imagesr",
        "name": "Kandinsky ImageSR 2.0",
        "provider": "Kandinsky Lab",
        "variants": [
            {
                "id": UPSCALE_MODEL_ID,
                "licence": licences.MIT,
                "familyId": "kandinsky-imagesr",
                "name": "Kandinsky ImageSR 2.0 · sd.cpp Q8_0",
                "provider": "Kandinsky Lab",
                "repo": UPSCALE_REPO,
                "downloadFiles": [UPSCALE_MODEL_FILE, UPSCALE_VAE_FILE],
                "link": "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF",
                "scales": [2, 4],
                "sizeGb": 4.4,
                "releaseDate": "2026-11",
            },
        ],
    },
]


def upscale_variants() -> list[dict[str, Any]]:
    return [variant for family in IMAGE_UPSCALE_FAMILIES for variant in family["variants"]]


def upscale_variant(repo: str | None) -> dict[str, Any] | None:
    """The upscaler row whose weights live in ``repo``."""
    return next((variant for variant in upscale_variants() if variant["repo"] == repo), None)
