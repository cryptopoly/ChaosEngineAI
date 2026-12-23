"""MiniMax-H3-Image (text-to-image) through stable-diffusion.cpp: the catalog family (D-76, B1373).

Territory-limited like the H3 video row: the row carries ``territoryGate`` (``minimax-h3-image``, its own licence)
and stays hidden from every list, and refused by every route, until the user confirms one of its licence statements
(``backend_service/licence_gate.py``); ``licence_gate.H3_RELEASED`` (on since 2026-12-18, D0099) can hide it whatever
the user does.

Files and sizes were read from the Hub file lists on 2026-12-02 (unsloth/MiniMax-H3-Image-GGUF at 0d25c73,
Comfy-Org/MiniMax-H3-Image at a70325a, leejet/MiniMax-H3-GGUF at eee1dd2), and the flags from the "Legacy CLI"
section of ``docs/models/minimax_h3_image.md`` at sd.cpp b3319c0 (unchanged at the pinned 999f489). The text encoder is the same
file the H3 video row uses, so one download serves both. Nothing here was run: the maintainers are in an excluded
territory. Memory is estimated from the file sizes, and there is no time estimate. Reference-image editing is not
offered (sd.cpp takes ``-r`` and ``<Picture N>`` prompts; not wired or tried).
"""

from __future__ import annotations

from typing import Any

from backend_service.catalog.video_minimax_h3 import H3_GGUF_REPO, H3_TEXT_ENCODER_FILE
from backend_service.licence_gate import H3_IMAGE_KEY, H3_IMAGE_LICENCE_URL, H3_IMAGE_NOTICE, TERRITORY_MODELS

H3_IMAGE_GGUF_REPO = "unsloth/MiniMax-H3-Image-GGUF"
H3_IMAGE_DIT_FILE = "minimax_h3_image_pruned-Q4_K_M.gguf"  # 12,721,119,968 bytes (11.85 GiB)
H3_IMAGE_VAE_REPO = "Comfy-Org/MiniMax-H3-Image"
H3_IMAGE_VAE_FILE = "vae/minimax_h3_image_vae_fp16.safetensors"  # 1,168,505,312 bytes
H3_IMAGE_ID = f"{H3_IMAGE_GGUF_REPO}~pruned-q4km"

_DIT_GB = 12_721_119_968 / 1e9
_ENCODER_GB = 18_218_065_024 / 1e9
_VAE_GB = 1_168_505_312 / 1e9

_MODEL = TERRITORY_MODELS[H3_IMAGE_KEY]

H3_IMAGE_LICENCE: dict[str, Any] = {
    "id": "minimax-h3-image-community",
    "name": _MODEL["licenceName"],
    "commercial": "limited",
    "gated": False,
    "territoryRestricted": True,
    "revenueCapUsd": 1_000_000,
    "attribution": "MiniMax-H3-Image",
    "summary": "Only outside the EU, the UK, the Republic of Korea and the USA; commercial use under US$1 million a year.",
    "summaryLines": list(_MODEL["summaryLines"]),
    "note": _MODEL["note"],
    "url": H3_IMAGE_LICENCE_URL,
    "liveUrl": _MODEL["liveLicenceUrl"],
}

MINIMAX_H3_IMAGE_FAMILY: dict[str, Any] = {
    "id": "minimax-h3-image",
    "name": "MiniMax-H3-Image",
    "provider": "MiniMax",
    "headline": "Six-step 33B image model. Territory-limited licence; not tested by the maintainers.",
    "summary": (
        "MiniMax-H3-Image is a 33B text-to-image model distilled to six steps with no guidance. This row runs a "
        "pruned 4-bit GGUF through stable-diffusion.cpp with the MiniMax H3 text encoder. The licence covers use "
        "only outside the European Union, the United Kingdom, the Republic of Korea and the United States, so the "
        "row appears only after you confirm that statement. Not tested by the maintainers: no speed or memory was "
        "measured."
    ),
    "updatedLabel": "sd.cpp · territory-limited",
    "badges": ["Territory-limited", "Untested"],
    "defaultVariantId": H3_IMAGE_ID,
    "variants": [
        {
            "id": H3_IMAGE_ID,
            "familyId": "minimax-h3-image",
            "name": "MiniMax-H3-Image · pruned GGUF Q4_K_M (sd.cpp)",
            "provider": "MiniMax · unsloth",
            "repo": H3_IMAGE_GGUF_REPO,
            "engine": "sdcpp",
            "ggufRepo": H3_IMAGE_GGUF_REPO,
            "ggufFile": H3_IMAGE_DIT_FILE,
            # Fetched on the first run (the text encoder is shared with the H3 video row's download).
            "sdcppAux": {
                "--vae": {"repo": H3_IMAGE_VAE_REPO, "file": H3_IMAGE_VAE_FILE},
                "--llm": {"repo": H3_GGUF_REPO, "file": H3_TEXT_ENCODER_FILE},
            },
            # The doc's six-step schedule (fixed whatever the steps setting says), CPU noise as upstream, and VAE
            # tiling; ``--offload-to-cpu`` is added off macOS by the runtime (sdcpp_image_runtime).
            "sdcppArgs": [
                "--sampling-method", "euler", "--sigmas", "minimax-h3-image", "--rng", "cpu",
                "--diffusion-fa", "--vae-tiling",
            ],
            "defaultSteps": 6,
            "cfgOverride": 1.0,
            "fixedSteps": True,  # the engine runs its own schedule, whatever the request says
            "link": "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image",
            "runtime": "stable-diffusion.cpp (subprocess)",
            "styleTags": ["photoreal", "typography", "detailed", "gguf", "untested"],
            "taskSupport": ["txt2img"],
            "territoryGate": H3_IMAGE_KEY,
            "licence": H3_IMAGE_LICENCE,
            "sizeGb": round(_DIT_GB, 1),  # 12.7: the image download; the VAE and encoder come on the first run
            # Estimates from the file sizes, nothing measured. A unified-memory Mac holds every part at once
            # (32.1 GB, and room to work); on an NVIDIA card --offload-to-cpu keeps the weights in system RAM and moves one part
            # to the GPU at a time, so the 18.2 GB encoder is the largest, plus compute buffers.
            "runtimeFootprintGb": round(_DIT_GB + _ENCODER_GB + _VAE_GB + 2.0, 1),
            "runtimeFootprintCudaGb": 20.0,
            "loadMemoryGb": round(_DIT_GB + _ENCODER_GB + _VAE_GB, 1),
            "minMemoryGb": round(_DIT_GB + _ENCODER_GB + _VAE_GB, 1),
            "footprintBasis": "estimated",
            "recommendedResolution": "1024x1024",
            # No estimatedGenerationSeconds and no estimateRef: nothing was measured, so the strip shows no time.
            "note": (
                "Territory-limited: licensed only outside the EU, the UK, the Republic of Korea and the USA. "
                "Commercial use above US$1 million a year, or offering it to others as a service, needs written "
                "permission from MiniMax, and a commercial product must show \"MiniMax-H3-Image\". The first run "
                "also fetches the MiniMax H3 text encoder (18.2 GB, shared with the MiniMax H3 video row) and the "
                "VAE (1.2 GB). Runs a fixed six-step schedule with no guidance. Not tested by the "
                "maintainers: memory is estimated from the file sizes and there is no time estimate. "
                "Needs an sd binary with MiniMax-H3-Image support (sd.cpp b3319c0 or newer); release builds may "
                "not include one. " + H3_IMAGE_NOTICE
            ),
            "availableLocally": False,
            "releaseDate": "2026-11",
        },
    ],
}
