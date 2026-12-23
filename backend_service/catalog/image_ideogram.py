"""Ideogram 4.6 dev (text-to-image and editing) through stable-diffusion.cpp: the catalog family.

One row for every platform: ``leejet/Ideogram-4.6-dev-GGUF`` is an open repo (the maker's own are gated), and
sd.cpp runs it on CUDA, Metal and the CPU. The MLX conversions on the Hub need an mflux branch that is in no
release (mflux 0.24.0 has Ideogram 4, not 4.6), so the Mac uses this row too.

Files and flags come from ``docs/models/ideogram4.md`` at sd.cpp 999f489: the Qwen3-VL-8B encoder is the file the
Qwen-Image-2.1 rows already use, and the VAE is the FLUX.2 one, taken from the open Apache-2.0 FLUX.2 Klein 4B repo
so no Hugging Face accept is needed. The model is distilled: 12 Euler steps on sd.cpp's ``logit_normal`` schedule
(its default for this model), CFG 1 and no negative prompt (``sdcpp_image_runtime._NO_GUIDANCE_REPOS``). Editing
passes up to 4 pictures with ``-r`` (``sdcpp_image_runtime._REFERENCE_IMAGE_LIMITS``).
"""

from __future__ import annotations

from typing import Any

from backend_service.catalog import licences

IDEOGRAM_REPO = "leejet/Ideogram-4.6-dev-GGUF"
IDEOGRAM_FILE = "ideogram_4.6-Q4_K_M.gguf"  # 5,808,999,520 bytes; the repo's other file is Q8_0 (10.1 GB)
IDEOGRAM_ID = f"{IDEOGRAM_REPO}-q4km"

IDEOGRAM_FAMILY: dict[str, Any] = {
    "id": "ideogram-4-6",
    "name": "Ideogram 4.6 dev",
    "provider": "Ideogram",
    "headline": "Images with readable text in them, and edits from a picture, in 12 steps.",
    "summary": (
        "Ideogram 4.6 dev (released 2026-12-09) is a 9.3B image model made for posters, signs, labels and other "
        "pictures with words in them. It also edits: give it a picture and say what to change. Free for personal "
        "use, and for commercial use below US$1 million a year in revenue."
    ),
    "updatedLabel": "Dec 2026",
    "badges": ["New", "Text in images"],
    "defaultVariantId": IDEOGRAM_ID,
    "variants": [
        {
            "id": IDEOGRAM_ID,
            "licence": licences.IDEOGRAM_4_6,
            "familyId": "ideogram-4-6",
            "name": "Ideogram 4.6 dev · sd.cpp Q4_K_M",
            "provider": "Ideogram · leejet",
            "repo": IDEOGRAM_REPO,
            "engine": "sdcpp",
            "ggufRepo": IDEOGRAM_REPO,
            "ggufFile": IDEOGRAM_FILE,
            "sdcppAux": {
                "--vae": {
                    "repo": "black-forest-labs/FLUX.2-klein-4B",
                    "file": "vae/diffusion_pytorch_model.safetensors",
                },
                "--llm": {
                    "repo": "Qwen/Qwen3-VL-8B-Instruct-GGUF",
                    "file": "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
                },
            },
            "sdcppArgs": ["--sampling-method", "euler", "--fa"],
            "defaultSteps": 12,
            "cfgOverride": 1.0,
            "minSide": 256,
            "link": "https://huggingface.co/leejet/Ideogram-4.6-dev-GGUF",
            "runtime": "stable-diffusion.cpp (subprocess)",
            "styleTags": ["typography", "photoreal", "detailed", "gguf", "cross-platform"],
            "taskSupport": ["txt2img", "img2img"],
            "sizeGb": 5.8,
            # RTX 4090, 2026-12-14, above the idle card: 9.9 GB at 1024 px, 10.4 GB editing one picture, 11.3 GB at
            # 1536 px, 17.0 GB at 2048 px. Q8_0 needs 14.0 GB at 1024 px and drew text no better.
            "runtimeFootprintCudaGb": 10.5,
            "runtimeFootprintGb": 12.0,  # everything in one memory: its three files (11.0 GB) and room to work
            "loadMemoryGb": 6.0,  # beside a card: one file after the other goes through system memory
            "footprintBasis": "measured",
            "footprintMeasuredOn": "cuda",
            # RTX 4090 through the app's engine, files in the OS cache (load 2.9 s + decode 0.7 s included). Sampling
            # alone: 768 px 2.7 s, 1024 px 4.9, 1536 px 12.8, 2048 px 30.9; the fit is within 5 % of those.
            "estimatedGenerationSeconds": 8.5,
            "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 12, "fixed": 0.42, "quad": 5000},
            "recommendedResolution": "1024x1024",
            "note": (
                "Ideogram 4.6 dev as a 4-bit GGUF through stable-diffusion.cpp: strong at written text, and edits "
                "from up to 4 reference pictures (say what to change; each picture adds time and memory). Runs 12 "
                "steps with no guidance or negative prompt. The first run also fetches the Qwen3-VL-8B text encoder "
                "(5 GB, shared with the Qwen-Image-2.1 rows) and the VAE (0.2 GB). Commercial use is free only "
                "below US$1 million annual revenue, affiliates included. Needs stable-diffusion.cpp build 1218 or "
                "newer."
            ),
            "releaseDate": "2026-12",
        },
    ],
}
