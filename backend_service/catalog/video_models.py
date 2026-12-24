"""Curated catalog of video generation models.

This module mirrors the shape of ``image_models.py`` so the frontend can reuse
the same UI patterns (families -> variants, downloads, discover tab). See
``backend_service/routes/video.py`` for the API surface.
"""

from __future__ import annotations

from typing import Any

from backend_service.catalog.video_ltx25 import LTX25_NVIDIA_FAMILY
from backend_service.catalog.video_minimax_h3 import MINIMAX_H3_FAMILY
from backend_service.catalog import licences


# ``runtimeFootprintCpuGb`` (a computer without an NVIDIA card, or an Intel Mac) is worked out and not measured: PyTorch
# holds the whole pipeline in system memory there, in full precision, so everything but a GGUF transformer takes 4 bytes a
# weight (counted from the files' headers on the Hub, 2026-12-22): the text encoder alone is 19.0 GB for LTX-Video and
# CogVideoX and 22.7 GB for Wan. Added to it is what the clip works in: about 5 GB, 8 GB for the larger models.
#
# The other figures, for a clip at the row's own size: ``runtimeFootprintGb`` is the whole pipeline in one memory (a Mac, or
# a card with room for it, unless ``fullGpuFootprintGb`` says less for the card), ``runtimeFootprintCudaGb`` what an NVIDIA
# card holds when the parts take turns there, and ``loadMemoryGb`` the system memory beside that card, where they wait.
# None is below the weights that are together there and what the clip works in: on a card 0.071 GB per 1,000 latent tokens
# (RTX 4090, Wan 2.2 TI2V-5B at four sizes). tests/test_media_weights.py holds them to it; the sizes of the parts are in
# ``video_runtime.defaults.VIDEO_WEIGHTS_GB``.

# D-44: rows that are slow on some kinds of machine. ``slowOn`` is a list of platform entries; the app
# shows "Slow on this computer" with the reason when the current machine matches an entry, and shows
# nothing otherwise. Rows stay listed and runnable; sizes, frames and defaults are untouched.
#
# Entry keys:
#   platform       "apple-mps" (Apple Silicon), "cpu-only" (no usable GPU: Windows or Linux without an
#                  NVIDIA card, or an Intel Mac) or "cuda" (NVIDIA; unused until a measurement says so).
#   basis          "measured" (then seconds, measuredOn, measuredDate, size and frames say what was timed
#                  and where) or "expected" (not timed: the note says so and shows no number).
#   reason         key the UI turns into a translated sentence: "pytorch-apple-gpu", "bf16-full-size",
#                  "no-gpu-cpu".
#   alternativeId  a faster catalog row that runs on that kind of machine (none for cpu-only).
KANDINSKY6_ID = "kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers"

# Peak process memory of a clip on the ltx-2-mlx engine, as (million pixels x frames, GB) pairs: 768x512x97 is 38,
# 1280x704x121 is 109, 1920x1088x121 is 253. Measured on LTX-2.5 q4, 2026-10-29 and 2026-12-14, 64 GB Apple Silicon.
# A start picture costs far more at the full-size pass: 26 GB against 19 at 720p and 45 against 27 at 1080p, 5 s.
LTX2_MLX_CLIP_GB = {
    "words": ((38.1, 17.0), (109.0, 19.0), (252.8, 27.0)),
    "picture": ((48.3, 19.0), (102.4, 26.0), (252.8, 45.0)),
}
SLOW_ALTERNATIVE_APPLE ="dgrauet/ltx-2.3-mlx-q4"  # ltx-2-mlx runs on Apple Silicon only; 2.3 needs no licence step (2.5 is gated)

# Wan runs through diffusers on the Apple GPU (MPS); not timed on these rows, so no number.
SLOW_APPLE_WAN: dict[str, Any] = {
    "platform": "apple-mps",
    "basis": "expected",
    "reason": "pytorch-apple-gpu",
    "alternativeId": SLOW_ALTERNATIVE_APPLE,
}

# The older full-size bf16 LTX rows (mlx-video, 40 GB footprint). Only LTX-2.3 distilled was timed.
SLOW_APPLE_BF16_EXPECTED: dict[str, Any] = {
    "platform": "apple-mps",
    "basis": "expected",
    "reason": "bf16-full-size",
    "alternativeId": SLOW_ALTERNATIVE_APPLE,
}

# LTX-2.3 distilled bf16 (mlx-video), 768x512, 33 frames: 1130 s (34 s/frame), 40 GB footprint.
# Source: ProjectHub research/m4max-generation-times.md, measured 2026-10-21.
SLOW_APPLE_LTX23_BF16_MEASURED: dict[str, Any] = {
    "platform": "apple-mps",
    "basis": "measured",
    "reason": "bf16-full-size",
    "seconds": 1130.0,
    "measuredOn": "M4 Max, 64 GB",
    "measuredDate": "2026-10-21",
    "size": "768x512",
    "frames": 33,
    "alternativeId": SLOW_ALTERNATIVE_APPLE,
}

# Every diffusion video row on a machine with no usable GPU. Not timed, so no number, no faster row.
SLOW_CPU_ONLY_EXPECTED: dict[str, Any] = {
    "platform": "cpu-only",
    "basis": "expected",
    "reason": "no-gpu-cpu",
}


VIDEO_MODEL_FAMILIES: list[dict[str, Any]] = [
    {
        "id": "ltx-video",
        "name": "LTX-Video",
        "provider": "Lightricks",
        "headline": "Fast text-to-video model tuned for consumer hardware.",
        "summary": "First target for local video generation. Short clips (2-5s) at 768x512 with solid motion quality.",
        "updatedLabel": "Planned — first wave",
        "badges": ["Fast", "Small", "Apache 2.0"],
        "defaultVariantId": "Lightricks/LTX-Video",
        "variants": [
            {
                "id": "Lightricks/LTX-Video",
                "licence": licences.LTXV_RAIL_M,
                "familyId": "ltx-video",
                "name": "LTX-Video",
                "provider": "Lightricks",
                "repo": "Lightricks/LTX-Video",
                "link": "https://huggingface.co/Lightricks/LTX-Video",
                "runtime": "diffusers LTXPipeline",
                "styleTags": ["general", "fast", "motion"],
                "taskSupport": ["txt2video"],
                "sizeGb": 2.0,
                "runtimeFootprintGb": 16.7,
                "runtimeFootprintCudaGb": 10.5,
                "runtimeFootprintCpuGb": 33.4,
                "loadMemoryGb": 14.5,
                # Lightricks' card: 30 steps; guidance 3 is the pipeline's own default.
                "defaultSteps": 30,
                "cfgOverride": 3.0,
                "recommendedResolution": "768x512",
                "defaultDurationSeconds": 4.0,
                "note": "Small, fast, Apache 2.0 — best starter pick for a local video runtime.",
                "estimatedGenerationSeconds": 45.0,
                "estimateRef": {"width": 768, "height": 512, "frames": 97, "steps": 30},  # FU-165 reference: 4 s x 24 fps + 1; row defaultSteps
                "slowOn": [SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2024-11",
            },
            {
                "id": "Lightricks/LTX-Video-gguf-q4km",
                "licence": licences.LTXV_RAIL_M,
                "familyId": "ltx-video",
                "name": "LTX-Video · GGUF Q4_K_M",
                "provider": "Lightricks · city96",
                "repo": "Lightricks/LTX-Video",
                "ggufRepo": "city96/LTX-Video-gguf",
                "ggufFile": "ltx-video-2b-v0.9-Q4_K_M.gguf",
                "link": "https://huggingface.co/city96/LTX-Video-gguf",
                "runtime": "diffusers LTXPipeline + GGUF transformer",
                "styleTags": ["general", "fast", "motion", "gguf"],
                "taskSupport": ["txt2video"],
                "sizeGb": 1.4,
                "runtimeFootprintGb": 14.5,
                "runtimeFootprintCudaGb": 10.5,
                "runtimeFootprintCpuGb": 27.1,
                "loadMemoryGb": 12.0,
                # Lightricks' card: 30 steps; guidance 3 is the pipeline's own default.
                "defaultSteps": 30,
                "cfgOverride": 3.0,
                "recommendedResolution": "768x512",
                "defaultDurationSeconds": 4.0,
                "note": "GGUF Q4_K_M — a smaller transformer. The text encoder and the VAE keep their size, so it saves about 2 GB of memory.",
                "estimatedGenerationSeconds": 50.0,
                "estimateRef": {"width": 768, "height": 512, "frames": 97, "steps": 30},  # FU-165 reference: 4 s x 24 fps + 1; row defaultSteps
                "slowOn": [SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2024-12",
            },
            {
                "id": "Lightricks/LTX-Video-gguf-q6k",
                "licence": licences.LTXV_RAIL_M,
                "familyId": "ltx-video",
                "name": "LTX-Video · GGUF Q6_K",
                "provider": "Lightricks · city96",
                "repo": "Lightricks/LTX-Video",
                "ggufRepo": "city96/LTX-Video-gguf",
                "ggufFile": "ltx-video-2b-v0.9-Q6_K.gguf",
                "link": "https://huggingface.co/city96/LTX-Video-gguf",
                "runtime": "diffusers LTXPipeline + GGUF transformer",
                "styleTags": ["general", "motion", "quality", "gguf"],
                "taskSupport": ["txt2video"],
                "sizeGb": 1.7,
                "runtimeFootprintGb": 14.8,
                "runtimeFootprintCudaGb": 10.5,
                "runtimeFootprintCpuGb": 27.4,
                "loadMemoryGb": 12.5,
                # Lightricks' card: 30 steps; guidance 3 is the pipeline's own default.
                "defaultSteps": 30,
                "cfgOverride": 3.0,
                "recommendedResolution": "768x512",
                "defaultDurationSeconds": 4.0,
                "note": "GGUF Q6_K — mid-point between Q4 footprint and Q8 fidelity.",
                "estimatedGenerationSeconds": 48.0,
                "estimateRef": {"width": 768, "height": 512, "frames": 97, "steps": 30},  # FU-165 reference: 4 s x 24 fps + 1; row defaultSteps
                "slowOn": [SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2024-12",
            },
            {
                "id": "Lightricks/LTX-Video-gguf-q8",
                "licence": licences.LTXV_RAIL_M,
                "familyId": "ltx-video",
                "name": "LTX-Video · GGUF Q8_0",
                "provider": "Lightricks · city96",
                "repo": "Lightricks/LTX-Video",
                "ggufRepo": "city96/LTX-Video-gguf",
                "ggufFile": "ltx-video-2b-v0.9-Q8_0.gguf",
                "link": "https://huggingface.co/city96/LTX-Video-gguf",
                "runtime": "diffusers LTXPipeline + GGUF transformer",
                "styleTags": ["general", "motion", "quality", "gguf"],
                "taskSupport": ["txt2video"],
                "sizeGb": 2.2,
                "runtimeFootprintGb": 15.2,
                "runtimeFootprintCudaGb": 10.5,
                "runtimeFootprintCpuGb": 27.9,
                "loadMemoryGb": 13.0,
                # Lightricks' card: 30 steps; guidance 3 is the pipeline's own default.
                "defaultSteps": 30,
                "cfgOverride": 3.0,
                "recommendedResolution": "768x512",
                "defaultDurationSeconds": 4.0,
                "note": "GGUF Q8_0 — near-bf16 quality at roughly half the memory.",
                "estimatedGenerationSeconds": 46.0,
                "estimateRef": {"width": 768, "height": 512, "frames": 97, "steps": 30},  # FU-165 reference: 4 s x 24 fps + 1; row defaultSteps
                "slowOn": [SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2024-12",
            },
        ],
    },
    {
        "id": "ltx-2-diffusers",
        "name": "LTX-2.3 (NVIDIA)",
        "provider": "Lightricks",
        "headline": "LTX-2.3 with sound on NVIDIA GPUs: a 4-bit pack for 24 GB cards, bf16 packs for large ones.",
        "summary": (
            "The newest open video model that ships for torch: video and stereo sound made together, text to video, "
            "from a start picture, or between a start and an end picture. The 4-bit pack (about 31 GB) runs on a 24 GB "
            "card with offloading; the official bf16 packs (about 95 GB) are for 80 GB cards and for machines with "
            "unified memory such as the DGX Spark. The distilled models run 8 steps with no guidance. "
            "Weights: LTX-2 community licence (free below US$10M annual revenue)."
        ),
        "updatedLabel": "Diffusers · NVIDIA",
        "badges": ["Sound", "NVIDIA", "Quantized"],
        "defaultVariantId": "OzzyGT/LTX-2.3-Distilled-bnb-nf4",
        "variants": [
            {
                "id": "OzzyGT/LTX-2.3-Distilled-bnb-nf4",
                "licence": licences.LTX_2_COMMUNITY,
                "familyId": "ltx-2-diffusers",
                "name": "LTX-2.3 · distilled 4-bit (diffusers)",
                "provider": "Lightricks · OzzyGT (conversion)",
                "repo": "OzzyGT/LTX-2.3-Distilled-bnb-nf4",
                "link": "https://huggingface.co/OzzyGT/LTX-2.3-Distilled-bnb-nf4",
                "runtime": "diffusers LTX2Pipeline",
                "styleTags": ["general", "fast", "motion", "audio", "quantized"],
                "taskSupport": ["txt2video", "img2video"],
                "cudaOnly": True,
                "needsNvidia": True,  # bitsandbytes runs the 4-bit parts on an NVIDIA card only
                # 14.4 GB transformer + 8.4 GB Gemma 3 text encoder (both bitsandbytes NF4) + 6.3 GB connectors +
                # 1.8 GB VAEs and vocoder: 31 GB on disk and about 25 GB in memory.
                "sizeGb": 31.0,
                # On a card in turns, measured on an RTX 4090 (24 GB), 768x512, 97 frames, 8 steps: peak 22.3 GB (22.9 GB seen in a
                # longer session). The first estimate, 25 GB, made the catalog call the row "won't fit" on the
                # one kind of card it was built for, and the agent bridge and Storyboard then refused it.
                "runtimeFootprintGb": 33.0,  # all 30 GB of it on a larger card (estimated)
                "runtimeFootprintCudaGb": 22.5,
                # Every part waits in system memory for its turn on the card.
                "loadMemoryGb": 30.0,
                "footprintBasis": "measured",
                "footprintMeasuredOn": "cuda",
                # Lightricks' distilled schedule: 8 steps, no guidance (it sets both itself).
                "defaultSteps": 8,
                "cfgOverride": 1.0,
                "fixedSteps": True,
                "recommendedResolution": "768x512",
                "defaultDurationSeconds": 4.0,
                "note": (
                    "Distilled LTX-2.3 with 4-bit (NF4) weights from a community conversion of the Lightricks model: "
                    "stereo sound, 8 steps, no guidance (steps, guidance and negative prompt do not apply). For NVIDIA "
                    "cards with 24 GB or more (components are moved on and off the card as they are needed, so a "
                    "bigger card is faster, not required to be bigger); not for smaller cards. Takes a start "
                    "picture and an end picture. Sizes are multiples of 32, clips 8k+1 frames. Weights: LTX-2 "
                    "community licence (free below US$10M annual revenue)."
                ),
                "estimatedGenerationSeconds": 70.0,
                "estimateRef": {"width": 768, "height": 512, "frames": 97, "steps": 8, "ignoresSteps": True},  # FU-165 reference: 4 s x 24 fps + 1; distilled 8-step schedule
                "slowOn": [SLOW_CPU_ONLY_EXPECTED],
                # Lip sync (D-103 route b, lipsync_runtime): a start still plus a vocal clip (3 to 8 s) in a worker
                # process, the audio held fixed while the picture is denoised. Measured in the spike on an RTX 4090
                # 24 GB with 64 GB RAM, 768x512, 121 frames (5.04 s): 110-126 s per shot in a fresh process (load
                # 35 s, denoise 64-69 s, decode and mux), whole-card GPU peak 21.8 GB above idle, host RAM peak
                # 36.4-37.0 GB. Phase 1 through the app routes (2026-11-20, same card): 157 s cold (load 64 s), 70 s with
                # the worker warm, whole-card peak 22.5 GB above idle on the cold shot, worker RSS 34 GB. The gate refuses
                # below a 24 GB card, about 22 GB free on it, or 37 GB free RAM.
                # Weights: LTX-2 community licence (free below US$10M annual revenue).
                "lipSync": {
                    "engine": "diffusers LTX2ImageToVideoPipeline, audio held fixed",
                    "basis": "measured",
                    "measuredOn": "RTX 4090 24 GB, 64 GB RAM, Windows 11",
                    "secondsPerShot": 118.0,
                    "secondsRange": [110.0, 126.0],
                    "secondsPerShotWarm": 70.0,  # phase 1, pipeline kept in the worker between shots
                    "estimateRef": {"width": 768, "height": 512, "frames": 121},
                    "cardGb": 24.0,
                    "freeVramGb": 22.0,
                    "hostRamGb": 37.0,
                    "minSeconds": 3.0,
                    "maxSeconds": 8.0,
                },
                "availableLocally": False,
                "releaseDate": "2026-03",
            },
            {
                "id": "diffusers/LTX-2.3-Distilled-Diffusers",
                "licence": licences.LTX_2_COMMUNITY,
                "familyId": "ltx-2-diffusers",
                "name": "LTX-2.3 · distilled bf16 (diffusers)",
                "provider": "Lightricks · Hugging Face diffusers",
                "repo": "diffusers/LTX-2.3-Distilled-Diffusers",
                "link": "https://huggingface.co/diffusers/LTX-2.3-Distilled-Diffusers",
                "runtime": "diffusers LTX2Pipeline",
                "styleTags": ["general", "fast", "motion", "audio", "heavy"],
                "taskSupport": ["txt2video", "img2video"],
                "cudaOnly": True,
                # Official repo: the Gemma 3 12B text encoder is stored in fp32 (48.7 GB) and loads as bf16, so the
                # pipeline needs about 76 GB in memory against ~100 GB on disk.
                "sizeGb": 101.0,
                "runtimeFootprintGb": 76.0,
                "runtimeFootprintCudaGb": 45.0,
                # Without a card in full precision: the text encoder's 48.7 GB, twice the rest and 8 GB to work in.
                "runtimeFootprintCpuGb": 161.3,
                "loadMemoryGb": 80.0,
                "footprintBasis": "estimated",
                # Lightricks' distilled schedule: 8 steps, no guidance (it sets both itself).
                "defaultSteps": 8,
                "cfgOverride": 1.0,
                "fixedSteps": True,
                "recommendedResolution": "768x512",
                "defaultDurationSeconds": 4.0,
                "note": (
                    "Distilled LTX-2.3 at full precision: stereo sound, 8 steps, no guidance. About 76 GB in memory: "
                    "for 80 GB NVIDIA cards (H100, RTX PRO 6000) and unified-memory machines such as the DGX Spark. "
                    "Smaller cards should use the 4-bit row above. Takes a start picture and an end picture. "
                    "Weights: LTX-2 community licence (free below US$10M annual revenue)."
                ),
                "estimatedGenerationSeconds": 60.0,
                "estimateRef": {"width": 768, "height": 512, "frames": 97, "steps": 8, "ignoresSteps": True},  # FU-165 reference: 4 s x 24 fps + 1; distilled 8-step schedule
                "slowOn": [SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2026-05",
            },
            {
                "id": "diffusers/LTX-2.3-Diffusers",
                "licence": licences.LTX_2_COMMUNITY,
                "familyId": "ltx-2-diffusers",
                "name": "LTX-2.3 · dev bf16 (diffusers)",
                "provider": "Lightricks · Hugging Face diffusers",
                "repo": "diffusers/LTX-2.3-Diffusers",
                "link": "https://huggingface.co/diffusers/LTX-2.3-Diffusers",
                "runtime": "diffusers LTX2Pipeline",
                "styleTags": ["general", "quality", "motion", "audio", "heavy"],
                "taskSupport": ["txt2video", "img2video"],
                "cudaOnly": True,
                "sizeGb": 101.3,
                "runtimeFootprintGb": 76.0,
                "runtimeFootprintCudaGb": 45.0,
                "runtimeFootprintCpuGb": 161.9,
                "loadMemoryGb": 80.0,
                "footprintBasis": "estimated",
                # Lightricks' own pipelines (LTX_2_3_PARAMS): 30 steps, guidance 3.
                "defaultSteps": 30,
                "cfgOverride": 3.0,
                "recommendedResolution": "768x512",
                "defaultDurationSeconds": 4.0,
                "note": (
                    "The full LTX-2.3 model: 30 steps with guidance, the best fidelity, about 4 times the work of the "
                    "distilled one. About 76 GB in memory: for 80 GB NVIDIA cards and the DGX Spark. Takes a start "
                    "picture and an end picture. Weights: LTX-2 community licence (free below US$10M annual revenue)."
                ),
                "estimatedGenerationSeconds": 240.0,
                "estimateRef": {"width": 768, "height": 512, "frames": 97, "steps": 30},  # FU-165 reference: 4 s x 24 fps + 1; row defaultSteps
                "slowOn": [SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2026-05",
            },
        ],
    },
    # LTX-2.5 on NVIDIA (gated, estimated figures): rows live in video_ltx25.py.
    {
        **LTX25_NVIDIA_FAMILY,
        "variants": [{**v, "slowOn": [SLOW_CPU_ONLY_EXPECTED]} for v in LTX25_NVIDIA_FAMILY["variants"]],
    },
    {
        "id": "ltx-2",
        "name": "LTX-2 (MLX)",
        "provider": "Lightricks · prince-canuma",
        "headline": "LTX-2.5 with sound on Apple Silicon: a 4 s clip in about 2 minutes.",
        "summary": (
            "LTX-2.5 and LTX-2.3 q4 run on their own MLX engine (ltx-2-mlx): the fastest and cleanest video "
            "path on a Mac, with stereo sound. The prince-canuma LTX-2 and LTX-2.3 rows "
            "run through Blaizzy/mlx-video: distilled variants are fast iteration paths with "
            "fixed low-step sampling, 'dev' variants run CFG steps for best fidelity. Neither "
            "uses torch or MPS."
        ),
        "updatedLabel": "Native MLX",
        "badges": ["MLX Native", "Apple Silicon", "Apache 2.0"],
        "defaultVariantId": "dgrauet/ltx-2.5-mlx-q4",
        "variants": [
            {
                "id": "prince-canuma/LTX-2-distilled",
                "licence": licences.LTX_2_COMMUNITY,
                "familyId": "ltx-2",
                "name": "LTX-2 · distilled (MLX)",
                "provider": "Lightricks · prince-canuma",
                "repo": "prince-canuma/LTX-2-distilled",
                "link": "https://huggingface.co/prince-canuma/LTX-2-distilled",
                "runtime": "mlx-video (MLX native)",
                "styleTags": ["general", "fast", "motion", "mlx"],
                "taskSupport": ["txt2video"],
                "sizeGb": 93.1,
                # Measured 2026-10-21 on LTX-2.3 distilled (M4 Max 64 GB, 768x512, 33 frames,
                # 8 steps): mlx-video's own peak 37.2 GB, process footprint 40.0 GB. All four
                # rows share the 19B transformer (38 GB bf16) and the Gemma 3 12B text
                # encoder, which is freed before the transformer loads.
                "runtimeFootprintGb": 40.0,
                # Lightricks' distilled schedule: 8 steps, no guidance (it sets both itself).
                "defaultSteps": 8,
                "cfgOverride": 1.0,
                "fixedSteps": True,
                "recommendedResolution": "768x512",
                "defaultDurationSeconds": 4.0,
                "note": "Distilled LTX-2 — fastest MLX path for previews. Use the dev variant for final fidelity.",
                # Distilled is 8 + 3 fixed sampler passes with CFG off; STG is
                # ignored. Real-world wall time on M4 Max at 768×512 / 4 s
                # lands around 90 s including model load.
                "estimatedGenerationSeconds": 1130.0,  # same sampler as LTX-2.3 distilled (measured there)
                "estimateRef": {"width": 768, "height": 512, "frames": 33, "steps": 8, "ignoresSteps": True},  # FU-165 reference: the LTX-2.3 distilled run it copies: 768x512, 33 frames
                "slowOn": [SLOW_APPLE_BF16_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2026-01",
            },
            {
                "id": "prince-canuma/LTX-2-dev",
                "licence": licences.LTX_2_COMMUNITY,
                "familyId": "ltx-2",
                "name": "LTX-2 · dev (MLX)",
                "provider": "Lightricks · prince-canuma",
                "repo": "prince-canuma/LTX-2-dev",
                "link": "https://huggingface.co/prince-canuma/LTX-2-dev",
                "runtime": "mlx-video (MLX native)",
                "styleTags": ["general", "quality", "motion", "mlx"],
                "taskSupport": ["txt2video"],
                "sizeGb": 93.1,
                # Measured 2026-10-21 on LTX-2.3 distilled (M4 Max 64 GB, 768x512, 33 frames,
                # 8 steps): mlx-video's own peak 37.2 GB, process footprint 40.0 GB. All four
                # rows share the 19B transformer (38 GB bf16) and the Gemma 3 12B text
                # encoder, which is freed before the transformer loads.
                "runtimeFootprintGb": 40.0,
                # Lightricks' own pipelines (LTX_2_PARAMS): 40 steps, guidance 3.
                "defaultSteps": 40,
                "cfgOverride": 3.0,
                "recommendedResolution": "768x512",
                "defaultDurationSeconds": 4.0,
                "note": "Full LTX-2 dev weights — higher fidelity, longer sampling than distilled.",
                # Dev runs single-stage CFG sampling; with STG=1.0 (default)
                # that's 3 forward passes per step. ~600 s for a 4-s clip at
                # 30 steps on M4 Max. Drops to ~400 s with STG=0.0. Worked out for the row's 40 steps.
                "estimatedGenerationSeconds": 792.0,
                "estimateRef": {"width": 768, "height": 512, "frames": 97, "steps": 40},  # 4 s x 24 fps + 1; row defaultSteps
                # Fast-preview swap target — Studio toggle renders the
                # distilled sibling instead so the user gets a quick draft
                # of the same prompt + seed in ~1/6 of the time.
                "fastPreviewSiblingId": "prince-canuma/LTX-2-distilled",
                "slowOn": [SLOW_APPLE_BF16_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2026-01",
            },
            {
                "id": "prince-canuma/LTX-2.3-distilled",
                "licence": licences.LTX_2_COMMUNITY,
                "familyId": "ltx-2",
                "name": "LTX-2.3 · distilled (MLX)",
                "provider": "Lightricks · prince-canuma",
                "repo": "prince-canuma/LTX-2.3-distilled",
                "textEncoderRepo": "prince-canuma/LTX-2-distilled",
                "link": "https://huggingface.co/prince-canuma/LTX-2.3-distilled",
                "runtime": "mlx-video (MLX native)",
                "styleTags": ["general", "fast", "motion", "mlx"],
                "taskSupport": ["txt2video"],
                "sizeGb": 49.2,
                # Measured 2026-10-21 on LTX-2.3 distilled (M4 Max 64 GB, 768x512, 33 frames,
                # 8 steps): mlx-video's own peak 37.2 GB, process footprint 40.0 GB. All four
                # rows share the 19B transformer (38 GB bf16) and the Gemma 3 12B text
                # encoder, which is freed before the transformer loads.
                "runtimeFootprintGb": 40.0,
                # Lightricks' distilled schedule: 8 steps, no guidance (it sets both itself).
                "defaultSteps": 8,
                "cfgOverride": 1.0,
                "fixedSteps": True,
                "recommendedResolution": "768x512",
                "defaultDurationSeconds": 4.0,
                "note": "LTX-2.3 distilled — refreshed fast preview path with sharper texture detail vs LTX-2. Use the dev variant for final fidelity. Also needs the shared 49 GB text encoder from LTX-2 distilled (downloaded with it).",
                # Same fixed 8 + 3 sampler shape as LTX-2 distilled with the
                # 2.3 weight refresh; wall time tracks the LTX-2 distilled
                # entry within measurement noise.
                "estimatedGenerationSeconds": 1130.0,  # measured with the footprint above (34 s/frame)
                "estimateRef": {"width": 768, "height": 512, "frames": 33, "steps": 8, "ignoresSteps": True},  # FU-165 reference: measured at 768x512, 33 frames
                "slowOn": [SLOW_APPLE_LTX23_BF16_MEASURED],
                "availableLocally": False,
                "releaseDate": "2026-03",
            },
            {
                "id": "dgrauet/ltx-2.3-mlx-q4",
                "licence": licences.LTX_2_COMMUNITY,
                "familyId": "ltx-2",
                "name": "LTX-2.3 · distilled q4 (ltx-2-mlx)",
                "provider": "Lightricks · dgrauet",
                "repo": "dgrauet/ltx-2.3-mlx-q4",
                "link": "https://huggingface.co/dgrauet/ltx-2.3-mlx-q4",
                "runtime": "ltx-2-mlx (MLX native)",
                "styleTags": ["general", "fast", "motion", "audio", "mlx"],
                "taskSupport": ["txt2video", "img2video"],
                # The repo holds three transformers and two LoRAs (60 GB); the distilled
                # pipeline reads 20.4 GB of it, plus the 8.1 GB Gemma 3 text encoder.
                "sizeGb": 28.5,
                # Measured 2026-10-29 (M4 Max 64 GB, process footprint sampled every 3 s): 15.0 GB
                # on 768x512 x 25 frames, and 18 GB on both 768x512 x 257 frames (10.7 s, 352 s)
                # and 1280x704 x 121 frames (5 s, 363 s), from words.
                "runtimeFootprintGb": 20.0,
                # Same engine and passes as LTX-2.5 q4; its own runs (18 GB at 1280x704 x 121) sit 1 GB under these.
                "clipMemoryGb": LTX2_MLX_CLIP_GB,
                # Lightricks' distilled schedule: 8 steps, no guidance (it sets both itself).
                "defaultSteps": 8,
                "cfgOverride": 1.0,
                "fixedSteps": True,
                "recommendedResolution": "768x512",
                "defaultDurationSeconds": 4.0,
                "note": (
                    "LTX-2.3 distilled on its own MLX engine: stereo sound, 8 + 3 denoise passes, no guidance "
                    "(steps, guidance and negative prompt do not apply). Needs the LTX-2.3 MLX engine, installed "
                    "from the Video Studio. Sizes are multiples of 64. Weights: LTX-2 community licence (free below US$10M "
                    "annual revenue)."
                ),
                # Measured: 155 s for a 4 s clip (97 frames, 768x512, with sound) including the
                # model load; 40 s for 25 frames at 512x320. LTX-2.3 through mlx-video took
                # 1130 s for 33 frames.
                "estimatedGenerationSeconds": 155.0,
                # FU-165: measured at 768x512, 97 frames; fixed / quad are the LTX-2.5 q4 fit on the same engine
                # (ltx-2-mlx, model load in every run), not fitted on this row.
                "estimateRef": {"width": 768, "height": 512, "frames": 97, "steps": 8, "fixed": 0.15, "quad": 240000, "ignoresSteps": True},
                "downloadFiles": [
                    "transformer-distilled-1.1.safetensors",
                    "connector.safetensors",
                    "vae_decoder.safetensors",
                    "vae_encoder.safetensors",
                    "audio_vae.safetensors",
                    "vocoder.safetensors",
                    "spatial_upscaler_x2_v1_1.safetensors",
                    "*.json",
                    "LICENSE",
                ],
                "downloadCompanions": [
                    {"repo": "mlx-community/gemma-3-12b-it-4bit", "patterns": ["*"]},
                ],
                # Lip sync (a start still plus a vocal clip, 3 to 8 s) through ltx-2-mlx `a2v --distilled`. Wired
                # but NEVER RUN on a Mac: no time or memory measured, and whether this pack's audio_vae file holds
                # the encoder half a2v needs is not checked (FU-370). Weights: LTX-2 community licence (free below
                # US$10M annual revenue).
                "lipSync": {"engine": "ltx-2-mlx a2v --distilled", "basis": "untested", "minSeconds": 3.0, "maxSeconds": 8.0},
                "availableLocally": False,
                "releaseDate": "2026-03",
            },
            {
                "id": "dgrauet/ltx-2.5-mlx-q4",
                "licence": licences.LTX_2_X_COMMUNITY,
                "familyId": "ltx-2",
                "name": "LTX-2.5 · distilled q4 (ltx-2-mlx)",
                "provider": "Lightricks · dgrauet",
                "repo": "dgrauet/ltx-2.5-mlx-q4",
                "link": "https://huggingface.co/dgrauet/ltx-2.5-mlx-q4",
                "runtime": "ltx-2-mlx (MLX native)",
                "styleTags": ["general", "fast", "motion", "audio", "mlx"],
                "taskSupport": ["txt2video", "img2video"],
                # The repo holds the dev transformer and a distilled LoRA as well (50.7 GB);
                # the distilled pipeline reads the distilled transformer, the Gemma 4 text
                # encoder bundled in the pack and the small VAE / vocoder / upscaler files.
                "sizeGb": 28.7,
                # Measured 2026-10-29 (M4 Max 64 GB, process footprint sampled every 3 s): 17 GB on a
                # 4 s 768x512 clip (97 frames), 128 s including the model load, against 155 s and 18 GB
                # for LTX-2.3 with the same prompt and seed.
                "runtimeFootprintGb": 17.0,
                "footprintBasis": "measured",
                "clipMemoryGb": LTX2_MLX_CLIP_GB,
                # Lightricks' distilled schedule: 8 steps, no guidance (it sets both itself).
                "defaultSteps": 8,
                "cfgOverride": 1.0,
                "fixedSteps": True,
                "recommendedResolution": "768x512",
                "defaultDurationSeconds": 4.0,
                "note": (
                    "LTX-2.5 distilled on the same MLX engine as LTX-2.3: stereo sound, 8 + 3 denoise passes, "
                    "no guidance (steps, guidance and negative prompt do not apply). Gated: accept the licence "
                    "on Hugging Face first, and add a Hugging Face token with read access in Settings. Needs the "
                    "LTX-2.3 MLX engine, installed from the Video Studio. Sizes are multiples of 64. Weights: "
                    "LTX-2.x Community License (free commercial use below US$10M annual revenue)."
                ),
                # 2026-11-14, M4 Max, each run loads the model: 128.9 and 142.8 s at 768x512 x 97 frames (128 s on
                # 2026-10-29). Size and length: 77.7 s at 49 frames, 62.7 s at 512x320 x 97, 109.7 / 210.7 s at
                # 1024x576 x 49 / 97. Refit 2026-12-15 on 110 runs of this row at 28 sizes on the same Mac (256x256 x 41
                # to 1280x704 x 113 and 960x512 x 185, from the Video and Studio outputs' own timings): fixed 0.15 and
                # quad 240,000 are within 9 % rms (19 % at worst), where the earlier linear fit (fixed 0.1, quad 1e9)
                # was 11 % rms and 21 % low on the longest clips: time grows faster than size x frames once a clip is
                # larger than about 960x512 x 121. A full-size clip is past every run (1920x1088 x 121 is 2.5 times
                # the largest), so its time is an estimate. Set 8 + 3 schedule.
                "estimatedGenerationSeconds": 136.0,
                "estimateRef": {"width": 768, "height": 512, "frames": 97, "steps": 8, "fixed": 0.15, "quad": 240000, "ignoresSteps": True},
                "downloadFiles": [
                    "transformer-distilled.safetensors",
                    "connector.safetensors",
                    "vae_decoder_conv.safetensors",
                    "vae_encoder_conv.safetensors",
                    "audio_vae.safetensors",
                    "vocoder.safetensors",
                    "spatial_upscaler_x2_v1_0.safetensors",
                    "text_encoder.safetensors",
                    "*.json",
                    "*.jinja",
                    "LICENSE",
                ],
                "availableLocally": False,
                "releaseDate": "2026-08",
            },
            {
                "id": "prince-canuma/LTX-2.3-dev",
                "licence": licences.LTX_2_COMMUNITY,
                "familyId": "ltx-2",
                "name": "LTX-2.3 · dev (MLX)",
                "provider": "Lightricks · prince-canuma",
                "repo": "prince-canuma/LTX-2.3-dev",
                "textEncoderRepo": "prince-canuma/LTX-2-distilled",
                "link": "https://huggingface.co/prince-canuma/LTX-2.3-dev",
                "runtime": "mlx-video (MLX native)",
                "styleTags": ["general", "quality", "motion", "mlx"],
                "taskSupport": ["txt2video"],
                "sizeGb": 49.2,
                # Measured 2026-10-21 on LTX-2.3 distilled (M4 Max 64 GB, 768x512, 33 frames,
                # 8 steps): mlx-video's own peak 37.2 GB, process footprint 40.0 GB. All four
                # rows share the 19B transformer (38 GB bf16) and the Gemma 3 12B text
                # encoder, which is freed before the transformer loads.
                "runtimeFootprintGb": 40.0,
                # Lightricks' own pipelines (LTX_2_3_PARAMS): 30 steps, guidance 3.
                "defaultSteps": 30,
                "cfgOverride": 3.0,
                "recommendedResolution": "768x512",
                "defaultDurationSeconds": 4.0,
                "note": "LTX-2.3 dev — quality tier; full sampler steps for best output. Apple Silicon native via MLX. Click Install mlx-video in Video Studio to enable. Also needs the shared 49 GB text encoder from LTX-2 distilled (downloaded with it).",
                # Dev pipeline + CFG + STG=1.0 = 3 forward passes per step;
                # observed wall time on M4 Max for a 4-s / 30-step / 768×512
                # render is ~600 s. Drops to ~400 s with STG=0.0. Old 180 s
                # estimate predated STG and the dev pipeline-mode change.
                "estimatedGenerationSeconds": 600.0,
                "estimateRef": {"width": 768, "height": 512, "frames": 97, "steps": 30},  # 4 s x 24 fps + 1; row defaultSteps
                "fastPreviewSiblingId": "prince-canuma/LTX-2.3-distilled",
                "slowOn": [SLOW_APPLE_BF16_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2026-03",
            },
        ],
    },
    {
        "id": "wan-2-1",
        "name": "Wan 2.1",
        "provider": "Alibaba",
        "headline": "Smaller Wan variants — the 1.3B is the fastest starter pick for local video.",
        "summary": "Wan 2.1 ships in a 1.3B size for NVIDIA cards from 16 GB and a 14B size for higher quality. Both use the same WanPipeline in diffusers.",
        "updatedLabel": "Planned — first wave",
        "badges": ["Small", "Fast", "Apache 2.0"],
        "defaultVariantId": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "variants": [
            {
                "id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "licence": licences.APACHE_2_0,
                "familyId": "wan-2-1",
                "name": "Wan 2.1 T2V 1.3B",
                "provider": "Alibaba",
                # The -Diffusers mirror ships the standard diffusers layout
                # (model_index.json, scheduler/, text_encoder/, transformer/,
                # vae/, tokenizer/) — the base Wan-AI repo uses a native Wan
                # format that WanPipeline.from_pretrained can't load.
                "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "link": "https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "runtime": "diffusers WanPipeline",
                "styleTags": ["general", "fast", "small"],
                "taskSupport": ["txt2video"],
                # ~16GB on disk — 1.3B is just the transformer. The repo also
                # ships a UMT5-XXL text encoder (~11GB) and VAE/CLIP weights.
                "sizeGb": 16.4,
                # 14.5 GB of weights in half precision, 11.4 GB of them the text encoder: the most a card holds when the
                # parts take turns. A Mac holds everything, and so does a card from 24 GB.
                "runtimeFootprintGb": 23.0,
                "fullGpuFootprintGb": 16.7,  # 13.5 GiB of weights, 2.7 for the clip, 0.5 beside them
                "runtimeFootprintCudaGb": 12.5,
                "runtimeFootprintCpuGb": 36.9,
                "loadMemoryGb": 15.0,
                # Wan-AI's own generate.py: 50 steps; the card's Diffusers example: guidance 5.
                "defaultSteps": 50,
                "cfgOverride": 5.0,
                "recommendedResolution": "832x480",
                "defaultDurationSeconds": 4.0,
                "note": "1.3B transformer + UMT5 text encoder. 29 GB download. Best starter pick for trying local video end-to-end on modest hardware.",
                "estimatedGenerationSeconds": 98.4,
                "estimateRef": {"width": 832, "height": 480, "frames": 65, "steps": 50},  # FU-165 reference: 4 s x 16 fps + 1; row defaultSteps
                "slowOn": [SLOW_APPLE_WAN, SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2025-02",
            },
            {
                "id": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
                "licence": licences.APACHE_2_0,
                "familyId": "wan-2-1",
                "name": "Wan 2.1 T2V 14B",
                "provider": "Alibaba",
                "repo": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
                "link": "https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers",
                "runtime": "diffusers WanPipeline",
                "styleTags": ["general", "quality", "motion"],
                "taskSupport": ["txt2video"],
                # 14B transformer in bf16 (~28GB) + UMT5-XXL text encoder (~11GB)
                # + VAE/CLIP weights.
                "sizeGb": 45.0,
                # 40.2 GB of weights in half precision, 28.6 GB of them the transformer.
                "runtimeFootprintGb": 46.0,
                "runtimeFootprintCudaGb": 34.5,
                "runtimeFootprintCpuGb": 88.4,
                "loadMemoryGb": 41.0,
                # Wan-AI's own generate.py: 50 steps; the card's Diffusers example: guidance 5.
                "defaultSteps": 50,
                "cfgOverride": 5.0,
                "recommendedResolution": "832x480",
                "defaultDurationSeconds": 5.0,
                "note": "Wan 2.1 quality tier. 80 GB download. Same WanPipeline class as the 1.3B and Wan 2.2.",
                "estimatedGenerationSeconds": 295.2,
                "estimateRef": {"width": 832, "height": 480, "frames": 81, "steps": 50},  # FU-165 reference: 5 s x 16 fps + 1; row defaultSteps
                "slowOn": [SLOW_APPLE_WAN, SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2025-02",
            },
            {
                "id": "samuelchristlie/Wan2.1-T2V-1.3B-GGUF-q4km",
                "licence": licences.APACHE_2_0,
                "familyId": "wan-2-1",
                "name": "Wan 2.1 T2V 1.3B · GGUF Q4_K_M",
                "provider": "Alibaba · samuelchristlie",
                "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "ggufRepo": "samuelchristlie/Wan2.1-T2V-1.3B-GGUF",
                "ggufFile": "Wan2.1-T2V-1.3B-Q4_K_M.gguf",
                "link": "https://huggingface.co/samuelchristlie/Wan2.1-T2V-1.3B-GGUF",
                "runtime": "diffusers WanPipeline + GGUF transformer",
                "styleTags": ["general", "fast", "small", "gguf"],
                "taskSupport": ["txt2video"],
                # ~0.9 GB GGUF transformer + ~14 GB shared UMT5-XXL/VAE base.
                "sizeGb": 14.9,
                "runtimeFootprintGb": 21.5,
                "fullGpuFootprintGb": 15.0,
                "runtimeFootprintCudaGb": 12.5,
                "runtimeFootprintCpuGb": 32.2,
                "loadMemoryGb": 13.0,
                # Wan-AI's own generate.py: 50 steps; the card's Diffusers example: guidance 5.
                "defaultSteps": 50,
                "cfgOverride": 5.0,
                "recommendedResolution": "832x480",
                "defaultDurationSeconds": 4.0,
                "note": "Q4_K_M — smallest quantized 1.3B. The text encoder and the VAE keep their size, so it saves little memory.",
                "estimatedGenerationSeconds": 114.8,
                "estimateRef": {"width": 832, "height": 480, "frames": 65, "steps": 50},  # FU-165 reference: 4 s x 16 fps + 1; row defaultSteps
                "slowOn": [SLOW_APPLE_WAN, SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2025-03",
            },
            {
                "id": "samuelchristlie/Wan2.1-T2V-1.3B-GGUF-q6k",
                "licence": licences.APACHE_2_0,
                "familyId": "wan-2-1",
                "name": "Wan 2.1 T2V 1.3B · GGUF Q6_K",
                "provider": "Alibaba · samuelchristlie",
                "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "ggufRepo": "samuelchristlie/Wan2.1-T2V-1.3B-GGUF",
                "ggufFile": "Wan2.1-T2V-1.3B-Q6_K.gguf",
                "link": "https://huggingface.co/samuelchristlie/Wan2.1-T2V-1.3B-GGUF",
                "runtime": "diffusers WanPipeline + GGUF transformer",
                "styleTags": ["general", "fast", "small", "gguf"],
                "taskSupport": ["txt2video"],
                "sizeGb": 15.2,
                "runtimeFootprintGb": 22.0,
                "fullGpuFootprintGb": 15.5,
                "runtimeFootprintCudaGb": 12.5,
                "runtimeFootprintCpuGb": 32.4,
                "loadMemoryGb": 13.0,
                # Wan-AI's own generate.py: 50 steps; the card's Diffusers example: guidance 5.
                "defaultSteps": 50,
                "cfgOverride": 5.0,
                "recommendedResolution": "832x480",
                "defaultDurationSeconds": 4.0,
                "note": "Q6_K — mid-point between Q4 footprint and Q8 fidelity; still carries the shared UMT5/VAE runtime overhead.",
                "estimatedGenerationSeconds": 111.5,
                "estimateRef": {"width": 832, "height": 480, "frames": 65, "steps": 50},  # FU-165 reference: 4 s x 16 fps + 1; row defaultSteps
                "slowOn": [SLOW_APPLE_WAN, SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2025-03",
            },
            {
                "id": "samuelchristlie/Wan2.1-T2V-1.3B-GGUF-q8",
                "licence": licences.APACHE_2_0,
                "familyId": "wan-2-1",
                "name": "Wan 2.1 T2V 1.3B · GGUF Q8_0",
                "provider": "Alibaba · samuelchristlie",
                "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "ggufRepo": "samuelchristlie/Wan2.1-T2V-1.3B-GGUF",
                "ggufFile": "Wan2.1-T2V-1.3B-Q8_0.gguf",
                "link": "https://huggingface.co/samuelchristlie/Wan2.1-T2V-1.3B-GGUF",
                "runtime": "diffusers WanPipeline + GGUF transformer",
                "styleTags": ["general", "quality", "small", "gguf"],
                "taskSupport": ["txt2video"],
                "sizeGb": 15.5,
                "runtimeFootprintGb": 22.5,
                "fullGpuFootprintGb": 16.0,
                "runtimeFootprintCudaGb": 12.5,
                "runtimeFootprintCpuGb": 32.7,
                "loadMemoryGb": 13.5,
                # Wan-AI's own generate.py: 50 steps; the card's Diffusers example: guidance 5.
                "defaultSteps": 50,
                "cfgOverride": 5.0,
                "recommendedResolution": "832x480",
                "defaultDurationSeconds": 4.0,
                "note": "Q8_0 — near-bf16 quality at roughly half the transformer footprint; shared UMT5/VAE still dominate peak RAM/VRAM.",
                "estimatedGenerationSeconds": 106.6,
                "estimateRef": {"width": 832, "height": 480, "frames": 65, "steps": 50},  # FU-165 reference: 4 s x 16 fps + 1; row defaultSteps
                "slowOn": [SLOW_APPLE_WAN, SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2025-03",
            },
            {
                "id": "city96/Wan2.1-T2V-14B-gguf-q4km",
                "licence": licences.APACHE_2_0,
                "familyId": "wan-2-1",
                "name": "Wan 2.1 T2V 14B · GGUF Q4_K_M",
                "provider": "Alibaba · city96",
                "repo": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
                "ggufRepo": "city96/Wan2.1-T2V-14B-gguf",
                "ggufFile": "wan2.1-t2v-14b-Q4_K_M.gguf",
                "link": "https://huggingface.co/city96/Wan2.1-T2V-14B-gguf",
                "runtime": "diffusers WanPipeline + GGUF transformer",
                "styleTags": ["general", "quality", "motion", "gguf"],
                "taskSupport": ["txt2video"],
                # 10.1 GB GGUF transformer + ~14 GB shared UMT5-XXL/VAE — fits
                # a 24 GB RTX 4090 with the text encoder offloaded.
                "sizeGb": 24.1,
                "runtimeFootprintGb": 27.0,
                "runtimeFootprintCudaGb": 18.0,
                "runtimeFootprintCpuGb": 41.3,
                "loadMemoryGb": 22.0,
                # Wan-AI's own generate.py: 50 steps; the card's Diffusers example: guidance 5.
                "defaultSteps": 50,
                "cfgOverride": 5.0,
                "recommendedResolution": "832x480",
                "defaultDurationSeconds": 5.0,
                "note": "Q4_K_M — unlocks Wan 2.1 14B on 24 GB VRAM without bnb.",
                "estimatedGenerationSeconds": 360.8,
                "estimateRef": {"width": 832, "height": 480, "frames": 81, "steps": 50},  # FU-165 reference: 5 s x 16 fps + 1; row defaultSteps
                "slowOn": [SLOW_APPLE_WAN, SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2025-03",
            },
            {
                "id": "city96/Wan2.1-T2V-14B-gguf-q6k",
                "licence": licences.APACHE_2_0,
                "familyId": "wan-2-1",
                "name": "Wan 2.1 T2V 14B · GGUF Q6_K",
                "provider": "Alibaba · city96",
                "repo": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
                "ggufRepo": "city96/Wan2.1-T2V-14B-gguf",
                "ggufFile": "wan2.1-t2v-14b-Q6_K.gguf",
                "link": "https://huggingface.co/city96/Wan2.1-T2V-14B-gguf",
                "runtime": "diffusers WanPipeline + GGUF transformer",
                "styleTags": ["general", "quality", "motion", "gguf"],
                "taskSupport": ["txt2video"],
                "sizeGb": 26.5,
                "runtimeFootprintGb": 30.0,
                "runtimeFootprintCudaGb": 21.0,
                "runtimeFootprintCpuGb": 43.7,
                "loadMemoryGb": 24.5,
                # Wan-AI's own generate.py: 50 steps; the card's Diffusers example: guidance 5.
                "defaultSteps": 50,
                "cfgOverride": 5.0,
                "recommendedResolution": "832x480",
                "defaultDurationSeconds": 5.0,
                "note": "Q6_K — mid-point between Q4 footprint and Q8 fidelity.",
                "estimatedGenerationSeconds": 344.4,
                "estimateRef": {"width": 832, "height": 480, "frames": 81, "steps": 50},  # FU-165 reference: 5 s x 16 fps + 1; row defaultSteps
                "slowOn": [SLOW_APPLE_WAN, SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2025-03",
            },
            {
                "id": "city96/Wan2.1-T2V-14B-gguf-q8",
                "licence": licences.APACHE_2_0,
                "familyId": "wan-2-1",
                "name": "Wan 2.1 T2V 14B · GGUF Q8_0",
                "provider": "Alibaba · city96",
                "repo": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
                "ggufRepo": "city96/Wan2.1-T2V-14B-gguf",
                "ggufFile": "wan2.1-t2v-14b-Q8_0.gguf",
                "link": "https://huggingface.co/city96/Wan2.1-T2V-14B-gguf",
                "runtime": "diffusers WanPipeline + GGUF transformer",
                "styleTags": ["general", "quality", "motion", "gguf"],
                "taskSupport": ["txt2video"],
                "sizeGb": 29.9,
                "runtimeFootprintGb": 34.0,
                "runtimeFootprintCudaGb": 25.0,
                "runtimeFootprintCpuGb": 47.1,
                "loadMemoryGb": 28.0,
                # Wan-AI's own generate.py: 50 steps; the card's Diffusers example: guidance 5.
                "defaultSteps": 50,
                "cfgOverride": 5.0,
                "recommendedResolution": "832x480",
                "defaultDurationSeconds": 5.0,
                "note": "Q8_0 — near-bf16 quality at roughly half the transformer footprint.",
                "estimatedGenerationSeconds": 328.0,
                "estimateRef": {"width": 832, "height": 480, "frames": 81, "steps": 50},  # FU-165 reference: 5 s x 16 fps + 1; row defaultSteps
                "slowOn": [SLOW_APPLE_WAN, SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2025-03",
            },
            # FU-019 distill LoRAs. The CausVid LoRAs collapse
            # the 50-step base schedule to 4 steps, CFG-free.
            # Keep the full-fat Wan 2.1 1.3B / 14B variants above for
            # users who want the un-distilled quality ceiling.
            {
                "id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers-causvid",
                # The fused CausVid LoRA is CC BY-NC 4.0, so the row as a whole is non-commercial.
                "licence": licences.CC_BY_NC_4_0,
                "familyId": "wan-2-1",
                "name": "Wan 2.1 T2V 1.3B · CausVid (4-step)",
                "provider": "Alibaba · CausVid (Kijai)",
                "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "loraRepo": "Kijai/WanVideo_comfy",
                "loraFile": "Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors",
                "loraScale": 1.0,
                "defaultSteps": 4,
                "cfgOverride": 1.0,
                "link": "https://huggingface.co/Kijai/WanVideo_comfy",
                "runtime": "diffusers WanPipeline + CausVid LoRA",
                "styleTags": ["general", "fast", "small", "lora"],
                "taskSupport": ["txt2video"],
                "sizeGb": 16.4,
                "runtimeFootprintGb": 23.0,
                "fullGpuFootprintGb": 16.7,  # 13.5 GiB of weights, 2.7 for the clip, 0.5 beside them
                "runtimeFootprintCudaGb": 12.5,
                "runtimeFootprintCpuGb": 36.9,
                "loadMemoryGb": 15.0,
                "recommendedResolution": "832x480",
                "defaultDurationSeconds": 4.0,
                "note": (
                    "CausVid distillation LoRA fused into Wan 2.1 1.3B. "
                    "Runs at 4 steps, CFG-free — many times faster than the "
                    "base model's 50 steps on the same hardware. The 0.1 GB LoRA "
                    "downloads on the first run. CausVid is CC BY-NC 4.0 "
                    "(non-commercial)."
                ),
                "estimatedGenerationSeconds": 9.0,
                "estimateRef": {"width": 832, "height": 480, "frames": 65, "steps": 4},  # FU-165 reference: 4 s x 16 fps + 1; row defaultSteps
                "slowOn": [SLOW_APPLE_WAN, SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2025-04",
            },
            {
                "id": "Wan-AI/Wan2.1-T2V-14B-Diffusers-causvid",
                # The fused CausVid LoRA is CC BY-NC 4.0, so the row as a whole is non-commercial.
                "licence": licences.CC_BY_NC_4_0,
                "familyId": "wan-2-1",
                "name": "Wan 2.1 T2V 14B · CausVid (4-step)",
                "provider": "Alibaba · CausVid (Kijai)",
                "repo": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
                "loraRepo": "Kijai/WanVideo_comfy",
                "loraFile": "Wan21_CausVid_14B_T2V_lora_rank32.safetensors",
                "loraScale": 1.0,
                "defaultSteps": 4,
                "cfgOverride": 1.0,
                "link": "https://huggingface.co/Kijai/WanVideo_comfy",
                "runtime": "diffusers WanPipeline + CausVid LoRA",
                "styleTags": ["general", "quality", "motion", "lora"],
                "taskSupport": ["txt2video"],
                "sizeGb": 45.0,
                "runtimeFootprintGb": 46.0,
                "runtimeFootprintCudaGb": 34.5,
                "runtimeFootprintCpuGb": 88.4,
                "loadMemoryGb": 41.0,
                "recommendedResolution": "832x480",
                "defaultDurationSeconds": 5.0,
                "note": (
                    "CausVid distillation LoRA fused into Wan 2.1 14B. "
                    "Runs at 4 steps, CFG-free — quality holds close to the base "
                    "Wan 2.1 14B at a fraction of the wall time. The 0.3 GB "
                    "LoRA downloads on the first run. CausVid is CC BY-NC 4.0 "
                    "(non-commercial)."
                ),
                "estimatedGenerationSeconds": 24.0,
                "estimateRef": {"width": 832, "height": 480, "frames": 81, "steps": 4},  # FU-165 reference: 5 s x 16 fps + 1; row defaultSteps
                "slowOn": [SLOW_APPLE_WAN, SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2025-04",
            },
        ],
    },
    {
        "id": "wan-2-2",
        "name": "Wan 2.2",
        "provider": "Alibaba",
        "headline": "Wan 2.2: the 5B makes video from text or from a start picture on a 24 GB NVIDIA card; the A14B is the quality tier for large GPUs.",
        "summary": (
            "The dense 5B (TI2V) does text-to-video and image-to-video in one model and fits a 24 GB GPU: it is the "
            "model that lets a Storyboard shot start from its still on Windows and Linux (on a Mac, LTX-2.3 on its own "
            "MLX engine is faster). The A14B is a mixture-of-experts model with separate high-noise and low-noise "
            "transformers, roughly 27B total weights on disk, only viable on data-center-class hardware."
        ),
        "updatedLabel": "Planned — first wave",
        "badges": ["Balanced", "Quality", "Apache 2.0"],
        "defaultVariantId": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "variants": [
            {
                "id": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                "licence": licences.APACHE_2_0,
                "familyId": "wan-2-2",
                "name": "Wan 2.2 TI2V 5B",
                "provider": "Alibaba",
                "repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                "link": "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                "runtime": "diffusers WanPipeline / WanImageToVideoPipeline",
                "styleTags": ["general", "quality", "motion"],
                "taskSupport": ["txt2video", "img2video"],
                # PyTorch's MPS backend corrupts Wan 2.2's bf16 output (FU-102, FU-125), so a Mac is not offered this row.
                "cudaOnly": True,
                # 5B dense transformer bf16 (~10 GB) + UMT5-XXL (~11 GB) + a 2.8 GB VAE: 34 GB on disk. The
                # model card runs 720p at 24 fps on one 24 GB card (RTX 4090) with the text encoder offloaded.
                "sizeGb": 34.2,
                "runtimeFootprintGb": 31.5,
                "runtimeFootprintCudaGb": 18.0,
                "runtimeFootprintCpuGb": 53.5,
                # The transformer is fp32 on disk (~20 GB) and loads as bf16 (~10 GB): memory needed to load is not the
                # 34 GB download size.
                "loadMemoryGb": 24.0,
                # Wan-AI's card: 50 steps, guidance 5. A draft runs 20, as drafts did before: at 16 and 20 steps the clip keeps
                # its composition (8, 12, 16 and 20 compared on an RTX 4090).
                "defaultSteps": 50,
                "cfgOverride": 5.0,
                "fastSteps": 20,
                "recommendedResolution": "1280x704",
                "defaultDurationSeconds": 5.0,
                "note": (
                    "Text-to-video, or image-to-video from a start picture (the first frame; no end frame). "
                    "34 GB on disk, 720p at 24 fps on a 24 GB NVIDIA card. Apache 2.0."
                ),
                # Measured on an RTX 4090: 1280x704, 121 frames, 20 steps = 273 s, 18.5 GB peak VRAM.
                "estimatedGenerationSeconds": 671.0,
                "estimateRef": {"width": 1280, "height": 704, "frames": 121, "steps": 50, "fixed": 0.0164},  # FU-165 reference: row defaultSteps, worked out from the 20-step run above
                "slowOn": [SLOW_APPLE_WAN, SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2025-07",
            },
            {
                "id": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                "licence": licences.APACHE_2_0,
                "familyId": "wan-2-2",
                "name": "Wan 2.2 T2V A14B",
                "provider": "Alibaba",
                # -Diffusers mirror ships the standard diffusers layout; the
                # base Wan-AI/Wan2.2-T2V-A14B repo uses the native Wan format.
                # This is an MoE model with two transformer folders
                # (``transformer/`` + ``transformer_2/``, high-noise and
                # low-noise experts), so the on-disk footprint is roughly
                # double what a dense 14B would be — ~126 GB total including
                # the UMT5-XXL text encoder and VAE. Active params per step
                # are ~14B; total params are ~27B.
                "repo": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                "link": "https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                "runtime": "diffusers WanPipeline",
                "styleTags": ["general", "quality", "motion", "heavy"],
                "taskSupport": ["txt2video"],
                "sizeGb": 126.0,
                # MoE: two 14B experts of 28.6 GB in half precision and an 11.4 GB text encoder, 68.8 GB together. An
                # NVIDIA card gets them layer by layer (``enable_sequential_cpu_offload``), so one expert is the most it
                # ever holds; a Mac holds all of it.
                "runtimeFootprintGb": 75.0,
                "runtimeFootprintCudaGb": 30.0,
                "runtimeFootprintCpuGb": 145.5,
                "loadMemoryGb": 72.0,
                # Wan-AI's card: 40 steps, guidance 4.
                "defaultSteps": 40,
                "cfgOverride": 4.0,
                "recommendedResolution": "832x480",
                "defaultDurationSeconds": 5.0,
                "note": (
                    "MoE — dual high-/low-noise experts, ~27B total / 14B active per step. "
                    "126 GB on disk. For a 48 GB NVIDIA card with 96 GB of system memory, where its "
                    "parts take turns. For a 24 GB card use the TI2V-5B variant above."
                ),
                "estimatedGenerationSeconds": 396.0,
                "estimateRef": {"width": 832, "height": 480, "frames": 81, "steps": 40},  # FU-165 reference: 5 s x 16 fps + 1; row defaultSteps
                "slowOn": [SLOW_APPLE_WAN, SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2025-07",
            },
        ],
    },
    {
        # FU-273: Kandinsky 6.0 Video Lite (3B, MIT, Sber's kandinskylab), the 10-step distilled checkpoint, on
        # diffusers 0.42's Kandinsky6TI2VAPipeline: 5 s clips with 44.1 kHz sound made with the picture.
        "id": "kandinsky-6",
        "name": "Kandinsky 6.0 Lite",
        "provider": "Kandinsky Lab",
        "headline": "A small MIT-licensed video model that makes the sound with the picture, in 10 steps.",
        "summary": (
            "Kandinsky 6.0 Video Lite (3B) generates 5-second clips with synchronised 44.1 kHz sound, from text "
            "or from a start picture. The distilled checkpoint samples in 10 steps without guidance. The 7B "
            "Qwen2.5-VL text encoder is most of the 27 GB download."
        ),
        "updatedLabel": "Diffusers",
        "badges": ["Sound", "MIT"],
        "defaultVariantId": KANDINSKY6_ID,
        "variants": [
            {
                "id": KANDINSKY6_ID,
                "licence": licences.MIT,
                "familyId": "kandinsky-6",
                "name": "Kandinsky 6.0 Lite · distilled",
                "provider": "Kandinsky Lab",
                "repo": KANDINSKY6_ID,
                "link": "https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers",
                "runtime": "diffusers Kandinsky6TI2VAPipeline",
                "styleTags": ["general", "fast", "motion", "audio"],
                "taskSupport": ["txt2video", "img2video"],
                # Not run on Apple Silicon here; the CUDA run is the only one measured.
                "cudaOnly": True,
                # transformer 6.4 + Qwen2.5-VL-7B text encoder 16.6 + CLIP-L 0.5 + video VAE 1.0 + audio VAE 1.7 +
                # vocoder 0.5 GB (Hub file list, 2026-11-19).
                "sizeGb": 26.7,
                "runtimeFootprintCpuGb": 57.6,
                "runtimeFootprintGb": 28.5,  # all of it on a larger card (estimated)
                # RTX 4090, 2026-11-19: 17.4 GB peak on the card (about 1 GB of it the desktop) at 864x480, 121
                # frames, model CPU offload (the 27 GB pipeline is larger than the card).
                "runtimeFootprintCudaGb": 17.0,
                "loadMemoryGb": 28.0,
                "footprintBasis": "measured",
                "footprintMeasuredOn": "cuda",
                # Kandinsky Lab's card: 10 steps, guidance 1.
                "defaultSteps": 10,
                "cfgOverride": 1.0,
                "recommendedResolution": "864x480",
                "defaultDurationSeconds": 5.0,
                "note": (
                    "Text-to-video or image-to-video (start frame) with sound. The distilled checkpoint is made for "
                    "10 steps at guidance 1 (the model card), the defaults here. Trained on 5-second clips at 24 fps "
                    "(121 frames). "
                    "Components are moved to an NVIDIA card as they are needed; on a computer without one it runs on the "
                    "processor, slowly, in about 58 GB of memory (an estimate). MIT licence."
                ),
                # RTX 4090, three warm runs per case through /api/video/generate (median wall): 864x480 x 121 frames
                # 109.8 s, 640x352 x 121 51.6 s, 864x480 x 49 39.6 s (each includes moving the 16.6 GB text encoder
                # on and off the card). Fit within 1 % (ProjectHub research/time-estimate-fit-2026-11.md).
                "estimatedGenerationSeconds": 109.8,
                "estimateRef": {"width": 864, "height": 480, "frames": 121, "steps": 10, "fixed": 0.17, "quad": 17783},
                "slowOn": [SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2026-09",
            },
        ],
    },
    {
        "id": "hunyuan-video",
        "name": "HunyuanVideo",
        "provider": "Tencent",
        "headline": "High-fidelity text-to-video with longer clips and stronger scene cohesion.",
        "summary": "Heavy-duty model that needs 40GB+ class hardware. Ships longer clips and nicer compositions.",
        "updatedLabel": "Planned — stretch target",
        "badges": ["Quality", "Heavy", "Apache 2.0"],
        "defaultVariantId": "hunyuanvideo-community/HunyuanVideo",
        "variants": [
            {
                "id": "hunyuanvideo-community/HunyuanVideo",
                "licence": licences.HUNYUAN_COMMUNITY,
                "familyId": "hunyuan-video",
                "name": "HunyuanVideo",
                "provider": "Tencent",
                # Community-maintained diffusers port of tencent/HunyuanVideo.
                # The base tencent repo doesn't ship model_index.json — the
                # -community mirror is the one HunyuanVideoPipeline loads.
                "repo": "hunyuanvideo-community/HunyuanVideo",
                "link": "https://huggingface.co/hunyuanvideo-community/HunyuanVideo",
                "runtime": "diffusers HunyuanVideoPipeline",
                "styleTags": ["general", "quality", "cinematic"],
                "taskSupport": ["txt2video"],
                "sizeGb": 25.0,
                # 41.4 GB of weights in half precision: a 25.6 GB transformer, a 15 GB LLaMA text encoder, CLIP and the VAE.
                "runtimeFootprintGb": 49.0,
                "runtimeFootprintCudaGb": 34.5,
                "runtimeFootprintCpuGb": 90.8,
                "loadMemoryGb": 42.0,
                # Tencent's card: 50 steps, embedded guidance 6.
                "defaultSteps": 50,
                "cfgOverride": 6.0,
                "recommendedResolution": "1280x720",
                "defaultDurationSeconds": 5.0,
                "note": "High quality. For a 48 GB NVIDIA card, where its parts take turns, or a Mac with 96 GB.",
                "estimatedGenerationSeconds": 420.0,
                "estimateRef": {"width": 1280, "height": 720, "frames": 121, "steps": 50},  # FU-165 reference: 5 s x 24 fps + 1; row defaultSteps
                "slowOn": [SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2024-12",
            }
        ],
    },
    {
        "id": "cogvideox",
        "name": "CogVideoX",
        "provider": "THUDM",
        "headline": "Tsinghua's open-weight video model — 2B for a 16 GB card, 5B is the quality tier.",
        "summary": (
            "CogVideoX ships in a 2B size for 16 GB cards and a 5B size that "
            "delivers higher fidelity on 24 GB+ cards or Macs with 48 GB. Both use the same "
            "CogVideoXPipeline in diffusers."
        ),
        "updatedLabel": "Planned — first wave",
        "badges": ["Small", "Open", "Apache 2.0"],
        "defaultVariantId": "THUDM/CogVideoX-2b",
        "variants": [
            {
                "id": "THUDM/CogVideoX-2b",
                "licence": licences.APACHE_2_0,
                "familyId": "cogvideox",
                "name": "CogVideoX 2B",
                "provider": "THUDM",
                "repo": "THUDM/CogVideoX-2b",
                "link": "https://huggingface.co/THUDM/CogVideoX-2b",
                "runtime": "diffusers CogVideoXPipeline",
                "styleTags": ["general", "fast", "small"],
                "taskSupport": ["txt2video"],
                # 13.3 GB of weights in half precision: a 3.4 GB transformer, the 9.5 GB T5-XXL text encoder and the VAE.
                # On a card the text encoder is the most it holds when the parts take turns.
                "sizeGb": 9.0,
                "runtimeFootprintGb": 17.0,
                "runtimeFootprintCpuGb": 31.7,
                "runtimeFootprintCudaGb": 11.0,
                "loadMemoryGb": 14.0,
                # THUDM's card: 50 steps, guidance 6.
                "defaultSteps": 50,
                "cfgOverride": 6.0,
                "recommendedResolution": "720x480",
                "defaultDurationSeconds": 6.0,
                "note": "Smallest CogVideoX. Apache 2.0 weights, 14 GB download.",
                "estimatedGenerationSeconds": 90.0,
                "slowOn": [SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2024-08",
            },
            {
                "id": "THUDM/CogVideoX-5b",
                "licence": licences.COGVIDEOX,
                "familyId": "cogvideox",
                "name": "CogVideoX 5B",
                "provider": "THUDM",
                "repo": "THUDM/CogVideoX-5b",
                "link": "https://huggingface.co/THUDM/CogVideoX-5b",
                "runtime": "diffusers CogVideoXPipeline",
                "styleTags": ["general", "quality", "balanced"],
                "taskSupport": ["txt2video"],
                # 21.1 GB of weights in half precision: an 11.1 GB transformer, the 9.5 GB T5-XXL text encoder and the VAE.
                "sizeGb": 18.0,
                "runtimeFootprintGb": 24.5,
                "runtimeFootprintCpuGb": 47.2,
                "runtimeFootprintCudaGb": 15.5,
                "loadMemoryGb": 22.0,
                # THUDM's card: 50 steps, guidance 6.
                "defaultSteps": 50,
                "cfgOverride": 6.0,
                "recommendedResolution": "720x480",
                "defaultDurationSeconds": 6.0,
                "note": "Quality tier. 22 GB download. On a 24 GB card its parts take turns.",
                "estimatedGenerationSeconds": 200.0,
                "slowOn": [SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2024-08",
            },
            # FU-019 catalog refresh: CogVideoX 1.5 5B. Same architecture
            # as 5B, refreshed weights with stronger prompt adherence and
            # higher-resolution training (1360×768). Routed via the same
            # CogVideoXPipeline class, so PIPELINE_REGISTRY only needs the
            # repo id added.
            {
                "id": "THUDM/CogVideoX1.5-5B",
                "licence": licences.COGVIDEOX,
                "familyId": "cogvideox",
                "name": "CogVideoX 1.5 · 5B",
                "provider": "THUDM",
                "repo": "THUDM/CogVideoX1.5-5B",
                "link": "https://huggingface.co/THUDM/CogVideoX1.5-5B",
                "runtime": "diffusers CogVideoXPipeline",
                "styleTags": ["general", "quality", "balanced", "refreshed"],
                "taskSupport": ["txt2video"],
                # Same architecture as CogVideoX-5b at higher training
                # resolution; about 1 GB more for the larger latent at 1360x768.
                "sizeGb": 18.5,
                "runtimeFootprintGb": 30.0,
                "runtimeFootprintCpuGb": 47.2,
                "runtimeFootprintCudaGb": 21.0,
                "loadMemoryGb": 22.0,
                # THUDM's card: 50 steps, guidance 6.
                "defaultSteps": 50,
                "cfgOverride": 6.0,
                "recommendedResolution": "1360x768",
                "defaultDurationSeconds": 5.0,
                "note": (
                    "Refreshed CogVideoX 1.5 5B with stronger prompt "
                    "adherence at 1360×768. Same CogVideoXPipeline as 5B."
                ),
                "estimatedGenerationSeconds": 220.0,
                "slowOn": [SLOW_CPU_ONLY_EXPECTED],
                "availableLocally": False,
                "releaseDate": "2024-11",
            },
        ],
    },
]


# D-76: territory-limited, hidden until the user confirms a licence statement (licence_gate, D0099).
VIDEO_MODEL_FAMILIES.append(MINIMAX_H3_FAMILY)


# Per-model size limits (maxSide / maxPixels / nativeSide) for every variant.
# The table and its sources live in size_limits.py.
from backend_service.catalog.size_limits import apply_video_size_limits  # noqa: E402

apply_video_size_limits(VIDEO_MODEL_FAMILIES)


# What the download of each variant fetches (downloadGb).
from backend_service.catalog.download_sizes import apply_download_sizes  # noqa: E402

apply_download_sizes(VIDEO_MODEL_FAMILIES)
