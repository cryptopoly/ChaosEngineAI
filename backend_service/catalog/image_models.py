from __future__ import annotations

from typing import Any
from backend_service.catalog import licences

# What FLUX.1 holds in memory besides its transformer (M3; file sizes on the Hub, so the same on every computer):
# T5-XXL, CLIP-L and the VAE are 9.9 GB, the largest of them (T5) 9.5 GB, and a 1024 px picture works in about 4.5 GB
# with the whole pipeline in place, 1.5 GB when one part at a time is on the card.
# A Mac holds all of it at once; the app sends an NVIDIA card one part at a time (model offload), 4-bit when the row
# is not a GGUF, so there the largest part counts, and all of them wait in system memory (``loadMemoryGb``).
# ``runtimeFootprintCpuGb``, here and on the other rows, is worked out and not measured: a computer without a card holds
# all of it too, and runs it in full precision (``preferred_torch_dtype``), so everything but a GGUF transformer takes
# 4 bytes a weight, twice the half-precision file (weights counted from the files' headers on the Hub, 2026-12-22).


def _flux_1_memory(transformer_gb: float, *, gguf: bool) -> dict[str, float]:
    on_the_card = max(9.5, transformer_gb if gguf else 0.0) + 1.5
    no_card = transformer_gb * (1 if gguf else 2) + 2 * 9.9 + 4.5
    # Where the parts take turns on a card the full transformer is made 4-bit while it is read, a 10 GB file at a time.
    smaller = {} if gguf else {"loadMemoryInPartsGb": 26.0}
    return {
        **smaller,
        "runtimeFootprintMpsGb": round(transformer_gb + 9.9 + 4.5, 1), "runtimeFootprintCudaGb": round(on_the_card, 1),
        "runtimeFootprintCpuGb": round(no_card, 1), "loadMemoryGb": round(transformer_gb + 10.0, 1),
    }


IMAGE_MODEL_FAMILIES: list[dict[str, Any]] = [
    {
        "id": "flux-fast",
        "name": "FLUX.1 Schnell",
        "provider": "Black Forest Labs",
        "headline": "Fast prompt-to-image path for quick concepting and moodboards.",
        "summary": "Best starter option for rapid local ideation when you care more about speed and iteration than maximum fidelity.",
        "updatedLabel": "Curated starter pick",
        "badges": ["Fast", "General", "Photoreal"],
        "defaultVariantId": "black-forest-labs/FLUX.1-schnell",
        "variants": [
            {
                "id": "black-forest-labs/FLUX.1-schnell",
                "licence": licences.as_gated(licences.APACHE_2_0),
                "familyId": "flux-fast",
                "name": "FLUX.1 Schnell",
                "provider": "Black Forest Labs",
                "repo": "black-forest-labs/FLUX.1-schnell",
                "link": "https://huggingface.co/black-forest-labs/FLUX.1-schnell",
                "runtime": "Stub diffusion pipeline",
                "styleTags": ["photoreal", "general", "fast"],
                "taskSupport": ["txt2img"],
                "sizeGb": 23.7,
                **_flux_1_memory(23.7, gguf=False),
                "fullGpuFootprintGb": 38.0,  # 23.8 GB bf16 transformer + 9.9 GB T5 / CLIP-L / VAE + 4.5 GB activations and buffers (the overhead measured on the Nunchaku row)
                # Black Forest Labs' card: 4 steps, no guidance (1 keeps it off).
                "defaultSteps": 4,
                "cfgOverride": 1.0,
                "recommendedResolution": "1024x1024",
                "note": "Fastest concepting option in the curated image catalog.",
                "estimatedGenerationSeconds": 4.2,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 4},  # FU-165 reference: row defaultSteps
                "releaseDate": "2024-08",
            },
            {
                "id": "black-forest-labs/FLUX.1-schnell-gguf-q4ks",
                "licence": licences.as_gated(licences.APACHE_2_0),
                "familyId": "flux-fast",
                "name": "FLUX.1 Schnell · GGUF Q4_K_S",
                "provider": "Black Forest Labs · city96",
                "repo": "black-forest-labs/FLUX.1-schnell",
                "ggufRepo": "city96/FLUX.1-schnell-gguf",
                "ggufFile": "flux1-schnell-Q4_K_S.gguf",
                "link": "https://huggingface.co/city96/FLUX.1-schnell-gguf",
                "runtime": "Stub diffusion pipeline",
                "styleTags": ["photoreal", "general", "fast", "gguf"],
                "taskSupport": ["txt2img"],
                "sizeGb": 6.8,
                **_flux_1_memory(6.8, gguf=True),
                "fullGpuFootprintGb": 21.0,  # 6.8 GB GGUF + 9.9 GB T5 / CLIP-L / VAE + 4.5 GB overhead (estimated like the Nunchaku row)
                # Black Forest Labs' card: 4 steps, no guidance (1 keeps it off).
                "defaultSteps": 4,
                "cfgOverride": 1.0,
                "recommendedResolution": "1024x1024",
                "note": "GGUF Q4_K_S — quantizes the FLUX transformer; the full diffusers pipeline still carries the base text encoders/VAE in memory.",
                "estimatedGenerationSeconds": 5.2,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 4},  # FU-165 reference: row defaultSteps
                "releaseDate": "2024-09",
            },
            {
                "id": "black-forest-labs/FLUX.1-schnell-gguf-q8",
                "licence": licences.as_gated(licences.APACHE_2_0),
                "familyId": "flux-fast",
                "name": "FLUX.1 Schnell · GGUF Q8_0",
                "provider": "Black Forest Labs · city96",
                "repo": "black-forest-labs/FLUX.1-schnell",
                "ggufRepo": "city96/FLUX.1-schnell-gguf",
                "ggufFile": "flux1-schnell-Q8_0.gguf",
                "link": "https://huggingface.co/city96/FLUX.1-schnell-gguf",
                "runtime": "Stub diffusion pipeline",
                "styleTags": ["photoreal", "general", "quality", "gguf"],
                "taskSupport": ["txt2img"],
                "sizeGb": 12.7,
                **_flux_1_memory(12.7, gguf=True),
                "fullGpuFootprintGb": 27.0,  # 12.7 GB GGUF + 9.9 GB T5 / CLIP-L / VAE + 4.5 GB overhead (estimated)
                # Black Forest Labs' card: 4 steps, no guidance (1 keeps it off).
                "defaultSteps": 4,
                "cfgOverride": 1.0,
                "recommendedResolution": "1024x1024",
                "note": "GGUF Q8_0 — near-bf16 transformer quality; text encoders/VAE still make the full FLUX runtime memory-heavy.",
                "estimatedGenerationSeconds": 4.8,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 4},  # FU-165 reference: row defaultSteps
                "releaseDate": "2024-09",
            },
            {
                "id": "black-forest-labs/FLUX.1-schnell-mflux",
                "licence": licences.as_gated(licences.APACHE_2_0),
                "familyId": "flux-fast",
                "name": "FLUX.1 Schnell · mflux (MLX)",
                "provider": "Black Forest Labs · mflux",
                "repo": "black-forest-labs/FLUX.1-schnell",
                "engine": "mflux",
                "link": "https://github.com/filipstrand/mflux",
                "runtime": "mflux (MLX native)",
                "styleTags": ["photoreal", "general", "fast", "apple-silicon"],
                "taskSupport": ["txt2img", "img2img"],
                "sizeGb": 23.7,
                "runtimeFootprintMpsGb": 38.1,  # the whole pipeline, as on the other FLUX.1 rows
                # Black Forest Labs' card: 4 steps, no guidance (1 keeps it off).
                "defaultSteps": 4,
                "cfgOverride": 1.0,
                "recommendedResolution": "1024x1024",
                "note": "Apple Silicon only — native MLX runtime, 2-3x faster than diffusers+MPS.",
                "estimatedGenerationSeconds": 2.4,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 4},  # FU-165 reference: row defaultSteps
                "releaseDate": "2024-10",
            },
            {
                # FU-008 image subset: sd.cpp engine routes via the
                # ``sd`` binary built by ``./scripts/build-sdcpp.sh``.
                # Cross-platform — Metal on Apple Silicon, CUDA on
                # Linux/Windows. Pairs sd.cpp's own Q4_K GGUF transformer
                # (leejet) with the T5 / CLIP-L / VAE companion files the
                # binary needs (``sdcppAux``), so the user avoids the
                # diffusers Python overhead entirely. The GGUF repo is the
                # variant's repo, so a download fetches the GGUF only.
                "id": "leejet/FLUX.1-schnell-gguf-q4k",
                "licence": licences.APACHE_2_0,
                "familyId": "flux-fast",
                "name": "FLUX.1 Schnell · sd.cpp Q4_K",
                "provider": "Black Forest Labs · sd.cpp",
                "repo": "leejet/FLUX.1-schnell-gguf",
                "engine": "sdcpp",
                "ggufRepo": "leejet/FLUX.1-schnell-gguf",
                "ggufFile": "flux1-schnell-q4_k.gguf",
                "sdcppAux": {
                    "--vae": {"repo": "second-state/FLUX.1-schnell-GGUF", "file": "ae.safetensors"},
                    "--clip_l": {"repo": "comfyanonymous/flux_text_encoders", "file": "clip_l.safetensors"},
                    "--t5xxl": {"repo": "second-state/FLUX.1-schnell-GGUF", "file": "t5xxl-Q8_0.gguf"},
                },
                "sdcppArgs": ["--sampling-method", "euler", "--fa"],
                "link": "https://github.com/leejet/stable-diffusion.cpp",
                "runtime": "stable-diffusion.cpp (subprocess)",
                "styleTags": ["photoreal", "general", "fast", "gguf", "cross-platform"],
                "taskSupport": ["txt2img"],
                "sizeGb": 6.9,
                "runtimeFootprintGb": 14.5,  # estimated: 6.9 GB GGUF + 5.2 GB T5 Q8 + 0.6 GB CLIP-L / VAE, all loaded together, and room to work
                "loadMemoryGb": 7.0,  # beside a card: one file after the other goes through system memory
                # Black Forest Labs' card: 4 steps, no guidance (1 keeps it off).
                "defaultSteps": 4,
                "cfgOverride": 1.0,
                "recommendedResolution": "1024x1024",
                "note": (
                    "Cross-platform GGUF runtime via sd.cpp subprocess. The download is the "
                    "6.9 GB transformer; the T5 text encoder (5.2 GB), CLIP-L and VAE "
                    "(0.6 GB together) download on the first run. Apache 2.0."
                ),
                "estimatedGenerationSeconds": 114.0,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 4},  # FU-165 reference: row defaultSteps
                "releaseDate": "2024-08",
            },
            {
                "id": "black-forest-labs/FLUX.1-schnell-nunchaku-int4",
                "licence": licences.as_gated(licences.APACHE_2_0),
                "familyId": "flux-fast",
                "name": "FLUX.1 Schnell · Nunchaku INT4 (CUDA)",
                "provider": "Black Forest Labs · MIT-Han-Lab",
                "repo": "black-forest-labs/FLUX.1-schnell",
                "nunchakuRepo": "mit-han-lab/svdq-int4-flux.1-schnell",
                # No bf16 transformer is downloaded, so a Mac cannot run it: not offered there (FU-490).
                "cudaOnly": True,
                "link": "https://huggingface.co/mit-han-lab/svdq-int4-flux.1-schnell",
                "runtime": "diffusers + nunchaku SVDQuant (CUDA)",
                "styleTags": ["general", "fast", "cuda", "int4"],
                "taskSupport": ["txt2img"],
                # 6.75 GB pack + 9.94 GB of the base repo (text encoders, tokenizers, VAE, scheduler,
                # transformer config), read from the Hub file listings on 2026-11-19.
                "sizeGb": 16.7,
                # FU-472: measured through the app on the RTX 4090 (2026-11-19, 1024 px, 4 steps, CPU offload on a
                # 24 GB card): about 18.0 GB peak on the card, about 1.6 GB of it the desktop. The Studio adds the
                # activations for the asked size, so 1024 px reads about 18 GB again.
                "runtimeFootprintCudaGb": 16.5,
                "loadMemoryGb": 17.0,
                "footprintBasis": "measured",
                "footprintMeasuredOn": "cuda",
                "fullGpuFootprintGb": 21.0,  # measured 2026-11: 22.7 GB peak fully on a 24 GB RTX 4090, about 1.6 GB of it the desktop
                # Black Forest Labs' card: 4 steps, no guidance (1 keeps it off).
                "defaultSteps": 4,
                "cfgOverride": 1.0,
                "recommendedResolution": "1024x1024",
                "note": (
                    "No official Nunchaku build fits the PyTorch 2.15 this app installs, so do not download this before one "
                    "does. "
                    "Nunchaku SVDQuant INT4: 4-step images with quality near the bf16 baseline. About 6 s "
                    "at 1024 px on a 24 GB card, where the app keeps part of the pipeline in system RAM; "
                    "about 1 s with the whole pipeline on a larger card (measured outside the app). CUDA "
                    "only, needs Nunchaku installed. Downloads the 6.8 GB INT4 transformer plus the "
                    "FLUX.1 text encoders and VAE (9.9 GB)."
                ),
                # FU-472: 5.9 s warm through the app on the RTX 4090 (2026-11-19, denoise 5.87 s, 1024 px, 4 steps,
                # CPU offload). A 32 GB or larger card runs it whole on the GPU and should be faster (1.07 s outside
                # the app, not measured in it), so this overstates there.
                "estimatedGenerationSeconds": 5.9,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 4},  # FU-165 reference: row defaultSteps
                "releaseDate": "2026-01",
            },
        ],
    },
    {
        "id": "flux-dev",
        "name": "FLUX.1 Dev",
        "provider": "Black Forest Labs",
        "headline": "High-fidelity guidance-distilled model for detailed, prompt-faithful generation.",
        "summary": "Balanced option for the eventual production runtime when you want stronger final image quality than the fast path.",
        "updatedLabel": "Curated quality pick",
        "badges": ["Balanced", "General", "Detailed"],
        "defaultVariantId": "black-forest-labs/FLUX.1-dev",
        "variants": [
            {
                "id": "black-forest-labs/FLUX.1-dev",
                "licence": licences.FLUX_1_DEV_NC,
                "familyId": "flux-dev",
                "name": "FLUX.1 Dev",
                "provider": "Black Forest Labs",
                "repo": "black-forest-labs/FLUX.1-dev",
                "link": "https://huggingface.co/black-forest-labs/FLUX.1-dev",
                "runtime": "Stub diffusion pipeline",
                "styleTags": ["general", "detailed", "balanced"],
                "taskSupport": ["txt2img"],
                "sizeGb": 23.8,
                **_flux_1_memory(23.8, gguf=False),
                "fullGpuFootprintGb": 38.0,  # 23.8 GB bf16 transformer + 9.9 GB T5 / CLIP-L / VAE + 4.5 GB activations and buffers (the overhead measured on the Nunchaku row)
                # Black Forest Labs' card: 50 steps, guidance 3.5.
                "defaultSteps": 50,
                "cfgOverride": 3.5,
                "recommendedResolution": "1024x1024",
                "note": "Quality-oriented generalist for the curated image lineup.",
                "estimatedGenerationSeconds": 9.7,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 50, "fixed": 0.457},  # FU-165 reference: row defaultSteps
                "releaseDate": "2024-08",
            },
            {
                "id": "black-forest-labs/FLUX.1-dev-gguf-q4ks",
                "licence": licences.FLUX_1_DEV_NC,
                "familyId": "flux-dev",
                "name": "FLUX.1 Dev · GGUF Q4_K_S",
                "provider": "Black Forest Labs · city96",
                "repo": "black-forest-labs/FLUX.1-dev",
                "ggufRepo": "city96/FLUX.1-dev-gguf",
                "ggufFile": "flux1-dev-Q4_K_S.gguf",
                "link": "https://huggingface.co/city96/FLUX.1-dev-gguf",
                "runtime": "Stub diffusion pipeline",
                "styleTags": ["general", "detailed", "gguf"],
                "taskSupport": ["txt2img"],
                "sizeGb": 6.8,
                **_flux_1_memory(6.8, gguf=True),
                "fullGpuFootprintGb": 21.0,  # 6.8 GB GGUF + 9.9 GB T5 / CLIP-L / VAE + 4.5 GB overhead (estimated)
                # Black Forest Labs' card: 50 steps, guidance 3.5.
                "defaultSteps": 50,
                "cfgOverride": 3.5,
                "recommendedResolution": "1024x1024",
                "note": "GGUF Q4_K_S — quantizes the FLUX Dev transformer; expect the full diffusers pipeline to remain memory-heavy from text encoders/VAE.",
                "estimatedGenerationSeconds": 11.8,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 50, "fixed": 0.457},  # FU-165 reference: row defaultSteps
                "releaseDate": "2024-09",
            },
            {
                "id": "black-forest-labs/FLUX.1-dev-gguf-q6k",
                "licence": licences.FLUX_1_DEV_NC,
                "familyId": "flux-dev",
                "name": "FLUX.1 Dev · GGUF Q6_K",
                "provider": "Black Forest Labs · city96",
                "repo": "black-forest-labs/FLUX.1-dev",
                "ggufRepo": "city96/FLUX.1-dev-gguf",
                "ggufFile": "flux1-dev-Q6_K.gguf",
                "link": "https://huggingface.co/city96/FLUX.1-dev-gguf",
                "runtime": "Stub diffusion pipeline",
                "styleTags": ["general", "detailed", "quality", "gguf"],
                "taskSupport": ["txt2img"],
                "sizeGb": 9.9,
                **_flux_1_memory(9.9, gguf=True),
                "fullGpuFootprintGb": 25.0,  # 9.9 GB GGUF + 9.9 GB T5 / CLIP-L / VAE + 4.5 GB overhead (estimated)
                # Black Forest Labs' card: 50 steps, guidance 3.5.
                "defaultSteps": 50,
                "cfgOverride": 3.5,
                "recommendedResolution": "1024x1024",
                "note": "GGUF Q6_K — mid-point between Q4 size and Q8 transformer quality; FLUX text encoders/VAE still dominate runtime memory.",
                "estimatedGenerationSeconds": 11.0,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 50, "fixed": 0.457},  # FU-165 reference: row defaultSteps
                "releaseDate": "2024-09",
            },
            {
                "id": "black-forest-labs/FLUX.1-dev-gguf-q8",
                "licence": licences.FLUX_1_DEV_NC,
                "familyId": "flux-dev",
                "name": "FLUX.1 Dev · GGUF Q8_0",
                "provider": "Black Forest Labs · city96",
                "repo": "black-forest-labs/FLUX.1-dev",
                "ggufRepo": "city96/FLUX.1-dev-gguf",
                "ggufFile": "flux1-dev-Q8_0.gguf",
                "link": "https://huggingface.co/city96/FLUX.1-dev-gguf",
                "runtime": "Stub diffusion pipeline",
                "styleTags": ["general", "detailed", "quality", "gguf"],
                "taskSupport": ["txt2img"],
                "sizeGb": 12.7,
                **_flux_1_memory(12.7, gguf=True),
                "fullGpuFootprintGb": 27.0,  # 12.7 GB GGUF + 9.9 GB T5 / CLIP-L / VAE + 4.5 GB overhead (estimated)
                # Black Forest Labs' card: 50 steps, guidance 3.5.
                "defaultSteps": 50,
                "cfgOverride": 3.5,
                "recommendedResolution": "1024x1024",
                "note": "GGUF Q8_0 — near-bf16 transformer quality; text encoders/VAE still make the full FLUX runtime memory-heavy.",
                "estimatedGenerationSeconds": 10.3,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 50, "fixed": 0.457},  # FU-165 reference: row defaultSteps
                "releaseDate": "2024-09",
            },
            {
                "id": "leejet/FLUX.1-dev-gguf-q4k",
                "licence": licences.as_open(licences.FLUX_1_DEV_NC),
                "familyId": "flux-dev",
                "name": "FLUX.1 Dev · sd.cpp Q4_K",
                "provider": "Black Forest Labs · sd.cpp",
                "repo": "leejet/FLUX.1-dev-gguf",
                "engine": "sdcpp",
                "ggufRepo": "leejet/FLUX.1-dev-gguf",
                "ggufFile": "flux1-dev-q4_k.gguf",
                "sdcppAux": {
                    "--vae": {"repo": "second-state/FLUX.1-schnell-GGUF", "file": "ae.safetensors"},
                    "--clip_l": {"repo": "comfyanonymous/flux_text_encoders", "file": "clip_l.safetensors"},
                    "--t5xxl": {"repo": "second-state/FLUX.1-schnell-GGUF", "file": "t5xxl-Q8_0.gguf"},
                },
                "sdcppArgs": ["--sampling-method", "euler", "--fa"],
                "link": "https://github.com/leejet/stable-diffusion.cpp",
                "runtime": "stable-diffusion.cpp (subprocess)",
                "styleTags": ["general", "detailed", "gguf", "cross-platform"],
                "taskSupport": ["txt2img"],
                "sizeGb": 6.9,
                "runtimeFootprintGb": 14.5,  # estimated: 6.9 GB GGUF + 5.2 GB T5 Q8 + 0.6 GB CLIP-L / VAE, all loaded together, and room to work
                "loadMemoryGb": 7.0,  # beside a card: one file after the other goes through system memory
                # Black Forest Labs' card: 50 steps, guidance 3.5.
                "defaultSteps": 50,
                "cfgOverride": 3.5,
                "recommendedResolution": "1024x1024",
                "note": (
                    "Cross-platform GGUF runtime via sd.cpp subprocess. The download is the "
                    "6.9 GB transformer; the T5 text encoder (5.2 GB), CLIP-L and VAE "
                    "(0.6 GB together) download on the first run. FLUX.1 Dev licence: "
                    "non-commercial."
                ),
                "estimatedGenerationSeconds": 302.3,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 50, "fixed": 0.457},  # FU-165 reference: row defaultSteps
                "releaseDate": "2024-08",
            },
            {
                "id": "black-forest-labs/FLUX.1-dev-mflux",
                "licence": licences.FLUX_1_DEV_NC,
                "familyId": "flux-dev",
                "name": "FLUX.1 Dev · mflux (MLX)",
                "provider": "Black Forest Labs · mflux",
                "repo": "black-forest-labs/FLUX.1-dev",
                "engine": "mflux",
                "link": "https://github.com/filipstrand/mflux",
                "runtime": "mflux (MLX native)",
                "styleTags": ["general", "detailed", "apple-silicon"],
                "taskSupport": ["txt2img", "img2img"],
                "sizeGb": 23.8,
                "runtimeFootprintMpsGb": 38.1,  # the whole pipeline, as on the other FLUX.1 rows
                # Black Forest Labs' card: 50 steps, guidance 3.5.
                "defaultSteps": 50,
                "cfgOverride": 3.5,
                "recommendedResolution": "1024x1024",
                "note": "Apple Silicon only — native MLX runtime, 2-3x faster than diffusers+MPS.",
                "estimatedGenerationSeconds": 7.7,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 50, "fixed": 0.058},  # row defaultSteps, worked out from 4.5 s at 28 steps
                "releaseDate": "2024-10",
            },
            # FU-019 distill LoRAs. Drop FLUX.1-dev from 25-step base
            # quality to 8-step quality. Stacks cleanly with NF4
            # (CUDA) / int8wo (MPS) / GGUF — the LoRA is loaded onto
            # the already-quantized transformer at fuse time. CFG and
            # step counts come from the LoRA author's recommended
            # workflow.
            {
                "id": "black-forest-labs/FLUX.1-dev-hyper-sd-8step",
                "licence": licences.FLUX_1_DEV_NC,
                "familyId": "flux-dev",
                "name": "FLUX.1 Dev · Hyper-SD 8-step",
                "provider": "Black Forest Labs · ByteDance",
                "repo": "black-forest-labs/FLUX.1-dev",
                "loraRepo": "ByteDance/Hyper-SD",
                "loraFile": "Hyper-FLUX.1-dev-8steps-lora.safetensors",
                "loraScale": 0.125,
                "defaultSteps": 8,
                "cfgOverride": 3.5,
                "link": "https://huggingface.co/ByteDance/Hyper-SD",
                "runtime": "diffusers + Hyper-SD LoRA",
                "styleTags": ["general", "detailed", "fast", "lora"],
                "taskSupport": ["txt2img"],
                "sizeGb": 23.8,
                **_flux_1_memory(23.8, gguf=False),
                "fullGpuFootprintGb": 38.0,  # bf16 FLUX.1 Dev with the LoRA fused in, same as the base row
                "recommendedResolution": "1024x1024",
                "note": (
                    "8-step Hyper-SD distillation LoRA fused into FLUX.1 Dev. "
                    "Close to the base FLUX.1 Dev picture in a fraction of its time. "
                    "Stacks with NF4/int8wo/GGUF."
                ),
                "estimatedGenerationSeconds": 2.4,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 8},  # FU-165 reference: row defaultSteps
                "releaseDate": "2024-10",
            },
            {
                "id": "black-forest-labs/FLUX.1-dev-turbo-alpha",
                "licence": licences.FLUX_1_DEV_NC,
                "familyId": "flux-dev",
                "name": "FLUX.1 Dev · Turbo Alpha",
                "provider": "Black Forest Labs · alimama-creative",
                "repo": "black-forest-labs/FLUX.1-dev",
                "loraRepo": "alimama-creative/FLUX.1-Turbo-Alpha",
                "loraFile": "diffusion_pytorch_model.safetensors",
                "loraScale": 1.0,
                "defaultSteps": 8,
                "cfgOverride": 3.5,
                "link": "https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha",
                "runtime": "diffusers + FLUX.1-Turbo-Alpha LoRA",
                "styleTags": ["general", "detailed", "fast", "lora"],
                "taskSupport": ["txt2img"],
                "sizeGb": 23.8,
                **_flux_1_memory(23.8, gguf=False),
                "fullGpuFootprintGb": 38.0,  # bf16 FLUX.1 Dev with the LoRA fused in, same as the base row
                "recommendedResolution": "1024x1024",
                "note": (
                    "alimama's 8-step Turbo Alpha LoRA fused into FLUX.1 Dev. "
                    "Same wall-time win as Hyper-SD with slightly different "
                    "stylistic bias — try both and pick by output."
                ),
                "estimatedGenerationSeconds": 2.4,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 8},  # FU-165 reference: row defaultSteps
                "releaseDate": "2025-02",
            },
            # FU-023 Nunchaku SVDQuant — 4-bit precompiled INT4 weights.
            # CUDA only (Ada/Hopper/Blackwell). ~3× over NF4 on FLUX.1-dev,
            # quality near bf16. Variant pins the upstream MIT-Han-Lab
            # snapshot. The download is the pack plus the base repo's text
            # encoders and VAE (no bf16 transformer), so there is no
            # fallback when nunchaku is unavailable.
            {
                "id": "black-forest-labs/FLUX.1-dev-nunchaku-int4",
                "licence": licences.FLUX_1_DEV_NC,
                "familyId": "flux-dev",
                "name": "FLUX.1 Dev · Nunchaku INT4 (CUDA)",
                "provider": "Black Forest Labs · MIT-Han-Lab",
                "repo": "black-forest-labs/FLUX.1-dev",
                "nunchakuRepo": "mit-han-lab/svdq-int4-flux.1-dev",
                # No bf16 transformer is downloaded, so a Mac cannot run it: not offered there (FU-490).
                "cudaOnly": True,
                "link": "https://huggingface.co/mit-han-lab/svdq-int4-flux.1-dev",
                "runtime": "diffusers + nunchaku SVDQuant (CUDA)",
                "styleTags": ["general", "detailed", "fast", "cuda", "int4"],
                "taskSupport": ["txt2img"],
                # 6.77 GB pack + 9.94 GB of the base repo (text encoders, tokenizers, VAE, scheduler,
                # transformer config), read from the Hub file listings on 2026-11-19.
                "sizeGb": 16.7,
                # Schnell's figures, measured on its row, not here: the same INT4 transformer size, text encoders and VAE.
                # This is what the card holds with the offloading the app switches on (``enable_model_cpu_offload``), so a
                # card with 6 to 12 GB cannot run it: ``from_pretrained`` puts the 6.8 GB of INT4 weights on the card, in
                # Nunchaku's own module that this offloading does not move (its transformer_flux.py), and they stay there
                # while the 9.5 GB T5 has its turn. Only Nunchaku's ``offload=True`` takes them off, and the loader does
                # not pass it.
                "runtimeFootprintCudaGb": 16.5,
                "loadMemoryGb": 17.0,
                "fullGpuFootprintGb": 21.0,
                # Black Forest Labs' card: 50 steps, guidance 3.5.
                "defaultSteps": 50,
                "cfgOverride": 3.5,
                "recommendedResolution": "1024x1024",
                "note": (
                    (
                        "No official Nunchaku build fits the PyTorch 2.15 this app installs, so do not download this before "
                        "one does. "
                        "Nunchaku SVDQuant INT4 — ~3× over NF4 on FLUX.1-dev, quality near bf16. CUDA only, needs Nunchaku "
                        "installed. Downloads the 6.8 GB INT4 transformer plus the FLUX.1 text encoders and VAE (9.9 GB)."
                    )
                ),
                "estimatedGenerationSeconds": 1.8,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 50, "fixed": 0.457},  # FU-165 reference: row defaultSteps
                "releaseDate": "2026-01",
            },
        ],
    },
    {
        "id": "sd35-medium",
        "name": "Stable Diffusion 3.5 Medium",
        "provider": "Stability AI",
        "headline": "Latest Stability model optimised for consumer hardware with MMDiT architecture.",
        "summary": "Modern architecture with strong prompt adherence and detail at a manageable model size for local use.",
        "updatedLabel": "Curated balanced pick",
        "badges": ["MMDiT", "Balanced", "Modern"],
        "defaultVariantId": "stabilityai/stable-diffusion-3.5-medium",
        "variants": [
            {
                "id": "stabilityai/stable-diffusion-3.5-medium",
                "licence": licences.SD_3_5_COMMUNITY,
                "familyId": "sd35-medium",
                "name": "Stable Diffusion 3.5 Medium",
                "provider": "Stability AI",
                "repo": "stabilityai/stable-diffusion-3.5-medium",
                "link": "https://huggingface.co/stabilityai/stable-diffusion-3.5-medium",
                "runtime": "Stub diffusion pipeline",
                "styleTags": ["general", "detailed", "modern"],
                "taskSupport": ["txt2img"],
                "sizeGb": 11.9,
                # Files loaded: 16.3 GB in half precision (4.9 GB transformer, 11.1 GB text encoders, VAE). An NVIDIA card
                # holds all of it; a Mac runs Stable Diffusion in full precision, so twice that (preferred_torch_dtype).
                "runtimeFootprintMpsGb": 34.5,
                "runtimeFootprintCpuGb": 34.5,  # full precision there too
                "runtimeFootprintCudaGb": 17.8,
                "loadMemoryGb": 16.5,
                # Stability AI's card: 40 steps, guidance 4.5.
                "defaultSteps": 40,
                "cfgOverride": 4.5,
                "recommendedResolution": "1024x1024",
                "note": "Latest Stability offering targeting a good quality-to-resource balance.",
                "estimatedGenerationSeconds": 5.8,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 40},  # FU-165 reference: row defaultSteps
                "releaseDate": "2024-10",
            }
        ],
    },
    {
        "id": "sd35-turbo",
        "name": "Stable Diffusion 3.5 Large Turbo",
        "provider": "Stability AI",
        "headline": "Distilled large model for fast, high-quality generation in fewer inference steps.",
        "summary": "Best pick when you want near-instant drafts at higher fidelity than older turbo models.",
        "updatedLabel": "Curated speed pick",
        "badges": ["Turbo", "Fast", "High quality"],
        "defaultVariantId": "stabilityai/stable-diffusion-3.5-large-turbo",
        "variants": [
            {
                "id": "stabilityai/stable-diffusion-3.5-large-turbo",
                "licence": licences.SD_3_5_COMMUNITY,
                "familyId": "sd35-turbo",
                "name": "Stable Diffusion 3.5 Large Turbo",
                "provider": "Stability AI",
                "repo": "stabilityai/stable-diffusion-3.5-large-turbo",
                "link": "https://huggingface.co/stabilityai/stable-diffusion-3.5-large-turbo",
                "runtime": "Stub diffusion pipeline",
                "styleTags": ["fast", "quality", "general"],
                "taskSupport": ["txt2img"],
                "sizeGb": 16.5,
                # As the medium model: 28.1 GB in half precision (16.3 GB transformer), twice that on a Mac.
                "runtimeFootprintMpsGb": 58.0,
                "runtimeFootprintCpuGb": 58.0,
                "runtimeFootprintCudaGb": 29.6,
                "loadMemoryGb": 28.0,
                # Stability AI's card: 4 steps, no guidance (1 keeps it off).
                "defaultSteps": 4,
                "cfgOverride": 1.0,
                "recommendedResolution": "1024x1024",
                "note": "Fastest high-fidelity model in the curated set.",
                "estimatedGenerationSeconds": 3.1,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 4},  # FU-165 reference: row defaultSteps
                "releaseDate": "2024-10",
            }
        ],
    },
    {
        "id": "sdxl-balanced",
        "name": "SDXL Balanced",
        "provider": "Stability AI",
        "headline": "General-purpose SDXL model for reliable, high-quality everyday image generation.",
        "summary": "Established baseline with wide ecosystem support, LoRA compatibility, and proven quality.",
        "updatedLabel": "Curated classic",
        "badges": ["Balanced", "General", "Detailed"],
        "defaultVariantId": "stabilityai/stable-diffusion-xl-base-1.0",
        "variants": [
            {
                "id": "stabilityai/stable-diffusion-xl-base-1.0",
                "licence": licences.OPENRAIL_PP_M,
                "familyId": "sdxl-balanced",
                "name": "Stable Diffusion XL Base 1.0",
                "provider": "Stability AI",
                "repo": "stabilityai/stable-diffusion-xl-base-1.0",
                "link": "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0",
                "runtime": "Stub diffusion pipeline",
                "styleTags": ["general", "detailed", "balanced"],
                "taskSupport": ["txt2img"],
                "sizeGb": 13.1,
                "runtimeFootprintMpsGb": 17.0,  # full precision on a Mac: 13.9 GB of weights
                "runtimeFootprintCudaGb": 9.0,  # half precision there: 6.9 GB of weights and about 2 GB to work in
                "runtimeFootprintCpuGb": 18.4,  # 13.9 GB of weights in full precision, as the files are
                "loadMemoryGb": 7.0,
                # Stability AI's card: 40 steps; guidance 5 is the pipeline's own default.
                "defaultSteps": 40,
                "cfgOverride": 5.0,
                "recommendedResolution": "1024x1024",
                "note": "Widely adopted SDXL baseline with strong community and LoRA ecosystem.",
                "estimatedGenerationSeconds": 16.3,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 40, "fixed": 0.273},  # FU-165 reference: row defaultSteps
                "releaseDate": "2023-07",
            }
        ],
    },
    {
        "id": "qwen-image",
        "name": "Qwen-Image",
        "provider": "Alibaba Qwen",
        "headline": "Best-in-class text rendering — native 2K, day-0 diffusers.",
        "summary": "Qwen-Image — Alibaba's 20B MMDiT foundation model. Professional typography, 1k-token prompt instructions, native 2K resolution.",
        "updatedLabel": "Diffusers QwenImagePipeline",
        "badges": ["Typography", "2K", "Detailed"],
        "defaultVariantId": "Qwen/Qwen-Image",
        "variants": [
            {
                "id": "Qwen/Qwen-Image",
                "licence": licences.APACHE_2_0,
                "familyId": "qwen-image",
                "name": "Qwen-Image",
                "provider": "Alibaba Qwen",
                "repo": "Qwen/Qwen-Image",
                "link": "https://huggingface.co/Qwen/Qwen-Image",
                "runtime": "diffusers QwenImagePipeline",
                "styleTags": ["photoreal", "typography", "detailed", "general"],
                "taskSupport": ["txt2img"],
                "sizeGb": 57.0,
                "runtimeFootprintMpsGb": 119.9,  # a Mac draws it on the processor too (preferred_execution_device)
                "runtimeFootprintCpuGb": 119.9,  # 115.4 GB of weights in full precision
                "loadMemoryGb": 58.0,
                # Qwen's card: 50 steps, true CFG 4.
                "defaultSteps": 50,
                "cfgOverride": 4.0,
                "recommendedResolution": "1328x1328",
                "note": "20B MMDiT with best-in-class complex text rendering. Native 2K; flow-matching scheduler locked by the pipeline.",
                "estimatedGenerationSeconds": 18.0,
                "releaseDate": "2026-02",
            },
            {
                "id": "lightx2v/Qwen-Image-Lightning",
                "licence": licences.APACHE_2_0,
                "familyId": "qwen-image",
                "name": "Qwen-Image · Lightning (8-step)",
                "provider": "Alibaba Qwen · lightx2v",
                "repo": "Qwen/Qwen-Image",
                "loraRepo": "lightx2v/Qwen-Image-Lightning",
                "link": "https://huggingface.co/lightx2v/Qwen-Image-Lightning",
                "runtime": "diffusers QwenImagePipeline",
                "styleTags": ["photoreal", "typography", "fast"],
                "taskSupport": ["txt2img"],
                "sizeGb": 57.0,
                "runtimeFootprintMpsGb": 119.9,
                "runtimeFootprintCpuGb": 119.9,
                "loadMemoryGb": 58.0,
                # lightx2v's card: 8 steps, true CFG 1.
                "defaultSteps": 8,
                "cfgOverride": 1.0,
                "recommendedResolution": "1328x1328",
                "note": "Lightning distill LoRA fused onto Qwen-Image — 8-step generation at ~CFG 1.0 for fast iteration.",
                "estimatedGenerationSeconds": 6.0,
                "estimateRef": {"width": 1328, "height": 1328, "frames": 1, "steps": 8},  # FU-165 reference: row defaultSteps
                "releaseDate": "2026-03",
            },
            {
                # Qwen-Image-2.1 through mflux on MLX (Apple Silicon): the fast lane.
                # The sd.cpp variant below is the cross-platform one.
                "id": "Qwen/Qwen-Image-2.1-mflux",
                "licence": licences.with_url(licences.QWEN_RESEARCH, "https://huggingface.co/Qwen/Qwen-Image-2.1"),
                "familyId": "qwen-image",
                "name": "Qwen-Image-2.1 · mflux (MLX)",
                "provider": "Alibaba Qwen · mflux",
                "repo": "Qwen/Qwen-Image-2.1",
                "engine": "mflux",
                "link": "https://huggingface.co/Qwen/Qwen-Image-2.1",
                "runtime": "mflux (MLX native)",
                "styleTags": ["photoreal", "typography", "detailed", "apple-silicon"],
                "taskSupport": ["txt2img", "img2img"],
                "sizeGb": 33.1,
                "runtimeFootprintMpsGb": 50.0,  # measured 2026-10-29: 46-50 GB peak at 1024² / 40 steps on an M4 Max (the earlier 28.7-29.9 GB reading missed the load-time peak, FU-096, FU-133)
                "defaultSteps": 40,
                "cfgOverride": 1.0,
                "recommendedResolution": "1024x1024",
                "note": (
                    (
                        "Apple Silicon only. 7B Qwen-Image-2.1 on MLX: about 50 GB peak and several minutes for a 1024x1024 "
                        "image. Qwen Research licence: non-commercial use only. Needs the mflux engine, installed from the "
                        "Image Studio."
                    )
                ),
                "estimatedGenerationSeconds": 265.0,  # measured 258-271 s at 1024², 40 steps (2026-10-29)
                # FU-165: fixed from the two measured rows (40 steps 265 s, Turbo 8 steps 74 s): about 6 s a step and 26 s
                # that does not grow with steps (text encoder, decode).
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 40, "fixed": 0.1},
                "releaseDate": "2026-09",
            },
            {
                "id": "Qwen/Qwen-Image-2.1-mflux-q8",
                "licence": licences.with_url(licences.QWEN_RESEARCH, "https://huggingface.co/Qwen/Qwen-Image-2.1"),
                "familyId": "qwen-image",
                "name": "Qwen-Image-2.1 · mflux 8-bit (MLX)",
                "provider": "Alibaba Qwen · mflux",
                "repo": "Qwen/Qwen-Image-2.1",
                "engine": "mflux",
                "mfluxQuantize": 8,
                "link": "https://huggingface.co/Qwen/Qwen-Image-2.1",
                "runtime": "mflux (MLX native)",
                "styleTags": ["photoreal", "typography", "detailed", "apple-silicon"],
                "taskSupport": ["txt2img", "img2img"],
                "sizeGb": 33.1,  # same download as the bf16 row: mflux quantizes while loading
                # Estimated: the bf16 row's measured 46-50 GB peak less the 7 GB an 8-bit 7B transformer saves.
                "runtimeFootprintMpsGb": 43.0,
                "defaultSteps": 40,
                "cfgOverride": 1.0,
                "recommendedResolution": "1024x1024",
                "note": (
                    "Apple Silicon only. The transformer is quantized to 8 bits while loading, "
                    "which saves about 7 GB of memory (the 17.5 GB text encoder stays in bf16). Shares the "
                    "33 GB download with the bf16 variant. Qwen Research licence: non-commercial use only."
                ),
                "estimatedGenerationSeconds": 340.0,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 40},  # FU-165 reference: row defaultSteps
                "releaseDate": "2026-09",
            },
            {
                "id": "Qwen/Qwen-Image-2.1-Turbo-mflux",
                "licence": licences.with_url(licences.QWEN_RESEARCH, "https://huggingface.co/Qwen/Qwen-Image-2.1"),
                "familyId": "qwen-image",
                "name": "Qwen-Image-2.1 Turbo · mflux (MLX)",
                "provider": "Alibaba Qwen · mflux",
                "repo": "Qwen/Qwen-Image-2.1-Turbo",
                "engine": "mflux",
                "link": "https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo",
                "runtime": "mflux (MLX native)",
                "styleTags": ["photoreal", "typography", "fast", "apple-silicon"],
                "taskSupport": ["txt2img", "img2img"],
                "sizeGb": 32.4,
                "runtimeFootprintMpsGb": 50.0,  # measured 2026-10-29: 46-50 GB peak at 1024² / 8 steps
                "defaultSteps": 8,
                "cfgOverride": 1.0,
                "recommendedResolution": "1024x1024",
                "note": (
                    "Apple Silicon only. The 8-step distilled Qwen-Image-2.1 (released 2026-10-09): "
                    "same quality class in 8 steps instead of 40, no CFG. Qwen Research licence: "
                    "non-commercial use only. Needs the mflux engine, installed from the Image Studio."
                ),
                "estimatedGenerationSeconds": 74.0,  # measured 72-75 s at 1024², 8 steps (2026-10-29)
                # FU-165: 26 s of the 74 s does not grow with steps (from the 40-step base row's 265 s).
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 8, "fixed": 0.35},
                "releaseDate": "2026-10",
            },
            {
                # B0096: Qwen-Image-2.1 through diffusers' QwenImage21Pipeline (released in diffusers 0.42; the repo's
                # model_index.json names it, so AutoPipelineForText2Image opens it). NVIDIA only: the Mac has the
                # mflux rows above. bf16 as on the model card (40 steps, no true CFG); on a 24 GB card the pipeline
                # loads with model CPU offload (transformer_loaders.CUDA_OFFLOAD_REPOS). Not yet run: no time
                # estimate, and the footprint is from the file sizes until a render on the RTX 4090.
                "id": "Qwen/Qwen-Image-2.1",
                "licence": licences.with_url(licences.QWEN_RESEARCH, "https://huggingface.co/Qwen/Qwen-Image-2.1"),
                "familyId": "qwen-image",
                "name": "Qwen-Image-2.1",
                "provider": "Alibaba Qwen",
                "repo": "Qwen/Qwen-Image-2.1",
                "link": "https://huggingface.co/Qwen/Qwen-Image-2.1",
                "runtime": "diffusers QwenImage21Pipeline",
                "styleTags": ["photoreal", "typography", "detailed", "cuda", "untested"],
                "taskSupport": ["txt2img"],
                "cudaOnly": True,
                "sizeGb": 33.1,
                # transformer about 14 GB + Qwen3-VL-8B encoder about 17.5 GB + VAE 0.3 GB in bf16, plus about 4.5 GB
                # of activations and buffers (the overhead measured on the FLUX Nunchaku row). Estimated, not run.
                "runtimeFootprintGb": 36.0,
                "fullGpuFootprintGb": 36.0,
                "footprintBasis": "estimated",
                "defaultSteps": 40,
                "cfgOverride": 1.0,
                "recommendedResolution": "1024x1024",
                # No estimatedGenerationSeconds and no estimateRef: nothing was run, so the strip shows no time.
                "note": (
                    "NVIDIA GPUs. 7B Qwen-Image-2.1 in bf16 through diffusers, the settings of its model card (40 "
                    "steps, no guidance). A 24 GB card runs it with CPU offload. 33 GB download. The memory "
                    "figure is estimated from the file sizes, and there is no time estimate. Qwen Research licence: "
                    "non-commercial use only."
                ),
                "releaseDate": "2026-09",
            },
            {
                # Qwen-Image-2.1 (Sep 2026): 7B DiT + Qwen3-VL-8B encoder, text-to-image
                # and editing, native RGBA. Runs through stable-diffusion.cpp so it works
                # on Apple Silicon, CUDA and CPU. The variant's
                # repo is the GGUF repo: the 33 GB base snapshot is not needed.
                "id": "leejet/Qwen-Image-2.1-GGUF-q4k",
                "licence": licences.with_url(licences.QWEN_RESEARCH, "https://huggingface.co/Qwen/Qwen-Image-2.1"),
                "familyId": "qwen-image",
                "name": "Qwen-Image-2.1 · sd.cpp Q4_K",
                "provider": "Alibaba Qwen · leejet",
                "repo": "leejet/Qwen-Image-2.1-GGUF",
                "engine": "sdcpp",
                "ggufRepo": "leejet/Qwen-Image-2.1-GGUF",
                "ggufFile": "qwen_image_2.1-Q4_K.gguf",
                "sdcppAux": {
                    "--vae": {
                        "repo": "Comfy-Org/Qwen-Image-2.1",
                        "file": "vae/qwen_image_2.1_vae_bf16.safetensors",
                    },
                    "--llm": {
                        "repo": "Qwen/Qwen3-VL-8B-Instruct-GGUF",
                        "file": "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
                    },
                },
                "sdcppArgs": ["--sampling-method", "euler", "--fa"],
                "defaultSteps": 40,
                "cfgOverride": 1.0,
                "link": "https://huggingface.co/Qwen/Qwen-Image-2.1",
                "runtime": "stable-diffusion.cpp (subprocess)",
                "styleTags": ["photoreal", "typography", "detailed", "gguf", "cross-platform"],
                "taskSupport": ["txt2img"],
                "sizeGb": 4.2,
                # RTX 4090: 16.0 GB peak at 1024 px with 1.6 GB of desktop. The files are 9.9 GB (4.2 GB GGUF, 5.0 GB
                # Qwen3-VL-8B, 0.7 GB VAE), all loaded together.
                "runtimeFootprintGb": 14.5,
                "footprintBasis": "measured",
                "footprintMeasuredOn": "cuda",
                "loadMemoryGb": 5.5,  # beside a card: one file after the other goes through system memory
                "recommendedResolution": "1024x1024",
                "note": (
                    "7B Qwen-Image-2.1 as a 4-bit GGUF through stable-diffusion.cpp. The first "
                    "run also fetches the Qwen3-VL-8B text encoder (5 GB) and the VAE (0.7 GB). "
                    "Qwen Research licence: non-commercial use only. Slow on Apple Silicon "
                    "(about 13 s per step); fast on CUDA."
                ),
                "estimatedGenerationSeconds": 520.0,  # Apple Silicon (about 13 s per step)
                "estimatedGenerationSecondsCuda": 21.0,  # RTX 4090, 1024 px, 40 steps (same figure the Turbo row note cites)
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 40},  # FU-165 reference: row defaultSteps
                "releaseDate": "2026-09",
            },
            {
                # FU-273: the 8-step Qwen-Image-2.1 Turbo (released 2026-10-09) as unsloth's Q4_K_M GGUF through
                # stable-diffusion.cpp, with the base row's VAE and Qwen3-VL-8B encoder. Turbo needs the sampling
                # schedule it ships (``sample_sigmas`` in its model_index.json); sd.cpp takes it as --sigmas, which
                # fixes the run at 8 steps whatever the steps setting says.
                "id": "unsloth/Qwen-Image-2.1-Turbo-GGUF-q4km",
                "licence": licences.with_url(licences.QWEN_RESEARCH, "https://huggingface.co/Qwen/Qwen-Image-2.1"),
                "familyId": "qwen-image",
                "name": "Qwen-Image-2.1 Turbo · sd.cpp Q4_K_M",
                "provider": "Alibaba Qwen · unsloth",
                "repo": "unsloth/Qwen-Image-2.1-Turbo-GGUF",
                "engine": "sdcpp",
                "ggufRepo": "unsloth/Qwen-Image-2.1-Turbo-GGUF",
                "ggufFile": "qwen-image-2.1-turbo-Q4_K_M.gguf",
                "sdcppAux": {
                    "--vae": {
                        "repo": "Comfy-Org/Qwen-Image-2.1",
                        "file": "vae/qwen_image_2.1_vae_bf16.safetensors",
                    },
                    "--llm": {
                        "repo": "Qwen/Qwen3-VL-8B-Instruct-GGUF",
                        "file": "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
                    },
                },
                "sdcppArgs": [
                    "--sampling-method", "euler", "--fa",
                    "--sigmas", "1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0",
                ],
                "defaultSteps": 8,
                "cfgOverride": 1.0,
                "fixedSteps": True,  # the engine runs its own schedule, whatever the request says
                "link": "https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo",
                "runtime": "stable-diffusion.cpp (subprocess)",
                "styleTags": ["photoreal", "typography", "fast", "gguf", "cross-platform"],
                "taskSupport": ["txt2img"],
                "sizeGb": 4.2,
                "loadMemoryGb": 5.5,
                # RTX 4090, 2026-11-19: peak above the idle card at 1024 px.
                "runtimeFootprintGb": 14.5,
                "footprintBasis": "measured",
                "footprintMeasuredOn": "cuda",
                "recommendedResolution": "1024x1024",
                "note": (
                    (
                        "The 8-step distilled Qwen-Image-2.1 as a 4-bit GGUF through stable-diffusion.cpp: about three times "
                        "faster than the 40-step base row. Runs its own 8-step schedule (the steps setting does not apply) "
                        "with no guidance. The first run also fetches the Qwen3-VL-8B text encoder (5 GB) and the VAE (0.7 "
                        "GB). Qwen Research licence: non-commercial use only."
                    )
                ),
                # RTX 4090, three runs per size through /api/images/generate (median wall, a fresh sd.cpp process each): 1024 px 7.5 s, 768 px 5.4, 1280x768 7.3, 1536 px 14.4; fit within 2 %.
                "estimatedGenerationSeconds": 7.5,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 8, "ignoresSteps": True, "fixed": 0.37, "quad": 14125},
                "releaseDate": "2026-10",
            },
        ],
    },
    {
        "id": "z-image",
        "name": "Z-Image Turbo",
        "provider": "Alibaba Tongyi",
        "headline": "Small, fast, photoreal — few-step realism that beats much larger models on skin detail.",
        "summary": "Z-Image Turbo — Tongyi's efficient turbo diffusion model. Smaller and faster than FLUX/Qwen-Image, tuned for realism.",
        "updatedLabel": "Diffusers ZImagePipeline",
        "badges": ["Fast", "Photoreal", "Efficient"],
        "defaultVariantId": "Tongyi-MAI/Z-Image-Turbo",
        "variants": [
            {
                "id": "Tongyi-MAI/Z-Image-Turbo",
                "licence": licences.APACHE_2_0,
                "familyId": "z-image",
                "name": "Z-Image Turbo",
                "provider": "Alibaba Tongyi",
                "repo": "Tongyi-MAI/Z-Image-Turbo",
                "link": "https://huggingface.co/Tongyi-MAI/Z-Image-Turbo",
                "runtime": "diffusers ZImagePipeline",
                "styleTags": ["photoreal", "fast", "general"],
                "taskSupport": ["txt2img"],
                "sizeGb": 33.0,
                "runtimeFootprintGb": 23.0,  # 20.5 GB of weights in half precision
                "runtimeFootprintCpuGb": 45.5,  # 41 GB of weights in full precision; the transformer's file already is
                "loadMemoryGb": 21.0,
                # Tongyi-MAI's card: 9 steps (8 passes), guidance 0. The app's "off" is 1; its engine passes this
                # pipeline 0 for it (guidance_for_pipeline), since Z-Image turns guidance on above 0.
                "defaultSteps": 9,
                "cfgOverride": 1.0,
                "recommendedResolution": "1024x1024",
                "note": "Turbo few-step model tuned for realism — arguably better skin detail than FLUX.1 / Qwen-Image at a fraction of the steps.",
                "estimatedGenerationSeconds": 3.5,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 9},  # FU-165 reference: row defaultSteps
                "releaseDate": "2026-02",
            },
        ],
    },
    {
        # Iris-3B (Sperid Labs, 2026-10): a pixel-space 3B model with no VAE. The
        # repo holds the base, Turbo, depth and upscaler checkpoints (42 GB); the
        # Turbo variant needs only its own folder plus the Qwen3-VL-4B text
        # encoder, which mflux reads from the Qwen repo.
        "id": "iris-3b",
        "name": "Iris-3B Turbo",
        "provider": "Sperid Labs",
        "headline": "Pixel-space 3B model with no VAE: four steps, Apache 2.0, runs natively on MLX.",
        "summary": "Iris-3B Turbo is the 4-step distilled Iris-3B. It paints every pixel directly, so there is no decoder to load.",
        "updatedLabel": "MLX native (mflux)",
        "badges": ["Fast", "Apple Silicon", "Apache 2.0"],
        "defaultVariantId": "speridlabs/iris-3b-mflux",
        "variants": [
            {
                "id": "speridlabs/iris-3b-mflux",
                "licence": licences.APACHE_2_0,
                "familyId": "iris-3b",
                "name": "Iris-3B Turbo · mflux (MLX)",
                "provider": "Sperid Labs · mflux",
                "repo": "speridlabs/iris-3b",
                "engine": "mflux",
                "link": "https://huggingface.co/speridlabs/iris-3b",
                "runtime": "mflux (MLX native)",
                "styleTags": ["photoreal", "fast", "general", "apple-silicon"],
                "taskSupport": ["txt2img"],
                "sizeGb": 15.0,
                # Peak memory measured on an M4 Max, as a one-off process: 15.3 GB (its two parts are 14.9 GB of weights).
                "runtimeFootprintMpsGb": 15.5,
                # B1468: the warm worker (text encoder kept loaded) held 18.5 GB at its peak in a Studio run
                # (2026-12-14); cards and the gate use it when the next picture would run there.
                "warmFootprintMpsGb": 18.5,
                "defaultSteps": 4,
                "cfgOverride": 1.0,
                "fixedSteps": True,  # the engine runs its own schedule, whatever the request says
                "recommendedResolution": "1024x1024",
                # No VAE: noise at 256 px and visible blocks at 512 px (measured), clean from 768 px.
                "minSide": 768,
                "downloadFiles": ["turbo/model.safetensors"],
                "downloadCompanions": [
                    {
                        "repo": "Qwen/Qwen3-VL-4B-Instruct",
                        "patterns": ["model-*.safetensors", "model.safetensors.index.json", "*.json", "tokenizer*", "vocab.json", "merges.txt"],
                    },
                ],
                "note": (
                    "Apple Silicon only. The 4-step distilled Iris-3B through mflux on MLX, Apache 2.0. "
                    "Needs at least 768 px (smaller sizes come out as noise or blocks, so the app raises them). Downloads the 6 GB Turbo checkpoint and the Qwen3-VL-4B text encoder (about 9 GB). "
                    "Needs the mflux engine, installed from the Image Studio."
                ),
                # Warm on an M4 Max 64 GB (2026-11-14): 10.0 / 10.5 s at 1024 px (was 18 s, taken while
                # other jobs ran). The steps setting does not change the time (4 and 8 steps: 10.0 and 10.5 s;
                # 5.5 s both at 768 px). Pixel space, so cost rises fast with size: 21.2 s at 1280, 34.0 s at
                # 1536 px. fixed / quad fitted to five runs, within 10 % (ProjectHub research/time-estimate-fit-2026-11.md).
                "estimatedGenerationSeconds": 10.5,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 4, "fixed": 0.25, "quad": 300, "ignoresSteps": True},
                "releaseDate": "2026-10",
            },
        ],
    },
    {
        "id": "flux-2",
        "name": "FLUX.2",
        "provider": "Black Forest Labs",
        "headline": "Production-grade FLUX successor for photoreal, detailed pictures from words.",
        "summary": "FLUX.2 — Black Forest Labs' next-gen flow-matching model. Here it works from words; the Mac (MLX) row can also redraw one start picture. For a character that stays the same across pictures, use FLUX 3 Image Klein.",
        "updatedLabel": "Diffusers Flux2Pipeline",
        "badges": ["Photoreal", "Detailed"],
        "defaultVariantId": "black-forest-labs/FLUX.2-klein-4B",
        "variants": [
            {
                "id": "black-forest-labs/FLUX.2-klein-4B",
                "licence": licences.APACHE_2_0,
                "familyId": "flux-2",
                "name": "FLUX.2 Klein 4B",
                "provider": "Black Forest Labs",
                "repo": "black-forest-labs/FLUX.2-klein-4B",
                "link": "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B",
                "runtime": "diffusers Flux2Pipeline",
                "styleTags": ["photoreal", "general", "fast"],
                "taskSupport": ["txt2img"],
                "sizeGb": 16.0,
                "runtimeFootprintCpuGb": 36.5,  # twice the 16 GB download, which is half precision
                # RTX 4090, one part at a time on the card: 9.1 GB at 1024x1024, 10.3 GB at 1024x640.
                "runtimeFootprintCudaGb": 10.3,
                "footprintBasis": "measured",
                "footprintMeasuredOn": "cuda",
                "fullGpuFootprintGb": 20.0,  # 16 GB of bf16 weights (sizeGb) + about 4 GB activations and buffers (estimated)
                # Black Forest Labs' card: 4 steps, guidance 1.
                "defaultSteps": 4,
                "cfgOverride": 1.0,
                "recommendedResolution": "1024x1024",
                "note": "Distilled 4B FLUX.2 — the accessible entry point, fits consumer GPUs and 32 GB Macs.",
                # RTX 4090, three warm runs per size (ProjectHub research/fit-cuda-4090-2026-11.jsonl): 512 px 4.65 s, 768 5.45,
                # 1024 6.86, 1536 11.75, 2048 27.3 (21.7 to 28.1), 1024 at 8 steps 8.57. Fit fixed 0.68, quad 1000: within 8 %.
                "estimatedGenerationSeconds": 6.9,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 4, "fixed": 0.68, "quad": 1000},  # FU-165 reference: row defaultSteps
                "releaseDate": "2025-11",
            },
            {
                "id": "black-forest-labs/FLUX.2-klein-4B-mflux",
                "licence": licences.APACHE_2_0,
                "familyId": "flux-2",
                "name": "FLUX.2 Klein 4B · mflux (MLX)",
                "provider": "Black Forest Labs · mflux",
                "repo": "black-forest-labs/FLUX.2-klein-4B",
                "engine": "mflux",
                "link": "https://github.com/filipstrand/mflux",
                "runtime": "mflux (MLX native)",
                "styleTags": ["photoreal", "general", "fast", "apple-silicon"],
                "taskSupport": ["txt2img", "img2img"],
                "sizeGb": 16.0,
                # Black Forest Labs' card: 4 steps, guidance 1.
                "defaultSteps": 4,
                "cfgOverride": 1.0,
                "recommendedResolution": "1024x1024",
                "note": (
                    "Apple Silicon only — the same distilled 4B model through mflux on MLX "
                    "(about 18 GB peak). Needs the mflux engine, installed from the Image Studio."
                ),
                "estimatedGenerationSeconds": 26.0,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 4},  # FU-165 reference: row defaultSteps
                "releaseDate": "2025-11",
            },
            {
                "id": "black-forest-labs/FLUX.2-dev",
                "licence": licences.FLUX_2_NC,
                "familyId": "flux-2",
                "name": "FLUX.2 Dev",
                "provider": "Black Forest Labs",
                "repo": "black-forest-labs/FLUX.2-dev",
                "link": "https://huggingface.co/black-forest-labs/FLUX.2-dev",
                "runtime": "diffusers Flux2Pipeline",
                "styleTags": ["photoreal", "detailed"],
                "taskSupport": ["txt2img"],
                # The diffusers folders the app fetches: transformer 64.45 + text encoder 48.02 + VAE 0.34 GB
                # (Hub file list, 2026-11-13). The repo is 177.6 GB because it also ships the single-file
                # flux2-dev.safetensors (64.45 GB), which the allow patterns skip.
                "sizeGb": 112.8,
                "runtimeFootprintCpuGb": 230.1,
                # Black Forest Labs' card: 50 steps, guidance 4.
                "defaultSteps": 50,
                "cfgOverride": 4.0,
                "recommendedResolution": "1024x1024",
                "note": "Full 32B FLUX.2 (gated — accept BFL's licence on HF). Words only here: reference pictures are not wired on this engine.",
                "estimatedGenerationSeconds": 22.0,
                "releaseDate": "2025-11",
            },
        ],
    },
    {
        # FU-273: MOSS-Image SFT (OpenMOSS, Apache-2.0, released 2026-10-11). Its repo ships the pipeline as its own
        # Python file; the app runs a reviewed copy pinned to one commit (image_runtime/moss_image_pipeline.py) and
        # never loads the repo's code.
        "id": "moss-image",
        "name": "MOSS-Image",
        "provider": "OpenMOSS",
        "headline": "A fully open (Apache 2.0) 5B text-to-image model with strong text rendering and layout prompts.",
        "summary": (
            "MOSS-Image SFT: a 5B diffusion transformer with a Qwen3.5 9B text encoder and the FLUX.2 VAE. Takes plain "
            "prompts, tag lists or JSON layouts. 50 steps with guidance, so slower than the distilled models."
        ),
        "updatedLabel": "Oct 2026",
        "badges": ["New", "Apache 2.0", "NVIDIA"],
        "defaultVariantId": "OpenMOSS-Team/MOSS-Image-SFT",
        "variants": [
            {
                "id": "OpenMOSS-Team/MOSS-Image-SFT",
                "licence": licences.APACHE_2_0,
                "familyId": "moss-image",
                "name": "MOSS-Image SFT",
                "provider": "OpenMOSS",
                "repo": "OpenMOSS-Team/MOSS-Image-SFT",
                "link": "https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT",
                "runtime": "diffusers MOSSImagePipeline (vendored)",
                "styleTags": ["photoreal", "typography", "detailed"],
                "taskSupport": ["txt2img"],
                "cudaOnly": True,
                # transformer 10.17 + Qwen3.5 text encoder 16.79 + VAE 0.25 GB (Hub file list, 2026-11-19).
                "sizeGb": 27.2,
                # Without a card in half precision too, the VAE in full (moss_image.PRECISION), and 4.5 GB to work in.
                "runtimeFootprintCpuGb": 32.0,
                # RTX 4090, 2026-11-19: 23.0 GB peak on the card at 1024 px with 0.8 GB of desktop (4-bit encoder).
                "runtimeFootprintCudaGb": 22.2,
                "fullGpuFootprintGb": 30.0,  # from 36 GB the text encoder stays bf16 (estimated)
                "footprintBasis": "measured",
                "footprintMeasuredOn": "cuda",
                "defaultSteps": 50,
                "cfgOverride": 3.0,
                "recommendedResolution": "1024x1024",
                "note": (
                    "5B MOSS-Image with the settings of its model card (50 steps, guidance 3). For NVIDIA GPUs; without one "
                    "it runs on the processor, slowly, in about 32 GB of memory (an estimate). On cards "
                    "below 36 GB the 9B text encoder loads in 4-bit so everything stays on the card (bf16 on bigger "
                    "cards is untested here). 27 GB download. Apache 2.0."
                ),
                # RTX 4090, three warm runs per case through /api/images/generate (median): 1024 px 50 steps 53.0 s,
                # 25 steps 27.1, 768 px 50 steps 25.8; fit within 1 %. Nearly all of it is per step (two passes each).
                "estimatedGenerationSeconds": 53.0,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 50, "fixed": 0.02, "quad": 1995},
                "releaseDate": "2026-10",
            },
        ],
    },
    {
        "id": "flux-3",
        "name": "FLUX 3 Image Klein",
        "provider": "Black Forest Labs",
        "headline": "Black Forest Labs' third-generation compact image model: text-to-image, and editing from up to four reference pictures on the Mac (MLX) and stable-diffusion.cpp rows.",
        "summary": (
            "FLUX 3 Image Klein (released 2026-10-13): a distilled checkpoint for fast generation and an "
            "undistilled Base for guided generation and fine-tuning. Gated on Hugging Face under the FLUX "
            "Kommunity licence: accept it on the model page before downloading."
        ),
        "updatedLabel": "Oct 2026",
        "badges": ["New", "Gated"],
        "defaultVariantId": "black-forest-labs/flux-3-image-klein-mflux",
        "variants": [
            {
                "id": "black-forest-labs/flux-3-image-klein-mflux",
                "licence": licences.FLUX_KOMMUNITY,
                "familyId": "flux-3",
                "name": "FLUX 3 Image Klein · mflux (MLX)",
                "provider": "Black Forest Labs · mflux",
                "repo": "black-forest-labs/flux-3-image-klein",
                "engine": "mflux",
                "link": "https://huggingface.co/black-forest-labs/flux-3-image-klein",
                "runtime": "mflux (MLX native)",
                "styleTags": ["photoreal", "general", "fast", "apple-silicon"],
                "taskSupport": ["txt2img", "img2img"],
                # transformer 11.1 + text encoder 8.9 + VAE 0.3 GB: the folders mflux loads.
                "sizeGb": 20.3,
                "runtimeFootprintMpsGb": 23.5,  # measured on an M4 Max
                # The maker's default is 16; 8 looked the same on three prompts and took 40 s against
                # 70 s on an M4 Max (2026-10-29), so the Studio starts at 8.
                # Warm on an M4 Max 64 GB (2026-11-14): 33.6 / 34.3 s at 1024 px, 8 steps (40 s earlier was cold).
                # Time is almost all per step (768 px: 19.2 s at 8, 40.0 s at 16; 1024 px 16 steps: 71.1 s;
                # 1536 px 16 steps: 207.4 s), so fixed is near zero; fitted within 11 %
                # (ProjectHub research/time-estimate-fit-2026-11.md).
                "estimatedGenerationSeconds": 34.5,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 8, "fixed": 0.01, "quad": 5000},
                # Black Forest Labs' card: 16 steps, no guidance (1 keeps it off). Starts at 8: side by side on two computers
                # the pictures were as good. High quality runs the 16.
                "defaultSteps": 8,
                "cfgOverride": 1.0,
                "authorSteps": 16,
                "recommendedResolution": "1024x1024",
                "note": (
                    "Apple Silicon only. Distilled, no guidance: starts at 8 steps (the maker's default "
                    "is 16; 8 looked the same in our tests and takes about half the time). Gated: accept "
                    "the FLUX Kommunity licence on Hugging Face first. Needs the mflux engine, installed "
                    "from the Image Studio."
                ),
                "releaseDate": "2026-10",
            },
            {
                "id": "black-forest-labs/flux-3-image-klein-base-mflux",
                "licence": licences.FLUX_KOMMUNITY,
                "familyId": "flux-3",
                "name": "FLUX 3 Image Klein Base · mflux (MLX)",
                "provider": "Black Forest Labs · mflux",
                "repo": "black-forest-labs/flux-3-image-klein-base",
                "engine": "mflux",
                "link": "https://huggingface.co/black-forest-labs/flux-3-image-klein-base",
                "runtime": "mflux (MLX native)",
                "styleTags": ["photoreal", "detailed", "apple-silicon"],
                "taskSupport": ["txt2img", "img2img"],
                "sizeGb": 20.3,
                "defaultSteps": 50,
                "cfgOverride": 3.5,
                # Estimate, not timed: the distilled row takes about 5 s a step and guidance doubles each step.
                "estimatedGenerationSeconds": 500.0,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 50},  # FU-165 reference: row defaultSteps
                "recommendedResolution": "1024x1024",
                "note": (
                    "Apple Silicon only. Undistilled Base: 50 steps with guidance 3.5, slower but "
                    "steerable and the one to fine-tune. Gated: accept the FLUX Kommunity licence "
                    "on Hugging Face first."
                ),
                "releaseDate": "2026-10",
            },
            {
                # FU-273: the distilled checkpoint through diffusers' modular pipeline (Flux3DistilledModularPipeline,
                # diffusers 0.42), loaded by image_runtime/flux3_modular.py without the 9B prompt upsampler. The
                # download is the diffusers folders only (the root model.safetensors, ae.safetensors and the fp8 /
                # nvfp4 variants are for BFL's reference code and are skipped).
                "id": "black-forest-labs/flux-3-image-klein",
                "licence": licences.FLUX_KOMMUNITY,
                "familyId": "flux-3",
                "name": "FLUX 3 Image Klein (diffusers)",
                "provider": "Black Forest Labs",
                "repo": "black-forest-labs/flux-3-image-klein",
                "link": "https://huggingface.co/black-forest-labs/flux-3-image-klein",
                "runtime": "diffusers Flux3DistilledModularPipeline",
                "styleTags": ["photoreal", "general", "typography"],
                "taskSupport": ["txt2img"],
                "cudaOnly": True,
                # transformer 11.10 + Qwen3-VL-4B text encoder 8.88 + VAE 0.34 GB (Hub file list, 2026-11-19).
                "sizeGb": 20.3,
                # Without a card in half precision too, the VAE in full (flux3_modular.PRECISION), and 4.5 GB to work in.
                "runtimeFootprintCpuGb": 25.2,
                # RTX 4090, 2026-11-19: 20.6 GB peak on the card at 1536 px with about 0.6 GB of desktop (the text
                # encoder visits the card only to read the prompt: flux3_modular.place_on_cuda).
                "runtimeFootprintCudaGb": 20.0,
                "fullGpuFootprintGb": 23.0,  # with the text encoder on the card as well (estimated)
                "footprintBasis": "measured",
                "footprintMeasuredOn": "cuda",
                # The maker's default is 16; 8 looked the same on the lighthouse test and takes 7.0 s against 10.1 s.
                # Black Forest Labs' card: 16 steps, no guidance (1 keeps it off). Starts at 8: side by side on two computers
                # the pictures were as good. High quality runs the 16.
                "defaultSteps": 8,
                "cfgOverride": 1.0,
                "authorSteps": 16,
                "recommendedResolution": "1024x1024",
                "note": (
                    "The distilled 5.6B FLUX 3 Klein through diffusers: text to image (editing from "
                    "reference pictures is not offered on this engine yet; the Mac row has it). For NVIDIA GPUs; without "
                    "one it runs on the processor, slowly, in about 25 GB of memory (an estimate). No guidance or "
                    "negative prompt. BFL's 9B prompt upsampler is not run, so write a full scene "
                    "description rather than a few words. 20 GB download in bf16; on a card below about 28 GB the "
                    "text encoder waits in system RAM between prompts (cards below 24 GB untested). Gated: accept the FLUX "
                    "Kommunity licence on Hugging Face first (free for non-commercial use; commercial use of "
                    "outputs only below US$5M annual revenue)."
                ),
                # RTX 4090, three warm runs per size through /api/images/generate (median): 1024 px 8 steps 7.0 s,
                # 16 steps 10.1, 768 px 16 steps 6.8, 1280x768 12 steps 8.3, 1536 px 16 steps 22.0. Fit within 3 %
                # (ProjectHub research/time-estimate-fit-2026-11.md).
                "estimatedGenerationSeconds": 7.0,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 8, "fixed": 0.57, "quad": 2512},
                "releaseDate": "2026-10",
            },
            {
                # FU-273: leejet's GGUF of the distilled checkpoint through stable-diffusion.cpp (flux3 support in the
                # pinned build). The text encoder is Qwen3-VL-4B (GGUF) and the VAE the FLUX.2 one that BFL ships
                # as ae.safetensors in the gated repo, so the licence step still applies. Takes up to 4 reference
                # pictures through ``-r`` (``sdcpp_image_runtime._REFERENCE_IMAGE_LIMITS``, B1309).
                "id": "leejet/flux-3-image-klein-GGUF-q8",
                "licence": licences.FLUX_KOMMUNITY,
                "familyId": "flux-3",
                "name": "FLUX 3 Image Klein · sd.cpp Q8_0",
                "provider": "Black Forest Labs · sd.cpp",
                "repo": "leejet/flux-3-image-klein-GGUF",
                "engine": "sdcpp",
                "ggufRepo": "leejet/flux-3-image-klein-GGUF",
                "ggufFile": "flux3-image-klein-Q8_0.gguf",
                "sdcppAux": {
                    "--vae": {"repo": "black-forest-labs/flux-3-image-klein", "file": "ae.safetensors"},
                    "--llm": {"repo": "Qwen/Qwen3-VL-4B-Instruct-GGUF", "file": "Qwen3VL-4B-Instruct-Q4_K_M.gguf"},
                },
                "sdcppArgs": ["--sampling-method", "euler", "--fa"],
                # Distilled for 16; 8 gives the same picture here, as on the diffusers and mflux rows.
                "link": "https://huggingface.co/leejet/flux-3-image-klein-GGUF",
                "runtime": "stable-diffusion.cpp (subprocess)",
                "styleTags": ["photoreal", "general", "gguf", "cross-platform"],
                "taskSupport": ["txt2img", "img2img"],
                "sizeGb": 6.2,
                "loadMemoryGb": 6.5,
                # RTX 4090, 2026-11-19: 11.1 GB above the idle card at 1024 px, 15.3 GB at 1536 px.
                "runtimeFootprintGb": 11.5,
                "footprintBasis": "measured",
                "footprintMeasuredOn": "cuda",
                # Black Forest Labs' card: 16 steps, no guidance (1 keeps it off). Starts at 8: side by side on two computers
                # the pictures were as good. High quality runs the 16.
                "defaultSteps": 8,
                "cfgOverride": 1.0,
                "authorSteps": 16,
                "recommendedResolution": "1024x1024",
                "note": (
                    "The distilled FLUX 3 Klein as an 8-bit GGUF through stable-diffusion.cpp: text to image, "
                    "or from up to 4 reference pictures (keeps a character the same across shots; each "
                    "picture adds time and memory). The first run also fetches the Qwen3-VL-4B text "
                    "encoder (2.5 GB) and the VAE (0.3 GB) from the gated BFL repo. Gated: accept the FLUX "
                    "Kommunity licence on Hugging Face first (free for non-commercial use; commercial use of "
                    "outputs only below US$5M annual revenue)."
                ),
                # RTX 4090, three runs per case through /api/images/generate (median wall; every sd.cpp run starts
                # its own process, so this includes loading from the OS file cache): 1024 px 8 steps 5.5 s, 16 steps
                # 7.7, 768 px 8 steps 4.3, 1536 px 8 steps 10.0. Fit within 2 %.
                "estimatedGenerationSeconds": 5.5,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 8, "fixed": 0.58, "quad": 2818},
                "releaseDate": "2026-10",
            },
            {
                # The 4-bit file of the same repo, for computers the 8-bit one does not fit (D0310): same parts, same
                # arguments. The two rows share one repo, so a download or a delete names its row (``routes.images``).
                "id": "leejet/flux-3-image-klein-GGUF-q4k",
                "licence": licences.FLUX_KOMMUNITY,
                "familyId": "flux-3",
                "name": "FLUX 3 Image Klein · sd.cpp Q4_K",
                "provider": "Black Forest Labs · sd.cpp",
                "repo": "leejet/flux-3-image-klein-GGUF",
                "engine": "sdcpp",
                "ggufRepo": "leejet/flux-3-image-klein-GGUF",
                "ggufFile": "flux3-image-klein-Q4_K.gguf",
                "sdcppAux": {
                    "--vae": {"repo": "black-forest-labs/flux-3-image-klein", "file": "ae.safetensors"},
                    "--llm": {"repo": "Qwen/Qwen3-VL-4B-Instruct-GGUF", "file": "Qwen3VL-4B-Instruct-Q4_K_M.gguf"},
                },
                "sdcppArgs": ["--sampling-method", "euler", "--fa"],
                "link": "https://huggingface.co/leejet/flux-3-image-klein-GGUF",
                "runtime": "stable-diffusion.cpp (subprocess)",
                "styleTags": ["photoreal", "general", "gguf", "cross-platform"],
                "taskSupport": ["txt2img", "img2img"],
                "sizeGb": 3.5,
                "loadMemoryGb": 3.9,
                # Apple Silicon, 2026-12-23, the build the app installs: the text encoder, the model and the VAE have their
                # turn, 2.3, 3.9 and 7.1 GB (7.0 GB of it the VAE's working buffer at 1024 px, which the process figure of
                # macOS leaves out). With a budget of 10 GB it runs the same, and at 1536 px it decodes in tiles.
                "runtimeFootprintMpsGb": 7.1,
                # A card and a processor, worked out: the 8-bit row's 11.5 GB less the difference of the two files (6.15 and
                # 3.51 GB). Everything else in memory is the same.
                "runtimeFootprintGb": 8.9,
                "footprintBasis": "estimated",
                # Steps and guidance as the 8-bit row.
                "defaultSteps": 8,
                "cfgOverride": 1.0,
                "authorSteps": 16,
                "recommendedResolution": "1024x1024",
                "note": (
                    "The distilled FLUX 3 Klein as a 4-bit GGUF through stable-diffusion.cpp, the smallest build of it "
                    "here: text to image, or from up to 4 reference pictures (each adds time and memory). Fine detail "
                    "is a little weaker than in the 8-bit build. The first run also fetches the "
                    "Qwen3-VL-4B text encoder (2.5 GB) and the VAE (0.3 GB) from the gated BFL repo. Gated: accept the "
                    "FLUX Kommunity licence on Hugging Face first (free for non-commercial use; commercial use of "
                    "outputs only below US$5M annual revenue)."
                ),
                # Apple Silicon, 2026-12-23, with other programs on the GPU, so a quiet computer is quicker: 1024 px 8 steps
                # 61 to 69 s through the app (142 with a reference picture), and by the program alone 768 px 60, 1024 px 83,
                # 16 steps 138, 1536 px 201. Fit within 7 %. The card's figure is the 8-bit row's: same work, a smaller file.
                "estimatedGenerationSeconds": 63.0,
                "estimatedGenerationSecondsCuda": 5.5,
                "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 8, "fixed": 0.34, "quad": 2818},
                "releaseDate": "2026-10",
            },
        ],
    },
]

LATEST_IMAGE_TRACKED_SEEDS: list[dict[str, Any]] = [
    {
        "repo": "baidu/ERNIE-Image",
        "name": "ERNIE-Image",
        "provider": "Baidu",
        "styleTags": ["general", "detailed"],
        "taskSupport": ["txt2img"],
        "sizeGb": 29.43,
        "runtimeFootprintGb": 32.0,
        "runtimeFootprintMpsGb": 32.0,
        "runtimeFootprintCpuGb": 67.7,
        "coreWeightsGb": 29.43,
        "repoSizeGb": 29.47,
        "recommendedResolution": "1024x1024",
        "note": "Tracked current text-to-image DiT release from Baidu.",
        "gated": False,
        "licence": licences.APACHE_2_0,
        "pipelineTag": "text-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2026-04",
    },
    {
        "repo": "baidu/ERNIE-Image-Turbo",
        "name": "ERNIE-Image-Turbo",
        "provider": "Baidu",
        "styleTags": ["general", "fast"],
        "taskSupport": ["txt2img"],
        "sizeGb": 29.43,
        "runtimeFootprintGb": 32.0,
        "runtimeFootprintMpsGb": 32.0,
        "runtimeFootprintCpuGb": 67.7,
        "coreWeightsGb": 29.43,
        "repoSizeGb": 29.47,
        "recommendedResolution": "1024x1024",
        "note": "Tracked faster ERNIE-Image lane for current local image generation discovery.",
        "gated": False,
        "licence": licences.APACHE_2_0,
        "pipelineTag": "text-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2026-04",
    },
    {
        "repo": "NucleusAI/Nucleus-Image",
        "name": "Nucleus-Image",
        "provider": "NucleusAI",
        "styleTags": ["general", "detailed"],
        "taskSupport": ["txt2img"],
        "sizeGb": 48.09,
        "runtimeFootprintGb": 51.0,
        "runtimeFootprintMpsGb": 55.0,
        "runtimeFootprintCpuGb": 107.8,
        "coreWeightsGb": 48.09,
        "repoSizeGb": 48.11,
        "recommendedResolution": "1024x1024",
        "note": "Tracked current diffusers-compatible text-to-image release.",
        "gated": False,
        "licence": licences.APACHE_2_0,
        "pipelineTag": "text-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2026-04",
    },
    {
        "repo": "black-forest-labs/FLUX.2-dev",
        "name": "FLUX.2 Dev",
        "provider": "Black Forest Labs",
        "styleTags": ["general", "detailed", "flux"],
        "taskSupport": ["txt2img"],
        "sizeGb": 112.8,  # diffusers folders only; see the curated FLUX.2 Dev row
        "runtimeFootprintGb": 146.6,
        "runtimeFootprintMpsGb": 146.6,
        "runtimeFootprintCpuGb": 230.1,
        "recommendedResolution": "1024x1024",
        "note": "Tracked FLUX.2 generation-and-editing release.",
        "gated": True,
        "licence": licences.FLUX_2_NC,
        "pipelineTag": "image-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2026-02",
    },
    {
        "repo": "black-forest-labs/FLUX.2-klein-9B",
        "name": "FLUX.2 Klein 9B",
        "provider": "Black Forest Labs",
        "styleTags": ["general", "flux", "fast"],
        "taskSupport": ["txt2img"],
        "sizeGb": 49.23,
        "runtimeFootprintGb": 49.0,
        "runtimeFootprintMpsGb": 55.0,
        "runtimeFootprintCpuGb": 73.9,
        "coreWeightsGb": 49.23,
        "repoSizeGb": 49.26,
        "recommendedResolution": "1024x1024",
        "note": "Tracked smaller FLUX.2 lane.",
        "gated": False,
        "licence": licences.with_url(licences.FLUX_2_NC, "https://huggingface.co/black-forest-labs/FLUX.2-klein-9B"),
        "pipelineTag": "image-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2026-02",
    },
    {
        # Apache 2.0 4B FLUX.2 — fixed 4-step inference, ~13 GB VRAM.
        # Smallest FLUX.2 lane; first one suitable for catalog ship without
        # gating. Pipeline class is ``Flux2KleinPipeline`` (new in diffusers
        # 0.38+); existing PIPELINE_REGISTRY routing for FLUX.2 family
        # covers the dispatch.
        "repo": "black-forest-labs/FLUX.2-klein-4B",
        "name": "FLUX.2 Klein 4B",
        "provider": "Black Forest Labs",
        "styleTags": ["general", "flux", "fast", "small"],
        "taskSupport": ["txt2img"],
        "sizeGb": 14.5,
        "runtimeFootprintGb": 20.8,
        "runtimeFootprintMpsGb": 20.8,
        "runtimeFootprintCpuGb": 36.5,
        "coreWeightsGb": 14.5,
        "repoSizeGb": 14.6,
        "recommendedResolution": "1024x1024",
        "note": (
            "Smaller and shippable cousin of the 9B Klein variant."
        ),
        "gated": False,
        "licence": licences.APACHE_2_0,
        "pipelineTag": "text-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2026-01",
    },
    {
        "repo": "fal/FLUX.2-dev-Turbo",
        "name": "FLUX.2 Dev · Turbo",
        "provider": "Black Forest Labs · fal",
        "styleTags": ["general", "fast", "flux"],
        "taskSupport": ["txt2img"],
        "sizeGb": 49.5,
        "runtimeFootprintGb": 146.6,
        "runtimeFootprintMpsGb": 146.6,
        "runtimeFootprintCpuGb": 230.1,
        "loadMemoryGb": 113.0,  # it runs on all of FLUX.2 Dev
        "coreWeightsGb": 49.5,
        "repoSizeGb": 49.6,
        "recommendedResolution": "1024x1024",
        "note": (
            "fal's Turbo distillation of FLUX.2 Dev — 8-step Turbo Alpha "
            "matches the base 25-step quality."
        ),
        "gated": False,
        "licence": licences.with_url(licences.FLUX_2_NC, "https://huggingface.co/fal/FLUX.2-dev-Turbo"),
        "pipelineTag": "text-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2025-12",
    },
    {
        "repo": "Tongyi-MAI/Z-Image-Turbo",
        "name": "Z-Image-Turbo",
        "provider": "Tongyi-MAI",
        "styleTags": ["general", "fast"],
        "taskSupport": ["txt2img"],
        "sizeGb": 30.58,
        "runtimeFootprintGb": 23.0,
        "runtimeFootprintMpsGb": 23.0,
        "runtimeFootprintCpuGb": 45.5,
        "coreWeightsGb": 30.58,
        "repoSizeGb": 30.64,
        "recommendedResolution": "1024x1024",
        "note": "Tracked current Z-Image turbo text-to-image release.",
        "gated": False,
        "licence": licences.APACHE_2_0,
        "pipelineTag": "text-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2026-01",
    },
    {
        "repo": "Tongyi-MAI/Z-Image",
        "name": "Z-Image",
        "provider": "Tongyi-MAI",
        "styleTags": ["general", "detailed"],
        "taskSupport": ["txt2img"],
        "sizeGb": 19.11,
        "runtimeFootprintGb": 22.0,
        "runtimeFootprintMpsGb": 24.0,
        "runtimeFootprintCpuGb": 45.6,
        "coreWeightsGb": 19.11,
        "repoSizeGb": 19.14,
        "recommendedResolution": "1024x1024",
        "note": "Tracked current Z-Image text-to-image release.",
        "gated": False,
        "licence": licences.APACHE_2_0,
        "pipelineTag": "text-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2026-01",
    },
    {
        "repo": "Qwen/Qwen-Image-Edit-2511",
        "name": "Qwen-Image-Edit-2511",
        "provider": "Qwen",
        "styleTags": ["edit", "qwenimage", "general"],
        "taskSupport": ["img2img"],
        "sizeGb": 57.7,
        "runtimeFootprintGb": 74.1,
        "runtimeFootprintMpsGb": 119.9,
        "runtimeFootprintCpuGb": 119.9,
        "recommendedResolution": "1024x1024",
        "note": "Tracked newer Qwen image editing release with improved consistency.",
        "gated": False,
        "licence": licences.APACHE_2_0,
        "pipelineTag": "image-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2025-12",
    },
    {
        "repo": "Qwen/Qwen-Image",
        "name": "Qwen-Image",
        "provider": "Qwen",
        "styleTags": ["general", "detailed", "qwenimage"],
        "taskSupport": ["txt2img"],
        "sizeGb": 57.7,
        "runtimeFootprintGb": 74.1,
        "runtimeFootprintMpsGb": 119.9,
        "runtimeFootprintCpuGb": 119.9,
        "recommendedResolution": "1024x1024",
        "note": "Tracked diffusers-native Qwen image generation family.",
        "gated": False,
        "licence": licences.APACHE_2_0,
        "pipelineTag": "text-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2025-08",
    },
    {
        # Dec 2025 refresh of Qwen-Image. Same QwenImagePipeline architecture
        # (9-shard transformer, Qwen2.5-VL text encoder) and Apache 2.0
        # license as the base Qwen-Image entry above; weights tuned for
        # stronger prompt adherence on multi-element scenes and CJK glyph
        # rendering. Uses Qwen's YYMM dated-release convention (cf.
        # Qwen-Image-Edit-2511 / -2509).
        "repo": "Qwen/Qwen-Image-2512",
        "name": "Qwen-Image (Dec 2025)",
        "provider": "Qwen",
        "styleTags": ["general", "detailed", "qwenimage", "refreshed"],
        "taskSupport": ["txt2img"],
        "sizeGb": 57.7,
        "runtimeFootprintGb": 74.1,
        "runtimeFootprintMpsGb": 119.9,
        "runtimeFootprintCpuGb": 119.9,
        "recommendedResolution": "1024x1024",
        "note": (
            "December 2025 Qwen-Image refresh with stronger prompt "
            "adherence and improved CJK rendering. Apache 2.0; same "
            "QwenImagePipeline as base Qwen-Image."
        ),
        "gated": False,
        "licence": licences.APACHE_2_0,
        "pipelineTag": "text-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2025-12",
    },
    {
        "repo": "Qwen/Qwen-Image-Edit",
        "name": "Qwen-Image-Edit",
        "provider": "Qwen",
        "styleTags": ["edit", "qwenimage", "general"],
        "taskSupport": ["img2img"],
        "sizeGb": 57.7,
        "runtimeFootprintGb": 74.1,
        "runtimeFootprintMpsGb": 119.9,
        "runtimeFootprintCpuGb": 119.9,
        "recommendedResolution": "1024x1024",
        "note": "Tracked Qwen edit lane so Image Discover can surface newer editing-capable models too.",
        "gated": False,
        "licence": licences.APACHE_2_0,
        "pipelineTag": "image-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2025-08",
    },
    {
        "repo": "HiDream-ai/HiDream-I1-Full",
        "name": "HiDream-I1 Full",
        "provider": "HiDream AI",
        "styleTags": ["hidream", "detailed", "quality"],
        "taskSupport": ["txt2img"],
        "sizeGb": 47.2,
        "runtimeFootprintGb": 58.0,
        "runtimeFootprintMpsGb": 62.0,
        "runtimeFootprintCpuGb": 95.6,
        "recommendedResolution": "1024x1024",
        "note": "Tracked larger open-image generation lane from the HiDream family.",
        "gated": False,
        "licence": {**licences.MIT, "note": "Its pipeline also loads meta-llama/Meta-Llama-3.1-8B-Instruct (Llama 3.1 Community License, gated) and google/t5-v1_1-xxl; the model card asks you to follow their terms."},
        "pipelineTag": "text-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2025-04",
    },
    {
        "repo": "zai-org/GLM-Image",
        "name": "GLM-Image",
        "provider": "Z.ai",
        "styleTags": ["general", "edit", "detailed"],
        "taskSupport": ["txt2img"],
        "sizeGb": 35.8,
        "runtimeFootprintGb": 40.0,
        "runtimeFootprintMpsGb": 45.0,
        "runtimeFootprintCpuGb": 75.2,
        "recommendedResolution": "1024x1024",
        "note": "Tracked unified generation-and-editing lane from the GLM image family.",
        "gated": False,
        "licence": {**licences.MIT, "note": "It includes tokenizer and ViT weights from X-Omni: check the model card for their terms."},
        "pipelineTag": "text-to-image",
        "updatedLabel": "Tracked latest",
    },
    {
        "repo": "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
        "name": "Sana Sprint 0.6B",
        "provider": "Efficient-Large-Model",
        "styleTags": ["sana", "fast", "small"],
        "taskSupport": ["txt2img"],
        "sizeGb": 7.7,
        "runtimeFootprintGb": 9.0,
        "runtimeFootprintMpsGb": 10.0,
        "runtimeFootprintCpuGb": 18.6,
        "recommendedResolution": "1024x1024",
        "note": "Tracked smaller Sana Sprint lane for faster local image generation.",
        "gated": False,
        "licence": {**licences.APACHE_2_0, "note": "The model card points to the Gemma Terms of Use and Gemma Prohibited Use Policy for its Gemma-2-2B-IT text encoder."},
        "pipelineTag": "text-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2025-03",
    },
    {
        "repo": "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers",
        "name": "Sana Sprint 1.6B",
        "provider": "Efficient-Large-Model",
        "styleTags": ["sana", "fast", "detailed"],
        "taskSupport": ["txt2img"],
        "sizeGb": 9.74,
        "runtimeFootprintGb": 11.0,
        "runtimeFootprintMpsGb": 12.0,
        "runtimeFootprintCpuGb": 22.7,
        "recommendedResolution": "1024x1024",
        "note": "Tracked larger Sana Sprint lane with a better quality-to-speed balance.",
        "gated": False,
        "licence": {**licences.APACHE_2_0, "note": "The model card points to the Gemma Terms of Use and Gemma Prohibited Use Policy for its Gemma-2-2B-IT text encoder."},
        "pipelineTag": "text-to-image",
        "updatedLabel": "Tracked latest",
        "releaseDate": "2025-03",
    },
]


from backend_service.catalog.image_ideogram import IDEOGRAM_FAMILY  # noqa: E402

IMAGE_MODEL_FAMILIES.append(IDEOGRAM_FAMILY)

# D-76: territory-limited, hidden until the user confirms a licence statement (licence_gate, D0099).
from backend_service.catalog.image_minimax_h3 import MINIMAX_H3_IMAGE_FAMILY  # noqa: E402

IMAGE_MODEL_FAMILIES.append(MINIMAX_H3_IMAGE_FAMILY)


# Per-model size limits (maxSide / maxPixels / nativeSide) for every variant and tracked seed.
# The table and its sources live in size_limits.py.
from backend_service.catalog.size_limits import apply_image_size_limits  # noqa: E402

apply_image_size_limits(IMAGE_MODEL_FAMILIES, LATEST_IMAGE_TRACKED_SEEDS)
