from __future__ import annotations

from typing import Any
from backend_service.catalog import licences


MODEL_FAMILIES: list[dict[str, Any]] = [
    {
        # Merged family: every shipping Gemma 4 size in one entry — E2B / E4B /
        # 12B / 26B-A4B / 31B. All sizes are natively multimodal
        # (Gemma4ForConditionalGeneration + vision_config). GGUF variants carry a
        # baked-in mmproj; llama_cpp_engine wires --mmproj automatically (FU-072).
        "id": "gemma-4",
        "name": "Gemma 4",
        "provider": "Google",
        "headline": "Google's multimodal open family — edge-optimised E2B through capable 31B.",
        "summary": "Gemma 4 spans E2B (2B, 128K) to 31B (256K), all natively multimodal. Compact edge variants, an efficient 26B-A4B, and a full 31B.",
        "description": (
            "Gemma 4 is Google's multimodal open-weight family (Gemma4ForConditionalGeneration) — "
            "every size accepts image + text inputs natively. The Embedded 2B (E2B) targets on-device "
            "and mobile with 128K context; E4B / 12B / 26B-A4B / 31B step up to 256K context for "
            "desktop and workstation use. Apache-2.0. Google publishes official QAT Q4_0 GGUFs; "
            "mlx-community and unsloth publish 4/5/8-bit quants."
        ),
        "updatedLabel": "Released Apr 2026",
        "popularityLabel": "Google official",
        "likesLabel": "Google official",
        "badges": ["Staff pick", "Vision", "Multimodal", "Long context"],
        "capabilities": ["reasoning", "vision", "coding", "agents", "tool-use", "multilingual"],
        "defaultVariantId": "mlx-community/gemma-4-26b-a4b-it-5bit",
        "variants": [
            {
                "id": "google/gemma-4-E2B-it-qat-q4_0-gguf",
                "licence": licences.GEMMA_4,
                "name": "Gemma 4 E2B Official QAT GGUF",
                "repo": "google/gemma-4-E2B-it-qat-q4_0-gguf",
                "link": "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf",
                "paramsB": 2.0,
                "sizeGb": 4.3,
                "format": "GGUF",
                "quantization": "Q4_0 (QAT)",
                "capabilities": ["vision", "reasoning", "coding"],
                "note": "Embedded 2B — edge/mobile optimised. QAT Q4_0 is a 4.3 GB download with its vision part; runs on CPU or any GPU. 128K context.",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-06",
            },
            {
                "id": "google/gemma-4-E2B-it",
                "licence": licences.GEMMA_4,
                "name": "Gemma 4 E2B (BF16)",
                "repo": "google/gemma-4-E2B-it",
                "link": "https://huggingface.co/google/gemma-4-E2B-it",
                "paramsB": 2.0,
                "sizeGb": 10.3,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["vision", "reasoning", "coding"],
                "note": "Official BF16 Embedded 2B — convert to GGUF/MLX. Small enough to run on any modern GPU. 128K context.",
                "contextWindow": "128K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
            {
                "id": "google/gemma-4-E4B-it",
                "licence": licences.GEMMA_4,
                "name": "Gemma 4 E4B Instruct",
                "repo": "google/gemma-4-E4B-it",
                "link": "https://huggingface.co/google/gemma-4-E4B-it",
                "paramsB": 4.5,
                "sizeGb": 16.0,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["vision", "reasoning", "coding"],
                "note": "Compact Gemma 4 variant for laptops and small desktops.",
                "contextWindow": "256K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
            {
                "id": "google/gemma-4-12B-it",
                "licence": licences.GEMMA_4,
                "name": "Gemma 4 12B Instruct",
                "repo": "google/gemma-4-12B-it",
                "link": "https://huggingface.co/google/gemma-4-12B-it",
                "paramsB": 12.0,
                "sizeGb": 23.9,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["vision", "reasoning", "coding"],
                "note": "Higher quality Gemma 4 option for larger local rigs.",
                "contextWindow": "256K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-06",
            },
            {
                "id": "mlx-community/gemma-4-26b-a4b-it-4bit",
                "licence": licences.GEMMA_4,
                "name": "Gemma 4 26B A4B MLX 4-bit",
                "repo": "mlx-community/gemma-4-26b-a4b-it-4bit",
                "link": "https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit",
                "paramsB": 26.0,
                "sizeGb": 15.5,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["vision", "reasoning", "coding", "agents", "tool-use"],
                "note": (
                    "4-bit community MLX conversion — the checkpoint TensorFold is tested with. Runs on "
                    "standard MLX; with TensorFold installed, ticking speculative decoding in the launch "
                    "settings gives exact drafts with the optional z-lab DFlash draft model. Size is approximate."
                ),
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
            {
                "id": "mlx-community/gemma-4-26b-a4b-it-5bit",
                "licence": licences.GEMMA_4,
                "name": "Gemma 4 26B A4B MLX 5-bit",
                "repo": "mlx-community/gemma-4-26b-a4b-it-5bit",
                "link": "https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-5bit",
                "paramsB": 26.0,
                "sizeGb": 18.5,
                "format": "MLX",
                "quantization": "5-bit",
                "capabilities": ["vision", "reasoning", "coding", "agents", "tool-use"],
                "note": "Community MLX conversion with a bundled chat template — ready-to-run desktop chat, no conversion step. A4B active design keeps it fast.",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
            {
                "id": "google/gemma-4-26B-A4B-it",
                "licence": licences.GEMMA_4,
                "name": "Gemma 4 26B A4B Instruct",
                "repo": "google/gemma-4-26B-A4B-it",
                "link": "https://huggingface.co/google/gemma-4-26B-A4B-it",
                "paramsB": 26.0,
                "sizeGb": 51.6,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["vision", "reasoning", "coding", "agents", "tool-use"],
                "note": "Large multimodal Gemma 4 variant for workstation-class setups.",
                "contextWindow": "256K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
            {
                "id": "google/gemma-4-31B-it-qat-q4_0-gguf",
                "licence": licences.GEMMA_4,
                "name": "Gemma 4 31B Official QAT GGUF",
                "repo": "google/gemma-4-31B-it-qat-q4_0-gguf",
                "link": "https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf",
                "paramsB": 31.0,
                "sizeGb": 17.7,
                "format": "GGUF",
                "quantization": "Q4_0 (QAT)",
                "capabilities": ["vision", "reasoning", "coding", "agents", "tool-use"],
                "note": (
                    (
                        "Google's official QAT (Quantization-Aware Training) Q4_0 — higher fidelity than post-hoc Q4 at the "
                        "same size (17.7 GB plus a 1.2 GB mmproj). 19.3 GB of VRAM at 8,192 context."
                    )
                ),
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-06",
            },
            {
                "id": "unsloth/gemma-4-31B-it-GGUF",
                "licence": licences.GEMMA_4,
                "name": "Gemma 4 31B GGUF (Q4_K_M)",
                "repo": "unsloth/gemma-4-31B-it-GGUF",
                "link": "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF",
                "paramsB": 31.0,
                "sizeGb": 19.0,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "gemma-4-31B-it-Q4_K_M.gguf",
                "capabilities": ["vision", "reasoning", "coding", "agents", "tool-use"],
                "note": "Q4_K_M GGUF with mmproj shard for vision. Runs on 24 GB VRAM or Apple Silicon.",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-04",
            },
            {
                "id": "google/gemma-4-12B-it-qat-q4_0-gguf",
                "licence": licences.GEMMA_4,
                "name": "Gemma 4 12B Official QAT GGUF",
                "repo": "google/gemma-4-12B-it-qat-q4_0-gguf",
                "link": "https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf",
                "paramsB": 12.0,
                "sizeGb": 7.0,
                "format": "GGUF",
                "quantization": "Q4_0 (QAT)",
                # FU-456: RTX 4090, b12441, 8,192 context, f16 KV, no drafter (rtx4090-progress "Live numbers").
                "measuredGpuGb": 8.1,
                "measuredGpuTokS": 92.8,
                "capabilities": ["vision", "reasoning", "coding", "agents", "tool-use"],
                "note": "Google's QAT Q4_0 (7 GB, mmproj for vision beside it): fits a 12 GB card with room for context.",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-06",
            },
            {
                "id": "google/gemma-4-26B-A4B-it-qat-q4_0-gguf",
                "licence": licences.GEMMA_4,
                "name": "Gemma 4 26B A4B Official QAT GGUF",
                "repo": "google/gemma-4-26B-A4B-it-qat-q4_0-gguf",
                "link": "https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf",
                "paramsB": 26.0,
                "sizeGb": 14.4,
                "format": "GGUF",
                "quantization": "Q4_0 (QAT)",
                "ggufFile": "gemma-4-26B_q4_0-it.gguf",
                "measuredGpuGb": 16.1,  # FU-456: RTX 4090, 8,192 context, f16 KV, no drafter
                "measuredGpuTokS": 160.3,
                "capabilities": ["vision", "reasoning", "coding", "agents", "tool-use"],
                "note": (
                    "Google's QAT Q4_0 of the 26B-A4B mixture-of-experts model: 14.4 GB, so it sits on a 24 GB card with "
                    "room for long context; only 4B parameters are active per token."
                ),
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-06",
            },
            {
                "id": "unsloth/gemma-4-26B-A4B-it-GGUF",
                "licence": licences.GEMMA_4,
                "name": "Gemma 4 26B A4B GGUF (Q8_0)",
                "repo": "unsloth/gemma-4-26B-A4B-it-GGUF",
                "link": "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF",
                "paramsB": 26.0,
                "sizeGb": 26.9,
                "format": "GGUF",
                "quantization": "Q8_0",
                "ggufFile": "gemma-4-26B-A4B-it-Q8_0.gguf",
                "capabilities": ["vision", "reasoning", "coding", "agents", "tool-use"],
                "note": "Near-lossless Q8_0 of the 26B-A4B mixture-of-experts model for 32 GB or larger cards (untested here: it does not fit 24 GB). The vision projectors add about 4.7 GB to the download. On 24 GB pick the official QAT Q4_0 row.",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-04",
            },
            {
                "id": "mlx-community/gemma-4-31b-8bit",
                "licence": licences.GEMMA_4,
                "name": "Gemma 4 31B MLX 8-bit",
                "repo": "mlx-community/gemma-4-31b-8bit",
                "link": "https://huggingface.co/mlx-community/gemma-4-31b-8bit",
                "paramsB": 31.0,
                "sizeGb": 32.0,
                "format": "MLX",
                "quantization": "8-bit",
                "capabilities": ["vision", "reasoning", "coding", "agents", "tool-use"],
                "note": "8-bit MLX quant — best fidelity desktop path. Needs ~34 GB unified memory.",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
            {
                "id": "google/gemma-4-31B-it",
                "licence": licences.GEMMA_4,
                "name": "Gemma 4 31B (BF16)",
                "repo": "google/gemma-4-31B-it",
                "link": "https://huggingface.co/google/gemma-4-31B-it",
                "paramsB": 31.0,
                "sizeGb": 62.5,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["vision", "reasoning", "coding", "agents", "tool-use"],
                "note": "Official BF16 weights — convert to MLX/GGUF locally or run on an 80 GB+ GPU.",
                "contextWindow": "256K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
        ],
        "readme": [
            "Gemma 4 is Google's multimodal open-weight family — all sizes accept image + text inputs.",
            "E2B (Embedded 2B, 128K context) targets edge and mobile; the QAT Q4_0 GGUF is ~1.5 GB.",
            "E4B / 12B / 26B-A4B / 31B step up to 256K context. The mlx-community 26B-A4B 5-bit (~18.5 GB) is the recommended ready-to-run desktop default; the 31B 8-bit MLX (~32 GB) is the highest-fidelity path.",
            "Google ships official QAT GGUFs — quantization-aware training gives better quality than post-hoc quant at the same file size.",
        ],
    },
    {
        # ggml-org repacked the GGUFs on 2026-12-05 (Q4_K_M in three shards, 32.9 GB; mtp- sidecars in BF16, Q8_0 and
        # Q4_0); the measurements below are from the 2026-12-04 single-file upload and its sidecar, not re-run.
        # Qwen4-35B-A3B (qwen4_moe), released 2026-12-04. Sizes read from the Hub the same day: the GGUF pack is
        # 56B on disk (35B main + about 20B per-layer n-gram embedding table, which llama.cpp keeps in system RAM,
        # + 2B MTP), so Q4_K_M is 33.5 GB although only 3B parameters are active. llama.cpp reads it from b12969
        # (commit 74e7f4465, #33626); the older pins cannot. Run 2026-12-04 on the RTX 4090 (b12969 CUDA, 8K context, f16
        # KV, the app's routes): loads in 22 s, 22.3 GB of VRAM above the 1.1 GB idle, 95 to 134 tok/s (about 132 warm),
        # about 154 with the mtp- sidecar at the default draft length (+17 %); a Fibonacci prompt answered correctly. The catalogue allows one pinned file per repo, so the pack's Q6_K (47.5 GB) and Q8_0 (55.3 GB) are not listed. The FP8 repo (56 GB) and the mlx-community 4-bit text pack (29.1 GB) are left out until
        # they have been run: mlx-lm language-model support is still on its way to the official repository.
        "id": "qwen-4",
        "name": "Qwen 4",
        "provider": "Qwen",
        "headline": "Qwen4-35B-A3B: 3B active parameters, 1M-token context, image and video input.",
        "summary": "Dec 2026 sparse model on a Gated DeltaNet + sparse-attention hybrid: 256 experts (8 routed + 1 shared), a per-layer n-gram embedding table and an MTP head. Apache 2.0.",
        "description": (
            "Qwen4-35B-A3B has about 35B main parameters with about 3B active per token, plus a roughly 20B per-layer "
            "n-gram embedding table (56B on disk in all). It takes text, image and video input and has a native 1M-token "
            "context. Thinking is on by default and can be set to xhigh, high, low or off. Apache 2.0. The GGUF pack "
            "needs llama.cpp b12969 or newer and carries an MTP sidecar for speculative decoding."
        ),
        "updatedLabel": "Released Dec 2026",
        "popularityLabel": "Featured family",
        "likesLabel": "Qwen official",
        "badges": ["Reasoning", "Coding", "Agents", "Vision", "Long context"],
        "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
        "defaultVariantId": "ggml-org/Qwen4-35B-A3B-GGUF",
        "variants": [
            {
                "id": "ggml-org/Qwen4-35B-A3B-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Qwen4 35B A3B GGUF (ggml-org Q4_K_M)",
                "repo": "ggml-org/Qwen4-35B-A3B-GGUF",
                "link": "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF",
                "paramsB": 57.0,
                "activeParamsB": 3.8,
                "sizeGb": 32.9,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
                # The 7 Dec 2026 commit replaced the mtp- sidecars (the model and mmproj files are unchanged since
                # 4 Dec); a download of the head from before then has the old sidecar.
                "revision": "a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11",
                "measuredGpuGb": 22.3,  # VRAM above idle on the RTX 4090, 8,192 context, f16 KV, no drafter
                "measuredGpuTokS": 132.0,
                # The n-gram table, which stays in system RAM: other quants of the same model are judged without it.
                "hostEmbeddingGb": 13.1,
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    (
                        "ggml-org canonical Q4_K_M (32.9 GB in three parts) + one mmproj for vision, with the repo's mtp- "
                        "sidecar (Q4_0, 1.1 GB) for Speculative decoding. The per-layer n-gram table stays in system RAM, so "
                        "it runs on a 24 GB card with about 22 GB of VRAM. Needs llama.cpp b12969 or newer."
                    )
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "llama.cpp",
                # Released 2026-12-04. Without a date the row sorted last under "newest released first" (Chat
                # Models' default order), below every dated row.
                "releaseDate": "2026-12",
            },
            {
                "id": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Qwen4 35B A3B GGUF (GSQ-RCO IQ3_XXS)",
                "repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                "link": "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                "paramsB": 57.0,
                "activeParamsB": 3.8,
                "sizeGb": 37.3,
                # The last part of every size in this repo is the same n-gram table, stored once in ``ngram/``.
                "ggufTable": "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
                "hostEmbeddingGb": 22.8,
                "format": "GGUF",
                "quantization": "IQ3_XXS",
                "ggufFile": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                "measuredGpuGb": 14.3,  # RTX 4090, native Linux, b13171, 8,192 context, f16 KV; the table stays in system RAM
                "measuredGpuTokS": 152.0,
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    "ISTA's mixed-precision build, where each tensor has its own precision: 15.5 GB of model, of which about 14 GB is on "
                    "the card, and a 21.8 GB n-gram table (Q8_0) that stays on the disk and is read as needed. Its authors measured it "
                    "level with the full-precision model on five benchmarks. Leaves room for a long context on a 24 GB card and suits a "
                    "16 GB one. The MTP head for Speculative decoding is inside the file (152 to about 216 tokens/s on a 24 GB card). Needs llama.cpp b13099 or newer."
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-12",
            },
            {
                "id": "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
                "licence": licences.APACHE_2_0,
                "name": "Qwen4 35B A3B MLX 4-bit (MTPLX, 36 GB Macs)",
                "repo": "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
                "link": "https://huggingface.co/Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed",
                "paramsB": 57.0,
                "activeParamsB": 3.8,
                "sizeGb": 35.7,
                "estimatedMemoryGb": 26.0,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    "Runs only on MTPLX 3, which drafts with the model's own MTP head. About 24 GiB in memory; the n-gram table is read "
                    "from the SSD. For M3 or newer Macs with 36 GB or more; M1 and M2 take the FP16 build."
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-12",
            },
            {
                "id": "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
                "licence": licences.APACHE_2_0,
                "name": "Qwen4 35B A3B MLX 4-bit (MTPLX, 48 GB Macs)",
                "repo": "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
                "link": "https://huggingface.co/Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
                "paramsB": 57.0,
                "activeParamsB": 3.8,
                "sizeGb": 38.3,
                "estimatedMemoryGb": 29.0,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    "Runs only on MTPLX 3. Keeps the sensitive tensors at a higher precision than the 36 GB build: about 26 GiB in memory, "
                    "for M3 or newer Macs with 48 GB or more."
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-12",
            },
            {
                "id": "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16",
                "licence": licences.APACHE_2_0,
                "name": "Qwen4 35B A3B MLX 4-bit FP16 (MTPLX, M1 and M2)",
                "repo": "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16",
                "link": "https://huggingface.co/Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16",
                "paramsB": 57.0,
                "activeParamsB": 3.8,
                "sizeGb": 35.7,
                "estimatedMemoryGb": 26.0,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    "The maker's FP16 copy of the 36 GB build, for M1 and M2 Macs. Runs only on MTPLX 3."
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-12",
            },
        ],
        "readme": [
            "Qwen4-35B-A3B is a sparse model: about 3B parameters are active per token, but the file is 56B because of a per-layer n-gram embedding table that llama.cpp keeps in system RAM.",
            (
                "Q4_K_M is 33.5 GB on disk but uses about 22 GB of VRAM, because the n-gram table stays in system "
                "RAM."
            ),
            "It takes text, image and video input with a native 1M-token context. Thinking defaults to high; xhigh, low and off are available.",
        ],
    },
    {
        # Qwen3.8-27B's config.json matches Qwen3.6-27B's field for field
        # (only ``transformers_version`` differs — checked 2026-09-28), so
        # every Qwen3.6-27B runtime path applies unchanged. Qwen3.8-Flash-
        # Next (qwen4_exp) needs mlx-vlm >= 0.6.17 or llama.cpp >= b10660 to
        # load, which neither shipped MLX path provides; the only route is the
        # TensorFold engine (inference/tensorfold_engine.py), so its one row
        # below carries backend "tensorfold". The two Vontra rows are the
        # TensorFold-tested checkpoints; their repo names, sizes and memory
        # figures come from TensorFold's checkpoint documentation; repo ids
        # and sizes were verified against the Hub on 2026-10-01. The z-lab drafter is DFlash2-only:
        # the pinned dflash-mlx can't load it (FU-057), so it lives in
        # dflash.DFLASH2_DRAFT_MODEL_MAP for vLLM only; GGUF users get it
        # through the ggml-org pack's dflash- sidecar (FU-089).
        "id": "qwen-3-8",
        "name": "Qwen 3.8",
        "provider": "Qwen",
        "headline": "Drop-in successor to Qwen 3.6 27B — same architecture, newer training.",
        "summary": "Aug 2026 dense 27B on the Qwen 3.5 hybrid architecture: native image/video input, 262K context, MTP head. Apache 2.0.",
        "description": (
            "Qwen3.8-27B is a dense vision-language model on the unchanged Qwen 3.5 hybrid "
            "architecture (Gated DeltaNet + gated attention, Qwen3_5ForConditionalGeneration), "
            "with 262K native context and a built-in MTP head. Apache 2.0. Runs on every path "
            "that runs Qwen3.6-27B."
        ),
        "updatedLabel": "Released Aug 2026",
        "popularityLabel": "Featured family",
        "likesLabel": "Qwen official",
        "badges": ["Reasoning", "Coding", "Agents", "Vision", "Long context"],
        "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
        "defaultVariantId": "mlx-community/Qwen3.8-27B-4bit",
        "variants": [
            {
                "id": "mlx-community/Qwen3.8-27B-4bit",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.8 27B MLX 4-bit",
                "repo": "mlx-community/Qwen3.8-27B-4bit",
                "link": "https://huggingface.co/mlx-community/Qwen3.8-27B-4bit",
                "paramsB": 27.0,
                "sizeGb": 16.1,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": "Community MLX 4-bit (qwen3_5, stock mlx-lm). Fits a 24-32 GB Mac.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-08",
            },
            {
                "id": "Vontra/Qwen3.8-27B-MLX-4bit",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.8 27B MLX 4-bit (TensorFold)",
                "repo": "Vontra/Qwen3.8-27B-MLX-4bit",
                "link": "https://huggingface.co/Vontra/Qwen3.8-27B-MLX-4bit",
                "paramsB": 27.0,
                "sizeGb": 16.1,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    "TensorFold's Qwen3.8 conversion. Runs on standard MLX like the community 4-bit; "
                    "with TensorFold installed, ticking speculative decoding in the launch settings decodes "
                    "with exact drafts (z-lab DFlash2 draft model) — replies identical to serial decoding. "
                    "This conversion holds no MTP weights, so MTPLX cannot run it."
                ),
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-08",
            },
            {
                "id": "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.8 27B MLX 4-bit (MTPLX)",
                "repo": "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
                "link": "https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
                "paramsB": 27.0,
                "sizeGb": 20.7,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    "Qwen3.8-27B with its MTP head grafted in, for MTPLX (Apple Silicon, MTPLX 3 or newer)."
                ),
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-08",
            },
            {
                "id": "Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP",
                "licence": licences.QWEN_COMMUNITY,
                "name": "Qwen3.8 Flash Next MLX 4-bit (TensorFold)",
                "repo": "Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP",
                "link": "https://huggingface.co/Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP",
                "paramsB": 0.0,
                "sizeGb": 113.2,
                "estimatedMemoryGb": 118.0,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "note": (
                    "Qwen4-architecture preview (Gated DeltaNet, sparse attention, MoE, hashed n-gram "
                    "embeddings) with an MTP head. Runs only on the TensorFold engine, on a Mac with at "
                    "least 128 GB of memory (105.4 GiB of weights; part of them memory-mapped). Install "
                    "TensorFold from the launch settings."
                ),
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "tensorfold",
            },
            {
                "id": "unsloth/Qwen3.8-Flash-Next-GGUF-ud-q4-k-xl",
                "licence": licences.QWEN_COMMUNITY,
                "name": "Qwen3.8 Flash Next GGUF UD-Q4_K_XL",
                "repo": "unsloth/Qwen3.8-Flash-Next-GGUF",
                "link": "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF",
                "paramsB": 0.0,
                "sizeGb": 111.3,
                "estimatedMemoryGb": 118.0,
                "format": "GGUF",
                "quantization": "UD-Q4_K_XL",
                "ggufFile": "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "note": (
                    "Qwen4-architecture preview through llama.cpp (the bundled build reads qwen4exp). "
                    "Needs a Mac or GPU with well over 111 GB of memory. "
                    "Qwen community licence."
                ),
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-08",
            },
            {
                # FU-550: the 2-bit build for a 24 GB card + 64 GB of RAM, with expert offload. Checked on the Hub
                # 2026-11-23 (commit ed59f92): Q2_0 shards 37.6 + 28.8 GB, the second is the per-layer n-gram
                # embedding table, which llama.cpp keeps in system RAM anyway; Q2_0 is a mainline type (b12649's
                # quantizer lists it). activeParamsB from the base config.json: 10 of 512 routed experts
                # (moe_intermediate 640, hidden 2560, 48 layers) = 2.4B, plus the shared expert, attention and
                # head, about 4B. Run 2026-11-23 on the RTX 4090 + 64 GB RAM (b12649 CUDA, 8K, f16 KV, the app's
                # routes): Auto 21.8 GB VRAM above idle, 49.9 tok/s; all 48 layers' experts in RAM 4.2 GB, 31.9 tok/s.
                # No measuredGpuGb on purpose: before download it would replace the "Fits with offload" estimate
                # (GPU + RAM) with a GPU-only figure that is "tight" on 24 GB, whatever the RAM.
                "id": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF-q2-0",
                "licence": licences.QWEN_COMMUNITY,
                "name": "Qwen3.8 Flash Next GGUF Q2_0 (GSQ-RCO)",
                "repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
                "link": "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
                "paramsB": 125.0,
                "activeParamsB": 4.0,
                "sizeGb": 66.4,
                "format": "GGUF",
                "quantization": "Q2_0",
                "measuredGpuTokS": 49.9,  # FU-550: RTX 4090 + 64 GB RAM, Auto expert offload, 8,192 context
                "ggufFile": "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf",
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "note": (
                    (
                        "2-bit build with a precision chosen per tensor (ISTA-DASLab GSQ-RCO, 96 % of the base model's task "
                        "average by the publisher's measurements). On a 24 GB card with 64 GB of RAM it loads with the "
                        "experts of about 21 of 48 layers in system RAM (expert offload); Thinking on and off both work. A "
                        "Mac needs about 76 GB for it (128 GB or more). Inherits the base model's licence."
                    )
                ),
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                # No releaseDate on purpose: an untested row must not become the family's "best fit" on a big
                # Mac, where its 125B paramsB would outrank the measured 27B rows.
            },
            {
                "id": "mlx-community/Qwen3.8-27B-8bit",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.8 27B MLX 8-bit",
                "repo": "mlx-community/Qwen3.8-27B-8bit",
                "link": "https://huggingface.co/mlx-community/Qwen3.8-27B-8bit",
                "paramsB": 27.0,
                "sizeGb": 29.5,
                "format": "MLX",
                "quantization": "8-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": "Near-lossless 8-bit MLX. Needs ~32 GB of unified memory.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-08",
            },
            {
                "id": "lmstudio-community/Qwen3.8-27B-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.8 27B GGUF",
                "repo": "lmstudio-community/Qwen3.8-27B-GGUF",
                "link": "https://huggingface.co/lmstudio-community/Qwen3.8-27B-GGUF",
                "paramsB": 27.0,
                "sizeGb": 16.8,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Qwen3.8-27B-Q4_K_M.gguf",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": "Q4_K_M plus mmproj for vision.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-08",
            },
            {
                "id": "ggml-org/Qwen3.8-27B-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.8 27B GGUF Q8_0 (ggml-org)",
                "repo": "ggml-org/Qwen3.8-27B-GGUF",
                "link": "https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF",
                "paramsB": 27.0,
                "sizeGb": 28.6,
                "format": "GGUF",
                "quantization": "Q8_0",
                "ggufFile": "Qwen3.8-27B-Q8_0.gguf",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    "Canonical ggml-org Q8_0. Its mtp-/dflash- drafter sidecars download with it; turn on Speculative "
                    "decoding to use them (needs a current llama-server, as the app ships). Q8_0 is 26.6 GB, too big for "
                    "a 24 GB card; the same repo's Q4_K_M (18 GB) plus its DFlash 2 sidecar is the better fit there."
                ),
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-08",
            },
            {
                "id": "Qwen/Qwen3.8-27B",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.8 27B (BF16)",
                "repo": "Qwen/Qwen3.8-27B",
                "link": "https://huggingface.co/Qwen/Qwen3.8-27B",
                "paramsB": 27.0,
                "sizeGb": 55.6,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": "Official BF16 weights (Apache 2.0) with MTP tensors. Convert to MLX/GGUF locally.",
                "contextWindow": "262K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-08",
            },
            {
                "id": "Qwen/Qwen3.8-27B-FP8",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.8 27B FP8",
                "repo": "Qwen/Qwen3.8-27B-FP8",
                "link": "https://huggingface.co/Qwen/Qwen3.8-27B-FP8",
                "paramsB": 27.0,
                "sizeGb": 30.9,
                "format": "Transformers",
                "quantization": "FP8",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": "Official FP8 for ~32 GB CUDA GPUs via vLLM.",
                "contextWindow": "262K",
                "launchMode": "convert",
                "backend": "vllm",
                "releaseDate": "2026-08",
            },
        ],
        "readme": [
            "Qwen3.8-27B keeps Qwen3.6-27B's exact architecture, so it runs on the same MLX, llama.cpp and vLLM paths.",
            "Native image and video input, 262K context, and a built-in MTP head.",
            "Qwen3.8-Flash-Next (the Qwen4-architecture preview) runs on the TensorFold engine (MLX) or through llama.cpp GGUF builds; either needs a machine with 96 GB or more.",
        ],
    },
    {
        # PrismML end-to-end low-bit builds (Apache 2.0). Only formats the
        # shipped runtimes load are listed (checked 2026-09-28):
        #   Q1_0 GGUF      -> stock llama.cpp (ran Bonsai-1.7B on b9180)
        #   MLX 2-bit      -> stock mlx-lm; ternary weights stored as affine
        #                     bits=2 (ran Ternary-Bonsai-27B + -4B)
        # Left out: Q2_0-g64 GGUF (needs llama.cpp >= b9994), MLX 1-bit
        # (needs mlx-vlm 1-bit kernels). Bonsai 2's PQ2_0 / PTQ1_0 GGUFs
        # need the PrismML llama.cpp fork (its plain Q2_0 GGUF loads on
        # stock b12441, FU-269), and its MLX pack is model_type
        # prism_hadamard_qwen35 (mlx-vlm >= 0.7.2 only) — but TensorFold
        # serves that MLX pack natively, so it is listed with backend
        # "tensorfold" (the only route; size and memory figures from
        # TensorFold's documentation, not checked against the Hub).
        "id": "bonsai",
        "name": "Bonsai",
        "provider": "PrismML",
        "headline": "End-to-end 1-bit and ternary LLMs — a 27B model in 4-9 GB.",
        "summary": "PrismML's 1-bit (Q1_0) and ternary builds: Qwen3.6-27B-based Bonsai 27B, Qwen3.8-based Bonsai 2 and 2.5, plus Qwen3-based 1.7B / 4B / 8B. Apache 2.0.",
        "description": (
            "Bonsai models are low-bit end to end rather than post-hoc quants: every weight matrix is "
            "1-bit ({-1,+1}, GGUF Q1_0) or ternary ({-1,0,+1}, stored as MLX 2-bit). Bonsai 27B is "
            "derived from Qwen3.6-27B and keeps its hybrid architecture, 262K context and vision "
            "tower; the 1.7B / 4B / 8B builds are Qwen3-based and text-only. Apache 2.0."
        ),
        "updatedLabel": "Updated Nov 2026",
        "popularityLabel": "Trending",
        "likesLabel": "PrismML official",
        "badges": ["On-device", "Reasoning", "Long context", "Apache 2.0"],
        "capabilities": ["reasoning", "coding", "tool-use", "vision"],
        "defaultVariantId": "prism-ml/Ternary-Bonsai-27B-mlx-2bit",
        "variants": [
            {
                "id": "prism-ml/Ternary-Bonsai-27B-mlx-2bit",
                "licence": licences.APACHE_2_0,
                "name": "Ternary Bonsai 27B MLX",
                "repo": "prism-ml/Ternary-Bonsai-27B-mlx-2bit",
                "link": "https://huggingface.co/prism-ml/Ternary-Bonsai-27B-mlx-2bit",
                "paramsB": 27.0,
                "sizeGb": 8.5,
                "format": "MLX",
                "quantization": "2-bit (ternary)",
                "capabilities": ["reasoning", "coding", "tool-use", "vision"],
                "note": "Ternary Qwen3.6-27B as standard MLX 2-bit — stock mlx-lm.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-07",
            },
            {
                "id": "prism-ml/Ternary-Bonsai-2-27B-mlx-2bit",
                "licence": licences.APACHE_2_0,
                "name": "Ternary Bonsai 2 27B MLX (TensorFold)",
                "repo": "prism-ml/Ternary-Bonsai-2-27B-mlx-2bit",
                "link": "https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit",
                "paramsB": 27.0,
                "sizeGb": 8.6,
                "estimatedMemoryGb": 20.0,
                "format": "MLX",
                "quantization": "2-bit (ternary)",
                "capabilities": ["reasoning", "coding", "tool-use"],
                "note": (
                    "Qwen3.8-based ternary pack (rotated 2-bit, model_type prism_hadamard_qwen35) that only the "
                    "TensorFold engine reads; install it from the launch settings. Needs a Mac with at least "
                    "32 GB of memory (about 20 GiB of budget with the z-lab DFlash2 draft model). Size is approximate."
                ),
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "tensorfold",
            },
            {
                "id": "Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed",
                "licence": licences.APACHE_2_0,
                "name": "Ternary Bonsai 2 27B MLX (MTPLX)",
                "repo": "Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed",
                "link": "https://huggingface.co/Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed",
                "paramsB": 27.0,
                "sizeGb": 8.8,
                "format": "MLX",
                "quantization": "2-bit (ternary)",
                "capabilities": ["reasoning", "coding", "tool-use"],
                "note": (
                    "The same rotated 2-bit weights with the MTP head kept, for MTPLX 3 only. 8.8 GB, for Macs with 16 GB or more."
                ),
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-12",
            },
            {
                "id": "lmstudio-community/Bonsai-27B-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Bonsai 27B GGUF (1-bit)",
                "repo": "lmstudio-community/Bonsai-27B-GGUF",
                "link": "https://huggingface.co/lmstudio-community/Bonsai-27B-GGUF",
                "paramsB": 27.0,
                "sizeGb": 3.8,
                "format": "GGUF",
                "quantization": "Q1_0 (1-bit)",
                "ggufFile": "Bonsai-27B-Q1_0.gguf",
                "capabilities": ["reasoning", "coding", "tool-use", "vision"],
                "note": "1-bit Qwen3.6-27B at 3.8 GB (+0.9 GB mmproj for vision). Stock llama.cpp Q1_0.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-07",
            },
            {
                # FU-269: the card says stock llama.cpp reads Q2_0 from b11556; loaded and decoded on b12441 CUDA.
                "id": "prism-ml/Ternary-Bonsai-2-27B-gguf",
                "licence": licences.APACHE_2_0,
                "name": "Ternary Bonsai 2 27B GGUF (Q2_0)",
                "repo": "prism-ml/Ternary-Bonsai-2-27B-gguf",
                "link": "https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf",
                "paramsB": 27.0,
                "sizeGb": 7.6,
                "format": "GGUF",
                "quantization": "Q2_0 (ternary)",
                "ggufFile": "Ternary-Bonsai-2-27B-Q2_0.gguf",
                "measuredGpuGb": 8.2,  # FU-456: RTX 4090, 8,192 context, text only (the note's figures)
                "measuredGpuTokS": 77.0,
                "capabilities": ["reasoning", "coding", "tool-use", "vision"],
                "note": (
                    (
                        "Qwen3.8-based ternary 27B at 7.6 GB (+0.9 GB mmproj for vision), on stock llama.cpp: no fork needed "
                        "for Q2_0. On a 24 GB card it takes 8.2 GB at 8,192 context for text, about 13.8 GB with the vision projector. "
                        "The repo's PQ2_0 and PTQ1_0 files need PrismML's fork and are not offered."
                    )
                ),
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-11",
            },
            {
                # D0150: Q2_0 is the one packing upstream llama.cpp reads. The card warns that builds before b11556
                # load it silently and answer with garbage; the pin (b12858) is newer. The PTQ1_0 / PQ2_0 files need
                # PrismML's fork and are not offered, and the ``-mtp`` files are separate full models, not sidecars.
                "id": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Ternary Bonsai 2.5 27B GGUF (Q2_0)",
                "repo": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
                "link": "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
                "paramsB": 27.4,
                "sizeGb": 7.7,
                "format": "GGUF",
                "quantization": "Q2_0 (ternary)",
                "ggufFile": "Ternary-Bonsai-2.5-27B-Q2_0.gguf",
                # RTX 4090, 2026-11-30, b12858, 8,192 context with the vision projector the app loads with it.
                "measuredGpuGb": 8.9,
                "measuredGpuTokS": 85.7,
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    (
                        "Qwen3.8-based ternary 27B tuned for agents and tool calls, 7.7 GB (+0.6 GB mmproj for vision), on "
                        "upstream llama.cpp b11556 or newer: an older build loads it without a warning and answers with "
                        "garbage. On a 24 GB card it takes 8.9 GB at 8,192 context with vision. Reasoning effort is low or "
                        "medium; its template refuses high."
                    )
                ),
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-11",
            },
            {
                "id": "prism-ml/Ternary-Bonsai-8B-mlx-2bit",
                "licence": licences.APACHE_2_0,
                "name": "Ternary Bonsai 8B MLX",
                "repo": "prism-ml/Ternary-Bonsai-8B-mlx-2bit",
                "link": "https://huggingface.co/prism-ml/Ternary-Bonsai-8B-mlx-2bit",
                "paramsB": 8.2,
                "sizeGb": 2.3,
                "format": "MLX",
                "quantization": "2-bit (ternary)",
                "capabilities": ["reasoning", "coding"],
                "note": "Ternary Qwen3-8B as standard MLX 2-bit — stock mlx-lm.",
                "contextWindow": "64K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
            {
                "id": "prism-ml/Ternary-Bonsai-4B-mlx-2bit",
                "licence": licences.APACHE_2_0,
                "name": "Ternary Bonsai 4B MLX",
                "repo": "prism-ml/Ternary-Bonsai-4B-mlx-2bit",
                "link": "https://huggingface.co/prism-ml/Ternary-Bonsai-4B-mlx-2bit",
                "paramsB": 4.0,
                "sizeGb": 1.1,
                "format": "MLX",
                "quantization": "2-bit (ternary)",
                "capabilities": ["reasoning", "coding"],
                "note": "Ternary Qwen3-4B, 1.1 GB.",
                "contextWindow": "32K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
            {
                "id": "prism-ml/Bonsai-8B-gguf",
                "licence": licences.APACHE_2_0,
                "name": "Bonsai 8B GGUF (1-bit)",
                "repo": "prism-ml/Bonsai-8B-gguf",
                "link": "https://huggingface.co/prism-ml/Bonsai-8B-gguf",
                "paramsB": 8.2,
                "sizeGb": 1.2,
                "format": "GGUF",
                "quantization": "Q1_0 (1-bit)",
                "ggufFile": "Bonsai-8B-Q1_0.gguf",
                "capabilities": ["reasoning", "coding"],
                "note": "1-bit Qwen3-8B at 1.2 GB — stock llama.cpp Q1_0.",
                "contextWindow": "64K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-03",
            },
            {
                "id": "prism-ml/Bonsai-4B-gguf",
                "licence": licences.APACHE_2_0,
                "name": "Bonsai 4B GGUF (1-bit)",
                "repo": "prism-ml/Bonsai-4B-gguf",
                "link": "https://huggingface.co/prism-ml/Bonsai-4B-gguf",
                "paramsB": 4.0,
                "sizeGb": 0.6,
                "format": "GGUF",
                "quantization": "Q1_0 (1-bit)",
                "ggufFile": "Bonsai-4B-Q1_0.gguf",
                "capabilities": ["reasoning", "coding"],
                "note": "1-bit Qwen3-4B at 0.6 GB — stock llama.cpp Q1_0.",
                "contextWindow": "32K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-03",
            },
            {
                "id": "prism-ml/Bonsai-1.7B-gguf",
                "licence": licences.APACHE_2_0,
                "name": "Bonsai 1.7B GGUF (1-bit)",
                "repo": "prism-ml/Bonsai-1.7B-gguf",
                "link": "https://huggingface.co/prism-ml/Bonsai-1.7B-gguf",
                "paramsB": 1.7,
                "sizeGb": 0.25,
                "format": "GGUF",
                "quantization": "Q1_0 (1-bit)",
                "ggufFile": "Bonsai-1.7B-Q1_0.gguf",
                "capabilities": ["reasoning"],
                "note": "1-bit Qwen3-1.7B at 0.25 GB — runs on almost anything.",
                "contextWindow": "32K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-03",
            },
        ],
        "readme": [
            "Bonsai models are 1-bit or ternary end to end, not post-hoc quants of an FP16 model.",
            "Bonsai 27B keeps Qwen3.6-27B's hybrid architecture, 262K context and vision in 3.8 GB (1-bit GGUF) or 8.5 GB (ternary MLX).",
            "The 1.7B / 4B / 8B builds are Qwen3-based, text-only, and fit entry-level laptops.",
            "Bonsai 2 (Qwen3.8-27B base) runs as a Q2_0 GGUF on stock llama.cpp (about 8 GB of VRAM at 8,192 context) or as an MLX pack on the TensorFold engine; its PQ2_0 and PTQ1_0 GGUFs need PrismML's llama.cpp fork.",
        ],
    },
    {
        "id": "qwen-3-6",
        "name": "Qwen 3.6",
        "provider": "Qwen",
        "headline": "Latest Qwen release with agentic coding and repo-level reasoning upgrades.",
        "summary": "April 2026 successor to Qwen 3.5 with multi-token prediction and a new dense 27B variant alongside the MoE A3B line.",
        "description": (
            "Qwen 3.6 lands as a 27B dense model and a 35B MoE A3B variant, both Apache 2.0. "
            "262K native context (extensible to ~1M with YaRN), thinking-preservation across "
            "turns, and strong frontend / repository-level coding."
        ),
        "updatedLabel": "Released Apr 2026",
        "popularityLabel": "Featured family",
        "likesLabel": "Qwen official",
        "badges": ["Reasoning", "Coding", "Agents", "Long context"],
        # FU-072 (2026-05-28): restored ``vision``. FU-040 (2026-05-10)
        # had dropped it believing Qwen3.6 was text-only with vision on a
        # separate ``Qwen3.6-27B-VL`` we don't ship. Upstream has since
        # unified the family onto the multimodal ``Qwen3_5ForConditional
        # Generation`` arch — every Qwen3.6 config.json now carries
        # ``vision_config`` + ``image_token_id`` + ``vision_start/end``,
        # mlx-vlm ships ``qwen3_5`` / ``qwen3_5_moe`` model support, and
        # the ggml-org GGUF packs include an ``mmproj`` sibling. The base
        # model IS the VL now. The composer "Attach image" button stays
        # safe regardless: it reads the *runtime* ``supportsVision`` which
        # ``catalog/capabilities.py`` demotes to False for the MLX worker
        # (no image path) and gates on actual ``--mmproj`` resolution for
        # GGUF, so a vision badge never produces a broken button.
        "capabilities": ["reasoning", "coding", "vision", "tool-use"],
        "defaultVariantId": "Qwen/Qwen3.6-27B",
        "variants": [
            {
                "id": "Qwen/Qwen3.6-27B",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.6 27B",
                "repo": "Qwen/Qwen3.6-27B",
                "link": "https://huggingface.co/Qwen/Qwen3.6-27B",
                "paramsB": 27.0,
                "sizeGb": 54.0,
                "format": "Transformers",
                "quantization": "BF16",
                # FU-072: multimodal (vision_config present upstream).
                "capabilities": ["reasoning", "coding", "vision", "tool-use"],
                "note": "Dense 27B Qwen3.6 release with agentic coding tuning. Apache 2.0.",
                "contextWindow": "262K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
            {
                "id": "Qwen/Qwen3.6-27B-FP8",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.6 27B FP8",
                "repo": "Qwen/Qwen3.6-27B-FP8",
                "link": "https://huggingface.co/Qwen/Qwen3.6-27B-FP8",
                "paramsB": 27.0,
                "sizeGb": 30.9,
                "format": "Transformers",
                "quantization": "FP8",
                # FU-072: multimodal (vision_config present upstream).
                "capabilities": ["reasoning", "coding", "vision", "tool-use"],
                "note": "FP8 quantization of the 27B dense release for ~30 GB VRAM systems.",
                "contextWindow": "262K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
            {
                "id": "Qwen/Qwen3.6-35B-A3B",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.6 35B A3B",
                "repo": "Qwen/Qwen3.6-35B-A3B",
                "link": "https://huggingface.co/Qwen/Qwen3.6-35B-A3B",
                "paramsB": 35.0,
                "sizeGb": 70.0,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["reasoning", "coding", "vision", "agents", "tool-use"],
                "note": "MoE A3B variant — 35B total params, ~3B active per token. Apache 2.0.",
                "contextWindow": "262K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
            {
                "id": "mlx-community/Qwen3.6-27B-4bit",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.6 27B MLX 4-bit",
                "repo": "mlx-community/Qwen3.6-27B-4bit",
                "link": "https://huggingface.co/mlx-community/Qwen3.6-27B-4bit",
                "paramsB": 27.0,
                "sizeGb": 15.5,
                "format": "MLX",
                "quantization": "4-bit",
                # FU-072: multimodal (vision_config present upstream).
                "capabilities": ["reasoning", "coding", "vision", "tool-use"],
                "note": "Community MLX 4-bit conversion for Apple Silicon — fastest local launch path.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
            {
                "id": "mlx-community/Qwen3.6-35B-A3B-4bit",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.6 35B A3B MLX 4-bit",
                "repo": "mlx-community/Qwen3.6-35B-A3B-4bit",
                "link": "https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit",
                "paramsB": 35.0,
                "sizeGb": 20.0,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "vision", "agents", "tool-use"],
                "note": "MoE 4-bit MLX conversion — sparse activation keeps memory close to a 4B model.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
            {
                "id": "lmstudio-community/Qwen3.6-27B-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.6 27B GGUF",
                "repo": "lmstudio-community/Qwen3.6-27B-GGUF",
                "link": "https://huggingface.co/lmstudio-community/Qwen3.6-27B-GGUF",
                "paramsB": 27.0,
                "sizeGb": 16.5,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Qwen3.6-27B-Q4_K_M.gguf",
                "capabilities": ["reasoning", "coding", "vision", "tool-use"],
                "note": "Community GGUF pack quantized via llama.cpp b8883 for cross-platform llama.cpp runs.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-04",
            },
            {
                "id": "lmstudio-community/Qwen3.6-35B-A3B-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.6 35B A3B GGUF",
                "repo": "lmstudio-community/Qwen3.6-35B-A3B-GGUF",
                "link": "https://huggingface.co/lmstudio-community/Qwen3.6-35B-A3B-GGUF",
                "paramsB": 35.0,
                "sizeGb": 21.2,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Qwen3.6-35B-A3B-Q4_K_M.gguf",
                "capabilities": ["reasoning", "coding", "vision", "agents", "tool-use"],
                "note": "MoE GGUF (llama.cpp b8814) — runs the 35B sparse model through standard llama-server.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-04",
            },
            {
                # FU-047 (PR #22673 merged 2026-05-16): GGUF mirror with
                # baked-in MTP heads. Enables native --spec-type draft-mtp
                # speculative decoding on any llama.cpp build that
                # advertises --spec-type. Q8_0 is the recommended quant per
                # the PR (BF16 also shipped but ~2x disk + RAM).
                "id": "ggml-org/Qwen3.6-27B-MTP-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.6 27B MTP GGUF",
                "repo": "ggml-org/Qwen3.6-27B-MTP-GGUF",
                "link": "https://huggingface.co/ggml-org/Qwen3.6-27B-MTP-GGUF",
                "paramsB": 27.0,
                "sizeGb": 29.0,
                "format": "GGUF",
                "quantization": "Q8_0",
                "ggufFile": "Qwen3.6-27B-MTP-Q8_0.gguf",
                "capabilities": ["reasoning", "coding", "vision", "tool-use"],
                "note": "Baked-in MTP heads + mmproj sibling for vision. Pair with --spec-type draft-mtp for 1.8-2.2x speedup with zero quality loss.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-05",
            },
            {
                "id": "ggml-org/Qwen3.6-35B-A3B-MTP-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.6 35B A3B MTP GGUF",
                "repo": "ggml-org/Qwen3.6-35B-A3B-MTP-GGUF",
                "link": "https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-MTP-GGUF",
                "paramsB": 35.0,
                "sizeGb": 37.8,
                "format": "GGUF",
                "quantization": "Q8_0",
                "ggufFile": "Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
                "capabilities": ["reasoning", "coding", "vision", "agents", "tool-use"],
                "note": "MoE with baked-in MTP heads + mmproj sibling for vision. --spec-type draft-mtp speedup compounds with the sparse activation savings.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-05",
            },
            {
                # FU-064: ggml-org canonical non-MTP companion (2026-05-22).
                # Same Q8_0 quality bar as the MTP variant but without the
                # baked-in MTP heads — for users on llama.cpp builds that
                # predate PR #22673 or who don't want speculative decoding.
                "id": "ggml-org/Qwen3.6-27B-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.6 27B GGUF (ggml-org Q8_0)",
                "repo": "ggml-org/Qwen3.6-27B-GGUF",
                "link": "https://huggingface.co/ggml-org/Qwen3.6-27B-GGUF",
                "paramsB": 27.0,
                "sizeGb": 29.0,
                "format": "GGUF",
                "quantization": "Q8_0",
                "ggufFile": "Qwen3.6-27B-Q8_0.gguf",
                "capabilities": ["reasoning", "coding", "vision", "tool-use"],
                "note": "ggml-org canonical Q8_0 pack + mmproj sibling for vision. No MTP heads — pick the -MTP-GGUF sibling for speculative decoding.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-05",
            },
            {
                "id": "ggml-org/Qwen3.6-35B-A3B-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.6 35B A3B GGUF (ggml-org Q4_K_M)",
                "repo": "ggml-org/Qwen3.6-35B-A3B-GGUF",
                "link": "https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF",
                "paramsB": 35.0,
                "sizeGb": 20.5,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Qwen3.6-35B-A3B-Q4_K_M.gguf",
                "measuredGpuGb": 20.1,  # FU-263: VRAM above idle on the RTX 4090, 8,192 context, f16 KV, no drafter
                "measuredGpuTokS": 177.0,
                "capabilities": ["reasoning", "coding", "vision", "agents", "tool-use"],
                # FU-263: re-pinned from Q8_0 (36.9 GB); the Q8_0 stays reachable as the -MTP-GGUF row above.
                "note": (
                    (
                        "ggml-org canonical Q4_K_M (20.5 GB, fits a 24 GB card) + one mmproj for vision, with the repo's mtp-"
                        " sidecar (1.1 GB) for Speculative decoding. The repo's DFlash drafter is not used: it measured "
                        "slower (about 120)."
                    )
                ),
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-05",
            },
            {
                "id": "unsloth/Qwen3.6-35B-A3B-MTP-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.6 35B A3B MTP GGUF (UD-IQ4_XS)",
                "repo": "unsloth/Qwen3.6-35B-A3B-MTP-GGUF",
                "link": "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF",
                "paramsB": 35.0,
                "sizeGb": 18.2,
                "format": "GGUF",
                "quantization": "UD-IQ4_XS",
                "ggufFile": "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf",
                "measuredGpuGb": 17.2,  # FU-456: RTX 4090, 8,192 context, f16 KV, MTP off
                "measuredGpuTokS": 169.7,
                "capabilities": ["reasoning", "coding", "vision", "agents", "tool-use"],
                "note": "Unsloth Dynamic 4-bit of the 35B-A3B mixture-of-experts model with the baked-in MTP heads, 18.2 GB so it fits a 24 GB card. The ggml-org Q8_0 MTP row needs 40 GB or more.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-05",
            },
            {
                "id": "TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.6 35B-A3B MLX 4-bit MTP (TensorFold)",
                "repo": "TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP",
                "link": "https://huggingface.co/TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP",
                "paramsB": 35.0,
                "sizeGb": 20.9,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    "TensorFold's checkpoint with the model's MTP layer (mtp-4bit.safetensors). With TensorFold "
                    "installed and speculative decoding ticked, it drafts with that layer and replies exactly as "
                    "plain decoding would; otherwise it loads on stock mlx-lm. Apache 2.0."
                ),
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-10",
            },
        ],
        "readme": [
            "Qwen 3.6 is the April 2026 follow-up to Qwen 3.5, with two open-weight releases: a dense 27B and a 35B-A3B MoE.",
            "Both target agentic coding, repository-level reasoning, and thinking-preservation across multi-turn dialogues.",
            "Native 262K context extends to ~1M tokens via YaRN; mlx-community and lmstudio-community already publish MLX 4-bit and GGUF Q4_K_M variants.",
        ],
    },
    {
        "id": "qwen-3-5",
        "name": "Qwen 3.5",
        "provider": "Qwen",
        "headline": "Hybrid reasoning family with long context and strong agent support.",
        "summary": "Useful when you want modern reasoning and coding performance with a wide spread of model sizes.",
        "description": (
            "Qwen 3.5 spans compact and MoE-heavy variants with long context support. "
            "It fits well for agent-style workflows, tool use, and coding-heavy chats."
        ),
        "updatedLabel": "Updated this month",
        "popularityLabel": "Featured family",
        "likesLabel": "Qwen official",
        "badges": ["Reasoning", "Coding", "Long context"],
        # FU-072: Qwen3.5 is multimodal upstream (Qwen3_5ForConditional
        # Generation + vision_config; mlx-vlm ships qwen3_5 support).
        # FU-040 had marked the family text-only — now corrected. The
        # runtime ``supportsVision`` is still demoted per-engine in
        # catalog/capabilities.py (MLX worker carries no images; GGUF
        # gates on mmproj), so the family vision tag drives badges only,
        # never a broken composer button.
        "capabilities": ["reasoning", "coding", "vision", "tool-use"],
        "defaultVariantId": "Qwen/Qwen3.5-9B",
        "variants": [
            {
                "id": "Qwen/Qwen3.5-4B",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.5 4B",
                "repo": "Qwen/Qwen3.5-4B",
                "link": "https://huggingface.co/Qwen/Qwen3.5-4B",
                "paramsB": 4.0,
                "sizeGb": 9.3,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["reasoning", "coding", "vision", "video", "tool-use"],
                "note": "Smaller Qwen 3.5 variant with strong utility for everyday local work. Multimodal (image + video) like its 9B sibling.",
                "contextWindow": "262K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-02",
            },
            {
                "id": "Qwen/Qwen3.5-9B",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.5 9B",
                "repo": "Qwen/Qwen3.5-9B",
                "link": "https://huggingface.co/Qwen/Qwen3.5-9B",
                "paramsB": 9.0,
                "sizeGb": 19.3,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["reasoning", "coding", "vision", "video", "tool-use"],
                "note": "Balanced Qwen 3.5 option for serious local chat, code, and agent tasks.",
                "contextWindow": "262K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-02",
            },
            {
                "id": "mlx-community/Qwen3.5-9B-4bit",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.5 9B MLX 4-bit",
                "repo": "mlx-community/Qwen3.5-9B-4bit",
                "link": "https://huggingface.co/mlx-community/Qwen3.5-9B-4bit",
                "paramsB": 9.0,
                "sizeGb": 6.0,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "vision", "video", "tool-use"],
                "note": "Community MLX conversion for Apple Silicon with a much quicker local launch path.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-02",
            },
            {
                "id": "lmstudio-community/Qwen3.5-9B-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.5 9B GGUF",
                "repo": "lmstudio-community/Qwen3.5-9B-GGUF",
                "link": "https://huggingface.co/lmstudio-community/Qwen3.5-9B-GGUF",
                "paramsB": 9.0,
                "sizeGb": 5.8,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Qwen3.5-9B-Q4_K_M.gguf",
                "capabilities": ["reasoning", "coding", "vision", "video", "tool-use"],
                "note": "Community GGUF pack with ready-made quantizations for quick llama.cpp runs. Vision needs the mmproj sibling on disk.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-02",
            },
            {
                "id": "Qwen/Qwen3.5-35B-A3B-FP8",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3.5 35B A3B",
                "repo": "Qwen/Qwen3.5-35B-A3B-FP8",
                "link": "https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8",
                "paramsB": 35.0,
                "sizeGb": 37.5,
                "format": "Transformers",
                "quantization": "FP8",
                "capabilities": ["reasoning", "coding", "vision", "agents"],
                "note": "Sparse MoE-style Qwen 3.5 variant tuned for high-end local or server workflows.",
                "contextWindow": "262K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-02",
            },
        ],
        "readme": [
            "Qwen 3.5 is a reasoning-first family with long context and strong coding support.",
            "Thinking mode is model-native, so it works well for agent-style threads and tool-rich prompts.",
            "The catalog now mixes official transformer repos with community GGUF and MLX variants so you can go straight to a runnable format when one exists.",
        ],
    },
    {
        "id": "nemotron-3-nano",
        "name": "Nemotron 3 Nano",
        "provider": "NVIDIA",
        "headline": "Compact reasoning-first family aimed at efficient local deployment.",
        "summary": "Good fit when you want a modern small model that still feels capable in chat and tool use.",
        "description": (
            "Nemotron 3 Nano focuses on local efficiency and reasoning utility. "
            "The GGUF variant is ready to use directly in the local llama.cpp path, while the BF16 weights can feed conversion workflows."
        ),
        "updatedLabel": "Updated 2 weeks ago",
        "popularityLabel": "New release",
        "likesLabel": "NVIDIA official",
        "badges": ["Popular", "Reasoning", "Local-first"],
        "capabilities": ["reasoning", "tool-use", "chat"],
        "defaultVariantId": "nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF",
        "variants": [
            {
                "id": "nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF",
                "licence": licences.NVIDIA_NEMOTRON_OPEN,
                "name": "Nemotron 3 Nano 4B GGUF",
                "repo": "nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF",
                "link": "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF",
                "paramsB": 4.0,
                "sizeGb": 3.1,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "capabilities": ["reasoning", "chat", "tool-use"],
                "note": "Direct-load GGUF path for fast local trials and thread switching.",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-03",
            },
            {
                "id": "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
                "licence": licences.NVIDIA_NEMOTRON_OPEN,
                "name": "Nemotron 3 Nano 4B BF16",
                "repo": "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
                "link": "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
                "paramsB": 4.0,
                "sizeGb": 8.2,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["reasoning", "chat", "tool-use"],
                "note": "Official BF16 weights if you want to convert into an MLX-friendly local artifact.",
                "contextWindow": "128K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-03",
            },
            {
                "id": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
                "licence": licences.NVIDIA_NEMOTRON_OPEN,
                "name": "Nemotron 3 Nano 30B A3B FP8",
                "repo": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
                "link": "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
                "paramsB": 30.0,
                "sizeGb": 32.7,
                "format": "Transformers",
                "quantization": "FP8",
                "capabilities": ["reasoning", "thinking", "tool-use", "coding", "agents"],
                "note": "Larger official Nemotron 3 Nano checkpoint with configurable reasoning traces and very long context.",
                "contextWindow": "1M",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2025-12",
            },
            {
                "id": "lmstudio-community/NVIDIA-Nemotron-3-Nano-30B-A3B-GGUF",
                "licence": licences.NVIDIA_NEMOTRON_OPEN,
                "name": "Nemotron 3 Nano 30B A3B GGUF",
                "repo": "lmstudio-community/NVIDIA-Nemotron-3-Nano-30B-A3B-GGUF",
                "link": "https://huggingface.co/lmstudio-community/NVIDIA-Nemotron-3-Nano-30B-A3B-GGUF",
                "paramsB": 30.0,
                "sizeGb": 24.5,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "NVIDIA-Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf",
                "capabilities": ["reasoning", "thinking", "tool-use", "coding", "agents"],
                "note": "Community GGUF conversion for the larger Nemotron 3 Nano release when you want a ready llama.cpp path.",
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2025-12",
            },
        ],
        "readme": [
            "Nemotron 3 Nano is built for compact local deployments without falling back to obviously weak outputs.",
            "The family now includes both the smaller 4B checkpoints and the newer 30B A3B release.",
            "Official checkpoints remain available for conversion, while community GGUF packs give you a direct runtime path.",
        ],
    },
    {
        # nemotron_h (hybrid Mamba-2 + MoE + attention) — the same arch as
        # Nemotron 3 Nano 30B-A3B, already supported by mlx-lm and
        # llama.cpp. The MLX conversions strip the MTP head.
        "id": "nemotron-3-5-lightning",
        "name": "Nemotron 3.5 Lightning",
        "provider": "NVIDIA",
        "headline": "Hybrid Mamba-2 + MoE 30B-A3B — decodes like a 3B model.",
        "summary": "Aug 2026 successor to Nemotron 3 Nano: 30B total / 3B active hybrid Mamba-2 + MoE + attention, 262K context, reasoning toggle.",
        "description": (
            "Nemotron 3.5 Lightning is NVIDIA's 30B-total / 3B-active hybrid (NemotronHForCausalLM) "
            "interleaving Mamba-2, MoE and attention layers. Reasoning toggles through the chat "
            "template. Text-only; NVIDIA OpenMDW-1.1 licence."
        ),
        "updatedLabel": "Released Aug 2026",
        "popularityLabel": "New release",
        "likesLabel": "NVIDIA official",
        "badges": ["Reasoning", "Agents", "Long context", "Fast"],
        "capabilities": ["reasoning", "agents", "tool-use"],
        "defaultVariantId": "mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit",
        "variants": [
            {
                "id": "mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit",
                "licence": licences.OPENMDW_1_1,
                "name": "Nemotron 3.5 Lightning MLX 4-bit",
                "repo": "mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit",
                "link": "https://huggingface.co/mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit",
                "paramsB": 30.0,
                "sizeGb": 17.8,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "agents", "tool-use"],
                "note": "nemotron_h in stock mlx-lm. 3B active, so decode is fast on a 24-32 GB Mac.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-08",
            },
            {
                "id": "Vontra/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit",
                "licence": licences.OPENMDW_1_1,
                "name": "Nemotron 3.5 Lightning MLX 4-bit (MTP head)",
                "repo": "Vontra/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit",
                "link": "https://huggingface.co/Vontra/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit",
                "paramsB": 30.0,
                "sizeGb": 18.5,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "agents", "tool-use"],
                "note": (
                    "TensorFold's conversion, which keeps the MTP head the community conversions strip. "
                    "Runs on standard MLX; with TensorFold installed, ticking speculative decoding drafts with "
                    "the MTP head (exact speculative decoding). Size is approximate."
                ),
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-08",
            },
            {
                "id": "mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-8bit",
                "licence": licences.OPENMDW_1_1,
                "name": "Nemotron 3.5 Lightning MLX 8-bit",
                "repo": "mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-8bit",
                "link": "https://huggingface.co/mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-8bit",
                "paramsB": 30.0,
                "sizeGb": 33.6,
                "format": "MLX",
                "quantization": "8-bit",
                "capabilities": ["reasoning", "agents", "tool-use"],
                "note": "8-bit MLX — needs a 48 GB Mac.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-08",
            },
            {
                "id": "lmstudio-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
                "licence": licences.OPENMDW_1_1,
                "name": "Nemotron 3.5 Lightning GGUF",
                "repo": "lmstudio-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
                "link": "https://huggingface.co/lmstudio-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
                "paramsB": 30.0,
                "sizeGb": 24.5,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_K_M.gguf",
                "minContextTokens": 16384,
                "capabilities": ["reasoning", "agents", "tool-use"],
                "note": "Q4_K_M for 32 GB GPUs or Macs. Only the pinned quant downloads.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-08",
            },
            {
                "id": "ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
                "licence": licences.OPENMDW_1_1,
                "name": "Nemotron 3.5 Lightning GGUF Q8_0 (ggml-org)",
                "repo": "ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
                "link": "https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
                "paramsB": 30.0,
                "sizeGb": 33.6,
                "format": "GGUF",
                "quantization": "Q8_0",
                "ggufFile": "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf",
                "minContextTokens": 16384,
                "capabilities": ["reasoning", "agents", "tool-use"],
                "note": "Canonical ggml-org Q8_0. Its draft files (4.7 GB more) come with it and are used when Speculative decoding is on.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-08",
            },
            {
                "id": "bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
                "licence": licences.OPENMDW_1_1,
                "name": "Nemotron 3.5 Lightning GGUF Q4_0",
                "repo": "bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
                "link": "https://huggingface.co/bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
                "paramsB": 30.0,
                "sizeGb": 19.1,
                "format": "GGUF",
                "quantization": "Q4_0",
                "ggufFile": "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf",
                "measuredGpuGb": 18.1,  # 2026-11-19 run: VRAM peak on the RTX 4090, 8,192 context, f16 KV, no drafter
                "measuredGpuTokS": 233.4,
                "minContextTokens": 16384,
                "capabilities": ["reasoning", "agents", "tool-use"],
                "note": (
                    "Q4_0 (19.1 GB) fits a 24 GB card; the repo's mtp- drafter sidecar (1.2 GB) downloads beside it. The "
                    "Studio tool list is about 9,200 tokens here, so the app loads it with at least a 16,384 context (the"
                    " Context setting stays as you set it) and says so in the load note. OpenMDW-1.1 licence."
                ),
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-08",
            },
            {
                "id": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
                "licence": licences.OPENMDW_1_1,
                "name": "Nemotron 3.5 Lightning (BF16)",
                "repo": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
                "link": "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
                "paramsB": 30.0,
                "sizeGb": 65.8,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["reasoning", "agents", "tool-use"],
                "note": "Reference BF16 weights (OpenMDW-1.1) for vLLM.",
                "contextWindow": "262K",
                "launchMode": "convert",
                "backend": "vllm",
                "releaseDate": "2026-08",
            },
        ],
        "readme": [
            "A hybrid Mamba-2 + MoE model with 3B active parameters — decode speed of a 3B model, capacity of a 30B.",
            "Reasoning toggles through the chat template. Native context is 262K.",
            "Same nemotron_h architecture as Nemotron 3 Nano, so it runs on the existing MLX and llama.cpp paths.",
        ],
    },
    {
        # NVIDIA's coding tune of Nemotron 3 Nano's base (2026-12-18), the same nemotron_h_moe the Lightning rows run on.
        # Files and sizes from the Hub on 2026-12-30. No releaseDate on purpose: neither row has been run in the app,
        # and an untested row must not become a "best fit".
        "id": "nemotron-cascade-3",
        "name": "Nemotron-Labs Cascade-3",
        "provider": "NVIDIA",
        "headline": "30B coding agent with 3B active parameters: software tasks, terminal work and tool use.",
        "summary": "NVIDIA's Dec 2026 coding model on the Nemotron 3 Nano base: 30B total, 3B active, 1M context, text only. OpenMDW-1.1.",
        "description": (
            "Nemotron-Labs Cascade-3 is NVIDIA's 30B-total / 3B-active mixture of experts, trained further for coding "
            "agents: software engineering tasks, terminal work, front ends and tool use. NVIDIA reports it close to "
            "Qwen4-35B-A3B on Terminal-Bench 2.1 and below it on DeepSWE. Text only. OpenMDW-1.1 licence."
        ),
        "updatedLabel": "Released Dec 2026",
        "popularityLabel": "New release",
        "likesLabel": "NVIDIA official",
        "badges": ["Coding", "Agents", "Reasoning", "Long context"],
        "capabilities": ["reasoning", "coding", "agents", "tool-use"],
        "defaultVariantId": "bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF",
        "readme": [
            "A coding agent with 3B active parameters: it decodes like a small model.",
            "New in this version. Its files, size and licence were checked, but we have not run it ourselves yet.",
        ],
        "variants": [
            {
                "id": "bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF",
                "licence": licences.OPENMDW_1_1,
                "name": "Nemotron-Labs Cascade-3 30B A3B GGUF Q4_K_M",
                "repo": "bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF",
                "link": "https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF",
                "paramsB": 31.6,
                "sizeGb": 24.7,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf",
                "minContextTokens": 16384,
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "note": "Q4_K_M (24.7 GB) for GPUs or Macs with 32 GB or more. OpenMDW-1.1 licence.",
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "llama.cpp",
            },
            {
                "id": "mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit",
                "licence": licences.OPENMDW_1_1,
                "name": "Nemotron-Labs Cascade-3 30B A3B MLX 4-bit",
                "repo": "mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit",
                "link": "https://huggingface.co/mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit",
                "paramsB": 31.6,
                "sizeGb": 17.8,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "note": "nemotron_h in stock mlx-lm, like Nemotron 3.5 Lightning. For Macs with 32 GB or more.",
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "mlx",
            },
        ],
    },
    {
        # Mistral 5 Nano "NemoChonk" Preview (2026-12-16). Files, sizes and the split between card and system RAM from
        # ISTA's card on 2026-12-30 (IQ3_XXS: 35.4 GB on the GPU, 1.6 GB embedding in RAM). llama.cpp reads the
        # ``nemochonk`` architecture from b13549. No releaseDate on purpose: not run in the app yet.
        "id": "mistral-5",
        "name": "Mistral 5",
        "provider": "Mistral AI",
        "headline": "Mistral 5 Nano \"NemoChonk\" Preview: 95B with 7B active parameters, image input, 1M context.",
        "summary": "Mistral's Dec 2026 preview for large-memory computers: 95B total, 6.7B active, text and images. Mistral 5 licence: larger companies need a separate one.",
        "description": (
            "Mistral 5 Nano, also called NemoChonk Nano, is a preview of a 95B mixture of experts with 6.7B parameters "
            "active for each token. Most of its layers are gated recurrent ones and the others use sparse attention, "
            "which keeps long contexts affordable. It takes text and images, with a 1M-token context. The GGUF needs "
            "llama.cpp b13549 or newer and brings an MTP draft for speculative decoding."
        ),
        "updatedLabel": "Released Dec 2026",
        "popularityLabel": "New release",
        "likesLabel": "Mistral official",
        "badges": ["Reasoning", "Agents", "Vision", "Long context"],
        "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
        "defaultVariantId": "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
        "readme": [
            "A preview: Mistral may still change the model.",
            "For computers with 48 GB of graphics or shared memory; with less, part of it runs from system memory and answers come slower.",
            "New in this version. Its files, size and licence were checked, but we have not run it ourselves yet.",
        ],
        "variants": [
            {
                "id": "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
                "licence": licences.MISTRAL_5_ECOSYSTEM,
                "name": "Mistral 5 Nano 95B A7B Preview GGUF (GSQ-RCO IQ3_XXS)",
                "repo": "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
                "link": "https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
                "paramsB": 95.2,
                "activeParamsB": 6.7,
                "sizeGb": 42.4,
                "format": "GGUF",
                "quantization": "IQ3_XXS",
                "ggufFile": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    "ISTA's mixed-precision build (37.0 GB) with one mmproj for images (1.8 GB) and the MTP draft for "
                    "Speculative decoding (3.5 GB). Its authors measured it at 99.8% of the full model. About 35 GB goes "
                    "on the graphics card. Needs llama.cpp b13549 or newer."
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "llama.cpp",
            },
        ],
    },
    {
        # Ant Group's Venus Team tune of Qwen4-35B-A3B (2026-12-22): the same qwen4 architecture and n-gram table.
        # Files and sizes from the Hub on 2026-12-30; the repo has no mtp- file. No releaseDate on purpose: not run yet.
        "id": "agent-venus",
        "name": "Agent-Venus",
        "provider": "Ant Group",
        "headline": "Qwen4-35B-A3B trained further for tools, files, browsers and desktop apps.",
        "summary": "Ant Group's Dec 2026 agent model on Qwen4-35B-A3B: tool use and computer use, text and images, 1M context. Apache 2.0.",
        "description": (
            "Agent-Venus-35BA3B is Qwen4-35B-A3B trained further by Ant Group's Venus Team to work with tools, files, "
            "browsers and desktop applications while staying inside what it was asked. Its authors report it ahead of "
            "Qwen4-35B-A3B on 19 of 20 agent tests and level on one. Text and image input. Apache 2.0."
        ),
        "updatedLabel": "Released Dec 2026",
        "popularityLabel": "New release",
        "likesLabel": "Community conversion",
        "badges": ["Agents", "Vision", "Reasoning", "Long context"],
        "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
        "defaultVariantId": "bartowski/Agent-Venus-35BA3B-GGUF",
        "readme": [
            "Uses about as much graphics memory as Qwen4 35B A3B at the same precision; its n-gram table stays in system memory.",
            "New in this version. Its files, size and licence were checked, but we have not run it ourselves yet.",
        ],
        "variants": [
            {
                "id": "bartowski/Agent-Venus-35BA3B-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Agent-Venus 35B A3B GGUF Q4_K_M",
                "repo": "bartowski/Agent-Venus-35BA3B-GGUF",
                "link": "https://huggingface.co/bartowski/Agent-Venus-35BA3B-GGUF",
                "paramsB": 56.4,
                "activeParamsB": 3.8,
                "sizeGb": 37.0,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Agent-Venus-35BA3B-Q4_K_M.gguf",
                "hostEmbeddingGb": 13.1,  # the n-gram table of Qwen4-35B-A3B, which it keeps
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    "Q4_K_M (36.1 GB, the n-gram table included) with one mmproj for images (0.9 GB). The table stays in "
                    "system memory. Needs llama.cpp b12969 or newer."
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "llama.cpp",
            },
        ],
    },
    {
        "id": "minicpm-5",
        "name": "MiniCPM 5",
        "provider": "OpenBMB",
        "headline": "2.5B dense and 15B mixture-of-experts models for small machines. Apache 2.0.",
        "summary": "MiniCPM5-15B-A2.5B (Nov 2026): 15B with 2.5B active and a 512K context in 9 GB. MiniCPM5-2B (Sep 2026): 2.5B dense, 128K context.",
        "description": (
            "MiniCPM5-15B-A2.5B is a mixture of experts with 2.5B of its 15B parameters active per token, a 524,288-token "
            "context, thinking that can be turned off, and tool calls. OpenBMB recommends temperature 1.0 and top-p 0.95 "
            "with thinking, 0.7, 0.80 and top-k 20 without. "
            "MiniCPM5-2B is OpenBMB's September 2026 edge model: a 2.5B dense LlamaForCausalLM "
            "with 128K context. OpenBMB publishes official MLX and GGUF builds. Apache 2.0."
        ),
        "updatedLabel": "Updated Nov 2026",
        "popularityLabel": "New release",
        "likesLabel": "OpenBMB official",
        "badges": ["On-device", "Long context", "Apache 2.0"],
        "capabilities": ["reasoning", "coding"],
        "defaultVariantId": "openbmb/MiniCPM5-2B-MLX",
        "variants": [
            {
                "id": "openbmb/MiniCPM5-15B-A2.5B-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "MiniCPM5 15B A2.5B GGUF",
                "repo": "openbmb/MiniCPM5-15B-A2.5B-GGUF",
                "link": "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF",
                "paramsB": 15.0,
                "activeParamsB": 2.5,
                "sizeGb": 9.1,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
                "measuredGpuGb": 9.4,  # RTX 4090, native Linux, b13171, 8,192 context, f16 KV, no drafter
                "measuredGpuTokS": 282.0,
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "note": (
                    "Official Q4_K_M, 9.1 GB. Needs llama.cpp b12847 or newer."
                ),
                "contextWindow": "512K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-11",
            },
            {
                "id": "openbmb/MiniCPM5-15B-A2.5B-MLX",
                "licence": licences.APACHE_2_0,
                "name": "MiniCPM5 15B A2.5B MLX 4-bit",
                "repo": "openbmb/MiniCPM5-15B-A2.5B-MLX",
                "link": "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-MLX",
                "paramsB": 15.0,
                "activeParamsB": 2.5,
                "sizeGb": 9.2,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "note": (
                    "Official MLX 4-bit, 9.2 GB, loaded through mlx-vlm."
                ),
                "contextWindow": "512K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-11",
            },
            {
                "id": "openbmb/MiniCPM5-2B-MLX",
                "licence": licences.APACHE_2_0,
                "name": "MiniCPM5 2B MLX 4-bit",
                "repo": "openbmb/MiniCPM5-2B-MLX",
                "link": "https://huggingface.co/openbmb/MiniCPM5-2B-MLX",
                "paramsB": 2.5,
                "sizeGb": 1.4,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding"],
                "note": "Official MLX 4-bit (llama architecture, stock mlx-lm). 1.4 GB.",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-09",
            },
            {
                "id": "openbmb/MiniCPM5-2B-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "MiniCPM5 2B GGUF",
                "repo": "openbmb/MiniCPM5-2B-GGUF",
                "link": "https://huggingface.co/openbmb/MiniCPM5-2B-GGUF",
                "paramsB": 2.5,
                "sizeGb": 1.6,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "MiniCPM5-2B-Q4_K_M.gguf",
                "capabilities": ["reasoning", "coding"],
                "note": "Official Q4_K_M, 1.6 GB — runs on CPU. Only the pinned quant downloads.",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-09",
            },
            {
                "id": "openbmb/MiniCPM5-2B",
                "licence": licences.APACHE_2_0,
                "name": "MiniCPM5 2B (BF16)",
                "repo": "openbmb/MiniCPM5-2B",
                "link": "https://huggingface.co/openbmb/MiniCPM5-2B",
                "paramsB": 2.5,
                "sizeGb": 5.0,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["reasoning", "coding"],
                "note": "Official BF16 weights (Apache 2.0).",
                "contextWindow": "128K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-09",
            },
        ],
        "readme": [
            "MiniCPM5-15B-A2.5B is a 15B mixture of experts with 2.5B active and a 512K context; its 4-bit builds are about 9 GB.",
            "MiniCPM5-2B is a 2.5B dense edge model with 128K context.",
            "Official MLX 4-bit (1.4 GB) and GGUF Q4_K_M (1.6 GB) builds run on any laptop.",
        ],
    },
    {
        "id": "kolibri-1",
        "name": "Bienenelfe",
        "provider": "Aleph Alpha",
        "headline": "Germany's sovereign open-weight reasoning MoE — German and English, Apache 2.0.",
        "summary": "Oct 2026 Bienenelfe (was Kolibri-1): 78B mixture-of-experts with 3.5B active per token, 24% German training data, 256K context.",
        "description": (
            "Bienenelfe (released as Kolibri 1, since renamed by Aleph Alpha) is Aleph Alpha's October 2026 open-weight reasoning model: 78B parameters in 50 MoE "
            "layers (384 experts, 6 routed plus 1 shared, about 3.5B active per token), a 4:1 mix of "
            "sliding-window and global attention, and a tokenizer tuned to German word structure. It handles "
            "German and English only. Reasoning effort (none, low, medium, high) is set per request and tool "
            "calls use the Hermes format. Apache 2.0. The MLX builds here are community conversions of the "
            "official FP8 weights."
        ),
        "updatedLabel": "Released Oct 2026",
        "popularityLabel": "New release",
        "likesLabel": "Aleph Alpha · community MLX",
        "badges": ["German", "Reasoning", "Tool use", "Apache 2.0"],
        "capabilities": ["reasoning", "coding", "tool-use"],
        "defaultVariantId": "velaia/Kolibri-1-MLX-4bit",
        "variants": [
            {
                "id": "velaia/Kolibri-1-MLX-4bit",
                "licence": licences.APACHE_2_0,
                "name": "Bienenelfe MLX 4-bit",
                "repo": "velaia/Kolibri-1-MLX-4bit",
                "link": "https://huggingface.co/velaia/Kolibri-1-MLX-4bit",
                "paramsB": 78.1,
                "sizeGb": 44.3,
                "estimatedMemoryGb": 48.0,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "tool-use"],
                "note": (
                    (
                        "Unofficial MLX conversion of the official FP8 weights (experts and attention 4-bit, embeddings and "
                        "head 8-bit). Needs a 64 GB Mac: about 48 GB peak at a 4K-token prompt."
                    )
                ),
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-10",
            },
            {
                "id": "velaia/Kolibri-1-MLX-3bit",
                "licence": licences.APACHE_2_0,
                "name": "Bienenelfe MLX 3-bit",
                "repo": "velaia/Kolibri-1-MLX-3bit",
                "link": "https://huggingface.co/velaia/Kolibri-1-MLX-3bit",
                "paramsB": 78.1,
                "sizeGb": 34.9,
                "estimatedMemoryGb": 39.0,
                "format": "MLX",
                "quantization": "3-bit",
                "capabilities": ["reasoning", "coding", "tool-use"],
                "note": (
                    "Same conversion with 3-bit experts; the converter's perplexity check is close to 4-bit. "
                    "Fits a 48 GB Mac after raising the GPU memory limit "
                    "(sudo sysctl iogpu.wired_limit_mb=40960, resets on reboot)."
                ),
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-10",
            },
            {
                "id": "velaia/Kolibri-1-MLX-2bit",
                "licence": licences.APACHE_2_0,
                "name": "Bienenelfe MLX 2-bit",
                "repo": "velaia/Kolibri-1-MLX-2bit",
                "link": "https://huggingface.co/velaia/Kolibri-1-MLX-2bit",
                "paramsB": 78.1,
                "sizeGb": 25.5,
                "estimatedMemoryGb": 30.0,
                "format": "MLX",
                "quantization": "2-bit",
                "capabilities": ["reasoning", "coding", "tool-use"],
                "note": "2-bit experts for 36 GB Macs; expect a visible quality drop against 3- and 4-bit.",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-10",
            },
            {
                "id": "bartowski/Kolibri-1-GGUF-q3km",
                "licence": licences.APACHE_2_0,
                "name": "Bienenelfe GGUF Q3_K_M",
                "repo": "bartowski/Kolibri-1-GGUF",
                "link": "https://huggingface.co/bartowski/Kolibri-1-GGUF",
                "paramsB": 78.0,
                "sizeGb": 37.6,
                "format": "GGUF",
                "quantization": "Q3_K_M",
                "ggufFile": "Kolibri-1-Q3_K_M.gguf",
                "capabilities": ["reasoning", "tool-use", "multilingual"],
                "note": (
                    "llama.cpp build of Bienenelfe (kolibri1 is in the bundled llama.cpp from b11786), so it "
                    "also runs on Windows and Linux. The repo has quants from IQ1_S (17.6 GB) to Q8_0 (83 GB). "
                    "Apache 2.0."
                ),
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-10",
            },
        ],
        "readme": [
            "Bienenelfe (formerly Kolibri 1) is Aleph Alpha's open-weight reasoning model for German and English: 78B total, 3.46B active per token, Apache 2.0.",
            "The Thinking control in the chat composer drives it: Off turns reasoning off, Low / Med / High set the effort in the chat template.",
            "mlx-lm has no kolibri1 architecture yet (ml-explore/mlx-lm#1945), so ChaosEngineAI carries the model code itself and these builds load on Apple Silicon today.",
            "No GGUF or CUDA build is offered yet: llama.cpp has no kolibri1 support, and vLLM needs Aleph Alpha's plugin plus about 78 GB of GPU memory.",
            "The MLX builds are unofficial conversions of Aleph Alpha's FP8 weights by a community member; the quality figures in their cards are theirs, and the benchmark scores in Aleph Alpha's own card are vendor-run.",
        ],
    },
    {
        "id": "flint",
        "name": "Flint",
        "provider": "Recursive",
        "headline": "Coding-agent MoE: 39.8B total, 2.5B active, 256K context, Apache 2.0.",
        "summary": "Flint 1.1 (Dec 2026) and the October release: reasoning and tool use for investigating repos, fixing bugs and writing tests.",
        "description": (
            "Flint is Recursive's October 2026 open-weight mixture-of-experts model for coding agents: 49 layers "
            "(2 dense, 47 MoE with 256 experts and 6 routed per token), 35 sliding-window and 14 full-attention "
            "layers, 262,144-token context. Recursive reports 54.9% on Terminal-Bench 2.1 and 74.2% on "
            "SWE-bench Verified for it, and 64.5% and 76.6% for Flint 1.1, the December update with far fewer "
            "tool-call mistakes (all vendor-run). Recommended sampling: temperature 1.0, top-p 0.95, top-k 20; "
            "give hard problems at least 32K output tokens. Apache 2.0."
        ),
        "updatedLabel": "Updated Dec 2026",
        "popularityLabel": "New release",
        "likesLabel": "Recursive official",
        "badges": ["Coding", "Agents", "Reasoning", "Tool use", "Apache 2.0"],
        "capabilities": ["coding", "agents", "reasoning", "tool-use"],
        "defaultVariantId": "ggml-org/Flint-v1.1-GGUF",
        "variants": [
            {
                "id": "ggml-org/Flint-v1.1-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Flint 1.1 GGUF Q4_K_M",
                "repo": "ggml-org/Flint-v1.1-GGUF",
                "link": "https://huggingface.co/ggml-org/Flint-v1.1-GGUF",
                "paramsB": 39.8,
                "activeParamsB": 2.5,
                "sizeGb": 23.4,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Flint-v1.1-Q4_K_M.gguf",
                "measuredGpuGb": 22.4,  # RTX 4090, native Linux, b13171, 8,192 context, f16 KV
                "measuredGpuTokS": 169.0,
                "capabilities": ["coding", "agents", "reasoning", "tool-use"],
                "note": (
                    "The December update of Flint, text only. 23.4 GB: on a 24 GB card part of the experts stays in system RAM. "
                    "It always thinks before it answers, also with Thinking off."
                ),
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-12",
            },
            {
                "id": "lmstudio-community/flint-v1.1-MLX-4bit",
                "licence": licences.APACHE_2_0,
                "name": "Flint 1.1 MLX 4-bit",
                "repo": "lmstudio-community/flint-v1.1-MLX-4bit",
                "link": "https://huggingface.co/lmstudio-community/flint-v1.1-MLX-4bit",
                "paramsB": 39.8,
                "activeParamsB": 2.5,
                "sizeGb": 22.4,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["coding", "agents", "reasoning", "tool-use"],
                "note": (
                    "Flint 1.1 for Apple silicon through mlx-vlm; 36 GB of memory or more."
                ),
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-12",
            },
            {
                "id": "RecursiveSI/flint-int4-gguf",
                "licence": licences.APACHE_2_0,
                "name": "Flint INT4 GGUF (official)",
                "repo": "RecursiveSI/flint-int4-gguf",
                "link": "https://huggingface.co/RecursiveSI/flint-int4-gguf",
                "paramsB": 39.8,
                "sizeGb": 26.0,
                "estimatedMemoryGb": 40.0,
                "format": "GGUF",
                "quantization": "Q4_1",
                "ggufFile": "flint-int4-q4_1.gguf",
                "capabilities": ["coding", "agents", "reasoning", "tool-use"],
                "note": (
                    "Recursive's own Q4_1 export of the trained INT4 codes, built for Apple Silicon with Metal (48 GB or more of unified memory). Needs llama.cpp b11810 or newer, which ships with this release. Only this quant downloads."
                ),
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-10",
            },
            {
                "id": "bartowski/RecursiveSI_flint-GGUF-q4km",
                "licence": licences.APACHE_2_0,
                "name": "Flint GGUF Q4_K_M",
                "repo": "bartowski/RecursiveSI_flint-GGUF",
                "link": "https://huggingface.co/bartowski/RecursiveSI_flint-GGUF",
                "paramsB": 39.8,
                "sizeGb": 25.3,
                "estimatedMemoryGb": 40.0,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "RecursiveSI_flint-Q4_K_M.gguf",
                "capabilities": ["coding", "agents", "reasoning", "tool-use"],
                "note": (
                    'Community K-quant build for Windows and Linux (CUDA or CPU) as well as Macs. The repo has quants from IQ2_XXS (12 GB) to Q8_0 (42 GB).'
                ),
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-10",
            },
        ],
        "readme": [
            "Flint is Recursive's coding-agent model: 39.8B total, about 2.5B active per token, Apache 2.0.",
            "These rows run through llama.cpp (b11810 or newer). Reasoning arrives on the separate reasoning channel; keep it in the history.",
            "On a Mac the MLX 4-bit build of Flint 1.1 loads through mlx-vlm. Recursive's own MLX INT4 of the October release (22.6 GB) is not listed: it stores its embeddings in a layout of its own.",
            "The BF16 checkpoint (80 GB) needs Recursive's SGLang kit and one H200 or B300 class GPU; it is not listed.",
            "Benchmark scores in the model card are vendor-run.",
        ],
    },
    {
        "id": "devstral-small",
        "name": "Devstral Small",
        "provider": "Mistral AI",
        "headline": "Agentic coding model family tuned for software engineering tasks.",
        "summary": "Best when the conversation is code-heavy and you want a thread-specific model for repo work.",
        "description": (
            "Devstral focuses on software engineering workflows and tool-using assistants. "
            "The GGUF release is directly usable, and the BF16 release can feed conversion-oriented setups."
        ),
        "updatedLabel": "Updated 3 weeks ago",
        "popularityLabel": "Trending with coding users",
        "likesLabel": "Mistral official",
        "badges": ["Coding", "Agents", "Tool use"],
        "capabilities": ["coding", "agents", "tool-use"],
        "defaultVariantId": "mistralai/Devstral-Small-2507_gguf",
        "variants": [
            {
                "id": "mistralai/Devstral-Small-2507_gguf",
                "licence": licences.APACHE_2_0,
                "name": "Devstral Small 2507 GGUF",
                "repo": "mistralai/Devstral-Small-2507_gguf",
                "link": "https://huggingface.co/mistralai/Devstral-Small-2507_gguf",
                "paramsB": 24.0,
                "sizeGb": 15.7,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Devstral-Small-2507-Q4_K_M.gguf",
                "capabilities": ["coding", "agents", "tool-use"],
                "note": "Direct GGUF path for local coding threads and repo-centric workflows.",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2025-07",
            },
            {
                "id": "mistralai/Devstral-Small-2507",
                "licence": licences.APACHE_2_0,
                "name": "Devstral Small 2507 BF16",
                "repo": "mistralai/Devstral-Small-2507",
                "link": "https://huggingface.co/mistralai/Devstral-Small-2507",
                "paramsB": 24.0,
                "sizeGb": 47.1,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["coding", "agents", "tool-use"],
                "note": "Official BF16 weights for conversion-oriented local setups. The download is 94.3 GB: the repository holds the weights twice.",
                "contextWindow": "128K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2025-07",
            },
        ],
        "readme": [
            "Devstral is tuned for software engineering and tool-using workflows.",
            "Use the GGUF variant when you want the quickest path into local code threads.",
            "Use the BF16 repo when you want to convert into an MLX artifact instead of running GGUF.",
        ],
    },
    {
        "id": "qwen3-coder",
        "name": "Qwen3 Coder",
        "provider": "Qwen",
        "headline": "Code-specialised Qwen3 with strong agentic and tool-use support.",
        "summary": "Large official coding checkpoint with BF16 and FP8 repos for high-end local and server workflows.",
        "description": (
            "Qwen3 Coder is optimised for software engineering workflows with agentic tool use, "
            "large context windows, and configurable thinking depth. Great for local coding assistants."
        ),
        "updatedLabel": "Updated Feb 2026",
        "popularityLabel": "639k downloads",
        "likesLabel": "1.3k likes",
        "badges": ["Coding", "Agents", "Tool-use"],
        "capabilities": ["coding", "agents", "tool-use", "reasoning", "thinking"],
        "defaultVariantId": "Qwen/Qwen3-Coder-Next-FP8",
        "variants": [
            {
                "id": "Qwen/Qwen3-Coder-Next",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3 Coder Next BF16",
                "repo": "Qwen/Qwen3-Coder-Next",
                "link": "https://huggingface.co/Qwen/Qwen3-Coder-Next",
                "paramsB": 75.0,
                "sizeGb": 159.4,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["coding", "agents", "tool-use", "reasoning", "thinking"],
                "note": "Full official Qwen3 Coder Next checkpoint for very high-memory workstations and servers.",
                "contextWindow": "256K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-02",
            },
            {
                "id": "Qwen/Qwen3-Coder-Next-FP8",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3 Coder Next FP8",
                "repo": "Qwen/Qwen3-Coder-Next-FP8",
                "link": "https://huggingface.co/Qwen/Qwen3-Coder-Next-FP8",
                "paramsB": 75.0,
                "sizeGb": 80.4,
                "format": "Transformers",
                "quantization": "FP8",
                "capabilities": ["coding", "agents", "tool-use", "reasoning", "thinking"],
                "note": "Smaller official FP8 repo for the same Qwen3 Coder Next family when you want the lighter download.",
                "contextWindow": "256K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-02",
            },
            # FU-041 (2026-05-10): community MLX 4-bit conversion of the
            # Qwen3-Next architecture (qwen3_next, sparse MoE w/ 512
            # experts, ~3B active per token, hidden_size=2048). Without
            # this variant the library matcher in src/utils/library.ts
            # fuzzy-matched a local ``Qwen3-Coder-Next-MLX-4bit`` install
            # to the unrelated ``mlx-community/Qwen3.6-27B-4bit`` (dense
            # 27B Coder, completely different arch — hidden_size=5120,
            # no MoE), which then surfaced the wrong canonicalRepo into
            # the runtime snapshot, picked up the wrong capability set,
            # and routed DFlash lookups to the wrong drafter. Adding the
            # variant explicitly lets the matcher score 80+ on an exact
            # repo-path substring hit instead of falling back to the
            # closest-quant-and-format match.
            {
                "id": "lmstudio-community/Qwen3-Coder-Next-MLX-4bit",
                "licence": licences.APACHE_2_0,
                "name": "Qwen3 Coder Next MLX 4-bit",
                "repo": "lmstudio-community/Qwen3-Coder-Next-MLX-4bit",
                "link": "https://huggingface.co/lmstudio-community/Qwen3-Coder-Next-MLX-4bit",
                # 80B total params, ~3B active per token; the on-disk
                # 4-bit conversion fits ~45 GB.
                "paramsB": 80.0,
                "sizeGb": 45.0,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["coding", "agents", "tool-use", "reasoning", "thinking"],
                "note": "Community MLX 4-bit conversion of the Qwen3-Next MoE coder for Apple Silicon — fastest local launch path.",
                "contextWindow": "262K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
        ],
        "readme": [
            "Qwen3 Coder Next is purpose-built for software engineering with function calling and agentic workflows.",
            "Choose the FP8 repo when you want the lighter official download; choose BF16 when you want the full checkpoint.",
            "These official Next repos replace the older provisional 8B and 32B catalog placeholders.",
        ],
    },
    {
        "id": "qwen-2-5",
        "name": "Qwen 2.5",
        "provider": "Qwen",
        "headline": "Versatile general-purpose family with chat, coding, and multilingual variants.",
        "summary": "Mature, well-tested family spanning 0.5B to 72B with strong community support.",
        "description": (
            "Qwen 2.5 is a proven workhorse family that covers everything from tiny edge models "
            "to large multilingual reasoners. Excellent GGUF availability in the community."
        ),
        "updatedLabel": "Updated 2 weeks ago",
        "popularityLabel": "890k downloads",
        "likesLabel": "156 likes",
        "badges": ["Popular", "Coding", "Multilingual"],
        "capabilities": ["chat", "coding", "multilingual", "reasoning", "tool-use"],
        "defaultVariantId": "Qwen/Qwen2.5-7B-Instruct",
        "variants": [
            {
                "id": "Qwen/Qwen2.5-3B-Instruct",
                "licence": licences.QWEN_RESEARCH,
                "name": "Qwen 2.5 3B Instruct",
                "repo": "Qwen/Qwen2.5-3B-Instruct",
                "link": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct",
                "paramsB": 3.0,
                "sizeGb": 6.2,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["chat", "coding", "multilingual"],
                "note": "Ultra-compact variant for quick prototyping and edge deployments.",
                "contextWindow": "128K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2024-09",
            },
            {
                "id": "Qwen/Qwen2.5-7B-Instruct",
                "licence": licences.APACHE_2_0,
                "name": "Qwen 2.5 7B Instruct",
                "repo": "Qwen/Qwen2.5-7B-Instruct",
                "link": "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct",
                "paramsB": 7.0,
                "sizeGb": 15.2,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["chat", "coding", "reasoning", "multilingual"],
                "note": "Well-rounded 7B for general chat and coding on 16GB+ machines.",
                "contextWindow": "128K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2024-09",
            },
            {
                "id": "Qwen/Qwen2.5-Coder-7B-Instruct",
                "licence": licences.APACHE_2_0,
                "name": "Qwen 2.5 Coder 7B",
                "repo": "Qwen/Qwen2.5-Coder-7B-Instruct",
                "link": "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct",
                "paramsB": 7.0,
                "sizeGb": 15.2,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["coding", "tool-use", "agents"],
                "note": "Code-focused 7B with function calling and agentic support.",
                "contextWindow": "128K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2024-11",
            },
            {
                "id": "Qwen/Qwen2.5-32B-Instruct",
                "licence": licences.APACHE_2_0,
                "name": "Qwen 2.5 32B Instruct",
                "repo": "Qwen/Qwen2.5-32B-Instruct",
                "link": "https://huggingface.co/Qwen/Qwen2.5-32B-Instruct",
                "paramsB": 32.0,
                "sizeGb": 65.5,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["chat", "coding", "reasoning", "multilingual", "tool-use"],
                "note": "Large Qwen 2.5 for workstation setups needing quality and breadth.",
                "contextWindow": "128K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2024-09",
            },
        ],
        "readme": [
            "Qwen 2.5 is a mature, well-supported family with extensive community GGUF availability.",
            "The Coder variant is specialised for software engineering and function calling.",
        ],
    },
    {
        "id": "llama-3-3",
        "name": "Llama 3.3",
        "provider": "Meta",
        "headline": "Meta's flagship open-weight model with strong reasoning and multilingual support.",
        "summary": "High-quality 70B distilled into efficient variants. Industry standard for local inference.",
        "description": (
            "Llama 3.3 brings Meta's strongest open-weight reasoning to local hardware. "
            "The 70B is the gold standard; community quantisations make it accessible on Apple Silicon."
        ),
        "updatedLabel": "Updated 3 weeks ago",
        "popularityLabel": "1.2M downloads",
        "likesLabel": "312 likes",
        "badges": ["Popular", "Reasoning", "Multilingual"],
        "capabilities": ["chat", "reasoning", "coding", "multilingual", "tool-use"],
        "defaultVariantId": "meta-llama/Llama-3.3-70B-Instruct",
        "variants": [
            {
                "id": "meta-llama/Llama-3.3-70B-Instruct",
                "licence": licences.as_gated(licences.LLAMA_3_3),
                "name": "Llama 3.3 70B Instruct",
                "repo": "meta-llama/Llama-3.3-70B-Instruct",
                "link": "https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct",
                "paramsB": 70.0,
                "sizeGb": 141.1,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["chat", "reasoning", "coding", "multilingual", "tool-use"],
                "note": "Full 70B for 128GB+ machines. Highest quality open-weight reasoning. The download is 282.3 GB: the repository holds the weights twice.",
                "contextWindow": "128K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2024-12",
            },
            {
                "id": "mlx-community/Llama-3.3-70B-Instruct-4bit",
                "licence": licences.LLAMA_3_3,
                "name": "Llama 3.3 70B MLX 4-bit",
                "repo": "mlx-community/Llama-3.3-70B-Instruct-4bit",
                "link": "https://huggingface.co/mlx-community/Llama-3.3-70B-Instruct-4bit",
                "paramsB": 70.0,
                "sizeGb": 40.0,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["chat", "reasoning", "coding", "multilingual", "tool-use"],
                "note": "4-bit quantisation for 64GB machines. Good quality/size tradeoff.",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2024-12",
            },
        ],
        "readme": [
            "Llama 3.3 is Meta's strongest open-weight model, widely used as a benchmark.",
            "The 4-bit MLX variant fits on 64GB Apple Silicon with room for context.",
        ],
    },
    {
        "id": "phi-4",
        "name": "Phi 4",
        "provider": "Microsoft",
        "headline": "Compact reasoning models with strong STEM and coding performance.",
        "summary": "Small-but-capable family that punches above its weight on reasoning benchmarks.",
        "description": (
            "Phi 4 delivers impressive reasoning and STEM performance in compact sizes. "
            "Great for resource-constrained setups that need quality reasoning."
        ),
        "updatedLabel": "Updated 2 weeks ago",
        "popularityLabel": "420k downloads",
        "likesLabel": "89 likes",
        "badges": ["Reasoning", "Compact", "STEM"],
        "capabilities": ["reasoning", "coding", "chat", "multilingual"],
        "defaultVariantId": "microsoft/phi-4",
        "variants": [
            {
                "id": "microsoft/phi-4",
                "licence": licences.MIT,
                "name": "Phi 4 14B",
                "repo": "microsoft/phi-4",
                "link": "https://huggingface.co/microsoft/phi-4",
                "paramsB": 14.0,
                "sizeGb": 29.3,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["reasoning", "coding", "chat"],
                "note": "14B model that rivals much larger models on STEM and reasoning tasks.",
                "contextWindow": "16K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2024-12",
            },
            {
                "id": "mlx-community/phi-4-4bit",
                "licence": licences.MIT,
                "name": "Phi 4 14B MLX 4-bit",
                "repo": "mlx-community/phi-4-4bit",
                "link": "https://huggingface.co/mlx-community/phi-4-4bit",
                "paramsB": 14.0,
                "sizeGb": 8.5,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "chat"],
                "note": "Compact 4-bit variant that runs well on 16GB machines.",
                "contextWindow": "16K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2025-01",
            },
        ],
        "readme": [
            "Phi 4 punches above its weight on reasoning and STEM benchmarks.",
            "The 4-bit MLX variant is one of the best options for 16GB MacBooks.",
        ],
    },
    {
        "id": "mistral-nemo",
        "name": "Mistral Nemo",
        "provider": "Mistral AI",
        "headline": "12B general-purpose model with strong multilingual and tool-use support.",
        "summary": "Compact Mistral model designed for efficient local deployment with broad capabilities.",
        "description": (
            "Mistral Nemo is a 12B model co-developed with NVIDIA, optimised for local inference "
            "with strong multilingual support and function calling."
        ),
        "updatedLabel": "Updated 1 month ago",
        "popularityLabel": "650k downloads",
        "likesLabel": "128 likes",
        "badges": ["Multilingual", "Tool-use"],
        "capabilities": ["chat", "multilingual", "tool-use", "coding", "reasoning"],
        "defaultVariantId": "mistralai/Mistral-Nemo-Instruct-2407",
        "variants": [
            {
                "id": "mistralai/Mistral-Nemo-Instruct-2407",
                "licence": licences.APACHE_2_0,
                "name": "Mistral Nemo 12B Instruct",
                "repo": "mistralai/Mistral-Nemo-Instruct-2407",
                "link": "https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407",
                "paramsB": 12.0,
                "sizeGb": 24.5,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["chat", "multilingual", "tool-use", "coding"],
                "note": "12B all-rounder with excellent multilingual and function calling support. The download is 49.0 GB: the repository holds the weights twice.",
                "contextWindow": "128K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2024-07",
            },
        ],
        "readme": [
            "Mistral Nemo is a compact all-rounder with strong multilingual and tool-use support.",
            "Co-developed with NVIDIA for efficient local deployment.",
        ],
    },
    {
        # Frontier sparse-MoE family (DeepseekV4ForCausalLM, 256 routed experts
        # / 6 active, 1M context via YaRN, baked-in MTP head -> speculative
        # decoding). Text-only. Listed for discovery awareness — even the
        # "small" Flash variant is 154 GB at 4-bit, so these target top-end
        # desktops / workstations, not laptops.
        "id": "deepseek-v4",
        "name": "DeepSeek V4",
        "provider": "DeepSeek",
        "headline": "Frontier MoE reasoning + agentic coding; the Flash variant is the local-viable one.",
        "summary": "DeepSeek V4 Flash (284B, ~13B active) for top-end desktops, served by the TensorFold engine (stock mlx-lm does not read deepseek_v4).",
        "description": (
            "DeepSeek V4 is a sparse Mixture-of-Experts family (256 routed experts, ~6 active per token) "
            "with 1M-token context via YaRN and a baked-in MTP head for speculative decoding. V4-Flash "
            "activates ~13B of 284B total parameters; V4-Pro is the 1.6T flagship. Text-only, MIT-licensed."
        ),
        "updatedLabel": "Released 2026",
        "popularityLabel": "Frontier family",
        "likesLabel": "DeepSeek official",
        "badges": ["Reasoning", "Coding", "Agents", "Long context"],
        "capabilities": ["reasoning", "coding", "agents", "tool-use"],
        "defaultVariantId": "mlx-community/DeepSeek-V4-Flash-4bit",
        "variants": [
            {
                "id": "mlx-community/DeepSeek-V4-Flash-4bit",
                "licence": licences.MIT,
                "name": "DeepSeek V4 Flash MLX 4-bit",
                "repo": "mlx-community/DeepSeek-V4-Flash-4bit",
                "link": "https://huggingface.co/mlx-community/DeepSeek-V4-Flash-4bit",
                "paramsB": 284.0,
                "sizeGb": 151.5,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "estimatedMemoryGb": 165.0,
                "note": (
                    "MoE 284B / ~13B active. Stock mlx-lm cannot load deepseek_v4; this 4-bit checkpoint runs on "
                    "the TensorFold engine, which needs a Mac with 256 GB of memory (about 151 GiB stays "
                    "resident). Drafts with the Vontra DSpark head (10.7 GB, fetched on first load)."
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "tensorfold",
                "releaseDate": "2026-04",
            },
        ],
        "readme": [
            "DeepSeek V4 is a sparse-MoE family with 1M-token context and baked-in MTP heads for speculative decoding.",
            "V4-Flash (284B / ~13B active) is the local-viable variant: the mlx-community 4-bit conversion is ~154 GB and runs on M3/M4 Ultra-class unified memory.",
            "V4-Pro (1.6T) is listed for awareness; it targets multi-GPU clusters rather than a single desktop.",
        ],
    },
    {
        # Frontier sparse-MoE family (GlmMoeDsa arch, 256 routed experts / 8
        # active, ~200K context). Text-only. Z.ai / Tsinghua. Listed for
        # discovery awareness — even 4-bit GGUF is ~515 GB, so this is a
        # cluster / very-high-end-workstation family, not a laptop one.
        "id": "glm-5",
        "name": "GLM-5",
        "provider": "Z.ai",
        "headline": "Z.ai / Tsinghua frontier MoE — agentic coding rivaling closed frontier models.",
        "summary": "GLM-5 / GLM-5.1 sparse MoE (256 experts), ~200K context. Frontier-scale — top-end hardware only.",
        "description": (
            "GLM-5 is a large sparse Mixture-of-Experts model (GlmMoeDsa architecture, 256 routed experts, "
            "8 active per token) with ~200K context. GLM-5.1 is the refined release. Strong agentic coding "
            "and reasoning. Text-only, open weights — frontier-scale, so even a 4-bit GGUF is ~500 GB."
        ),
        "updatedLabel": "Released 2026",
        "popularityLabel": "Frontier family",
        "likesLabel": "Z.ai official",
        "badges": ["Coding", "Reasoning", "Agents", "Long context"],
        "capabilities": ["reasoning", "coding", "agents", "tool-use"],
        "defaultVariantId": "unsloth/GLM-5.1-GGUF",
        "variants": [
            {
                "id": "unsloth/GLM-5.1-GGUF",
                "licence": licences.MIT,
                "name": "GLM-5.1 GGUF",
                "repo": "unsloth/GLM-5.1-GGUF",
                "link": "https://huggingface.co/unsloth/GLM-5.1-GGUF",
                "paramsB": 735.0,
                "sizeGb": 515.0,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "UD-Q4_K_M/GLM-5.1-UD-Q4_K_M-00001-of-00011.gguf",
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "note": "Q4_K_M ~515 GB; the same repo ships smaller UD-IQ2 quants down to ~250 GB. Frontier-scale llama.cpp run.",
                "contextWindow": "200K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-05",
            },
            {
                "id": "mlx-community/GLM-5.1-MXFP4-Q8",
                "licence": licences.MIT,
                "name": "GLM-5.1 MLX MXFP4",
                "repo": "mlx-community/GLM-5.1-MXFP4-Q8",
                "link": "https://huggingface.co/mlx-community/GLM-5.1-MXFP4-Q8",
                "paramsB": 735.0,
                "sizeGb": 449.0,
                "format": "MLX",
                "quantization": "MXFP4",
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "note": "MXFP4 MoE quant for Apple Silicon — ~450 GB unified memory.",
                "contextWindow": "200K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-05",
            },
            {
                "id": "zai-org/GLM-5.1",
                "licence": licences.MIT,
                "name": "GLM-5.1 (BF16)",
                "repo": "zai-org/GLM-5.1",
                "link": "https://huggingface.co/zai-org/GLM-5.1",
                "paramsB": 735.0,
                "sizeGb": 1507.0,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "note": "Official BF16 weights — convert / quantize locally or run on a multi-GPU box.",
                "contextWindow": "200K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-05",
            },
            {
                "id": "zai-org/GLM-5",
                "licence": licences.MIT,
                "name": "GLM-5 (BF16)",
                "repo": "zai-org/GLM-5",
                "link": "https://huggingface.co/zai-org/GLM-5",
                "paramsB": 735.0,
                "sizeGb": 1507.0,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "note": "Initial GLM-5 release; GLM-5.1 is the refined follow-up — prefer it unless reproducing a baseline.",
                "contextWindow": "200K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-04",
            },
        ],
        "readme": [
            "GLM-5 is Z.ai / Tsinghua's frontier sparse-MoE family (GlmMoeDsa, 256 experts / 8 active), strong on agentic coding.",
            "GLM-5.1 is the refined release; unsloth + mlx-community publish GGUF and MXFP4 quants.",
            "Frontier-scale: a 4-bit GGUF is ~515 GB, so this family targets clusters and very-high-end workstations.",
        ],
    },
    {
        # GLM-5.3-Flash (``glm5_next``) — no shipped runtime loads it except
        # TensorFold's Mac engine, which serves Vontra's MLX 4-bit + MTP
        # conversion on a 256 GB Mac. Everything here (repo name, ~170 GiB of
        # weights, the 256 GB requirement, MTP drafting) comes from
        # TensorFold's GLM-5.3-Flash recipe; the Hub was not reachable when the
        # row was added, so parameter count and context window are left
        # unstated (the recipe only shows 262,144-token contexts being accepted,
        # hence "256K") — re-check on the first real download.
        "id": "glm-5-3-flash",
        "name": "GLM-5.3-Flash",
        "provider": "Z.ai",
        "headline": "Z.ai's Flash-tier GLM — runs locally only on the TensorFold engine, on 256 GB Macs.",
        "summary": "GLM-5.3-Flash (glm5_next): MTP-drafted MoE served by TensorFold on a 256 GB Mac; about 170 GiB of 4-bit weights.",
        "description": (
            "GLM-5.3-Flash is a sparse Mixture-of-Experts model on Z.ai's glm5_next architecture with a built-in "
            "MTP head. No MLX or llama.cpp path the app ships can load it; TensorFold's Mac engine reads Vontra's "
            "4-bit conversion (about 170 GiB of weights) on a Mac with 256 GB of memory and verifies every MTP "
            "draft exactly, so replies match serial decoding."
        ),
        "updatedLabel": "Tracked via TensorFold",
        "popularityLabel": "Workstation class",
        "likesLabel": "Z.ai",
        "badges": ["Reasoning", "Coding", "Agents", "256 GB Mac"],
        "capabilities": ["reasoning", "coding", "agents", "tool-use"],
        "defaultVariantId": "Vontra/GLM-5.3-Flash-MLX-4bit-MTP",
        "variants": [
            {
                "id": "Vontra/GLM-5.3-Flash-MLX-4bit-MTP",
                "licence": licences.MIT,
                "name": "GLM-5.3-Flash MLX 4-bit (TensorFold)",
                "repo": "Vontra/GLM-5.3-Flash-MLX-4bit-MTP",
                "link": "https://huggingface.co/Vontra/GLM-5.3-Flash-MLX-4bit-MTP",
                "paramsB": 0.0,
                "sizeGb": 181.7,
                "estimatedMemoryGb": 185.0,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "note": (
                    "Runs only on the TensorFold engine, on a Mac with 256 GB of memory (169.2 GiB of weights). "
                    "Drafts with the checkpoint's MTP head. Install TensorFold from the launch settings."
                ),
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "tensorfold",
            },
        ],
        "readme": [
            "GLM-5.3-Flash is Z.ai's Flash-tier sparse-MoE model on the glm5_next architecture, with an MTP head for speculative decoding.",
            "It loads only through the TensorFold engine, and only on Macs with 256 GB of memory — the 4-bit weights alone are about 170 GiB.",
            "TensorFold verifies every draft against the target model, so speculative decoding changes speed, not output.",
        ],
    },
    {
        # MiniMax M2.7 — frontier-scale sparse MoE (MiniMaxM2ForCausalLM, 256 routed
        # experts / 8 active, 200K context). FP8 total 230 GB; text-only.
        # Strong on long-context reasoning and character consistency.
        # Community GGUF: unsloth/MiniMax-M2.7-GGUF. MLX: mlx-community/MiniMax-M2.7-4bit-mxfp4.
        "id": "minimax-m2",
        "name": "MiniMax M2",
        "provider": "MiniMax",
        "headline": "MiniMax frontier MoE — 200K context, strong character consistency and long-context reasoning.",
        "summary": "MiniMax M2.7 — 256-expert sparse MoE, 200K context. Frontier-scale, top-end hardware only.",
        "description": (
            "MiniMax M2.7 is MiniMax's frontier sparse Mixture-of-Experts model (MiniMaxM2ForCausalLM, "
            "256 routed experts / 8 active per token) with 200K token context. "
            "Compared with M2.5, M2.7 adds strengthened character consistency and emotional intelligence. "
            "Text-only. Recommended inference params: temperature=1.0, top_p=0.95, top_k=40. "
            "Frontier-scale: the official FP8 weights are 230 GB; even a 4-bit GGUF is ~130 GB."
        ),
        "updatedLabel": "Released 2026",
        "popularityLabel": "Frontier family",
        "likesLabel": "MiniMax official",
        "badges": ["Reasoning", "Long context", "Agents", "Coding"],
        "capabilities": ["reasoning", "coding", "agents", "tool-use"],
        "defaultVariantId": "mlx-community/MiniMax-M2.7-4bit-mxfp4",
        "variants": [
            {
                "id": "mlx-community/MiniMax-M2.7-4bit-mxfp4",
                "licence": licences.MINIMAX_M2_7,
                "name": "MiniMax M2.7 MLX MXFP4",
                "repo": "mlx-community/MiniMax-M2.7-4bit-mxfp4",
                "link": "https://huggingface.co/mlx-community/MiniMax-M2.7-4bit-mxfp4",
                "paramsB": 240.0,
                "sizeGb": 120.0,
                "format": "MLX",
                "quantization": "MXFP4",
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "note": "MoE ~240B / ~10B active. MXFP4 MLX quant — ~120 GB unified memory (M3/M4 Ultra-class).",
                "contextWindow": "200K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-05",
            },
            {
                "id": "unsloth/MiniMax-M2.7-GGUF",
                "licence": licences.MINIMAX_M2_7,
                "name": "MiniMax M2.7 GGUF",
                "repo": "unsloth/MiniMax-M2.7-GGUF",
                "link": "https://huggingface.co/unsloth/MiniMax-M2.7-GGUF",
                "paramsB": 240.0,
                "sizeGb": 130.0,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "UD-Q4_K_M/MiniMax-M2.7-UD-Q4_K_M-00001-of-00004.gguf",
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "note": "Q4_K_M ~130 GB — needs a large-RAM workstation or multi-GPU box with NVLink.",
                "contextWindow": "200K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-05",
            },
            {
                "id": "MiniMaxAI/MiniMax-M2.7",
                "licence": licences.MINIMAX_M2_7,
                "name": "MiniMax M2.7 (FP8)",
                "repo": "MiniMaxAI/MiniMax-M2.7",
                "link": "https://huggingface.co/MiniMaxAI/MiniMax-M2.7",
                "paramsB": 240.0,
                "sizeGb": 230.2,
                "format": "Transformers",
                "quantization": "FP8",
                "capabilities": ["reasoning", "coding", "agents", "tool-use"],
                "note": "Official FP8 weights — convert to GGUF/MLX. Frontier-scale, 230 GB.",
                "contextWindow": "200K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-05",
            },
        ],
        "readme": [
            "MiniMax M2.7 is MiniMax's frontier sparse-MoE model (256 experts / 8 active), with 200K context.",
            "M2.7 improves on M2.5 with stronger character consistency and long-context reasoning.",
            "The mlx-community MXFP4 quant (~120 GB) is the Apple Silicon path; unsloth Q4_K_M GGUF (~130 GB) targets high-RAM Linux workstations.",
            "Frontier-scale — even 4-bit quantization requires 120+ GB of memory.",
        ],
    },
    {
        "id": "ornith-1",
        "name": "Ornith",
        "provider": "DeepReinforce",
        "headline": "Open-source agentic coding family that learns its own RL scaffold — 256K context.",
        "summary": "Ornith 1.0 / 1.5 — coding-focused models (9B dense, 35B + 397B MoE) post-trained on Qwen 3.5. 82.4 SWE-Bench Verified at flagship scale.",
        "description": (
            "Ornith-1.0 is DeepReinforce's open-source family built for agentic coding. Rather than "
            "training against a fixed human-designed harness, each model learns to generate the scaffold "
            "that guides its own solution search during reinforcement learning. Post-trained on the "
            "Qwen 3.5 foundation (Qwen3_5 / Qwen3_5Moe architectures), 262K (256K) token context, MIT "
            "licensed. Text-only — despite inheriting the Qwen 3.5 vision_config, DeepReinforce ships and "
            "documents these strictly as coding models. The 397B flagship posts 77.5 on Terminal-Bench 2.1 "
            "and 82.4 on SWE-Bench Verified (second only to Claude Opus 4.8 among open releases)."
        ),
        "updatedLabel": "Updated Aug 2026",
        "popularityLabel": "New release",
        "likesLabel": "DeepReinforce official",
        "badges": ["Coding", "Agents", "Long context", "Reasoning"],
        "capabilities": ["coding", "agents", "tool-use", "reasoning"],
        "defaultVariantId": "ornith-ai/Ornith-1.5-35B-A3B-GGUF",
        "variants": [
            {
                "id": "deepreinforce-ai/Ornith-1.0-9B-GGUF",
                "licence": licences.MIT,
                "name": "Ornith 1.0 9B GGUF",
                "repo": "deepreinforce-ai/Ornith-1.0-9B-GGUF",
                "link": "https://huggingface.co/deepreinforce-ai/Ornith-1.0-9B-GGUF",
                "paramsB": 9.4,
                "sizeGb": 5.6,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "ornith-1.0-9b-Q4_K_M.gguf",
                "capabilities": ["coding", "agents", "tool-use", "reasoning"],
                "note": "9B dense — the edge/laptop variant. Official Q4_K_M GGUF ~5.6 GB, runs anywhere.",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-06",
            },
            {
                "id": "deepreinforce-ai/Ornith-1.0-9B",
                "licence": licences.MIT,
                "name": "Ornith 1.0 9B (BF16)",
                "repo": "deepreinforce-ai/Ornith-1.0-9B",
                "link": "https://huggingface.co/deepreinforce-ai/Ornith-1.0-9B",
                "paramsB": 9.4,
                "sizeGb": 18.8,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["coding", "agents", "tool-use", "reasoning"],
                "note": "Official 9B BF16 weights — convert to MLX/GGUF on Apple Silicon. ~18.8 GB.",
                "contextWindow": "256K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-06",
            },
            {
                "id": "deepreinforce-ai/Ornith-1.0-35B-GGUF",
                "licence": licences.MIT,
                "name": "Ornith 1.0 35B GGUF",
                "repo": "deepreinforce-ai/Ornith-1.0-35B-GGUF",
                "link": "https://huggingface.co/deepreinforce-ai/Ornith-1.0-35B-GGUF",
                "paramsB": 35.1,
                "sizeGb": 21.2,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "ornith-1.0-35b-Q4_K_M.gguf",
                "capabilities": ["coding", "agents", "tool-use", "reasoning"],
                "note": "35B sparse MoE (256 experts / 8 active). Official Q4_K_M GGUF ~21.2 GB — the quality sweet spot, fits a 32 GB+ machine.",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-06",
            },
            {
                "id": "deepreinforce-ai/Ornith-1.0-35B-FP8",
                "licence": licences.MIT,
                "name": "Ornith 1.0 35B (FP8)",
                "repo": "deepreinforce-ai/Ornith-1.0-35B-FP8",
                "link": "https://huggingface.co/deepreinforce-ai/Ornith-1.0-35B-FP8",
                "paramsB": 35.1,
                "sizeGb": 37.7,
                "format": "Transformers",
                "quantization": "FP8",
                "capabilities": ["coding", "agents", "tool-use", "reasoning"],
                "note": "35B MoE FP8 — CUDA SM 8.9+ (Ada / Hopper) via vLLM. 38 GB.",
                "contextWindow": "256K",
                "launchMode": "convert",
                "backend": "vllm",
                "releaseDate": "2026-06",
            },
            {
                "id": "deepreinforce-ai/Ornith-1.0-397B-FP8",
                "licence": licences.MIT,
                "name": "Ornith 1.0 397B (FP8)",
                "repo": "deepreinforce-ai/Ornith-1.0-397B-FP8",
                "link": "https://huggingface.co/deepreinforce-ai/Ornith-1.0-397B-FP8",
                "paramsB": 397.0,
                "sizeGb": 397.0,
                "format": "Transformers",
                "quantization": "FP8",
                "capabilities": ["coding", "agents", "tool-use", "reasoning"],
                "note": "Flagship 397B sparse MoE (512 experts / 10 active). FP8 ~397 GB — multi-GPU / frontier hardware. 82.4 SWE-Bench Verified.",
                "contextWindow": "256K",
                "launchMode": "convert",
                "backend": "vllm",
                "releaseDate": "2026-06",
            },
            # Ornith 1.5 (Aug 2026, MIT). Same qwen3_5 / qwen3_5_moe
            # architecture as 1.0; the org moved deepreinforce-ai ->
            # ornith-ai (the 1.0 ids above still 307-redirect).
            {
                "id": "ornith-ai/Ornith-1.5-9B-MLX-4bit",
                "licence": licences.MIT,
                "name": "Ornith 1.5 9B MLX 4-bit",
                "repo": "ornith-ai/Ornith-1.5-9B-MLX-4bit",
                "link": "https://huggingface.co/ornith-ai/Ornith-1.5-9B-MLX-4bit",
                "paramsB": 9.7,
                "sizeGb": 5.1,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["coding", "agents", "tool-use", "reasoning"],
                "note": "Official MLX 4-bit (qwen3_5, stock mlx-lm). 5.1 GB.",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-08",
            },
            {
                "id": "ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit",
                "licence": licences.MIT,
                "name": "Ornith 1.5 35B A3B MLX 4-bit",
                "repo": "ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit",
                "link": "https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit",
                "paramsB": 36.0,
                "sizeGb": 19.5,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["coding", "agents", "tool-use", "reasoning"],
                "note": "Official MLX 4-bit MoE (qwen3_5_moe, ~3B active). 19.5 GB.",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-08",
            },
            {
                "id": "ornith-ai/Ornith-1.5-9B-GGUF",
                "licence": licences.MIT,
                "name": "Ornith 1.5 9B GGUF",
                "repo": "ornith-ai/Ornith-1.5-9B-GGUF",
                "link": "https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF",
                "paramsB": 9.7,
                "sizeGb": 5.8,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Ornith-1.5-9B-Q4_K_M.gguf",
                "capabilities": ["coding", "agents", "tool-use", "reasoning"],
                "note": "Official Q4_K_M. Only the pinned quant downloads (repo also has Q5-Q8 + BF16).",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-08",
            },
            {
                "id": "ornith-ai/Ornith-1.5-35B-A3B-GGUF",
                "licence": licences.MIT,
                "name": "Ornith 1.5 35B A3B GGUF",
                "repo": "ornith-ai/Ornith-1.5-35B-A3B-GGUF",
                "link": "https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF",
                "paramsB": 36.0,
                "sizeGb": 21.7,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Ornith-1.5-35B-Q4_K_M.gguf",
                "capabilities": ["coding", "agents", "tool-use", "reasoning"],
                "note": "Official Q4_K_M MoE for 24 GB GPUs. Only the pinned quant downloads.",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-08",
            },
        ],
        "readme": [
            "Ornith-1.0 is DeepReinforce's open-source agentic coding family, post-trained on the Qwen 3.5 foundation.",
            "Its defining trait: each model learns to generate its own RL scaffold instead of training against a fixed human-designed harness.",
            "Four sizes were announced (9B dense, 31B dense, 35B MoE, 397B MoE); the 9B, 35B, and 397B weights are published today — the 31B is not yet on Hugging Face.",
            "Text-only — the inherited Qwen 3.5 vision_config is unused; DeepReinforce documents these strictly as coding models.",
            "The 35B Q4_K_M GGUF (~21 GB) is the runnable sweet spot; the 397B FP8 flagship needs frontier multi-GPU hardware.",
            "MIT licensed, 256K context. Recommended for agentic coding, tool-use, and long-context repository tasks.",
        ],
    },
    {
        "id": "kimi-k2-6",
        "name": "Kimi K2.6",
        "provider": "Moonshot AI",
        "headline": "Frontier 1T-parameter MoE — top-tier agentic coding, now multimodal.",
        "summary": "Kimi K2.6 — Moonshot's ~1T-parameter sparse MoE (384 experts / 8 active), 256K context, native vision. SWE-Bench Pro 58.6 (ties GPT-5.5).",
        "description": (
            "Kimi K2.6 is Moonshot AI's frontier sparse Mixture-of-Experts model "
            "(KimiK25ForConditionalGeneration, 384 routed experts / 8 active per token, ~1T total / "
            "~32B active) with a 256K token context window and a native vision encoder. One of the "
            "strongest open-weight models for developers in 2026 — SWE-Bench Pro 58.6, top-tier on "
            "agentic coding and tool-use. Frontier-scale: the official INT4 weights are 595 GB, even a 3-bit MLX quant is ~450 GB."
        ),
        "updatedLabel": "Released 2026",
        "popularityLabel": "Frontier family",
        "likesLabel": "Moonshot official",
        "badges": ["Coding", "Agents", "Vision", "Long context"],
        "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
        "defaultVariantId": "mlx-community/Kimi-K2.6-mlx-DQ3_K_M-q8",
        "variants": [
            {
                "id": "mlx-community/Kimi-K2.6-mlx-DQ3_K_M-q8",
                "licence": licences.KIMI_MODIFIED_MIT,
                "name": "Kimi K2.6 MLX DQ3",
                "repo": "mlx-community/Kimi-K2.6-mlx-DQ3_K_M-q8",
                "link": "https://huggingface.co/mlx-community/Kimi-K2.6-mlx-DQ3_K_M-q8",
                "paramsB": 1000.0,
                "sizeGb": 450.0,
                "format": "MLX",
                "quantization": "DQ3_K_M",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": "~1T MoE (384 experts / 8 active). Dynamic 3-bit MLX quant ~450 GB — M3/M4 Ultra-class unified memory.",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-06",
            },
            {
                "id": "unsloth/Kimi-K2.6-GGUF",
                "licence": licences.KIMI_MODIFIED_MIT,
                "name": "Kimi K2.6 GGUF",
                "repo": "unsloth/Kimi-K2.6-GGUF",
                "link": "https://huggingface.co/unsloth/Kimi-K2.6-GGUF",
                "paramsB": 1000.0,
                "sizeGb": 600.0,
                "format": "GGUF",
                "quantization": "UD-Q4_K_XL",
                "ggufFile": "UD-Q4_K_XL/Kimi-K2.6-UD-Q4_K_XL-00001-of-00014.gguf",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": "UD-Q4_K_XL ~584 GB — multi-GPU / large-RAM workstation. Text decode; vision needs the mmproj sibling.",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-06",
            },
            {
                "id": "moonshotai/Kimi-K2.6",
                "licence": licences.KIMI_MODIFIED_MIT,
                "name": "Kimi K2.6 (INT4)",
                "repo": "moonshotai/Kimi-K2.6",
                "link": "https://huggingface.co/moonshotai/Kimi-K2.6",
                "paramsB": 1000.0,
                "sizeGb": 595.2,
                "format": "Transformers",
                "quantization": "INT4",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": "Official INT4 weights — convert to MLX/GGUF. Frontier-scale, 595 GB.",
                "contextWindow": "256K",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-06",
            },
        ],
        "readme": [
            "Kimi K2.6 is Moonshot AI's frontier ~1T-parameter sparse MoE (384 experts / 8 active), with 256K context and a native vision encoder.",
            "Top-tier agentic coding: SWE-Bench Pro 58.6, ties GPT-5.5 among open-weight releases.",
            "The mlx-community dynamic-3-bit quant (~450 GB) is the Apple Silicon path; unsloth Q4_K_M GGUF (~600 GB) targets multi-GPU Linux boxes.",
            "Frontier-scale — even 3-bit quantization needs 450+ GB of memory.",
        ],
    },
    {
        "id": "llama-4-scout",
        "name": "Llama 4 Scout",
        "provider": "Meta",
        "headline": "10M-token context multimodal MoE — feed it an entire codebase in one prompt.",
        "summary": "Llama 4 Scout — Meta's 109B MoE (17B active, 16 experts), 10M token context, native vision. Runs 4-bit on a 24 GB GPU.",
        "description": (
            "Llama 4 Scout is Meta's natively-multimodal Mixture-of-Experts model "
            "(Llama4ForConditionalGeneration, 16 experts / 1 active, 109B total / 17B active) with an "
            "industry-leading 10M token context window — feed it an entire codebase, a shelf of papers, "
            "or 20 hours of transcripts in a single prompt. Vision is built in. The 4-bit quant fits a "
            "single 24 GB GPU, making it the best long-context / multimodal option for consumer hardware."
        ),
        "updatedLabel": "Released 2026",
        "popularityLabel": "Long-context flagship",
        "likesLabel": "Meta official",
        "badges": ["Long context", "Vision", "Coding", "Multilingual"],
        "capabilities": ["reasoning", "coding", "vision", "tool-use", "multilingual"],
        "defaultVariantId": "mlx-community/Llama-4-Scout-17B-16E-Instruct-4bit",
        "variants": [
            {
                "id": "mlx-community/Llama-4-Scout-17B-16E-Instruct-4bit",
                "licence": licences.LLAMA_4,
                "name": "Llama 4 Scout MLX 4-bit",
                "repo": "mlx-community/Llama-4-Scout-17B-16E-Instruct-4bit",
                "link": "https://huggingface.co/mlx-community/Llama-4-Scout-17B-16E-Instruct-4bit",
                "paramsB": 109.0,
                "sizeGb": 60.0,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "vision", "tool-use", "multilingual"],
                "note": "109B MoE / 17B active. 4-bit MLX ~60 GB — the Apple Silicon path, fits a 64 GB Mac.",
                "contextWindow": "10M",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-06",
            },
            {
                "id": "unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF",
                "licence": licences.LLAMA_4,
                "name": "Llama 4 Scout GGUF",
                "repo": "unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF",
                "link": "https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF",
                "paramsB": 109.0,
                "sizeGb": 65.0,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Q4_K_M/Llama-4-Scout-17B-16E-Instruct-Q4_K_M-00001-of-00002.gguf",
                "capabilities": ["reasoning", "coding", "vision", "tool-use", "multilingual"],
                "note": "Q4_K_M ~65 GB — fits a 24 GB GPU with partial offload or a high-RAM box. Long-context KV cache is the binding constraint, not weights.",
                "contextWindow": "10M",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-06",
            },
            {
                "id": "meta-llama/Llama-4-Scout-17B-16E-Instruct",
                "licence": licences.as_gated(licences.LLAMA_4),
                "name": "Llama 4 Scout (BF16)",
                "repo": "meta-llama/Llama-4-Scout-17B-16E-Instruct",
                "link": "https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct",
                "paramsB": 109.0,
                "sizeGb": 218.0,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["reasoning", "coding", "vision", "tool-use", "multilingual"],
                "note": "Official BF16 weights (gated — accept Meta's licence on HF). Convert to MLX/GGUF. ~218 GB.",
                "contextWindow": "10M",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-06",
            },
        ],
        "readme": [
            "Llama 4 Scout is Meta's natively-multimodal MoE (16 experts / 1 active, 109B total / 17B active) with a 10M token context window.",
            "Long-context leader — fits an entire codebase or 20 hours of transcripts in a single prompt.",
            "The mlx-community 4-bit quant (~60 GB) runs on a 64 GB Mac; unsloth Q4_K_M GGUF (~65 GB) targets 24 GB GPUs with offload.",
            "At very long contexts the KV cache, not the weights, dominates memory — budget accordingly.",
        ],
    },
    {
        "id": "minimax-m3",
        "name": "MiniMax M3",
        "provider": "MiniMax",
        "headline": "1M-token context MoE with native vision — successor to M2.7.",
        "summary": "MiniMax M3 — sparse MoE (128 experts / 4 active, ~435B total), 1M token context, native vision-language.",
        "description": (
            "MiniMax M3 is MiniMax's frontier sparse Mixture-of-Experts model "
            "(MiniMaxM3SparseForConditionalGeneration, model_type minimax_m3_vl, 128 routed experts / "
            "4 active, ~435B total / ~10B active) with a 1M token context window and native vision-language "
            "understanding. Succeeds M2.7 with a far larger context window and built-in multimodality. "
            "Frontier-scale: BF16 is ~870 GB; a 4-bit MLX quant is ~220 GB."
        ),
        "updatedLabel": "Released Jun 2026",
        "popularityLabel": "Frontier family",
        "likesLabel": "MiniMax official",
        "badges": ["Long context", "Vision", "Agents", "Coding"],
        "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision", "multilingual"],
        "defaultVariantId": "mlx-community/MiniMax-M3-4bit",
        "variants": [
            {
                "id": "mlx-community/MiniMax-M3-4bit",
                "licence": licences.MINIMAX_M3,
                "name": "MiniMax M3 MLX 4-bit",
                "repo": "mlx-community/MiniMax-M3-4bit",
                "link": "https://huggingface.co/mlx-community/MiniMax-M3-4bit",
                "paramsB": 435.0,
                "sizeGb": 220.0,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision", "multilingual"],
                "note": "~435B MoE (128 experts / 4 active). 4-bit MLX ~220 GB — M3/M4 Ultra-class unified memory.",
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-06",
            },
            {
                "id": "unsloth/MiniMax-M3-GGUF",
                "licence": licences.MINIMAX_M3,
                "name": "MiniMax M3 GGUF",
                "repo": "unsloth/MiniMax-M3-GGUF",
                "link": "https://huggingface.co/unsloth/MiniMax-M3-GGUF",
                "paramsB": 435.0,
                "sizeGb": 240.0,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "UD-Q4_K_M/MiniMax-M3-UD-Q4_K_M-00001-of-00007.gguf",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision", "multilingual"],
                "note": "Q4_K_M ~240 GB — high-RAM workstation or multi-GPU box. Text decode; vision via the mmproj sibling.",
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-06",
            },
            {
                "id": "MiniMaxAI/MiniMax-M3",
                "licence": licences.MINIMAX_M3,
                "name": "MiniMax M3 (BF16)",
                "repo": "MiniMaxAI/MiniMax-M3",
                "link": "https://huggingface.co/MiniMaxAI/MiniMax-M3",
                "paramsB": 435.0,
                "sizeGb": 870.0,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision", "multilingual"],
                "note": "Official BF16 weights — convert to GGUF/MLX. Frontier-scale, ~870 GB.",
                "contextWindow": "1M",
                "launchMode": "convert",
                "backend": "mlx",
                "releaseDate": "2026-06",
            },
        ],
        "readme": [
            "MiniMax M3 is MiniMax's frontier sparse-MoE vision-language model (128 experts / 4 active), with a 1M context window.",
            "Succeeds M2.7 with a far larger context (1M vs 200K) and native multimodality.",
            "The mlx-community 4-bit quant (~220 GB) is the Apple Silicon path; unsloth Q4_K_M GGUF (~240 GB) targets high-RAM Linux workstations.",
            "Frontier-scale — even 4-bit quantization requires 220+ GB of memory.",
        ],
    },
    {
        "id": "mistral-large-3",
        "name": "Mistral Large 3",
        "provider": "Mistral AI",
        "headline": "Mistral back at the frontier — 675B MoE, Apache 2.0.",
        "summary": "Mistral Large 3 — 675B total / 41B active MoE, 256K context, Apache 2.0. Text-only frontier reasoning and coding.",
        "description": (
            "Mistral Large 3 (2512) is Mistral AI's frontier Mixture-of-Experts model — 675B total "
            "parameters with 41B active per token — released under Apache 2.0. Strong on reasoning, "
            "coding, agentic tool-use, and multilingual tasks with a 256K context window. Text-only "
            "(the Pixtral line carries Mistral's vision). Frontier-scale: the official FP8 weights are 682 GB, even a "
            "4-bit GGUF is ~400 GB."
        ),
        "updatedLabel": "Released 2025-12",
        "popularityLabel": "Frontier family",
        "likesLabel": "Mistral official",
        "badges": ["Reasoning", "Coding", "Agents", "Apache 2.0"],
        "capabilities": ["reasoning", "coding", "agents", "tool-use", "multilingual"],
        "defaultVariantId": "unsloth/Mistral-Large-3-675B-Instruct-2512-GGUF",
        "variants": [
            {
                "id": "unsloth/Mistral-Large-3-675B-Instruct-2512-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Mistral Large 3 GGUF",
                "repo": "unsloth/Mistral-Large-3-675B-Instruct-2512-GGUF",
                "link": "https://huggingface.co/unsloth/Mistral-Large-3-675B-Instruct-2512-GGUF",
                "paramsB": 675.0,
                "sizeGb": 400.0,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Q4_K_M/Mistral-Large-3-675B-Instruct-2512-Q4_K_M-00001-of-00009.gguf",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "multilingual"],
                "note": "675B MoE / 41B active. Q4_K_M ~400 GB — multi-GPU / large-RAM workstation.",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2025-12",
            },
            {
                "id": "mistralai/Mistral-Large-3-675B-Instruct-2512",
                "licence": licences.APACHE_2_0,
                "name": "Mistral Large 3 (FP8)",
                "repo": "mistralai/Mistral-Large-3-675B-Instruct-2512",
                "link": "https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512",
                "paramsB": 675.0,
                "sizeGb": 681.5,
                "format": "Transformers",
                "quantization": "FP8",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "multilingual"],
                "note": "Official FP8 weights (Apache 2.0) — convert to GGUF/MLX. Frontier-scale, 682 GB.",
                "contextWindow": "256K",
                "launchMode": "convert",
                "backend": "vllm",
                "releaseDate": "2025-12",
            },
        ],
        "readme": [
            "Mistral Large 3 (2512) is Mistral AI's frontier MoE — 675B total / 41B active — under Apache 2.0.",
            "Brings Mistral back to the frontier on reasoning, coding, and agentic tool-use with a 256K context.",
            "Text-only — the Pixtral line carries Mistral's vision capability.",
            "Frontier-scale: even a 4-bit GGUF (~400 GB) needs multi-GPU or a very large-RAM workstation.",
        ],
    },
    {
        "id": "lfm-2-5",
        "name": "LFM2.5",
        "provider": "Liquid AI",
        "headline": "Fast hybrid mixture-of-experts: 24B parameters, 2B active.",
        "summary": "Liquid AI's LFM2.5-24B-A2B (released 2026-10-12): 64 experts with 4 active, 128K context, hybrid convolution and attention layers.",
        "description": (
            "LFM2.5-24B-A2B reads only about 2B parameters per token, so it decodes far faster than its "
            "24B size suggests. Liquid AI publishes official MLX 4-bit / 8-bit and GGUF builds. "
            "LFM Open License v1.0."
        ),
        "updatedLabel": "Released Oct 2026",
        "popularityLabel": "Trending",
        "likesLabel": "Liquid AI official",
        "badges": ["MoE", "Fast", "On-device"],
        "capabilities": ["reasoning", "coding", "tool-use", "multilingual"],
        "defaultVariantId": "LiquidAI/LFM2.5-24B-A2B-MLX-4bit",
        "readme": [
            "LFM2.5-24B-A2B is a mixture-of-experts model: 64 experts with 4 active, so about 2B of its 24B parameters run per token.",
            "Official MLX 4-bit (~13.6 GB) and 8-bit builds run on stock mlx-lm; the official GGUF runs on llama.cpp.",
            "LFM Open License v1.0.",
        ],
        "variants": [
            {
                "id": "LiquidAI/LFM2.5-24B-A2B-MLX-4bit",
                "licence": licences.LFM_OPEN,
                "name": "LFM2.5 24B-A2B MLX 4-bit",
                "repo": "LiquidAI/LFM2.5-24B-A2B-MLX-4bit",
                "link": "https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit",
                "paramsB": 24.0,
                "sizeGb": 13.6,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "tool-use", "multilingual"],
                "note": "Official MLX 4-bit; stock mlx-lm (lfm2_moe). With TensorFold installed, ticking speculative decoding in the launch settings serves it on TensorFold 1.x instead (exact drafts: replies identical to serial decoding).",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-10",
            },
            {
                "id": "LiquidAI/LFM2.5-24B-A2B-MLX-8bit",
                "licence": licences.LFM_OPEN,
                "name": "LFM2.5 24B-A2B MLX 8-bit",
                "repo": "LiquidAI/LFM2.5-24B-A2B-MLX-8bit",
                "link": "https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-8bit",
                "paramsB": 24.0,
                "sizeGb": 25.5,
                "format": "MLX",
                "quantization": "8-bit",
                "capabilities": ["reasoning", "coding", "tool-use", "multilingual"],
                "note": "Official MLX 8-bit; stock mlx-lm (lfm2_moe). With TensorFold installed, ticking speculative decoding in the launch settings serves it on TensorFold 1.x instead (exact drafts: replies identical to serial decoding).",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-10",
            },
            {
                "id": "LiquidAI/LFM2.5-24B-A2B-MLX-6bit",
                "licence": licences.LFM_OPEN,
                "name": "LFM2.5 24B-A2B MLX 6-bit",
                "repo": "LiquidAI/LFM2.5-24B-A2B-MLX-6bit",
                "link": "https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-6bit",
                "paramsB": 24.0,
                "sizeGb": 19.5,
                "format": "MLX",
                "quantization": "6-bit",
                "capabilities": ["reasoning", "coding", "tool-use", "multilingual"],
                "note": "Official MLX 6-bit; stock mlx-lm (lfm2_moe). With TensorFold installed, ticking speculative decoding in the launch settings serves it on TensorFold 1.x instead (exact drafts: replies identical to serial decoding).",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-10",
            },
            {
                "id": "LiquidAI/LFM2.5-24B-A2B-GGUF-q4km",
                "licence": licences.LFM_OPEN,
                "name": "LFM2.5 24B-A2B GGUF Q4_K_M",
                "repo": "LiquidAI/LFM2.5-24B-A2B-GGUF",
                "link": "https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF",
                "paramsB": 24.0,
                "sizeGb": 14.5,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "LFM2.5-24B-A2B-Q4_K_M.gguf",
                "capabilities": ["reasoning", "coding", "tool-use", "multilingual"],
                "note": "Official GGUF; llama.cpp (lfm2moe).",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-10",
            },
        ],
    },
    {
        "id": "lfm-3",
        "name": "LFM3",
        "provider": "Liquid AI",
        "headline": "Small agent model: 1.7B parameters, 256K context, about 1 GB at 4-bit.",
        "summary": "Liquid AI's LFM3-1.7B (released 2026-10-23): convolution, sliding-window and global attention layers, built for tool calling and local agents.",
        "description": (
            "LFM3-1.7B is a text model for local agents, tool calling and structured output, with a 256K "
            "context and 16 languages. It reasons before answering by default; Thinking Off is not always "
            "honoured, as Liquid AI notes. Too small for agentic coding or long multi-step reasoning. "
            "LFM Open License v1.0."
        ),
        "updatedLabel": "Released Oct 2026",
        "popularityLabel": "Trending",
        "likesLabel": "Liquid AI official",
        "badges": ["Small", "Fast", "On-device"],
        "capabilities": ["reasoning", "tool-use", "multilingual"],
        "defaultVariantId": "LiquidAI/LFM3-1.7B-MLX-4bit",
        "readme": [
            "LFM3-1.7B mixes 13 gated short-convolution layers with 5 sliding-window and 6 global attention layers, for a 256K context at 1.7B parameters.",
            "mlx-lm has no lfm3 yet, so the app runs it on a bundled port.",
            "Reasoning is on by default and Thinking Off is not always honoured. Tool calls use Liquid AI's XML format, which the app reads.",
            "The official GGUF runs on llama.cpp b11938 or newer, which also covers Windows and Linux. LFM Open License v1.0.",
        ],
        "variants": [
            {
                "id": "LiquidAI/LFM3-1.7B-MLX-4bit",
                "licence": licences.with_url(licences.LFM_OPEN, "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF"),
                "name": "LFM3 1.7B MLX 4-bit",
                "repo": "LiquidAI/LFM3-1.7B-MLX-4bit",
                "link": "https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit",
                "paramsB": 1.7,
                "sizeGb": 1.0,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "tool-use", "multilingual"],
                "note": "Official MLX 4-bit; runs on a bundled port until mlx-lm ships lfm3. With TensorFold installed, ticking speculative decoding in the launch settings serves it on TensorFold 1.x instead (exact drafts: replies identical to serial decoding).",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "mlx",
                # Chat offers it for a quick try while no chat model is on disk; the guide names it too (first-run.md).
                "quickTry": True,
                "releaseDate": "2026-10",
            },
            {
                "id": "LiquidAI/LFM3-1.7B-MLX-6bit",
                "licence": licences.with_url(licences.LFM_OPEN, "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF"),
                "name": "LFM3 1.7B MLX 6-bit",
                "repo": "LiquidAI/LFM3-1.7B-MLX-6bit",
                "link": "https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-6bit",
                "paramsB": 1.7,
                "sizeGb": 1.4,
                "format": "MLX",
                "quantization": "6-bit",
                "capabilities": ["reasoning", "tool-use", "multilingual"],
                "note": "Official MLX 6-bit; runs on a bundled port until mlx-lm ships lfm3. With TensorFold installed, ticking speculative decoding in the launch settings serves it on TensorFold 1.x instead (exact drafts: replies identical to serial decoding).",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-10",
            },
            {
                "id": "LiquidAI/LFM3-1.7B-MLX-8bit",
                "licence": licences.with_url(licences.LFM_OPEN, "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF"),
                "name": "LFM3 1.7B MLX 8-bit",
                "repo": "LiquidAI/LFM3-1.7B-MLX-8bit",
                "link": "https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-8bit",
                "paramsB": 1.7,
                "sizeGb": 1.9,
                "format": "MLX",
                "quantization": "8-bit",
                "capabilities": ["reasoning", "tool-use", "multilingual"],
                "note": "Official MLX 8-bit; runs on a bundled port until mlx-lm ships lfm3. With TensorFold installed, ticking speculative decoding in the launch settings serves it on TensorFold 1.x instead (exact drafts: replies identical to serial decoding).",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-10",
            },
            {
                "id": "LiquidAI/LFM3-1.7B-GGUF-q4km",
                "licence": licences.with_url(licences.LFM_OPEN, "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF"),
                "name": "LFM3 1.7B GGUF Q4_K_M",
                "repo": "LiquidAI/LFM3-1.7B-GGUF",
                "link": "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF",
                "paramsB": 1.7,
                "sizeGb": 1.1,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "LFM3-1.7B-Q4_K_M.gguf",
                "quickTry": True,
                "capabilities": ["reasoning", "tool-use", "multilingual"],
                "note": "Official GGUF; llama.cpp b11938 or newer (lfm3).",
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-10",
            },
        ],
    },
    {
        # Nanbeige4.3-33B (model_type llama, FU-168). TensorFold's llama family
        # admits exactly these two releases, Metal only, M5 or later (M1-M4 are
        # refused by name). Sizes from the Hub on 2026-11-11; 61.7 GiB / 21.0
        # GiB of weights and the 3B drafter from TensorFold's Nanbeige recipe.
        "id": "nanbeige-4-3",
        "name": "Nanbeige 4.3",
        "provider": "Nanbeige",
        "headline": "Dense 3B and 33B with a 512K context, thinking and tool calls.",
        "summary": "Nanbeige4.3-3B (Dec 2026) runs on any machine in 2.8 GB. Nanbeige4.3-33B: a dense Llama-architecture 33B with a 512K context. The bf16 release runs on MLX; Nanbeige's INT4 release runs on TensorFold on M5 Macs.",
        "description": (
            "Nanbeige4.3-33B is a dense 33B model on the Llama architecture with a 512K context and thinking "
            "and tool calls in its chat template. Apache 2.0. The bf16 release loads on standard MLX; "
            "TensorFold 1.x serves it and Nanbeige's own INT4 release with exact drafts from Nanbeige4.1-3B, "
            "but only on M5 or later Macs."
        ),
        "updatedLabel": "Updated Dec 2026",
        "popularityLabel": "New release",
        "likesLabel": "Nanbeige official",
        "badges": ["Reasoning", "Long context", "Tool use"],
        "capabilities": ["reasoning", "coding", "tool-use"],
        "defaultVariantId": "Nanbeige/Nanbeige4.3-3B-GGUF",
        "readme": [
            "Nanbeige4.3-3B is the small one: a 2.8 GB official Q4_K_M with the same 512K context, thinking and tool calls. Nanbeige recommends temperature 0.6 and top-p 0.95.",
            "Nanbeige4.3-33B is a dense 33B Llama-architecture model with a 512K context, thinking and tool calls.",
            "The bf16 release (about 66 GB) runs on standard MLX on any Mac with the memory for it. TensorFold serves it, and Nanbeige's INT4 release (about 23 GB), only on M5 or later Macs, drafting with Nanbeige4.1-3B (an extra 7.9 GB download on first load).",
            "Apache 2.0.",
        ],
        "variants": [
            {
                "id": "Nanbeige/Nanbeige4.3-3B-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Nanbeige4.3 3B GGUF",
                "repo": "Nanbeige/Nanbeige4.3-3B-GGUF",
                "link": "https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF",
                "paramsB": 3.0,
                "sizeGb": 2.8,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Nanbeige4.3-3B-Q4_K_M.gguf",
                "measuredGpuGb": 4.2,  # RTX 4090, native Linux, b13171, 8,192 context, f16 KV, no drafter
                "measuredGpuTokS": 154.0,
                "capabilities": ["reasoning", "coding", "tool-use"],
                "note": (
                    "Official Q4_K_M, 2.8 GB, trained for this precision. Runs on a small card or on the CPU."
                ),
                "contextWindow": "512K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-12",
            },
            {
                "id": "Nanbeige/Nanbeige4.3-33B-INT4",
                "licence": licences.APACHE_2_0,
                "name": "Nanbeige4.3 33B INT4 (TensorFold)",
                "repo": "Nanbeige/Nanbeige4.3-33B-INT4",
                "link": "https://huggingface.co/Nanbeige/Nanbeige4.3-33B-INT4",
                "paramsB": 33.0,
                "sizeGb": 22.6,
                "format": "Transformers",
                "quantization": "INT4",
                "capabilities": ["reasoning", "coding", "tool-use"],
                "note": (
                    "Nanbeige's own INT4 release (compressed-tensors, groups of 32; 21.0 GiB of weights). Runs only on "
                    "TensorFold 1.x, and only on an M5 or later Mac: M1 to M4 are refused at load. Drafts with Nanbeige4.1-3B."
                ),
                "contextWindow": "512K",
                "launchMode": "direct",
                "backend": "tensorfold",
                "releaseDate": "2026-10",
            },
            {
                "id": "Nanbeige/Nanbeige4.3-33B",
                "licence": licences.APACHE_2_0,
                "name": "Nanbeige4.3 33B (BF16)",
                "repo": "Nanbeige/Nanbeige4.3-33B",
                "link": "https://huggingface.co/Nanbeige/Nanbeige4.3-33B",
                "paramsB": 33.0,
                "sizeGb": 66.3,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["reasoning", "coding", "tool-use"],
                "note": (
                    "The bf16 release (61.7 GiB of weights); loads on stock mlx-lm. On an M5 or later Mac with TensorFold "
                    "installed, ticking speculative decoding serves it on TensorFold with exact Nanbeige4.1-3B drafts."
                ),
                "contextWindow": "512K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-10",
            },
        ],
    },
    {
        # Spark-X2.6-4B (spark2_5, FU-168). TensorFold serves the bf16 release on
        # Metal as published (7.7 GiB of weights; M5 Ultra checked upstream);
        # stock mlx-lm 0.32 ships spark2_5 too. Size and 1M window from the Hub.
        "id": "spark-x2-6",
        "name": "Spark-X2.6",
        "provider": "XHToken",
        "headline": "4B model with a 1M-token context window.",
        "summary": "Spark-X2.6-4B (spark2_5): sliding-window and full attention layers, thinking on by default, up to a 1,048,576-token window.",
        "description": (
            "Spark-X2.6-4B is a 4B model with three sliding-window layers to each full-attention layer, "
            "which keeps long contexts cheap. The bf16 release loads on stock mlx-lm and on TensorFold 1.x, "
            "which drafts exactly when speculative decoding is ticked."
        ),
        "updatedLabel": "Tracked via TensorFold",
        "popularityLabel": "Trending",
        "likesLabel": "XHToken",
        "badges": ["Small", "Long context"],
        "capabilities": ["reasoning", "tool-use"],
        "defaultVariantId": "XHToken/Spark-X2.6-4B",
        "readme": [
            "Spark-X2.6-4B has a 1M-token context window; TensorFold's recipe fits one stream of the full window in 64 GB.",
            "Thinking is on by default, as in its chat template.",
            "The bf16 release runs on standard MLX; with TensorFold installed, ticking speculative decoding serves it on TensorFold.",
        ],
        "variants": [
            {
                "id": "XHToken/Spark-X2.6-4B",
                "licence": licences.APACHE_2_0,
                "name": "Spark-X2.6 4B (BF16)",
                "repo": "XHToken/Spark-X2.6-4B",
                "link": "https://huggingface.co/XHToken/Spark-X2.6-4B",
                "paramsB": 4.0,
                "sizeGb": 8.2,
                "format": "Transformers",
                "quantization": "BF16",
                "capabilities": ["reasoning", "tool-use"],
                "note": (
                    "The bf16 release; loads on stock mlx-lm (spark2_5). "
                    "With TensorFold installed, ticking speculative decoding in the launch settings serves it on TensorFold 1.x instead (exact drafts: replies identical to serial decoding)."
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-10",
            },
        ],
    },
    {
        # MiniMax-M3.1-Flash (minimax_m3_vl, FU-168): TensorFold serves two
        # community affine conversions on one 256 GB M5 Ultra (Metal); MiniMax's
        # own NVFP4 release (about 248 GB) does not fit. 203.7 / 189.2 GiB of
        # weights, the 226 GB load limit, the KL figures and the drafter heads
        # come from TensorFold's MiniMax-M3.1-Flash recipe; sizes from the Hub.
        "id": "minimax-m3-1-flash",
        "name": "MiniMax-M3.1-Flash",
        "provider": "MiniMax",
        "headline": "428B-A23B MoE with vision; community 3/4-bit builds for 256 GB Macs.",
        "summary": "MiniMax-M3.1-Flash: 428B-parameter MoE (23B active) with block-sparse attention and a vision tower. Needs a Mac with 256 GB of memory.",
        "description": (
            "MiniMax-M3.1-Flash is a 428B-A23B mixture of experts with a lightning indexer for block-sparse "
            "attention and a CLIP vision tower. These are community conversions of MiniMax's NVFP4 release to "
            "mixed 3/4-bit MLX groups; they cost some fidelity (mean KL 0.244 for mix34, 0.295 for mix256k "
            "against the release). TensorFold 1.x serves them on a 256 GB Mac with exact DSpark or DFlash2 "
            "drafts and images. MiniMax Community License."
        ),
        "updatedLabel": "Tracked via TensorFold",
        "popularityLabel": "Workstation class",
        "likesLabel": "Community conversion",
        "badges": ["MoE", "Vision", "256 GB Mac"],
        "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
        "defaultVariantId": "BobClawblaw/MiniMax-M3.1-Flash-MLX-mix256k",
        "readme": [
            "MiniMax-M3.1-Flash is a 428B-parameter mixture of experts with 23B active per token, block-sparse attention and a vision tower.",
            "These community 3/4-bit conversions need a Mac with 256 GB of memory: about 190 to 204 GiB of weights plus caches.",
            "mix256k keeps more 3-bit experts for a longer window (about 147K tokens on 256 GB); mix34 keeps more 4-bit experts for fidelity (about 32K tokens).",
            "MiniMax Community License.",
        ],
        "variants": [
            {
                "id": "BobClawblaw/MiniMax-M3.1-Flash-MLX-mix256k",
                "licence": licences.with_url(licences.MINIMAX_M3, "https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash"),
                "name": "MiniMax-M3.1-Flash MLX mix 3/4-bit (long window)",
                "repo": "BobClawblaw/MiniMax-M3.1-Flash-MLX-mix256k",
                "link": "https://huggingface.co/BobClawblaw/MiniMax-M3.1-Flash-MLX-mix256k",
                "paramsB": 428.0,
                "sizeGb": 203.1,
                "estimatedMemoryGb": 226.0,
                "format": "MLX",
                "quantization": "3/4-bit mix",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    "Community conversion (3-bit experts on all but 3 layers; 189.2 GiB of weights). Needs a Mac with 256 GB of "
                    "memory. Tick speculative decoding with TensorFold installed for exact drafts from its DSpark head."
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-11",
            },
            {
                "id": "BobClawblaw/MiniMax-M3.1-Flash-MLX-mix34",
                "licence": licences.with_url(licences.MINIMAX_M3, "https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash"),
                "name": "MiniMax-M3.1-Flash MLX mix 3/4-bit (fidelity)",
                "repo": "BobClawblaw/MiniMax-M3.1-Flash-MLX-mix34",
                "link": "https://huggingface.co/BobClawblaw/MiniMax-M3.1-Flash-MLX-mix34",
                "paramsB": 428.0,
                "sizeGb": 218.8,
                "estimatedMemoryGb": 226.0,
                "format": "MLX",
                "quantization": "3/4-bit mix",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    "Community conversion (4-bit experts on 26 of 60 layers; 203.7 GiB of weights, about a 32K window). Needs "
                    "a Mac with 256 GB of memory. Tick speculative decoding with TensorFold installed for exact drafts."
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-11",
            },
        ],
    },
    {
        # Gemma-4-E4B post-trained by NVIDIA (2026-10-23). llama.cpp runs it as a
        # gemma4 model; NVIDIA publishes the DFlash drafter in a repo of its own,
        # which text_gguf.PINNED_DRAFTERS pairs with the 4 GB build.
        "id": "nemotron-3-5-bolt",
        "name": "Nemotron 3.5 Bolt",
        "provider": "NVIDIA",
        "headline": "4B-effective assistant model: a 6 GB download, up to 3x faster with its DFlash drafter.",
        "summary": "NVIDIA's Gemma-4-E4B post-train for voice and device assistants: better multi-turn tool use, instruction following and grounding. 64K context.",
        "description": (
            "Nemotron 3.5 Bolt E4B is Gemma-4-E4B-it further post-trained by NVIDIA for fast local assistants, "
            "interactive personas and embedded interfaces: multi-turn tool use, instruction following and "
            "input grounding, with reasoning and conversational modes set through the chat template. 8B "
            "parameters, 4B effective, 64K context, 35 languages. The official Q4_K_M build is about 6 GB and "
            "downloads together with NVIDIA's DFlash drafter, which llama.cpp uses for speculative decoding. "
            "NVIDIA OpenMDW-1.1 licence."
        ),
        "updatedLabel": "Released Oct 2026",
        "popularityLabel": "Trending",
        "likesLabel": "NVIDIA official",
        "badges": ["Small", "Fast", "Tool use", "Speculative decoding"],
        "capabilities": ["reasoning", "tool-use", "multilingual"],
        "defaultVariantId": "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB",
        "readme": [
            "Bolt is built for low time-to-first-token on small machines.",
            "With the DFlash drafter NVIDIA publishes beside it, the same build reaches about 160 tok/s on the same Mac (2.6x to 3x in our runs), with roughly 60 % of drafted tokens accepted. Tick speculative decoding in the launch settings.",
            "The drafter is a separate 0.7 GB download that comes with the model. It works on llama.cpp b11938 or newer, on macOS, Windows and Linux.",
            "Thinking and conversational modes are chat-template switches; NVIDIA recommends temperature 1.0 and top_p 0.95 in both thinking modes.",
        ],
        "variants": [
            {
                "id": "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB",
                "licence": licences.OPENMDW_1_1,
                "name": "Nemotron 3.5 Bolt E4B GGUF Q4_K_M",
                "repo": "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB",
                "link": "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB",
                "paramsB": 8.0,
                "sizeGb": 6.9,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf",
                "capabilities": ["reasoning", "tool-use", "multilingual"],
                "note": (
                    "Official NVIDIA build. Downloads with the 0.7 GB DFlash drafter (size includes it); tick "
                    "speculative decoding for up to 3x the decode speed. OpenMDW-1.1 licence."
                ),
                "contextWindow": "64K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-10",
            },
            {
                "id": "ggml-org/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF",
                "licence": licences.OPENMDW_1_1,
                "name": "Nemotron 3.5 Bolt E4B GGUF Q8_0",
                "repo": "ggml-org/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF",
                "link": "https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF",
                "paramsB": 8.0,
                "sizeGb": 8.6,
                "format": "GGUF",
                "quantization": "Q8_0",
                "ggufFile": "NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf",
                "capabilities": ["reasoning", "tool-use", "multilingual"],
                "note": "ggml-org's 8-bit build with its own DFlash drafter beside it (size includes the drafter).",
                "contextWindow": "64K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-10",
            },
        ],
    },
    {
        # IBM Granite Switch 4.1 (2026-10-14, revision 4.1.1 on 2026-10-27): a Granite 4.1
        # base with the decision and guardian-core aLoRA adapters and a speech encoder
        # composed into one checkpoint. llama.cpp has the graniteswitch architecture;
        # the app drives it as a chat model.
        "id": "granite-switch-4-1",
        "name": "Granite Switch 4.1",
        "provider": "IBM",
        "headline": "Granite 4.1 with built-in decision and safety adapters, 128K context. Apache 2.0.",
        "summary": "IBM's modular Granite 4.1 (8B and 30B): one checkpoint that holds the chat model plus decision and guardian aLoRA adapters switched on by control tokens.",
        "description": (
            "Granite Switch composes a Granite 4.1 base model with two adapters (a general-purpose decision "
            "adapter that returns a probability over labelled options, and Guardian Core, which flags harm, "
            "jailbreaks, profanity and bias) and a speech encoder, so one endpoint can chat, decide and "
            "screen. Adapters are switched on by control tokens in the chat template. The app runs the chat "
            "model; the speech-to-text encoder is not used. Apache 2.0."
        ),
        "updatedLabel": "Released Oct 2026",
        "popularityLabel": "New release",
        "likesLabel": "IBM official",
        "badges": ["Agents", "Safety", "Long context"],
        "capabilities": ["agents", "tool-use", "multilingual"],
        "defaultVariantId": "ibm-granite/granite-switch-4.1-8b-GGUF",
        "readme": [
            "Granite Switch 4.1 is one checkpoint that holds a Granite 4.1 chat model, two aLoRA adapters (Decision and Guardian Core) and a speech encoder. Control tokens in the chat template switch an adapter on for a single call.",
            "The app runs it as a chat model through llama.cpp (the graniteswitch architecture, b11938 or newer).",
            "The adapters and the speech-to-text encoder are not driven by the app yet; use Voice for transcription.",
            "Apache 2.0.",
        ],
        "variants": [
            {
                "id": "ibm-granite/granite-switch-4.1-8b-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Granite Switch 4.1 8B GGUF Q4_K_M",
                "repo": "ibm-granite/granite-switch-4.1-8b-GGUF",
                "link": "https://huggingface.co/ibm-granite/granite-switch-4.1-8b-GGUF",
                "paramsB": 8.0,
                "sizeGb": 6.4,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "granite-switch-4.1-8b-Q4_K_M.gguf",
                "capabilities": ["agents", "tool-use", "multilingual"],
                "note": "Official GGUF; llama.cpp b11938 or newer (graniteswitch). Chat only: the adapters and speech encoder are not driven by the app.",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-10",
            },
            {
                "id": "ibm-granite/granite-switch-4.1-30b-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Granite Switch 4.1 30B GGUF Q4_K_M",
                "repo": "ibm-granite/granite-switch-4.1-30b-GGUF",
                "link": "https://huggingface.co/ibm-granite/granite-switch-4.1-30b-GGUF",
                "paramsB": 30.0,
                "sizeGb": 21.0,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "granite-switch-4.1-30b-Q4_K_M.gguf",
                "capabilities": ["agents", "tool-use", "multilingual"],
                "note": "Official GGUF; needs a 32 GB Mac or a 24 GB GPU. Chat only, like the 8B.",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-10",
            },
        ],
    },
    {
        "id": "muse-glimmer",
        "name": "Muse Glimmer",
        "provider": "Meta",
        "headline": "30B agentic model distilled from Muse Spark, with image input; 1.5 adds a 1M context.",
        "summary": "Muse Glimmer 1.5 30B (released 2026-12-18) and 30B (2026-08): reasoning, tool use and image understanding for local agents. Apache 2.0 with Meta's usage policy.",
        "description": (
            "Muse Glimmer is distilled from Muse Spark for agentic work on consumer hardware: multi-step "
            "reasoning, tool use, image input and recovery from failed steps, in 100+ languages. The "
            "official GGUFs ship an mmproj for images; the first version also has a DFlash draft model that "
            "llama.cpp picks up for speculative decoding. Apache 2.0."
        ),
        "updatedLabel": "Released Dec 2026",
        "popularityLabel": "Trending",
        "likesLabel": "Meta official",
        "badges": ["Agents", "Vision", "Long context", "Apache 2.0"],
        "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision", "multilingual"],
        "defaultVariantId": "meta-models/Muse-Glimmer-1.5-30B-GGUF",
        "readme": [
            "Muse Glimmer 30B is distilled from Muse Spark for agents on consumer hardware: reasoning, tool use and image input.",
            (
                "Its official Q4_K_M GGUF ships an mmproj for images and a DFlash draft model; llama.cpp uses the "
                "draft for speculative decoding. Muse Glimmer 1.5's draft model is left out: replies were slower with it."
            ),
            "It reasons even with Thinking Off. Apache 2.0.",
            (
                "Muse Glimmer 1.5 (2026-12-18) keeps the 30B dense design and raises the context to 1M tokens; Meta "
                "reports it ahead of Qwen4-35B-A3B on agentic coding (its own figures). Apache 2.0 with Meta's usage "
                "policy, which says the model is not meant for people under 18."
            ),
        ],
        "variants": [
            {
                # D0265. Files and sizes from the Hub at 916bf4e (2026-12-20): INT4 Q4_K 15.7 GB, mmproj 1.7 GB,
                # dflash- drafter 1.9 GB. LICENSE is the plain Apache 2.0 text; USAGE_POLICY.md is Meta's usage policy.
                # Run 2026-12-20 on the M4 Max through the app (b13549, 8K context, f16 KV): loads in 4 to 8 s, about
                # 25 to 27 tok/s; the dflash- drafter loads but decodes slower there (21 to 23 tok/s). Answers a bat-and-ball
                # check correctly after about 1,000 tokens of thinking. Not yet run on CUDA; image input not tried.
                # The drafter is neither downloaded nor run (``text_gguf.SIDECAR_KINDS_SKIPPED``), so it is not in sizeGb.
                "id": "meta-models/Muse-Glimmer-1.5-30B-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Muse Glimmer 1.5 30B GGUF (official INT4 Q4_K)",
                "repo": "meta-models/Muse-Glimmer-1.5-30B-GGUF",
                "link": "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF",
                "paramsB": 29.6,
                "sizeGb": 17.4,
                "format": "GGUF",
                "quantization": "Q4_K",
                "ggufFile": "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision", "multilingual"],
                "note": (
                    "Official GGUF (15.7 GB) plus mmproj (1.7 GB) for images. Needs llama.cpp b13549 or newer. "
                    "Apache 2.0 with Meta's usage policy."
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-12",
            },
            {
                # Files and the split from ISTA's card and the Hub on 2026-12-30: IQ3_XXS 12.6 GB, of which 9.9 GB goes on
                # the GPU, and an mmproj of 2.1 GB. No releaseDate on purpose: not run in the app yet.
                "id": "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Muse Glimmer 1.5 30B GGUF (GSQ-RCO IQ3_XXS)",
                "repo": "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF",
                "link": "https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF",
                "paramsB": 29.6,
                "sizeGb": 14.7,
                "format": "GGUF",
                "quantization": "IQ3_XXS",
                "ggufFile": "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision", "multilingual"],
                "note": (
                    "ISTA's mixed-precision build (12.6 GB) with one mmproj for images (2.1 GB). About 10 GB goes on the "
                    "graphics card, so it suits 16 GB cards. Its authors measured it at 99.7% of the full model. Needs "
                    "llama.cpp b13549 or newer. Apache 2.0 with Meta's usage policy."
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "llama.cpp",
            },
            {
                "id": "meta-models/Muse-Glimmer-30B-GGUF-q4km",
                "licence": licences.APACHE_2_0,
                "name": "Muse Glimmer 30B GGUF Q4_K_M",
                "repo": "meta-models/Muse-Glimmer-30B-GGUF",
                "link": "https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF",
                "paramsB": 29.6,
                "sizeGb": 19.8,
                "format": "GGUF",
                "quantization": "Q4_K_M",
                "ggufFile": "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision", "multilingual"],
                "note": "Official GGUF (16.8 GB) plus mmproj (1.4 GB) and a DFlash draft model (1.6 GB) for speculative decoding.",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-08",
            },
        ],
    },
    {
        # Thinking Machines Inkling 2 Mini (2026-11-20, FU-540). The middle 12 of 24 layers run three times with
        # shared weights. Unsloth's root GGUFs use a looped layout only their own llama.cpp builds read; the
        # ``Mainline_Support/*.gguf_file`` copies hold the same tensors in the ``inkling2_loop`` layout upstream
        # llama.cpp reads from b12611 (the bundled b12649 qualifies). ``text_gguf.ensure_gguf_aliases`` gives the
        # pinned file its ``.gguf`` name on disk. One row: the text catalog pins one file per repo, so the
        # UD-Q3_K_XL (13.6 GB) and UD-Q8_K_XL (22.9 GB) quants of the same repo wait for per-row pins (FU-605).
        "id": "inkling-2",
        "name": "Inkling 2",
        "provider": "Thinking Machines",
        "headline": "26B mixture of experts with 3.4B active and looped layers: text and images, 1M context.",
        "summary": "Thinking Machines' Inkling 2 Mini (released 2026-11-20): 26.4B MoE, 3.4B active, middle layers run three times, image input, 1M context. Apache 2.0.",
        "description": (
            "Inkling 2 Mini is a 26.4B mixture-of-experts model with 3.4B parameters active per token (8 of 128 "
            "experts). Its 24 layers mix local and global attention, and the middle 12 run three times with shared "
            "weights, so each token passes through 48 layers. It reads images through a vision encoder and takes "
            "up to 1M tokens of context. The Unsloth Dynamic Q4_K_M GGUF is 16.6 GB, which fits a 24 GB card or a "
            "32 GB Mac. Apache 2.0, with Thinking Machines' acceptable use policy."
        ),
        "updatedLabel": "Released Nov 2026",
        "popularityLabel": "New",
        "likesLabel": "Thinking Machines",
        "badges": ["Mixture of experts", "Vision", "Long context", "Apache 2.0"],
        "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
        "defaultVariantId": "unsloth/Inkling-2-Mini-GGUF",
        "readme": [
            "Inkling 2 Mini runs its middle 12 layers three times per token, so it computes like a 48-layer model while storing 24. Each pass keeps its own context cache, which the memory estimate counts.",
            "The GGUF comes from the repo's Mainline_Support folder, the copy upstream llama.cpp reads; the app runs it on the bundled llama.cpp on Windows, macOS and Linux. An mmproj for images downloads with it.",
            "The publisher recommends temperature 1.0 with top-p 1.0 and no top-k or min-p.",
        ],
        "variants": [
            {
                "id": "unsloth/Inkling-2-Mini-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "Inkling 2 Mini GGUF UD-Q4_K_M",
                "repo": "unsloth/Inkling-2-Mini-GGUF",
                "link": "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF",
                "paramsB": 26.4,
                "sizeGb": 16.6,
                "format": "GGUF",
                "quantization": "UD-Q4_K_M",
                "ggufFile": "Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file",
                # FU-541: RTX 4090, llama.cpp b12649, 8,192 context, f16 KV, mmproj loaded, 300-token replies.
                "measuredGpuGb": 18.0,
                "measuredGpuTokS": 63.7,
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    (
                        "Unsloth Dynamic Q4_K_M (16.6 GB) plus a 0.6 GB F16 mmproj for images. About 18 GB of VRAM at 8K "
                        "context with images on; at 64K context about 22 GB without images, close to a 24 GB card's limit. "
                        "Apache 2.0."
                    )
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-11",
            },
            {
                "id": "mlx-community/Inkling-2-Mini-4bit",
                "licence": licences.APACHE_2_0,
                "name": "Inkling 2 Mini MLX 4-bit",
                "repo": "mlx-community/Inkling-2-Mini-4bit",
                "link": "https://huggingface.co/mlx-community/Inkling-2-Mini-4bit",
                "paramsB": 26.4,
                "activeParamsB": 3.4,
                "sizeGb": 17.3,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    "Text and images on Apple silicon through mlx-vlm 0.8.4 or newer; 32 GB of memory or more."
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-11",
            },
            {
                "id": "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
                "licence": licences.APACHE_2_0,
                "name": "Inkling 2 Mini MLX 4-bit (MTPLX)",
                "repo": "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
                "link": "https://huggingface.co/Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
                "paramsB": 26.4,
                "activeParamsB": 3.4,
                "sizeGb": 16.0,
                "format": "MLX",
                "quantization": "4-bit",
                "capabilities": ["reasoning", "coding", "agents", "tool-use", "vision"],
                "note": (
                    "Runs only on MTPLX 3, which adds a DFlash 2 draft model on Macs with 32 GB or more (downloaded on the first start). "
                    "For Macs with 24 GB or more."
                ),
                "contextWindow": "1M",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2026-12",
            },
        ],
    },
    {
        "id": "nemotron-3-5-bolt-74b",
        "name": "Nemotron 3.5 Bolt 74B",
        "provider": "NVIDIA",
        "headline": "A 74B mixture-of-experts model pruned to fit a 24 GB graphics card.",
        "summary": "Oct 2026: 74B total / 9B active, 256K context, thinking toggle, built for local agents. One 22 GB file.",
        "description": (
            "Nemotron 3.5 Bolt is NVIDIA's 74B-total / 9B-active hybrid mixture-of-experts, searched and distilled "
            "from the larger Super model so the quantised weights stay under 24 GB at 128K context. It is tuned for "
            "tool calling, web browsing and terminal use; thinking is switched through the chat template. "
            "OpenMDW-1.1 licence."
        ),
        "updatedLabel": "Released Oct 2026",
        "popularityLabel": "New release",
        "likesLabel": "NVIDIA official",
        "badges": ["Reasoning", "Agents", "Long context", "24 GB card"],
        "capabilities": ["reasoning", "agents", "tool-use", "coding"],
        "defaultVariantId": "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF",
        "readme": [
            "Only 9B of the 74B parameters work on each token, and NVIDIA pruned the experts so the quantised file stays under 24 GB at 128K context.",
            "The architecture is supported by the bundled llama.cpp on Windows, macOS and Linux. Turn thinking on or off in the chat template.",
        ],
        "variants": [
            {
                "id": "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF",
                "licence": licences.OPENMDW_1_1,
                "name": "Nemotron 3.5 Bolt 74B-A9B 24GB GGUF",
                "repo": "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF",
                "link": "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF",
                "ggufFile": "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf",
                "paramsB": 74.0,
                "sizeGb": 22.0,
                "format": "GGUF",
                "quantization": "Mixed (NVIDIA 24 GB build)",
                "capabilities": ["reasoning", "agents", "tool-use", "coding"],
                "note": (
                    (
                        "NVIDIA's own 22 GB file; the card targets a 24 GB card at 128K context, so a long context leaves "
                        "little room and some experts may spill to system memory."
                    )
                ),
                "contextWindow": "256K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2026-10",
            },
        ],
    },
    {
        "id": "gpt-oss",
        "name": "gpt-oss",
        "provider": "OpenAI",
        "headline": "OpenAI's open-weight reasoning pair: 20B for one GPU, 120B for a big workstation.",
        "summary": "21B and 117B mixture-of-experts reasoning models, Apache 2.0, 128K context, native MXFP4 weights.",
        "description": (
            "gpt-oss-20b and gpt-oss-120b are OpenAI's open-weight reasoning models with adjustable reasoning "
            "effort and tool use. The weights ship in MXFP4, so the 20B file is about 12 GB and the 120B about 63 GB. "
            "Apache 2.0."
        ),
        "updatedLabel": "Released Aug 2025",
        "popularityLabel": "OpenAI official",
        "likesLabel": "OpenAI official",
        "badges": ["Reasoning", "Agents", "Apache 2.0"],
        "capabilities": ["reasoning", "tool-use", "coding", "agents"],
        "defaultVariantId": "ggml-org/gpt-oss-20b-GGUF",
        "readme": [
            "Both sizes are mixture-of-experts models whose weights are already stored in MXFP4, so the downloads are small for their size.",
            "Reasoning effort (low, medium, high) is set in the chat template. The 20B GGUF comes with a small draft file for speculative decoding.",
        ],
        "variants": [
            {
                "id": "ggml-org/gpt-oss-20b-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "gpt-oss 20B GGUF",
                "repo": "ggml-org/gpt-oss-20b-GGUF",
                "link": "https://huggingface.co/ggml-org/gpt-oss-20b-GGUF",
                "ggufFile": "gpt-oss-20b-MXFP4.gguf",
                "paramsB": 21.0,
                "sizeGb": 12.1,
                "format": "GGUF",
                "quantization": "MXFP4",
                "capabilities": ["reasoning", "tool-use", "coding", "agents"],
                "note": "Fits a 16 GB card.",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2025-08",
            },
            {
                # The official conversion is one file of 63.4 GB, over the 50 GB the app can download; this one is in two.
                "id": "bartowski/openai_gpt-oss-120b-GGUF",
                "licence": licences.APACHE_2_0,
                "name": "gpt-oss 120B GGUF",
                "repo": "bartowski/openai_gpt-oss-120b-GGUF",
                "link": "https://huggingface.co/bartowski/openai_gpt-oss-120b-GGUF",
                "ggufFile": "openai_gpt-oss-120b-MXFP4_MOE/openai_gpt-oss-120b-MXFP4_MOE-00001-of-00002.gguf",
                "paramsB": 117.0,
                "sizeGb": 63.4,
                "format": "GGUF",
                "quantization": "MXFP4",
                "capabilities": ["reasoning", "tool-use", "coding", "agents"],
                "note": "Needs about 64 GB of memory; on a 24 GB card the experts run from system memory.",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "llama.cpp",
                "releaseDate": "2025-08",
            },
            {
                "id": "mlx-community/gpt-oss-20b-MXFP4-Q8",
                "licence": licences.APACHE_2_0,
                "name": "gpt-oss 20B MLX",
                "repo": "mlx-community/gpt-oss-20b-MXFP4-Q8",
                "link": "https://huggingface.co/mlx-community/gpt-oss-20b-MXFP4-Q8",
                "paramsB": 21.0,
                "sizeGb": 12.1,
                "format": "MLX",
                "quantization": "MXFP4-Q8",
                "capabilities": ["reasoning", "tool-use", "coding", "agents"],
                "note": "For a 16 GB Mac and up.",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2025-08",
            },
            {
                "id": "mlx-community/gpt-oss-120b-MXFP4-Q8",
                "licence": licences.APACHE_2_0,
                "name": "gpt-oss 120B MLX",
                "repo": "mlx-community/gpt-oss-120b-MXFP4-Q8",
                "link": "https://huggingface.co/mlx-community/gpt-oss-120b-MXFP4-Q8",
                "paramsB": 117.0,
                "sizeGb": 63.5,
                "format": "MLX",
                "quantization": "MXFP4-Q8",
                "capabilities": ["reasoning", "tool-use", "coding", "agents"],
                "note": "For a 96 GB Mac and up.",
                "contextWindow": "128K",
                "launchMode": "direct",
                "backend": "mlx",
                "releaseDate": "2025-08",
            },
        ],
    },
]


def _flatten_catalog() -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []
    for family in MODEL_FAMILIES:
        for variant in family["variants"]:
            flattened.append(
                {
                    **variant,
                    "familyId": family["id"],
                    "familyName": family["name"],
                    "provider": family["provider"],
                }
            )
    return flattened


CATALOG: list[dict[str, Any]] = _flatten_catalog()
