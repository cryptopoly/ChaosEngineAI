"""TensorFold model registry and routing helpers.

TensorFold (https://github.com/ashhart/TensorFold, MIT) is a local
OpenAI-compatible server for Apple Silicon whose per-family kernels verify
speculative drafts *exactly*: a drafted reply is byte-identical to the
serial reply, so drafting costs no quality. It serves only the model
families it has a recipe for, and only checkpoints whose storage format
matches what each family's kernels read.

This module is pure data + tiny filesystem helpers (no heavy imports) so the
controller, the engine and the system-stats payload can all consult it:

* ``TENSORFOLD_FAMILIES`` — the families TensorFold serves on MLX, their
  ``config.json`` ``model_type`` values, the checkpoints its docs name as
  tested, and each family's optional external draft model. A family needs a
  ``load()`` in its TensorFold package to be listed (Qwen3.6-35B-A3B gained
  its Mac engine in 0.6.5).
* ``match_model`` — which family (if any) a model belongs to, and how it
  should be routed (see :class:`TensorFoldMatch`).
* ``resolve_model_dir`` / ``native_context_window`` — locate the local
  snapshot the server is started on, without ever touching the network.

Every fact below was taken from TensorFold's source at v0.6.6 (the last
Python release: ``src/tensorfold/families/*/__init__.py`` ``MODEL_TYPES`` /
``MODELS`` / ``DRAFTER``), then checked against the native binary's
``tensorfold capabilities --json`` and recipe docs (1.2.7, re-checked at
1.2.8 and 1.2.9). Families the native binary does not serve carry ``native=False``. The
rows after Ternary Bonsai 2 were added from the 1.2.7 binary itself (FU-168),
Flint from 1.2.8; a row with no ``tested_repos`` accounts for a family the
binary reports that the app cannot offer, and its ``note`` says why. The family
lists were last compared at 1.3.8: the Linux archive's own ``capabilities
--json`` for CUDA and ``zig/src/native/metal.zig`` for Metal (not run on a Mac).
The last rows are CUDA-only families and the ones newer releases added.
Re-check it when the pin in
``scripts/install-tensorfold.sh`` or ``NATIVE_VERSION`` moves.

Which families the *installed* binary serves is read at runtime
(``_tensorfold_native.family_report`` / ``serves_family``); ``native`` is the
answer only when no binary is installed, and marks the rows the older Python
install keeps serving (D-77).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from backend_service.helpers.module_files import module_spec

@dataclass(frozen=True)
class TensorFoldFamily:
    key: str
    title: str
    # ``config.json`` ``model_type`` values the family serves.
    model_types: tuple[str, ...]
    # Checkpoints TensorFold's docs name as tested on MLX, under the ids our
    # catalog lists.
    tested_repos: tuple[str, ...]
    # Optional external draft model the Mac engine can draft with.
    drafter: str | None = None
    # Extra ``tensorfold serve`` flags that go with that drafter.
    drafter_args: tuple[str, ...] = ()
    # True when no other engine we ship can load the family on Apple Silicon
    # (stock mlx-lm has no such architecture), so a model of this family is
    # always sent to TensorFold — or fails with an install hint.
    exclusive: bool = False
    # Minimum Mac unified memory TensorFold's docs state, for the UI.
    min_memory_gb: int | None = None
    # True when TensorFold's ``--vision`` reads images for this family's tested
    # checkpoint (docs/vision.md: dense Qwen3.5/3.8 checkpoints that ship their
    # vision tower). Matching is by exact repo id, so this holds for every
    # checkpoint that can match the family; revisit if a text-only conversion
    # of the same family is ever added.
    vision: bool = False
    # Other ids of the same checkpoints: 0.6.3 moved Vontra/<name> to
    # TensorFold/<name> (the old ids redirect), so a model downloaded under
    # either name matches. Used for matching only, never listed.
    repo_aliases: tuple[str, ...] = ()
    # False when the native 1.x binary does not serve this checkpoint (its
    # ``capabilities --json`` lacks the family, or its docs say it refuses
    # it); only the older Python install (0.6.6) can. Checked at v1.2.9.
    native: bool = True
    # True when the binary lists this row's ``model_type`` yet refuses its
    # checkpoint by name (1.2.7 to 1.2.9 serve the dense Gemma 4 31B and 12B
    # under ``gemma4`` and refuse the 26B-A4B: ``GemmaMoeNotServed`` on
    # ``enable_moe_block``), so the binary's family list is no evidence that
    # it serves this row. Re-check when NATIVE_VERSION moves.
    native_refuses: bool = False
    # What the app cannot offer and why (needs conversion, two Macs, no
    # released checkpoint, a speech model, ...). Required when
    # ``tested_repos`` is empty: such a row is listed so the binary's family
    # report is accounted for, but nothing matches it by repo.
    note: str = ""


TENSORFOLD_FAMILIES: tuple[TensorFoldFamily, ...] = (
    TensorFoldFamily(
        key="qwen3_8_dense",
        title="Qwen3.8 dense",
        model_types=("qwen3_5",),
        tested_repos=("Vontra/Qwen3.8-27B-MLX-4bit",),
        repo_aliases=("TensorFold/Qwen3.8-27B-MLX-4bit",),
        drafter="z-lab/Qwen3.8-27B-DFlash2",
        vision=True,
    ),
    TensorFoldFamily(
        key="qwen3_8_flash_next",
        title="Qwen3.8 Flash Next",
        model_types=("qwen4_exp", "qwen3_8_flash_next"),
        tested_repos=("Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP",),
        repo_aliases=("TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP",),
        exclusive=True,
        min_memory_gb=128,
    ),
    TensorFoldFamily(
        key="nemotron_h",
        title="Nemotron 3.5 Lightning",
        model_types=("nemotron_h",),
        tested_repos=("Vontra/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit",),
        repo_aliases=("TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit",),
    ),
    TensorFoldFamily(
        # New in 0.6.5: drafts with the checkpoint's own MTP layer
        # (mtp-4bit.safetensors), so no external draft model.
        key="qwen3_6_moe",
        title="Qwen3.6 MoE",
        model_types=("qwen3_5_moe",),
        tested_repos=("TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP",),
    ),
    TensorFoldFamily(
        key="gemma4",
        title="Gemma 4",
        model_types=("gemma4", "gemma4_text"),
        tested_repos=("mlx-community/gemma-4-26b-a4b-it-4bit",),
        drafter="z-lab/gemma-4-26B-A4B-it-DFlash",
        drafter_args=("--drafter-bits", "8"),
        # 1.x serves the dense 31B and 12B and refuses this 26B-A4B; its
        # --drafter-bits takes only 0 or 4.
        native=False,
        native_refuses=True,
    ),
    TensorFoldFamily(
        key="glm5_flash",
        title="GLM-5.3-Flash",
        model_types=("glm5_next",),
        tested_repos=("Vontra/GLM-5.3-Flash-MLX-4bit-MTP",),
        repo_aliases=("TensorFold/GLM-5.3-Flash-MLX-4bit-MTP",),
        # The optional incoai DFlash2 drafter is CUDA-only and carries
        # non-commercial terms; the Mac engine drafts with the MTP layer.
        exclusive=True,
        min_memory_gb=256,
    ),
    TensorFoldFamily(
        # 1.2.8's experimental Metal DeepSeek is a different family
        # (``deepseek_v41``, FP8 only, behind TF_EXPERIMENTAL and not listed by
        # ``capabilities --json``); this MLX 4-bit V4-Flash stays on Python.
        key="deepseek_v4_flash",
        title="DeepSeek-V4-Flash",
        model_types=("deepseek_v4",),
        tested_repos=("mlx-community/DeepSeek-V4-Flash-4bit",),
        drafter="TensorFold/DeepSeek-V4-Flash-DSpark-MLX",
        exclusive=True,
        native=False,
        min_memory_gb=256,
    ),
    TensorFoldFamily(
        key="ternary_bonsai_2",
        title="Ternary Bonsai 2",
        model_types=("prism_hadamard_qwen35",),
        tested_repos=("prism-ml/Ternary-Bonsai-2-27B-mlx-2bit",),
        drafter="z-lab/Qwen3.8-27B-DFlash2",
        exclusive=True,
        native=False,
        min_memory_gb=32,
    ),
    # --- Families the native 1.2.7 binary added (FU-168). Repos, formats and
    # memory come from the binary (`capabilities --json`, `info`) and its
    # recipes (docs/recipes/*.md at v1.2.7); every repo was checked on the Hub
    # on 2026-11-11. "Metal" / "CUDA" below is what the docs record as run.
    TensorFoldFamily(
        # Metal (1.2.4+), official MLX 4/6/8-bit, served as stored. The app also
        # runs these on its bundled lfm3 port, so the family is "tested", not
        # exclusive: TensorFold when speculative decoding is ticked.
        key="lfm3",
        title="LFM3",
        model_types=("lfm3",),
        tested_repos=(
            "LiquidAI/LFM3-1.7B-MLX-4bit",
            "LiquidAI/LFM3-1.7B-MLX-6bit",
            "LiquidAI/LFM3-1.7B-MLX-8bit",
        ),
    ),
    TensorFoldFamily(
        # 1.2.7 to 1.2.9 listed lfm3_vl and refused to serve it (checked
        # 2026-11-11 on LiquidAI/LFM3-VL-2B-MLX-4bit). 1.3.6 serves the official
        # MLX 4/6/8-bit checkpoints on Metal, images with --vision (release notes;
        # not run here). List the repos, with vision=True, after a Mac run.
        key="lfm3_vl",
        title="LFM3-VL",
        model_types=("lfm3_vl",),
        tested_repos=(),
        note=(
            "TensorFold serves LiquidAI/LFM3-VL-2B-MLX-4bit/6bit/8bit on Metal from 1.3.6, images with --vision. "
            "Not offered until it has been run on a Mac here."
        ),
    ),
    TensorFoldFamily(
        # LFM2.5-24B-A2B: Metal (M4 Pro checked) for the MLX 4/6/8-bit exports,
        # CUDA (1.2.5, GB10 checked) for the 4-bit one. Stock mlx-lm loads it too.
        key="lfm2_moe",
        title="LFM2.5-24B-A2B",
        model_types=("lfm2_moe",),
        tested_repos=(
            "LiquidAI/LFM2.5-24B-A2B-MLX-4bit",
            "LiquidAI/LFM2.5-24B-A2B-MLX-6bit",
            "LiquidAI/LFM2.5-24B-A2B-MLX-8bit",
        ),
    ),
    TensorFoldFamily(
        # The `llama` family admits only the two Nanbeige4.3-33B releases it was
        # checked against and refuses any other llama checkpoint by name. Metal
        # only, M5 or later. The bf16 release (61.7 GiB of weights) also loads
        # on stock mlx-lm, so it is "tested".
        key="nanbeige4_3",
        title="Nanbeige4.3-33B",
        model_types=("llama",),
        tested_repos=("Nanbeige/Nanbeige4.3-33B",),
        drafter="Nanbeige/Nanbeige4.1-3B",
        note=(
            "Metal only, and only on an M5 or later Mac: prompts run on Metal 4 tensor units and M1 to M4 are "
            "refused at load (the app then falls back to standard MLX)."
        ),
    ),
    TensorFoldFamily(
        # Nanbeige's own INT4 release (compressed-tensors, groups of 32, 21.0
        # GiB), read in place. mlx-lm does not read compressed-tensors, so only
        # TensorFold serves it. ``llama`` is shared with stock mlx-lm, so a
        # local config never routes here; only the repo id does.
        key="nanbeige4_3_int4",
        title="Nanbeige4.3-33B INT4",
        model_types=("llama",),
        tested_repos=("Nanbeige/Nanbeige4.3-33B-INT4",),
        drafter="Nanbeige/Nanbeige4.1-3B",
        exclusive=True,
        note="Metal only, and only on an M5 or later Mac: M1 to M4 are refused at load.",
    ),
    TensorFoldFamily(
        # Spark-X2.6-4B (spark2_5): Metal serves the bf16 release as published
        # (7.7 GiB of weights, M5 Ultra checked). CUDA needs an MLX affine
        # conversion first and refuses the bf16 release. Stock mlx-lm loads it.
        key="spark2_5",
        title="Spark-X2.6-4B",
        model_types=("spark2_5",),
        tested_repos=("XHToken/Spark-X2.6-4B",),
    ),
    TensorFoldFamily(
        # MiniMax-M3.1-Flash (428B-A23B), Metal on one 256 GB M5 Ultra, from two
        # community affine conversions that carry the DSpark and DFlash2 heads;
        # images with --vision. CUDA serves it only at TP=2 on two GB10s.
        key="minimax_m3_1_flash",
        title="MiniMax-M3.1-Flash",
        model_types=("minimax_m3_vl",),
        tested_repos=(
            "BobClawblaw/MiniMax-M3.1-Flash-MLX-mix256k",
            "BobClawblaw/MiniMax-M3.1-Flash-MLX-mix34",
        ),
        vision=True,
        min_memory_gb=256,
    ),
    TensorFoldFamily(
        # Recursive's Flint 40B-A2.5B (flint), new in 1.2.8: Metal only, from
        # Recursive's own MLX export (affine 4-bit g64, 8-bit embedding; 22.6
        # GB on disk, 21.4 GiB resident; Apache-2.0; not gated, model_type
        # checked on the Hub 2026-11-14). Upstream checked it on M5 only and
        # calls M1-M4 untested, but the binary does not refuse them. Its load
        # budget is 75% of RAM, so 21.4 GiB needs a 32 GB Mac. Stock mlx-lm has
        # no flint architecture, so only TensorFold loads it.
        # Not offered yet: Flint always reasons and the server answers 400 to
        # `enable_thinking: false`, which the engine sends whenever thinking is
        # off (every non-streaming turn). Offer it (tested_repos, exclusive=True,
        # a catalog row, the E2E family list) once the engine leaves that flag
        # out for always-reasoning families and a load has been run here.
        key="flint",
        title="Recursive Flint 40B-A2.5B",
        model_types=("flint",),
        tested_repos=(),
        min_memory_gb=32,
        note=(
            "RecursiveSI/flint-int4 (MLX 4-bit, 22.6 GB), Metal only, checked upstream on M5 Macs (M1 to M4 "
            "untested). It always reasons and refuses requests that turn thinking off, which the app's engine "
            "sends today, so it is not offered yet."
        ),
    ),
    TensorFoldFamily(
        key="gemma4_12b",
        title="Gemma 4 12B",
        model_types=("gemma4_unified",),
        tested_repos=(),
        note=(
            "Served from a local conversion of google/gemma-4-12B-it to MLX 4-bit made with TensorFold's own "
            "converter (needs Python, mlx and mlx-lm); no converted checkpoint is published, and the bf16 release "
            "is not a format the family reads. Metal needs an M5 for its MTP assistant; CUDA serves the 4-bit "
            "conversion on a GB10."
        ),
    ),
    TensorFoldFamily(
        key="step5_preview",
        title="Step-5-Preview",
        model_types=("step5_vl",),
        tested_repos=(),
        exclusive=True,
        min_memory_gb=256,
        note=(
            "StepFun ships FP8 (650 GB), which no Mac holds; TensorFold serves a local 2-bit affine conversion "
            "(166.9 GiB of text weights) made with its own Python tool, on one 256 GB Mac. Metal only."
        ),
    ),
    TensorFoldFamily(
        key="glm5_3_exlr8",
        title="GLM-5.3",
        model_types=("glm_moe_dsa",),
        tested_repos=(),
        min_memory_gb=256,
        note=(
            "On Metal it needs two 256 GB M5 Ultra Macs joined by Thunderbolt 5 with MCDMA, each holding half of "
            "kindlingai/glm-5.3-exlr8-k2-k3-k4 (about 160 GB resident per Mac). CUDA (1.3.6) serves an EXL3 pack "
            "at three ranks, or three shares in one process. The app offers neither."
        ),
    ),
    TensorFoldFamily(
        key="kimi_k3",
        title="Kimi K3 / K3.1",
        model_types=("kimi_k3", "kimi_k31"),
        tested_repos=(),
        note=(
            "Groundwork only in 1.2.7: run on synthetic weights, never on the released checkpoints "
            "(moonshotai/Kimi-K3 and moonshotai/Kimi-K3.1-Pro, about 1.56 TB each), which the binary refuses "
            "by its own memory budget on one Mac. K3.1 is capped at 2,047 tokens. Metal only."
        ),
    ),
    TensorFoldFamily(
        key="qwen4_dense",
        title="Qwen4 dense",
        model_types=("qwen4", "qwen4_text"),
        tested_repos=(),
        note=(
            "Prepared for a dense Qwen4 that has not been released: the Metal and CUDA gates pass on synthetic "
            "weights only, and no real checkpoint has been run."
        ),
    ),
    TensorFoldFamily(
        key="fish_drama3",
        title="Fish Audio Drama 3",
        model_types=("fish_omni",),
        tested_repos=(),
        note=(
            "A speech model (fishaudio/drama-3, plotarmordev/drama-3-NVFP4-Pruned) served on /v1/audio/speech, "
            "on Metal and CUDA. The app's TensorFold engine is a chat engine, so it is not offered there; its "
            "licence also limits voice imitation."
        ),
    ),
    # --- CUDA-only families (FU-168): reported by the CUDA builds' `capabilities
    # --json` (the Windows 1.2.6 source build; `zig/src/native/cuda_families.zig`
    # at v1.2.7), never by the Metal build. Facts from the v1.2.7 README, recipes
    # and CHANGELOG; repos checked on the Hub by metadata on 2026-11-14. None is
    # offered until a served run on a card is recorded (a `NATIVE_MODELS` row with
    # measured VRAM is the 4090 job). Not exclusive, so a local config never routes
    # here: `kolibri1` is also the architecture the app's own MLX port loads.
    TensorFoldFamily(
        key="dory",
        title="Nemotron-Labs Dory 1.0 4B",
        model_types=("dory",),
        tested_repos=(),
        note=(
            "NVIDIA's looped 4B model (nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4, ModelOpt NVFP4), served at 1 to "
            "4 passes over its recurrent block. CUDA only (checked upstream on a GB10). Not offered until it has "
            "been run on a card here."
        ),
    ),
    TensorFoldFamily(
        key="kolibri1_fp8",
        title="Kolibri-1 (block FP8)",
        model_types=("kolibri1",),
        tested_repos=(),
        note=(
            "Aleph Alpha's research checkpoint (Aleph-Alpha/Kolibri-1, block FP8, 74 GB) on one NVIDIA GPU, text "
            "only, copy drafts. CUDA only (checked upstream on a GB10). The app's Kolibri 1 MLX builds keep loading "
            "on its own MLX port. Not offered until it has been run on a card here."
        ),
    ),
    TensorFoldFamily(
        key="lfm2_vl_d1",
        title="Liquid AI d1-3B",
        model_types=("lfm2_vl",),
        tested_repos=(),
        note=(
            "LiquidAI/d1-3B, an LFM2-VL decision model served on /v1/systemone and /v1/decisions; TensorFold refuses "
            "chat requests to it, so the app's chat engine cannot use it. CUDA only."
        ),
    ),
    TensorFoldFamily(
        key="nemotron_super_vl",
        title="Nemotron 3.5 Super VL 120B-A12B",
        model_types=("nemotron_h_omni",),
        tested_repos=(),
        note=(
            "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 (70.8 GiB of weights, images with --vision) on one "
            "or two GB10s. CUDA only, and larger than a 24 or 32 GB card. Not offered until it has been run on a "
            "card here."
        ),
    ),
    # CUDA families new in 1.2.8 (`zig/src/native/cuda_families.zig` at v1.2.8).
    # Neither is a chat model the app's engine can use. The Metal build lists
    # ``qwen3`` too (1.3.4 on). ``qwen3`` is also the
    # stock Qwen3 architecture, so this row is not exclusive and never routes
    # by config.
    TensorFoldFamily(
        key="qwen3_embed_rerank",
        title="Qwen3 Embedding / Reranker",
        model_types=("qwen3",),
        tested_repos=(),
        note=(
            "Qwen/Qwen3-Embedding-* on /v1/embeddings and Qwen/Qwen3-Reranker-* on /v1/rerank, from the published "
            "BF16 weights, on CUDA and (newer releases) Metal. Not chat models, so the app's chat engine does not "
            "offer them."
        ),
    ),
    TensorFoldFamily(
        key="dots_ocr",
        title="dots.mocr",
        model_types=("dots_ocr",),
        tested_repos=(),
        note=(
            "dots-studio/dots.mocr (BF16), an OCR model. CUDA only for text prompts (images are refused there; OCR "
            "with images runs on TensorFold's HIP engine). Not offered in chat."
        ),
    ),
    # --- Types that no row named, compared at 1.3.7 (qwen2 at 1.3.8, inkling2 at 1.3.10). None is offered: nothing
    # here has been run on this project's hardware, and none is exclusive, so a
    # local config never routes here.
    TensorFoldFamily(
        key="nemotron_bolt_metal",
        title="Nemotron 3.5 Bolt (Metal)",
        model_types=("nemotron_h_puzzle",),
        tested_repos=(),
        note=(
            "The Metal build's own type for Nemotron 3.5 Bolt (MLX affine weights); the CUDA build serves Bolt under "
            "nemotron_h. Not offered until it has been run on a Mac here."
        ),
    ),
    TensorFoldFamily(
        key="inkling2_mini",
        title="Inkling 2 Mini",
        model_types=("inkling2_loop",),
        tested_repos=(),
        note=(
            "Native serving from 1.3.5: Metal (NVFP4, images with --vision; TFQ3 / TFQ5 and EXL3 from 1.3.8) and one "
            "CUDA GPU (NVFP4 / MXFP8 experts, checked upstream on a GB10; TFQ3 / TFQ5 from 1.3.8). The app runs Inkling 2 Mini on llama.cpp; not offered on TensorFold until it "
            "has been run here."
        ),
    ),
    TensorFoldFamily(
        key="sensenova_loop",
        title="SenseNova-Loop-9B",
        model_types=("sensenova_loop",),
        tested_repos=(),
        note=(
            "sensenova/SenseNova-Loop-9B on Metal from 1.3.5 (BF16, AWQ 4-bit; MLX affine from 1.3.6), with vision; "
            "the CUDA build lists it from 1.3.8 (BF16). Not offered until it has been run here."
        ),
    ),
    TensorFoldFamily(
        key="ripple",
        title="Ripple-65B-Preview",
        model_types=("ricursive",),
        tested_repos=(),
        note=(
            "ricursiveAI/Ripple-65B-Preview-NVFP4 (53 GiB) on Metal and CUDA (checked upstream on a GB10), the bf16 "
            "release on Metal only. Larger than a 24 or 32 GB card. Not offered until it has been run here."
        ),
    ),
    TensorFoldFamily(
        key="hy4_flash",
        title="Tencent Hy4-flash",
        model_types=("hy_v4_flash",),
        tested_repos=(),
        note=(
            "Served on Metal (MLX affine) and, from 1.3.8, CUDA (block FP8); the model is under the Tencent Hy "
            "License. Not offered until it has been run here."
        ),
    ),
    TensorFoldFamily(
        key="qwen2_tfq5",
        title="Qwen2 (TFQ5)",
        model_types=("qwen2",),
        tested_repos=(),
        note=(
            "Metal only from 1.3.8, and only TensorFold's own TFQ5 packs of Qwen2 checkpoints. Stock MLX serves "
            "Qwen2, so this row never routes a local model. Not offered until it has been run on a Mac here."
        ),
    ),
    TensorFoldFamily(
        key="inkling2_exl3",
        title="Inkling 2 (EXL3)",
        model_types=("inkling2",),
        tested_repos=(),
        note=(
            "Metal only from 1.3.10, and only EXL3 weights (TensorFold's small Inkling 2 engine). The app runs "
            "Inkling 2 on llama.cpp. Not offered until it has been run on a Mac here."
        ),
    ),
    TensorFoldFamily(
        key="unlimited_ocr",
        title="Unlimited-OCR-2",
        model_types=("unlimited-ocr",),
        tested_repos=(),
        note=(
            "baidu/Unlimited-OCR-2, an OCR model for M5 Macs (Metal). Not offered in chat."
        ),
    ),
    TensorFoldFamily(
        key="kolibri1_1",
        title="Kolibri 1.1",
        model_types=("kolibri1_1",),
        tested_repos=(),
        note=(
            "CUDA only (1.3.7, block FP8, up to 2,048 tokens). Not offered until it has been run on a card here."
        ),
    ),
    TensorFoldFamily(
        key="ernie5_5_moe",
        title="ERNIE 5.5",
        model_types=("ernie5_5_moe",),
        tested_repos=(),
        note=(
            "CUDA only (1.4.1, block FP8 and MXFP4 weights). Not offered until it has been run on a card here."
        ),
    ),
    # --- Types first listed by the macOS 1.4.7 build (2026-12-20). None is offered until it has been run here.
    TensorFoldFamily(
        key="muse_glimmer",
        title="Muse Glimmer 1.5",
        model_types=("muse_glimmer", "muse_glimmer_text"),
        tested_repos=(),
        note=(
            "Meta's 30B Muse Glimmer 1.5 on Metal from 1.4.7 (BF16; text-only and with images) and on CUDA by 1.5.1 "
            "(BF16, NVFP4, EXL3). The app runs it on llama.cpp; not offered on TensorFold until it has been run here."
        ),
    ),
    TensorFoldFamily(
        key="nemochonk",
        title="Mistral NemoChonk (Mistral 5 Nano / Flash)",
        model_types=("nemochonk",),
        tested_repos=(),
        note=(
            "Mistral 5 Nano-95B and Flash-422B on Metal from 1.4.7 (MXFP4, MXFP8, BF16, TFQ6). Larger than most "
            "Macs hold. Not offered until it has been run here."
        ),
    ),
    TensorFoldFamily(
        key="mistral_large5",
        title="Mistral Large 5",
        model_types=("mistral_large5",),
        tested_repos=(),
        note="Metal from 1.4.7 (MXFP4, MXFP8, BF16, TFQ6); far larger than a desktop's memory. Not offered.",
    ),
    TensorFoldFamily(
        key="nanbeige",
        title="Nanbeige",
        model_types=("nanbeige",),
        tested_repos=(),
        note="Metal from 1.4.7 and CUDA by 1.5.1 (BF16). Not offered until it has been run here.",
    ),
    # --- Types first listed by the Linux CUDA 1.5.1 build (2026-12-30). None is offered until it has been run here.
    TensorFoldFamily(
        key="ling3",
        title="Ling 3.3",
        model_types=("bailing_hybrid", "bailing_moe_v3_vl"),
        tested_repos=(),
        note="CUDA from 1.5.1 (BF16, block FP8, EXL3). Not offered until it has been run on a card here.",
    ),
    TensorFoldFamily(
        key="ministral3",
        title="Ministral 3",
        model_types=("ministral3",),
        tested_repos=(),
        note="CUDA from 1.5.1 (BF16, NVFP4, FP8). The app runs it on llama.cpp; not offered here until it has been run.",
    ),
    TensorFoldFamily(
        key="qwen4_moe_alias",
        title="Qwen4 MoE (qwen4_moe type)",
        model_types=("qwen4_moe", "qwen4_moe_text"),
        tested_repos=(),
        note=(
            "A second type name for Qwen4 mixture-of-experts checkpoints on Metal (listed by 1.4.2 and 1.4.7). The "
            "app runs Qwen4-35B-A3B on llama.cpp, Splash or MTPLX; not offered on TensorFold until it has been run here."
        ),
    ),
    TensorFoldFamily(
        key="mistral_metal",
        title="Mistral (Metal)",
        model_types=("mistral", "mistral_contrastive"),
        tested_repos=(),
        note=(
            "Mistral-architecture checkpoints on Metal (BF16, MLX 4- and 8-bit, int4 compressed tensors; the "
            "contrastive type in BF16), listed by 1.4.2 and 1.4.7. Stock MLX serves them; not offered here."
        ),
    ),
    TensorFoldFamily(
        key="inkling2_mini_text",
        title="Inkling 2 Mini (text only)",
        model_types=("inkling2_loop_text",),
        tested_repos=(),
        note=(
            "The text-only Inkling 2 Mini type on Metal from 1.4.7 (NVFP4, TFQ3, TFQ5, MLX 4-bit). The app runs "
            "Inkling 2 Mini on llama.cpp; not offered on TensorFold until it has been run here."
        ),
    ),
    TensorFoldFamily(
        key="muse_spark",
        title="Muse Spark Open",
        model_types=("muse_spark",),
        tested_repos=(),
        note=(
            "An EXL3 pack of Muse Spark Open on two GB10s as tensor-parallel ranks. CUDA only; the app runs one "
            "machine, so it does not offer it."
        ),
    ),
    TensorFoldFamily(
        key="nemotron_transcribe",
        title="Nemotron 3.5 Transcribe",
        model_types=("nemo_speechlm",),
        tested_repos=(),
        note=(
            "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B, a speech model that takes audio in chat requests. CUDA "
            "only (checked upstream on a GB10). The app's TensorFold engine sends no audio, so it is not offered."
        ),
    ),
    TensorFoldFamily(
        key="zonos3_mini",
        title="ZONOS3 Mini",
        model_types=("zonos3",),
        tested_repos=(),
        note=(
            "Zyphra/ZONOS3-Mini text to speech on /v1/audio/speech. CUDA only. The app's TensorFold engine is a chat "
            "engine, so it is not offered there."
        ),
    ),
)

_REPO_INDEX: dict[str, TensorFoldFamily] = {
    repo.lower(): family
    for family in TENSORFOLD_FAMILIES
    for repo in (*family.tested_repos, *family.repo_aliases)
}

# A model_type that a non-exclusive family also names (``llama``: the bf16
# Nanbeige loads on stock MLX, its INT4 sibling does not) is no evidence, so
# only the repo id routes those.
_SHARED_MODEL_TYPES = {
    model_type for family in TENSORFOLD_FAMILIES if not family.exclusive for model_type in family.model_types
}
_EXCLUSIVE_MODEL_TYPES: dict[str, TensorFoldFamily] = {
    model_type: family
    for family in TENSORFOLD_FAMILIES
    if family.exclusive
    for model_type in family.model_types
    if model_type not in _SHARED_MODEL_TYPES
}


def supported_repos() -> list[str]:
    """Every checkpoint TensorFold's docs name as tested, for the UI."""
    return [repo for family in TENSORFOLD_FAMILIES for repo in family.tested_repos]


def vision_repos() -> list[str]:
    """Tested checkpoints whose images TensorFold can read (needs the vision extra)."""
    return [repo for family in TENSORFOLD_FAMILIES if family.vision for repo in family.tested_repos]


# Optional pip extras the installer can add to the TensorFold venv, and what
# each one turns on. ``vision`` brings Pillow / transformers / mlx-vlm;
# ``grammar`` brings xgrammar, which pulls in torch.
OPTIONAL_EXTRAS: tuple[str, ...] = ("vision", "grammar")


def read_install_extras(version_file: Path) -> tuple[str, ...]:
    """The extras the installer recorded on the version file's fourth line.

    ``install-tensorfold.sh`` writes ``extras=vision,grammar`` there after its
    import checks pass, so this is a file read, not a probe of the venv. A
    missing file, an older three-line file, or unknown names yield no extras.
    """
    try:
        lines = version_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ()
    if len(lines) < 4 or not lines[3].startswith("extras="):
        return ()
    recorded = {name.strip() for name in lines[3][len("extras="):].split(",")}
    return tuple(extra for extra in OPTIONAL_EXTRAS if extra in recorded)


def exclusive_repos() -> list[str]:
    """Tested checkpoints of families no other shipped engine can load."""
    return [
        repo
        for family in TENSORFOLD_FAMILIES
        if family.exclusive
        for repo in family.tested_repos
    ]


def min_memory_gb_by_repo() -> dict[str, int]:
    """Unified memory (GB) TensorFold's docs state for the checkpoints that name one."""
    return {
        repo: family.min_memory_gb
        for family in TENSORFOLD_FAMILIES
        if family.min_memory_gb
        for repo in family.tested_repos
    }


@dataclass(frozen=True)
class TensorFoldMatch:
    """How a model relates to TensorFold.

    ``tier`` decides routing when the request did not name the engine:

    * ``"exclusive"`` — only TensorFold can run it; always routed (an
      uninstalled TensorFold becomes an install prompt, not a stack trace).
    * ``"tested"`` — a checkpoint TensorFold is tested with that stock MLX
      also loads. It goes to TensorFold when the request asks for speculative
      decoding and TensorFold is installed, the same way the MTPLX lane is
      chosen; otherwise it loads on the standard MLX engine.
    """

    family: TensorFoldFamily
    repo: str | None
    matched_by: str  # "repo" | "config"

    @property
    def tier(self) -> str:
        return "exclusive" if self.family.exclusive else "tested"

    @property
    def supports_vision(self) -> bool:
        return self.family.vision


def _repo_from_path(path: str | None) -> str | None:
    if not path:
        return None
    from backend_service.helpers.text_gguf import repo_id_from_path

    try:
        return repo_id_from_path(Path(path))
    except (OSError, ValueError):
        return None


def read_model_type(model_dir: Path | None) -> str | None:
    """``model_type`` from ``config.json``, as TensorFold's own detector reads it."""
    if model_dir is None:
        return None
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    model_type = config.get("model_type")
    if not model_type:
        text_config = config.get("text_config")
        if isinstance(text_config, dict):
            model_type = text_config.get("model_type")
    return str(model_type) if model_type else None


def match_model(
    *,
    canonical_repo: str | None = None,
    model_ref: str | None = None,
    runtime_target: str | None = None,
    path: str | None = None,
    model_dir: Path | None = None,
) -> TensorFoldMatch | None:
    """Find the TensorFold family a model belongs to, if any.

    Repo ids are checked first (they identify the tested checkpoints). A
    local ``config.json`` is consulted only for *exclusive* families, where
    ``model_type`` uniquely identifies a family stock mlx-lm cannot load —
    ``model_type`` alone is not evidence of support for shared families
    (every Qwen3.5/3.6/3.8 dense model says ``qwen3_5``, and TensorFold's
    per-family check refuses most of them).
    """
    repos: list[str] = [r for r in (canonical_repo, model_ref, runtime_target) if r]
    derived = _repo_from_path(path)
    if derived:
        repos.append(derived)
    for repo in repos:
        family = _REPO_INDEX.get(repo.lower())
        if family is not None:
            return TensorFoldMatch(family=family, repo=repo, matched_by="repo")

    directory = model_dir or _directory_candidate(path, runtime_target)
    model_type = read_model_type(directory) or ""
    family = _EXCLUSIVE_MODEL_TYPES.get(model_type)
    # "Exclusive" means stock MLX cannot load the architecture. mlx-lm 0.32 ships
    # prism_hadamard_qwen35, so a small Ternary Bonsai 2 loads there, and
    # TensorFold itself refuses every checkpoint but the 27B.
    if family is not None and _stock_mlx_loads(model_type):
        family = None
    if family is not None:
        return TensorFoldMatch(family=family, repo=None, matched_by="config")
    return None


def _stock_mlx_loads(model_type: str) -> bool:
    return module_spec(f"mlx_lm.models.{model_type}") is not None


def _directory_candidate(*candidates: str | None) -> Path | None:
    for candidate in candidates:
        if not candidate:
            continue
        expanded = Path(candidate).expanduser()
        # A repo id (``owner/name``) is a relative path; it must never be
        # resolved against whatever directory the backend happens to run in.
        if not expanded.is_absolute():
            continue
        try:
            resolved = _config_dir(expanded)
        except OSError:
            continue
        if resolved is not None:
            return resolved
    return None


def _config_dir(directory: Path) -> Path | None:
    """``directory`` itself when it holds ``config.json``, else the newest
    Hugging Face snapshot beneath it (a ``models--owner--name`` cache entry)."""
    if not directory.is_dir():
        return None
    if (directory / "config.json").is_file():
        return directory
    snapshots = directory / "snapshots"
    if snapshots.is_dir():
        found = [s for s in snapshots.iterdir() if (s / "config.json").is_file()]
        if found:
            return max(found, key=lambda s: s.stat().st_mtime)
    return None


def resolve_model_dir(
    *,
    path: str | None,
    runtime_target: str | None,
    repos: Iterable[str | None],
) -> Path | None:
    """The local directory to start ``tensorfold serve`` on, or ``None``.

    Never downloads: a local path wins, then the Hugging Face cache (which
    honours the relocated-cache setting). ``tensorfold serve`` given a bare
    repo id would fetch weights itself, so the engine always hands it a
    directory instead.
    """
    found = _directory_candidate(path, runtime_target)
    if found is not None:
        return found
    from backend_service.helpers.hf_cache_paths import _hf_repo_snapshot_dir

    for repo in repos:
        if not repo or "/" not in repo or Path(repo).expanduser().exists():
            continue
        snapshot = _hf_repo_snapshot_dir(repo)
        if snapshot is not None and (snapshot / "config.json").is_file():
            return snapshot
    return None


_SHARD_RE = re.compile(r"model-(\d+)-of-(\d+)\.safetensors")


def weights_complete(snapshot: Path) -> bool:
    """Whether ``snapshot`` holds every weight file its checkpoint names.

    Mirrors TensorFold's own check (``hub._cached_weights_complete``): the
    Hugging Face cache also returns partial snapshots (an interrupted pull),
    and TensorFold refuses to serve one. Checking first turns that into an
    immediate, readable error instead of a failed start.
    """
    index = snapshot / "model.safetensors.index.json"
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            names = set(weight_map.values())
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False
        if not weight_map:
            return False
        return all(
            isinstance(name, str)
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts
            and (snapshot / name).is_file()
            for name in names
        )

    shards = list(snapshot.glob("model-*-of-*.safetensors"))
    if shards:
        matches = [_SHARD_RE.fullmatch(shard.name) for shard in shards]
        if not all(matches):
            return False
        totals = {int(match.group(2)) for match in matches if match}
        if len(totals) != 1:
            return False
        total = totals.pop()
        present = {int(match.group(1)) for match in matches if match}
        return len(shards) == total and present == set(range(1, total + 1))

    return (snapshot / "model.safetensors").is_file()


def native_context_window(model_dir: Path) -> int | None:
    """The checkpoint's own context window (``max_position_embeddings``).

    ``tensorfold serve --context N`` refuses N beyond it, so the engine
    clamps to it first.
    """
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    text_config = config.get("text_config")
    for source in (text_config if isinstance(text_config, dict) else None, config):
        if not source:
            continue
        limit = source.get("max_position_embeddings")
        if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
            return limit
    return None
