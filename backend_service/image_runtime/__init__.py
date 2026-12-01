from __future__ import annotations

import json
import importlib.util
import io
import os
import platform
import textwrap
import time
import gc
import secrets

from backend_service.helpers.lora import fuse_catalog_lora
from backend_service.helpers.malloc_release import ModelThread
from backend_service.helpers.pipeline_kwargs import filter_pipeline_kwargs
from backend_service.runtime_paths import invalidate_import_caches
from backend_service.helpers.gpu import (
    nvidia_gpu_present as _nvidia_gpu_present,
    torch_install_warning as _torch_install_warning,
)
from colorsys import hsv_to_rgb
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any

from backend_service.progress import (
    GenerationCancelled,
    IMAGE_PROGRESS,
    PHASE_DECODING,
    PHASE_DIFFUSING,
    PHASE_ENCODING,
    PHASE_LOADING,
    PHASE_SAVING,
)
from backend_service.image_runtime.device import (
    _guess_expected_device,
    _is_cuda_torch_unavailable_error,
    _resolve_image_python as _resolve_image_python_impl,
)
from backend_service.image_runtime.mflux_engine import (
    MfluxImageEngine,
    _mflux_name_for_repo,
    supported_repos,
    warm_loaded_repo,
)
from backend_service.image_runtime.placeholder_engine import (
    MAX_IMAGE_SEED,
    PlaceholderImageEngine,
    _mix_channel,
    _resolve_base_seed,
    _rgb_from_hsv,
    _stable_hash,
)
from backend_service.image_runtime.repos import (
    _AYS_TIMESTEPS,
    _SAMPLER_REGISTRY,
    _SDXL_VAE_FIX_REPO,
    _apply_scheduler,
    _gguf_transformer_class_for_repo,  # noqa: F401 — re-exported for tests
    _is_flow_matching_repo,
    _is_flux_repo,
    _is_sdxl_repo,
    _locate_sdxl_vae_fix_snapshot,
    _nunchaku_transformer_class_for_repo,  # noqa: F401 — re-exported for tests
)
from backend_service.image_runtime import flux3_modular, moss_image
from backend_service.image_runtime.flux3_modular import is_flux3_modular_repo
from backend_service.image_runtime.moss_image import is_moss_repo
from backend_service.image_runtime.pipeline_helpers import (
    build_pipeline_kwargs,
    diffuse_message,
    format_run_label,
)
from backend_service.image_runtime.transformer_loaders import (
    cpu_offload_note,
    cuda_total_vram_gb,
    detect_device,
    maybe_enable_fp8_layerwise,
    preferred_execution_device,
    preferred_torch_dtype,
    should_use_model_cpu_offload,
    try_load_gguf_transformer,
    try_load_int8wo_flux_transformer,
    try_load_nf4_flux_transformer,
    try_load_nunchaku_transformer,
)
from backend_service.image_runtime.snapshot import (
    _snapshot_retry_guidance,
    _snapshot_visible_label,
    validate_local_diffusers_snapshot,
)
from backend_service.image_runtime.types import (
    GeneratedImage,
    ImageGenerationConfig,
    ImageRuntimeStatus,
)


def _resolve_image_python() -> str:
    """Wrapper preserving the no-arg signature of the original helper."""
    return _resolve_image_python_impl(WORKSPACE_ROOT)


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]








































def _placeholder_device_memory_gb() -> float | None:
    """Total GPU (or unified) memory without importing torch, for the status of a runtime not installed yet."""
    try:
        from backend_service.helpers.gpu import get_device_vram_total_gb

        return get_device_vram_total_gb()
    except Exception:  # noqa: BLE001 - best effort; the Studio falls back to its default
        return None


class DiffusersTextToImageEngine:
    runtime_label = "Diffusers local engine"

    def __init__(self) -> None:
        self._lock = RLock()
        self._pipeline: Any | None = None
        self._torch: Any | None = None
        self._loaded_repo: str | None = None
        self._loaded_path: str | None = None
        self._loaded_variant_key: str | None = None
        self._device: str | None = None
        # FU-017 / FU-019 / FU-016: notes accumulated during pipeline load
        # (VAE swap, LoRA fuse, attention backend). Surfaced as part of
        # ``runtimeNote`` on every GeneratedImage produced by the loaded
        # pipeline so the user sees what was applied without polling
        # capabilities mid-batch. Reset on each pipeline load.
        self._load_notes: list[str] = []

    @property
    def loaded_repo(self) -> str | None:
        return self._loaded_repo

    def probe(self) -> ImageRuntimeStatus:
        # Deliberately does NOT ``import torch`` — that would load
        # torch/lib/*.dll into the backend process handle table, and on
        # Windows those locked DLLs break /api/setup/install-gpu-bundle
        # (pip's rmtree can't remove files another process has open).
        # find_spec answers "is it installable?" without triggering the
        # import side effects. Device detection (cuda vs cpu) is deferred
        # to preload/generate where we're about to import torch anyway.
        #
        # ``invalidate_caches`` matters when the GPU bundle install has
        # finished mid-process: pip writes the new packages into the
        # extras dir (already on ``sys.path`` from process start), but
        # ``importlib`` keeps a per-finder cache of negative lookups, so
        # the find_spec calls below would still report None even though
        # the .dist-info folders are sitting on disk. Calling
        # ``invalidate_caches`` first re-walks the path entries so the
        # newly installed packages are picked up without a process
        # restart.
        invalidate_import_caches()
        missing = [
            package
            for package, module_name in (
                ("diffusers", "diffusers"),
                ("torch", "torch"),
                ("accelerate", "accelerate"),
                ("huggingface_hub", "huggingface_hub"),
                ("pillow", "PIL"),
            )
            if importlib.util.find_spec(module_name) is None
        ]
        if missing:
            message = (
                "Install the GPU image runtime packages to enable real local generation. "
                "Click Install GPU runtime in Image Studio."
            )
            return ImageRuntimeStatus(
                activeEngine="placeholder",
                realGenerationAvailable=False,
                missingDependencies=missing,
                pythonExecutable=_resolve_image_python(),
                message=message,
                loadedModelRepo=self._loaded_repo,
                # nvidia-smi / sysctl, no torch: without it the Studio's fit check assumed a 12 GB GPU and told a
                # new user on a 24 GB card that FLUX would crash the backend.
                deviceMemoryGb=_placeholder_device_memory_gb(),
                torchInstallWarning=_torch_install_warning(),
            )

        message = (
            "Real local generation is available. Download an image model locally, then Image Studio "
            "will use the diffusers runtime instead of the placeholder engine."
        )
        device_memory_gb: float | None = None
        try:
            from backend_service.helpers.gpu import get_device_vram_total_gb
            device_memory_gb = get_device_vram_total_gb()
        except Exception:
            device_memory_gb = None
        return ImageRuntimeStatus(
            activeEngine="diffusers",
            realGenerationAvailable=True,
            # ``device`` is the *currently-loaded* model's device, or None
            # if no model is loaded. We no longer speculatively import
            # torch just to report cuda/mps/cpu availability in the empty
            # case — users find out on first Generate which is cheap.
            device=self._device,
            expectedDevice=_guess_expected_device(),
            pythonExecutable=_resolve_image_python(),
            message=message,
            loadedModelRepo=self._loaded_repo,
            deviceMemoryGb=device_memory_gb,
            torchInstallWarning=_torch_install_warning(),
        )

    def generate(self, config: ImageGenerationConfig) -> list[GeneratedImage]:
        # Begin reporting progress before we touch the pipeline. ``_ensure_pipeline``
        # publishes its own ``loading`` phase if it actually has to materialise
        # the pipeline, but we still want a tracker entry from the moment the
        # request lands so the UI's first poll has something to render.
        # Warm cache: skip the ``loading`` phase entirely and start on
        # ``encoding`` so the UI doesn't flash "Loading {model}" for a model
        # that's already resident.
        warm_cache = self._is_variant_loaded(self._compute_variant_key(config))
        IMAGE_PROGRESS.begin(
            run_label=self._format_run_label(config),
            total_steps=max(1, int(config.steps)),
            phase=PHASE_ENCODING if warm_cache else PHASE_LOADING,
            message=(
                f"Reusing {config.modelName}" if warm_cache
                else f"Preparing {config.modelName}"
            ),
        )
        try:
            pipeline = self._ensure_pipeline(
                config.repo,
                gguf_repo=config.ggufRepo,
                gguf_file=config.ggufFile,
                lora_repo=config.loraRepo,
                lora_file=config.loraFile,
                lora_scale=config.loraScale,
                preview_vae=config.previewVae,
                nunchaku_repo=config.nunchakuRepo,
                nunchaku_file=config.nunchakuFile,
                fp8_layerwise_casting=config.fp8LayerwiseCasting,
                full_gpu_footprint_gb=config.fullGpuFootprintGb,
            )
            # Early-cancel check: the load phase is blocking (from_pretrained
            # is a C-extension call we can't interrupt), so if the user hit
            # Cancel during it we catch up here and bail before kicking off
            # the T5/VAE passes.
            if IMAGE_PROGRESS.is_cancelled():
                raise GenerationCancelled("Image generation cancelled by user")
            if is_flux3_modular_repo(config.repo) or is_moss_repo(config.repo):
                return self._generate_own_loader(pipeline, config)
            # Apply the user's sampler choice (SD1.5/SDXL only). Flow-matching
            # models (FLUX, SD3, Qwen-Image, Sana, HiDream) ship locked
            # schedulers — silently ignore the sampler there rather than
            # producing noise. The returned note lands on GeneratedImage
            # so users see which sampler was applied.
            sampler_note: str | None = None
            if config.sampler and not _is_flow_matching_repo(config.repo):
                sampler_note = _apply_scheduler(pipeline, config.sampler)
            torch = self._torch
            if torch is None:
                raise RuntimeError("PyTorch was not initialised for the diffusers runtime.")
            IMAGE_PROGRESS.set_phase(PHASE_ENCODING, message="Encoding prompt")
            generator_device = "cpu" if self._device == "mps" else (self._device or "cpu")
            base_seed = _resolve_base_seed(config.seed)
            generators = [
                torch.Generator(device=generator_device).manual_seed(base_seed + index)
                for index in range(config.batchSize)
            ]

            kwargs = self._build_pipeline_kwargs(config, generators if len(generators) > 1 else generators[0])
            lowered_repo = config.repo.lower()
            if "flux" in lowered_repo:
                kwargs.pop("negative_prompt", None)
            # Distilled checkpoints are trained for a handful of steps; more only
            # over-bakes the picture. The guided FLUX.1 / FLUX.2 dev models run
            # the steps the user asked for.
            if any(tag in lowered_repo for tag in ("schnell", "klein")) and "base" not in lowered_repo:
                kwargs["num_inference_steps"] = min(config.steps, 8)
            if "turbo" in lowered_repo:
                kwargs["num_inference_steps"] = min(config.steps, 8)
                kwargs["guidance_scale"] = min(config.guidance, 2.5)

            # Wire the diffusers per-step callback so the UI sees the bar move
            # in lockstep with denoising, which is the bulk of the wall time on
            # most models. ``callback_on_step_end`` is the non-deprecated name
            # in modern diffusers (>=0.27); some pipelines also accept the
            # legacy ``callback`` arg, but we prefer the new one.
            # AYS path passes ``timesteps=[...]`` instead of
            # ``num_inference_steps`` — derive the step count from the
            # array length so the progress bar / decay schedule still
            # report the right total.
            if isinstance(kwargs.get("timesteps"), list):
                total_steps = len(kwargs["timesteps"])
            else:
                total_steps = int(kwargs.get("num_inference_steps", config.steps) or config.steps)
            IMAGE_PROGRESS.set_phase(
                PHASE_DIFFUSING,
                message=self._diffuse_message(config),
            )
            # Re-publish the totalSteps in case ``num_inference_steps`` was
            # clamped above (Flux/Turbo cap at 8).
            IMAGE_PROGRESS.set_step(0, total=max(1, total_steps))

            # TeaCache / other diffusion cache strategies hook here: the
            # pipeline is loaded, num_inference_steps is final, and we
            # haven't kicked off the forward pass yet. If the selected
            # strategy isn't applicable to images or hasn't landed a patch
            # for this pipeline yet we swallow NotImplementedError and run
            # the stock pipeline — the UI surfaces the "Scaffold" badge so
            # users know why speedup didn't appear.
            from cache_compression import apply_diffusion_cache_strategy

            cache_note = apply_diffusion_cache_strategy(
                pipeline,
                strategy_id=config.cacheStrategy,
                num_inference_steps=total_steps,
                rel_l1_thresh=config.cacheRelL1Thresh,
                domain="image",
            )
            if cache_note:
                # Surface for log only; sampler_note already owns the
                # runtime_note slot on GeneratedImage. Adding cache noise
                # to every image's metadata would flood the gallery UI.
                pass

            # FU-021: CFG decay schedule for flow-match image pipelines.
            # Same shape as the video-runtime ramp — linear from initial
            # guidance to a 1.5 floor that keeps
            # ``do_classifier_free_guidance`` True for the entire schedule
            # (dropping below 1.0 mid-loop swaps the pipeline from
            # 2-batch to 1-batch shape and produces shape-mismatch
            # crashes; 1.5 is the documented floor we use on video).
            # Gated to flow-match so SD1.5 / SDXL stay on constant CFG.
            decay_floor = 1.5
            initial_guidance = float(kwargs.get("guidance_scale", config.guidance) or config.guidance)
            decay_active = (
                config.cfgDecay
                and _is_flow_matching_repo(config.repo)
                and total_steps > 1
                and initial_guidance > decay_floor
            )

            # FU-018 part 2: live denoise thumbnails. Emit a base64 PNG
            # of the current latent every Nth step when previewVae is on
            # (the swap to TAESD makes per-step decode cheap enough to do
            # without dragging total wall time). Stride keeps the polled
            # endpoint payload manageable on long schedules — 50 steps at
            # one decode each would push 1.5 MB of base64 through the
            # poller per gen. Always emit on the final step.
            thumb_active = bool(config.previewVae)
            thumb_stride = max(1, total_steps // 8) if thumb_active else 1

            def _on_step_end(_pipeline: Any, step: int, _timestep: Any, callback_kwargs: dict[str, Any]):
                # Diffusers calls this *after* step ``step`` finishes, so step
                # 0 means "one step done". Convert to the 1-indexed value the
                # UI wants to display.
                IMAGE_PROGRESS.set_step(step + 1, total=max(1, total_steps))
                # Cooperative cancel: the Cancel button on the modal sets
                # IMAGE_PROGRESS.request_cancel(); we honor it at the next
                # step boundary by setting ``_interrupt``, which makes
                # diffusers stop the denoising loop cleanly at the next
                # iteration. We also raise here so the outer handler can
                # see a cancellation came from the user (not a pipeline
                # crash) and return the right response.
                if IMAGE_PROGRESS.is_cancelled():
                    try:
                        _pipeline._interrupt = True
                    except Exception:
                        pass
                    raise GenerationCancelled(IMAGE_PROGRESS.stall_message() or "Image generation cancelled by user")
                if decay_active:
                    next_step = step + 1
                    progress = min(1.0, next_step / max(1, total_steps - 1))
                    next_scale = (
                        initial_guidance * (1.0 - progress)
                        + decay_floor * progress
                    )
                    try:
                        _pipeline.guidance_scale = float(next_scale)
                    except Exception:
                        pass
                if thumb_active:
                    is_final = (step + 1) >= total_steps
                    if is_final or (step % thumb_stride == 0):
                        latents = callback_kwargs.get("latents") if callback_kwargs else None
                        try:
                            from backend_service.helpers.preview_thumbnails import (
                                decode_image_latent_to_b64,
                            )
                            b64 = decode_image_latent_to_b64(_pipeline, latents)
                            if b64 is not None:
                                IMAGE_PROGRESS.set_thumbnail(b64)
                        except Exception:
                            # Thumbnail decode is best-effort — never fail
                            # the actual generation because of a preview
                            # decode error.
                            pass
                return callback_kwargs

            kwargs.setdefault("callback_on_step_end", _on_step_end)
            kwargs, kwarg_notes = filter_pipeline_kwargs(pipeline, kwargs)

            def _call_pipeline() -> Any:
                try:
                    return pipeline(**kwargs)
                except TypeError as exc:
                    # Older diffusers versions don't accept ``callback_on_step_end``
                    # — drop it and retry once before bubbling the original error.
                    if "callback_on_step_end" in str(exc):
                        kwargs.pop("callback_on_step_end", None)
                        try:
                            return pipeline(**kwargs)
                        except TypeError:
                            kwargs.pop("negative_prompt", None)
                            return pipeline(**kwargs)
                    kwargs.pop("negative_prompt", None)
                    return pipeline(**kwargs)

            from cache_compression import run_without_cache_on_failure

            from backend_service.helpers.step_watchdog import StepWatchdog

            started = time.perf_counter()
            with StepWatchdog(IMAGE_PROGRESS, kind="image"):
                result, cache_note = run_without_cache_on_failure(
                    pipeline, cache_note, _call_pipeline,
                    before_retry=lambda: [g.manual_seed(base_seed + i) for i, g in enumerate(generators)],
                )
            elapsed = max(0.1, time.perf_counter() - started)

            IMAGE_PROGRESS.set_phase(PHASE_DECODING, message="Decoding pixels")

            artifacts: list[GeneratedImage] = []
            for index, image in enumerate(getattr(result, "images", []) or []):
                if image.mode != "RGB":
                    image = image.convert("RGB")
                if image.getbbox() is None:
                    raise RuntimeError(
                        "The image runtime returned an all-black frame instead of a real image. "
                        f"Model: {config.repo}. Device: {self._device or 'cpu'}. "
                        "Try restarting the backend and generating again. If this keeps happening on Apple Silicon, "
                        "the model likely needs a safer precision path."
                    )
                buffer = io.BytesIO()
                image.save(buffer, format="PNG", optimize=True)
                # Combine all per-load notes (VAE swap, LoRA fuse,
                # attention backend) with the per-generate sampler note.
                # Joined with " · " so the UI can show a single line.
                note_parts: list[str] = list(self._load_notes)
                if sampler_note:
                    note_parts.append(sampler_note)
                if cache_note:
                    note_parts.append(cache_note)
                note_parts.extend(kwarg_notes)
                runtime_note = " · ".join(note_parts) if note_parts else None
                artifacts.append(
                    GeneratedImage(
                        seed=base_seed + index,
                        bytes=buffer.getvalue(),
                        extension="png",
                        mimeType="image/png",
                        durationSeconds=round(elapsed / max(1, config.batchSize), 1),
                        runtimeLabel=f"{self.runtime_label} ({self._device or 'cpu'})",
                        runtimeNote=runtime_note,
                    )
                )
            if not artifacts:
                raise RuntimeError("Diffusers returned no images.")
            IMAGE_PROGRESS.set_phase(PHASE_SAVING, message="Saving to gallery")
            return artifacts
        finally:
            self._trim_device_cache()
            IMAGE_PROGRESS.finish()

    def _generate_own_loader(self, pipeline: Any, config: ImageGenerationConfig) -> list[GeneratedImage]:
        """One request for a model with its own loader (FLUX.3 modular, MOSS-Image vendored): a transformer hook
        reports the steps, since neither pipeline takes a step callback."""
        torch = self._torch
        if torch is None:
            raise RuntimeError("PyTorch was not initialised for the diffusers runtime.")
        base_seed = _resolve_base_seed(config.seed)
        generator = torch.Generator(device="cpu" if self._device == "mps" else (self._device or "cpu")).manual_seed(base_seed)

        def _on_step(done: int, total: int) -> None:
            if done == 0:
                IMAGE_PROGRESS.set_phase(PHASE_DIFFUSING, message=self._diffuse_message(config))
            IMAGE_PROGRESS.set_step(done, total=total)
            if IMAGE_PROGRESS.is_cancelled():
                raise GenerationCancelled(IMAGE_PROGRESS.stall_message() or "Image generation cancelled by user")

        IMAGE_PROGRESS.set_phase(PHASE_ENCODING, message="Encoding prompt")
        from backend_service.helpers.step_watchdog import StepWatchdog

        with StepWatchdog(IMAGE_PROGRESS, kind="image"):
            if is_moss_repo(config.repo):
                images, elapsed = moss_image.generate(
                    pipeline,
                    prompt=config.prompt,
                    negative_prompt=config.negativePrompt,
                    width=config.width,
                    height=config.height,
                    steps=config.steps,
                    guidance=config.guidance,
                    generator=generator,
                    batch_size=config.batchSize,
                    on_step=_on_step,
                )
            else:
                images, elapsed = flux3_modular.generate(
                    pipeline,
                    repo=config.repo,
                    prompt=config.prompt,
                    width=config.width,
                    height=config.height,
                    steps=config.steps,
                    generator=generator,
                    batch_size=config.batchSize,
                    on_step=_on_step,
                )
        IMAGE_PROGRESS.set_phase(PHASE_SAVING, message="Saving to gallery")
        runtime_note = " · ".join(self._load_notes) or None
        artifacts: list[GeneratedImage] = []
        for index, image in enumerate(images):
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format="PNG", optimize=True)
            artifacts.append(
                GeneratedImage(
                    seed=base_seed + index,
                    bytes=buffer.getvalue(),
                    extension="png",
                    mimeType="image/png",
                    durationSeconds=round(elapsed / max(1, len(images)), 1),
                    runtimeLabel=f"{self.runtime_label} ({self._device or 'cpu'})",
                    runtimeNote=runtime_note,
                )
            )
        if not artifacts:
            raise RuntimeError(f"The {config.modelName} pipeline returned no images.")
        return artifacts

    def _trim_device_cache(self) -> None:
        """Hand PyTorch's cached scratch memory back after a run; the pipeline stays loaded for the next one.

        Same as the video engine: the allocator keeps what a run reserved (19 GB peak for one FLUX.2 Klein 4B render
        at 2048 px), which left chat or speech on the same NVIDIA card with no room until the model was unloaded.
        """
        torch = getattr(self, "_torch", None)
        if torch is None:
            return
        try:
            gc.collect()
            if getattr(self, "_device", None) == "cuda" and getattr(torch.cuda, "is_available", lambda: False)():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - trimming a cache must never fail a finished run
            pass

    def _diffuse_message(self, config: ImageGenerationConfig) -> str:
        return diffuse_message(config)

    def _format_run_label(self, config: ImageGenerationConfig) -> str:
        return format_run_label(config)

    def preload(self, repo: str) -> ImageRuntimeStatus:
        self._ensure_pipeline(repo)
        return self.probe()

    def unload(self, repo: str | None = None) -> ImageRuntimeStatus:
        with self._lock:
            if repo and self._loaded_repo != repo:
                return self.probe()
            self._release_pipeline()
            return self.probe()

    @staticmethod
    def _build_variant_key(
        *,
        repo: str,
        gguf_file: str | None,
        lora_repo: str | None,
        lora_file: str | None,
        lora_scale: float | None,
        preview_vae: bool,
        nunchaku_repo: str | None,
        nunchaku_file: str | None,
        fp8_layerwise_casting: bool,
    ) -> str:
        variant_parts = [repo]
        if gguf_file:
            variant_parts.append(f"gguf={gguf_file}")
        if lora_repo and lora_file:
            variant_parts.append(f"lora={lora_repo}/{lora_file}@{lora_scale or 1.0}")
        if preview_vae:
            variant_parts.append("preview_vae")
        if nunchaku_repo:
            variant_parts.append(
                f"nunchaku={nunchaku_repo}{'/' + nunchaku_file if nunchaku_file else ''}"
            )
        if fp8_layerwise_casting:
            variant_parts.append("fp8_layerwise")
        return "::".join(variant_parts)

    def _compute_variant_key(self, config: ImageGenerationConfig) -> str:
        return self._build_variant_key(
            repo=config.repo,
            gguf_file=config.ggufFile,
            lora_repo=config.loraRepo,
            lora_file=config.loraFile,
            lora_scale=config.loraScale,
            preview_vae=config.previewVae,
            nunchaku_repo=config.nunchakuRepo,
            nunchaku_file=config.nunchakuFile,
            fp8_layerwise_casting=config.fp8LayerwiseCasting,
        )

    def _is_variant_loaded(self, variant_key: str) -> bool:
        with self._lock:
            return self._pipeline is not None and self._loaded_variant_key == variant_key

    def _ensure_pipeline(
        self,
        repo: str,
        gguf_repo: str | None = None,
        gguf_file: str | None = None,
        lora_repo: str | None = None,
        lora_file: str | None = None,
        lora_scale: float | None = None,
        preview_vae: bool = False,
        nunchaku_repo: str | None = None,
        nunchaku_file: str | None = None,
        fp8_layerwise_casting: bool = False,
        full_gpu_footprint_gb: float | None = None,
    ) -> Any:
        with self._lock:
            # Variant key folds LoRA identity in too — switching LoRAs
            # on the same base repo must rebuild the pipeline because
            # ``fuse_lora`` mutates the transformer weights in place.
            # ``preview_vae`` joins the same key set so toggling the
            # FU-018 preview-decode knob triggers a clean rebuild.
            variant_key = self._build_variant_key(
                repo=repo,
                gguf_file=gguf_file,
                lora_repo=lora_repo,
                lora_file=lora_file,
                lora_scale=lora_scale,
                preview_vae=preview_vae,
                nunchaku_repo=nunchaku_repo,
                nunchaku_file=nunchaku_file,
                fp8_layerwise_casting=fp8_layerwise_casting,
            )
            if self._pipeline is not None and self._loaded_variant_key == variant_key:
                return self._pipeline

            # Loading a pipeline can take 10-60s on cold disk. Surface that
            # explicitly to the UI so the progress bar stops sitting at 0%
            # while we read 5GB of weights from the SSD.
            IMAGE_PROGRESS.set_phase(PHASE_LOADING, message=f"Loading {repo}")

            if self._pipeline is not None and self._loaded_variant_key != variant_key:
                self._release_pipeline()

            import torch  # type: ignore
            from diffusers import AutoPipelineForText2Image  # type: ignore
            from backend_service.helpers.hf_local import local_snapshot_path

            local_path = local_snapshot_path(repo, resume_download=True)
            local_root = Path(local_path)
            validation_error = validate_local_diffusers_snapshot(local_root, repo)
            if validation_error is not None:
                raise RuntimeError(validation_error)
            detected_device = self._detect_device(torch)
            device = self._preferred_execution_device(repo, detected_device)
            own_loader = (
                flux3_modular.load_pipeline if is_flux3_modular_repo(repo)
                else moss_image.load_pipeline if is_moss_repo(repo)
                else None
            )
            if own_loader is not None:
                # FLUX.3 ships a modular pipeline only, MOSS-Image a pipeline in its own code (vendored here): each
                # has its own loader and placement.
                self._load_notes = []
                pipeline, notes = own_loader(local_path, torch, device)
                self._load_notes.extend(notes)
                self._pipeline = pipeline
                self._torch = torch
                self._loaded_repo = repo
                self._loaded_path = local_path
                self._loaded_variant_key = variant_key
                self._device = device
                return pipeline
            # FU-017: probe the SDXL fp16-fix VAE before deciding dtype so
            # SDXL on MPS can stay on fp16 when the fix snapshot is cached.
            # Probe only fires for SDXL repos on devices that actually
            # benefit (MPS / CUDA) — CPU stays on fp32 regardless.
            sdxl_vae_fix_path: str | None = None
            if _is_sdxl_repo(repo) and device in ("mps", "cuda"):
                sdxl_vae_fix_path = _locate_sdxl_vae_fix_snapshot()
            dtype = self._preferred_torch_dtype(
                torch, repo, device,
                sdxl_vae_fix_available=sdxl_vae_fix_path is not None,
            )
            # FLUX on CUDA: offload unless the card clearly holds the whole
            # pipeline (total VRAM against the variant's full-GPU footprint).
            vram_total_gb: float | None = None
            if device == "cuda" and full_gpu_footprint_gb and _is_flux_repo(repo):
                vram_total_gb = cuda_total_vram_gb(torch)
            use_cpu_offload = self._should_use_model_cpu_offload(
                repo, device,
                vram_total_gb=vram_total_gb,
                footprint_gb=full_gpu_footprint_gb,
            )
            # Clear load notes on each pipeline (re)load so stale entries
            # from a previously-loaded model don't bleed into new outputs.
            self._load_notes = []

            # Three transformer-loading strategies, in preference order:
            #   1. GGUF (cross-platform, any quant level the user picked)
            #   2. NF4 via bitsandbytes (CUDA-only, FLUX-only, ~7 GB)
            #   3. Full-precision transformer bundled into the base pipeline
            # GGUF wins when the variant asked for it because the user's
            # quant choice is explicit; NF4 remains the default for FLUX
            # on CUDA when no GGUF file was specified.
            pipeline_kwargs: dict[str, Any] = {}
            gguf_note: str | None = None
            nunchaku_note: str | None = None
            if gguf_file:
                IMAGE_PROGRESS.set_phase(
                    PHASE_LOADING,
                    message=f"Loading GGUF transformer {gguf_file}",
                )
                quantized_transformer, gguf_note = self._try_load_gguf_transformer(
                    repo=repo,
                    gguf_repo=gguf_repo or repo,
                    gguf_file=gguf_file,
                    torch=torch,
                )
                if quantized_transformer is not None:
                    pipeline_kwargs["transformer"] = quantized_transformer
                if gguf_note:
                    IMAGE_PROGRESS.set_phase(PHASE_LOADING, message=gguf_note)
            # FU-023 Nunchaku / SVDQuant — preferred path on CUDA when the
            # variant pins a Nunchaku snapshot. Wins over NF4 / int8wo by
            # roughly 3× on FLUX.1-dev. CUDA only; the helper falls back to
            # the standard transformer when nunchaku isn't installed or the
            # device is mps/cpu so the rest of the runtime keeps working.
            if (
                "transformer" not in pipeline_kwargs
                and nunchaku_repo
                and device == "cuda"
            ):
                IMAGE_PROGRESS.set_phase(
                    PHASE_LOADING,
                    message=f"Loading Nunchaku SVDQuant transformer {nunchaku_repo}",
                )
                quantized_transformer, nunchaku_note = self._try_load_nunchaku_transformer(
                    repo=repo,
                    nunchaku_repo=nunchaku_repo,
                    nunchaku_file=nunchaku_file,
                    torch=torch,
                )
                if quantized_transformer is not None:
                    pipeline_kwargs["transformer"] = quantized_transformer
                if nunchaku_note:
                    # The image's note says whether it ran on Nunchaku, and why not when it did not.
                    self._load_notes.append(nunchaku_note)
                    IMAGE_PROGRESS.set_phase(PHASE_LOADING, message=nunchaku_note)
            # The footprint describes the variant's quantized transformer. If
            # that transformer did not load, the bf16 one takes its place and
            # the footprint no longer holds: go back to offload (and NF4).
            if (
                not use_cpu_offload
                and (gguf_file or nunchaku_repo)
                and "transformer" not in pipeline_kwargs
            ):
                vram_total_gb = None
                use_cpu_offload = self._should_use_model_cpu_offload(repo, device)
            offload_note = cpu_offload_note(
                vram_total_gb, full_gpu_footprint_gb, use_cpu_offload,
            )
            if offload_note:
                self._load_notes.append(offload_note)
            if (
                nunchaku_repo
                and "transformer" not in pipeline_kwargs
                and not any((Path(local_path) / "transformer").glob("*.safetensors"))
            ):
                # The Nunchaku download fetches the 4-bit transformer, not the base repo's bf16 one,
                # so there is nothing to fall back to.
                raise RuntimeError(
                    (f"{nunchaku_note} " if nunchaku_note else "")
                    + "This Nunchaku model has no standard transformer to fall back to. It needs an "
                    "NVIDIA GPU with Nunchaku installed (Setup); otherwise use the standard FLUX.1 model."
                )
            if (
                "transformer" not in pipeline_kwargs
                and device == "mps"
                and _is_flux_repo(repo)
            ):
                # MPS has no bitsandbytes/NF4 path — int8wo is the
                # cross-platform fallback that still halves FLUX's
                # memory footprint on Apple Silicon.
                IMAGE_PROGRESS.set_phase(
                    PHASE_LOADING,
                    message=f"Quantizing {repo} transformer to int8",
                )
                quantized_transformer, note = self._try_load_int8wo_flux_transformer(
                    local_path, torch,
                )
                if quantized_transformer is not None:
                    pipeline_kwargs["transformer"] = quantized_transformer
                if note:
                    IMAGE_PROGRESS.set_phase(PHASE_LOADING, message=note)
            if "transformer" not in pipeline_kwargs and use_cpu_offload:
                IMAGE_PROGRESS.set_phase(
                    PHASE_LOADING, message=f"Quantizing {repo} transformer to NF4",
                )
                quantized_transformer, note = self._try_load_nf4_flux_transformer(
                    local_path, torch,
                )
                if quantized_transformer is not None:
                    pipeline_kwargs["transformer"] = quantized_transformer
                if note:
                    IMAGE_PROGRESS.set_phase(PHASE_LOADING, message=note)

            from backend_service.helpers.malloc_release import pipeline_load_kwargs

            pipeline = AutoPipelineForText2Image.from_pretrained(
                local_path,
                torch_dtype=dtype,
                local_files_only=True,
                **pipeline_load_kwargs(),
                **pipeline_kwargs,
            )
            # The safety checker adds extra vision-model dependencies and can
            # fail on tiny or oddly shaped test pipelines. For the local app
            # MVP we prioritize generation reliability over post-filtering.
            if hasattr(pipeline, "safety_checker"):
                pipeline.safety_checker = None
            if hasattr(pipeline, "feature_extractor"):
                pipeline.feature_extractor = None
            if hasattr(pipeline, "requires_safety_checker"):
                pipeline.requires_safety_checker = False
            if hasattr(pipeline, "set_progress_bar_config"):
                pipeline.set_progress_bar_config(disable=True)

            # FU-017: swap in madebyollin's SDXL VAE fp16-fix when the
            # snapshot is cached. The pipeline already loaded with fp16
            # weights (decided above) so the VAE swap is the load-bearing
            # piece — without it the stock SDXL VAE silently NaN-overflows
            # on the fp16 sigmoid and outputs black images on MPS / consumer
            # CUDA. Failure modes (corrupt snapshot, dtype mismatch) fall
            # back to the original VAE so the user still gets *some* image.
            if sdxl_vae_fix_path and getattr(pipeline, "vae", None) is not None:
                try:
                    from diffusers import AutoencoderKL  # type: ignore
                    fix_vae = AutoencoderKL.from_pretrained(
                        sdxl_vae_fix_path,
                        torch_dtype=torch.float16,
                        local_files_only=True,
                    )
                    pipeline.vae = fix_vae
                    self._load_notes.append("VAE: SDXL fp16-fix")
                except Exception as exc:  # noqa: BLE001 — fall back to stock VAE
                    self._load_notes.append(
                        f"SDXL VAE fp16-fix swap failed ({type(exc).__name__}); using stock VAE."
                    )

            # FU-016: SageAttention CUDA backend. No-op on MPS / CPU and
            # when the pipeline lacks ``transformer.set_attention_backend``.
            # Stacks multiplicatively with FBCache. Must run *before*
            # placement so the kernel selection is locked in before the
            # first forward pass.
            try:
                from backend_service.helpers.attention_backend import (
                    maybe_apply_sage_attention,
                )
                sage_note = maybe_apply_sage_attention(pipeline)
                if sage_note:
                    self._load_notes.append(sage_note)
            except Exception:
                # Helper is wrapped in its own try/except; any leakage
                # here is a bug in the helper, not a runtime concern.
                pass

            # FU-018: TAESD preview-decode VAE swap. No-op when toggle
            # is off or no preview VAE is mapped for this repo. Runs
            # before LoRA fuse so the LoRA's adapter modules don't trip
            # the VAE swap (they target the transformer, not the VAE,
            # but ordering keeps the swap close to other VAE-touching
            # code like the SDXL fp16-fix above).
            try:
                from backend_service.helpers.preview_vae import (
                    maybe_apply_preview_vae,
                )
                preview_note = maybe_apply_preview_vae(
                    pipeline, repo=repo, enabled=preview_vae
                )
                if preview_note:
                    self._load_notes.append(preview_note)
            except Exception:
                pass

            # FU-024 FP8 layerwise casting (CUDA SM 8.9+ / Ada+ / Hopper+).
            # Halves transformer VRAM by storing weights in fp8 and
            # promoting to bf16 only inside the matmul. Diffusers exposes
            # ``enable_layerwise_casting`` on every flow-match DiT we ship.
            # Family-correct fp8 dtype: E4M3 for FLUX / Wan / Qwen-Image,
            # E5M2 for HunyuanVideo (hunyuan team's recommendation in
            # their model card). No-op outside CUDA.
            if fp8_layerwise_casting and device == "cuda":
                try:
                    fp8_note = self._maybe_enable_fp8_layerwise(
                        pipeline, repo=repo, torch=torch,
                    )
                    if fp8_note:
                        self._load_notes.append(fp8_note)
                except Exception as exc:  # noqa: BLE001 — any failure → bf16
                    self._load_notes.append(
                        f"FP8 layerwise casting failed ({type(exc).__name__}: "
                        f"{exc}) — running bf16."
                    )

            # FU-019: distill LoRAs (Hyper-SD FLUX, alimama FLUX.1-Turbo,
            # lightx2v Wan CausVid). Load + fuse at pipeline build time
            # so subsequent ``pipeline(...)`` calls run with the LoRA
            # baked into the transformer — no per-generate fuse cost.
            # ``unload_lora_weights`` after fuse drops the un-fused
            # state dict from RAM (the fused weights live in the
            # transformer itself).
            if lora_repo and lora_file:
                try:
                    self._load_notes.append(
                        fuse_catalog_lora(pipeline, lora_repo, lora_file, lora_scale)
                    )
                except Exception as exc:  # noqa: BLE001 — non-fatal
                    self._load_notes.append(
                        f"LoRA load failed ({type(exc).__name__}: {exc}). "
                        "Pipeline continuing without LoRA."
                    )

            if use_cpu_offload:
                # Diffusers' stock recipe for FLUX on a card too small for the
                # whole pipeline (see should_use_model_cpu_offload): keep only
                # the active component (T5, then transformer, then VAE) on
                # GPU, transferring at component boundaries. Do NOT combine
                # with attention/VAE slicing or .to(device) — slicing issues
                # many tiny kernel launches that saturate PCIe when the
                # active weights are already being DMA'd in, and .to(device)
                # would pin all of FLUX's weights in VRAM at once (33 GB in
                # bf16, more than a 4090) causing fallback-to-pagefile thrash.
                # Real-world signature of doing it wrong: GPU at 97% util
                # but step 0/8 never completing.
                pipeline.enable_model_cpu_offload()
            else:
                if hasattr(pipeline, "enable_attention_slicing"):
                    pipeline.enable_attention_slicing()
                vae = getattr(pipeline, "vae", None)
                if vae is not None and hasattr(vae, "enable_slicing"):
                    vae.enable_slicing()
                # VAE tiling is a no-op at low resolution (diffusers only
                # activates it when the latent exceeds the VAE's sample_size),
                # so enabling it unconditionally costs nothing at 1024px but
                # prevents the VAE decode from OOM-ing at 1536/2048px on
                # MPS / 8-12 GB CUDA cards. Same pattern as video_runtime.
                if vae is not None and hasattr(vae, "enable_tiling"):
                    vae.enable_tiling()
                if device != "cpu":
                    pipeline = pipeline.to(device)

            # Measuring knob (CHAOSENGINE_SPEEDUPS=compile,...), off unless set; the same one the video runtime reads.
            try:
                from backend_service.helpers.speedups import apply_speedups

                self._load_notes.extend(apply_speedups(pipeline))
            except Exception:  # noqa: BLE001 - speed-ups are optional
                pass

            self._pipeline = pipeline
            self._torch = torch
            self._loaded_repo = repo
            self._loaded_path = local_path
            self._loaded_variant_key = variant_key
            self._device = device
            return pipeline

    def _release_pipeline(self) -> None:
        pipeline = self._pipeline
        torch = self._torch
        device = self._device
        self._pipeline = None
        self._torch = None
        self._loaded_repo = None
        self._loaded_path = None
        self._loaded_variant_key = None
        self._device = None
        if pipeline is not None:
            del pipeline
        gc.collect()
        from backend_service.helpers.malloc_release import release_freed_memory
        release_freed_memory()
        if torch is not None:
            try:
                if device == "cuda" and getattr(torch.cuda, "is_available", lambda: False)():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            try:
                mps_backend = getattr(getattr(torch, "mps", None), "empty_cache", None)
                if device == "mps" and callable(mps_backend):
                    mps_backend()
            except Exception:
                pass

    def _preferred_torch_dtype(
        self,
        torch: Any,
        repo: str,
        device: str,
        sdxl_vae_fix_available: bool = False,
    ) -> Any:
        return preferred_torch_dtype(torch, repo, device, sdxl_vae_fix_available)

    def _preferred_execution_device(self, repo: str, detected_device: str) -> str:
        return preferred_execution_device(repo, detected_device)

    def _try_load_nf4_flux_transformer(
        self, local_path: str, torch: Any,
    ) -> tuple[Any, str | None]:
        return try_load_nf4_flux_transformer(local_path, torch)

    def _try_load_int8wo_flux_transformer(
        self, local_path: str, torch: Any,
    ) -> tuple[Any, str | None]:
        return try_load_int8wo_flux_transformer(local_path, torch)

    def _try_load_gguf_transformer(
        self,
        repo: str,
        gguf_repo: str,
        gguf_file: str,
        torch: Any,
    ) -> tuple[Any, str | None]:
        return try_load_gguf_transformer(repo, gguf_repo, gguf_file, torch)

    def _should_use_model_cpu_offload(
        self,
        repo: str,
        device: str,
        vram_total_gb: float | None = None,
        footprint_gb: float | None = None,
    ) -> bool:
        return should_use_model_cpu_offload(repo, device, vram_total_gb, footprint_gb)

    def _build_pipeline_kwargs(self, config: ImageGenerationConfig, generator: Any) -> dict[str, Any]:
        return build_pipeline_kwargs(config, generator, self._pipeline)

    def _detect_device(self, torch: Any) -> str:
        return detect_device(torch)

    def _try_load_nunchaku_transformer(
        self,
        repo: str,
        nunchaku_repo: str,
        nunchaku_file: str | None,
        torch: Any,
    ) -> tuple[Any, str | None]:
        return try_load_nunchaku_transformer(repo, nunchaku_repo, nunchaku_file, torch)

    def _maybe_enable_fp8_layerwise(
        self,
        pipeline: Any,
        repo: str,
        torch: Any,
    ) -> str | None:
        return maybe_enable_fp8_layerwise(pipeline, repo, torch)






# Repos that have no released diffusers pipeline: when their own engine fails
# there is nothing to fall back to, and the placeholder engine would answer
# with a fake picture instead of the error.
_NO_DIFFUSERS_PIPELINE: frozenset[str] = frozenset({
    "Qwen/Qwen-Image-2.1",
    "leejet/Qwen-Image-2.1-GGUF",
    "unsloth/Qwen-Image-2.1-Turbo-GGUF",
    "leejet/flux-3-image-klein-GGUF",
    "leejet/FLUX.1-schnell-gguf",
    "leejet/FLUX.1-dev-gguf",
})


# Load, generate and unload of the diffusers pipeline run on one thread so Windows hands its memory back on Unload
# (see ``ModelThread``).
_MODEL_THREAD = ModelThread("image-model")


def _release_gpu_speech() -> None:
    """Free idle speech models on the NVIDIA GPU before image weights load (``voice_client.release_gpu_for_media``)."""
    try:
        from backend_service.voice_client import release_gpu_for_media  # noqa: PLC0415

        release_gpu_for_media()
    except Exception:  # noqa: BLE001 - housekeeping must never fail a generation
        pass


class ImageRuntimeManager:
    def __init__(self) -> None:
        self._lock = RLock()
        self._placeholder = PlaceholderImageEngine()
        self._diffusers = DiffusersTextToImageEngine()
        self._mflux = MfluxImageEngine()
        # FU-008 image subset: sd.cpp engine. Wired lazily so the import
        # cost (small) is paid only when the manager is actually
        # constructed. Engine probe is cheap; full binary check happens
        # at generate time.
        from backend_service.sdcpp_image_runtime import SdCppImageEngine
        self._sdcpp = SdCppImageEngine()

    @property
    def loaded_repo(self) -> str | None:
        """Repo of the pipeline currently resident in memory, if any (a warm mflux model counts)."""
        return self._diffusers.loaded_repo or warm_loaded_repo()

    def capabilities(self) -> dict[str, Any]:
        status = self._diffusers.probe().to_dict()
        if not status.get("loadedModelRepo"):
            status["loadedModelRepo"] = warm_loaded_repo()
        return status

    def preload(self, repo: str) -> dict[str, Any]:
        with self._lock:
            status = self._diffusers.probe()
            if not status.realGenerationAvailable:
                raise RuntimeError(status.message)
            _release_gpu_speech()
            return _MODEL_THREAD.run(self._diffusers.preload, repo).to_dict()

    def unload(self, repo: str | None = None) -> dict[str, Any]:
        with self._lock:
            if repo is None or repo in supported_repos():
                self._mflux.release("unloaded")  # the warm mflux worker, when it idles
            return _MODEL_THREAD.run(self._diffusers.unload, repo).to_dict()

    def generate(self, config: ImageGenerationConfig) -> tuple[list[GeneratedImage], dict[str, Any]]:
        # mflux path: Apple Silicon native FLUX via MLX. Routed only
        # when the catalog variant declared runtime="mflux". Any
        # failure (missing package, unsupported repo, runtime error)
        # falls through to the diffusers path below so the user still
        # gets an image.
        if (config.runtime or "").lower() == "mflux":
            probe = self._mflux.probe()
            if probe.get("available"):
                try:
                    images = self._mflux.generate(config)
                    status = self._diffusers.probe().to_dict()
                    status["activeEngine"] = "mflux"
                    status["message"] = "Generated via mflux (MLX native)."
                    return images, status
                except GenerationCancelled:
                    raise
                except Exception as exc:
                    # Another engine would drop the reference image silently.
                    if config.repo in _NO_DIFFUSERS_PIPELINE or config.referenceImagePaths:
                        raise
                    status = self._diffusers.probe()
                    note = (
                        f"mflux failed ({type(exc).__name__}: {exc}) — "
                        "falling back to diffusers."
                    )
                    # fall through, but annotate status later
                    _mflux_fallback_note = note
                else:
                    _mflux_fallback_note = None
            else:
                if config.repo in _NO_DIFFUSERS_PIPELINE or config.referenceImagePaths:
                    raise RuntimeError(probe.get("reason") or "mflux unavailable")
                _mflux_fallback_note = probe.get("reason") or "mflux unavailable"
        else:
            _mflux_fallback_note = None
        # Another engine is about to load its own weights: free the warm mflux model first.
        self._mflux.release("another image engine is loading")
        _release_gpu_speech()

        # FU-008 image subset: sd.cpp path. Routed when the catalog
        # variant declares ``engine="sdcpp"`` (which app.py threads onto
        # ``config.runtime``). Failure modes (missing binary, unsupported
        # repo, missing GGUF, subprocess error) fall through to the
        # diffusers path below and surface a runtimeNote so the user
        # still gets an image rendered.
        if (config.runtime or "").lower() == "sdcpp":
            probe = self._sdcpp.probe()
            if probe.get("available"):
                try:
                    images = self._sdcpp.generate(config)
                    status = self._diffusers.probe().to_dict()
                    status["activeEngine"] = "sd.cpp"
                    status["message"] = "Generated via stable-diffusion.cpp subprocess."
                    # The diffusers probe describes torch, not the sd binary that ran.
                    status["device"] = probe.get("device")
                    status["deviceName"] = probe.get("deviceName")
                    return images, status
                except GenerationCancelled:
                    raise
                except Exception as exc:
                    # Another engine would drop the reference pictures silently.
                    if config.repo in _NO_DIFFUSERS_PIPELINE or config.referenceImagePaths:
                        raise
                    _sdcpp_fallback_note = (
                        f"sd.cpp failed ({type(exc).__name__}: {exc}) — "
                        "falling back to diffusers."
                    )
                else:
                    _sdcpp_fallback_note = None
            else:
                if config.repo in _NO_DIFFUSERS_PIPELINE or config.referenceImagePaths:
                    raise RuntimeError(probe.get("reason") or "sd.cpp unavailable")
                _sdcpp_fallback_note = probe.get("reason") or "sd.cpp unavailable"
            # Combine mflux + sdcpp fallback notes if both fired (rare but
            # possible if a variant lists ``engine="sdcpp"`` AND the user
            # has overridden the runtime selector to ``"mflux"`` somehow).
            if _sdcpp_fallback_note:
                if _mflux_fallback_note:
                    _mflux_fallback_note = (
                        f"{_mflux_fallback_note} {_sdcpp_fallback_note}"
                    )
                else:
                    _mflux_fallback_note = _sdcpp_fallback_note

        status = self._diffusers.probe()
        if status.realGenerationAvailable:
            try:
                images = _MODEL_THREAD.run(self._diffusers.generate, config)
                result_status = self._diffusers.probe().to_dict()
                if _mflux_fallback_note:
                    result_status["message"] = (
                        f"{_mflux_fallback_note} {result_status.get('message', '')}".strip()
                    )
                return images, result_status
            except Exception as exc:
                # A Nunchaku row that cannot load says why; a placeholder picture would read as success.
                if _is_cuda_torch_unavailable_error(exc) or config.nunchakuRepo:
                    raise
                fallback_note = (
                    "The diffusers runtime failed, so ChaosEngineAI fell back to the placeholder engine for this run. "
                    f"Details: {exc}"
                )
                fallback_status = ImageRuntimeStatus(
                    activeEngine="placeholder",
                    realGenerationAvailable=False,
                    device=status.device,
                    pythonExecutable=status.pythonExecutable,
                    missingDependencies=[],
                    loadedModelRepo=status.loadedModelRepo,
                    message=fallback_note,
                    # Preserve the +cpu / missing-torch warning across
                    # the demotion. Without this the Studio's "GPU
                    # acceleration not active" banner disappears the
                    # moment generation fails, leaving only "Install
                    # GPU runtime" -- which is the wrong remedy when
                    # torch IS installed (just CPU-only). Recompute
                    # rather than copying ``status.torchInstallWarning``
                    # so the message reflects current disk state, not
                    # what the probe saw at preload time.
                    torchInstallWarning=_torch_install_warning(),
                )
                return self._placeholder.generate(config, runtime_note=fallback_note), fallback_status.to_dict()

        if config.nunchakuRepo:
            raise RuntimeError(status.message)
        return self._placeholder.generate(config, runtime_note=status.message), status.to_dict()
