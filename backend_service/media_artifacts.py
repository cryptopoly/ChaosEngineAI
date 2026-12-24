"""Making one picture or clip request: the size it is rendered at, the engine's run, and the record saved with the file.

``app.py`` decides where the files go (the Settings folders, which tests redirect there), so the two ``_save``
functions ask it when they are called.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

from backend_service.helpers.generation_limits import (
    DEFAULT_MAX_SIDE,
    HARD_MAX_SIDE,
    align_video_frames,
    distilled_steps_note,
    normalize_image_size,
    normalize_video_size,
    size_limits,
)
from backend_service.helpers.images import _image_variant_inputs
from backend_service.helpers.media_input import upright_pictures
from backend_service.helpers.step_presets import run_guidance, run_steps
from backend_service.helpers.video_audio import mp4_has_audio_bytes
from backend_service.models import ImageGenerationRequest, VideoGenerationRequest

if TYPE_CHECKING:
    from backend_service.image_runtime import ImageRuntimeManager
    from backend_service.video_runtime import VideoRuntimeManager


class PictureNotSaved(RuntimeError):
    """A finished picture that no folder took; the text is a sentence for the user."""


def _save_image_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    """Save into the folder chosen in Settings. When that takes no file (a full disk, a drive that is gone), a finished
    picture is not lost: it goes to the app's own folder, and its note says so."""
    from backend_service import app
    from backend_service.helpers.image_artifacts import _save_image_artifact as save_in
    from backend_service.helpers.run_failure import disk_full, no_room, with_note

    try:
        return app._save_image_artifact(artifact)
    except OSError as exc:
        error = exc
    chosen, own = app._current_image_outputs_dir(), app.IMAGE_OUTPUTS_DIR
    why = f"the disk of {chosen} is full" if disk_full(error) else f"{chosen} could not take it ({error.strerror or error})"
    if chosen != own:
        note = with_note(f"This picture is in {own}: {why}.", artifact.get("runtimeNote"))
        try:
            return save_in({**artifact, "runtimeNote": note}, own)
        except OSError as exc:
            error = exc
    raise PictureNotSaved(no_room(chosen) if disk_full(error) else f"The picture could not be saved: {why}.") from error


def _save_video_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    from backend_service.app import _save_video_artifact as save

    return save(artifact)


def _apply_draft_resolution(width: int, height: int) -> tuple[int, int]:
    """Scale w/h so the long edge is 512px, preserving aspect, div-by-8.

    Draft mode is a speed toggle: users iterate prompts at 512px where the
    transformer attention is ~3-4x faster (attention scales quadratically
    with spatial tokens), then switch off Preview for the full-res final
    render. We snap to multiples of 8 because the VAE's 8x downsampling
    factor requires it — non-divisible dims produce padding artifacts at
    the right/bottom edges on every supported pipeline.
    """
    longest = max(width, height)
    if longest <= 512:
        return width, height
    scale = 512 / longest
    scaled_w = max(256, (int(round(width * scale)) // 8) * 8)
    scaled_h = max(256, (int(round(height * scale)) // 8) * 8)
    return scaled_w, scaled_h


def _apply_min_side(
    width: int, height: int, min_side: int | None, max_side: int | None = None
) -> tuple[int, int]:
    """Raise a size whose short edge is under ``min_side``, keeping the aspect ratio.

    Pixel-space models (Iris-3B has no VAE) come out as noise at 256 px and with
    visible blocks at 512 px. Sizes snap to multiples of 16 and the long edge is
    capped at the model's ``max_side`` (``DEFAULT_MAX_SIDE`` when not given, and
    never above ``HARD_MAX_SIDE``), the same limit ``normalize_image_size`` applies.
    """
    if not min_side or min(width, height) >= min_side:
        return width, height
    cap = min(HARD_MAX_SIDE, max_side) if max_side else DEFAULT_MAX_SIDE
    scale = min_side / min(width, height)
    new_w = min(cap, max(min_side, int(round(width * scale / 16)) * 16))
    new_h = min(cap, max(min_side, int(round(height * scale / 16)) * 16))
    return new_w, new_h


def _resolve_image_size(
    request: ImageGenerationRequest, variant: dict[str, Any]
) -> tuple[int, int, str]:
    """The size an image request is actually rendered at, and the notes saying why.

    Draft mode, the model's minimum edge, its multiple of 16 and its per-model
    size limits (``maxSide`` / ``maxPixels``). The memory gate asks for the same
    size, so it judges what will run and not what was typed.
    """
    limits = size_limits(variant)
    width, height = (
        _apply_draft_resolution(request.width, request.height)
        if request.draftMode
        else (request.width, request.height)
    )
    requested_size = (width, height)
    width, height = _apply_min_side(width, height, variant.get("minSide"), limits.max_side)
    size_notes: list[str] = []
    if (width, height) != requested_size:
        size_notes.append(
            f"Size raised: this model needs at least {variant.get('minSide')} px on the short edge, "
            "below that it comes out as noise or blocks."
        )
    width, height, snap_note = normalize_image_size(
        width,
        height,
        min_side=variant.get("minSide"),
        model_name=str(variant.get("name") or "") or None,
        **limits.as_kwargs(),
    )
    if snap_note:
        size_notes.append(snap_note)
    return width, height, " ".join(size_notes)


def _require_engine(variant: dict[str, Any], error: type[RuntimeError] = RuntimeError) -> None:
    """Refuse a run whose engine is not installed, in the words the screens use (M1), before anything is loaded."""
    from backend_service.helpers.engine_presence import missing_engine

    gap = missing_engine(variant)
    if gap:
        raise error(f"{variant.get('name') or 'This model'} cannot run yet. {gap['message']}")


def _last_timings(kind: str) -> dict[str, Any] | None:
    """C1: the phase split the progress tracker measured, for engines that report none themselves."""
    import time as _time

    from backend_service.progress import IMAGE_PROGRESS, VIDEO_PROGRESS

    tracker = IMAGE_PROGRESS if kind == "image" else VIDEO_PROGRESS
    snapshot = tracker.snapshot()
    # Only a run that just finished: an engine that never touched the tracker must not get a stale split.
    if snapshot.get("active") or _time.time() - float(snapshot.get("updatedAt") or 0.0) > 30.0:
        return None
    return tracker.last_timings()


def _generate_image_artifacts(
    request: ImageGenerationRequest,
    variant: dict[str, Any],
    runtime_manager: ImageRuntimeManager | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import logging
    from backend_service.image_runtime import ImageGenerationConfig, ImageRuntimeManager, ImageRuntimeUnavailableError

    _require_engine(variant, ImageRuntimeUnavailableError)
    logger = logging.getLogger("chaosengine.images")
    effective_width, effective_height, size_note = _resolve_image_size(request, variant)
    effective_steps = run_steps(variant, request)
    logger.info("Generating image: model=%s repo=%s size=%dx%d steps=%d draft=%s",
                variant.get("name"), variant.get("repo"), effective_width, effective_height, effective_steps, request.draftMode)
    runtime_manager = runtime_manager or ImageRuntimeManager()
    effective_guidance = run_guidance(variant, request, bool(_image_variant_inputs(variant)["acceptsGuidance"]))

    steps_note = distilled_steps_note(
        str(variant.get("name") or "This model"),
        effective_steps,
        max(int(variant["defaultSteps"]), int(variant.get("authorSteps") or 0)) if variant.get("defaultSteps") else None,
    )
    if steps_note:
        size_note = " ".join(part for part in (size_note, steps_note) if part)

    with upright_pictures(request.referenceImagePaths) as references:
        rendered_images, runtime_status = runtime_manager.generate(
            ImageGenerationConfig(
                modelId=request.modelId,
                modelName=str(variant["name"]),
                repo=str(variant["repo"]),
                prompt=request.prompt,
                negativePrompt=request.negativePrompt or "",
                width=effective_width,
                height=effective_height,
                steps=effective_steps,
                guidance=effective_guidance,
                batchSize=request.batchSize,
                seed=request.seed,
                qualityPreset=request.qualityPreset,
                sampler=request.sampler,
                ggufRepo=(variant.get("ggufRepo") or None),
                ggufFile=(variant.get("ggufFile") or None),
                sdcppAux=(variant.get("sdcppAux") or None),
                sdcppArgs=(variant.get("sdcppArgs") or None),
                mfluxQuantize=(variant.get("mfluxQuantize") or None),
                referenceImagePaths=(references or None),
                imageStrength=request.imageStrength,
                runtime=(variant.get("engine") or None),
                cacheStrategy=request.cacheStrategy,
                cacheRelL1Thresh=request.cacheRelL1Thresh,
                cfgDecay=request.cfgDecay,
                previewVae=request.previewVae,
                # FU-019: when the catalog variant pins a Hyper-SD / FLUX-Turbo /
                # lightx2v LoRA, the engine fuses it into the pipeline at
                # load time.
                loraRepo=(variant.get("loraRepo") or None),
                loraFile=(variant.get("loraFile") or None),
                loraScale=(variant.get("loraScale") if variant.get("loraScale") is not None else None),
                defaultSteps=(variant.get("defaultSteps") if variant.get("defaultSteps") is not None else None),
                cfgOverride=(variant.get("cfgOverride") if variant.get("cfgOverride") is not None else None),
                # FU-023: variant-pinned Nunchaku SVDQuant snapshot. Threads
                # through to ``_ensure_pipeline`` which prefers it over
                # NF4 / int8wo on CUDA when nunchaku is installed.
                nunchakuRepo=(variant.get("nunchakuRepo") or None),
                nunchakuFile=(variant.get("nunchakuFile") or None),
                # FU-024: opt-in FP8 layerwise casting. Threaded from the
                # request rather than the catalog so users can experiment
                # without the catalog committing to fp8 readiness per repo.
                fp8LayerwiseCasting=request.fp8LayerwiseCasting,
                # Whole-pipeline VRAM for this variant: lets FLUX skip CPU
                # offload on a card that clearly holds it.
                fullGpuFootprintGb=(
                    float(variant["fullGpuFootprintGb"])
                    if isinstance(variant.get("fullGpuFootprintGb"), (int, float))
                    else None
                ),
            )
        )
    from backend_service.helpers.run_failure import with_note

    created_at = datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
    artifacts: list[dict[str, Any]] = []
    for rendered in rendered_images:
        artifact = {
            "artifactId": f"img-{uuid.uuid4().hex[:12]}",
            "modelId": request.modelId,
            "modelName": variant["name"],
            "prompt": request.prompt,
            "negativePrompt": request.negativePrompt or "",
            "width": effective_width,
            "height": effective_height,
            "steps": effective_steps,
            "guidance": effective_guidance,
            "seed": rendered.seed,
            "createdAt": created_at,
            "durationSeconds": rendered.durationSeconds,
            "timings": rendered.timings or _last_timings("image"),
            "imageBytes": rendered.bytes,
            "imageMimeType": rendered.mimeType,
            "imageExtension": rendered.extension,
            "runtimeLabel": rendered.runtimeLabel,
            "runtimeNote": " · ".join(part for part in (rendered.runtimeNote, size_note) if part) or None,
            "qualityPreset": request.qualityPreset,
            "draftMode": request.draftMode,
            "referenceImagePaths": request.referenceImagePaths or None,
            "imageStrength": request.imageStrength if request.referenceImagePaths else None,
        }
        try:
            artifacts.append(_save_image_artifact(artifact))
        except PictureNotSaved as exc:
            if not artifacts:
                raise
            logger.warning("Saving ended after %d of %d pictures", len(artifacts), len(rendered_images), exc_info=True)
            note = f"Only {len(artifacts)} of {len(rendered_images)} pictures could be saved: {exc}"
            return [{**saved, "runtimeNote": with_note(note, saved["runtimeNote"])} for saved in artifacts], runtime_status
    return artifacts, runtime_status


def _generate_video_artifact(
    request: VideoGenerationRequest,
    variant: dict[str, Any],
    runtime_manager: VideoRuntimeManager,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run a single video generation and persist it to the outputs dir.

    Returns ``(artifact_dict, runtime_status_dict)``. As on the image path,
    there is no placeholder fallback — if the runtime isn't ready or the
    generation fails, the caller sees the exception and surfaces a proper
    HTTP error rather than a fake clip.
    """
    import logging
    from backend_service.video_runtime import VideoGenerationConfig

    _require_engine(variant)
    logger = logging.getLogger("chaosengine.video")
    video_width, video_height, size_snap_note = normalize_video_size(
        request.width,
        request.height,
        str(variant["repo"]),
        model_name=str(variant.get("name") or "") or None,
        **size_limits(variant).as_kwargs(),
    )
    video_frames, frame_snap_note = align_video_frames(str(variant["repo"]), request.numFrames)
    request_notes = [note for note in (size_snap_note, frame_snap_note) if note]
    effective_steps = run_steps(variant, request)
    effective_guidance = run_guidance(variant, request)
    logger.info(
        "Generating video: model=%s repo=%s size=%dx%d frames=%d steps=%d",
        variant.get("name"),
        variant.get("repo"),
        video_width,
        video_height,
        video_frames,
        effective_steps,
    )

    video, runtime_status = runtime_manager.generate(
        VideoGenerationConfig(
            modelId=request.modelId,
            modelName=str(variant["name"]),
            repo=str(variant["repo"]),
            prompt=request.prompt,
            negativePrompt=request.negativePrompt or "",
            width=video_width,
            height=video_height,
            numFrames=video_frames,
            fps=request.fps,
            steps=effective_steps,
            guidance=effective_guidance,
            seed=request.seed,
            ggufRepo=(variant.get("ggufRepo") or None),
            ggufFile=(variant.get("ggufFile") or None),
            interpolationFactor=request.interpolationFactor,
            scheduler=request.scheduler,
            # A row that is 4-bit on load (``loadQuantization``: LTX-2.5) asks for NF4 whatever the toggle says.
            useNf4=bool(request.useNf4) or variant.get("loadQuantization") == "nf4",
            enableLtxRefiner=request.enableLtxRefiner,
            cfgDecay=request.cfgDecay,
            stgScale=request.stgScale,
            previewVae=request.previewVae,
            cacheStrategy=request.cacheStrategy,
            cacheRelL1Thresh=request.cacheRelL1Thresh,
            # FU-019: variant-declared LoRA + override metadata.
            loraRepo=(variant.get("loraRepo") or None),
            loraFile=(variant.get("loraFile") or None),
            loraScale=(variant.get("loraScale") if variant.get("loraScale") is not None else None),
            defaultSteps=(variant.get("defaultSteps") if variant.get("defaultSteps") is not None else None),
            cfgOverride=(variant.get("cfgOverride") if variant.get("cfgOverride") is not None else None),
            # Phase 3 / Wan2.2-Distill 4-step: catalog-pinned distilled
            # transformers replace both Wan A14B experts at pipeline load.
            distillTransformerRepo=(variant.get("distillTransformerRepo") or None),
            distillTransformerHighNoiseFile=(variant.get("distillTransformerHighNoiseFile") or None),
            distillTransformerLowNoiseFile=(variant.get("distillTransformerLowNoiseFile") or None),
            distillTransformerPrecision=(variant.get("distillTransformerPrecision") or None),
            # FU-023 / FU-024: catalog-pinned Nunchaku snapshot + opt-in
            # FP8 layerwise casting (CUDA-only). Same shape as the image
            # side so a future video-Nunchaku release lands without app
            # plumbing churn.
            nunchakuRepo=(variant.get("nunchakuRepo") or None),
            nunchakuFile=(variant.get("nunchakuFile") or None),
            fp8LayerwiseCasting=request.fp8LayerwiseCasting,
            startImagePath=request.startImagePath,
            endImagePath=request.endImagePath,
            imageStrength=request.imageStrength,
        )
    )

    created_at = datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
    clip_duration = round(video.frameCount / max(1, video.fps), 3)
    artifact = {
        "artifactId": f"vid-{uuid.uuid4().hex[:12]}",
        "modelId": request.modelId,
        "modelName": variant["name"],
        "prompt": request.prompt,
        "negativePrompt": request.negativePrompt or "",
        "width": video.width,
        "height": video.height,
        "numFrames": video.frameCount,
        "fps": video.fps,
        "steps": video.effectiveSteps if video.effectiveSteps is not None else effective_steps,
        "guidance": video.effectiveGuidance if video.effectiveGuidance is not None else effective_guidance,
        "seed": video.seed,
        "createdAt": created_at,
        "durationSeconds": video.durationSeconds,
        "timings": video.timings or _last_timings("video"),
        "clipDurationSeconds": clip_duration,
        "videoBytes": video.bytes,
        "videoMimeType": video.mimeType,
        "videoExtension": video.extension,
        "runtimeLabel": video.runtimeLabel,
        "runtimeNote": " · ".join([*request_notes, *([video.runtimeNote] if video.runtimeNote else [])]) or None,
        "hasAudio": video.extension == "mp4" and mp4_has_audio_bytes(video.bytes),
    }
    if request.startImagePath:
        artifact["startImagePath"] = request.startImagePath
        artifact["imageStrength"] = request.imageStrength
    if request.endImagePath:
        artifact["endImagePath"] = request.endImagePath
    return _save_video_artifact(artifact), runtime_status
