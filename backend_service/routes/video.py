"""Video generation API routes.

Backed by ``backend_service.video_runtime.VideoRuntimeManager``. This module
exposes the full preload / unload / download / generate / outputs lifecycle.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from backend_service.i18n import localized_detail
from backend_service.helpers.clip_failure import with_advice
from backend_service.helpers.hf_errors import missing_model_files_message
from backend_service.helpers.huggingface import _hf_repo_snapshot_dir
from backend_service.helpers.video import (
    ClipNotSaved,
    _VIDEO_MLX_TEXT_ENCODER_ALLOW_PATTERNS,
    _find_video_variant,
    _find_video_variant_by_repo,
    _is_video_download_repo,
    _is_video_repo,
    _video_download_repo_ids,
    _video_gguf_base_allow_patterns,
    _video_gguf_base_validation_error,
    _video_model_payloads,
    _video_variant_gguf_validation_error,
    _video_variant_missing_text_encoder_repo,
    _video_variant_available_locally,
    _video_variant_validation_error,
)
from backend_service.models import (
    DeleteMediaDownloadRequest,
    DownloadModelRequest,
    RunCancelRequest,
    VideoGenerationRequest,
    VideoRuntimePreloadRequest,
    VideoRuntimeUnloadRequest,
)
from backend_service.progress import GenerationCancelled, IMAGE_PROGRESS, VIDEO_PROGRESS


router = APIRouter()


def _unload_idle_image_runtime_for_video(request: Request, action: str) -> None:
    """Free resident image diffusion weights before video work starts."""
    state = request.app.state.chaosengine
    if IMAGE_PROGRESS.snapshot().get("active"):
        raise HTTPException(
            status_code=409,
            detail=localized_detail(
                request,
                "An image generation is still running. Wait for it to finish or cancel it "
                "before loading a video model.",
            ),
        )
    try:
        runtime = state.image_runtime.capabilities()
    except Exception:
        return
    loaded_repo = str(runtime.get("loadedModelRepo") or "")
    if not loaded_repo:
        return
    try:
        state.image_runtime.unload()
    except Exception as exc:
        state.add_log(
            "video",
            "warning",
            f"Could not unload image model before {action}: {type(exc).__name__}: {exc}",
        )
        return
    state.add_log(
        "video",
        "info",
        f"Unloaded image model {loaded_repo} before {action} to free memory.",
    )
    state.add_activity(
        "Image model unloaded",
        f"Freed memory for {action}",
        detail_key=f"activityText.freedFor.{action.replace(' ', '-')}",
    )


@router.get("/api/video/catalog")
def video_catalog(request: Request) -> dict[str, Any]:
    """Return the curated catalog of video generation models."""
    library = request.app.state.chaosengine._library()
    return {
        "families": _video_model_payloads(library),
        "latest": [],
        # D-76: keys of released territory-limited models (rows hidden until confirmed); the page shows one notice.
        "territoryLimited": _territory_limited_keys("video"),
    }


def _territory_limited_keys(kind: str) -> list[str]:
    from backend_service import licence_gate

    return [m["key"] for m in licence_gate.status()["models"] if kind in m.get("kinds", [])]


def _require_territory(variant: dict[str, Any] | None) -> None:
    """403 with the plain reason when a territory-limited row is reached without the user's confirmation."""
    from backend_service import licence_gate

    try:
        licence_gate.require_variant(variant)
    except licence_gate.LicenceGateError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from None


def _require_card(variant: dict[str, Any]) -> None:
    """400 for a row that only an NVIDIA card can run, on a computer without one: before anything is freed or loaded."""
    from backend_service.helpers.engine_presence import missing_card

    gap = missing_card(variant)
    if gap:
        raise HTTPException(status_code=400, detail=f"{variant['name']} cannot run here. {gap['message']}")


@router.get("/api/video/runtime")
def video_runtime_status(request: Request) -> dict[str, Any]:
    """Report the live video runtime capability from diffusers + torch."""
    state = request.app.state.chaosengine
    return {"runtime": state.video_runtime.capabilities()}


@router.get("/api/video/mlx-runtime")
def mlx_video_runtime_status(request: Request) -> dict[str, Any]:
    """Probe the mlx-video Apple Silicon engine.

    Separate from the diffusers probe so
    the Studio can render a dedicated "Install mlx-video" affordance on
    Apple Silicon hosts. Reports unavailable on non-Apple platforms with a
    platform-mismatch message; the frontend hides the chip when
    ``activeEngine == "mlx-video"`` and ``device is None`` (gate signal).
    See FU-009 in FOLLOW_UPS.md.
    """
    state = request.app.state.chaosengine
    return {"runtime": state.video_runtime.mlx_video_capabilities()}


@router.get("/api/video/sdcpp-runtime")
def sdcpp_runtime_status(request: Request) -> dict[str, Any]:
    """The stable-diffusion.cpp ``sd`` binary (image and video GGUF lanes): whether it is staged and the back end it
    was built with (``device``: ``mps``, ``cuda``, ``vulkan`` or ``cpu``, with ``deviceName`` for a CUDA build), B0436."""
    state = request.app.state.chaosengine
    return {"runtime": state.video_runtime.sdcpp_video_capabilities()}


@router.get("/api/video/progress")
def video_generation_progress() -> dict[str, Any]:
    """Live progress snapshot for the in-flight video generation.

    Same shape as ``/api/images/progress`` so the frontend can reuse the same
    client code. Returns ``active=false`` when nothing is running so the UI
    falls back to its estimate-driven view.
    """
    from backend_service.helpers.job_queue import HEAVY_JOBS

    return {"progress": {**VIDEO_PROGRESS.snapshot(), **HEAVY_JOBS.run_state("video")}}


@router.post("/api/video/cancel")
def cancel_video_generation(request: Request, body: RunCancelRequest | None = None) -> dict[str, Any]:
    """Signal the running video generation to abort at the next step, or with a ``runId`` only that run.

    Mirrors /api/images/cancel — see that handler for the full rationale.
    The pipeline's step-end callback picks up ``VIDEO_PROGRESS.is_cancelled()``
    and raises ``GenerationCancelled``, which the generate handler turns
    into a 409 response.
    """
    from backend_service.helpers.job_queue import HEAVY_JOBS

    state = request.app.state.chaosengine
    signalled = HEAVY_JOBS.cancel_studio("video", VIDEO_PROGRESS.request_cancel, body.runId if body else None)
    if signalled:
        state.add_log("video", "info", "Cancel signal sent to running video generation.")
    return {"cancelled": signalled}


def _whole_need(variant: dict[str, Any], body: VideoGenerationRequest | None) -> float | None:
    """The clip's whole peak at the size and length it renders, as if its model were not loaded yet: the figure the
    project estimate prices (``render_need.video_need_gb``), which decides whether the chat model steps aside for it."""
    from backend_service.helpers.render_need import video_need_gb, video_render_size

    if body is None:
        return None
    try:
        size = video_render_size(variant, body.width, body.height, body.numFrames)
        return video_need_gb(variant, *size, from_picture=bool(body.startImagePath or body.endImagePath))
    except Exception:  # noqa: BLE001 - the gate alone decides then
        return None


def _cpu_clip_refusal(variant: dict[str, Any], available_gb: float) -> dict[str, Any] | None:
    """Why the weights of this clip model cannot be loaded on a computer without a graphics card, or None. The picture
    loader has this check of its own; a clip's load has none, and one that does not fit ends the whole backend."""
    from types import SimpleNamespace

    from backend_service.helpers.engine_presence import engine_of
    from backend_service.helpers.gpu import nvidia_gpu_present
    from backend_service.helpers.hardware_class import host_hardware_class
    from backend_service.image_runtime import device
    from backend_service.image_runtime.transformer_loaders import cached_gguf_path
    from backend_service.video_runtime.transformer_loaders import preferred_torch_dtype

    root = _hf_repo_snapshot_dir(str(variant.get("repo") or ""))
    if host_hardware_class().kind != "cpu" or engine_of(variant) is not None or root is None:
        return None
    # The loader's own choice for the processor, asked with the names of the types: this needs no torch.
    dtype = preferred_torch_dtype(SimpleNamespace(float32="float32", float16="float16", bfloat16="bfloat16"), "cpu")
    gguf = variant.get("ggufFile") and cached_gguf_path(str(variant.get("ggufRepo") or variant["repo"]), str(variant["ggufFile"]))
    held = device.cpu_held_gb(root, {"default": dtype}, transformer_file=gguf or None)
    message = device.cpu_load_refusal(held, available_gb, nvidia_gpu_present())
    return {
        "code": "memory_gate_video_model_too_large", "message": message,
        "say": {**device.cpu_load_say(held, available_gb), "name": variant.get("name")},
    } if message else None


def _video_memory_gate(
    request: Request,
    variant: dict[str, Any],
    action: str,
    body: VideoGenerationRequest | None = None,
) -> None:
    """Refuse video work the host cannot hold. Run after idle image weights are freed.

    Phase 2.0.5-H: a hung diffusion loop on a memory-starved Apple Silicon
    machine can swap-thrash the host for minutes. A model that is not
    resident yet must also fit in free memory, as for images. Gate failures
    (psutil errors) never block; they are logged and skipped.

    ``body`` (a generation request) adds the size check: the clip is judged at the
    size and length it will actually render, which the per-model limits may have
    changed from what was typed.
    """
    state = request.app.state.chaosengine

    yes = body is not None and body.runAnyway

    def memory_refusal(credit_gb: float = 0.0, run_anyway: bool = False) -> tuple[dict[str, Any] | None, float, float]:
        """The gate now, or with ``credit_gb`` more counted as free (what the chat model would give back)."""
        from backend_service.helpers.memory_gate import (
            adjust_for_resident,
            credited,
            cuda_free_vram_gb,
            gate_video_generation,
            model_memory_gb,
            snapshot_memory_signals,
            total_memory_gb,
        )
        from backend_service.helpers.render_need import video_render_size, video_terms
        from backend_service.helpers.resident_pipeline import clip_key, loaded_clip

        available_gb, pressure_percent = credited(*snapshot_memory_signals(), credit_gb)
        # A pipeline already held here is reused (same model) or unloaded before the swap (another one):
        # count it that way, not as memory the new request has to find elsewhere.
        loaded, loaded_variant = loaded_clip(state.video_runtime)
        resident = adjust_for_resident(
            available_gb,
            pressure_percent,
            loaded=loaded,
            requested=clip_key(variant, body),
            loaded_estimate_gb=model_memory_gb(loaded_variant) if loaded_variant else None,
            vram_free_gb=cuda_free_vram_gb(fresh=True),
        )
        available_gb = resident["available_gb"]
        pressure_percent = resident["pressure_percent"]
        size = video_render_size(variant, body.width, body.height, body.numFrames) if body is not None else (None, None, None)
        refused = gate_video_generation(
            available_gb,
            pressure_percent,
            **video_terms(variant, *size, resident=resident["reuse"],
                          from_picture=bool(body is not None and (body.startImagePath or body.endImagePath))),
            size_available_gb=resident["size_available_gb"],
            reuse_resident=resident["reuse"],
            total_gb=total_memory_gb(),
            run_anyway=run_anyway,
        )
        if refused is None and run_anyway and not resident["reuse"]:
            refused = _cpu_clip_refusal(variant, available_gb)
        return refused, available_gb, pressure_percent

    try:
        refusal, available_gb, pressure_percent = memory_refusal(run_anyway=yes)
    except Exception as gate_exc:
        state.add_log("video", "warning", f"Memory gate skipped: {gate_exc}")
        return
    # B1462: a project's or an agent's render gets the memory the chat model holds, unless both fit comfortably.
    from backend_service.helpers.chat_room import make_room

    if make_room(state, lambda credit: memory_refusal(credit)[0], need_gb=_whole_need(variant, body)):
        refusal, available_gb, pressure_percent = memory_refusal(run_anyway=yes)
    if refusal is not None:
        state.add_log(
            "video", "warning",
            f"Memory gate refused {action}: {refusal['code']} "
            f"(avail={available_gb:.1f} GB, pressure={pressure_percent:.0f}%).",
        )
        raise HTTPException(status_code=503, detail={**localized_detail(request, refusal["message"]), "say": refusal["say"]})


@router.post("/api/video/preload")
def preload_video_model(request: Request, body: VideoRuntimePreloadRequest) -> dict[str, Any]:
    state = request.app.state.chaosengine
    state.add_log("video", "info", f"Preload requested: modelId='{body.modelId}'")
    variant = _find_video_variant(body.modelId)
    if variant is None:
        state.add_log("video", "error", f"Preload failed: model '{body.modelId}' not found")
        raise HTTPException(
            status_code=404,
            detail=localized_detail(request, f"Unknown video model '{body.modelId}'."),
        )
    _require_territory(variant)
    _require_card(variant)

    if not _video_variant_available_locally(variant):
        validation_error = _video_variant_validation_error(variant)
        detail = validation_error or f"{variant['name']} is not installed locally yet."
        raise HTTPException(status_code=409, detail=localized_detail(request, detail))

    from backend_service.video_runtime.repos import can_preload

    if not can_preload(variant["repo"]):
        note = f"{variant['name']} is loaded when a clip starts; there is nothing to load before that."
        state.add_log("video", "info", f"Nothing preloaded: {note}")
        return {"runtime": state.video_runtime.runtime_status(), "loaded": False, "note": note}

    _unload_idle_image_runtime_for_video(request, "video preload")
    _video_memory_gate(request, variant, "video preload")
    try:
        # A row quantised on load (LTX-2.5 4-bit) must preload 4-bit too: the plain preload read the bf16 repo.
        if variant.get("loadQuantization") == "nf4":
            runtime = state.video_runtime.preload(variant["repo"], use_nf4=True)
        else:
            runtime = state.video_runtime.preload(variant["repo"])
    except RuntimeError as exc:
        # Diffusers' lazy-import wrapper hides the real underlying cause when
        # transformers / torchao / torch versions don't agree -- the user
        # sees "Could not import module 'T5EncoderModel'" with no actionable
        # next step. Probe the suspected dep chain and rewrite the message
        # with the actual missing/broken module and how to repair it.
        from backend_service.helpers.video_runtime_diagnostics import (
            diagnose_diffusers_lazy_import_error,
        )
        import traceback as _tb
        full_tb = _tb.format_exc()
        state.add_log(
            "video", "error",
            f"Failed to preload {variant['name']}: {exc}\nTraceback:\n{full_tb[-2000:]}",
        )
        friendly = (
            missing_model_files_message(exc, str(variant["name"]), "Video > Models")
            or diagnose_diffusers_lazy_import_error(str(exc))
        )
        detail = friendly or with_advice(exc, f"Failed to load {variant['name']}: {exc}")
        raise HTTPException(status_code=400, detail=localized_detail(request, detail)) from exc
    except Exception as exc:
        from backend_service.helpers.video_runtime_diagnostics import (
            diagnose_diffusers_lazy_import_error,
        )
        import traceback as _tb
        full_tb = _tb.format_exc()
        state.add_log(
            "video", "error",
            f"Unexpected error preloading {variant['name']}: "
            f"{type(exc).__name__}: {exc}\nTraceback:\n{full_tb[-2000:]}",
        )
        friendly = (
            missing_model_files_message(exc, str(variant["name"]), "Video > Models")
            or diagnose_diffusers_lazy_import_error(str(exc))
        )
        detail = friendly or with_advice(exc, f"Failed to load {variant['name']}: {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=500, detail=localized_detail(request, detail)) from exc

    state.add_log("video", "info", f"Preloaded video model {variant['name']}.")
    state.add_activity("Video model loaded", variant["name"])
    return {"runtime": runtime, "loaded": True}


@router.post("/api/video/unload")
def unload_video_model(request: Request, body: VideoRuntimeUnloadRequest | None = None) -> dict[str, Any]:
    state = request.app.state.chaosengine
    requested_repo: str | None = None
    requested_name: str | None = None
    if body and body.modelId:
        variant = _find_video_variant(body.modelId)
        if variant is None:
            raise HTTPException(
                status_code=404,
                detail=localized_detail(request, f"Unknown video model '{body.modelId}'."),
            )
        requested_repo = variant["repo"]
        requested_name = variant["name"]

    current_runtime = state.video_runtime.capabilities()
    current_repo = str(current_runtime.get("loadedModelRepo") or "") or None
    from backend_service import lipsync_runtime

    # A lip-sync clip leaves its model in a worker of its own, which the answer calls loaded: Unload frees that too.
    # Not one in the middle of a clip: that stays, and is not said to be unloaded.
    if requested_repo and requested_repo == lipsync_runtime.loaded_repo() and lipsync_runtime.release_worker("unloaded"):
        current_repo = requested_repo
    try:
        runtime = state.video_runtime.unload(requested_repo)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=400,
            detail=localized_detail(request, str(exc)),
        ) from exc

    unloaded_repo = requested_repo or current_repo
    if unloaded_repo and (requested_repo is None or requested_repo == current_repo):
        unloaded_variant = _find_video_variant_by_repo(unloaded_repo)
        unloaded_name = (
            unloaded_variant["name"]
            if unloaded_variant
            else requested_name or unloaded_repo
        )
        state.add_log("video", "info", f"Unloaded video model {unloaded_name}.")
        state.add_activity("Video model unloaded", unloaded_name)
    return {"runtime": runtime}


@router.get("/api/video/library")
def video_library(request: Request) -> dict[str, Any]:
    """Return the list of locally-installed video models."""
    state = request.app.state.chaosengine
    library = state._library()
    installed_models: list[dict[str, Any]] = []
    for family in _video_model_payloads(library):
        for variant in family["variants"]:
            if variant.get("availableLocally"):
                installed_models.append(variant)
    return {"models": installed_models}


@router.get("/api/video/outputs")
def video_outputs() -> dict[str, Any]:
    """Return saved video outputs, newest first."""
    from backend_service.app import _load_video_outputs
    return {"outputs": _load_video_outputs()}


def _saved_clip(artifact_id: str) -> tuple[dict[str, Any] | None, Path]:
    """A saved clip and the outputs folder it is in. The app's own folder too: a clip goes there when the chosen one
    does not take it (``video_artifacts``)."""
    from backend_service import app
    from backend_service.helpers.video import _find_video_output as find_in

    output = app._find_video_output(artifact_id)
    if output is not None:
        return output, app._current_video_outputs_dir()
    return find_in(artifact_id, app.VIDEO_OUTPUTS_DIR), app.VIDEO_OUTPUTS_DIR


def _found_clip(artifact_id: str) -> tuple[dict[str, Any], Path]:
    output, outputs_dir = _saved_clip(artifact_id)
    if output is None:
        raise HTTPException(status_code=404, detail=f"Video output '{artifact_id}' not found.")
    return output, outputs_dir


@router.get("/api/video/outputs/{artifact_id}")
def video_output_detail(artifact_id: str) -> dict[str, Any]:
    output, _ = _found_clip(artifact_id)
    from backend_service.helpers.image_artifacts import missing_pictures
    made_from = (output["startImagePath"], output["endImagePath"], output["audioPath"])  # the vocal is named with them
    return {"artifact": output, "missingPictures": missing_pictures(*made_from)}


@router.get("/api/video/outputs/{artifact_id}/file")
def video_output_file(artifact_id: str) -> FileResponse:
    """Stream the mp4 for a saved video output.

    The frontend wires this up as the ``src`` of an HTML5 <video> element —
    base64-encoding a video clip in the JSON payload is wasteful, especially
    as clips easily exceed 10MB. 410 when the file was deleted, 404 when it is not in the outputs folder.
    """
    from backend_service.helpers.video_poster import clip_inside_outputs
    output, outputs_dir = _found_clip(artifact_id)
    video_path = str(output.get("videoPath") or "")
    real = clip_inside_outputs(video_path, outputs_dir)
    if real is None:
        if video_path and not Path(video_path).exists():
            raise HTTPException(status_code=410, detail=f"Video file for '{artifact_id}' is missing from disk.")
        raise HTTPException(status_code=404, detail=f"The outputs folder has no video file for '{artifact_id}'.")
    return FileResponse(
        path=real,
        media_type=str(output.get("videoMimeType") or "video/mp4"),
        filename=f"{artifact_id}.{output.get('videoExtension') or 'mp4'}",
    )


@router.get("/api/video/outputs/{artifact_id}/poster")
def video_output_poster(artifact_id: str) -> FileResponse:
    """The clip's first frame as a small JPEG, so a card need not fetch the whole clip to show it (B1391).

    404 when the clip is unknown, sits outside the outputs folder, or no poster can be made (no ffmpeg,
    an unreadable file); the caller then falls back to the clip itself.
    """
    from backend_service.helpers.video_poster import clip_inside_outputs, make_poster
    from backend_service.storyboard.ffmpeg_bin import optional_ffmpeg_exe

    output, outputs_dir = _found_clip(artifact_id)
    real = clip_inside_outputs(str(output.get("videoPath") or ""), outputs_dir)
    poster = make_poster(real, outputs_dir, optional_ffmpeg_exe()) if real is not None else None
    if poster is None:
        raise HTTPException(status_code=404, detail=f"No poster frame for '{artifact_id}'.")
    return FileResponse(path=poster, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@router.delete("/api/video/outputs/{artifact_id}")
def delete_video_output_endpoint(request: Request, artifact_id: str) -> dict[str, Any]:
    from backend_service.app import VIDEO_OUTPUTS_DIR, _delete_video_output, _load_video_outputs
    from backend_service.helpers.video import _delete_video_output as delete_in
    from backend_service.helpers.video_poster import clip_inside_outputs, forget_poster
    state = request.app.state.chaosengine
    # The poster is named from the clip's size and date, so it has to go while the clip is still there.
    existing, outputs_dir = _saved_clip(artifact_id)
    if existing is not None:
        real = clip_inside_outputs(str(existing.get("videoPath") or ""), outputs_dir)
        if real is not None:
            forget_poster(real, outputs_dir)
    if not (_delete_video_output(artifact_id) or delete_in(artifact_id, VIDEO_OUTPUTS_DIR)):
        raise HTTPException(status_code=404, detail=f"Video output '{artifact_id}' not found.")
    state.add_log("video", "info", f"Deleted video output {artifact_id}.")
    return {"deleted": artifact_id, "outputs": _load_video_outputs()}


@router.post("/api/video/generate")
def generate_video(request: Request, body: VideoGenerationRequest) -> dict[str, Any]:
    from backend_service.helpers.job_queue import HEAVY_JOBS

    try:
        with HEAVY_JOBS.slot("video", "ui", body.modelId, run_id=body.runId):
            return _generate_video_locked(request, body)
    except GenerationCancelled:
        raise HTTPException(status_code=409, detail="cancelled") from None


def _checked_input_images(body: VideoGenerationRequest, variant: dict[str, Any]) -> VideoGenerationRequest:
    """Resolve start / end image paths; only models with image input take them. 400 with a readable message otherwise."""
    if not (body.startImagePath or body.endImagePath):
        return body
    from backend_service.helpers.media_input import InputImageError, resolve_input_image, start_frame_support

    takes_start, takes_end = start_frame_support(variant)
    if not takes_start:
        raise HTTPException(
            status_code=400,
            detail=f"{variant.get('name')} cannot start from an image. Pick LTX-2.3, LTX-2.5, Wan 2.2 TI2V 5B, Kandinsky 6.0 Lite or MiniMax H3.",
        )
    if body.endImagePath and not takes_end:
        raise HTTPException(
            status_code=400,
            detail=f"{variant.get('name')} follows only a start image; remove the end frame or pick an LTX-2 model or MiniMax H3.",
        )
    try:
        return body.model_copy(update={
            "startImagePath": str(resolve_input_image(body.startImagePath)) if body.startImagePath else None,
            "endImagePath": str(resolve_input_image(body.endImagePath)) if body.endImagePath else None,
        })
    except InputImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _generate_video_locked(request: Request, body: VideoGenerationRequest) -> dict[str, Any]:
    import traceback as _tb
    from backend_service.app import _generate_video_artifact, _load_video_outputs

    state = request.app.state.chaosengine
    state.add_log(
        "video",
        "info",
        f"Video generation requested: modelId='{body.modelId}', {body.width}x{body.height}, "
        f"{body.numFrames} frames @ {body.fps}fps, {body.steps} steps",
    )
    variant = _find_video_variant(body.modelId)
    if variant is None:
        state.add_log("video", "error", f"Video model not found: '{body.modelId}'")
        raise HTTPException(
            status_code=404,
            detail=f"Unknown video model '{body.modelId}'. The model isn't in the curated catalog.",
        )
    _require_territory(variant)
    _require_card(variant)
    if variant.get("fixedSteps"):  # a distilled model runs without guidance: the page's default is neither sent nor saved
        body = body.model_copy(update={"negativePrompt": None})
    body = _checked_input_images(body, variant)
    if not _video_variant_available_locally(variant):
        validation_error = _video_variant_validation_error(variant)
        detail = validation_error or f"{variant['name']} is not installed locally yet."
        raise HTTPException(status_code=409, detail=detail)
    if body.audioPath:  # lip sync (D-103): its own worker, gate and audio handling
        from backend_service.routes.video_lipsync import generate_lipsync_locked

        return generate_lipsync_locked(request, body, variant)
    from backend_service import lipsync_runtime

    lipsync_runtime.release_worker("a video job without a vocal started")  # never two LTX pipelines at once

    _unload_idle_image_runtime_for_video(request, "video generation")
    from backend_service.music_runtime import free_idle_worker

    free_idle_worker(state, "video generation")
    _video_memory_gate(request, variant, "video generation", body)
    from backend_service.helpers.job_queue import HEAVY_JOBS

    try:
        if HEAVY_JOBS.stop_wanted("video"):  # Cancel came while memory was being freed: load nothing
            raise GenerationCancelled("cancelled")
        artifact, runtime = _generate_video_artifact(body, variant, state.video_runtime)
    except GenerationCancelled:
        stalled = VIDEO_PROGRESS.stall_message()
        if stalled:
            # The step watchdog ended the run, not the user: say why, as an error.
            state.add_log("video", "error", f"Video generation for {variant['name']} stopped by the step watchdog: {stalled}")
            raise HTTPException(status_code=504, detail=stalled) from None
        # User hit Cancel. Same 409 contract as the image route so the
        # frontend's generic "is this a cancel?" check is symmetric.
        state.add_log("video", "info", f"Video generation cancelled for {variant['name']} by user.")
        raise HTTPException(status_code=409, detail="cancelled") from None
    except ClipNotSaved as exc:
        state.add_log("video", "error", f"{exc} ({exc.__cause__})")
        raise HTTPException(status_code=507, detail=str(exc)) from exc
    except RuntimeError as exc:
        from backend_service.helpers.video_runtime_diagnostics import (
            diagnose_diffusers_lazy_import_error,
        )
        tb_str = _tb.format_exc()
        state.add_log(
            "video", "error",
            f"Video generation failed for {variant['name']}: {exc}\nTraceback:\n{tb_str[-2000:]}",
        )
        friendly = (
            missing_model_files_message(exc, str(variant["name"]), "Video > Models")
            or diagnose_diffusers_lazy_import_error(str(exc))
        )
        detail = friendly or with_advice(exc, f"Video generation failed for {variant['name']}: {exc}")
        raise HTTPException(status_code=400, detail=detail) from exc
    except Exception as exc:
        from backend_service.helpers.video_runtime_diagnostics import (
            diagnose_diffusers_lazy_import_error,
        )
        tb_str = _tb.format_exc()
        state.add_log("video", "error", f"Video generation FAILED: {type(exc).__name__}: {exc}")
        state.add_log("video", "error", f"Traceback:\n{tb_str[-2000:]}")
        friendly = (
            missing_model_files_message(exc, str(variant["name"]), "Video > Models")
            or diagnose_diffusers_lazy_import_error(str(exc))
        )
        detail = friendly or with_advice(exc, f"Video generation failed for {variant['name']}: {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=500, detail=detail) from exc

    state.add_log(
        "video",
        "info",
        f"Generated video with {variant['name']} via {runtime.get('activeEngine', 'unknown')} "
        f"in {artifact.get('durationSeconds')}s.",
    )
    # The size and frames the clip was made at: the runtime may snap the request (1280x720 to 1280x704 for LTX).
    state.add_activity(
        "Video generated",
        f"{variant['name']} \u00b7 {artifact.get('width') or body.width}x{artifact.get('height') or body.height} "
        f"\u00b7 {artifact.get('numFrames') or body.numFrames}f",
    )
    return {"artifact": artifact, "outputs": _load_video_outputs(), "runtime": runtime}


@router.post("/api/video/download")
def download_video_model(request: Request, body: DownloadModelRequest) -> dict[str, Any]:
    """Start a Hugging Face snapshot download for a curated video model.

    Only repos that appear in ``VIDEO_MODEL_FAMILIES`` are accepted — the
    endpoint is intentionally locked down so the Video tab can't be pointed
    at an arbitrary model via the API.
    """
    state = request.app.state.chaosengine
    variant = _find_video_variant(body.modelId) if body.modelId else None
    if body.modelId and variant is None:
        raise HTTPException(status_code=404, detail=f"Unknown video model '{body.modelId}'.")
    _require_territory(variant if variant is not None else _find_video_variant_by_repo(body.repo))
    if variant is not None:
        from backend_service.helpers.huggingface import _hf_token_value
        from backend_service.helpers.video_gating import gated_access_reason

        # Not yet complete on disk (this is the download route), so only a saved token opens a gated row.
        blocked = gated_access_reason(variant, available_locally=False, token=_hf_token_value())
        if blocked:
            raise HTTPException(status_code=403, detail=blocked)
        from backend_service.helpers.engine_presence import download_refused

        refused = download_refused([variant])
        if refused:
            raise HTTPException(status_code=409, detail=refused)
    if variant is not None and variant.get("ggufFile"):
        gguf_repo = str(variant.get("ggufRepo") or "")
        gguf_file = str(variant.get("ggufFile") or "")
        if not gguf_repo or not gguf_file:
            raise HTTPException(status_code=400, detail=f"GGUF metadata is incomplete for {variant['name']}.")
        base_repo = str(variant["repo"])
        base_download = None
        gguf_download = None
        base_error = _video_gguf_base_validation_error(base_repo)
        if base_error:
            state.add_log("video", "info", f"Video download requested: {variant['name']} base ({base_repo})")
            base_download = state.start_download(
                base_repo,
                allow_patterns=_video_gguf_base_allow_patterns(),
                validation_error_fn=_video_gguf_base_validation_error,
            )
        if _video_variant_gguf_validation_error(variant):
            state.add_log("video", "info", f"Video download requested: {variant['name']} GGUF ({gguf_repo}/{gguf_file})")
            gguf_download = state.start_download(
                gguf_repo,
                allow_patterns=[gguf_file, "*.md", "LICENSE*"],
            )
        if base_download is not None:
            return {"download": base_download}
        if gguf_download is not None:
            return {"download": gguf_download}
        state.add_log("video", "info", f"Video download requested: {variant['name']} GGUF ({gguf_repo}/{gguf_file})")
        return {
            "download": state.start_download(
                gguf_repo,
                allow_patterns=[gguf_file, "*.md", "LICENSE*"],
            )
        }

    if variant is not None:
        text_encoder_repo = _video_variant_missing_text_encoder_repo(variant)
        if text_encoder_repo:
            state.add_log(
                "video",
                "info",
                f"Video download requested: {variant['name']} shared text encoder ({text_encoder_repo})",
            )
            return {
                "download": state.start_download(
                    text_encoder_repo,
                    allow_patterns=list(_VIDEO_MLX_TEXT_ENCODER_ALLOW_PATTERNS),
                )
            }

    if not _is_video_repo(body.repo):
        raise HTTPException(
            status_code=404,
            detail=f"Repo '{body.repo}' is not in the curated video model catalog.",
        )
    label = variant["name"] if variant else body.repo
    state.add_log("video", "info", f"Video download requested: {label} ({body.repo})")
    return {"download": state.start_download(body.repo)}


@router.get("/api/video/download/status")
def video_download_status(request: Request) -> dict[str, Any]:
    """Return the live download status for every curated video repo only."""
    state = request.app.state.chaosengine
    video_repos = _video_download_repo_ids()
    downloads = [
        item
        for item in state.download_status()
        if str(item.get("repo") or "") in video_repos
    ]
    return {"downloads": downloads}


@router.post("/api/video/download/cancel")
def cancel_video_download(request: Request, body: DownloadModelRequest) -> dict[str, Any]:
    state = request.app.state.chaosengine
    if not _is_video_download_repo(body.repo):
        raise HTTPException(
            status_code=404,
            detail=f"Repo '{body.repo}' is not in the curated video model catalog.",
        )
    return {"download": state.cancel_download(body.repo)}


@router.post("/api/video/download/delete")
def delete_video_download(request: Request, body: DeleteMediaDownloadRequest) -> dict[str, Any]:
    state = request.app.state.chaosengine
    if not _is_video_download_repo(body.repo):
        raise HTTPException(
            status_code=404,
            detail=f"Repo '{body.repo}' is not in the curated video model catalog.",
        )
    return {"result": state.delete_download(body.repo, keep_complete=body.downloadOnly)}
