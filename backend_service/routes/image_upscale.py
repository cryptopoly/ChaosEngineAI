"""Image upscaling, 2x and 4x (Kandinsky ImageSR 2.0 on stable-diffusion.cpp, ``sdcpp_upscale_runtime``).

* ``GET  /api/images/upscale``: the model, whether it is installed, whether an ``sd`` binary is there, the scales and
  the largest output. The weights download through ``POST /api/images/download`` like any image model.
* ``POST /api/images/upscale``: upscale a saved picture (``artifactId``) or a local file (``path``). It answers when
  the picture is saved to the Gallery, as ``/api/images/generate`` does; progress is ``/api/images/progress`` and
  cancel ``/api/images/cancel``. The source file is never changed.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, model_validator

from backend_service.catalog.image_upscale_models import UPSCALE_REPO, upscale_variant
from backend_service.i18n import localized_detail
from backend_service.models import RunId
from backend_service.progress import GenerationCancelled

router = APIRouter()

# A saved 16-megapixel PNG is larger than the 30 MB the reference pictures are held to.
MAX_SOURCE_BYTES = 200 * 1024 * 1024
# Free system memory a run needs, from the RTX 4090 (2026-12-14): the process peaked at 1.8 GB for a 1 MP result,
# 2.2 GB for 16.8 MP and 4.1 GB for 67 MP, with 7.9 GB more on the card whatever the size. Where the GPU shares system
# memory (a Mac) or there is none, that part comes out of the same memory; that figure is an estimate.
BASE_MEMORY_GB = 3.0
SHARED_BASE_MEMORY_GB = 11.0
MEMORY_GB_PER_OUTPUT_MEGAPIXEL = 0.04


class ImageUpscaleRequest(BaseModel):
    artifactId: str | None = Field(default=None, max_length=128)
    path: str | None = Field(default=None, max_length=4096)
    scale: Literal[2, 4] = 2
    runId: RunId | None = None

    @model_validator(mode="after")
    def _one_source(self) -> "ImageUpscaleRequest":
        if bool(self.artifactId) == bool(self.path):
            raise ValueError("give an artifactId or a path, not both")
        return self


def _upscaler() -> Any:
    from backend_service.sdcpp_upscale_runtime import SdCppUpscaler  # noqa: PLC0415

    return SdCppUpscaler()


def _variant() -> dict[str, Any]:
    variant = upscale_variant(UPSCALE_REPO)
    assert variant is not None  # the catalog module defines it
    return variant


@router.get("/api/images/upscale")
def image_upscale_status() -> dict[str, Any]:
    from backend_service.helpers.engine_presence import missing_engine  # noqa: PLC0415
    from backend_service.helpers.image_validation import _image_repo_runtime_ready  # noqa: PLC0415
    from backend_service.sdcpp_upscale_runtime import MAX_OUTPUT_PIXELS, MAX_OUTPUT_SIDE  # noqa: PLC0415

    variant = _variant()
    probe = _upscaler().probe()
    return {
        "model": {key: variant[key] for key in ("id", "name", "provider", "repo", "link", "licence", "scales", "sizeGb")},
        "installed": _image_repo_runtime_ready(UPSCALE_REPO),
        "engineAvailable": bool(probe.get("available")),
        "engineReason": probe.get("reason"),
        "engineMissing": missing_engine({"engine": "sdcpp"}),  # as on the catalogue's rows: can the app install it?
        "maxOutputPixels": MAX_OUTPUT_PIXELS,
        "maxOutputSide": MAX_OUTPUT_SIDE,
    }


@router.post("/api/images/upscale")
def upscale_image(request: Request, body: ImageUpscaleRequest) -> dict[str, Any]:
    from backend_service.helpers.job_queue import HEAVY_JOBS  # noqa: PLC0415

    try:
        with HEAVY_JOBS.slot("image", "ui", _variant()["id"], run_id=body.runId):
            return _upscale_locked(request, body)
    except GenerationCancelled:
        request.app.state.chaosengine.add_log("images", "info", "Image upscale cancelled by user.")
        raise HTTPException(status_code=409, detail=localized_detail(request, "cancelled")) from None


def _source(body: ImageUpscaleRequest) -> tuple[Path, dict[str, Any]]:
    """The picture's real path and, for a saved one, its artifact."""
    from backend_service.app import _find_image_output  # noqa: PLC0415
    from backend_service.helpers.media_input import InputImageError, resolve_input_image  # noqa: PLC0415

    artifact: dict[str, Any] = {}
    raw = body.path or ""
    if body.artifactId:
        artifact = _find_image_output(body.artifactId) or {}
        raw = str(artifact.get("imagePath") or "")
        if not raw:
            raise HTTPException(status_code=404, detail=f"Image output '{body.artifactId}' not found.")
    try:
        return resolve_input_image(raw, max_bytes=MAX_SOURCE_BYTES), artifact
    except InputImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def memory_refusal(width: int, height: int, scale: int, available_gb: float, device: str | None) -> str | None:
    """Why an output this large cannot be held in the memory that is free, or None when it can."""
    base = BASE_MEMORY_GB if device == "cuda" else SHARED_BASE_MEMORY_GB
    need = base + MEMORY_GB_PER_OUTPUT_MEGAPIXEL * width * height * scale * scale / 1e6
    if available_gb >= need:
        return None
    if available_gb < base + 1:  # no picture would fit, so a smaller one is no advice
        return (f"Upscaling an image needs about {need:.0f} GB of free memory, and {available_gb:.1f} GB is free. "
                "Close other apps, then try again.")
    hint = "Try 2x, a smaller image" if scale > 2 else "Try a smaller image"
    return (
        f"This image is too large to upscale {scale}x with the memory that is free: the result is "
        f"{width * scale} x {height * scale} pixels and needs about {need:.0f} GB, and {available_gb:.1f} GB is free. "
        f"{hint}, or close other apps."
    )


def _upscale_locked(request: Request, body: ImageUpscaleRequest) -> dict[str, Any]:
    from backend_service.helpers.image_validation import _image_repo_runtime_ready  # noqa: PLC0415
    from backend_service.helpers.memory_gate import snapshot_memory_signals  # noqa: PLC0415
    from backend_service.helpers.run_failure import memory_failure  # noqa: PLC0415
    from backend_service.image_runtime import _release_gpu_speech  # noqa: PLC0415
    from backend_service.media_artifacts import PictureNotSaved, _save_image_artifact  # noqa: PLC0415
    from backend_service.music_runtime import free_idle_worker  # noqa: PLC0415
    from backend_service.routes.images import _unload_idle_video_runtime_for_image  # noqa: PLC0415
    from backend_service.sdcpp_upscale_runtime import UpscaleRefused, check_output_size, open_source  # noqa: PLC0415

    state = request.app.state.chaosengine
    variant = _variant()
    source, origin = _source(body)

    def refuse(status_code: int, message: str) -> HTTPException:
        state.add_log("images", "warning", f"Image upscale refused: {message}")
        return HTTPException(status_code=status_code, detail=localized_detail(request, message))

    upscaler = _upscaler()
    probe = upscaler.probe()
    if not probe.get("available"):
        raise refuse(409, str(probe.get("reason")))
    if not _image_repo_runtime_ready(UPSCALE_REPO):
        raise refuse(409, f"{variant['name']} is not downloaded yet. Download it first ({variant['sizeGb']} GB).")
    try:
        width, height = open_source(source).size
        check_output_size(width, height, body.scale)
    except UpscaleRefused as exc:
        raise refuse(400, str(exc)) from None

    # The same order as an image run: idle models give their memory back before it is measured.
    _unload_idle_video_runtime_for_image(request, "image upscale")
    free_idle_worker(state, "image upscale")
    state.image_runtime.unload()
    _release_gpu_speech()
    try:
        available_gb, _ = snapshot_memory_signals()
    except Exception as exc:  # noqa: BLE001 - a failed reading must not block the run
        state.add_log("images", "warning", f"Memory check skipped: {exc}")
    else:
        too_large = memory_refusal(width, height, body.scale, available_gb, probe.get("device"))
        if too_large:
            raise refuse(503, too_large)

    state.add_log("images", "info", f"Image upscale started: {width}x{height}, {body.scale}x")
    try:
        result = upscaler.upscale(source, body.scale, model_name=variant["name"])
    except GenerationCancelled:
        raise
    except UpscaleRefused as exc:
        raise refuse(400, str(exc)) from None
    except Exception as exc:
        state.add_log("images", "error", f"Image upscale failed: {type(exc).__name__}: {exc}")
        detail = "\n\n".join(part for part in (memory_failure(exc), f"The upscale failed: {exc}") if part)
        raise HTTPException(status_code=500, detail=localized_detail(request, detail)) from exc

    record = {
        "artifactId": f"img-{uuid.uuid4().hex[:12]}",
        "modelId": variant["id"],
        "modelName": variant["name"],
        # A saved picture keeps its prompt, so a search still finds the larger copy; a file goes by its name.
        "prompt": origin.get("prompt") or source.name,
        "width": result.width,
        "height": result.height,
        "steps": 1,
        "guidance": 1.0,
        "seed": origin.get("seed") or 0,
        "createdAt": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        "durationSeconds": result.duration_seconds,
        "timings": result.timings,
        "imageBytes": result.data,
        "imageMimeType": "image/png",
        "imageExtension": "png",
        "runtimeLabel": "stable-diffusion.cpp",
        "upscale": {
            "scale": body.scale,
            "sourceWidth": width,
            "sourceHeight": height,
            "sourceName": source.name,
            "sourceArtifactId": origin.get("artifactId") or None,
            "sourceModelName": origin.get("modelName") or None,
        },
        **{key: origin[key] for key in ("projectId", "projectName", "shotId") if origin.get(key)},
    }
    try:
        saved = _save_image_artifact(record)
    except PictureNotSaved as exc:
        raise refuse(507, str(exc)) from exc
    state.add_log("images", "info", f"Upscaled {source.name} to {result.width}x{result.height} in {result.duration_seconds}s.")
    state.add_activity("Image upscaled", f"{result.width}x{result.height}")
    return {"artifacts": [saved], "runtime": state.image_runtime.capabilities()}
