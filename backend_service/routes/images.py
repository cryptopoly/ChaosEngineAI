from __future__ import annotations

from pathlib import Path
from typing import Any

import anyio
from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response

from backend_service import licence_gate
from backend_service.i18n import localized_detail
from backend_service.models import (
    DeleteMediaDownloadRequest,
    DownloadModelRequest,
    ImageGenerationRequest,
    ImageRuntimePreloadRequest,
    ImageRuntimeUnloadRequest,
    RunCancelRequest,
)
from backend_service.helpers.fit import annotate_variants
from backend_service.helpers.images import (
    _image_model_payloads,
    _find_image_variant,
    _find_image_variant_by_repo,
    _image_variant_available_locally,
    _image_download_validation_error,
    _image_download_repo_ids,
    _latest_image_model_payloads,
)
from backend_service.helpers import image_preview
from backend_service.helpers.hf_cache_paths import _hf_repo_cache_dir
from backend_service.helpers.huggingface import _hf_repo_snapshot_dir
from backend_service.helpers.image_artifacts import _image_output_payload, missing_pictures
from backend_service.helpers.image_validation import (
    _nunchaku_download_validation_error,
    _nunchaku_generation_block,
    _nunchaku_variant_for_pack,
    _sdcpp_gguf_files,
    _transformer_weights_present,
)
from backend_service.app import (
    _generate_image_artifacts,
    _resolve_image_size,
    _load_image_outputs,
    _find_image_output,
    _delete_image_output,
)
from backend_service.progress import GenerationCancelled, IMAGE_PROGRESS, VIDEO_PROGRESS

router = APIRouter()


def _unload_idle_video_runtime_for_image(request: Request, action: str) -> None:
    """Free resident video diffusion weights before image work starts.

    Image and video pipelines live in separate managers, so loading an image
    model no longer implicitly releases a previously-loaded video model. That
    can leave tens of GB resident across Studio switches. If video generation
    is actively running, fail fast instead of blocking the image request behind
    a long render.
    """
    state = request.app.state.chaosengine
    if VIDEO_PROGRESS.snapshot().get("active"):
        raise HTTPException(
            status_code=409,
            detail=localized_detail(
                request,
                "A video generation is still running. Wait for it to finish or cancel it "
                "before loading an image model.",
            ),
        )
    try:
        runtime = state.video_runtime.capabilities()
    except Exception:
        return
    loaded_repo = str(runtime.get("loadedModelRepo") or "")
    if not loaded_repo:
        return
    try:
        state.video_runtime.unload()
    except Exception as exc:
        state.add_log(
            "images",
            "warning",
            f"Could not unload video model before {action}: {type(exc).__name__}: {exc}",
        )
        return
    state.add_log(
        "images",
        "info",
        f"Unloaded video model {loaded_repo} before {action} to free memory.",
    )
    state.add_activity(
        "Video model unloaded",
        f"Freed memory for {action}",
        detail_key=f"activityText.freedFor.{action.replace(' ', '-')}",
    )


@router.get("/api/images/catalog")
def image_catalog(request: Request) -> dict[str, Any]:
    state = request.app.state.chaosengine
    library = state._library()
    return {
        "families": _image_model_payloads(library),
        # Copies: the latest list is cached between requests.
        "latest": annotate_variants([dict(row) for row in _latest_image_model_payloads(library)], "image"),
        "territoryLimited": [m["key"] for m in licence_gate.status()["models"] if "image" in m.get("kinds", [])],
    }


def _require_territory(variant: dict[str, Any] | None = None, repo: str | None = None) -> None:
    """403 with the plain reason when a territory-limited row (D-76) is reached without the user's confirmation."""
    try:
        if variant is not None:
            licence_gate.require_variant(variant)
        else:
            licence_gate.require_repo(repo)
    except licence_gate.LicenceGateError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from None


@router.get("/api/images/runtime")
def image_runtime_status(request: Request) -> dict[str, Any]:
    state = request.app.state.chaosengine
    return {"runtime": state.image_runtime.capabilities()}


@router.get("/api/images/progress")
def image_generation_progress() -> dict[str, Any]:
    """Live progress snapshot for the in-flight image generation.

    Polled by the generation modal every ~500ms while the bar is visible.
    When ``active`` is false the UI falls back to its own client-side
    estimates rather than freezing the bar at 0%.
    """
    from backend_service.helpers.job_queue import HEAVY_JOBS

    return {"progress": {**IMAGE_PROGRESS.snapshot(), **HEAVY_JOBS.run_state("image")}}


@router.post("/api/images/cancel")
def cancel_image_generation(request: Request, body: RunCancelRequest | None = None) -> dict[str, Any]:
    """Signal the running image generation to abort at the next step, or with a ``runId`` only that run.

    Returns ``{"cancelled": true}`` when a run was in flight and received
    the signal, ``{"cancelled": false}`` when nothing was running (treated
    as success — the UI's intent ("make it stop") is already satisfied).
    The actual abort is cooperative: the pipeline's step-end callback
    reads ``IMAGE_PROGRESS.is_cancelled()`` and raises, typically within a
    second of this call returning.
    """
    from backend_service.helpers.job_queue import HEAVY_JOBS

    state = request.app.state.chaosengine
    signalled = HEAVY_JOBS.cancel_studio("image", IMAGE_PROGRESS.request_cancel, body.runId if body else None)
    if signalled:
        state.add_log("images", "info", "Cancel signal sent to running image generation.")
    return {"cancelled": signalled}


@router.post("/api/images/preload")
def preload_image_model(request: Request, body: ImageRuntimePreloadRequest) -> dict[str, Any]:
    state = request.app.state.chaosengine
    state.add_log("images", "info", f"Preload requested: modelId='{body.modelId}'")
    variant = _find_image_variant(body.modelId)
    if variant is None:
        state.add_log("images", "error", f"Preload failed: model '{body.modelId}' not found")
        raise HTTPException(
            status_code=404,
            detail=localized_detail(request, f"Unknown image model '{body.modelId}'."),
        )
    _require_territory(variant)
    library = state._library()
    if not _image_variant_available_locally(variant, library):
        validation_error = _image_download_validation_error(variant["repo"])
        detail = validation_error or f"{variant['name']} is not installed locally yet."
        raise HTTPException(status_code=409, detail=localized_detail(request, detail))
    _unload_idle_video_runtime_for_image(request, "image preload")
    if str(variant.get("engine") or "").lower() in {"mflux", "sdcpp"} or variant.get("nunchakuRepo"):
        # mflux and stable-diffusion.cpp start one process per image and free it afterwards;
        # there is no pipeline to preload, and sending these repos to diffusers answers 500.
        # A Nunchaku row has no bf16 transformer on disk; its pipeline loads with the first image.
        state.add_log("images", "info", f"{variant['name']} loads per image; nothing to preload.")
        return {"runtime": state.image_runtime.capabilities()}
    try:
        runtime = state.image_runtime.preload(variant["repo"])
    except RuntimeError as exc:
        state.add_log("images", "error", f"Failed to preload {variant['name']}: {exc}")
        raise HTTPException(
            status_code=400,
            detail=localized_detail(request, f"Failed to load {variant['name']}: {exc}"),
        ) from exc
    except Exception as exc:
        state.add_log("images", "error", f"Unexpected error preloading {variant['name']}: {type(exc).__name__}: {exc}")
        raise HTTPException(
            status_code=500,
            detail=localized_detail(request, f"Failed to load {variant['name']}: {type(exc).__name__}: {exc}"),
        ) from exc
    state.add_log("images", "info", f"Preloaded image model {variant['name']}.")
    state.add_activity("Image model loaded", variant["name"])
    return {"runtime": runtime}


@router.post("/api/images/unload")
def unload_image_model(request: Request, body: ImageRuntimeUnloadRequest | None = None) -> dict[str, Any]:
    state = request.app.state.chaosengine
    requested_repo: str | None = None
    requested_name: str | None = None
    if body and body.modelId:
        variant = _find_image_variant(body.modelId)
        if variant is None:
            raise HTTPException(
                status_code=404,
                detail=localized_detail(request, f"Unknown image model '{body.modelId}'."),
            )
        requested_repo = variant["repo"]
        requested_name = variant["name"]
    current_runtime = state.image_runtime.capabilities()
    current_repo = str(current_runtime.get("loadedModelRepo") or "") or None
    try:
        runtime = state.image_runtime.unload(requested_repo)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=400,
            detail=localized_detail(request, str(exc)),
        ) from exc
    unloaded_repo = requested_repo or current_repo
    if unloaded_repo and (requested_repo is None or requested_repo == current_repo):
        unloaded_variant = _find_image_variant_by_repo(unloaded_repo)
        unloaded_name = unloaded_variant["name"] if unloaded_variant else requested_name or unloaded_repo
        state.add_log("images", "info", f"Unloaded image model {unloaded_name}.")
        state.add_activity("Image model unloaded", unloaded_name)
    return {"runtime": runtime}


@router.get("/api/images/library")
def image_library(request: Request) -> dict[str, Any]:
    state = request.app.state.chaosengine
    library = state._library()
    installed_models: list[dict[str, Any]] = []
    for family in _image_model_payloads(library):
        for variant in family["variants"]:
            if variant.get("availableLocally"):
                installed_models.append(
                    {
                        **variant,
                        "familyName": family["name"],
                    }
                )
    return {"models": installed_models}


@router.post("/api/images/download")
def download_image_model(request: Request, body: DownloadModelRequest) -> dict[str, Any]:
    state = request.app.state.chaosengine
    _require_territory(repo=body.repo)
    from backend_service.catalog import IMAGE_MODEL_FAMILIES
    from backend_service.helpers.engine_presence import download_refused

    rows = [
        row for family in IMAGE_MODEL_FAMILIES for row in family["variants"]
        if body.repo == (row.get("nunchakuRepo") or row["repo"])
    ]
    refused = download_refused(rows)
    if refused:
        raise HTTPException(status_code=409, detail=refused)
    # A Nunchaku variant downloads under its pack repo; the base repo's text encoders and VAE come along.
    if _nunchaku_variant_for_pack(body.repo) is not None:
        return {
            "download": state.start_download(
                body.repo, validation_error_fn=_nunchaku_download_validation_error,
            )
        }
    # A repo with the file of more than one row (FLUX 3 Klein, 8-bit and 4-bit): the asked row's file alone.
    files = _sdcpp_gguf_files(body.repo)
    if len(files) > 1:
        asked = next((row["ggufFile"] for row in rows if row["id"] == body.modelId), files[0])
        return {"download": state.start_download(body.repo, model_file=asked)}
    return {"download": state.start_download(body.repo)}


@router.get("/api/images/download/status")
def image_download_status(request: Request) -> dict[str, Any]:
    state = request.app.state.chaosengine
    image_repos = _image_download_repo_ids()
    downloads = [
        item
        for item in state.download_status()
        if str(item.get("repo") or "") in image_repos
        or _nunchaku_variant_for_pack(str(item.get("repo") or "")) is not None
    ]
    return {"downloads": downloads}


@router.post("/api/images/download/cancel")
def cancel_image_download(request: Request, body: DownloadModelRequest) -> dict[str, Any]:
    state = request.app.state.chaosengine
    return {"download": state.cancel_download(body.repo)}


@router.post("/api/images/download/delete")
def delete_image_download(request: Request, body: DeleteMediaDownloadRequest) -> dict[str, Any]:
    from backend_service.catalog import IMAGE_MODEL_FAMILIES

    state = request.app.state.chaosengine
    # A repo with the file of more than one row: the named row's file alone. The repo by its name alone is all of it.
    if body.modelId and len(_sdcpp_gguf_files(body.repo)) > 1:
        file = next((row["ggufFile"] for family in IMAGE_MODEL_FAMILIES for row in family["variants"]
                     if row["id"] == body.modelId and row["repo"] == body.repo), None)
        if file is None:
            raise HTTPException(status_code=404, detail=localized_detail(request, f"Unknown image model '{body.modelId}'."))
        return {"result": state.delete_model_file(body.repo, file, keep_complete=body.downloadOnly)}
    result = state.delete_download(body.repo, keep_complete=body.downloadOnly)
    # Deleting a Nunchaku variant also removes the base-repo parts it brought, unless the base repo
    # holds its own transformer weights (an installed standard row) or is downloading for one. A pack that stays needs them.
    variant = _nunchaku_variant_for_pack(body.repo)
    if variant is not None and not _hf_repo_cache_dir(body.repo).is_dir():
        base_repo = str(variant["repo"])
        base_dir = _hf_repo_snapshot_dir(base_repo)
        base_busy = state._downloads.get(base_repo, {}).get("state") == "downloading"
        if base_dir is not None and not base_busy and not _transformer_weights_present(Path(base_dir)):
            state.delete_download(base_repo)
    return {"result": result}


@router.post("/api/images/generate")
def generate_image(request: Request, body: ImageGenerationRequest) -> dict[str, Any]:
    from backend_service.helpers.job_queue import HEAVY_JOBS

    try:
        with HEAVY_JOBS.slot("image", "ui", body.modelId, run_id=body.runId):
            return _generate_image_locked(request, body)
    except GenerationCancelled:
        raise HTTPException(status_code=409, detail=localized_detail(request, "cancelled")) from None


def _whole_need(variant: dict[str, Any], body: ImageGenerationRequest) -> float | None:
    """The picture's whole peak at the size it renders, as if its model were not loaded yet: the figure the project
    estimate prices (``render_need.image_need_gb``), which decides whether the chat model steps aside for it."""
    from backend_service.helpers.render_need import image_need_gb

    try:
        width, height, _ = _resolve_image_size(body, variant)
        return image_need_gb(variant, width, height)
    except Exception:  # noqa: BLE001 - the gate alone decides then
        return None


def _checked_reference_images(body: ImageGenerationRequest, variant: dict[str, Any]) -> ImageGenerationRequest:
    """Resolve reference image paths; 400 with a readable message when the model or a file is wrong."""
    if not body.referenceImagePaths:
        return body
    from backend_service.helpers.media_input import InputImageError, checked_reference_images

    try:
        paths = checked_reference_images(body.referenceImagePaths, variant)
    except InputImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return body.model_copy(update={"referenceImagePaths": paths})


def _no_room_message(body: ImageGenerationRequest) -> str | None:
    """That no folder a picture can go to has room for the batch, or None. Asked before the run, which would be lost.

    Three bytes a pixel is more than any PNG of it takes; a disk whose free space cannot be read counts as having room.
    """
    from backend_service import app
    from backend_service.helpers.image_artifacts import free_bytes
    from backend_service.helpers.run_failure import no_room

    chosen = app._current_image_outputs_dir()
    need = max(1, body.batchSize) * (body.width * body.height * 3 + 1_000_000)
    for folder in dict.fromkeys((chosen, app.IMAGE_OUTPUTS_DIR)):
        free = free_bytes(folder)
        if free is None or free >= need:
            return None
    return no_room(chosen)


def _generate_image_locked(request: Request, body: ImageGenerationRequest) -> dict[str, Any]:
    import traceback as _tb
    state = request.app.state.chaosengine
    state.add_log("images", "info", f"Image generation requested: modelId='{body.modelId}', {body.width}x{body.height}, {body.steps} steps")
    variant = _find_image_variant(body.modelId)
    if variant is None:
        state.add_log("images", "error", f"Image model not found in catalog or tracked seeds: '{body.modelId}'")
        raise HTTPException(
            status_code=404,
            detail=localized_detail(
                request,
                f"Unknown image model '{body.modelId}'. The model isn't in the curated catalog or tracked seeds.",
            ),
        )
    state.add_log("images", "info", f"Resolved variant: {variant.get('name')} (repo={variant.get('repo')})")
    _require_territory(variant)
    body = _checked_reference_images(body, variant)
    # A Nunchaku row whose pack or base parts are not on disk refuses here, not with a placeholder picture.
    nunchaku_block = _nunchaku_generation_block(
        variant, state._downloads.get(str(variant.get("nunchakuRepo") or ""), {}).get("state"),
    )
    if nunchaku_block:
        state.add_log("images", "warning", nunchaku_block)
        raise HTTPException(status_code=409, detail=localized_detail(request, nunchaku_block))
    full = _no_room_message(body)
    if full:
        state.add_log("images", "warning", full)
        raise HTTPException(status_code=507, detail=localized_detail(request, full))
    # Free an idle video model first, so the memory it held counts as free
    # in the gate below.
    _unload_idle_video_runtime_for_image(request, "image generation")
    from backend_service.music_runtime import free_idle_worker

    free_idle_worker(state, "image generation")
    # Phase 2.0.5-H: pre-flight memory gate. Refuse before invoking the
    # diffusion pipeline if the host is already memory-starved — image
    # gen on a swap-thrashing laptop typically takes minutes to recover
    # and can wedge the desktop entirely. A model that is not resident yet
    # must also fit in free memory. Gate failure (psutil error) never
    # blocks legitimate work; logged + skipped.
    def memory_refusal(credit_gb: float = 0.0, run_anyway: bool = False) -> tuple[dict[str, Any] | None, float, float]:
        """The gate now, or with ``credit_gb`` more counted as free (what the chat model would give back)."""
        from backend_service.helpers.memory_gate import (
            adjust_for_resident,
            credited,
            cuda_free_vram_gb,
            gate_image_generation,
            model_memory_gb,
            snapshot_memory_signals,
            total_memory_gb,
        )
        from backend_service.helpers.render_need import image_terms
        from backend_service.helpers.resident_pipeline import loaded_picture, picture_key

        available_gb, pressure_percent = credited(*snapshot_memory_signals(), credit_gb)
        # Another resident pipeline is unloaded before the swap, so its memory counts as free.
        loaded, loaded_variant, worker_gb = loaded_picture(state.image_runtime)
        requested = picture_key(variant, body)
        adjusted = adjust_for_resident(
            available_gb,
            pressure_percent,
            loaded=loaded,
            requested=requested,
            loaded_estimate_gb=model_memory_gb(loaded_variant) if loaded_variant else None,
            vram_free_gb=cuda_free_vram_gb(fresh=True),
            rss_gb=worker_gb if loaded != requested else None,
        )
        available_gb = adjusted["available_gb"]
        pressure_percent = adjusted["pressure_percent"]
        # The size that will actually render (draft mode, minimum edge, per-model limits),
        # so the gate judges that and not what was typed.
        render_width, render_height, _ = _resolve_image_size(body, variant)
        refused = gate_image_generation(
            available_gb,
            pressure_percent,
            **image_terms(variant, render_width, render_height, resident=adjusted["reuse"]),
            size_available_gb=adjusted["size_available_gb"],
            reuse_resident=adjusted["reuse"],
            total_gb=total_memory_gb(),
            run_anyway=run_anyway,
        )
        return refused, available_gb, pressure_percent

    refusal = None
    available_gb = pressure_percent = 0.0
    try:
        refusal, available_gb, pressure_percent = memory_refusal(run_anyway=body.runAnyway)
    except Exception as gate_exc:
        state.add_log("images", "warning", f"Memory gate skipped: {gate_exc}")
    # B1462: a project's or an agent's render gets the memory the chat model holds, unless both fit comfortably. A yes
    # to a run that is short of memory does not change that, so the chat model still steps aside for it.
    from backend_service.helpers.chat_room import make_room

    if make_room(state, lambda credit: memory_refusal(credit)[0], need_gb=_whole_need(variant, body)):
        refusal, available_gb, pressure_percent = memory_refusal(run_anyway=body.runAnyway)
    if refusal is not None:
        state.add_log(
            "images", "warning",
            f"Memory gate refused image gen: {refusal['code']} "
            f"(avail={available_gb:.1f} GB, pressure={pressure_percent:.0f}%).",
        )
        raise HTTPException(status_code=503, detail={**localized_detail(request, refusal["message"]), "say": refusal["say"]})
    from backend_service.helpers.job_queue import HEAVY_JOBS
    from backend_service.image_runtime import CpuLoadRefused, ImageRuntimeUnavailableError
    from backend_service.media_artifacts import PictureNotSaved

    try:
        if HEAVY_JOBS.stop_wanted("image"):  # Cancel came while memory was being freed: load nothing
            raise GenerationCancelled("cancelled")
        artifacts, runtime = _generate_image_artifacts(body, variant, state.image_runtime)
    except GenerationCancelled:
        stalled = IMAGE_PROGRESS.stall_message()
        if stalled:
            # The step watchdog ended the run, not the user: say why, as an error.
            state.add_log("images", "error", f"Image generation for {variant.get('name')} stopped by the step watchdog: {stalled}")
            raise HTTPException(status_code=504, detail=stalled) from None
        # User hit Cancel on the modal. 409 (Conflict) carries a clearer
        # semantics than 500 ("something broke") for the frontend to tell
        # "we stopped because you asked us to" apart from an actual crash,
        # and 499 is a non-standard nginx extension the Python stdlib
        # HTTPException doesn't recognise.
        state.add_log("images", "info", f"Image generation cancelled for {variant.get('name')} by user.")
        raise HTTPException(
            status_code=409,
            detail=localized_detail(request, "cancelled"),
        ) from None
    except ImageRuntimeUnavailableError as exc:
        # No real runtime for this model: say what to install or download, and save nothing (D0166).
        state.add_log("images", "warning", f"Image generation refused for {variant.get('name')}: {exc}")
        raise HTTPException(status_code=409, detail=localized_detail(request, str(exc))) from None
    except PictureNotSaved as exc:
        state.add_log("images", "error", f"{exc} ({exc.__cause__})")
        raise HTTPException(status_code=507, detail=localized_detail(request, str(exc))) from exc
    except CpuLoadRefused as exc:
        state.add_log("images", "warning", f"Image generation refused for {variant.get('name')}: {exc}")
        raise HTTPException(
            status_code=503,
            detail={**localized_detail(request, str(exc)), "say": {**exc.say, "name": variant.get("name")}},
        ) from None
    except Exception as exc:
        from backend_service.helpers.video_runtime_diagnostics import (
            diagnose_diffusers_lazy_import_error,
        )
        tb_str = _tb.format_exc()
        state.add_log("images", "error", f"Image generation FAILED for {variant.get('name')}: {type(exc).__name__}: {exc}")
        state.add_log("images", "error", f"Traceback:\n{tb_str[-2000:]}")
        # Diffusers' lazy-import wrapper hides the real cause when
        # transformers / torchao / torch versions don't agree -- same
        # T5EncoderModel symptom that bites video generation. Run the
        # diagnostic so the user sees the actual missing/broken module
        # instead of "Could not import module 'T5EncoderModel'".
        from backend_service.helpers.hf_errors import missing_model_files_message
        from backend_service.helpers.run_failure import memory_failure

        friendly = (
            missing_model_files_message(exc, str(variant.get("name")), "Images > Models")
            or diagnose_diffusers_lazy_import_error(str(exc))
        )
        detail = friendly or f"Image generation failed for {variant.get('name')}: {type(exc).__name__}: {exc}"
        no_memory = None if friendly else memory_failure(exc)
        if no_memory:
            detail = f"{no_memory}\n\n{detail}"
        raise HTTPException(
            status_code=500,
            detail=localized_detail(request, detail),
        ) from exc
    state.add_log(
        "images",
        "info",
        f"Generated {len(artifacts)} image(s) with {variant['name']} via {runtime.get('activeEngine', 'unknown')}.",
    )
    if 0 < len(artifacts) < body.batchSize and artifacts[0].get("runtimeNote"):
        state.add_log("images", "warning", str(artifacts[0]["runtimeNote"]))
    made = artifacts[0] if artifacts else {}  # the size the runtime made, which may differ from the request
    state.add_activity(
        "Image generated",
        f"{variant['name']} \u00b7 {made.get('width') or body.width}x{made.get('height') or body.height}",
    )
    return {"artifacts": artifacts, "runtime": runtime}


@router.get("/api/images/outputs")
def image_outputs() -> dict[str, Any]:
    return {"outputs": _load_image_outputs()}


@router.get("/api/images/outputs/{artifact_id}")
def image_output_detail(request: Request, artifact_id: str) -> dict[str, Any]:
    output = _find_image_output(artifact_id)
    if output is None:
        raise HTTPException(
            status_code=404,
            detail=localized_detail(request, f"Image output '{artifact_id}' not found."),
        )
    return {"artifact": output, "missingPictures": missing_pictures(*(output["referenceImagePaths"] or []))}


# A drawing (.svg) is a document of its own when opened by itself: it may load and run nothing.
_PICTURE_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; sandbox",
}


def _saved_picture(request: Request, artifact_id: str) -> tuple[dict[str, Any], Path, Path | None]:
    """A saved picture's stored metadata, the outputs folder and its file (None when it is gone or outside it)."""
    from backend_service import app

    # The app's own folder too: a picture goes there when the chosen one is full (``media_artifacts``).
    for outputs_dir in dict.fromkeys((app._current_image_outputs_dir(), app.IMAGE_OUTPUTS_DIR)):
        payload = _image_output_payload(artifact_id, outputs_dir)
        if payload is not None:
            return payload, outputs_dir, image_preview.picture_file(payload, outputs_dir)
    raise HTTPException(
        status_code=404,
        detail=localized_detail(request, f"Image output '{artifact_id}' not found."),
    )


def _no_picture(payload: dict[str, Any], artifact_id: str) -> HTTPException:
    if payload["imagePath"] and not Path(payload["imagePath"]).exists():
        return HTTPException(status_code=410, detail=f"The picture file of '{artifact_id}' is missing from disk.")
    return HTTPException(status_code=404, detail=f"The outputs folder has no picture file for '{artifact_id}'.")


# A fast scroll asks for hundreds of pictures. A few are made at a time, off the threads that answer everything else.
_PREVIEWS_AT_ONCE = anyio.CapacityLimiter(4)


@router.get("/api/images/outputs/{artifact_id}/preview")
async def image_output_preview(request: Request, artifact_id: str, size: int = image_preview.PREVIEW_SIZES[0]) -> Response:
    """The picture for the screen (``previewUrl``): at most ``size`` pixels a side, 640 for a card or 2048 for the
    large view. A picture that fits is sent as it is. 410 when its file was deleted: nothing is drawn in its place."""
    if size not in image_preview.PREVIEW_SIZES:
        raise HTTPException(status_code=400, detail=f"size is one of {', '.join(map(str, image_preview.PREVIEW_SIZES))}.")
    async with _PREVIEWS_AT_ONCE:
        return await run_in_threadpool(_preview_answer, request, artifact_id, size)


def _preview_answer(request: Request, artifact_id: str, size: int) -> Response:
    payload, outputs_dir, real = _saved_picture(request, artifact_id)
    if real is None:
        held = image_preview.stored_picture(payload)
        if held is None:
            raise _no_picture(payload, artifact_id)
        data, kind = held
        return Response(data, media_type=kind, headers={**_PICTURE_HEADERS, "Cache-Control": "no-store"})
    shown = image_preview.preview(real, outputs_dir, size)
    if shown is None:
        raise HTTPException(status_code=404, detail=f"The picture file of '{artifact_id}' cannot be read.")
    body, kind = shown
    headers = {**_PICTURE_HEADERS, "Cache-Control": "private, max-age=86400"}
    if isinstance(body, Path):
        return FileResponse(body, media_type=kind, headers=headers)
    return Response(body, media_type=kind, headers=headers)


@router.get("/api/images/outputs/{artifact_id}/file")
def image_output_file(request: Request, artifact_id: str) -> FileResponse:
    """The saved picture itself, whole. 410 when the file was deleted, 404 when it is not in the outputs folder."""
    payload, _, real = _saved_picture(request, artifact_id)
    if real is None:
        raise _no_picture(payload, artifact_id)
    return FileResponse(
        real, media_type=image_preview.PICTURE_TYPES[real.suffix.lower()], filename=real.name, headers=_PICTURE_HEADERS,
    )


@router.delete("/api/images/outputs/{artifact_id}")
def delete_image_output_endpoint(request: Request, artifact_id: str) -> dict[str, Any]:
    from backend_service import app
    from backend_service.helpers.image_artifacts import _delete_image_output as delete_in

    state = request.app.state.chaosengine
    try:
        deleted = _delete_image_output(artifact_id) or delete_in(artifact_id, app.IMAGE_OUTPUTS_DIR)
    except OSError as exc:
        message = (f"This picture could not be deleted ({exc.strerror or exc}). Close other programs that show it, and check "
                   "that its folder may be changed, then try again.")
        state.add_log("images", "warning", f"Deleting {artifact_id} failed: {exc}")
        raise HTTPException(status_code=409, detail=localized_detail(request, message)) from exc
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=localized_detail(request, f"Image output '{artifact_id}' not found."),
        )
    state.add_log("images", "info", f"Deleted image output {artifact_id}.")
    return {"deleted": artifact_id}
