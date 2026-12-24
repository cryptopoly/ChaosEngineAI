from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from backend_service.i18n import localized_detail
from backend_service.models import (
    LoadModelRequest,
    ConvertModelRequest,
    RevealPathRequest,
    DeleteModelRequest,
    DeleteDownloadRequest,
    DownloadModelRequest,
)
from backend_service.helpers.discovery import (
    _list_weight_files,
)
from backend_service.helpers.hf_cache_paths import publish_model_directories
from backend_service.helpers.huggingface import (
    _search_huggingface_hub,
    _hub_repo_files,
    _find_quantized_variants,
    _hf_token_value,
)
from backend_service.helpers.hf_resolve import resolve_hf_model

router = APIRouter()

_DISCOVER_SEARCH_PUNCT_RE = re.compile(r"[^a-z0-9]+")
_DISCOVER_SEARCH_ALPHA_NUM_RE = re.compile(r"([a-z])(\d)|(\d)([a-z])")


def _normalize_discover_search_text(value: str) -> str:
    lowered = str(value or "").strip().lower()
    if not lowered:
        return ""
    normalized = _DISCOVER_SEARCH_ALPHA_NUM_RE.sub(
        lambda match: f"{match.group(1) or match.group(3)} {match.group(2) or match.group(4)}",
        lowered,
    )
    normalized = _DISCOVER_SEARCH_PUNCT_RE.sub(" ", normalized)
    return " ".join(normalized.split())


def _discover_search_tokens(query: str) -> list[str]:
    normalized = _normalize_discover_search_text(query)
    return normalized.split() if normalized else []


def _family_discover_search_haystack(family: dict[str, Any]) -> str:
    fragments: list[str] = [
        str(family.get("name") or ""),
        str(family.get("provider") or ""),
        str(family.get("headline") or ""),
        str(family.get("summary") or ""),
        str(family.get("description") or ""),
        *(str(capability or "") for capability in family.get("capabilities") or []),
        *(str(line or "") for line in family.get("readme") or []),
    ]
    for variant in family.get("variants") or []:
        fragments.extend(
            [
                str(variant.get("name") or ""),
                str(variant.get("repo") or ""),
                str(variant.get("format") or ""),
                str(variant.get("quantization") or ""),
                str(variant.get("note") or ""),
                str(variant.get("contextWindow") or ""),
                *(str(capability or "") for capability in variant.get("capabilities") or []),
            ]
        )
    return _normalize_discover_search_text(" ".join(fragment for fragment in fragments if fragment))


def _family_matches_discover_query(family: dict[str, Any], query: str) -> bool:
    tokens = _discover_search_tokens(query)
    if not tokens:
        return True
    haystack_tokens = set(_discover_search_tokens(_family_discover_search_haystack(family)))
    return all(token in haystack_tokens for token in tokens)


@router.get("/api/models/search")
def search_models(request: Request, query: str = Query("", alias="q", min_length=0, max_length=120)) -> dict[str, Any]:
    state = request.app.state.chaosengine
    from backend_service.helpers.discovery import _model_family_payloads
    from backend_service.helpers.model_family_payload import measured_speed_lookup

    system_stats = state._system_snapshot()
    library = state._library()
    catalog = _model_family_payloads(system_stats, library, measured_speed_for=measured_speed_lookup(state))
    search_query = query.strip()
    if not search_query:
        results = catalog
    else:
        results = [
            family
            for family in catalog
            if _family_matches_discover_query(family, search_query)
        ]

    # Also search HuggingFace Hub when there's a query
    hub_results: list[dict[str, Any]] = []
    if search_query and len(search_query) >= 2:
        hub_results = _search_huggingface_hub(search_query.lower(), library)

    return {"query": query, "results": results, "hubResults": hub_results}


@router.get("/api/busy-advice")
def busy_advice_route(
    request: Request,
    footprintGb: float | None = Query(default=None, ge=0, le=4096),
    replacesChat: bool = Query(default=False),
) -> dict[str, Any]:
    """Is the machine busy, and would a model of this size fit beside the running job? Advice only.
    ``replacesChat``: the model is a chat model whose load unloads the chat models loaded now, so their
    memory is not counted as in use."""
    from backend_service.helpers.busy_advice import current_advice

    reclaim = _reclaimable_chat_ram_gb(request) if replacesChat else 0.0
    return {"advice": current_advice(footprintGb, reclaim)}


@router.get("/api/running-work")
def running_work_route(request: Request) -> dict[str, Any]:
    """The replies, jobs, downloads and installs running now, for the question before a restart (SC-11)."""
    from backend_service.helpers.running_work import running_work

    return running_work(request.app.state.chaosengine)


def _reclaimable_chat_ram_gb(request: Request) -> float:
    try:
        return request.app.state.chaosengine.runtime.reclaimable_ram_bytes() / 1024 ** 3
    except Exception:  # noqa: BLE001 - advice only
        return 0.0


@router.post("/api/models/load")
def load_model(request: Request, body: LoadModelRequest) -> dict[str, Any]:
    from backend_service.state.lifecycle import ModelNotDownloaded

    state = request.app.state.chaosengine
    try:
        from backend_service.helpers.busy_advice import current_advice

        entry = state._find_library_entry(body.path, body.modelRef)
        if entry is None and body.modelRef and not (body.path or "").strip():
            # AA-18: copied into a model folder since the last scan? One look, before it is called not downloaded.
            state._library(force=True)
            entry = state._find_library_entry(body.path, body.modelRef)
        size = entry.get("sizeGb") if isinstance(entry, dict) else None
        advice = current_advice(float(size) if isinstance(size, (int, float)) else None, _reclaimable_chat_ram_gb(request))
        runtime = state.load_model(body)
        return {"runtime": runtime, "advice": advice}
    except HTTPException:
        raise
    except ModelNotDownloaded as exc:
        raise HTTPException(status_code=409, detail=localized_detail(request, str(exc))) from exc
    except Exception as exc:
        detail = str(exc) or "Unknown error during model loading."
        state.add_log("runtime", "error", f"Load failed for {body.modelRef}: {detail}")
        raise HTTPException(status_code=500, detail=localized_detail(request, detail)) from exc


@router.post("/api/models/load/cancel")
def cancel_model_load(request: Request) -> dict[str, Any]:
    """Stop the model load in flight; its own request then answers "Model load cancelled." It never waits for the load."""
    return {"cancelled": request.app.state.chaosengine.runtime.cancel_load()}


@router.post("/api/models/unload")
async def unload_model(request: Request) -> dict[str, Any]:
    state = request.app.state.chaosengine
    ref: str | None = None
    try:
        body = await request.body()
        if body:
            payload = json.loads(body)
            if isinstance(payload, dict):
                ref = payload.get("ref")
    except Exception:
        ref = None
    # Off the event loop: it waits for a load in progress and for the engine's process to end, which froze every
    # request (health, cancel buttons) meanwhile.
    runtime = await run_in_threadpool(state.unload_model, ref=ref)
    return {"runtime": runtime}


@router.post("/api/models/processes/stop")
def stop_model_process(request: Request, body: dict[str, Any]) -> dict[str, Any]:
    """Stop one leftover model process (not the loaded model's)."""
    pid = body.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool):
        raise HTTPException(status_code=400, detail="pid must be an integer.")
    state = request.app.state.chaosengine
    try:
        result = state.runtime.stop_process(pid)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    state.add_log("runtime", "info", f"Stopped model process {pid} ({result['action']}).")
    return result


@router.post("/api/models/processes/stop-idle")
def stop_idle_model_processes(request: Request) -> dict[str, Any]:
    """Evict parked warm models and stop model processes nothing is using."""
    state = request.app.state.chaosengine
    result = state.runtime.stop_idle()
    state.add_log("runtime", "info", f"Stopped idle model processes: {result}.")
    return result


@router.post("/api/models/convert")
def convert_model(request: Request, body: ConvertModelRequest) -> dict[str, Any]:
    state = request.app.state.chaosengine
    try:
        return state.convert_model(body)
    except RuntimeError as exc:
        detail = str(exc)
        state.add_log("conversion", "error", f"Conversion failed: {detail}")
        raise HTTPException(status_code=400, detail=localized_detail(request, detail)) from exc


@router.get("/api/models/convert/progress")
def conversion_progress(request: Request) -> dict[str, Any]:
    """What the running conversion is doing: its phase, files downloaded of total, bytes written so far.

    Read from the converter's own output and the output folder. ``totalSteps`` is 0 for a phase
    that cannot be counted; ``detail.expectedBytes`` is an estimate and is labelled as one in the UI.
    ``job`` is what the last conversion was asked to do. It runs as long as it has neither a result nor an error.
    """
    from backend_service.progress import CONVERSION_PROGRESS

    job = request.app.state.chaosengine.conversion_job
    if job and job["error"]:
        job = {**job, "error": localized_detail(request, job["error"])["localized"]}
    return {"progress": CONVERSION_PROGRESS.snapshot(), "job": job}


@router.post("/api/models/convert/cancel")
def cancel_conversion(request: Request) -> dict[str, Any]:
    """Stop the conversion that is running. The waiting convert request then answers 400 "Conversion cancelled"."""
    return {"cancelled": bool(request.app.state.chaosengine.runtime.cancel_conversion())}


@router.post("/api/models/reveal")
def reveal_model_path(request: Request, body: RevealPathRequest) -> dict[str, Any]:
    state = request.app.state.chaosengine
    return state.reveal_model_path(body.path)


# What the Open button may hand to the system's default app: pictures, clips, sound and subtitles only,
# never a script or an app bundle, and only from the folders the app writes to.
_OPENABLE_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".mov", ".m4v", ".webm",
    ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".srt",
}


def _openable_roots(state: Any) -> list[Path]:
    settings = state.settings
    raw = [settings.get("dataDirectory"), settings.get("imageOutputsDirectory"), settings.get("videoOutputsDirectory"),
           "~/.chaosengine"]
    roots: list[Path] = []
    for value in raw:
        if not value:
            continue
        try:
            roots.append(Path(os.path.expanduser(str(value))).resolve())
        except (OSError, RuntimeError):
            continue
    return roots


@router.post("/api/files/open")
def open_media_file(request: Request, body: RevealPathRequest) -> dict[str, Any]:
    """Open a picture, clip or sound the app made in the system's default app (the studios' Open button)."""
    from backend_service.routes.html_challenges._helpers import _open_default_app

    state = request.app.state.chaosengine
    try:
        target = Path(body.path).expanduser().resolve(strict=True)
    except (OSError, RuntimeError):
        raise HTTPException(status_code=404, detail="That file no longer exists.")
    if not target.is_file() or target.suffix.lower() not in _OPENABLE_SUFFIXES:
        raise HTTPException(status_code=400, detail="Only pictures, clips, sound and subtitle files can be opened here.")
    if not any(root == target or root in target.parents for root in _openable_roots(state)):
        raise HTTPException(status_code=400, detail="That file is outside the folders the app writes to.")
    try:
        _open_default_app(target)
    except Exception as exc:  # noqa: BLE001 - the system has no app for it, or the launch failed
        raise HTTPException(status_code=500, detail=f"Could not open the file: {exc}") from exc
    return {"opened": str(target)}


@router.post("/api/models/delete")
def delete_model_path(request: Request, body: DeleteModelRequest) -> dict[str, Any]:
    state = request.app.state.chaosengine
    return state.delete_model_path(body.path)


@router.get("/api/models/list-weights")
def list_weights(path: str) -> dict[str, Any]:
    return _list_weight_files(path)


@router.get("/api/models/quantized-variants")
def quantized_variants(
    repo: str = Query(..., min_length=3, max_length=256),
) -> dict[str, Any]:
    """List community-quantized mirrors (GGUF, NF4) of a base HF repo.

    Used by the image and video Models pages to surface quantized
    alternatives for a selected base model on demand, without
    pre-baking every city96/QuantStack mirror into the catalog.
    """
    return {"repo": repo, "variants": _find_quantized_variants(repo)}


@router.post("/api/models/download")
def download_model(request: Request, body: DownloadModelRequest) -> dict[str, Any]:
    state = request.app.state.chaosengine
    from backend_service.voice_runtime import stt_repo_allow_patterns  # noqa: PLC0415

    # A GPU dictation row fetches only the files it loads (the Parakeet repo also holds a 2.5 GB .nemo and a GGUF).
    # ``file`` picks one quant of a GGUF repo; it is checked against the repo's own file list.
    picked = {"model_file": body.file} if body.file else {}
    return {"download": state.start_download(body.repo, allow_patterns=stt_repo_allow_patterns(body.repo), **picked)}


@router.post("/api/models/rescan")
def rescan_library(request: Request) -> dict[str, Any]:
    """Look through the model folders again (SC-9). Answers at once; the workspace's ``libraryStatus`` says when the
    scan has ended. ``started`` is false when a scan was running already, which is then the one to wait for."""
    state = request.app.state.chaosengine
    started = state.rescan_library()
    return {"libraryStatus": "ready" if state._library_scan_done.is_set() else "scanning", "started": started}


@router.get("/api/models/download/status")
def download_status(request: Request) -> dict[str, Any]:
    state = request.app.state.chaosengine
    return {"downloads": state.download_status()}


@router.post("/api/models/download/cancel")
def cancel_download(request: Request, body: DownloadModelRequest) -> dict[str, Any]:
    state = request.app.state.chaosengine
    return {"download": state.cancel_download(body.repo)}


@router.post("/api/models/download/delete")
def delete_download(request: Request, body: DeleteDownloadRequest) -> dict[str, Any]:
    """Downloads only: the chat page deletes a complete model by its path (``/api/models/delete``)."""
    state = request.app.state.chaosengine
    return {"result": state.delete_download(body.repo, body.path, keep_complete=True)}


@router.get("/api/models/hub-files")
def hub_files(request: Request, repo: str = Query(min_length=3, max_length=200)) -> dict[str, Any]:
    if "/" not in repo:
        raise HTTPException(
            status_code=400,
            detail=localized_detail(request, "Repo must be in `owner/name` format."),
        )
    try:
        return _hub_repo_files(repo)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=400,
            detail=localized_detail(request, str(exc)),
        ) from exc


class ResolveHfRequest(BaseModel):
    repo: str
    file: str | None = None


def _fetch_hf_config(repo: str) -> dict[str, Any] | None:
    """Best-effort read of a repo's ``config.json`` (tiny). None on any failure."""
    import urllib.error
    import urllib.parse
    import urllib.request

    encoded = urllib.parse.quote(repo, safe="/")
    url = f"https://huggingface.co/{encoded}/resolve/main/config.json"
    req = urllib.request.Request(url, headers={"User-Agent": "ChaosEngineAI/0.2.0"})
    token = _hf_token_value()
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode())
    except (urllib.error.URLError, OSError, json.JSONDecodeError, ValueError):
        return None


@router.post("/api/models/resolve-hf")
def resolve_hf(request: Request, body: ResolveHfRequest) -> dict[str, Any]:
    """Resolve an arbitrary HF repo into a loadable descriptor (#5).

    Reads the repo's file list + ``config.json`` to classify backend,
    pick a GGUF file, and infer context + capabilities — so off-catalog
    models run without fuzzy-matching to the wrong catalog row. The
    caller loads with ``canonicalRepo=<repo>`` to keep that contract.
    """
    repo = (body.repo or "").strip()
    # Accept a pasted URL as well as a bare ``owner/name``.
    if repo.startswith("http://") or repo.startswith("https://"):
        parts = [p for p in repo.split("huggingface.co/", 1)[-1].split("/") if p]
        repo = "/".join(parts[:2]) if len(parts) >= 2 else repo
    if "/" not in repo:
        raise HTTPException(
            status_code=400,
            detail=localized_detail(request, "Repo must be in `owner/name` format."),
        )
    try:
        files_payload = _hub_repo_files(repo)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=localized_detail(request, str(exc))) from exc

    files = files_payload.get("files") or files_payload.get("allFiles") or []
    config = _fetch_hf_config(repo)
    descriptor = resolve_hf_model(repo, files=files, config=config, requested_file=body.file)
    descriptor["totalSizeGb"] = round(descriptor["sizeBytes"] / 1e9, 2)
    return {"resolved": descriptor}


# ---------------------------------------------------------------------------
# Import models other local-AI apps already store on disk, by reference (#4)
# ---------------------------------------------------------------------------


class ImportModelRequest(BaseModel):
    source: str  # wire id of the store layout: "ollama" (blob store) | "lmstudio" (folder tree)
    path: str
    name: str
    repo: str | None = None


@router.get("/api/models/import/scan")
def import_scan() -> dict[str, Any]:
    """Discover importable models in the blob store and the nested folder tree."""
    from backend_service.helpers.model_import import scan_importable

    return scan_importable()


class ShareLmStudioRequest(BaseModel):
    path: str
    repo: str | None = None
    lmstudioDir: str | None = None


@router.post("/api/models/share-lmstudio")
def share_model_with_lmstudio(request: Request, body: ShareLmStudioRequest) -> dict[str, Any]:
    """Make a GGUF visible in the shared models folder by linking it there (no copy)."""
    from pathlib import Path

    from backend_service.helpers.model_import import default_lmstudio_dirs, share_with_lmstudio

    if body.lmstudioDir and body.lmstudioDir.strip():
        raw = body.lmstudioDir.strip()
        if not (raw.startswith("~") or Path(raw).expanduser().is_absolute()):
            raise HTTPException(status_code=400, detail=localized_detail(request, "The shared models folder must be an absolute path."))
        target = Path(raw).expanduser()
    else:
        saved = str(request.app.state.chaosengine.settings.get("lmstudioDir") or "").strip()
        existing = [Path(saved).expanduser()] if saved else [d for d in default_lmstudio_dirs() if d.is_dir()]
        if not existing:
            raise HTTPException(
                status_code=400,
                detail=localized_detail(
                    request,
                    "The shared models folder is not set. Add it under Settings > Storage and try again.",
                ),
            )
        target = existing[0]
    try:
        result = share_with_lmstudio(path=body.path, lmstudio_dir=target, repo=body.repo)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=localized_detail(request, str(exc))) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=400,
            detail=localized_detail(
                request,
                f"Could not link the model into the shared models folder (it must be on the same drive as the model): {exc}",
            ),
        ) from exc
    return {"shared": result, "lmstudioDir": str(target)}


@router.post("/api/models/import")
def import_model(request: Request, body: ImportModelRequest) -> dict[str, Any]:
    """Register an existing model by reference (symlink, no copy)."""
    from pathlib import Path

    from backend_service.app import DOCUMENTS_DIR
    from backend_service.helpers.model_import import import_by_reference, imported_dir
    from backend_service.helpers.settings import _save_settings

    if body.source not in {"ollama", "lmstudio"}:
        raise HTTPException(status_code=400, detail=localized_detail(request, "Unknown import source."))

    data_dir = DOCUMENTS_DIR.parent
    try:
        result = import_by_reference(source=body.source, path=body.path, name=body.name, data_dir=data_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=localized_detail(request, str(exc))) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=400,
            detail=localized_detail(
                request,
                f"Could not link the model (symlinks may require elevated privileges on this OS): {exc}",
            ),
        ) from exc

    # Register the managed imported dir once so the library scan surfaces
    # every imported model. The fingerprint-based library cache refreshes
    # automatically when modelDirectories changes.
    state = request.app.state.chaosengine
    imported_root = str(imported_dir(data_dir))
    with state._lock:
        dirs = state.settings.setdefault("modelDirectories", [])
        already = any(
            str(Path(str(d.get("path") or "")).expanduser()) == imported_root for d in dirs
        )
        if not already:
            dirs.append(
                {
                    "path": imported_root,
                    "label": "Imported models",
                    "enabled": True,
                    "id": "imported-models",
                }
            )
            _save_settings(state.settings, state._settings_path)
            publish_model_directories(dirs)
            state.add_log("runtime", "info", f"Registered imported-models directory: {imported_root}")
    state._kick_library_scan(force=True)

    return {
        "imported": result,
        "repo": body.repo or body.name.split(":")[0],
        "name": body.name,
        "source": body.source,
    }
