"""Music API routes: the Music Library, the music pack install job, settings and weight downloads.

Library ids are checked with ``music_library.is_valid_id`` before anything touches the disk, and the
audio route serves only the library's own files (Starlette's ``FileResponse`` answers ``Range`` requests,
which the player needs for seeking). The install routes mirror the voice pack's; weights go through the
app's shared Hugging Face downloader, restricted here to music repos.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

router = APIRouter()

_MEDIA_TYPES = {".flac": "audio/flac", ".wav": "audio/wav"}


class LibraryUpdateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    tags: list[str] | None = Field(default=None, max_length=40)


class LibraryDeleteRequest(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=500)


class MusicSettingsRequest(BaseModel):
    idleUnloadMinutes: int | None = Field(default=None, ge=0, le=240)
    # Where finished tracks are also saved by title; "" = nowhere but the library.
    outputDirectory: str | None = Field(default=None, max_length=4096)


class MusicDownloadRequest(BaseModel):
    repo: str = Field(min_length=3, max_length=200)


class DeleteMusicDownloadRequest(MusicDownloadRequest):
    # Cancel download and Delete download: a model that was here before the download stays. Delete model leaves it out.
    downloadOnly: bool = False


def _library_id(item_id: str) -> str:
    from backend_service.music_library import is_valid_id

    if not is_valid_id(item_id):
        raise HTTPException(status_code=400, detail="Invalid item id.")
    return item_id


# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------

@router.get("/api/music/library")
def list_library(request: Request, q: str = "", tag: str = "") -> dict[str, Any]:
    from backend_service import music_library

    items = music_library.list_items(q[:200], tag[:40])
    return {"items": items, "count": len(items), "diskBytes": music_library.disk_bytes(), "unsaved": music_library.unsaved_items()}


@router.post("/api/music/library/unsaved/{item_id}/save")
def save_unsaved_item(item_id: str) -> dict[str, Any]:
    """Save a finished track the library could not take before. 507 when it still cannot: the track stays kept."""
    from backend_service import music_library

    try:
        item = music_library.save_unsaved(_library_id(item_id))
    except music_library.TrackNotSaved as exc:
        raise HTTPException(status_code=507, detail=str(exc)) from exc
    if item is None:
        raise HTTPException(status_code=404, detail="Item not found.")
    return item


@router.delete("/api/music/library/unsaved/{item_id}")
def delete_unsaved_item(item_id: str) -> dict[str, Any]:
    from backend_service import music_library

    if not music_library.delete_unsaved(_library_id(item_id)):
        raise HTTPException(status_code=404, detail="Item not found.")
    return {"deleted": True}


@router.post("/api/music/library/delete")
def delete_library_items(request: Request, body: LibraryDeleteRequest) -> dict[str, Any]:
    from backend_service import music_library

    ids = [_library_id(item_id) for item_id in body.ids]
    return {"deleted": [item_id for item_id in ids if music_library.delete(item_id)]}


@router.get("/api/music/library/{item_id}")
def get_library_item(request: Request, item_id: str) -> dict[str, Any]:
    from backend_service import music_library

    item = music_library.get(_library_id(item_id))
    if item is None:
        raise HTTPException(status_code=404, detail="Item not found.")
    return item


@router.post("/api/music/library/{item_id}")
def update_library_item(request: Request, item_id: str, body: LibraryUpdateRequest) -> dict[str, Any]:
    from backend_service import music_library

    item = music_library.update(_library_id(item_id), title=body.title, tags=body.tags)
    if item is None:
        raise HTTPException(status_code=404, detail="Item not found.")
    return item


@router.delete("/api/music/library/{item_id}")
def delete_library_item(request: Request, item_id: str) -> dict[str, Any]:
    from backend_service import music_library

    if not music_library.delete(_library_id(item_id)):
        raise HTTPException(status_code=404, detail="Item not found.")
    return {"deleted": True}


@router.get("/api/music/library/{item_id}/audio")
def get_library_audio(request: Request, item_id: str) -> FileResponse:
    from backend_service import music_library

    path = music_library.audio_path(_library_id(item_id))
    if path is None:
        raise HTTPException(status_code=404, detail="Audio not found.")
    return FileResponse(path, media_type=_MEDIA_TYPES.get(path.suffix, "application/octet-stream"),
                        filename=f"{item_id}{path.suffix}", content_disposition_type="inline")


# ---------------------------------------------------------------------------
# Install, settings
# ---------------------------------------------------------------------------

@router.post("/api/music/install")
def start_install(request: Request) -> dict[str, Any]:
    from backend_service import music_env

    return music_env.start_install()


@router.get("/api/music/install/status")
def install_status(request: Request) -> dict[str, Any]:
    from backend_service import music_env

    return music_env.job_status()


@router.post("/api/music/install/cancel")
def cancel_install(request: Request) -> dict[str, Any]:
    from backend_service import music_env

    return music_env.cancel_install()


@router.post("/api/music/weights/copy")
def start_weight_copy(request: Request) -> dict[str, Any]:
    """Copy the music weight files a link could not place (D-100): a tracked job, refused when the disk is full."""
    from backend_service import music_weight_copy

    state = request.app.state.chaosengine

    def finished(status: dict[str, Any]) -> None:
        gb = status["totalBytes"] / 1024 ** 3
        state.add_activity(
            "Music model files copied",
            f"{status['fileCount']} file(s), {gb:.1f} GB",
            detail_key="activityText.filesCopied",
            payload={"n": status["fileCount"], "gb": round(gb, 1)},
        )

    try:
        return music_weight_copy.start(finished)
    except music_weight_copy.WeightCopyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/api/music/weights/copy/status")
def weight_copy_status() -> dict[str, Any]:
    from backend_service import music_weight_copy

    return music_weight_copy.status()


@router.post("/api/music/weights/copy/cancel")
def cancel_weight_copy() -> dict[str, Any]:
    from backend_service import music_weight_copy

    return music_weight_copy.cancel()


@router.post("/api/music/acemusic/install")
def start_acemusic_install(request: Request) -> dict[str, Any]:
    from backend_service import music_acemusic_env

    return music_acemusic_env.start_install()


@router.get("/api/music/acemusic/install/status")
def acemusic_install_status(request: Request) -> dict[str, Any]:
    from backend_service import music_acemusic_env

    return music_acemusic_env.job_status()


@router.post("/api/music/acemusic/install/cancel")
def cancel_acemusic_install(request: Request) -> dict[str, Any]:
    from backend_service import music_acemusic_env

    return music_acemusic_env.cancel_install()


@router.post("/api/music/sound/install")
def start_sound_install(request: Request) -> dict[str, Any]:
    from backend_service import music_sound_env

    return music_sound_env.start_install()


@router.get("/api/music/sound/install/status")
def sound_install_status(request: Request) -> dict[str, Any]:
    from backend_service import music_sound_env

    return music_sound_env.job_status()


@router.post("/api/music/sound/install/cancel")
def cancel_sound_install(request: Request) -> dict[str, Any]:
    from backend_service import music_sound_env

    return music_sound_env.cancel_install()


@router.get("/api/music/settings")
def get_settings(request: Request) -> dict[str, Any]:
    from backend_service.music_runtime import load_settings

    return load_settings()


@router.post("/api/music/settings")
def put_settings(request: Request, body: MusicSettingsRequest) -> dict[str, Any]:
    from backend_service.music_runtime import save_settings

    patch = body.model_dump()
    if patch.get("outputDirectory"):
        from backend_service import music_library

        try:
            patch["outputDirectory"] = str(music_library.validate_output_dir(patch["outputDirectory"]))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return save_settings(patch)


# ---------------------------------------------------------------------------
# Weight downloads (the shared downloader, music repos only)
# ---------------------------------------------------------------------------

def _music_repo(repo: str) -> str:
    from backend_service.helpers.music import is_music_repo

    if not is_music_repo(repo):
        raise HTTPException(status_code=400, detail=f"'{repo}' is not a music model in the catalog.")
    return repo


@router.post("/api/music/download")
def download_music_model(request: Request, body: MusicDownloadRequest) -> dict[str, Any]:
    from backend_service import music_sound_env
    from backend_service.helpers.music import find_music_variant
    from backend_service.music_env import lane_unavailable_reason

    variant = find_music_variant(body.repo)
    sound = bool(variant and variant.get("kind") == "sound")
    reason = music_sound_env.lane_unavailable_reason() if sound else lane_unavailable_reason()
    if reason:
        raise HTTPException(status_code=409, detail=reason)
    return {"download": request.app.state.chaosengine.start_download(_music_repo(body.repo))}


@router.get("/api/music/download/status")
def music_download_status(request: Request) -> dict[str, Any]:
    from backend_service.helpers.music import is_music_repo

    downloads = [d for d in request.app.state.chaosengine.download_status() if is_music_repo(str(d.get("repo") or ""))]
    return {"downloads": downloads}


@router.post("/api/music/download/cancel")
def cancel_music_download(request: Request, body: MusicDownloadRequest) -> dict[str, Any]:
    return {"download": request.app.state.chaosengine.cancel_download(_music_repo(body.repo))}


@router.post("/api/music/download/delete")
def delete_music_download(request: Request, body: DeleteMusicDownloadRequest) -> dict[str, Any]:
    state = request.app.state.chaosengine
    return {"result": state.delete_download(_music_repo(body.repo), keep_complete=body.downloadOnly)}
