"""Model storage settings — HF cache location, disk usage, background move job.

The user can redirect Hugging Face downloads to a different drive when the
default (``~/.cache/huggingface``) runs out of space. The chosen path is
stored in ``settings.json`` under ``hfCachePath``; the Tauri shell reads it
before spawning the backend and injects ``HF_HOME`` so every subsequent
``snapshot_download`` lands on the new drive.

This module exposes:

1. ``GET /api/settings/storage`` — current + effective path, disk usage on
   both the current path's drive and the configured override's drive (so
   the UI can warn before the user picks a path with no headroom), and
   total bytes currently under the HF hub tree so the Move button can show
   "Move 163 GB".

2. ``POST /api/settings/storage/move`` — move the models to a new root in the
   background (``helpers/model_move.py``) and save that root as the setting.
   ``/move/cancel`` stops it.

3. ``GET /api/settings/storage/move/status`` — snapshot of the running
   move's phase + byte progress. Safe to poll at 1 Hz.

4. ``POST /api/settings/storage/data-folder`` (and ``/check`` before it) —
   change where chats, settings and film projects are kept
   (``helpers/data_folder.py``).

5. ``GET /api/settings/storage/notices`` — what the user should know about
   their own files, such as one that could not be read and was set aside.
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from backend_service.helpers import data_folder, model_move
from backend_service.i18n import localized_detail
from backend_service.helpers.discovery import _path_size_bytes
from backend_service.helpers.huggingface import _hf_hub_cache_root


router = APIRouter()


# ------------------------------------------------------------------
# Path helpers
# ------------------------------------------------------------------


def _default_hf_home() -> Path:
    """Platform default for HF_HOME when the user hasn't overridden it.

    Mirrors huggingface_hub's own logic so our "what you'd get by default"
    preview matches exactly what the library will create.
    """
    if sys.platform == "win32":
        base = Path(os.environ.get("USERPROFILE") or Path.home())
    else:
        base = Path.home()
    return base / ".cache" / "huggingface"


def _effective_hf_home(settings_value: str | None) -> Path:
    """Resolve ``settings.hfCachePath`` to an absolute Path, or the default."""
    raw = (settings_value or "").strip()
    if raw:
        return Path(os.path.expanduser(raw)).resolve()
    # Respect a live HF_HOME env var (e.g. set by Tauri after reading the
    # setting) over the hard default, so the preview matches what the
    # current process is actually writing.
    env_home = os.environ.get("HF_HOME")
    if env_home:
        return Path(os.path.expanduser(env_home)).resolve()
    return _default_hf_home()


def _free_bytes_on_drive(path: Path) -> int | None:
    """Best-effort free-space probe; walks up to the nearest existing dir."""
    probe = path
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            return None
        probe = parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return None


def _hub_tree(hf_home: Path) -> Path:
    """The ``hub/`` subdir under any HF_HOME — where all model blobs live."""
    from backend_service.helpers.hf_cache_paths import hub_dir_for_home

    return hub_dir_for_home(hf_home)


def _directory_size(path: Path) -> int:
    """Dedupe-by-inode size walk, or 0 when path is missing."""
    try:
        if not path.exists():
            return 0
    except OSError:
        return 0
    try:
        return _path_size_bytes(path)
    except OSError:
        return 0


def _validate_target_path(raw: str) -> Path:
    """Return the resolved ``Path`` or raise 400 with a user-actionable message.

    Accepts absolute POSIX, absolute Windows (``D:\\foo``), or ``~``-relative.
    Bare relative paths are rejected so we don't silently write model blobs
    to the backend's cwd (which on packaged Windows builds is the app's
    install directory).
    """
    cleaned = (raw or "").strip()
    if not cleaned:
        raise HTTPException(
            status_code=400,
            detail="Provide an absolute path (e.g. D:\\AI\\huggingface or ~/ai-models).",
        )
    if not (
        cleaned.startswith("/")
        or cleaned.startswith("~")
        or (len(cleaned) >= 2 and cleaned[1] == ":")
    ):
        raise HTTPException(
            status_code=400,
            detail="Path must be absolute or start with ~.",
        )
    try:
        resolved = Path(os.path.expanduser(cleaned)).resolve()
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid path: {exc}") from exc
    return resolved


# ------------------------------------------------------------------
# Read-only status endpoint
# ------------------------------------------------------------------


@router.get("/api/settings/storage")
def storage_settings(request: Request) -> dict[str, Any]:
    """Snapshot of the HF cache's current location, size, and disk headroom.

    ``configuredPath`` is the raw user setting (empty = default); ``effectivePath``
    is what HF is actually writing to right now, resolved through env vars and
    the platform default. They differ when the user has saved a new path but
    hasn't restarted the backend — the UI uses this gap to surface the
    "Restart required" prompt.
    """
    state = request.app.state.chaosengine
    configured = str(state.settings.get("hfCachePath") or "").strip()
    # What this process writes to (HF_HOME or the default), not the saved path: a saved path applies only after a
    # restart, and showing it as the current location hid the restart button and the move source.
    effective = _effective_hf_home(None)
    hub_dir = _hub_tree(effective)
    # Live HF_HUB_CACHE wins over our computed hub path — the backend helper
    # respects env overrides even when HF_HOME is unset.
    hub_override = os.environ.get("HUGGINGFACE_HUB_CACHE") or os.environ.get("HF_HUB_CACHE")
    if hub_override:
        hub_dir = Path(os.path.expanduser(hub_override)).resolve()
    current_hub_size = _directory_size(hub_dir)
    current_free = _free_bytes_on_drive(hub_dir)
    return {
        "configuredPath": configured,
        "effectivePath": str(effective),
        "effectiveHubPath": str(hub_dir),
        "defaultPath": str(_default_hf_home()),
        "lmstudioDir": str(state.settings.get("lmstudioDir") or ""),
        "currentHubSizeBytes": current_hub_size,
        # What a move would take along. A folder can hold files that are no models (the mark of a finished move).
        "hasModels": model_move.has_models(hub_dir),
        # Nothing is chosen, or the default folder is, which a move back to it saves by its name.
        "usesDefault": not configured or _effective_hf_home(configured) == _default_hf_home().resolve(),
        "currentFreeBytes": current_free,
        # The same answer the save gave, for a screen opened again before the restart. After a cleared folder the paths do
        # not tell: an HF_HOME of the person's own with nothing saved here looks alike, so that save left word.
        "restartRequired": _effective_hf_home(configured) != effective.resolve() if configured
        else getattr(request.app.state, "model_folder_cleared", False),
        "moveJob": model_move.JOB.to_dict(),
    }


class UpdateStoragePath(BaseModel):
    hfCachePath: str


class UpdateLmStudioDir(BaseModel):
    path: str


@router.post("/api/settings/lmstudio-dir")
def update_lmstudio_dir(request: Request, body: UpdateLmStudioDir) -> dict[str, Any]:
    """Save the shared models folder (empty clears it). Created if missing."""
    from backend_service.helpers.settings import _save_settings

    state = request.app.state.chaosengine
    cleaned = (body.path or "").strip()
    if cleaned:
        resolved = _validate_target_path(cleaned)
        try:
            resolved.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise HTTPException(
                status_code=400,
                detail=localized_detail(request, f"Could not create {resolved}: {exc}"),
            ) from exc
        cleaned = str(resolved)
    with state._lock:
        state.settings["lmstudioDir"] = cleaned
        _save_settings(state.settings, state._settings_path)
    return {"lmstudioDir": cleaned}


@router.post("/api/settings/storage")
def update_storage_path(request: Request, body: UpdateStoragePath) -> dict[str, Any]:
    """Save a new HF cache path. The Tauri shell picks this up on next backend
    launch. Empty string clears the override and restores the default.

    Also returns ``restartRequired`` whenever the saved value differs from what
    the current process is actually using — the UI renders a "Restart backend"
    banner based on this.
    """
    state = request.app.state.chaosengine
    cleaned = (body.hfCachePath or "").strip()
    if cleaned:
        resolved = _validate_target_path(cleaned)
        try:
            resolved.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise HTTPException(
                status_code=400,
                detail=localized_detail(request, f"Could not create {resolved}: {exc}"),
            ) from exc
        cleaned = str(resolved)

    # Route through the existing update_settings plumbing so the settings.json
    # write + log emission stays in one place.
    from backend_service.models import UpdateSettingsRequest
    state.update_settings(UpdateSettingsRequest(hfCachePath=cleaned))

    # Re-read so the response reflects the actually-persisted value.
    new_configured = str(state.settings.get("hfCachePath") or "").strip()
    effective = _effective_hf_home(new_configured)
    # What the next start will use, against what this one uses: the desktop shell sets HF_HOME (and HF_HUB_CACHE) from
    # the saved folder, so the live environment still names the old one here.
    after_restart = effective if new_configured else _default_hf_home().resolve()
    restart_required = after_restart != _effective_hf_home(None).resolve()
    request.app.state.model_folder_cleared = restart_required and not new_configured
    return {
        "configuredPath": new_configured,
        "effectivePath": str(effective),
        "restartRequired": restart_required,
    }


# ------------------------------------------------------------------
# Model move
# ------------------------------------------------------------------


_MOVE_MARKER = "model-move.json"


class StartMoveRequest(BaseModel):
    destinationPath: str
    # Delete the old copies once every one has been checked at the new place. Off unless the caller asks for it.
    deleteSourceAfter: bool = False


@router.post("/api/settings/storage/move")
def start_model_move(request: Request, body: StartMoveRequest) -> dict[str, Any]:
    """Move the models this backend uses to a new root and make it the setting. Answers at once with the job; poll
    ``/move/status``. While a move runs, this answers with that one."""
    from backend_service.app import DOCUMENTS_DIR
    from backend_service.helpers.model_import import default_lmstudio_dirs, imported_dir
    from backend_service.models import UpdateSettingsRequest

    state = request.app.state.chaosengine
    shared = str(state.settings.get("lmstudioDir") or "").strip()
    dest_root = _validate_target_path(body.destinationPath)
    dest_hub = _hub_tree(dest_root)
    # The folder this process reads and writes, whatever path is saved for the next start.
    source_hub = _hf_hub_cache_root()

    fixed = os.environ.get("HUGGINGFACE_HUB_CACHE") or os.environ.get("HF_HUB_CACHE")
    if fixed and fixed != os.environ.get("HF_HOME"):  # the desktop shell sets both alike (backend.rs)
        raise HTTPException(status_code=409, detail=localized_detail(
            request, "The model folder is set by the HF_HUB_CACHE environment variable on this computer. Change it "
                     "there: a folder chosen here would not be used."))
    if model_move.overlaps(source_hub, dest_hub):
        raise HTTPException(status_code=400, detail=localized_detail(
            request, "The new folder is the current one, or one of the two is inside the other. Choose another folder."))

    with state._lock:  # a download takes its repo under this lock too, so none can start in between
        busy = [repo for repo, record in state._downloads.items() if record.get("state") == "downloading"]
        if busy:
            raise HTTPException(status_code=409, detail=localized_detail(
                request, "A download is running. Pause it or let it finish, then move the models."))
        try:
            job = model_move.start(
                source_hub, dest_root, dest_hub, delete_source=body.deleteSourceAfter,
                # Where Link to shared folder and the model import put links instead of copies.
                linked_from=[*([Path(shared).expanduser()] if shared else []), *default_lmstudio_dirs(),
                             imported_dir(DOCUMENTS_DIR.parent)],
                marker=state._settings_path.parent / _MOVE_MARKER,
                save=lambda: state.update_settings(UpdateSettingsRequest(hfCachePath=str(dest_root))),
                log=lambda level, message: state.add_log("settings", level, message),
            )
        except model_move.MoveError as exc:
            raise HTTPException(status_code=409, detail=localized_detail(request, str(exc))) from exc
    state.add_log("settings", "info",
                  f"Model move: {source_hub} -> {dest_hub} (delete the old copies: {body.deleteSourceAfter})")
    return job.to_dict()


@router.post("/api/settings/storage/move/cancel")
def cancel_model_move() -> dict[str, Any]:
    """Stop the copy. ``cancelled`` is false when nothing runs or everything is copied already."""
    return {"cancelled": model_move.cancel(), "moveJob": model_move.JOB.to_dict()}


@router.get("/api/settings/storage/move/status")
def model_move_status() -> dict[str, Any]:
    """Snapshot of the running (or last-completed) move job. Safe to poll."""
    return model_move.JOB.to_dict()


# ------------------------------------------------------------------
# Data folder (chats, settings, documents, film projects)
# ------------------------------------------------------------------


class DataFolderRequest(BaseModel):
    path: str  # empty for the default folder
    # Which data the app opens after the restart when the folder holds app data already. The other stays on disk.
    keep: Literal["current", "existing"] | None = None


_DATA_FOLDER_LOCK = threading.Lock()


def _data_folder_target(raw: str) -> Path:
    from backend_service.app import DATA_LOCATION

    return _validate_target_path(raw) if raw.strip() else DATA_LOCATION.bootstrap_dir.resolve()


@router.post("/api/settings/storage/data-folder/check")
def check_data_folder(body: DataFolderRequest) -> dict[str, Any]:
    """What choosing this folder means: whether it is the one in use, and what app data it holds already."""
    from backend_service.app import DATA_LOCATION

    target, current = _data_folder_target(body.path), DATA_LOCATION.data_dir.resolve()
    same = target == current
    return {"path": str(target), "currentPath": str(current), "inUse": same,
            "existing": None if same else data_folder.existing_data(current, target),
            "filmProjects": 0 if same else data_folder.other_film_projects(current, target)}


@router.post("/api/settings/storage/data-folder")
def change_data_folder(request: Request, body: DataFolderRequest) -> dict[str, Any]:
    """Copy the user's data to another folder and open that one from the next start. What the app writes to the old
    folder until then is brought over at that start. Choosing the folder in use calls off a move not finished yet."""
    from backend_service.app import DATA_LOCATION
    from backend_service.helpers.settings import _load_data_location, _save_data_location

    state = request.app.state.chaosengine
    target, current = _data_folder_target(body.path), DATA_LOCATION.data_dir.resolve()
    if not _DATA_FOLDER_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail=localized_detail(request, "The data folder is being changed already."))
    try:
        pending = _load_data_location(DATA_LOCATION.bootstrap_path, DATA_LOCATION.bootstrap_dir).resolve()
        summary = None
        if target != current:
            existing = data_folder.existing_data(current, target)
            if existing and not existing["isAppData"]:
                raise HTTPException(status_code=409, detail=localized_detail(
                    request, "This folder holds files of another program under names the app uses. Choose an empty "
                             "folder, or make a new one inside it."))
            if existing and body.keep is None:
                raise HTTPException(status_code=409, detail=localized_detail(
                    request, "This folder holds app data already. Choose which data to use."))
            try:
                summary = data_folder.migrate_data_directory(current, target, replace=body.keep == "current")
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        if target != pending:
            _save_data_location(target)
            if pending != current:
                data_folder.drop_note(pending)
    finally:
        _DATA_FOLDER_LOCK.release()
    if summary:
        state.add_log("settings", "info", f"Data folder: {current} -> {target}, used from the next start.")
    return {"restartRequired": summary is not None, "migrationSummary": summary}


@router.get("/api/settings/storage/notices")
def storage_notices(request: Request) -> dict[str, Any]:
    """The data folder in use and the one from the next start, and what the user should know about their own files:
    ones that could not be read, a data folder or a model folder that is not there, old model copies a stopped move
    left, a very long chat list."""
    from backend_service.app import DATA_LOCATION
    from backend_service.helpers.persistence import data_notices
    from backend_service.helpers.settings import HeldSettings, _load_data_location
    from backend_service.lead import visible

    state = request.app.state.chaosengine
    current = DATA_LOCATION.data_dir.resolve()
    folders = (state._settings_path.parent, state._chat_sessions_path.parent, DATA_LOCATION.data_dir,
               DATA_LOCATION.bootstrap_dir)
    following = _load_data_location(DATA_LOCATION.bootstrap_path, DATA_LOCATION.bootstrap_dir).resolve()
    # Settled once another folder was chosen, the default one in use among them.
    missing = DATA_LOCATION.missing_dir if DATA_LOCATION.missing_dir == following else None
    moving = following not in (current, missing)
    old_models = model_move.stopped_in(state._settings_path.parent / _MOVE_MARKER, _hf_hub_cache_root())
    no_models = state.missing_model_folder()
    return {"dataFolder": {
        "path": str(current),
        "isDefault": current == DATA_LOCATION.bootstrap_dir.resolve(),
        # Another folder was chosen and the app has not been restarted since.
        "nextPath": str(following) if moving else None,
        "nextBringsChats": moving and data_folder.brings_chats(current, following),
    }, "notices": [
        *([{"id": f"missing-{missing}", "kind": "missingFolder", "path": str(missing)}] if missing else []),
        *([{"id": f"missing-models-{no_models}", "kind": "missingModelFolder", "path": no_models}] if no_models else []),
        *data_folder.UNFINISHED,
        *([{"id": f"old-models-{old_models}", "kind": "oldModels", "path": old_models}] if old_models else []),
        *data_notices(*folders, chats=len(visible(state.chat_sessions)),
                      held=state.settings.held if isinstance(state.settings, HeldSettings) else ()),
    ]}
