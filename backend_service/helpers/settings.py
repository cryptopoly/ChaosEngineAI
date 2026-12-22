"""Settings: data location, user preferences, model directories."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from backend_service.helpers.persistence import keep_unread, read_user_json, unreadable_name
from backend_service.helpers.secret_store import (
    holds_secrets,
    keep_secrets_in,
    save_split,
    secrets_path,
    with_secrets,
)


DEFAULT_MODEL_DIRECTORIES: list[dict[str, Any]] = [
    {
        "id": "hf-cache",
        "label": "Hugging Face cache",
        "path": "~/.cache/huggingface/hub",
        "enabled": True,
        "source": "default",
    },
    {
        "id": "mlx-cache",
        "label": "MLX cache",
        "path": "~/.cache/mlx",
        "enabled": True,
        "source": "default",
    },
    {
        "id": "home-models",
        "label": "Models",
        "path": "~/Models",
        "enabled": True,
        "source": "default",
    },
]
DEFAULT_LAUNCH_PREFERENCES = {
    "contextTokens": 32768,
    "maxTokens": 4096,
    "temperature": 0.7,
    "cacheStrategy": "native",
    "cacheBits": 0,
    "fp16Layers": 0,
    "fusedAttention": False,
    "fitModelInMemory": True,
    "speculativeDecoding": False,
    "treeBudget": 0,
    "vision": False,
}


def _int_or_zero(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _load_data_location(bootstrap_path: Path, bootstrap_dir: Path) -> Path:
    """Read the bootstrap pointer file. Falls back to ``bootstrap_dir``."""
    raw = (read_user_json(bootstrap_path, dict) or {}).get("dataDirectory")
    if not isinstance(raw, str) or not raw.strip():
        return bootstrap_dir
    try:
        return Path(os.path.expanduser(raw)).resolve()
    except (OSError, RuntimeError):
        return bootstrap_dir


def _save_data_location(target: Path) -> None:
    """Write the bootstrap pointer atomically. ``target`` must be resolved."""
    bootstrap_dir = Path.home() / ".chaosengine"
    bootstrap_dir.mkdir(parents=True, exist_ok=True)
    bootstrap_path = bootstrap_dir / ".location.json"
    tmp = bootstrap_path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"dataDirectory": str(target)}, indent=2),
        encoding="utf-8",
    )
    try:
        tmp.chmod(0o600)
    except OSError:
        pass
    os.replace(str(tmp), str(bootstrap_path))


# Small state the user made, copied when the data folder moves. ``secrets.json`` and ``agent_access.json`` are
# left out on purpose: they stay in the profile folder, never in a folder that may be synced.
_MOVED_FILES = (
    "settings.json",
    "benchmark-history.json",
    "chat-sessions.json",
    "workspaces.json",
    "licence-gate.json",
    "licence-gate-audit.jsonl",
)
_MOVED_FOLDERS = ("documents", "workspaces", "html-challenges")
# Film projects are copied with their media (``project.json`` points into ``media/`` by relative path, so a project
# without it breaks, D0170) but without the render cache and exports, which can be made again.
_STORYBOARDS = "storyboards"
_STORYBOARD_SKIPPED = ("cache", "exports")
# Generated media and model files: too big to copy, so they stay in the old folder and the summary names them.
_MEDIA_FOLDERS = ("images", "videos", "agent-inbox", "imported-models", "embeddings")


def _left_behind(old: Path) -> list[str]:
    """The media folders under ``old`` that a move does not copy (each film project's cache and exports among them)."""
    left = [str(old / name) for name in _MEDIA_FOLDERS if (old / name).is_dir()]
    storyboards = old / _STORYBOARDS
    for project in sorted(storyboards.iterdir()) if storyboards.is_dir() else ():
        left.extend(str(project / name) for name in _STORYBOARD_SKIPPED if (project / name).is_dir())
    return left


def _without_storyboard_media(src: Path) -> Any:
    """A ``copytree`` ignore that drops each project's cache and exports folders (its media is kept)."""

    def ignore(folder: str, names: list[str]) -> list[str]:
        return [n for n in names if n in _STORYBOARD_SKIPPED] if Path(folder).parent == src else []

    return ignore


def _migrate_data_directory(old: Path, new: Path) -> dict[str, Any]:
    """Copy the small state files and folders from ``old`` to ``new``.

    Generated media and model files are not copied: ``leftBehind`` lists the
    folders that stay in ``old``. Idempotent: skips entries that already exist
    at the destination. Never deletes anything from ``old``. Validates
    writability via a probe file. Raises ``RuntimeError`` if ``new`` is not
    writable.
    """
    old = Path(os.path.expanduser(str(old))).resolve()
    new = Path(os.path.expanduser(str(new))).resolve()
    try:
        new.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"Cannot create data directory {new}: {exc}") from exc

    probe = new / ".chaosengine-write-probe"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        raise RuntimeError(f"Data directory {new} is not writable: {exc}") from exc

    summary: dict[str, Any] = {
        "copied": [],
        "skipped": [],
        "leftBehind": [],
        "from": str(old),
        "to": str(new),
    }
    if old == new:
        return summary

    for name in _MOVED_FILES:
        src = old / name
        dst = new / name
        if not src.exists():
            continue
        if dst.exists():
            summary["skipped"].append(name)
            continue
        try:
            shutil.copy2(src, dst)
            summary["copied"].append(name)
        except OSError as exc:
            raise RuntimeError(f"Failed to copy {name}: {exc}") from exc

    for name in (*_MOVED_FOLDERS, _STORYBOARDS):
        src = old / name
        dst = new / name
        if not src.is_dir():
            continue
        if dst.exists():
            summary["skipped"].append(f"{name}/")
            continue
        ignore = _without_storyboard_media(src) if name == _STORYBOARDS else None
        try:
            shutil.copytree(str(src), str(dst), ignore=ignore)
            summary["copied"].append(f"{name}/")
        except OSError as exc:
            raise RuntimeError(f"Failed to copy {name}/: {exc}") from exc

    summary["leftBehind"] = _left_behind(old)
    return summary


class DataLocation:
    """Resolves where ChaosEngineAI persists user data.

    The bootstrap pointer at ``~/.chaosengine/.location.json`` may redirect
    the actual data directory to a user-chosen path (e.g. a Dropbox folder).
    Missing or unreadable pointer means data lives at the bootstrap dir for
    backwards compatibility with older installs.
    """

    def __init__(self) -> None:
        self.bootstrap_dir: Path = Path.home() / ".chaosengine"
        self.bootstrap_path: Path = self.bootstrap_dir / ".location.json"
        self.bootstrap_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir: Path = _load_data_location(self.bootstrap_path, self.bootstrap_dir)
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.data_dir = self.bootstrap_dir
            self.data_dir.mkdir(parents=True, exist_ok=True)
        # API keys stay in the user profile even when the data folder moves.
        keep_secrets_in(self.settings_path, self.bootstrap_dir)

    @property
    def settings_path(self) -> Path:
        return self.data_dir / "settings.json"

    @property
    def benchmarks_path(self) -> Path:
        return self.data_dir / "benchmark-history.json"

    @property
    def chat_sessions_path(self) -> Path:
        return self.data_dir / "chat-sessions.json"

    @property
    def workspaces_path(self) -> Path:
        """Phase 3.7: workspace registry. JSON list of workspaces with
        title + descriptions; documents live under workspaces_dir."""
        return self.data_dir / "workspaces.json"

    @property
    def workspaces_dir(self) -> Path:
        """Phase 3.7: per-workspace document directory. Each workspace
        gets a subdirectory containing its uploaded files; the RAG
        retriever reads from both this dir and the active session's
        own documents dir."""
        return self.data_dir / "workspaces"

    @property
    def documents_dir(self) -> Path:
        return self.data_dir / "documents"

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def image_outputs_dir(self) -> Path:
        return self.images_dir / "outputs"

    @property
    def videos_dir(self) -> Path:
        return self.data_dir / "videos"

    @property
    def video_outputs_dir(self) -> Path:
        return self.videos_dir / "outputs"


def _normalize_slug(value: str, fallback: str) -> str:
    cleaned = "".join(character.lower() if character.isalnum() else "-" for character in value.strip())
    cleaned = "-".join(part for part in cleaned.split("-") if part)
    return cleaned or fallback


def _default_settings(default_port: int, data_dir: Path) -> dict[str, Any]:
    return {
        "modelDirectories": _default_model_directories(),
        "preferredServerPort": default_port,
        "allowRemoteConnections": False,
        # Default on — the API token is auto-generated and passed to the
        # frontend via /api/auth/session, so the built-in UI works out of
        # the box. Users who connect external clients (web UIs, scripts,
        # another desktop app) can flip this off from the Server tab.
        "requireApiAuth": True,
        "autoStartServer": False,
        "launchPreferences": dict(DEFAULT_LAUNCH_PREFERENCES),
        "remoteProviders": [],
        "huggingFaceToken": "",
        "dataDirectory": str(data_dir),
        # Empty string means "use the default under dataDirectory". Anything
        # else is treated as an absolute (or ~-relative) override path.
        "imageOutputsDirectory": "",
        "videoOutputsDirectory": "",
        # Override for the Hugging Face cache root (HF_HOME). Empty = use
        # the platform default (``~/.cache/huggingface`` on Linux/Mac,
        # ``%USERPROFILE%\.cache\huggingface`` on Windows). When set, the
        # Tauri shell injects this as HF_HOME before spawning the backend
        # so every downstream ``snapshot_download`` lands on the chosen
        # drive. Moving existing models between locations is handled by
        # the ``/api/settings/storage/move`` endpoint.
        "hfCachePath": "",
        # The shared models folder, the target of "Link to shared folder".
        # Empty = look for the default shared folders.
        "lmstudioDir": "",
        # Phase 3.3: advanced-mode logprobs flag. Off by default.
        "advancedLogprobs": False,
        # FU-042: persisted UI locale.  ``"system"`` (default) means
        # "auto-detect from OS / browser at runtime"; explicit BCP-47
        # tags (``"en"``, ``"zh-CN"``, ``"ja"`` ...) override.  When
        # the value isn't one of the shipping locales the frontend
        # falls back to ``"en"`` and the backend ``Accept-Language``
        # negotiation kicks in.
        "locale": "system",
        # FU-042: 12h vs 24h clock override.  ``"system"`` honours the
        # locale's CLDR default (12h for en-US, 24h elsewhere) per the
        # FU-042 plan §Q10; explicit ``"12h"`` / ``"24h"`` overrides.
        "clockFormat": "system",
        # FU-052 follow-up: starred / favourite models pinned by the user
        # from the Chat → My Models tab. Each entry is a canonical model
        # ref (the same string surfaced as ``LibraryItem.name`` /
        # ``ModelVariant.repo``). Persisted so the UI can sort favourites
        # to the top and so the user has a durable "don't delete this one"
        # signal across app restarts.
        "favoriteModelRefs": [],
        # D-34: generated music carries a machine-readable "made with AI" tag (FLAC Vorbis comment).
        # On by default; the switch is for private use.
        "musicEmbedTag": True,
        # Accessibility: control borders (inputs, buttons) use the stronger --border-control colour. On by default.
        "strongControlBorders": True,
        # Appearance: "system", "dark" or "light" (D0269). Dark is the default, so an existing install keeps its look.
        "theme": "dark",
        # First-run terms of use: 0 = never accepted; the time is ISO 8601 UTC.
        "termsAcceptedVersion": 0,
        "termsAcceptedAt": "",
    }


def _normalize_model_directory_entry(entry: dict[str, Any], index: int) -> dict[str, Any]:
    raw_path = str(entry.get("path") or "").strip()
    label = str(entry.get("label") or "").strip()
    if not label:
        label = Path(os.path.expanduser(raw_path or f"directory-{index + 1}")).name or f"Directory {index + 1}"
    directory_id = _normalize_slug(str(entry.get("id") or label), f"directory-{index + 1}")
    return {
        "id": directory_id,
        "label": label,
        "path": raw_path,
        "enabled": bool(entry.get("enabled", True)),
        "source": "default" if str(entry.get("source") or "user") == "default" else "user",
    }


def _mac_only_default(entry: dict[str, Any]) -> bool:
    """The default MLX cache folder off a Mac: MLX runs only on Apple Silicon, so on a PC it was listed as Missing."""
    return (
        sys.platform != "darwin"
        and entry.get("id") == "mlx-cache"
        and str(entry.get("source") or "") == "default"
        and not Path(str(entry.get("path") or "")).expanduser().is_dir()
    )


def _default_model_directories() -> list[dict[str, Any]]:
    return [dict(entry) for entry in DEFAULT_MODEL_DIRECTORIES if not _mac_only_default(entry)]


def _normalize_model_directories(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not str(entry.get("path") or "").strip():
            continue
        if _mac_only_default(entry):
            continue
        item = _normalize_model_directory_entry(entry, index)
        base_id = item["id"]
        suffix = 2
        while item["id"] in seen_ids:
            item["id"] = f"{base_id}-{suffix}"
            suffix += 1
        seen_ids.add(item["id"])
        normalized.append(item)
    return normalized


def _normalize_launch_preferences(payload: dict[str, Any] | None) -> dict[str, Any]:
    defaults = dict(DEFAULT_LAUNCH_PREFERENCES)
    if not isinstance(payload, dict):
        return defaults

    result = dict(defaults)

    # Migrate legacy TurboQuant fields to the new cache strategy model.
    if "useTurboQuant" in payload and "cacheStrategy" not in payload:
        result["cacheStrategy"] = "native"
    if "turboQuantBits" in payload and "cacheBits" not in payload:
        payload["cacheBits"] = payload["turboQuantBits"]

    integer_fields = {
        "contextTokens": (256, 2097152),
        "maxTokens": (1, 32768),
        "cacheBits": (0, 8),
        "fp16Layers": (0, 16),
        "treeBudget": (0, 64),
    }
    for key, (minimum, maximum) in integer_fields.items():
        if key in payload:
            try:
                result[key] = max(minimum, min(maximum, int(payload[key])))
            except (TypeError, ValueError):
                pass

    if result.get("maxTokens", 0) < defaults["maxTokens"]:
        result["maxTokens"] = defaults["maxTokens"]

    if "temperature" in payload:
        try:
            result["temperature"] = max(0.0, min(2.0, float(payload["temperature"])))
        except (TypeError, ValueError):
            pass

    for key in ("fusedAttention", "fitModelInMemory", "speculativeDecoding", "vision"):
        if key in payload:
            result[key] = bool(payload[key])

    if "cacheStrategy" in payload:
        val = str(payload["cacheStrategy"]).strip()
        result["cacheStrategy"] = val if val else "native"

    return result


def _load_remote_providers(entries: list[Any]) -> list[dict[str, str]]:
    """The saved providers, dropping any whose address would be refused when saving."""
    from fastapi import HTTPException  # noqa: PLC0415

    from backend_service.state._helpers import _normalize_remote_provider_api_base  # noqa: PLC0415

    providers = []
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("id"):
            continue
        item = {key: str(entry.get(key) or "") for key in ("id", "label", "apiBase", "apiKey", "model")}
        try:
            item["apiBase"] = _normalize_remote_provider_api_base(item["apiBase"])
        except HTTPException:
            continue
        providers.append(item)
    return providers


def _load_settings(path: Path, default_port: int, data_dir: Path) -> dict[str, Any]:
    settings = _default_settings(default_port, data_dir)
    secrets = read_user_json(secrets_path(path), dict) or {}
    there = path.exists()
    payload = read_user_json(path, dict)
    if payload is None:
        if there and not path.exists() and secrets.get("remoteProviderKeys"):
            # Just set aside as damaged. The next save keeps only the keys of providers it knows, and those are in
            # that file, so their keys are kept beside it.
            try:
                shutil.copy2(secrets_path(path), unreadable_name(secrets_path(path)))
            except OSError:
                pass
        if not secrets:
            return settings
        payload = {}
    keys_in_settings_file = holds_secrets(payload)
    payload = with_secrets(payload, secrets)

    model_directories = payload.get("modelDirectories")
    if isinstance(model_directories, list):
        normalized = _normalize_model_directories(model_directories)
        settings["modelDirectories"] = normalized

    try:
        preferred_port = int(payload.get("preferredServerPort", default_port))
        settings["preferredServerPort"] = max(1024, min(65535, preferred_port))
    except (TypeError, ValueError):
        settings["preferredServerPort"] = default_port

    settings["allowRemoteConnections"] = bool(payload.get("allowRemoteConnections", False))
    # Default True: if the key is missing from an older settings.json we
    # preserve the secure default rather than silently opening the API.
    settings["requireApiAuth"] = bool(payload.get("requireApiAuth", True))
    # No longer shown or used (D0161); still read so older settings files load and save unchanged.
    settings["autoStartServer"] = bool(payload.get("autoStartServer", False))
    # Phase 3.3: advanced-mode logprobs toggle.
    settings["advancedLogprobs"] = bool(payload.get("advancedLogprobs", False))
    settings["musicEmbedTag"] = bool(payload.get("musicEmbedTag", True))
    settings["strongControlBorders"] = bool(payload.get("strongControlBorders", True))
    theme = payload.get("theme")
    settings["theme"] = theme if theme in ("system", "dark", "light") else "dark"
    settings["termsAcceptedVersion"] = _int_or_zero(payload.get("termsAcceptedVersion"))
    terms_at = payload.get("termsAcceptedAt")
    settings["termsAcceptedAt"] = terms_at.strip()[:40] if isinstance(terms_at, str) else ""

    settings["launchPreferences"] = _normalize_launch_preferences(payload.get("launchPreferences"))

    favorites = payload.get("favoriteModelRefs")
    if isinstance(favorites, list):
        settings["favoriteModelRefs"] = [ref for ref in favorites if isinstance(ref, str) and ref.strip()]

    hf_token = payload.get("huggingFaceToken")
    if isinstance(hf_token, str):
        settings["huggingFaceToken"] = hf_token
        if hf_token:
            os.environ["HF_TOKEN"] = hf_token
            os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token

    providers = payload.get("remoteProviders")
    if isinstance(providers, list):
        settings["remoteProviders"] = _load_remote_providers(providers)

    for key in ("imageOutputsDirectory", "videoOutputsDirectory", "hfCachePath", "lmstudioDir"):
        raw = payload.get(key)
        if isinstance(raw, str):
            settings[key] = raw.strip()

    # FU-042: locale + clockFormat overrides.  Accept any non-empty string
    # — the i18n middleware (``backend_service/i18n.py``) and the React
    # frontend both normalise unknown tags down to ``"en"`` so an
    # arbitrary value never crashes anything; this keeps the storage
    # layer forward-compatible with locales we add later (FU-046 long
    # tail) without a schema bump.
    locale_raw = payload.get("locale")
    if isinstance(locale_raw, str):
        cleaned = locale_raw.strip() or "system"
        settings["locale"] = cleaned
    clock_raw = payload.get("clockFormat")
    if isinstance(clock_raw, str):
        cleaned = clock_raw.strip().lower()
        if cleaned in {"system", "12h", "24h"}:
            settings["clockFormat"] = cleaned

    if keys_in_settings_file:  # saved by an earlier build: move them out now
        try:
            _save_settings(settings, path)
        except OSError:
            pass

    return settings


def _save_settings(settings: dict[str, Any], path: Path) -> None:
    keep_unread(path)
    keep_unread(secrets_path(path))
    save_split(settings, path)
