"""Settings: data location, user preferences, model directories."""
from __future__ import annotations

import copy
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend_service.helpers.atomic_file import remove_leftovers
from backend_service.helpers.data_folder import finish_move, is_data_folder, migrate_data_directory as _migrate_data_directory  # noqa: F401
from backend_service.helpers.hf_cache_paths import publish_model_directories
from backend_service.helpers.persistence import (
    _READ_AGAIN,
    HeldFileError,
    is_busy,
    read_user_json,
    take_busy,
    unreadable_name,
    write_json_atomic,
)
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
    write_json_atomic(Path.home() / ".chaosengine" / ".location.json", {"dataDirectory": str(target)})


# Where ``write_atomic`` saves in the data folder, and where in ``~/.chaosengine`` only. Not the notes in the folders of
# downloaded models (``hub_selection``): those folders are the user's.
_SAVED_IN_DATA = (
    ".", "agent_jobs", "html-challenges/*", "storyboards/*/exports", "storyboards/*/cache/peaks", "storyboards/*/cache/render",
)
_SAVED_IN_PROFILE = (
    "voice", "voice/library", "music", "music/library", "music/checkpoints", "music/tmp/*", "skills/*", "cache/video-upscale/*",
    "addons/video-upscale", "addons/video-upscale-quality", "bin/ffmpeg", "sdcpp-installed-by-app", "tensorfold-native",
)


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
        # The chosen folder when it cannot be reached (a drive that is not connected) or holds none of the app's files
        # (its empty mount point, a sync that has not begun): the app then opens the default one, and
        # ``data_notices`` says so. An empty one made in its place would look like every chat was lost (MS-02).
        self.missing_dir: Path | None = None
        try:
            found = self.data_dir in (self.bootstrap_dir, self.bootstrap_dir.resolve()) or is_data_folder(self.data_dir)
        except OSError:
            found = False
        if not found:
            self.missing_dir, self.data_dir = self.data_dir, self.bootstrap_dir
        finish_move(self.data_dir)
        # API keys stay in the user profile even when the data folder moves.
        keep_secrets_in(self.settings_path, self.bootstrap_dir)

    def remove_leftovers(self) -> int:
        """Clear what killed saves left. ``~/.chaosengine`` may hold data from before a move to another folder too."""
        return remove_leftovers({self.data_dir: _SAVED_IN_DATA, self.bootstrap_dir: (*_SAVED_IN_DATA, *_SAVED_IN_PROFILE)})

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
        # from Chat > Models. Each entry is a canonical model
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


class HeldSettings(dict[str, Any]):
    """Settings read while another program held the file, or the one with the keys: defaults stand in for it.

    A save then reads the file again and puts only what changed since over what it holds, or is refused.
    """

    def __init__(self, settings: dict[str, Any], held: list[Path], began: dict[str, Any],
                 read_again: Callable[[], dict[str, Any]]) -> None:
        super().__init__(settings)
        self.held = held
        self._began = began
        self._read_again = read_again
        self._picked: str | None = None

    def carry_to(self, settings: dict[str, Any], asked: set[str]) -> HeldSettings:
        """``settings``, made from these with what was ``asked`` for, which still have to be joined with the file."""
        carried = HeldSettings(settings, self.held, self._began, self._read_again)
        if len(asked) == 1:  # a form sends everything it shows; one setting on its own was picked
            carried._picked = next(iter(asked))
        return carried

    def join(self) -> None:
        if not self.held:
            return
        saved = self._read_again()
        if isinstance(saved, HeldSettings):
            raise HeldFileError(saved.held[0])
        joined = _with_changes(self._began, dict(self), saved)
        if self._picked in self and not isinstance(self[self._picked], (dict, list)):
            joined[self._picked] = self[self._picked]  # also when it is the default that stood in for the file's value
        # A key belongs to the address it was saved for: one whose address changed since has to be typed again.
        typed = {p["id"]: p for p in self["remoteProviders"]}
        before = {p["id"]: p for p in saved["remoteProviders"]}
        for provider in joined["remoteProviders"]:
            old, new = before.get(provider["id"]), typed.get(provider["id"])
            if old and new and not new.get("apiKey") and provider["apiBase"] != old["apiBase"]:
                provider["apiKey"] = ""
        for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):  # reading the file again set these to the token in it
            if joined["huggingFaceToken"]:
                os.environ[name] = joined["huggingFaceToken"]
            elif saved["huggingFaceToken"]:
                os.environ.pop(name, None)
        self.clear()
        self.update(joined)
        self.held = []
        publish_model_directories(self["modelDirectories"])


def _by_key(value: Any) -> dict[Any, Any] | None:
    """The entries of a dict, or of a list by their id (or, for a list of names, by themselves)."""
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return {item.get("id") if isinstance(item, dict) else str(item): item for item in value}
    return None


def _with_changes(began: Any, now: Any, saved: Any) -> Any:
    """``saved`` with what changed from ``began`` to ``now`` put over it: single fields, and single entries of a list."""
    a, b, c = _by_key(began), _by_key(now), _by_key(saved)
    if a is None or b is None or c is None:
        return now
    joined = dict(c)
    for key in [*a, *(key for key in b if key not in a)]:
        if key not in b:
            joined.pop(key, None)
        elif key not in a or a[key] != b[key]:
            joined[key] = _with_changes(a.get(key), b[key], c.get(key))
    return joined if isinstance(now, dict) else list(joined.values())


def _load_settings(path: Path, default_port: int, data_dir: Path, *, attempts: int = 20) -> dict[str, Any]:
    settings = _read_settings(path, default_port, data_dir, attempts)
    held = take_busy(path, secrets_path(path))
    if not held:
        return settings
    return HeldSettings(settings, held, copy.deepcopy(settings),
                        lambda: _load_settings(path, default_port, data_dir, attempts=_READ_AGAIN))


def _read_settings(path: Path, default_port: int, data_dir: Path, attempts: int) -> dict[str, Any]:
    settings = _default_settings(default_port, data_dir)
    secrets = read_user_json(secrets_path(path), dict, attempts=attempts) or {}
    there = path.exists()
    payload = read_user_json(path, dict, attempts=attempts)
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

    if keys_in_settings_file and not is_busy(secrets_path(path)):  # saved by an earlier build: move them out now
        try:
            _save_settings(settings, path)
        except OSError:
            pass

    return settings


def _save_settings(settings: dict[str, Any], path: Path) -> None:
    if isinstance(settings, HeldSettings):
        settings.join()
    save_split(settings, path)
