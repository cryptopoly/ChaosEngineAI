"""API keys, kept apart from ``settings.json``.

The settings file lives in the data folder, which the user may move into a synced folder. The Hugging Face
token and the remote provider keys are saved in ``secrets.json`` instead: in ``~/.chaosengine`` for the
app's own settings, beside the file for any other. Still plain text; only its place differs.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

SECRETS_NAME = "secrets.json"

# Windows refuses to replace a file another thread or program has open, and to open one being replaced.
_BUSY_ATTEMPTS = 40
_BUSY_WAIT_S = 0.05

_T = TypeVar("_T")


def when_free(action: Callable[[], _T]) -> _T:
    """``action()``, tried again for about two seconds while the file is busy."""
    for attempt in range(_BUSY_ATTEMPTS - 1):
        try:
            return action()
        except PermissionError:
            time.sleep(_BUSY_WAIT_S)
    return action()


# Settings files whose keys live elsewhere than beside them.
_HOMES: dict[Path, Path] = {}


def keep_secrets_in(settings_path: Path, folder: Path) -> None:
    _HOMES[settings_path] = folder / SECRETS_NAME


def secrets_path(settings_path: Path) -> Path:
    return _HOMES.get(settings_path, settings_path.with_name(SECRETS_NAME))


def holds_secrets(payload: dict[str, Any]) -> bool:
    """True when a settings payload carries a key itself, as earlier builds saved it."""
    providers = payload.get("remoteProviders") or []
    return bool(payload.get("huggingFaceToken")) or any(
        isinstance(p, dict) and p.get("apiKey") for p in providers
    )


def read_secrets(settings_path: Path) -> dict[str, Any]:
    try:
        path = secrets_path(settings_path)
        payload = json.loads(when_free(lambda: path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def with_secrets(payload: dict[str, Any], secrets: dict[str, Any]) -> dict[str, Any]:
    """``payload`` with the saved keys filled in. A key still in the settings file is newer, so it stays."""
    merged = dict(payload)
    if secrets.get("huggingFaceToken") and not merged.get("huggingFaceToken"):
        merged["huggingFaceToken"] = secrets["huggingFaceToken"]
    keys = secrets.get("remoteProviderKeys") or {}
    providers = merged.get("remoteProviders")
    if isinstance(providers, list):
        merged["remoteProviders"] = [
            {**p, "apiKey": keys[str(p.get("id"))]}
            if isinstance(p, dict) and not p.get("apiKey") and str(p.get("id")) in keys
            else p
            for p in providers
        ]
    return merged


def write_json_private(path: Path, payload: dict[str, Any]) -> None:
    """Atomic write, readable by the owner only where the file system supports it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # A name of its own: two saves at once must not write into, or rename away, each other's file.
    handle, name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".tmp", dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, indent=2))
        try:
            tmp.chmod(0o600)
        except OSError:
            pass
        when_free(lambda: os.replace(name, str(path)))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_split(settings: dict[str, Any], settings_path: Path) -> None:
    """Save the keys to the secrets file and everything else to ``settings_path``."""
    public = dict(settings)
    token = str(public.pop("huggingFaceToken", "") or "")
    keys: dict[str, str] = {}
    providers = []
    for provider in public.get("remoteProviders") or []:
        item = dict(provider)
        key = item.pop("apiKey", "")
        if key:
            keys[str(item.get("id"))] = key
        providers.append(item)
    if "remoteProviders" in public:
        public["remoteProviders"] = providers
    target = secrets_path(settings_path)
    # Keys first: a crash between the two writes must not lose them.
    if token or keys or target.exists():
        write_json_private(target, {"huggingFaceToken": token, "remoteProviderKeys": keys})
    write_json_private(settings_path, public)
