"""Guards every cloned voice passes through: who may clone, the AI tag, the watermark hook, the audit log.

* ``clone_allowed(request)``: the app's own window on this computer may clone; an agent (``/mcp`` or the
  Agent access token) may only when the person ticked "Allow voice cloning" in Settings > Integrations >
  Agent access (the ``clone`` scope, off by default), and on another computer "Also allow cloning from
  other computers" too (D0311; ``tests/test_agent_cloning_lock.py`` has the table).
* ``film_edits_for`` and ``check_film_voices``: the same rule for the voices a film keeps (B1649).
* ``tag_wav``: a RIFF ``LIST/INFO`` chunk with ``ICMT=chaosengine:{json}`` (``machine_generated`` and
  ``clonedVoice`` always true) and ``ISFT``. Cloned output always gets it; there is no switch.
* ``apply_watermark(path)``: Meta's AudioSeal (MIT code and weights) adds an inaudible watermark in the
  voice worker (D-47); it cannot be switched off and cloned speech is refused without it.
  ``detect_watermark(path)`` reads it back.
* ``audit``: one JSON line per event in ``~/.chaosengine/voice/clone-audit.jsonl``. Local only, never
  uploaded; it records ids, hashes and lengths, never the text spoken.
"""

from __future__ import annotations

import hashlib
import json
import struct
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from backend_service import voice_env
from backend_service.helpers.atomic_file import sha256_file  # noqa: F401 - voice_clone calls it here
from backend_service.helpers.network import came_through_proxy

TAG_PREFIX = "chaosengine:"
_LOOPBACK = {"127.0.0.1", "::1", "localhost", "testclient"}
_AUDIT_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Who may clone
# ---------------------------------------------------------------------------

def request_origin(request: Any) -> str:
    """``agent`` (``/mcp`` or the Agent access token), ``remote`` (another machine) or ``ui``."""
    path = str(getattr(getattr(request, "url", None), "path", "") or "")
    if path.startswith("/mcp"):
        return "agent"
    headers = getattr(request, "headers", None) or {}
    header = str(headers.get("authorization", "") or "").strip()
    provided = header[7:].strip() if header.lower().startswith("bearer ") else str(headers.get("x-chaosengine-token", "") or "").strip()
    if provided:
        try:
            from backend_service.mcp_bridge import access  # noqa: PLC0415

            if access.token_ok(provided):
                return "agent"
        except Exception:  # noqa: BLE001 - no settings dir in some tests: not an agent token
            pass
    client = getattr(request, "client", None)
    host = str(getattr(client, "host", "") or "")
    if (host and host not in _LOOPBACK) or came_through_proxy(request):
        return "remote"
    return "ui"


def _old_setting_on() -> bool:
    """``allowAgentCloning``, a voice setting that has no switch any more. It opens nothing for an agent; a program on
    another computer that uses the app's own token still goes by it, until the tick box is unticked."""
    from backend_service.voice_runtime import load_settings  # noqa: PLC0415

    return bool(load_settings().get("allowAgentCloning"))


def _bearer(request: Any) -> str:
    headers = getattr(request, "headers", None) or {}
    header = str(headers.get("authorization", "") or "").strip()
    return header[7:].strip() if header.lower().startswith("bearer ") else str(headers.get("x-chaosengine-token", "") or "").strip()


def _on_this_computer(request: Any) -> bool:
    host = str(getattr(getattr(request, "client", None), "host", "") or "")
    return (not host or host in _LOOPBACK or host.startswith("::ffff:127.")) and not came_through_proxy(request)


def _token_lacks_clone_scope(request: Any) -> bool:
    """True when the caller holds an agent token (main or read-only) whose scopes do not include ``clone``.
    The app's own token is not an agent token."""
    provided = _bearer(request)
    if not provided:
        return False
    try:
        from backend_service.mcp_bridge import access  # noqa: PLC0415

        principal = access.principal_for(provided, _on_this_computer(request))
    except Exception:  # noqa: BLE001 - no settings dir in some tests: not an agent token
        return False
    return principal is not None and "clone" not in principal.scopes


def _ticked_for_agents(request: Any) -> bool:
    """The person's ticks for agents, while agent access is on. They count for the app's own token on ``/mcp`` too:
    the stdio relay sends that one. False when they cannot be read."""
    try:
        from backend_service.mcp_bridge import access  # noqa: PLC0415

        principal = access.principal_for(access.get_token(), _on_this_computer(request))
        return access.is_enabled() and principal is not None and "clone" in principal.scopes
    except Exception:  # noqa: BLE001 - a lock that cannot be read stays shut
        return False


def clone_allowed(request: Any) -> bool:
    if _token_lacks_clone_scope(request):
        return False  # the read-only token, and the main one without the tick
    origin = request_origin(request)
    if origin == "agent":
        return _ticked_for_agents(request)
    return origin == "ui" or _old_setting_on()


def agent_tick_saved(before: bool, ticked: bool, origin: str) -> None:
    """The tick box was saved: a change goes in the audit log, and without the tick the old setting closes as well."""
    if ticked != before:
        audit("setting", allowVoiceCloning=ticked, origin=origin)
    if not ticked and _old_setting_on():
        from backend_service.voice_runtime import save_settings  # noqa: PLC0415

        save_settings({"allowAgentCloning": False})


REFUSED_MESSAGE = (
    "Cloned voices can only be used from the ChaosEngineAI window on this computer. To let agents use them, tick "
    '"Allow voice cloning" in Settings > Integrations > Agent access > Permissions. An agent on another computer '
    'also needs "Also allow cloning from other computers" there.'
)


class CloneRefused(ValueError):
    """The caller may not use a cloned voice; the message says why. 403 on the routes, a tool error over MCP."""


def is_clone(voice: Any) -> bool:
    return str(voice or "").strip().startswith("clone:")


def require_clone_allowed(request: Any, began_as: str | None = None) -> None:
    """``CloneRefused``, with a line in the audit log, unless ``request`` may clone. No request: refused.
    ``began_as``: the origin when a long job began. An agent whose token was replaced since is no longer known as one
    and would pass for the window."""
    origin = request_origin(request) if request is not None else "agent"
    if request is not None and clone_allowed(request) and origin == (began_as or origin):
        return
    _refuse(request, began_as or origin, REFUSED_MESSAGE)


def _refuse(request: Any, origin: str, message: str) -> None:
    audit("refused", origin=origin, path=str(getattr(getattr(request, "url", None), "path", "") or ""))
    raise CloneRefused(message)


# ---------------------------------------------------------------------------
# The voices a film keeps (B1649)
# ---------------------------------------------------------------------------

WRITER_REFUSED_MESSAGE = (
    "Only the person gives a film a cloned voice, on the Cast step. Leave the voice as it is, or use one from list_voices."
)
# Who edits a film: the call, and whether the app's own chat model or lead makes the edit for the person behind it.
# Nobody by default, so a way in that does not say who asks cannot give a film a cloned voice.
_FILM_EDITOR: ContextVar[tuple[Any, bool]] = ContextVar("film_editor", default=(None, False))


@contextmanager
def film_edits_for(request: Any, by_writer: bool = False) -> Iterator[None]:
    token = _FILM_EDITOR.set((request, by_writer))
    try:
        yield
    finally:
        _FILM_EDITOR.reset(token)


def film_clones(film: dict[str, Any]) -> dict[str, str]:
    """The cloned voices of a dumped project, by who speaks with them: a character's id, "" for the narrator."""
    voices = {"": (film.get("defaults") or {}).get("voice")}
    for group in (film.get("references") or {}).values():
        voices.update({ref["id"]: ref.get("voice") for ref in group or []})
    return {who: str(voice).strip() for who, voice in voices.items() if is_clone(voice)}


def check_film_voices(before: dict[str, Any], after: dict[str, Any]) -> None:
    """``CloneRefused`` when an edit (dumped projects) gives a film a cloned voice and its editor may not. A cloned
    voice that stays where the person put it is no new one."""
    had = film_clones(before)
    if all(had.get(who) == voice for who, voice in film_clones(after).items()):
        return
    request, by_writer = _FILM_EDITOR.get()
    if by_writer:
        _refuse(request, "lead", WRITER_REFUSED_MESSAGE)
    require_clone_allowed(request)


# ---------------------------------------------------------------------------
# AI tag in WAV files
# ---------------------------------------------------------------------------

def _chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    pos, chunks = 12, []
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        (size,) = struct.unpack_from("<I", data, pos + 4)
        body = data[pos + 8:pos + 8 + size]
        chunks.append((cid, body))
        pos += 8 + size + (size & 1)
    return chunks


def _info_chunk(fields: dict[bytes, str]) -> bytes:
    out = bytearray(b"INFO")
    for key, value in fields.items():
        raw = value.encode("utf-8") + b"\x00"
        out += key + struct.pack("<I", len(raw)) + raw + (b"\x00" if len(raw) & 1 else b"")
    return bytes(out)


def tag_settings(fields: dict[str, Any]) -> dict[str, Any]:
    """The tag JSON: given fields plus ``machine_generated`` and ``clonedVoice``, always true."""
    settings = {k: v for k, v in fields.items() if v not in (None, "")}
    settings["machine_generated"] = True
    settings["clonedVoice"] = True
    return settings


def tag_wav(data: bytes, fields: dict[str, Any], software: str) -> bytes:
    """``data`` with any old ``LIST`` chunk replaced by ours, placed before ``data``."""
    chunks = [(cid, body) for cid, body in _chunks(data) if cid != b"LIST"]
    comment = TAG_PREFIX + json.dumps(tag_settings(fields), ensure_ascii=False, separators=(",", ":"))
    info = (b"LIST", _info_chunk({b"ISFT": software, b"ICMT": comment}))
    at = next((i for i, (cid, _b) in enumerate(chunks) if cid == b"data"), len(chunks))
    chunks.insert(at, info)
    body = bytearray(b"WAVE")
    for cid, chunk in chunks:
        body += cid + struct.pack("<I", len(chunk)) + chunk + (b"\x00" if len(chunk) & 1 else b"")
    return b"RIFF" + struct.pack("<I", len(body)) + bytes(body)


def read_wav_tag(source: Path | bytes) -> dict[str, Any] | None:
    """The ``chaosengine:`` JSON from a WAV file's ``LIST/INFO/ICMT``, or ``None``."""
    try:
        data = source if isinstance(source, bytes) else Path(source).read_bytes()
        chunks = _chunks(data)
    except (OSError, ValueError, struct.error):
        return None
    for cid, body in chunks:
        if cid != b"LIST" or body[:4] != b"INFO":
            continue
        pos = 4
        while pos + 8 <= len(body):
            key = body[pos:pos + 4]
            (size,) = struct.unpack_from("<I", body, pos + 4)
            value = body[pos + 8:pos + 8 + size].rstrip(b"\x00").decode("utf-8", "replace")
            pos += 8 + size + (size & 1)
            if key == b"ICMT" and value.startswith(TAG_PREFIX):
                try:
                    parsed = json.loads(value[len(TAG_PREFIX):])
                except ValueError:
                    return None
                return parsed if isinstance(parsed, dict) else None
    return None


# ---------------------------------------------------------------------------
# Hidden watermark (D-47: yes, cloned voices only, always on)
# ---------------------------------------------------------------------------

WATERMARK_MISSING = (
    "Cloned voices need the watermark component. Download the cloning model again in Voice > Models "
    "to install it."
)


def apply_watermark(path: Path) -> bool:
    """Add the inaudible AudioSeal watermark to the WAV at ``path``, in place. Returns True.

    Every cloned output passes through here before it is tagged and saved. There is no switch: when
    the watermark component is missing this raises, and the cloned speech is not saved.
    """
    from backend_service.voice_client import get_worker  # noqa: PLC0415

    models = voice_env.watermark_model_paths()
    if models is None or not voice_env.watermark_installed():
        raise RuntimeError(WATERMARK_MISSING)
    # The worker reads the mark back before writing and raises if it does not; then nothing is saved.
    get_worker().request("watermark", timeout=600.0, path=str(path),
                         generator=str(models["generator"]), detector=str(models["detector"]))
    return True


def detect_watermark(path: Path) -> dict[str, Any]:
    """``{"probability", "message", "matches"}`` for any audio file (WAV, MP3, AAC ...)."""
    from backend_service.voice_client import get_worker  # noqa: PLC0415

    models = voice_env.watermark_model_paths()
    if models is None or not voice_env.watermark_installed():
        raise RuntimeError(WATERMARK_MISSING)
    if (problem := voice_env.pack_problem()):
        raise RuntimeError(problem)
    reply = get_worker().request("detectWatermark", timeout=600.0, path=str(path), detector=str(models["detector"]))
    return {k: reply.get(k) for k in ("probability", "message", "matches")}


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------

def audit_path() -> Path:
    return voice_env.VOICE_DATA_DIR / "clone-audit.jsonl"


def audit(event: str, **fields: Any) -> None:
    """Append one line; a failure to write never blocks the action."""
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event, **fields}
    try:
        path = audit_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with _AUDIT_LOCK, path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
