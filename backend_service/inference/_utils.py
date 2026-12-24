"""Shared helpers used by inference engines + the controller.

Lives in its own module so submodules (engines, controller pieces) can
import without circling through ``backend_service.inference``'s
``__init__``. Functions here are deliberately small + dependency-free
(stdlib only) so any submodule can import this without dragging the
full package along with it.
"""

from __future__ import annotations

import json
import os
import re
import socket
import time
import urllib.request
from pathlib import Path
from typing import Any

from backend_service.inference._stoppable_request import open_stoppable


def _now_label() -> str:
    """ISO-ish timestamp for ``LoadedModelInfo.loadedAt`` and similar fields."""
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _normalize_message_content(content: Any) -> str:
    """Coerce whatever shape the chat API received into a single text string.

    The OpenAI-style payloads can be a plain string, a list of content
    parts (``[{"type": "text", "text": "…"}, …]``), or even ``None``.
    Concrete engines all want a single string for downstream prompt
    assembly, so do that conversion in one place.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(str(text))
            elif item:
                parts.append(str(item))
        return " ".join(parts)
    return str(content or "")


def _read_text_tail(path: Path | None, limit: int = 40) -> str:
    """Tail the last ``limit`` lines of a log file. Returns empty string on miss."""
    if path is None or not path.exists():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-limit:])


_FATAL_LOG_PATTERNS = re.compile(
    r"fatal error:|Failed to find C compiler|No such file or directory"
    r"|CUDA out of memory|\b\w*Error: ",
)


def _read_log_with_root_cause(
    path: Path | None, limit: int = 40, max_causes: int = 3
) -> str:
    """Tail a log, led by the first lines that look like the root cause.

    Engine start-up failures end in a generic line ("Engine core
    initialization failed") with the real reason many lines above, past
    the tail. Put up to ``max_causes`` earliest fatal-looking lines first,
    then the usual tail. With no match this is exactly ``_read_text_tail``.
    """
    tail = _read_text_tail(path, limit)
    if not tail or path is None:
        return tail
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return tail
    causes: list[str] = []
    for line in lines:
        text = line.strip()
        if (
            text
            and _FATAL_LOG_PATTERNS.search(text)
            and "initialization failed" not in text
            and text not in causes
        ):
            causes.append(text)
            if len(causes) >= max_causes:
                break
    if not causes:
        return tail
    return "Likely cause:\n" + "\n".join(causes) + "\n\nLog tail:\n" + tail


def _append_runtime_note(existing: str | None, extra: str) -> str:
    """Append ``extra`` to ``existing``, deduping if it's already present."""
    if not existing:
        return extra
    if extra in existing:
        return existing
    return f"{existing} {extra}"


def _http_json(
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """POST or GET a JSON request and return the parsed response. ``headers`` are added (an API key)."""
    data = None
    headers = {"Accept": "application/json", **(headers or {})}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        url, data=data, headers=headers, method="POST" if payload is not None else "GET"
    )
    # Only a reply is worth ending when nobody waits for it: the question whether a loading engine is ready goes on.
    asked = urllib.request.urlopen if payload is None else open_stoppable
    with asked(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


# Variables that redirect a child Python's imports or dynamic libraries.
# The Tauri launcher exports several of them for the *embedded* runtime
# (``src-tauri/src/runtime.rs``: PYTHONHOME, PYTHONPATH incl. the extras
# dir, DYLD_*). An interpreter from an isolated venv that inherited them
# would import the app's own mlx / numpy instead of its pinned ones and
# could load mismatched dylibs — defeating the point of the venv.
_IMPORT_REDIRECTING_ENV: tuple[str, ...] = (
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "VIRTUAL_ENV",
    "DYLD_LIBRARY_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
    "LD_LIBRARY_PATH",
    "CHAOSENGINE_EMBEDDED_RUNTIME",
)


def _isolated_child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for a subprocess that runs from its own venv.

    A copy of ``os.environ`` without the import-redirecting variables above,
    plus ``extra``. Everything else (PATH, HOME, HF_HOME, proxy settings,
    ``TENSORFOLD_MEMORY_LIMIT_GB``) is inherited so user configuration still
    reaches the child.
    """
    env = {key: value for key, value in os.environ.items() if key not in _IMPORT_REDIRECTING_ENV}
    if extra:
        env.update(extra)
    return env


def _find_open_port() -> int:
    """Bind ephemeral port + return the chosen number for downstream subprocess use."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def _looks_like_gguf(value: str | None) -> bool:
    """True when ``value`` holds GGUF weights, read from its files rather than its name."""
    from backend_service.helpers.weights_format import looks_like_gguf  # noqa: PLC0415

    return looks_like_gguf(value)


def _resolve_gguf_path(path: str | None, runtime_target: str | None) -> str | None:
    """Find a concrete .gguf file from a path or HF-cache directory.

    When a user loads an HF-cache GGUF repo, the path points to the repo
    directory (e.g. ``models--lmstudio-community--Qwen3.5-9B-GGUF``), not a
    specific file.  We scan for the best .gguf file inside it, excluding
    vision projectors (mmproj): the catalog's pinned ``ggufFile`` when it is
    on disk, else the largest non-projector file (first shard if split).
    """
    for candidate in (path, runtime_target):
        if not candidate:
            continue
        p = Path(candidate)
        from backend_service.helpers.text_gguf import (  # noqa: PLC0415
            ensure_gguf_aliases,
            is_aux_gguf,
            model_gguf_in,
        )

        if p.is_file() and p.suffix.lower() == ".gguf":
            if is_aux_gguf(p.name):
                continue
            return str(p)
        if p.is_dir():
            ensure_gguf_aliases(p)
            # Vision projectors and spec-dec sidecars (mtp- / dflash- / dspark- / eagle3-) are never the model; the
            # memory estimates pick through the same helper.
            chosen = model_gguf_in(p)
            if chosen is not None:
                return str(chosen)
    return None


def _is_local_target(candidate: str | None) -> bool:
    if not candidate:
        return False
    expanded = os.path.expanduser(candidate)
    path = Path(expanded)
    return (
        path.exists()
        or expanded.startswith(("/", "~/", "./", "../"))
        or bool(re.match(r"^[A-Za-z]:[\\/]", expanded))
    )
