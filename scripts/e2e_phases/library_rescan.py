"""Scan again (SC-9), through the running backend: a throwaway model folder is added, a file put into it is found by
``POST /api/models/rescan``, and once the folder is gone the model is counted as away instead of vanishing.

``check(suite)`` returns the ``(status, reason, detail)`` tuple of the suite's ``_check``. The folder list the user had
is put back at the end.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

FOLDER_ID, MODEL = "e2e-rescan", "e2e-rescan-probe-Q4_K_M"
SCAN_LIMIT_S, ANSWER_LIMIT_S = 180.0, 5.0


def check(suite: Any, pause: float = 1.0):
    def api(method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        code, raw = suite._voice_http(method, path, body=body, content_type="application/json" if body else None, timeout=60.0)
        try:
            return code, json.loads(raw.decode("utf-8"))
        except ValueError:
            return code, None

    def rescan() -> tuple[str | None, dict[str, Any]]:
        """Press the button twice, then read the workspace until the scan has ended."""
        for press in (1, 2):
            began = time.perf_counter()
            code, answer = api("POST", "/api/models/rescan")
            took = time.perf_counter() - began
            if code != 200 or not isinstance(answer, dict) or "started" not in answer:
                return f"press {press}: HTTP {code} {answer!r}", {}
            if took > ANSWER_LIMIT_S:
                return f"press {press} took {took:.1f} s to answer", {}
        deadline = time.monotonic() + SCAN_LIMIT_S
        while time.monotonic() < deadline:
            code, workspace = api("GET", "/api/workspace")
            if code == 200 and isinstance(workspace, dict) and workspace.get("libraryStatus") == "ready":
                return None, workspace
            time.sleep(pause)
        return f"the scan did not end within {SCAN_LIMIT_S:.0f} s", {}

    def listed(workspace: dict[str, Any]) -> bool:
        return any(item.get("name") == MODEL for item in workspace.get("library") or [])

    code, data = api("GET", "/api/settings")
    folders = ((data or {}).get("settings") or {}).get("modelDirectories") if code == 200 else None
    if not isinstance(folders, list):
        return "fail", f"GET /api/settings HTTP {code}: no modelDirectories", {}
    root = Path(tempfile.mkdtemp(prefix="chaosengine-e2e-rescan-"))
    try:
        entry = {"id": FOLDER_ID, "label": "E2E rescan", "path": str(root), "enabled": True}
        code, _ = api("PATCH", "/api/settings", {"modelDirectories": [*folders, entry]})
        if code != 200:
            return "fail", f"adding a model folder: HTTP {code}", {}
        (root / f"{MODEL}.gguf").write_bytes(b"GGUF" + b"\0" * 64)
        problem, workspace = rescan()
        if problem or not listed(workspace):
            return "fail", problem or "a file added to a watched folder was not found by the scan", {}
        shutil.rmtree(root)
        problem, workspace = rescan()
        away = next((item.get("awayModelCount") for item in (workspace.get("settings") or {}).get("modelDirectories") or []
                     if item.get("id") == FOLDER_ID), None)
        if problem or listed(workspace) or away != 1:
            return "fail", problem or f"a folder that is gone: listed {listed(workspace)}, awayModelCount {away!r} (want 1)", {}
    finally:
        api("PATCH", "/api/settings", {"modelDirectories": folders})
        shutil.rmtree(root, ignore_errors=True)
    return "pass", "", {"folders": len(folders)}
