"""Settings round trip for the colour theme (D0269): ``theme`` light, system, then dark, through ``/api/settings``.

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)`` and returns the ``(status, reason, detail)``
tuple the suite's ``_check`` helper expects. An unknown theme must be refused. The value the user had is put back
at the end.
"""

from __future__ import annotations

import json
from typing import Any


def check(suite: Any):
    def api(method: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        code, raw = suite._voice_http(method, "/api/settings", body=body, content_type="application/json" if body else None, timeout=15.0)
        try:
            return code, json.loads(raw.decode("utf-8"))
        except ValueError:
            return code, None

    def read(data: Any) -> Any:
        return ((data or {}).get("settings") or {}).get("theme") if isinstance(data, dict) else None

    code, data = api("GET")
    original = read(data)
    if code != 200 or original not in ("system", "dark", "light"):
        return "fail", f"GET /api/settings HTTP {code}: theme read {original!r}", {}
    seen: list[str] = []
    try:
        for value in ("light", "system", "dark"):
            code, data = api("PATCH", {"theme": value})
            code2, data2 = api("GET")
            if code != 200 or read(data) != value or read(data2) != value:
                return "fail", f"set {value}: HTTP {code}, patch read {read(data)!r}, get read {read(data2)!r}", {}
            seen.append(value)
        code, _ = api("PATCH", {"theme": "sepia"})
        code2, data2 = api("GET")
        if code != 422 or read(data2) != "dark":
            return "fail", f"an unknown theme: HTTP {code} (want 422), theme then read {read(data2)!r}", {}
    finally:
        api("PATCH", {"theme": original})
    return "pass", "", {"sequence": seen, "restoredTo": original}
