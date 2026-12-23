"""E2E check for "Install GPU runtime again" in Settings > Diagnostics: what its question and its card read from the app.

Called from phase 5 of ``scripts/e2e_test_suite.py`` as ``check(suite)`` and returns the ``(status, reason, detail)`` tuple
the suite's ``_check`` helper expects. It only reads: a real install downloads about 2.5 GB, so none is started. The
button, the question before it and the way through an install are in ``e2e/tests/86-gpu-runtime-again.spec.ts``, with a
stand-in for the install.
"""

from __future__ import annotations

import json
from typing import Any

PHASES = {"idle", "preflight", "downloading", "verifying", "done", "error"}


def check(suite: Any) -> tuple[str, str, dict[str, Any]]:
    def read(path: str) -> dict[str, Any]:
        code, raw = suite._voice_http("GET", path, timeout=15.0)
        if code != 200:
            raise RuntimeError(f"GET {path} HTTP {code}")
        return json.loads(raw.decode("utf-8"))

    info = read("/api/setup/gpu-bundle-info")
    job = read("/api/setup/install-gpu-bundle/status")
    if not info.get("approxDownloadBytes") or "targetDir" not in info:
        return "fail", f"the question has no size or folder to name: {info}", {}
    if job.get("phase") not in PHASES or not isinstance(job.get("attempts"), list) or "message" not in job:
        return "fail", f"the card cannot show this job: {job}", {}
    if info["targetDir"] is None:
        return "skip", "no folder for the GPU runtime on this computer, so the button is not offered", {}
    packages = {str(row.get("label")) for row in info.get("packages") or []}
    if not {"diffusers", "transformers"} <= packages:
        return "fail", f"the install would not bring diffusers and transformers: {sorted(packages)}", {}
    return "pass", "", {"downloadBytes": info["approxDownloadBytes"], "phase": job["phase"], "packages": len(packages)}
