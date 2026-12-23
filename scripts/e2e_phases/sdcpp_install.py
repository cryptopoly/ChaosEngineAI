"""Install button for stable-diffusion.cpp (D0297), without installing: what the Setup card is told, and the download.

Called from phase 6 of ``scripts/e2e_test_suite.py`` as ``check(suite)`` and returns the ``(status, reason, detail)``
tuple the suite's ``_check`` helper expects. The backend must offer this computer the build ``sdcpp_release`` picks, or
give a reason; the copy it says is in use must be on the disk; and the pinned archives must still be on GitHub at the
pinned size (only their headers are asked for; without a connection that part is left out and said so).
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent


def _published(url: str, size: int) -> str | None:
    """None when the archive is there at its pinned size, "offline" without a connection, else what is wrong."""
    from backend_service.helpers.hub_http import ssl_context

    try:
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "ChaosEngineAI-e2e"})
        with urllib.request.urlopen(request, timeout=20, context=ssl_context()) as response:  # noqa: S310 - a pinned https address
            found = int(response.headers.get("Content-Length") or 0)
        return None if found == size else f"{url} is {found} bytes, pinned at {size}"
    except urllib.error.HTTPError as exc:
        return f"{url} answered HTTP {exc.code}"
    except OSError:
        return "offline"


def check(suite: Any):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from backend_service import sdcpp_release as release

    code, raw = suite._voice_http("GET", "/api/setup/sdcpp", timeout=60.0)
    if code != 200:
        return "fail", f"GET /api/setup/sdcpp HTTP {code}", {}
    state = json.loads(raw.decode("utf-8"))
    build, reason = release.choose(release.read_host())
    want = (build is not None, reason, build.kind if build else None, build.download_bytes if build else None)
    got = tuple(state.get(key) for key in ("canInstall", "reasonCode", "kind", "downloadBytes"))
    if got != want:
        return "fail", f"offered {got}, this computer gets {want}", {}
    if bool(reason) != bool(state.get("reason")):
        return "fail", f"reason code {reason!r} came with the text {state.get('reason')!r}", {}
    if (state.get("source") is None) != (state.get("path") is None) or (state.get("path") and not Path(state["path"]).is_file()):
        return "fail", f"in use: {state.get('source')!r} at {state.get('path')!r}, which is not a file", {}
    if "phase" not in (state.get("job") or {}):
        return "fail", "the status has no job", {}
    answers = [_published(archive.url, archive.size) for archive in (build.archives if build else ())]
    wrong = [answer for answer in answers if answer and answer != "offline"]
    if wrong:
        return "fail", "; ".join(wrong), {}
    return "pass", "", {"offers": got[2] or reason, "inUse": state["source"],
                        "archives": "not asked, no connection" if "offline" in answers else len(answers)}
