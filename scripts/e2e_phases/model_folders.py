"""E2E check for models in library folders the user added: an image or video model the catalogue calls installed must
name the folder its engine opens.

"Installed" and "can run" used to come from two lookups, so a model in an added folder was offered and then failed
with a Hugging Face "outgoing traffic has been disabled" error. The function takes the suite module ``h`` and returns
``(status, reason, detail)``; it only reads the catalogues.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from e2e_phases.rtx4090_pass import _call


def installed_models_have_a_folder(h: Any) -> tuple[str, str, dict[str, Any]]:
    installed: list[str] = []
    for route in ("/api/images/catalog", "/api/video/catalog"):
        code, body = _call(h, "GET", route, timeout=60.0)
        if code != 200 or not isinstance(body, dict):
            return "fail", f"{route}: HTTP {code}", {}
        for family in body.get("families") or []:
            for row in family.get("variants") or []:
                if not row.get("availableLocally"):
                    continue
                installed.append(str(row.get("id")))
                if not row.get("localPath") or not Path(str(row["localPath"])).is_dir():
                    return "fail", f"{row.get('id')} is called installed, but no folder to open it from was found", {}
    if not installed:
        return "skip", "no image or video model is installed", {}
    return "pass", "", {"installed": len(installed)}
