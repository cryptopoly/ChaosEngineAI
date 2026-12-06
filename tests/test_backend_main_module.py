"""`python -m backend_service.app` builds the app once.

The desktop shell starts the backend that way, which runs app.py as ``__main__``. Before the fix the
``backend_service.app`` imports that followed (uvicorn's "backend_service.app:app", helpers that read
DATA_LOCATION) ran the whole module a second time: the app, its state and the overlay guard, about 3 s of
every launch.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_module_run_does_not_import_the_app_module_again(tmp_path: Path) -> None:
    env = dict(os.environ)
    home = str(tmp_path)
    env.update(
        {
            "HOME": home,
            "USERPROFILE": home,
            "APPDATA": str(tmp_path / "AppData" / "Roaming"),
            "LOCALAPPDATA": str(tmp_path / "AppData" / "Local"),
            "CHAOSENGINE_WARM_WORKERS": "0",
        }
    )
    env.pop("CHAOSENGINE_EMBEDDED_RUNTIME", None)
    result = subprocess.run(
        [sys.executable, "-X", "importtime", "-m", "backend_service.app", "--help"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "--port" in result.stdout
    second_imports = [line for line in result.stderr.splitlines() if line.rstrip().endswith("| backend_service.app")]
    assert second_imports == [], second_imports
