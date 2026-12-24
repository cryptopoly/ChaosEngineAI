"""Phase 31: a model download that must not start, and one that loses its connection (MS-03, MS-08, MS-09).

Everything runs in process through the app's own routes, with a throwaway home and model folder and a stand-in Hugging
Face on 127.0.0.1 (``stand_in_hub``): no request leaves the computer, no real model folder is read and no model runs.
The download itself is real: the app's own download process fetches 50 MB of made-up weights.

* **full disk**: a chat, a picture, a clip and a music model larger than the free space are refused at once; the reason
  names the needed and the free space and no file is asked for;
* **lost connection**: the line drops in the middle of a file. The status says that it tries again, the download goes on
  where it stopped once the line is back, and the activity feed names the finished download;
* **the end of the app**: what the app runs when its process ends also ends the download process.

Called from ``scripts/e2e_test_suite.py`` as ``run(cap, suite)``.
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator
from unittest import mock

from e2e_phases.stand_in_hub import StandInHub, partial_bytes, wait_for

PHASE_KEY = 31
ROOT = Path(__file__).resolve().parents[2]
TOKEN = "e2e-model-downloads-token"
MB = 1024 ** 2
GB = 1024 ** 3
SMALL = "acme/Tiny-Chat-MLX-4bit"
LARGE = "acme/Huge-Chat-MLX-4bit"


@contextlib.contextmanager
def _app(repos: dict[str, dict[str, bytes | int]]) -> Iterator[SimpleNamespace]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient

    from backend_service.app import create_app
    from backend_service.helpers import download_retry
    from backend_service.state import ChaosEngineState
    from backend_service.state.downloads import stop_downloads
    from tests.test_backend_service import FakeRuntime, fake_system_snapshot

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.ExitStack() as stack:
        base = Path(tmp)
        hub = StandInHub(repos)
        stack.callback(hub.close)
        stack.enter_context(mock.patch.dict(os.environ, {
            **hub.app_env(), "HOME": str(base), "USERPROFILE": str(base), "HF_HUB_CACHE": str(base / "hub"),
            "CHAOSENGINE_EXTRA_HUB_DIRS": "", "HF_TOKEN": "",
        }))
        for name in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_OFFLINE"):
            os.environ.pop(name, None)
        stack.enter_context(hub.reads())
        stack.enter_context(mock.patch.object(download_retry, "PAUSES_S", (0.2,) * 300))
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot, library_provider=lambda: [],
            settings_path=base / "settings.json", benchmarks_path=base / "benchmarks.json",
            chat_sessions_path=base / "chats.json",
        )
        state.runtime = FakeRuntime()
        stack.callback(stop_downloads, state)
        with mock.patch("atexit.register") as at_exit:
            app = create_app(state=state, api_token=TOKEN)
        client = TestClient(app, base_url="http://127.0.0.1")
        client.headers["Authorization"] = f"Bearer {TOKEN}"

        def record(repo: str) -> dict[str, Any]:
            rows = client.get("/api/models/download/status").json()["downloads"]
            return next((row for row in rows if row["repo"] == repo), {})

        def end() -> None:
            """What the app itself runs when its process ends."""
            for call in at_exit.call_args_list:
                if call.args[0].__module__ == "backend_service.app":
                    call.args[0]()

        yield SimpleNamespace(client=client, hub=hub, state=state, record=record, cache=base / "hub", end=end)


def _full_disk() -> tuple[str, str, dict[str, Any]]:
    from backend_service.catalog import IMAGE_MODEL_FAMILIES, MUSIC_MODEL_FAMILIES, VIDEO_MODEL_FAMILIES
    from backend_service.helpers.images import _image_repo_allow_patterns
    from backend_service.helpers.video import _video_repo_allow_patterns
    from backend_service.state.downloads import music_repo_allow_patterns

    repos: dict[str, dict[str, bytes | int]] = {LARGE: {"config.json": b"{}", "model.safetensors": 30 * GB}}
    asks = {"chat": ("/api/models/download", LARGE)}
    for kind, families, patterns_of, path in (
        ("picture", IMAGE_MODEL_FAMILIES, _image_repo_allow_patterns, "/api/images/download"),
        ("clip", VIDEO_MODEL_FAMILIES, _video_repo_allow_patterns, "/api/video/download"),
        ("music", MUSIC_MODEL_FAMILIES, music_repo_allow_patterns, "/api/models/download"),
    ):
        # The first row whose download is a list of files, each 10 GB large on the stand-in Hub.
        repo = next(
            row["repo"] for family in families for row in family["variants"]
            if patterns_of(row["repo"]) and not (row.get("licence") or {}).get("territoryRestricted")
        )
        repos[repo] = {pattern.replace("*", "x"): 10 * GB for pattern in patterns_of(repo)}
        asks[kind] = (path, repo)
    reasons: dict[str, str] = {}
    with _app(repos) as app, \
         mock.patch("shutil.disk_usage", return_value=SimpleNamespace(total=99 * GB, used=97 * GB, free=2 * GB)):
        for kind, (path, repo) in asks.items():
            answer = app.client.post(path, json={"repo": repo})
            record = answer.json().get("download") or {}
            reasons[kind] = str(record.get("error") or answer.json().get("detail") or "")
            if record.get("state") != "failed" or "2.0 GB is free on the disk" not in reasons[kind]:
                return "fail", (
                    f"the {kind} model {repo} was not refused for want of space: "
                    f"HTTP {answer.status_code} {record or answer.text}"
                ), {}
        if app.hub.served:
            return "fail", f"files were asked for on a full disk: {app.hub.served}", {}
    if "needs 30.0 GB" not in reasons["chat"]:
        return "fail", f"the reason does not name the needed space: {reasons['chat']}", {}
    return "pass", "", {"kinds": sorted(reasons), "reason": reasons["chat"][:90]}


def _lose_the_line(app: SimpleNamespace, at: int) -> str | None:
    """Start the small model and drop the connection once ``at`` bytes are here. What went wrong, or None."""
    app.hub.hold_after = at
    started = app.client.post("/api/models/download", json={"repo": SMALL}).json().get("download") or {}
    if started.get("state") != "downloading":
        return f"the download did not start: {started}"
    if not wait_for(lambda: partial_bytes(app.cache) >= at):
        return f"the first {at // MB} MB did not arrive: {app.record(SMALL)}"
    return None


def _lost_connection() -> tuple[str, str, dict[str, Any]]:
    weights = os.urandom(MB) * 50
    with _app({SMALL: {"config.json": b"{}", "model.safetensors": weights}}) as app:
        wrong = _lose_the_line(app, 40 * MB)
        if wrong:
            return "fail", wrong, {}
        app.hub.cut()
        if not wait_for(lambda: app.record(SMALL).get("retrying")):
            return "fail", f"the status does not say that it tries again: {app.record(SMALL)}", {}
        if app.record(SMALL)["state"] != "downloading":
            return "fail", f"a lost connection ended the download: {app.record(SMALL)}", {}
        app.hub.restore()
        if not wait_for(lambda: app.record(SMALL)["state"] != "downloading"):
            return "fail", f"the download did not go on: {app.record(SMALL)}", {}
        if app.record(SMALL)["state"] != "completed" or app.record(SMALL).get("retrying"):
            return "fail", f"the download did not finish: {app.record(SMALL)}", {}
        again = [first for name, first in app.hub.served if name == "model.safetensors"][-1]
        if again <= 0:
            return "fail", "the file was fetched from its start again", {}
        found = next(app.cache.glob("models--*/snapshots/*/model.safetensors"), None)
        if found is None or found.read_bytes() != weights:
            return "fail", "the finished file is not what the Hub holds", {}
        if not any(item["title"] == "Download finished" and SMALL in item["detail"] for item in app.state.activity):
            return "fail", f"the activity feed does not name the finished download: {list(app.state.activity)[:3]}", {}
        return "pass", "", {"resumedAtMb": again // MB}


def _app_ends() -> tuple[str, str, dict[str, Any]]:
    with _app({SMALL: {"config.json": b"{}", "model.safetensors": os.urandom(MB) * 50}}) as app:
        wrong = _lose_the_line(app, 40 * MB)
        if wrong:
            return "fail", wrong, {}
        process = app.state._download_processes[SMALL]
        app.end()
        if process.poll() is None:
            return "fail", f"the download process {process.pid} went on after the end of the app", {}
        return "pass", "", {"exit": process.returncode}


def run(cap: Any, suite: Any):
    phase = suite.PhaseResult(phase=PHASE_KEY, name="Model downloads")
    for name, fn in [
        ("a model larger than the free space is refused with both sizes: chat, picture, clip, music (in process)", _full_disk),
        ("a download waits out a lost connection and goes on where it was (in process, stand-in Hub)", _lost_connection),
        ("the end of the app ends its download process (in process, stand-in Hub)", _app_ends),
    ]:
        phase.checks.append(suite._check(name, fn))
    phase.status = "fail" if any(check.status == "fail" for check in phase.checks) else "pass"
    return phase
