"""E2E check for D0297: what the screens are told about stable-diffusion.cpp before and after it is installed.

The Image, Video, upscale and film screens read one answer: ``engineMissing`` on each model, on its recommendation and
on the upscaler. This check takes that answer through a whole install without a restart in between:

1. no program, and a build for this computer: the models say what the install downloads and how much space it needs,
   and stay recommended with that note;
2. installed: nothing is missing any more, the upscaler is ready, and the recommendations are the same models;
3. removed again: as in 1;
4. a person's own build that is too old for one of the models: that one offers the install, the others run;
5. an own build that does not start: as in 1, and the status names it;
6. a computer with no build: the reason instead, no install, and none of these models recommended.

An install changes files, so the check never asks the backend the suite runs against. It runs the app in a process of
its own whose home folder is a temporary one, with a made-up archive of a few bytes in place of the download, and with
the program's own two start checks answered for it. Nothing is downloaded and no model runs.

``before_and_after(h)`` takes the suite module and returns ``(status, reason, detail)``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
_RESULT = "E2E-RESULT "


def _python() -> str | None:
    """A Python that can run the app: this one, or the repository's own environment."""
    if importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"):
        return sys.executable
    return next((str(path) for path in (ROOT / ".venv/bin/python", ROOT / ".venv/Scripts/python.exe") if path.exists()), None)


def before_and_after(h: Any = None) -> tuple[str, str, dict[str, Any]]:
    python = _python()
    if python is None:
        return "skip", "no Python here can run the app", {}
    with tempfile.TemporaryDirectory(prefix="chaosengine-e2e-", ignore_cleanup_errors=True) as home:
        # Nothing that names a model, cache or data folder of the person whose computer this is.
        drop = ("HF_", "HUGGING", "TRANSFORMERS_", "XDG_", "CHAOSENGINE")
        env = {key: value for key, value in os.environ.items() if not key.upper().startswith(drop)}
        env |= {"HOME": home, "USERPROFILE": home, "APPDATA": home, "LOCALAPPDATA": home, "HF_HUB_OFFLINE": "1",
                "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"}
        done = subprocess.run([python, str(Path(__file__).resolve()), home], cwd=home, env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    line = next((line for line in done.stdout.splitlines() if line.startswith(_RESULT)), None)
    if line is None:
        return "fail", f"the check's own app ended with code {done.returncode}: {(done.stderr or done.stdout)[-400:]}", {}
    status, reason, detail = json.loads(line[len(_RESULT):])
    return status, reason, detail


# --- in the check's own process ---------------------------------------------------------------------------------------


class _Archive(io.BytesIO):
    """The made-up archive as the answer to the download request."""

    status = 200


def _stand_in(release: Any, installer: Any) -> Any:
    """Make the installer fetch a made-up archive and take its program as one that starts. Returns its build."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as bundle:
        bundle.writestr(release.program_name(), b"made up for a check")
        bundle.writestr("stable-diffusion.cpp.txt", b"MIT")
    raw = data.getvalue()
    build = release.Build("metal" if sys.platform == "darwin" else "vulkan", "GPU",
                          (release.Archive("e2e.zip", len(raw), hashlib.sha256(raw).hexdigest()),))
    installer._open = lambda _request, timeout: _Archive(raw)  # noqa: ARG005
    answers = {"--version": f"commit {release.REF[:7]}", "--list-devices": "GPU0\tA graphics card\nCPU\tA processor"}
    release.run_program = lambda program, flag, _timeout: subprocess.CompletedProcess([str(program), flag], 0, answers[flag], "")
    return build


def _answers(client: Any) -> dict[str, Any]:
    """What the screens are told now: each model's gap, the recommended models, and the upscaler."""
    from backend_service.helpers.engine_presence import engine_of

    gaps: dict[str, Any] = {}
    picks: dict[str, str] = {}
    noted: list[Any] = []
    for route in ("/api/images/catalog", "/api/video/catalog"):
        for family in client.get(route).raise_for_status().json()["families"]:
            for row in family["variants"]:
                ours = engine_of(row) == "sdcpp"
                if ours:
                    gaps[row["id"]] = row["engineMissing"]
                for pick in row.get("advice") or []:
                    picks[f"{route} {pick['job']} {pick['pick']}"] = row["id"]
                    if ours:
                        noted.append(pick.get("engineMissing"))
    return {"gaps": gaps, "picks": picks, "noted": noted, "upscaler": client.get("/api/images/upscale").raise_for_status().json()}


def _offered(seen: dict[str, Any], build: Any) -> str | None:
    """What is wrong with the answer while the program is missing and can be installed, or None."""
    gaps = [*seen["gaps"].values(), *seen["noted"], seen["upscaler"].get("engineMissing")]
    if not seen["gaps"]:
        return "no model in the catalogues runs on stable-diffusion.cpp"
    for gap in gaps:
        if not gap or not gap["installable"] or gap["reasonCode"]:
            return f"a model or the upscaler does not offer the install: {gap}"
        if (gap["downloadGb"], gap["diskGb"]) != (build.download_bytes / 1e9, build.disk_bytes / 1e9):
            return f"the install names {gap['downloadGb']} GB and {gap['diskGb']} GB of space, not the build's"
        if "Press Install" not in gap["message"]:
            return f"the message does not say what to press: {gap['message']}"
    return "the upscaler says it is ready without its program" if seen["upscaler"]["engineAvailable"] else None


def _scenario(home: Path) -> tuple[str, str, dict[str, Any]]:
    from backend_service import sdcpp_release as release
    from backend_service.routes.setup import sdcpp as installer

    if home not in release.install_root().resolve().parents:
        return "fail", f"stopped before installing anything: the app would use {release.install_root()}", {}
    build = _stand_in(release, installer)
    release.choose = lambda _host: (build, None)

    from fastapi.testclient import TestClient

    from backend_service.app import create_app

    client = TestClient(create_app(api_token="e2e"), base_url="http://127.0.0.1", headers={"Authorization": "Bearer e2e"})
    found = release.resolve()
    if found:
        return "skip", f"another build answers even with an empty home folder: {found[1]}", {}

    before = _answers(client)
    if wrong := _offered(before, build):
        return "fail", f"before the install: {wrong}", {}

    client.post("/api/setup/sdcpp/install").raise_for_status()
    give_up = time.monotonic() + 60
    while (state := client.get("/api/setup/sdcpp").json())["job"]["running"]:
        if time.monotonic() > give_up:
            return "fail", "the install did not end in 60 s", {}
        time.sleep(0.1)
    if state["job"]["phase"] != "done":
        return "fail", f"the install ended as {state['job']['phase']}: {state['job']['error']}", {}
    after = _answers(client)
    left = [name for name, gap in after["gaps"].items() if gap] + [gap for gap in after["noted"] if gap]
    if left or after["upscaler"].get("engineMissing") or not after["upscaler"]["engineAvailable"]:
        return "fail", f"after the install, still said to be missing: {left or 'the upscaler'}", {}
    if after["picks"] != before["picks"]:
        return "fail", f"the install changed the recommendations: {before['picks']} became {after['picks']}", {}

    client.delete("/api/setup/sdcpp").raise_for_status()
    if wrong := _offered(_answers(client), build):
        return "fail", f"after Remove: {wrong}", {}

    own = home / ".chaosengine" / "bin" / ("sd.exe" if os.name == "nt" else "sd")
    own.parent.mkdir(parents=True, exist_ok=True)
    own.write_bytes(b"made up for a check")
    release.run_program = lambda program, _flag, _timeout: subprocess.CompletedProcess([str(program)], 0, "version master-1000-abcdef0", "")
    old = {name: gap for name, gap in _answers(client)["gaps"].items() if gap}
    if [(gap["build"], gap["installable"]) for gap in old.values()] != [(1000, True)]:
        return "fail", f"with an own build that is too old for one model: {old}", {}

    def refuse(*_args: Any) -> Any:
        raise PermissionError("no permission to run it")

    release.run_program = refuse
    own.write_bytes(b"another one, made up for a check")
    if wrong := _offered(_answers(client), build):
        return "fail", f"with an own build that does not start: {wrong}", {}
    named = client.get("/api/setup/sdcpp").json()["brokenOwnBuild"]
    if not named or Path(named).resolve() != own:
        return "fail", f"the own build that does not start is not named: {named}", {}

    release.choose = lambda _host: (None, "unsupported")
    none = _answers(client)
    for gap in [*none["gaps"].values(), none["upscaler"].get("engineMissing")]:
        if not gap or gap["installable"] or gap["reasonCode"] != "unsupported" or release.REASONS["unsupported"] not in gap["message"]:
            return "fail", f"on a computer with no build: {gap}", {}
    if none["noted"]:
        return "fail", "on a computer with no build, one of these models is still recommended", {}
    return "pass", "", {"models": len(before["gaps"]), "recommended": len(before["noted"])}


if __name__ == "__main__":
    print(_RESULT + json.dumps(_scenario(Path(sys.argv[1]).resolve())), flush=True)
    os._exit(0)  # the app's background checks of this computer are not worth waiting for
