"""E2E phase 0 check for the user's own files: a chat file that cannot be read is kept, chats that cannot be saved are
reported, and a model folder moves whole.

All change files, and a move acts on the model folder of the backend that is asked. So the check never asks the
backend the suite runs against: it starts one of its own, on a free port, whose home folder, model folder and data
folder are all inside a temporary folder, and it stops before writing anything if that backend names any other place.
No model is loaded and nothing is downloaded; the "models" are a few hundred kilobytes of made-up bytes.

* **chat file**: ``chat-sessions.json`` is damaged before the start. A new chat is then saved, and the damaged file must
  still be there, byte for byte, under a new name that ``GET /api/settings/storage/notices`` reports.
* **chats not saved**: a folder takes the chat file's place, so no save can work. ``chatsNotSaved`` of the workspace must
  say so for as long as that lasts, and the first save after it must hold what was written meanwhile.
* **model move**: two models laid out as the Hugging Face cache lays them out move to a new folder. Every file must
  arrive with the same bytes, a link must still be a link, and the old copies must be gone. A file of the user's beside
  the models is neither moved nor deleted, and the answer names it.
* **after the restart** (MS-01): the backend starts again with the new folder. The scan, the model folder list and Disk
  usage name that folder. The folder itself, its parent, a folder beside it and a link to elsewhere cannot be deleted;
  one model can, and the other one stays.

``kept_and_moved(h)`` takes the suite module and returns ``(status, reason, detail)``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DAMAGED = b'[{"id": "e2e-lost", "title": "cut off in the middle of a wri'
START_TIMEOUT_S = 120.0
MOVE_TIMEOUT_S = 60.0


def _python() -> str | None:
    """A Python that can run the backend: this one, or the repository's own environment."""
    if importlib.util.find_spec("uvicorn") and importlib.util.find_spec("fastapi"):
        return sys.executable
    for path in (ROOT / ".venv" / "bin" / "python", ROOT / ".venv" / "Scripts" / "python.exe"):
        if path.exists():
            return str(path)
    return None


def _env(home: Path, port: int, token: str) -> dict[str, str]:
    """This environment without anything that names a model, cache or data folder, and with ``home`` as the home."""
    drop = ("HF_", "HUGGING", "TRANSFORMERS_", "XDG_", "CHAOSENGINE")
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith(drop)}
    return env | {
        "HOME": str(home), "USERPROFILE": str(home),
        "APPDATA": str(home / "AppData" / "Roaming"), "LOCALAPPDATA": str(home / "AppData" / "Local"),
        "HF_HOME": str(home / ".cache" / "huggingface"), "HF_HUB_OFFLINE": "1",
        "CHAOSENGINE_HOST": "127.0.0.1", "CHAOSENGINE_PORT": str(port), "CHAOSENGINE_API_TOKEN": token,
        "PYTHONPATH": str(ROOT),
    }


def _model(hub: Path, name: str, data: bytes) -> None:
    """One model as the Hugging Face cache keeps it: the bytes in ``blobs`` and a link to them in ``snapshots``."""
    repo = hub / f"models--e2e--{name}"
    snapshot = repo / "snapshots" / "abc123"
    for folder in (repo / "blobs", repo / "refs", snapshot):
        folder.mkdir(parents=True)
    (repo / "refs" / "main").write_text("abc123", encoding="utf-8")
    (repo / "blobs" / "e2eblob").write_bytes(data)
    try:
        os.symlink(os.path.join("..", "..", "blobs", "e2eblob"), snapshot / "model.gguf")
    except OSError:  # Windows without the right to make links: the cache then holds a plain file here
        (snapshot / "model.gguf").write_bytes(data)


def _files(root: Path) -> dict[str, tuple[bool, bytes]]:
    """Every file under ``root``: whether it is a link, and its bytes."""
    return {path.relative_to(root).as_posix(): (path.is_symlink(), path.read_bytes())
            for path in root.rglob("*") if path.is_file()}


def kept_and_moved(h: Any = None) -> tuple[str, str, dict[str, Any]]:
    python = _python()
    if python is None:
        return "skip", "no Python here can run the backend", {}
    with tempfile.TemporaryDirectory(prefix="chaosengine-e2e-", ignore_cleanup_errors=True) as tmp:
        base = Path(tmp).resolve()
        home = base / "home"
        data, hub = home / ".chaosengine", home / ".cache" / "huggingface" / "hub"
        data.mkdir(parents=True)
        (data / "chat-sessions.json").write_bytes(DAMAGED)
        _model(hub, "one", b"GGUF" + b"one" * 100_000)
        _model(hub, "two", b"GGUF" + b"two" * 50_000)
        (hub / "my-notes.txt").write_text("not a model", encoding="utf-8")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        token = secrets.token_hex(16)

        def call(method: str, route: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}{route}", method=method, data=None if body is None else json.dumps(body).encode(),
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=30) as answer:
                    return json.load(answer)
            except urllib.error.HTTPError as exc:
                raise AssertionError(f"{method} {route}: HTTP {exc.code} {exc.read()[:200]!r}") from exc

        log = base / "backend.log"
        detail: dict[str, Any] = {}
        # Twice, as a person who moved the models: the desktop shell gives the second start the new folder in HF_HOME.
        for steps, env in ((_scenario, {}), (_after_restart, {"HF_HOME": str(base / "new models")})):
            with log.open("wb") as out:
                # Its own session: if the suite goes away, the backend's clean-up ends its own process group only.
                backend = subprocess.Popen(
                    [python, "-m", "backend_service.app"], cwd=ROOT, env=_env(home, port, token) | env,
                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    status, reason, found = steps(call, backend, base, data, hub, log)
                finally:
                    backend.terminate()
                    try:
                        backend.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        backend.kill()
                        backend.wait()
            detail |= found
            if status != "pass":
                break
        return status, reason, detail


def _started_apart(call: Any, backend: Any, base: Path, log: Path) -> str | None:
    """Waits until this backend answers. Why not to go on: it did not start, or it owns a folder outside ``base``."""
    give_up = time.monotonic() + START_TIMEOUT_S
    while True:
        try:
            storage = call("GET", "/api/settings/storage")
            break
        except (OSError, AssertionError) as exc:
            if backend.poll() is not None or time.monotonic() > give_up:
                return f"the check's own backend did not start: {exc}; {log.read_text(errors='replace')[-300:]}"
            time.sleep(0.3)
    owns = [storage["effectiveHubPath"], call("GET", "/api/settings/storage/notices")["dataFolder"]["path"]]
    outside = [path for path in owns if base not in Path(path).resolve().parents]
    if outside:
        return f"stopped before changing anything: the backend uses {outside}, not the temporary folder"
    return None


def _after_restart(call: Any, backend: Any, base: Path, data: Path, hub: Path, log: Path) -> tuple[str, str, dict[str, Any]]:
    problem = _started_apart(call, backend, base, log)
    if problem:
        return "fail", problem, {}
    moved = base / "new models" / "hub"
    one, two = moved / "models--e2e--one", moved / "models--e2e--two"
    call("POST", "/api/models/rescan")
    give_up = time.monotonic() + MOVE_TIMEOUT_S
    while (workspace := call("GET", "/api/workspace"))["libraryStatus"] != "ready":
        if time.monotonic() > give_up:
            return "fail", f"the scan after the move did not end in {MOVE_TIMEOUT_S:.0f} s", {}
        time.sleep(0.2)
    listed = {Path(item["path"]) for item in workspace["library"] if not item["broken"]}
    folder = next(entry for entry in workspace["settings"]["modelDirectories"] if entry["id"] == "hf-cache")
    if listed != {one, two} or Path(folder["realPath"] or "") != moved:
        return "fail", f"after the move the library holds {sorted(map(str, listed))} from {folder['realPath']}", {}
    usage = {entry["path"]: entry["sizeBytes"] for entry in call("GET", "/api/diagnostics/storage-top")["entries"]}
    if set(usage) != {str(one), str(two)} or min(usage.values()) < 100_000:
        return "fail", f"Disk usage after the move: {usage}", {}

    beside = base / "new models" / "beside"
    beside.mkdir()
    refuse = [moved, moved.parent, beside]
    try:
        os.symlink(beside, moved / "elsewhere", target_is_directory=True)
        refuse.append(moved / "elsewhere")
    except OSError:  # Windows without the right to make links
        pass
    for path in refuse:
        try:
            call("POST", "/api/models/delete", {"path": str(path)})
        except AssertionError as exc:
            if "HTTP 400" in str(exc) and path.exists():
                continue
        return "fail", f"deleting {path} was not refused, or it is gone", {}
    call("POST", "/api/models/delete", {"path": str(one)})
    if one.exists() or not two.is_dir():
        return "fail", f"deleting one model left {sorted(path.name for path in moved.iterdir())}", {}
    return "pass", "", {"refused": len(refuse)}


def _scenario(call: Any, backend: Any, base: Path, data: Path, hub: Path, log: Path) -> tuple[str, str, dict[str, Any]]:
    # Nothing is written until this backend says that everything it owns is in the temporary folder.
    problem = _started_apart(call, backend, base, log)
    if problem:
        return "fail", problem, {}

    # 1. The chat file that cannot be read.
    chat = call("POST", "/api/chat/sessions", {"title": "e2e after the damage"})["session"]["id"]
    call("PATCH", f"/api/chat/sessions/{chat}", {"messages": [{"role": "user", "text": "hello"}]})  # an empty chat is not saved
    kept = [path for path in data.glob("chat-sessions*") if path.read_bytes() == DAMAGED]
    if len(kept) != 1 or kept[0].name == "chat-sessions.json":
        return "fail", f"the unreadable chat file was not set aside: {sorted(p.name for p in data.glob('chat-*'))}", {}
    notices = call("GET", "/api/settings/storage/notices")["notices"]
    if not any(n["kind"] == "unreadable" and Path(n["path"]).name == kept[0].name for n in notices):
        return "fail", f"the kept chat file is not reported: {notices}", {}
    if "e2e after the damage" not in (data / "chat-sessions.json").read_text(encoding="utf-8"):
        return "fail", "the chat made after the damage was not saved", {}

    # 2. Chats that cannot be saved.
    file = data / "chat-sessions.json"
    unsaved = lambda: call("GET", "/api/workspace").get("chatsNotSaved")  # noqa: E731
    said = [unsaved()]
    file.unlink()
    (file / "in the way").mkdir(parents=True)
    call("PATCH", f"/api/chat/sessions/{chat}", {"title": "e2e while the disk is full"})
    said += [unsaved(), unsaved()]
    (file / "in the way").rmdir()
    file.rmdir()
    call("PATCH", f"/api/chat/sessions/{chat}", {"pinned": True})
    said.append(unsaved())
    if said != [False, True, True, False]:
        return "fail", f"chatsNotSaved before, during (twice) and after saves that cannot work: {said}", {}
    if "e2e while the disk is full" not in file.read_text(encoding="utf-8"):
        return "fail", "what was written while chats could not be saved is not in the next save", {}

    # 3. The model folder.
    before = _files(hub)
    mine = {"my-notes.txt": before.pop("my-notes.txt")}
    target = base / "new models"
    call("POST", "/api/settings/storage/move", {"destinationPath": str(target), "deleteSourceAfter": True})
    give_up = time.monotonic() + MOVE_TIMEOUT_S
    while not (job := call("GET", "/api/settings/storage/move/status"))["done"]:
        if time.monotonic() > give_up:
            return "fail", f"the move did not end in {MOVE_TIMEOUT_S:.0f} s: {job['phase']}", {}
        time.sleep(0.2)
    if job["phase"] != "done" or job["leftBehind"]:
        return "fail", f"the move ended as {job['phase']}: {job['message']} {job['leftBehind']}", {}
    after = _files(target / "hub")
    if after != before:
        wrong = sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
        return "fail", f"these files are not the same after the move: {wrong}", {}
    if _files(hub) != mine or job["notMoved"] != ["my-notes.txt"]:
        return "fail", f"the old folder should hold only the user's own file: {sorted(_files(hub))}, named {job['notMoved']}", {}
    return "pass", "", {"kept": kept[0].name, "filesMoved": len(after), "links": sum(link for link, _ in after.values())}
