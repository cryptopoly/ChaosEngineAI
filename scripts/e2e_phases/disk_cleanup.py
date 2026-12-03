"""Phase 28: Settings > Disk clean-up (``/api/cleanup``), which deletes user data.

The route has no dry-run flag: ``GET /api/cleanup/items`` is the list (what a delete may touch) and
``POST /api/cleanup/delete`` takes ids from that list only. Everything here runs in process against a THROWAWAY home:
the storyboard folder, chat-thread file, settings and the two gallery folders are temporary directories, ``HOME`` and
``USERPROFILE`` point at one too, and the real ``~/.chaosengine`` is never read or written. No model runs.

* **list**: seeded projects, a chat thread, a picture and a clip are listed with their sizes; decoys beside them (a file
  outside every data folder, a gallery picture with no metadata, a ``.json`` that is not gallery metadata) are not;
* **hostile ids**: a traversal string, a glob, a path outside the data folders and an id from another kind each come
  back ``not found`` and change nothing on disk or in the list;
* **real delete deletes only what it lists**: ticking some of the listed items removes exactly those (the project folder,
  the thread, the picture and its metadata), reports the bytes the list showed, leaves every unticked item and every
  decoy in place, and a second delete of the same ids is refused as already gone;
* **empty request**: nothing chosen is a 400 and deletes nothing.

One more check asks the running backend (skipped when none answers) for ``GET /api/cleanup/items`` only: it must have
the route and the three groups. The live backend is never asked to delete, because its data folders are the user's.

Called from ``scripts/e2e_test_suite.py`` as ``run(cap, suite)``.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

PHASE_KEY = 28
ROOT = Path(__file__).resolve().parents[2]
TOKEN = "e2e-disk-cleanup-token"


def _write_output(root: Path, kind: str, artifact_id: str, day: str = "2026-11-01") -> Path:
    folder = root / day
    folder.mkdir(parents=True, exist_ok=True)
    ext = "png" if kind == "image" else "mp4"
    media = folder / f"{artifact_id}.{ext}"
    media.write_bytes(b"m" * 500)
    path_key = "imagePath" if kind == "image" else "videoPath"
    (folder / f"{artifact_id}.json").write_text(
        json.dumps({"artifactId": artifact_id, "prompt": f"e2e {artifact_id}", "createdAt": f"{day}T10:00:00Z",
                    path_key: str(media)}), encoding="utf-8")
    return media


def _files_under(*roots: Path) -> set[str]:
    return {str(p) for root in roots for p in root.rglob("*") if p.is_file()}


def _scenario() -> tuple[str, str, dict[str, Any]]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient

    from backend_service.app import create_app
    from backend_service.state import ChaosEngineState
    from backend_service.storyboard import store as store_module
    from tests.test_backend_service import FakeRuntime, fake_library, fake_system_snapshot

    headers = {"Authorization": f"Bearer {TOKEN}"}
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        base = Path(tmp)
        home, images, videos, outside = base / "home", base / "image-outputs", base / "video-outputs", base / "outside"
        for folder in (home, images, videos, outside):
            folder.mkdir()
        stack.enter_context(mock.patch.dict(os.environ, {
            "HOME": str(home), "USERPROFILE": str(home), "CHAOSENGINE_STORYBOARDS_DIR": str(base / "storyboards"),
        }))
        stack.enter_context(mock.patch("backend_service.app._current_image_outputs_dir", return_value=images))
        stack.enter_context(mock.patch("backend_service.app._current_video_outputs_dir", return_value=videos))

        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot, library_provider=fake_library,
            settings_path=base / "settings.json", benchmarks_path=base / "benchmark-history.json",
            library_cache_path=base / "library-cache.json", chat_sessions_path=base / "chat-sessions.json",
        )
        state.runtime = FakeRuntime()
        client = TestClient(create_app(state=state, api_token=TOKEN), base_url="http://127.0.0.1")
        store = store_module.default_store()

        # Seed: two projects, two threads, two pictures and a clip (all listed); decoys (never listed).
        keep_project, drop_project = store.create("E2E keep"), store.create("E2E drop")
        (store.folder(drop_project.id) / "media").mkdir(parents=True, exist_ok=True)
        (store.folder(drop_project.id) / "media" / "blob.bin").write_bytes(b"x" * 1000)
        for thread_id in ("e2e-thread-keep", "e2e-thread-drop"):
            state.chat_sessions.append({
                "id": thread_id, "title": thread_id, "updatedAt": "2026-11-01 10:00:00",
                "messages": [{"role": "user", "text": "hi", "createdAt": 1_790_000_000_000}],
            })
        _write_output(images, "image", "img-keep")
        _write_output(images, "image", "img-drop")
        _write_output(videos, "video", "vid-keep")
        precious = outside / "precious.txt"
        precious.write_text("keep me", encoding="utf-8")
        orphan = images / "2026-11-01" / "orphan.png"
        orphan.write_bytes(b"o" * 50)  # media with no metadata beside it: not a gallery entry
        foreign = images / "notes.json"
        foreign.write_text(json.dumps({"hello": 1}), encoding="utf-8")
        decoys = {str(precious), str(orphan), str(foreign)}

        def items() -> dict[str, Any]:
            resp = client.get("/api/cleanup/items", headers=headers)
            if resp.status_code != 200:
                raise AssertionError(f"GET /api/cleanup/items answered HTTP {resp.status_code}: {resp.text[:160]}")
            return resp.json()

        def delete(code: int = 200, **ids: list[str]) -> dict[str, Any]:
            resp = client.post("/api/cleanup/delete", json=ids, headers=headers)
            if resp.status_code != code:
                raise AssertionError(f"POST /api/cleanup/delete answered HTTP {resp.status_code}, wanted {code}: {resp.text[:160]}")
            return resp.json()

        def ids_of(listing: dict[str, Any]) -> set[str]:
            return {row["id"] for group in listing.values() for row in group}

        def disk() -> set[str]:
            return _files_under(base / "storyboards", images, videos, outside)

        # 1. The list is the dry run: exactly the seeded items, no decoy.
        before_listing = items()
        want = {keep_project.id, drop_project.id, "e2e-thread-keep", "e2e-thread-drop",
                "image:2026-11-01/img-keep.json", "image:2026-11-01/img-drop.json", "video:2026-11-01/vid-keep.json"}
        if ids_of(before_listing) != want:
            return "fail", f"listed {sorted(ids_of(before_listing))}, wanted {sorted(want)}", {}
        if not all(row["bytes"] > 0 for group in before_listing.values() for row in group):
            return "fail", "a listed item has no size", {}
        sizes = {row["id"]: row["bytes"] for group in before_listing.values() for row in group}
        before_disk = disk()
        if not decoys <= before_disk:
            return "fail", "the decoy files were not seeded", {}
        if items() != before_listing or disk() != before_disk:
            return "fail", "listing changed something (it must be read-only)", {}

        # 2. Hostile and foreign ids are refused and change nothing.
        hostile = delete(projects=["../outside", "*", ".."], threads=["../../x", "e2e-*"],
                         outputs=["image:../outside/precious.txt", "image:2026-11-01/orphan.png", "image:notes.json",
                                  "video:2026-11-01/img-drop.json", "/etc/passwd"])
        if hostile["deleted"] != 0 or hostile["refused"] != 10 or hostile["freedBytes"] != 0:
            return "fail", f"hostile ids: {hostile['deleted']} deleted, {hostile['refused']} refused", {}
        if disk() != before_disk or items() != before_listing:
            return "fail", "a hostile id changed the disk or the list", {}

        # 3. A real delete removes exactly the ticked items and reports what the list said.
        ticked = {"projects": [drop_project.id], "threads": ["e2e-thread-drop"], "outputs": ["image:2026-11-01/img-drop.json"]}
        done = delete(**ticked)
        expected_freed = sum(sizes[i] for ids in ticked.values() for i in ids)
        if (done["deleted"], done["refused"]) != (3, 0) or done["freedBytes"] != expected_freed:
            return "fail", f"deleted {done['deleted']}, refused {done['refused']}, freed {done['freedBytes']} of {expected_freed}", {}
        after_listing = items()
        if ids_of(after_listing) != want - {i for ids in ticked.values() for i in ids}:
            return "fail", f"after the delete the list is {sorted(ids_of(after_listing))}", {}
        gone = before_disk - disk()
        allowed = {str(images / "2026-11-01" / "img-drop.png"), str(images / "2026-11-01" / "img-drop.json")}
        project_files = {p for p in before_disk if str(store.folder(drop_project.id)) in p}
        if gone != allowed | project_files:
            return "fail", f"files removed beyond the ticked items: {sorted(gone - allowed - project_files)}", {}
        if disk() - before_disk or not decoys <= disk():
            return "fail", "a decoy or an unticked item was touched", {}
        again = delete(projects=[drop_project.id], threads=["e2e-thread-drop"], outputs=["image:2026-11-01/img-drop.json"])
        if again["deleted"] != 0 or again["refused"] != 3:
            return "fail", "a second delete of the same ids was not refused", {}

        # 4. Nothing chosen is a 400.
        delete(400)
        if disk() - before_disk or items() != after_listing:
            return "fail", "an empty request changed something", {}
        return "pass", "", {"freedBytes": done["freedBytes"], "listed": len(want), "decoysKept": len(decoys)}


def _live(suite: Any) -> tuple[str, str, dict[str, Any]]:
    status, raw = suite._voice_http("GET", "/api/cleanup/items", body=None, content_type=None, timeout=30.0)
    if status == 404:
        return "fail", "the running backend has no /api/cleanup routes (an older build)", {}
    if status != 200:
        return "fail", f"HTTP {status}: {raw[:160]!r}", {}
    data = json.loads(raw.decode("utf-8"))
    if set(data) != {"projects", "threads", "outputs"}:
        return "fail", f"groups are {sorted(data)}", {}
    return "pass", "", {name: len(rows) for name, rows in data.items()}


def run(cap: Any, suite: Any):
    phase = suite.PhaseResult(phase=PHASE_KEY, name="Disk clean-up")

    def _live_check():
        if not cap.backend_reachable:
            return "skip", "backend not reachable", {}
        return _live(suite)

    for name, fn in [
        ("list, hostile ids, a real delete of only the listed and ticked items, and an empty request "
         "(in process, throwaway home)", _scenario),
        ("the running backend lists clean-up items (read-only; nothing is deleted on it)", _live_check),
    ]:
        phase.checks.append(suite._check(name, fn))
    fails = [c for c in phase.checks if c.status == "fail"]
    phase.status = "fail" if fails else ("skip" if all(c.status == "skip" for c in phase.checks) else "pass")
    return phase
