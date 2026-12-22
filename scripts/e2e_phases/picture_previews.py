"""Phase 4 check: saved pictures are listed by address, not carried in the list (M2).

* **in process, on a throwaway outputs folder** (always runs, no model): 40 saved pictures list in under 80 KB, each
  with a ``previewUrl`` address; the address gives a small picture with cache headers, wants the sign-in, and refuses a
  size it does not make; deleting a picture answers without the list;
* **the running backend** (read only, skipped when it has no saved pictures): its list holds addresses too, and the
  newest picture's address answers with a picture.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "e2e-picture-previews-token"
BYTES_PER_ENTRY = 2000


def _list_problem(raw: bytes) -> tuple[str, list[dict[str, Any]]]:
    outputs = json.loads(raw.decode("utf-8")).get("outputs") or []
    inline = [row.get("artifactId") for row in outputs if not str(row.get("previewUrl") or "").startswith("/api/images/outputs/")]
    if inline:
        return f"{len(inline)} of {len(outputs)} entries carry no address, first {inline[0]}", outputs
    return "", outputs


def in_process() -> tuple[str, str, dict[str, Any]]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient
    from PIL import Image

    from backend_service.app import create_app
    from backend_service.helpers import image_artifacts
    from backend_service.state import ChaosEngineState
    from tests.test_backend_service import FakeRuntime, fake_library, fake_system_snapshot

    drawn = io.BytesIO()
    Image.effect_noise((1400, 700), 80).convert("RGB").save(drawn, "PNG")
    with tempfile.TemporaryDirectory() as tmp:
        base, outputs = Path(tmp), Path(tmp) / "outputs"
        outputs.mkdir()
        with mock.patch("backend_service.app._current_image_outputs_dir", return_value=outputs):
            state = ChaosEngineState(
                system_snapshot_provider=fake_system_snapshot, library_provider=fake_library,
                settings_path=base / "settings.json", benchmarks_path=base / "bench.json",
                library_cache_path=base / "library.json", chat_sessions_path=base / "chats.json",
            )
            state.runtime = FakeRuntime()
            client = TestClient(create_app(state=state, api_token=TOKEN), base_url="http://127.0.0.1")
            headers = {"Authorization": f"Bearer {TOKEN}"}
            for index in range(40):
                image_artifacts._save_image_artifact({
                    "artifactId": f"img-{index}", "modelId": "m", "modelName": "M", "prompt": "e2e", "width": 1400, "height": 700,
                    "seed": index, "createdAt": "2026-12-01T10:00:00Z", "imageBytes": drawn.getvalue(), "imageExtension": "png",
                }, outputs)
            listed = client.get("/api/images/outputs", headers=headers)
            problem, rows = _list_problem(listed.content)
            if problem or len(rows) != 40 or len(listed.content) > 40 * BYTES_PER_ENTRY:
                return "fail", problem or f"{len(rows)} entries in {len(listed.content)} bytes", {}
            address = rows[0]["previewUrl"]
            if client.get(address).status_code != 401:
                return "fail", "a picture was sent without the sign-in", {}
            shown = client.get(f"{address}?size=640", headers=headers)
            if shown.status_code != 200 or not shown.headers["content-type"].startswith("image/"):
                return "fail", f"preview HTTP {shown.status_code} {shown.headers.get('content-type')}", {}
            with Image.open(io.BytesIO(shown.content)) as small:
                if max(small.size) != 640:
                    return "fail", f"the small copy is {small.size}", {}
            if "max-age" not in shown.headers.get("cache-control", ""):
                return "fail", "the preview may not be cached", {}
            if client.get(f"{address}?size=99999", headers=headers).status_code != 400:
                return "fail", "an unknown size was not refused", {}
            gone = client.delete("/api/images/outputs/img-0", headers=headers)
            if gone.json() != {"deleted": "img-0"}:
                return "fail", f"delete answered {gone.text[:120]}", {}
            return "pass", "", {"listBytes": len(listed.content), "pictures": len(rows), "previewBytes": len(shown.content)}


def live(suite: Any) -> tuple[str, str, dict[str, Any]]:
    status, raw = suite._voice_http("GET", "/api/images/outputs", timeout=60.0)
    if status != 200:
        return "fail", f"list HTTP {status}: {raw[:160]!r}", {}
    problem, rows = _list_problem(raw)
    if problem:
        return "fail", problem, {}
    if not rows:
        return "skip", "no saved pictures on the running backend", {}
    status, picture = suite._voice_http("GET", rows[0]["previewUrl"], timeout=60.0)
    if status != 200 or not picture:
        return "fail", f"the newest picture's address answered HTTP {status}", {}
    return "pass", "", {"pictures": len(rows), "listBytes": len(raw), "newestPreviewBytes": len(picture)}


def check(suite: Any) -> tuple[str, str, dict[str, Any]]:
    status, reason, detail = in_process()
    if status != "pass":
        return status, reason, detail
    status, reason, running = live(suite)
    # Without saved pictures on the running backend the in-process half still counts.
    return ("pass" if status == "skip" else status), reason, {**detail, "running": running or reason}
