"""Phase 4 checks for picture runs (IMG-02, IMG-03): Cancel names a run, and a batch keeps what is finished.

* **in process, on throwaway folders** (always run, no model): the app's own routes, queue and stable-diffusion.cpp code
  with a small stand-in program in place of ``sd``;
* **the running backend**: Cancel with an id nobody uses answers that there was nothing to stop, for pictures, clips and
  music, so a run that is going on there is not touched.
"""

from __future__ import annotations

import io
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

from e2e_phases.rtx4090_pass import _call

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "e2e-picture-runs-token"
MODEL = "leejet/flux-3-image-klein-GGUF-q8"
WAIT_S = 60.0  # only how long the check may hang before it fails


@contextmanager
def _app(program: Callable[[int, Path], str]) -> Iterator[tuple[Any, Path]]:
    """A client for the app with ``program(seed, output)`` as the Python code that stands in for ``sd``, and its folder."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient

    from backend_service.app import create_app
    from backend_service.sdcpp_image_runtime import SdCppImageEngine
    from backend_service.state import ChaosEngineState
    from tests.test_backend_service import FakeRuntime, fake_library, fake_system_snapshot

    engine = SdCppImageEngine()
    with tempfile.TemporaryDirectory() as tmp:
        base, outputs = Path(tmp), Path(tmp) / "outputs"
        outputs.mkdir()
        with mock.patch("backend_service.app._current_image_outputs_dir", return_value=outputs), \
                mock.patch("backend_service.app.IMAGE_OUTPUTS_DIR", outputs), \
                mock.patch("backend_service.media_artifacts._require_engine"), \
                mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(256.0, 10.0)), \
                mock.patch("backend_service.sdcpp_image_runtime._resolve_sd_binary", return_value=Path("sd")), \
                mock.patch("backend_service.sdcpp_image_runtime.outdated_binary_message", return_value=None), \
                mock.patch.object(engine, "_resolve_gguf_path", return_value="m.gguf"), \
                mock.patch.object(engine, "_resolve_aux_paths", return_value={}), \
                mock.patch.object(engine, "_build_cli_args",
                                  side_effect=lambda **k: [sys.executable, "-c", program(k["seed"], k["output_path"])]):
            state = ChaosEngineState(
                system_snapshot_provider=fake_system_snapshot, library_provider=fake_library,
                settings_path=base / "settings.json", benchmarks_path=base / "bench.json",
                library_cache_path=base / "library.json", chat_sessions_path=base / "chats.json",
            )
            state.runtime = FakeRuntime()
            state.image_runtime = mock.Mock(capabilities=lambda: {},
                                            generate=lambda config: (engine.generate(config), {"activeEngine": "sd.cpp"}))
            yield TestClient(create_app(state=state, api_token=TOKEN), base_url="http://127.0.0.1",
                             headers={"Authorization": f"Bearer {TOKEN}"}), base


def _writes_a_picture(output: Path) -> str:
    from PIL import Image

    drawn = io.BytesIO()
    Image.new("RGB", (64, 64), (30, 90, 160)).save(drawn, "PNG")
    return f"open({str(output)!r}, 'wb').write({drawn.getvalue()!r})"


def _body(**extra: Any) -> dict[str, Any]:
    return {"modelId": MODEL, "prompt": "e2e", "width": 512, "height": 512, "steps": 4, "guidance": 1.0, "seed": 5, **extra}


def _until(ready: Callable[[], Any]) -> None:
    deadline = time.monotonic() + WAIT_S
    while not ready():
        if time.monotonic() > deadline:
            raise RuntimeError("the runs did not reach the expected state in time")
        time.sleep(0.02)


def _cancel_in_process() -> str:
    """What is wrong, or an empty text."""
    go: list[Path] = []

    def program(_seed: int, output: Path) -> str:
        return f"import os, time\nwhile not os.path.exists({str(go[0])!r}): time.sleep(0.02)\n{_writes_a_picture(output)}"

    with _app(program) as (client, base):
        go.append(base / "go")
        answers: dict[str, Any] = {}
        threads: list[threading.Thread] = []

        def start(run: str) -> threading.Thread:
            thread = threading.Thread(target=lambda: answers.update(
                {run: client.post("/api/images/generate", json=_body(runId=run))}))
            thread.start()
            threads.append(thread)
            return thread

        def progress() -> dict[str, Any]:
            return client.get("/api/images/progress").json()["progress"]

        def cancel(run: str) -> bool:
            return client.post("/api/images/cancel", json={"runId": run}).json()["cancelled"]

        try:
            first = start("first")
            _until(lambda: progress()["active"] and progress()["runId"] == "first")
            second = start("second")
            _until(lambda: progress()["queue"]["waiting"])
            if cancel("somebody-else"):
                return "Cancel with an unknown id said that it stopped a run"
            if not cancel("second"):
                return "Cancel did not find the waiting run"
            second.join(WAIT_S)
            if answers["second"].status_code != 409:
                return f"the cancelled run answered HTTP {answers['second'].status_code}"
            if progress()["cancelRequested"]:
                return "cancelling the waiting run stopped the one at work"
            go[0].touch()
            first.join(WAIT_S)
            if answers["first"].status_code != 200 or len(answers["first"].json()["artifacts"]) != 1:
                return f"the run at work answered HTTP {answers['first'].status_code}: {answers['first'].text[:160]}"
            go[0].unlink()
            third = start("third")
            _until(lambda: progress()["active"] and progress()["runId"] == "third")
            if not cancel("third"):
                return "Cancel did not find the run at work"
            third.join(WAIT_S)
            if answers["third"].status_code != 409:
                return f"the run that was stopped answered HTTP {answers['third'].status_code}"
            return ""
        finally:
            go[0].touch()  # nobody waits for ever
            for thread in threads:
                thread.join(WAIT_S)


def cancel_by_run_id(suite: Any) -> tuple[str, str, dict[str, Any]]:
    problem = _cancel_in_process()
    if problem:
        return "fail", problem, {}
    for studio in ("images", "video", "music"):
        code, answer = _call(suite, "POST", f"/api/{studio}/cancel", {"runId": "e2e-no-such-run"})
        if code != 200 or not isinstance(answer, dict) or answer.get("cancelled") is not False:
            return "fail", f"/api/{studio}/cancel with an unknown run id: HTTP {code} {str(answer)[:160]}", {}
    return "pass", "", {}


def batch_with_a_failure(_suite: Any) -> tuple[str, str, dict[str, Any]]:
    def program(seed: int, output: Path) -> str:
        if seed == 8:
            return "print('[ERROR] failed to allocate buffer, size = 9216.00 MiB'); raise SystemExit(1)"
        return _writes_a_picture(output)

    with _app(program) as (client, base):
        answer = client.post("/api/images/generate", json=_body(batchSize=4))
        if answer.status_code != 200:
            return "fail", f"three finished pictures were lost: HTTP {answer.status_code} {answer.text[:200]}", {}
        made = answer.json()["artifacts"]
        if [row["seed"] for row in made] != [5, 6, 7]:
            return "fail", f"the answer holds the pictures {[row['seed'] for row in made]}", {}
        note = made[0].get("runtimeNote") or ""
        if not note.startswith("Only 3 of 4 pictures were made: ") or "not enough memory" not in note:
            return "fail", f"the answer does not say what failed: {note[:200]}", {}
        listed = client.get("/api/images/outputs").json()["outputs"]
        files = sorted(path.suffix for path in (base / "outputs").rglob("*") if path.is_file())
        if len(listed) != 3 or files != [".json"] * 3 + [".png"] * 3:
            return "fail", f"{len(listed)} pictures listed, files {files}", {}
        return "pass", "", {"kept": len(made), "note": note[:120]}
