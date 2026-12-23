"""PF-16: what the answers the app's window asks for may cost, as counts that a busy computer does not change.

A limit is a little above what was measured and well below what the answer cost before it was put right. When a test
here fails, find what grew before you touch the limit. The page's own budgets: docs/agents/code-quality.md.
"""

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from backend_service.app import ChaosEngineState
from backend_service.helpers.image_artifacts import _save_image_artifact
from backend_service.helpers.video_artifacts import _save_video_artifact
from tests.test_backend_service import FakeRuntime, fake_library, fake_system_snapshot, make_test_client


class _Watch:
    """The programs and threads that the code inside starts, and the files it opens (this thread only)."""

    _on: "_Watch | None" = None
    _hooked = False

    def __enter__(self) -> "_Watch":
        self.programs: list[str] = []
        self.threads: list[str] = []
        self.files: list[str] = []
        self._thread = threading.get_ident()
        if not _Watch._hooked:  # an audit hook stays until Python ends, and hears nothing while no one watches
            sys.addaudithook(_Watch._heard)
            _Watch._hooked = True
        start = threading.Thread.start

        def noted(thread: threading.Thread) -> None:
            if threading.get_ident() == self._thread:
                self.threads.append(thread.name)
            start(thread)

        self._starts = mock.patch.object(threading.Thread, "start", noted)
        self._starts.start()
        _Watch._on = self
        return self

    def __exit__(self, *_error: object) -> None:
        _Watch._on = None
        self._starts.stop()

    @staticmethod
    def _heard(event: str, args: tuple) -> None:
        watch = _Watch._on
        if watch is None or threading.get_ident() != watch._thread:
            return
        if event == "subprocess.Popen":
            watch.programs.append(str(args[0]))
        elif event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):  # a number is a pipe to a program
            path = os.fsdecode(args[0])
            if not path.startswith(("/proc/", "/sys/", "/dev/")):  # Linux: the system's own figures
                watch.files.append(path)


class WorkspacePollTests(unittest.TestCase):
    """``/api/workspace`` as a window asks for it every five seconds, with 200 chats and 60 models on the disk."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        for n in range(60):
            model = root / "models" / f"model-{n}-4bit"
            model.mkdir(parents=True)
            (model / "config.json").write_text('{"model_type": "llama", "max_position_embeddings": 8192}', encoding="utf-8")
            (model / "model.safetensors").write_bytes(b"\0" * 64)
        words = "word " * 300
        (root / "chats.json").write_text(json.dumps([
            {"id": f"session-{n}", "title": f"Chat {n}", "updatedAt": "2026-12-05 10:00:00", "pinned": False, "model": "Mock",
             "modelRef": "mock/model",
             "messages": [{"id": f"c{n}m{m}", "role": "assistant" if m % 2 else "user", "text": words, "metrics": None} for m in range(12)]}
            for n in range(200)]), encoding="utf-8")
        (root / "settings.json").write_text(json.dumps({"modelDirectories": [
            {"id": "models", "label": "Models", "path": str(root / "models"), "enabled": True}]}), encoding="utf-8")
        hub = mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(root / "hub"), "HUGGINGFACE_HUB_CACHE": str(root / "hub")})
        hub.start()
        self.addCleanup(hub.stop)
        self.state = ChaosEngineState(  # the real system snapshot, runtime and library: they are what costs
            settings_path=root / "settings.json", benchmarks_path=root / "benchmarks.json", chat_sessions_path=root / "chats.json",
            library_cache_path=root / "library.json",
        )
        self.addCleanup(self.state.shutdown)
        self.assertTrue(self.state._library_scan_done.wait(120))

    def test_what_a_poll_carries_starts_and_reads(self) -> None:
        def poll(known: str) -> tuple[dict, int]:
            answer = self.state.page_workspace(known)
            return answer, len(json.dumps(answer).encode())

        first, first_size = poll("new")
        self.assertEqual((len(first["chatRows"]), len(first["library"])), (200, 60))
        # 329 KB, of which 221 KB the model list; with the messages it was 4.1 MB.
        self.assertLess(first_size, 500_000)
        second, _ = poll(first["known"])  # it may still read what is kept from then on
        with _Watch() as watch:
            _, size = poll(second["known"])
        # 20 KB. The chats (50 KB), the 60 models (48 KB) or the model list sent again would each pass this.
        self.assertLess(size, 40_000)
        # vm_stat and pmset on a Mac, none elsewhere. It was five: sysctl too. A program that is started only every few
        # seconds, as top once was, does not show here: test_system.py holds that.
        self.assertLessEqual(len(watch.programs), 2 if sys.platform == "darwin" else 0, watch.programs)
        self.assertEqual(watch.threads, [])  # nor work that this test would not see
        # 13, all about which engines are installed. One file for each model or chat would be 60 or 200 more.
        self.assertLessEqual(len(watch.files), 40, watch.files)


class SavedListTests(unittest.TestCase):
    def test_a_saved_picture_or_clip_is_a_short_entry_in_its_list(self) -> None:
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot, library_provider=fake_library, settings_path=root / "settings.json",
            benchmarks_path=root / "benchmarks.json", chat_sessions_path=root / "chats.json",
        )
        state.runtime = FakeRuntime()
        client = make_test_client(state)
        made = {"modelId": "studio/mock-model-1.0", "modelName": "Mock model 1.0", "prompt": "a pier in the rain " * 10,
                "width": 1024, "height": 768, "seed": 1234567, "createdAt": "2026-12-01T10:00:00Z", "projectId": "project-1",
                "projectName": "Harbour", "shotId": "shot-1"}
        for kind, folder_of, save, media in (
            ("images", "_current_image_outputs_dir", _save_image_artifact, {"imageBytes": bytes(20_000), "imageExtension": "png"}),
            ("video", "_current_video_outputs_dir", _save_video_artifact, {"videoBytes": bytes(20_000), "videoExtension": "webm"}),
        ):
            with self.subTest(kind), mock.patch(f"backend_service.app.{folder_of}", return_value=root / kind):
                for n in range(100):
                    save({**made, **media, "artifactId": f"saved-{n}"}, root / kind)
                answer = client.get(f"/api/{kind}/outputs")
                self.assertEqual(len(answer.json()["outputs"]), 100)
                # About 950 bytes each, 190 of them the prompt. The smallest usable thumbnail is some 2,000 more.
                self.assertLess(len(answer.content), 100 * 1500)


if __name__ == "__main__":
    unittest.main()
