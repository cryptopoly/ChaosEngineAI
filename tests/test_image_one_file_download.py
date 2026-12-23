"""Two picture models that live in one GGUF repo (FLUX 3 Image Klein, 8-bit and 4-bit): each downloads its own file,
and what is on disk is told per model. Nothing is downloaded: the Hub listing and the download process are stand-ins."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from backend_service.helpers import hub_selection
from backend_service.helpers.hf_cache_paths import _hf_repo_cache_dir
from backend_service.helpers.images import _image_model_payloads, _image_repo_allow_patterns

REPO = "leejet/flux-3-image-klein-GGUF"
Q8, Q4 = f"{REPO}-q8", f"{REPO}-q4k"
Q8_FILE, Q4_FILE = "flux3-image-klein-Q8_0.gguf", "flux3-image-klein-Q4_K.gguf"
# The repo as the Hub lists it (2026-12-23): seven sizes.
FILES = [{"path": path, "sizeBytes": size} for path, size in (
    (".gitattributes", 1967), ("README.md", 749), ("flux3-image-klein-Q2_K.gguf", 2277604544),
    ("flux3-image-klein-Q3_K.gguf", 2813385920), ("flux3-image-klein-Q4_0.gguf", 3514023104), (Q4_FILE, 3514023104),
    ("flux3-image-klein-Q5_K.gguf", 4173446336), ("flux3-image-klein-Q6_K.gguf", 4874083520), (Q8_FILE, 6151716032),
)]
GIB = 1024 ** 3


class OneFileCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        cache = mock.patch.dict(os.environ, {"HF_HUB_CACHE": folder.name, "HUGGINGFACE_HUB_CACHE": folder.name})
        cache.start()
        self.addCleanup(cache.stop)
        self.repo_dir = _hf_repo_cache_dir(REPO)
        self.assertTrue(self.repo_dir.is_relative_to(folder.name))  # never the real cache

    def put(self, name: str, size: int = 8) -> Path:
        path = self.repo_dir / "snapshots" / "abc" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"0" * size)
        (self.repo_dir / "refs").mkdir(exist_ok=True)
        (self.repo_dir / "refs" / "main").write_text("abc", encoding="utf-8")
        return path


class DownloadTests(OneFileCase):
    def setUp(self) -> None:
        from tests.test_video_routes import make_client, restore_env

        self.client, folder, before = make_client()
        self.addCleanup(folder.cleanup)
        self.addCleanup(restore_env, before)
        super().setUp()  # after the client, which sets a model folder of its own
        self.state = self.client.app.state.chaosengine
        self.spawned: list[list[str]] = []

    def ask(self, finish: bool = True, free: int = 500 * GIB, **body):
        """The route's answer. The download's worker runs at once, or not at all (``finish`` false: it goes on)."""
        process = mock.Mock(returncode=0)
        process.poll.return_value = process.wait.return_value = 0

        def spawn(repo, _env, _log, *, allow_patterns=None, revision=None):
            self.spawned.append(allow_patterns)
            return process

        def thread(*, target=None, daemon=None, **_):
            runs = finish and getattr(target, "__name__", "") == "_download_worker"
            return mock.Mock(start=target if runs else (lambda: None))

        listing = {"files": FILES, "allFiles": FILES, "totalSizeGb": 27.0}
        with mock.patch("backend_service.helpers.huggingface._hub_repo_files", return_value=listing), \
             mock.patch("backend_service.helpers.huggingface._hf_repo_preflight_size_gb", return_value=27.0), \
             mock.patch("backend_service.helpers.engine_presence.download_refused", return_value=None), \
             mock.patch("shutil.disk_usage", return_value=mock.Mock(free=free)), \
             mock.patch("backend_service.state.downloads._spawn_snapshot_download", side_effect=spawn), \
             mock.patch("backend_service.state.downloads.threading.Thread", side_effect=thread):
            return self.client.post("/api/images/download", json={"repo": REPO, **body})

    def test_each_model_fetches_its_own_file_and_the_bar_is_sized_to_it(self) -> None:
        for model, file, size in ((Q4, Q4_FILE, 3514023104), (Q8, Q8_FILE, 6151716032)):
            with self.subTest(model=model):
                self.put(file)  # what the stand-in process would have brought
                answer = self.ask(modelId=model)
                self.assertEqual(answer.status_code, 200, answer.text)
                self.assertEqual([p for p in self.spawned.pop() if p.endswith(".gguf")], [file])
                self.assertEqual(self.state._downloads[REPO]["file"], file)
                self.assertAlmostEqual(self.state._downloads[REPO]["totalGb"], size / GIB, places=1)

    def test_the_repo_alone_never_fetches_both(self) -> None:
        self.put(Q8_FILE)
        self.ask()
        self.assertEqual([p for p in self.spawned[0] if p.endswith(".gguf")], [Q8_FILE])
        self.assertEqual(_image_repo_allow_patterns(REPO), [Q8_FILE, "*.md", "LICENSE*"])

    def test_the_other_file_waits_for_the_running_download(self) -> None:
        self.ask(finish=False, modelId=Q4)
        refused = self.ask(finish=False, modelId=Q8)
        self.assertEqual(refused.status_code, 409)
        self.assertEqual((self.state._downloads[REPO]["state"], self.state._downloads[REPO]["file"]), ("downloading", Q4_FILE))

    def test_a_pause_counts_the_file_that_was_asked_for(self) -> None:
        self.ask(finish=False, modelId=Q4)
        self.put(Q8_FILE, 64)
        with mock.patch("backend_service.helpers.huggingface._hf_repo_downloaded_bytes", return_value=0) as counted:
            self.client.post("/api/images/download/cancel", json={"repo": REPO})
        self.assertEqual([p for p in counted.call_args.args[1] if p.endswith(".gguf")], [Q4_FILE])

    def test_cancelling_the_second_keeps_the_first(self) -> None:
        first = self.put(Q8_FILE)
        self.ask(finish=False, modelId=Q4)
        self.client.post("/api/images/download/delete", json={"repo": REPO})
        self.assertTrue(first.is_file())
        self.assertNotIn(REPO, self.state._downloads)

    def test_deleting_one_that_failed_before_it_began_keeps_the_first(self) -> None:
        first = self.put(Q8_FILE)
        for note in (None, {"file": Q8_FILE, "files": [Q8_FILE], "before": []}):
            with self.subTest(note=bool(note)):
                if note:
                    hub_selection.write(REPO, note)
                self.ask(free=0, modelId=Q4)  # the disk is full
                record = self.state._downloads[REPO]
                self.assertEqual((record["state"], record["file"]), ("failed", Q4_FILE))
                self.client.post("/api/images/download/delete", json={"repo": REPO})
                self.assertTrue(first.is_file())
                self.assertNotIn(REPO, self.state._downloads)
        # With no failed download in the way the repo goes, as for any other model.
        self.client.post("/api/images/download/delete", json={"repo": REPO})
        self.assertFalse(first.exists())


class OnDiskTests(OneFileCase):
    def rows(self):
        families = _image_model_payloads([], live=False)
        rows = {v["id"]: v for family in families for v in family["variants"]}
        return {key: (rows[model]["availableLocally"], rows[model]["hasLocalData"], rows[model]["onDiskBytes"])
                for key, model in (("q8", Q8), ("q4", Q4))}

    def test_each_model_tells_of_its_own_file(self) -> None:
        nothing = (False, False, None)
        self.assertEqual(self.rows(), {"q8": nothing, "q4": nothing})
        self.put(Q8_FILE, 64)
        self.assertEqual(self.rows(), {"q8": (True, True, 64), "q4": nothing})
        self.put(Q4_FILE, 32)
        self.assertEqual(self.rows(), {"q8": (True, True, 64), "q4": (True, True, 32)})

    def test_unfinished_data_belongs_to_the_file_last_asked_for(self) -> None:
        self.put("README.md")
        unfinished, nothing = (False, True, None), (False, False, None)
        self.assertEqual(self.rows(), {"q8": unfinished, "q4": unfinished})  # nothing says whose it is
        hub_selection.write(REPO, {"file": Q4_FILE, "files": [Q4_FILE, "README.md"], "before": []})
        self.assertEqual(self.rows(), {"q8": nothing, "q4": unfinished})


if __name__ == "__main__":
    unittest.main()
