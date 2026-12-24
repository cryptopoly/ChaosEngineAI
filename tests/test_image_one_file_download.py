"""Two picture models that live in one GGUF repo (FLUX 3 Image Klein, 8-bit and 4-bit): each downloads its own file,
and what is on disk is told per model. Nothing is downloaded: the Hub listing and the download process are stand-ins."""

from __future__ import annotations

import os
import shutil
import tempfile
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


class DownloadCase(OneFileCase):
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


class DownloadTests(DownloadCase):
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
            for asked in ({}, {"modelId": Q4}):
                with self.subTest(note=bool(note), **asked):
                    if note:
                        hub_selection.write(REPO, note)
                    self.ask(free=0, modelId=Q4)  # the disk is full
                    record = self.state._downloads[REPO]
                    self.assertEqual((record["state"], record["file"]), ("failed", Q4_FILE))
                    self.client.post("/api/images/download/delete", json={"repo": REPO, **asked})
                    self.assertTrue(first.is_file())
                    self.assertNotIn(REPO, self.state._downloads)


class DeleteTests(DownloadCase):
    """Delete takes the row's own file, its unfinished data and its download, and nothing of the other row's."""

    PAIRS = ((Q4, Q4_FILE, Q8, Q8_FILE), (Q8, Q8_FILE, Q4, Q4_FILE))

    def fetched(self, name: str) -> tuple[Path, Path]:
        """A finished file as the Hub's client leaves it: a link in the snapshot to a blob (a copy without links)."""
        blob = self.repo_dir / "blobs" / f"blob-{name}"
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(b"0" * 8)
        path = self.put(name)
        path.unlink()
        try:
            path.symlink_to(blob)
        except OSError:  # Windows without the right to make links
            blob.replace(path)
        return path, blob

    def begun(self, model: str, state: str = "downloading") -> tuple[Path, mock.Mock]:
        """An unfinished download of ``model``: its record, note, partial file and process."""
        self.ask(finish=False, modelId=model)
        partial = self.repo_dir / "blobs" / f"part-{model.rsplit('-', 1)[1]}.incomplete"
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(b"0" * 4)
        self.state._downloads[REPO]["state"] = state
        process = mock.Mock(returncode=None)
        process.poll.return_value = None if state == "downloading" else 1
        if state == "downloading":
            self.state._download_processes[REPO] = process
        return partial, process

    def delete(self, model: str, **body: object) -> str:
        answer = self.client.post("/api/images/download/delete", json={"repo": REPO, "modelId": model, **body})
        self.assertEqual(answer.status_code, 200, answer.text)
        return answer.json()["result"]["state"]

    def reset(self) -> None:
        shutil.rmtree(self.repo_dir, ignore_errors=True)
        for held in (self.state._downloads, self.state._download_processes, self.state._download_tokens,
                     self.state._download_cancel):
            held.clear()

    def test_both_installed(self) -> None:
        for model, file, other, other_file in self.PAIRS:
            with self.subTest(delete=model):
                self.reset()
                (gone, gone_blob), (kept, _) = self.fetched(file), self.fetched(other_file)
                self.assertEqual(self.delete(model), "deleted")
                self.assertFalse(gone.is_symlink() or gone.exists() or gone_blob.exists())
                self.assertEqual(kept.stat().st_size, 8)
                self.assertEqual(self.delete(model), "not_found")
                self.assertTrue(kept.is_file())
                self.assertEqual(self.delete(other), "deleted")
                self.assertFalse(self.repo_dir.exists())

    def test_the_other_ones_download_goes_on(self) -> None:
        for model, file, other, other_file in self.PAIRS:
            for state in ("downloading", "cancelled", "failed"):
                with self.subTest(delete=model, other=state):
                    self.reset()
                    installed, blob = self.fetched(file)
                    partial, process = self.begun(other, state)
                    before = dict(self.state._downloads[REPO])
                    self.assertEqual(self.delete(model), "deleted")
                    self.assertFalse(installed.is_symlink() or installed.exists() or blob.exists())
                    process.terminate.assert_not_called()
                    self.assertTrue(partial.is_file())
                    self.assertEqual(self.state._downloads[REPO], before)
                    self.assertFalse(self.state._download_cancel.get(REPO))
                    self.assertEqual(hub_selection.read(REPO)["file"], other_file)
                    # Given up as well, nothing of the repo is left.
                    self.assertEqual(self.delete(other), "deleted")
                    self.assertFalse(self.repo_dir.exists())
                    self.assertNotIn(REPO, self.state._downloads)

    def test_a_download_that_was_only_just_asked_for_goes_on(self) -> None:
        """Before its first file is named there is no note of it on disk, only the app's own record."""
        for model, file, _other, other_file in self.PAIRS:
            with self.subTest(delete=model):
                self.reset()
                installed, _ = self.fetched(file)
                process = mock.Mock()
                self.state._downloads[REPO] = {"repo": REPO, "state": "downloading", "file": other_file}
                self.state._download_processes[REPO] = process
                self.assertEqual(self.delete(model), "deleted")
                self.assertFalse(installed.exists())
                process.terminate.assert_not_called()
                self.assertEqual(self.state._downloads[REPO]["file"], other_file)
                self.assertFalse(self.state._download_cancel.get(REPO))

    def test_nothing_is_left_when_the_other_one_never_began(self) -> None:
        """No room for the 8-bit one, so the 4-bit one is deleted: a README alone would show both as unfinished."""
        self.put("README.md")
        self.fetched(Q4_FILE)
        self.ask(free=0, modelId=Q8)
        self.assertEqual(self.state._downloads[REPO]["state"], "failed")
        self.assertEqual(self.delete(Q4), "deleted")
        self.assertFalse(self.repo_dir.exists())
        rows = {v["id"]: v for f in _image_model_payloads([], live=False) for v in f["variants"]}
        self.assertEqual([rows[model]["hasLocalData"] for model in (Q4, Q8)], [False, False])

    def test_a_download_paused_before_a_restart_stays(self) -> None:
        self.fetched(Q8_FILE)
        partial, _ = self.begun(Q4, "cancelled")
        self.state._downloads.clear()
        self.assertEqual(self.delete(Q8), "deleted")
        self.assertTrue(partial.is_file())
        self.assertEqual(self.delete(Q4), "deleted")
        self.assertFalse(self.repo_dir.exists())

    def test_giving_up_an_unfinished_one_keeps_the_installed_one(self) -> None:
        for model, _file, _other, other_file in self.PAIRS:
            for state in ("downloading", "cancelled", "failed"):
                with self.subTest(delete=model, state=state):
                    self.reset()
                    kept, _ = self.fetched(other_file)
                    partial, process = self.begun(model, state)
                    self.assertEqual(self.delete(model), "deleted")
                    self.assertEqual(process.terminate.called, state == "downloading")
                    self.assertFalse(partial.exists())
                    self.assertTrue(kept.is_file())
                    self.assertNotIn(REPO, self.state._downloads)
                    self.assertIsNone(hub_selection.read(REPO))
                    self.assertIsNone(hub_selection.read_before(self.repo_dir))

    def test_cancel_download_of_an_installed_one_keeps_it(self) -> None:
        """Downloaded again, over a new version or not: only Delete model takes the file that was here before."""
        for beside in (True, False):
            for model, file, _other, other_file in self.PAIRS:
                for state in ("downloading", "cancelled", "failed"):
                    with self.subTest(model=model, beside=beside, state=state):
                        self.reset()
                        kept, _ = self.fetched(file)
                        other = self.fetched(other_file)[0] if beside else None
                        before = kept.parent.name
                        (self.repo_dir / "refs").mkdir(exist_ok=True)
                        (self.repo_dir / "refs" / "main").write_text(before, encoding="utf-8")
                        partial, _ = self.begun(model, state)
                        # Beside the files as well: a restart forgets the record.
                        self.assertEqual(set(hub_selection.read_before(self.repo_dir)), {"hadModel", "hadRevision", "hadVersions"})
                        (self.repo_dir / "refs" / "main").write_text("newer", encoding="utf-8")
                        readme = self.repo_dir / "snapshots" / "newer" / "README.md"
                        readme.parent.mkdir()
                        readme.write_text("new", encoding="utf-8")
                        self.state._downloads[REPO].update(folder=str(self.repo_dir), hadModel=True, hadRevision=before, hadVersions=[before])
                        self.assertEqual(self.delete(model, downloadOnly=True), "deleted")
                        self.assertEqual(kept.stat().st_size, 8)
                        self.assertTrue(other is None or other.is_file())
                        self.assertFalse(partial.exists() or readme.exists())
                        self.assertEqual((self.repo_dir / "refs" / "main").read_text(encoding="utf-8"), before)
                        self.assertNotIn(REPO, self.state._downloads)
                        self.assertEqual(self.delete(model), "deleted")
                        self.assertFalse(kept.is_symlink() or kept.exists())

    def test_cancel_download_keeps_it_in_another_model_folder_too(self) -> None:
        """The drive with the model was connected while it was being fetched again, and the download went on there."""
        self.fetched(Q4_FILE)
        drive = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, drive, ignore_errors=True)
        installed = drive / self.repo_dir.name / "snapshots" / "rev" / Q8_FILE
        installed.parent.mkdir(parents=True)
        installed.write_bytes(b"0" * 8)
        with mock.patch("backend_service.helpers.hf_cache_paths.extra_hub_roots", return_value=[drive]), \
                mock.patch("backend_service.state.downloads.extra_hub_roots", return_value=[drive]):
            self.state._downloads[REPO] = {"repo": REPO, "state": "cancelled", "file": Q8_FILE, "folder": str(installed.parents[2]),
                                           "hadModel": True, "hadRevision": None, "hadVersions": ["rev"]}
            self.assertEqual(self.delete(Q8, downloadOnly=True), "deleted")
        self.assertTrue(installed.is_file())

    def test_cancel_download_of_a_new_one_keeps_the_other_in_its_own_version(self) -> None:
        for model, _file, _other, other_file in self.PAIRS:
            with self.subTest(model=model):
                self.reset()
                kept, _ = self.fetched(other_file)
                (self.repo_dir / "refs").mkdir(exist_ok=True)
                (self.repo_dir / "refs" / "main").write_text("newer", encoding="utf-8")
                partial, _ = self.begun(model)
                self.state._downloads[REPO].update(folder=str(self.repo_dir), hadModel=True, hadRevision=kept.parent.name, hadVersions=[kept.parent.name])
                self.assertEqual(self.delete(model, downloadOnly=True), "deleted")
                self.assertTrue(kept.is_file())
                self.assertFalse(partial.exists())
                self.assertEqual((self.repo_dir / "refs" / "main").read_text(encoding="utf-8"), kept.parent.name)

    def test_cancel_download_after_a_restart_opens_the_other_one_again(self) -> None:
        """The record that is made from the note beside the files says of the version from before what it said."""
        for model, _file, _other, other_file in self.PAIRS:
            for told in (True, False):  # by the note, or by a record from before there was one
                with self.subTest(model=model, told=told):
                    self.reset()
                    kept, _ = self.fetched(other_file)
                    self.begun(model, "cancelled")
                    hub_selection.write_before(self.repo_dir, {"hadModel": True, "hadRevision": "abc", "hadVersions": ["abc"]})
                    newer = self.repo_dir / "snapshots" / "newer" / "README.md"
                    newer.parent.mkdir()
                    newer.write_text("new", encoding="utf-8")
                    (self.repo_dir / "refs" / "main").write_text("newer", encoding="utf-8")
                    record = self.state._downloads.pop(REPO)
                    self.state._paused_downloads_read = False
                    if told:
                        self.client.get("/api/models/download/status")
                    else:
                        self.state._downloads[REPO] = {key: value for key, value in record.items() if not key.startswith("had")}
                    self.assertEqual(self.delete(model, downloadOnly=True), "deleted")
                    self.assertTrue(kept.is_file())
                    self.assertFalse(newer.exists())
                    self.assertEqual((self.repo_dir / "refs" / "main").read_text(encoding="utf-8"), "abc")

    def test_nothing_stays_of_an_unfinished_one_whose_neighbour_was_deleted(self) -> None:
        for model, _file, other, other_file in self.PAIRS:
            with self.subTest(model=model):
                self.reset()
                self.put("README.md")
                self.fetched(other_file)
                self.begun(model, "cancelled")
                self.state._downloads[REPO].update(folder=str(self.repo_dir), hadModel=True, hadRevision="abc", hadVersions=["abc"])
                self.assertEqual(self.delete(other), "deleted")
                self.assertEqual(self.delete(model, downloadOnly=True), "deleted")
                self.assertFalse(self.repo_dir.exists())

    def test_cancel_download_of_one_that_never_began_leaves_the_other_paused_one(self) -> None:
        for model, file, other, other_file in self.PAIRS:
            with self.subTest(model=model):
                self.reset()
                self.put("README.md")
                partial, _ = self.begun(other, "cancelled")
                self.state._downloads[REPO] = {"repo": REPO, "state": "failed", "file": file,
                                               "folder": str(self.repo_dir), "hadModel": True, "hadRevision": "abc", "hadVersions": ["abc"]}
                self.delete(model, downloadOnly=True)
                self.assertTrue(partial.is_file())
                self.assertEqual(hub_selection.read(REPO)["file"], other_file)

    def test_cancel_pressed_as_it_ends_takes_nothing_that_is_whole(self) -> None:
        for model, file, _other, other_file in self.PAIRS:
            for record_of in (file, other_file):
                with self.subTest(model=model, record_of=record_of):
                    self.reset()
                    kept = [self.fetched(name)[0] for name in (file, other_file)]
                    self.state._downloads[REPO] = {"repo": REPO, "state": "completed", "file": record_of, "folder": str(self.repo_dir),
                                                   "hadModel": True, "hadRevision": "old", "hadVersions": ["old"]}
                    older = self.repo_dir / "snapshots" / "old" / "README.md"
                    older.parent.mkdir()
                    older.write_text("old", encoding="utf-8")
                    self.delete(model, downloadOnly=True)
                    self.assertTrue(all(path.is_file() for path in kept))

    def test_cancel_download_of_one_leaves_the_other_ones_download(self) -> None:
        """An older version of each is there and a newer one of the other is on its way: it is not this row's to end."""
        for model, file, other, other_file in self.PAIRS:
            with self.subTest(model=model):
                self.reset()
                kept, _ = self.fetched(file)
                partial, process = self.begun(other)
                self.state._downloads[REPO].update(folder=str(self.repo_dir), hadModel=True, hadRevision="abc", hadVersions=["abc"])
                newer = self.repo_dir / "snapshots" / "newer" / "README.md"
                newer.parent.mkdir()
                newer.write_text("new", encoding="utf-8")
                self.delete(model, downloadOnly=True)
                self.assertTrue(kept.is_file() and partial.is_file() and newer.is_file())
                self.assertTrue((self.repo_dir / hub_selection.BEFORE_NAME).is_file())
                self.assertEqual(self.state._downloads[REPO]["file"], other_file)
                process.terminate.assert_not_called()

    def test_a_model_the_repo_does_not_have_deletes_nothing(self) -> None:
        kept, _ = self.fetched(Q8_FILE)
        answer = self.client.post("/api/images/download/delete", json={"repo": REPO, "modelId": f"{REPO}-q2"})
        self.assertEqual(answer.status_code, 404)
        self.assertTrue(kept.is_file())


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

    def test_neither_model_is_said_to_share_the_others_download(self) -> None:
        for file in (Q8_FILE, Q4_FILE):
            self.put(file)
        rows = {v["id"]: v for family in _image_model_payloads([], live=False) for v in family["variants"]}
        for model, file in ((Q8, Q8_FILE), (Q4, Q4_FILE)):
            self.assertEqual((rows[model]["ownFile"], rows[model]["sharedRepoSiblings"], rows[model]["sharedRepoSiblingIds"]),
                             (file, 0, []))
        # Rows that do use one download still say so, and a repo that is one row's has no file to tell apart.
        self.assertTrue(any(row["sharedRepoSiblings"] and row["ownFile"] is None for row in rows.values()))
        self.assertIsNone(rows["leejet/Ideogram-4.6-dev-GGUF-q4km"]["ownFile"])

    def test_unfinished_data_belongs_to_the_file_last_asked_for(self) -> None:
        self.put("README.md")
        unfinished, nothing = (False, True, None), (False, False, None)
        self.assertEqual(self.rows(), {"q8": unfinished, "q4": unfinished})  # nothing says whose it is
        hub_selection.write(REPO, {"file": Q4_FILE, "files": [Q4_FILE, "README.md"], "before": []})
        self.assertEqual(self.rows(), {"q8": nothing, "q4": unfinished})


if __name__ == "__main__":
    unittest.main()
