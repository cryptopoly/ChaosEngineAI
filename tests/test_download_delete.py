"""Deleting a download touches one model's own folder and nothing else: not a folder beside it, not what a link leads to,
not the model folder itself and not its parent."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend_service.app import create_app
from backend_service.helpers import hub_selection
from backend_service.helpers.hf_cache_paths import prune_stale_partials, publish_model_directories, removable_repo_dir
from backend_service.state import ChaosEngineState, downloads
from tests.test_discovery_layouts import _write_gguf as write_gguf

REPO = "org/model"
NAME = "models--org--model"


def _put(path: Path, size: int = 4, *, whole: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"0" * size)
    if whole:
        write_gguf(path)
    return path


class DeleteTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.hub = self.root / "hf" / "hub"
        self.library = self.root / "library"
        self.other = _put(self.root / "documents" / "letter.txt")
        for folder in (self.hub, self.library):
            folder.mkdir(parents=True)
        env = mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(self.hub)})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("HUGGINGFACE_HUB_CACHE", None)
        self.state = ChaosEngineState(
            library_provider=lambda: [], settings_path=self.root / "settings.json",
            benchmarks_path=self.root / "benchmarks.json", chat_sessions_path=self.root / "chats.json",
        )
        publish_model_directories([{"path": str(self.library)}])
        self.client: TestClient | None = None

    def _link(self, at: Path, to: Path) -> None:
        at.parent.mkdir(parents=True, exist_ok=True)
        try:
            at.symlink_to(to, target_is_directory=True)
        except OSError:
            self.skipTest("this computer lets no program make links")

    def test_only_the_models_own_folder_goes(self) -> None:
        _put(self.hub / NAME / "snapshots" / "rev" / "model.safetensors")
        beside = _put(self.hub / "models--org--model-2" / "snapshots" / "rev" / "model.safetensors")
        self.assertEqual(self.state.delete_download(REPO)["state"], "deleted")
        self.assertFalse((self.hub / NAME).exists())
        self.assertTrue(beside.exists())
        self.assertTrue(self.other.exists())

    def test_a_model_in_a_folder_the_person_added_goes_too(self) -> None:
        _put(self.library / NAME / "snapshots" / "rev" / "model.safetensors")
        self.assertEqual(self.state.delete_download(REPO)["state"], "deleted")
        self.assertFalse((self.library / NAME).exists())
        self.assertTrue(self.library.exists())

    def test_a_link_to_elsewhere_is_refused_and_its_target_stays(self) -> None:
        elsewhere = _put(self.root / "elsewhere" / NAME / "snapshots" / "rev" / "model.safetensors")
        for target in (self.root / "elsewhere" / NAME, self.other.parent):
            with self.subTest(target=target.name):
                self._link(self.hub / NAME, target)
                with self.assertRaises(HTTPException) as refused:
                    self.state.delete_download(REPO)
                self.assertEqual(refused.exception.status_code, 409)
                self.assertIn("is a link to another folder", refused.exception.detail)
                with self.assertRaises(HTTPException):
                    self.state.delete_model_file(REPO, "model.safetensors")
                (self.hub / NAME).unlink()
        self.assertTrue(elsewhere.exists())
        self.assertTrue(self.other.exists())

    def test_a_link_to_another_model_is_refused_as_well(self) -> None:
        other = _put(self.hub / "models--org--other" / "snapshots" / "rev" / "model.safetensors")
        self._link(self.hub / NAME, self.hub / "models--org--other")
        with self.assertRaises(HTTPException):
            self.state.delete_download(REPO)
        self.assertTrue(other.exists())

    def test_the_model_folder_itself_its_parent_and_a_folder_beside_it_are_refused(self) -> None:
        beside = self.root / "beside" / NAME
        beside.mkdir(parents=True)
        for path in (self.hub, self.hub.parent, self.root, self.library, beside, self.hub / "datasets--org--x",
                     self.hub / NAME / "snapshots", self.hub / NAME / "..", self.hub / ".." / NAME):
            with self.subTest(path=str(path)), self.assertRaises(ValueError):
                removable_repo_dir(path)
        self.assertEqual(removable_repo_dir(self.hub / NAME), self.hub / NAME)

    def test_a_cache_that_is_reached_through_a_link_is_still_ours(self) -> None:
        drive = self.root / "drive"
        _put(drive / NAME / "snapshots" / "rev" / "model.safetensors")
        self._link(self.root / "linked-hub", drive)
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(self.root / "linked-hub")}):
            self.assertEqual(self.state.delete_download(REPO)["state"], "deleted")
        self.assertFalse((drive / NAME).exists())

    def test_files_behind_a_link_inside_the_repo_stay(self) -> None:
        repo_dir = self.hub / NAME
        for name in ("small.gguf", "sub/big.gguf"):
            _put(self.root / "elsewhere" / name)
        partial = _put(self.root / "elsewhere" / "blob.x.incomplete")
        os.utime(partial, (1, 1))
        kept = _put(self.root / "elsewhere" / "blob.y.incomplete", 9)
        _put(repo_dir / "snapshots" / "rev" / "own.gguf")
        self._link(repo_dir / "snapshots" / "rev" / "sub", self.root / "elsewhere" / "sub")
        self._link(repo_dir / "blobs", self.root / "elsewhere")
        self.assertEqual(prune_stale_partials(repo_dir), 0)
        self.assertFalse(hub_selection._remove_files(repo_dir, ["sub/big.gguf", "../../../../documents/letter.txt"]))
        hub_selection.remove_partials(repo_dir)
        self.assertTrue(partial.exists() and kept.exists() and self.other.exists())
        self.assertTrue((self.root / "elsewhere" / "sub" / "big.gguf").exists())
        self.assertTrue(hub_selection._remove_files(repo_dir, ["own.gguf"]))

    # -- several copies of one repository ------------------------------------------------------------------------

    def _copy(self, root: Path, kind: str) -> Path:
        """A new copy of the model: ``complete``, ``stub`` (its settings only) or ``cut-off``."""
        shutil.rmtree(root / NAME, ignore_errors=True)
        _put(root / NAME / "snapshots" / "rev" / "config.json")
        if kind == "complete":
            _put(root / NAME / "snapshots" / "rev" / "model.safetensors")
        if kind == "cut-off":
            _put(root / NAME / "blobs" / "abc.1.incomplete")
        return root / NAME

    def _begin(self) -> Path:
        """Press Download while no model folder but the main one is there; the connection fails after a first piece."""
        def spawn(repo: str, _env, log, **_kwargs):
            _put(self.hub / NAME / "blobs" / "new.1.incomplete")
            log.write("refused")
            return mock.Mock(returncode=1, poll=mock.Mock(return_value=1))

        with mock.patch.object(downloads, "_spawn_snapshot_download", side_effect=spawn), \
                mock.patch("backend_service.helpers.huggingface._hf_repo_preflight_size_gb", return_value=1.0), \
                mock.patch("backend_service.helpers.huggingface._hub_repo_files", return_value={"files": [], "allFiles": []}):
            self.state.start_download(REPO, allow_patterns=["*"])
            deadline = time.monotonic() + 30
            while self.state._downloads[REPO]["state"] == "downloading" and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertEqual(self.state._downloads[REPO]["state"], "failed")
        return self.hub / NAME

    def _known(self, state: str, **more: object) -> None:
        self.state._downloads[REPO] = {
            "repo": REPO, "state": state, "progress": 0.0, "downloadedGb": 0.1, "totalGb": 1.0, "error": None, **more,
        }

    def _ask(self, route: str = "models", **body: str):
        if self.client is None:
            self.client = TestClient(create_app(state=self.state, api_token="token"), base_url="http://127.0.0.1")
        return self.client.post(f"/api/{route}/download/delete", json={"repo": REPO, **body}, headers={"Authorization": "Bearer token"})

    def test_a_row_deletes_its_own_copy_and_the_record_never_the_complete_copy(self) -> None:
        for kind in ("stub", "cut-off"):
            for known in ("failed", "cancelled", "downloading", None):
                for here, there in ((self.hub, self.library), (self.library, self.hub)):
                    with self.subTest(kind=kind, known=known, here=here.name):
                        own, other = self._copy(here, kind), self._copy(there, "complete")
                        if known:
                            self._known(known)
                        answer = self._ask(path=str(own))
                        self.assertEqual(answer.json()["result"]["state"], "deleted")
                        self.assertFalse(own.exists())
                        self.assertTrue((other / "snapshots" / "rev" / "model.safetensors").exists())
                        self.assertEqual(self.state.download_status(), [])

    def test_of_two_copies_that_are_not_complete_the_one_of_the_row_goes(self) -> None:
        for here, there in ((self.hub, self.library), (self.library, self.hub)):
            with self.subTest(here=here.name):
                own, other = self._copy(here, "cut-off"), self._copy(there, "cut-off")
                self._known("failed")
                self._ask(path=str(own))
                self.assertFalse(own.exists())
                self.assertTrue((other / "blobs" / "abc.1.incomplete").exists())

    def test_without_a_folder_an_unfinished_download_never_takes_a_complete_copy(self) -> None:
        # The search results, the details window and the command line name the repository only.
        for known in ("failed", "cancelled", "downloading"):
            for here, there in ((self.hub, self.library), (self.library, self.hub)):
                with self.subTest(known=known, here=here.name):
                    own, other = self._copy(here, "stub"), self._copy(there, "complete")
                    self._known(known)
                    self.assertEqual(self._ask().json()["result"]["state"], "deleted")
                    self.assertFalse(own.exists())
                    # The complete one alone: only the record and what the download began go.
                    partial = _put(other / "blobs" / "new.1.incomplete")
                    self._known(known)
                    self.assertEqual(self._ask().json()["result"]["state"], "deleted")
                    self.assertFalse(partial.exists())
                    self.assertTrue((other / "snapshots" / "rev" / "model.safetensors").exists())
                    self.assertEqual(self.state.download_status(), [])

    def test_a_complete_copy_that_turns_up_after_the_download_began_stays(self) -> None:
        """The drive with the models is connected, or its folder added, while the same model is being fetched."""
        for known in ("failed", "cancelled", "downloading"):
            for route in ("models", "images"):
                with self.subTest(known=known, route=route):
                    shutil.rmtree(self.library / NAME, ignore_errors=True)
                    began = self._begin()
                    other = self._copy(self.library, "complete")
                    self.state._downloads[REPO]["state"] = known
                    self.assertEqual(self._ask(route).json()["result"]["state"], "deleted")
                    self.assertFalse(began.exists())
                    self.assertTrue((other / "snapshots" / "rev" / "model.safetensors").exists())
                    self.assertEqual(self.state.download_status(), [])

    def test_a_download_that_goes_on_in_another_folder_looks_there_anew(self) -> None:
        began = self._begin()
        other = self._copy(self.library, "complete")
        self._begin()  # Retry: the app loads the model from the complete copy by now, and writes there
        self.assertEqual((self.state._downloads[REPO]["folder"], self.state._downloads[REPO]["hadModel"]), (str(other), True))
        self._ask()
        self.assertFalse(began.exists())
        self.assertTrue((other / "snapshots" / "rev" / "model.safetensors").exists())

    def test_what_a_retry_wrote_beside_a_complete_model_goes_with_the_broken_copy(self) -> None:
        for by_path in (True, False):
            with self.subTest(by_path=by_path):
                stub, other = self._copy(self.hub, "stub"), self._copy(self.library, "complete")
                partial = _put(other / "blobs" / "new.1.incomplete")
                self._known("cancelled", folder=str(other), hadModel=True)
                self._ask(**({"path": str(stub)} if by_path else {}))
                self.assertFalse(stub.exists() or partial.exists())
                self.assertTrue((other / "snapshots" / "rev" / "model.safetensors").exists())

    def test_a_pick_that_was_cut_off_at_its_side_file_goes_whole_also_after_a_restart(self) -> None:
        note = {"file": "big.gguf", "label": "Q4", "files": ["big.gguf", "mmproj.gguf"], "bytes": 100, "before": []}
        for had, kept in ((False, False), (True, True), (None, True)):  # a note from before says nothing: keep it
            with self.subTest(had=had):
                shutil.rmtree(self.hub / NAME, ignore_errors=True)
                model = _put(self.hub / NAME / "snapshots" / "rev" / "big.gguf", whole=True)
                partial = _put(self.hub / NAME / "blobs" / "side.1.incomplete")
                (self.hub / NAME / hub_selection.NOTE_NAME).write_text(json.dumps({**note, "hadModel": had}), encoding="utf-8")
                self.state._paused_downloads_read = False
                self.assertEqual([row["state"] for row in self.state.download_status()], ["cancelled"])
                self._ask()
                self.assertEqual((model.exists(), partial.exists()), (kept, False))

    def test_a_drafter_alone_is_no_model_that_was_there_before(self) -> None:
        _put(self.hub / NAME / "snapshots" / "rev" / "mtp-model.gguf", whole=True)
        self.assertFalse(downloads._had_before(self.hub / NAME)["hadModel"])
        _put(self.hub / NAME / "snapshots" / "rev" / "model.gguf", whole=True)
        self.assertTrue(downloads._had_before(self.hub / NAME)["hadModel"])

    def test_a_link_from_one_model_folder_to_another_is_refused(self) -> None:
        other = self._copy(self.hub, "complete")
        self._link(self.library / NAME, other)
        self.assertEqual(self._ask(path=str(self.library / NAME)).status_code, 409)
        self.assertTrue((other / "snapshots" / "rev" / "model.safetensors").exists())

    def test_a_copy_that_is_deleted_ends_no_model_that_runs_from_the_other(self) -> None:
        own, other = self._copy(self.hub, "stub"), self._copy(self.library, "complete")
        self.state.runtime = mock.Mock(loaded_model=mock.Mock(ref=REPO, path=str(other)), _warm_pool={})
        self._known("failed")
        self._ask(path=str(own))
        self.state.runtime.unload_model.assert_not_called()

    def test_a_copy_in_a_folder_below_a_model_folder_goes(self) -> None:
        own = self._copy(self.library / "by-hand" / "chat", "cut-off")
        self.assertEqual(self._ask(path=str(own)).status_code, 200)
        self.assertFalse(own.exists())
        self.assertTrue((self.library / "by-hand" / "chat").exists())

    def test_a_path_that_is_not_a_copy_of_that_model_in_a_model_folder_is_refused(self) -> None:
        beside = self._copy(self.root / "beside", "stub")
        another = _put(self.library / "models--org--other" / "snapshots" / "rev" / "model.safetensors")
        self._link(self.library / NAME, beside)
        self._known("failed")
        for path in (beside, self.library / NAME, self.hub, self.hub.parent, self.root, self.library, self.other.parent,
                     self.library / "models--org--other", self.library / "models--org--other" / "snapshots",
                     f"{self.library}/x/../../beside/{NAME}", NAME, "."):
            with self.subTest(path=str(path)):
                self.assertEqual(self._ask(path=str(path)).status_code, 409)
        self.assertTrue(beside.exists() and another.exists() and self.other.exists())
        self.assertEqual(len(self.state.download_status()), 1)


if __name__ == "__main__":
    unittest.main()
