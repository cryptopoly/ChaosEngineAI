"""Deleting a download touches one model's own folder and nothing else: not a folder beside it, not what a link leads to,
not the model folder itself and not its parent."""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend_service.app import create_app
from backend_service.helpers import hub_selection
from backend_service.helpers.hf_cache_paths import prune_stale_partials, publish_model_directories, removable_repo_dir
from backend_service.state import ChaosEngineState

REPO = "org/model"
NAME = "models--org--model"


def _put(path: Path, size: int = 4) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"0" * size)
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

    def _known(self, state: str, **more: object) -> None:
        self.state._downloads[REPO] = {
            "repo": REPO, "state": state, "progress": 0.0, "downloadedGb": 0.1, "totalGb": 1.0, "error": None, **more,
        }

    def _ask(self, **body: str):
        if self.client is None:
            self.client = TestClient(create_app(state=self.state, api_token="token"), base_url="http://127.0.0.1")
        return self.client.post("/api/models/download/delete", json={"repo": REPO, **body}, headers={"Authorization": "Bearer token"})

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
