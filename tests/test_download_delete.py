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

    def _begin(self, spawned: bool = False, *, model_file: str | None = None, ends: str = "failed") -> Path:
        """Press Download while no model folder but the main one is there; the connection fails after a first piece."""
        def spawn(repo: str, _env, log, **_kwargs):
            _put(self.hub / NAME / "blobs" / "new.1.incomplete")
            log.write("refused")
            return mock.Mock(returncode=1, poll=mock.Mock(return_value=1))

        starts = downloads._spawn_snapshot_download if spawned else mock.Mock(side_effect=spawn)
        with mock.patch.object(downloads, "_spawn_snapshot_download", starts), \
                mock.patch("backend_service.helpers.huggingface._hf_repo_preflight_size_gb", return_value=1.0), \
                mock.patch("backend_service.helpers.huggingface._hub_repo_files", return_value={"files": [], "allFiles": []}):
            self.state.start_download(REPO, allow_patterns=None if model_file else ["*"], model_file=model_file)
            deadline = time.monotonic() + 30
            while self.state._downloads[REPO]["state"] == "downloading" and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertEqual(self.state._downloads[REPO]["state"], ends)
        return self.hub / NAME

    def _known(self, state: str, **more: object) -> None:
        self.state._downloads[REPO] = {
            "repo": REPO, "state": state, "progress": 0.0, "downloadedGb": 0.1, "totalGb": 1.0, "error": None, **more,
        }

    def _ask(self, route: str = "models", **body: object):
        if self.client is None:
            self.client = TestClient(create_app(state=self.state, api_token="token"), base_url="http://127.0.0.1")
        return self.client.post(f"/api/{route}/download/delete", json={"repo": REPO, **body}, headers={"Authorization": "Bearer token"})

    def _updating(self, repo: str = REPO) -> tuple[Path, Path, Path]:
        """A complete model of two parts, and a newer version of it of which one part is here: (folder, old, new)."""
        folder = self.hub / f"models--{repo.replace('/', '--')}"
        shutil.rmtree(folder, ignore_errors=True)
        index = json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}})
        for version, parts in (("old", ("1", "2")), ("new", ("1",))):
            settings = _put(folder / "blobs" / "settings", 2)
            self._link_file(folder / "snapshots" / version / "config.json", settings)
            for part in parts:
                self._link_file(folder / "snapshots" / version / f"model-0000{part}-of-00002.safetensors", _put(folder / "blobs" / f"{version}-{part}"))
            (folder / "snapshots" / version / "model.safetensors.index.json").write_text(index, encoding="utf-8")
        _put(folder / "blobs" / "new-2.1.incomplete")
        (folder / "refs").mkdir()
        (folder / "refs" / "main").write_text("new", encoding="utf-8")
        return folder, folder / "snapshots" / "old", folder / "snapshots" / "new"

    def _link_file(self, at: Path, to: Path) -> None:
        at.parent.mkdir(parents=True, exist_ok=True)
        try:
            at.symlink_to(to)
        except OSError:  # Windows without the right to make links: a copy, as the Hub's client leaves it
            shutil.copyfile(to, at)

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
                hub_selection.write_before(other, {"hadModel": True, "hadRevision": None, "hadVersions": ["rev"]})
                self._known("cancelled", folder=str(other), hadModel=True, hadVersions=["rev"])
                self._ask(**({"path": str(stub)} if by_path else {}))
                self.assertFalse(stub.exists() or partial.exists() or (other / hub_selection.BEFORE_NAME).exists())
                self.assertTrue((other / "snapshots" / "rev" / "model.safetensors").exists())

    def test_a_pick_that_was_cut_off_at_its_side_file_goes_whole_also_after_a_restart(self) -> None:
        note = {"file": "big.gguf", "label": "Q4", "files": ["big.gguf", "mmproj.gguf"], "bytes": 100, "before": []}
        for had, kept in ((False, False), (True, True), (None, True)):  # a note from before says nothing: keep it
            with self.subTest(had=had):
                shutil.rmtree(self.hub / NAME, ignore_errors=True)
                model = _put(self.hub / NAME / "snapshots" / "rev" / "big.gguf", whole=True)
                partial = _put(self.hub / NAME / "blobs" / "side.1.incomplete")
                (self.hub / NAME / hub_selection.NOTE_NAME).write_text(json.dumps(note), encoding="utf-8")
                if had is not None:
                    hub_selection.write_before(self.hub / NAME, {"hadModel": had, "hadRevision": None, "hadVersions": ["rev"] if had else []})
                self.state._paused_downloads_read = False
                self.assertEqual([row["state"] for row in self.state.download_status()], ["cancelled"])
                self._ask()
                self.assertEqual((model.exists(), partial.exists()), (kept, False))

    def test_a_drafter_alone_is_no_model_that_was_there_before(self) -> None:
        _put(self.hub / NAME / "snapshots" / "rev" / "mtp-model.gguf", whole=True)
        self.assertFalse(downloads._had_before(self.hub / NAME)["hadModel"])
        _put(self.hub / NAME / "snapshots" / "rev" / "model.gguf", whole=True)
        self.assertTrue(downloads._had_before(self.hub / NAME)["hadModel"])

    def test_a_projector_beside_other_weights_does_not_hide_the_model(self) -> None:
        _put(self.hub / NAME / "snapshots" / "rev" / "mmproj-model.gguf", whole=True)
        _put(self.hub / NAME / "snapshots" / "rev" / "config.json")
        _put(self.hub / NAME / "snapshots" / "rev" / "model.safetensors")
        self.assertTrue(downloads._had_before(self.hub / NAME)["hadModel"])

    # -- ending the download of a newer version ------------------------------------------------------------------

    def test_ending_the_download_of_a_newer_version_opens_the_old_one_again_on_every_page(self) -> None:
        pages = {"models": REPO, "images": REPO, "video": "city96/LTX-Video-gguf", "music": "ACE-Step/Ace-Step1.5"}
        for route, repo in pages.items():
            for known in ("downloading", "cancelled", "failed"):
                for by_path in (False, True) if route == "models" else (False,):
                    with self.subTest(route=route, known=known, by_path=by_path):
                        folder, old, new = self._updating(repo)
                        self.state._downloads[repo] = {"repo": repo, "state": known, "downloadedGb": 0.1, "folder": str(folder),
                                                       "hadModel": True, "hadRevision": "old", "hadVersions": ["old"]}
                        what = ({"path": str(folder)} if by_path else {}) if route == "models" else {"downloadOnly": True}
                        self.assertEqual(self._ask(route, repo=repo, **what).json()["result"]["state"], "deleted")
                        self.assertEqual(sorted(path.name for path in old.iterdir() if path.read_bytes()),
                                         ["config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json"])
                        self.assertFalse(new.exists())
                        self.assertTrue(downloads._is_complete(folder))
                        self.assertEqual((folder / "refs" / "main").read_text(encoding="utf-8"), "old")
                        self.assertEqual([path.name for path in (folder / "blobs").iterdir() if path.name.startswith("new")], [])
                        self.assertEqual(self.state.download_status(), [])

    def test_a_whole_newer_version_stays_although_the_one_begun_first_is_half(self) -> None:
        for known in ("completed", None):
            with self.subTest(known=known):
                folder, old, _ = self._updating()
                (folder / "blobs" / "new-2.1.incomplete").unlink()
                (folder / "refs" / "main").write_text("old", encoding="utf-8")  # the whole one is opened, "new" was given up
                self.state._downloads.clear()
                if known:
                    self.state._downloads[REPO] = {"repo": REPO, "state": known, "downloadedGb": 0.1, "folder": str(folder),
                                                   "hadModel": False, "hadRevision": None, "hadVersions": []}
                self.assertTrue(downloads._is_complete(folder))
                self.assertTrue(downloads._had_before(folder)["hadModel"])  # what the download of a third version starts with
                self._ask("models", repo=REPO, downloadOnly=True)
                self.assertTrue((old / "model-00002-of-00002.safetensors").exists())
                self.assertEqual((folder / "refs" / "main").read_text(encoding="utf-8"), "old")

    def test_delete_model_deletes_it_while_a_newer_version_is_on_its_way(self) -> None:
        for route, repo in {"images": REPO, "video": "city96/LTX-Video-gguf", "music": "ACE-Step/Ace-Step1.5"}.items():
            with self.subTest(route=route):
                folder, _old, _new = self._updating(repo)
                self.state._downloads[repo] = {"repo": repo, "state": "failed", "folder": str(folder), "hadModel": True, "hadRevision": "old", "hadVersions": ["old"]}
                self._ask(route, repo=repo)
                self.assertFalse(folder.exists())

    def test_a_picture_pack_that_stays_keeps_the_parts_it_brought(self) -> None:
        parts = _put(self.hub / "models--org--base" / "snapshots" / "rev" / "vae" / "config.json")
        with mock.patch("backend_service.routes.images._nunchaku_variant_for_pack", return_value={"repo": "org/base"}):
            for only, left in ((True, True), (False, False)):
                folder, _old, _new = self._updating()
                self._known("cancelled", folder=str(folder), hadModel=True, hadRevision="old", hadVersions=["old"])
                self._ask("images", downloadOnly=only)
                self.assertEqual((folder.exists(), parts.exists()), (left, left))

    def test_a_download_notes_the_version_it_finds_and_keeps_it_over_a_retry(self) -> None:
        folder, old, new = self._updating()
        shutil.rmtree(new)
        (folder / "refs" / "main").write_text("old", encoding="utf-8")
        with mock.patch.object(downloads, "_spawn_snapshot_download", side_effect=self._new_version(folder)):
            for _ in range(2):  # Retry finds the newer version begun: the old one is still what was there before
                self._begin(spawned=True)
                self.assertEqual(self.state._downloads[REPO]["hadRevision"], "old")
        self._ask()
        self.assertTrue(old.exists())
        self.assertFalse(new.exists())

    def _new_version(self, folder: Path):
        def spawn(repo: str, _env, log, **_kwargs):
            (folder / "refs" / "main").write_text("new", encoding="utf-8")
            _put(folder / "snapshots" / "new" / "config.json")
            log.write("refused")
            return mock.Mock(returncode=1, poll=mock.Mock(return_value=1))

        return spawn

    def _restart(self) -> None:
        self.state._downloads.clear()
        self.state._paused_downloads_read = False

    def test_after_a_restart_a_first_download_that_looks_whole_goes_whole(self) -> None:
        """Its finished part reads as a model of its own: only the note says that nothing was here before."""
        def spawn(repo: str, _env, log, **_kwargs):
            _put(self.hub / NAME / "snapshots" / "rev" / "vae" / "model.safetensors")
            _put(self.hub / NAME / "blobs" / "big.1.incomplete")
            log.write("refused")
            return mock.Mock(returncode=1, poll=mock.Mock(return_value=1))

        for resumed in (True, False):
            with self.subTest(resumed=resumed), mock.patch.object(downloads, "_spawn_snapshot_download", side_effect=spawn):
                folder = self._begin(spawned=True)
                (folder / "blobs" / "big.1.incomplete").unlink()
                self.assertTrue(downloads._is_complete(folder))
                self._restart()
                if resumed:
                    self._begin(spawned=True)
                self._ask("images", downloadOnly=True)
                self.assertFalse(folder.exists())

    def test_after_a_restart_the_old_version_is_opened_again(self) -> None:
        for resumed in (True, False):
            with self.subTest(resumed=resumed):
                folder, old, new = self._updating()
                shutil.rmtree(new)
                (folder / "refs" / "main").write_text("old", encoding="utf-8")
                with mock.patch.object(downloads, "_spawn_snapshot_download", side_effect=self._new_version(folder)):
                    self._begin(spawned=True)
                    self._restart()
                    if resumed:
                        self._begin(spawned=True)
                self.assertEqual(self._ask("images", downloadOnly=True).json()["result"]["state"], "deleted")
                self.assertTrue(downloads._is_complete(folder))
                self.assertFalse(new.exists() or (folder / hub_selection.BEFORE_NAME).exists())
                self.assertEqual((folder / "refs" / "main").read_text(encoding="utf-8"), "old")

    def test_a_download_that_ended_well_leaves_no_word_of_before_and_one_without_a_folder_makes_none(self) -> None:
        folder = self.hub / NAME
        with mock.patch.object(downloads, "_spawn_snapshot_download", return_value=mock.Mock(returncode=1, poll=mock.Mock(return_value=1))):
            self._begin(spawned=True)
        self.assertFalse(folder.exists())  # it would be listed as a broken model
        self._updating()
        with mock.patch.object(downloads, "_spawn_snapshot_download", return_value=mock.Mock(returncode=0, poll=mock.Mock(return_value=0))):
            self._begin(spawned=True, ends="completed")
        self.assertFalse((folder / hub_selection.BEFORE_NAME).exists())

    # -- a download that ends while the person stops it ----------------------------------------------------------

    def test_a_cancel_that_comes_after_the_end_deletes_no_whole_model(self) -> None:
        """The question "Delete the unfinished download?" stood open meanwhile, or the page had not heard of the end."""
        pages = {"models": REPO, "images": REPO, "video": "city96/LTX-Video-gguf", "music": "ACE-Step/Ace-Step1.5"}
        for route, repo in pages.items():
            for known in ("completed", None):
                for by_path in (False, True) if route == "models" else (False,):
                    with self.subTest(route=route, known=known, by_path=by_path):
                        folder = self.hub / f"models--{repo.replace('/', '--')}"
                        weights = _put(folder / "snapshots" / "rev" / "model.safetensors")
                        self.state._downloads.clear()
                        if known:
                            self.state._downloads[repo] = {"repo": repo, "state": known, "folder": str(folder), "hadModel": False, "hadVersions": []}
                        what = ({"path": str(folder)} if by_path else {}) if route == "models" else {"downloadOnly": True}
                        self.assertEqual(self._ask(route, repo=repo, **what).status_code, 200)
                        self.assertTrue(weights.exists())
                        self.assertEqual(self.state.download_status(), [])

    def test_a_pause_or_cancel_in_the_moment_of_the_end_leaves_a_whole_model(self) -> None:
        """The download process ended well, and the app looks only twice a second."""
        for paused in (True, False):
            with self.subTest(paused=paused):
                weights = _put(self.hub / NAME / "snapshots" / "rev" / "model.safetensors")
                self._known("downloading", folder=str(self.hub / NAME), hadModel=False, hadRevision=None, hadVersions=[])
                self.state._download_processes[REPO] = mock.Mock(poll=mock.Mock(return_value=0))
                if paused:
                    self.state.cancel_download(REPO)
                    self.state._download_processes.clear()
                    self.assertIsNone(hub_selection.read_before(self.hub / NAME))
                self._ask()
                self.assertTrue(weights.exists())

    def test_a_pause_notes_what_was_here_before_unless_the_model_itself_is_whole(self) -> None:
        folder = _put(self.hub / NAME / "blobs" / "new.1.incomplete").parents[1]
        for whole in (False, True):
            with self.subTest(whole=whole):
                hub_selection.forget_before(folder)
                self._known("downloading", folder=str(folder), hadModel=False, hadRevision=None, hadVersions=[], modelWhole=whole)
                self.state.cancel_download(REPO)
                self.assertEqual(hub_selection.read_before(folder) is None, whole)

    @unittest.skipIf(os.name == "nt" or not hasattr(os, "geteuid") or os.geteuid() == 0, "needs a folder that refuses this account")
    def test_a_folder_that_cannot_be_written_is_a_failed_download_with_its_reason(self) -> None:
        folder = _put(self.hub / NAME / "snapshots" / "rev" / "model.safetensors").parents[2]
        folder.chmod(0o555)
        self.addCleanup(folder.chmod, 0o755)
        self._begin()
        self.assertIn(f"The app cannot write to {folder}: ", self.state._downloads[REPO]["error"])

    def test_every_version_that_was_begun_since_goes(self) -> None:
        """The author published twice meanwhile, or the row is fetched by commit and ``refs/main`` stays."""
        for opened, before in (("newest", "old"), ("old", "old"), ("newest", None)):
            with self.subTest(opened=opened, before=before):
                folder, old, new = self._updating()
                _put(folder / "snapshots" / "newest" / "config.json")
                (folder / "refs" / "main").write_text(opened, encoding="utf-8")
                self._known("cancelled", folder=str(folder), hadModel=True, hadRevision=before, hadVersions=["old"])
                self._ask()
                self.assertEqual([path.name for path in old.parent.iterdir()], ["old"])
                self.assertEqual(hub_selection.revision(folder), before)
                self.assertTrue(downloads._is_complete(folder))

    def test_a_pick_that_is_given_up_leaves_no_word_of_before(self) -> None:
        """What it said would be taken for true by the next download: that no model was here."""
        for begun in (True, False):
            with self.subTest(begun=begun):
                shutil.rmtree(self.hub / NAME, ignore_errors=True)
                small = _put(self.hub / NAME / "snapshots" / "rev" / "small.gguf", whole=True)
                if begun:
                    note = {"file": "big.gguf", "files": ["big.gguf"], "bytes": 9, "before": ["small.gguf"]}
                    (self.hub / NAME / hub_selection.NOTE_NAME).write_text(json.dumps(note), encoding="utf-8")
                hub_selection.write_before(self.hub / NAME, {"hadModel": False, "hadRevision": None, "hadVersions": []})
                self._known("failed", file="big.gguf", folder=str(self.hub / NAME), hadModel=False, hadVersions=[])
                self._ask()
                self.assertTrue(small.exists())
                self.assertIsNone(hub_selection.read_before(self.hub / NAME))

    def test_a_size_that_was_finished_stays_when_the_next_one_is_given_up(self) -> None:
        """All but its projector was here when another size was picked: that is what was there before."""
        folder = self.hub / NAME
        for whole, updated in ((True, False), (False, False), (False, True)):
            with self.subTest(whole=whole, updated=updated):
                shutil.rmtree(folder, ignore_errors=True)
                small = _put(folder / "snapshots" / "old" / "small.gguf", whole=True)
                if updated:  # a newer version of it was begun over a whole one: the old one is no reason to look anew
                    _put(folder / "snapshots" / "old" / "middle.gguf", whole=True)
                middle = _put(folder / "snapshots" / "new" / ("middle.gguf" if whole else "README.md"), whole=whole)
                _put(folder / "refs" / "main").write_text("new", encoding="utf-8")
                _put(folder / "blobs" / "side.1.incomplete")
                note = {"file": "middle.gguf", "files": ["middle.gguf", "mmproj.gguf"], "bytes": 9, "before": ["small.gguf"]}
                (folder / hub_selection.NOTE_NAME).write_text(json.dumps(note), encoding="utf-8")
                hub_selection.write_before(folder, {"hadModel": True, "hadRevision": "old", "hadVersions": ["old"]})
                self._restart()
                pick = {"file": "big.gguf", "label": "Q8", "files": ["big.gguf"], "bytes": 9, "before": ["small.gguf", "middle.gguf"]}
                with mock.patch.object(hub_selection, "plan", return_value=pick):
                    self._begin(model_file="big.gguf")
                self._ask()
                self.assertEqual((small.exists(), middle.exists()), (True, whole))
                self.assertEqual((folder / "refs" / "main").read_text(encoding="utf-8"), "new" if whole else "old")

    def test_a_whole_model_in_another_folder_stays_while_a_newer_version_of_it_is_half_here(self) -> None:
        main, _old, _new = self._updating()
        there = self.library / NAME
        shutil.copytree(main, there, symlinks=True)
        hub_selection.write_before(there, {"hadModel": True, "hadRevision": "old", "hadVersions": ["old"]})
        self._known("cancelled", folder=str(main), hadModel=True, hadRevision="old", hadVersions=["old"])
        self._ask()
        self.assertTrue(downloads._is_complete(main))
        self.assertTrue((there / "snapshots" / "old" / "model-00002-of-00002.safetensors").exists())

    def test_the_version_from_before_is_still_known_after_a_restart(self) -> None:
        shutil.rmtree(self.hub / NAME, ignore_errors=True)
        other = _put(self.hub / NAME / "snapshots" / "old" / "small.gguf", whole=True)
        self.state._downloads.clear()
        _put(self.hub / NAME / "blobs" / "big.1.incomplete")
        _put(self.hub / NAME / "snapshots" / "new" / "README.md")
        _put(self.hub / NAME / "refs" / "main").write_text("new", encoding="utf-8")
        note = {"file": "big.gguf", "files": ["big.gguf", "README.md"], "bytes": 100, "before": ["small.gguf"]}
        (self.hub / NAME / hub_selection.NOTE_NAME).write_text(json.dumps(note), encoding="utf-8")
        hub_selection.write_before(self.hub / NAME, {"hadModel": True, "hadRevision": "old", "hadVersions": ["old"]})
        self.assertEqual([(row["state"], row["hadModel"]) for row in self.state.download_status()], [("cancelled", True)])
        self._ask()
        self.assertTrue(other.exists())
        self.assertEqual((self.hub / NAME / "refs" / "main").read_text(encoding="utf-8"), "old")
        self.assertFalse(any((self.hub / NAME / name).exists() for name in (hub_selection.NOTE_NAME, hub_selection.BEFORE_NAME)))

    def test_a_version_named_by_a_path_is_not_followed(self) -> None:
        folder, old, new = self._updating()
        for name in ("..", "../../models--org--other", str(self.other.parent), ".", "", "gone"):
            with self.subTest(name=name):
                self.assertFalse(hub_selection.put_back(folder, name, [name]))
                self.assertTrue(old.exists() and new.exists() and self.other.exists())

    def test_another_unfinished_copy_goes_and_the_updated_one_stays(self) -> None:
        folder, old, _new = self._updating()
        self.assertFalse(downloads._is_complete(folder))  # the library says so of a copy with half a new version
        stub = self._copy(self.library, "stub")
        self._known("cancelled", folder=str(folder), hadModel=True, hadRevision="old", hadVersions=["old"])
        self._ask()
        self.assertTrue(old.exists())
        self.assertFalse(stub.exists())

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
