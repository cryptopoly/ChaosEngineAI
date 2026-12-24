"""After the models were moved, every place that lists, measures, reads or deletes them uses the real folder (MS-01),
and nothing outside the model folders can be deleted."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.app import create_app
from backend_service.helpers import finetuning, model_move
from backend_service.helpers.model_delete import NotDeletable, deletable_path
from backend_service.helpers.settings import DEFAULT_MODEL_DIRECTORIES
from backend_service.helpers.system import _get_disk_usage_for_models
from backend_service.state import ChaosEngineState
from backend_service.tools import file_reader
from tests.test_backend_service import FakeRuntime
from tests.test_model_move import _links_work, make_repo
from tests.test_setup_routes import TEST_API_TOKEN, _fake_system_snapshot

ENV = ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")


def model(size: int) -> dict[str, bytes]:
    return {"config.json": b"{}", "model.safetensors": b"w" * size}


@unittest.skipUnless(_links_work(), "this account cannot make symlinks")
class MovedModelFolderTests(unittest.TestCase):
    """Each test starts as the desktop shell does after a move: ``HF_HOME`` names the new folder, and the list of model
    folders still holds the built-in entry with its old path."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.home = self.base / "home"
        self.old = self.home / ".cache" / "huggingface"
        self.new = self.base / "New Drive" / "models"
        env = mock.patch.dict(os.environ, {"HOME": str(self.home), "USERPROFILE": str(self.home)})
        env.start()
        self.addCleanup(env.stop)
        for name in ENV:
            os.environ.pop(name, None)
        self.addCleanup(setattr, model_move, "JOB", model_move.JOB)
        model_move.JOB = model_move.MoveJob()

    def start(self, home: Path) -> TestClient:
        os.environ["HF_HOME"] = str(home)
        state = ChaosEngineState(
            system_snapshot_provider=_fake_system_snapshot,
            settings_path=self.home / "settings.json", benchmarks_path=self.home / "benchmarks.json",
            chat_sessions_path=self.home / "chats.json", library_cache_path=self.home / "library.json",
        )
        self.addCleanup(state.shutdown)
        state.runtime = FakeRuntime()
        state._library(force=True)
        client = TestClient(create_app(state=state, api_token=TEST_API_TOKEN))
        client.headers.update({"Authorization": f"Bearer {TEST_API_TOKEN}"})
        return client

    def move(self) -> TestClient:
        make_repo(self.old / "hub", "models--acme--tiny", model(5000))
        make_repo(self.old / "hub", "models--acme--other", model(3000))
        client = self.start(self.old)
        self.assertEqual(client.post("/api/settings/storage/move", json={
            "destinationPath": str(self.new), "deleteSourceAfter": True}).status_code, 200)
        for thread in threading.enumerate():
            if thread.name == "chaosengine-model-move":
                thread.join(60)
        self.assertEqual(client.get("/api/settings/storage/move/status").json()["phase"], "done")
        model_move.JOB = model_move.MoveJob()  # the restart
        return self.start(self.new)

    def test_move_scan_disk_usage_and_delete(self) -> None:
        client = self.move()
        hub = self.new / "hub"
        library = client.get("/api/workspace").json()["library"]
        self.assertEqual({item["path"] for item in library}, {str(hub / "models--acme--tiny"), str(hub / "models--acme--other")})

        folder = next(f for f in client.get("/api/settings").json()["settings"]["modelDirectories"] if f["id"] == "hf-cache")
        self.assertEqual((folder["realPath"], folder["exists"], folder["modelCount"]), (str(hub), True, 2))

        usage = client.get("/api/diagnostics/storage-top").json()
        self.assertEqual({e["hfRepo"] for e in usage["entries"]}, {"acme/tiny", "acme/other"})
        self.assertIn(str(hub), usage["scannedDirectories"])
        self.assertGreater(usage["totalBytes"], 8000)
        self.assertEqual(client.get("/api/diagnostics/storage-children", params={"path": str(hub)}).status_code, 200)

        deleted = client.post("/api/models/delete", json={"path": str(hub / "models--acme--tiny")})
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertEqual([item["name"] for item in deleted.json()["library"]], ["acme/other"])
        self.assertFalse((hub / "models--acme--tiny").exists())
        self.assertTrue((hub / "models--acme--other").is_dir())
        # The folder the models left is no model folder any more.
        (self.old / "hub" / "models--acme--left").mkdir(parents=True)
        refused = client.post("/api/models/delete", json={"path": str(self.old / "hub" / "models--acme--left")})
        self.assertEqual(refused.status_code, 400)
        self.assertTrue((self.old / "hub" / "models--acme--left").is_dir())

    def test_a_model_folder_that_is_gone_is_told(self) -> None:
        def told(client: TestClient) -> tuple[str | None, list[tuple[str, str]]]:
            found = client.get("/api/settings/storage/notices").json()["notices"]
            return (client.get("/api/workspace").json()["settings"]["modelFolderMissing"],
                    [(n["kind"], n["path"]) for n in found])

        client = self.move()
        self.assertEqual(told(client), (None, []))
        new, here = str(self.new), [("missingModelFolder", str(self.new))]
        self.new.rename(self.base / "unplugged")
        client = self.start(self.new)
        self.assertEqual(told(client), (new, here))
        storage = client.get("/api/settings/storage").json()
        self.assertEqual((storage["hasModels"], storage["currentHubSizeBytes"]), (False, 0))
        self.new.mkdir()  # the empty mount point of a drive that held models
        self.assertEqual(told(self.start(self.new)), (new, here))
        (self.new / ".Trash").mkdir()
        self.assertEqual(told(self.start(self.new)), (new, here))
        # Something else in it: the drive is there, and the person deleted the models by hand.
        (self.new / "xet").mkdir()
        self.assertEqual(told(self.start(self.new)), (None, []))
        (self.new / "hub").symlink_to(self.base / "gone", target_is_directory=True)  # its models are on another drive
        self.assertEqual(told(self.start(self.new)), (new, here))
        shutil.rmtree(self.new)
        (self.base / "unplugged").rename(self.new)
        self.assertEqual(told(client), (None, []))

    def test_one_folder_for_data_and_models(self) -> None:
        both = self.base / "AI"
        for name in ("mine", "documents"):
            (both / name).mkdir(parents=True)
            (both / name / "w.gguf").write_bytes(b"x" * 50)
        for name in ("loose.gguf", "chat-sessions.json"):
            (both / name).write_text("[]", encoding="utf-8")
        client = self.start(self.old)
        self.assertEqual(client.patch("/api/settings", json={"modelDirectories": [
            {"id": "ai", "label": "AI", "path": str(both), "enabled": True, "source": "user"}]}).status_code, 200)
        with mock.patch("backend_service.app.DATA_LOCATION.data_dir", both):
            for name, status in (("mine", 200), ("loose.gguf", 200), ("documents", 400), ("chat-sessions.json", 400)):
                answer = client.post("/api/models/delete", json={"path": str(both / name)})
                self.assertEqual((answer.status_code, (both / name).exists()), (status, status == 400), answer.text)

    def test_a_new_model_folder_without_models_is_not_missing(self) -> None:
        client = self.start(self.old)
        self.assertEqual(client.post("/api/settings/storage", json={"hfCachePath": str(self.new)}).status_code, 200)
        client = self.start(self.new)
        self.assertIsNone(client.get("/api/settings").json()["settings"]["modelFolderMissing"])
        self.assertEqual(client.get("/api/settings/storage/notices").json()["notices"], [])

    def test_the_way_back_to_the_default_folder_offers_only_models(self) -> None:
        client = self.move()
        storage = client.get("/api/settings/storage").json()
        self.assertEqual((storage["hasModels"], storage["usesDefault"]), (True, False))
        # The folder the models left holds a mark of the move and no model: nothing to offer.
        self.assertTrue((self.old / "hub").is_dir())
        client.post("/api/settings/storage", json={"hfCachePath": ""})
        storage = self.start(self.old).get("/api/settings/storage").json()
        self.assertEqual((storage["hasModels"], storage["usesDefault"]), (False, True))
        # A move back saves the default folder by its name: still the default.
        client.post("/api/settings/storage", json={"hfCachePath": str(self.old)})
        self.assertTrue(client.get("/api/settings/storage").json()["usesDefault"])

    def test_the_readers_follow_the_move(self) -> None:
        make_repo(self.new / "hub", "models--acme--tiny", model(100))
        os.environ["HF_HOME"] = str(self.new)
        hub = self.new / "hub"
        folders = [dict(entry) for entry in DEFAULT_MODEL_DIRECTORIES]
        self.assertEqual(_get_disk_usage_for_models({"modelDirectories": folders})["path"], str(hub))
        with mock.patch("backend_service.app._load_settings", return_value={"modelDirectories": folders}):
            self.assertIn(hub, file_reader._configured_allowed_roots())
        adapter = hub / "models--acme--lora" / "snapshots" / "r"
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
        finetuning._scan_cache.clear()
        self.addCleanup(finetuning._scan_cache.clear)
        self.assertEqual(len(finetuning.list_adapters(self.home)), 1)


class DeletablePathTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.models = self.base / "Models"
        self.model = self.models / "tiny"
        self.beside = self.base / "Models-old"
        for folder in (self.model, self.beside / "keep"):
            folder.mkdir(parents=True)
            (folder / "w.gguf").write_bytes(b"x")
        self.folders = [{"id": "m", "path": str(self.models), "enabled": True}]

    def refused(self, path: Path | str, **own: Path) -> None:
        with self.assertRaises(NotDeletable, msg=str(path)):
            deletable_path(str(path), self.folders, **own)

    KEPT = ("settings.json", "chat-sessions.json", "chat-sessions.unreadable-20261224-101500.json",
            "licence-gate-audit.jsonl", ".chaosengine-moved-from.json", "replaced-20261224-101500", "documents",
            "storyboards", "images/outputs", "videos/outputs", "agent-inbox", "agent_jobs", "logs")

    def fill_data_folder(self, data: Path) -> None:
        for name in (*self.KEPT, "loose.gguf", "documents/chat", "images/flux", "imported-models/one", "mine"):
            if "." in name:
                data.mkdir(exist_ok=True)
                (data / name).write_text("{}", encoding="utf-8")
            else:
                (data / name).mkdir(parents=True, exist_ok=True)

    def test_a_model_inside_is_allowed(self) -> None:
        self.assertEqual(deletable_path(str(self.model), self.folders), self.model)
        self.assertEqual(deletable_path(str(self.model / "w.gguf"), self.folders), self.model / "w.gguf")

    def test_the_folder_itself_its_parent_and_a_folder_beside_it_are_refused(self) -> None:
        for path in (self.models, f"{self.models}{os.sep}", self.models / ".", self.model / "..", self.base,
                     self.models / "..", self.beside, self.beside / "keep", self.models / ".." / "Models-old" / "keep",
                     Path(self.base.anchor), Path.home()):
            self.refused(path)

    def test_a_link_to_elsewhere_is_refused_and_its_target_stays(self) -> None:
        out = self.models / "out"
        inner = self.model / "out.gguf"
        try:
            out.symlink_to(self.beside, target_is_directory=True)
            inner.symlink_to(self.beside / "keep" / "w.gguf")
        except OSError as exc:  # Windows without the right to make links
            self.skipTest(str(exc))
        for path in (out, out / "keep", inner):
            self.refused(path)
        # A model that holds such a link is deleted without what the link leads to.
        shutil.rmtree(deletable_path(str(self.model), self.folders))
        self.assertTrue((self.beside / "keep" / "w.gguf").is_file())

    def test_a_folder_that_holds_another_model_folder_is_refused(self) -> None:
        cache = self.models / "HF" / "hub"
        (cache / "models--a--b").mkdir(parents=True)
        for enabled in (True, False):
            self.folders[1:] = [{"id": "hub", "path": str(cache), "enabled": enabled}]
            self.refused(self.models / "HF")
            self.refused(cache)
            self.assertEqual(deletable_path(str(cache / "models--a--b"), self.folders), cache / "models--a--b")

    def test_a_folder_that_is_off_or_has_no_full_path_allows_nothing(self) -> None:
        self.folders[0]["enabled"] = False
        self.refused(self.model)
        previous = os.getcwd()
        self.addCleanup(os.chdir, previous)
        os.chdir(self.base)
        for path in ("Models", ".", "", None):
            self.folders[0] = {"id": "m", "path": path, "enabled": True}
            self.refused(self.model)

    def test_chats_and_settings_are_never_deleted_as_models(self) -> None:
        data = self.models / "app data"
        self.fill_data_folder(data)
        for path in (data, *(data / name for name in self.KEPT), data / "documents" / "chat", data / "images"):
            self.refused(path, data=data)
        self.refused(self.model, data=self.model / "deeper")
        # The person's own models may lie among them, and imported ones do.
        for name in ("mine", "loose.gguf", "imported-models/one", "images/flux"):
            self.assertEqual(deletable_path(str(data / name), self.folders, data=data), data / name)

    def test_one_folder_for_the_data_and_the_models(self) -> None:
        self.fill_data_folder(self.models)
        for path in (self.models, *(self.models / name for name in self.KEPT)):
            self.refused(path, data=self.models)
        for name in ("tiny", "mine", "loose.gguf"):
            self.assertEqual(deletable_path(str(self.models / name), self.folders, data=self.models), self.models / name)

    def test_the_profile_folder_is_the_app_s_whole(self) -> None:
        profile = self.models / "profile"
        for name in ("voice", "some-venv", "imported-models/one"):
            (profile / name).mkdir(parents=True)
        for name in ("voice", "some-venv", "imported-models/one"):
            self.refused(profile / name, profile=profile)
        self.folders.append({"id": "imported-models", "path": str(profile / "imported-models"), "enabled": True})
        self.assertEqual(deletable_path(str(profile / "imported-models" / "one"), self.folders, profile=profile),
                         profile / "imported-models" / "one")

    def test_another_spelling_of_the_data_folder_protects_it_too(self) -> None:
        composed, decomposed = "Caf\u00e9", "Cafe\u0301"
        for on_disk, saved in (("ChaosData", "chaosdata"), (composed, decomposed), (decomposed, composed)):
            data = self.models / on_disk
            self.fill_data_folder(data)
            if (self.models / saved).exists():
                for path in (data / "chat-sessions.json", data / "documents", data / "documents" / "chat", data):
                    self.refused(path, data=self.models / saved)
                    self.refused(path, profile=self.models / saved)
                self.assertEqual(deletable_path(str(data / "mine"), self.folders, data=self.models / saved), data / "mine")
            shutil.rmtree(data)

    def test_a_drive_that_numbers_every_file_0_does_not_make_them_all_one(self) -> None:
        real = Path.stat

        def numbered(path: Path, **how) -> os.stat_result:
            found = list(real(path, **how))
            found[1] = 0
            return os.stat_result(found)

        data = self.base / "data"
        self.fill_data_folder(data)
        with mock.patch.object(Path, "stat", numbered):
            self.assertEqual(deletable_path(str(self.model), self.folders, data=data), self.model)
            self.refused(self.models)

    def test_a_data_folder_that_cannot_be_listed_is_the_app_s_whole(self) -> None:
        self.fill_data_folder(self.models)
        with mock.patch("backend_service.helpers.data_folder.os.listdir", side_effect=PermissionError):
            self.refused(self.model, data=self.models)

    def test_another_spelling_of_a_model_folder_is_refused(self) -> None:
        cache = self.models / "HF" / "hub"
        cache.mkdir(parents=True)
        if not (self.models / "hf").exists():
            self.skipTest("this drive tells capitals apart")
        self.folders.append({"id": "hub", "path": str(cache), "enabled": True})
        self.refused(self.models / "hf")

    def test_what_is_not_there_is_not_found(self) -> None:
        for path in (self.models / "gone", "\0"):
            with self.assertRaises(FileNotFoundError):
                deletable_path(str(path), self.folders)


if __name__ == "__main__":
    unittest.main()
