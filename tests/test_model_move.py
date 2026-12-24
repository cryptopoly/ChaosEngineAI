"""BC-04: moving the model folder. The delete step must only ever remove what was copied and checked."""
from __future__ import annotations

import errno
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.app import create_app
from backend_service.helpers import model_move
from backend_service.helpers.hub_selection import BEFORE_NAME
from backend_service.state import ChaosEngineState
from tests.test_backend_service import FakeRuntime
from tests.test_setup_routes import TEST_API_TOKEN, _fake_system_snapshot

COMMIT = "0123456789abcdef"


def _links_work() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.symlink("x", os.path.join(tmp, "link"))
            return True
        except OSError:
            return False


def make_repo(hub: Path, name: str, files: dict[str, bytes]) -> Path:
    """A repo as huggingface_hub lays it out: contents in blobs, a snapshot of relative links, a ref."""
    repo = hub / name
    (repo / "blobs").mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(COMMIT)
    for index, (file, content) in enumerate(files.items()):
        (repo / "blobs" / f"hash{index}").write_bytes(content)
        link = repo / "snapshots" / COMMIT / file
        link.parent.mkdir(parents=True, exist_ok=True)
        depth = len(link.relative_to(repo).parts) - 1
        link.symlink_to(Path(*[".."] * depth) / "blobs" / f"hash{index}")
    return repo


def tree(root: Path) -> dict[str, str]:
    """Every entry below ``root``: link text, file content, or "dir"."""
    found = {}
    for folder, dirs, files in os.walk(root):
        for name in dirs + files:
            path = Path(folder) / name
            key = path.relative_to(root).as_posix()
            found[key] = f"-> {os.readlink(path)}" if path.is_symlink() else "dir" if path.is_dir() else path.read_bytes().decode("latin-1")
    return found


@unittest.skipUnless(_links_work(), "this account cannot make symlinks")
class ModelMoveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.home, self.new = self.root / "old-home", self.root / "new-home"
        self.hub, self.dest = self.home / "hub", self.new / "hub"
        self.hub.mkdir(parents=True)
        env = mock.patch.dict(os.environ, {"HF_HOME": str(self.home)})
        env.start()
        self.addCleanup(env.stop)
        for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
            os.environ.pop(name, None)
        self.state = ChaosEngineState(
            system_snapshot_provider=_fake_system_snapshot, library_provider=lambda: [],
            settings_path=self.root / "settings.json", benchmarks_path=self.root / "benchmarks.json",
            chat_sessions_path=self.root / "chats.json", library_cache_path=self.root / "library.json",
        )
        self.state.runtime = FakeRuntime()
        self.client = TestClient(create_app(state=self.state, api_token=TEST_API_TOKEN),
                                 headers={"Authorization": f"Bearer {TEST_API_TOKEN}"})
        self.addCleanup(self._reset)
        self._reset()
        make_repo(self.hub, "models--org--a", {"config.json": b"{}", "sub/weights.bin": b"w" * 5000})
        make_repo(self.hub, "models--org--b", {"model.gguf": b"g" * 9000})
        (self.hub / ".locks").mkdir()

    def _reset(self):
        model_move._CANCEL.set()
        self._finish()
        model_move.JOB = model_move.MoveJob()

    def _finish(self) -> dict:
        until = time.monotonic() + 10
        while model_move.JOB.phase != "idle" and not model_move.JOB.done:
            self.assertLess(time.monotonic(), until)
            time.sleep(0.005)
        return model_move.JOB.to_dict()

    def _start(self, target: Path | str | None = None, delete: bool = True):
        return self.client.post("/api/settings/storage/move",
                                json={"destinationPath": str(target or self.new), "deleteSourceAfter": delete})

    def _move(self, target: Path | None = None, delete: bool = True) -> dict:
        response = self._start(target, delete)
        self.assertEqual(response.status_code, 200, response.text)
        return self._finish()

    def _saved(self) -> str:
        return self.client.get("/api/settings/storage").json()["configuredPath"]

    def _assert_untouched(self, before: dict):
        self.assertEqual(tree(self.hub), before)
        self.assertEqual(self._saved(), "")

    # -- what works ------------------------------------------------------------

    def test_a_move_copies_checks_switches_and_then_deletes(self):
        before = {key: value for key, value in tree(self.hub).items() if key != ".locks"}
        job = self._move()
        self.assertEqual((job["phase"], job["error"], job["leftBehind"]), ("done", None, []))
        self.assertEqual(tree(self.dest), before)
        self.assertEqual((self.dest / "models--org--a/snapshots" / COMMIT / "sub/weights.bin").read_bytes(), b"w" * 5000)
        self.assertEqual(tree(self.hub), {".locks": "dir"})
        self.assertEqual(self._saved(), str(self.new))
        self.assertEqual((job["bytesCopied"], job["percent"]), (job["bytesTotal"], 100.0))
        self.assertEqual(job["filesCopied"], job["filesTotal"])

    def test_the_old_copies_stay_unless_the_caller_asks_to_delete_them(self):
        before = tree(self.hub)
        self.assertEqual(self.client.post("/api/settings/storage/move",
                                          json={"destinationPath": str(self.new)}).status_code, 200)
        self.assertEqual(self._finish()["phase"], "done")
        self.assertEqual(tree(self.hub), before)
        self.assertEqual(self._saved(), str(self.new))

    def test_only_repo_folders_move_and_the_rest_is_named(self):
        """A person's own files in the folder are not the app's to move, and never to delete."""
        make_repo(self.hub, "datasets--org--d", {"d.json": b"[]"})
        mine = {"my-model.gguf": b"gguf", "holiday photos/1.jpg": b"jpg", "notes.txt": b"mine", "models-old/x.bin": b"x"}
        for name, content in mine.items():
            (self.hub / name).parent.mkdir(exist_ok=True)
            (self.hub / name).write_bytes(content)
        (self.hub / "version.txt").write_text("1")  # Hugging Face's own marker: neither moved nor worth a word
        (self.hub / "models--org--a" / "snapshots" / COMMIT / "mine.gguf").symlink_to(self.hub / "my-model.gguf")
        job = self._move()
        self.assertEqual((job["phase"], job["leftBehind"]), ("done", []))
        self.assertEqual(job["notMoved"], ["holiday photos", "models-old", "my-model.gguf", "notes.txt"])
        self.assertEqual({name: (self.hub / name).read_bytes() for name in mine}, mine)
        self.assertEqual(sorted(os.listdir(self.dest)), ["datasets--org--d", "models--org--a", "models--org--b"])
        # A link of a model to one of them still leads there.
        self.assertEqual((self.dest / "models--org--a/snapshots" / COMMIT / "mine.gguf").read_bytes(), b"gguf")

    def test_a_model_linked_into_the_shared_folder_can_still_be_read_there(self):
        """On one drive that is a hard link, which keeps the file. Across drives it is a link to the old copy."""
        shared = self.root / "shared"
        self.assertEqual(self.client.post("/api/settings/lmstudio-dir", json={"path": str(shared)}).status_code, 200)
        weights = self.hub / "models--org--b/snapshots" / COMMIT / "model.gguf"
        for refuses, left in ((OSError("another drive"), ["models--org--b"]), (None, [])):
            with self.subTest(left=left), mock.patch("os.link", side_effect=refuses, wraps=os.link):
                answer = self.client.post("/api/models/share-lmstudio", json={"path": str(weights)}).json()["shared"]
            self.assertEqual(answer["linkType"], "symlink" if refuses else "hardlink")
            job = self._move()
            self.assertEqual((job["phase"], job["leftBehind"]), ("done", left))
            self.assertEqual(Path(answer["path"]).read_bytes(), b"g" * 9000)
            self.assertEqual(sorted(name for name in os.listdir(self.hub) if name != ".locks"), left)
            self.assertIn("models--org--b", os.listdir(self.dest))
            # Once more from the start, with a hard link.
            self._reset()
            self.state.settings["hfCachePath"] = ""
            for folder in (shared, self.new, self.hub):
                shutil.rmtree(folder)
            make_repo(self.hub, "models--org--b", {"model.gguf": b"g" * 9000})

    def test_a_folder_that_is_itself_the_hub_keeps_everything_that_is_no_model(self):
        flat = self.root / "ai"
        shutil.copytree(self.hub, flat, symlinks=True)
        (flat / "holiday photos").mkdir()
        (flat / "holiday photos" / "1.jpg").write_bytes(b"jpg")
        (flat / "notes.txt").write_text("mine")
        with mock.patch.dict(os.environ, {"HF_HOME": str(flat), "HF_HUB_CACHE": str(flat)}):  # as the shell sets them
            self.assertEqual(self._move()["phase"], "done")
        self.assertEqual(sorted(os.listdir(flat)), [".locks", "holiday photos", "notes.txt"])
        self.assertEqual(model_move.JOB.notMoved, ["holiday photos", "notes.txt"])
        self.assertEqual(sorted(os.listdir(self.dest)), ["models--org--a", "models--org--b"])

    # -- links -----------------------------------------------------------------

    def test_nothing_outside_the_folder_is_deleted_through_a_link(self):
        outside = make_repo(self.root / "other drive", "models--org--c", {"c.bin": b"c"})
        loose = self.root / "loose.gguf"
        loose.write_bytes(b"loose")
        (self.hub / "models--org--c").symlink_to(outside, target_is_directory=True)
        snapshot = self.hub / "models--org--a" / "snapshots" / COMMIT
        (snapshot / "loose.gguf").symlink_to(loose)
        (snapshot / "relative.gguf").symlink_to(os.path.relpath(loose, snapshot))
        before = tree(self.root / "other drive")
        job = self._move()
        self.assertEqual((job["phase"], job["leftBehind"]), ("done", []))
        self.assertEqual(tree(self.root / "other drive"), before)
        self.assertEqual(loose.read_bytes(), b"loose")
        self.assertEqual((self.dest / "models--org--c" / "refs" / "main").read_text(), COMMIT)
        for name in ("loose.gguf", "relative.gguf"):
            self.assertEqual((self.dest / "models--org--a/snapshots" / COMMIT / name).read_bytes(), b"loose")
        self.assertEqual(os.listdir(self.hub), [".locks"])

    def test_a_full_path_into_the_old_folder_leads_to_the_new_one(self):
        snapshot = self.hub / "models--org--b" / "snapshots" / COMMIT
        (snapshot / "alias.gguf").symlink_to(self.hub / "models--org--b" / "blobs" / "hash0")
        self.assertEqual(self._move()["phase"], "done")
        alias = self.dest / "models--org--b/snapshots" / COMMIT / "alias.gguf"
        self.assertEqual(alias.resolve(), self.dest / "models--org--b/blobs/hash0")

    def test_a_hub_that_is_itself_a_link_is_copied_and_not_deleted(self):
        real = self.root / "big drive" / "hub"
        real.parent.mkdir()
        self.hub.rename(real)
        self.hub.symlink_to(real, target_is_directory=True)
        before = tree(real)
        job = self._move()
        self.assertEqual((job["phase"], job["leftBehind"]), ("done", ["models--org--a", "models--org--b"]))
        self.assertEqual(tree(real), before)

    def test_a_link_at_the_new_place_is_not_written_through(self):
        theirs = make_repo(self.root / "theirs", "models--org--a", {"config.json": b"{}"})
        self.dest.mkdir(parents=True)
        (self.dest / "models--org--a").symlink_to(theirs, target_is_directory=True)
        before, kept = tree(self.hub), tree(self.root / "theirs")
        job = self._move()
        self.assertEqual((job["phase"], job["errorCode"]), ("error", "conflict"))
        self.assertEqual(tree(self.root / "theirs"), kept)
        self._assert_untouched(before)

    # -- the same or nested folders ----------------------------------------------

    def test_overlapping_folders_are_refused(self):
        inside = self.root / "link into the hub"
        inside.symlink_to(self.hub / "models--org--a", target_is_directory=True)
        around = self.root / "link to the home"
        around.symlink_to(self.home, target_is_directory=True)
        before = tree(self.hub)
        for target in (self.home, self.hub, self.hub / "new", self.hub / "models--org--a", inside, around,
                       str(self.home) + "/../old-home", self.home / "hub" / "x" / "y"):
            with self.subTest(target=str(target)):
                response = self._start(target)
                self.assertEqual(response.status_code, 400, response.text)
        # The old folder inside the new one: a flat model folder around it.
        outer = self.root
        make_repo(outer, "models--org--z", {"z.bin": b"z"})
        self.assertEqual(self._start(outer).status_code, 400)
        self.assertEqual(model_move.JOB.phase, "idle")
        self._assert_untouched(before)

    def test_another_spelling_of_the_same_folder_is_refused(self):
        other = self.root / "OLD-HOME"
        if not other.exists():
            self.skipTest("this drive tells upper and lower case apart")
        self.assertEqual(self._start(other).status_code, 400)
        self.assertEqual(self._start(other / "HUB" / "new").status_code, 400)

    # -- failures ----------------------------------------------------------------

    def test_a_full_disk_deletes_nothing_and_a_second_move_goes_on(self):
        before = tree(self.hub)
        real_open, writes = open, []

        def full(path, mode="r", *args, **kwargs):
            if "w" in mode and str(path).startswith(str(self.dest)):
                writes.append(str(path))
                if len(writes) == 3:
                    raise OSError(errno.ENOSPC, "No space left on device", str(path))
            return real_open(path, mode, *args, **kwargs)

        with mock.patch.object(model_move, "open", full, create=True):
            job = self._move()
        self.assertEqual((job["phase"], job["errorCode"]), ("error", "noSpace"))
        self._assert_untouched(before)
        self.assertEqual([p for p in self.dest.rglob("*") if p.name.endswith(".moving")], [])
        self.assertEqual(self._move()["phase"], "done")
        self.assertEqual(os.listdir(self.hub), [".locks"])

    def test_too_little_room_is_said_before_anything_is_copied(self):
        with mock.patch.object(model_move, "_free_bytes", return_value=1_000_000_000):
            job = self._move()
        self.assertEqual((job["phase"], job["errorCode"]), ("error", "noSpace"))
        self.assertFalse(self.new.exists())
        self.assertIn("models--org--a", os.listdir(self.hub))

    def test_a_drive_without_links_is_said_before_anything_is_copied(self):
        with mock.patch.object(model_move.os, "symlink", side_effect=OSError(errno.ENOTSUP, "not supported")):
            job = self._move()
        self.assertEqual((job["phase"], job["errorCode"]), ("error", "noLinks"))
        self.assertEqual(os.listdir(self.dest), [])
        self.assertIn("models--org--a", os.listdir(self.hub))

    def _during_the_copy(self, action):
        """Run ``action`` once, after the first file was copied."""
        real, calls = model_move._copy_file, []

        def copy(*args):
            real(*args)
            if not calls:
                calls.append(1)
                action()

        return mock.patch.object(model_move, "_copy_file", copy)

    def test_a_file_added_mid_copy_stops_the_move_and_is_kept(self):
        for name in ("models--org--a/blobs/new", "models--org--new/refs/main"):
            with self.subTest(name=name):
                added = self.hub / name

                def add():
                    added.parent.mkdir(parents=True, exist_ok=True)
                    added.write_text("new")

                before = tree(self.hub)
                with self._during_the_copy(add):
                    job = self._move()
                self.assertEqual((job["phase"], job["errorCode"]), ("error", "changed"))
                self.assertEqual(added.read_text(), "new")
                added.unlink()
                for folder in added.parents:
                    if folder == self.hub or any(folder.iterdir()):
                        break
                    folder.rmdir()
                self._assert_untouched(before)
                shutil.rmtree(self.new)

    def test_a_file_changed_mid_copy_stops_the_move(self):
        blob = self.hub / "models--org--b" / "blobs" / "hash0"
        with self._during_the_copy(lambda: blob.write_bytes(b"other content")):
            job = self._move()
        self.assertEqual(job["phase"], "error")
        self.assertEqual(blob.read_bytes(), b"other content")
        self.assertEqual(self._saved(), "")

    def test_a_file_added_after_the_check_stays_with_its_whole_model(self):
        before = tree(self.hub / "models--org--a")
        real = self.state.update_settings

        def save(request):
            (self.hub / "models--org--a" / "blobs" / "late").write_text("late")
            return real(request)

        with mock.patch.object(self.state, "update_settings", save):
            job = self._move()
        self.assertEqual((job["phase"], job["leftBehind"]), ("done", ["models--org--a"]))
        self.assertEqual(tree(self.hub / "models--org--a"), {**before, "blobs/late": "late"})
        self.assertFalse((self.hub / "models--org--b").exists())

    def test_a_file_that_cannot_be_deleted_is_named(self):
        real = os.unlink

        def unlink(path, *args, **kwargs):
            if str(path).startswith(str(self.hub / "models--org--b")):
                raise PermissionError(13, "in use", str(path))
            return real(path, *args, **kwargs)

        with mock.patch.object(model_move.os, "unlink", unlink):
            job = self._move()
        self.assertEqual((job["phase"], job["leftBehind"]), ("done", ["models--org--b"]))

    def test_nothing_is_deleted_when_the_new_place_cannot_be_saved(self):
        before = tree(self.hub)
        with mock.patch.object(self.state, "update_settings", side_effect=OSError("settings.json is held")):
            job = self._move()
        self.assertEqual(job["phase"], "error")
        self._assert_untouched(before)

    def test_a_word_of_a_download_that_an_earlier_move_brought_goes(self):
        """The move stopped, the paused download was finished at the old place, and the move is made again."""
        make_repo(self.hub, "models--a--one", {"model.gguf": b"weights"})
        make_repo(self.hub, "models--a--two", {"model.gguf": b"weights"})
        for repo in (self.hub / "models--a--two", self.dest / "models--a--one", self.dest / "models--a--two"):
            repo.mkdir(parents=True, exist_ok=True)
            (repo / BEFORE_NAME).write_text("{}")
        self.assertEqual(self._move(self.new)["phase"], "done")
        self.assertEqual([(self.dest / name / BEFORE_NAME).exists() for name in ("models--a--one", "models--a--two")], [False, True])

    def test_a_word_of_a_download_behind_a_link_stays(self):
        outside = make_repo(self.root / "other drive", "models--org--c", {"c.bin": b"c"})
        (outside / BEFORE_NAME).write_text("{}")
        (self.hub / "models--org--c").symlink_to(outside, target_is_directory=True)
        self.assertEqual(self._move()["phase"], "done")
        self.assertTrue((outside / BEFORE_NAME).exists())

    def test_a_cancel_deletes_nothing(self):
        before = tree(self.hub)
        answers = []
        with self._during_the_copy(lambda: answers.append(
                self.client.post("/api/settings/storage/move/cancel").json()["cancelled"])):
            job = self._move()
        self.assertEqual((job["phase"], answers), ("cancelled", [True]))
        self._assert_untouched(before)
        self.assertFalse(self.client.post("/api/settings/storage/move/cancel").json()["cancelled"])

    def test_another_version_at_the_new_place_is_kept_and_named(self):
        make_repo(self.dest, "models--org--a", {"config.json": b"{}", "sub/weights.bin": b"x" * 5000})
        before, theirs = tree(self.hub), tree(self.dest)
        job = self._move()
        self.assertEqual((job["phase"], job["errorCode"]), ("error", "conflict"))
        self.assertIn("models--org--a", job["error"])
        self.assertNotIn("models--org--b", job["error"])
        self.assertEqual(tree(self.dest), theirs)
        self._assert_untouched(before)

    # -- downloads and settings ----------------------------------------------------

    def test_downloads_and_a_move_keep_out_of_each_others_way(self):
        self.state._downloads["org/x"] = {"repo": "org/x", "state": "downloading"}
        self.assertEqual(self._start().status_code, 409)
        self.assertEqual(model_move.JOB.phase, "idle")
        self.state._downloads.clear()
        refused = []

        def download():
            refused.append(self.client.post("/api/models/download", json={"repo": "org/x"}).status_code)

        with self._during_the_copy(download):
            self._move()
        download()  # moved, not restarted yet
        self.assertEqual(refused, [409, 409])

    def test_after_a_move_the_folder_stays_as_saved_until_the_restart(self):
        """The backend still looks at the old, now empty folder: a second move saved a folder with no models."""
        self.assertEqual(self._move()["phase"], "done")
        models = tree(self.dest)
        other = self.root / "third"
        refused = [
            self._start(other), self._start(),
            *(self.client.post("/api/settings/storage", json={"hfCachePath": path}) for path in (str(other), "", str(self.home))),
            *(self.client.patch("/api/settings", json={"hfCachePath": path, "theme": "light"}) for path in (str(other), "")),
        ]
        for answer in refused:
            self.assertEqual(answer.status_code, 409, answer.text)
            self.assertIn("Restart the backend", str(answer.json()["detail"]))
        self.assertEqual((self._saved(), tree(self.dest), model_move.JOB.phase), (str(self.new), models, "done"))
        self.assertEqual(self.state.settings["theme"], "dark")
        # Any other setting, and the folder as it is saved, still go through.
        same = self.client.patch("/api/settings", json={"hfCachePath": str(self.new), "theme": "light"})
        self.assertEqual((same.status_code, self.state.settings["theme"]), (200, "light"))

    def test_the_folder_cannot_be_changed_while_the_models_move(self):
        answers = []
        real = model_move._delete

        def deleting(*args):
            answers.append(self.client.post("/api/settings/storage", json={"hfCachePath": ""}).status_code)
            return real(*args)

        with mock.patch.object(model_move, "_delete", deleting), self._during_the_copy(lambda: answers.append(
                self.client.post("/api/settings/storage", json={"hfCachePath": str(self.root / "third")}).status_code)):
            self.assertEqual(self._move()["phase"], "done")
        self.assertEqual((answers, self._saved()), ([409, 409], str(self.new)))

    def _notices(self) -> list[dict]:
        found = self.client.get("/api/settings/storage/notices").json()["notices"]
        return [notice for notice in found if notice["kind"] == "oldModels"]

    def test_old_copies_left_by_an_app_that_was_killed_are_named_at_the_next_start(self):
        class Killed(BaseException):
            """Stands for kill -9: nothing after it runs."""

        real = model_move._delete

        def stopped(old, plan):
            real(old, {rel: entry for rel, entry in plan.items() if rel.startswith("models--org--a")})
            self.assertEqual(self._notices(), [])  # the running move says it itself
            raise Killed

        def run(*args):
            try:
                model_move._move(*args[:-1])
            except Killed:
                model_move.JOB.done = True

        with mock.patch.object(model_move, "_delete", stopped), mock.patch.object(model_move, "_run", run):
            self._start()
            self._finish()
        # The next start: no job, and the new folder in use.
        model_move.JOB = model_move.MoveJob()
        with mock.patch.dict(os.environ, {"HF_HOME": str(self.new)}):
            self.assertEqual([(n["path"], n["kind"]) for n in self._notices()], [(str(self.hub), "oldModels")])
            shutil.rmtree(self.hub / "models--org--b")
            self.assertEqual(self._notices(), [])
        self.assertEqual(sorted(os.listdir(self.dest)), ["models--org--a", "models--org--b"])

    def test_a_move_that_ends_leaves_no_word_for_the_next_start(self):
        for target, delete, phase in ((self.new, False, "done"), (self.new, True, "done")):
            self.assertEqual(self._move(target, delete)["phase"], phase)
            self.assertEqual(list(self.root.glob("model-move*")), [])
            self._reset()
        make_repo(self.hub, "models--org--c", {"c.bin": b"c"})
        with mock.patch.object(self.state, "update_settings", side_effect=OSError("disk full")):
            self.assertEqual(self._move(self.root / "third")["phase"], "error")
        self.assertEqual(list(self.root.glob("model-move*")), [])

    def test_after_a_failed_or_cancelled_move_the_folder_can_be_changed(self):
        with self._during_the_copy(lambda: self.client.post("/api/settings/storage/move/cancel")):
            self.assertEqual(self._move()["phase"], "cancelled")
        self.assertEqual(self.client.post("/api/settings/storage", json={"hfCachePath": str(self.root / "x")}).status_code, 200)
        self.assertEqual(self._move()["phase"], "done")

    def test_a_folder_fixed_by_the_environment_is_not_moved(self):
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(self.hub)}):
            self.assertEqual(self._start().status_code, 409)

    @unittest.skipUnless(sys.platform == "win32", "junctions are a Windows thing")
    def test_a_junction_is_not_followed(self):
        import _winapi

        outside = make_repo(self.root / "other", "models--org--j", {"j.bin": b"j"})
        _winapi.CreateJunction(str(outside), str(self.hub / "models--org--j"))
        before = tree(self.root / "other")
        self._move()
        self.assertEqual(tree(self.root / "other"), before)


if __name__ == "__main__":
    unittest.main()
