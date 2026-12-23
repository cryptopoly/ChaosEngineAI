"""The project list reads a film again only when its file changed, and is right after every kind of change."""

import json
import os
import shutil
import time
from unittest import mock

from backend_service.storyboard import store as store_module
from backend_service.storyboard.models import BatchRecord, BatchResult
from backend_service.storyboard.store import PROJECT_FILE, ProjectStore
from tests.storyboard_fixtures import StoreCase


class ProjectListTests(StoreCase):
    def file(self, project):
        return self.folder(project) / PROJECT_FILE

    def age(self, *projects, seconds=3600.0):
        """As if these films were saved an hour ago."""
        for project in projects:
            when = time.time() - seconds
            os.utime(self.file(project), (when, when))

    def listed(self, store=None):
        """The list, and how many films were read for it."""
        with mock.patch.object(store_module, "parse_project", wraps=store_module.parse_project) as read:
            rows = (store or self.store).list()
        return {row["id"]: row for row in rows}, read.call_count

    def test_a_film_is_read_once_while_nothing_changes(self):
        one, two = self.new(shots=2), self.new()
        self.age(one, two)
        first, read = self.listed()
        self.assertEqual(read, 2)
        again, read = self.listed()
        self.assertEqual(read, 0)
        self.assertEqual(again, first)
        self.assertEqual(again[one.id], {"id": one.id, "name": "Lighthouse", "revision": one.revision, "shots": 2,
                                         "createdAt": one.createdAt, "variantOf": None})
        again[one.id]["name"] = "changed by the caller"
        self.assertEqual(self.listed()[0], first)

    def test_a_rename_an_undo_and_another_window_show(self):
        project = self.new(shots=1)
        self.age(project)
        self.listed()
        other = ProjectStore(self.root)  # each request, and each window, has a store of its own
        project = other.mutate(project.id, project.revision, lambda p, folder: setattr(p, "name", "Harbour"), "edit_project")
        self.assertEqual(self.listed()[0][project.id]["name"], "Harbour")
        project = self.store.undo(project.id, project.revision)
        self.age(project)
        for store in (other, self.store):
            row = self.listed(store)[0][project.id]
            self.assertEqual((row["name"], row["revision"]), ("Lighthouse", project.revision))

    def test_a_new_film_and_a_deleted_one(self):
        kept, gone = self.new(), self.new()
        self.age(kept, gone)
        self.listed()
        self.store.delete(gone.id, gone.revision)
        new = self.new()
        self.assertEqual(set(self.listed()[0]), {kept.id, new.id})
        # Its folder brought back from a backup, with the time it had there.
        shutil.copytree(self.folder(kept), self.folder(gone))
        data = json.loads(self.file(gone).read_text())
        self.file(gone).write_text(json.dumps({**data, "id": gone.id, "name": "From the backup"}))
        self.age(gone)
        self.assertEqual(self.listed()[0][gone.id]["name"], "From the backup")

    def test_a_restored_file_with_an_old_time(self):
        project = self.new()
        self.age(project, seconds=7200)
        backup = self.base / "backup.json"
        shutil.copy2(self.file(project), backup)
        project = self.store.mutate(project.id, project.revision, lambda p, folder: setattr(p, "name", "Harbour"), "edit_project")
        self.age(project)
        self.assertEqual(self.listed()[0][project.id]["name"], "Harbour")
        shutil.copy2(backup, self.file(project))
        self.assertEqual(self.listed()[0][project.id]["name"], "Lighthouse")

    def test_a_file_changed_by_hand(self):
        project = self.new()
        self.age(project)
        self.listed()
        text = self.file(project).read_text()
        self.file(project).write_text(text.replace("Lighthouse", "Lightship!"))  # as long as before
        self.assertEqual(self.listed()[0][project.id]["name"], "Lightship!")
        self.file(project).write_text("{ not json")
        self.age(project)
        for _ in range(2):
            self.assertIn("error", self.listed()[0][project.id])
        self.file(project).write_text(text)
        self.assertEqual(self.listed()[0][project.id]["name"], "Lighthouse")

    def test_two_saves_within_the_same_second(self):
        """Where the disk keeps whole seconds, and the second file gets the place the first one had."""
        project = self.new()
        now = int(time.time())

        def save(name):
            self.file(project).write_text(self.file(project).read_text().replace("Lighthouse", name).replace("Harbour 01", name))
            os.utime(self.file(project), (now, now))

        real = store_module._file_stamp
        with mock.patch.object(store_module, "_file_stamp", lambda path: (*real(path)[:1], 0, *real(path)[2:])):
            save("Harbour 01")
            self.assertEqual(self.listed()[0][project.id]["name"], "Harbour 01")
            save("Lighthouse")
            self.assertEqual(self.listed()[0][project.id]["name"], "Lighthouse")

    def test_a_time_ahead_of_the_clock_is_not_trusted(self):
        project = self.new()
        self.age(project, seconds=-3600)
        self.listed()
        self.assertEqual(self.listed()[1], 1)

    def test_work_a_dead_process_left_is_still_made_honest(self):
        project = self.new(shots=1)

        def leave_running(p, folder):
            p.shots[0].status = "running"
            p.batches.append(BatchRecord(id="b_00000001", what="still", state="running", createdAt=time.time(),
                                         results=[BatchResult(shotId=p.shots[0].id, kind="still", state="running")]))

        store_module.LIVE_BATCHES.add("b_00000001")
        self.addCleanup(store_module.LIVE_BATCHES.discard, "b_00000001")
        project = self.store.mutate(project.id, project.revision, leave_running, "batch", reversible=False)
        self.age(project)
        self.assertEqual(self.listed()[0][project.id]["revision"], project.revision)
        store_module.LIVE_BATCHES.discard("b_00000001")  # the app stopped, and started again
        revision = self.listed()[0][project.id]["revision"]
        self.assertEqual(revision, project.revision + 1)
        self.assertEqual(self.store.load(project.id).revision, revision)
