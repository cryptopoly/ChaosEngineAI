"""The clip editor leaves a person's clips as they are (D0246): a new editor project matches no colours, and an older one
nobody chose a colour setting in is switched off once, at the start of the app. Studio films keep Medium."""

import json
import unittest

from backend_service.storyboard import bundle, variants
from tests.storyboard_fixtures import StoreCase, fake_mp4


class NewProjectTests(StoreCase):
    def test_the_editor_starts_with_no_matching_and_a_studio_film_with_medium(self):
        mine, film = self.store.create("Holiday", editor=True), self.store.create("Lighthouse")
        self.assertEqual(self.store.load(mine.id).export.colour.match, "off")
        self.assertEqual(self.store.load(film.id).export.colour.match, "medium")


class OlderProjectTests(StoreCase):
    def older(self, editor=True):
        """A project as it was made before: matching on Medium without anybody asking for it."""
        project = self.store.create("Holiday", editor=editor)
        path = self.folder(project) / "project.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["export"]["colour"]["match"] = "medium"
        path.write_text(json.dumps(data), encoding="utf-8")
        return self.store.load(project.id)

    def with_a_clip(self, project):
        return self.op(project, "add_media", paths=[str(fake_mp4(self.src / "beach.mp4"))])

    def match_after_a_start(self, project):
        self.store.reconcile_all()
        return self.store.load(project.id).export.colour.match

    def test_one_nobody_chose_a_colour_in_is_switched_off(self):
        empty, used = self.older(), self.with_a_clip(self.older())
        self.assertEqual(self.match_after_a_start(empty), "off")
        self.assertEqual(self.match_after_a_start(used), "off")
        self.assertEqual(self.store.load(used.id).revision, used.revision + 1)

    def test_undo_of_an_earlier_export_change_does_not_bring_the_matching_back(self):
        project = self.op(self.with_a_clip(self.older()), "edit_project", export={"loudnessLufs": -23})
        self.assertEqual(self.match_after_a_start(project), "off")
        undone = self.store.undo(project.id, self.store.load(project.id).revision)
        self.assertEqual((undone.export.loudnessLufs, undone.export.colour.match), (-16, "off"))

    def test_a_chosen_colour_stays(self):
        project = self.with_a_clip(self.older())
        for match in ("strong", "medium"):  # back on Medium by hand: that is a choice too
            project = self.op(project, "edit_project", export={"colour": {"match": match}})
        self.assertEqual(self.match_after_a_start(project), "medium")

        graded = self.op(self.with_a_clip(self.older()), "edit_project", export={"colour": {"look": "warm"}})
        self.assertEqual(self.match_after_a_start(graded), "medium")

    def test_medium_chosen_in_a_new_project_stays(self):
        project = self.store.create("New", editor=True)
        project = self.op(project, "edit_project", export={"colour": {"match": "medium"}})
        self.assertEqual(self.match_after_a_start(project), "medium")

    def test_what_cannot_be_told_stays(self):
        used = self.with_a_clip(self.older())
        copied = variants.duplicate(self.store, used.id, "Copy")  # copies carry no history of the choice
        imported = bundle.import_bundle(self.store, bundle.export_bundle(self.store, used.id))
        self.assertEqual(self.match_after_a_start(copied), "medium")
        self.assertEqual(self.match_after_a_start(imported), "medium")

        lost = self.with_a_clip(self.older())
        (self.folder(lost) / "history" / "00000002.json").unlink()
        self.assertEqual(self.match_after_a_start(lost), "medium")

        damaged = self.with_a_clip(self.older())
        (self.folder(damaged) / "history" / "00000002.json").write_text("{", encoding="utf-8")
        self.assertEqual(self.match_after_a_start(damaged), "medium")

    def test_a_studio_film_is_left_alone(self):
        film = self.with_a_clip(self.older(editor=False))
        self.assertEqual(self.match_after_a_start(film), "medium")
        self.assertEqual(self.store.load(film.id).revision, film.revision)


if __name__ == "__main__":
    unittest.main()
