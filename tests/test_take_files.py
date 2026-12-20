"""B1510: the files of a discarded take are freed only once no Undo or Redo can bring the take back, only inside the
project's own media folder, never while a run is open, and never through a link."""

import os
from types import SimpleNamespace
from unittest import mock

from backend_service.storyboard import take_files
from backend_service.storyboard.store import LIVE_BATCHES, _encode
from tests.storyboard_fixtures import StoreCase, png


class FreeTakesTests(StoreCase):
    def three_takes(self):
        p = self.new(shots=1)
        sid = p.shots[0].id
        for n in range(3):
            p = self.op(p, "import_take", shotId=sid, still=str(png(self.src / f"s{n}.png", (n * 40, 10, 10))))
        return p, sid

    def free(self, p):
        return take_files.free_unreachable(p, self.store.folder(p.id), _encode(p).decode("utf-8"))

    def take_dir(self, p, sid, take_id):
        return self.store.folder(p.id) / "media" / sid / take_id

    def test_a_discarded_take_stays_while_undo_can_reach_it(self):
        p, sid = self.three_takes()
        gone = [t.id for t in p.shots[0].takes if t.id != p.shots[0].activeTake][0]
        p = self.op(p, "remove_takes", shotId=sid, takeIds=[gone])
        self.assertEqual(self.free(p), [])
        self.assertTrue(self.take_dir(p, sid, gone).is_dir())
        p = self.store.undo(p.id, p.revision)  # Undo brings it back whole
        self.assertIn(gone, [t.id for t in p.shots[0].takes])
        self.assertTrue((self.store.folder(p.id) / p.shots[0].take(gone).still).is_file())

    def test_an_older_entry_that_names_the_take_keeps_it(self):
        # Undoing any older change would bring the take back (a replay never drops a take), so it counts too.
        p, sid = self.three_takes()
        gone = [t.id for t in p.shots[0].takes if t.id != p.shots[0].activeTake][0]
        p = self.op(p, "edit_shot", shotId=sid, title="renamed")
        edit_rev = p.revision
        p = self.op(p, "remove_takes", shotId=sid, takeIds=[gone])
        reach_edit_only = p.model_copy(update={"undoStack": [edit_rev], "redoStack": []})
        self.assertEqual(self.free(reach_edit_only), [])
        self.assertTrue(self.take_dir(p, sid, gone).is_dir())

    def test_out_of_undo_reach_frees_only_that_take_folder(self):
        p, sid = self.three_takes()
        shot = p.shots[0]
        gone = [t.id for t in shot.takes if t.id != shot.activeTake][0]
        p = self.op(p, "remove_takes", shotId=sid, takeIds=[gone])
        folder = self.store.folder(p.id)
        other = (folder / "media" / sid / "end-1.png")  # a shot file outside any take folder
        png(other)
        unknown = folder / "media" / sid / "notes"
        unknown.mkdir()
        (unknown / "keep.txt").write_text("mine")
        past = p.model_copy(update={"undoStack": [], "redoStack": []})  # every Undo that named it has gone by
        self.assertEqual(self.free(past), [f"media/{sid}/{gone}"])
        self.assertFalse(self.take_dir(p, sid, gone).exists())
        for take in p.shots[0].takes:  # the takes still in the shot are whole
            self.assertTrue((folder / take.still).is_file())
        self.assertTrue(other.is_file())
        self.assertTrue((unknown / "keep.txt").is_file())

    def test_a_still_another_take_uses_keeps_its_folder(self):
        p, sid = self.three_takes()
        shot = p.shots[0]
        source = [t for t in shot.takes if t.id != shot.activeTake][0]
        # A clip take made from that picture points at the source take's still (a variation clip does).
        data = p.model_dump(mode="json")
        for take in data["shots"][0]["takes"]:
            if take["id"] == shot.activeTake:
                take["still"] = source.still
        p = p.model_validate(data)
        p = p.model_copy(update={"undoStack": [], "redoStack": []})
        p.shots[0].takes = [t for t in p.shots[0].takes if t.id != source.id]
        self.assertNotIn(source.id, [t.id for t in p.shots[0].takes])
        self.assertNotIn(f"media/{sid}/{source.id}", self.free(p))
        self.assertTrue(self.take_dir(p, sid, source.id).is_dir())

    def test_nothing_is_freed_while_a_run_is_open_or_history_cannot_be_read(self):
        p, sid = self.three_takes()
        gone = [t.id for t in p.shots[0].takes if t.id != p.shots[0].activeTake][0]
        p = self.op(p, "remove_takes", shotId=sid, takeIds=[gone])
        past = p.model_copy(update={"undoStack": [], "redoStack": []})
        with mock.patch.object(take_files, "_reachable_text", return_value=None):
            self.assertEqual(self.free(past), [])
        text = _encode(past).decode("utf-8")
        folder = self.store.folder(p.id)
        for state, live in (("queued", False), ("running", False), ("done", True)):
            record = SimpleNamespace(id="b_live0000", state=state)
            if live:
                LIVE_BATCHES.add("b_live0000")
                self.addCleanup(LIVE_BATCHES.discard, "b_live0000")
            stand_in = SimpleNamespace(batches=[record], undoStack=[], redoStack=[])
            self.assertEqual(take_files.free_unreachable(stand_in, folder, text), [])
        self.assertTrue(self.take_dir(p, sid, gone).is_dir())

    def test_links_are_never_followed(self):
        p, sid = self.three_takes()
        gone = [t.id for t in p.shots[0].takes if t.id != p.shots[0].activeTake][0]
        p = self.op(p, "remove_takes", shotId=sid, takeIds=[gone])
        outside = self.base / "outside.png"
        png(outside)
        try:
            os.symlink(outside, self.take_dir(p, sid, gone) / "linked.png")
        except OSError:
            self.skipTest("this account cannot make symbolic links")
        past = p.model_copy(update={"undoStack": [], "redoStack": []})
        self.assertEqual(self.free(past), [])
        self.assertTrue(outside.is_file())
        self.assertTrue(self.take_dir(p, sid, gone).is_dir())

    def test_the_store_tidies_at_its_history_prune(self):
        p = self.new(shots=1)
        with mock.patch.object(take_files, "free_unreachable", side_effect=RuntimeError("boom")) as free:
            while p.revision < 50:
                p = self.op(p, "edit_project", name=f"n{p.revision}")
        self.assertEqual(free.call_count, 1)  # once, at revision 50; its failure never fails the change
        self.assertEqual(p.revision, 50)
