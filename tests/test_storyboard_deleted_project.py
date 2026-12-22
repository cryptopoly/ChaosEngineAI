"""A deleted project stays deleted: work that was still going (waveform peaks, a preview copy, a picture for the Colour
group, an import, a render about to start) never writes its folder again. The moment of the delete is set by hand."""

import shutil
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from backend_service.storyboard import (
    captions, colour, colour_preview, media, ops, otio_export, peaks, proxy, thumbs, timeline)
from backend_service.storyboard.ffmpeg_bin import FfmpegMissing, ffmpeg_exe
from backend_service.storyboard.render_adapter import RenderJob, RenderManager
from backend_service.storyboard.store import ProjectNotFound
from tests.storyboard_fixtures import StoreCase, fake_mp4, fake_wav, png
from tests.test_storyboard_routes import H, StoryboardRouteCase


class PeaksRouteTests(StoryboardRouteCase):
    def test_a_project_deleted_while_its_waveform_is_read_stays_deleted(self):
        pid, data = self.create(shots=0)
        data = self.op(pid, data["project"]["revision"], "add_audio",
                       {"path": str(fake_wav(self.src / "song.wav")), "kind": "music", "start": 0})
        rel = data["project"]["audio"][0]["source"]["path"]
        reading, deleted, answers = threading.Event(), threading.Event(), []

        def slow(path, buckets):
            reading.set()
            deleted.wait(10)
            return {"peaks": [1.0], "durationS": 1.0}

        with mock.patch.object(peaks, "compute_peaks", slow):
            page = threading.Thread(target=lambda: answers.append(
                self.client.get(f"/api/storyboard/projects/{pid}/peaks", params={"path": rel}, headers=H)))
            page.start()
            self.assertTrue(reading.wait(10))
            revision = data["project"]["revision"]
            gone = self.client.delete(f"/api/storyboard/projects/{pid}?revision={revision}", headers=H)
            deleted.set()
            page.join(10)
        self.assertEqual((gone.status_code, gone.json()["leftover"]), (200, 0), gone.text)
        self.assertEqual((answers[0].status_code, answers[0].json()["peaks"]), (200, [1.0]))
        self.assertEqual(list((self.base / "storyboards").iterdir()), [])


class WriterTests(StoreCase):
    def setUp(self):
        super().setUp()
        self.project = self.new(shots=1)
        self.project = self.op(self.project, "import_take", shotId=self.project.shots[0].id,
                               still=str(png(self.src / "s.png")), clip=str(fake_mp4(self.src / "c.mp4")))
        self.at = self.folder(self.project)

    def gone(self, result=None):
        """What the patched step does: the project is deleted at that moment."""
        def step(*_args, **_kwargs):
            if self.at.exists():
                self.store.delete(self.project.id, self.store.load(self.project.id).revision)
            return result
        return step

    def stays_gone(self):
        self.assertEqual(list(self.root.iterdir()), [])

    def test_an_import(self):
        real = media.stage

        def late(folder, src):
            self.gone()()
            return real(folder, src)

        with mock.patch.object(media, "stage", late), self.assertRaises(ProjectNotFound):
            ops.run_op(self.store, self.project.id, self.project.revision, "add_audio",
                       {"path": str(fake_wav(self.src / "a.wav")), "kind": "music", "start": 0})
        self.stays_gone()

    def test_a_made_still_shrunk_to_the_films_size(self):
        self.gone()()
        self.assertIsNone(media.fit_picture(self.at, self.src / "s.png", 8, 8))
        self.stays_gone()

    def test_a_small_picture_for_a_grid(self):
        still = self.at.resolve() / self.project.shots[0].active().still
        name = mock.Mock(sha256=self.gone(mock.Mock(hexdigest=lambda: "0" * 64)))
        with mock.patch.object(thumbs, "hashlib", name), self.assertRaises(ProjectNotFound):
            thumbs.thumbnail(self.at, still, 128)
        self.stays_gone()

    def test_a_preview_copy(self):
        with mock.patch.object(proxy, "_clip_needs", self.gone(True)), self.assertRaises(ProjectNotFound):
            proxy.proxies(self.project, self.at)
        self.stays_gone()

    def test_captions_and_the_editors_timeline_file(self):
        self.gone()()
        for write in (lambda: captions.write_srt(self.project, self.at, []), lambda: otio_export.write_otio(self.project, self.at)):
            with mock.patch.object(otio_export, "build_otio", return_value=({}, [])), self.assertRaises(ProjectNotFound):
                write()
            self.stays_gone()

    def test_captions_for_a_film(self):
        project = self.op(self.project, "edit_project", export={"captionsBurn": True})
        with mock.patch.object(captions, "to_srt", self.gone("1\n")), self.assertRaises(ProjectNotFound):
            timeline.build_render_plan(project, False, self.at)
        self.stays_gone()

    def test_a_render_that_starts_as_the_project_goes(self):
        self.gone()()
        job = RenderJob(self.project.id, {"out_path": str(self.at / "exports" / "film.mp4"),
                                          "work_dir": str(self.at / "cache" / "render"), "shots": []})
        RenderManager()._run(job)
        self.assertEqual(job.state, "failed")
        self.stays_gone()

    def test_a_frame_with_its_colour_finish(self):
        try:
            ffmpeg_exe()
        except FfmpegMissing as exc:
            self.skipTest(str(exc))
        project = self.op(self.project, "edit_project", export={"colour": {"look": "warm"}})
        shot = project.shots[0].id
        with mock.patch.object(colour, "shot_key_part", return_value=["x"]), \
                mock.patch.object(colour_preview.colour.Finisher, "move_for", self.gone(None)), \
                self.assertRaises(ProjectNotFound):
            colour_preview.frame(project, self.at, shot, "after")
        self.stays_gone()

    def test_the_colour_of_a_clip_measured_for_that_frame(self):
        work = self.at / "cache" / "render"
        work.mkdir(parents=True)
        finisher = colour.Finisher(mock.Mock(), work, "ffmpeg")
        shot = mock.Mock(hash="h", trim_in=0.0, trim_out=None, still=False, video="v.mp4")
        with mock.patch.object(colour, "sample_rgb", self.gone(np.zeros((4, 3)))):
            finisher.stats(shot)
        self.stays_gone()

    def test_a_file_that_lands_while_the_folder_is_removed_goes_too(self):
        real, passes = shutil.rmtree, []

        def rmtree(path, *args, **kwargs):
            real(path, *args, **kwargs)
            passes.append(path)
            if len(passes) == 1:  # ffmpeg opened its file between the listing and the removal of the folder
                (Path(path) / "cache").mkdir(parents=True)
                (Path(path) / "cache" / "copy.part.mp4").write_bytes(b"x")

        with mock.patch("backend_service.storyboard.store.shutil.rmtree", rmtree):
            result = self.store.delete(self.project.id, self.project.revision)
        self.assertEqual(result["leftover"], 0)
        self.stays_gone()


if __name__ == "__main__":
    unittest.main()
