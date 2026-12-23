"""A deleted project stays deleted: work that was still going (waveform peaks, a preview copy, a picture for the Colour
group, an import, a render about to start) never writes its folder again. The moment of the delete is set by hand."""

import json
import os
import shutil
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from backend_service.storyboard import (
    bundle, captions, colour, colour_preview, media, ops, otio_export, peaks, proxy, thumbs, timeline)
from backend_service.storyboard.ffmpeg_bin import FfmpegMissing, ffmpeg_exe
from backend_service.storyboard.render_adapter import RenderJob, RenderManager
from backend_service.storyboard.store import PROJECT_FILE, ProjectNotFound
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

    def writers(self):
        """Everything that writes into the project's folder while it is only read: (its name, the call)."""
        project = self.op(self.project, "edit_project", export={"captionsBurn": True})
        still = self.at.resolve() / project.shots[0].active().still
        plan = {"out_path": str(self.at / "exports" / "film.mp4"), "work_dir": str(self.at / "cache" / "render"), "shots": []}

        def render():
            job = RenderJob(self.project.id, plan)
            with mock.patch("backend_service.storyboard.render_adapter.render", lambda *_a: job.out_path.write_bytes(b"x")):
                RenderManager()._run(job)
            raise media.MediaError(job.error)

        return [("captions", lambda: captions.write_srt(project, self.at, [])),
                ("timeline file", lambda: otio_export.write_otio(project, self.at)),
                ("captions of a film or preview", lambda: timeline.build_render_plan(project, True, self.at)),
                ("small picture", lambda: thumbs.thumbnail(self.at, still, 128)),
                ("stage", lambda: media.stage(self.at, self.src / "s.png")),
                ("bundle", lambda: bundle.export_bundle(mock.Mock(load=lambda _i: project, folder=lambda _i: self.at), project.id)),
                ("render", render)]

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

    def files(self):
        return sorted(p.relative_to(self.at).as_posix() for p in self.at.rglob("*") if p.is_file())

    def with_texts(self):
        """Captions with words and a timeline that needs no real clip."""
        for target, name, value in ((captions, "to_srt", "1\n"), (otio_export, "build_otio", ({}, []))):
            patcher = mock.patch.object(target, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_a_deleted_project_whose_folder_an_open_file_keeps_gets_no_file(self):
        """QA 2 F: Windows keeps the folder while a file in it is open; what is still going must not write there."""
        self.with_texts()
        writers = self.writers()
        with mock.patch("backend_service.storyboard.store.shutil.rmtree"):  # nothing goes but project.json
            self.store.delete(self.project.id, self.store.load(self.project.id).revision)
        for sub in ("exports", "cache/render", "cache/thumbs", "cache/incoming"):
            (self.at / sub).mkdir(parents=True, exist_ok=True)
        before = self.files()
        for name, write in writers:
            with self.subTest(name), self.assertRaises(ValueError) as caught:
                write()
            self.assertIn("Unknown project", str(caught.exception), name)
        self.assertEqual(self.files(), before)

    def test_a_preview_copy_that_waited_its_turn_and_a_measured_colour(self):
        (self.at / "cache" / "proxies").mkdir(parents=True, exist_ok=True)
        work = self.at / "cache" / "render"
        work.mkdir(parents=True, exist_ok=True)
        (self.at / PROJECT_FILE).unlink()
        before, out = self.files(), self.at / proxy.PROXY_DIR / "0-v1.mp4"
        with mock.patch.object(proxy.ffmpeg_bin, "ffmpeg_exe", return_value="ffmpeg"), \
                mock.patch.object(proxy.subprocess, "run") as run:
            proxy._make(self.src / "c.mp4", out)  # noqa: SLF001
        run.assert_not_called()
        self.addCleanup(proxy._state.pop, str(out), None)  # noqa: SLF001
        shot = mock.Mock(hash="h", trim_in=0.0, trim_out=None, still=False, video="v.mp4")
        with mock.patch.object(colour, "sample_rgb", return_value=np.zeros((1, 2, 2, 3))), self.assertRaises(ProjectNotFound):
            colour.Finisher(mock.Mock(), work, "ffmpeg", self.at).stats(shot)
        self.assertEqual(self.files(), before)

    def test_captions_still_being_written_when_the_project_goes(self):
        def slow(_items):
            with mock.patch("backend_service.storyboard.store.shutil.rmtree"):
                self.gone("1\n")()
            return "1\n"

        with mock.patch.object(captions, "to_srt", slow), self.assertRaises(ProjectNotFound):
            captions.write_srt(self.project, self.at, [])
        self.assertFalse([f for f in self.files() if f.startswith("exports")])

    def test_a_film_that_ends_after_its_project_went_writes_no_captions(self):
        job = RenderJob(self.project.id, {"out_path": str(self.at / "exports" / "film.mp4"), "work_dir": str(self.at / "cache" / "render"),
                                          "shots": [], "sidecar_srt": {"path": str(self.at / "exports" / "film.srt"), "text": "1"}})
        (self.at / "cache" / "render").mkdir(parents=True, exist_ok=True)

        def ends(*_args):
            (self.at / PROJECT_FILE).unlink()
            (self.at / "exports" / "film.mp4").write_bytes(b"x")

        with mock.patch("backend_service.storyboard.render_adapter.render", ends):
            RenderManager()._run(job)
        self.assertEqual([f for f in self.files() if f.startswith("exports")], ["exports/film.mp4"])
        manifest = self.at / "cache" / "render" / "manifest-export.json"
        self.assertEqual(json.loads(manifest.read_text(encoding="utf-8"))["state"], "running")  # nothing was written later

    def test_a_caption_file_the_system_refuses_is_said_plainly_and_the_film_stands(self):
        exports = self.at / "exports"
        job = RenderJob(self.project.id, {"out_path": str(exports / "film.mp4"), "work_dir": str(self.at / "cache" / "render"),
                                          "shots": [], "sidecar_srt": {"path": str(exports / "film.srt"), "text": "1"}})
        refused = PermissionError(13, "Permission denied", str(exports / "film.srt"))
        with mock.patch("backend_service.storyboard.render_adapter.render", lambda *_a: job.out_path.write_bytes(b"x")), \
                mock.patch("backend_service.storyboard.render_adapter.write_atomic", side_effect=refused):
            RenderManager()._run(job)
        self.assertEqual((job.state, job.warnings), ("done", [f"The caption file could not be written. {media.REFUSED}"]))

    @unittest.skipIf(os.name == "nt" or getattr(os, "geteuid", lambda: 0)() == 0, "file permissions do not refuse here")
    def test_a_folder_that_refuses_new_files_is_said_plainly(self):
        self.with_texts()
        writers = self.writers()
        folders = [self.at / sub for sub in ("exports", "cache/render", "cache/thumbs", "cache/incoming")]
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)
            folder.chmod(0o500)
            self.addCleanup(folder.chmod, 0o700)
        for name, write in writers:
            with self.subTest(name), self.assertRaises(ValueError) as caught:
                write()
            self.assertEqual(str(caught.exception), media.REFUSED, name)
        (self.at / "cache").chmod(0o500)  # and one that cannot get the folder itself
        self.addCleanup((self.at / "cache").chmod, 0o700)
        with self.assertRaises(ValueError) as caught:
            media.make_dir(self.at, "cache/new")
        self.assertEqual(str(caught.exception), media.REFUSED)

    def test_only_a_refusal_in_the_projects_own_folder_is_called_one(self):
        def refused(*path):
            with media.writing(self.at):
                raise PermissionError(13, "Permission denied", *path)

        for path in ((str(self.at / "exports" / "film.srt"),), (str(self.at.resolve() / "exports" / "film.srt"),), ()):
            with self.assertRaises(media.MediaError) as caught:
                refused(*path)
            self.assertEqual(str(caught.exception), media.REFUSED)
        with self.assertRaises(PermissionError):  # a program that may not run is another fault
            refused(str(self.src / "ffmpeg"))
        (self.at / PROJECT_FILE).unlink()
        with self.assertRaises(ProjectNotFound):
            refused(str(self.at / "exports" / "film.srt"))

    def test_a_colour_frame_the_system_refuses_is_said_plainly(self):
        project = self.op(self.project, "edit_project", export={"colour": {"look": "warm"}})
        frame = lambda: colour_preview.frame(project, self.at, project.shots[0].id, "after")  # noqa: E731

        def refuse(path, *_args, **_kwargs):
            raise PermissionError(13, "Permission denied", str(path))

        with mock.patch.object(colour_preview.ffmpeg_bin, "ffmpeg_exe", return_value="ffmpeg"), \
                mock.patch.object(colour_preview.ffmpeg_bin, "ffmpeg_filters", return_value={"lut3d"}), \
                mock.patch.object(colour, "shot_key_part", return_value=["x"]), \
                mock.patch.object(colour, "cube_text", return_value="1"), \
                mock.patch.object(colour.Finisher, "move_for", return_value=None), \
                mock.patch.object(Path, "write_text", refuse), self.assertRaises(media.MediaError) as caught:
            frame()
        self.assertEqual(str(caught.exception), media.REFUSED)

    def test_a_bundle_still_being_written_when_the_project_goes_is_not_kept(self):
        def goes(_project):
            (self.at / PROJECT_FILE).unlink()  # an open file keeps the rest of the folder
            return {}

        with mock.patch.object(bundle, "bundle_json", goes), self.assertRaises(ProjectNotFound):
            bundle.export_bundle(self.store, self.project.id)
        self.assertEqual([f for f in self.files() if f.startswith("exports")], [])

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
