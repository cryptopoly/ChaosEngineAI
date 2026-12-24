"""An export that fails on one clip says which shot (VID-04): its place and title in the job, kept across a restart."""

import subprocess
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

from backend_service.storyboard import assemble, ffmpeg_bin, longrun, render_adapter
from backend_service.storyboard.render_adapter import RenderJob, RenderManager
from backend_service.storyboard.timeline import build_render_plan
from tests.storyboard_fixtures import StoreCase, png


def _ffmpeg() -> str | None:
    try:
        return ffmpeg_bin.ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return None


class FilmCase(StoreCase):
    def film(self):
        project = self.op(self.store.create("Holiday", {"width": 320, "height": 180, "fps": 24}, editor=True), "add_media",
                          paths=[str(png(self.src / f"{name}.png")) for name in ("Harbour", "Beach")], pictureSeconds=0.5)
        return self.op(project, "add_media", paths=[str(png(self.src / "x.png"))], pictureSeconds=0.5, index=0)

    def run_with(self, project, error=None, **kwargs):
        manager = RenderManager()
        plan = build_render_plan(project, preview=False, folder=self.folder(project))
        with mock.patch.object(render_adapter, "render", side_effect=error) if error else nullcontext():
            job = manager.start(project.id, plan, **kwargs)
            self.assertTrue(job.done.wait(120))
        return job


class FailedShotTests(FilmCase):
    def test_the_job_names_the_shot_by_its_place_and_title(self):
        project = self.film()
        broken = assemble.ShotRenderError(project.shots[1].id, "Could not read media file clip.mp4: x", unreadable=True)
        job = self.run_with(project, broken)
        named = {"id": project.shots[1].id, "number": 2, "title": "Harbour", "unreadable": True}
        self.assertEqual(job.state, "failed")
        self.assertEqual(job.describe()["failedShot"], named)
        self.assertIn("Could not read media file clip.mp4", job.error)  # the technical text stays as it was
        again = RenderManager().status(project.id, self.folder(project))  # read back after a restart
        self.assertEqual((again.state, again.describe()["failedShot"]), ("failed", named))

    def test_another_failure_names_no_shot(self):
        project = self.film()
        self.assertNotIn("failedShot", self.run_with(project, assemble.RenderError("the mix failed")).describe())

    def test_the_banner_names_the_shot_too(self):
        project = self.film()
        with mock.patch.object(longrun, "LONG_RENDER_SECONDS", -1), mock.patch.object(longrun, "notify") as notify:
            self.run_with(project, assemble.ShotRenderError(project.shots[2].id, "ffmpeg failed: x"), notify=True)
        self.assertEqual(notify.call_args.args, ("The render stopped", "It stopped at shot 3 (Beach)."))

    def test_an_older_manifest_has_no_shot(self):
        job = RenderJob.from_manifest({"state": "failed", "error": "RuntimeError: x"}, self.base, "p")
        self.assertNotIn("failedShot", job.describe())


@unittest.skipUnless(_ffmpeg(), "ffmpeg is not available")
class RealFailureTests(FilmCase):
    def broken(self, content: bytes):
        """A film whose second shot is a clip that was fine when it was added and holds ``content`` now."""
        clip = self.src / "Harbour.mp4"
        subprocess.run([_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=1", "-c:v", "mpeg4",
                        str(clip)], check=True, timeout=60)
        project = self.op(self.store.create("Holiday", {"width": 320, "height": 180, "fps": 24}, editor=True), "add_media",
                          paths=[str(png(self.src / "Beach.png")), str(clip)], pictureSeconds=0.5)
        stored = Path(self.folder(project)) / project.shots[1].active().clip
        stored.unlink()  # its own file: the import may share the bytes with the person's one
        stored.write_bytes(content)
        return project

    def test_a_clip_that_cannot_be_read(self):
        project = self.broken(b"\x00\x00\x00\x18ftypmp42" + b"broken" * 200)
        job = self.run_with(project)
        self.assertEqual(job.state, "failed")
        self.assertEqual(job.describe()["failedShot"],
                         {"id": project.shots[1].id, "number": 2, "title": "Harbour", "unreadable": True})

    def test_a_clip_with_no_picture_in_it(self):
        sound = self.src / "sound.mp4"
        subprocess.run([_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=1", "-c:a", "aac", str(sound)],
                       check=True, timeout=60)
        self.assertTrue(self.run_with(self.broken(sound.read_bytes())).describe()["failedShot"]["unreadable"])

    def test_a_shot_that_ffmpeg_gives_up_on(self):
        with mock.patch.object(assemble, "_run", side_effect=assemble.RenderError("ffmpeg failed: x")):
            job = self.run_with(self.film())
        self.assertEqual((job.describe()["failedShot"]["number"], job.failed_shot["unreadable"]), (1, False))

    def test_a_cancel_is_no_failure(self):
        project = self.film()
        plan = build_render_plan(project, preview=False, folder=self.folder(project))
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(assemble.RenderCancelled):
            render_adapter.render(plan, lambda *a, **k: None, cancel)


if __name__ == "__main__":
    unittest.main()
