"""No upscaled film is lost: a result never takes another one's place, Resume keeps its own target, and what is
finished is still listed after a restart. Real ffmpeg on tiny clips, a pixel-doubling stand-in for the model."""

from __future__ import annotations

import errno
import json
import threading
import unittest
from pathlib import Path
from unittest import mock

from backend_service.helpers.job_queue import HeavyJobQueue
from backend_service.routes import video_upscale as route
from backend_service.video_upscale import jobs, pipeline
from tests.test_video_upscale_jobs import FFMPEG, _wait
from tests.test_video_upscale_routes import _Routes
from tests.video_upscale_fakes import DoublePixels, make_clip


class _Keep(_Routes):
    def clip(self, folder: str, name: str = "clip.mp4", **kw) -> Path:
        (self.root / folder).mkdir(exist_ok=True)
        return make_clip(FFMPEG, self.root / folder / name, seconds=1.0, fps=10, **kw)

    def start(self, src: Path, **body) -> dict:
        size = {} if "width" in body else {"scale": 2}
        res = self.client.post("/api/video/upscale", json={"inputPath": str(src), **size, **body})
        self.assertEqual(res.status_code, 200, res.text)
        return res.json()

    def finish(self, data: dict) -> dict:
        _wait(self.manager.get(data["id"]))
        status = self.client.get(f"/api/video/upscale/jobs/{data['id']}").json()
        self.assertEqual(status["state"], "done", status["error"])
        return status

    def restart(self) -> jobs.UpscaleJobs:
        """The backend after a restart: a job store that knows only what is on disk."""
        self.manager = jobs.UpscaleJobs(runner_factory=self.manager.runner_factory, root=self.manager.root, queue=HeavyJobQueue())
        patcher = mock.patch.object(jobs, "JOBS", self.manager)
        patcher.start()
        self.addCleanup(patcher.stop)
        return self.manager

    def hold(self) -> threading.Event:
        """Every job waits at its first part until the event is set."""
        gate = threading.Event()
        self.addCleanup(gate.set)
        base = pipeline.local_runner(DoublePixels())

        def run(req, on_frames, is_cancelled):
            while not gate.wait(0.02):
                if is_cancelled():
                    raise pipeline.Cancelled("cancelled")
            return base(req, on_frames, is_cancelled)

        self.manager.runner_factory = lambda: run
        return gate


class TargetTests(_Keep):
    def test_a_finished_film_of_the_same_name_stays(self):
        first = self.finish(self.start(self.clip("a")))
        kept = Path(first["output"]).read_bytes()
        second = self.finish(self.start(self.clip("b", size="80x64")))
        third = self.finish(self.start(self.clip("b", size="80x64"), width=192, height=128))
        self.assertEqual(Path(first["output"]).read_bytes(), kept)
        self.assertEqual([Path(job["output"]).name for job in (first, second, third)],
                         ["clip-realesr-general-x4v3-192x128.mp4", "clip-realesr-general-x4v3-160x128.mp4",
                          "clip-realesr-general-x4v3-192x128-2.mp4"])

    def test_two_that_wait_together_get_two_names_and_the_same_request_gets_its_own_job(self):
        gate = self.hold()
        one, two = self.start(self.clip("a")), self.start(self.clip("b"))
        again = self.start(self.root / "b" / "clip.mp4")
        self.assertEqual(again["id"], two["id"])
        self.assertNotEqual(one["output"], two["output"])
        gate.set()
        self.assertTrue(all(Path(self.finish(job)["output"]).is_file() for job in (one, two)))

    def test_a_job_that_can_be_resumed_keeps_its_name(self):
        """Cancelled before a restart: another film may not take its target, and Resume writes there."""
        gate = self.hold()
        first = self.start(self.clip("a"))
        self.client.post(f"/api/video/upscale/jobs/{first['id']}/cancel")
        self.assertEqual(_wait(self.manager.get(first["id"])).state, "cancelled")
        self.restart()
        gate.set()
        other = self.finish(self.start(self.clip("b", name="CLIP.mp4")))
        self.assertTrue(other["output"].endswith("-192x128-2.mp4"))
        self.assertEqual(self.client.post(f"/api/video/upscale/jobs/{first['id']}/resume").status_code, 200)
        self.assertEqual(self.finish(first)["output"], first["output"])

    def test_a_target_the_caller_names_is_kept_free_too(self):
        out = self.outputs / "mine.mp4"
        out.write_bytes(b"an older film")
        done = self.finish(self.start(self.clip("a"), outputPath=str(out)))
        self.assertEqual((out.read_bytes(), Path(done["output"]).name), (b"an older film", "mine-2.mp4"))

    def test_a_file_that_appears_while_the_job_runs_is_not_replaced(self):
        gate = self.hold()
        job = self.start(self.clip("a"))
        Path(job["output"]).write_bytes(b"someone else's")
        gate.set()
        done = self.finish(job)
        self.assertEqual(Path(job["output"]).read_bytes(), b"someone else's")
        self.assertTrue(done["output"].endswith("-192x128-2.mp4"))
        self.assertEqual(self.client.get(f"/api/video/upscale/jobs/{job['id']}/file").status_code, 200)

    def test_a_name_as_long_as_a_disk_takes_still_gets_its_number(self):
        """Linux counts bytes, so a name in Japanese is long much sooner; a Mac and Windows count characters."""
        for letter in ("a", "\u6620"):
            out = self.outputs / pipeline.file_name(letter * 300, ".mp4", self.outputs)
            films = [self.finish(self.start(self.clip(folder), outputPath=str(out))) for folder in ("a", "b")]
            names = [Path(film["output"]).name for film in films]
            self.assertEqual(names[0], out.name)
            self.assertTrue(names[1].endswith(f"{letter}-2.mp4"), names[1])
            self.assertLessEqual(len(names[1].encode()), 255)

    def test_a_film_with_a_long_name_gets_a_name_the_disk_takes(self):
        name = route.resolve_output(None, Path("/films") / ("\u6620" * 80 + ".mp4"), "realesr-general-x4v3", (1920, 1080)).name
        self.assertTrue(name.endswith("\u6620-realesr-general-x4v3-1920x1080.mp4"), name)
        self.assertLessEqual(len(name.encode()), 255)

    def test_a_film_with_a_long_name_goes_to_another_drive(self):
        """A move to another drive copies the film beside its target first, under a longer name."""
        src, dst = self.root / "made.mp4", self.outputs / pipeline.file_name("a" * 300, ".mp4", self.outputs)
        src.write_bytes(b"film")
        real = pipeline.os.replace

        def replace(a, b):
            if Path(a) == src:
                raise OSError(errno.EXDEV, "another drive")
            real(a, b)

        with mock.patch.object(pipeline.os, "replace", side_effect=replace):
            self.assertEqual(pipeline._move_into_place(src, dst, keep=True), dst)
        self.assertEqual((dst.read_bytes(), [path.name for path in self.outputs.iterdir()]), (b"film", [dst.name]))

    def test_a_film_export_still_replaces_its_own_file(self):
        spec = self.spec("part.mp4")
        Path(spec.output).write_bytes(b"old")
        result = self.manager.run_sync(spec, source="film", label="x", is_cancelled=lambda: False)
        self.assertEqual(result["output"], spec.output)
        self.assertGreater(Path(spec.output).stat().st_size, 100)

    def test_a_move_that_fails_leaves_no_empty_file(self):
        src, dst = self.root / "made.mp4", self.outputs / "film.mp4"
        src.write_bytes(b"film")
        with mock.patch.object(pipeline.os, "replace", side_effect=PermissionError("busy")), \
                self.assertRaises(PermissionError):
            pipeline._move_into_place(src, dst, keep=True)
        self.assertFalse(dst.exists())
        self.assertEqual(src.read_bytes(), b"film")


class FinishedListTests(_Keep):
    def listed(self) -> list[dict]:
        return self.client.get("/api/video/upscale/jobs").json()["jobs"]

    def test_finished_films_are_listed_after_a_restart_with_their_file(self):
        before = self.finish(self.start(self.clip("a")))
        self.restart()
        after = self.listed()
        self.assertEqual([job["id"] for job in after], [before["id"]])
        same = ("state", "input", "output", "modelId", "width", "height", "framesDone", "framesTotal", "fraction", "notes",
                "startedAt", "finishedAt", "resumable")
        self.assertEqual({key: after[0][key] for key in same}, {key: before[key] for key in same})
        self.assertEqual(self.client.get(f"/api/video/upscale/jobs/{before['id']}/file").status_code, 200)
        self.assertFalse((self.root / "cache" / before["id"]).exists())  # the parts are gone, only a small record stays

    def test_one_whose_film_was_deleted_is_not_listed_and_gives_its_name_back(self):
        done = self.finish(self.start(self.clip("a")))
        Path(done["output"]).unlink()
        self.restart()
        self.assertEqual(self.listed(), [])
        self.assertEqual(self.finish(self.start(self.root / "a" / "clip.mp4"))["output"], done["output"])

    def test_a_damaged_record_is_passed_over_and_old_ones_go(self):
        done = self.finish(self.start(self.clip("a")))
        records = self.root / "cache" / "done"
        (records / "0123456789abcdef.json").write_text("{half", encoding="utf-8")
        (records / "0123456789abcde0.json").write_text('{"spec": {"input": 1}}', encoding="utf-8")
        self.restart()
        self.assertEqual([job["id"] for job in self.listed()], [done["id"]])
        with mock.patch.object(jobs, "KEPT_RECORDS", 2):
            self.finish(self.start(self.clip("b")))
        self.assertEqual(len(list(records.glob("*.json"))), 2)

    def test_a_damaged_job_folder_stops_neither_the_list_nor_a_new_job(self):
        manifests = {"0123456789abcdef": {}, "0123456789abcde0": {"spec": {"input": 1}, "segments": []},
                     "0123456789abcde1": {"spec": None}, "0123456789abcde2": {"spec": self.spec().as_dict(), "segments": None}}
        for name, data in manifests.items():
            (self.root / "cache" / name).mkdir(parents=True)
            (self.root / "cache" / name / "manifest.json").write_text(
                json.dumps({"version": pipeline.MANIFEST_VERSION, **data}), encoding="utf-8")
        self.assertEqual(self.listed(), [])
        done = self.finish(self.start(self.clip("a")))
        self.assertEqual([job["id"] for job in self.listed()], [done["id"]])


class StateTests(_Keep):
    def test_a_failed_job_never_reads_as_cancelled(self):
        seen = []

        class Watched(jobs.UpscaleJob):
            def __setattr__(self, name, value):
                super().__setattr__(name, value)
                if name == "state":
                    seen.append((value, getattr(self, "error", None)))

        def broken(req, on_frames, is_cancelled):
            raise RuntimeError("the model is damaged")

        self.manager.runner_factory = lambda: broken
        with mock.patch.object(jobs, "UpscaleJob", Watched):
            job = _wait(self.manager.start(self.spec("up.mp4")))
        self.assertEqual(seen, [("queued", None), ("running", None), ("failed", job.error)])
        self.assertIn("damaged", job.error)


class KeptFramesTests(_Keep):
    def test_a_cancel_says_how_much_is_kept(self):
        """The page says "Resume starts from the beginning" when no part is finished."""
        self.hold()
        job = self.start(self.clip("a"))
        self.assertIsNone(job["keptFrames"])
        self.client.post(f"/api/video/upscale/jobs/{job['id']}/cancel")
        self.assertEqual(_wait(self.manager.get(job["id"])).to_dict()["keptFrames"], 0)
        self.restart()
        self.assertEqual(self.manager.get(job["id"]).to_dict()["keptFrames"], 0)

    def test_finished_parts_count(self):
        spec = self.spec("up.mp4")  # four parts of five frames
        manifest = pipeline.Manifest.open(self.root / "cache" / spec.key(), spec)
        manifest.segment_file(0).write_bytes(b"x")
        manifest.mark(0, 5)
        self.assertEqual(self.manager.get(spec.key()).to_dict()["keptFrames"], 5)


if __name__ == "__main__":
    unittest.main()
