"""The Editor (D0224): add_media and split_shot, held pictures on the timeline and in the render plan, variants,
preview copies, the media upload route, and one real render of a picture, a clip and a song when ffmpeg is there."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service.storyboard import ffmpeg_bin, proxy, variants
from backend_service.storyboard.ops import OpError
from backend_service.storyboard.timeline import build_render_plan, compute_timeline
from tests.storyboard_fixtures import StoreCase, fake_mp4, fake_wav, png


def _ffmpeg() -> str | None:
    try:
        return ffmpeg_bin.ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return None


class AddMediaTests(StoreCase):
    def test_one_step_in_order_with_pictures_held_and_music_after_music(self):
        p = self.new()
        clip, pic = fake_mp4(self.src / "Beach day.mp4"), png(self.src / "sunset.png")
        song1, song2 = fake_wav(self.src / "song one.wav"), fake_wav(self.src / "song two.wav")
        with mock.patch("backend_service.storyboard.media.probe_seconds", side_effect=lambda path: 5.0):
            p = self.op(p, "add_media", paths=[str(clip), str(song1), str(pic), str(song2)], pictureSeconds=2.5)
        self.assertEqual([s.title for s in p.shots], ["Beach day", "sunset"])
        video, still = p.shots
        self.assertFalse(video.holdStill)
        self.assertEqual(video.active().measuredSeconds, 5.0)
        self.assertTrue(still.holdStill)
        self.assertEqual(still.seconds, 2.5)
        self.assertIsNone(still.active().clip)
        self.assertEqual([(a.kind, a.start, a.fadeOut) for a in p.audio], [("music", 0.0, 2.0), ("music", 5.0, 2.0)])
        self.assertEqual(p.undoStack, [p.revision])  # one Undo takes everything off again
        undone = self.store.undo(p.id, p.revision)
        self.assertEqual((undone.shots, undone.audio), ([], []))

    def test_source_files_are_never_changed(self):
        p = self.new()
        clip = fake_mp4(self.src / "keep.mp4")
        before = clip.read_bytes()
        p = self.op(p, "add_media", paths=[str(clip)])
        self.assertEqual(clip.read_bytes(), before)
        self.store.delete(p.id, p.revision)
        self.assertEqual(clip.read_bytes(), before)  # deleting the project removes its link, not the file

    def test_index_places_new_shots(self):
        p = self.new(shots=2)
        p = self.op(p, "add_media", paths=[str(png(self.src / "a.png"))], index=1)
        self.assertEqual([s.title for s in p.shots], ["shot 0", "a", "shot 1"])

    def test_refuses_a_bad_file_and_keeps_nothing(self):
        p = self.new()
        text = self.src / "notes.txt"
        text.write_text("hello")
        with self.assertRaises(OpError):
            self.op(p, "add_media", paths=[str(png(self.src / "a.png")), str(text)])
        p = self.store.load(p.id)
        self.assertEqual(p.shots, [])
        self.assertEqual([x for x in (self.folder(p) / "media").rglob("*") if x.is_file()], [])

    def test_hostile_titles_are_cleaned(self):
        p = self.new()
        p = self.op(p, "add_media", paths=[str(png(self.src / ("x" * 120 + ".png")))])
        self.assertEqual(len(p.shots[0].title), 80)

    def test_names_title_uploads(self):
        p = self.new()
        a, b = png(self.src / "a.png"), png(self.src / "b.png")
        p = self.op(p, "add_media", paths=[str(a), str(b)], names=["Beach day.jpg", None])
        self.assertEqual([s.title for s in p.shots], ["Beach day", "b"])


class HeldPictureTimelineTests(StoreCase):
    def test_picture_is_ready_and_lasts_its_seconds(self):
        p = self.new()
        p = self.op(p, "add_media", paths=[str(png(self.src / "a.png"))], pictureSeconds=4)
        span = compute_timeline(p, ready_only=True).shots[0]
        self.assertTrue(span.ready)
        self.assertEqual((span.source_in, span.source_out, span.duration), (0.0, 4.0, 4.0))

    def test_render_plan_holds_the_picture(self):
        p = self.new()
        p = self.op(p, "add_media", paths=[str(png(self.src / "a.png"))], pictureSeconds=3)
        plan = build_render_plan(p, preview=False, folder=self.folder(p))
        shot = plan["shots"][0]
        self.assertTrue(shot["still"])
        self.assertTrue(shot["video"].endswith("still.png"))
        self.assertEqual(shot["trim_out"], 3.0)
        from backend_service.storyboard.render_plan import RenderPlan

        parsed = RenderPlan.from_dict(plan)
        self.assertTrue(parsed.shots[0].still)

    def test_plain_still_take_without_hold_is_still_left_out(self):
        p = self.new(shots=1)
        p = self.op(p, "import_take", shotId=p.shots[0].id, still=str(png(self.src / "a.png")))
        self.assertEqual(compute_timeline(p, ready_only=True).shots, [])


class TrimTests(StoreCase):
    """VID-14: a clip's start and end cannot cross; the refusal says so and nothing is changed."""

    def setUp(self):
        super().setUp()
        with mock.patch("backend_service.storyboard.media.probe_seconds", side_effect=lambda path: 4.0):
            self.p = self.op(self.new(), "add_media", paths=[str(fake_mp4(self.src / "clip.mp4"))])
        self.shot = self.p.shots[0].id

    def trim(self, **args):
        self.p = self.op(self.p, "edit_shot", shotId=self.shot, **args)
        return self.p.shots[0].trimIn, self.p.shots[0].trimOut

    def refused(self, **args):
        with self.assertRaisesRegex(OpError, "has to start before it ends"):
            self.trim(**args)

    def test_a_start_after_the_end_is_refused(self):
        self.assertEqual(self.trim(trimIn=1.0, trimOut=3.0), (1.0, 3.0))
        self.refused(trimIn=3.0)
        self.refused(trimIn=3.5)
        self.refused(trimOut=0.5)
        self.refused(trimIn=2.0, trimOut=1.0)
        after = self.store.load(self.p.id)
        self.assertEqual((after.shots[0].trimIn, after.shots[0].trimOut, after.revision), (1.0, 3.0, self.p.revision))
        self.assertEqual(self.trim(trimIn=3.2, trimOut=3.9), (3.2, 3.9))  # both at once: only the pair counts

    def test_a_start_after_the_clips_own_end_is_refused(self):
        self.refused(trimIn=4.0)
        self.refused(trimIn=5.0, trimOut=6.0)
        self.assertEqual(self.trim(trimIn=3.9), (3.9, None))

    def test_an_older_crossed_clip_can_still_be_edited_and_put_right(self):
        def crossed(project, folder):
            project.shots[0].trimIn, project.shots[0].trimOut = 3.0, 1.0

        self.p = self.store.mutate(self.p.id, self.p.revision, crossed, "test")
        self.assertEqual(self.trim(title="Beach"), (3.0, 1.0))
        self.assertEqual(self.trim(trimOut=None), (3.0, None))

    def test_a_held_picture_has_no_start_or_end(self):
        self.p = self.op(self.p, "add_media", paths=[str(png(self.src / "a.png"))])
        self.shot = self.p.shots[1].id
        self.op(self.p, "edit_shot", shotId=self.shot, trimIn=1.0, trimOut=1.0)

    def test_a_planned_shot_is_checked_too(self):
        with self.assertRaisesRegex(OpError, "has to start before it ends"):
            self.op(self.p, "add_shot", title="b", trimIn=2.0, trimOut=1.0)


class SplitTests(StoreCase):
    def _clip_project(self, seconds=6.0):
        p = self.new()
        with mock.patch("backend_service.storyboard.media.probe_seconds", return_value=seconds):
            return self.op(p, "add_media", paths=[str(fake_mp4(self.src / "c.mp4"))])

    def test_split_a_clip(self):
        p = self._clip_project()
        first = p.shots[0]
        p = self.op(p, "edit_shot", shotId=first.id, transition={"type": "crossfade", "seconds": 0.5})
        p = self.op(p, "split_shot", shotId=first.id, at=2.5)
        a, b = p.shots
        self.assertEqual((a.trimIn, a.trimOut, b.trimIn, b.trimOut), (0.0, 2.5, 2.5, 6.0))
        self.assertEqual(b.transition.type, "cut")
        self.assertEqual(a.transition.type, "crossfade")
        self.assertEqual(a.active().clip, b.active().clip)
        self.assertNotEqual(a.id, b.id)
        self.assertAlmostEqual(compute_timeline(p).total, 6.0)

    def test_split_a_picture(self):
        p = self.new()
        p = self.op(p, "add_media", paths=[str(png(self.src / "a.png"))], pictureSeconds=4)
        p = self.op(p, "split_shot", shotId=p.shots[0].id, at=1.5)
        self.assertEqual([s.seconds for s in p.shots], [1.5, 2.5])
        self.assertTrue(all(s.holdStill for s in p.shots))

    def test_split_outside_is_refused(self):
        p = self._clip_project()
        for at in (0.0, 6.0, 9.0):
            with self.assertRaises(OpError):
                self.op(p, "split_shot", shotId=p.shots[0].id, at=at)

    def test_split_is_one_undo(self):
        p = self._clip_project()
        p = self.op(p, "split_shot", shotId=p.shots[0].id, at=3)
        p = self.store.undo(p.id, p.revision)
        self.assertEqual(len(p.shots), 1)
        self.assertIsNone(p.shots[0].trimOut)


class VariantTests(StoreCase):
    def test_variant_copies_and_shares_media(self):
        p = self.new()
        clip = fake_mp4(self.src / "c.mp4")
        p = self.op(p, "add_media", paths=[str(clip), str(fake_wav(self.src / "s.wav"))])
        v = variants.duplicate(self.store, p.id, "Fast cut")
        self.assertNotEqual(v.id, p.id)
        self.assertEqual((v.name, v.variantOf, v.revision, v.undoStack), ("Fast cut", p.id, 1, []))
        src_clip = self.folder(p) / p.shots[0].active().clip
        dst_clip = self.folder(v) / v.shots[0].active().clip
        self.assertEqual(os.stat(src_clip).st_ino, os.stat(dst_clip).st_ino)  # hard linked: no extra disk
        # Editing the variant leaves the original alone, and a variant of a variant names the same original.
        v = self.op(v, "remove_shot", shotId=v.shots[0].id)
        self.assertEqual(len(self.store.load(p.id).shots), 1)
        self.assertEqual(variants.duplicate(self.store, v.id, "Again").variantOf, p.id)
        self.assertIn(p.id, {row.get("variantOf") for row in self.store.list()})


class ProxyTests(unittest.TestCase):
    H264 = "Duration: 00:00:05.00, start\n  Stream #0:0: Video: h264 (High), yuv420p, 1280x720, 30 fps\n"
    HEVC = H264.replace("h264 (High)", "hevc (Main)")

    def test_needs_proxy(self):
        small = 10 * 1024 * 1024
        self.assertFalse(proxy.needs_proxy(Path("a.mp4"), small, self.H264))
        self.assertTrue(proxy.needs_proxy(Path("a.mov"), small, self.H264))
        self.assertTrue(proxy.needs_proxy(Path("a.mp4"), small, self.HEVC))
        self.assertTrue(proxy.needs_proxy(Path("a.mp4"), proxy.BIG_BYTES + 1, self.H264))
        self.assertTrue(proxy.needs_proxy(Path("a.mp4"), small, self.H264.replace("00:00:05", "00:02:05")))
        self.assertTrue(proxy.needs_proxy(Path("a.mp4"), small, self.H264.replace("1280x720", "3840x2160")))

    def test_args_are_a_list_and_keep_portrait_upright(self):
        args = proxy.proxy_args(Path("/in/clip.mov"), Path("/out/x.mp4"))
        self.assertIn("-vf", args)
        self.assertIn("min(540,iw)", args[args.index("-vf") + 1])
        self.assertEqual(args[-1], str(Path("/out/x.mp4")))
        self.assertTrue(proxy.PROXY_NAME_RE.match(proxy.proxy_name("a" * 64)))


@unittest.skipIf(_ffmpeg() is None, "no ffmpeg")
class RealEditorRenderTests(StoreCase):
    def _make(self, name, *args):
        out = self.src / name
        subprocess.run([_ffmpeg(), "-v", "error", "-y", *args, str(out)], check=True, timeout=60)
        return out

    def test_picture_clip_and_song_export(self):
        clip = self._make("portrait.mov", "-f", "lavfi", "-i", "testsrc2=s=180x320:r=30:d=2", "-f", "lavfi",
                          "-i", "sine=f=440:d=2", "-shortest", "-c:v", "mpeg4", "-c:a", "aac")
        pic = png(self.src / "pic.png", (10, 200, 10))
        song = self._make("song.mp3", "-f", "lavfi", "-i", "sine=f=220:d=8", "-c:a", "libmp3lame") if \
            "libmp3lame" in subprocess.run([_ffmpeg(), "-hide_banner", "-encoders"], capture_output=True, text=True).stdout \
            else self._make("song.wav", "-f", "lavfi", "-i", "sine=f=220:d=8")
        p = self.store.create("Holiday", {"width": 320, "height": 180, "fps": 24}, editor=True)
        p = self.op(p, "add_media", paths=[str(clip), str(pic), str(song)], pictureSeconds=1.5)
        p = self.op(p, "edit_shot", shotId=p.shots[1].id, transition={"type": "crossfade", "seconds": 0.5})
        self.assertAlmostEqual(compute_timeline(p).total, 3.0, places=2)
        from backend_service.storyboard.assemble import render
        from backend_service.storyboard.render_plan import RenderPlan

        result = render(RenderPlan.from_dict(build_render_plan(p, preview=True, folder=self.folder(p))))
        self.assertAlmostEqual(result.duration_s, 3.0, delta=0.1)
        probe = ffmpeg_bin.probe(result.path)
        self.assertTrue(probe["has_video"] and probe["has_audio"])
        # The last frame is the held picture (green), not black.
        frame = subprocess.run([_ffmpeg(), "-v", "error", "-sseof", "-0.2", "-i", result.path, "-frames:v", "1",
                                "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                               capture_output=True, check=True).stdout
        self.assertGreater(frame[1], 120)
        self.assertLess(frame[0], 80)

    def test_crossfade_after_a_jpeg_keeps_the_rest_of_the_film(self):
        # A JPEG decodes as full-range yuvj420p, so its intermediate differs from a clip's; when it ends a run of cuts
        # before a crossfade, the join must not stop the picture there (the film once lost every shot after it).
        first = self._make("a.mp4", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=1", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p")
        pic = self._make("red.jpg", "-f", "lavfi", "-i", "color=c=red:s=320x240:d=1", "-frames:v", "1")
        last = self._make("b.mp4", "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=24:d=1", "-c:v", "libx264",
                          "-pix_fmt", "yuv420p")
        p = self.store.create("Join", {"width": 320, "height": 180, "fps": 24}, editor=True)
        p = self.op(p, "add_media", paths=[str(first), str(pic), str(last)], pictureSeconds=1.5)
        p = self.op(p, "edit_shot", shotId=p.shots[2].id, transition={"type": "crossfade", "seconds": 0.5})
        from backend_service.storyboard.assemble import render
        from backend_service.storyboard.render_plan import RenderPlan

        result = render(RenderPlan.from_dict(build_render_plan(p, preview=True, folder=self.folder(p))))
        counted = subprocess.run([_ffmpeg(), "-v", "error", "-i", result.path, "-map", "0:v", "-f", "framemd5", "-"],
                                 capture_output=True, text=True, check=True).stdout
        frames = sum(1 for line in counted.splitlines() if line and not line.startswith("#"))
        self.assertEqual(frames, 72)  # 1 s + 1.5 s + 1 s - 0.5 s crossfade at 24 fps
        frame = subprocess.run([_ffmpeg(), "-v", "error", "-sseof", "-0.2", "-i", result.path, "-frames:v", "1",
                                "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                               capture_output=True, check=True).stdout
        self.assertGreater(frame[2], 150)  # the last clip (blue) is there
        self.assertLess(frame[0], 80)

    def test_preview_copy_of_a_mov(self):
        clip = self._make("phone.mov", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=1", "-c:v", "mpeg4")
        p = self.store.create("Copy")
        p = self.op(p, "add_media", paths=[str(clip)])
        folder = self.folder(p)
        state = proxy.proxies(p, folder)
        rel = p.shots[0].active().clip
        self.assertIn(state[rel]["state"], ("pending", "running", "ready"))
        proxy._jobs.join()
        done = proxy.proxies(p, folder)[rel]
        self.assertEqual(done["state"], "ready")
        info = ffmpeg_bin.probe(folder / done["proxy"])
        self.assertEqual(min(info["width"], info["height"]), 180)  # never made larger than the clip
        self.assertAlmostEqual(info["duration"], 1.0, delta=0.1)


class EditorRouteTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        from backend_service.app import create_app

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        env = mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(self.base / "storyboards")})
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(create_app(api_token="t"))
        self.h = {"Authorization": "Bearer t"}

    def test_create_editor_project_variant_and_upload(self):
        made = self.client.post("/api/storyboard/projects", json={"name": "Trip", "editor": True}, headers=self.h).json()
        self.assertTrue(made["project"]["editor"])
        pid = made["project"]["id"]
        from backend_service.mcp_bridge import files

        inbox = self.base / "inbox"
        inbox.mkdir()
        with mock.patch.object(files, "inbox_dir", lambda: inbox):
            wav = fake_wav(self.base / "x.wav").read_bytes()
            up = self.client.post("/api/storyboard/uploads/media", content=wav, headers=self.h)
            self.assertEqual(up.status_code, 200, up.text)
            bad = self.client.post("/api/storyboard/uploads/media", content=b"hello there, not media" * 4, headers=self.h)
            self.assertEqual(bad.status_code, 400)
            ran = self.client.post(f"/api/storyboard/projects/{pid}/ops", headers=self.h,
                                   json={"revision": 1, "op": "add_media", "args": {"paths": [up.json()["handle"]]}})
            self.assertEqual(ran.status_code, 200, ran.text)
        variant = self.client.post(f"/api/storyboard/projects/{pid}/variant", json={"name": "Long"}, headers=self.h).json()
        self.assertEqual(variant["project"]["variantOf"], pid)
        self.assertEqual(len(variant["project"]["audio"]), 1)

    def test_preview_copy_files_only_by_their_name(self):
        pid = self.client.post("/api/storyboard/projects", json={"name": "Trip"}, headers=self.h).json()["project"]["id"]
        folder = self.base / "storyboards" / pid / "cache" / "proxies"
        folder.mkdir(parents=True)
        name = proxy.proxy_name("b" * 64)
        (folder / name).write_bytes(b"x")
        (folder.parent / "secret.mp4").write_bytes(b"y")
        ok = self.client.get(f"/api/storyboard/projects/{pid}/files", params={"path": f"cache/proxies/{name}"}, headers=self.h)
        self.assertEqual(ok.status_code, 200)
        for rel in ("cache/proxies/../secret.mp4", "cache/secret.mp4", "cache/proxies/x.mp4", "project.json"):
            got = self.client.get(f"/api/storyboard/projects/{pid}/files", params={"path": rel}, headers=self.h)
            self.assertEqual(got.status_code, 404, rel)

    def test_proxies_route_answers_without_clips(self):
        pid = self.client.post("/api/storyboard/projects", json={"name": "Trip"}, headers=self.h).json()["project"]["id"]
        got = self.client.post(f"/api/storyboard/projects/{pid}/proxies", headers=self.h)
        self.assertEqual(got.json(), {"clips": {}})


if __name__ == "__main__":
    unittest.main()
