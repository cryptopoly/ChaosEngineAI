"""Colour matching and the film's finish (B1490): Lab maths, the clamped transfer, scenes and references, the plan
and cache key, and real ffmpeg renders of small generated clips (the matched clip's colour moves toward its
reference, never further than the clamp allows, and the originals are left as they were)."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend_service.storyboard import colour, colour_preview, ffmpeg_bin
from backend_service.storyboard.assemble import build_mix_graph, intermediate_names, render
from backend_service.storyboard.assemble_graphs import shot_cache_key
from backend_service.storyboard.models import ColourSettings, ExportSettings, Project, Reference, References, Shot, Take
from backend_service.storyboard.render_plan import ColourInput, PlanError, RenderPlan
from backend_service.storyboard.timeline import build_render_plan


def _ffmpeg() -> str | None:
    try:
        exe = ffmpeg_bin.ffmpeg_exe()
    except RuntimeError:
        return None
    return exe if {"lut3d", "noise"} <= ffmpeg_bin.ffmpeg_filters() else None


class LabTests(unittest.TestCase):
    def test_round_trip_and_known_values(self):
        rgb = np.random.default_rng(1).random((500, 3))
        self.assertLess(np.abs(colour.lab_to_srgb(colour.srgb_to_lab(rgb)) - rgb).max(), 1e-9)
        white = colour.srgb_to_lab(np.array([1.0, 1.0, 1.0]))
        self.assertAlmostEqual(white[0], 100.0, places=3)
        self.assertLess(abs(white[1]) + abs(white[2]), 1e-3)
        self.assertAlmostEqual(colour.srgb_to_lab(np.array([0.0, 0.0, 0.0]))[0], 0.0, places=6)


class TransferTests(unittest.TestCase):
    def test_full_strength_without_clamps_is_reinhard(self):
        target, ref = colour.Stats((50, 2, -3), (10, 5, 5)), colour.Stats((55, 4, 1), (11, 5.5, 5.5))
        move = colour.transfer(target, ref, 1.0)
        out = move.apply_lab(np.array([50.0, 2.0, -3.0]))
        np.testing.assert_allclose(out, [55, 4, 1])  # the target's mean lands on the reference's
        np.testing.assert_allclose(move.stretch, [1.1, 1.1, 1.1])

    def test_shift_and_stretch_are_clamped_then_scaled_by_strength(self):
        dark, bright = colour.Stats((15, 0, -20), (2, 1, 1)), colour.Stats((80, 30, 40), (30, 20, 20))
        for strength in (0.35, 0.6, 1.0):
            move = colour.transfer(dark, bright, strength)
            np.testing.assert_allclose(np.abs(move.shift), colour.MAX_SHIFT * strength)
            self.assertLessEqual(max(move.stretch), 1 + strength * 0.4 + 1e-9)
        flat = colour.transfer(bright, dark, 1.0)
        self.assertGreaterEqual(min(flat.stretch), 0.7 - 1e-9)

    def test_zero_strength_and_no_look_is_the_identity(self):
        move = colour.transfer(colour.Stats((40, 0, 0), (5, 5, 5)), colour.Stats((90, 50, 50), (30, 9, 9)), 0.0)
        grid = np.random.default_rng(2).random((200, 3))
        np.testing.assert_allclose(colour.apply(grid, move, "none"), grid, atol=1e-9)

    def test_looks_are_light_and_known(self):
        grid = np.random.default_rng(3).random((2000, 3))
        for look in colour.LOOKS:
            out = colour.apply_look(grid, look)
            self.assertLess(np.abs(out - grid).max(), 0.12, look)  # a finish, not a restyle
        self.assertGreater(colour.apply_look(np.array([0.5, 0.5, 0.5]), "warm")[0], 0.5)
        self.assertGreater(colour.apply_look(np.array([0.5, 0.5, 0.5]), "cool")[2], 0.5)
        with self.assertRaises(ValueError):
            colour.apply_look(grid, "neon")

    def test_cube_file_shape(self):
        text = colour.cube_text(None, "none", size=5)
        lines = text.strip().splitlines()
        self.assertIn("LUT_3D_SIZE 5", lines)
        values = [list(map(float, line.split())) for line in lines[4:]]
        self.assertEqual(len(values), 125)
        self.assertEqual(values[1], [0.25, 0.0, 0.0])  # red changes fastest
        self.assertEqual(values[5], [0.0, 0.25, 0.0])


def _shot(sid, places=()):
    take = Take(id=f"t{sid}", clip=f"media/{sid}/clip.mp4", measuredSeconds=1.0, hashes={"clip": hashlib.sha256(sid.encode()).hexdigest()})
    return Shot(id=sid, takes=[take], activeTake=take.id, status="done", seconds=1.0, referenceImages=list(places))


def _project(shots, places=("p1", "p2"), **colour_fields):
    refs = References(places=[Reference(id=p, name=p) for p in places])
    return Project(id="0123456789abcdef", name="Film", shots=shots, references=refs,
                   export=ExportSettings(colour=ColourSettings(**colour_fields)))


class SceneTests(unittest.TestCase):
    def test_scenes_follow_the_place_and_untagged_shots_stay(self):
        p = _project([_shot("a"), _shot("b", ["p1"]), _shot("c"), _shot("d", ["p2"]), _shot("e", ["p2"]), _shot("f", ["p1"])])
        self.assertEqual(colour.scenes(p, [s.id for s in p.shots]), [["a", "b", "c"], ["d", "e"], ["f"]])
        refs = colour.references(p, [s.id for s in p.shots])
        self.assertEqual(refs, {"a": None, "b": "a", "c": "a", "d": None, "e": "d", "f": None})

    def test_no_places_is_one_scene(self):
        p = _project([_shot("a"), _shot("b"), _shot("c")], places=())
        self.assertEqual(colour.references(p, ["a", "b", "c"]), {"a": None, "b": "a", "c": "a"})

    def test_chosen_reference_off_and_missing(self):
        ids = ["a", "b", "c"]
        p = _project([_shot(i) for i in ids], shotRefs={"c": "b", "b": "gone"}, shotsOff=["a"])
        self.assertEqual(colour.references(p, ids), {"a": None, "b": "a", "c": "b"})
        p = _project([_shot(i) for i in ids], shotsOff=["b"])
        self.assertEqual(colour.references(p, ids), {"a": None, "b": None, "c": "a"})
        p = _project([_shot(i) for i in ids], match="off")
        self.assertEqual(set(colour.references(p, ids).values()), {None})

    def test_plan_entries(self):
        shots = [{"id": "a"}, {"id": "b"}]
        p = _project([_shot("a"), _shot("b")])
        block = colour.plan_entries(p, shots, preview=False)
        self.assertEqual(block, {"match_strength": 0.6, "look": "none", "grain": 5})
        self.assertEqual(shots[1]["match_ref"], "a")
        self.assertNotIn("match_ref", shots[0])
        self.assertEqual(colour.plan_entries(p, [{"id": "a"}, {"id": "b"}], preview=True)["grain"], 0)
        off = _project([_shot("a"), _shot("b")], match="off", grain="off")
        self.assertIsNone(colour.plan_entries(off, [{"id": "a"}, {"id": "b"}], preview=False))

    def test_export_settings_reject_unknown_values(self):
        with self.assertRaises(ValueError):
            ColourSettings(look="neon")
        with self.assertRaises(ValueError):
            ColourSettings(match="max")


class _Clips:
    """Two tiny clips of the same pattern, one tinted warm (the reference) and one tinted blue."""

    @staticmethod
    def make(root: Path, exe: str) -> dict[str, Path]:
        def run(*args: str) -> None:
            subprocess.run([exe, "-v", "error", "-nostdin", "-y", *args], check=True)

        out = {}
        for name, mix in (("warm", "rr=1:gg=0.85:bb=0.6"), ("blue", "rr=0.55:gg=0.8:bb=1")):
            out[name] = root / f"{name}.mp4"
            run("-f", "lavfi", "-i", "testsrc2=s=160x90:r=24:d=1", "-vf", f"colorchannelmixer={mix}",
                "-c:v", "libx264" if "libx264" in ffmpeg_bin.ffmpeg_encoders() else "mpeg4", "-pix_fmt", "yuv420p",
                str(out[name]))
        return out


@unittest.skipIf(_ffmpeg() is None, "ffmpeg with lut3d and noise is not available")
class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.exe = ffmpeg_bin.ffmpeg_exe()
        cls.clips = _Clips.make(cls.root, cls.exe)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _plan(self, name, colour_block, match=True, preview=True):
        work = self.root / f"work-{name}"
        shots = [
            {"id": "ref", "video": str(self.clips["warm"]), "hash": "warm1", "trim_in": 0, "trim_out": 1},
            {"id": "tgt", "video": str(self.clips["blue"]), "hash": "blue1", "trim_in": 0, "trim_out": 1,
             **({"match_ref": "ref"} if match else {})},
        ]
        return RenderPlan.from_dict({"width": 160, "height": 90, "fps": 24, "preview": preview, "loudness_lufs": None,
                                     "out_path": str(self.root / f"{name}.mp4"), "work_dir": str(work),
                                     "shots": shots, "colour": colour_block})

    def _mean_lab(self, path: Path) -> np.ndarray:
        rgb = colour.sample_rgb(self.exe, str(path), still=False, start=0.0, end=1.0)
        return colour.srgb_to_lab(rgb.reshape(-1, 3)).mean(axis=0)

    def _target_intermediate(self, plan: RenderPlan) -> Path:
        return Path(plan.work_dir) / intermediate_names(plan)[1]

    def test_matched_clip_moves_toward_its_reference_within_the_clamp(self):
        before = self._mean_lab(self.clips["blue"])
        ref = self._mean_lab(self.clips["warm"])
        results = {}
        for strength in (0.35, 0.85):
            plan = self._plan(f"s{strength}", {"match_strength": strength, "look": "none", "grain": 0})
            render(plan)
            results[strength] = self._mean_lab(self._target_intermediate(plan))
        far = np.abs(ref - before)
        for strength, after in results.items():
            self.assertLess(np.abs(ref - after)[2], far[2], strength)  # b (blue to yellow) moved toward the reference
            # Never further than the clamped shift at this strength (plus encode noise).
            self.assertLessEqual(abs(after[2] - before[2]), colour.MAX_SHIFT[2] * strength * 1.15 + 0.8, strength)
        self.assertGreater(abs(results[0.85][2] - before[2]), abs(results[0.35][2] - before[2]))
        # The reference itself is unchanged and the user's clip is left as it was.
        plan = self._plan("s0.35", {"match_strength": 0.35, "look": "none", "grain": 0})
        ref_after = self._mean_lab(Path(plan.work_dir) / intermediate_names(plan)[0])
        self.assertLess(np.abs(ref_after - ref).max(), 1.0)
        self.assertLess(np.abs(self._mean_lab(self.clips["blue"]) - before).max(), 1e-6)

    def test_off_keeps_the_old_names_and_colour_changes_them(self):
        plain = self._plan("plain", None, match=False)
        unmatched = self._plan("plain", None)  # a match_ref without a colour block does nothing
        self.assertEqual(intermediate_names(plain), intermediate_names(unmatched))
        light = self._plan("plain", {"match_strength": 0.35, "look": "none", "grain": 0})
        warm = self._plan("plain", {"match_strength": 0.35, "look": "warm", "grain": 0})
        grain_only = self._plan("plain", {"match_strength": 0.0, "look": "none", "grain": 5})
        self.assertEqual(intermediate_names(light)[0], intermediate_names(plain)[0])  # the reference has no LUT
        self.assertNotEqual(intermediate_names(light)[1], intermediate_names(plain)[1])
        self.assertNotEqual(intermediate_names(light), intermediate_names(warm))
        self.assertEqual(intermediate_names(grain_only), intermediate_names(plain))  # grain is in the final encode
        self.assertEqual(shot_cache_key(plain.shots[1], plain), shot_cache_key(grain_only.shots[1], grain_only))

    def test_grain_is_capped_so_the_film_stays_small(self):
        from backend_service.storyboard import encoders

        self.assertEqual(encoders.grain_cap_args("libx264", 1280, 720, 24), ["-maxrate", "3317760", "-bufsize", "6635520"])
        self.assertEqual(encoders.grain_cap_args("libopenh264", 1280, 720, 24), [])  # bitrate-only already
        sizes = {}
        for name, grain in (("nograin", 0), ("grain", 9)):
            plan = RenderPlan.from_dict({"width": 640, "height": 360, "fps": 24, "preview": False,
                                         "loudness_lufs": None, "out_path": str(self.root / f"{name}.mp4"),
                                         "work_dir": str(self.root / f"work-{name}"),
                                         "shots": [{"id": "a", "video": str(self.clips["warm"]), "hash": "warm1",
                                                    "trim_in": 0, "trim_out": 1}],
                                         "colour": {"match_strength": 0.0, "look": "film", "grain": grain}})
            render(plan)
            sizes[name] = Path(plan.out_path).stat().st_size * 8  # bits for one second
        cap = 640 * 360 * 24 * encoders.GRAIN_BITS_PER_PIXEL
        # The ceiling holds (plus the sound and the container); the VBV ceiling overshoots a little on a one-second clip,
        # and by build of x264 (Linux CI came out 0.04 % over a 1.3 margin).
        self.assertLess(sizes["grain"], cap * 1.4 + 200_000)

    def test_second_render_reuses_every_shot(self):
        plan = self._plan("again", {"match_strength": 0.6, "look": "film", "grain": 0})
        first = render(plan)
        second = render(plan)
        self.assertEqual((first.shots_rendered, second.shots_rendered, second.shots_cached), (2, 0, 2))
        stats = list((Path(plan.work_dir) / "colour-stats").glob("*.json"))
        self.assertEqual(len(stats), 2)
        self.assertFalse(list(Path(plan.work_dir).glob("*.cube")))  # LUTs are scratch files of the run

    def test_grain_is_in_the_final_encode_only(self):
        graph, _ = build_mix_graph([], 48000, None, grain=5)
        self.assertIn("noise=c0s=5:c0f=t", graph)
        plan = self._plan("grain", {"match_strength": 0.0, "look": "none", "grain": 9}, preview=False)
        result = render(plan)
        self.assertTrue(Path(result.path).is_file())
        self.assertEqual(result.warnings, [])

    def test_plan_checks(self):
        with self.assertRaises(PlanError):
            ColourInput.from_dict({"look": "neon"})
        with self.assertRaises(PlanError):
            ColourInput.from_dict({"match_strength": 2})
        data = self._plan("x", None).to_dict()
        data["shots"][1]["match_ref"] = "nope"
        with self.assertRaises(PlanError):
            RenderPlan.from_dict(data)


@unittest.skipIf(_ffmpeg() is None, "ffmpeg with lut3d and noise is not available")
class PreviewTests(unittest.TestCase):
    def test_before_and_after_frames_from_a_project(self):
        exe = ffmpeg_bin.ffmpeg_exe()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "0123456789abcdef"
            clips = _Clips.make(Path(tmp), exe)
            p = _project([_shot("a"), _shot("b")], places=(), grain="off")
            for sid, name in (("a", "warm"), ("b", "blue")):
                target = folder / f"media/{sid}/clip.mp4"
                target.parent.mkdir(parents=True)
                target.write_bytes(clips[name].read_bytes())
            (folder / "project.json").write_text("{}", encoding="utf-8")  # a project that was not deleted
            self.assertEqual(colour_preview.overview(p)["shots"][1]["reference"], "a")
            before = colour_preview.frame(p, folder, "b", "before")
            after = colour_preview.frame(p, folder, "b", "after")
            self.assertNotEqual(before, after)
            self.assertEqual(colour_preview.frame(p, folder, "b", "after"), after)  # cached
            # Two requests for one new frame at once (a page's effect runs twice) both get it.
            import threading

            p2 = _project([_shot("a"), _shot("b")], places=(), look="cool", grain="off")
            got: list = []
            threads = [threading.Thread(target=lambda: got.append(colour_preview.frame(p2, folder, "b", "after"))) for _ in range(3)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            self.assertEqual(len(got), 3)
            self.assertEqual(len(set(got)), 1)
            self.assertFalse([x for x in (folder / "cache" / "colour").iterdir() if x.suffix != ".jpg"])
            from PIL import Image

            def b_mean(path):
                with Image.open(path) as img:
                    return colour.srgb_to_lab(np.asarray(img.convert("RGB"), dtype=np.float64).reshape(-1, 3) / 255)[:, 2].mean()

            self.assertGreater(b_mean(after), b_mean(before))  # toward the warm reference
            with self.assertRaises(colour_preview.PreviewError):
                colour_preview.frame(p, folder, "zz", "after")
            plan = build_render_plan(p, preview=False, folder=folder)
            self.assertEqual(plan["shots"][1]["match_ref"], "a")


if __name__ == "__main__":
    unittest.main()
