"""Project format (D-64): aspect ratio, resolution, frame rate, the old-shape migration, the export upscale."""

import unittest

from backend_service.catalog.size_limits import apply_video_size_limits
from backend_service.storyboard import formats
from backend_service.storyboard.assemble_graphs import build_mix_graph, build_shot_graph, upscale_filter
from backend_service.storyboard.models import Defaults, ExportSettings, Project, dump
from backend_service.storyboard.ops import EditProject, edit_project
from backend_service.storyboard.render_plan import RenderPlan, ShotInput
from backend_service.storyboard.timeline import build_render_plan, output_size, upscale_target
from tests.test_storyboard_timeline import project, shot


class SizeTableTests(unittest.TestCase):
    def test_sizes_per_aspect_and_resolution(self):
        self.assertEqual(
            [formats.size_for("16:9", r) for r in formats.RESOLUTIONS],
            [(854, 480), (1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)],
        )
        self.assertEqual(formats.size_for("9:16", "1080p"), (1080, 1920))
        self.assertEqual(formats.size_for("1:1", "480p"), (480, 480))
        self.assertEqual(formats.size_for("1:1", "2160p"), (2160, 2160))

    def test_portrait_post_sizes_keep_the_short_side(self):
        self.assertEqual(
            [formats.size_for("4:5", r) for r in formats.RESOLUTIONS],
            [(480, 600), (720, 900), (1080, 1350), (1440, 1800), (2160, 2700)],
        )
        self.assertEqual(
            [formats.size_for("3:4", r) for r in formats.RESOLUTIONS],
            [(480, 640), (720, 960), (1080, 1440), (1440, 1920), (2160, 2880)],
        )
        self.assertEqual(formats.ASPECTS, ("16:9", "9:16", "1:1", "4:5", "3:4"))

    def test_a_size_reads_back_as_its_shape_and_resolution(self):
        for aspect in formats.ASPECTS:
            for res in formats.RESOLUTIONS:
                width, height = formats.size_for(aspect, res)
                self.assertEqual(formats.aspect_for_size(width, height), aspect, (aspect, res))
                self.assertEqual(formats.resolution_label(aspect, width, height), res, (aspect, res))
        # another short side of a post shape has an even long side and reads back too
        self.assertEqual(Defaults(aspect="4:5", resolution="500p").model_dump()["height"], 626)
        self.assertEqual(formats.resolution_label("4:5", 500, 626), "500p")
        self.assertEqual(formats.aspect_for_size(576, 720), "4:5")
        self.assertEqual(formats.aspect_for_size(576, 768), "3:4")
        # any other taller size is 9:16 and any wider one 16:9, as before
        self.assertEqual(formats.aspect_for_size(576, 1024), "9:16")
        self.assertEqual(formats.aspect_for_size(1024, 1536), "9:16")
        self.assertEqual(formats.aspect_for_size(1350, 1080), "16:9")
        self.assertEqual(formats.aspect_for_size(512, 512), "1:1")
        self.assertEqual([formats.is_portrait(a) for a in formats.ASPECTS], [False, True, False, True, True])

    def test_every_size_is_even(self):
        for aspect in formats.ASPECTS:
            for res in formats.RESOLUTIONS:
                self.assertTrue(all(side % 2 == 0 for side in formats.size_for(aspect, res)), (aspect, res))

    def test_unknown_choices_are_refused(self):
        with self.assertRaises(ValueError):
            formats.size_for("4:3", "720p")
        with self.assertRaises(ValueError):
            formats.size_for("16:9", "360p")

    def test_frame_rates_offered(self):
        self.assertEqual(formats.FPS_CHOICES, (24, 25, 30, 48, 50, 60))


class MigrationTests(unittest.TestCase):
    def test_old_shapes_read_as_aspect_at_720p(self):
        for old, aspect, size in [
            ({"width": 1280, "height": 720, "exportPreset": "16:9"}, "16:9", (1280, 720)),
            ({"width": 720, "height": 1280, "exportPreset": "9:16"}, "9:16", (720, 1280)),
            ({"width": 1024, "height": 1024, "exportPreset": "1:1"}, "1:1", (720, 720)),
        ]:
            d = Defaults.model_validate({**old, "fps": 30})
            self.assertEqual((d.exportPreset, d.resolution, (d.width, d.height), d.fps), (aspect, "720p", size, 30))

    def test_a_stored_project_without_resolution_opens(self):
        stored = dump(project([shot("a")]))
        del stored["defaults"]["resolution"]
        stored["defaults"].update(width=1024, height=1024, exportPreset="1:1")
        self.assertEqual(Project.model_validate(stored).defaults.resolution, "720p")

    def test_a_custom_size_is_kept(self):
        d = Defaults.model_validate({"width": 832, "height": 480, "exportPreset": "16:9"})
        self.assertEqual((d.width, d.height), (832, 480))

    def test_resolution_is_the_label_of_the_real_size(self):
        # FU-213: a rehearsal project set by size 1024x576 still read "720p".
        self.assertEqual(Defaults(width=1024, height=576).resolution, "576p")
        self.assertEqual(Defaults(width=1024, height=576, resolution="720p").resolution, "576p")  # the size wins
        self.assertEqual(Defaults(width=832, height=480).resolution, "custom")
        self.assertEqual(Defaults(aspect="9:16", width=1080, height=1920).resolution, "1080p")
        self.assertEqual(Defaults(aspect="1:1", width=576, height=576).resolution, "576p")
        stored = dump(project([shot("a")]))
        stored["defaults"].update(width=1024, height=576, resolution="720p")  # a project saved before the fix
        self.assertEqual(Project.model_validate(stored).defaults.resolution, "576p")
        with self.assertRaises(ValueError):
            Defaults(resolution="custom")  # nothing to make a size from
        with self.assertRaises(ValueError):
            Defaults(resolution="720x")

    def test_edits_keep_the_label_on_the_size(self):
        p = project([shot("a")])
        edit_project(p, None, EditProject(defaults={"width": 1024, "height": 576}))
        self.assertEqual((p.defaults.resolution, p.defaults.width, p.defaults.height), ("576p", 1024, 576))
        edit_project(p, None, EditProject(defaults={"fps": 25}))
        self.assertEqual(p.defaults.resolution, "576p")
        edit_project(p, None, EditProject(defaults={"aspect": "9:16"}))  # the label decides the new size
        self.assertEqual((p.defaults.width, p.defaults.height, p.defaults.resolution), (576, 1024, "576p"))
        edit_project(p, None, EditProject(defaults={"resolution": "1080p"}))
        self.assertEqual((p.defaults.width, p.defaults.height, p.defaults.resolution), (1080, 1920, "1080p"))

    def test_the_agent_settings_echo_says_the_real_size(self):
        from unittest import mock

        import backend_service.mcp_bridge.tools  # noqa: F401 - loads the bridge in its own order
        from backend_service.mcp_bridge.storyboard_guidance import settings_info

        p = project([shot("a")])
        edit_project(p, None, EditProject(defaults={"width": 1024, "height": 576}))
        with mock.patch("backend_service.mcp_bridge.storyboard_guidance.model_note", return_value=None):
            info = settings_info(mock.Mock(), p, False)
        echo = info.get("settings", info)
        self.assertEqual((echo["size"], echo["resolution"]), ("1024x576", "576p"))

    def test_aspect_and_old_shape_are_names_for_the_preset(self):
        self.assertEqual(Defaults(aspect="9:16", resolution="1080p").model_dump()["width"], 1080)
        self.assertEqual(Defaults(shape="1:1").exportPreset, "1:1")
        self.assertEqual((Defaults(aspect="16:9", resolution="480p").width, Defaults(aspect="16:9", resolution="480p").height), (854, 480))

    def test_edit_follows_the_format(self):
        p = project([shot("a")])
        edit_project(p, None, EditProject(defaults={"aspect": "9:16"}))
        self.assertEqual((p.defaults.width, p.defaults.height), (720, 1280))
        edit_project(p, None, EditProject(defaults={"resolution": "1080p"}))
        self.assertEqual((p.defaults.exportPreset, p.defaults.width, p.defaults.height), ("9:16", 1080, 1920))
        edit_project(p, None, EditProject(defaults={"fps": 50}))
        self.assertEqual((p.defaults.fps, p.defaults.width), (50, 1080))


class ExportScalingTests(unittest.TestCase):
    def test_joined_clips_are_fitted_to_the_project_size(self):
        plan = RenderPlan(width=1920, height=1080, fps=25, out_path="/x/o.mp4", work_dir="/x/w",
                          shots=[ShotInput(id="a", video="/x/a.mp4", hash="h")])
        graph = build_shot_graph(plan.shots[0], plan, True, 50, 0.0, 2.0)
        self.assertIn("fps=25,scale=w='if(eq(gt(a,1920/1080),lt(abs(a/(1920/1080)-1),0.05)),ceil((1080*a-0.01)/2)*2,1920)'", graph)
        self.assertIn(",crop=w='min(iw,1920)':h='min(ih,1080)',pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,", graph)

    def test_a_clip_on_its_models_grid_fills_the_frame_and_another_shape_keeps_its_bars(self):
        """Run by the app's ffmpeg on colour frames: the bars left on each side of the picture."""
        import subprocess

        from backend_service.storyboard.assemble_graphs import _scale_chain
        from backend_service.storyboard.ffmpeg_bin import ffmpeg_exe

        try:
            exe = ffmpeg_exe()
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"no ffmpeg here: {exc}")

        def bars(source, film):
            width, height = film
            plan = RenderPlan(width=width, height=height, fps=24, out_path="/x/o.mp4", work_dir="/x/w", shots=[])
            raw = subprocess.run(
                [exe, "-v", "error", "-nostdin", "-f", "lavfi", "-i", f"color=c=0x30c060:s={source[0]}x{source[1]}:r=24:d=0.1",
                 "-vf", _scale_chain(plan), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                capture_output=True, check=True).stdout
            self.assertEqual(len(raw), width * height * 3)
            lit = lambda x, y: raw[(y * width + x) * 3 + 1] > 100  # noqa: E731
            return (next(x for x in range(width) if lit(x, height // 2)) + next(x for x in range(width) if lit(width - 1 - x, height // 2)),
                    next(y for y in range(height) if lit(width // 2, y)) + next(y for y in range(height) if lit(width // 2, height - 1 - y)))

        self.assertEqual(bars((544, 672), (540, 676)), (0, 0))  # 4:5 on a grid of 16 or 32
        self.assertEqual(bars((540, 676), (540, 676)), (0, 0))
        self.assertEqual(bars((624, 352), (640, 360)), (0, 0))  # 16:9 on a grid of 32
        self.assertEqual(bars((540, 720), (540, 676)), (32, 0))  # a 3:4 take in a 4:5 film
        self.assertEqual(bars((640, 360), (540, 676)), (0, 372))  # a wide clip in a tall film

    def test_upscale_is_a_lanczos_scale_in_the_final_graph(self):
        self.assertEqual(upscale_filter((2560, 1440)), "scale=2560:1440:flags=lanczos,setsar=1")
        graph, _ = build_mix_graph([], 48000, None, None, (2560, 1440))
        self.assertIn("[0:v]scale=2560:1440:flags=lanczos,setsar=1[vout]", graph)
        graph, _ = build_mix_graph([], 48000, None, "c.srt", (2560, 1440))
        self.assertIn("[0:v]subtitles=filename=c.srt,scale=2560:1440:flags=lanczos,setsar=1[vout]", graph)
        graph, _ = build_mix_graph([], 48000, None)
        self.assertNotIn("[vout]", graph)

    def test_upscale_target_by_aspect_and_never_downward(self):
        p = project([shot("a")])
        self.assertIsNone(upscale_target(p, (1280, 720)))  # same size
        p.export = ExportSettings(upscale="2160p")
        self.assertEqual(upscale_target(p, (1280, 720)), [3840, 2160])
        p.defaults = Defaults(aspect="9:16")
        self.assertEqual(upscale_target(p, (720, 1280)), [2160, 3840])
        p.export = ExportSettings(upscale="1440p")
        self.assertIsNone(upscale_target(p, (2560, 1440)))  # not larger than the film
        p.defaults = Defaults(aspect="4:5")
        self.assertEqual(upscale_target(p, (720, 900)), [1440, 1800])
        p.defaults, p.export = Defaults(aspect="3:4", resolution="1440p"), ExportSettings(upscale="2160p")
        self.assertEqual(upscale_target(p, (1440, 1920)), [2160, 2880])

    def test_plan_carries_the_upscale_but_a_preview_does_not(self):
        import tempfile
        from pathlib import Path

        p = project([shot("a")])
        p.export = ExportSettings(upscale="1440p")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "media" / "a" / "ta").mkdir(parents=True)
            (folder / "media" / "a" / "ta" / "clip.mp4").write_bytes(b"x")
            (folder / "exports").mkdir()
            (folder / "cache" / "render").mkdir(parents=True)
            self.assertEqual(build_render_plan(p, preview=False, folder=folder)["upscale_to"], [2560, 1440])
            self.assertIsNone(build_render_plan(p, preview=True, folder=folder)["upscale_to"])
            plan = build_render_plan(p, preview=False, folder=folder)
            self.assertEqual(RenderPlan.from_dict(plan).upscale_to, (2560, 1440))
            with self.assertRaises(Exception):
                RenderPlan.from_dict({**plan, "upscale_to": [2561, 1440]})

    def test_output_size_follows_the_format(self):
        p = project([shot("a")])
        p.defaults = Defaults(aspect="9:16", resolution="480p")
        self.assertEqual(output_size(p, False), (480, 854))
        p.defaults = Defaults(aspect="1:1", resolution="1080p")
        self.assertEqual(output_size(p, False), (1080, 1080))
        p.defaults = Defaults(aspect="4:5", resolution="1080p")
        self.assertEqual((output_size(p, False), output_size(p, True)), ((1080, 1350), (360, 450)))
        p.defaults = Defaults(aspect="3:4", resolution="720p")
        self.assertEqual((output_size(p, False), output_size(p, True)), ((720, 960), (360, 480)))

    def test_a_wide_project_reframes_to_a_portrait_post_from_its_long_side(self):
        p = project([shot("a")])
        p.defaults.exportPreset = "4:5"
        self.assertEqual(output_size(p, False), (1024, 1280))
        p = project([shot("a")])
        edit_project(p, None, EditProject(defaults={"aspect": "3:4"}))  # the label decides the new size
        self.assertEqual((p.defaults.width, p.defaults.height, p.defaults.resolution), (720, 960, "720p"))


class NativeFpsTests(unittest.TestCase):
    def test_catalog_states_a_rate_only_where_a_card_does(self):
        families = [
            {"id": "wan-2-2", "variants": [{"id": "w", "familyId": "wan-2-2"}]},
            {"id": "ltx-2", "variants": [{"id": "l", "familyId": "ltx-2"}]},
            {"id": "cogvideox", "variants": [{"id": "THUDM/CogVideoX1.5-5B", "familyId": "cogvideox"}]},
            {"id": "wan-2-2", "variants": [{"id": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "familyId": "wan-2-2"}]},
        ]
        apply_video_size_limits(families)
        got = {f["variants"][0]["id"]: f["variants"][0].get("nativeFps") for f in families}
        self.assertEqual(got, {"w": 16, "l": None, "THUDM/CogVideoX1.5-5B": 16, "Wan-AI/Wan2.2-TI2V-5B-Diffusers": 24})


if __name__ == "__main__":
    unittest.main()
