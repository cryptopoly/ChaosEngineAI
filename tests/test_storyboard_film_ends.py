"""The steps around the film: a font that has the letters of the cards and captions, file names in every script, the
export for an editor with a held picture, the check's answers about both, captions without the voice runtime, and own
files of which some cannot be read (SF-02, 04, 05, 08, 09, 17)."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service.storyboard import bundle, captions, cards, ffmpeg_bin, fonts, otio_export
from backend_service.storyboard.models import Caption, Project, RefImage, Shot, Take
from backend_service.storyboard.readiness import readiness
from backend_service.storyboard.timeline import _slug, compute_timeline
from tests.storyboard_fixtures import StoreCase, fake_mp4, fake_wav, png

KOREAN, THAI, ARABIC, HINDI = "안녕 서울", "สวัสดี", "مرحبا بالعالم", "हिन्दी किताब"
HEBREW, CHINESE = "שלום", "你好 汉语"


def _ffmpeg() -> str | None:
    try:
        return ffmpeg_bin.ffmpeg_exe()
    except RuntimeError:
        return None


class FakeFonts:
    """Four installed families and the letters each has; the files are only names."""

    HAS = {"Latin Sans": "abcdefghijklmnopqrstuvwxyzABCDEFG2026.", "Hangul One": "abc안녕서울", "Thai One": THAI + "abc",
           "Every Letter": KOREAN + THAI + "abc→"}

    def __enter__(self):
        self.patches = [
            mock.patch.object(fonts, "_CACHE", {name: f"/{name}.ttf" for name in self.HAS}),
            mock.patch.object(fonts, "_lacks", lambda path, drawn: "".join(c for c in drawn if c not in self.HAS[Path(path).stem])),
        ]
        for patch in self.patches:
            patch.start()
        fonts._choose.cache_clear()
        return self

    def __exit__(self, *_exc):
        for patch in self.patches:
            patch.stop()
        fonts._choose.cache_clear()


class FontChoiceTests(unittest.TestCase):
    def test_the_first_wanted_family_with_every_letter(self):
        with FakeFonts():
            self.assertEqual(fonts.choose("abc", "Hangul One", "Latin Sans").family, "Hangul One")
            self.assertEqual(fonts.choose("abc", "Not Installed", "Latin Sans").family, "Latin Sans")

    def test_another_installed_family_when_the_wanted_ones_lack_a_letter(self):
        with FakeFonts():
            found = fonts.choose(THAI, "Latin Sans", "Hangul One")
            self.assertEqual((found.family, found.missing), ("Every Letter", ""))  # first by name, and it has them all

    def test_with_none_the_one_that_lacks_the_fewest_and_what_it_lacks(self):
        with FakeFonts():
            found = fonts.choose("abc漢", "Latin Sans")
            self.assertEqual((found.family, found.missing), ("Latin Sans", "漢"))

    def test_a_letter_that_another_installed_font_has_is_not_missing(self):
        with FakeFonts():
            found = fonts.choose("안녕 ABC", "Latin Sans")  # no family has both; the text is drawn from two
            self.assertEqual((found.family, found.missing), ("Latin Sans", ""))
            self.assertEqual(fonts.choose("안녕 ABC漢", "Latin Sans").missing, "漢")

    def test_a_family_inside_a_collection_is_found_by_name(self):
        # On Linux one file holds the Japanese, Korean and Chinese Noto Sans; its first face is the Japanese one.
        faces = ["Noto Sans CJK JP", "Noto Sans CJK KR", "Noto Sans CJK SC"]

        def truetype(path, size, index=0):
            if index >= len(faces):
                raise OSError("no such face")
            return mock.Mock(getname=lambda: (faces[index], "Regular"))

        with mock.patch.object(fonts, "_CACHE", {faces[0]: "/NotoSansCJK-Regular.ttc"}), \
                mock.patch.object(fonts, "_lacks", lambda path, drawn: ""), mock.patch("PIL.ImageFont.truetype", truetype):
            fonts._choose.cache_clear()
            found = fonts.choose(CHINESE, "Noto Sans CJK SC", "DejaVu Sans")
            self.assertEqual((found.family, found.file), ("Noto Sans CJK SC", "/NotoSansCJK-Regular.ttc"))
            self.assertEqual(fonts.installed_fonts(), [faces[0]])
            self.assertEqual(fonts.font_file("Noto Sans CJK SC"), "/NotoSansCJK-Regular.ttc")  # captions get it by name
            self.assertIsNone(fonts.font_file("Not There"))
            with mock.patch.object(captions, "_named_fonts", return_value=("Noto Sans CJK SC", "DejaVu Sans")):
                film = Project(id="0123456789abcdef", name="Film")
                self.assertEqual(cards.card_font_family(film, CHINESE), "Noto Sans CJK SC")
            with mock.patch.object(captions, "_named_fonts", return_value=(faces[0], "DejaVu Sans")):
                self.assertEqual(cards.card_font_family(film, CHINESE), "")  # what the file opens as
        fonts._choose.cache_clear()

    def test_the_font_that_has_every_script_and_joins_few_comes_last(self):
        installed = {"Arial Unicode MS": "/Every Letter.ttf", "Telugu One": "/Every Letter.ttf"}
        with FakeFonts(), mock.patch.object(fonts, "_CACHE", installed):
            self.assertEqual(fonts.choose(THAI, "Latin Sans").family, "Telugu One")
            self.assertEqual(fonts.choose(THAI, "Arial Unicode MS").family, "Arial Unicode MS")  # picked in the brand kit
            fonts._choose.cache_clear()
            del installed["Telugu One"]
            self.assertEqual(fonts.choose(THAI, "Latin Sans").family, "Arial Unicode MS")

    def test_a_sign_does_not_change_the_font_and_is_missing_only_when_no_font_has_it(self):
        with FakeFonts():
            arrow = fonts.choose("ab → c", "Latin Sans")
            self.assertEqual((arrow.family, arrow.missing), ("Latin Sans", ""))
            self.assertEqual(fonts.choose("abc ♪", "Latin Sans").missing, "♪")

    def test_no_font_at_all(self):
        with mock.patch.object(fonts, "_CACHE", {}):
            fonts._choose.cache_clear()
            self.assertIsNone(fonts.choose("abc", "Latin Sans"))
        fonts._choose.cache_clear()

    def test_an_upright_normal_weight_stands_for_its_family(self):
        faces = {"Arial Bold.ttf": ("Arial", "Bold"), "Arial.ttf": ("Arial", "Regular"), "Arial Italic.ttf": ("Arial", "Italic"),
                 "Only Bold.ttf": ("Only", "Bold")}
        with tempfile.TemporaryDirectory() as tmp:
            for name in faces:
                (Path(tmp) / name).write_bytes(b"x")
            with mock.patch("PIL.ImageFont.truetype", lambda path, size: mock.Mock(getname=lambda: faces[Path(path).name])):
                found = fonts._scan([Path(tmp)])
        self.assertEqual({k: Path(v).name for k, v in found.items()}, {"Arial": "Arial.ttf", "Only": "Only Bold.ttf"})

    def test_a_real_font_says_what_it_lacks(self):
        family = next((f for f in ("Helvetica Neue", "Segoe UI", "DejaVu Sans") if fonts.font_file(f)), None)
        if family is None:
            self.skipTest("none of the systems' Latin fonts is installed")
        path = fonts.font_file(family)
        self.assertEqual(fonts.lacks(path, "Tea Time"), "")
        self.assertEqual(fonts.lacks(path, "안녕 a"), "녕안")
        self.assertGreater(fonts.line_height(path), 0.9)
        self.assertLess(fonts.line_height(path), 2.0)


class CaptionSizeTests(unittest.TestCase):
    """libass sizes a line, not its letters: a font taken for its letters gets the size that makes them as large as the
    platform's caption font's."""

    HEIGHTS = {"/Latin Sans.ttf": 1.2, "/Hangul One.ttf": 0.3, "/Thai One.ttf": 2.4, "/Every Letter.ttf": 1.5}

    def style(self, text, font=None):
        from backend_service.storyboard.assemble_graphs import caption_force_style

        film = Project(id="0123456789abcdef", name="Film")
        film.brand.captions.font = font
        with FakeFonts(), mock.patch.object(captions, "_named_fonts", return_value=("Latin Sans", "Latin Sans")), \
                mock.patch.object(fonts, "line_height", lambda path: self.HEIGHTS[path]):
            look = captions.look_for(film, text)
        return look.font, dict(part.split("=", 1) for part in caption_force_style(captions.check_look(look.as_dict()), 1280, 720).split(","))["Fontsize"]

    def test_the_letters_are_as_large_in_every_font(self):
        self.assertEqual(self.style("abc"), ("Latin Sans", "18"))
        with mock.patch.dict(FakeFonts.HAS, {"Every Letter": "abc"}):
            self.assertEqual(self.style("안녕"), ("Hangul One", "4.5"))  # the lines of this font are a quarter as high
            self.assertEqual(self.style(THAI), ("Thai One", "36"))

    def test_a_font_picked_in_the_brand_kit_keeps_the_size_it_had(self):
        self.assertEqual(self.style("안녕", font="Hangul One"), ("Hangul One", "18"))
        self.assertEqual(self.style(THAI + "안녕", font="Hangul One"), ("Every Letter", "22.5"))

    def test_only_a_plain_number_reaches_the_filter(self):
        for bad in ("2", "nan", "1.0,Bold=0", "1.000\n", 1.5):
            with self.assertRaises(ValueError):
                captions.check_look({"scale": bad})


class CardScriptTests(unittest.TestCase):
    def card(self, text):
        return mock.Mock(text=text, font_file=None, font_family="", colour="#FFD700")

    def test_a_family_inside_a_file_of_several_is_named(self):
        card = self.card(CHINESE)
        card.font_family = "Noto Sans CJK SC"
        self.assertIn("\nStyle: Card,Noto Sans CJK SC,", cards.ass_card(card, 1280, 720, 60, 360))

    def test_what_is_drawn_through_libass(self):
        for text in (ARABIC, HINDI, THAI, HEBREW, "Film فيلم", "ꦗꦮ"):
            self.assertTrue(cards.needs_shaping(text), text)
        for text in ("Tea Time", KOREAN, CHINESE, "Привет", "Größe"):
            self.assertFalse(cards.needs_shaping(text), text)

    def test_typed_braces_and_backslashes_stay_text(self):
        script = cards.ass_card(self.card(r"فيلم {\b1}x\N"), 1280, 720, 60, 360)
        line = script.splitlines()[-1]
        self.assertTrue(line.startswith("Dialogue: 0:00:00.00,1:00:00.00,Card,{\\pos(640,360)}"))
        typed = line.split("(640,360)}", 1)[1]
        self.assertEqual(typed, "فيلم \\{\\\u2060b1\\}x\\\u2060N")
        self.assertIn("&H0000D7FF", script)  # ASS colours are BGR


class CardFilterTests(StoreCase):
    """Which filter draws a card: libass for the scripts ``drawtext`` puts in the wrong order, on every system (SF-02)."""

    def card(self, text, filters=("ass", "drawtext"), lacking="", family=None):
        from backend_service.storyboard import assemble
        from backend_service.storyboard.render_plan import RenderPlan
        from backend_service.storyboard.timeline import build_render_plan

        p = self.op(self.new(), "add_media", paths=[str(png(self.src / "photo.png"))])
        p = self.op(p, "edit_project", export={"titleCard": True, "titleText": text})
        plan = RenderPlan.from_dict(build_render_plan(p, preview=False, folder=self.folder(p)))
        if family is not None:
            plan.title_card.font_file, plan.title_card.font_family = str(png(self.src / "several.ttc")), family
        written: dict[str, str] = {}

        def script(name, words):
            written[name] = words
            return name

        def run(args, cwd, **_):
            (cwd / args[-1]).write_bytes(b"x")

        with mock.patch.object(assemble, "_run", run), mock.patch.object(assemble.fonts, "lacks", return_value=lacking), \
                mock.patch.object(ffmpeg_bin, "ffmpeg_filters", return_value=frozenset(filters)), \
                tempfile.TemporaryDirectory() as work:
            written["file"] = assemble._render_card(plan.title_card, "title", plan, Path(work), "run", script, [], lambda _: None, None, [])[0]
        return written

    def test_scripts_that_join_or_run_from_the_right_go_through_libass(self):
        for text in (ARABIC, HEBREW, HINDI, THAI):
            with self.subTest(text=text):
                written = self.card(text)
                graph = written["title-card-graph.txt"]
                self.assertIn("ass=filename=title-card.ass", graph)
                self.assertNotIn("drawtext", graph)
                lines = written["title-card.ass"].splitlines()
                names, look = (next(line for line in lines if line.startswith(f"{key}: ")).split(": ", 1)[1].split(",") for key in ("Format", "Style"))
                # -1: libass finds each line's own direction; with 0 a line in Arabic or Hebrew runs from the left.
                self.assertEqual(look[names.index(" Encoding")], "-1")
                self.assertTrue(lines[-1].endswith("}" + text))

    def test_other_scripts_stay_with_drawtext_while_their_font_has_every_letter(self):
        for text in ("Tea Time", CHINESE):
            with mock.patch("backend_service.storyboard.cards.card_font_family", return_value=""):  # Linux: Noto's Chinese is not the first of its file
                graph = self.card(text)["title-card-graph.txt"]
            self.assertIn("drawtext=", graph)
            self.assertNotIn("ass=", graph)
        self.assertIn("ass=filename=", self.card("Tea → Time", lacking="→")["title-card-graph.txt"])

    def test_a_family_that_is_not_the_first_of_its_file_goes_through_libass_and_has_a_card_of_its_own(self):
        """Only libass can name it; ``drawtext`` takes the first, which draws Chinese with the Japanese shapes."""
        first, simplified, traditional = (self.card(CHINESE, family=name) for name in ("", "Noto Sans CJK SC", "Noto Sans CJK TC"))
        self.assertIn("drawtext=", first["title-card-graph.txt"])
        for name, written in (("SC", simplified), ("TC", traditional)):
            self.assertIn("ass=filename=", written["title-card-graph.txt"])
            self.assertIn(f"Noto Sans CJK {name},", written["title-card.ass"])
        self.assertEqual(len({first["file"], simplified["file"], traditional["file"]}), 3)

    def test_without_libass_the_card_is_drawn_all_the_same(self):
        self.assertIn("drawtext=", self.card(ARABIC, filters=("drawtext",))["title-card-graph.txt"])


class LetterCheckTests(unittest.TestCase):
    def ready(self, project):
        from backend_service.storyboard.quality import quality

        out = readiness(project, compute_timeline(project), None, quality(project))
        return {i["code"]: i for i in out["worthFixing"]}

    def project(self, **export):
        p = Project(id="0123456789abcdef", name="Film")
        p.export = p.export.model_copy(update=export)
        return p

    def test_letters_no_font_has_are_named_with_their_place(self):
        p = self.project(titleCard=True, titleText="abc漢", endCard=True, endText="abc", captionsBurn=True)
        p.captions = [Caption(id="c1", start=0, end=1, text="漢字")]
        with FakeFonts():
            item = self.ready(p)["font-letters"]
        self.assertEqual(item["data"], {"letters": "漢 字", "parts": "title,captions"})
        self.assertIn("the title card and the captions: 漢 字.", item["message"])

    def test_a_letter_beyond_the_first_plane_that_libass_does_not_draw_is_named(self):
        def letters(title="", caption="", first_plane=True):
            p = self.project(titleCard=bool(title), titleText=title, captionsBurn=bool(caption))
            p.captions = [Caption(id="c1", start=0, end=1, text=caption)] if caption else []
            with mock.patch.object(fonts, "_first_plane_only", return_value=first_plane):
                return self.ready(p).get("font-letters", {}).get("data")

        with mock.patch.dict(FakeFonts.HAS, {"Hangul One": "漢𠮷", "Zen W3": "漢𠮷𠮟", "Zen W7": "漢𠮟"}), FakeFonts():
            self.assertIsNone(letters(title="漢𠮷"))  # its font has it, and this card is not drawn by libass
            self.assertEqual(letters(title="abc 𠮷"), {"letters": "𠮷", "parts": "title"})  # no other font is asked for it
            self.assertEqual(letters(caption="漢𠮷"), {"letters": "𠮷", "parts": "captions"})
            self.assertIsNone(letters(caption="漢𠮷", first_plane=False))
            with mock.patch.object(fonts, "_CACHE", {"Zen": "/Zen W3.ttf"}):
                fonts._choose.cache_clear()  # the bold file captions are drawn in has fewer of them
                self.assertEqual(letters(caption="漢𠮷𠮟", first_plane=False), {"letters": "𠮷", "parts": "captions"})

    def test_a_script_some_font_has_is_no_point(self):
        with FakeFonts():
            self.assertNotIn("font-letters", self.ready(self.project(titleCard=True, titleText=KOREAN)))

    def test_two_scripts_that_two_fonts_have_are_no_point(self):
        with FakeFonts():
            self.assertNotIn("font-letters", self.ready(self.project(titleCard=True, titleText="안녕 ABC", captionsBurn=True)))

    def test_what_is_not_drawn_is_not_checked(self):
        p = self.project(titleText="漢", captionsSrt=True)
        p.captions = [Caption(id="c1", start=0, end=1, text="漢字")]
        with FakeFonts():
            self.assertNotIn("font-letters", self.ready(p))

    def test_plain_latin_text_never_reads_the_fonts(self):
        p = self.project(titleCard=True, titleText="Zoë’s “Größe” – 2026…")
        with mock.patch.object(fonts, "installed_fonts", side_effect=AssertionError("read")):
            self.assertNotIn("font-letters", self.ready(p))

    def test_a_card_that_these_video_tools_cannot_set(self):
        p = self.project(titleCard=True, titleText=THAI, endCard=True, endText=KOREAN)
        with FakeFonts():
            with mock.patch.object(ffmpeg_bin, "ffmpeg_filters", return_value=frozenset({"drawtext"})):
                self.assertEqual(self.ready(p)["font-order"]["data"], {"parts": "title"})
                self.assertEqual(self.ready(self.project(titleCard=True, titleText="안녕 ABC"))["font-order"]["data"], {"parts": "title"})
            with mock.patch.object(ffmpeg_bin, "ffmpeg_filters", return_value=frozenset({"drawtext", "ass"})):
                self.assertNotIn("font-order", self.ready(p))
            with mock.patch.object(ffmpeg_bin, "ffmpeg_filters", side_effect=ffmpeg_bin.FfmpegMissing()):
                self.assertNotIn("font-order", self.ready(p))


class FailedShotsTests(unittest.TestCase):
    def test_a_failed_clip_leads_to_clips_and_a_failed_picture_to_pictures(self):
        from backend_service.storyboard.quality import quality

        with_picture = Take(id="t1", createdAt=0, still="media/a/t1/still.png")
        p = Project(id="0123456789abcdef", name="Film", shots=[
            Shot(id="a", status="failed", takes=[with_picture], activeTake="t1"),
            Shot(id="b", status="failed"), Shot(id="c", status="failed", startFrom="text")])
        items = [i for i in readiness(p, compute_timeline(p), None, quality(p))["worthFixing"] if i["code"] == "failed-shots"]
        self.assertEqual([(i["shotIds"], i["action"], i["message"]) for i in items],
                         [(["b"], "open-storyboard", "1 picture did not render."), (["a", "c"], "make-clips", "2 clips did not render.")])


class FileNameTests(unittest.TestCase):
    def test_letters_of_every_script_stay(self):
        for name, stem in ((KOREAN, "안녕-서울"), (THAI, THAI), (HINDI, "हिन्दी-किताब"), ("灯台", "灯台"), ("Zoë's Song", "Zoë's-Song"),
                           ("Größe", "Größe"), ("Привет", "Привет"), ("Tea  shop - two", "Tea-shop-two")):
            self.assertEqual(_slug(name), stem)

    def test_what_file_systems_refuse_goes(self):
        self.assertEqual(_slug('a<b>c:d"e/f\\g|h?i*j'), "a-b-c-d-e-f-g-h-i-j")
        for name in ("CON", "nul", "Com1", "lpt9.x", "COM¹"):
            self.assertEqual(_slug(name), f"film-{name}")
        self.assertEqual(_slug("Console"), "Console")
        self.assertEqual(_slug("name. "), "name")
        self.assertEqual(_slug("..\u202e/.hidden\n"), "hidden")
        for name in ("", "🎬", "...", "???"):
            self.assertEqual(_slug(name), "film")

    def test_length_in_bytes(self):
        for name in ("가" * 90, "𠀀" * 90, "नि" * 90):
            self.assertLessEqual(len(f"{_slug(name)}-20261224-101010-stem-shot-sound.partial-abcdef.wav".encode()), 255)

    def test_a_film_in_any_script_is_served_and_listed(self):
        from backend_service.routes.storyboard import _EXPORT_NAME_RE

        for name in (KOREAN, THAI, HINDI, ARABIC, "Zoë's Song!", "漢" * 60, "CON"):
            self.assertTrue(_EXPORT_NAME_RE.match(f"{_slug(name)}-20261224-101010-stem-shot-sound.wav"), name)
        for bad in ("../x.mp4", "a/b.mp4", "a\\b.mp4", ".hidden", "a:b.mp4", ""):
            self.assertFalse(_EXPORT_NAME_RE.match(bad), bad)


class EditorExportTests(StoreCase):
    def film(self):
        p = self.store.create("여름 여행", {"width": 320, "height": 180, "fps": 24}, editor=True)
        with mock.patch("backend_service.storyboard.media.probe_seconds", return_value=4.0):
            p = self.op(p, "add_media", pictureSeconds=3, paths=[
                str(fake_mp4(self.src / "a.mp4")), str(png(self.src / "photo.png")), str(fake_mp4(self.src / "b.mp4"))])
        return self.op(p, "edit_shot", shotId=p.shots[1].id, transition={"type": "crossfade", "seconds": 1.0})

    def test_a_held_picture_is_a_clip_on_its_image(self):
        p = self.film()
        path, warnings = otio_export.write_otio(p, self.folder(p))
        self.assertEqual((path.name, warnings), ("여름-여행.otio", []))
        tracks = json.loads(path.read_text(encoding="utf-8"))["tracks"]["children"]
        picture, sound = tracks[0]["children"], tracks[1]["children"]
        self.assertEqual([i["OTIO_SCHEMA"] for i in picture], ["Clip.1", "Transition.1", "Clip.1", "Clip.1"])
        still = picture[2]
        self.assertTrue(still["media_reference"]["target_url"].endswith("/still.png"))
        self.assertEqual(still["source_range"]["duration"]["value"], 2.5 * 24)  # 3 s, half the fade given to the joint
        self.assertEqual(still["media_reference"]["available_range"]["duration"]["value"], 3 * 24)
        self.assertEqual([i["OTIO_SCHEMA"] for i in sound], ["Clip.1", "Gap.1", "Clip.1"])
        seconds = [sum(i["source_range"]["duration"]["value"] for i in track if "source_range" in i) / 24 for track in (picture, sound)]
        self.assertEqual(seconds, [compute_timeline(p).total] * 2)  # both tracks as long as the film

    def test_a_film_of_pictures_alone(self):
        p = self.op(self.new(), "add_media", paths=[str(png(self.src / "photo.png"))])
        document, _ = otio_export.build_otio(p, self.folder(p))
        self.assertEqual(len(document["tracks"]["children"][0]["children"]), 1)

    def test_the_bundle_keeps_the_marks_of_a_letter(self):
        p = self.store.create("ที่นี่ & น้ำ", None)
        self.assertTrue(bundle.export_bundle(self.store, p.id).name.startswith("ที่นี่-น้ำ-"))


class OwnFilesTests(StoreCase):
    def test_files_that_cannot_be_read_are_told_by_place(self):
        from backend_service.storyboard.edit_ops import unreadable

        empty = self.src / "empty.mp4"
        good = png(self.src / "good.png")
        empty.write_bytes(b"")
        cut = self.src / "cut.png"
        cut.write_bytes(good.read_bytes()[:12])
        text = self.src / "text.png"
        text.write_text("hello")
        clip, song = fake_mp4(self.src / "damaged.mp4"), fake_wav(self.src / "damaged.wav")
        paths = [str(p) for p in (good, empty, cut, text, clip, song, self.src / "gone.mp4")]
        with mock.patch.object(ffmpeg_bin, "probe", side_effect=ffmpeg_bin.FfmpegMissing()):
            self.assertEqual(unreadable(paths), [1, 2, 3, 6])  # no video tools: the damaged ones are not known
        with mock.patch.object(ffmpeg_bin, "probe", side_effect=ValueError("Could not read media file")):
            self.assertEqual(unreadable(paths), [1, 2, 3, 4, 5, 6])
        with mock.patch.object(ffmpeg_bin, "probe", return_value={"has_video": True, "has_audio": False}):
            self.assertEqual(unreadable([str(clip), str(song)]), [1])  # a sound file with no sound in it


class RouteTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        from backend_service.app import create_app
        from backend_service.storyboard import store as store_module

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = store_module.ProjectStore(Path(self.tmp.name) / "storyboards")
        patch = mock.patch.object(store_module, "default_store", lambda: self.store)
        patch.start()
        self.addCleanup(patch.stop)
        self.client = TestClient(create_app(api_token="t"))
        self.h = {"Authorization": "Bearer t"}

    def test_captions_without_the_voice_runtime_say_so(self):
        from backend_service.voice_client import VoiceWorkerError

        p = self.store.create("Film", None)
        said = "The voice runtime is not installed. Install it from Voice > Models."
        with mock.patch.object(captions, "generate", side_effect=VoiceWorkerError(said)):
            answer = self.client.post(f"/api/storyboard/projects/{p.id}/captions/generate", json={"revision": p.revision}, headers=self.h)
        self.assertEqual(answer.status_code, 503)
        self.assertEqual(answer.json()["detail"], {"code": "runtime_missing", "message": said})

    def test_the_check_before_adding_own_files(self):
        good = png(Path(self.tmp.name) / "good.png")
        answer = self.client.post("/api/storyboard/uploads/check", json={"paths": [str(good), "upload:nothing"]}, headers=self.h)
        self.assertEqual(answer.json(), {"unreadable": [1], "tooLarge": [], "maxBytes": 8 * 1024**3})
        size = good.stat().st_size
        small = png(Path(self.tmp.name) / "small.png")
        good.write_bytes(good.read_bytes() + b"0" * 10)
        with mock.patch("backend_service.storyboard.media.MAX_MEDIA_BYTES", size):
            answer = self.client.post("/api/storyboard/uploads/check", json={"paths": [str(small), "upload:nothing", str(good)]}, headers=self.h)
        self.assertEqual(answer.json(), {"unreadable": [1, 2], "tooLarge": [2], "maxBytes": size})
        self.assertEqual(self.client.post("/api/storyboard/uploads/check", json={"paths": ["x"] * 101}, headers=self.h).status_code, 422)

    @unittest.skipIf(_ffmpeg() is None, "no ffmpeg")
    def test_the_e2e_check_of_the_films_ends_passes_against_this_backend(self):
        def http(method, path, *, body=None, content_type=None, timeout=0):
            answer = self.client.request(method, path, content=body, headers={**self.h, **({"Content-Type": content_type} if content_type else {})})
            return answer.status_code, answer.content

        with mock.patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
            check = importlib.import_module("e2e_phases.film_ends").check
        status, reason, detail = check(SimpleNamespace(_voice_http=http))
        self.assertEqual((status, reason), ("pass", ""), detail)
        self.assertEqual(self.store.list(), [])


@unittest.skipIf(_ffmpeg() is None, "no ffmpeg")
class RealCardTests(StoreCase):
    """A card in each script, drawn as the export draws it: its letters are not the font's empty boxes."""

    def frame(self, text):
        from backend_service.storyboard.assemble import render
        from backend_service.storyboard.render_plan import RenderPlan
        from backend_service.storyboard.timeline import build_render_plan

        p = self.op(self.new(), "add_media", paths=[str(png(self.src / "photo.png"))], pictureSeconds=0.5)
        p = self.op(p, "edit_project", export={"titleCard": True, "titleText": text, "cardSeconds": 1})
        plan = build_render_plan(p, preview=False, folder=self.folder(p))
        plan["loudness_lufs"] = None
        result = render(RenderPlan.from_dict(plan))
        self.assertEqual(result.warnings, [])
        raw = subprocess.run([_ffmpeg(), "-v", "error", "-ss", "0.4", "-i", result.path, "-frames:v", "1", "-f", "rawvideo",
                              "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        return raw

    def new(self):
        return self.store.create("Film", {"width": 640, "height": 360, "fps": 24}, editor=True)

    def test_each_script(self):
        if not {"ass", "drawtext"} <= ffmpeg_bin.ffmpeg_filters():
            self.skipTest("these video tools draw no text")
        drawn = 0
        for text in (KOREAN, THAI, ARABIC, HINDI, HEBREW, CHINESE):
            found = captions.font_for(text)
            if found is None or found.missing:
                continue  # no font for this script on this computer: the check before Export says so
            with self.subTest(text=text, font=found.family):
                frame = self.frame(text)
                self.assertGreater(sum(1 for value in frame if value > 200), 150)
                self.assertNotEqual(frame, self.frame("\U0010fffd" * len(text)))
                drawn += 1
        if not drawn:
            self.skipTest("no font for any of these scripts is installed")


if __name__ == "__main__":
    unittest.main()
