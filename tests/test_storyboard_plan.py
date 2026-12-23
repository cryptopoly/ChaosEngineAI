"""Film from an idea (S8) and the style (S15): plan and style-use ops with Undo and Redo, the palette
reader, style references as pictures or words, the planner against a fake chat model, and the plan routes."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service.storyboard import palette, planner, style
from backend_service.storyboard.models import Project
from backend_service.storyboard.ops import OpError, run_op
from backend_service.storyboard.store import StoreError, parse_project
from tests.storyboard_fixtures import StoreCase, png
from tests.test_storyboard_routes import H, StoryboardRouteCase


def two_tone(path: Path, left=(20, 90, 40), right=(240, 230, 200), size=(80, 40)) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, right)
    image.paste(Image.new("RGB", (size[0] // 2, size[1]), left), (0, 0))
    image.save(path, "PNG")
    return path


class FakeRuntime:
    """Stands in for ``state.runtime``: records each call and answers with the next scripted reply."""

    def __init__(self, replies, vision=False):
        self.replies = list(replies)
        self.calls = []
        self.loaded_model = SimpleNamespace(name="Tiny Chat 1B", ref="tiny/chat", visionEnabled=vision)

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(text=reply if isinstance(reply, str) else json.dumps(reply))


def fake_state(runtime):
    return SimpleNamespace(runtime=runtime, add_log=lambda *a, **k: None)


PROPOSAL = {"shots": [
    {"title": "Steam rises", "stillPrompt": "A teapot on a wooden counter, morning light", "motionPrompt": "steam curls up", "seconds": 4},
    {"title": "The shop", "stillPrompt": "A small tea shop front, green awning", "motionPrompt": "slow push in", "seconds": 6.2},
    {"title": "Pour", "stillPrompt": "Tea poured into a cup", "motionPrompt": "the pour", "seconds": 99},
    {"title": "Smile", "stillPrompt": "A customer smiles\nover the cup", "motionPrompt": "", "seconds": "x"},
], "note": "Morning ritual."}


class PaletteTests(unittest.TestCase):
    def test_two_colours_most_used_first(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            pic = two_tone(Path(tmp) / "a.png", size=(90, 30))
            colours = palette.palette_of([pic])
            self.assertEqual(len(colours), 2)
            self.assertTrue(all(c.startswith("#") and len(c) == 7 for c in colours))
            self.assertEqual(palette.palette_of([pic]), colours)  # the same pictures give the same palette
            names = {palette.colour_name(c) for c in colours}
            self.assertIn("green", " ".join(names))

    def test_unreadable_picture_gives_no_colours(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.png"
            bad.write_bytes(b"not a picture")
            self.assertEqual(palette.palette_of([bad]), [])

    def test_colour_names(self):
        self.assertEqual(palette.colour_name("#000000"), "black")
        self.assertEqual(palette.colour_name("#ffffff"), "white")
        self.assertEqual(palette.colour_name("#808080"), "grey")
        self.assertEqual(palette.colour_name("#0a3d1a"), "deep green")
        self.assertEqual(palette.palette_words(["#0a3d1a", "#000000", "#010101"]), "deep green and black")


class PlanOpsTests(StoreCase):
    def test_old_project_without_plan_fields_loads(self):
        p = self.new(shots=1)
        data = json.loads((self.folder(p) / "project.json").read_text())
        for key in ("plan", "brand", "planChat"):
            data.pop(key)
        data["references"].pop("styles")
        loaded = parse_project(json.dumps(data).encode())
        self.assertEqual(loaded.plan.brief, "")
        self.assertEqual(loaded.brand.styleUse, "auto")
        self.assertEqual(loaded.references.styles, [])

    def test_brief_is_an_op_with_undo(self):
        p = self.new()
        p = self.op(p, "set_plan", brief="A one-minute advert for a tea shop", filmSeconds=60)
        self.assertEqual((p.plan.brief, p.plan.filmSeconds), ("A one-minute advert for a tea shop", 60))
        p = self.store.undo(p.id, p.revision)
        self.assertEqual(p.plan.brief, "")
        p = self.store.redo(p.id, p.revision)
        self.assertEqual(p.plan.filmSeconds, 60)
        p = self.op(p, "set_plan", clearFilmSeconds=True)
        self.assertIsNone(p.plan.filmSeconds)

    def test_undo_starts_after_the_project_has_its_brief(self):
        """The start card's brief and a template's shots are part of making the project: Undo never removes them."""
        p = self.new()
        p = self.op(p, "set_plan", brief="A film about a lighthouse keeper")
        p = self.op(p, "start_undo_here")
        self.assertEqual((p.undoStack, p.redoStack), ([], []))
        p = self.op(p, "edit_project", defaults={"fps": 30})
        p = self.store.undo(p.id, p.revision)
        self.assertEqual((p.defaults.fps, p.plan.brief), (24, "A film about a lighthouse keeper"))
        with self.assertRaises(StoreError):
            self.store.undo(p.id, p.revision)
        p = self.store.redo(p.id, p.revision)
        self.assertEqual(p.defaults.fps, 30)

    def test_proposal_is_kept_with_the_project_until_used_or_discarded(self):
        p = self.new()
        shots = [{"title": "The road", "stillPrompt": "A salt road", "motionPrompt": "walk", "seconds": 4}]
        p = self.op(p, "keep_proposal", proposal={"shots": shots, "note": "One road.", "model": "Chat 8B", "seconds": 3.5})
        self.assertEqual(p.undoStack, [])  # not an Undo step
        kept = self.store.load(p.id).proposal
        self.assertEqual((kept.note, kept.shots[0].title), ("One road.", "The road"))
        p = self.op(p, "edit_project", defaults={"fps": 30})
        p = self.store.undo(p.id, p.revision)
        self.assertIsNotNone(p.proposal)  # an Undo of something else leaves it
        p = self.op(p, "apply_plan", mode="replace", shots=shots)
        self.assertIsNone(p.proposal)  # used
        p = self.op(p, "keep_proposal", proposal={"shots": shots})
        p = self.op(p, "drop_proposal")
        self.assertIsNone(self.store.load(p.id).proposal)
        with self.assertRaises(OpError):
            run_op(self.store, p.id, p.revision, "keep_proposal", {"proposal": {"shots": []}})

    def test_apply_plan_is_one_undo_step(self):
        p = self.new(shots=2)
        shots = [{"title": f"t{i}", "stillPrompt": f"p{i}", "motionPrompt": "m", "seconds": 3} for i in range(4)]
        p = self.op(p, "apply_plan", mode="append", shots=shots)
        self.assertEqual(len(p.shots), 6)
        p = self.store.undo(p.id, p.revision)
        self.assertEqual(len(p.shots), 2)
        p = self.store.redo(p.id, p.revision)
        self.assertEqual([s.title for s in p.shots[2:]], ["t0", "t1", "t2", "t3"])
        replaced = self.op(p, "apply_plan", mode="replace", shots=shots[:2])
        self.assertEqual([s.title for s in replaced.shots], ["t0", "t1"])
        back = self.store.undo(replaced.id, replaced.revision)
        self.assertEqual(len(back.shots), 6)

    def test_replace_refuses_a_locked_shot(self):
        p = self.new(shots=1)
        p = self.op(p, "lock", shotId=p.shots[0].id)
        with self.assertRaises(OpError):
            self.op(p, "apply_plan", mode="replace", shots=[{"title": "x", "stillPrompt": "y"}])

    def test_plan_changes_edit_add_remove_in_one_step(self):
        p = self.new(shots=3)
        a, b, c = (s.id for s in p.shots)
        p = self.op(p, "plan_changes", edits=[{"shotId": a, "stillPrompt": "new a", "seconds": 5}],
                    add=[{"after": a, "title": "after a 1", "stillPrompt": "x"}, {"after": a, "title": "after a 2", "stillPrompt": "y"},
                         {"after": None, "title": "first", "stillPrompt": "z"}],
                    remove=[c])
        self.assertEqual([s.title for s in p.shots], ["first", "shot 0", "after a 1", "after a 2", "shot 1"])
        self.assertEqual(p.shot(a).stillPrompt, "new a")
        p = self.store.undo(p.id, p.revision)
        self.assertEqual([s.id for s in p.shots], [a, b, c])
        self.assertEqual(p.shot(a).stillPrompt, "still 0")

    def test_plan_changes_refuses_unknown_and_locked(self):
        p = self.new(shots=2)
        with self.assertRaises(OpError):
            self.op(p, "plan_changes", edits=[{"shotId": "s_nothere", "title": "x"}])
        p = self.op(p, "lock", shotId=p.shots[1].id)
        with self.assertRaises(OpError):
            self.op(p, "plan_changes", remove=[p.shots[1].id])
        with self.assertRaises(OpError):
            self.op(p, "plan_changes")

    def test_revision_check_holds(self):
        from backend_service.storyboard.ops import run_op
        from backend_service.storyboard.store import RevisionConflict

        p = self.new()
        self.op(p, "set_plan", brief="one")
        with self.assertRaises(RevisionConflict):
            run_op(self.store, p.id, p.revision, "set_plan", {"brief": "two"})

    def test_chat_log_survives_undo(self):
        p = self.new()
        p = self.op(p, "set_plan", brief="tea")
        p = self.op(p, "add_plan_message", role="user", text="Make it warmer")
        p = self.op(p, "add_plan_message", role="assistant", text="Warmer light in every shot.")
        p = self.store.undo(p.id, p.revision)  # undoes the brief, not the chat
        self.assertEqual(p.plan.brief, "")
        self.assertEqual([m.role for m in p.planChat], ["user", "assistant"])
        p = self.op(p, "clear_plan_chat")
        self.assertEqual(p.planChat, [])

    def test_style_reference_reads_a_palette_and_rereads_on_new_pictures(self):
        p = self.new()
        p = self.op(p, "add_reference", kind="style", name="Shop look", description="hand-drawn, warm",
                    images=[str(two_tone(self.src / "s.png"))])
        ref = p.references.styles[0]
        self.assertGreaterEqual(len(ref.palette), 2)
        self.assertEqual(p.reference(ref.id).id, ref.id)
        p = self.op(p, "edit_reference", refId=ref.id, palette=[ref.palette[0]])
        self.assertEqual(len(p.references.styles[0].palette), 1)
        p = self.op(p, "edit_reference", refId=ref.id, addImage=str(png(self.src / "red.png", (220, 20, 20))))
        self.assertGreaterEqual(len(p.references.styles[0].palette), 2)  # read again from all pictures
        p = self.op(p, "remove_reference", refId=ref.id)
        self.assertEqual(p.references.styles, [])

    def test_palette_only_on_a_style(self):
        p = self.new()
        p = self.op(p, "add_reference", kind="character", name="Mia")
        with self.assertRaises(OpError):
            self.op(p, "edit_reference", refId=p.references.characters[0].id, palette=["#ffffff"])

    def test_the_brand_kit_is_gone_but_an_old_project_still_loads(self):
        """Review 2026-12-15: no logo or caption look is set any more; a project saved with them loads and keeps them."""
        p = self.new()
        for args in ({"logo": str(png(self.src / "logo.png"))}, {"logoCorner": "top-left"}, {"captions": {"colour": "#000000"}}):
            with self.assertRaises(OpError):
                self.op(p, "set_brand", **args)
        p = self.op(p, "set_brand", styleUse="words")
        p = self.store.undo(p.id, p.revision)
        self.assertEqual(p.brand.styleUse, "auto")
        data = p.model_dump()
        data["brand"].update(logo={"path": "media/brand/logo.png", "hash": None}, logoCorner="top-left",
                             captions={"font": "Didot", "colour": "#ff8800", "position": "top"})
        data["export"]["showLogo"] = False
        old = Project.model_validate(data)
        self.assertEqual((old.brand.logo.path, old.brand.captions.font, old.export.showLogo), ("media/brand/logo.png", "Didot", False))
        self.assertEqual(Project.model_validate(old.model_dump()).brand.logoCorner, "top-left")  # kept on save

    def test_bundle_carries_style_pictures(self):
        from backend_service.storyboard.bundle import referenced

        p = self.new()
        p = self.op(p, "add_reference", kind="style", images=[str(two_tone(self.src / "s.png"))])
        files = referenced(p)
        self.assertIn(p.references.styles[0].images[0].path, files)


# FLUX 3 Klein on mflux draws from reference pictures (an edit command); a model that only redraws one picture has no slots
MFLUX = {"id": "flux3", "name": "FLUX 3 Klein", "engine": "mflux", "repo": "black-forest-labs/flux-3-image-klein"}
SDCPP = {"id": "iris", "name": "Iris-3B Turbo", "engine": "sdcpp", "repo": "x/iris"}


class StyleUseTests(StoreCase):
    def styled(self, use="auto"):
        p = self.new(shots=1)
        p = self.op(p, "add_reference", kind="style", description="watercolour shop front",
                    images=[str(two_tone(self.src / "s.png"))])
        if use != "auto":
            p = self.op(p, "set_brand", styleUse=use)
        return p

    def test_words_when_the_model_takes_no_pictures(self):
        p = self.styled()
        paths, prompt, mode = style.apply_to_still(p, p.shots[0], self.folder(p), SDCPP, [], "a teapot")
        self.assertEqual(mode, "words")
        self.assertEqual(paths, [])
        self.assertIn("watercolour shop front", prompt)
        self.assertIn("colour palette of", prompt)
        self.assertTrue(prompt.startswith("a teapot"))

    def test_pictures_when_the_model_takes_them(self):
        p = self.styled()
        with mock.patch("backend_service.image_runtime.mflux_engine.reference_image_limit", return_value=2):
            paths, prompt, mode = style.apply_to_still(p, p.shots[0], self.folder(p), MFLUX, ["/cast.png"], "a teapot")
            self.assertEqual(mode, "pictures")
            self.assertEqual(len(paths), 2)
            self.assertEqual(prompt, "a teapot")
            full = style.apply_to_still(p, p.shots[0], self.folder(p), MFLUX, ["/a.png", "/b.png"], "x")
            self.assertEqual(full[2], "words")  # the cast fills every slot: words instead

    def test_words_once_a_cast_member_has_a_picture(self):
        # B1571: the style picture set the layout of many outdoor shots; the cast picture already carries the look.
        p = self.styled()
        p = self.op(p, "add_reference", kind="character", name="Mara", description="a tall woman")
        with mock.patch("backend_service.image_runtime.mflux_engine.reference_image_limit", return_value=2):
            self.assertEqual(style.apply_to_still(p, p.shots[0], self.folder(p), MFLUX, [], "x")[2], "pictures")
            p = self.op(p, "edit_reference", refId=p.references.characters[0].id,
                        image=str(two_tone(self.src / "c.png")))
            paths, prompt, mode = style.apply_to_still(p, p.shots[0], self.folder(p), MFLUX, [], "a teapot")
            self.assertEqual((paths, mode), ([], "words"))
            self.assertIn("watercolour shop front", prompt)
            self.assertEqual(style.style_mode(p, MFLUX), "words")  # the Plan step shows the same answer

    def test_words_setting_and_off(self):
        p = self.styled("words")
        with mock.patch("backend_service.image_runtime.mflux_engine.reference_image_limit", return_value=4):
            self.assertEqual(style.apply_to_still(p, p.shots[0], self.folder(p), MFLUX, [], "x")[2], "words")
        off = self.op(p, "set_brand", styleUse="off")
        self.assertEqual(style.apply_to_still(off, off.shots[0], self.folder(off), SDCPP, [], "x"), ([], "x", "none"))

    def test_text_clip_gets_the_words(self):
        p = self.styled()
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, startFrom="text")
        self.assertIn("watercolour", style.apply_to_motion(p, p.shots[0], "pan left"))
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, startFrom="generate")
        self.assertEqual(style.apply_to_motion(p, p.shots[0], "pan left"), "pan left")

    def test_a_clip_with_its_own_sound_is_asked_for_the_scenes_sound_only(self):
        """D0236: music inside clips starts again at every cut, so a film has one track of its own instead."""
        p = self.new(shots=1)
        shot, ltx = p.shots[0], {"styleTags": ["general", "audio"]}
        line = style.SCENE_SOUND_ONLY
        self.assertNotRegex(line.lower(), "music|score|song")  # naming it brought more of it
        self.assertEqual(style.apply_scene_sound(shot, ltx, "Slow pan left"), f"Slow pan left. {line}")
        self.assertEqual(style.apply_scene_sound(shot, ltx, "Rain falls. "), f"Rain falls. {line}")
        self.assertEqual(style.apply_scene_sound(shot, ltx, f"Rain. {line}"), f"Rain. {line}")
        long = style.apply_scene_sound(shot, ltx, "x" * 4000)  # a clip request takes 4,000 characters
        self.assertLessEqual(len(long), 4000)
        self.assertTrue(long.endswith(line))
        self.assertEqual(style.apply_scene_sound(shot, {"styleTags": ["general"]}, "pan"), "pan")  # a silent model
        sung = shot.model_copy(update={"vocalClip": "media/s1/vocal.wav"})
        self.assertEqual(style.apply_scene_sound(sung, ltx, "a singer"), "a singer")  # its sound is the vocal

    def test_no_style_no_change(self):
        p = self.new(shots=1)
        self.assertEqual(style.apply_to_still(p, p.shots[0], self.folder(p), SDCPP, [], "x"), ([], "x", "none"))
        self.assertEqual(style.style_mode(p, SDCPP), "none")


class PlannerTests(StoreCase):
    def test_shots_stay_within_what_this_computer_renders(self):
        p = self.op(self.new(), "set_plan", brief="A tea shop advert", filmSeconds=20)
        more = {"add": [{"after": 4, "title": "Close", "stillPrompt": "The sign at dusk", "motionPrompt": "", "seconds": 6}]}
        runtime = FakeRuntime([json.dumps(PROPOSAL), more])
        out = planner.propose(fake_state(runtime), p, self.folder(p), p.plan.brief, 20, 4, 4.0)
        self.assertLessEqual(max(s["seconds"] for s in out["shots"]), 4.0)
        prompt = runtime.calls[0]["prompt"]
        self.assertIn("exactly 5 shots", prompt)  # 20 s of film in shots of 4 s at most
        self.assertIn("No shot is longer than 4 seconds", prompt)
        # Four shots of 4 s are 16 s of 20: one more shot fills it, at the cap.
        self.assertEqual((len(out["shots"]), out["shots"][-1]["title"]), (5, "Close"))
        self.assertEqual((out["shotCap"], out["capReason"], out["filled"]["added"], out["filled"]["short"]), (4.0, "memory", 1, False))
        self.assertIn("each up to 4 seconds", runtime.calls[1]["prompt"])

    def test_a_long_film_asks_for_enough_shots_and_fills_a_short_reply(self):
        """2026-12-15: a 60 s brief came back as 8 shots of 46 s (the planner allowed 8 at most), nothing checked."""
        self.assertEqual(planner.shot_range(60, None, 10.0), (6, 12))
        self.assertEqual(planner.shot_range(60, None, 4.0), (15, 15))
        self.assertEqual(planner.shot_range(30, None, 10.0), (4, 8))
        self.assertEqual(planner.shot_range(None, None, 10.0), (4, 8))
        self.assertEqual(planner.shot_range(60, 4, 10.0), (6, 6))  # a picked count too small to fill is raised
        self.assertEqual(planner.shot_range(600, None, 3.0), (planner.PLAN_MAX_SHOTS, planner.PLAN_MAX_SHOTS))
        p = self.op(self.new(), "set_plan", brief="A one-minute trailer", filmSeconds=60)
        eight = {"shots": [{"title": f"S{n}", "stillPrompt": f"picture {n}", "motionPrompt": "pan", "seconds": 6 if n % 2 else 5}
                           for n in range(8)], "note": "x"}
        more = {"add": [{"after": 8, "title": f"M{n}", "stillPrompt": f"more {n}", "motionPrompt": "", "seconds": 5}
                        for n in range(4)]}
        runtime = FakeRuntime([eight, more])
        out = planner.propose(fake_state(runtime), p, self.folder(p), p.plan.brief, 60, None, None)
        # D0247: shots of 2 to 5 s are asked for, so 60 s is 12 shots.
        self.assertIn("exactly 12 shots", runtime.calls[0]["prompt"])
        self.assertIn("between 2 and 5, or up to 8 when someone speaks", runtime.calls[0]["system_prompt"])
        self.assertEqual(runtime.calls[0]["json_schema"], planner.propose_schema(12, 12))
        # 8 shots cut to 5 s are 40 s of 60: none can get longer, so the writer is asked for 4 more.
        self.assertEqual(len(runtime.calls), 2)
        self.assertEqual(sum(s["seconds"] for s in out["shots"]), 60.0)
        self.assertLessEqual(max(s["seconds"] for s in out["shots"]), 5.0)
        self.assertEqual((out["filled"]["stretched"], out["filled"]["added"], out["filled"]["short"]), (0, 4, False))

    def test_a_short_film_and_a_count_in_the_brief_get_their_shots(self):
        """Run 2 bug 9: "in three shots" came back as 5 shots for 15 s, and plan/propose refused fewer than 4."""
        self.assertEqual(planner.shot_range(10, None, 10.0), (2, 5))
        self.assertEqual(planner.shot_range(5, None, 10.0), (1, 3))
        self.assertEqual(planner.shot_range(15, 3, 10.0), (3, 3))
        asked = planner.shots_asked
        self.assertEqual([asked("Fix the lamp in a storm, in three shots."), asked("A 2-shot film of a swarm"),
                          asked("One take: a single shot of the sea"), asked("Told in 4 short shots")], [3, 2, 1, 4])
        # Some of the shots, no count, or two different counts: none is read.
        self.assertEqual([asked("The first two shots are at night."), asked("A tea advert"),
                          asked("three shots of tea, then two shots of cake")], [None, None, None])
        p = self.op(self.new(), "set_plan", brief="Mara and Theo fix the lamp in a storm, in three shots.", filmSeconds=15)
        runtime = FakeRuntime([PROPOSAL, RuntimeError("down")])
        planner.propose(fake_state(runtime), p, self.folder(p), p.plan.brief, 15, None)
        self.assertIn("exactly 3 shots", runtime.calls[0]["prompt"])
        self.assertEqual(runtime.calls[0]["json_schema"], planner.propose_schema(3, 3))

    def test_the_end_title_the_brief_asks_for_is_kept(self):
        """2026-12-15: "a tense buildup and climax at the end with title ..." gave a film with no end card: the shot
        list bans text in pictures, and nothing else read the brief's cards on the Plan path."""
        brief = ("A 1 minute trailer. The title is “The Last Light”. Music that builds to a climax at the end with "
                 "title “The Last Light”. Only sound effects in the clips, so no background music please.")
        p = self.op(self.new(), "set_plan", brief=brief, filmSeconds=60)
        runtime = FakeRuntime([PROPOSAL, RuntimeError("down")])
        out = planner.propose(fake_state(runtime), p, self.folder(p), brief, None, None)
        self.assertIn("title on its own card after the last shot", runtime.calls[0]["prompt"])
        applied = self.op(p, "apply_plan", mode="append", shots=out["shots"])
        self.assertTrue(applied.export.endCard)
        self.assertFalse(applied.export.titleCard)
        self.assertEqual(applied.export.endText, "The Last Light")  # the project has another name
        plain = self.op(self.op(self.new(), "set_plan", brief="A tea advert"), "apply_plan", mode="append", shots=out["shots"])
        self.assertFalse(plain.export.endCard or plain.export.titleCard)

    def test_propose_cleans_the_reply(self):
        p = self.op(self.new(), "set_plan", brief="A one-minute advert for a tea shop", filmSeconds=60)
        runtime = FakeRuntime(["<think>hmm</think>```json\n" + json.dumps(PROPOSAL) + "\n```", RuntimeError("down")])
        out = planner.propose(fake_state(runtime), p, self.folder(p), p.plan.brief, 60, None)
        self.assertEqual(len(out["shots"]), 4)
        self.assertEqual(out["shots"][2]["seconds"], 5.0)  # 99 clamped to the 5 s a shot is asked for (D0247)
        self.assertEqual(out["model"], "Tiny Chat 1B")
        # 19 s of 60: every shot is lengthened to 5 s; the call for more shots failed, so it says short.
        self.assertEqual([s["seconds"] for s in out["shots"]], [5.0, 5.0, 5.0, 5.0])
        self.assertEqual((out["filled"]["total"], out["filled"]["short"]), (20.0, True))
        call = runtime.calls[0]
        self.assertIn("tea shop", call["prompt"])
        self.assertIn("about 60", call["prompt"])
        self.assertEqual(call["json_schema"], planner.propose_schema(12, 12))
        self.assertIsNone(call["images"])

    def test_pictures_go_to_a_vision_model(self):
        p = self.new()
        p = self.op(p, "add_reference", kind="style", images=[str(two_tone(self.src / "s.png"))])
        runtime = FakeRuntime([PROPOSAL], vision=True)
        out = planner.propose(fake_state(runtime), p, self.folder(p), "tea", None, 4)
        self.assertEqual(len(runtime.calls[0]["images"]), 1)
        self.assertTrue(out["sawPictures"])
        self.assertIn("exactly 4", runtime.calls[0]["prompt"])
        self.assertIn("palette", runtime.calls[0]["prompt"])

    def test_a_picture_that_cannot_be_read_is_named_in_the_log(self):
        p = self.new()
        p = self.op(p, "add_reference", kind="style", images=[str(two_tone(self.src / "s.png"))])
        p = self.op(p, "add_reference", kind="style", images=[str(two_tone(self.src / "t.png"))])
        broken, lost = (self.folder(p) / ref.images[0].path for ref in p.references.styles)
        broken.write_bytes(b"not a picture")
        lost.unlink()
        runtime = FakeRuntime([PROPOSAL], vision=True)
        logged: list[tuple] = []
        state = SimpleNamespace(runtime=runtime, add_log=lambda *args: logged.append(args))
        out = planner.propose(state, p, self.folder(p), "tea", None, 4)
        self.assertFalse(out["sawPictures"])
        warnings = [args[2] for args in logged if args[1] == "warning"]
        self.assertEqual(len(warnings), 1)
        self.assertIn(f"{broken.name}: not a picture the app can read", warnings[0])
        self.assertIn(lost.name, warnings[0])
        self.assertNotIn(str(self.folder(p)), warnings[0])

    def test_no_model_no_brief_bad_reply_and_busy(self):
        p = self.new()
        state = fake_state(SimpleNamespace(loaded_model=None))
        with self.assertRaises(planner.PlanError) as ctx:
            planner.propose(state, p, self.folder(p), "tea", None, None)
        self.assertEqual(ctx.exception.code, "no-model")
        with self.assertRaises(planner.PlanError) as ctx:
            planner.propose(fake_state(FakeRuntime([])), p, self.folder(p), "  ", None, None)
        self.assertEqual(ctx.exception.code, "no-brief")
        with self.assertRaises(planner.PlanError) as ctx:
            planner.propose(fake_state(FakeRuntime(["I cannot do that."])), p, self.folder(p), "tea", None, None)
        self.assertEqual(ctx.exception.code, "bad-reply")
        planner._BUSY.acquire()
        try:
            with self.assertRaises(planner.PlanError) as ctx:
                planner.propose(fake_state(FakeRuntime([PROPOSAL])), p, self.folder(p), "tea", None, None)
            self.assertEqual(ctx.exception.code, "busy")
        finally:
            planner._BUSY.release()

    def test_rework_one_shot(self):
        p = self.new(shots=3)
        runtime = FakeRuntime([{"stillPrompt": "A close-up of the cup, golden hour", "why": "Closer and warmer."}])
        out = planner.rework(fake_state(runtime), p, self.folder(p), p.shots[1], "closer and warmer",
                             [{"role": "user", "text": "earlier ask"}, {"role": "assistant", "text": "earlier answer"}])
        self.assertEqual(out["shot"]["stillPrompt"], "A close-up of the cup, golden hour")
        self.assertEqual(out["shot"]["title"], "shot 1")  # kept from the shot
        self.assertEqual(out["why"], "Closer and warmer.")
        self.assertIn("Rework shot 2", runtime.calls[0]["prompt"])
        self.assertEqual(len(runtime.calls[0]["history"]), 2)

    def test_direct_maps_numbers_to_ids_and_skips_locked(self):
        p = self.new(shots=3)
        p = self.op(p, "lock", shotId=p.shots[2].id)
        reply = {"reply": "Warmer, and a closing shot.",
                 "edits": [{"shot": 1, "stillPrompt": "warmer"}, {"shot": 3, "title": "locked"}, {"shot": 9, "title": "nope"}],
                 "add": [{"after": 2, "title": "Logo", "stillPrompt": "the shop sign"}, {"after": 0, "title": "Open", "stillPrompt": "dawn"}],
                 "remove": [2, 3, 42]}
        out = planner.direct(fake_state(FakeRuntime([reply])), p, self.folder(p), "make it warmer")
        ids = [s.id for s in p.shots]
        self.assertEqual(out["changes"]["edits"], [{"shotId": ids[0], "stillPrompt": "warmer"}])
        self.assertEqual(out["changes"]["remove"], [ids[1]])
        self.assertEqual(out["changes"]["add"][0]["after"], ids[0])  # shot 2 is removed: after the shot before it
        self.assertIsNone(out["changes"]["add"][1]["after"])
        applied = self.op(p, "plan_changes", **out["changes"])
        self.assertEqual([s.title for s in applied.shots], ["Open", "shot 0", "Logo", "shot 2"])


class PlanRouteTests(StoryboardRouteCase):
    def state(self):
        return self.client.app.state.chaosengine

    def test_status_without_a_chat_model_and_propose_says_so(self):
        pid, data = self.create(shots=0)
        with mock.patch.object(self.state().runtime, "loaded_model", None):
            status = self.get(f"/projects/{pid}/plan/status")
            self.assertIsNone(status["chatModel"])
            self.assertEqual(status["style"]["mode"], "none")
            out = self.post(f"/projects/{pid}/plan/propose", {"brief": "tea"}, code=409)
            self.assertEqual(out["detail"]["code"], "no-model")

    def test_propose_apply_and_direct(self):
        pid, data = self.create(shots=0)
        runtime = FakeRuntime([PROPOSAL, {"reply": "Shorter.", "edits": [{"shot": 1, "seconds": 2}]}])
        with mock.patch.object(self.state(), "runtime", runtime):
            out = self.post(f"/projects/{pid}/plan/propose", {"brief": "tea shop advert", "filmSeconds": 20})
            self.assertEqual(len(out["shots"]), 4)
            data = self.op(pid, data["project"]["revision"], "apply_plan", {"mode": "append", "shots": out["shots"]})
            self.assertEqual(len(data["project"]["shots"]), 4)
            told = self.post(f"/projects/{pid}/plan/direct", {"message": "make the first shot shorter"})
            self.assertEqual(told["reply"], "Shorter.")
            self.assertEqual([m["role"] for m in told["project"]["planChat"]], ["user", "assistant"])
            first = told["project"]["shots"][0]["id"]
            self.assertEqual(told["changes"]["edits"], [{"shotId": first, "seconds": 2.0}])
            applied = self.op(pid, told["project"]["revision"], "plan_changes", told["changes"])
            self.assertEqual(applied["project"]["shots"][0]["seconds"], 2.0)

    def test_propose_takes_fewer_than_four_shots(self):
        pid, _ = self.create(shots=0)
        runtime = FakeRuntime([PROPOSAL, RuntimeError("down")])
        with mock.patch.object(self.state(), "runtime", runtime), \
                mock.patch("backend_service.lead.ready.longest_clip", return_value=None):
            self.post(f"/projects/{pid}/plan/propose", {"brief": "a swarm in an apple tree", "filmSeconds": 10, "shots": 2})
        self.assertIn("exactly 2 shots", runtime.calls[0]["prompt"])

    def test_fill_to_the_asked_length(self):
        pid, _ = self.create(shots=0)
        shots = [{"title": f"S{n}", "stillPrompt": f"picture {n}", "motionPrompt": "", "seconds": 10} for n in range(4)]
        more = {"add": [{"after": 4, "title": "End", "stillPrompt": "the end", "motionPrompt": "", "seconds": 12},
                        {"after": 0, "title": "Open", "stillPrompt": "dawn", "motionPrompt": "", "seconds": 9}]
                + [{"after": 4, "title": f"M{n}", "stillPrompt": f"more {n}", "motionPrompt": "", "seconds": 5}
                   for n in range(6)]}
        runtime = FakeRuntime([more])
        with mock.patch.object(self.state(), "runtime", runtime), \
                mock.patch("backend_service.lead.ready.longest_clip", return_value=None):
            out = self.post(f"/projects/{pid}/plan/fill", {"shots": shots, "filmSeconds": 60})
            self.assertEqual([s["title"] for s in out["shots"]][:5], ["Open", "S0", "S1", "S2", "S3"])
            self.assertEqual(out["shots"][-1]["title"], "End")
            self.assertEqual(sum(s["seconds"] for s in out["shots"]), 60.0)  # 12 shots of 5 s (D0247)
            self.assertEqual((out["filled"]["added"], out["filled"]["short"], out["shotCap"]), (8, False, 5.0))
            self.post(f"/projects/{pid}/plan/fill", {"shots": shots}, code=400)  # no length to fill to

    def test_make_the_score_names_the_model_and_puts_it_on_the_music_lane(self):
        from tests.storyboard_fixtures import fake_wav

        pid, data = self.create(shots=2)
        self.op(pid, data["project"]["revision"], "set_plan", {"brief": "A trailer with a big orchestral score.", "filmSeconds": 30})
        wav = fake_wav(self.base / "score.wav")
        asked = {}

        def made(request, body, source="ui"):
            asked.update(body.model_dump(), source=source)
            return {"items": [{"id": "trk1"}], "seconds": 1.0}

        with mock.patch("backend_service.mcp_bridge.models.music_model", lambda state, instrumental=False: None), \
                mock.patch("backend_service.mcp_bridge.models.score_advice", lambda state: {"id": "ace", "name": "ACE Music", "installed": False}), \
                mock.patch("backend_service.keep_going.project_state.no_music_model", return_value="Not installed."):
            info = self.get(f"/projects/{pid}/score")
            self.assertEqual((info["model"], info["needed"]["name"], info["wanted"]), (None, "ACE Music", True))
            out = self.post(f"/projects/{pid}/score", {}, code=409)
            self.assertIn("Get ACE Music", out["detail"]["message"])
        with mock.patch("backend_service.mcp_bridge.models.music_model", lambda state, instrumental=False: {"id": "m1", "name": "Score Maker"}), \
                mock.patch("backend_service.routes.music.generate_music_locked", made), \
                mock.patch("backend_service.music_library.audio_path", lambda track_id: wav):
            info = self.get(f"/projects/{pid}/score")
            self.assertEqual((info["model"]["name"], info["seconds"]), ("Score Maker", 18))  # 2 shots of 4 s + 10 s spare
            out = self.post(f"/projects/{pid}/score", {})
        self.assertEqual((asked["modelId"], asked["instrumental"], asked["seconds"], asked["source"]), ("m1", True, 18, "storyboard"))
        self.assertEqual(asked["caption"], "A trailer with a big orchestral score")
        self.assertEqual([a["kind"] for a in out["project"]["audio"]], ["music"])
        sound = next(s for s in out["guide"]["stages"]["stages"] if s["id"] == "timeline")
        self.assertEqual(sound["status"], "done")

    def test_rework_unknown_shot(self):
        pid, _ = self.create(shots=1)
        self.post(f"/projects/{pid}/plan/rework", {"shotId": "s_missing", "message": "x"}, code=404)


class FontTests(unittest.TestCase):
    def test_reads_families_from_a_folder(self):
        import tempfile

        from backend_service.storyboard import fonts

        found = fonts.font_dirs()
        self.assertTrue(found)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "junk.ttf").write_bytes(b"nope")
            self.assertEqual(fonts.installed_fonts([Path(tmp)]), [])



class TakeStyleSettingTests(unittest.TestCase):
    def test_batch_keeps_the_style_word_on_the_take(self):
        from backend_service.storyboard.batch import _clean_settings

        self.assertEqual(_clean_settings({"style": "words", "model": "x"})["style"], "words")


if __name__ == "__main__":
    unittest.main()
