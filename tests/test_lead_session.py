"""The project lead's rules (D0230), enforced in the backend: one project, the owner's format and models, the
ready check before Start, the notes on a finished film. Whole runs are in ``test_keep_going_integration.py``."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service import lead
from backend_service.keep_going.nudge import TurnOutcome, asks_owner, owner_refusal
from backend_service.lead import ready
from backend_service.lead.guard import LEAD_PROJECT, LeadGuard, project_models
from backend_service.lead.service import card_word
from backend_service.tools.studio import studio_tools
from backend_service.tools.studio_gate import StudioGate
from tests.lead_helpers import make_project

APP = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=None)))
MODELS = {"image": ["org/stills", "org/final"], "video": ["org/clips"]}


def guard(pid="p1"):
    return LeadGuard(pid, lambda kind: MODELS[kind])


class ThreadIdTests(unittest.TestCase):
    def test_the_id_is_the_binding(self):
        self.assertEqual(lead.session_id_for("abc123"), "lead-abc123")
        self.assertEqual(lead.project_id_of("lead-abc123"), "abc123")
        for other in ("abc123", "", None, "lead-", "lead-../x", "archive-lead-abc-1", "Lead-abc"):
            self.assertIsNone(lead.project_id_of(other), other)

    def test_lead_and_archived_threads_are_never_listed(self):
        rows = [{"id": "c1"}, {"id": "lead-p1"}, {"id": "archive-lead-p1-170"}, {"id": "c2"}]
        self.assertEqual([s["id"] for s in lead.visible(rows)], ["c1", "c2"])


class SavedThreadsTests(unittest.TestCase):
    def test_lead_threads_and_every_chat_are_kept_in_order(self):
        from backend_service.helpers.persistence import _load_chat_sessions, _save_chat_sessions

        def thread(sid):
            return {"id": sid, "title": sid, "messages": [{"role": "user", "text": "x"}]}

        chats = [thread(f"c{i}") for i in range(201)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chat-sessions.json"
            _save_chat_sessions([thread("lead-p1"), *chats, thread("lead-p2"), thread("archive-lead-p1-170")], path)
            saved = [s["id"] for s in json.loads(path.read_text(encoding="utf-8"))]
            self.assertEqual(saved, ["lead-p1", *(c["id"] for c in chats), "lead-p2", "archive-lead-p1-170"])
            self.assertEqual([s["id"] for s in _load_chat_sessions(path)], saved)


class GuardTests(unittest.TestCase):
    def test_a_lead_is_not_offered_what_it_may_not_do(self):
        tools = {t.name: t for t in studio_tools(APP, guard=guard())}
        actions = tools["storyboard_project"].parameters_schema()["properties"]["action"]["enum"]
        for dropped in ("create", "list", "import", "undo", "redo"):
            self.assertNotIn(dropped, actions)
        self.assertIn("edit", actions)

    def test_making_or_reading_another_project_is_refused(self):
        g = guard()
        for action in ("create", "import", "list"):
            self.assertIn("You lead one project, id p1", g.check("storyboard_project", {"action": action}).text)
        refusal = g.check("storyboard_shot", {"action": "add", "project_id": "p2", "revision": 1})
        self.assertIn("Project 'p2' is not yours", refusal.text)
        self.assertIsNone(refusal.owner)
        self.assertIn("not yours", g.check("generate_image", {"prompt": "x", "project_id": "p2"}).text)
        self.assertIsNone(g.check("generate_image", {"prompt": "x", "project_id": "p1"}))
        self.assertIsNone(g.check("storyboard_shot", {"action": "add", "project_id": "p1", "revision": 1}))

    def test_undo_is_the_owners(self):
        self.assertIsNotNone(guard().check("storyboard_project", {"action": "undo", "project_id": "p1"}))

    def test_format_and_model_edits_are_refused_for_the_owner(self):
        g = guard()
        cases = [
            {"size": "1080p"}, {"aspect": "9:16"}, {"fps": 30}, {"image_model": "x"}, {"video_model": "x"},
            {"upscale": True}, {"fields": {"defaults": {"width": 640}}}, {"fields": {"defaults": {"videoModel": "x"}}},
            {"fields": {"defaults": {"finalImageModel": "x"}}}, {"fields": {"export": {"upscaleMethod": "quality"}}},
        ]
        for extra in cases:
            refusal = g.check("storyboard_project", {"action": "edit", "project_id": "p1", "revision": 1, **extra})
            self.assertIsNotNone(refusal, extra)
            self.assertEqual(refusal.owner, "format", extra)
            self.assertIn("in one sentence and stop", refusal.text)
        fine = {"action": "edit", "project_id": "p1", "revision": 1, "name": "New name",
                "fields": {"defaults": {"voice": "af_heart"}, "plan": {"logline": "x"}}}
        self.assertIsNone(g.check("storyboard_project", fine))

    def test_a_single_render_gets_the_projects_model_and_no_other(self):
        g = guard()
        self.assertEqual(g.pin("generate_image", {"prompt": "x"})["model"], "org/stills")
        self.assertEqual(g.pin("generate_video", {"prompt": "x"})["model"], "org/clips")
        self.assertEqual(g.pin("speak", {"text": "x"}), {"text": "x"})
        self.assertIsNone(g.check("generate_image", {"prompt": "x", "model": "org/final"}))
        refusal = g.check("generate_video", {"prompt": "x", "model": "org/faster"})
        self.assertEqual(refusal.owner, "model")
        self.assertIn("org/clips", refusal.text)

    def test_an_argument_of_an_unexpected_type_is_refused_not_passed_on(self):
        """A list of pairs reads as a dict further on, so the guard must not look past it."""
        g = guard()
        pairs = [["width", 640]]
        for extra in ({"fields": {"defaults": pairs}}, {"fields": {"export": [["upscale", "2160p"]]}},
                      {"fields": [["defaults", {"width": 640}]]}, {"fields": '{"defaults": {"width": 640}}'},
                      {"fields": {"defaults": "width"}}, {"fields": {"defaults": 5}}):
            with self.subTest(extra=extra):
                args = {"action": "edit", "project_id": "p1", "revision": 1, **extra}
                self.assertIsNotNone(g.check("storyboard_project", args))
        self.assertIsNotNone(g.check("storyboard_project", {"action": ["undo"], "project_id": "p1"}))
        self.assertIsNotNone(g.check("storyboard_shot", {"action": "edit", "project_id": ["p1"]}))
        self.assertIsNotNone(g.check("generate_image", {"prompt": "x", "model": ["org/stills"]}))
        empty = {"action": "edit", "project_id": "p1", "revision": 1, "fields": {"defaults": None, "export": {}}}
        self.assertIsNone(g.check("storyboard_project", empty))

    def test_a_size_sent_as_pairs_never_reaches_the_project(self):
        ran = []
        with mock.patch.dict("backend_service.mcp_bridge.tools.HANDLERS",
                             {"storyboard_project": lambda ctx, args: ran.append(args) or {}}):
            tools = {t.name: t for t in studio_tools(APP, guard=guard())}
            out = tools["storyboard_project"].execute_structured(action="edit", project_id="p1", revision=1,
                                                                 fields={"defaults": [["width", 640]]})
        self.assertEqual(ran, [])
        self.assertIn("defaults", out.text)

    def test_no_other_model_when_the_projects_own_is_not_installed(self):
        g = LeadGuard("p1", lambda kind: [])
        for name in ("generate_image", "generate_video"):
            for args in ({"prompt": "x", "model": "org/other"}, {"prompt": "x"}):
                with self.subTest(name=name, args=args):
                    refusal = g.check(name, g.pin(name, args))
                    self.assertEqual(refusal.owner, "model")
                    self.assertIn("not installed", refusal.text)
                    self.assertIn("Ask the owner", refusal.text)
        self.assertIsNone(g.check("make_music", {"caption": "x"}))

    def test_the_final_model_does_not_stand_in_for_a_missing_stills_model(self):
        project = SimpleNamespace(defaults=SimpleNamespace(imageModel="gone/stills", videoModel=None))
        store = SimpleNamespace(load=lambda pid: project)
        with mock.patch("backend_service.routes.storyboard.get_store", return_value=store), \
                mock.patch("backend_service.routes.storyboard._final_model", return_value="org/final"), \
                mock.patch("backend_service.routes.storyboard._project_variant",
                           side_effect=lambda r, kind, m: ({"id": m}, None) if m == "org/final" else (None, "no")):
            self.assertEqual(project_models(APP, "p1")("image"), [])

    def test_the_tool_refuses_before_it_runs_and_marks_the_owners_decision(self):
        ran = []
        with mock.patch.dict("backend_service.mcp_bridge.tools.HANDLERS",
                             {"storyboard_project": lambda ctx, args: ran.append(args) or {}}):
            tools = {t.name: t for t in studio_tools(APP, guard=guard())}
            out = tools["storyboard_project"].execute_structured(action="edit", project_id="p1", revision=1, fps=30)
        self.assertEqual(ran, [])
        self.assertEqual(out.data["ownerOnly"], "format")
        self.assertTrue(out.text.startswith("Error:"))

    def test_a_refused_call_never_reaches_a_plan_card(self):
        events = []
        gate = StudioGate("lead-p1", guard=guard())
        calls = [{"id": "c1", "function": {"name": "generate_video", "arguments": '{"prompt": "x", "model": "org/other"}'}}]
        review = gate.review(calls)
        try:
            while True:
                events.append(next(review))
        except StopIteration as stop:
            answers = stop.value
        self.assertFalse([e for e in events if "studioPlan" in e])
        self.assertEqual(answers["c1"].data["ownerOnly"], "model")

    def test_the_card_is_priced_for_the_lead_that_asks(self):
        # A draft's price depends on it: the lead's own model, not the fastest installed one.
        seen = []

        def price(call, state, tier=None):
            seen.append(LEAD_PROJECT.get())
            return {"callId": call["id"], "kind": "image"}

        calls = [{"id": "c1", "function": {"name": "generate_image", "arguments": '{"prompt": "x"}'}}]
        for rules, project in ((guard(), "p1"), (None, None)):
            gate = StudioGate("lead-p1", guard=rules, is_cancelled=lambda: True)
            with mock.patch("backend_service.tools.studio_gate.plan_item", price), \
                    mock.patch("backend_service.tools.studio.ready_answer", return_value=None):
                list(gate.review(calls))
            self.assertEqual(seen.pop(), project)
        self.assertIsNone(LEAD_PROJECT.get())

    def test_the_handler_knows_which_lead_is_calling(self):
        seen = []
        with mock.patch.dict("backend_service.mcp_bridge.tools.HANDLERS",
                             {"generate_image": lambda ctx, args: seen.append((LEAD_PROJECT.get(), args["model"])) or {"jobId": "job-1"}}), \
                mock.patch("backend_service.tools.studio.ready_answer", return_value=None):
            tools = {t.name: t for t in studio_tools(APP, guard=guard())}
            out = tools["generate_image"].execute_structured(prompt="a rose")
        self.assertEqual(seen, [("p1", "org/stills")], out.text)
        self.assertIsNone(LEAD_PROJECT.get())


class OutcomeTests(unittest.TestCase):
    def outcome(self, text="", calls=None, **over):
        return TurnOutcome("lead-p1", assistant={"text": text, "toolCalls": calls or []}, **over)

    def test_a_question_at_the_end_is_for_the_owner(self):
        self.assertEqual(asks_owner(self.outcome("I made the board. Should the title be blue or red?")),
                         "Should the title be blue or red?")
        self.assertIsNone(asks_owner(self.outcome("Is it done? Yes. I made the board.")))
        self.assertIsNone(asks_owner(self.outcome("")))

    def test_a_refusal_the_lead_stopped_on_is_the_owners_decision(self):
        refused = {"name": "storyboard_project", "result": "Error: no", "data": {"error": "no", "ownerOnly": "format"}}
        fine = {"name": "storyboard_project", "result": "{}", "data": {"ok": True}}
        self.assertEqual(owner_refusal(self.outcome("stopped", [fine, refused]))[0], "format")
        self.assertIsNone(owner_refusal(self.outcome("went on", [refused, fine])))
        self.assertIsNone(owner_refusal(self.outcome("fine", [fine])))


class CardWordTests(unittest.TestCase):
    def word(self, **over):
        return card_word({"state": "stopped", "stopCode": None, "pendingPlans": 0, **over})

    def test_words(self):
        self.assertIsNone(card_word(None))
        self.assertEqual(self.word(state="running"), "working")
        self.assertEqual(self.word(state="waiting"), "working")
        self.assertEqual(self.word(state="running", pendingPlans=1), "needsYou")
        self.assertEqual(self.word(stopCode="asked_owner"), "needsYou")
        self.assertEqual(self.word(stopCode="needs_owner"), "needsYou")
        self.assertEqual(self.word(stopCode="user_stopped"), "paused")
        self.assertEqual(self.word(stopCode="app_restart"), "paused")
        self.assertIsNone(self.word(stopCode="complete"))


class ReadyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": self.tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.project = make_project("Film")
        self.variants = {
            "image": {"id": "org/stills", "name": "Stills"},
            "video": {"id": "org/clips", "name": "Clips"},
        }
        self.slots = 2
        self.clip_use = "start"
        self.need = 10.0
        self.music = {"id": "m", "name": "Songs"}
        patches = [
            mock.patch("backend_service.routes.storyboard._project_variant",
                       lambda request, kind, model: (self.variants.get(kind), None)),
            mock.patch("backend_service.routes.storyboard._final_model", lambda request, project: None),
            mock.patch("backend_service.storyboard.style.picture_slots", lambda variant: self.slots),
            mock.patch("backend_service.helpers.media_input.picture_input",
                       lambda variant, kind: {"use": self.clip_use if kind == "video" else "look", "count": 1}),
            mock.patch("backend_service.helpers.render_need.video_render_size", lambda v, w, h, f: (w, h, f)),
            mock.patch("backend_service.helpers.render_need.video_need_gb",
                       lambda v, w, h, f, from_picture: self.need * (w * h) / (1280 * 720)),
            mock.patch("backend_service.lead.ready.room_gb", lambda state: 24.0),
            mock.patch("backend_service.lead.ready.film_memory_gb", lambda hardware=None: 24.0),
            mock.patch("backend_service.mcp_bridge.models.music_model", lambda state, instrumental=False: self.music),
            mock.patch("backend_service.mcp_bridge.models.score_advice", lambda state: {"id": "best-score"}),
            mock.patch("backend_service.mcp_bridge.models.installed_models",
                       lambda state, kind: [{"id": "org/looks", "name": "Looks"}]),
            mock.patch("backend_service.mcp_bridge.models.waiting_model", lambda state, kind, model=None: None),
            mock.patch("backend_service.mcp_bridge.models.too_large_model", lambda state, kind, model: None),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def check(self):
        return ready.check(APP, self.project)

    def line(self, out, line_id):
        return next(row for row in out["lines"] if row["id"] == line_id)

    def test_all_clear(self):
        out = self.check()
        self.assertTrue(out["canStart"])
        self.assertEqual([row["level"] for row in out["lines"]], ["ok", "ok", "ok"])
        self.assertEqual(self.line(out, "pictures")["code"], "keeps-look")
        self.assertEqual(out["resolutions"]["720p"]["level"], "safe")
        self.assertEqual(out["resolutions"]["1080p"]["level"], "tight")  # 22.5 of 24 GB
        self.assertEqual(out["resolutions"]["2160p"]["level"], "wontfit")

    def test_new_project_says_the_same_about_each_size_as_the_film_does(self):
        """SF-07: the dialog called a size "Fits" that Overview called "Will not fit" after Create."""
        d = self.project.defaults
        sizes = ready.new_film_sizes(APP, d.exportPreset, d.fps, d.videoModel)
        self.assertEqual(sizes["resolutions"], self.check()["resolutions"])
        self.assertEqual((sizes["model"], sizes["modelId"]), tuple(self.line(self.check(), "clips")[k] for k in ("model", "modelId")))
        tall = ready.new_film_sizes(APP, "9:16", 24, None)
        self.assertEqual(tall["resolutions"], sizes["resolutions"])  # the same pixels, on their side

    def test_the_shot_list_is_told_the_longest_shot_that_fits(self):
        """A 4 s clip can fit a size where 5 s does not: the shot list must not hold a shot the render then refuses."""
        with mock.patch("backend_service.helpers.render_need.video_need_gb",
                        lambda v, w, h, f, from_picture: self.need * f / 24):
            self.need = 2.0  # GB per second of film, 24 GB to spare
            self.assertIsNone(ready.longest_clip(APP, self.project))
            self.need = 5.5
            self.assertEqual(ready.longest_clip(APP, self.project), 4.0)
            self.need = 50.0  # nothing fits: the ready check stops the film, not the shot list
            self.assertIsNone(ready.longest_clip(APP, self.project))

    def test_a_clips_model_that_works_from_words_only_is_a_note_never_a_stop(self):
        self.clip_use = "none"
        out = self.check()
        clips = self.line(out, "clips")
        self.assertEqual((clips["level"], clips["code"], clips["wordsOnly"]), ("warn", "safe", True))
        self.assertTrue(out["canStart"])
        self.need = 100.0  # a size that does not fit is still the stop
        self.assertEqual(self.line(self.check(), "clips")["level"], "stop")

    def test_a_film_is_recommended_the_look_model_and_a_score_cast_or_not(self):
        asked = []

        def recommended(state, kind, job):
            asked.append((kind, job))
            return {"id": f"best-{job}"}

        with mock.patch("backend_service.lead.ready.recommended", recommended):
            out = self.check()
        self.assertEqual(asked, [("image", "pictures-look"), ("video", "clip-from-picture")])
        self.assertEqual(self.line(out, "pictures")["recommended"], {"id": "best-pictures-look"})
        self.assertEqual((self.line(out, "music")["modelId"], self.line(out, "music")["recommended"]["id"]), ("m", "best-score"))

    def test_says_when_the_chat_model_steps_aside_for_a_clip(self):
        """The screen suggests "Keep going by itself" only when each render unloads the chat model."""
        class Swap:
            free, chat, card, gate = 12.0, 14.0, 24.0, False

            def __init__(self, state):
                pass

            def free_gb(self):
                return self.free

            def chat_gb(self):
                return self.chat

            def card_gb(self):
                return self.card

            def gate_makes_room(self):
                return self.gate

        with mock.patch("backend_service.keep_going.gpu_swap.AppSwap", Swap):
            self.assertIs(self.check()["stepsAside"], False)  # 10 GB beside the chat model
            self.need = 16
            self.assertIs(self.check()["stepsAside"], True)  # only with the chat model out
            Swap.free = 2.0
            self.assertIs(self.check()["stepsAside"], True)  # the same with a picture model still on the card
            Swap.card = 15.9
            self.assertIs(self.check()["stepsAside"], False)  # too big for the whole card
            Swap.free, Swap.card = 12.0, 24.0
            Swap.gate = True  # no card of its own: the render's gate answers, with its own margin
            for verdict, aside in (("fits", False), ("chat-unloads", True), ("short", False), ("unknown", None)):
                with mock.patch("backend_service.helpers.chat_room.verdict", return_value=verdict):
                    self.assertIs(self.check()["stepsAside"], aside, verdict)
            Swap.gate = False
            Swap.chat = None
            self.assertIsNone(self.check()["stepsAside"])  # no chat model loaded: nothing to suggest
            Swap.chat, Swap.free = 14.0, None
            self.assertIsNone(self.check()["stepsAside"])
        self.need = 10
        self.variants = {"image": self.variants["image"]}
        self.assertIsNone(self.check()["stepsAside"])  # no clips model

    def test_a_pictures_model_that_ignores_cast_pictures_is_said_before_start(self):
        self.slots = 0
        out = self.check()
        row = self.line(out, "pictures")
        self.assertEqual((row["level"], row["code"]), ("warn", "words-only"))
        self.assertTrue(out["canStart"])
        self.assertEqual(out["lookModels"], [])  # the patched picker says no installed model keeps the look
        self.slots = 2

    def test_no_models_stops(self):
        self.variants = {}
        self.music = None
        out = self.check()
        self.assertFalse(out["canStart"])
        self.assertEqual({row["id"]: row["level"] for row in out["lines"]},
                         {"pictures": "stop", "clips": "stop", "music": "warn"})

    def test_a_size_that_does_not_fit_stops_and_names_one_that_does(self):
        self.need = 30.0
        out = self.check()
        row = self.line(out, "clips")
        self.assertEqual((row["level"], row["code"]), ("stop", "wontfit"))
        self.assertEqual(row["fitsAt"], "480p")
        self.assertFalse(out["canStart"])

    def test_start_names_the_models_so_none_stays_automatic(self):
        self.assertEqual(ready.pin_models(APP, self.project),
                         {"imageModel": "org/stills", "finalImageModel": "org/stills", "videoModel": "org/clips"})

    def test_notes_say_what_fell_short(self):
        from backend_service.storyboard.models import BatchRecord, BatchResult, Shot, Take

        # Run 2, film B: a picture made before the cast picture existed is not blamed on the pictures model.
        cast_notes = {1: "No pictures of Ada yet, so they went in as words only.",
                      4: "The still model takes no reference pictures, so Ada went in as words only."}
        shots = [Shot(id=f"s{n}", order=n, takes=[Take(id=f"t{n}", settings={"castNote": cast_notes[n]} if n in cast_notes else {})],
                      activeTake=f"t{n}") for n in (1, 2, 3, 4)]
        results = [BatchResult(shotId="s2", kind="clip", state="failed"), BatchResult(shotId="s2", kind="clip", state="done"),
                   BatchResult(shotId="s3", kind="clip", state="failed")]
        project = self.project.model_copy(update={"shots": shots, "batches": [BatchRecord(id="b1", what="clip", results=results)]})
        notes = ready.notes(project)
        self.assertIn({"code": "cast-words", "shots": 1, "why": "not-made"}, notes)
        self.assertIn({"code": "cast-words", "shots": 1, "why": "model"}, notes)
        self.assertIn({"code": "tries", "shot": 2, "tries": 2}, notes)
        self.assertIn({"code": "failed", "shots": [3]}, notes)
        with mock.patch("backend_service.keep_going.project_state.no_music_model", return_value=None):
            self.assertEqual(ready.notes(self.project), [])
        with mock.patch("backend_service.keep_going.project_state.no_music_model", return_value="No pack."):
            self.assertEqual(ready.notes(self.project), [{"code": "no-music"}])


class MusicModelTests(unittest.TestCase):
    """The model ``make_music`` uses when none is named, the plan card's and the start check's: one that can run."""

    def pick(self, ready_ids, instrumental=True):
        from backend_service.mcp_bridge import models

        def row(model, makes=("songs", "instrumental"), task="txt2music"):
            return {"id": model, "name": model, "makes": list(makes), "taskSupport": [task], "availableLocally": True,
                    "missingRequires": [], "fit": {"status": "fits"}}

        rows = [row("ACE-Step/Ace-Step1.5"), row("ACE-Music/ACE-Music-V1-Flash"),
                row("stabilityai/stable-audio-3-medium", ("instrumental",), "txt2sound")]
        with mock.patch.object(models, "_families", return_value=[{"variants": rows}]), \
                mock.patch("backend_service.music_runtime.readiness_error",
                           lambda v: None if v["id"] in ready_ids else "The music pack is not installed."):
            return (models.music_model(None, instrumental) or {}).get("id"), models.score_advice(None)["id"]

    def test_the_best_one_that_can_run_now(self):
        both = {"ACE-Step/Ace-Step1.5", "ACE-Music/ACE-Music-V1-Flash"}
        self.assertEqual(self.pick(both)[0], "ACE-Music/ACE-Music-V1-Flash")
        self.assertEqual(self.pick({"ACE-Step/Ace-Step1.5"}, instrumental=False)[0], "ACE-Step/Ace-Step1.5")

    def test_weights_without_their_pack_are_not_a_model(self):
        self.assertIsNone(self.pick(set())[0])

    def test_a_score_is_never_recommended_from_the_sounds_lane(self):
        """The best instrumental model is made for another tool: the lead could not use it for the film's music."""
        picked, advised = self.pick({"stabilityai/stable-audio-3-medium"})
        self.assertIsNone(picked)
        self.assertEqual(advised, "ACE-Music/ACE-Music-V1-Flash")


class DraftModelTests(unittest.TestCase):
    def test_a_leads_drafts_keep_the_projects_model(self):
        from backend_service.routes import storyboard

        project = SimpleNamespace(id="p1", defaults=SimpleNamespace(imageModel="org/fast"))
        own = {"id": "org/stills"}
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=object())))
        fast = mock.patch("backend_service.mcp_bridge.models.default_model", return_value={"id": "org/fast"})
        with fast as picker:
            token = LEAD_PROJECT.set("p1")
            try:
                self.assertEqual(storyboard._draft_variant(request, project, own), own)
            finally:
                LEAD_PROJECT.reset(token)
            self.assertFalse(picker.called)  # the lead: the faster model is not even looked for
            token = LEAD_PROJECT.set("p1")
            try:  # the project's own model is not installed: the batch says so, it does not take another
                self.assertIsNone(storyboard._draft_variant(request, project, None))
            finally:
                LEAD_PROJECT.reset(token)
            storyboard._draft_variant(request, project, own)
            self.assertTrue(picker.called)  # the owner's own batch may still take it


if __name__ == "__main__":
    unittest.main()
