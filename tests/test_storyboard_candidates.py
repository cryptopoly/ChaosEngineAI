"""Candidate pictures for the Style and Cast steps (WP2) and the writer's help there (WP3).

No model runs: the picture maker and the chat model are stand-ins. Checked: the job queues in the project's line
and holds the heavy slot under its own id, every picture gets its own seed and lands under ``media/refs/<refId>/``
as a candidate that is not undoable, a character is made with the picked style picture (recorded on the job and on
each candidate), cancel, the price, a picture of your own, suggested characters in one Undo, the writer's prompts,
and a shot still that ticks a character gets the picked character picture, with the style as words (B1571).
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

import backend_service.app  # noqa: F401  (loads the routes package, so routes.images can be patched)
from backend_service.storyboard import automatic, batch_turn, candidate_make, candidates, planner_cast
from backend_service.storyboard.candidates import CandidateRequest
from backend_service.storyboard.models import RunAnyway
from backend_service.storyboard.ops import OpError
from backend_service.storyboard.planner import PlanError
from tests.storyboard_fixtures import StoreCase, on_computer, png
from tests.test_storyboard_plan import MFLUX, SDCPP, FakeRuntime, fake_state

H = {"Authorization": "Bearer app-token"}


class FakeMaker:
    """Makes a small PNG per call; can hold each call until released (cancel and queue tests)."""

    def __init__(self, src: Path, hold: threading.Event | None = None) -> None:
        self.src, self.hold, self.calls = src, hold, []
        self.started = threading.Event()

    def __call__(self, prompt, refs, seed, width, height):
        self.calls.append({"prompt": prompt, "refs": refs, "seed": seed, "size": (width, height)})
        self.started.set()
        if self.hold is not None and not self.hold.wait(5):
            raise RuntimeError("held too long")
        return str(png(self.src / f"made-{len(self.calls)}-{seed}.png", (len(self.calls) * 40 % 255, 20, 20))), {
            "model": "FLUX 3 Klein", "seed": seed}


class CandidateCase(StoreCase):
    def setUp(self):
        super().setUp()
        patches = [
            mock.patch("backend_service.storyboard.store.default_store", return_value=self.store),
            mock.patch.object(candidate_make, "variant_for", side_effect=lambda request, model: dict(self.variant)),
            mock.patch("backend_service.image_runtime.mflux_engine.reference_image_limit", side_effect=lambda repo: self.limit),
            mock.patch("backend_service.helpers.time_estimate.variant_seconds", return_value=15.0),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.variant, self.limit = dict(MFLUX), 4

    def styled(self, picked=True):
        p = self.new(shots=1)
        p = self.op(p, "add_reference", kind="style", description="carved wood puppets, amber light")
        style = p.references.styles[0].id
        if picked:
            p, cid = self.made(p, style)
            p = self.op(p, "pick_candidate", refId=style, candidateId=cid)
        p = self.op(p, "add_reference", kind="character", name="Elara", description="a young elf, green eyes")
        return p, style, p.references.characters[0].id

    def made(self, p, ref_id, count=1, maker=None):
        """Run a job to its end; returns (the project, the first candidate id made)."""
        job = candidates.check(p, CandidateRequest(refId=ref_id, count=count))
        job = candidates.get(candidates.start(SimpleNamespace(), job, maker or FakeMaker(self.src)).id)
        self.assertTrue(candidates.wait(job.id))
        self.assertEqual(job.state, "done", job.error)
        return self.store.load(p.id), job.made[0]

    def run_job(self, p, ref_id, count=4, maker=None, **body):
        maker = maker or FakeMaker(self.src)
        job = candidates.check(p, CandidateRequest(refId=ref_id, count=count, **body))
        queued = candidates.start(SimpleNamespace(), job, maker)
        self.assertEqual(queued.state, "queued")
        return candidates.get(queued.id), maker  # the live job


class JobTests(CandidateCase):
    def test_style_pictures_each_with_its_own_seed_under_media_refs_and_not_undoable(self):
        p, style, _ = self.styled(picked=False)
        job, maker = self.run_job(p, style, count=4)
        self.assertTrue(candidates.wait(job.id))
        self.assertEqual((job.state, len(job.made), job.references), ("done", 4, []))
        self.assertEqual((job.width, job.height), (1024, 576))  # the film's shape, 1024 on the long side
        self.assertIn("carved wood puppets, amber light", maker.calls[0]["prompt"])
        self.assertIn(candidate_make.STYLE_TAIL, maker.calls[0]["prompt"])
        p = self.store.load(p.id)
        ref = p.reference(style)
        self.assertEqual([c.id for c in ref.candidates], job.made)
        seeds = [c.seed for c in ref.candidates]
        self.assertEqual(len(set(seeds)), 4)
        self.assertEqual(seeds, [call["seed"] for call in maker.calls])
        for c in ref.candidates:
            self.assertTrue(c.path.startswith(f"media/refs/{style}/{c.id}"))
            self.assertTrue((self.folder(p) / c.path).is_file())
            self.assertEqual((c.model, c.references), ("FLUX 3 Klein", []))
            self.assertIsNotNone(c.hash)
            self.assertGreaterEqual(c.seconds, 0)
        self.assertEqual(ref.prompt, "carved wood puppets, amber light")
        self.assertEqual(ref.picked, None)
        # Undo takes back the last real edit (the character), never a candidate.
        undone = self.store.undo(p.id, p.revision)
        self.assertEqual(len(undone.reference(style).candidates), 4)
        self.assertEqual(undone.references.characters, [])

    def test_more_pictures_get_new_seeds(self):
        p, style, _ = self.styled(picked=False)
        p, _ = self.made(p, style, count=3)
        p, _ = self.made(p, style, count=3)
        seeds = [c.seed for c in p.reference(style).candidates]
        self.assertEqual(len(seeds), 6)
        self.assertEqual(len(set(seeds)), 6)

    def test_a_character_is_made_with_the_picked_style_picture(self):
        p, style, elara = self.styled()
        style_path = p.reference(style).images[0].path
        job, maker = self.run_job(p, elara, count=2)
        self.assertTrue(candidates.wait(job.id))
        self.assertEqual((job.state, job.references, job.note), ("done", [style_path], None))
        self.assertEqual((job.width, job.height), (640, 1152))
        self.assertEqual([call["refs"] for call in maker.calls], [[style_path], [style_path]])
        prompt = maker.calls[0]["prompt"]
        for words in ("Elara: a young elf, green eyes", candidate_make.FOLLOW_PICTURE, "carved wood puppets"):
            self.assertIn(words, prompt)
        p = self.store.load(p.id)
        self.assertEqual([c.references for c in p.reference(elara).candidates], [[style_path], [style_path]])

    def test_a_model_without_reference_pictures_gets_the_style_as_words_and_says_so(self):
        p, style, elara = self.styled()
        self.variant, self.limit = dict(SDCPP), 0
        job, maker = self.run_job(p, elara, count=1)
        self.assertTrue(candidates.wait(job.id))
        self.assertEqual(job.references, [])
        self.assertIn("as words only", job.note)
        self.assertEqual(job.noteSay, {"key": "styleInWords", "model": SDCPP["name"]})
        self.assertEqual(maker.calls[0]["refs"], [])
        self.assertIn("carved wood puppets", maker.calls[0]["prompt"])
        self.assertNotIn(candidate_make.FOLLOW_PICTURE, maker.calls[0]["prompt"])

    def test_the_film_model_is_used_and_automatic_picks_a_look_model(self):
        p, style, _ = self.styled(picked=False)
        state = SimpleNamespace()
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=state)))
        with mock.patch("backend_service.mcp_bridge.models.film_model", return_value={"id": "klein"}) as film:
            self.assertEqual(candidate_make.model_id(request, p, None), "klein")
            film.assert_called_once_with(state, "image", cast=True)
        self.assertEqual(candidate_make.model_id(request, p, "asked"), "asked")
        own = p.model_copy(update={"defaults": p.defaults.model_copy(update={"imageModel": "own"})})
        self.assertEqual(candidate_make.model_id(request, own, None), "own")

    def test_cancel_keeps_what_was_made_and_stops_the_rest(self):
        p, style, _ = self.styled(picked=False)
        hold = threading.Event()
        job, maker = self.run_job(p, style, count=4, maker=FakeMaker(self.src, hold))
        self.assertTrue(maker.started.wait(5))
        with mock.patch("backend_service.helpers.job_queue.HEAVY_JOBS.cancel_batch") as cancel_batch:
            candidates.cancel(job.id, lambda kind: True)
            cancel_batch.assert_called_once()
            self.assertEqual(cancel_batch.call_args.args[0], job.id)
        hold.set()
        self.assertTrue(candidates.wait(job.id))
        self.assertEqual(job.state, "cancelled")
        self.assertEqual(len(job.made), 1)  # the picture in progress lands; no new one starts
        self.assertEqual(len(self.store.load(p.id).reference(style).candidates), 1)

    def test_a_failure_is_recorded_without_folder_names(self):
        p, style, _ = self.styled(picked=False)

        def broken(*args):
            raise RuntimeError("out of memory in /Users/me/models/flux")

        job, _ = self.run_job(p, style, count=2, maker=broken)
        self.assertTrue(candidates.wait(job.id))
        self.assertEqual(job.state, "failed")
        self.assertNotIn("/Users/me", job.error)
        self.assertIsNone(job.errorSay)

    def test_a_refusal_for_lack_of_memory_keeps_its_figures_for_the_apps_languages(self):
        from fastapi import HTTPException

        p, style, _ = self.styled(picked=False)
        say = {"key": "modelFree", "name": "FLUX.1 Dev", "need": 24.0, "free": 9.5}

        def refused(*args):
            raise HTTPException(status_code=503, detail={"message": "FLUX.1 Dev needs about 24 GB.", "say": say})

        job, _ = self.run_job(p, style, count=2, maker=refused)
        self.assertTrue(candidates.wait(job.id))
        self.assertEqual((job.state, job.error, job.errorSay), ("failed", "FLUX.1 Dev needs about 24 GB.", say))

    def test_it_waits_for_the_project_batch_in_its_line(self):
        p, style, _ = self.styled(picked=False)
        stopped = threading.Event()
        threading.Thread(target=batch_turn.join, args=(p.id, "b_other", stopped.is_set), daemon=True).start()
        time.sleep(0.05)
        job, maker = self.run_job(p, style, count=1)
        time.sleep(0.4)
        self.assertEqual((job.state, maker.calls), ("queued", []))
        batch_turn.part(p.id, "b_other")
        self.assertTrue(candidates.wait(job.id))
        self.assertEqual(job.state, "done")

    def test_cancel_while_waiting_in_the_line(self):
        p, style, _ = self.styled(picked=False)
        threading.Thread(target=batch_turn.join, args=(p.id, "b_wait", lambda: False), daemon=True).start()
        time.sleep(0.05)
        job, maker = self.run_job(p, style, count=2)
        candidates.cancel(job.id)
        self.assertTrue(candidates.wait(job.id))
        self.assertEqual((job.state, maker.calls), ("cancelled", []))
        batch_turn.part(p.id, "b_wait")

    def test_the_price_reads_this_projects_times_first(self):
        p, style, elara = self.styled(picked=False)
        price = candidates.price(SimpleNamespace(), p, style, 4)
        self.assertEqual(price["estimate"], {"seconds": 60.0, "perPicture": 15.0, "basis": "estimated"})
        p, _ = self.made(p, style, count=2)
        for c in p.reference(style).candidates:
            c.seconds = 20.0
        price = candidates.price(SimpleNamespace(), p, elara, 4)
        self.assertEqual(price["estimate"], {"seconds": 80.0, "perPicture": 20.0, "basis": "measured"})
        with self.assertRaises(ValueError):
            candidates.price(SimpleNamespace(), p, "r_nope", 4)

    def test_a_candidate_keeps_the_makers_time_without_the_load(self):
        p, style, _ = self.styled(picked=False)
        maker = FakeMaker(self.src)
        timed = lambda *args: (*maker(*args)[:1], {"model": "FLUX 3 Klein", "seed": args[2], "seconds": 12.5})  # noqa: E731
        p, _ = self.made(p, style, maker=timed)
        self.assertEqual(p.reference(style).candidates[0].seconds, 12.5)

    def test_the_price_counts_the_reference_pictures(self):
        """A cast picture made with the style picture takes about twice one made without (2026-12-15 run)."""
        p, style, elara = self.styled()  # the style picture is picked: Elara is made with it
        p, _ = self.made(p, elara)
        made_style, made_elara = p.reference(style).candidates[0], p.reference(elara).candidates[0]
        self.assertEqual(len(made_elara.references), 1)
        made_style.seconds = made_elara.seconds = None  # no time yet: the catalogue's 15 s, twice with one reference
        self.assertEqual(candidates.price(SimpleNamespace(), p, elara, 2)["estimate"],
                         {"seconds": 60.0, "perPicture": 30.0, "basis": "estimated"})
        made_style.seconds = 20.0  # made with no reference picture
        self.assertEqual(candidates.price(SimpleNamespace(), p, elara, 2)["estimate"],
                         {"seconds": 80.0, "perPicture": 40.0, "basis": "measured"})
        made_elara.seconds = 60.0  # with one: 30 s a picture without; the median of 20 and 30 is 25
        self.assertEqual(candidates.price(SimpleNamespace(), p, style, 1)["estimate"]["perPicture"], 25.0)


class TimeWithoutACardTests(StoreCase):
    def test_no_time_until_a_picture_was_made_here_and_then_scaled_by_the_rows_curve(self):
        """Every catalogue time was taken on a card or a Mac: it says how much longer a larger picture takes, not how long."""
        from backend_service.storyboard.models import Candidate

        on_computer(self, platform="linux", arch="x86_64", totalMemoryGb=64)
        row = {"id": "img", "name": "Img One", "estimatedGenerationSeconds": 5.0,
               "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 8}}
        p = self.op(self.new(), "add_reference", kind="character", name="Mara")
        self.assertIsNone(candidates.estimate(p, row, 4, 1024, 1024))
        p.references.characters[0].candidates.append(Candidate(id="c1", path="media/refs/x/c1.png", model="Img One", seconds=300.0))
        same = candidates.estimate(p, row, 1, *candidate_make.size(p, "character"))
        larger = candidates.estimate(p, row, 1, 2048, 2048)
        self.assertEqual((same["seconds"], same["basis"]), (300.0, "measured"))
        self.assertGreater(larger["seconds"], 600.0)


class RealMakerTests(StoreCase):
    def test_the_image_request_gets_the_reference_pictures_and_the_jobs_slot(self):
        p = self.new()
        rel = "media/refs/r_x/c_1.png"
        png(self.folder(p) / rel)
        sent = {}

        def fake_generate(request, body):
            sent["body"] = body
            return {"artifacts": [{"imagePath": str(png(self.src / "out.png")), "modelName": "FLUX 3 Klein", "seed": 77,
                                   "timings": {"loadSeconds": 30.0, "totalSeconds": 50.0}}]}

        with mock.patch("backend_service.mcp_bridge.tools._recommended", return_value={"steps": 4}), \
                mock.patch("backend_service.helpers.job_queue.HEAVY_JOBS.slot", return_value=nullcontext()) as slot, \
                mock.patch("backend_service.routes.images._generate_image_locked", side_effect=fake_generate):
            make = candidate_make.real_maker(SimpleNamespace(), p, "cj_1", "Film: Elara pictures", MFLUX, self.folder(p))
            path, info = make("an elf", [rel], 77, 768, 1024)
        body = sent["body"]
        self.assertEqual(body.referenceImagePaths, [str((self.folder(p) / rel).resolve())])
        self.assertEqual((body.seed, body.width, body.height, body.steps, body.modelId), (77, 768, 1024, 4, "flux3"))
        slot.assert_called_once_with("image", "storyboard", "Film: Elara pictures", batch="cj_1")
        self.assertEqual((info["model"], info["seed"], info["seconds"]), ("FLUX 3 Klein", 77, 20.0))  # no load
        self.assertTrue(Path(path).is_file())
        self.assertFalse(body.runAnyway)
        yes = RunAnyway(kind="image", model="flux3", width=768, height=1024)
        for size, model, wanted in (((768, 1024), "flux3", True), ((1024, 1024), "flux3", False), ((768, 1024), "other", False)):
            with mock.patch("backend_service.mcp_bridge.tools._recommended", return_value={}), \
                    mock.patch("backend_service.helpers.job_queue.HEAVY_JOBS.slot", return_value=nullcontext()), \
                    mock.patch("backend_service.routes.images._generate_image_locked", side_effect=fake_generate):
                candidate_make.real_maker(SimpleNamespace(), p, "cj_1", "L", {**MFLUX, "id": model}, self.folder(p), yes)(
                    "an elf", [], 1, *size)
            self.assertIs(sent["body"].runAnyway, wanted, (size, model))


class ShotStillTests(CandidateCase):
    def test_a_shot_with_the_character_gets_the_picked_character_picture_and_the_style_as_words(self):
        from backend_service.storyboard import generators

        p, _style, elara = self.styled()
        p, cid = self.made(p, elara)
        p = self.op(p, "pick_candidate", refId=elara, candidateId=cid)
        p = self.op(p, "set_shot_cast", shotId=p.shots[0].id, characters=[elara])
        sent = {}

        def fake_generate(request, body):
            sent["body"] = body
            return {"artifacts": [{"imagePath": str(png(self.src / "still.png")), "modelName": "M", "seed": 1}]}

        with mock.patch.object(generators, "_variant", return_value=MFLUX), \
                mock.patch("backend_service.mcp_bridge.tools._recommended", return_value={}), \
                mock.patch("backend_service.helpers.job_queue.HEAVY_JOBS.slot", return_value=nullcontext()), \
                mock.patch("backend_service.routes.images._generate_image_locked", side_effect=fake_generate):
            make_still = generators.studio_generators(SimpleNamespace(), "b1", self.folder(p))["make_still"]
            _, info = make_still(p.shots[0], p)
        folder = self.folder(p)
        # B1571: once a cast member has a picture the style goes in as words (its picture set the layout of shots).
        expected = [str((folder / p.reference(elara).images[0].path).resolve())]
        self.assertEqual(sent["body"].referenceImagePaths, expected)
        self.assertEqual((info["settings"]["cast"], info["settings"]["style"]), ("pictures", "words"))
        # The take records how many pictures went in, and the estimate counts the same ones before the still is made.
        from backend_service.storyboard.estimate import still_refs

        self.assertEqual(info["settings"]["stillRefs"], 1)
        self.assertEqual(still_refs(p, p.shots[0], folder, MFLUX), 1)

    def test_automatic_takes_a_look_model_once_a_style_has_a_picture(self):
        p, style, _ = self.styled(picked=False)
        self.assertFalse(automatic.has_look_pictures(self.store.load(p.id).model_copy(
            update={"references": p.references.model_copy(update={"characters": []})})))
        p, cid = self.made(p, style)
        p = self.op(p, "pick_candidate", refId=style, candidateId=cid)
        bare = p.model_copy(update={"references": p.references.model_copy(update={"characters": []})})
        self.assertTrue(automatic.has_look_pictures(bare))
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=object())))
        with mock.patch("backend_service.mcp_bridge.models.film_model", return_value={"id": "klein"}) as film:
            automatic.film_model_id(request, bare, "image")
        self.assertTrue(film.call_args.kwargs["cast"])


class CastOpTests(CandidateCase):
    def test_suggested_characters_are_one_undo_with_one_lead(self):
        p = self.new()
        p = self.op(p, "add_characters", characters=[
            {"name": "Elara", "description": "young elf", "inEveryShot": True},
            {"name": "Grub", "description": "a beast", "inEveryShot": True}])
        self.assertEqual([(r.name, r.inEveryShot) for r in p.references.characters], [("Elara", True), ("Grub", False)])
        p = self.store.undo(p.id, p.revision)
        self.assertEqual(p.references.characters, [])
        with self.assertRaises(OpError):
            self.op(p, "add_characters", characters=[])

    def test_a_picture_of_your_own_joins_the_candidates_and_can_be_picked(self):
        p, style, _ = self.styled(picked=False)
        p = self.op(p, "add_own_candidate", refId=style, source=str(png(self.src / "mine.png", (1, 2, 3))))
        own = p.reference(style).candidates[0]
        self.assertTrue(own.path.startswith(f"media/refs/{style}/{own.id}"))
        self.assertEqual((own.model, own.seed), (None, None))
        p = self.op(p, "pick_candidate", refId=style, candidateId=own.id)
        self.assertEqual(p.reference(style).images[0].path, own.path)
        with self.assertRaises(OpError):
            self.op(p, "add_own_candidate", refId="r_nope", source=str(png(self.src / "x.png")))


class WriterTests(StoreCase):
    def test_style_words_from_the_brief(self):
        p = self.new()
        p = p.model_copy(update={"plan": p.plan.model_copy(update={"brief": "An 80s puppet fantasy trailer"})})
        runtime = FakeRuntime(['{"text": "Carved wood puppets,\\n warm amber light, 35 mm grain."}'])
        out = planner_cast.style_words(fake_state(runtime), p, self.folder(p))
        self.assertEqual(out["text"], "Carved wood puppets,\n warm amber light, 35 mm grain.")
        self.assertEqual(out["model"], "Tiny Chat 1B")
        self.assertIn("An 80s puppet fantasy trailer", runtime.calls[0]["prompt"])
        self.assertEqual(runtime.calls[0]["system_prompt"], planner_cast.SYSTEM)
        with self.assertRaises(PlanError) as no_brief:
            planner_cast.style_words(fake_state(FakeRuntime([])), self.new(), self.folder(p))
        self.assertEqual(no_brief.exception.code, "no-brief")
        with self.assertRaises(PlanError) as no_model:
            planner_cast.style_words(SimpleNamespace(runtime=SimpleNamespace(loaded_model=None)), p, self.folder(p))
        self.assertEqual(no_model.exception.code, "no-model")

    def test_suggested_cast_drops_names_it_has_and_keeps_one_lead(self):
        p = self.op(self.new(), "add_reference", kind="character", name="Grub")
        p = p.model_copy(update={"plan": p.plan.model_copy(update={"brief": "An elf and her friends"})})
        reply = ('{"characters": [{"name": "Elara", "look": "young elf, silver hair, green eyes", "lead": true},'
                 '{"name": "grub", "look": "a beast", "lead": false}, {"name": "Tok", "look": "an owl", "lead": true},'
                 '{"name": "", "look": "nobody"}]}')
        runtime = FakeRuntime([reply])
        out = planner_cast.suggest_cast(fake_state(runtime), p, self.folder(p))
        self.assertEqual(out["characters"], [
            {"name": "Elara", "description": "young elf, silver hair, green eyes", "inEveryShot": True},
            {"name": "Tok", "description": "an owl", "inEveryShot": False}])
        self.assertIn("grub", runtime.calls[0]["prompt"])

    def test_suggested_cast_leaves_out_a_passerby_the_brief_does_not_mention(self):
        # Re-run 17 Dec: the cast of a one-person music video got a "Passerby".
        p = self.new()
        p = p.model_copy(update={"plan": p.plan.model_copy(update={
            "brief": "Mae, in a yellow raincoat, rides along a harbour at dusk, then sings the chorus on the pier."})})
        reply = ('{"characters": [{"name": "Mae", "who": "a woman", "look": "yellow raincoat", "lead": true},'
                 '{"name": "Passerby", "who": "a man", "look": "grey coat", "lead": false}]}')
        runtime = FakeRuntime([reply])
        out = planner_cast.suggest_cast(fake_state(runtime), p, self.folder(p))
        self.assertEqual([c["name"] for c in out["characters"]], ["Mae"])
        self.assertIn("never passers-by", runtime.calls[0]["prompt"])
        crowd = p.model_copy(update={"plan": p.plan.model_copy(update={"brief": "Mae sings to a crowd on the pier."})})
        reply = '{"characters": [{"name": "Mae", "who": "a woman", "look": "x"}, {"name": "Crowd", "who": "people", "look": "y"}]}'
        out = planner_cast.suggest_cast(fake_state(FakeRuntime([reply])), crowd, self.folder(p))
        self.assertEqual([c["name"] for c in out["characters"]], ["Mae", "Crowd"])  # the brief asks for one

    def test_describe_one_character_with_the_style_and_the_others(self):
        p = self.new()
        p = self.op(p, "add_reference", kind="style", description="carved wood puppets")
        p = self.op(p, "add_reference", kind="character", name="Grub", description="a hairy beast")
        p = self.op(p, "add_reference", kind="character", name="Elara", description="an elf")
        elara = p.references.characters[1].id
        runtime = FakeRuntime(['{"text": "A young elf puppet, silver hair, green glass eyes."}'])
        out = planner_cast.describe(fake_state(runtime), p, self.folder(p), elara)
        self.assertEqual(out["text"], "A young elf puppet, silver hair, green glass eyes.")
        prompt = runtime.calls[0]["prompt"]
        for words in ("carved wood puppets", "Grub: a hairy beast", "What is written so far about Elara: an elf"):
            self.assertIn(words, prompt)
        with self.assertRaises(ValueError):
            planner_cast.describe(fake_state(FakeRuntime([])), p, self.folder(p), p.references.styles[0].id)


class CastPromptTests(StoreCase):
    """The writer's cast words and the cast picture's prompt (the 2026-12-15 film run): a look says the apparent age
    and gender first, a cast picture is a neutral full-length reference, and a shot says each character's pose."""

    def test_a_look_starts_with_the_apparent_age_and_gender(self):
        self.assertEqual(planner_cast.look_with_who("a woman in her seventies", "gaunt angular face, white hair"),
                         "a woman in her seventies. gaunt angular face, white hair")
        self.assertEqual(planner_cast.look_with_who("A boy of ten.", "A boy of ten with dark curls"),
                         "A boy of ten with dark curls")  # said already
        self.assertEqual(planner_cast.look_with_who("", "an owl"), "an owl")
        self.assertEqual(planner_cast.look_with_who("an old man", ""), "an old man.")
        self.assertIn("apparent age and gender", planner_cast.SYSTEM)

    def test_suggested_characters_must_say_who_they_are(self):
        p = self.new()
        p = p.model_copy(update={"plan": p.plan.model_copy(update={"brief": "Mara, an elderly lighthouse keeper"})})
        reply = '{"characters": [{"name": "Mara", "who": "a woman in her seventies", "look": "white hair cropped short", "lead": true}]}'
        runtime = FakeRuntime([reply])
        out = planner_cast.suggest_cast(fake_state(runtime), p, self.folder(p))
        self.assertEqual(out["characters"][0]["description"], "a woman in her seventies. white hair cropped short")
        call = runtime.calls[0]
        self.assertIn("who", call["json_schema"]["properties"]["characters"]["items"]["required"])
        self.assertIn("apparent age and gender", call["prompt"])

    def test_describe_asks_who_for_a_character_and_not_for_a_place(self):
        p = self.new()
        p = self.op(p, "add_reference", kind="character", name="Theo", description="dark curls")
        p = self.op(p, "add_reference", kind="place", name="Lamp room", description="")
        theo, lamp = p.references.characters[0].id, p.references.places[0].id
        runtime = FakeRuntime(['{"who": "a boy of ten", "text": "dark curls, rust jumper"}',
                               '{"text": "brass lamp, rain on glass"}'])
        self.assertEqual(planner_cast.describe(fake_state(runtime), p, self.folder(p), theo)["text"],
                         "a boy of ten. dark curls, rust jumper")
        self.assertEqual(planner_cast.describe(fake_state(runtime), p, self.folder(p), lamp)["text"],
                         "brass lamp, rain on glass")
        self.assertEqual([c["json_schema"]["required"] for c in runtime.calls], [["who", "text"], ["text"]])

    def test_a_cast_picture_is_a_neutral_full_length_reference(self):
        p = self.op(self.new(), "add_reference", kind="character", name="Mara", description="a woman in her seventies")
        ref = p.references.characters[0]
        prompt = candidate_make.prompt_for(p, ref, "character", ref.description, with_picture=True)
        # The framing comes first (run 2: Mara was cut at mid-thigh), then who, then the neutral pose.
        self.assertTrue(prompt.startswith("Full-length picture of one person, the whole body from head to feet"))
        self.assertIn("Mara: a woman in her seventies.", prompt)
        for words in ("shoes visible", "neutral pose", "below the feet", "plain light grey background", "No border",
                      "not its framing or border"):
            self.assertIn(words, prompt)
        self.assertNotIn("head to waist", prompt)
        w, h = candidate_make.size(p, "character")  # a tall portrait the standing figure fits in
        self.assertEqual((w % 64, h % 64), (0, 0))
        self.assertLessEqual(w / h, 9 / 16 + 1e-6)

    def test_a_cast_picture_of_a_non_human_is_worded_by_its_kind(self):
        """B1567: 'a green velociraptor rapper' came out a green-skinned man in trainers ('one person ... shoes')."""
        cases = [("CryptoRaptor", "a green velociraptor rapper in a black hoodie and a gold chain", "velociraptor, not a human"),
                 ("Unit 7", "a rusty robot with one blue eye", "robot, a machine, not a human"),
                 ("Biscuit", "a scruffy brown dog with a red collar", "dog, a real animal")]
        for name, words, expected in cases:
            p = self.op(self.new(), "add_reference", kind="character", name=name, description=words)
            ref = p.references.characters[0]
            prompt = candidate_make.prompt_for(p, ref, "character", ref.description, with_picture=False)
            self.assertIn(expected, prompt.split(".")[0])
            for words_out in ("one person", "shoes visible", "arms relaxed"):
                self.assertNotIn(words_out, prompt)
            self.assertIn("plain light grey background", prompt)
        # A kind word inside the name counts when the words name none; "not a human" never makes a person.
        p = self.op(self.new(), "add_reference", kind="character", name="CryptoRaptor", description="green scales, not a human")
        ref = p.references.characters[0]
        self.assertIn("raptor, not a human", candidate_make.prompt_for(p, ref, "character", ref.description, False))
        # A person stays a person, also with an animal later in the words.
        p = self.op(self.new(), "add_reference", kind="character", name="Tom", description="an old man walking his dog")
        ref = p.references.characters[0]
        self.assertTrue(candidate_make.prompt_for(p, ref, "character", ref.description, False).startswith(
            "Full-length picture of one person"))

    def test_kinds_and_the_words_a_shot_may_call_a_character_by(self):
        from backend_service.storyboard import kinds

        self.assertEqual(kinds.kind_of("CryptoRaptor", "a green velociraptor rapper"), "creature")
        self.assertEqual(kinds.kind_of("Mia", "a rapper in a red jacket"), "person")  # a role says nothing
        self.assertEqual(kinds.kind_of("Bolt", "a toy car with big eyes"), "object")
        self.assertEqual(kinds.kind_of("Ada", "not a robot: a woman of forty"), "person")
        self.assertEqual(kinds.character_words("CryptoRaptor", "a green velociraptor rapper"), ["velociraptor", "raptor"])
        self.assertEqual(kinds.character_words("Mia", "a woman"), [])

    def test_a_style_picture_fills_the_frame_with_no_border(self):
        """Run 2: the style picture's rounded film-gate border was copied into cast and shot pictures."""
        p = self.op(self.new(), "add_reference", kind="style", description="35 mm film look")
        ref = p.references.styles[0]
        prompt = candidate_make.prompt_for(p, ref, "style", ref.description, with_picture=False)
        for words in ("filling the whole picture", "No border", "no rounded corners", "no film edges"):
            self.assertIn(words, prompt)
        self.assertNotIn("One frame of the film", prompt)
        self.assertIn("no borders or frames", planner_cast.SYSTEM)

    def test_a_still_with_reference_pictures_takes_only_the_look_from_them(self):
        from backend_service.storyboard import generators

        p = self.op(self.new(shots=1), "add_reference", kind="character", name="Theo", description="a boy of ten")
        shot = p.shots[0]
        with mock.patch.object(generators, "reference_paths", return_value=["/m/theo.png"]):
            paths, prompt, *_ = generators.still_references(p, shot, self.folder(p), MFLUX, "Theo looks down the stairs.")
        self.assertEqual(paths, ["/m/theo.png"])
        self.assertTrue(prompt.endswith(generators.REFERENCE_NOTE))
        for words in ("pose them as written here", "no border"):
            self.assertIn(words, generators.REFERENCE_NOTE)
        with mock.patch.object(generators, "reference_paths", return_value=[]):
            _, plain, *_ = generators.still_references(p, shot, self.folder(p), MFLUX, "An empty stair.")
        self.assertNotIn(generators.REFERENCE_NOTE, plain)  # no picture in: nothing to say about pictures

    def test_a_candidate_is_timed_without_the_model_load(self):
        """Run 2: the first style pictures' clock ran through the model load and the writer stepping aside, so the
        cast price read 1.7 to 2.7x over."""
        art = {"timings": {"loadSeconds": 31.0, "totalSeconds": 52.5, "warm": False}}
        self.assertEqual(candidate_make.work_seconds(art), 21.5)
        self.assertEqual(candidate_make.work_seconds({"timings": {"totalSeconds": 18.0, "loadSeconds": 0.0}}), 18.0)
        self.assertIsNone(candidate_make.work_seconds({}))
        self.assertIsNone(candidate_make.work_seconds({"timings": {"totalSeconds": 5.0, "loadSeconds": 6.0}}))

    def test_shot_prompts_say_each_characters_pose(self):
        from backend_service.storyboard import planner

        self.assertIn("their pose, action and where they face, never just standing facing us", planner.SYSTEM)
        self.assertLess(len(planner.SYSTEM), 2600)  # small enough for a local writer


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(Path(self.tmp.name) / "storyboards")})
        env.start()
        self.addCleanup(env.stop)
        self.src = Path(self.tmp.name) / "src"
        self.hold = threading.Event()
        self.hold.set()
        self.maker = FakeMaker(self.src, self.hold)
        for patch in (mock.patch.object(candidate_make, "variant_for", return_value=dict(MFLUX)),
                      mock.patch("backend_service.image_runtime.mflux_engine.reference_image_limit", return_value=4),
                      mock.patch.object(candidate_make, "real_maker", return_value=self.maker)):
            patch.start()
            self.addCleanup(patch.stop)
        from backend_service.app import create_app

        self.client = TestClient(create_app(api_token="app-token"))
        self.pid = self.post("/api/storyboard/projects", {"name": "Trailer"})["project"]["id"]
        self.url = f"/api/storyboard/projects/{self.pid}/candidates"

    def post(self, url, body, code=200):
        response = self.client.post(url, json=body, headers=H)
        self.assertEqual(response.status_code, code, response.text)
        return response.json()

    def get(self, url, code=200):
        response = self.client.get(url, headers=H)
        self.assertEqual(response.status_code, code, response.text)
        return response.json()

    def op(self, op, **args):
        project = self.get(f"/api/storyboard/projects/{self.pid}")["project"]
        return self.post(f"/api/storyboard/projects/{self.pid}/ops", {"revision": project["revision"], "op": op, "args": args})

    def wait(self, job_id):
        for _ in range(600):
            job = self.get(f"{self.url}/{job_id}")["job"]
            if job["state"] not in ("queued", "running"):
                return job
            time.sleep(0.05)
        self.fail("the job did not end")

    def test_make_watch_list_and_pick(self):
        style = self.op("add_reference", kind="style", description="puppets")["project"]["references"]["styles"][0]["id"]
        price = self.get(f"{self.url}/estimate?refId={style}&count=6")
        self.assertEqual((price["count"], price["width"], price["references"], price["tooLarge"]), (6, 1024, [], None))
        with mock.patch("backend_service.mcp_bridge.models.too_large_model", return_value={"needGb": 40.0, "usableGb": 12.0}) as large:
            self.assertEqual(self.get(f"{self.url}/estimate?refId={style}&count=1")["tooLarge"]["needGb"], 40.0)
        self.assertEqual(large.call_args.args[1:], ("image", "flux3"))
        yes = {"kind": "image", "model": "flux3", "width": 1024, "height": 576, "seconds": 0.0}
        job = self.post(self.url, {"refId": style, "count": 2, "runAnyway": yes})["job"]
        self.assertTrue(job["id"].startswith("cj_"))
        self.assertEqual(job["runAnyway"], yes)
        self.assertEqual(candidate_make.real_maker.call_args.args[-1].model_dump(), yes)
        done = self.wait(job["id"])
        self.assertEqual((done["state"], len(done["made"])), ("done", 2))
        self.assertEqual([j["id"] for j in self.get(self.url)["jobs"]], [job["id"]])
        project = self.op("pick_candidate", refId=style, candidateId=done["made"][1])["project"]
        ref = project["references"]["styles"][0]
        self.assertEqual(ref["images"][0]["path"], ref["candidates"][1]["path"])
        self.get(f"{self.url}/cj_nope", code=404)
        self.post(f"{self.url}/cj_nope/cancel", {}, code=404)
        self.get(f"/api/storyboard/projects/{self.pid}/candidates/estimate?refId=r_nope", code=400)

    def test_price_with_no_picture_model_answers_200_with_a_plain_sentence(self):
        """Review m16: no picture model is not a 400, and the agent's text never reaches the screen."""
        style = self.op("add_reference", kind="style", description="puppets")["project"]["references"]["styles"][0]["id"]
        with mock.patch.object(candidate_make, "variant_for",
                               side_effect=RuntimeError("Call recommend_models with kind 'image' and tell the user")):
            price = self.get(f"{self.url}/estimate?refId={style}&count=4")
        self.assertEqual(price["missing"], ["No image model is installed. Install one under Images > Models to make pictures."])
        self.assertIsNone(price["model"])
        self.assertNotIn("recommend_models", str(price))
        self.assertEqual(self.get(f"{self.url}/estimate?refId={style}&count=4")["missing"], [])

    def test_cancel_route(self):
        style = self.op("add_reference", kind="style", description="puppets")["project"]["references"]["styles"][0]["id"]
        self.hold.clear()
        job = self.post(self.url, {"refId": style, "count": 3})["job"]
        self.assertTrue(self.maker.started.wait(5))
        self.post(f"{self.url}/{job['id']}/cancel", {})
        self.hold.set()
        self.assertEqual(self.wait(job["id"])["state"], "cancelled")

    def test_writer_routes_answer_409_without_a_chat_model(self):
        style = f"/api/storyboard/projects/{self.pid}/flow/style-words"
        self.post(style, {"brief": "x"}, code=409)
        self.post(f"/api/storyboard/projects/{self.pid}/flow/describe", {"refId": "r_nope"}, code=400)


if __name__ == "__main__":
    unittest.main()
