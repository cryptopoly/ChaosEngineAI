"""The step flow's foundation (WP0, schema 4): the migration, the step rules, the flow ops and the candidates request.

No model runs. Candidates are added the way the generator will add them: an op that is not undoable.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.storyboard import bundle, guide, stages as stages_module
from backend_service.storyboard.models import SCHEMA_VERSION, Candidate, Project, dump, new_id
from backend_service.storyboard.ops import OpError
from backend_service.storyboard.stages import LEGACY_STAGE_IDS, STAGE_IDS
from backend_service.storyboard.store import migrate, parse_project, to_format_3
from backend_service.storyboard.timeline import compute_timeline
from tests.storyboard_fixtures import StoreCase, fake_mp4, fake_wav, png

SAMPLE = Path(__file__).resolve().parents[1] / "backend_service" / "storyboard" / "sample" / "film" / "project.json"
H = {"Authorization": "Bearer app-token"}


def _lost(old, new, path=""):
    """Every value of ``old`` is still in ``new`` (new keys may be added); returns the paths that differ."""
    out = []
    if isinstance(old, dict):
        for key, value in old.items():
            if key == "schemaVersion":
                continue
            if key not in new:
                out.append(f"{path}/{key}")
            else:
                out += _lost(value, new[key], f"{path}/{key}")
    elif isinstance(old, list):
        if len(old) != len(new):
            return [path]
        for i, (a, b) in enumerate(zip(old, new)):
            out += _lost(a, b, f"{path}[{i}]")
    elif old != new:
        out.append(path)
    return out


class Case(StoreCase):
    def guide(self, project):
        return guide.build(project, compute_timeline(project), self.folder(project))

    def stage(self, project, stage_id):
        return next(s for s in self.guide(project)["stages"]["stages"] if s["id"] == stage_id)

    def add_candidate(self, project, ref_id, color=(10, 20, 30)):
        """As the generator adds one: a picture under media/refs/<refId>/, with an op that is not undoable."""
        cid = new_id("c")
        rel = f"media/refs/{ref_id}/{cid}.png"
        png(self.folder(project) / rel, color)

        def change(p, folder):
            p.reference(ref_id).candidates.append(Candidate(id=cid, path=rel, seed=7, model="m", seconds=12.5,
                                                            createdAt=time.time()))

        return self.store.mutate(project.id, project.revision, change, "add_candidate", reversible=False), cid


class MigrationTests(Case):
    def test_format_3_shots_get_their_clip_size_and_the_rest_its_defaults(self):
        def take(tid, clip, render_pass):
            return {"id": tid, "still": f"media/s/{tid}.png", "clip": f"media/s/{tid}.mp4" if clip else None,
                    "renderPass": render_pass}

        old = {"schemaVersion": 3, "revision": 1, "id": "0123456789abcdef", "name": "x", "shots": [
            {"id": "s_1", "kept": True},
            {"id": "s_2", "takes": [take("t_1", True, "final")], "activeTake": "t_1"},
            {"id": "s_3", "takes": [take("t_2", True, "draft")], "activeTake": "t_2"},
            {"id": "s_4", "takes": [take("t_3", False, "final")], "activeTake": "t_3"},
            {"id": "s_5"},
        ]}
        project = parse_project(json.dumps(old).encode())
        self.assertEqual(project.schemaVersion, SCHEMA_VERSION)
        self.assertEqual([s.clipSize for s in project.shots], ["full", "full", "draft", "draft", "draft"])
        self.assertEqual((project.flow.step, project.flow.styleSkipped, project.flow.castSkipped), (None, False, False))
        self.assertEqual((project.defaults.musicModel, project.defaults.soundModel, project.defaults.chatModel),
                         (None, None, None))

    def test_the_sample_film_opens_with_nothing_lost(self):
        raw = json.loads(SAMPLE.read_text(encoding="utf-8"))
        project = parse_project(SAMPLE.read_bytes())
        self.assertEqual(_lost(raw, dump(project)), [])
        self.assertTrue(all(r.candidates == [] and r.picked is None for r in project.references.all()))

    def test_format_1_and_2_still_reach_4(self):
        data = migrate({"schemaVersion": 1, "revision": 1, "id": "0123456789abcdef", "name": "old",
                        "shots": [{"id": "s_1"}]})
        self.assertEqual((data["schemaVersion"], data["shots"][0]["clipSize"]), (SCHEMA_VERSION, "draft"))

    def test_a_bundle_stays_format_2_until_the_flow_is_used(self):
        project = self.new(shots=1)
        project = self.op(project, "add_reference", kind="style", name="Puppets", images=[str(png(self.src / "a.png"))])
        self.assertEqual(bundle.bundle_json(project)["schemaVersion"], 2)
        project = self.op(project, "set_flow", castSkipped=True)
        data = bundle.bundle_json(project)
        self.assertEqual((data["schemaVersion"], data["flow"]["castSkipped"]), (SCHEMA_VERSION, True))
        self.assertIsNone(to_format_3(data))
        path = bundle.export_bundle(self.store, project.id)
        imported = bundle.import_bundle(self.store, path)
        self.assertTrue(imported.flow.castSkipped)


class CandidateOpTests(Case):
    def setUp(self):
        super().setUp()
        project = self.op(self.new(shots=1), "add_reference", kind="style", name="Puppets",
                          images=[str(png(self.src / "own.png", (200, 200, 200)))])
        self.stack = list(project.undoStack)
        self.style = project.references.styles[0].id
        project, self.c1 = self.add_candidate(project, self.style, (250, 10, 10))
        self.project, self.c2 = self.add_candidate(project, self.style, (10, 250, 10))

    def test_adding_candidates_is_not_undoable(self):
        self.assertEqual(len(self.project.references.styles[0].candidates), 2)
        self.assertEqual(self.project.undoStack, self.stack)

    def test_pick_puts_it_first_keeps_own_pictures_and_reads_the_palette(self):
        before = self.project.references.styles[0].palette
        project = self.op(self.project, "pick_candidate", refId=self.style, candidateId=self.c1)
        ref = project.references.styles[0]
        self.assertEqual(ref.picked, self.c1)
        self.assertEqual(ref.images[0].path, ref.candidate(self.c1).path)
        self.assertEqual(len(ref.images), 2)  # the picture added by hand stays
        self.assertNotEqual(ref.palette, before)
        project = self.op(project, "pick_candidate", refId=self.style, candidateId=self.c2)
        ref = project.references.styles[0]
        self.assertEqual((ref.picked, ref.images[0].path, len(ref.images)), (self.c2, ref.candidate(self.c2).path, 2))
        project = self.op(project, "pick_candidate", refId=self.style)  # un-pick
        ref = project.references.styles[0]
        self.assertEqual((ref.picked, len(ref.images)), (None, 1))
        with self.assertRaises(OpError):
            self.op(project, "pick_candidate", refId=self.style, candidateId="c_nope")

    def test_undo_of_a_pick_and_a_later_candidate_survives_it(self):
        project = self.op(self.project, "pick_candidate", refId=self.style, candidateId=self.c1)
        project, c3 = self.add_candidate(project, self.style)
        project = self.store.undo(project.id, project.revision)
        ref = project.references.styles[0]
        self.assertIsNone(ref.picked)
        self.assertEqual([c.id for c in ref.candidates], [self.c1, self.c2, c3])

    def test_discard_clears_the_others_and_undo_redo_bring_them_back_and_away(self):
        project = self.op(self.project, "pick_candidate", refId=self.style, candidateId=self.c1)
        with self.assertRaises(OpError):
            self.op(project, "discard_candidates", refId=self.style, candidateIds=[self.c1])
        project = self.op(project, "discard_candidates", refId=self.style)
        self.assertEqual([c.id for c in project.references.styles[0].candidates], [self.c1])
        project = self.store.undo(project.id, project.revision)
        self.assertEqual([c.id for c in project.references.styles[0].candidates], [self.c1, self.c2])
        project = self.store.redo(project.id, project.revision)
        self.assertEqual([c.id for c in project.references.styles[0].candidates], [self.c1])

    def test_picked_must_be_a_candidate(self):
        data = dump(self.project)
        data["references"]["styles"][0]["picked"] = "c_missing"
        with self.assertRaises(ValueError):
            Project.model_validate(data)


class FlowOpTests(Case):
    def test_set_flow_is_kept_out_of_undo(self):
        project = self.new(shots=1)
        stack = list(project.undoStack)
        project = self.op(project, "set_flow", step="pictures")
        project = self.op(project, "set_flow", castSkipped=True, styleSkipped=True)
        self.assertEqual((project.flow.step, project.flow.castSkipped, project.flow.styleSkipped), ("pictures", True, True))
        self.assertEqual(project.undoStack, stack)
        with self.assertRaises(OpError):
            self.op(project, "set_flow")
        with self.assertRaises(OpError):
            self.op(project, "set_flow", step="drafts")

    def test_clip_size_for_one_shot_or_all(self):
        project = self.new(shots=3)
        a, b, c = (s.id for s in project.shots)
        project = self.op(project, "set_clip_size", size="full", shotIds=[b])
        self.assertEqual([s.clipSize for s in project.shots], ["draft", "full", "draft"])
        project = self.op(project, "set_clip_size", size="full")
        self.assertEqual({s.clipSize for s in project.shots}, {"full"})
        with self.assertRaises(OpError):
            self.op(project, "set_clip_size", size="huge")
        with self.assertRaises(OpError):
            self.op(project, "set_clip_size", size="draft", shotIds=["s_nope"])

    def test_extend_adds_a_shot_after_that_starts_from_it(self):
        project = self.new(shots=2)
        project = self.op(project, "add_reference", kind="character", name="Elara")
        elara = project.references.characters[0].id
        first = project.shots[0].id
        project = self.op(project, "edit_shot", shotId=first, referenceImages=[elara], seconds=6)
        project = self.op(project, "set_clip_size", size="full", shotIds=[first])
        project = self.op(project, "extend_shot", shotId=first, motionPrompt="She walks on")
        new = project.shots[1]
        self.assertEqual((new.startFrom, new.seconds, new.referenceImages, new.clipSize, new.motionPrompt, new.title),
                         ("previous-shot", 6, [elara], "full", "She walks on", "shot 0 (more)"))
        self.assertEqual(len(project.shots), 3)
        project = self.store.undo(project.id, project.revision)
        self.assertEqual(len(project.shots), 2)

    def test_set_shot_cast_ticks_characters_and_leaves_out_every_shot_ones(self):
        project = self.new(shots=1)
        for kind, name, every in (("character", "Elara", True), ("character", "Beast", False), ("place", "Gate", False)):
            project = self.op(project, "add_reference", kind=kind, name=name, inEveryShot=every)
        elara, beast = (r.id for r in project.references.characters)
        gate = project.references.places[0].id
        shot = project.shots[0].id
        project = self.op(project, "edit_shot", shotId=shot, referenceImages=[gate])
        project = self.op(project, "set_shot_cast", shotId=shot, characters=[beast])
        s = project.shots[0]
        self.assertEqual((s.referenceImages, s.castOut), ([gate, beast], [elara]))
        project = self.op(project, "set_shot_cast", shotId=shot, characters=[elara])
        s = project.shots[0]
        self.assertEqual((s.referenceImages, s.castOut), ([gate], []))
        self.assertEqual(self.guide(project)["cast"][shot], [gate, elara])
        with self.assertRaises(OpError):
            self.op(project, "set_shot_cast", shotId=shot, characters=[gate])

    def test_set_lengths_in_one_step(self):
        project = self.new(shots=2)
        a, b = (s.id for s in project.shots)
        project = self.op(project, "set_lengths", seconds={a: 7.5, b: 2.25})
        self.assertEqual([s.seconds for s in project.shots], [7.5, 2.25])
        project = self.store.undo(project.id, project.revision)
        self.assertEqual([s.seconds for s in project.shots], [4.0, 4.0])
        with self.assertRaises(OpError):
            self.op(project, "set_lengths", seconds={a: 90})
        with self.assertRaises(OpError):
            self.op(project, "set_lengths", seconds={"s_nope": 3})


class StepRuleTests(Case):
    def test_the_steps_and_the_old_ids(self):
        self.assertEqual(STAGE_IDS, ("overview", "song", "style", "cast", "shots", "pictures", "clips", "lipsync",
                                     "timeline", "export"))
        self.assertEqual(LEGACY_STAGE_IDS, {"look": "style", "drafts": "pictures", "final": "clips",
                                            "sound": "timeline", "check": "export"})
        for stage in self.guide(self.new())["stages"]["stages"]:
            self.assertEqual(set(stage), {"id", "applies", "optional", "status", "message", "say", "action", "short"})

    def test_overview_is_done_with_a_brief(self):
        project = self.new()
        self.assertEqual(self.stage(project, "overview")["status"], "not-started")
        project = self.op(project, "set_plan", brief="A trailer")
        self.assertEqual(self.stage(project, "overview")["status"], "done")

    def test_overview_with_shots_and_no_brief_is_not_done(self):
        # D0290 (STUDIO-20): shots alone no longer mark Overview done; it reads "No brief yet" and is not current.
        project = self.op(self.new(), "add_shot", stillPrompt="A lighthouse")
        stage = self.stage(project, "overview")
        self.assertEqual((stage["status"], stage["short"]), ("in-progress", {"code": "no-brief"}))
        self.assertNotEqual(self.guide(project)["stages"]["current"], "overview")
        project = self.op(project, "set_plan", brief="   ")
        self.assertEqual(self.stage(project, "overview")["short"], {"code": "no-brief"})
        project = self.op(project, "set_plan", brief="A trailer")
        self.assertEqual(self.stage(project, "overview")["status"], "done")

    def test_style_todo_pick_one_picked_or_skipped(self):
        project = self.op(self.new(), "add_reference", kind="style", name="Puppets")
        style = project.references.styles[0].id
        self.assertEqual(self.stage(project, "style")["short"], {"code": "todo"})
        project, cid = self.add_candidate(project, style)
        stage = self.stage(project, "style")
        self.assertEqual((stage["status"], stage["short"], stage["action"]), ("in-progress", {"code": "pick-one"}, "open-style"))
        project = self.op(project, "pick_candidate", refId=style, candidateId=cid)
        self.assertEqual(self.stage(project, "style")["short"], {"code": "picked"})
        skipped = self.op(self.new(), "set_flow", styleSkipped=True)
        self.assertEqual((self.stage(skipped, "style")["status"], self.stage(skipped, "style")["short"]),
                         ("done", {"code": "skipped"}))

    def test_cast_counts_pictures_or_reads_no_cast(self):
        project = self.op(self.new(), "set_flow", castSkipped=True)
        self.assertEqual(self.stage(project, "cast")["short"], {"code": "no-cast"})
        project = self.op(project, "add_reference", kind="character", name="Elara")
        project = self.op(project, "add_reference", kind="character", name="Beast", images=[str(png(self.src / "b.png"))])
        self.assertEqual(self.stage(project, "cast")["short"], {"code": "count", "n": 1, "total": 2})
        project = self.op(project, "edit_reference", refId=project.references.characters[0].id,
                          addImage=str(png(self.src / "e.png")))
        stage = self.stage(project, "cast")
        self.assertEqual((stage["status"], stage["short"]), ("done", {"code": "picked", "n": 2, "total": 2}))

    def test_shots_match_the_film_length(self):
        project = self.op(self.new(shots=2), "set_plan", brief="x", filmSeconds=10)
        stage = self.stage(project, "shots")
        self.assertEqual((stage["status"], stage["short"]), ("in-progress", {"code": "length", "seconds": 8, "target": 10}))
        project = self.op(project, "set_lengths", seconds={s.id: 5 for s in project.shots})
        stage = self.stage(project, "shots")
        self.assertEqual((stage["status"], stage["short"]), ("done", {"code": "shots", "n": 2, "seconds": 10}))

    def test_pictures_and_clips_count_per_shot(self):
        project = self.new(shots=3)
        a, b, c = (s.id for s in project.shots)
        project = self.op(project, "import_take", shotId=a, still=str(png(self.src / "a.png")))
        project = self.op(project, "import_take", shotId=b, still=str(png(self.src / "b.png")),
                          clip=str(fake_mp4(self.src / "b.mp4")))
        project = self.op(project, "edit_shot", shotId=c, startFrom="previous-shot")
        # The shot that carries on from the one before makes no picture: it is not counted (review m6).
        self.assertEqual(self.stage(project, "pictures")["short"], {"code": "count", "n": 2, "total": 2})
        self.assertEqual(self.stage(project, "pictures")["status"], "done")
        clips = self.stage(project, "clips")
        self.assertEqual((clips["status"], clips["short"], clips["action"]),
                         ("in-progress", {"code": "count", "n": 1, "total": 3}, "make-clips"))

    def test_the_step_shown_is_the_running_batch_not_the_newest(self):
        """Run 2 (final): clips queued behind running pictures showed "Clips · Making" while pictures were made."""
        from backend_service.storyboard.models import BatchRecord, BatchResult

        project = self.new(shots=2)
        a, b = (s.id for s in project.shots)

        def batches(p, folder):
            p.batches = [
                BatchRecord(id="b1", what="still", state="running", results=[
                    BatchResult(shotId=a, kind="still", state="done"), BatchResult(shotId=b, kind="still", state="running")]),
                BatchRecord(id="b2", what="clip", state="queued", draft=True, results=[
                    BatchResult(shotId=a, kind="clip"), BatchResult(shotId=b, kind="clip")]),
            ]

        project = self.store.mutate(project.id, None, batches, "test_batches", reversible=False)
        self.assertEqual(self.stage(project, "pictures")["short"], {"code": "making", "n": 1, "total": 2})
        self.assertNotEqual(self.stage(project, "clips")["short"]["code"], "making")

        def queued_only(p, folder):
            p.batches[0].state = "queued"
            p.batches[0].results[1].state = "queued"

        # Nothing running: the earliest batch still to run is the one shown.
        project = self.store.mutate(project.id, None, queued_only, "test_batches", reversible=False)
        self.assertEqual(self.stage(project, "pictures")["short"]["code"], "making")
        self.assertNotEqual(self.stage(project, "clips")["short"]["code"], "making")

    def test_an_extend_shot_counts_no_picture_made(self):
        """Review m6: a film with no picture at all reads 0 of 1, not 1 of 2, when its second shot extends the first."""
        project = self.new(shots=1)
        project = self.op(project, "extend_shot", shotId=project.shots[0].id)
        stage = self.stage(project, "pictures")
        self.assertEqual((stage["status"], stage["short"]), ("not-started", {"code": "count", "n": 0, "total": 1}))
        text = self.new(shots=1)
        text = self.op(text, "edit_shot", shotId=text.shots[0].id, startFrom="text")
        stage = self.stage(text, "pictures")
        self.assertEqual((stage["status"], stage["short"], stage["message"]),
                         ("done", {"code": "done"}, "No shot needs a picture of its own."))

    def test_the_page_has_every_step_sentence_in_the_same_words(self):
        """The app words the sentences by their keys (``filmSteps.line`` in studio.json)."""
        def flat(node, path=""):
            for name, value in node.items():
                yield from flat(value, f"{path}{name}.") if isinstance(value, dict) else [(path + name, value)]

        catalogue = json.loads((Path(__file__).parents[1] / "src/locales/en/studio.json").read_text(encoding="utf-8"))
        written = {key: stages_module._COUNT.sub(r"{\1, plural, one {# \2} other {# \3}}", text)
                   for key, text in stages_module.SENTENCES.items()}
        self.assertEqual(dict(flat(catalogue["filmSteps"]["line"])), written)

    def test_a_step_says_its_sentence_as_a_key_with_its_numbers_too(self):
        project = self.new(shots=2)
        self.assertEqual(self.stage(project, "pictures")["say"], {"key": "pictures.left", "n": 2})
        self.assertEqual(self.stage(project, "pictures")["message"], "Make a picture for 2 shots and pick one for each.")
        self.assertEqual(self.stage(project, "overview")["say"], {"key": "overview.noBrief"})

    def test_no_words_is_one_count_with_the_rows(self):
        """Review m7: an Extend shot with no words counts, as its row says "No words yet"; one phrase, "no words"."""
        project = self.store.create("Lighthouse", None)
        project = self.op(project, "add_shot", motionPrompt="waves")  # nothing to see, no picture
        project = self.op(project, "extend_shot", shotId=project.shots[0].id)  # no title, no motion words
        stage = self.stage(project, "shots")
        self.assertEqual((stage["status"], stage["short"], stage["message"]),
                         ("needs-attention", {"code": "blank", "n": 2}, "2 shots have no words yet."))
        project = self.op(project, "edit_shot", shotId=project.shots[1].id, motionPrompt="the boat drifts")
        self.assertEqual(self.stage(project, "shots")["message"], "1 shot has no words yet.")
        footage = self.op(self.store.create("Footage", None), "add_shot")
        footage = self.op(footage, "edit_shot", shotId=footage.shots[0].id, startFrom="upload")
        self.assertNotEqual(self.stage(footage, "shots")["short"]["code"], "blank")

    def test_an_export_that_left_shots_out_is_not_done(self):
        """Review m10: an export with shots left out says how many and is not the finished film."""
        project = self.new(shots=3)
        project = self.op(project, "import_take", shotId=project.shots[0].id, clip=str(fake_mp4(self.src / "a.mp4")))
        exports = self.folder(project) / "exports"
        exports.mkdir(exist_ok=True)
        (exports / "Film.mp4").write_bytes(b"x")
        stage = self.stage(project, "export")
        self.assertEqual((stage["status"], stage["short"]), ("needs-attention", {"code": "exported-part", "n": 2}))
        self.assertEqual(stage["message"], "The film was exported without 2 shots that had no clip.")
        for shot in project.shots[1:]:
            project = self.op(project, "import_take", shotId=shot.id, clip=str(fake_mp4(self.src / f"{shot.id}.mp4")))
        stage = self.stage(project, "export")
        self.assertEqual((stage["status"], stage["short"]), ("done", {"code": "exported"}))

    def test_timeline_with_no_music_model_and_export_once_exported(self):
        project = self.new(shots=1)
        project = self.op(project, "import_take", shotId=project.shots[0].id, clip=str(fake_mp4(self.src / "a.mp4")))
        project = self.op(project, "set_plan", brief="A trailer with an orchestral score.")
        self.assertEqual(self.stage(project, "timeline")["short"], {"code": "no-music-yet"})
        none = self.op(project, "edit_project", defaults={"musicModel": "none"})
        self.assertEqual(self.stage(none, "timeline")["short"], {"code": "no-music"})
        project = self.op(none, "edit_project", defaults={"musicModel": None})
        scored = self.op(project, "add_audio", kind="music", path=str(fake_wav(self.src / "m.wav")))
        self.assertEqual(self.stage(scored, "timeline")["short"], {"code": "music-in"})
        exports = self.folder(project) / "exports"
        exports.mkdir(exist_ok=True)
        (exports / "Film.mp4").write_bytes(b"x")
        self.assertEqual(self.stage(scored, "export")["short"], {"code": "exported"})


class CandidateRouteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(Path(self.tmp.name) / "storyboards")})
        env.start()
        self.addCleanup(env.stop)
        from backend_service.app import create_app

        self.client = TestClient(create_app(api_token="app-token"))
        body = self.post("/api/storyboard/projects", {"name": "Trailer"})
        self.pid = body["project"]["id"]

    def post(self, url, body, code=200):
        response = self.client.post(url, json=body, headers=H)
        self.assertEqual(response.status_code, code, response.text)
        return response.json()

    def op(self, op, **args):
        project = self.client.get(f"/api/storyboard/projects/{self.pid}", headers=H).json()["project"]
        return self.post(f"/api/storyboard/projects/{self.pid}/ops", {"revision": project["revision"], "op": op, "args": args})

    def _start(self, url, body, code=200):
        """The job the route starts, with the model look-up and the picture maker stood in (WP2 built the generator;
        ``tests/test_storyboard_candidates.py`` runs it)."""
        from backend_service.storyboard import candidate_make, candidates

        maker = mock.Mock(side_effect=RuntimeError("no model here"))
        with mock.patch.object(candidate_make, "variant_for", return_value={"id": "flux3", "name": "FLUX 3 Klein",
                                                                            "engine": "mflux", "repo": "x"}), \
                mock.patch("backend_service.helpers.media_input.look_picture_limit", return_value=4), \
                mock.patch.object(candidate_make, "real_maker", return_value=maker):
            out = self.post(url, body, code=code)
            if code == 200:
                candidates.wait(out["job"]["id"])
        return out

    def test_validation_and_the_job_it_runs(self):
        url = f"/api/storyboard/projects/{self.pid}/candidates"
        self.post(url, {"refId": "r_nope"}, code=400)
        style = self.op("add_reference", kind="style", name="Puppets")["project"]["references"]["styles"][0]
        self.post(url, {"refId": style["id"]}, code=400)  # no words yet
        self.post(url, {"refId": style["id"], "prompt": "carved wood", "count": 11}, code=422)
        self.post(url, {"refId": style["id"], "prompt": "carved wood", "revision": 999}, code=409)
        job = self._start(url, {"refId": style["id"], "prompt": "carved   wood"})["job"]
        self.assertEqual((job["kind"], job["count"], job["prompt"], job["state"], job["references"], job["made"]),
                         ("style", 4, "carved wood", "queued", [], []))
        self.assertTrue(job["id"].startswith("cj_"))

    def test_a_character_is_made_with_the_style_picture(self):
        src = Path(self.tmp.name) / "s.png"
        png(src)
        self.op("add_reference", kind="style", name="Puppets", images=[str(src)])
        project = self.op("add_reference", kind="character", name="Elara", description="A young elf")["project"]
        style_path = project["references"]["styles"][0]["images"][0]["path"]
        elara = project["references"]["characters"][0]["id"]
        job = self._start(f"/api/storyboard/projects/{self.pid}/candidates", {"refId": elara, "count": 2})["job"]
        self.assertEqual((job["kind"], job["prompt"], job["references"]), ("character", "A young elf", [style_path]))

if __name__ == "__main__":
    unittest.main()


class RememberStepTests(Case):
    """Review m17: the step the owner has open is kept in ``flow.step`` without an edit, so the project reopens there."""

    def test_the_step_is_kept_with_no_new_revision_or_undo(self):
        project = self.new(shots=1)
        self.store.remember_step(project.id, "clips")
        again = self.store.load(project.id)
        self.assertEqual((again.flow.step, again.revision, again.undoStack), ("clips", project.revision, project.undoStack))
        # An edit made against the same revision is no conflict.
        edited = self.op(project, "set_plan", brief="A trailer")
        self.assertEqual(edited.flow.step, "clips")
        self.store.remember_step(project.id, "clips")  # the same step again writes nothing
        self.assertEqual(self.store.load(project.id).revision, edited.revision)

    def test_the_route_takes_a_step_or_a_view_and_refuses_anything_else(self):
        from fastapi.testclient import TestClient as Client

        from backend_service.app import create_app

        with mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(self.store.root)}):
            client = Client(create_app(api_token="app-token"))
            project = self.new()
            url = f"/api/storyboard/projects/{project.id}/flow/step"
            response = client.post(url, json={"step": "freestyle"}, headers=H)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(self.store.load(project.id).flow.step, "freestyle")
            self.assertEqual(client.post(url, json={"step": "plan"}, headers=H).status_code, 422)
            self.assertEqual(client.post("/api/storyboard/projects/0123456789abcdef/flow/step", json={"step": "shots"}, headers=H).status_code, 404)
