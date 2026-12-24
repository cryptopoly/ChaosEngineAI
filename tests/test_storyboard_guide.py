"""Storyboard contracts for the guided flow (UX audit stream A): failure codes, lip-sync coverage, quality labels,
export readiness and the stage rail, plus the ``guide`` block on every project payload. No model runs."""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend_service import lipsync_runtime
from backend_service.storyboard import coverage as cov_mod
from backend_service.storyboard import failure, guide, quality, song_vocals as sv
from backend_service.storyboard.batch import Batch
from backend_service.storyboard.ffmpeg_bin import FfmpegMissing
from backend_service.storyboard.models import BatchResult
from backend_service.storyboard.stages import STAGE_IDS
from backend_service.storyboard.timeline import compute_timeline
from tests.storyboard_fixtures import FakeGenerators, StoreCase, fake_mp4, fake_wav, png
from tests.test_storyboard_song import song_args

H = {"Authorization": "Bearer app-token"}


class FailureCodeTests(unittest.TestCase):
    def test_known_errors_get_their_code_and_action(self):
        cases = {
            "CUDA out of memory. Tried to allocate 2.00 GiB": ("out-of-memory", "smaller-size"),
            "LTX needs about 26 GB of free memory to make a clip, but only 20.1 GB is free.": ("out-of-memory", "smaller-size"),
            "No video model is installed. Call recommend_models": ("model-missing", "open-models"),
            "FLUX.1 is not installed locally yet.": ("model-missing", "open-models"),
            "Wan 2.2 cannot lip-sync. Pick LTX-2.3 distilled": ("lipsync-model", "open-models"),
            "Video tools are needed. Open Setup and choose Install video tools": ("video-tools-missing", "install-video-tools"),
            "Wan cannot start a clip from an image, so it would ignore": ("references-unsupported", "open-models"),
            "SD 3.5 allows at most 1536 px per side": ("size-over-cap", "smaller-size"),
            "the shot has no still prompt": ("no-prompt", "edit-shot"),
            "[Errno 28] No space left on device": ("disk-full", "free-disk"),
            "cancelled": ("cancelled", "retry"),
            "401 Client Error: gated repo": ("download-blocked", "open-models"),
            "[METAL] Command buffer execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)":
                ("out-of-memory", "smaller-size"),
            "[metal::malloc] Attempting to allocate 40802189312 bytes which is greater than the maximum allowed buffer size":
                ("out-of-memory", "smaller-size"),
            "The clip worker stopped (exit code -9)": ("out-of-memory", "smaller-size"),
            "sd.cpp exited with code -9.\nLast output:": ("out-of-memory", "smaller-size"),
            "The paging file is too small for this operation to complete. (os error 1455)": ("out-of-memory", "smaller-size"),
            "Unable to allocate 3.10 GiB for an array": ("out-of-memory", "smaller-size"),
            "Not enough disk space: 1.2 GB free": ("disk-full", "free-disk"),
            "The LTX-2.3 MLX engine is not installed. Install it from the Video Studio": ("engine-missing", "open-models"),
            "stable-diffusion.cpp is not installed. Install it from": ("engine-missing", "open-models"),
            "LTX-2.3 is not downloaded. Download it under Video > Models first.": ("model-missing", "open-models"),
            "sd.cpp exited with code -11.\nLast output:": ("unknown", "retry"),
            "KeyError: 'transformer'": ("unknown", "retry"),
        }
        for text, (code, action) in cases.items():
            with self.subTest(text=text):
                got = failure.describe(failure.classify(text))
                self.assertEqual((got["code"], got["action"]), (code, action))
                self.assertTrue(got["message"].endswith("."))

    def test_what_lip_sync_says_before_it_loads(self):
        """The texts as ``lipsync_runtime`` builds them, on an NVIDIA card."""

        def refusal(card=24.0, free=23.0, ram=60.0, loaded=False):
            return lipsync_runtime.memory_refusal(need=dict(lipsync_runtime.DEFAULT_NEEDS), card_gb=card, free_vram_gb=free,
                                                  available_ram_gb=ram, worker_loaded=loaded)

        self.assertIsNone(refusal())
        with mock.patch("backend_service.storyboard.ffmpeg_bin.find_ffmpeg", return_value=None), \
                self.assertRaises(lipsync_runtime.LipSyncError) as no_ffmpeg:
            lipsync_runtime._ffmpeg()
        # Its need does not go by the size, so a smaller one is no help: it is tried again once memory is free.
        cases = {refusal(free=10.0): ("out-of-memory", "retry"), refusal(ram=20.0): ("out-of-memory", "retry"),
                 refusal(free=10.0, ram=20.0): ("out-of-memory", "retry"), refusal(free=10.0, loaded=True): ("out-of-memory", "retry"),
                 refusal(card=16.0): ("lipsync-model", "open-models"),
                 str(no_ffmpeg.exception): ("video-tools-missing", "install-video-tools")}
        for text, expected in cases.items():
            with self.subTest(text=text):
                got = failure.result_failure(BatchResult(shotId="s1", kind="clip", state="failed", error=text))
                self.assertEqual((got["code"], got["action"]), expected)

    def test_the_exception_type_wins_over_the_text(self):
        self.assertEqual(failure.classify("anything", FfmpegMissing()), "video-tools-missing")
        self.assertEqual(failure.classify("boom", MemoryError()), "out-of-memory")
        self.assertEqual(failure.classify("boom", OSError(28, "full")), "disk-full")

    def test_every_code_has_a_known_action_and_unknown_codes_read_as_unknown(self):
        self.assertTrue(all(action in failure.ACTIONS for _, action in failure.FAILURES.values()))
        self.assertEqual(failure.describe("from-the-future")["code"], "unknown")

    def test_an_old_result_without_a_code_is_classified_from_its_text(self):
        old = BatchResult(shotId="s1", kind="clip", state="failed", error="CUDA out of memory")
        self.assertEqual(failure.result_failure(old)["code"], "out-of-memory")
        self.assertEqual(failure.result_failure(old)["error"], "CUDA out of memory")


GATE_TEXT = ("A 1024x576 video with LTX-2.5 needs about 18 GB of free memory (17 GB to load the model and 1 GB because "
             "the size is above the 0.4 megapixels LTX-2.5 is sized for), but only 17.7 GB is available. Try 960x512 "
             "or smaller, or close other apps and unload models.")


class ReadableFailureTests(unittest.TestCase):
    """B1464: the card showed a Python dict and said only "The shot did not render."."""

    def test_the_gates_size_refusal_is_out_of_memory(self):
        self.assertEqual(failure.classify(GATE_TEXT), "out-of-memory")
        self.assertEqual(failure.classify("FLUX needs about 22 GB of free memory to run, but only 13.9 GB is available."),
                         "out-of-memory")

    def test_a_route_error_is_kept_as_its_message_not_as_a_dict(self):
        from fastapi import HTTPException

        from backend_service.storyboard.generators import _readable

        exc = HTTPException(status_code=409, detail={"message": GATE_TEXT, "localized": GATE_TEXT})
        self.assertEqual(str(_readable(exc)), GATE_TEXT)
        self.assertEqual(str(_readable(HTTPException(status_code=400, detail="plain text"))), "plain text")
        self.assertEqual(str(_readable(ValueError("boom"))), "boom")

    def test_a_record_saved_with_the_dict_reads_as_its_message_and_gets_its_code(self):
        stored = str({"message": GATE_TEXT, "localized": GATE_TEXT})
        cut = stored[:1000]  # the record keeps 1,000 characters, so a long one is cut inside the dict
        for text in (stored, cut, str({"message": "It's short of memory: not enough free memory", "localized": "x"})):
            with self.subTest(text=text[:40]):
                result = BatchResult(shotId="s_1", kind="clip", state="failed", error=text, code="unknown")
                self.assertFalse(result.error.startswith("{"))
                self.assertNotIn("'localized'", result.error)
                self.assertEqual(result.code, "out-of-memory")
        self.assertTrue(BatchResult(shotId="s_1", kind="clip", state="failed", error=stored).error.startswith("A 1024x576"))
        self.assertEqual(failure.plain_error("{not a dict"), "{not a dict")
        self.assertIsNone(failure.plain_error(None))
        kept = BatchResult(shotId="s_1", kind="clip", state="failed", error="odd", code="unknown")
        self.assertEqual((kept.error, kept.code), ("odd", "unknown"))


class FailingGenerators(FakeGenerators):
    def make_still(self, shot, project):
        raise RuntimeError("CUDA out of memory. Tried to allocate 9.00 GiB")


class BatchFailureTests(StoreCase):
    def test_a_failed_step_stores_the_code_beside_the_raw_text(self):
        project = self.new(shots=1)
        gens = FailingGenerators(self.src)
        batch = Batch(self.store, project.id, "still", gens.make_still, gens.make_clip, gens.unload, gens.last_frame)
        batch.start(project.revision)
        batch.run()
        project = self.store.load(project.id)
        result = next(r for r in project.batches[-1].results if r.state == "failed")
        self.assertEqual(result.code, "out-of-memory")
        self.assertIn("CUDA out of memory", result.error)
        failures = guide.failures(project)
        self.assertEqual([(f["shotId"], f["code"], f["action"]) for f in failures],
                         [(project.shots[0].id, "out-of-memory", "smaller-size")])
        self.assertEqual(failures[0]["batchId"], project.batches[-1].id)

    def test_a_failed_new_take_is_told_on_a_shot_that_keeps_an_older_one(self):
        """A failed "More clips" left no word: the run bar went away and the rows looked as before."""
        gens = FakeGenerators(self.src)

        def run(what, still=gens.make_still, clip=gens.make_clip):
            batch = Batch(self.store, pid, what, still, clip, gens.unload, gens.last_frame)
            batch.start(None)
            batch.run()
            return self.store.load(pid)

        def full(*_):
            raise OSError(28, "No space left on device")

        def told(project):
            return [(f["shotId"], f["kind"], f["code"], f.get("older")) for f in guide.failures(project)]

        project = self.new(shots=2)
        pid, first = project.id, project.shots[0].id
        run("both")
        project = run("more-clips", clip=full)
        self.assertEqual(told(project), [(s.id, "clip", "disk-full", True) for s in project.shots])
        self.assertEqual({s.status for s in project.shots}, {"done"})
        # The person can take it off the shot; a new take of that kind does too, whoever makes it.
        key = guide.failures(project)[0]["key"]
        project = self.op(project, "set_flow", checksKept=[key])
        self.assertEqual([f[0] for f in told(project)], [project.shots[1].id])
        project = run("more-clips", still=full)
        self.assertEqual(told(project), [])
        self.assertEqual([f[1:] for f in told(run("more-stills", still=full)) if f[0] == first], [("still", "disk-full", True)])

    def test_each_half_records_its_own_size(self):
        project = self.new(shots=1)
        gens = FakeGenerators(self.src)

        def still(shot, p):
            return gens.make_still(shot, p), {"settings": {"width": 640, "height": 384}}

        def clip(shot, p, image):
            path, info = gens.make_clip(shot, p, image)
            return path, {**info, "settings": {"width": 1280, "height": 720, "fps": 24}}

        batch = Batch(self.store, project.id, "both", still, clip, gens.unload, gens.last_frame)
        batch.start(project.revision)
        batch.run()
        take = self.store.load(project.id).shots[0].active()
        self.assertEqual({k: take.settings[k] for k in ("stillWidth", "stillHeight", "clipWidth", "clipHeight", "clipFps")},
                         {"stillWidth": 640, "stillHeight": 384, "clipWidth": 1280, "clipHeight": 720, "clipFps": 24})


class CoverageTests(StoreCase):
    def project(self, lengths):
        project = self.new(shots=len(lengths))
        for shot, seconds in zip(project.shots, lengths):
            project = self.op(project, "edit_shot", shotId=shot.id, seconds=seconds, trimOut=seconds)
        return self.op(project, "set_song", **song_args(fake_wav(self.src / "song.wav")))

    def test_rules_match_the_lip_sync_runtime(self):
        self.assertEqual(cov_mod.CLIP_MAX_SECONDS, lipsync_runtime.MAX_SECONDS)
        self.assertEqual(sv.MIN_SHOT_SECONDS, 2.0)  # 2 s and up lip-syncs; a 2 to 3 s shot gets silent room

    def test_skipped_shots_carry_a_code_and_a_sentence(self):
        project = self.project([1.5, 9.0, 4.0, 3.0])
        project = self.op(project, "lock", shotId=project.shots[3].id, locked=True)
        plan = sv.plan_vocals(project)
        self.assertEqual([(s["number"], s["code"]) for s in plan["skipped"]], [(1, "too-short"), (2, "too-long"), (4, "locked")])
        self.assertIn("Shot 1 lasts 1.5 s", plan["skipped"][0]["reason"])
        self.assertIn("at least 2 s", plan["skipped"][0]["reason"])

    def test_no_singing_comes_from_the_stem_and_is_kept_in_the_stored_record(self):
        project = self.project([4.0, 4.0])
        plan = {"items": [{"shotId": project.shots[1].id, "number": 2, "songStart": 3.6, "lead": 0.4, "length": 4.0}],
                "skipped": [{"shotId": project.shots[0].id, "number": 1, "code": "no-singing",
                             "reason": "Shot 1 has no singing in the vocal stem.", "songStart": 0.0, "length": 4.0}]}
        record = cov_mod.record(plan, "stem", time.time())
        self.assertEqual([s["shotId"] for s in record["shots"]], [s.id for s in project.shots])
        items = [{"shotId": project.shots[1].id, "audio": str(fake_wav(self.src / "v.wav")), "lead": 0.4, "length": 4.0}]
        project = self.op(project, "set_shot_vocals", items=items, coverage=record)
        self.assertEqual(project.song.coverage.source, "stem")
        table = cov_mod.coverage(project)
        self.assertEqual([(r["state"], r["code"], r["fix"]) for r in table["shots"]],
                         [("skipped", "no-singing", None), ("waiting", None, "make-lipsync")])
        self.assertEqual(table["counts"]["sings"], 1)
        # SF-10: a clip that failed is told as failed on the Lip sync step, with the same button.
        lipsync = lambda p: next(s for s in guide.build(p, compute_timeline(p), self.folder(p))["stages"]["stages"] if s["id"] == "lipsync")  # noqa: E731
        self.assertIn("1 clip to make.", lipsync(project)["message"])

        def fail(p, _folder):
            p.shots[1].status = "failed"

        broken = lipsync(self.store.mutate(project.id, None, fail, "test", reversible=False))
        self.assertEqual((broken["status"], broken["action"]), ("needs-attention", "make-lipsync"))
        self.assertIn("1 clip did not render.", broken["message"])
        project = self.store.load(project.id)
        undone = self.store.undo(project.id, project.revision)
        self.assertIsNone(undone.song.coverage)  # one op, one Undo, coverage included

    def test_a_run_with_no_vocals_still_stores_its_coverage(self):
        project = self.project([1.0])
        record = cov_mod.record(sv.plan_vocals(project), "song", 1.0)
        project = self.op(project, "set_shot_vocals", coverage=record)
        self.assertEqual(project.song.coverage.shots[0].code, "too-short")

    def test_live_reasons_follow_the_shot_and_offer_the_fix(self):
        project = self.project([1.5, 4.0])
        table = cov_mod.coverage(project)
        self.assertEqual([(r["state"], r["code"], r["fix"]) for r in table["shots"]],
                         [("skipped", "too-short", "lengthen"), ("unassigned", "not-assigned", "assign-vocals")])
        project = self.op(project, "edit_shot", shotId=project.shots[0].id, seconds=2.5, trimOut=2.5)
        self.assertEqual(cov_mod.coverage(project)["shots"][0]["code"], "not-assigned")  # fixed: no longer too short
        self.assertEqual(table["shots"][1]["maxSeconds"], 7.6)

    def test_a_shot_with_a_current_clip_is_synced(self):
        project = self.project([4.0])
        sid = project.shots[0].id
        items = [{"shotId": sid, "audio": str(fake_wav(self.src / "v.wav")), "lead": 0.0, "length": 4.0}]
        project = self.op(project, "set_shot_vocals", items=items)
        project = self.op(project, "import_take", shotId=sid, clip=str(fake_mp4(self.src / "c.mp4")))
        self.assertEqual(project.shots[0].status, "done")
        self.assertEqual(cov_mod.coverage(project)["shots"][0]["state"], "synced")

    def test_no_song_no_coverage(self):
        self.assertIsNone(cov_mod.coverage(self.new(shots=1)))


class QualityTests(StoreCase):
    def test_drafts_sizes_and_stale_for_the_format(self):
        project = self.new(shots=2)
        a, b = project.shots[0].id, project.shots[1].id
        gens = FakeGenerators(self.src)

        def still(shot, p):
            return gens.make_still(shot, p), {"settings": {"width": p.defaults.width, "height": p.defaults.height}}

        def clip(shot, p, image):
            path, info = gens.make_clip(shot, p, image)
            return path, {**info, "settings": {"width": p.defaults.width, "height": p.defaults.height, "fps": 24}}

        batch = Batch(self.store, project.id, "both", still, clip, gens.unload, gens.last_frame, shot_ids=[a],
                      draft=True, draft_sizes={"still": (640, 384), "clip": (640, 384)})
        batch.start(project.revision)
        batch.run()
        project = self.store.load(project.id)
        batch = Batch(self.store, project.id, "both", still, clip, gens.unload, gens.last_frame, shot_ids=[b])
        batch.start(project.revision)
        batch.run()
        project = self.store.load(project.id)
        q = quality.quality(project)
        self.assertEqual(q["target"], {"width": 1280, "height": 720, "fps": 24})
        self.assertEqual(q["draftSize"], {"width": 640, "height": 368})
        self.assertEqual(q["draftShots"], [a])
        label = q["takes"][a][project.shot(a).activeTake]
        self.assertEqual((label["pass"], label["draft"], label["still"], label["clip"]),
                         ("draft", True, {"width": 640, "height": 384}, {"width": 640, "height": 384, "fps": 24}))
        self.assertEqual(q["staleShots"], [])
        project = self.op(project, "edit_project", defaults={"width": 1920, "height": 1080})
        q = quality.quality(project)
        self.assertEqual((q["staleShots"], q["draftShots"]), ([], [a]))  # another size of the film's shape is no change (D0306)
        self.assertEqual(q["smallerClips"], [{"shotId": b, "width": 1280, "height": 720}])
        project = self.op(project, "edit_project", defaults={"exportPreset": "9:16"})
        self.assertEqual(set(quality.quality(project)["staleShots"]), {a, b})

    def test_an_uploaded_take_has_no_size_and_is_not_stale(self):
        project = self.new(shots=1)
        project = self.op(project, "import_take", shotId=project.shots[0].id, still=str(png(self.src / "p.png")))
        label = next(iter(quality.quality(project)["takes"][project.shots[0].id].values()))
        self.assertEqual((label["still"], label["stillStale"], label["draft"]), (None, False, False))


class ReadinessAndStageTests(StoreCase):
    def guide(self, project):
        return guide.build(project, compute_timeline(project), self.folder(project))

    def test_an_empty_project_stops_the_export_and_starts_at_overview(self):
        g = self.guide(self.new())
        self.assertEqual([i["code"] for i in g["readiness"]["stops"]], ["no-shots"])
        self.assertFalse(g["readiness"]["ready"])
        self.assertEqual([s["id"] for s in g["stages"]["stages"]], list(STAGE_IDS))
        self.assertEqual(g["stages"]["current"], "overview")
        song = g["stages"]["stages"][1]
        self.assertEqual((song["id"], song["applies"], song["action"]), ("song", False, "attach-song"))

    def test_style_and_cast_stay_current_until_done_or_skipped(self):
        # Journey review M1: the flow runs 1 to 8, so a film with shots but no style is pointed at Style first.
        project = self.new(shots=1)
        self.assertEqual(self.guide(project)["stages"]["current"], "style")
        project = self.op(project, "set_flow", styleSkipped=True)
        self.assertEqual(self.guide(project)["stages"]["current"], "cast")
        project = self.op(project, "set_flow", castSkipped=True)
        self.assertEqual(self.guide(project)["stages"]["current"], "pictures")

    def test_missing_clips_failed_shots_and_drafts_are_worth_fixing(self):
        project = self.op(self.new(shots=3), "set_flow", styleSkipped=True, castSkipped=True)
        a, b, c = (s.id for s in project.shots)
        project = self.op(project, "import_take", shotId=a, clip=str(fake_mp4(self.src / "a.mp4")))
        g = self.guide(project)
        self.assertEqual(g["readiness"]["stops"], [])
        worth = {i["code"]: i for i in g["readiness"]["worthFixing"]}
        self.assertEqual(worth["missing-clips"]["shotIds"], [b, c])
        self.assertEqual(worth["missing-clips"]["action"], "make-clips")
        self.assertEqual(g["readiness"]["forInfo"][0]["code"], "format")
        stages = {s["id"]: s for s in g["stages"]["stages"]}
        # The imported clip is shot a's picture too; b and c have neither.
        self.assertEqual((stages["pictures"]["status"], stages["pictures"]["action"]), ("in-progress", "make-pictures"))
        self.assertEqual(stages["pictures"]["short"], {"code": "count", "n": 1, "total": 3})
        self.assertEqual((stages["clips"]["status"], stages["clips"]["action"]), ("in-progress", "make-clips"))
        self.assertEqual(g["stages"]["current"], "pictures")
        self.assertEqual(stages["export"]["status"], "not-started")  # not before the shots are made

    def test_song_length_clip_sound_and_lip_sync_gaps(self):
        project = self.new(shots=2)
        a, b = (s.id for s in project.shots)
        project = self.op(project, "set_song", **song_args(fake_wav(self.src / "song.wav"), seconds=40.0))
        for sid in (a, b):
            project = self.op(project, "edit_shot", shotId=sid, seconds=4.0, trimOut=4.0)
            project = self.op(project, "import_take", shotId=sid, clip=str(fake_mp4(self.src / f"{sid}.mp4")))
        project = self.op(project, "edit_shot", shotId=a, nativeSoundDb=-60.0)  # shots made before the song are not muted
        project = self.op(project, "edit_shot", shotId=b, nativeSoundDb=0.0, seconds=1.5, trimOut=1.5)
        record = cov_mod.record(sv.plan_vocals(project), "song", 1.0)
        project = self.op(project, "set_shot_vocals", coverage=record)
        g = self.guide(project)
        codes = [i["code"] for i in g["readiness"]["worthFixing"]]
        self.assertIn("song-length", codes)
        self.assertIn("clip-sound-audible", codes)
        gap = next(i for i in g["readiness"]["worthFixing"] if i["code"] == "lipsync-gap")
        self.assertEqual((gap["shotIds"], gap["action"], gap["data"]["reason"]), ([b], "lengthen", "too-short"))
        song_length = next(i for i in g["readiness"]["worthFixing"] if i["code"] == "song-length")
        self.assertEqual(song_length["message"], "The film is 0:06, the song 0:40.")
        self.assertIn("clip-sound-muted", [i["code"] for i in g["readiness"]["forInfo"]])
        stages = {s["id"]: s for s in g["stages"]["stages"]}
        self.assertEqual(stages["song"]["status"], "done")
        self.assertEqual((stages["lipsync"]["status"], stages["lipsync"]["action"]), ("needs-attention", "open-coverage"))
        self.assertEqual((stages["timeline"]["status"], stages["timeline"]["action"]), ("needs-attention", "open-mixer"))
        self.assertEqual(stages["export"]["status"], "not-started")  # worth a look, nothing stops it

    def test_an_empty_character_is_not_cast(self):
        project = self.op(self.new(), "add_reference", kind="character")
        cast = next(s for s in self.guide(project)["stages"]["stages"] if s["id"] == "cast")
        self.assertEqual((cast["status"], cast["short"]), ("not-started", {"code": "todo"}))
        from backend_service.storyboard.automatic import has_cast

        self.assertFalse(has_cast(project))
        project = self.op(project, "edit_reference", refId=project.references.characters[0].id, name="Elara")
        cast = next(s for s in self.guide(project)["stages"]["stages"] if s["id"] == "cast")
        self.assertEqual((cast["status"], cast["short"]), ("in-progress", {"code": "count", "n": 0, "total": 1}))
        self.assertTrue(has_cast(project))

    def test_a_clean_film_is_ready_and_export_is_next(self):
        project = self.op(self.new(shots=1), "set_flow", styleSkipped=True, castSkipped=True)
        project = self.op(project, "import_take", shotId=project.shots[0].id, clip=str(fake_mp4(self.src / "a.mp4")))
        g = self.guide(project)
        self.assertTrue(g["readiness"]["ready"])
        self.assertEqual(g["readiness"]["worthFixing"], [])
        self.assertEqual(g["stages"]["current"], "export")
        exports = self.folder(project) / "exports"
        exports.mkdir(exist_ok=True)
        (exports / "Lighthouse.mp4").write_bytes(b"x")
        self.assertIsNone(self.guide(project)["stages"]["current"])

    def test_a_planned_film_needs_its_score_unless_the_brief_says_no_music(self):
        """2026-12-15: the Plan path promised "one score under all its shots" and never made it; the rail skipped
        Sound as optional. "No background music" in the clips is not "no music" for the film."""
        from backend_service.storyboard import score

        brief = ("A 1 minute trailer. A fantasy score that lasts the full minute with a tense buildup. "
                 "Only sound effects in the clips, so no background music please.")
        project = self.op(self.op(self.new(shots=1), "set_flow", styleSkipped=True, castSkipped=True),
                          "set_plan", brief=brief, filmSeconds=60)
        project = self.op(project, "import_take", shotId=project.shots[0].id, clip=str(fake_mp4(self.src / "a.mp4")))
        g = self.guide(project)
        sound = next(s for s in g["stages"]["stages"] if s["id"] == "timeline")
        self.assertEqual((sound["optional"], sound["status"], sound["action"]), (False, "needs-attention", "make-score"))
        self.assertIn(f"about {score.score_seconds(project)} s", sound["message"])
        self.assertEqual(g["stages"]["current"], "shots")  # one 4 s shot of a 60 s film: the length comes first
        project = self.op(project, "set_plan", clearFilmSeconds=True)
        self.assertEqual(self.guide(project)["stages"]["current"], "timeline")
        self.assertEqual(score.score_caption(brief), "A fantasy score that lasts the full minute with a tense buildup")
        silent = self.op(project, "set_plan", brief="A silent film. No music.")
        sound = next(s for s in self.guide(silent)["stages"]["stages"] if s["id"] == "timeline")
        self.assertEqual((sound["status"], sound["short"]), ("done", {"code": "no-music"}))
        scored = self.op(self.op(silent, "set_plan", brief=brief), "add_audio", kind="music",
                         path=str(fake_wav(self.src / "score.wav")))
        sound = next(s for s in self.guide(scored)["stages"]["stages"] if s["id"] == "timeline")
        self.assertEqual((sound["status"], sound["short"]), ("done", {"code": "music-in"}))


class FilmLengthTests(unittest.TestCase):
    """Journey review M3: "The film runs" is what the export writes (the shots with a clip, plus the cards), said next
    to the shots' own seconds and the length asked."""

    def project(self, **export):
        from backend_service.storyboard.models import Defaults, Plan, Project, Shot, Take

        def made(sid, seconds):
            take = Take(id=f"t{sid}", clip=f"media/{sid}.mp4", measuredSeconds=seconds, hashes={"clip": sid * 64}, origin="upload")
            return Shot(id=sid, seconds=seconds, takes=[take], activeTake=take.id, status="done")

        shots = [made("a", 4.0), Shot(id="b", seconds=6.0, stillPrompt="x"), made("c", 6.0), Shot(id="d", seconds=10.0)]
        project = Project(id="0123456789abcdef", name="Film", defaults=Defaults(width=160, height=90, fps=24), shots=shots,
                          plan=Plan(brief="A film", filmSeconds=60))
        return project.model_copy(update={"export": project.export.model_copy(update=export)})

    def test_made_counts_only_the_shots_the_export_writes(self):
        length = guide.film_length(self.project())
        self.assertEqual(length, {"made": 10.0, "cards": 0.0, "planned": 26.0, "asked": 60, "leftOut": ["b", "d"]})
        self.assertEqual(compute_timeline(self.project()).total, 26.0)  # the timeline still counts every shot

    def test_the_title_and_end_cards_are_part_of_the_film(self):
        length = guide.film_length(self.project(titleCard=True, endCard=True, cardSeconds=2.0))
        self.assertEqual((length["made"], length["cards"]), (14.0, 4.0))  # ST-14: Export compares without the cards

    def test_with_no_clip_nothing_is_made_and_no_card_is_counted(self):
        from backend_service.storyboard.models import Project, Shot

        project = Project(id="0123456789abcdef", name="Film", shots=[Shot(id="a", seconds=5.0)])
        project = project.model_copy(update={"export": project.export.model_copy(update={"endCard": True})})
        self.assertEqual(guide.film_length(project), {"made": 0.0, "cards": 0.0, "planned": 5.0, "asked": None, "leftOut": ["a"]})


class GuideRouteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(Path(self.tmp.name) / "storyboards")})
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(create_app())

    def test_every_payload_has_the_guide_and_the_guide_route_reads_it(self):
        response = self.client.post("/api/storyboard/projects", json={"name": "Night"}, headers=H)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(set(body["guide"]), {"quality", "coverage", "failures", "readiness", "stages", "cast", "length", "lines", "noPicture", "unsurePictures", "unheard", "filmKey", "machineGenerated", "titleAsk"})
        pid = body["project"]["id"]
        response = self.client.get(f"/api/storyboard/projects/{pid}/guide", headers=H)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["guide"]["stages"]["current"], "overview")
        self.assertEqual(response.json()["revision"], body["project"]["revision"])


def create_app():
    from backend_service.app import create_app as make

    return make(api_token="app-token")


if __name__ == "__main__":
    unittest.main()
