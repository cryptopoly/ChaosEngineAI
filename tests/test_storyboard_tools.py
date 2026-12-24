"""Storyboard agent tools over ``/mcp``: grouped verbs, revisions, generate and render as jobs with downloads."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.app import create_app
from backend_service.mcp_bridge import access, files, storyboard_tools
from backend_service.mcp_bridge.storyboard_tools import STORYBOARD_TOOLS
from backend_service.storyboard import formats
from tests.storyboard_fixtures import FakeGenerators, fake_mp4, fake_wav, png
from tests.test_storyboard_routes import fake_wiring


class StoryboardToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.src = self.base / "src"
        self.src.mkdir()
        patches = [
            mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(self.base / "storyboards")}),
            mock.patch.object(access, "_path", lambda: self.base / "agent_access.json"),
            # The test's source folder stands in for the app's output folders (agents may import only from those).
            mock.patch.object(files, "output_roots", lambda: [p.resolve() for p in (self.src, *files._storyboard_exports())]),
            mock.patch.object(files, "inbox_dir", self._inbox),
            # No model is installed here: the makers are stand-ins (``MissingModelTests`` checks the refusal).
            mock.patch.object(storyboard_tools, "_refuse_missing_models"),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(create_app(api_token="app-token"))
        access.set_enabled(True)
        self.headers = {"Authorization": f"Bearer {access.get_token()}"}

    def _inbox(self):
        path = self.base / "agent-inbox"
        path.mkdir(exist_ok=True)
        return path

    def call(self, name, arguments, error=False):
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
        result = self.client.post("/mcp", json=body, headers=self.headers).json()["result"]
        text = result["content"][0]["text"]
        self.assertEqual(result["isError"], error, text)
        return text if error else json.loads(text)

    def project(self, shots=2):
        info = self.call("storyboard_project", {"action": "create", "name": "Ad"})
        for i in range(shots):
            info = self.call("storyboard_shot", {"action": "add", "project_id": info["projectId"], "revision": info["revision"],
                                                 "fields": {"title": f"s{i}", "stillPrompt": "sea", "seconds": 3}})
        return info

    def test_descriptions_stay_short_and_names_are_grouped(self):
        self.assertEqual([t["name"] for t in STORYBOARD_TOOLS],
                         ["storyboard_project", "storyboard_shot", "storyboard_audio", "storyboard_generate", "storyboard_batch",
                          "storyboard_song", "storyboard_render", "storyboard_captions", "storyboard_export_otio"])
        for tool in STORYBOARD_TOOLS:
            self.assertLess(len(tool["description"]), 220, tool["name"])

    def test_project_lifecycle(self):
        info = self.project(shots=1)
        pid = info["projectId"]
        self.assertEqual(self.call("storyboard_project", {"action": "list"})["projects"][0]["id"], pid)
        got = self.call("storyboard_project", {"action": "get", "project_id": pid})
        self.assertEqual(got["project"]["shots"][0]["title"], "s0")
        info = self.call("storyboard_project", {"action": "edit", "project_id": pid, "revision": info["revision"],
                                                "fields": {"defaults": {"fps": 25}, "export": {"aiLabel": {"embedTag": False}}}})
        info = self.call("storyboard_project", {"action": "undo", "project_id": pid, "revision": info["revision"]})
        info = self.call("storyboard_project", {"action": "redo", "project_id": pid, "revision": info["revision"]})
        project = self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]
        self.assertEqual((project["defaults"]["fps"], project["export"]["aiLabel"]["embedTag"]), (25, False))
        exported = self.call("storyboard_project", {"action": "export", "project_id": pid})
        self.assertIn("/api/agent/files?path=", exported["download"]["url"])
        self.assertNotIn("path", exported)  # the agent gets the file name and the download, not a local path
        self.assertTrue(exported["file"].endswith(".chaosfilm") and "/" not in exported["file"])
        imported = self.call("storyboard_project", {"action": "import", "project_id": pid, "file": exported["file"]})
        self.assertNotEqual(imported["projectId"], pid)
        text = self.call("storyboard_project", {"action": "import", "project_id": pid, "file": "../../project.json"}, error=True)
        self.assertIn("not an export", text)
        self.call("storyboard_project", {"action": "delete", "project_id": pid, "revision": info["revision"]})

    def test_project_format_fields_and_the_old_shape(self):
        info = self.call("storyboard_project", {"action": "create", "name": "Wide", "aspect": "9:16",
                                                "resolution": "1080p", "fps": 25})
        defaults = self.call("storyboard_project", {"action": "get", "project_id": info["projectId"]})["project"]["defaults"]
        self.assertEqual((defaults["exportPreset"], defaults["resolution"], defaults["fps"], defaults["width"], defaults["height"]),
                         ("9:16", "1080p", 25, 1080, 1920))
        old = self.call("storyboard_project", {"action": "create", "name": "Old", "shape": "1:1"})
        edited = self.call("storyboard_project", {"action": "edit", "project_id": old["projectId"], "revision": old["revision"],
                                                  "shape": "16:9", "fps": 60, "upscale": "2160p"})
        project = self.call("storyboard_project", {"action": "get", "project_id": edited["projectId"]})["project"]
        self.assertEqual((project["defaults"]["exportPreset"], project["defaults"]["fps"], project["export"]["upscale"]),
                         ("16:9", 60, "2160p"))
        self.call("storyboard_project", {"action": "create", "name": "Bad", "resolution": "360p"}, error=True)
        for aspect, size in (("4:5", (1080, 1350)), ("3:4", (1080, 1440))):
            post = self.call("storyboard_project", {"action": "create", "name": "Post", "aspect": aspect, "resolution": "1080p"})
            defaults = self.call("storyboard_project", {"action": "get", "project_id": post["projectId"]})["project"]["defaults"]
            self.assertEqual((defaults["exportPreset"], defaults["resolution"], (defaults["width"], defaults["height"])),
                             (aspect, "1080p", size))
        enum = next(t for t in STORYBOARD_TOOLS if t["name"] == "storyboard_project")["inputSchema"]["properties"]["aspect"]["enum"]
        self.assertEqual(enum, list(formats.ASPECTS))

    def test_shot_and_audio_verbs(self):
        info = self.project(shots=2)
        pid, rev = info["projectId"], info["revision"]
        a, b = (s["id"] for s in info["shots"])
        args = {"project_id": pid}
        info = self.call("storyboard_shot", {**args, "revision": rev, "action": "edit", "shot_id": a, "fields": {"trimIn": 0.5}})
        self.assertAlmostEqual(info["shots"][0]["seconds"], 2.5)
        info = self.call("storyboard_shot", {**args, "revision": info["revision"], "action": "reorder", "order": [b, a]})
        info = self.call("storyboard_shot", {**args, "revision": info["revision"], "action": "lock", "shot_id": a})
        self.assertTrue(info["shots"][1]["locked"])
        info = self.call("storyboard_shot", {**args, "revision": info["revision"], "action": "import", "shot_id": b,
                                             "path": str(fake_mp4(self.src / "c.mp4"))})
        take = info["shots"][0]["activeTake"]
        info = self.call("storyboard_shot", {**args, "revision": info["revision"], "action": "pick_take", "shot_id": b, "take_id": take})
        info = self.call("storyboard_shot", {**args, "revision": info["revision"], "action": "redo", "shot_id": b})
        info = self.call("storyboard_audio", {**args, "revision": info["revision"], "action": "add", "kind": "voice",
                                              "path": str(fake_wav(self.src / "v.wav")), "fields": {"anchor": {"shotId": a, "offset": 1}}})
        clip = info["clipId"]
        self.assertAlmostEqual(info["audio"][0]["start"], 4.0)  # shot a now plays second, after b's 3 s
        info = self.call("storyboard_audio", {**args, "revision": info["revision"], "action": "edit", "clip_id": clip, "fields": {"gainDb": -3}})
        info = self.call("storyboard_audio", {**args, "revision": info["revision"], "action": "remove", "clip_id": clip})
        self.assertEqual(info["audio"], [])
        info = self.call("storyboard_shot", {**args, "revision": info["revision"], "action": "remove", "shot_id": a})
        self.assertEqual(len(info["shots"]), 1)

    def test_readable_errors(self):
        info = self.project(shots=1)
        pid, sid = info["projectId"], info["shots"][0]["id"]
        for name, arguments, needle in (
            ("storyboard_shot", {"action": "edit", "project_id": pid, "revision": 1, "shot_id": sid, "fields": {"title": "x"}}, "revision 2"),
            ("storyboard_shot", {"action": "edit", "project_id": pid, "revision": info["revision"]}, "shot_id"),
            ("storyboard_shot", {"action": "edit", "project_id": pid, "revision": info["revision"], "shot_id": sid,
                                 "fields": {"speed": 99}}, "speed"),
            ("storyboard_shot", {"action": "import", "project_id": pid, "revision": info["revision"], "shot_id": sid,
                                 "path": "/etc/hosts"}, "upload_file"),
            ("storyboard_shot", {"action": "import", "project_id": pid, "revision": info["revision"], "shot_id": sid,
                                 "path": str(self._text_file())}, "not a"),
            ("storyboard_project", {"action": "get", "project_id": "../x"}, "Unknown project"),
            # S-P: a chat model passing the project's name gets its id back (small models never found it otherwise).
            ("storyboard_project", {"action": "get", "project_id": "ad"}, f"'Ad' has the id {pid}"),
            ("storyboard_song", {"action": "cut_plan", "project_id": "Some film"}, "id from storyboard_project list"),
            ("storyboard_shot", {"action": "edit", "project_id": pid, "revision": 1, "fields": "x"}, "must be object"),
        ):
            self.assertIn(needle, self.call(name, arguments, error=True), arguments)

    def _text_file(self):
        path = self.src / "notes.txt"
        path.write_text("hi")
        return path

    def test_get_lists_shot_ids_first_and_an_unknown_shot_names_the_real_ones(self):
        """The one-go run (2026-11-24): a chat's tool result is cut at 1800 characters and `get` led with the
        project dump, so the model never saw a shot id and tried "7-10", "shot-7" and "s7" thirty times."""
        import json

        info = self.project(shots=2)
        pid = info["projectId"]
        got = self.call("storyboard_project", {"action": "get", "project_id": pid})
        self.assertEqual(list(got)[:4], ["projectId", "revision", "shotIds", "shots"])
        self.assertEqual([s["id"] for s in got["shots"]], [s["id"] for s in got["project"]["shots"]])
        self.assertEqual(got["shotIds"], [s["id"] for s in got["shots"]])
        self.assertIn(got["shots"][0]["id"], json.dumps(got, separators=(",", ":"))[:1800])
        text = self.call("storyboard_shot", {"action": "edit", "project_id": pid, "revision": info["revision"],
                                             "shot_id": "7-10", "fields": {"stillPrompt": "x"}}, error=True)
        self.assertIn("Unknown shot '7-10'", text)
        # Numbered like Keep going's "shot 2", so a model that has only the number finds the id.
        self.assertIn(f"2={got['shots'][1]['id']}", text)

    def test_unknown_ids_name_the_valid_ones(self):
        """Every "not found" error in a shot or audio edit lists what exists, so the model can correct itself."""
        info = self.project(shots=1)
        pid, sid = info["projectId"], info["shots"][0]["id"]
        info = self.call("storyboard_audio", {"action": "add", "project_id": pid, "revision": info["revision"], "kind": "voice",
                                              "path": str(fake_wav(self.src / "v.wav"))})
        clip, rev = info["clipId"], info["revision"]
        text = self.call("storyboard_audio", {"action": "edit", "project_id": pid, "revision": rev, "clip_id": "a_nope",
                                              "fields": {"gainDb": 1}}, error=True)
        self.assertIn(f"{clip} (voice)", text)
        text = self.call("storyboard_shot", {"action": "pick_take", "project_id": pid, "revision": rev, "shot_id": sid,
                                             "take_id": "t_nope"}, error=True)
        self.assertIn("It has no takes", text)
        text = self.call("storyboard_shot", {"action": "edit", "project_id": pid, "revision": rev, "shot_id": sid,
                                             "fields": {"referenceImages": ["r_nope"]}}, error=True)
        self.assertIn("Unknown reference 'r_nope'", text)
        text = self.call("storyboard_captions", {"action": "edit", "project_id": pid, "revision": rev,
                                                 "caption_id": "c_nope", "text": "hi"}, error=True)
        self.assertIn("The project has no captions", text)

    def test_generate_refuses_stills_for_shots_with_no_prompt(self):
        info = self.project(shots=2)
        pid = info["projectId"]
        sid = self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]["shots"][0]["id"]
        info = self.call("storyboard_shot", {"action": "edit", "project_id": pid, "revision": info["revision"],
                                             "shot_id": sid, "fields": {"stillPrompt": ""}})
        text = self.call("storyboard_generate", {"project_id": pid, "revision": info["revision"], "what": "still"}, error=True)
        self.assertIn("Shot 1 has no stillPrompt", text)
        self.assertIn("storyboard_shot edit", text)

    def test_generate_refuses_clips_for_shots_with_no_picture_when_the_cast_is_in_them(self):
        """B1525 fix D: the lead asked for clips with no shot picture made; seven clips came from words alone."""
        info = self.project(shots=2)
        pid = info["projectId"]
        sids = [s["id"] for s in self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]["shots"]]
        info = self.call("storyboard_project", {"action": "add_ref", "project_id": pid, "revision": info["revision"],
                                                "kind": "character", "name": "Iris", "description": "a woman in her seventies",
                                                "in_every_shot": True})
        text = self.call("storyboard_generate", {"project_id": pid, "revision": info["revision"], "what": "clip"}, error=True)
        self.assertIn("Shots 1-2 have no picture yet", text)
        self.assertIn('what "still"', text)
        self.assertIn(sids[0], text)
        text = self.call("storyboard_generate", {"project_id": pid, "revision": info["revision"], "what": "clip",
                                                 "shot_ids": [sids[1]]}, error=True)
        self.assertIn("Shot 2 has no picture yet", text)
        project = self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]
        self.assertEqual(project["batches"], [])  # nothing started
        gens = FakeGenerators(self.src)
        with mock.patch("backend_service.storyboard.generators.studio_generators", fake_wiring(gens)):
            job = self.call("storyboard_generate", {"project_id": pid, "revision": info["revision"], "what": "still"})
            self.assertEqual(self.call("wait_for_job", {"job_id": job["jobId"], "timeout_seconds": 10})["state"], "done")
            rev = self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]["revision"]
            job = self.call("storyboard_generate", {"project_id": pid, "revision": rev, "what": "clip"})
            self.assertEqual(self.call("wait_for_job", {"job_id": job["jobId"], "timeout_seconds": 10})["state"], "done")

    def test_generate_lets_a_film_with_no_look_make_clips_from_words(self):
        info = self.project(shots=1)
        gens = FakeGenerators(self.src)
        with mock.patch("backend_service.storyboard.generators.studio_generators", fake_wiring(gens)):
            job = self.call("storyboard_generate", {"project_id": info["projectId"], "revision": info["revision"], "what": "clip"})
            self.assertEqual(self.call("wait_for_job", {"job_id": job["jobId"], "timeout_seconds": 10})["state"], "done")

    def test_generate_is_a_job_and_respects_locks(self):
        info = self.project(shots=2)
        pid = info["projectId"]
        gens = FakeGenerators(self.src)
        with mock.patch("backend_service.storyboard.generators.studio_generators", fake_wiring(gens)):
            job = self.call("storyboard_generate", {"project_id": pid, "revision": info["revision"], "what": "both"})
            done = self.call("wait_for_job", {"job_id": job["jobId"], "timeout_seconds": 10})
            self.assertEqual(done["state"], "done", done)
            self.assertEqual(done["output"]["state"], "done")
            self.assertEqual(len(done["notes"]), 4)
            info = self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]
            sid = info["shots"][0]["id"]
            info = self.call("storyboard_shot", {"action": "lock", "project_id": pid, "revision": info["revision"], "shot_id": sid})
            text = self.call("storyboard_generate", {"project_id": pid, "revision": info["revision"], "shot_ids": [sid]}, error=True)
            self.assertIn("locked", text)
            job = self.call("storyboard_generate", {"project_id": pid, "revision": info["revision"], "shot_ids": [sid],
                                                    "what": "clip", "force": True})
            self.assertEqual(self.call("wait_for_job", {"job_id": job["jobId"], "timeout_seconds": 10})["state"], "done")
        self.assertEqual(len(self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]["shots"][0]["takes"]), 2)

    def test_generate_keeps_each_shots_clip_size(self):
        """The lead's Make (and Do the rest's) keeps each shot's clip size, as the step bar does: the draft-size
        shots get their pictures, then draft clips; the full-size shots one full-size run."""
        from backend_service.routes.storyboard import get_store
        from backend_service.storyboard.ops import run_op

        info = self.project(shots=3)
        pid = info["projectId"]
        store = get_store()
        full_id = store.load(pid).shots[2].id
        run_op(store, pid, store.load(pid).revision, "set_clip_size", {"size": "full", "shotIds": [full_id]})
        gens = FakeGenerators(self.src)
        with mock.patch("backend_service.storyboard.generators.studio_generators", fake_wiring(gens)):
            job = self.call("storyboard_generate", {"project_id": pid, "revision": store.load(pid).revision, "what": "both"})
            done = self.call("wait_for_job", {"job_id": job["jobId"], "timeout_seconds": 20})
        self.assertEqual(done["state"], "done", done)
        self.assertEqual(len(done["output"]["batchIds"]), 3)
        project = store.load(pid)
        draft_ids = {s.id for s in project.shots[:2]}
        runs = [(b.what, b.draft, {r.shotId for r in b.results}) for b in project.batches]
        self.assertEqual(runs, [("still", False, draft_ids), ("clip", True, draft_ids), ("both", False, {full_id})])
        for shot in project.shots:
            self.assertTrue(shot.active() and shot.active().clip, shot.id)

    def test_clip_size_runs(self):
        from backend_service.mcp_bridge.storyboard_tools import _clip_size_runs
        from backend_service.routes.storyboard import get_store
        from backend_service.storyboard.ops import run_op

        pid = self.project(shots=2)["projectId"]
        store = get_store()
        ids = [s.id for s in store.load(pid).shots]
        self.assertIsNone(_clip_size_runs(pid, "still", None, False))
        # Every shot at the draft size (the default): pictures first, then draft clips.
        self.assertEqual(_clip_size_runs(pid, "both", None, False), [("still", ids, False), ("clip", ids, True)])
        self.assertEqual(_clip_size_runs(pid, "clip", None, False), [("clip", None, True)])
        run_op(store, pid, store.load(pid).revision, "set_clip_size", {"size": "full"})
        self.assertEqual(_clip_size_runs(pid, "both", None, False), [("both", None, False)])
        self.assertEqual(_clip_size_runs(pid, "clip", [ids[0]], False), [("clip", [ids[0]], False)])

    def test_render_job_output_carries_a_download(self):
        info = self.project(shots=1)
        pid = info["projectId"]
        info = self.call("storyboard_shot", {"action": "import", "project_id": pid, "revision": info["revision"],
                                             "shot_id": info["shots"][0]["id"], "path": str(fake_mp4(self.src / "c.mp4"))})

        def fake_render(plan, progress, cancel_event):
            Path(plan["out_path"]).write_bytes(b"the film")

        with mock.patch("backend_service.storyboard.render_adapter.render", fake_render):
            job = self.call("storyboard_render", {"project_id": pid, "revision": info["revision"], "preview": False})
            done = self.call("wait_for_job", {"job_id": job["jobId"], "timeout_seconds": 10})
        self.assertEqual(done["state"], "done", done)
        self.assertEqual(Path(done["output"]["path"]).read_bytes(), b"the film")  # AA-23: as every other tool
        self.assertNotIn("exact path", "".join(done["notes"]))  # that sentence is for Chat
        self.assertTrue(done["output"]["file"].endswith(".mp4"))
        download = done["output"]["download"]
        fetched = self.client.get(download["url"], headers=self.headers)
        self.assertEqual(fetched.content, b"the film")
        media = self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]["shots"][0]["takes"][0]["clip"]
        folder = self.base / "storyboards" / pid
        self.assertEqual(self.client.get("/api/agent/files", params={"path": str(folder / media)}, headers=self.headers).status_code, 404)
        self.assertEqual(self.client.get("/api/agent/files", params={"path": str(folder / "project.json")}, headers=self.headers).status_code, 404)


    def test_agent_imports_from_outside_the_output_folders_are_refused(self):
        info = self.project(shots=1)
        pid, sid = info["projectId"], info["shots"][0]["id"]
        private = self.base / "elsewhere"
        clip, sound, still = fake_mp4(private / "home.mp4"), fake_wav(private / "x.wav"), png(private / "private.png")
        self.call("storyboard_project", {"action": "export", "project_id": pid})
        outside_bundle = private / "copy.chaosfilm"
        outside_bundle.write_bytes(next((self.base / "storyboards" / pid / "exports").glob("*.chaosfilm")).read_bytes())
        for name, arguments in (
            ("storyboard_shot", {"action": "import", "shot_id": sid, "path": str(still)}),
            ("storyboard_shot", {"action": "import", "shot_id": sid, "path": str(clip)}),
            ("storyboard_shot", {"action": "import", "shot_id": sid, "path": "~/../../etc/hosts"}),
            ("storyboard_audio", {"action": "add", "kind": "music", "path": str(sound)}),
            ("storyboard_audio", {"action": "add", "kind": "music", "path": str(self.src / ".." / "elsewhere" / "x.wav")}),
            ("storyboard_project", {"action": "import", "path": str(outside_bundle)}),
        ):
            text = self.call(name, {"project_id": pid, "revision": info["revision"], **arguments}, error=True)
            self.assertIn("upload_file", text, arguments)
            self.assertIn("upload: handle", text, arguments)
        project = self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]
        self.assertEqual((project["shots"][0]["takes"], project["audio"]), ([], []))

    def test_agent_imports_upload_handles_for_stills_clips_and_sound(self):
        info = self.project(shots=1)
        pid, sid = info["projectId"], info["shots"][0]["id"]
        private = self.base / "elsewhere"
        mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 200
        handles = {}
        for kind, data in (("still", png(private / "a.png").read_bytes()), ("clip", mp4),
                           ("sound", fake_wav(private / "b.wav").read_bytes())):
            response = self.client.post("/api/agent/uploads", content=data, headers=self.headers)
            self.assertEqual(response.status_code, 200, response.text)
            handles[kind] = response.json()["handle"]
        info = self.call("storyboard_shot", {"action": "import", "project_id": pid, "revision": info["revision"],
                                             "shot_id": sid, "path": handles["still"]})
        info = self.call("storyboard_shot", {"action": "import", "project_id": pid, "revision": info["revision"],
                                             "shot_id": sid, "path": handles["clip"]})
        info = self.call("storyboard_audio", {"action": "add", "project_id": pid, "revision": info["revision"],
                                              "kind": "voice", "path": handles["sound"]})
        takes = self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]["shots"][0]["takes"]
        self.assertTrue(takes[0]["still"].endswith(".png") and takes[1]["clip"].endswith(".mp4"))
        self.assertEqual(len(info["audio"]), 1)

    def test_agent_sets_and_clears_a_shots_end_frame(self):
        info = self.project(shots=1)
        pid, sid = info["projectId"], info["shots"][0]["id"]
        still = png(self.src / "last.png")
        info = self.call("storyboard_shot", {"action": "end_image", "project_id": pid, "revision": info["revision"],
                                             "shot_id": sid, "path": str(still)})
        shot = self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]["shots"][0]
        self.assertTrue(shot["endImage"].startswith(f"media/{sid}/end-"), shot["endImage"])
        self.call("storyboard_shot", {"action": "end_image", "project_id": pid, "revision": info["revision"], "shot_id": sid})
        shot = self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]["shots"][0]
        self.assertIsNone(shot["endImage"])

    def test_agent_end_frame_refuses_files_outside_the_output_folders(self):
        info = self.project(shots=1)
        outside = png(self.base / "elsewhere" / "private.png")
        text = self.call("storyboard_shot", {"action": "end_image", "project_id": info["projectId"], "revision": info["revision"],
                                             "shot_id": info["shots"][0]["id"], "path": str(outside)}, error=True)
        self.assertIn("upload: handle", text)

    def get(self, pid):
        return self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]

    def test_agent_sets_the_plan_brief_and_length(self):
        info = self.project(shots=0)
        pid = info["projectId"]
        info = self.call("storyboard_project", {"action": "plan", "project_id": pid, "revision": info["revision"],
                                                "brief": "A calm tea-shop advert", "film_seconds": 30})
        self.assertEqual(self.get(pid)["plan"], {"brief": "A calm tea-shop advert", "filmSeconds": 30.0, "template": "auto"})
        info = self.call("storyboard_project", {"action": "plan", "project_id": pid, "revision": info["revision"], "film_seconds": 0})
        self.assertIsNone(self.get(pid)["plan"]["filmSeconds"])
        info = self.call("storyboard_project", {"action": "undo", "project_id": pid, "revision": info["revision"]})
        self.assertEqual(self.get(pid)["plan"]["filmSeconds"], 30.0)
        self.assertIn("revision", self.call("storyboard_project", {"action": "plan", "project_id": pid, "revision": 1,
                                                                   "brief": "x"}, error=True))
        self.assertIn("brief or film_seconds", self.call("storyboard_project", {"action": "plan", "project_id": pid,
                                                                                "revision": info["revision"]}, error=True))

    def test_agent_adds_a_style_reference_and_trims_its_palette(self):
        info = self.project(shots=0)
        pid = info["projectId"]
        pic = png(self.src / "look.png", (200, 120, 40))
        info = self.call("storyboard_project", {"action": "add_ref", "project_id": pid, "revision": info["revision"],
                                                "kind": "style", "name": "Shop", "description": "warm wood", "images": [str(pic)]})
        ref_id = info["refId"]
        self.assertIn({"id": ref_id, "kind": "style", "name": "Shop", "pictures": 1}, info["cast"])
        style = self.get(pid)["references"]["styles"][0]
        self.assertTrue(style["palette"])
        info = self.call("storyboard_project", {"action": "edit_ref", "project_id": pid, "revision": info["revision"],
                                                "ref_id": ref_id, "palette": ["#112233"]})
        self.assertEqual(self.get(pid)["references"]["styles"][0]["palette"], ["#112233"])
        outside = png(self.base / "elsewhere" / "p.png")
        text = self.call("storyboard_project", {"action": "add_ref", "project_id": pid, "revision": info["revision"],
                                                "kind": "style", "name": "Away", "images": [str(outside)]}, error=True)
        self.assertIn("upload: handle", text)

    def test_agent_sets_how_shots_use_the_style(self):
        info = self.project(shots=0)
        pid = info["projectId"]
        info = self.call("storyboard_project", {"action": "brand", "project_id": pid, "revision": info["revision"],
                                                "style_use": "words"})
        self.assertEqual(self.get(pid)["brand"]["styleUse"], "words")
        # The brand kit is gone (review 2026-12-15): no logo or caption look; an empty call says what it needs.
        for bad in ({"logo": str(png(self.src / "logo.png"))}, {"caption": {"position": "top"}}, {}):
            self.call("storyboard_project", {"action": "brand", "project_id": pid, "revision": info["revision"], **bad},
                      error=True)
        self.assertIsNone(self.get(pid)["brand"]["logo"])
        self.call("storyboard_project", {"action": "undo", "project_id": pid, "revision": info["revision"]})
        self.assertEqual(self.get(pid)["brand"]["styleUse"], "auto")

    def test_plan_and_brand_need_the_generate_scope(self):
        from backend_service.mcp_bridge.scopes import required_scope

        for action in ("plan", "brand", "add_ref", "edit_ref"):
            self.assertEqual(required_scope("storyboard_project", {"action": action}), "generate")

    def test_agent_pauses_and_resumes_a_batch(self):
        import threading

        info = self.project(shots=2)
        pid = info["projectId"]
        release = threading.Event()

        class Slow(FakeGenerators):
            def make_still(inner, shot, project):  # noqa: N805
                release.wait(5)
                return super().make_still(shot, project)

        with mock.patch("backend_service.storyboard.generators.studio_generators", fake_wiring(Slow(self.src))):
            job = self.call("storyboard_generate", {"project_id": pid, "revision": info["revision"], "what": "still"})
            project = self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]
            bid = project["batches"][-1]["id"]
            self.assertTrue(self.call("storyboard_batch", {"action": "pause", "project_id": pid, "batch_id": bid})["pausing"])
            release.set()
            done = self.call("wait_for_job", {"job_id": job["jobId"], "timeout_seconds": 10})
            self.assertEqual(done["output"]["state"], "paused")
            status = self.call("storyboard_batch", {"action": "status", "project_id": pid, "batch_id": bid})
            self.assertEqual(status["progress"]["remainingSteps"], 1)
            self.assertIn("not running", self.call("storyboard_batch", {"action": "pause", "project_id": pid, "batch_id": bid},
                                                   error=True))
            again = self.call("storyboard_batch", {"action": "resume", "project_id": pid, "batch_id": bid,
                                                   "revision": status["revision"]})
            done = self.call("wait_for_job", {"job_id": again["jobId"], "timeout_seconds": 10})
        self.assertEqual(done["output"]["state"], "done")
        self.assertIn("Unknown batch", self.call("storyboard_batch", {"action": "status", "project_id": pid, "batch_id": "b_nope0000"},
                                                 error=True))

    def test_agent_gives_the_shots_their_vocal_slices(self):
        from backend_service.storyboard import song as song_module
        from backend_service.storyboard.ffmpeg_bin import ffmpeg_exe

        try:
            ffmpeg_exe()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        info = self.project(shots=2)
        pid = info["projectId"]
        found = {"seconds": 12.0, "bpm": None, "beats": [], "rough": True, "note": "rough", "sections": []}
        from tests.test_storyboard_song import song_samples, write_wav

        real = write_wav(self.src / "song.wav", song_samples(seconds=12.0, split=6.0))
        with mock.patch.object(song_module, "analyse", return_value=found):
            info = self.call("storyboard_song", {"action": "attach", "project_id": pid, "revision": info["revision"],
                                                 "path": str(real)})
        outside = self.base / "elsewhere.wav"
        fake_wav(outside)
        self.assertIn("output folders", self.call("storyboard_song", {"action": "vocals", "project_id": pid,
                                                                       "revision": info["revision"], "path": str(outside)},
                                                  error=True))
        out = self.call("storyboard_song", {"action": "vocals", "project_id": pid, "revision": info["revision"]})
        self.assertEqual((out["vocals"]["source"], out["vocals"]["attached"]), ("song", 2))

    def test_agent_attaches_a_song_and_cuts_to_it(self):
        from backend_service.storyboard import song as song_module

        info = self.project(shots=1)
        pid = info["projectId"]
        found = {"seconds": 12.0, "bpm": 120.0, "beats": [k * 0.5 for k in range(24)], "rough": True, "note": "rough",
                 "sections": [{"start": 0.0, "end": 6.0, "label": "A", "energy": 0.2},
                              {"start": 6.0, "end": 12.0, "label": "B", "energy": 1.0}]}
        outside = self.base / "elsewhere.wav"
        fake_wav(outside)
        self.assertIn("output folders", self.call("storyboard_song", {"action": "attach", "project_id": pid,
                                                                       "revision": info["revision"], "path": str(outside)}, error=True))
        with mock.patch.object(song_module, "analyse", return_value=found):
            info = self.call("storyboard_song", {"action": "attach", "project_id": pid, "revision": info["revision"],
                                                 "path": str(fake_wav(self.src / "song.wav")), "title": "Tune"})
        self.assertEqual(info["song"]["bpm"], 120.0)
        got = self.call("storyboard_song", {"action": "get", "project_id": pid})
        self.assertEqual((got["song"]["title"], got["song"]["beats"]), ("Tune", 24))
        info = self.call("storyboard_song", {"action": "edit", "project_id": pid, "revision": got["revision"],
                                             "lyrics": ["one", "two"]})
        plan = self.call("storyboard_song", {"action": "cut_plan", "project_id": pid, "max_shot_seconds": 3})
        self.assertAlmostEqual(sum(s["seconds"] for s in plan["shots"]), 12.0, places=2)
        applied = self.call("storyboard_song", {"action": "cut_plan", "project_id": pid, "max_shot_seconds": 3, "apply": True,
                                                "revision": info["revision"]})
        self.assertEqual(len(applied["shots"]), len(plan["shots"]))
        short = self.call("storyboard_song", {"action": "cut_plan", "project_id": pid, "max_shot_seconds": 3, "seconds": 6})
        self.assertAlmostEqual(sum(s["seconds"] for s in short["shots"]), 6.0, places=2)  # S-P: a length for a short ad
        from backend_service.storyboard import lyrics

        with mock.patch.object(lyrics, "speech_status", return_value=(False, "not installed")):
            self.assertIn("not installed", self.call("storyboard_song", {"action": "lyric_captions", "project_id": pid,
                                                                          "revision": applied["revision"], "timing": "speech"}, error=True))
            job = self.call("storyboard_song", {"action": "lyric_captions", "project_id": pid, "revision": applied["revision"]})
            done = self.call("wait_for_job", {"job_id": job["jobId"], "timeout_seconds": 10})
        self.assertEqual(done["output"]["timing"], "sections")
        self.assertEqual(done["output"]["captions"], 2)
        removed = self.call("storyboard_song", {"action": "remove", "project_id": pid, "revision": done["output"]["revision"]})
        self.assertEqual(removed["audio"], [])

    def test_batch_and_song_scopes(self):
        from backend_service.mcp_bridge.scopes import lowest_scope, required_scope, starts_job

        self.assertEqual(required_scope("storyboard_batch", {"action": "status"}), "read")
        self.assertEqual(required_scope("storyboard_batch", {"action": "resume"}), "generate")
        self.assertEqual(required_scope("storyboard_song", {"action": "get"}), "read")
        self.assertEqual(required_scope("storyboard_song", {"action": "cut_plan", "apply": True}), "generate")
        self.assertEqual(lowest_scope("storyboard_song"), "read")
        self.assertTrue(starts_job("storyboard_batch", {"action": "resume"}))
        self.assertFalse(starts_job("storyboard_batch", {"action": "pause"}))
        self.assertTrue(starts_job("storyboard_song", {"action": "lyric_captions"}))


if __name__ == "__main__":
    unittest.main()
