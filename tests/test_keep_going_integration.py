"""Keep going (FU-191) for a project lead (D0230) through the real path: the lead's routes, then whole runs driven
by a scripted stub model with the real controller, the real studio tools and a real Storyboard project on a
throwaway folder. The stub hits a tool error, runs into the step limit, claims it is done too soon, asks the owner
a question, tries to change the film's size, and finally finishes."""

import json
import os
import re
import tempfile
import time
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service import keep_going
from backend_service.helpers import chat_room
from backend_service.keep_going import adapters as kg_adapters
from backend_service.keep_going.project_state import FilmState
from backend_service.state import ChaosEngineState
from backend_service.storyboard.models import BatchRecord, BatchResult
from backend_service.storyboard.ops import run_op
from backend_service.storyboard.store import default_store
from backend_service.tools import studio_gate
from tests.lead_helpers import installed_models, lead_sid, make_project
from tests.test_backend_service import fake_library, fake_system_snapshot, make_test_client
from tests.storyboard_fixtures import FakeGenerators
from tests.test_chat_studio_tools import ScriptedRuntime, call, result
from tests.test_storyboard_routes import fake_wiring


class StubModel(ScriptedRuntime):
    """Answers each agent step from ``script(step, history)``; the history holds this turn's tool results."""

    def __init__(self, script):
        super().__init__()
        self.script = script
        self.steps = 0
        self.prompts = []

    def generate(self, **kwargs):
        self.steps += 1
        if kwargs.get("prompt"):
            self.prompts.append(kwargs["prompt"])
        return self.script(self, kwargs.get("history") or [])


def last_tool(history):
    for message in reversed(history):
        if message.get("role") == "tool":
            return str(message.get("text") or "")
    return None


class Harness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(root / "boards")})
        self.env.start()
        self.models = installed_models()
        self.models.start()
        self.root = root
        self.state = self.make_state()
        self.client = make_test_client(self.state)
        self.client.post("/api/models/load", json={"modelRef": "google/gemma-4-E4B-it", "modelName": "Gemma",
                                                   "source": "catalog", "backend": "mock"})
        self.film = make_project("Bakery ad")
        self.pid = self.film.id
        self.sid = lead_sid(self.film)
        self.lead = f"/api/storyboard/projects/{self.pid}/lead"

    def tearDown(self):
        run = keep_going.for_state(self.state).get(self.sid)
        if run is not None and run.state in ("armed", "running", "waiting"):
            keep_going.for_state(self.state).stop(self.sid)
        # A turn still going, or about to start, is another project's working lead to the next test (409).
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and (
                left := [t for t in threading.enumerate() if t.name.startswith(("keep-going-", "chat-turn-"))]):
            left[0].join(0.2)
        self.models.stop()
        self.env.stop()
        self.tmp.cleanup()

    def make_state(self):
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot, library_provider=fake_library,
            settings_path=self.root / "settings.json", benchmarks_path=self.root / "benchmarks.json",
            chat_sessions_path=self.root / "chat-sessions.json")
        state.runtime = StubModel(lambda model, history: result("ok"))
        return state

    def use(self, script):
        """Swap the stub model's script; the chat model stays loaded, as the lead needs it."""
        loaded = self.state.runtime.loaded_model
        self.state.runtime = StubModel(script)
        self.state.runtime.loaded_model = loaded

    def app_request(self, client=None):
        return SimpleNamespace(app=(client or self.client).app)

    def start(self, **body):
        response = self.client.post(f"{self.lead}/start", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["run"]

    def status(self):
        return self.client.get(f"/api/chat/keepgoing/{self.sid}").json()["run"]

    def wait_stopped(self, timeout=20.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            run = self.status()
            if run and run["state"] == "stopped" and not run["turnRunning"]:
                return run
            time.sleep(0.05)
        self.fail(f"run did not stop: {self.status()}")

    def send(self, prompt, **body):
        """The owner's message, on the streaming route so the test has the whole turn when it returns."""
        response = self.client.post("/api/chat/generate/stream",
                                    json={"sessionId": self.sid, "prompt": prompt, "maxTokens": 1024, **body})
        return response.text

    def messages(self):
        return next(s for s in self.state.chat_sessions if s["id"] == self.sid)["messages"]

    def project(self):
        return default_store().load(self.pid)


def slow(model, history):
    time.sleep(0.3)
    return result("ok")


class RouteTests(Harness):
    def test_start_runs_at_once_and_is_idempotent(self):
        self.use(slow)
        self.assertIsNone(self.status())
        first = self.start(grant="auto", hours=3)
        self.assertEqual((first["state"], first["projectId"], first["grant"]["mode"]), ("running", self.pid, "auto"))
        self.assertLessEqual(first["grant"]["secondsLeft"], 3 * 3600)
        self.assertIn("Finish the film", first["goal"])  # no brief saved: the film goes on from what is missing
        again = self.start(grant="manual")
        self.assertEqual((again["runId"], again["grant"]["mode"]), (first["runId"], "auto"))
        # Stop only once the first turn has put its message in: a slow runner (Windows CI) can be stopped before.
        deadline = time.monotonic() + 10.0
        while not self.messages() and time.monotonic() < deadline:
            time.sleep(0.05)
        stopped = self.client.post(f"{self.lead}/stop").json()["run"]
        self.assertEqual((stopped["state"], stopped["stopCode"], stopped["grant"]), ("stopped", "user_stopped", None))
        self.assertTrue(stopped["resumable"])
        # The first step is the app's own message: nothing waits for a brief from the owner.
        first_message = self.messages()[0]
        self.assertEqual((first_message["role"], first_message["keepGoing"]["why"]), ("user", "start"))
        self.assertIn("The owner pressed Start", first_message["text"])

    def test_bad_requests(self):
        self.assertEqual(self.client.post("/api/storyboard/projects/nosuchproject/lead/start", json={}).status_code, 404)
        self.assertEqual(self.client.post(f"{self.lead}/start", json={"hours": 13}).status_code, 422)
        self.assertEqual(self.client.post(f"{self.lead}/message", json={"text": ""}).status_code, 422)
        # A chat thread's run can no longer be started, carried on or switched off from Chat.
        for gone in ("start", "resume", "studio-off"):
            self.assertIn(self.client.post(f"/api/chat/keepgoing/{self.sid}/{gone}", json={}).status_code, (404, 405))

    def test_start_needs_a_loaded_chat_model_and_says_so(self):
        self.state.runtime.loaded_model = None
        response = self.client.post(f"{self.lead}/start", json={})
        self.assertEqual(response.status_code, 409)
        self.assertIn("No chat model is loaded", json.dumps(response.json()))
        self.assertIsNone(self.status())

    def test_one_lead_works_at_a_time(self):
        self.use(slow)
        self.start()
        other = make_project("Second film")
        response = self.client.post(f"/api/storyboard/projects/{other.id}/lead/start", json={})
        self.assertEqual(response.status_code, 409)
        self.assertIn("another project", json.dumps(response.json()))

    def test_deleting_the_project_drops_the_run_and_the_thread(self):
        self.use(slow)
        self.start()
        self.client.post(f"{self.lead}/stop")
        self.wait_stopped()
        gone = self.client.delete(f"/api/storyboard/projects/{self.pid}", params={"revision": self.project().revision})
        self.assertEqual(gone.status_code, 200, gone.text)
        self.assertIsNone(keep_going.for_state(self.state).get(self.sid))
        self.assertFalse([s for s in self.state.chat_sessions if s["id"] == self.sid])

    def test_the_lead_thread_is_read_from_its_project_and_listed_nowhere_else(self):
        opened = self.client.post(self.lead).json()
        self.assertEqual((opened["sessionId"], opened["messages"], opened["run"]), (self.sid, [], None))
        self.send("What is in the film?")
        read = self.client.get(self.lead).json()
        self.assertEqual([m["role"] for m in read["messages"]], ["user", "assistant"])
        self.assertIsNone(self.client.get(self.lead, params={"have": 2}).json()["messages"])  # nothing new
        self.assertNotIn(self.sid, [s["id"] for s in self.client.get("/api/workspace").json()["chatSessions"]])
        self.assertEqual(self.client.get("/api/storyboard/lead-status").json()["projects"], {})

    def test_a_fresh_thread_keeps_the_old_one_hidden_and_the_film(self):
        self.send("Hello")
        fresh = self.client.post(f"{self.lead}/fresh").json()
        self.assertEqual(fresh["messages"], [])
        ids = [s["id"] for s in self.state.chat_sessions]
        self.assertTrue(any(i.startswith(f"archive-lead-{self.pid}-") for i in ids))
        self.assertEqual(self.client.get("/api/workspace").json()["chatSessions"], [])
        self.assertEqual(self.project().name, "Bakery ad")


class ScriptedRunTests(Harness):
    def revision(self):
        return self.project().revision

    def test_a_whole_run_errors_hits_the_step_limit_claims_done_and_finishes(self):
        turn = {"n": 1}

        def script(model, history):
            tool_text = last_tool(history)
            n = turn["n"]
            if n == 1:  # the first step: a stale revision, then give up
                if tool_text is None:
                    return result("", [call("storyboard_shot", {"action": "add", "project_id": self.pid,
                                                                 "revision": 99, "fields": {"title": "Open"}}, "c1")])
                turn["n"] = 2
                return result("That failed.")
            if n == 2:  # nudge 2: reads the project until the step limit ends the turn
                model.reads = getattr(model, "reads", 0) + 1
                if model.reads >= 30:
                    turn["n"] = 3
                return result("", [call("storyboard_project", {"action": "get", "project_id": self.pid},
                                        f"g{model.reads}")])
            if n == 3:  # nudge 3: real progress, then claims it is done
                if tool_text is None:
                    return result("", [call("storyboard_shot", {"action": "add", "project_id": self.pid,
                                                                 "revision": self.revision(), "fields": {"title": "Open"}}, "c3")])
                turn["n"] = 4
                return result("The film is finished.")
            turn["n"] = n + 1
            return result("Rendered. The film is ready.")

        self.use(script)
        real_reader = kg_adapters.read_film_state

        def reader(pid):
            film = real_reader(pid)
            if film is not None and turn["n"] >= 5:  # pretend the clips, music and render came in on the last turn
                return FilmState(project_id=film.project_id, name=film.name, revision=film.revision, shots=film.shots,
                                 takes=film.shots, music=True, render="done", render_finished_at=time.time())
            return film

        with mock.patch.object(kg_adapters, "read_film_state", reader):
            self.start(grant="auto", hours=6)
            run = self.wait_stopped()
        self.assertEqual(run["stopCode"], "complete", run)
        self.assertEqual(run["nudges"], 4)
        self.assertEqual(run["projectId"], self.pid)
        nudges = [m for m in self.messages() if m["role"] == "user" and m.get("keepGoing")]
        self.assertEqual([m["keepGoing"]["nudge"] for m in nudges], [1, 2, 3, 4])
        self.assertEqual([m["keepGoing"]["why"] for m in nudges], ["start", "error", "cap", "claimed"])
        texts = [m["text"] for m in nudges]
        self.assertTrue(all(t.startswith("Keep going (automatic message") for t in texts))
        self.assertIn('Project "Bakery ad"', texts[0])
        self.assertIn("Last error (storyboard_shot): The project is at revision", texts[1])
        self.assertIn("Your last turn stopped at the step limit.", texts[2])
        self.assertIn("The project is not finished yet.", texts[3])
        self.assertEqual(self.messages()[-1]["role"], "assistant")
        # The step limit is followed by the next step, and its notice is never shown.
        self.assertFalse([m for m in self.messages() if "Reached maximum tool-use iterations" in str(m.get("text"))])
        self.assertEqual(self.client.get("/api/storyboard/lead-status").json()["projects"], {})  # finished: no word

    def test_cap_reached_and_no_progress(self):
        self.use(lambda model, history: result("Working on it."))
        controller = keep_going.for_state(self.state)
        controller.start(self.sid, cap=2, app_request=self.app_request(), project_id=self.pid, goal="Make a film.")
        run = self.wait_stopped()
        self.assertEqual((run["stopCode"], run["nudges"]), ("cap_reached", 2))
        self.assertEqual(self.client.get("/api/storyboard/lead-status").json()["projects"], {self.pid: "paused"})
        controller.resume(self.sid, cap=10, app_request=self.app_request())
        run = self.wait_stopped()
        self.assertEqual(run["stopCode"], "no_progress")

    def test_a_lead_that_repeats_itself_stops_reading_its_own_replies(self):
        """A lead copied its old "the pack is missing" reply for as long as it could see it (2026-12-14)."""
        seen = []

        def script(model, history):
            seen.append([str(m.get("text") or "") for m in history])
            return result("The music pack is missing.")

        self.use(script)
        self.start(grant="auto", hours=2)
        self.assertEqual(self.wait_stopped()["stopCode"], "no_progress")
        self.assertTrue(len(seen) >= 3 and all("The music pack is missing." not in texts for texts in seen), seen)
        self.assertTrue(any("Bakery ad" in m["text"] for m in self.messages() if m.get("keepGoing")))
        count = len(seen)
        keep_going.for_state(self.state).resume(self.sid, app_request=self.app_request())
        self.wait_stopped()
        self.assertNotIn("The music pack is missing.", seen[count])  # nor after Carry on
        self.assertEqual(sum(m["text"] == "The music pack is missing." for m in self.messages()), len(seen))  # on screen

    def test_a_question_stops_for_the_owner_and_their_answer_carries_on(self):
        asked = {"n": 0}

        def script(model, history):
            asked["n"] += 1
            return result("Should the title be blue or red?" if asked["n"] == 1 else "Working on it.")

        self.use(script)
        self.start(grant="auto", hours=2)
        run = self.wait_stopped()
        self.assertEqual((run["stopCode"], run["nudges"]), ("asked_owner", 1))
        self.assertIn("blue or red?", run["stopDetail"])
        self.assertEqual(self.client.get("/api/storyboard/lead-status").json()["projects"], {self.pid: "needsYou"})
        answered = self.client.post(f"{self.lead}/message", json={"text": "Blue."})
        self.assertEqual(answered.status_code, 200, answered.text)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and self.status()["nudges"] < 2:
            time.sleep(0.05)
        run = self.wait_stopped()
        self.assertGreaterEqual(run["nudges"], 2)  # the answer carried the run on, on the grant chosen at Start
        self.assertEqual(run["stopCode"], "no_progress")
        self.assertIn("Blue.", [m["text"] for m in self.messages() if m["role"] == "user"])

    def test_a_format_change_is_refused_and_the_run_stops_for_the_owner(self):
        before = self.project().defaults

        def script(model, history):
            if last_tool(history) is None:
                return result("", [call("storyboard_project", {
                    "action": "edit", "project_id": self.pid, "revision": self.revision(),
                    "fields": {"defaults": {"width": 640, "height": 360, "videoModel": "some/other-model"}}}, "f1")])
            return result("The clips do not fit at this size. I have stopped.")

        self.use(script)
        self.start(grant="auto", hours=2)
        run = self.wait_stopped()
        self.assertEqual(run["stopCode"], "needs_owner", run)
        self.assertTrue(run["stopDetail"].startswith("format:"))
        after = self.project().defaults
        self.assertEqual((after.width, after.height, after.videoModel), (before.width, before.height, before.videoModel))
        self.assertEqual(self.client.get("/api/storyboard/lead-status").json()["projects"], {self.pid: "needsYou"})

    def test_another_project_and_a_new_project_are_out_of_reach(self):
        other = make_project("Not yours")
        seen = []

        def script(model, history):
            tool_text = last_tool(history)
            if tool_text is not None:
                seen.append(tool_text)
            if len(seen) == 0:
                return result("", [call("storyboard_shot", {"action": "add", "project_id": other.id, "revision": 1,
                                                             "fields": {"title": "Mine now"}}, "o1")])
            if len(seen) == 1:
                return result("", [call("storyboard_project", {"action": "create", "name": "Sequel"}, "o2")])
            return result("I will stay in this project.")

        self.use(script)
        self.assertNotIn("create", str(self.client.post(self.lead).json()))
        self.start()
        self.wait_stopped()
        from backend_service.storyboard.store import default_store

        self.assertEqual(len(default_store().list()), 2)
        self.assertEqual(default_store().load(other.id).shots, [])
        self.assertIn("is not yours", seen[0])
        self.assertIn("do not make another", seen[1])

    def test_a_user_message_stops_the_run_and_its_turn_runs(self):
        hold = {"wait": True}

        def script(model, history):
            if "automatic message" in (model.prompts[-1] if model.prompts else "") and hold["wait"]:
                time.sleep(0.3)
            return result("ok")

        self.use(script)
        self.start()
        time.sleep(0.1)
        self.send("Stop, make it a poster instead.")
        run = self.wait_stopped()
        self.assertEqual(run["stopCode"], "user_message")
        self.assertTrue(run["resumable"])  # Carry on hands the film back
        texts = [m["text"] for m in self.messages() if m["role"] == "user"]
        self.assertIn("Stop, make it a poster instead.", texts)
        deadline = time.monotonic() + 5
        while studio_gate.turn_running(self.sid) and time.monotonic() < deadline:
            time.sleep(0.05)
        messages = self.messages()
        for index, message in enumerate(messages):  # every nudge keeps its own reply right after it
            if message.get("keepGoing"):
                self.assertEqual(messages[index + 1]["role"], "assistant", [m["role"] for m in messages])
        self.assertEqual(messages[-1]["role"], "assistant")

    def test_a_plain_message_on_a_thread_with_no_settings_yet_is_answered(self):
        # A lead's thread starts without the chat settings a turn stores in it. The launch preferences have no
        # speculative decoding or tree budget either, so reading them there was a KeyError (a 500).
        from backend_service.lead import service

        service.ensure(self.state, self.film)
        reply = self.client.post("/api/chat/generate", json={"sessionId": self.sid, "prompt": "Hello"})
        self.assertEqual(reply.status_code, 200, reply.text)

    def test_a_non_streaming_message_stops_a_run(self):
        # FU-194: the non-streaming route stops an active run like the streaming one does.
        self.use(slow)
        self.start()
        reply = self.client.post("/api/chat/generate", json={"sessionId": self.sid, "prompt": "Stop, a poster instead."})
        self.assertEqual(reply.status_code, 200, reply.text)
        run = self.wait_stopped()
        self.assertEqual((run["state"], run["stopCode"]), ("stopped", "user_message"))

    def test_a_chat_message_cannot_swap_the_model_under_a_working_lead(self):
        self.use(slow)
        chat = self.client.post("/api/chat/sessions", json={"title": "t"}).json()["session"]
        self.start()
        with mock.patch.object(self.state, "load_model") as load:
            response = self.client.post("/api/chat/generate/stream", json={
                "sessionId": chat["id"], "prompt": "hi", "modelRef": "some/other-model", "modelName": "Other",
                "source": "catalog", "backend": "llama.cpp"})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertIn("Do the rest is working with ", response.text)
        self.assertNotIn(" lead", response.text)
        load.assert_not_called()

    def test_restart_shows_carry_on_and_never_restarts_by_itself(self):
        self.use(slow)
        self.start()
        # A second app on the same data folder (the restart): the run comes back stopped, to be carried on.
        state2 = self.make_state()
        client2 = make_test_client(state2)
        run = client2.get(f"/api/chat/keepgoing/{self.sid}").json()["run"]
        self.assertEqual((run["state"], run["stopCode"], run["resumable"], run["grant"]), ("stopped", "app_restart", True, None))
        self.assertEqual(client2.get("/api/storyboard/lead-status").json()["projects"], {self.pid: "paused"})
        state2.runtime = StubModel(slow)
        client2.post("/api/models/load", json={"modelRef": "google/gemma-4-E4B-it", "modelName": "Gemma",
                                               "source": "catalog", "backend": "mock"})
        time.sleep(0.3)
        self.assertEqual(state2.runtime.steps, 0)  # nothing by itself
        resumed = client2.post(f"{self.lead}/start", json={"grant": "auto", "hours": 1}).json()["run"]
        self.assertIn(resumed["state"], ("running", "waiting", "stopped"))
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            r = client2.get(f"/api/chat/keepgoing/{self.sid}").json()["run"]
            if r["state"] == "stopped" and not r["turnRunning"]:
                break
            time.sleep(0.05)
        texts = [m["text"] for m in next(s for s in state2.chat_sessions if s["id"] == self.sid)["messages"]
                 if m.get("keepGoing")]
        self.assertTrue(any("Resuming after a pause" in t and "The brief, as the user gave it" in t for t in texts), texts)
        keep_going.for_state(state2).stop(self.sid)


class PausedBatchTests(Harness):
    """The app closed in the middle of a batch: the run's next step is to resume it, and the lead can."""

    def setUp(self):
        super().setUp()
        (self.root / "src").mkdir()
        wiring = mock.patch("backend_service.storyboard.generators.studio_generators",
                            fake_wiring(FakeGenerators(self.root / "src")))
        wiring.start()
        self.addCleanup(wiring.stop)
        store = default_store()
        project = run_op(store, self.pid, self.film.revision, "add_shot",
                         {"title": "One", "stillPrompt": "a loaf", "seconds": 3})
        steps = [BatchResult(shotId=project.shots[0].id, kind=kind) for kind in ("still", "clip")]

        def paused(p, folder):
            p.batches = [BatchRecord(id="b1", what="both", state="paused", pauseReason="restart", createdAt=1, results=steps)]

        store.mutate(self.pid, project.revision, paused, "x", reversible=False)

    def test_a_run_resumes_the_batch_by_following_its_next_step(self):
        answers = []

        def script(model, history):
            """Does what the app's message says, word for word, then waits for the job it gets."""
            answer = last_tool(history)
            if answer is None:
                step = re.search(r"storyboard_batch action resume, project_id (\S+), batch_id (\S+), revision (\d+)",
                                 model.prompts[-1])
                if step is None:
                    return result("Nothing to resume.")
                return result("", [call("storyboard_batch", {"action": "resume", "project_id": step[1],
                                                             "batch_id": step[2], "revision": int(step[3])}, "r1")])
            answers.append(answer)
            job = re.search(r'"jobId":"([^"]+)"', answer)
            if job and len(answers) == 1:
                return result("", [call("wait_for_job", {"job_id": job[1]}, "w1")])
            return result("The shot is made.")

        self.use(script)
        self.start(grant="auto", hours=1)
        run = self.wait_stopped()
        self.assertNotIn("Error", answers[0] if answers else "Error: never resumed")
        project = self.project()
        self.assertEqual((project.batches[-1].state, project.batches[-1].resumes), ("done", 1))
        self.assertTrue(project.shots[0].active().clip)
        self.assertNotEqual(run["stopCode"], "repeated_error")

    def test_the_plan_card_says_what_a_resume_makes(self):
        item = studio_gate.plan_item(call("storyboard_batch", {"action": "resume", "project_id": self.pid,
                                                               "batch_id": "b1", "revision": 3}, "r1"), self.state)
        self.assertEqual((item["kind"], item["tool"], item["shots"]), ("storyboard", "storyboard_batch", 1))
        self.assertEqual([row["title"] for row in item["estimate"]["shots"]], ["One"])


class DeletedProjectTests(Harness):
    """However a project is deleted, its lead's run and threads go with it and stay gone."""

    def by_route(self):
        return self.client.delete(f"/api/storyboard/projects/{self.pid}", params={"revision": self.project().revision})

    def by_cleanup(self):
        return self.client.post("/api/cleanup/delete", json={"projects": [self.pid]})

    def by_bridge(self):
        from backend_service.mcp_bridge.storyboard_tools import storyboard_project
        from backend_service.mcp_bridge.tools import make_context

        storyboard_project(make_context(self.app_request()),
                           {"action": "delete", "project_id": self.pid, "revision": self.project().revision})

    def gone(self):
        return keep_going.for_state(self.state).get(self.sid) is None and not [
            s for s in self.state.chat_sessions if self.pid in s["id"]]

    def test_every_way_to_delete_it(self):
        for delete in (self.by_route, self.by_cleanup, self.by_bridge):
            with self.subTest(delete=delete.__name__):
                self.film = make_project("Bakery ad")
                self.pid, self.sid = self.film.id, lead_sid(self.film)
                self.lead = f"/api/storyboard/projects/{self.pid}/lead"
                self.use(slow)
                self.start()
                self.client.post(f"{self.lead}/stop")
                self.wait_stopped()
                self.assertFalse(self.gone())
                delete()
                self.assertTrue(self.gone())

    def test_a_turn_that_ends_after_the_delete_does_not_bring_the_thread_back(self):
        hold = threading.Event()
        self.addCleanup(hold.set)
        self.use(lambda model, history: hold.wait() and result("ok"))
        self.start()
        deadline = time.monotonic() + 60  # the first turn starts on its own thread: the delete must find it in flight
        while not studio_gate.turn_running(self.sid) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(self.by_route().status_code, 200)
        self.assertTrue(studio_gate.turn_running(self.sid))
        hold.set()
        deadline = time.monotonic() + 60
        while studio_gate.turn_running(self.sid) and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.2)
        self.assertTrue(self.gone())


class KeptMessageTests(Harness):
    """What the owner writes while the chat model is out for a render is kept, and the lead reads it when it is back."""

    def setUp(self):
        super().setUp()
        self.room = chat_room.for_state(self.state)
        self.room.threaded = False

    def away(self):
        self.loaded = self.state.runtime.loaded_model
        self.state.runtime.loaded_model = None
        self.room.fields, self.room.phase = {"modelRef": "x"}, "away"

    def back(self):
        self.state.runtime.loaded_model = self.loaded
        self.room.fields = self.room.phase = None

    def wait_for(self, check, timeout=10.0):
        deadline = time.monotonic() + timeout
        while not check():
            self.assertLess(time.monotonic(), deadline, self.status())
            time.sleep(0.05)

    def say(self, text):
        answer = self.client.post(f"{self.lead}/message", json={"text": text})
        self.assertEqual(answer.status_code, 200, answer.text)
        return answer.json()

    def owner_words(self):
        return [m["text"] for m in self.messages() if m["role"] == "user" and not m.get("keepGoing")]

    def ask_then_rest(self):
        """The lead starts a render and ends on a question; the render then takes the chat model's memory."""
        self.use(lambda model, history: result("Blue or red?" if model.steps == 1 else "Going on."))
        self.start(grant="auto", hours=2)
        self.assertEqual(self.wait_stopped()["stopCode"], "asked_owner")
        self.away()

    def test_an_answer_sent_while_the_model_is_away_carries_the_run_on_when_it_is_back(self):
        self.ask_then_rest()
        sent = self.say("Blue.")
        self.assertEqual([m["text"] for m in sent["kept"]], ["Blue."])
        self.assertEqual(self.client.get("/api/storyboard/lead-status").json()["projects"], {self.pid: "working"})
        self.say("And a longer title.")
        time.sleep(0.8)
        run = self.status()
        self.assertEqual((run["stopCode"], run["nudges"]), ("asked_owner", 1))  # nothing is spent while it waits
        self.assertEqual(self.owner_words(), [])
        self.back()
        self.wait_for(lambda: self.status()["nudges"] >= 2)
        self.assertEqual(self.owner_words(), ["Blue.\n\nAnd a longer title."])
        self.assertEqual(self.client.get(self.lead).json()["kept"], [])
        run = self.wait_stopped()
        self.assertEqual(run["stopCode"], "no_progress")  # on the grant from Start: no card was waited for

    def test_a_message_to_a_working_lead_pauses_it_when_the_model_is_back(self):
        self.use(slow)
        self.start(grant="auto", hours=2)
        self.wait_for(lambda: self.status()["turnRunning"])
        self.away()
        self.wait_for(lambda: not self.status()["turnRunning"])
        self.say("Make it night.")
        self.assertIn(self.status()["state"], ("running", "waiting"))
        self.back()
        self.wait_for(lambda: self.status()["stopCode"] == "user_message")
        self.wait_for(lambda: self.owner_words() == ["Make it night."])

    def test_a_restart_of_the_app_keeps_it(self):
        self.ask_then_rest()
        self.say("Blue.")
        state2 = self.make_state()
        state2.runtime.loaded_model = self.loaded
        client2 = make_test_client(state2)
        self.assertEqual([m["text"] for m in client2.get(self.lead).json()["kept"]], ["Blue."])  # the screen is open again
        read = lambda: [m["text"] for s in state2.chat_sessions if s["id"] == self.sid  # noqa: E731
                        for m in s["messages"] if m["role"] == "user" and not m.get("keepGoing")]
        # B1529: the second app's kept message goes out on threads of its own, which write the chat sessions into
        # this test's folder: the sender (until "kept" is cleared and saved) and the turn it started. Wait for both,
        # or the folder can be removed while one is still writing.
        kept = lambda: any(s.get("kept") for s in state2.chat_sessions if s["id"] == self.sid)  # noqa: E731
        self.wait_for(lambda: read() == ["Blue."] and not kept())
        with state2._lock:  # noqa: SLF001 - the sender saves under this lock
            pass
        keep_going.for_state(state2).stop(self.sid)
        for thread in threading.enumerate():
            if thread.name in (f"chat-turn-{self.sid}", f"keep-going-{self.sid}", f"keep-going-wait-{self.sid}"):
                thread.join(10)

    def test_a_fresh_thread_takes_it_along_and_a_deleted_project_does_not_bring_it_back(self):
        self.ask_then_rest()
        self.say("Blue.")
        fresh = self.client.post(f"{self.lead}/fresh").json()
        self.assertEqual([m["text"] for m in fresh["kept"]], ["Blue."])
        self.client.delete(f"/api/storyboard/projects/{self.pid}", params={"revision": self.project().revision})
        self.back()
        time.sleep(1.0)
        self.assertEqual([s["id"] for s in self.state.chat_sessions if "lead-" in s["id"]], [])

    def test_the_owners_words_stay_when_the_turn_fails(self):
        def script(model, history):
            raise RuntimeError("the engine went away")

        self.start()
        self.wait_stopped()
        self.state.chat_sessions[0]["messages"] = []
        self.use(script)
        self.say("Make it night.")
        self.wait_for(lambda: not studio_gate.turn_running(self.sid))
        thread = self.messages()
        self.assertEqual([m["role"] for m in thread], ["user", "assistant"])  # the roles still alternate
        self.assertEqual(thread[0]["text"], "Make it night.")
        self.assertIn("the engine went away", thread[1]["text"])


class NeverStartedTests(Harness):
    def test_a_message_before_the_first_start_says_so_and_makes_no_thread(self):
        for loaded in (self.state.runtime.loaded_model, None):
            with self.subTest(loaded=loaded is not None):
                self.state.runtime.loaded_model = loaded
                answer = self.client.post(f"{self.lead}/message", json={"text": "Hello"})
                self.assertEqual(answer.status_code, 409)
                self.assertIn("Press Do the rest for me in this project first", answer.text)
                self.assertEqual(self.state.chat_sessions, [])

    def test_a_started_lead_with_no_model_loaded_says_that(self):
        self.client.post(self.lead)
        self.state.chat_sessions[0]["messages"] = [{"role": "user", "text": "x"}]
        self.state.runtime.loaded_model = None
        answer = self.client.post(f"{self.lead}/message", json={"text": "Hello"})
        self.assertEqual(answer.status_code, 409)
        self.assertIn("No chat model is loaded", answer.text)


class OneLeadTests(Harness):
    def setUp(self):
        super().setUp()
        self.other = make_project("Second film")
        self.controller = keep_going.for_state(self.state)

    def tearDown(self):
        self.controller.stop(lead_sid(self.other))
        super().tearDown()

    def start_other(self):
        return self.client.post(f"/api/storyboard/projects/{self.other.id}/lead/start", json={"grant": "auto"})

    def working(self):
        return [sid for sid in (self.sid, lead_sid(self.other))
                if (run := self.controller.get(sid)) is not None and run.state in ("running", "waiting")]

    def test_an_answer_does_not_start_a_second_lead(self):
        self.use(lambda model, history: result("Blue or red?") if model.steps == 1 else slow(model, history))
        self.start(grant="auto", hours=2)
        self.assertEqual(self.wait_stopped()["stopCode"], "asked_owner")
        self.assertEqual(self.start_other().status_code, 200)
        refused = self.client.post(f"{self.lead}/message", json={"text": "Blue."})
        self.assertEqual(refused.status_code, 409)
        self.assertIn("another project", refused.text)
        self.assertEqual(self.working(), [lead_sid(self.other)])
        self.assertEqual(self.status()["stopCode"], "asked_owner")  # it can still be answered later

    def test_a_turn_without_a_run_counts_too(self):
        hold = threading.Event()
        self.start()
        self.client.post(f"{self.lead}/stop")
        self.wait_stopped()
        self.use(lambda model, history: hold.wait(5) and result("ok"))
        self.client.post(f"{self.lead}/message", json={"text": "What is missing?"})
        try:
            self.assertEqual(self.start_other().status_code, 409)
        finally:
            hold.set()

    def test_two_starts_at_the_same_moment(self):
        self.use(slow)
        real = self.controller.working_lead

        def late():  # both starts have looked before either one has started
            found = real()
            time.sleep(0.2)
            return found

        codes = []
        with mock.patch.object(self.controller, "working_lead", late):
            threads = [threading.Thread(target=lambda pid=pid: codes.append(
                self.client.post(f"/api/storyboard/projects/{pid}/lead/start", json={}).status_code))
                for pid in (self.pid, self.other.id)]
            [t.start() for t in threads]
            [t.join() for t in threads]
        self.assertEqual(sorted(codes), [200, 409])
        self.assertEqual(len(self.working()), 1)


class ClosedWhileTheWriterWasOutTests(Harness):
    """The app was closed while the chat model was out for a run's own renders (an NVIDIA card): Carry on of that film
    loads it again, though a step has words to write. Another film needs a loaded one, as ever."""

    def test_carry_on_brings_the_writer_back(self):
        controller, runtime = keep_going.for_state(self.state), self.state.runtime
        writer, fields, back = runtime.loaded_model, controller.swap.fields(), threading.Event()
        runtime.loaded_model = None

        def reload(asked):
            self.assertEqual(asked, fields)
            runtime.loaded_model = writer
            back.set()

        with mock.patch.object(controller.swap, "reload", reload):
            for film, code in (("lead-another", 409), (self.sid, 200)):
                controller.saved_aside = {"session": film, "fields": fields}
                response = self.client.post(f"{self.lead}/start", json={"grant": "auto", "job": "rest"})
                self.assertEqual(response.status_code, code, response.text)
            self.assertTrue(back.wait(60))
        self.assertIsNone(controller.saved_aside)


class AwayFrontDoorTests(Harness):
    """While the chat model is out for a render, no front door loads it beside the render (B1462)."""

    def test_an_api_request_is_refused_like_a_chat_message(self):
        room = chat_room.for_state(self.state)
        room.threaded = False
        self.state.runtime.loaded_model = None
        room.fields, room.phase = {"modelRef": "google/gemma-4-E4B-it"}, "away"
        loads = len(self.state.runtime.load_requests)
        ask = {"model": "google/gemma-4-E4B-it", "messages": [{"role": "user", "content": "hi"}], "stream": False}
        for path, body in (("/v1/chat/completions", ask), ("/api/chat", ask), ("/v1/chat/completions", {**ask, "model": None}),
                           ("/api/generate", {"model": ask["model"], "prompt": "hi", "stream": False})):
            with self.subTest(path=path, model=body["model"]):
                answer = self.client.post(path, json=body)
                self.assertEqual(answer.status_code, 409, answer.text)
                self.assertIn("unloaded while a render runs", answer.text)
        self.assertEqual(len(self.state.runtime.load_requests), loads)
        self.assertIsNone(self.state.runtime.loaded_model)
        room.fields = room.phase = None
        self.assertEqual(self.client.post("/v1/chat/completions", json=ask).status_code, 200)  # back to loading on request


class PlanCardRunTests(Harness):
    def test_manual_grant_waits_at_the_card_and_a_decline_stops(self):
        def script(model, history):
            if last_tool(history) is None and not getattr(model, "asked", False):
                model.asked = True
                return result("", [call("generate_image", {"prompt": "loaf of bread"}, "img1")])
            return result("Waiting for you.")

        self.use(script)
        with mock.patch("backend_service.tools.studio.ready_answer", return_value=None):
            self.start(grant="manual")
            deadline = time.monotonic() + 10
            plans = []
            while time.monotonic() < deadline and not plans:
                plans = studio_gate.pending_for_session(self.sid)
                time.sleep(0.05)
            self.assertTrue(plans)
            self.assertEqual(self.status()["phase"], "awaiting_approval")
            read = self.client.get(self.lead).json()
            self.assertEqual(len(read["turn"]["plans"]), 1)
            self.assertEqual(self.client.get("/api/storyboard/lead-status").json()["projects"], {self.pid: "needsYou"})
            studio_gate.decide(plans[0]["planId"], {"img1": "deny"})
            run = self.wait_stopped()
        self.assertEqual(run["stopCode"], "plan_declined")
        self.assertEqual(run["nudges"], 1)


if __name__ == "__main__":
    unittest.main()
