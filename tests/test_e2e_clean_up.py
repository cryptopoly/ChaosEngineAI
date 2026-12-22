"""The E2E checks' clean-up: a project is deleted at its current revision, and one that stays fails the check."""

import importlib
import io
import json
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class CleanUpTests(unittest.TestCase):
    def setUp(self):
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
            self.addCleanup(sys.path.remove, str(SCRIPTS))
        self.clean_up = importlib.import_module("e2e_phases.clean_up")
        waits = mock.patch.object(self.clean_up, "WAIT_SECONDS", 0)
        waits.start()
        self.addCleanup(waits.stop)
        self.revision = 7
        self.stored = {"p1"}
        self.refusals = 0  # deletes to refuse first, as a run that is still ending does
        self.deletes = []

    def http(self, method, path, *, body=None, content_type=None, timeout=0):
        pid = path.split("/")[-1].split("?")[0]
        if pid not in self.stored:
            return 404, b"{}"
        if method == "GET":
            return 200, json.dumps({"project": {"revision": self.revision}}).encode("utf-8")
        self.deletes.append(path)
        if self.refusals:
            self.refusals -= 1
            self.revision += 1
            return 409, b"{}"
        if not path.endswith(f"?revision={self.revision}"):
            return 422, b"{}"
        self.stored.discard(pid)
        return 200, b"{}"

    def run_check(self, run):
        return self.clean_up.removes_projects(run)(SimpleNamespace(_voice_http=self.http))

    def test_a_passed_check_deletes_its_project(self):
        self.assertEqual(self.run_check(lambda suite, made: made.append("p1") or ("pass", "", {"a": 1})), ("pass", "", {"a": 1}))
        self.assertEqual((self.stored, self.deletes), (set(), ["/api/storyboard/projects/p1?revision=7"]))

    def test_a_run_stopped_with_ctrl_c_deletes_its_project_and_still_stops(self):
        def stopped(suite, made):
            made.append("p1")
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.run_check(stopped)
        self.assertEqual(self.stored, set())

        self.stored, self.refusals = {"p1"}, 99
        with self.assertRaises(KeyboardInterrupt), mock.patch("sys.stderr", new=io.StringIO()) as said:
            self.run_check(stopped)
        self.assertIn("p1 could not be deleted", said.getvalue())

    def test_a_project_that_moved_on_is_read_again(self):
        self.refusals = 2
        self.assertEqual(self.run_check(lambda suite, made: made.append("p1") or ("pass", "", {}))[0], "pass")
        self.assertEqual(self.stored, set())

    def test_a_project_that_stays_fails_the_check(self):
        self.refusals = 99
        for before in (("pass", "", {}), ("skip", "not in this build", {})):
            status, reason, _ = self.run_check(lambda suite, made: made.append("p1") or before)
            self.assertEqual(status, "fail")
            self.assertEqual(reason, "the test project p1 could not be deleted and is still in the library (HTTP 409)")

    def test_a_failed_check_keeps_its_own_reason_first(self):
        self.refusals = 99
        _, reason, _ = self.run_check(lambda suite, made: made.append("p1") or ("fail", "wrong length", {}))
        self.assertTrue(reason.startswith("wrong length; the test project p1 could not be deleted"), reason)

    def test_a_check_that_breaks_still_deletes_and_fails(self):
        def broken(suite, made):
            made.append("p1")
            raise RuntimeError("add_shot: HTTP 500")

        self.assertEqual(self.run_check(broken), ("fail", "RuntimeError: add_shot: HTTP 500", {}))
        self.assertEqual(self.stored, set())

    def test_a_project_already_gone_is_fine(self):
        self.assertEqual(self.run_check(lambda suite, made: made.append("gone") or ("pass", "", {}))[0], "pass")
        self.assertEqual(self.deletes, [])

    def test_the_studio_checks_say_their_own_reason_first_and_then_what_they_left(self):
        def half_a_backend(method, path, *, body=None, content_type=None, timeout=0):
            """Makes and reads projects, refuses the first op: each check fails right after its project is made."""
            if (method, path) == ("POST", "/api/storyboard/projects"):
                self.stored.add("p1")
                return 200, json.dumps({"project": {"id": "p1", "revision": self.revision}}).encode("utf-8")
            if path == "/api/agent/access":
                return 200, b"{}"
            if re.fullmatch(r"/api/storyboard/projects/p1(\?revision=\d+)?", path):
                return self.http(method, path)
            return 500, b"{}"

        for name in ("character_voices", "clip_lines", "clips_need_pictures", "look_check", "music_video_fixes",
                     "sound_layers", "studio_flow_rest", "voice_fit"):
            with self.subTest(name):
                module = importlib.import_module(f"e2e_phases.{name}")
                # The music video check first runs parts of the app in process; that is not its clean-up.
                with mock.patch.object(module, "_in_process", lambda: None, create=True):
                    self.refusals = 0
                    status, own, _ = module.check(SimpleNamespace(_voice_http=half_a_backend))
                    self.assertEqual((status, self.stored), ("fail", set()))
                    self.assertNotIn("the test project", own)
                    self.refusals = 99
                    status, reason, _ = module.check(SimpleNamespace(_voice_http=half_a_backend))
                self.assertEqual(status, "fail")
                self.assertEqual(reason, f"{own}; the test project p1 could not be deleted and is still in the library (HTTP 409)")

    def test_delete_at_the_end_of_a_check_raises_when_the_project_stays(self):
        api = SimpleNamespace(suite=SimpleNamespace(_voice_http=self.http), project={})
        delete = importlib.import_module("e2e_phases.studio_flow_rest")._delete
        delete(api)  # nothing was made
        api.project = {"id": "p1"}
        self.refusals = 99
        with self.assertRaisesRegex(RuntimeError, "p1 could not be deleted and is still in the library"):
            delete(api)
        self.refusals = 0
        delete(api)
        self.assertEqual(self.stored, set())

    def test_no_check_deletes_a_project_without_its_revision(self):
        bare = re.compile(r"""["']DELETE["'],\s*f?["']/api/storyboard/projects/\{[^}]*\}["']""")
        found = [f"{path.name}: {line.strip()}" for path in [*(SCRIPTS / "e2e_phases").glob("*.py"), SCRIPTS / "e2e_test_suite.py"]
                 for line in path.read_text(encoding="utf-8").splitlines() if bare.search(line)]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
