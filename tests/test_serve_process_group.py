"""AA-10: ``chaosengine-cli serve`` shared its process group with the script that ran it, and the backend ends its group
when its parent is gone: a killed ``serve`` took the script down too. Real processes with stand-in backends, no model.
"""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts" / "chaosengine-cli"

# Starts an "engine" and says who is who. With ``stubborn`` the engine outlives a SIGTERM and the backend's own end.
ENGINE = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('up', flush=True); time.sleep(600)"
BACKEND = f"""
import json, os, subprocess, sys, time
engine = subprocess.Popen([sys.executable, "-c", {ENGINE!r}], stdout=subprocess.PIPE)
engine.stdout.readline()
print(json.dumps({{"backend": os.getpid(), "group": os.getpgrp(), "engine": engine.pid}}), flush=True)
"""
WATCHED = f"from backend_service.app import _watch_parent_and_exit; _watch_parent_and_exit()\n{BACKEND}\ntime.sleep(600)"
# A script in a session of its own: it starts a neighbour, then a command that starts the backend.
SCRIPT = """
import json, subprocess, sys, time
neighbour = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
command = subprocess.Popen([sys.executable, "-c", sys.argv[1], *sys.argv[2:]])
print(json.dumps({"neighbour": neighbour.pid, "command": command.pid}), flush=True)
command.wait()
time.sleep(600)
"""
START = """
import subprocess, sys
subprocess.Popen([sys.executable, "-c", sys.argv[1]], start_new_session=sys.argv[2] == "own").wait()
"""


def gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


@unittest.skipUnless(hasattr(os, "killpg"), "Windows ends the workers with a job object")
class ServeProcessGroupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pids: set[int] = set()
        self.addCleanup(self.kill_all)

    def kill_all(self):
        for pid in self.pids:
            if not gone(pid):
                os.kill(pid, signal.SIGKILL)

    def start(self, argv: list[str], **kwargs) -> subprocess.Popen:
        process = subprocess.Popen(argv, stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)}, **kwargs)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait, 60)
        self.addCleanup(process.kill)
        return process

    def says(self, process: subprocess.Popen, *keys: str) -> dict:
        """Lines of JSON until every key was named; the other lines are the command's own."""
        found: dict = {}
        while not set(keys) <= set(found):
            line = process.stdout.readline()
            self.assertTrue(line, f"ended before it named {keys}: {found}")
            if line.startswith("{"):
                found |= json.loads(line)
        self.pids |= {pid for name, pid in found.items() if name != "group"}
        return found

    def assert_ends(self, *pids: int) -> None:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not all(map(gone, pids)):
            time.sleep(0.05)
        self.assertEqual([pid for pid in pids if not gone(pid)], [])

    def serve(self, stays: bool) -> tuple[subprocess.Popen, dict]:
        """``serve`` with a stand-in for the backend; the engine it starts ignores SIGTERM."""
        package = self.root / "backend_service"
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "app.py").write_text(BACKEND + ("time.sleep(600)" if stays else ""))
        # A test run started with "&" hands SIGINT down as ignored: this program listens to it all the same.
        run = ("import importlib.machinery as m, importlib.util as u, pathlib, signal, sys\n"
               "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
               "loader = m.SourceFileLoader('cli', sys.argv[1]); cli = u.module_from_spec(u.spec_from_loader('cli', loader))\n"
               "loader.exec_module(cli); cli._REPO_ROOT = pathlib.Path(sys.argv[2]); sys.exit(cli.main(['serve']))")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        process = subprocess.Popen([sys.executable, "-c", run, str(CLI), str(self.root)], stdout=subprocess.PIPE, text=True, env=env)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait, 60)
        self.addCleanup(process.kill)
        return process, self.says(process, "backend")

    def test_the_backend_leads_its_own_group_and_ctrl_c_ends_everything(self):
        process, who = self.serve(stays=True)
        self.assertEqual(who["group"], who["backend"])
        self.assertNotEqual(who["group"], os.getpgid(process.pid))
        process.send_signal(signal.SIGINT)
        self.assertEqual(process.wait(60), 0)
        self.assert_ends(who["backend"], who["engine"])

    def test_a_backend_that_ends_by_itself_leaves_no_engine(self):
        """What ``server-shutdown`` does: the backend ends and ``serve`` with it."""
        process, who = self.serve(stays=False)
        self.assertEqual(process.wait(60), 0)
        self.assert_ends(who["backend"], who["engine"])

    def test_a_killed_parent_ends_the_backend_and_nobody_else(self):
        for group in ("own", "shared"):
            with self.subTest(group=group):
                script = self.start([sys.executable, "-c", SCRIPT, START, WATCHED, group], start_new_session=True)
                who = self.says(script, "neighbour", "command", "backend")
                self.assertEqual(who["group"] == who["backend"], group == "own")
                os.kill(who["command"], signal.SIGKILL)
                self.assert_ends(who["backend"], who["engine"])
                self.assertFalse(gone(who["neighbour"]))
                self.assertIsNone(script.poll())


if __name__ == "__main__":
    unittest.main()
