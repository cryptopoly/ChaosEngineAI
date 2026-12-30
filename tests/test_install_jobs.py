"""What every installer that runs as a background job answers, from the first status to the last.

Four engines install through a script (mflux, LTX-2.3 MLX, MTPLX, TensorFold for Python) and four packs through a few
commands (voice, music, sounds, ACE Music). Each test walks one install step by step with a stand-in that waits until
the test has read the whole status, so a field that changes, comes too early or goes missing is seen. Nothing is
installed or downloaded.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

import psutil
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend_service import music_acemusic_env, music_env, music_sound_env, voice_env
from backend_service.helpers import running_work
from backend_service.helpers.pack_install_job import PackInstallJob
from backend_service.inference import capabilities
from backend_service.inference.base import BackendCapabilities
from backend_service.routes.setup import ltx2, mflux, mtplx, tensorfold
from backend_service.routes.setup._script_install_job import ScriptInstallJob, run_install_script


_POPEN = subprocess.Popen  # the real one, also while a test has its stand-in there


def plain(status: dict[str, Any]) -> dict[str, Any]:
    """``status`` with its two times as "is set": the only fields that differ from run to run."""
    return {**status, "startedAt": bool(status["startedAt"]), "finishedAt": bool(status["finishedAt"])}


class _Box(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name).resolve()

    def patch(self, patcher: Any) -> Any:
        self.addCleanup(patcher.stop)
        return patcher.start()

    def assert_becomes(self, read: Callable[[], dict[str, Any]], expected: dict[str, Any]) -> None:
        """The status gets to ``expected``, every field of it, while the stand-in waits."""
        deadline = time.monotonic() + 60
        while (seen := plain(read())) != expected and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(seen, expected)


class SharedJobTests(unittest.TestCase):
    def test_every_install_on_a_shared_job_is_on_the_list_a_restart_reads(self) -> None:
        """tests/test_running_work.py sees where a thread starts: for these that is one place, whatever is installed."""
        listed = {module for module, _ in running_work.INSTALL_JOBS.values()}
        built = {job.__module__ for shared in (ScriptInstallJob, PackInstallJob) for job in shared.__subclasses__()}
        self.assertGreaterEqual(len(built), 8)
        self.assertEqual(built - listed, set())

    def test_a_pack_reads_as_ended_only_when_all_of_the_end_is_there(self) -> None:
        """The page stops asking at the first "not running", and the next install may then have the record."""
        seen: list[dict[str, Any]] = []

        class Watched(type(music_env._JOB)):
            def __setattr__(self, name: str, value: Any) -> None:
                super().__setattr__(name, value)
                if name != "process" and "process" in self.__dict__:
                    seen.append(self.to_dict())

        for stop, end in ((None, "done"), (InterruptedError("stopped"), "cancelled"), (RuntimeError("broken"), "error")):
            with self.subTest(end):
                seen.clear()
                job = Watched(phase="verifying", percent=80.0)
                with job.steps():
                    if stop:
                        raise stop
                    job.finish("Ready.")
                self.assertEqual([status for status in seen if not status["running"]], [job.to_dict()])
                self.assertEqual((job.phase, job.error, job.message), (end, str(stop) if stop else None, "" if stop else "Ready."))


    @unittest.skipIf(os.name == "nt", "the scripts run under bash, on a Mac")
    def test_a_script_install_reads_as_ended_only_when_all_of_the_end_is_there(self) -> None:
        seen: list[dict[str, Any]] = []

        class Watched(type(mflux._JOB)):
            def __setattr__(self, name: str, value: Any) -> None:
                super().__setattr__(name, value)
                if "attempts" in self.__dict__:
                    seen.append(self.to_dict())

        for body, end, error in (("echo OK", "done", None), ("echo FAIL:broken", "error", "broken")):
            with self.subTest(end), tempfile.TemporaryDirectory() as folder:
                script = Path(folder) / "install.sh"
                script.write_text(f"echo PHASE:verifying\n{body}\n", encoding="utf-8")
                job = Watched(phase="preflight")
                seen.clear()
                run_install_script(job, script, Path(folder), Path(folder) / "the.version")
                self.assertEqual([status for status in seen if status["done"]], [job.to_dict()])
                self.assertEqual((job.phase, job.error, bool(job.message), len(job.attempts)), (end, error, end == "done", 1))


# ---------------------------------------------------------------------------
# Script installers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Script:
    module: ModuleType
    title: str
    job_id: str
    script: str
    post: str
    venv: str  # the module's names of its folder and its version file
    version_file: str
    body: dict[str, Any] = field(default_factory=dict)
    more: dict[str, Any] = field(default_factory=dict)  # what this one answers on top


SCRIPTS = [
    Script(mflux, "mflux", "mflux-install", "install-mflux.sh", "/api/setup/install-mflux", "MFLUX_VENV_DIR", "MFLUX_VERSION_FILE"),
    Script(ltx2, "ltx-2-mlx", "ltx2-install", "install-ltx2-mlx.sh", "/api/setup/install-ltx2", "LTX2_VENV_DIR", "LTX2_VERSION_FILE"),
    Script(mtplx, "MTPLX", "mtplx-install", "install-mtplx.sh", "/api/setup/install-mtplx", "_MTPLX_VENV_DIR", "_MTPLX_VERSION_FILE"),
    Script(tensorfold, "TensorFold", "tensorfold-install", "install-tensorfold.sh", "/api/setup/install-tensorfold",
           "_TENSORFOLD_VENV_DIR", "_TENSORFOLD_VERSION_FILE", {"legacy": True}, {"extras": []}),
]
LABELS = {
    "preflight": "Checking Python environment",
    "creating-venv": "Creating isolated venv",
    "installing": "Installing {title}",
    "verifying": "Verifying install",
}


@unittest.skipIf(os.name == "nt", "the scripts run under bash, on a Mac")
class ScriptInstallTests(_Box):
    def setUp(self) -> None:
        super().setUp()
        self.patch(mock.patch.object(tensorfold, "_apple_silicon", lambda: True))  # its script is for a Mac
        self.round = 0

    def _prepare(self, row: Script, body: str) -> None:
        """``row`` with a job, a folder and a script of this test alone. ``wait N`` in ``body`` waits for ``_go(N)``."""
        self.round += 1
        self.row, self.at = row, self.tmp / str(self.round)
        self.at.mkdir()
        self.venv, self.version_file = self.at / "venv", self.at / "the.version"
        script = self.at / row.script
        script.write_text(
            f"cd '{self.at}'\necho run >> runs\nwait() {{ while [ ! -e go-$1 ]; do sleep 0.02; done; }}\n{body}\n", encoding="utf-8")
        for name, value in (("_INSTALL_SCRIPT", script), ("_JOB", type(row.module._JOB)()), (row.venv, self.venv),
                            (row.version_file, self.version_file)):
            self.patch(mock.patch.object(row.module, name, value))
        app = FastAPI()
        app.include_router(row.module.router)
        self.client = TestClient(app)

    def _go(self, step: int) -> None:
        (self.at / f"go-{step}").touch()

    def _start(self) -> dict[str, Any]:
        return self.client.post(self.row.post, json=self.row.body).json()

    def _status(self) -> dict[str, Any]:
        return self.client.get(self.row.post + "/status").json()

    def _label(self, phase: str) -> str:
        return LABELS[phase].format(title=self.row.title)

    def _attempt(self, phase: str, output: str = "", ok: bool = True) -> dict[str, Any]:
        return {"phase": phase, "package": self._label(phase), "ok": ok, "output": output}

    def _expected(self, phase: str, **fields: Any) -> dict[str, Any]:
        return {
            "id": self.row.job_id, "phase": phase, "message": "", "packageCurrent": self._label("preflight"), "packageIndex": 0,
            "packageTotal": 4, "percent": 0.0, "targetDir": str(self.venv), "error": None, "startedAt": True, "finishedAt": False,
            "attempts": [], "done": False, **self.row.more, **fields,
        }

    def _running(self, index: int, attempts: list[dict[str, Any]]) -> dict[str, Any]:
        phase = list(LABELS)[index - 1]
        return self._expected(phase, packageCurrent=self._label(phase), packageIndex=index, percent=(index - 1) * 25.0, attempts=attempts)

    def test_an_install_from_start_to_done_and_a_second_start_meanwhile(self) -> None:
        for row in SCRIPTS:
            with self.subTest(row.title):
                self._prepare(row, (
                    "wait 0\necho 'before any phase'\necho PHASE:preflight\necho 'python ok'\nwait 1\necho PHASE:creating-venv\nwait 2\n"
                    "echo PHASE:installing\necho 'pip output'\necho 'to stderr' >&2\nwait 3\necho PHASE:verifying\n"
                    "printf '1.2.3\\n2026-12-22T10:00:00Z\\nabc123\\n' > the.version\nwait 4\necho OK"))
                first = self._expected("idle", packageCurrent=None, targetDir=None, startedAt=False)
                if row.module is not tensorfold:  # before its first run it answers for the native engine
                    self.assertEqual(plain(self._status()), first)
                answer = self._start()
                self.assertEqual(plain(answer), self._expected("preflight"))
                self._go(0)
                self.assert_becomes(self._status, self._running(1, []))
                again = self._start()
                self.assertEqual((plain(again), again["startedAt"]), (self._running(1, []), answer["startedAt"]))
                self._go(1)
                attempts = [self._attempt("preflight", "before any phase\npython ok")]
                self.assert_becomes(self._status, self._running(2, attempts))
                self._go(2)
                attempts.append(self._attempt("creating-venv"))
                self.assert_becomes(self._status, self._running(3, attempts))
                self._go(3)
                attempts.append(self._attempt("installing", "pip output\nto stderr"))
                self.assert_becomes(self._status, self._running(4, attempts))
                self._go(4)
                done = {**self._running(4, [*attempts, self._attempt("verifying", "OK")]), "phase": "done", "percent": 100.0,
                        "message": f"{row.title} 1.2.3 ready in {self.venv}", "finishedAt": True, "done": True}
                self.assert_becomes(self._status, done)
                self.assertEqual((self.at / "runs").read_text(), "run\n")

    def test_a_script_that_fails_and_the_retry_after_it(self) -> None:
        for row in SCRIPTS:
            for ending, error in (("echo 'FAIL:needs arm64 python'\nexit 1", "needs arm64 python"), ("echo FAIL:\nexit 0", "Install failed"),
                                  ("echo 'no space'\nexit 3", f"{row.script} exited with code 3")):
                with self.subTest(row.title, error=error):
                    self._prepare(row, f"[ -e again ] && {{ echo PHASE:preflight; wait 2; }}\necho PHASE:preflight\necho PHASE:installing\n{ending}")
                    self._start()
                    said = ending.split("\n")[0].removeprefix("echo ").strip("'")
                    failed = self._expected(
                        "error", packageCurrent=self._label("installing"), packageIndex=2, percent=25.0, error=error, finishedAt=True, done=True,
                        attempts=[self._attempt("preflight"), self._attempt("installing", said, ok=False)])
                    self.assert_becomes(self._status, failed)
                    (self.at / "again").touch()
                    self._start()
                    self.assert_becomes(self._status, self._running(1, []))  # nothing of the first run is left
                    self._go(2)
                    self.assert_becomes(lambda: {**self._status(), "attempts": len(self._status()["attempts"])}, {
                        **failed, "attempts": 3, "packageIndex": 3, "percent": 50.0})

    def test_a_long_output_keeps_its_last_lines(self) -> None:
        for words, kept in (("a line of some length, number ", 8000), ("", None)):  # short ones: 400 lines of them
            with self.subTest(words):
                self._prepare(SCRIPTS[0], f"echo PHASE:preflight\nseq -f '{words}%g' 1 500")
                self._start()
                output = "\n".join(f"{words}{n}" for n in range(101, 501))[-kept if kept else 0:]
                self.assert_becomes(self._status, {
                    **self._running(1, [self._attempt("preflight", output)]), "phase": "done", "percent": 100.0, "finishedAt": True,
                    "done": True, "message": f"mflux installed ready in {self.venv}"})

    def test_a_script_that_cannot_be_started(self) -> None:
        for row in SCRIPTS:
            with self.subTest(row.title):
                self._prepare(row, "")
                with mock.patch("subprocess.Popen", side_effect=OSError("no bash here")):
                    self._start()
                    self.assert_becomes(self._status, self._expected(
                        "error", error="no bash here", finishedAt=True, done=True, attempts=[self._attempt("preflight", ok=False)]))

    def test_output_that_is_no_utf8_does_not_end_the_install(self) -> None:
        self._prepare(SCRIPTS[0], "echo PHASE:preflight\nprintf 'caf\\351\\n'\necho after")
        self._start()
        self.assert_becomes(self._status, {
            **self._running(1, [self._attempt("preflight", "caf\ufffd\nafter")]), "phase": "done", "percent": 100.0, "finishedAt": True,
            "done": True, "message": f"mflux installed ready in {self.venv}"})

    def test_a_script_without_a_version_file_still_ends_well(self) -> None:
        for row in SCRIPTS:
            with self.subTest(row.title):
                self._prepare(row, "echo PHASE:preflight")
                self._start()
                self.assert_becomes(self._status, {
                    **self._running(1, [self._attempt("preflight")]), "phase": "done", "percent": 100.0, "finishedAt": True, "done": True,
                    "message": f"{row.title} installed ready in {self.venv}"})

    def test_what_the_status_says_of_the_install(self) -> None:
        self.patch(mock.patch("backend_service.inference._tensorfold_native.find_binary", lambda environ=None: None))
        self.patch(mock.patch("backend_service.inference._tensorfold_native.read_install_record", lambda *_: None))
        for row, name, pinned in zip(SCRIPTS, ("mflux", "ltx2", "mtplx", "tensorfold"), ("pinned", "pinned", None, "ref")):
            with self.subTest(row.title):
                self._prepare(row, "")
                (self.venv / "bin").mkdir(parents=True)
                for file in ("python", "tensorfold"):
                    (self.venv / "bin" / file).touch()
                if hasattr(row.module, "is_installed"):  # these two ask their engine, which knows the folders by itself
                    self.patch(mock.patch.object(row.module, "is_installed", self.version_file.exists))
                read = lambda: self.client.get(f"/api/setup/{name}-status").json()
                fields = ("installed", "version", "installedAt", "venvPath", *([pinned] if pinned else []))
                self.assertEqual([read()[field] for field in fields[:4]], [False, None, None, None])
                for text, version, date, ref in (("1.2.3\n2026-12-22T10:00:00Z\nabc123\n", "1.2.3", "2026-12-22T10:00:00Z", "abc123"),
                                                 ("1.2.3\n", "1.2.3", None, None), ("", None, None, None)):
                    self.version_file.write_text(text, encoding="utf-8")
                    found = [True, version, date, str(self.venv), *([ref] if pinned else [])]
                    self.assertEqual([read()[field] for field in fields], found, text)

    def test_a_finished_mtplx_is_used_by_the_next_model_that_loads(self) -> None:
        """The engine is chosen from capabilities kept for minutes, while the page reads the folder and says it is there."""
        self._prepare(SCRIPTS[2], "echo PHASE:preflight\nmkdir -p venv/bin\ntouch venv/bin/python\necho 9.9.9 > the.version")
        cached = BackendCapabilities(pythonExecutable=sys.executable, mlxAvailable=True, mlxLmAvailable=True, mlxUsable=True)
        for thread in threading.enumerate():  # its answer would replace the one of this test
            if thread.name == "chaosengine-capability-probe":
                thread.join(timeout=120)
        with mock.patch.object(capabilities, "_capability_cache", (time.time(), cached)), \
                mock.patch.object(capabilities, "_MTPLX_VENV", self.venv), mock.patch.object(capabilities, "_MTPLX_VERSION_FILE", self.version_file):
            self._start()
            self.assert_becomes(lambda: {**self._status(), "attempts": []}, {
                **self._running(1, []), "phase": "done", "percent": 100.0, "finishedAt": True, "done": True,
                "message": f"MTPLX 9.9.9 ready in {self.venv}"})
            self.assertEqual((cached.mtplxAvailable, cached.mtplxPythonPath), (True, str(self.venv / "bin" / "python")))

    def test_an_install_ends_only_after_the_app_has_looked_for_the_engine(self) -> None:
        """Until then the page would read the old answer, and a second install would share the record with the first."""
        looks, go = threading.Event(), threading.Event()
        with mock.patch.object(capabilities, "refresh_install_detection", lambda: (looks.set(), go.wait(60))):
            for row in SCRIPTS[2:]:
                with self.subTest(row.title):
                    looks.clear()
                    go.clear()
                    self._prepare(row, "echo PHASE:preflight")
                    self._start()
                    self.assertTrue(looks.wait(60))
                    running = self._running(1, [self._attempt("preflight")])
                    self.assertEqual(plain(self._start()), running)
                    go.set()
                    self.assert_becomes(self._status, {
                        **running, "phase": "done", "percent": 100.0, "finishedAt": True, "done": True,
                        "message": f"{row.title} installed ready in {self.venv}"})
                    self.assertEqual((self.at / "runs").read_text(), "run\n")

    def test_the_picture_and_clip_engines_end_without_that_look(self) -> None:
        """It reads what the chat engines can do, waits for a check of them that runs, and changes nothing for these two."""
        with mock.patch.object(capabilities, "refresh_install_detection") as look:
            for row in SCRIPTS[:2]:
                with self.subTest(row.title):
                    self._prepare(row, "echo PHASE:preflight")
                    self._start()
                    self.assert_becomes(self._status, {
                        **self._running(1, [self._attempt("preflight")]), "phase": "done", "percent": 100.0, "finishedAt": True,
                        "done": True, "message": f"{row.title} installed ready in {self.venv}"})
                    look.assert_not_called()


# ---------------------------------------------------------------------------
# Packs
# ---------------------------------------------------------------------------

# Says its line, waits for the test, then says what the test left for it and ends as told.
_STAND_IN = """
import pathlib, sys, time
at, step = pathlib.Path(sys.argv[1]), sys.argv[2]
print("command", step, flush=True)
while not (at / ("go-" + step)).exists():
    time.sleep(0.02)
code, _, said = (at / ("go-" + step)).read_text(encoding="utf-8").partition(" ")
print(said, flush=True)
sys.exit(int(code))
"""
# The same, once it has started a program of its own that holds the output open, as pip does for a build.
_WITH_A_CHILD = """
import pathlib, subprocess, sys
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
(pathlib.Path(sys.argv[1]) / "child").write_text(str(child.pid))
""" + _STAND_IN
# Ends at once, and leaves the same behind: a program whose parent has gone, which is still the output's last holder.
_LEAVES_A_CHILD = _WITH_A_CHILD.replace("import pathlib, subprocess, sys\n", "import os, pathlib, subprocess, sys\n", 1).replace(
    "while not", "sys.stdout.flush(); os._exit(0)\nwhile not")


@dataclass(frozen=True)
class Pack:
    module: ModuleType
    phases: dict[str, str]
    steps: list[tuple[str, str]]  # each command: the phase it runs in, and words it holds
    done: str
    more: dict[str, Any] = field(default_factory=dict)


VENV_STEPS = [("creating-venv", "-m venv"), ("creating-venv", "--upgrade --quiet pip")]
PACKS = {
    "music": Pack(music_env, {
        "preflight": "Checking this machine", "creating-venv": "Creating the music environment", "installing": "Installing music packages",
        "installing-engine": "Installing ACE-Step", "verifying": "Checking the install",
    }, [*VENV_STEPS, ("installing", "music_requirements.txt"), ("installing-engine", music_env.ACE_ARCHIVE), ("verifying", "acestep.handler")],
        "Music pack installed."),
    "sounds": Pack(music_sound_env, {
        "preflight": "Checking this machine", "creating-venv": "Creating the sounds environment", "installing": "Installing sound packages",
        "installing-engine": "Installing Stable Audio tools and Stable Audio 3", "verifying": "Checking the install",
    }, [*VENV_STEPS, ("installing", "sound_requirements.txt"), ("installing-engine", "stable-audio-tools=="), ("verifying", "stable_audio_tools")],
        "Sounds pack installed."),
    "voice": Pack(voice_env, {
        "preflight": "Checking this machine", "creating-venv": "Creating the voice environment", "installing": "Installing speech packages",
        "downloading-voice": "Downloading the voice models", "verifying": "Checking the install",
    }, [*VENV_STEPS, ("installing", "mlx-audio"), ("verifying", "voice pack ok")], "Voice runtime installed.", {"extras": ["chinese"]}),
    "ACE Music": Pack(music_acemusic_env, {
        "preflight": "Checking this machine", "downloading": "Downloading ACE Music", "installing": "Installing its packages",
        "verifying": "Checking the install",
    }, [("installing", "setup --json"), ("verifying", "--version")], "ACE Music pack installed."),
}


class PackInstallTests(_Box):
    def setUp(self) -> None:
        super().setUp()
        self.round = 0
        self.addCleanup(self._stop_all)
        self.children: list[subprocess.Popen] = []
        self.stand_in = _STAND_IN

    def _stop_all(self) -> None:
        for child in self.children:
            if child.poll() is None:
                child.kill()
                child.wait()

    def _prepare(self, name: str) -> Pack:
        """The pack with a job and folders of this test alone, on a machine it runs on. Its commands run the stand-in."""
        self.round += 1
        pack, self.at = PACKS[name], self.tmp / str(self.round)
        self.at.mkdir()
        self.pack, module = pack, pack.module
        self.commands: list[list[str]] = []
        self.options: list[dict[str, Any]] = []
        self.checked = threading.Event()
        data = self.at / "data"
        for target, attribute, value in (
            (music_env, "MUSIC_DATA_DIR", data), (music_env, "MUSIC_VENV_DIR", self.at / "venv"), (music_env, "lane", lambda: "mlx"),
            (music_env, "_python_supported", lambda *_: True), (music_sound_env, "SOUND_VENV_DIR", self.at / "venv"),
            (voice_env, "VOICE_VENV_DIR", self.at / "venv"), (voice_env, "_MARKER", data / "voice.json"), (voice_env, "lane", lambda: "mlx"),
            (voice_env, "_base_python", lambda: "python3"), (voice_env, "kokoro_installed", lambda: False),
            (music_acemusic_env, "PACK_DIR", data), (music_acemusic_env, "_platform_key", lambda: ("Darwin", "arm64")),
            (module, "_JOB", type(module._JOB)()),
        ):
            self.patch(mock.patch.object(target, attribute, value))
        self.patch(mock.patch("huggingface_hub.hf_hub_download"))
        self.patch(mock.patch("shutil.disk_usage", self._disk))
        data.mkdir()
        if module is music_acemusic_env:  # its program is there already, so nothing is downloaded
            module.program().parent.mkdir(parents=True)
            module.program().touch()

        def popen(command: list[str], **options: Any) -> subprocess.Popen:
            if threading.current_thread().name == "backend-readiness":  # an app of an earlier test, still starting
                return _POPEN(command, **options)
            self.commands.append(command)
            self.options.append(options)
            if "venv" in command:
                module.venv_python().parent.mkdir(parents=True)
                module.venv_python().touch()
            child = _POPEN([sys.executable, "-c", self.stand_in, str(self.at), str(len(self.commands))], **options)
            self.children.append(child)
            return child

        self.patch(mock.patch("subprocess.Popen", popen))
        return pack

    def _disk(self, _path: Any) -> mock.Mock:
        """The last thing each pack looks at before its first step: here the job waits for the test."""
        self.checked.wait(60)
        return mock.Mock(free=1e12)

    def _start(self) -> dict[str, Any]:
        return self.pack.module.start_install(*([["chinese"]] if self.pack.module is voice_env else []))

    def _status(self) -> dict[str, Any]:
        return self.pack.module.job_status()

    def _go(self, step: int, said: str = "", code: int = 0) -> None:
        ready = self.at / f"ready-{step}"
        ready.write_text(f"{code} {said}", encoding="utf-8")
        ready.replace(self.at / f"go-{step}")

    def _expected(self, phase: str, log: list[str], **fields: Any) -> dict[str, Any]:
        phases = list(self.pack.phases)
        at = phases.index(phase)
        first = phase == "preflight"
        return {
            "phase": phase, "phaseLabel": self.pack.phases[phase], "phaseIndex": at + 1, "phaseTotal": len(phases),
            "percent": round(at / len(phases) * 100, 1), "message": "" if first else self.pack.phases[phase], "error": None,
            "errorCode": None, "errorDetails": None, "log": log,
            "startedAt": True, "finishedAt": False, "running": True, **self.pack.more, **fields,
        }

    def _ended(self, status: dict[str, Any], phase: str, **fields: Any) -> dict[str, Any]:
        return {**status, "phase": phase, "phaseLabel": phase, "phaseIndex": 0, "running": False, "finishedAt": True, **fields}

    def _until(self, step: int) -> tuple[dict[str, Any], list[str]]:
        """Start the install and let it run up to command ``step``, checking the whole status at each one on the way."""
        self.assertEqual(plain(self._start()), self._expected("preflight", []))
        self.checked.set()
        log: list[str] = []
        for number, (phase, words) in enumerate(self.pack.steps[:step], 1):
            waited = time.monotonic() + 60
            while len(self.commands) < number and time.monotonic() < waited:
                time.sleep(0.01)
            self.assertEqual(len(self.commands), number)
            command = " ".join(self.commands[number - 1])
            self.assertIn(words, command)
            log += ["$ " + command, f"command {number}"]
            expected = self._expected(phase, log)
            self.assert_becomes(self._status, expected)
            if number < step:
                self._go(number)
        return expected, log

    def _last_words(self) -> str:
        return f"acemusic {music_acemusic_env.VERSION}" if self.pack.module is music_acemusic_env else '{"torch": "2.7.1"}'

    def test_an_install_from_start_to_done_and_a_second_start_meanwhile(self) -> None:
        for name in PACKS:
            with self.subTest(name):
                pack = self._prepare(name)
                self.assertEqual(plain(self._status()), self._ended(
                    self._expected("preflight", []), "idle", startedAt=False, finishedAt=False, **({"extras": []} if pack.more else {})))
                last, log = self._until(len(pack.steps))
                self.assertEqual(plain(self._start()), last)
                self._go(len(pack.steps), self._last_words())
                self.assert_becomes(self._status, self._ended(
                    last, "done", percent=100.0, message=pack.done, log=[*log, self._last_words()]))
                self.assertEqual(len(self.commands), len(pack.steps))
                self.assertIsNone(pack.module._JOB.process)
                if pack.module is not voice_env:  # its marker also asks for the venv's own files
                    self.assertTrue(pack.module.is_installed())

    def test_how_the_commands_are_run(self) -> None:
        shared = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True, "encoding": "utf-8", "errors": "replace"}
        for name in PACKS:
            with self.subTest(name):
                pack = self._prepare(name)
                self._until(1)
                mark = {"CHAOSENGINE_INSTALL_JOB": pack.module._JOB.mark}
                own = {"env": pack.module.worker_env() | mark} if pack.module is not music_acemusic_env else {
                    "env": pack.module.service_env() | mark, "stdin": subprocess.DEVNULL, "cwd": str(pack.module.PACK_DIR)}
                self.assertEqual(self.options[0], {**shared, **own})
                self._go(1, code=1)
                self.assert_becomes(lambda: {**self._status(), "log": []}, self._ended(self._expected(pack.steps[0][0], []), "error", error=mock.ANY))

    def test_a_command_that_fails_and_the_retry_after_it(self) -> None:
        for name in PACKS:
            with self.subTest(name):
                pack = self._prepare(name)
                step = len(pack.steps) - 1
                at, log = self._until(step)
                words = "acemusic setup" if pack.module is music_acemusic_env else " ".join(self.commands[-1][:4]) + " ..."
                self._go(step, "no space left", code=7)
                self.assert_becomes(self._status, self._ended(at, "error", log=[*log, "no space left"], error=f"`{words}` exited with code 7."))
                self.assertEqual(len(self.commands), step)
                self.checked.clear()
                self.assertEqual(plain(self._start()), self._expected("preflight", []))  # nothing of the first run is left
                pack.module.cancel_install()
                self.checked.set()
                self.assert_becomes(lambda: {"phase": self._status()["phase"], "startedAt": 1, "finishedAt": self._status()["finishedAt"]},
                                    {"phase": "cancelled", "startedAt": True, "finishedAt": True})

    def test_a_known_cause_is_said_in_a_sentence_and_the_command_stands_in_the_details(self) -> None:
        """SND-14: without a network the error was only the command and "exited with code 1"."""
        full = "ERROR: Could not install packages due to an OSError: [Errno 28] No space left on device"
        for name in PACKS:
            with self.subTest(name):
                pack = self._prepare(name)
                at, log = self._until(1)
                words = "acemusic setup" if pack.module is music_acemusic_env else " ".join(self.commands[-1][:4]) + " ..."
                self._go(1, full, code=1)
                self.assert_becomes(self._status, self._ended(
                    at, "error", log=[*log, full], error="The disk is full. Free some space and try again.",
                    errorCode="disk-full", errorDetails=f"`{words}` exited with code 1."))

    def test_a_long_output_keeps_its_last_lines(self) -> None:
        for name in PACKS:
            with self.subTest(name):
                pack = self._prepare(name)
                at, _log = self._until(1)
                self._go(1, "\n".join(f"line {n}" for n in range(500)), code=1)
                self.assert_becomes(self._status, self._ended(at, "error", error=mock.ANY, log=[f"line {n}" for n in range(460, 500)]))
                self.assertEqual(len(pack.module._JOB.log), 400)

    def test_a_cancel_stops_the_command_that_runs(self) -> None:
        for name in PACKS:
            with self.subTest(name):
                pack = self._prepare(name)
                step = len(pack.steps) - 1
                at, log = self._until(step)
                cancelled = self._ended(at, "cancelled", error="Install cancelled.")
                self.assertIn(plain(pack.module.cancel_install()), (at, cancelled))  # ACE Music waits until it has stopped
                self.assert_becomes(self._status, cancelled)
                self.assertIsNotNone(self.children[-1].poll())
                self.assertEqual((len(self.commands), pack.module._JOB.process), (step, None))

    def test_a_cancel_also_stops_what_the_command_started(self) -> None:
        """Before, that lived on: it kept the output open, so the job read as running until it was done by itself."""
        self.stand_in = _WITH_A_CHILD
        for name in PACKS:
            with self.subTest(name):
                pack = self._prepare(name)
                at, _log = self._until(1)
                child = psutil.Process(int((self.at / "child").read_text()))
                self.addCleanup(lambda child=child: child.is_running() and child.kill())
                pack.module.cancel_install()
                self.assert_becomes(self._status, self._ended(at, "cancelled", error="Install cancelled."))
                self.assertIn(child, psutil.wait_procs([child], timeout=60)[0])

    def test_a_cancel_also_stops_what_an_ended_command_left(self) -> None:
        """Before, Cancel did nothing then, and the job read as running for as long as that program lived."""
        self.stand_in = _LEAVES_A_CHILD
        for name in PACKS:
            with self.subTest(name):
                pack = self._prepare(name)
                at, _log = self._until(1)
                self.children[0].wait(60)
                child = psutil.Process(int((self.at / "child").read_text()))
                self.addCleanup(lambda child=child: child.is_running() and child.kill())
                self.assertEqual(plain(self._status()), at)
                pack.module.cancel_install()
                self.assert_becomes(self._status, self._ended(at, "cancelled", error="Install cancelled."))
                self.assertIn(child, psutil.wait_procs([child], timeout=60)[0])

    def test_a_cancel_leaves_another_install_alone(self) -> None:
        pack = self._prepare("music")
        self._until(1)
        other = type(pack.module._JOB)()
        other.process = _POPEN([sys.executable, "-c", "pass"])
        other.process.wait()
        other.stop()
        self.assertIsNone(self.children[0].poll())

    def test_a_cancel_while_a_command_is_being_started_stops_it_too(self) -> None:
        for name in PACKS:
            with self.subTest(name):
                pack = self._prepare(name)
                start = subprocess.Popen

                def popen(command: list[str], **options: Any) -> subprocess.Popen:
                    child = start(command, **options)
                    pack.module.cancel_install()  # the job does not know the child yet
                    return child

                with mock.patch("subprocess.Popen", popen):
                    self.checked.set()
                    self._start()
                    self.assert_becomes(lambda: {**self._status(), "log": []}, self._ended(
                        self._expected(pack.steps[0][0], []), "cancelled", error="Install cancelled."))
                self.assertIsNotNone(self.children[-1].poll())
                self.assertEqual(len(self.commands), 1)

    def test_a_cancel_before_the_first_command(self) -> None:
        for name in PACKS:
            with self.subTest(name):
                pack = self._prepare(name)
                self._start()
                self.assertEqual(plain(pack.module.cancel_install()), self._expected("preflight", []))
                self.checked.set()
                # ACE Music looks before each phase, the others before each command.
                first = "preflight" if pack.module is music_acemusic_env else "creating-venv"
                self.assert_becomes(self._status, self._ended(self._expected(first, []), "cancelled", error="Install cancelled."))
                self.assertEqual(self.commands, [])

    def test_a_computer_no_pack_runs_on(self) -> None:
        """Music says so in its first answer; the sounds and ACE Music start and end with the same reason."""
        reason = music_env.UNSUPPORTED_PLATFORM_REASON
        for name, started in (("music", False), ("sounds", True), ("ACE Music", True)):
            with self.subTest(name):
                self._prepare(name)
                with mock.patch.object(music_env, "lane", lambda: "unsupported"):
                    self.checked.set()
                    answer = self._start()
                    refused = self._ended(self._expected("preflight", []), "error", error=reason, startedAt=started)
                    if not started:
                        self.assertEqual(plain(answer), refused)
                    self.assert_becomes(self._status, refused)
                self.assertEqual(self.commands, [])

    def test_a_check_that_prints_no_versions(self) -> None:
        for name, words in (("music", "music pack"), ("sounds", "sounds pack")):
            with self.subTest(name):
                pack = self._prepare(name)
                at, log = self._until(len(pack.steps))
                self._go(len(pack.steps), "[1, 2]")
                self.assert_becomes(self._status, self._ended(at, "error", log=[*log, "[1, 2]"], error=f"The {words} check printed no versions."))

    def test_a_folder_the_user_named_for_the_voice_runtime_is_never_emptied(self) -> None:
        """Its own folder is: a removal that a locked file cut short leaves one without a ``pyvenv.cfg``."""
        for named, words in (("/a/folder", "not a Python environment"), ("", "exited with code 1")):
            with self.subTest(named), mock.patch.dict(os.environ, {"CHAOSENGINE_VOICE_VENV": named}):
                self._prepare("voice")
                notes = self.at / "venv" / "notes.txt"
                notes.parent.mkdir()
                notes.touch()
                self._go(1, code=1)
                self.checked.set()
                self._start()
                self.assert_becomes(lambda: {"ended": not self._status()["running"], "startedAt": 1, "finishedAt": self._status()["finishedAt"]},
                                    {"ended": True, "startedAt": True, "finishedAt": True})
                self.assertIn(words, self._status()["error"])
                self.assertEqual((notes.exists(), len(self.commands)), (True, 0) if named else (False, 1))

    def test_the_ace_music_download_shows_its_share_and_can_be_cancelled(self) -> None:
        self._prepare("ACE Music")
        pack = music_acemusic_env
        pack.program().unlink()
        half, go = threading.Event(), threading.Event()

        def download(_url: str, _target: Path, progress: Callable[[float], None]) -> None:
            progress(0.5)
            half.set()
            go.wait(60)
            progress(0.6)

        with mock.patch("backend_service.routes.setup.tensorfold_native._download", download):
            self._start()
            self.checked.set()
            self.assertTrue(half.wait(60))
            at = self._expected("downloading", [], percent=37.5)
            self.assertEqual(plain(self._status()), at)
            pack.cancel_install()
            go.set()
            self.assert_becomes(self._status, self._ended(at, "cancelled", error="Install cancelled."))
        self.assertEqual(self.commands, [])


if __name__ == "__main__":
    unittest.main()
