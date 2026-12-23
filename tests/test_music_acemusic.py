"""ACE Music: which files a computer needs, the pinned install, and the service client against a stub service."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest import mock

import psutil

from backend_service import music_acemusic_client as client
from backend_service import music_acemusic_env as pack
from backend_service import music_client, music_env, music_runtime
from backend_service.helpers import music as music_helpers
from backend_service.music_client import MusicCancelled, MusicWorkerError
from tests.fixtures.local_http import LocalHTTPServer

ROW = "ACE-Music/ACE-Music-V1-Flash"


def _flac(seconds: float = 2.0, rate: int = 48_000) -> bytes:
    packed = (rate << 44) | (1 << 41) | (23 << 36) | int(seconds * rate)
    info = b"\x10\x00\x10\x00" + b"\0" * 6 + packed.to_bytes(8, "big") + b"\0" * 16
    return b"fLaC" + bytes([0x80]) + len(info).to_bytes(3, "big") + info


class FileChoiceTests(unittest.TestCase):
    def _folders(self, lane: str, vram: float) -> tuple[list[str], str]:
        with mock.patch.object(pack, "lane", lambda: lane), mock.patch.object(pack, "_vram_gb", lambda: vram):
            return pack.model_folders(), pack.language_model()[1]

    def test_the_language_model_follows_the_card(self) -> None:
        self.assertEqual(self._folders("cuda", 24.0), (["lm", "dit", "decoder"], "bf16"))
        self.assertEqual(self._folders("cuda", 16.0), (["lm-int8", "dit", "decoder"], "int8"))
        self.assertEqual(self._folders("cuda", 8.0), (["lm-int4", "dit", "decoder"], "int4"))

    def test_a_mac_loads_the_mlx_files_and_the_published_drafter(self) -> None:
        self.assertEqual(self._folders("mlx", 0.0)[0], ["lm-mlx-4bit", "dit", "decoder", "drafter"])

    def test_the_download_asks_for_those_folders_and_the_licence(self) -> None:
        with mock.patch.object(pack, "lane", lambda: "cuda"), mock.patch.object(pack, "_vram_gb", lambda: 12.0):
            patterns = music_helpers.music_repo_allow_patterns(ROW)
        self.assertEqual(patterns, ["lm-int8/*", "dit/*", "decoder/*", "LICENSE", "README.md"])

    def test_weights_count_only_when_every_folder_is_there(self) -> None:
        variant = music_helpers.find_music_variant(ROW)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pack, "lane", lambda: "cuda"), \
                mock.patch.object(pack, "_vram_gb", lambda: 24.0), \
                mock.patch.object(music_env, "hf_snapshot", lambda repo, revision: Path(tmp)):
            for folder in ("lm", "dit"):
                (Path(tmp) / folder).mkdir()
                (Path(tmp) / folder / "model.safetensors").write_bytes(b"x")
            self.assertIsNone(music_helpers.weights_source(variant))
            (Path(tmp) / "decoder").mkdir()
            (Path(tmp) / "decoder" / "model.safetensors").write_bytes(b"x")
            self.assertEqual(music_helpers.weights_source(variant), "hf-cache")

    def test_a_computer_without_a_published_program_is_told_so(self) -> None:
        with mock.patch.object(pack.platform, "system", lambda: "Linux"), \
                mock.patch.object(pack.platform, "machine", lambda: "aarch64"), \
                mock.patch.object(music_env, "lane", lambda: "cuda"):
            self.assertEqual(pack.lane(), "unsupported")
            self.assertTrue(pack.lane_unavailable_reason())


class LicenceRowTests(unittest.TestCase):
    def test_the_row_carries_the_link_the_licence_asks_for(self) -> None:
        licence = music_helpers.find_music_variant(ROW)["licence"]
        self.assertEqual((licence["attribution"], licence["attributionUrl"]), ("ACE Music", "https://acemusic.ai"))
        self.assertTrue(licence["acceptInApp"])
        self.assertEqual((licence["commercial"], licence["revenueCapUsd"], licence["gated"]), ("limited", 500_000, False))

    def test_the_readme_links_it_too(self) -> None:
        readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
        self.assertIn("[ACE Music](https://acemusic.ai)", readme)

    def test_description_and_lyrics_share_one_limit(self) -> None:
        variant = music_helpers.find_music_variant(ROW)
        music_runtime.check_text_length(variant, {"caption": "a" * 96, "lyrics": "b" * 4000})
        with self.assertRaisesRegex(ValueError, "4096 characters"):
            music_runtime.check_text_length(variant, {"caption": "a" * 97, "lyrics": "b" * 4000})
        music_runtime.check_text_length(variant, {"caption": "a" * 97, "lyrics": "b" * 4000, "instrumental": True})


class InstallTests(unittest.TestCase):
    def _install(self, archive: bytes, pinned: str) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)

        def download(url: str, target: Path, progress) -> None:
            self.assertEqual(url, f"{pack.RELEASE_URL}/acemusic-linux-x86_64.tar.gz")
            target.write_bytes(archive)
            progress(1.0)

        with mock.patch.object(pack, "PACK_DIR", home), \
                mock.patch.object(pack, "_platform_key", lambda: ("Linux", "x86_64")), \
                mock.patch.object(music_env, "lane", lambda: "cuda"), \
                mock.patch.dict(pack._MIN_FREE_GB, {"cuda": 0.0}), \
                mock.patch.dict(pack.ASSETS, {("Linux", "x86_64"): ("acemusic-linux-x86_64.tar.gz", pinned)}), \
                mock.patch("backend_service.routes.setup.tensorfold_native._download", download):
            pack._JOB.__init__()
            pack._run_install()
            self.installed = pack.is_installed()
        return home

    @staticmethod
    def _archive(script: str) -> bytes:
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode="w:gz") as tar:
            info = tarfile.TarInfo("acemusic")
            info.size, info.mode = len(script.encode()), 0o755
            tar.addfile(info, io.BytesIO(script.encode()))
        return out.getvalue()

    @unittest.skipIf(pack.os.name == "nt", "the stand-in program is a shell script")
    def test_installs_the_pinned_program_inside_the_pack_folder(self) -> None:
        archive = self._archive(f'#!/bin/sh\necho "acemusic {pack.VERSION} $XDG_CONFIG_HOME"\n')
        home = self._install(archive, hashlib.sha256(archive).hexdigest())
        self.assertEqual((pack._JOB.phase, pack._JOB.error), ("done", None))
        self.assertTrue(self.installed)
        self.assertIn(f"acemusic {pack.VERSION} {home / 'config'}", pack._JOB.log)
        settings = json.loads((home / "config" / "acemusic" / "settings.json").read_text(encoding="utf-8"))
        self.assertIs(settings["check_updates"], False)

    def test_a_wrong_download_installs_nothing(self) -> None:
        home = self._install(self._archive("#!/bin/sh\n"), "0" * 64)
        self.assertEqual(pack._JOB.phase, "error")
        self.assertIn("pinned checksum", pack._JOB.error)
        self.assertFalse(self.installed)
        self.assertFalse((home / "program").exists())

    def test_the_service_gets_no_token_and_sends_no_reports(self) -> None:
        with mock.patch.dict("os.environ", {"HF_TOKEN": "hf_secret", "ACEMUSIC_HOST": "0.0.0.0"}):
            env = pack.service_env()
        self.assertNotIn("HF_TOKEN", env)
        self.assertNotIn("ACEMUSIC_HOST", env)
        self.assertEqual((env["VLLM_NO_USAGE_STATS"], env["DO_NOT_TRACK"]), ("1", "1"))


class _Stub(BaseHTTPRequestHandler):
    """The parts of the service's HTTP API the app calls."""

    def log_message(self, *_args) -> None:
        pass

    def _reply(self, body, code: int = 200) -> None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        state = self.server.state
        if self.path.endswith("/flac"):
            return self._reply(_flac())
        if "/events" in self.path:
            since = int(self.path.rsplit("=", 1)[1])
            return self._reply({"status": state["status"], "events": [e for e in state["events"] if e["seq"] > since]})
        self._reply({"readiness": "ready"})

    def do_POST(self) -> None:  # noqa: N802
        state = self.server.state
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        state["calls"].append((self.path, body))
        if self.path.endswith("/stop") and state["stops"]:
            state["status"] = "stopped"
        if self.path == "/api/sessions" and state.get("refuse"):
            return self._reply({"error": state["refuse"]}, 400)
        self._reply({"id": f"song-{len(state['calls'])}"})


class _Clock:
    """``time`` for the client under test: each wait of the test's own thread moves the clock by 100 s and runs the
    next step of the script. Other threads (the idle watches) keep the real one."""

    def __init__(self, script) -> None:
        self.now, self._script, self._owner = 1000.0, script, threading.current_thread()

    def monotonic(self) -> float:
        return self.now if threading.current_thread() is self._owner else time.monotonic()

    def sleep(self, seconds: float) -> None:
        if threading.current_thread() is not self._owner:
            return time.sleep(seconds)
        self.now += 100.0
        self._script()


class EndServiceTests(unittest.TestCase):
    def test_the_service_ends_with_the_programs_it_started(self) -> None:
        script = ("import subprocess, sys, time; child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)']);"
                  "print(child.pid, flush=True); time.sleep(600)")
        with subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True) as service:
            model = psutil.Process(int(service.stdout.readline()))
            self.addCleanup(lambda: model.is_running() and model.kill())
            client.kill_tree(service)
            self.assertIsNotNone(service.poll())
            self.assertIn(model, psutil.wait_procs([model], timeout=60)[0])
            client.kill_tree(service)  # one that has ended is fine


class ServiceClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = LocalHTTPServer(("127.0.0.1", 0), _Stub)
        self.server.state = self.state = {"calls": [], "stops": True, "status": "complete", "events": [
            {"seq": 1, "event": "lm_progress", "stage": "music", "tokens": 25},
            {"seq": 2, "event": "stage_end", "stage": "music"},
        ]}
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.service = client.AceMusicService()
        self.service._port = self.server.server_address[1]
        self.service._model = "ace-music-v1-flash"
        self.service._process = mock.Mock(pid=2 ** 22 + 1, poll=lambda: None)
        patcher = mock.patch.object(client, "kill_tree")
        self.killed = patcher.start()
        self.addCleanup(patcher.stop)

    def _generate(self, **over):
        payload = {"model": "ace-music-v1-flash", "caption": "warm pop", "lyrics": "[verse]\nhello", "instrumental": False,
                   "seconds": 2.0, "variations": 1, "seed": 7, "key": "Bb minor", "bpm": 90, "out_dir": self.tmp.name, **over}
        return self.service.request("generate", 30.0, **payload)

    def test_takes_are_made_one_by_one_and_removed_from_the_service(self) -> None:
        events: list[dict] = []
        reply = self._generate(variations=2, on_event=events.append)
        posted = [body for path, body in self.state["calls"] if path == "/api/sessions"]
        self.assertEqual([body["seed"] for body in posted], [7, 8])
        self.assertEqual((posted[0]["keyscale"], posted[0]["bpm"], posted[0]["abc"]), ("B♭ minor", 90, False))
        self.assertEqual([t["duration_s"] for t in reply["tracks"]], [2.0, 2.0])
        self.assertEqual((reply["tracks"][0]["sample_rate"], reply["tracks"][0]["channels"]), (48_000, 2))
        self.assertTrue(all(Path(t["path"]).is_file() for t in reply["tracks"]))
        steps = [(e["step"], e["total"]) for e in events if e["event"] == "step"]
        self.assertEqual(steps, [(1, 4), (3, 4)])
        self.assertEqual(sum(body.get("action") == "delete_song" for _path, body in self.state["calls"]), 2)

    def test_planning_and_the_score_show_one_label_before_the_music(self) -> None:
        plan = [{"event": "lm_progress", "stage": "plan"}, {"event": "stage_end", "stage": "plan"}, {"event": "metadata"},
                {"event": "lm_progress", "stage": "abc"}, {"event": "stage_end", "stage": "abc"},
                {"event": "lm_progress", "stage": "music", "tokens": 25}, {"event": "stage_end", "stage": "music"},
                {"event": "metadata"}]
        self.state["events"] = [{"seq": n, **event} for n, event in enumerate(plan, 1)]
        events: list[dict] = []
        self._generate(on_event=events.append)
        labels = [e.get("stage") or "step" for e in events]
        changes = [label for n, label in enumerate(labels) if n == 0 or labels[n - 1] != label]
        self.assertEqual(changes, ["encode", "diffusion", "step", "decode", "write"])

    def test_memory_leaves_out_the_mapped_weight_files(self) -> None:
        process = mock.Mock(pid=1, **{"memory_full_info.return_value": mock.Mock(uss=3_000)})
        rollup = "Rss:  9000 kB\nPss:  8000 kB\nPss_Anon:  2 kB\nPss_File:  7000 kB\n"
        with mock.patch.object(client.Path, "read_text", return_value=rollup):
            self.assertEqual(client._own_bytes(process), 2_048)
        with mock.patch.object(client.Path, "read_text", side_effect=FileNotFoundError):  # Windows, Mac
            self.assertEqual(client._own_bytes(process), 3_000)

    def test_an_instrumental_sends_no_lyrics(self) -> None:
        self._generate(instrumental=True, lyrics="[Instrumental]")
        self.assertEqual(self.state["calls"][0][1]["lyrics"], "")

    def test_cancel_stops_the_song_and_keeps_the_model(self) -> None:
        self.state.update(status="running", events=[])
        with self.assertRaises(MusicCancelled):
            self._generate(cancel_check=lambda: True)
        self.assertIn("/api/sessions/song-1/stop", [path for path, _body in self.state["calls"]])
        self.assertTrue(self.service.running())
        self.killed.assert_not_called()

    def test_a_song_that_will_not_stop_takes_the_service_with_it(self) -> None:
        self.state.update(status="running", events=[], stops=False)
        with mock.patch.object(client, "_STOP_SONG_S", 0.2), self.assertRaises(MusicCancelled):
            self._generate(cancel_check=lambda: True)
        self.killed.assert_called_once()
        self.assertFalse(self.service.running())

    def test_the_services_own_error_reaches_the_user(self) -> None:
        self.state["refuse"] = "Too long."
        with self.assertRaisesRegex(MusicWorkerError, "Too long"):
            self._generate()
        self.state.update(refuse=None, status="failed", events=[{"seq": 1, "event": "error", "message": "Out of memory."}])
        with self.assertRaisesRegex(MusicWorkerError, "Out of memory"):
            self._generate()

    def _long_song(self, clock: _Clock) -> None:
        """A 220 s song on a Mac, with the time limit the app gives it."""
        self.state.update(status="running", events=[])
        with mock.patch.object(music_env, "lane", return_value="mlx"):
            timeout = music_client.generate_timeout_s(220, 1, ROW)
        with mock.patch.object(client, "time", clock):
            self.service.request("generate", timeout, model="ace-music-v1-flash", caption="warm pop", seconds=220.0,
                                 seed=7, out_dir=self.tmp.name)

    def test_a_slow_mac_finishes_its_song_as_long_as_events_come(self) -> None:
        def step() -> None:
            count = len(self.state["events"]) + 1
            self.state["events"].append({"seq": count, "event": "lm_progress", "stage": "music", "tokens": 500 * count})
            if count == 11:  # 1,100 s: an M2 was timed at 1,039 to 1,127 s for this length
                self.state["status"] = "complete"

        clock = _Clock(step)
        self._long_song(clock)
        self.assertEqual(clock.now - 1000.0, 1100.0)
        self.killed.assert_not_called()

    def test_five_minutes_of_silence_still_stop_a_song(self) -> None:
        clock = _Clock(lambda: None)
        with self.assertRaisesRegex(MusicWorkerError, "stopped making progress"):
            self._long_song(clock)
        self.assertEqual(clock.now - 1000.0, 400.0)  # the first look after 300 s
        self.killed.assert_called_once()

    def test_a_job_keeps_the_service_between_its_requests(self) -> None:
        with self.service.job():
            self.assertTrue(self.service.busy())
            self.assertFalse(self.service.stop_if_idle())
            self._generate()
            self.assertTrue(self.service.busy())
        self.assertFalse(self.service.busy())
        with self.assertRaises(ValueError), self.service.job():
            raise ValueError
        self.assertTrue(self.service.stop_if_idle())

    def test_idle_service_is_stopped_after_its_minutes(self) -> None:
        self.service.idle_minutes = 1
        self.assertFalse(self.service.idle_expired())
        self.assertTrue(self.service.idle_expired(time.monotonic() + 61))


class RouteTests(unittest.TestCase):
    def test_runtime_and_install_routes(self) -> None:
        from tests.test_video_routes import make_client, restore_env

        http, tmp, snapshot = make_client()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(restore_env, snapshot)
        block = http.get("/api/music/runtime").json()["runtime"]["acemusic"]
        self.assertEqual(block["engineVersion"], f"acemusic {pack.VERSION}")
        self.assertFalse(block["workerRunning"])
        with mock.patch.object(pack, "start_install", lambda: {"phase": "preflight"}):
            self.assertEqual(http.post("/api/music/acemusic/install").json()["phase"], "preflight")
        self.assertIn("phase", http.get("/api/music/acemusic/install/status").json())
        self.assertIn("phase", http.post("/api/music/acemusic/install/cancel").json())


if __name__ == "__main__":
    unittest.main()
