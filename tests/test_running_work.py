"""What a restart would end (SC-11): each kind of work is named while it runs and gone when it ends."""

import importlib
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.app import create_app
from backend_service.helpers import running_work as rw
from backend_service.helpers.chat_room import in_use
from backend_service.helpers.job_queue import HEAVY_JOBS
from backend_service.progress import BENCHMARK_PROGRESS, IMAGE_PROGRESS

IDLE = {"replies": 0, "jobs": [], "waiting": 0, "downloads": [], "installs": []}


def state(replies=0, downloads=()):
    return SimpleNamespace(active_requests=replies, download_status=lambda: list(downloads))


class RunningWorkTests(unittest.TestCase):
    def test_nothing_running(self) -> None:
        self.assertFalse(in_use())
        self.assertEqual(rw.running_work(state(downloads=[{"repo": "a/b", "state": "completed"}])), IDLE)

    def test_replies_and_downloads(self) -> None:
        found = rw.running_work(state(2, [{"repo": "a/b", "state": "downloading"}, {"repo": "c/d", "state": "failed"}]))
        self.assertEqual((found["replies"], found["downloads"]), (2, ["a/b"]))

    def test_a_render_is_named_once_with_its_step_and_the_jobs_behind_it_are_counted(self) -> None:
        IMAGE_PROGRESS.begin(run_label="Qwen-Image 2.1", total_steps=40)
        waiter = HEAVY_JOBS
        try:
            with HEAVY_JOBS.slot("image", "ui", "qwen-image"):
                ticket = waiter.enqueue("video", "ui", "ltx")
                try:
                    found = rw.running_work(state())
                finally:
                    waiter.cancel_waiting(ticket_id=ticket.id)
        finally:
            IMAGE_PROGRESS.finish()
        self.assertEqual([(job["kind"], job["label"], job["totalSteps"]) for job in found["jobs"]], [("image", "Qwen-Image 2.1", 40)])
        self.assertEqual(found["waiting"], 1)
        self.assertEqual(rw.running_work(state()), IDLE)

    def test_speech_an_upscale_and_a_benchmark_are_named_too(self) -> None:
        with HEAVY_JOBS.slot("voice", "ui", "speech"):
            self.assertEqual(rw.running_work(state())["jobs"], [{"kind": "voice", "label": "speech", "step": 0, "totalSteps": 0}])
        BENCHMARK_PROGRESS.begin(run_label="Qwen3-8B", total_steps=0)
        try:
            self.assertEqual([job["kind"] for job in rw.running_work(state())["jobs"]], ["benchmark"])
        finally:
            BENCHMARK_PROGRESS.finish()

    def test_every_install_record_exists_reads_idle_and_is_seen_while_it_runs(self) -> None:
        for name, (module, attribute) in rw.INSTALL_JOBS.items():
            with self.subTest(name):
                job = getattr(importlib.import_module(module), attribute)
                self.assertNotIn(name, rw._installs())
                record = job.to_dict()
                record.update({"running": True} if "running" in record else {"phase": "installing", "done": False})
                with mock.patch.object(type(job), "to_dict", return_value=record):
                    self.assertIn(name, rw._installs())
                record.update({"running": False} if "running" in record else {"phase": "done", "done": True})
                with mock.patch.object(type(job), "to_dict", return_value=record):
                    self.assertNotIn(name, rw._installs())

    def test_a_package_installed_inside_a_request_is_seen_through_its_process(self) -> None:
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "pip", "install"])
        try:
            self.assertEqual(rw._installs(), ["pythonPackage"])
        finally:
            child.kill()
            child.wait()
        self.assertEqual(rw._installs(), [])

    def test_the_route_answers_and_an_error_is_not_read_as_idle(self) -> None:
        fake = SimpleNamespace(active_requests=1, download_status=lambda: [], runtime=mock.Mock(), settings={}, server_port=8876)
        client = TestClient(create_app(state=fake, api_token="app-token"), raise_server_exceptions=False)
        client.headers.update({"Authorization": "Bearer app-token"})
        self.assertEqual(client.get("/api/running-work").json(), {**IDLE, "replies": 1})
        with mock.patch.object(rw, "_installs", side_effect=OSError("disk")):
            self.assertEqual(client.get("/api/running-work").status_code, 500)


if __name__ == "__main__":
    unittest.main()
