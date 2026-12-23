"""PF-6: what one answer of ``/api/workspace`` may cost. The page asks for it every five seconds while it is open."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service.app import ChaosEngineState
from tests.test_backend_service import fake_library, make_test_client


class WorkspaceCostTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        # The real system snapshot, which is what costs.
        self.state = ChaosEngineState(
            library_provider=fake_library, settings_path=root / "settings.json",
            benchmarks_path=root / "benchmarks.json", chat_sessions_path=root / "chats.json",
        )
        self.client = make_test_client(self.state)

    def test_the_runtime_is_asked_for_its_status_once(self) -> None:
        with mock.patch.object(self.state.runtime, "status", wraps=self.state.runtime.status) as status:
            answer = self.client.get("/api/workspace").json()
        self.assertEqual(status.call_count, 1)
        self.assertEqual(answer["server"]["status"], "running" if answer["runtime"]["serverReady"] else "idle")
        self.assertEqual(answer["server"]["requestsServed"], answer["runtime"]["requestsServed"])

    def test_memory_and_processes_are_read_without_starting_a_program(self) -> None:
        from backend_service.helpers import hardware_class

        for case, limit in (("a Mac whose GPU limit is known", (64.0, 51.8)), ("one where it cannot be read", None)):
            with self.subTest(case), mock.patch.object(hardware_class, "_read_metal_working_set_gb", return_value=limit):
                hardware_class.reset_metal_cache()
                self.addCleanup(hardware_class.reset_metal_cache)
                self.poll_starts_no_program()

    def poll_starts_no_program(self) -> None:
        import subprocess

        started: list[str] = []
        real = subprocess.Popen

        class Popen(real):  # subclassed: ``subprocess.run`` uses it as a context manager
            def __init__(self, args, *rest, **options):
                started.append(Path(args if isinstance(args, str) else str(args[0])).name)
                super().__init__(args, *rest, **options)

        self.client.get("/api/workspace")  # what is asked once and kept (the chip, the GPU's total memory)
        with mock.patch("subprocess.Popen", Popen):
            self.assertEqual(self.client.get("/api/workspace").status_code, 200)
        self.assertFalse({"sysctl", "top"} & set(started), started)


if __name__ == "__main__":
    unittest.main()
