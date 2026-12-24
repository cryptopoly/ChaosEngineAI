"""The E2E check of Cancel (``scripts/e2e_phases/voice_cancel.py``) against the real routes and queue with a stand-in
for the worker, so that the check itself is known to work and to fail when it should."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service.helpers.job_queue import HEAVY_JOBS
from tests.test_voice_clone import make_wav
from tests.voice_stand_in import StandInWorkerCase, until

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from e2e_phases import voice_cancel  # noqa: E402

STT = "mlx-community/whisper-small-mlx"


class VoiceCancelCheckTests(StandInWorkerCase):
    def setUp(self) -> None:
        super().setUp()
        for patch in (mock.patch.object(voice_cancel, "WAIT_S", 60.0), mock.patch.object(voice_cancel, "LONG_S", 1.0),
                      mock.patch("backend_service.voice_runtime.resolve_stt_model", return_value=("mlx-whisper", STT)),
                      mock.patch("backend_service.voice_runtime._hf_snapshot_path", return_value=self.folder)):
            patch.start()
            self.addCleanup(patch.stop)
        self.suite = SimpleNamespace(_voice_http=self.http)

    def http(self, method: str, path: str, *, body: bytes | None = None, content_type: str = "", timeout: float = 0) -> tuple[int, bytes]:
        if path == "/api/voice/transcribe":
            self.hold()
        answer = self.client.request(method, path, content=body, headers={"Content-Type": content_type})
        if path.endswith("/cancel"):
            self.let_go()
        return answer.status_code, answer.content

    def test_it_passes_on_the_routes_as_they_are(self) -> None:
        status, reason, detail = voice_cancel.check(self.suite, STT, make_wav())
        self.assertEqual((status, reason), ("pass", ""))
        self.assertGreater(detail["transcriptChars"], 0)
        self.assertNotIn("This must not be made.", self.asked()[:2])

    def test_it_fails_when_a_cancel_ends_everything(self) -> None:
        from backend_service import voice_client

        def everything(_run_id: str) -> bool:
            until(lambda: self.asked())  # the transcript has reached the worker: before, there is nothing to end
            HEAVY_JOBS.cancel_studio("voice", lambda: False, _run_id)
            return voice_client.interrupt_all() or True

        with mock.patch("backend_service.routes.voice._cancel_run", side_effect=everything):
            status, reason, _ = voice_cancel.check(self.suite, STT, make_wav())
        self.assertEqual(status, "fail")
        self.assertIn("the transcript ended with the speech", reason)

    def test_it_skips_without_a_model_or_a_voice(self) -> None:
        self.assertEqual(voice_cancel.check(self.suite, None, make_wav())[0], "skip")
        self.assertEqual(voice_cancel.check(self.suite, STT, None)[0], "skip")
        self.assertEqual(self.asked(), [])


if __name__ == "__main__":
    unittest.main()
