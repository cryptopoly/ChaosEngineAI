"""The phase 1 check of what is attached to a chat (``scripts/e2e_phases/chat_files.py``), against an in-process app."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service.inference.base import GenerationResult
from tests.test_chat_documents import _Attached

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from e2e_phases import chat_files  # noqa: E402


class ChatFilesCheckTests(_Attached):
    def setUp(self):
        super().setUp()

        def reads_the_document(**ask):
            known = "Zebulon" in (ask["system_prompt"] or "")
            return GenerationResult(text="It is Zebulon." if known else "I do not know.", finishReason="stop", promptTokens=9,
                                    completionTokens=4, totalTokens=13, tokS=1.0, responseSeconds=0.1, runtimeNote=None)

        self.runtime.generate = reads_the_document

    def run_check(self):
        def http(method, path, *, body=None, content_type=None, timeout=0):
            headers = {"content-type": content_type} if content_type else {}
            answer = self.client.request(method, path, content=body, headers=headers)
            return answer.status_code, answer.content

        return chat_files.ask_about_files(SimpleNamespace(_voice_http=http))

    def test_it_passes_on_this_app(self):
        status, reason, detail = self.run_check()
        self.assertEqual((status, reason), ("pass", ""))
        self.assertEqual(detail["answer"], "It is Zebulon.")

    def test_it_fails_when_the_model_gets_nothing_of_the_document(self):
        with mock.patch("backend_service.state.chat_turn.documents_for", return_value=("", [])):
            status, reason, _detail = self.run_check()
        self.assertEqual(status, "fail")
        self.assertIn("nothing of it", reason)

    def test_without_an_mlx_model_it_is_skipped(self):
        self.assertEqual(chat_files.check(None, SimpleNamespace(local_mlx_models=[]))[0], "skip")
