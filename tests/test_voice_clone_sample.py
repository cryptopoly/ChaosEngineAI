"""SND-09: with typed words a voice sample is only measured; without them an installed speech-to-text model hears it,
and when there is none the answer says so instead of fetching one. No real model runs and nothing is downloaded.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service import voice_clone, voice_library, voice_runtime
from tests.test_voice_clone import make_wav
from tests.voice_stand_in import StandInWorkerCase


def model(key: str, installed: bool, default: bool = False, **extra) -> dict:
    return {"id": f"repo/{key}", "key": key, "name": key.title(), "sizeGb": 2.5, "installed": installed,
            "default": default, **extra}


class SampleTests(StandInWorkerCase):
    def create(self, words: str, rows: list[dict], chosen: str = "") -> tuple:
        def resolve(model_id: str | None) -> tuple[str, str]:
            if model_id == "gone":
                raise voice_runtime.UnknownSttModelError("Unknown speech-to-text model 'gone'.")
            return "x", model_id or next(row["id"] for row in rows if row["default"])

        with mock.patch.object(voice_runtime, "list_stt_models", return_value=rows), \
             mock.patch.object(voice_runtime, "load_settings", return_value={"sttModel": chosen}), \
             mock.patch.object(voice_runtime, "resolve_stt_model", side_effect=resolve), \
             mock.patch.object(voice_runtime, "transcribe_file", return_value={"text": "heard", "durationS": 6.0}) as heard:
            answer = self.client.post(
                "/api/voice/clone/voices", files={"sample": ("s.wav", make_wav(), "audio/wav")},
                data={"speakerName": "A", "basis": "own", "permissionConfirmed": "true", "name": "A", "referenceText": words})
        return answer, [call.args[1] for call in heard.call_args_list]

    def text_of(self, answer) -> str:
        self.assertEqual(answer.status_code, 200, answer.text)
        return voice_library.get(answer.json()["id"])["text"]

    def test_typed_words_need_no_speech_model(self) -> None:
        answer, heard = self.create("My own words.", [model("big", installed=False, default=True)])
        self.assertEqual((self.text_of(answer), heard, self.asked()), ("My own words.", [], ["length"]))
        self.assertEqual(voice_library.get(answer.json()["id"])["durationS"], 6.0)

    def test_without_words_the_chosen_model_hears_it_else_an_installed_one(self) -> None:
        big, small, base = model("big", True, default=True), model("small", True), model("base", True)
        broken = model("gpu", True, gpuFacts={"kind": "memory"})
        for name, rows, chosen, used in (
            ("the chosen one", [big, small, base], "repo/base", "repo/base"),
            ("none chosen: the default", [small, big], "", "repo/big"),
            ("the chosen one is not here: the default", [small, big, model("base", False)], "repo/base", "repo/big"),
            ("nor is the default: one that is", [model("big", False, default=True), small], "", "repo/small"),
            ("a model no longer offered", [small, big], "gone", "repo/big"),
            ("one this GPU cannot run", [broken, model("big", False, default=True), small], "repo/gpu", "repo/small"),
        ):
            with self.subTest(name):
                answer, heard = self.create(" ", rows, chosen)
                self.assertEqual((self.text_of(answer), heard), ("heard", [used]))
        self.assertEqual(self.asked(), [])

    def test_without_words_and_without_a_model_it_says_what_is_missing_and_fetches_nothing(self) -> None:
        answer, heard = self.create("", [model("small", False), model("big", False, default=True)])
        self.assertEqual((answer.status_code, answer.json()["code"], answer.json()["action"], heard),
                         (503, "stt_model_missing", "download-model", []))
        self.assertIn("Big (2.5 GB)", answer.json()["detail"])
        self.assertEqual(voice_clone.list_voices(), [])

    def test_a_file_that_is_no_sound_is_named_as_that(self) -> None:
        from backend_service.voice_client import VoiceWorkerError

        with mock.patch("backend_service.voice_client.VoiceWorker.request", side_effect=VoiceWorkerError(
                "av.error.InvalidDataError: [Errno 1094995529] Invalid data found when processing input")):
            answer, _heard = self.create("Words.", [])
        self.assertEqual(answer.json()["code"], "audio_unreadable")


class LengthTests(unittest.TestCase):
    def test_the_worker_measures_without_a_model(self) -> None:
        from backend_service import voice_worker

        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "s.wav"
            sample.write_bytes(make_wav())
            with mock.patch.object(voice_worker, "decode_audio", return_value=[0.0] * (voice_worker.STT_SAMPLE_RATE * 7 // 2)) as decode:
                self.assertEqual(voice_worker._COMMANDS["length"]({"path": str(sample)}), {"durationS": 3.5})
        decode.assert_called_once_with(str(sample))


if __name__ == "__main__":
    unittest.main()
