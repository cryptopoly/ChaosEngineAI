"""Finished work is kept: a transcript or a cloned speech that the Voice Library's folder does not take comes back
with the reason, and can be saved later. No real model runs.
"""

from __future__ import annotations

import errno
import json
import unittest
from pathlib import Path
from unittest import mock

from backend_service import voice_clone, voice_env, voice_library, voice_runtime, voice_speak
from tests.test_voice_clone import make_wav
from tests.voice_stand_in import StandInWorkerCase

FULL = OSError(errno.ENOSPC, "No space left on device")
DENIED = PermissionError(errno.EACCES, "Permission denied")
HEARD = {"text": "Hello there.", "segments": [{"start": 0.0, "end": 1.5, "text": "Hello there.", "speaker": 0,
                                               "words": [{"start": 0.0, "end": 0.5, "text": "Hello"}]}],
         "language": "en", "durationS": 1.5, "seconds": 0.2, "backend": "mlx", "model": "parakeet"}


class TranscriptTests(StandInWorkerCase):
    def transcript(self, **extra) -> dict:
        with mock.patch.object(voice_runtime, "transcribe_file", return_value=dict(HEARD)):
            answer = self.client.post("/api/voice/transcribe", data={"save": "true", **extra},
                                      files={"audio": ("Interview.mp3", b"sound", "audio/mpeg")})
        self.assertEqual(answer.status_code, 200, answer.text)
        return answer.json()

    def test_a_saved_one_says_so(self) -> None:
        done = self.transcript()
        self.assertTrue(done["saved"])
        self.assertEqual(voice_library.get(done["libraryId"])["title"], "Interview")
        self.assertNotIn("saved", self.transcript(save="false"))

    def test_the_transcript_comes_back_and_save_again_keeps_it_with_its_sound(self) -> None:
        for failure, code in ((FULL, "disk_full"), (DENIED, "library_unwritable")):
            with self.subTest(code=code), mock.patch.object(voice_library, "_write", side_effect=failure):
                done = self.transcript()
                again = self.client.post("/api/voice/library/transcript",
                                         files={"transcript": ("t.json", json.dumps(done), "application/json")})
            self.assertEqual((done["text"], done["saved"], done["saveError"]["code"]), ("Hello there.", False, code))
            self.assertNotIn("libraryId", done)
            self.assertIn(str(failure.strerror), done["saveError"]["detail"])
            self.assertEqual((again.status_code, again.json()["code"]), (507, code))
            self.assertEqual(list(voice_library.library_dir().iterdir()), [])  # no sound without its text stays behind

        kept = self.client.post("/api/voice/library/transcript", files={
            "transcript": ("t.json", json.dumps(done), "application/json"),
            "audio": ("Interview.mp3", b"sound", "audio/mpeg")})
        self.assertEqual(kept.status_code, 200, kept.text)
        item = self.client.get(f"/api/voice/library/{kept.json()['id']}").json()
        self.assertEqual({k: item[k] for k in ("kind", "title", "source", "text", "language", "model", "audio")},
                         {"kind": "transcript", "title": "Interview", "source": "Interview.mp3", "text": "Hello there.",
                          "language": "en", "model": "parakeet", "audio": ".mp3"})
        self.assertEqual((item["segments"][0]["speaker"], item["segments"][0]["words"][0]["text"]), (0, "Hello"))
        self.assertEqual(self.client.get(f"/api/voice/library/{item['id']}/audio").content, b"sound")

    def test_a_long_transcript_and_one_without_its_sound(self) -> None:
        long = {**HEARD, "text": "word " * 300_000}  # over the 1 MB a form field may have
        kept = self.client.post("/api/voice/library/transcript", data={"source": "Interview.mp3"},
                                files={"transcript": ("t.json", json.dumps(long), "application/json")})
        self.assertEqual(kept.status_code, 200, kept.text)
        self.assertEqual((kept.json()["title"], kept.json()["audio"], len(kept.json()["text"])), ("Interview", None, 1_500_000))

    def test_what_is_no_transcript_is_refused(self) -> None:
        for raw in ("not json", "[]", json.dumps({"segments": []}), json.dumps({"text": 5})):
            with self.subTest(raw=raw):
                answer = self.client.post("/api/voice/library/transcript", files={"transcript": ("t.json", raw, "application/json")})
                self.assertEqual(answer.status_code, 422)
        self.assertEqual(self.saved(), [])

    def test_a_long_transcript_without_spaces_can_be_saved_later(self) -> None:
        """The words of a script without spaces are as long as its sentences, and one part can hold them all."""
        words = [{"start": 0.0, "end": 9.0, "text": "\u0e01" * 450}] * 6_000
        made = {"text": "\u0e01" * 30_000, "segments": [{"start": 0.0, "end": 9.0, "text": "\u0e01" * 30_000, "words": words}]}
        kept = self.client.post("/api/voice/library/transcript",
                                files={"transcript": ("t.json", json.dumps(made), "application/json")})
        self.assertEqual(kept.status_code, 200, kept.text)

    def test_the_other_ways_into_the_library_name_the_reason_too(self) -> None:
        item = voice_library.create("speech", {"text": "Once upon a time"})
        with mock.patch.object(voice_library, "_write", side_effect=FULL):
            speech = self.client.post("/api/voice/library/speech", data={"text": "Good evening."},
                                      files={"audio": ("s.wav", b"RIFF", "audio/wav")})
            renamed = self.client.post(f"/api/voice/library/{item['id']}", json={"title": "Story"})
        for answer in (speech, renamed):
            self.assertEqual((answer.status_code, answer.json()["code"]), (507, "disk_full"))

    def test_a_disk_too_full_to_take_the_file_says_so(self) -> None:
        with mock.patch("backend_service.routes.voice.tempfile.NamedTemporaryFile") as temp:
            temp.return_value.__enter__.return_value.name = str(self.folder / "upload")
            temp.return_value.__enter__.return_value.write.side_effect = FULL
            answer = self.client.post("/api/voice/transcribe", files={"audio": ("a.wav", b"RIFF", "audio/wav")})
        self.assertEqual((answer.status_code, answer.json()["code"]), (507, "disk_full"))


class ClonedSpeechTests(StandInWorkerCase):
    def setUp(self) -> None:
        super().setUp()
        for patch in (
            mock.patch.object(voice_clone, "snapshot_dir", return_value=self.folder),
            mock.patch.object(voice_clone, "available_here", return_value=True),
            mock.patch.object(voice_env, "watermark_installed", return_value=True),
            mock.patch("backend_service.voice_clone_safety.apply_watermark", return_value=True),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        sample = self.folder / "sample.wav"
        sample.write_bytes(make_wav())
        self.voice = voice_clone.create_voice(
            speaker_name="A", basis="own", permission_confirmed=True, name="A", sample_text=None, sample_audio=sample,
            sample_ext=".wav", origin="ui", transcribe=lambda _path: {"text": "hello", "durationS": 6.0})

    def test_a_cloned_speech_comes_back_when_it_cannot_be_saved(self) -> None:
        body = {"text": "Good evening.", "voice": f"clone:{self.voice['id']}"}
        # The tag names the second it was made: the same one for both.
        now = mock.patch.object(voice_clone.time, "strftime", return_value="2026-12-24T12:00:00+0000")
        now.start()
        self.addCleanup(now.stop)
        kept = self.client.post("/api/voice/speak", json=body).json()
        self.assertTrue(kept["saved"] and kept["libraryId"])
        with mock.patch.object(voice_library, "_write", side_effect=FULL):
            answer = self.client.post("/api/voice/speak", json=body)
        self.assertEqual(answer.status_code, 200, answer.text)
        done = answer.json()
        self.assertEqual((done["saved"], done["libraryId"], done["saveError"]["code"]), (False, None, "disk_full"))
        self.assertEqual(done["audio"], kept["audio"])  # watermarked and tagged, as a saved one is
        self.assertEqual([done[k] for k in ("durationS", "modelName", "clonedVoice")], [kept[k] for k in ("durationS", "modelName", "clonedVoice")])

    def test_a_voice_that_cannot_be_saved_names_the_reason(self) -> None:
        with mock.patch.object(voice_clone, "create_voice", side_effect=FULL):
            answer = self.client.post("/api/voice/clone/voices", files={"sample": ("s.wav", make_wav(), "audio/wav")},
                                      data={"speakerName": "A", "basis": "own", "permissionConfirmed": "true", "referenceText": "Hi."})
        self.assertEqual((answer.status_code, answer.json()["code"]), (507, "disk_full"))

    def test_a_cancel_while_the_watermark_is_put_in_saves_nothing(self) -> None:
        def cancelled(*_args, **_kwargs) -> bool:
            self.assertTrue(self.cancel("speak", "one"))
            return True

        with mock.patch("backend_service.voice_clone_safety.apply_watermark", side_effect=cancelled):
            answer = self.client.post("/api/voice/speak", json={"text": "Hi.", "voice": f"clone:{self.voice['id']}", "runId": "one"})
        self.assertEqual(answer.status_code, 499, answer.text)
        self.assertEqual(self.saved(), [])

    def test_the_answer_without_a_sound_is_a_plain_error(self) -> None:
        """Agents' ``/clone/speak`` answers with a Library entry, so without one it has nothing to give."""
        with mock.patch.object(voice_library, "_write", side_effect=FULL):
            answer = self.client.post("/api/voice/clone/speak", json={"voiceId": self.voice["id"], "text": "Hi."})
        self.assertEqual((answer.status_code, answer.json()["code"]), (503, "disk_full"))


if __name__ == "__main__":
    unittest.main()
