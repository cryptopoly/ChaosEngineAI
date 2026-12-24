"""What Video Studio reads of a picked start picture and vocal before a run: size, small copy, length, and a readable
refusal for a file a run would refuse."""

from __future__ import annotations

import base64
import io
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from backend_service.routes import video_inputs
from tests.test_lipsync import _ffmpeg, _write_wav


class VideoInputTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        app = FastAPI()
        app.include_router(video_inputs.router)
        self.client = TestClient(app)

    def ask(self, kind: str, path: Path | str):
        return self.client.post(f"/api/video/inputs/{kind}", json={"path": str(path)})

    def _copy_size(self, answer: dict) -> tuple[int, int]:
        with Image.open(io.BytesIO(base64.b64decode(answer["previewUrl"].split(",")[1]))) as copy:
            return copy.size

    def test_a_picture_answers_its_size_and_a_small_copy(self) -> None:
        path = self.folder / "tall.png"
        Image.new("RGBA", (768, 1344), (200, 30, 30, 255)).save(path)
        answer = self.ask("picture", path).json()
        self.assertEqual((answer["width"], answer["height"]), (768, 1344))
        self.assertEqual(max(self._copy_size(answer)), 320)

    def test_a_photo_that_lies_on_its_side_is_measured_as_it_is_seen(self) -> None:
        path = self.folder / "phone.jpg"
        exif = Image.Exif()
        exif[0x0112] = 6
        Image.new("RGB", (1200, 800)).save(path, exif=exif)
        answer = self.ask("picture", path).json()
        self.assertEqual((answer["width"], answer["height"]), (800, 1200))
        width, height = self._copy_size(answer)
        self.assertLess(width, height)

    def test_a_file_a_run_would_refuse_is_refused_with_its_reason(self) -> None:
        damaged = self.folder / "broken.png"
        damaged.write_bytes(b"not a picture")
        song = self.folder / "song.mp3"
        song.write_bytes(b"ID3")
        for kind, path, reason in (
            ("picture", damaged, "cannot be opened"),
            ("picture", self.folder / "gone.png", "not found"),
            ("picture", song, "PNG, JPEG or WebP"),
            ("vocal", song, "WAV or FLAC"),
            ("vocal", self.folder / "gone.wav", "not found"),
            ("vocal", damaged, "audio"),
        ):
            with self.subTest(kind=kind, file=path.name):
                response = self.ask(kind, path)
                self.assertEqual(response.status_code, 400)
                self.assertIn(reason, response.json()["detail"])

    @unittest.skipUnless(_ffmpeg(), "needs ffmpeg")
    def test_a_vocal_answers_its_length(self) -> None:
        path = _write_wav(self.folder / "vocal.wav", 3.5)
        self.assertAlmostEqual(self.ask("vocal", path).json()["seconds"], 3.5, places=1)


if __name__ == "__main__":
    unittest.main()
