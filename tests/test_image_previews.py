"""Saved pictures by address (M2): the list and the generate, upscale and delete answers carry a short ``previewUrl``,
and ``/preview`` and ``/file`` send the picture itself: path safety, sign-in, headers, the disk cache and its limit."""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
from PIL import Image

from backend_service.app import create_app
from backend_service.helpers import image_artifacts, image_preview
from backend_service.state import ChaosEngineState
from tests.test_backend_service import FakeRuntime, fake_library, fake_system_snapshot

TOKEN = "picture-token"
SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><rect width="8" height="8"/></svg>'


def _png(width: int, height: int, noise: int = 80) -> bytes:
    out = io.BytesIO()
    Image.effect_noise((width, height), noise).convert("RGB").save(out, "PNG")
    return out.getvalue()


class PictureAddressTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.outputs = self.dir / "outputs"
        self.outputs.mkdir()
        patcher = mock.patch("backend_service.app._current_image_outputs_dir", return_value=self.outputs)
        patcher.start()
        self.addCleanup(patcher.stop)
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot, library_provider=fake_library,
            settings_path=self.dir / "settings.json", benchmarks_path=self.dir / "bench.json",
            library_cache_path=self.dir / "library.json", chat_sessions_path=self.dir / "chats.json",
        )
        state.runtime = FakeRuntime()
        self.client = TestClient(create_app(state=state, api_token=TOKEN), base_url="http://127.0.0.1")
        self.auth = {"Authorization": f"Bearer {TOKEN}"}

    def save(self, artifact_id: str = "img-1", data: bytes | None = None, **extra) -> dict:
        return image_artifacts._save_image_artifact({
            "artifactId": artifact_id, "modelId": "m", "modelName": "M", "prompt": "a pier", "width": 700, "height": 350,
            "seed": 1, "createdAt": "2026-12-01T10:00:00Z", "imageBytes": data or _png(1400, 700), "imageExtension": "png",
            **extra,
        }, self.outputs)

    def sidecar(self, artifact_id: str, **fields) -> Path:
        path = next(self.outputs.rglob(f"{artifact_id}.json"))
        path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))
        return path

    def get(self, path: str, **kwargs):
        return self.client.get(f"/api/images/outputs/{path}", headers={**self.auth, **kwargs.pop("headers", {})}, **kwargs)

    def cached(self) -> list[Path]:
        folder = image_preview.cache_dir(self.outputs)
        return sorted(folder.iterdir()) if folder.is_dir() else []

    # ---- small answers ----
    def test_the_list_sends_an_address_not_the_picture(self):
        for index in range(3):
            self.save(f"img-{index}", projectId="p1", projectName="Harbour")
        response = self.client.get("/api/images/outputs", headers=self.auth)
        self.assertLess(len(response.content), 3 * 2000)
        rows = {row["artifactId"]: row for row in response.json()["outputs"]}
        self.assertEqual(rows["img-1"]["previewUrl"], "/api/images/outputs/img-1/preview")
        self.assertEqual(rows["img-1"]["projectName"], "Harbour")

    def test_generate_and_delete_answer_without_the_list(self):
        for index in range(5):
            self.save(f"old-{index}")
        made = self.save("img-new")
        # Free memory of its own: the check before a run would otherwise ask the computer the test runs on.
        with mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(256.0, 10.0)), \
                mock.patch("backend_service.routes.images._generate_image_artifacts", return_value=([made], {"activeEngine": "x"})):
            response = self.client.post("/api/images/generate", headers=self.auth, json={
                "modelId": "black-forest-labs/FLUX.1-schnell", "prompt": "x", "width": 512, "height": 512, "steps": 4, "guidance": 3.5})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([row["artifactId"] for row in response.json()["artifacts"]], ["img-new"])
        self.assertNotIn("old-1", response.text)
        self.assertLess(len(response.content), 2000)
        gone = self.client.delete("/api/images/outputs/old-1", headers=self.auth)
        self.assertEqual(gone.json(), {"deleted": "old-1"})

    # ---- the pictures a saved one was made from (M6) ----
    def test_the_detail_names_the_saved_pictures_that_are_gone(self):
        here, gone = self.dir / "fox.png", str(self.dir / "sea.png")
        here.write_bytes(_png(8, 8))
        self.save(referenceImagePaths=[str(here), gone], imageStrength=0.35)
        detail = self.get("img-1").json()
        self.assertEqual(detail["missingPictures"], [gone])
        self.assertEqual(detail["artifact"]["referenceImagePaths"], [str(here), gone])
        self.assertEqual(detail["artifact"]["imageStrength"], 0.35)

    def test_the_detail_checks_only_the_paths_in_the_record(self):
        self.save("plain")
        asked = self.get("plain?referenceImagePaths=/etc/passwd&missingPictures=/etc/none").json()
        self.assertEqual(asked["missingPictures"], [])
        self.assertIsNone(asked["artifact"]["imageStrength"])
        self.save("odd", referenceImagePaths=["a\0b.png", ""])
        self.assertEqual(self.get("odd").json()["missingPictures"], ["a\0b.png"])

    # ---- the picture itself ----
    def test_a_card_gets_a_small_copy_with_cache_headers_made_once(self):
        self.save()
        response = self.get("img-1/preview")
        self.assertEqual((response.status_code, response.headers["content-type"]), (200, "image/webp"))
        self.assertIn("private", response.headers["cache-control"])
        self.assertRegex(response.headers["cache-control"], r"max-age=\d{4,}")
        with Image.open(io.BytesIO(response.content)) as small:
            self.assertEqual(small.size, (640, 320))
        self.assertEqual(len(self.cached()), 1)
        with mock.patch.object(image_preview, "_reduced", side_effect=AssertionError("made twice")):
            self.assertEqual(self.get("img-1/preview").content, response.content)

    def test_a_fast_scroll_never_takes_every_server_thread(self):
        # 2,000 pictures scrolled through asked for hundreds of copies at once, and nothing else was answered.
        self.save()
        running, most, lock = 0, 0, threading.Lock()

        def slow(real, outputs, size):
            nonlocal running, most
            with lock:
                running += 1
                most = max(most, running)
            time.sleep(0.05)
            with lock:
                running -= 1
            return b"x", "image/webp"

        with self.client, mock.patch.object(image_preview, "preview", slow), ThreadPoolExecutor(30) as pool:
            answers = list(pool.map(lambda _: self.get("img-1/preview").status_code, range(30)))
        self.assertEqual(set(answers), {200})
        self.assertLessEqual(most, 4)

    def test_the_large_size_is_the_file_itself_until_it_is_very_large(self):
        data = Path(self.save()["imagePath"]).read_bytes()
        response = self.get("img-1/preview", params={"size": 2048})
        self.assertEqual((response.headers["content-type"], response.content), ("image/png", data))
        self.assertEqual(self.cached(), [])
        self.save("img-wide", _png(2600, 1300))
        with Image.open(io.BytesIO(self.get("img-wide/preview", params={"size": 2048}).content)) as shown:
            self.assertEqual(shown.size, (2048, 1024))
        with mock.patch.object(image_preview, "_WHOLE_FILE_MAX_BYTES", 1000):
            self.assertEqual(self.get("img-1/preview", params={"size": 2048}).headers["content-type"], "image/webp")

    def test_a_picture_with_transparency_keeps_it(self):
        out = io.BytesIO()
        Image.new("RGBA", (900, 900), (10, 20, 30, 0)).save(out, "PNG")
        self.save(data=out.getvalue())
        with Image.open(io.BytesIO(self.get("img-1/preview").content)) as small:
            self.assertEqual(small.convert("RGBA").getpixel((5, 5))[3], 0)

    def test_an_unknown_size_is_refused(self):
        self.save()
        for size in ("641", "0", "-1", "big"):
            self.assertIn(self.get("img-1/preview", params={"size": size}).status_code, (400, 422), size)

    def test_the_file_is_the_original(self):
        data = Path(self.save()["imagePath"]).read_bytes()
        response = self.get("img-1/file")
        self.assertEqual((response.headers["content-type"], response.content), ("image/png", data))

    def test_a_renamed_metadata_file_still_finds_its_picture(self):
        self.save()
        path = self.sidecar("img-1")
        path.rename(path.with_name("holiday.json"))
        self.assertEqual(self.get("img-1/preview").status_code, 200)

    def test_one_picture_is_looked_up_without_reading_the_list(self):
        self.save()
        self.save("img-2")
        with mock.patch.object(image_artifacts, "_read_metadata", wraps=image_artifacts._read_metadata) as read:
            self.assertEqual(self.get("img-2/preview").status_code, 200)
            self.assertEqual(self.get("img-2").json()["artifact"]["artifactId"], "img-2")
        self.assertEqual(read.call_count, 2)

    # ---- sign-in and origins ----
    def test_the_picture_needs_the_sign_in_and_works_from_the_packaged_app(self):
        self.save()
        for path in ("img-1/preview", "img-1/file"):
            self.assertEqual(self.client.get(f"/api/images/outputs/{path}").status_code, 401)
            for origin in ("tauri://localhost", "http://tauri.localhost", "https://tauri.localhost"):
                response = self.get(path, headers={"Origin": origin})
                self.assertEqual((response.status_code, response.headers.get("access-control-allow-origin")), (200, origin))

    # ---- path safety ----
    def test_a_path_outside_the_outputs_folder_is_never_sent(self):
        secret = self.dir / "secret.png"
        secret.write_bytes(_png(32, 32))
        Path(self.save()["imagePath"]).unlink()
        self.sidecar("img-1", imagePath=str(secret))
        for path in ("img-1/preview", "img-1/preview?size=2048"):
            self.assertNotIn(b"PNG", self.get(path).content[:8])
        self.assertEqual(self.get("img-1/file").status_code, 404)
        if hasattr(os, "symlink") and os.name != "nt":
            link = self.outputs / "link.png"
            link.symlink_to(secret)
            self.sidecar("img-1", imagePath=str(link))
            self.assertEqual(self.get("img-1/file").status_code, 404)

    def test_only_a_picture_file_is_sent(self):
        Path(self.save()["imagePath"]).unlink()
        note = self.outputs / "2026-12-01" / "note.txt"
        note.write_text("private")
        for bad in (str(note), str(self.outputs), "\0", str(self.sidecar("img-1"))):
            self.sidecar("img-1", imagePath=bad)
            self.assertEqual(self.get("img-1/file").status_code, 404, bad)
            self.assertNotIn(b"private", self.get("img-1/preview").content)

    def test_a_pattern_is_not_a_picture_id(self):
        self.save()
        self.save("img-2")
        for bad in ("*", "img-*", "img-?", "[i]mg-1", "..", "%2e%2e%2fsecret"):
            self.assertEqual(self.get(f"{bad}/preview").status_code, 404, bad)
            self.assertIn(self.client.delete(f"/api/images/outputs/{bad}", headers=self.auth).status_code, (404, 405), bad)
        self.assertEqual(len(list(self.outputs.rglob("*.png"))), 2)
        self.assertEqual(len(list(self.outputs.rglob("*.json"))), 2)

    # ---- drawings, old entries, missing files ----
    def test_a_placeholder_drawing_is_sent_as_svg_that_cannot_run_anything(self):
        self.save(imageBytes=None, imageExtension="svg", previewUrl="data:image/svg+xml;charset=utf-8,%3Csvg%20xmlns%3D%22x%22%2F%3E")
        response = self.get("img-1/preview")
        self.assertEqual(response.headers["content-type"].split(";")[0], "image/svg+xml")
        self.assertEqual(response.text, '<svg xmlns="x"/>')
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")
        self.assertIn("sandbox", response.headers["content-security-policy"])

    def test_an_older_entry_that_holds_its_picture_in_the_metadata(self):
        saved = self.save()
        Path(saved["imagePath"]).unlink()
        small = _png(16, 16)
        self.sidecar("img-1", previewUrl="data:image/png;base64," + base64.b64encode(small).decode(), imagePath="")
        listing = self.client.get("/api/images/outputs", headers=self.auth)
        self.assertEqual(listing.json()["outputs"][0]["previewUrl"], "/api/images/outputs/img-1/preview")
        self.assertNotIn("base64", listing.text)
        response = self.get("img-1/preview")
        self.assertEqual((response.headers["content-type"], response.content), ("image/png", small))
        self.sidecar("img-1", previewUrl="data:text/html;base64," + base64.b64encode(b"<script>").decode())
        self.assertNotIn(b"<script>", self.get("img-1/preview").content)

    def test_a_moved_outputs_folder_still_shows_its_pictures(self):
        saved = self.save()
        self.sidecar("img-1", imagePath="/somewhere/else/2026-12-01/img-1.png")
        self.assertEqual(self.get("img-1/file").content, Path(saved["imagePath"]).read_bytes())
        self.sidecar("img-1", imagePath="C:\\Users\\x\\outputs\\2026-12-01\\img-1.png")
        self.assertEqual(self.get("img-1/file").content, Path(saved["imagePath"]).read_bytes())

    def test_a_missing_file_is_told_as_gone_and_nothing_is_drawn_for_it(self):
        """The drawing that used to come looked like a result (IMG-13)."""
        Path(self.save()["imagePath"]).unlink()
        for part in ("preview", "file"):
            response = self.get(f"img-1/{part}")
            self.assertEqual(response.status_code, 410)
            self.assertIn("missing from disk", response.json()["detail"])
        self.sidecar("img-1", imagePath="")
        self.assertEqual(self.get("img-1/preview").status_code, 404)

    def test_a_picture_that_cannot_be_deleted_says_so_and_stays_whole(self):
        saved = self.save()
        real = Path.unlink

        def in_use(path, *args, **kwargs):
            if path.suffix == ".png":
                raise PermissionError(13, "The file is used by another program")
            real(path, *args, **kwargs)

        with mock.patch.object(Path, "unlink", in_use), mock.patch("backend_service.helpers.atomic_file._BUSY_WAIT_S", 0):
            answer = self.client.delete("/api/images/outputs/img-1", headers=self.auth)
        self.assertEqual(answer.status_code, 409, answer.text)
        self.assertIn("could not be deleted (The file is used by another program)", answer.json()["detail"]["message"])
        self.assertTrue(Path(saved["imagePath"]).exists())
        self.assertEqual(len(self.client.get("/api/images/outputs", headers=self.auth).json()["outputs"]), 1)
        self.assertEqual(self.get("img-1/preview").status_code, 200)
        self.assertEqual(self.client.delete("/api/images/outputs/img-1", headers=self.auth).json(), {"deleted": "img-1"})
        self.assertEqual(list(self.outputs.rglob("img-1.*")), [])

    def test_a_damaged_file_says_so(self):
        Path(self.save()["imagePath"]).write_bytes(b"not a picture")
        self.assertEqual(self.get("img-1/preview").status_code, 404)
        self.assertEqual(self.cached(), [])

    # ---- the cache ----
    def test_a_replaced_picture_gets_a_new_copy_and_delete_removes_only_its_own(self):
        saved = self.save()
        self.save("img-2")
        first = self.get("img-1/preview").content
        self.get("img-2/preview")
        Path(saved["imagePath"]).write_bytes(_png(1400, 1400, 30))
        self.assertNotEqual(self.get("img-1/preview").content, first)
        kept = self.get("img-2/preview").content
        before = set(self.cached())
        self.client.delete("/api/images/outputs/img-1", headers=self.auth)
        self.assertEqual(len(before - set(self.cached())), 1)
        self.assertEqual(self.get("img-2/preview").content, kept)
        self.assertFalse(Path(saved["imagePath"]).exists())

    def test_the_cache_has_a_limit_and_drops_the_oldest(self):
        for index in range(6):
            self.save(f"img-{index}")
        self.get("img-0/preview")
        one = self.cached()[0].stat().st_size
        with mock.patch.object(image_preview, "CACHE_MAX_BYTES", int(one * 3.5)):
            for index in range(1, 6):
                self.assertEqual(self.get(f"img-{index}/preview").status_code, 200)
                newest = max(self.cached(), key=lambda p: p.stat().st_mtime_ns)
                os.utime(newest, ns=(index * 10**9, index * 10**9))  # a clear order, whatever the disk's clock
            self.assertLessEqual(sum(p.stat().st_size for p in self.cached()), one * 3.5)
            self.assertGreaterEqual(len(self.cached()), 1)
        self.assertEqual(self.get("img-0/preview").status_code, 200)

    def test_a_read_only_outputs_folder_still_shows_the_picture(self):
        self.save()
        with mock.patch.object(Path, "mkdir", side_effect=PermissionError("read-only")):
            response = self.get("img-1/preview")
        self.assertEqual((response.status_code, response.headers["content-type"], self.cached()), (200, "image/webp", []))

    # ---- delete ----
    def test_delete_never_removes_a_file_outside_the_outputs_folder(self):
        outside = self.dir / "mine.png"
        outside.write_bytes(_png(8, 8))
        self.save()
        self.sidecar("img-1", imagePath=str(outside))
        self.assertEqual(self.client.delete("/api/images/outputs/img-1", headers=self.auth).status_code, 200)
        self.assertTrue(outside.exists())
        self.assertEqual(list(self.outputs.rglob("img-1.json")), [])


if __name__ == "__main__":
    unittest.main()
