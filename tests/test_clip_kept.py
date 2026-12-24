"""A finished clip or lip-sync take is not lost when the videos folder does not take it, and a run that failed for lack of
memory says so in one plain sentence before the engine's own words (VID-12)."""

from __future__ import annotations

import errno
import os
import unittest
from pathlib import Path
from unittest import mock

import backend_service.app as app_module
from backend_service.helpers import run_failure, video_artifacts
from backend_service.helpers.clip_failure import with_advice
from backend_service.storyboard.failure import classify
from backend_service.storyboard.media import scrub
from tests.test_clip_runtime_status import DIFFUSERS, LTX2_CUDA, LTX2_MLX, ClipRoutesCase

CLIP = {"modelId": LTX2_MLX, "prompt": "a lake", "width": 256, "height": 256, "numFrames": 9, "fps": 24}


class ClipKeptTests(ClipRoutesCase):
    def setUp(self) -> None:
        super().setUp()
        self.own = app_module.VIDEO_OUTPUTS_DIR
        self.chosen = self.own.parent / "chosen"
        self.chosen.mkdir()
        self.full: dict[Path, int] = {}  # a folder without room, and how many files it still takes
        self.denied: set[Path] = set()  # a folder that may not be changed
        real = video_artifacts.write_atomic

        def write(path, data, **kwargs):
            if any(root in path.parents for root in self.denied):
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
            for root in self.full:
                if root in path.parents:
                    if not self.full[root]:
                        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(path))
                    self.full[root] -= 1
            real(path, data, **kwargs)

        for patch in (mock.patch.object(app_module, "_current_video_outputs_dir", side_effect=lambda: self.chosen),
                      mock.patch.object(video_artifacts, "write_atomic", side_effect=write)):
            patch.start()
            self.addCleanup(patch.stop)

    def files(self, root: Path) -> list[str]:
        return sorted(path.suffix for path in root.rglob("*") if path.is_file())

    def generate(self):
        return self.client.post("/api/video/generate", json=CLIP)

    def test_a_clip_is_saved_in_the_chosen_folder(self) -> None:
        clip = self.generate().json()["artifact"]
        self.assertTrue(Path(clip["videoPath"]).is_relative_to(self.chosen))
        self.assertIsNone(clip["runtimeNote"])
        self.assertEqual(self.files(self.own), [])

    def test_a_folder_that_takes_no_file_costs_no_clip_and_the_note_says_where_it_is(self) -> None:
        self.full = {self.chosen: 0}
        answer = self.generate()
        self.assertEqual(answer.status_code, 200, answer.text)
        clip = answer.json()["artifact"]
        self.assertEqual(clip["runtimeNote"], f"This clip is in {self.own}: the disk of {self.chosen} is full.")
        self.assertEqual(Path(clip["videoPath"]).read_bytes(), b"clip")
        self.assertEqual((self.files(self.chosen), self.files(self.own)), ([], [".json", ".mp4"]))
        # The page can play it, show its details and delete it, although the folder in use does not hold it.
        address = f"/api/video/outputs/{clip['artifactId']}"
        self.assertEqual(self.client.get(f"{address}/file").content, b"clip")
        self.assertEqual(self.client.get(address).json()["artifact"]["runtimeNote"], clip["runtimeNote"])
        self.assertEqual(self.client.delete(address).status_code, 200)
        self.assertEqual(self.files(self.own), [])
        self.assertEqual([self.client.get(address).status_code, self.client.get(f"{address}/file").status_code,
                          self.client.delete(address).status_code], [404, 404, 404])

    def test_no_clip_stays_without_its_settings(self) -> None:
        self.full = {self.chosen: 1}  # the clip fits, its settings do not
        self.assertTrue(Path(self.generate().json()["artifact"]["videoPath"]).is_relative_to(self.own))
        self.assertEqual(self.files(self.chosen), [])

    def refused(self) -> list[str]:
        """What a clip and a lip-sync take say that no folder took."""
        answers = (self.generate(), self.lip_sync(LTX2_CUDA))
        self.assertEqual([answer.status_code for answer in answers], [507, 507], answers[0].text)
        return [answer.json()["detail"] for answer in answers]

    def test_no_room_anywhere_is_said_plainly_and_a_film_knows_it_as_a_full_disk(self) -> None:
        """With both folders full, and with only the default one: a film then offers to free disk space, not to run the
        whole clip again."""
        self.full = {self.chosen: 0, self.own: 0}
        for folder in (self.chosen, self.own):
            self.chosen = folder
            for detail in self.refused():
                self.assertTrue(detail.startswith(f"The disk is full: there is no room for the clip in {folder}. Free some space"), detail)
                self.assertEqual(classify(scrub(detail), None), "disk-full", detail)

    def test_a_folder_that_may_not_be_changed_is_named_with_its_reason(self) -> None:
        self.denied = {self.chosen, self.own}
        for detail in self.refused():
            self.assertTrue(detail.startswith(f"The finished clip could not be saved: {self.chosen} could not take it "
                                              f"({os.strerror(errno.EACCES)}). Choose another videos folder"), detail)
        self.denied, self.full = {self.chosen}, {self.own: 0}  # what helps then is room in the app's own folder
        for detail in self.refused():
            self.assertIn(f"The disk is full: there is no room for the clip in {self.own}.", detail)

    def test_every_lip_sync_take_is_kept(self) -> None:
        others = [{"artifactId": f"vid-{n}", "seed": n, "videoBytes": b"take", "runtimeNote": "not kept"} for n in (1, 2)]
        self.full = {self.chosen: 0}
        answer = self.lip_sync(LTX2_CUDA, otherTakes=others)
        self.assertEqual(answer.status_code, 200, answer.text)
        takes = [answer.json()["artifact"], *answer.json()["otherArtifacts"]]
        self.assertEqual([take["artifactId"] for take in takes], ["vid-lips", "vid-1", "vid-2"])
        for take in takes:
            self.assertTrue(Path(take["videoPath"]).is_relative_to(self.own))
            self.assertIn(f"This clip is in {self.own}", take["runtimeNote"])

    def test_the_kept_take_is_safe_when_the_others_find_no_room(self) -> None:
        others = [{"artifactId": f"vid-{n}", "seed": n, "videoBytes": b"take"} for n in (1, 2)]
        self.full = {self.chosen: 0, self.own: 4}  # room for two takes with their settings
        answer = self.lip_sync(LTX2_CUDA, otherTakes=others)
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual(answer.json()["artifact"]["artifactId"], "vid-lips")
        self.assertEqual(len(answer.json()["otherArtifacts"]), 1)
        self.assertIn("Only 2 of 3 takes could be saved", answer.json()["artifact"]["runtimeNote"])


class ClipFailureTests(ClipRoutesCase):
    MEMORY = "ltx-2-mlx exited with code 1.\nLast output:\nMPS backend out of memory (MPS allocated: 40 GB)"
    SENTENCE = ("There was not enough memory to make this clip. Choose a smaller size, a shorter clip or a smaller model, "
                "or close other apps, then try again.\n\n")

    def test_a_clip_that_ran_out_of_memory_says_what_to_do_first(self) -> None:
        for error in (RuntimeError(self.MEMORY), ValueError(self.MEMORY)):
            with self.subTest(error=type(error).__name__), mock.patch.object(self.manager._ltx2_mlx, "generate", side_effect=error):
                detail = self.client.post("/api/video/generate", json=CLIP).json()["detail"]
            self.assertTrue(detail.startswith(self.SENTENCE), detail)
            self.assertTrue(detail.endswith(self.MEMORY), detail)
        for model in (LTX2_CUDA, LTX2_MLX):
            detail = self.lip_sync(model, error=RuntimeError(self.MEMORY)).json()["detail"]
            self.assertTrue(detail.startswith(self.SENTENCE), detail)

    def test_loading_into_memory_says_it_too(self) -> None:
        for error in (RuntimeError(self.MEMORY), ValueError(self.MEMORY)):
            with mock.patch.object(self.manager, "preload", side_effect=error):
                detail = str(self.client.post("/api/video/preload", json={"modelId": DIFFUSERS}).json()["detail"])
            self.assertIn("There was not enough memory to make this clip.", detail)

    def test_any_other_failure_stays_as_it_is(self) -> None:
        with mock.patch.object(self.manager._ltx2_mlx, "generate", side_effect=RuntimeError("the picture is damaged")):
            detail = self.client.post("/api/video/generate", json=CLIP).json()["detail"]
        self.assertTrue(detail.startswith("Video generation failed for "), detail)

    def test_no_sentence_speaks_of_a_picture(self) -> None:
        """The sentences belong to ``run_failure``: when they are reworded there, this says that the clip's need it too."""
        gone = RuntimeError("Lip sync failed: The lip-sync worker exited. See worker.log.")
        for error in (MemoryError(), RuntimeError("x exited with code -9"), RuntimeError("x exited with code 139"), gone):
            for upscale in (False, True):
                said = with_advice(error, "raw", upscale=upscale)
                self.assertIn("not enough memory", said)
                self.assertNotIn("picture", said)
                self.assertEqual("a shorter clip" in said, not upscale)
                self.assertTrue(said.endswith("\n\nraw"))
        self.assertIsNone(run_failure.memory_failure(gone))


if __name__ == "__main__":
    unittest.main()
