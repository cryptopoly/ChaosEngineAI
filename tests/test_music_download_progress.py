"""Music downloads report bytes to the shared tracker, companion repo included (Stable Audio's T5 encoder)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service.state import ChaosEngineState

GB = 1024 ** 3
SOUND = "stabilityai/stable-audio-open-small"
TURBO = "ACE-Step/Ace-Step1.5"


class MusicDownloadProgressTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.state = ChaosEngineState(
            settings_path=tmp / "settings.json",
            benchmarks_path=tmp / "benchmarks.json",
            chat_sessions_path=tmp / "chats.json",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _start(self, repo: str, files_by_repo: dict[str, list[dict]], cached_bytes, allow_patterns=None) -> dict:
        class NoThread:
            def __init__(self, *, target=None, daemon=None):
                pass

            def start(self):
                pass

        with mock.patch("backend_service.helpers.huggingface._hf_repo_downloaded_bytes", side_effect=cached_bytes), \
             mock.patch("backend_service.helpers.huggingface._hf_repo_preflight_size_gb", return_value=6.0), \
             mock.patch("backend_service.helpers.huggingface._hub_repo_files", side_effect=lambda r: {"files": files_by_repo.get(r, [])}), \
             mock.patch("backend_service.state.downloads.threading.Thread", side_effect=NoThread):
            return dict(self.state.start_download(repo, allow_patterns=allow_patterns))

    def test_a_caller_that_names_its_files_sizes_the_bar_with_those_only(self) -> None:
        # GPU dictation rows skip the .nemo archive: Fluid Speech Pro read "2.34 of 4.79 GB" when it was complete.
        repo = "FluidVoice-Labs/fluid-speech-pro"
        files = {repo: [
            {"path": "model.safetensors", "sizeBytes": int(2.3 * GB)},
            {"path": "config.json", "sizeBytes": 1000},
            {"path": "fluid-speech-pro.nemo", "sizeBytes": int(2.5 * GB)},
        ]}
        row = self._start(repo, files, lambda repo, patterns=None: 0, allow_patterns=["config.json", "model.safetensors", "README.md"])
        self.assertAlmostEqual(row["totalGb"], 2.3, places=1)

    def test_a_pattern_with_a_folder_keeps_the_whole_repo_total(self) -> None:
        # The Hub listing is top level only, so a nested pattern cannot be summed from it.
        repo = "someone/nested"
        files = {repo: [{"path": "a.bin", "sizeBytes": GB}]}
        row = self._start(repo, files, lambda repo, patterns=None: 0, allow_patterns=["sub/*.bin"])
        self.assertEqual(row["totalGb"], 6.0)

    def test_total_includes_the_companion_and_progress_counts_its_bytes(self) -> None:
        files = {
            SOUND: [
                {"path": "model.safetensors", "sizeBytes": int(1.7 * GB)},
                {"path": "unused.ckpt", "sizeBytes": 2 * GB},
            ],
            "google-t5/t5-base": [
                {"path": "model.safetensors", "sizeBytes": int(0.9 * GB)},
                {"path": "flax_model.msgpack", "sizeBytes": 5 * GB},
            ],
        }
        row = self._start(SOUND, files, lambda repo, patterns=None: GB if repo == SOUND else GB // 2)
        self.assertAlmostEqual(row["totalGb"], 2.6, places=1)
        self.assertAlmostEqual(row["downloadedGb"], 1.5, places=1)
        self.assertAlmostEqual(row["progress"], 1.5 / 2.6, places=1)

    def test_acemusic_total_counts_the_folders_this_computer_loads(self) -> None:
        # The patterns name folders (dit/*), so the top-level listing summed to the LICENSE and README only:
        # the row read "0.1 / 0.0 GB" and 99 %.
        repo = "ACE-Music/ACE-Music-V1-Flash"
        all_files = [
            {"path": "LICENSE", "sizeBytes": 5000},
            {"path": "README.md", "sizeBytes": 5000},
            {"path": "dit/model.safetensors", "sizeBytes": int(5.9 * GB)},
            {"path": "decoder/model.safetensors", "sizeBytes": int(0.7 * GB)},
            {"path": "lm/model.safetensors", "sizeBytes": int(3.9 * GB)},
            {"path": "lm-int8/model.safetensors", "sizeBytes": int(2.6 * GB)},
            {"path": "lm-int4/model.safetensors", "sizeBytes": 2 * GB},
            {"path": "drafter/model.safetensors", "sizeBytes": int(3.1 * GB)},
        ]
        top = [f for f in all_files if "/" not in f["path"]]

        class NoThread:
            def __init__(self, *, target=None, daemon=None):
                pass

            def start(self):
                pass

        patterns = ["dit/*", "decoder/*", "lm-int8/*", "LICENSE", "README.md"]
        with mock.patch("backend_service.helpers.huggingface._hf_repo_downloaded_bytes", return_value=0), \
             mock.patch("backend_service.helpers.huggingface._hf_repo_preflight_size_gb", return_value=22.0), \
             mock.patch("backend_service.helpers.huggingface._hub_repo_files", return_value={"files": top, "allFiles": all_files}), \
             mock.patch("backend_service.helpers.music.music_repo_allow_patterns", return_value=patterns), \
             mock.patch("backend_service.state.downloads.music_repo_allow_patterns", return_value=patterns, create=True), \
             mock.patch("backend_service.state.downloads.threading.Thread", side_effect=NoThread):
            row = dict(self.state.start_download(repo))
        self.assertAlmostEqual(row["totalGb"], 9.2 * 1e9 / GB, delta=0.3)

    def test_a_row_without_companions_sizes_as_before(self) -> None:
        row = self._start(TURBO, {}, lambda repo, patterns=None: 0)
        self.assertEqual(row["totalGb"], 6.0)

    def test_a_text_gguf_total_includes_its_pinned_drafter(self) -> None:
        # The Qwen3.8 27B row read "16.52 of 16.52 GB" with the 1.9 GB DFlash 2 drafter still to come.
        target, drafter = "lmstudio-community/Qwen3.8-27B-GGUF", "z-lab/Qwen3.8-27B-DFlash2-GGUF"
        files = {
            target: [
                {"path": "Qwen3.8-27B-Q4_K_M.gguf", "sizeBytes": 15 * GB},
                {"path": "Qwen3.8-27B-Q8_0.gguf", "sizeBytes": 28 * GB},
            ],
            drafter: [
                {"path": "Qwen3.8-27B-DFlash2-Q8_0.gguf", "sizeBytes": 2 * GB},
                {"path": "Qwen3.8-27B-DFlash2-Q4_K_M.gguf", "sizeBytes": 1 * GB},
            ],
        }
        with mock.patch("backend_service.helpers.text_gguf.text_repo_allow_patterns",
                        return_value=["Qwen3.8-27B-Q4_K_M.gguf"]):
            row = self._start(target, files, lambda repo, patterns=None: GB if repo == drafter else 0)
        self.assertAlmostEqual(row["totalGb"], 17.0, places=1)
        self.assertAlmostEqual(row["downloadedGb"], 1.0, places=1)


if __name__ == "__main__":
    unittest.main()


class StaleIncompleteTests(unittest.TestCase):
    def test_older_partial_files_of_one_blob_are_not_added(self) -> None:
        import tempfile
        from pathlib import Path

        from backend_service.helpers.hf_cache_paths import _incomplete_sizes

        with tempfile.TemporaryDirectory() as tmp:
            blobs = Path(tmp) / "blobs"
            blobs.mkdir()
            (blobs / "aaa.1111.incomplete").write_bytes(b"x" * 100)  # stale, from an earlier try
            (blobs / "aaa.2222.incomplete").write_bytes(b"x" * 300)  # live
            (blobs / "bbb.3333.incomplete").write_bytes(b"x" * 50)
            self.assertEqual(_incomplete_sizes(Path(tmp)), (450, 350))
