"""Free disk space is checked for every kind of model download, minus what is already here (MS-03)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from backend_service import voice_clone
from backend_service.catalog import IMAGE_MODEL_FAMILIES, MUSIC_MODEL_FAMILIES, VIDEO_MODEL_FAMILIES
from backend_service.helpers import download_space, huggingface, shard_index
from backend_service.helpers.companions import companion_downloads
from backend_service.helpers.hub_selection import SelectionError
from backend_service.state import ChaosEngineState

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from e2e_phases.stand_in_hub import StandInHub  # noqa: E402

GB = 1024 ** 3
CHAT = "mlx-community/Some-Model-4bit"
_list_hub_files = shard_index._list_hub_files  # conftest puts one that fails in its place


def _listing(**sizes: int) -> dict:
    files = [{"path": path.replace("__", "/"), "sizeBytes": size} for path, size in sizes.items()]
    return {"files": [f for f in files if "/" not in f["path"]], "allFiles": files,
            "totalSizeGb": round(sum(sizes.values()) / GB, 2), "tags": []}


def _plain_repo(families) -> str:
    """A catalogue repo that brings nothing from other repos."""
    return next(
        row["repo"] for family in families for row in family["variants"]
        if not companion_downloads(row["repo"]) and not row.get("ggufFile")
    )


class DownloadSpaceTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.hub = self.root / "hub"
        self.listings: dict[str, dict] = {}
        self.free = 500 * GB
        self.state = ChaosEngineState(
            library_provider=lambda: [], settings_path=self.root / "settings.json",
            benchmarks_path=self.root / "benchmarks.json", chat_sessions_path=self.root / "chats.json",
        )
        process = mock.Mock(returncode=0)
        process.poll.return_value = process.wait.return_value = 0
        self.spawn = mock.Mock(return_value=process)
        worker = mock.Mock(side_effect=lambda **kwargs: mock.Mock())
        for patcher in (
            mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(self.hub), "CHAOSENGINE_EXTRA_HUB_DIRS": ""}),
            mock.patch("backend_service.helpers.huggingface._hub_repo_files", side_effect=self._list),
            mock.patch.object(shard_index, "_list_hub_files", _list_hub_files),
            mock.patch("shutil.disk_usage", side_effect=lambda _path: mock.Mock(free=self.free)),
            mock.patch("backend_service.state.downloads._spawn_snapshot_download", self.spawn),
            mock.patch("backend_service.state.downloads.threading.Thread", worker),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop("HUGGINGFACE_HUB_CACHE", None)
        self.worker = worker

    def _list(self, repo: str) -> dict:
        return self.listings.get(repo) or {"files": [], "totalSizeGb": 0.0, "warning": "unreachable"}

    def _put(self, repo: str, name: str, size: int, *, partial: bool = False) -> None:
        folder = self.hub / f"models--{repo.replace('/', '--')}"
        path = folder / "blobs" / f"{name}.x1.incomplete" if partial else folder / "snapshots" / "rev" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            handle.truncate(size)  # a file with a hole: no real bytes on the disk

    def _assert_refused(self, status: dict, needed: str, free: str) -> None:
        self.assertEqual(status["state"], "failed")
        self.assertRegex(status["error"], rf"needs {needed} GB and {free} GB is free")
        self.worker.assert_not_called()

    def test_a_chat_model_that_does_not_fit_is_refused_with_both_sizes(self) -> None:
        self.listings[CHAT] = _listing(**{"config.json": 1000, "model.safetensors": 10 * GB})
        self.free = 5 * GB
        self._assert_refused(self.state.start_download(CHAT), "10.0", "5.0")

    def test_picture_video_and_music_models_are_checked_alike(self) -> None:
        for families in (IMAGE_MODEL_FAMILIES, VIDEO_MODEL_FAMILIES, MUSIC_MODEL_FAMILIES):
            repo = _plain_repo(families)
            with self.subTest(repo=repo), mock.patch(
                "backend_service.state.downloads.music_repo_allow_patterns", return_value=None,
            ), mock.patch(
                "backend_service.state.downloads._image_repo_allow_patterns", return_value=None,
            ), mock.patch("backend_service.state.downloads._video_repo_allow_patterns", return_value=None), \
                    mock.patch("backend_service.licence_gate.require_repo"):
                self.listings[repo] = _listing(**{"unet__weights.safetensors": 8 * GB})
                self.free = 3 * GB
                self._assert_refused(self.state.start_download(repo), "8.0", "3.0")

    def test_only_the_files_the_download_fetches_count(self) -> None:
        self.listings[CHAT] = _listing(**{"unet__a.safetensors": 2 * GB, "other__b.safetensors": 90 * GB})
        self.free = 4 * GB
        status = self.state.start_download(CHAT, allow_patterns=["unet/*"])
        self.assertEqual((status["state"], status["totalGb"]), ("downloading", 2.0))

    def test_what_is_already_here_is_not_needed_again(self) -> None:
        self.listings[CHAT] = _listing(**{"a.safetensors": 6 * GB, "b.safetensors": 6 * GB})
        self._put(CHAT, "a.safetensors", 6 * GB)
        self._put(CHAT, "hash-of-b", 4 * GB, partial=True)
        self.free = 2 * GB
        self._assert_refused(self.state.start_download(CHAT), "2.0", "2.0")
        self.free = 3 * GB + 1
        self.assertEqual(self.state.start_download(CHAT)["state"], "downloading")

    def test_a_download_with_nothing_left_to_fetch_starts_on_a_full_disk(self) -> None:
        self.listings[CHAT] = _listing(**{"a.safetensors": GB})
        self._put(CHAT, "a.safetensors", GB)
        self.free = 0
        self.assertEqual(self.state.start_download(CHAT)["state"], "downloading")

    def test_files_from_other_repos_count_as_well(self) -> None:
        self.listings[CHAT] = _listing(**{"a.safetensors": 2 * GB})
        self.listings["org/encoder"] = _listing(**{"text_encoder__w.safetensors": 5 * GB, "unused.bin": 50 * GB})
        with mock.patch(
            "backend_service.helpers.companions.companion_downloads",
            side_effect=lambda repo: [("org/encoder", ["text_encoder/*"])] if repo == CHAT else [],
        ):
            self.free = 6 * GB
            self._assert_refused(self.state.start_download(CHAT), "7.0", "6.0")

    def test_weight_files_the_download_leaves_out_are_not_needed(self) -> None:
        self.listings[CHAT] = _listing(**{"used.safetensors": 4 * GB, "unused.safetensors": 30 * GB})
        self.free = 6 * GB
        with mock.patch(
            "backend_service.helpers.shard_index.pruned_allow_patterns",
            return_value=(["used.safetensors"], 4 * GB, 30 * GB),
        ):
            self.assertEqual(self.state.start_download(CHAT)["state"], "downloading")

    def test_a_picture_model_is_sized_by_the_copy_its_pipeline_opens(self) -> None:
        repo = "stabilityai/stable-diffusion-xl-base-1.0"
        self.listings[repo] = _listing(**{
            "model_index.json": 1, "sd_xl_base_1.0.safetensors": 7 * GB,
            "unet__diffusion_pytorch_model.safetensors": 10 * GB, "unet__diffusion_pytorch_model.fp16.safetensors": 5 * GB,
            "unet__diffusion_flax_model.msgpack": 10 * GB, "unet__model.onnx_data": 10 * GB, "unet__openvino_model.bin": 10 * GB,
        })
        self.free = 12 * GB
        status = self.state.start_download(repo)
        self.assertEqual((status["state"], status["totalGb"]), ("downloading", 10.0))
        self.worker.call_args.kwargs["target"]()  # the thread's own work, here and now
        self.assertEqual(
            sorted(self.spawn.call_args.kwargs["allow_patterns"]), ["model_index.json", "unet/diffusion_pytorch_model.safetensors"],
        )

    def test_files_of_the_old_rule_are_kept_and_do_not_count(self) -> None:
        repo = "stabilityai/stable-diffusion-xl-base-1.0"
        plain, half = "unet/diffusion_pytorch_model.safetensors", "unet/diffusion_pytorch_model.fp16.safetensors"
        self.listings[repo] = _listing(**{plain: 10 * GB, half: 5 * GB})
        self._put(repo, half, 5 * GB)
        self._put(repo, "hash-of-the-plain-one", 4 * GB, partial=True)
        self.free = 7 * GB
        status = self.state.start_download(repo)
        self.assertEqual((status["totalGb"], status["downloadedGb"], status["progress"]), (10.0, 4.0, 0.4))
        self.assertTrue((self.hub / f"models--{repo.replace('/', '--')}" / "snapshots" / "rev" / half).is_file())

    def test_a_clip_model_counts_what_comes_from_other_repos_in_its_bar(self) -> None:
        # dgrauet/ltx-2.3-mlx-q4 reads its text encoder from a repo of its own.
        repo, encoder = "dgrauet/ltx-2.3-mlx-q4", "mlx-community/gemma-3-12b-it-4bit"
        self.listings[repo] = _listing(**{"connector.safetensors": 6 * GB, "transformer-dev.safetensors": 11 * GB})
        self.listings[encoder] = _listing(**{"model.safetensors": 8 * GB})
        self._put(encoder, "model.safetensors", 8 * GB)
        status = self.state.start_download(repo)
        self.assertEqual((status["totalGb"], status["downloadedGb"]), (14.0, 8.0))

    def test_without_a_file_list_the_known_size_is_used(self) -> None:
        self.free = 5 * GB
        with mock.patch("backend_service.state.downloads._known_repo_size_gb", return_value=9.0):
            self._assert_refused(self.state.start_download(CHAT), "9.0", "5.0")

    def test_a_disk_that_cannot_be_read_refuses_nothing(self) -> None:
        with mock.patch("shutil.disk_usage", side_effect=OSError):
            download_space.check(CHAT, 10 * GB)

    def test_a_speech_model_that_does_not_fit_is_refused(self) -> None:
        row = {**voice_clone.CLONE_MODELS[0], "downloadGb": 9 * GB / 1e9}
        self.free = 4 * GB
        with mock.patch.object(voice_clone, "voice_model", return_value=row), \
                mock.patch.object(voice_clone._catalog, "listed_models", return_value=[row]), \
                mock.patch.object(voice_clone, "available_here", return_value=True), \
                mock.patch.object(voice_clone, "runs_here", return_value=True), \
                mock.patch.object(voice_clone, "gpu_problem", return_value=None):
            with self.assertRaisesRegex(SelectionError, r"needs 9\.0 GB and 4\.0 GB is free"):
                voice_clone.start_download(row["key"])
        self.assertNotIn(row["key"], voice_clone._DOWNLOADS)


class HubListTests(unittest.TestCase):
    """The same with file lists read from a Hub of our own on 127.0.0.1; the download process does not start."""

    SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
    PLAIN, HALF = "unet/diffusion_pytorch_model.safetensors", "unet/diffusion_pytorch_model.fp16.safetensors"

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.cache, self.free = root / "hub", 500 * GB
        self.hub = StandInHub({})
        self.addCleanup(self.hub.close)
        process = mock.Mock(returncode=0)
        process.poll.return_value = process.wait.return_value = 0
        self.spawn, self.worker = mock.Mock(return_value=process), mock.Mock()
        env = {**self.hub.app_env(), "HF_HUB_CACHE": str(self.cache), "CHAOSENGINE_EXTRA_HUB_DIRS": "", "HF_TOKEN": ""}
        for patcher in (
            mock.patch.dict(os.environ, env),
            self.hub.reads(),
            mock.patch.object(shard_index, "_list_hub_files", _list_hub_files),
            mock.patch("shutil.disk_usage", side_effect=lambda _path: mock.Mock(free=self.free)),
            mock.patch("backend_service.state.downloads._spawn_snapshot_download", self.spawn),
            # In that module alone: the Hub here answers with threads of its own.
            mock.patch("backend_service.state.downloads.threading", mock.Mock(wraps=threading, Thread=self.worker)),
        ):
            patcher.__enter__()
            self.addCleanup(patcher.__exit__, None, None, None)
        os.environ.pop("HUGGINGFACE_HUB_CACHE", None)
        huggingface._clear_huggingface_caches()
        self.addCleanup(huggingface._clear_huggingface_caches)
        self.state = ChaosEngineState(
            library_provider=lambda: [], settings_path=root / "settings.json",
            benchmarks_path=root / "benchmarks.json", chat_sessions_path=root / "chats.json",
        )

    def _partial(self, repo: str, blob: str, size: int) -> None:
        path = self.cache / f"models--{repo.replace('/', '--')}" / "blobs" / f"{blob}.x1.incomplete"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            handle.truncate(size)

    def _fetched(self, repo: str) -> list[str]:
        """The files that the download process is asked for."""
        self.state._downloads.pop(repo, None)
        self.assertEqual(self.state.start_download(repo)["state"], "downloading")
        self.worker.call_args.kwargs["target"]()  # the thread's own work, here and now
        return sorted(self.spawn.call_args.kwargs["allow_patterns"])

    def test_the_unfinished_part_of_a_file_that_is_no_longer_wanted_counts_nowhere(self) -> None:
        self.hub.repos[self.SDXL] = {"model_index.json": b"{}", self.PLAIN: 10 * GB, self.HALF: 5 * GB}
        blob = {path: self.hub._etag(path, self.hub.repos[self.SDXL][path]) for path in (self.PLAIN, self.HALF)}
        self._partial(self.SDXL, blob[self.PLAIN], 3 * GB)
        self._partial(self.SDXL, blob[self.HALF], 4 * GB)
        self.free = 6 * GB
        refused = self.state.start_download(self.SDXL)
        self.assertRegex(refused["error"], r"needs 7\.0 GB and 6\.0 GB is free")
        self.free = 9 * GB
        status = self.state.start_download(self.SDXL)
        self.assertEqual((status["totalGb"], status["downloadedGb"], status["progress"]), (10.0, 3.0, 0.3))
        # A part that no file of the list names may be one of the version a row is pinned to.
        self._partial(self.SDXL, hashlib.sha256(b"another version").hexdigest(), GB)
        self.assertEqual(download_space.bytes_to_fetch(self.SDXL, [self.PLAIN], None), 6 * GB)
        self.assertEqual(huggingface._hf_repo_downloaded_bytes(self.SDXL, [self.PLAIN]), 4 * GB)

    def test_the_parts_of_a_file_that_two_names_share_count(self) -> None:
        self.hub.repos[self.SDXL] = {"model_index.json": b"{}", self.PLAIN: b"the same", self.HALF: b"the same"}
        self._partial(self.SDXL, hashlib.sha256(b"the same").hexdigest(), 3)
        self.assertEqual(download_space.bytes_to_fetch(self.SDXL, [self.PLAIN], None), 5)

    def test_a_download_reads_the_file_list_anew(self) -> None:
        # The author splits the weights in other parts while the app is open. The copy of the VAE makes the app ask for
        # each file by its name.
        folder, vae = "unet/diffusion_pytorch_model", "vae/diffusion_pytorch_model"

        def split(count: int) -> dict:
            parts = [f"{folder}-{i:05d}-of-{count:05d}.safetensors" for i in range(1, count + 1)]
            index = {"weight_map": {f"w{i}": Path(part).name for i, part in enumerate(parts)}}
            self.hub.repos[self.SDXL] = {
                f"{folder}.safetensors.index.json": json.dumps(index).encode(), **dict.fromkeys(parts, GB),
                f"{vae}.safetensors": GB, f"{vae}.fp16.safetensors": GB,
            }
            return index

        def wanted() -> list[str]:
            return sorted(path for path in self.hub.repos[self.SDXL] if "fp16" not in path)

        split(2)
        self.assertEqual(self._fetched(self.SDXL), wanted())
        index = split(3)
        self.assertEqual(self._fetched(self.SDXL), wanted())
        # Without an answer the list that was read last goes on: the download itself waits for the connection.
        with mock.patch("backend_service.helpers.hub_http.fetch_hub_json", return_value=index):
            self.hub.refuse[self.SDXL] = 429
            self.assertEqual(self._fetched(self.SDXL), wanted())
            self.hub.cut()
            self.assertEqual(self._fetched(self.SDXL), wanted())

if __name__ == "__main__":
    unittest.main()
