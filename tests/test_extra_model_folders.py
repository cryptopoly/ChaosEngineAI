"""Models in a library folder the user added must run, not only show as installed."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service.helpers import hf_cache_paths as paths
from backend_service.helpers.hf_errors import missing_model_files_message
from backend_service.helpers.hf_local import local_snapshot_path
from backend_service.keep_going import gpu_swap
from backend_service.mcp_bridge.jobs import _readable

REPO = "org/model"
REV = "a" * 40


def _repo(root: Path, files: dict[str, str], repo: str = REPO) -> Path:
    folder = root / f"models--{repo.replace('/', '--')}"
    (folder / "refs").mkdir(parents=True, exist_ok=True)
    (folder / "refs" / "main").write_text(REV)
    for name, text in files.items():
        target = folder / "snapshots" / REV / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    return folder


class ExtraFolderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.main, self.extra = base / "main", base / "AI Models"
        self.main.mkdir()
        self.extra.mkdir()
        env = {k: v for k, v in os.environ.items() if k not in ("HUGGINGFACE_HUB_CACHE", "HF_HOME")}
        env["HF_HUB_CACHE"] = str(self.main)
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.publish()

    def publish(self, **changes) -> None:
        paths.publish_model_directories([
            {"id": "hf-cache", "path": "~/.cache/huggingface/hub", "enabled": True},
            {"id": "user-1", "path": str(self.extra), "enabled": True, **changes},
        ])

    def test_a_model_only_in_an_added_folder_is_found_and_opened_there(self) -> None:
        folder = _repo(self.extra, {"model.safetensors": "w"})
        self.assertEqual(paths._hf_repo_cache_dir(REPO), folder)
        self.assertEqual(paths.hub_cache_kwargs(REPO), {"cache_dir": str(self.extra)})
        self.assertEqual(Path(local_snapshot_path(REPO)).resolve(), (folder / "snapshots" / REV).resolve())

    def test_a_hub_folder_inside_the_added_folder_counts(self) -> None:
        folder = _repo(self.extra / "hub", {"model.gguf": "w"})
        self.assertEqual(paths._hf_repo_cache_dir(REPO), folder)

    def test_the_main_cache_wins_when_it_has_weights(self) -> None:
        _repo(self.extra, {"model.safetensors": "w"})
        main = _repo(self.main, {"model.safetensors": "w"})
        self.assertEqual(paths._hf_repo_cache_dir(REPO), main)
        self.assertEqual(paths.hub_cache_kwargs(REPO), {})

    def test_config_files_in_the_main_cache_do_not_hide_the_full_copy(self) -> None:
        _repo(self.main, {"config.json": "{}"})
        full = _repo(self.extra, {"model.safetensors": "w"})
        self.assertEqual(paths._hf_repo_cache_dir(REPO), full)

    def test_a_folder_switched_off_or_a_new_repo_uses_the_main_cache(self) -> None:
        self.assertEqual(paths._hf_repo_cache_dir("org/new").parent, self.main)
        _repo(self.extra, {"model.safetensors": "w"})
        self.publish(enabled=False)
        self.assertEqual(paths._hf_repo_cache_dir(REPO).parent, self.main)

    def test_each_size_of_a_gguf_repo_is_opened_where_it_is(self) -> None:
        _repo(self.main, {"a-Q4.gguf": "w"})
        _repo(self.extra, {"a-Q8.gguf": "w"})
        self.assertEqual(paths.hub_cache_kwargs(REPO, "a-Q4.gguf"), {})
        self.assertEqual(paths.hub_cache_kwargs(REPO, "a-Q8.gguf"), {"cache_dir": str(self.extra)})

    def test_a_download_lands_beside_the_files_already_there(self) -> None:
        from backend_service.state import _helpers

        _repo(self.extra, {"model.safetensors": "w"})
        with mock.patch.object(_helpers, "subprocess") as fake:
            _helpers._spawn_snapshot_download(REPO, {"A": "1"}, None)
            _helpers._spawn_snapshot_download("org/new", {"A": "1"}, None)
        calls = fake.Popen.call_args_list
        self.assertEqual(calls[0].kwargs["env"], {"A": "1", "HF_HUB_CACHE": str(self.extra)})
        self.assertEqual(calls[1].kwargs["env"], {"A": "1"})

    def test_a_voice_model_delete_stays_inside_known_folders(self) -> None:
        from backend_service.voice_model_files import repo_cache_dir

        folder = _repo(self.extra, {"model.safetensors": "w"})
        self.assertEqual(repo_cache_dir(REPO), folder.resolve())
        outside = Path(self._tmp.name) / "elsewhere" / "models--org--linked"
        (outside / "snapshots" / REV).mkdir(parents=True)
        (outside / "snapshots" / REV / "model.safetensors").write_text("w")
        (self.extra / "models--org--linked").symlink_to(outside)
        with self.assertRaises(ValueError):
            repo_cache_dir("org/linked")

    def test_kokoro_on_a_mac_is_sent_its_library_folder(self) -> None:
        # B1457: mlx-audio got only the repo id and downloaded Kokoro again into the main cache.
        from backend_service import voice_env

        kokoro = voice_env.KOKORO_MLX_REPO
        with mock.patch.object(voice_env, "lane", return_value="mlx"):
            self.assertEqual(voice_env.tts_library_folders(), {})
            folder = _repo(self.extra, {"kokoro-v1_0.safetensors": "w"}, repo=kokoro)
            self.assertEqual(voice_env.tts_library_folders(), {kokoro: str(folder / "snapshots" / REV)})
        with mock.patch.object(voice_env, "lane", return_value="onnx"):
            self.assertEqual(voice_env.tts_library_folders(), {})

    def test_the_worker_redirects_kokoro_only_when_a_folder_is_sent(self) -> None:
        from backend_service import voice_worker_models as models

        kokoro = "prince-canuma/Kokoro-82M"
        models.install_redirect({kokoro: "/lib/kokoro", "someone/other": "/x"})
        self.addCleanup(models.remove_redirect)
        self.assertEqual(models.resolve(kokoro), "/lib/kokoro")
        self.assertIsNone(models.resolve("someone/other"))
        models.install_redirect({})
        self.assertIsNone(models.resolve(kokoro))  # not sent: loads as usual, never refused

    def test_conversion_and_vllm_read_config_from_the_library_folder(self) -> None:
        from backend_service import vllm_engine
        from backend_service.inference.conversion import _peek_hf_model_type, library_snapshot_for_repo

        folder = _repo(self.extra, {"config.json": '{"model_type": "qwen3"}', "model.safetensors": "w"})
        self.assertEqual(library_snapshot_for_repo(REPO), str(folder / "snapshots" / REV))
        self.assertIsNone(library_snapshot_for_repo("org/new"))
        _repo(self.main, {"config.json": "{}", "model.safetensors": "w"}, repo="org/main")
        self.assertIsNone(library_snapshot_for_repo("org/main"))
        with mock.patch("huggingface_hub.hf_hub_download", return_value=str(folder / "snapshots" / REV / "config.json")) as fetch:
            self.assertEqual(_peek_hf_model_type(REPO), "qwen3")
            self.assertEqual(fetch.call_args.kwargs["cache_dir"], str(self.extra))
            self.assertEqual(vllm_engine._draft_config(REPO), {"model_type": "qwen3"})
            self.assertEqual(fetch.call_args.kwargs["cache_dir"], str(self.extra))

    def test_saving_the_settings_publishes_the_folders(self) -> None:
        from backend_service.state import ChaosEngineState

        base = Path(self._tmp.name)
        state = ChaosEngineState(library_provider=lambda: [], settings_path=base / "s.json",
                                 benchmarks_path=base / "b.json", chat_sessions_path=base / "c.json")
        _repo(self.extra, {"model.safetensors": "w"})
        self.assertEqual(paths._hf_repo_cache_dir(REPO).parent, self.main)
        from backend_service.models import UpdateSettingsRequest

        state.update_settings(UpdateSettingsRequest(modelDirectories=[
            {"id": "user-1", "label": "AI", "path": str(self.extra), "enabled": True, "source": "user"}]))
        self.assertEqual(paths._hf_repo_cache_dir(REPO).parent, self.extra)


class ErrorTextTests(unittest.TestCase):
    def test_missing_files_say_what_to_do(self) -> None:
        class LocalEntryNotFoundError(Exception):
            pass

        wrapped = RuntimeError("x")
        wrapped.__cause__ = LocalEntryNotFoundError("outgoing traffic has been disabled")
        text = missing_model_files_message(wrapped, "FLUX.2 Klein 4B", "Images > Models")
        self.assertIn("FLUX.2 Klein 4B are not on this computer", text)
        self.assertNotIn("traffic", text)
        self.assertIsNone(missing_model_files_message(RuntimeError("boom"), "M", "Images > Models"))

    def test_a_job_error_is_plain_text_not_a_python_dict(self) -> None:
        exc = SimpleNamespace(detail={"message": "No files.", "localized": "Keine Dateien."})
        self.assertEqual(_readable(exc), "Keine Dateien.")


class FullCardTests(unittest.TestCase):
    """A chat model that fills the card: the render says what to switch on instead of running out of memory."""

    def message(self, *, free: float | None, chat: float, need: float = 16.0, tool: str = "generate_image",
                loaded: bool = True, reserved: float = 0.0) -> str | None:
        state = SimpleNamespace(runtime=SimpleNamespace(
            loaded_model=SimpleNamespace(name="Qwen4-35B", path="/m") if loaded else None))
        with mock.patch("backend_service.helpers.memory_gate.cuda_free_vram_gb", return_value=free), \
                mock.patch("backend_service.helpers.memory_gate.process_vram_reserved_gb", return_value=reserved), \
                mock.patch("backend_service.helpers.gpu.get_device_vram_total_gb", return_value=24.0), \
                mock.patch.object(gpu_swap.AppSwap, "job_gb", return_value=need), \
                mock.patch.object(gpu_swap.AppSwap, "chat_gb", return_value=chat):
            return gpu_swap.chat_fills_gpu_message(state, tool, {})

    def test_a_full_card_names_carry_on(self) -> None:
        text = self.message(free=1.3, chat=33.5)
        self.assertIn("press Carry on in the project", text)  # D0230: the composer has no Keep going any more
        self.assertIn("1.3 GB of 24 GB is free", text)

    def test_everything_else_starts(self) -> None:
        for why, case in {
            "no card of its own (a Mac)": {"free": None, "chat": 33.5},
            "no chat model": {"free": 1.3, "chat": 33.5, "loaded": False},
            "room enough": {"free": 12.0, "chat": 12.0},
            "a small chat model beside another idle model": {"free": 1.0, "chat": 5.0},
            "the image model itself holds the memory": {"free": 1.0, "chat": 16.5, "reserved": 10.0},
            "too big for the card anyway": {"free": 1.0, "chat": 30.0, "need": 40.0},
            "music, which checks for itself": {"free": 1.0, "chat": 33.5, "tool": "make_music"},
        }.items():
            with self.subTest(why):
                self.assertIsNone(self.message(**case))


if __name__ == "__main__":
    unittest.main()
