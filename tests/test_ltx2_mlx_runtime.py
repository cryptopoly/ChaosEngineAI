import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service import ltx2_mlx_runtime as ltx2
from backend_service.catalog import VIDEO_MODEL_FAMILIES
from backend_service.helpers import video as video_helpers
from backend_service.helpers.companions import companion_downloads
from backend_service.video_runtime.types import VideoGenerationConfig

REPO = "dgrauet/ltx-2.3-mlx-q4"
REPO25 = "dgrauet/ltx-2.5-mlx-q4"


def _variant() -> dict:
    return next(v for f in VIDEO_MODEL_FAMILIES for v in f["variants"] if v["repo"] == REPO)


def _config(**overrides) -> VideoGenerationConfig:
    values = dict(
        modelId=REPO, modelName="LTX-2.3 · distilled q4", repo=REPO, prompt="a red fox", negativePrompt="",
        width=768, height=512, numFrames=97, fps=24, guidance=3.0, steps=50, seed=7,
    )
    values.update(overrides)
    return VideoGenerationConfig(**values)


class CatalogTests(unittest.TestCase):
    def test_the_variant_downloads_only_the_distilled_files(self) -> None:
        patterns = video_helpers._video_repo_allow_patterns(REPO)
        for name in ltx2.REQUIRED_FILES:
            self.assertIn(name, patterns)
        self.assertNotIn("transformer-dev.safetensors", patterns)
        self.assertFalse(any("lora" in p for p in patterns))

    def test_the_text_encoder_comes_with_the_download(self) -> None:
        self.assertEqual(companion_downloads(REPO), [(ltx2.GEMMA_REPO, ["*"])])

    def test_the_required_files_match_the_catalog(self) -> None:
        pinned = set(_variant()["downloadFiles"])
        self.assertTrue(set(ltx2.REQUIRED_FILES) <= pinned)

    def test_the_repo_is_routed_to_this_engine(self) -> None:
        self.assertTrue(ltx2._is_ltx2_mlx_repo(REPO))
        self.assertFalse(ltx2._is_ltx2_mlx_repo("prince-canuma/LTX-2.3-distilled"))
        self.assertFalse(ltx2._is_ltx2_mlx_repo(None))

    def test_a_missing_pack_is_not_installed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(video_helpers, "_hf_repo_snapshot_dir", return_value=tmp):
            error = video_helpers._video_variant_validation_error(_variant())
        self.assertIn("missing", error)

    def test_a_complete_pack_with_its_text_encoder_is_installed(self) -> None:
        with tempfile.TemporaryDirectory() as pack, tempfile.TemporaryDirectory() as gemma:
            for name in ltx2.REQUIRED_FILES:
                (Path(pack) / name).write_bytes(b"x")
            (Path(gemma) / "model.safetensors.index.json").write_text("{}")
            roots = {REPO: pack, ltx2.GEMMA_REPO: gemma}
            with mock.patch.object(video_helpers, "_hf_repo_snapshot_dir", side_effect=lambda repo: roots.get(repo)):
                self.assertIsNone(video_helpers._video_variant_validation_error(_variant()))
                roots.pop(ltx2.GEMMA_REPO)
                self.assertIn("text encoder", video_helpers._video_variant_validation_error(_variant()))


class Ltx25Tests(unittest.TestCase):
    def test_the_25_pack_is_routed_to_this_engine_and_bundles_its_text_encoder(self) -> None:
        self.assertTrue(ltx2._is_ltx2_mlx_repo(REPO25))
        self.assertIsNone(ltx2.gemma_repo(REPO25))
        self.assertEqual(ltx2.gemma_repo(REPO), ltx2.GEMMA_REPO)
        self.assertEqual(ltx2.generation_label(REPO25), "LTX-2.5")

    def test_the_25_download_pins_its_own_file_names(self) -> None:
        variant = next(v for f in VIDEO_MODEL_FAMILIES for v in f["variants"] if v["repo"] == REPO25)
        self.assertTrue(set(ltx2.REQUIRED_FILES_25) <= set(variant["downloadFiles"]))
        self.assertNotIn("downloadCompanions", variant)
        self.assertEqual(companion_downloads(REPO25), [])
        patterns = video_helpers._video_repo_allow_patterns(REPO25)
        self.assertNotIn("transformer-dev.safetensors", patterns)

    def test_a_25_pack_is_installed_without_a_separate_text_encoder(self) -> None:
        variant = next(v for f in VIDEO_MODEL_FAMILIES for v in f["variants"] if v["repo"] == REPO25)
        with tempfile.TemporaryDirectory() as pack:
            for name in ltx2.REQUIRED_FILES_25:
                (Path(pack) / name).write_bytes(b"x")
            with mock.patch.object(video_helpers, "_hf_repo_snapshot_dir", return_value=pack):
                self.assertIsNone(video_helpers._video_variant_validation_error(variant))
            (Path(pack) / "text_encoder.safetensors").unlink()
            with mock.patch.object(video_helpers, "_hf_repo_snapshot_dir", return_value=pack):
                self.assertIn("text_encoder.safetensors", video_helpers._video_variant_validation_error(variant))

    def test_a_23_pack_does_not_pass_as_a_25_pack(self) -> None:
        with tempfile.TemporaryDirectory() as pack:
            for name in ltx2.REQUIRED_FILES:
                (Path(pack) / name).write_bytes(b"x")
            self.assertEqual(ltx2.missing_pack_files(Path(pack), REPO), [])
            self.assertTrue(ltx2.missing_pack_files(Path(pack), REPO25))

    def test_the_25_command_passes_no_gemma_argument(self) -> None:
        args = ltx2.Ltx2MlxVideoEngine._build_command(
            _config(repo=REPO25), Path("/pack"), None, 768, 512, 7, Path("/tmp/out.mp4")
        )
        self.assertNotIn("--gemma", args)
        self.assertEqual(args[args.index("--model") + 1], str(Path("/pack")))


class EngineTests(unittest.TestCase):
    def test_sizes_snap_to_sixty_four(self) -> None:
        self.assertEqual(ltx2.align_size(768, 512), (768, 512))
        self.assertEqual(ltx2.align_size(770, 500), (768, 512))
        self.assertEqual(ltx2.align_size(10, 10), (64, 64))

    def test_the_command_runs_the_distilled_pipeline_with_local_paths(self) -> None:
        args = ltx2.Ltx2MlxVideoEngine._build_command(
            _config(), Path("/pack"), Path("/gemma"), 768, 512, 7, Path("/tmp/out.mp4")
        )
        self.assertEqual(args[1:3], ["generate", "--distilled"])
        self.assertEqual(args[args.index("--model") + 1], str(Path("/pack")))
        self.assertEqual(args[args.index("--gemma") + 1], str(Path("/gemma")))
        self.assertEqual(args[args.index("--frames") + 1], "97")
        self.assertEqual(args[args.index("--frame-rate") + 1], "24")
        self.assertEqual(args[args.index("--seed") + 1], "7")
        self.assertNotIn("--negative-prompt", args)
        self.assertNotIn("--quiet", args)

    def test_the_end_image_anchors_the_last_frame_by_name(self) -> None:
        # Since ltx-2-mlx fb838fb a negative or past-the-end index is a guide outside the clip.
        args = ltx2.Ltx2MlxVideoEngine._build_command(
            _config(startImagePath="/a.png", endImagePath="/b.png", imageStrength=0.9),
            Path("/pack"), Path("/gemma"), 768, 512, 7, Path("/tmp/out.mp4"),
        )
        first = args.index("--image")
        self.assertEqual(args[first:first + 4], ["--image", "/a.png", "0", "0.9"])
        second = args.index("--image", first + 1)
        self.assertEqual(args[second:second + 4], ["--image", "/b.png", "last", "0.9"])

    def test_generation_refuses_when_the_engine_is_not_installed(self) -> None:
        with mock.patch.object(ltx2, "is_installed", return_value=False), mock.patch.object(ltx2, "_apple_silicon", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "not installed"):
                ltx2.Ltx2MlxVideoEngine().generate(_config())

    def test_generation_refuses_an_unknown_repo(self) -> None:
        with mock.patch.object(ltx2, "is_installed", return_value=True), mock.patch.object(ltx2, "_apple_silicon", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "does not support"):
                ltx2.Ltx2MlxVideoEngine().generate(_config(repo="some/other"))

    def test_generation_names_a_missing_download(self) -> None:
        with (
            mock.patch.object(ltx2, "is_installed", return_value=True),
            mock.patch.object(ltx2, "_apple_silicon", return_value=True),
            mock.patch.object(ltx2, "_local_snapshot", return_value=None),
        ):
            with self.assertRaisesRegex(RuntimeError, "not downloaded"):
                ltx2.Ltx2MlxVideoEngine().generate(_config())

    def test_the_probe_reports_each_reason_it_cannot_run(self) -> None:
        engine = ltx2.Ltx2MlxVideoEngine()
        with mock.patch.object(ltx2, "_apple_silicon", return_value=False):
            self.assertIn("Apple Silicon", engine.probe().message)
        with mock.patch.object(ltx2, "_apple_silicon", return_value=True), mock.patch.object(ltx2, "is_installed", return_value=False):
            self.assertFalse(engine.probe().realGenerationAvailable)
        with mock.patch.object(ltx2, "_apple_silicon", return_value=True), mock.patch.object(ltx2, "is_installed", return_value=True):
            self.assertTrue(engine.probe().realGenerationAvailable)

    def test_a_system_ffmpeg_needs_no_shim(self) -> None:
        with mock.patch("shutil.which", return_value="/opt/homebrew/bin/ffmpeg"):
            self.assertIsNone(ltx2._ffmpeg_path_dir())

    def test_the_child_cannot_download(self) -> None:
        self.assertEqual(ltx2.Ltx2MlxVideoEngine._child_env()["HF_HUB_OFFLINE"], "1")

    def test_the_dit_computes_in_bfloat16(self) -> None:
        self.assertEqual(ltx2.Ltx2MlxVideoEngine._child_env()["LTX2_COMPUTE_DTYPE"], "bfloat16")


if __name__ == "__main__":
    unittest.main()
