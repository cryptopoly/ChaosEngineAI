"""The size shown beside the download of a picture or clip model (``catalog/download_sizes.py``)."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from unittest import mock

from backend_service.catalog import IMAGE_MODEL_FAMILIES, VIDEO_MODEL_FAMILIES
from backend_service.catalog.download_sizes import DOWNLOAD_GB

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("measure_download_sizes", ROOT / "scripts" / "measure-download-sizes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(variant_id: str) -> dict:
    return next(
        variant for family in (*IMAGE_MODEL_FAMILIES, *VIDEO_MODEL_FAMILIES) for variant in family["variants"]
        if variant["id"] == variant_id
    )


class DownloadTableTests(unittest.TestCase):
    def test_every_picture_and_clip_row_says_the_size_of_its_download(self) -> None:
        rows = [variant for family in (*IMAGE_MODEL_FAMILIES, *VIDEO_MODEL_FAMILIES) for variant in family["variants"]]
        missing = [row["id"] for row in rows if not row.get("downloadGb")]
        self.assertEqual(missing, [], "run scripts/measure-download-sizes.py --write")
        self.assertEqual(sorted(DOWNLOAD_GB), sorted(row["id"] for row in rows), "a row left the catalogue: run the script")

    def test_the_memory_figure_stays_apart(self) -> None:
        row = _row("Lightricks/LTX-Video")
        self.assertEqual((row["sizeGb"], row["downloadGb"]), (2.0, 28.4))

    def test_the_picks_and_the_agents_list_name_the_download(self) -> None:
        from backend_service.helpers.model_advice import _pick
        from backend_service.mcp_bridge.models import _row as agents_row

        row = _row("Lightricks/LTX-Video")
        self.assertEqual(_pick(row, {"reason": "r"}, "clip-from-words", "best", None)["sizeGb"], 28.4)
        self.assertEqual(agents_row({"name": "LTX"}, row, "video")["sizeGb"], 28.4)
        # A model on the disk keeps the size of its weights: the approval card falls back to it for the memory.
        self.assertEqual(agents_row({"name": "LTX"}, {**row, "availableLocally": True}, "video")["sizeGb"], 2.0)

    def test_a_download_whose_list_cannot_be_read_is_sized_with_it(self) -> None:
        from backend_service.helpers.huggingface import _known_repo_size_gb

        self.assertEqual(_known_repo_size_gb("Lightricks/LTX-Video", catalog_only=True), 28.4)


class PipelinePartsTests(unittest.TestCase):
    """What a clip model lists in its ``model_index.json`` is fetched: without a part the pipeline does not open."""

    def test_the_sound_parts_come_with_the_diffusers_models(self) -> None:
        import fnmatch
        import json
        import tempfile

        from backend_service.helpers.video import _video_repo_allow_patterns
        from backend_service.image_runtime.snapshot import validate_local_diffusers_snapshot

        ltx = ("audio_vae", "connectors", "scheduler", "text_encoder", "tokenizer", "transformer", "vae", "vocoder")
        kandinsky = ("transformer", "vae", "scheduler", "text_encoder", "tokenizer", "text_encoder_2", "tokenizer_2", "audio_vae", "vocoder")
        for repo, parts in (
            ("OzzyGT/LTX-2.3-Distilled-bnb-nf4", ltx), ("diffusers/LTX-2.3-Distilled-Diffusers", ltx),
            ("diffusers/LTX-2.3-Diffusers", ltx), ("kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers", kandinsky),
        ):
            with self.subTest(repo), tempfile.TemporaryDirectory() as tmp:
                index = json.dumps({"_class_name": "P", **{part: ["diffusers", "X"] for part in parts}})
                for path, text in [("model_index.json", index), *((f"{part}/config.json", "{}") for part in parts)]:
                    if any(fnmatch.fnmatch(path, pattern) for pattern in _video_repo_allow_patterns(repo)):
                        (Path(tmp) / path).parent.mkdir(exist_ok=True)
                        (Path(tmp) / path).write_text(text, encoding="utf-8")
                self.assertNotIn("missing", validate_local_diffusers_snapshot(Path(tmp), repo) or "")


class MeasureTests(unittest.TestCase):
    """The script counts what the app fetches, from every repository a row names."""

    def _gb(self, row: dict, kind: str, listings: dict[str, dict[str, float]], indexes: dict | None = None) -> float:
        script = _script()
        sizes = {repo: {path: int(gb * 1e9) for path, gb in files.items()} for repo, files in listings.items()}
        return script.measure(
            script.download_parts(row, kind), sizes.__getitem__, lambda repo, path: (indexes or {}).get((repo, path)),
        )

    def test_a_clip_gguf_is_its_file_and_the_base_without_the_transformer(self) -> None:
        self.assertEqual(self._gb(_row("Lightricks/LTX-Video-gguf-q8"), "video", {
            "Lightricks/LTX-Video": {
                "model_index.json": 0, "transformer/config.json": 0, "transformer/diffusion_pytorch_model.safetensors": 7,
                "text_encoder/model.safetensors": 19, "vae/diffusion_pytorch_model.safetensors": 2, "ltx-video-2b.safetensors": 9,
            },
            _row("Lightricks/LTX-Video-gguf-q8")["ggufRepo"]: {
                _row("Lightricks/LTX-Video-gguf-q8")["ggufFile"]: 2, "another-quant.gguf": 1,
            },
        }), 23.0)

    def test_the_files_of_other_repositories_count(self) -> None:
        row = _row("leejet/FLUX.1-schnell-gguf-q4k")
        listings: dict[str, dict[str, float]] = {row["repo"]: {row["ggufFile"]: 7, "another-quant.gguf": 12}}
        for source in row["sdcppAux"].values():
            listings.setdefault(source["repo"], {"unused.gguf": 5})[source["file"]] = 1
        self.assertEqual(self._gb(row, "image", listings), 7 + len(row["sdcppAux"]))

    def test_the_parts_of_a_repository_that_hides_its_index_are_told_from_their_names(self) -> None:
        index = _script().index_from_names([
            "x/model-00001-of-00002.safetensors", "x/model-00002-of-00002.safetensors",
            "x/model.fp16-00001-of-00001.safetensors", "y/model-00001-of-00001.safetensors",
        ], "x/model.safetensors.index.json")
        self.assertEqual(set(index["weight_map"].values()), {f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)})

    def test_write_replaces_the_table_alone(self) -> None:
        script = _script()
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            table = Path(tmp) / "download_sizes.py"
            table.write_text(script.TABLE.read_text(encoding="utf-8"), encoding="utf-8")
            with mock.patch.object(script, "TABLE", table):
                script.write_table({"a/b": 1.5, "a/c~q4": 20.0})
            scope: dict = {}
            exec(compile(table.read_text(encoding="utf-8"), "table", "exec"), scope)
        self.assertEqual(scope["DOWNLOAD_GB"], {"a/b": 1.5, "a/c~q4": 20.0})
        self.assertIn("apply_download_sizes", scope)


if __name__ == "__main__":
    unittest.main()
