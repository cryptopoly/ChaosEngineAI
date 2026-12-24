"""Downloads leave out weight shards no index file uses (``helpers.shard_index``)."""
from __future__ import annotations

import fnmatch
import unittest
from unittest import mock

from backend_service.helpers.shard_index import pruned_allow_patterns, unread_copies, unused_shard_files

GB = 10**9

# Trimmed from prince-canuma/LTX-2.3-distilled: two shard sets, one indexed.
LTX_FILES = {
    "transformer/config.json": 1_000,
    "transformer/model.safetensors.index.json": 50_000,
    **{f"transformer/model-{i:05d}-of-00003.safetensors": 4 * GB for i in range(1, 4)},
    **{f"transformer/model-{i:05d}-of-00002.safetensors": 5 * GB for i in range(1, 3)},
    "vae/model.safetensors": GB,
    "README.md": 100,
}
LTX_INDEX = {"weight_map": {f"w{i}": f"model-{i:05d}-of-00003.safetensors" for i in range(1, 4)}}


class UnusedShardTests(unittest.TestCase):
    def test_stale_shard_set_is_unused(self):
        unused = unused_shard_files(LTX_FILES, {"transformer/model.safetensors.index.json": LTX_INDEX})
        self.assertEqual(unused, {f"transformer/model-{i:05d}-of-00002.safetensors" for i in (1, 2)})

    def test_non_shard_files_are_never_dropped(self):
        files = {"unet/diffusion_pytorch_model.fp16.safetensors": 1, **dict.fromkeys(LTX_FILES, 1)}
        index = {"unet/diffusion_pytorch_model.safetensors.index.json": {"weight_map": {"a": "x-00001-of-00001.safetensors"}}}
        self.assertNotIn("unet/diffusion_pytorch_model.fp16.safetensors", unused_shard_files(files, index))

    def test_an_index_that_names_parts_the_repo_does_not_have_drops_nothing(self):
        # mlx-community/gemma-3-12b-it-4bit: two parts, beside the index of the five parts it was converted from.
        files = ["model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
        stale = {"weight_map": {f"w{i}": f"model-{i:05d}-of-00005.safetensors" for i in range(1, 6)}}
        self.assertEqual(unused_shard_files(files, {"model.safetensors.index.json": stale}), set())
        for empty in ({}, {"weight_map": {}}, {"weight_map": None}):
            self.assertEqual(unused_shard_files(files, {"model.safetensors.index.json": empty}), set())

    def test_a_set_the_index_uses_stays_whole(self):
        # nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8: part 10 of 10 holds nothing and the index does not name it, but the
        # library's check and the loaders count the parts by their names.
        files = ["model.safetensors.index.json", *(f"model-{i:05d}-of-00010.safetensors" for i in range(1, 11)),
                 "model-00001-of-00004.safetensors", "model.fp16-00001-of-00010.safetensors"]
        self.assertEqual(
            unused_shard_files(files, {files[0]: _index(*files[1:10])}),
            {"model-00001-of-00004.safetensors", "model.fp16-00001-of-00010.safetensors"},
        )

    def test_folders_without_an_index_are_left_alone(self):
        self.assertEqual(unused_shard_files(["other/model-00001-of-00002.safetensors"], {}), set())


class PrunedPatternsTests(unittest.TestCase):
    def _prune(self, patterns, fetch=lambda repo, path: LTX_INDEX):
        return pruned_allow_patterns("x/y", patterns, list_files=lambda repo: LTX_FILES, fetch_json=fetch)

    def test_skips_the_unused_set_and_keeps_everything_else(self):
        patterns, kept, skipped = self._prune(["transformer/**", "vae/**", "*.md"])
        fetched = {p for p in LTX_FILES if any(fnmatch.fnmatch(p, pat) for pat in patterns)}
        self.assertEqual(skipped, 10 * GB)
        self.assertNotIn("transformer/model-00001-of-00002.safetensors", fetched)
        self.assertIn("transformer/model-00001-of-00003.safetensors", fetched)
        self.assertIn("transformer/model.safetensors.index.json", fetched)
        self.assertIn("vae/model.safetensors", fetched)
        self.assertEqual(kept, sum(LTX_FILES[p] for p in fetched))

    def test_respects_the_original_allow_list(self):
        patterns, _, _ = self._prune(["transformer/**"])
        fetched = {p for p in LTX_FILES if any(fnmatch.fnmatch(p, pat) for pat in patterns)}
        self.assertNotIn("vae/model.safetensors", fetched)

    def test_unreadable_index_keeps_the_original_patterns(self):
        self.assertIsNone(self._prune(None, fetch=lambda repo, path: None))

    def test_nothing_to_skip_returns_none(self):
        clean = {k: v for k, v in LTX_FILES.items() if "-of-00002" not in k}
        self.assertIsNone(pruned_allow_patterns(
            "x/y", None, list_files=lambda repo: clean, fetch_json=lambda repo, path: LTX_INDEX,
        ))

    def test_special_characters_match_literally(self):
        from backend_service.helpers.shard_index import _literal_pattern

        self.assertTrue(fnmatch.fnmatch("a[1]*.json", _literal_pattern("a[1]*.json")))
        self.assertFalse(fnmatch.fnmatch("a1x.json", _literal_pattern("a[1]*.json")))


SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
# The weight files of the repo below the folders the app fetches (sizes in MB), and its small files.
SDXL_FILES = {
    "model_index.json": 0, "scheduler/scheduler_config.json": 0, "tokenizer/vocab.json": 1, "tokenizer_2/vocab.json": 1,
    "text_encoder/config.json": 0, "text_encoder/model.safetensors": 492, "text_encoder/model.fp16.safetensors": 246,
    "text_encoder/flax_model.msgpack": 492, "text_encoder/model.onnx": 493,
    "text_encoder/openvino_model.bin": 492, "text_encoder/openvino_model.xml": 1,
    "text_encoder_2/config.json": 0, "text_encoder_2/model.safetensors": 2780,
    "text_encoder_2/model.fp16.safetensors": 1390, "text_encoder_2/flax_model.msgpack": 2780,
    "text_encoder_2/model.onnx": 1, "text_encoder_2/model.onnx_data": 2780,
    "text_encoder_2/openvino_model.bin": 2780, "text_encoder_2/openvino_model.xml": 3,
    "unet/config.json": 0, "unet/diffusion_pytorch_model.safetensors": 10270,
    "unet/diffusion_pytorch_model.fp16.safetensors": 5140, "unet/diffusion_flax_model.msgpack": 10270,
    "unet/model.onnx": 7, "unet/model.onnx_data": 10270, "unet/openvino_model.bin": 10270, "unet/openvino_model.xml": 22,
    "vae/config.json": 0, "vae/diffusion_pytorch_model.safetensors": 335,
    "vae/diffusion_pytorch_model.fp16.safetensors": 167, "vae/diffusion_flax_model.msgpack": 335,
}
SD35 = "stabilityai/stable-diffusion-3.5-medium"
SD35_FILES = {
    "text_encoder/model.safetensors": 247, "text_encoder/model.fp16.safetensors": 247,
    "text_encoder_3/model.safetensors.index.json": 0, "text_encoder_3/model.safetensors.index.fp16.json": 0,
    **{f"text_encoder_3/model-{i:05d}-of-00002.safetensors": 4895 for i in (1, 2)},
    **{f"text_encoder_3/model.fp16-{i:05d}-of-00002.safetensors": 4895 for i in (1, 2)},
    "transformer/diffusion_pytorch_model.safetensors": 5100,
}


def _index(*names: str) -> dict:
    return {"weight_map": {f"w{i}": name for i, name in enumerate(names)}}


class UnreadCopyTests(unittest.TestCase):
    """One copy of the weights of a catalogue model is fetched: the one its pipeline opens."""

    def _fetched(self, repo, files, indexes=None, patterns=None):
        result = pruned_allow_patterns(
            repo, patterns, list_files=lambda _: files, fetch_json=lambda _, path: (indexes or {}).get(path),
        )
        if result is None:
            return set(files)
        return {path for path in files if any(fnmatch.fnmatch(path, pattern) for pattern in result[0])}

    def test_sdxl_fetches_the_plain_safetensors_files_alone(self):
        from backend_service.helpers.images import _image_repo_allow_patterns

        _, kept, skipped = pruned_allow_patterns(
            SDXL, _image_repo_allow_patterns(SDXL), list_files=lambda _: SDXL_FILES, fetch_json=lambda *_: None,
        )
        fetched = self._fetched(SDXL, SDXL_FILES, patterns=_image_repo_allow_patterns(SDXL))
        self.assertEqual({path for path in fetched if SDXL_FILES[path] > 1}, {
            "text_encoder/model.safetensors", "text_encoder_2/model.safetensors",
            "unet/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors",
        })
        self.assertTrue({"model_index.json", "unet/config.json", "tokenizer_2/vocab.json"} <= fetched)
        self.assertEqual((kept, kept + skipped), (13_879, sum(SDXL_FILES.values())))

    def test_the_half_precision_copy_in_parts_is_left_out_with_its_index(self):
        plain = [f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)]
        fetched = self._fetched(SD35, SD35_FILES, {"text_encoder_3/model.safetensors.index.json": _index(*plain)})
        self.assertEqual({path for path in SD35_FILES if "fp16" in path}, set(SD35_FILES) - fetched)

    def test_the_index_of_a_copy_goes_with_its_parts(self):
        copies = {
            "unet/diffusion_pytorch_model.fp16.safetensors.index.json": 1,
            "unet/diffusion_pytorch_model.fp16-00001-of-00001.safetensors": 1,
            "unet/diffusion_flax_model.msgpack.index.json": 1, "unet/diffusion_flax_model-00001-of-00001.msgpack": 1,
        }
        part = "diffusion_pytorch_model-00001-of-00001.safetensors"
        plain = {f"unet/{part}": 1, "unet/diffusion_pytorch_model.safetensors.index.json": 1, "unet/config.json": 1}
        indexes = {path: _index(path.rsplit("/", 1)[1].replace(".safetensors.index.json", "-00001-of-00001.safetensors"))
                   for path in (*copies, *plain) if path.endswith(".safetensors.index.json")}
        self.assertEqual(self._fetched(SDXL, {**copies, **plain}, indexes), set(plain))

    def test_a_single_file_beside_the_copy_in_parts_is_left_out_for_diffusers_only(self):
        # diffusers opens the index first, transformers the single file.
        for stem, left_out in (("diffusion_pytorch_model", True), ("model", False)):
            files = [f"x/{stem}.safetensors", f"x/{stem}.safetensors.index.json", f"x/{stem}-00001-of-00001.safetensors"]
            unread = unread_copies("media", files, {files[1]: _index(f"{stem}-00001-of-00001.safetensors")})
            self.assertEqual(unread, {files[0]} if left_out else set())

    def test_without_a_whole_plain_copy_everything_is_fetched(self):
        only_half = {"unet/diffusion_pytorch_model.fp16.safetensors": 1, "unet/diffusion_flax_model.msgpack": 1}
        self.assertEqual(self._fetched(SDXL, only_half), set(only_half))
        only_bin = {"unet/diffusion_pytorch_model.bin": 1, "unet/diffusion_flax_model.msgpack": 1}
        self.assertEqual(self._fetched(SDXL, only_bin), set(only_bin))
        path = "text_encoder_3/model.safetensors.index.json"
        self.assertEqual(self._fetched(SD35, SD35_FILES), set(SD35_FILES))  # the index cannot be read
        part_missing = {k: v for k, v in SD35_FILES.items() if not k.endswith("/model-00002-of-00002.safetensors")}
        fetched = self._fetched(SD35, part_missing, {path: _index("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")})
        self.assertTrue({p for p in part_missing if p.startswith("text_encoder_3/")} <= fetched)

    def test_a_repo_outside_the_catalogue_is_fetched_whole(self):
        self.assertEqual(self._fetched("someone/sdxl-merge", SDXL_FILES), set(SDXL_FILES))

    def test_chat_model_leaves_the_authors_own_copy_out(self):
        files = {
            "config.json": 1, "tokenizer.json": 1, "model.safetensors.index.json": 1, "original/params.json": 1,
            "model-00001-of-00001.safetensors": 1, "original/consolidated.00.pth": 1, "consolidated.safetensors": 1,
        }
        indexes = {"model.safetensors.index.json": _index("model-00001-of-00001.safetensors")}
        # vLLM may choose the ``consolidated`` file where it is there, so it goes only where MLX reads the model.
        for platform, left_out in (
            ("darwin", {"original/consolidated.00.pth", "consolidated.safetensors"}),
            ("linux", {"original/consolidated.00.pth"}), ("win32", {"original/consolidated.00.pth"}),
        ):
            with self.subTest(platform), mock.patch("backend_service.helpers.shard_index.sys.platform", platform):
                fetched = self._fetched("meta-llama/Llama-3.3-70B-Instruct", files, indexes)
                self.assertEqual(set(files) - fetched, left_out)
        without_index = {k: v for k, v in files.items() if "index" not in k}
        self.assertEqual(self._fetched("meta-llama/Llama-3.3-70B-Instruct", without_index), set(without_index))


if __name__ == "__main__":
    unittest.main()
