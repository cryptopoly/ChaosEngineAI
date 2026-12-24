"""Library discovery over the folder layouts users actually keep models in."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from backend_service.helpers.discovery import _discover_local_models, _directory_model_name
from backend_service.helpers.snapshot_integrity import _incomplete_sharded_weight_reason


def _write_gguf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # GGUF magic, version 3, no tensors, no metadata: enough for the walker.
    path.write_bytes(b"GGUF" + (3).to_bytes(4, "little") + bytes(16) + bytes(4096))
    return path


def _discover(root: Path) -> list[dict]:
    return _discover_local_models([{"id": "t", "label": "t", "path": str(root), "enabled": True}])


class DirectoryModelNameTests(unittest.TestCase):
    def test_modelscope_underscores_become_dots(self) -> None:
        self.assertEqual(
            _directory_model_name("Qwen3___5-9B-Claude-4___6-Opus-Reasoning-Distilled-GGUF"),
            "Qwen3.5-9B-Claude-4.6-Opus-Reasoning-Distilled-GGUF",
        )

    def test_other_names_are_left_alone(self) -> None:
        for name in ("Qwen3.5-9B-GGUF", "my_model_v2", "a__b", "___lead", "trail___"):
            self.assertEqual(_directory_model_name(name), name)


class DiscoveryLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_modelscope_cache_layout_is_listed_under_its_real_name(self) -> None:
        repo = self.root / "hub" / "models" / "Jackrong" / "Qwen3___5-9B-Distilled-GGUF"
        _write_gguf(repo / "Qwen3.5-9B-Distilled.Q4_K_M.gguf")

        items = _discover(self.root)

        self.assertEqual([item["name"] for item in items], ["Qwen3.5-9B-Distilled-GGUF"])
        self.assertEqual(items[0]["format"], "GGUF")
        self.assertEqual(items[0]["backend"], "llama.cpp")

    def test_gguf_items_say_whether_a_vision_projector_is_on_disk(self) -> None:
        with_projector = self.root / "org" / "Qwen3-VL-4B-GGUF"
        _write_gguf(with_projector / "Qwen3-VL-4B.Q4_K_M.gguf")
        _write_gguf(with_projector / "mmproj-F16.gguf")
        _write_gguf(self.root / "org" / "Qwen3-VL-8B-GGUF" / "Qwen3-VL-8B.Q4_K_M.gguf")

        items = {item["name"]: item for item in _discover(self.root)}

        self.assertIs(items["Qwen3-VL-4B-GGUF"]["visionProjector"], True)
        self.assertIs(items["Qwen3-VL-8B-GGUF"]["visionProjector"], False)

    def test_a_loose_gguf_in_the_directory_is_listed(self) -> None:
        _write_gguf(self.root / "Some-Model.Q8_0.gguf")

        items = _discover(self.root)

        self.assertEqual([(item["name"], item["format"], item["sourceKind"]) for item in items],
                         [("Some-Model.Q8_0", "GGUF", "File")])

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_a_symlinked_model_folder_is_followed(self) -> None:
        library = self.root / "library"
        library.mkdir()
        real = self.root / "other-drive" / "My-Model-GGUF"
        _write_gguf(real / "My-Model.Q8_0.gguf")
        (library / "My-Model-GGUF").symlink_to(real, target_is_directory=True)

        items = _discover(library)

        self.assertEqual([item["name"] for item in items], ["My-Model-GGUF"])
        self.assertEqual(Path(items[0]["path"]), real.resolve())

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_a_link_back_up_the_tree_does_not_loop(self) -> None:
        _write_gguf(self.root / "a" / "Loop-GGUF" / "Loop.Q4_K_M.gguf")
        (self.root / "a" / "up").symlink_to(self.root, target_is_directory=True)

        items = _discover(self.root)

        self.assertEqual([item["name"] for item in items], ["Loop-GGUF"])

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_the_same_folder_through_two_paths_is_listed_once(self) -> None:
        real = self.root / "store" / "Twice-GGUF"
        _write_gguf(real / "Twice.Q4_K_M.gguf")
        (self.root / "alias").symlink_to(self.root / "store", target_is_directory=True)

        items = _discover(self.root)

        self.assertEqual([item["name"] for item in items], ["Twice-GGUF"])


if __name__ == "__main__":
    unittest.main()


class PartialBlobTests(unittest.TestCase):
    """Partial blobs from another file must not hide a complete snapshot."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name) / "models--org--Model-GGUF"
        self.snap = self.repo / "snapshots" / "abc"
        self.blobs = self.repo / "blobs"
        self.snap.mkdir(parents=True)
        self.blobs.mkdir()
        (self.blobs / "deadbeef.1234.incomplete").write_bytes(b"x")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _link(self, name: str) -> None:
        blob = _write_gguf(self.blobs / f"{name}.blob")
        (self.snap / name).symlink_to(blob)

    def _broken(self) -> tuple[bool, str | None]:
        from backend_service.helpers.discovery import _detect_broken_library_item

        return _detect_broken_library_item(self.repo, "GGUF", "HF cache")

    def test_complete_quant_beside_a_cancelled_one_loads(self) -> None:
        self._link("Model-Q4_K_M.gguf")
        self.assertEqual(self._broken(), (False, None))

    def test_only_a_projector_still_counts_as_incomplete(self) -> None:
        self._link("mmproj-Model-f16.gguf")
        self.assertTrue(self._broken()[0])

    def test_split_gguf_needs_every_part(self) -> None:
        self._link("Model-Q4_K_M-00001-of-00002.gguf")
        self.assertTrue(self._broken()[0])
        self._link("Model-Q4_K_M-00002-of-00002.gguf")
        self.assertEqual(self._broken(), (False, None))

    def test_the_version_that_is_opened_counts_and_not_a_half_one_beside_it(self) -> None:
        half, self.snap = self.snap, self.repo / "snapshots" / "newer"
        self.snap.mkdir()
        first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
        for folder in (half, self.snap):
            (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": first, "b": second}}), encoding="utf-8")
        for name in (first, second):
            (self.snap / name).write_bytes(b"x" * 64)
        (half / first).write_bytes(b"x" * 64)
        (self.repo / "refs").mkdir()
        for opened, broken in (("newer", False), (half.name, True), ("gone", True)):
            with self.subTest(opened=opened):
                (self.repo / "refs" / "main").write_text(opened, encoding="utf-8")
                self.assertEqual(self._broken()[0], broken)


class PartsCountedFromZeroTests(unittest.TestCase):
    """MiniMax-M2.7 names its parts 00000 to 00124 "of 00130": a whole download was called broken."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def _reason(self, present: list[int], named: list[int]) -> str | None:
        for number in present:
            (self.root / f"model-{number:05d}-of-00006.safetensors").write_bytes(b"x")
        weights = {f"layer.{number}": f"model-{number:05d}-of-00006.safetensors" for number in named}
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}), encoding="utf-8")
        return _incomplete_sharded_weight_reason(self.root)

    def test_every_part_that_the_index_names_is_a_whole_model(self) -> None:
        self.assertIsNone(self._reason([0, 1, 2, 3], [0, 1, 2, 3]))

    def test_a_part_that_the_index_names_and_is_not_here_is_missing(self) -> None:
        reason = self._reason([0, 1, 3], [0, 1, 2, 3])
        self.assertIn("found 3 of 4 shard files", reason or "")
        self.assertIn("00002", reason or "")

    def test_a_set_that_counts_from_one_still_needs_every_number(self) -> None:
        # Nemotron-3-Nano-30B-FP8: the index names 9 of its 10 parts, and the loaders want all 10.
        self.assertIn("found 5 of 6", self._reason([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) or "")


class UnusableWeightFileTests(unittest.TestCase):
    """MS-13, CHAT-16: what cannot be loaded is not listed as installed."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _reasons(self) -> dict[str, str | None]:
        found = {}
        for item in _discover(self.root):
            self.assertEqual(item["broken"], item["brokenReason"] is not None)
            found[item["name"]] = item["brokenReason"]
        return found

    def _repo(self, name: str, *files: str, gone: tuple[str, ...] = (), revision: str = "abc") -> Path:
        """A Hugging Face cache entry; the links named in ``gone`` lead nowhere."""
        repo = self.root / f"models--org--{name}"
        (repo / "blobs").mkdir(parents=True, exist_ok=True)
        snapshot = repo / "snapshots" / revision
        for file in (*files, *gone):
            blob = repo / "blobs" / f"{revision}-{file.replace('/', '-')}"
            if file not in gone:
                _write_gguf(blob)
            (snapshot / file).parent.mkdir(parents=True, exist_ok=True)
            (snapshot / file).symlink_to(blob)
        return repo

    def test_empty_damaged_and_half_copied_files_are_broken(self) -> None:
        _write_gguf(self.root / "good.gguf")
        (self.root / "empty.gguf").write_bytes(b"")
        (self.root / "empty.safetensors").write_bytes(b"")
        (self.root / "text.gguf").write_text("not a model", encoding="utf-8")
        _write_gguf(self.root / "half-00001-of-00003.gguf")
        reasons = self._reasons()
        self.assertIsNone(reasons.pop("good"))
        self.assertIn("empty", reasons["empty"])
        self.assertIn("not a GGUF model", reasons["text"])
        self.assertIn("1 of 3 parts are here. Missing: half-00002-of-00003.gguf, half-00003-of-00003.gguf.", reasons["half-00001-of-00003"])
        self.assertTrue(all(reasons.values()))

    def test_every_part_beside_each_other_is_a_model(self) -> None:
        for part in (1, 2, 3):
            _write_gguf(self.root / "Whole" / f"whole-0000{part}-of-00003.gguf")
        self.assertEqual(self._reasons(), {"Whole": None})
        (self.root / "Whole" / "whole-00002-of-00003.gguf").unlink()
        self.assertIn("2 of 3 parts", self._reasons()["Whole"])

    def test_parts_named_in_capitals_find_each_other(self) -> None:
        for part in (1, 2):
            _write_gguf(self.root / f"CAPITALS-0000{part}-OF-00002.GGUF")
        self.assertEqual(set(self._reasons().values()), {None})
        (self.root / "CAPITALS-00001-OF-00002.GGUF").unlink()
        self.assertIn("Missing: CAPITALS-00001-OF-00002.GGUF.", next(iter(self._reasons().values())))

    def test_a_folder_with_one_good_model_is_not_broken(self) -> None:
        _write_gguf(self.root / "Mixed" / "Mixed-Q4_K_M.gguf")
        (self.root / "Mixed" / "Mixed-Q8_0.gguf").write_bytes(b"")
        self.assertEqual(self._reasons(), {"Mixed": None})
        (self.root / "Mixed" / "Mixed-Q4_K_M.gguf").write_bytes(b"")
        self.assertIn("empty", self._reasons()["Mixed"])

    def test_a_good_projector_does_not_save_an_empty_model(self) -> None:
        (self.root / "Vision").mkdir()
        (self.root / "Vision" / "Vision-Q4_K_M.gguf").write_bytes(b"")
        _write_gguf(self.root / "Vision" / "mmproj-F16.gguf")
        self.assertIn("Vision-Q4_K_M.gguf is empty", self._reasons()["Vision"])

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_a_link_to_a_file_that_is_gone(self) -> None:
        self._repo("Gone", "config.json", gone=("model.safetensors",))
        self._repo("Gone-GGUF", gone=("Gone-Q4_K_M.gguf",))
        self._repo("Parts", "transformer/model.safetensors", gone=("vae/model.safetensors",))
        (self.root / "Own").mkdir()
        (self.root / "Own" / "own.gguf").symlink_to(self.root / "nowhere.gguf")
        reasons = self._reasons()
        self.assertEqual(set(reasons), {"org/Gone", "org/Gone-GGUF", "org/Parts"})  # a loose one is no model at all
        for name, reason in reasons.items():
            self.assertIn("is incomplete", reason, name)

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_a_whole_version_or_another_size_beside_it_is_enough(self) -> None:
        self._repo("Two", "config.json", gone=("model.safetensors",), revision="old")
        self._repo("Two", "model.safetensors", revision="new")
        self._repo("Sizes-GGUF", "Sizes-Q8_0.gguf", gone=("Sizes-Q4_K_M.gguf",))
        self.assertEqual(self._reasons(), {"org/Two": None, "org/Sizes-GGUF": None})

    def test_a_drafter_on_its_own_stays_what_it_was(self) -> None:
        _write_gguf(self.root / "models--org--D-GGUF" / "snapshots" / "abc" / "mtp-d.gguf")
        self.assertEqual(self._reasons(), {"org/D-GGUF": None})

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_the_file_list_of_such_a_folder_can_be_read(self) -> None:
        from backend_service.helpers.discovery import _list_weight_files

        self.assertTrue(_list_weight_files(str(self._repo("Gone-GGUF", gone=("Gone-Q4_K_M.gguf",))))["broken"])
        empty = self.root / "empty.gguf"
        empty.write_bytes(b"")
        self.assertIn("empty", _list_weight_files(str(empty))["brokenReason"])


class HfCacheNameTests(unittest.TestCase):
    def test_org_ending_in_models_keeps_its_name(self) -> None:
        from backend_service.helpers.discovery import _detect_directory_model

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "models--meta-models--Muse-Glimmer-30B-GGUF"
            _write_gguf(repo / "snapshots" / "abc" / "Muse-Q4_K_M.gguf")
            detected = _detect_directory_model(repo)
        self.assertIsNotNone(detected)
        self.assertEqual(detected[0], "meta-models/Muse-Glimmer-30B-GGUF")


class MovedHfCacheTests(unittest.TestCase):
    """FU-610: the built-in Hugging Face cache entry follows HF_HUB_CACHE."""

    ENTRY = {"id": "hf-cache", "label": "Hugging Face cache", "path": "~/.cache/huggingface/hub", "enabled": True}

    def test_builtin_entry_scans_the_moved_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as home:
            _write_gguf(Path(tmp) / "models--org--Model-GGUF" / "snapshots" / "abc" / "Model-Q4_K_M.gguf")
            env = {"HF_HUB_CACHE": tmp, "HOME": home, "USERPROFILE": home}
            old = {k: os.environ.get(k) for k in env}
            os.environ.update(env)
            try:
                items = _discover_local_models([dict(self.ENTRY)])
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        self.assertEqual([i["name"] for i in items], ["org/Model-GGUF"])

    def test_entry_the_user_pointed_elsewhere_is_left_alone(self) -> None:
        from backend_service.helpers.hf_cache_paths import model_directory_root

        entry = {**self.ENTRY, "path": "~/Other"}
        self.assertEqual(model_directory_root(entry), Path(os.path.expanduser("~/Other")).expanduser())


class DrafterOnlyRepoTests(unittest.TestCase):
    """FU-611: a repo holding only a drafter is not a runnable text model."""

    def _types(self, *files: str) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            for name in files:
                _write_gguf(Path(tmp) / "models--org--Model-GGUF" / "snapshots" / "abc" / name)
            return [i["modelType"] for i in _discover(Path(tmp))]

    def test_drafter_only_repo_is_a_draft(self) -> None:
        self.assertEqual(self._types("mtp-gemma-4-12b-it.gguf"), ["draft"])

    def test_projector_only_repo_is_other(self) -> None:
        self.assertEqual(self._types("mmproj-F16.gguf"), ["other"])

    def test_repo_with_a_model_and_a_drafter_stays_text(self) -> None:
        self.assertEqual(self._types("Model-Q4_K_M.gguf", "mtp-model.gguf"), ["text"])
