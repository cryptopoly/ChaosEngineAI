"""Unit tests for the TensorFold registry, wire helpers and child environment.

Pure-python: no server, no subprocess. The registry facts under test are the
ones recorded from TensorFold 0.5.0's own source (``families/*/__init__.py``),
so a failing assertion here usually means the table needs the same re-check
as the install pin does.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service.inference import _tensorfold as tf
from backend_service.inference import _tensorfold_wire as wire
from backend_service.inference._utils import _isolated_child_env


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


class RegistryInvariantTests(unittest.TestCase):
    def test_every_family_names_model_types_and_tested_repos(self) -> None:
        for family in tf.TENSORFOLD_FAMILIES:
            self.assertTrue(family.model_types, family.key)
            # A row without checkpoints only accounts for a family the binary
            # reports; it must say why the app cannot offer it.
            self.assertTrue(family.tested_repos or family.note, family.key)
            self.assertTrue(family.title, family.key)

    def test_rows_without_checkpoints_never_route_by_config(self) -> None:
        for family in tf.TENSORFOLD_FAMILIES:
            if not family.tested_repos and family.exclusive:
                # only Step-5-Preview: its checkpoint is a local conversion
                self.assertEqual(family.key, "step5_preview")

    def test_every_model_type_the_129_binary_serves_is_listed(self) -> None:
        # ``capabilities --json`` families of the macOS 1.2.9 build (2026-11-16,
        # unchanged from 1.2.8); 1.2.8 added ``flint`` to 1.2.7's list.
        served = {
            "kimi_k3", "kimi_k31", "qwen4", "qwen4_text", "fish_omni", "nemotron_h", "qwen4_exp", "glm5_next",
            "qwen3_5", "qwen3_5_moe", "lfm3", "lfm3_vl", "lfm2_moe", "glm_moe_dsa", "gemma4", "gemma4_unified",
            "step5_vl", "spark2_5", "minimax_m3_vl", "llama", "flint",
        }
        listed = {mt for family in tf.TENSORFOLD_FAMILIES for mt in family.model_types}
        self.assertEqual(served - listed, set())

    def test_every_model_type_the_1310_builds_list_is_listed(self) -> None:
        # Metal: ``zig/src/native/metal.zig`` at v1.3.10. CUDA: the verbatim dump.
        metal = {
            "kimi_k3", "kimi_k31", "qwen4", "qwen4_text", "fish_omni", "nemotron_h", "nemotron_h_puzzle",
            "qwen4_exp", "glm5_next", "qwen3_5", "qwen3_5_moe", "sensenova_loop", "lfm3", "lfm3_vl", "lfm2_moe",
            "glm_moe_dsa", "gemma4", "gemma4_unified", "step5_vl", "spark2_5", "inkling2_loop", "inkling2", "minimax_m3_vl",
            "hy_v4_flash", "qwen3", "llama", "qwen2", "flint", "unlimited-ocr", "ricursive",
        }
        dump = Path(__file__).parent / "fixtures" / "tensorfold_caps_cuda_1_3_10.json"
        cuda = set(json.loads(dump.read_text(encoding="utf-8"))["families"])
        listed = {mt for family in tf.TENSORFOLD_FAMILIES for mt in family.model_types}
        self.assertEqual((metal | cuda) - listed, set())

    def test_every_model_type_the_142_cuda_build_lists_is_listed(self) -> None:
        # The Linux x86_64 1.4.2 release archive's own ``capabilities --json`` (RTX 4090, native Ubuntu,
        # 2026-12-14, chip nvidia-sm89): the same model types as 1.4.1 with more formats for the Qwen4 ones.
        dump = Path(__file__).parent / "fixtures" / "tensorfold_caps_cuda_1_4_2.json"
        report = json.loads(dump.read_text(encoding="utf-8"))
        self.assertEqual((report["version"], report["chip"]), ("1.4.2", "nvidia-sm89"))
        listed = {mt for family in tf.TENSORFOLD_FAMILIES for mt in family.model_types}
        self.assertEqual(set(report["families"]) - listed, set())

    def test_every_model_type_the_151_cuda_build_lists_is_listed(self) -> None:
        # The Linux x86_64 1.5.1 release archive's own ``capabilities --json`` (RTX 4090, native Ubuntu,
        # 2026-12-30, chip nvidia-sm89): 1.4.2's types plus muse_glimmer(_text), nanbeige, ministral3 and Ling 3.3.
        dump = Path(__file__).parent / "fixtures" / "tensorfold_caps_cuda_1_5_1.json"
        report = json.loads(dump.read_text(encoding="utf-8"))
        self.assertEqual((report["version"], report["chip"]), ("1.5.1", "nvidia-sm89"))
        listed = {mt for family in tf.TENSORFOLD_FAMILIES for mt in family.model_types}
        self.assertEqual(set(report["families"]) - listed, set())

    def test_every_model_type_the_140_mac_build_lists_is_listed(self) -> None:
        # The macOS 1.4.0 release archive's own ``capabilities --json`` (M4, 2026-12-07): the same
        # 30 model types as metal.zig at 1.3.10; only gemma4 / qwen4 / qwen4_exp / qwen4_text gain exlr8.
        dump = Path(__file__).parent / "fixtures" / "tensorfold_caps_macos_1_4_0.json"
        report = json.loads(dump.read_text(encoding="utf-8"))
        self.assertEqual(report["version"], "1.4.0")
        listed = {mt for family in tf.TENSORFOLD_FAMILIES for mt in family.model_types}
        self.assertEqual(set(report["families"]) - listed, set())

    def test_every_model_type_the_147_mac_build_lists_is_listed(self) -> None:
        # The macOS 1.4.7 release archive's own ``capabilities --json`` (M4, 2026-12-20): 1.4.2's types plus
        # muse_glimmer(_text), nemochonk, mistral_large5, nanbeige and inkling2_loop_text.
        dump = Path(__file__).parent / "fixtures" / "tensorfold_caps_macos_1_4_7.json"
        report = json.loads(dump.read_text(encoding="utf-8"))
        self.assertEqual(report["version"], "1.4.7")
        listed = {mt for family in tf.TENSORFOLD_FAMILIES for mt in family.model_types}
        self.assertEqual(set(report["families"]) - listed, set())

    def test_keys_and_tested_repos_are_unique(self) -> None:
        keys = [family.key for family in tf.TENSORFOLD_FAMILIES]
        self.assertEqual(len(keys), len(set(keys)))
        repos = [repo.lower() for family in tf.TENSORFOLD_FAMILIES for repo in family.tested_repos]
        self.assertEqual(len(repos), len(set(repos)))

    def test_exclusive_model_types_identify_exactly_one_family(self) -> None:
        seen: dict[str, str] = {}
        for family in tf.TENSORFOLD_FAMILIES:
            if not family.exclusive:
                continue
            for model_type in family.model_types:
                self.assertNotIn(model_type, seen, f"{model_type} claimed twice")
                seen[model_type] = family.key
        # model types stock mlx-lm shares must never be exclusive
        self.assertNotIn("qwen3_5", seen)
        self.assertNotIn("qwen3_5_moe", seen)
        self.assertNotIn("nemotron_h", seen)

    def test_drafter_flags_only_accompany_a_drafter(self) -> None:
        for family in tf.TENSORFOLD_FAMILIES:
            if family.drafter_args:
                self.assertTrue(family.drafter, family.key)

    def test_vision_is_only_claimed_for_the_dense_qwen_checkpoint(self) -> None:
        # docs/vision.md: dense Qwen3.5/3.8 checkpoints that ship a vision tower;
        # the MiniMax-M3.1-Flash recipe serves images with --vision too.
        self.assertEqual(
            tf.vision_repos(),
            [
                "Vontra/Qwen3.8-27B-MLX-4bit",
                "BobClawblaw/MiniMax-M3.1-Flash-MLX-mix256k",
                "BobClawblaw/MiniMax-M3.1-Flash-MLX-mix34",
            ],
        )
        match = tf.match_model(canonical_repo="Vontra/Qwen3.8-27B-MLX-4bit")
        self.assertTrue(match is not None and match.supports_vision)
        gemma = tf.match_model(canonical_repo="mlx-community/gemma-4-26b-a4b-it-4bit")
        self.assertTrue(gemma is not None and not gemma.supports_vision)
        for family in tf.TENSORFOLD_FAMILIES:
            if family.vision:
                # a family whose only runtime is TensorFold has no stock-MLX
                # fallback to compare image answers against
                self.assertFalse(family.exclusive, family.key)

    def test_listings(self) -> None:
        self.assertIn("mlx-community/gemma-4-26b-a4b-it-4bit", tf.supported_repos())
        self.assertIn("Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP", tf.exclusive_repos())
        self.assertNotIn("mlx-community/gemma-4-26b-a4b-it-4bit", tf.exclusive_repos())
        self.assertLessEqual(set(tf.exclusive_repos()), set(tf.supported_repos()))


class MatchModelTests(unittest.TestCase):
    def test_repo_id_match_is_case_insensitive(self) -> None:
        match = tf.match_model(canonical_repo="vontra/qwen3.8-27b-mlx-4bit")
        assert match is not None
        self.assertEqual(match.family.key, "qwen3_8_dense")
        self.assertEqual(match.matched_by, "repo")

    def test_any_of_the_three_identifiers_can_carry_the_repo(self) -> None:
        for kwargs in (
            {"canonical_repo": "Vontra/Qwen3.8-27B-MLX-4bit"},
            {"model_ref": "Vontra/Qwen3.8-27B-MLX-4bit"},
            {"runtime_target": "Vontra/Qwen3.8-27B-MLX-4bit"},
        ):
            match = tf.match_model(**kwargs)
            self.assertIsNotNone(match, kwargs)

    def test_tiers(self) -> None:
        dense = tf.match_model(canonical_repo="Vontra/Qwen3.8-27B-MLX-4bit")
        gemma = tf.match_model(canonical_repo="mlx-community/gemma-4-26b-a4b-it-4bit")
        flash = tf.match_model(canonical_repo="Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP")
        deepseek = tf.match_model(canonical_repo="mlx-community/DeepSeek-V4-Flash-4bit")
        assert dense and gemma and flash and deepseek
        # stock MLX also loads these, so they are only "tested"
        self.assertEqual(dense.tier, "tested")
        self.assertEqual(gemma.tier, "tested")
        self.assertEqual(flash.tier, "exclusive")
        # the publisher namespace does not decide the tier: the family does
        self.assertEqual(deepseek.tier, "exclusive")

    def test_repo_is_recovered_from_a_cache_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "models--Vontra--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit"
            (repo_dir / "snapshots" / "rev").mkdir(parents=True)
            match = tf.match_model(path=str(repo_dir))
            assert match is not None
            self.assertEqual(match.family.key, "nemotron_h")

    def test_unknown_model_does_not_match(self) -> None:
        self.assertIsNone(tf.match_model(canonical_repo="mlx-community/Llama-3.2-3B-Instruct-4bit"))
        self.assertIsNone(tf.match_model())

    def test_qwen36_moe_matches_only_its_mtp_checkpoint(self) -> None:
        # 0.6.5 gave Qwen3.6-35B-A3B a Mac engine that drafts with the
        # checkpoint's MTP layer. Its model_type is shared with stock mlx-lm,
        # so only the tested checkpoint matches and the family is not exclusive.
        match = tf.match_model(canonical_repo="TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP")
        self.assertIsNotNone(match)
        self.assertEqual(match.family.key, "qwen3_6_moe")
        self.assertIsNone(tf.match_model(canonical_repo="mlx-community/Qwen3.6-35B-A3B-4bit"))

    def test_renamed_tensorfold_org_ids_match_too(self) -> None:
        # 0.6.3 moved Vontra/<name> to TensorFold/<name>; a download under
        # either id must route the same way, but only one id is listed.
        old = tf.match_model(canonical_repo="Vontra/Qwen3.8-27B-MLX-4bit")
        new = tf.match_model(canonical_repo="TensorFold/Qwen3.8-27B-MLX-4bit")
        self.assertEqual(old.family.key, new.family.key)
        self.assertNotIn("TensorFold/Qwen3.8-27B-MLX-4bit", tf.supported_repos())

    def test_config_identifies_exclusive_families_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            flash = Path(tmp) / "flash"
            _write(flash / "config.json", json.dumps({"model_type": "qwen4_exp"}))
            match = tf.match_model(model_dir=flash)
            assert match is not None
            self.assertEqual((match.family.key, match.tier, match.matched_by), ("qwen3_8_flash_next", "exclusive", "config"))

            # ``qwen3_5`` is shared by every Qwen3.5/3.6/3.8 dense checkpoint, and
            # TensorFold's own per-family check refuses most of them: not evidence.
            dense = Path(tmp) / "dense"
            _write(dense / "config.json", json.dumps({"model_type": "qwen3_5"}))
            self.assertIsNone(tf.match_model(model_dir=dense))

    def test_config_in_a_cache_snapshot_is_found_through_the_repo_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "custom-name"
            _write(repo_dir / "snapshots" / "rev1" / "config.json", json.dumps({"model_type": "deepseek_v4"}))
            match = tf.match_model(path=str(repo_dir))
            assert match is not None
            self.assertEqual(match.family.key, "deepseek_v4_flash")

    def test_families_added_from_the_127_binary_match_their_checkpoints(self) -> None:
        # FU-168: each servable new family is found by its Hub repo id, with the
        # tier, drafter and vision facts its recipe documents.
        expected = {
            "LiquidAI/LFM3-1.7B-MLX-4bit": ("lfm3", "tested", None, False),
            "LiquidAI/LFM3-1.7B-MLX-6bit": ("lfm3", "tested", None, False),
            "LiquidAI/LFM3-1.7B-MLX-8bit": ("lfm3", "tested", None, False),
            "LiquidAI/LFM2.5-24B-A2B-MLX-4bit": ("lfm2_moe", "tested", None, False),
            "LiquidAI/LFM2.5-24B-A2B-MLX-6bit": ("lfm2_moe", "tested", None, False),
            "LiquidAI/LFM2.5-24B-A2B-MLX-8bit": ("lfm2_moe", "tested", None, False),
            "Nanbeige/Nanbeige4.3-33B": ("nanbeige4_3", "tested", "Nanbeige/Nanbeige4.1-3B", False),
            "Nanbeige/Nanbeige4.3-33B-INT4": ("nanbeige4_3_int4", "exclusive", "Nanbeige/Nanbeige4.1-3B", False),
            "XHToken/Spark-X2.6-4B": ("spark2_5", "tested", None, False),
            "BobClawblaw/MiniMax-M3.1-Flash-MLX-mix34": ("minimax_m3_1_flash", "tested", None, True),
            "BobClawblaw/MiniMax-M3.1-Flash-MLX-mix256k": ("minimax_m3_1_flash", "tested", None, True),
        }
        for repo, (key, tier, drafter, vision) in expected.items():
            match = tf.match_model(canonical_repo=repo)
            assert match is not None, repo
            self.assertEqual(
                (match.family.key, match.tier, match.family.drafter, match.supports_vision, match.family.native),
                (key, tier, drafter, vision, True),
                repo,
            )
            self.assertIn(repo, tf.supported_repos())

    def test_families_the_app_cannot_offer_match_no_repo(self) -> None:
        # Listed so the binary's report is accounted for, never offered.
        for repo in (
            "LiquidAI/LFM3-VL-2B-MLX-4bit",  # 1.2.7 and 1.2.8 refuse to serve it
            "moonshotai/Kimi-K3",
            "moonshotai/Kimi-K3.1-Pro",
            "stepfun-ai/Step-5-Preview",
            "kindlingai/glm-5.3-exlr8-k2-k3-k4",
            "google/gemma-4-12B-it",
            "fishaudio/drama-3",
            "RecursiveSI/flint-int4",  # 1.2.8 serves it; refuses thinking off, which the engine sends
            "Qwen/Qwen3-Embedding-8B",
            "dots-studio/dots.mocr",
        ):
            self.assertIsNone(tf.match_model(canonical_repo=repo), repo)
            self.assertNotIn(repo, tf.supported_repos())

    def test_new_exclusive_and_shared_model_types_route_by_config_correctly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(tf, "_stock_mlx_loads", return_value=False):
            def config(model_type: str) -> Path:
                directory = Path(tmp) / model_type
                _write(directory / "config.json", json.dumps({"model_type": model_type}))
                return directory

            # A local Step-5-Preview conversion goes to TensorFold.
            step = tf.match_model(model_dir=config("step5_vl"))
            assert step is not None
            self.assertEqual((step.family.key, step.tier), ("step5_preview", "exclusive"))
            # ``llama`` is shared with the bf16 Nanbeige row, so a local llama
            # model is never sent to TensorFold by its config alone, even where
            # mlx-lm is missing.
            self.assertIsNone(tf.match_model(model_dir=config("llama")))
            # Listed-only families never route by config.
            for model_type in ("kimi_k3", "kimi_k31", "qwen4", "qwen4_text", "fish_omni", "lfm3_vl", "gemma4_unified", "glm_moe_dsa"):
                self.assertIsNone(tf.match_model(model_dir=config(model_type)), model_type)

    def test_memory_floor_of_256_gb_families_is_reported(self) -> None:
        floors = tf.min_memory_gb_by_repo()
        self.assertEqual(floors["BobClawblaw/MiniMax-M3.1-Flash-MLX-mix34"], 256)
        self.assertEqual(floors["BobClawblaw/MiniMax-M3.1-Flash-MLX-mix256k"], 256)

    def test_read_model_type_falls_back_to_text_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            _write(directory / "config.json", json.dumps({"text_config": {"model_type": "gemma4_text"}}))
            self.assertEqual(tf.read_model_type(directory), "gemma4_text")
            _write(directory / "config.json", "not json")
            self.assertIsNone(tf.read_model_type(directory))
            self.assertIsNone(tf.read_model_type(None))


class WeightsCompleteTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_single_file(self) -> None:
        self.assertFalse(tf.weights_complete(self.dir))
        _write(self.dir / "model.safetensors")
        self.assertTrue(tf.weights_complete(self.dir))

    def test_index_needs_every_shard_it_names(self) -> None:
        index = {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}
        _write(self.dir / "model.safetensors.index.json", json.dumps(index))
        _write(self.dir / "model-00001-of-00002.safetensors")
        self.assertFalse(tf.weights_complete(self.dir))
        _write(self.dir / "model-00002-of-00002.safetensors")
        self.assertTrue(tf.weights_complete(self.dir))

    def test_index_rejects_escaping_and_empty_maps(self) -> None:
        for weight_map in ({}, {"a": "../outside.safetensors"}, {"a": "/abs/model.safetensors"}, {"a": 3}):
            _write(self.dir / "model.safetensors.index.json", json.dumps({"weight_map": weight_map}))
            self.assertFalse(tf.weights_complete(self.dir), weight_map)
        _write(self.dir / "model.safetensors.index.json", "{not json")
        self.assertFalse(tf.weights_complete(self.dir))
        _write(self.dir / "model.safetensors.index.json", json.dumps({"other": 1}))
        self.assertFalse(tf.weights_complete(self.dir))

    def test_shard_set_without_index(self) -> None:
        _write(self.dir / "model-00001-of-00003.safetensors")
        _write(self.dir / "model-00003-of-00003.safetensors")
        self.assertFalse(tf.weights_complete(self.dir))
        _write(self.dir / "model-00002-of-00003.safetensors")
        self.assertTrue(tf.weights_complete(self.dir))

    def test_mixed_shard_totals_are_incomplete(self) -> None:
        _write(self.dir / "model-00001-of-00002.safetensors")
        _write(self.dir / "model-00001-of-00003.safetensors")
        self.assertFalse(tf.weights_complete(self.dir))


class ResolveModelDirTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        patch = mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(self.tmp / "hub")})
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("HUGGINGFACE_HUB_CACHE", None)

    def test_local_directory_wins(self) -> None:
        model = self.tmp / "local-model"
        _write(model / "config.json", "{}")
        self.assertEqual(tf.resolve_model_dir(path=str(model), runtime_target=None, repos=("a/b",)), model)

    def test_hf_cache_entry_resolves_to_its_snapshot(self) -> None:
        repo_dir = self.tmp / "hub" / "models--Vontra--Qwen3.8-27B-MLX-4bit"
        snapshot = repo_dir / "snapshots" / "abc"
        _write(snapshot / "config.json", "{}")
        _write(repo_dir / "refs" / "main", "abc")
        found = tf.resolve_model_dir(path=None, runtime_target="Vontra/Qwen3.8-27B-MLX-4bit", repos=("Vontra/Qwen3.8-27B-MLX-4bit",))
        self.assertEqual(found, snapshot)

    def test_a_repo_id_is_never_resolved_against_the_working_directory(self) -> None:
        relative = self.tmp / "owner" / "name"
        _write(relative / "config.json", "{}")
        cwd = os.getcwd()
        os.chdir(self.tmp)
        try:
            found = tf.resolve_model_dir(path=None, runtime_target="owner/name", repos=("owner/name",))
        finally:
            os.chdir(cwd)
        self.assertIsNone(found)

    def test_nothing_local_returns_none(self) -> None:
        self.assertIsNone(tf.resolve_model_dir(path=None, runtime_target="a/b", repos=("a/b", None)))

    def test_native_context_window(self) -> None:
        directory = self.tmp / "m"
        _write(directory / "config.json", json.dumps({"max_position_embeddings": 32768}))
        self.assertEqual(tf.native_context_window(directory), 32768)
        _write(directory / "config.json", json.dumps({"max_position_embeddings": 1, "text_config": {"max_position_embeddings": 262144}}))
        self.assertEqual(tf.native_context_window(directory), 262144)
        _write(directory / "config.json", json.dumps({"max_position_embeddings": True}))
        self.assertIsNone(tf.native_context_window(directory))
        _write(directory / "config.json", "{}")
        self.assertIsNone(tf.native_context_window(directory))


class ChildEnvironmentTests(unittest.TestCase):
    def test_import_redirecting_variables_are_dropped(self) -> None:
        polluted = {
            "PYTHONHOME": "/a", "PYTHONPATH": "/b", "PYTHONSTARTUP": "/c", "VIRTUAL_ENV": "/d",
            "DYLD_LIBRARY_PATH": "/e", "DYLD_FALLBACK_LIBRARY_PATH": "/f", "DYLD_INSERT_LIBRARIES": "/g",
            "LD_LIBRARY_PATH": "/h", "CHAOSENGINE_EMBEDDED_RUNTIME": "1",
            "PATH": "/usr/bin", "HF_HOME": "/hf", "TENSORFOLD_MEMORY_LIMIT_GB": "90",
        }
        with mock.patch.dict(os.environ, polluted):
            env = _isolated_child_env({"HF_HUB_OFFLINE": "1"})
        for name in ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "VIRTUAL_ENV", "DYLD_LIBRARY_PATH",
                     "DYLD_FALLBACK_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES", "LD_LIBRARY_PATH",
                     "CHAOSENGINE_EMBEDDED_RUNTIME"):
            self.assertNotIn(name, env)
        self.assertEqual(env["PATH"], "/usr/bin")
        self.assertEqual(env["HF_HOME"], "/hf")
        self.assertEqual(env["TENSORFOLD_MEMORY_LIMIT_GB"], "90")
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")

    def test_does_not_mutate_the_parent_environment(self) -> None:
        with mock.patch.dict(os.environ, {"PYTHONPATH": "/keep"}):
            _isolated_child_env()
            self.assertEqual(os.environ["PYTHONPATH"], "/keep")


class InstallExtrasTests(unittest.TestCase):
    """``install-tensorfold.sh`` records the optional extras on the version file."""

    def _file(self, text: str) -> Path:
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(directory, ignore_errors=True))
        return _write(directory / "tensorfold.version", text)

    def test_reads_the_fourth_line_in_registry_order(self) -> None:
        path = self._file("0.5.0\nnow\nabc\nextras=grammar,vision\n")
        self.assertEqual(tf.read_install_extras(path), ("vision", "grammar"))

    def test_older_three_line_files_have_no_extras(self) -> None:
        self.assertEqual(tf.read_install_extras(self._file("0.5.0\nnow\nabc\n")), ())

    def test_empty_and_unknown_extras_are_ignored(self) -> None:
        self.assertEqual(tf.read_install_extras(self._file("0.5.0\nnow\nabc\nextras=\n")), ())
        self.assertEqual(tf.read_install_extras(self._file("0.5.0\nnow\nabc\nextras=bogus, vision\n")), ("vision",))
        self.assertEqual(tf.read_install_extras(self._file("0.5.0\nnow\nabc\nnot-extras\n")), ())

    def test_missing_file_has_no_extras(self) -> None:
        self.assertEqual(tf.read_install_extras(Path("/nonexistent/tensorfold.version")), ())


class BuildMessagesTests(unittest.TestCase):
    def test_plain_conversation(self) -> None:
        messages = wire.build_messages(
            "be brief",
            [{"role": "user", "text": "hi"}, {"role": "assistant", "text": "hello"}, {"role": "weird", "text": "x"}],
            "again",
        )
        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "again"},
            ],
        )

    def test_empty_prompt_adds_no_user_turn(self) -> None:
        self.assertEqual(wire.build_messages(None, [{"role": "tool", "text": "r", "tool_call_id": "c1"}], ""),
                         [{"role": "tool", "content": "r", "tool_call_id": "c1"}])

    def test_assistant_tool_calls_stay_structured_and_lose_the_text_form(self) -> None:
        calls = [
            {"id": "c1", "function": {"name": "a", "arguments": {"x": 1}}},
            {"id": "c2", "function": {"name": "b", "arguments": None}},
            {"function": {"name": ""}},
            "junk",
        ]
        text = 'thinking <tool_call>{"name": "a"}</tool_call>\n<TOOL_CALL>{"name": "b"}</TOOL_CALL>'
        [assistant] = wire.build_messages(None, [{"role": "assistant", "text": text, "tool_calls": calls}], "")
        self.assertEqual(assistant["content"], "thinking")
        self.assertEqual(
            assistant["tool_calls"],
            [
                {"id": "c1", "type": "function", "function": {"name": "a", "arguments": '{"x": 1}'}},
                {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
            ],
        )

    def test_images_follow_the_prompt_text_on_the_final_user_turn(self) -> None:
        messages = wire.build_messages(
            None, [{"role": "user", "text": "earlier"}], "look", ["QUJD", "data:image/webp;base64,REVG"],
        )
        self.assertEqual(messages[0], {"role": "user", "content": "earlier"})
        self.assertEqual(
            messages[1]["content"],
            [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD", "detail": "auto"}},
                {"type": "image_url", "image_url": {"url": "data:image/webp;base64,REVG", "detail": "auto"}},
            ],
        )

    def test_images_without_a_prompt_are_not_sent(self) -> None:
        history = [{"role": "tool", "text": "r", "tool_call_id": "c1"}]
        self.assertEqual(wire.build_messages(None, history, "", ["QUJD"]),
                         [{"role": "tool", "content": "r", "tool_call_id": "c1"}])

    def test_no_images_keeps_a_plain_string_turn(self) -> None:
        self.assertEqual(wire.build_messages(None, [], "hi", None), [{"role": "user", "content": "hi"}])
        self.assertEqual(wire.build_messages(None, [], "hi", []), [{"role": "user", "content": "hi"}])

    def test_content_parts_are_flattened(self) -> None:
        [message] = wire.build_messages(None, [{"role": "user", "text": [{"type": "text", "text": "a"}, {"text": "b"}]}], "")
        self.assertEqual(message["content"], "a b")


class BuildPayloadTests(unittest.TestCase):
    def _payload(self, **kwargs):
        base = dict(model="m", messages=[{"role": "user", "content": "x"}], max_tokens=8, temperature=0.5, stream=True)
        base.update(kwargs)
        return wire.build_payload(**base)

    def test_thinking_off_is_the_default(self) -> None:
        self.assertEqual(self._payload()["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(self._payload(thinking_mode="off")["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("chat_template_kwargs", self._payload(thinking_mode="auto"))

    def test_reasoning_effort_only_with_thinking_and_only_valid_values(self) -> None:
        self.assertEqual(self._payload(thinking_mode="auto", reasoning_effort="high")["reasoning_effort"], "high")
        self.assertNotIn("reasoning_effort", self._payload(thinking_mode="auto", reasoning_effort="ludicrous"))
        self.assertNotIn("reasoning_effort", self._payload(thinking_mode="off", reasoning_effort="high"))

    def test_samplers(self) -> None:
        payload = self._payload(samplers={"top_p": 0.8, "top_k": 0, "min_p": True, "seed": -1, "stop": "END", "logprobs": 5})
        self.assertEqual((payload["top_p"], payload["top_k"]), (0.8, 0))
        self.assertNotIn("min_p", payload)  # booleans are not numbers to the server
        self.assertNotIn("seed", payload)  # negative means "random" in the UI; the server wants >= 0
        self.assertEqual(payload["stop"], "END")
        self.assertNotIn("logprobs", payload)
        self.assertEqual(self._payload(samplers={"seed": 7, "stop": ["a", "b"]})["stop"], ["a", "b"])
        self.assertNotIn("stop", self._payload(samplers={"stop": [1, 2]}))

    def test_tools_and_schema(self) -> None:
        payload = self._payload(tools=[{"type": "function"}], json_schema={"type": "object"})
        self.assertEqual(payload["tools"], [{"type": "function"}])
        self.assertEqual(payload["response_format"]["json_schema"]["schema"], {"type": "object"})
        self.assertNotIn("tools", self._payload(tools=[]))

    def test_unsupported_sampler_note(self) -> None:
        self.assertIsNone(wire.unsupported_sampler_note(None))
        self.assertIsNone(wire.unsupported_sampler_note({"repeat_penalty": 1.0, "mirostat": 0, "top_n_sigma": -1, "top_p": 0.9}))
        note = wire.unsupported_sampler_note(
            {"repeat_penalty": 1.1, "frequency_penalty": -0.2, "presence_penalty": 0, "dry_multiplier": 0.8, "xtc_probability": 0.1}
        )
        assert note is not None
        for name in ("repeat_penalty", "frequency_penalty", "dry_multiplier", "xtc_probability"):
            self.assertIn(name, note)
        self.assertNotIn("presence_penalty", note)


class ToolCallTests(unittest.TestCase):
    def test_assembler_joins_pieces_by_index(self) -> None:
        assembler = wire.ToolCallAssembler()
        assembler.feed([{"index": 0, "id": "c0", "type": "function", "function": {"name": "search", "arguments": ""}}])
        assembler.feed([{"index": 0, "function": {"arguments": '{"q": '}}])
        assembler.feed([{"index": 0, "function": {"arguments": '"cats"}'}}, {"index": 1, "id": "c1", "function": {"name": "open"}}])
        assembler.feed("garbage")
        assembler.feed([None])
        calls = assembler.calls()
        self.assertEqual([call["id"] for call in calls], ["c0", "c1"])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"q": "cats"})

    def test_nameless_fragments_are_dropped(self) -> None:
        assembler = wire.ToolCallAssembler()
        assembler.feed([{"index": 0, "function": {"arguments": "{}"}}])
        self.assertEqual(assembler.calls(), [])

    def test_text_form(self) -> None:
        text = wire.tool_calls_to_text(
            [
                {"function": {"name": "a", "arguments": '{"x": 1}'}},
                {"function": {"name": "b", "arguments": "not json"}},
                {"function": {"name": "c", "arguments": "[1]"}},
                {"function": {"name": "d", "arguments": None}},
                {"function": {"name": ""}},
            ]
        )
        blocks = [json.loads(part.removeprefix("<tool_call>").removesuffix("</tool_call>")) for part in text.split("\n")]
        self.assertEqual(
            blocks,
            [
                {"name": "a", "arguments": {"x": 1}},
                {"name": "b", "arguments": {"raw": "not json"}},
                {"name": "c", "arguments": {"raw": "[1]"}},
                {"name": "d", "arguments": {}},
            ],
        )


class ErrorParsingTests(unittest.TestCase):
    def test_server_error_message(self) -> None:
        self.assertEqual(wire.server_error_message({"error": {"message": "bad", "type": "x"}}), "bad")
        self.assertEqual(wire.server_error_message({"error": "plain"}), "plain")
        self.assertEqual(wire.server_error_message("raw"), "raw")

    def test_reply_budget(self) -> None:
        message = "Reduce the prompt to at most 10 prompt tokens or request at most 990 reply tokens, including chat template"
        self.assertEqual(wire.parse_reply_budget(message), 990)
        self.assertIsNone(wire.parse_reply_budget("nothing to see"))
        self.assertIsNone(wire.parse_reply_budget("request at most 0 reply tokens"))

    def test_startup_failure_prefers_the_cli_reason(self) -> None:
        log = "[tensorfold] memory budget 100 GiB\ntensorfold: weights (30 GiB) do not fit\n"
        self.assertEqual(wire.summarize_startup_failure(log, 1), "weights (30 GiB) do not fit")

    def test_startup_failure_reads_the_traceback_tail(self) -> None:
        log = 'Traceback (most recent call last):\n  File "x.py", line 1, in <module>\n    boom()\nRuntimeError: Metal exploded\n'
        self.assertEqual(wire.summarize_startup_failure(log, 1), "RuntimeError: Metal exploded")

    def test_startup_failure_fallbacks(self) -> None:
        self.assertEqual(wire.summarize_startup_failure("just a line", 1), "just a line")
        self.assertIn("code 3", wire.summarize_startup_failure("", 3))
        self.assertEqual(wire.summarize_startup_failure("", None), "TensorFold exited during startup.")


if __name__ == "__main__":
    unittest.main()


class StockMlxStillLoadsTests(unittest.TestCase):
    """An "exclusive" family stops being exclusive once the app's mlx-lm ships it."""

    def _checkpoint(self, model_type: str):
        import json
        import tempfile
        from pathlib import Path

        directory = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(directory, ignore_errors=True))
        (directory / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
        return directory

    def test_exclusive_when_mlx_lm_lacks_the_architecture(self) -> None:
        from unittest import mock

        from backend_service.inference import _tensorfold

        with mock.patch.object(_tensorfold, "_stock_mlx_loads", return_value=False):
            match = _tensorfold.match_model(model_dir=self._checkpoint("prism_hadamard_qwen35"))
        self.assertIsNotNone(match)
        self.assertEqual(match.tier, "exclusive")

    def test_not_exclusive_when_mlx_lm_ships_it(self) -> None:
        from unittest import mock

        from backend_service.inference import _tensorfold

        with mock.patch.object(_tensorfold, "_stock_mlx_loads", return_value=True):
            match = _tensorfold.match_model(model_dir=self._checkpoint("prism_hadamard_qwen35"))
        self.assertIsNone(match)
