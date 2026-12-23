import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from backend_service.inference import (
    BackendCapabilities,
    LlamaCppEngine,
    RepeatedLineGuard,
    RuntimeController,
    LoadedModelInfo,
    _friendly_llama_error,
    _gguf_startup_fallback_note,
    _is_local_target,
)
from backend_service.model_event_hooks import model_fields
from backend_service.state import _compose_chat_system_prompt


class RepeatedLineGuardTests(unittest.TestCase):
    def test_raises_for_runaway_repeated_long_lines(self):
        guard = RepeatedLineGuard(max_repeats=4)
        repeated = 'Wait, I need to check if there is a specific character in the context of the "Tongyi" model.'

        with self.assertRaises(RuntimeError):
            for _ in range(4):
                guard.feed(repeated + "\n")

    def test_ignores_short_repeated_lines(self):
        guard = RepeatedLineGuard(max_repeats=3)

        for _ in range(6):
            guard.feed("hello\n")

        guard.flush()


class LlamaCppCommandTests(unittest.TestCase):
    def _capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            pythonExecutable="/usr/bin/python3",
            mlxAvailable=False,
            mlxLmAvailable=False,
            mlxUsable=False,
            ggufAvailable=True,
            llamaServerPath="/usr/local/bin/llama-server",
        )

    def test_build_command_enables_reasoning_flags_when_supported(self):
        engine = LlamaCppEngine(self._capabilities())

        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", return_value=True),
        ):
            command, _runtime_note, _, _mmproj = engine._build_command(
                path="/tmp/model.gguf",
                runtime_target=None,
                cache_strategy="native",
                cache_bits=0,
                context_tokens=8192,
                fit_enabled=True,
                is_fallback=False,
            )

        self.assertIn("--reasoning-format", command)
        self.assertIn("deepseek", command)
        self.assertIn("--reasoning", command)
        self.assertIn("off", command)

    def test_build_command_turns_off_mmap_on_a_shared_memory_nvidia_gpu(self):
        engine = LlamaCppEngine(self._capabilities())

        def build(shared: bool, env: dict[str, str], new_binary: bool = False) -> list[str]:
            # A llama.cpp 1.0 binary lists --load-mode and rejects --no-mmap.
            def supports(_binary, option):
                return option != "--no-mmap" if new_binary else option != "--load-mode"

            with (
                mock.patch("backend_service.inference._find_open_port", return_value=9999),
                mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", side_effect=supports),
                mock.patch("backend_service.inference.llama_cpp_engine.nvidia_shared_memory", return_value=shared),
                mock.patch.dict("os.environ", env),
            ):
                command, _note, _, _mmproj = engine._build_command(
                    path="/tmp/model.gguf", runtime_target=None, cache_strategy="native",
                    cache_bits=0, context_tokens=8192, fit_enabled=True, is_fallback=False,
                )
            return command

        self.assertIn("--no-mmap", build(True, {}))
        self.assertNotIn("--no-mmap", build(False, {}))
        self.assertNotIn("--no-mmap", build(True, {"CHAOSENGINE_LLAMA_MMAP": "1"}))

        new = build(True, {}, new_binary=True)
        self.assertNotIn("--no-mmap", new)
        self.assertEqual(new[new.index("--load-mode") + 1], "none")
        self.assertNotIn("--load-mode", build(False, {}, new_binary=True))
        self.assertNotIn("--load-mode", build(True, {"CHAOSENGINE_LLAMA_MMAP": "1"}, new_binary=True))

    def test_build_command_skips_reasoning_flags_when_unsupported(self):
        engine = LlamaCppEngine(self._capabilities())

        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", return_value=False),
        ):
            command, _runtime_note, _, _mmproj = engine._build_command(
                path="/tmp/model.gguf",
                runtime_target=None,
                cache_strategy="native",
                cache_bits=0,
                context_tokens=8192,
                fit_enabled=True,
                is_fallback=False,
            )

        self.assertNotIn("--reasoning-format", command)
        self.assertNotIn("--reasoning", command)

    # ----- FU-047: GGUF MTP speculative decoding via llama.cpp PR #22673 -----

    def test_build_command_emits_mtp_flags_for_mtp_gguf_repo(self):
        engine = LlamaCppEngine(self._capabilities())

        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", return_value=True),
        ):
            command, runtime_note, _, _mmproj = engine._build_command(
                path="/tmp/qwen36-mtp.gguf",
                runtime_target="ggml-org/Qwen3.6-27B-MTP-GGUF",
                cache_strategy="native",
                cache_bits=0,
                context_tokens=8192,
                fit_enabled=True,
                is_fallback=False,
                speculative_decoding=True,
                canonical_repo="ggml-org/Qwen3.6-27B-MTP-GGUF",
                model_ref="ggml-org/Qwen3.6-27B-MTP-GGUF",
            )

        self.assertIn("--spec-type", command)
        idx = command.index("--spec-type")
        self.assertEqual(command[idx + 1], "draft-mtp")
        self.assertIn("--spec-draft-n-max", command)
        self.assertIn("MTP speculative decoding active", runtime_note or "")

    def test_build_command_skips_mtp_when_binary_lacks_spec_type(self):
        engine = LlamaCppEngine(self._capabilities())

        def _supports(_binary, option: str) -> bool:
            return option != "--spec-type"

        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", side_effect=_supports),
        ):
            command, runtime_note, _, _mmproj = engine._build_command(
                path="/tmp/qwen36-mtp.gguf",
                runtime_target="ggml-org/Qwen3.6-27B-MTP-GGUF",
                cache_strategy="native",
                cache_bits=0,
                context_tokens=8192,
                fit_enabled=True,
                is_fallback=False,
                speculative_decoding=True,
                canonical_repo="ggml-org/Qwen3.6-27B-MTP-GGUF",
                model_ref="ggml-org/Qwen3.6-27B-MTP-GGUF",
            )

        self.assertNotIn("--spec-type", command)
        self.assertIn("newer llama-server", runtime_note or "")

    def test_build_command_names_a_table_the_split_model_keeps_elsewhere(self):
        engine = LlamaCppEngine(self._capabilities())
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "Test-IQ3_XXS-00001-of-00002.gguf"
            table = Path(folder) / "ngram" / "Test-ngram-Q8_0.gguf"
            table.parent.mkdir()
            model.write_bytes(b"x")
            table.write_bytes(b"x")

            def build(supported: bool) -> list[str]:
                with (
                    mock.patch("backend_service.inference._find_open_port", return_value=9999),
                    mock.patch(
                        "backend_service.inference.llama_cpp_engine._llama_server_supports",
                        side_effect=lambda _binary, flag: supported or flag != "--ple",
                    ),
                ):
                    return engine._build_command(
                        path=str(model), runtime_target=None, cache_strategy="native", cache_bits=0, context_tokens=8192,
                        fit_enabled=True, is_fallback=False, speculative_decoding=False, canonical_repo=None, model_ref="t",
                    )[0]

            command = build(True)
            self.assertEqual(command[command.index("--ple") + 1], str(table))
            with self.assertRaisesRegex(RuntimeError, "Update llama.cpp"):
                build(False)

    def test_build_command_skips_mtp_for_non_mtp_repo(self):
        engine = LlamaCppEngine(self._capabilities())

        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", return_value=True),
        ):
            command, _runtime_note, _, _mmproj = engine._build_command(
                path="/tmp/plain.gguf",
                runtime_target="lmstudio-community/Qwen3.6-27B-GGUF",
                cache_strategy="native",
                cache_bits=0,
                context_tokens=8192,
                fit_enabled=True,
                is_fallback=False,
                speculative_decoding=True,
                canonical_repo="lmstudio-community/Qwen3.6-27B-GGUF",
                model_ref="lmstudio-community/Qwen3.6-27B-GGUF",
            )

        # Standard non-MTP GGUF with no drafter beside it — FU-089 falls
        # back to draft-free ngram-mod rather than a draft-mtp head.
        idx = command.index("--spec-type")
        self.assertEqual(command[idx + 1], "ngram-mod")
        self.assertNotIn("--model-draft", command)

    def test_the_file_and_not_the_name_says_whether_a_folder_has_mtp_heads(self):
        """B1614: a model loaded by its folder drafted with n-gram lookup although its GGUF has the heads, and one
        with MTP only in its name would have been asked for heads it does not have."""
        from backend_service.inference.llama_cpp_engine import _speculative_args
        from tests.test_chat_memory_cuda import write_gguf

        plain, head = ("blk.0.attn_q.weight", [8, 8], 64), ("blk.1.nextn.eh_proj.weight", [8, 8], 64)
        with tempfile.TemporaryDirectory() as folder, mock.patch(
                "backend_service.inference.llama_cpp_engine._llama_server_supports", return_value=True):
            def drafts(name: str, repo: str) -> str:
                args, _note = _speculative_args(None, resolved_gguf=str(Path(folder) / name), path=folder, repo=repo)
                return args[args.index("--spec-type") + 1]

            write_gguf(Path(folder) / "with.gguf", [plain, head], {})
            write_gguf(Path(folder) / "without.gguf", [plain], {})
            write_gguf(Path(folder) / "split-00001-of-00002.gguf", [plain], {})
            write_gguf(Path(folder) / "split-00002-of-00002.gguf", [head], {})
            write_gguf(Path(folder) / "key-only.gguf", [plain], {"llama.nextn_predict_layers": 1})
            self.assertEqual(drafts("with.gguf", "someone/Plain-Name-GGUF"), "draft-mtp")
            self.assertEqual(drafts("without.gguf", "ggml-org/Qwen3.6-27B-MTP-GGUF"), "ngram-mod")
            self.assertEqual(drafts("split-00001-of-00002.gguf", "someone/Plain-Name-GGUF"), "draft-mtp")
            self.assertEqual(drafts("key-only.gguf", "ggml-org/Qwen3.6-27B-MTP-GGUF"), "ngram-mod")

    # ----- FU-089: drafter sidecars (DFlash / DFlash 2 / EAGLE-3 / MTP) -----

    def _build_with_dir(self, files: list[str], main: str, supports=lambda _b, _o: True):
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in files:
            Path(tmp.name, name).write_bytes(b"x")
        engine = LlamaCppEngine(self._capabilities())
        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", side_effect=supports),
        ):
            command, note, _, _ = engine._build_command(
                path=str(Path(tmp.name, main)),
                runtime_target="ggml-org/Qwen3.8-27B-GGUF",
                cache_strategy="native",
                cache_bits=0,
                context_tokens=8192,
                fit_enabled=True,
                is_fallback=False,
                speculative_decoding=True,
                canonical_repo="ggml-org/Qwen3.8-27B-GGUF",
                model_ref="ggml-org/Qwen3.8-27B-GGUF",
            )
        return command, note, tmp.name

    def test_dflash_sidecar_wired_with_block_draft(self):
        command, note, root = self._build_with_dir(
            ["Qwen3.8-27B-Q8_0.gguf", "dflash-Qwen3.8-27B-Q8_0.gguf", "dflash-Qwen3.8-27B-BF16.gguf"],
            "Qwen3.8-27B-Q8_0.gguf",
        )
        self.assertEqual(command[command.index("--model") + 1], str(Path(root, "Qwen3.8-27B-Q8_0.gguf")))
        # Closest quant to the model (Q8_0), not the BF16 one.
        self.assertEqual(command[command.index("--model-draft") + 1], str(Path(root, "dflash-Qwen3.8-27B-Q8_0.gguf")))
        self.assertEqual(command[command.index("--spec-type") + 1], "draft-dflash")
        self.assertEqual(command[command.index("--spec-draft-n-max") + 1], "15")
        self.assertIn("draft-dflash", note or "")

    def test_dflash2_sidecar_for_the_4bit_pack_picks_its_closest_quant(self):
        # The 24 GB route: Q4_K_M beside every published sidecar. llama.cpp
        # reads DFlash 2 from the file's metadata, so it is the same
        # draft-dflash lane with a full block.
        command, _note, root = self._build_with_dir(
            [
                "Qwen3.8-27B-Q4_K_M.gguf",
                "dflash-Qwen3.8-27B-BF16.gguf",
                "dflash-Qwen3.8-27B-Q8_0.gguf",
                "dflash-Qwen3.8-27B-Q4_0.gguf",
            ],
            "Qwen3.8-27B-Q4_K_M.gguf",
        )
        draft = Path(command[command.index("--model-draft") + 1]).name
        self.assertTrue(draft.startswith("dflash-Qwen3.8-27B-"))
        self.assertNotEqual(draft, "dflash-Qwen3.8-27B-BF16.gguf")
        self.assertEqual(command[command.index("--spec-type") + 1], "draft-dflash")
        self.assertEqual(command[command.index("--spec-draft-n-max") + 1], "15")

    def test_dflash_sidecar_outranks_mtp(self):
        # FU-178: the block drafter decoded about twice as fast as the MTP head
        # on Qwen3.8-27B, so it wins when both sidecars are on disk.
        command, _note, root = self._build_with_dir(
            ["M-Q4_K_M.gguf", "dflash-M-Q4_K_M.gguf", "mtp-M-Q4_K_M.gguf"],
            "M-Q4_K_M.gguf",
        )
        self.assertEqual(command[command.index("--spec-type") + 1], "draft-dflash")
        self.assertEqual(command[command.index("--model-draft") + 1], str(Path(root, "dflash-M-Q4_K_M.gguf")))

    def test_mtp_sidecar_used_without_a_block_drafter(self):
        command, _note, root = self._build_with_dir(
            ["M-Q4_K_M.gguf", "eagle3-M.gguf", "mtp-M-Q4_K_M.gguf"],
            "M-Q4_K_M.gguf",
        )
        self.assertEqual(command[command.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(command[command.index("--model-draft") + 1], str(Path(root, "mtp-M-Q4_K_M.gguf")))

    def test_eagle3_sidecar(self):
        command, _note, _root = self._build_with_dir(["M-Q4_K_M.gguf", "eagle3-M.gguf"], "M-Q4_K_M.gguf")
        self.assertEqual(command[command.index("--spec-type") + 1], "draft-eagle3")

    def test_sidecar_unsupported_by_binary_falls_back_to_ngram(self):
        def supports(_b, option):
            return option != "draft-dflash"

        command, note, _root = self._build_with_dir(
            ["M-Q8_0.gguf", "dflash-M-Q8_0.gguf"], "M-Q8_0.gguf", supports=supports
        )
        self.assertEqual(command[command.index("--spec-type") + 1], "ngram-mod")
        self.assertNotIn("--model-draft", command)
        self.assertIn("needs a newer llama-server", note or "")
        self.assertNotIn("scripts/", note or "")

    def test_directory_load_never_picks_a_sidecar_as_the_model(self):
        import tempfile
        from backend_service.inference._utils import _resolve_gguf_path

        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "M-Q4_K_M.gguf").write_bytes(b"x" * 10)
            Path(tmp, "dflash-M-BF16.gguf").write_bytes(b"x" * 100)  # larger
            Path(tmp, "M-mmproj-F16.gguf").write_bytes(b"x" * 50)
            self.assertEqual(_resolve_gguf_path(tmp, None), str(Path(tmp, "M-Q4_K_M.gguf")))

    def test_baked_in_mtp_model_name_is_not_a_sidecar(self):
        # llama.cpp matches sidecar prefixes case-sensitively; the MTP
        # model file itself must still count as a model.
        from backend_service.helpers.text_gguf import is_aux_gguf

        self.assertFalse(is_aux_gguf("Qwen3.6-27B-MTP-Q8_0.gguf"))
        self.assertTrue(is_aux_gguf("mtp-Qwen3.8-27B-Q8_0.gguf"))
        self.assertTrue(is_aux_gguf("mmproj-F16.gguf"))


class MtpGgufDetectionTests(unittest.TestCase):
    """FU-047: is_mtp_gguf_repo + alias lookups."""

    def test_canonical_mtp_gguf_repos(self):
        from backend_service.inference._mtp import is_mtp_gguf_repo

        for repo in [
            "ggml-org/Qwen3.6-27B-MTP-GGUF",
            "ggml-org/Qwen3.6-35B-A3B-MTP-GGUF",
            "am17an/Qwen3.6-27B-MTP-GGUF",
            "am17an/Qwen3.6-35BA3B-MTP-GGUF",
        ]:
            with self.subTest(repo=repo):
                self.assertTrue(is_mtp_gguf_repo(repo))

    def test_stock_qwen_gguf_is_not_mtp(self):
        from backend_service.inference._mtp import is_mtp_gguf_repo

        self.assertFalse(is_mtp_gguf_repo("lmstudio-community/Qwen3.6-27B-GGUF"))
        self.assertFalse(is_mtp_gguf_repo(""))
        self.assertFalse(is_mtp_gguf_repo(None))

    def test_alias_resolves_draft_n(self):
        from backend_service.inference._mtp import get_mtp_draft_n

        self.assertEqual(get_mtp_draft_n("ggml-org/Qwen3.6-27B-MTP-GGUF"), 3)
        self.assertEqual(get_mtp_draft_n("ggml-org/Qwen3.6-35B-A3B-MTP-GGUF"), 2)
        self.assertEqual(get_mtp_draft_n("Qwen/Qwen3.6-35B-A3B"), 3)  # the MLX lane keeps its own value


class MtpTensorProbeTests(unittest.TestCase):
    """Authoritative tensor-level MTP head detection."""

    def test_returns_none_for_missing_path(self):
        from backend_service.inference._mtp import model_has_mtp_tensors

        self.assertIsNone(model_has_mtp_tensors(None))
        self.assertIsNone(model_has_mtp_tensors(""))
        self.assertIsNone(model_has_mtp_tensors("/nonexistent/path/model.gguf"))

    def test_gguf_with_legacy_mtp_tensor_names(self):
        from backend_service.inference._mtp import model_has_mtp_tensors

        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as fh:
            fh.write(b"GGUF\x00" * 100 + b"some_filler.mtp_decoder.weight" + b"\x00" * 1000)
            tmp_path = fh.name
        try:
            self.assertTrue(model_has_mtp_tensors(tmp_path))
        finally:
            os.unlink(tmp_path)

    def test_gguf_with_nextn_metadata_key(self):
        """PR #22673 emits ``<arch>.nextn_predict_layers`` for MTP GGUFs."""
        from backend_service.inference._mtp import model_has_mtp_tensors

        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as fh:
            fh.write(b"GGUF\x00" * 50 + b"qwen35.nextn_predict_layers" + b"\x00" * 200)
            tmp_path = fh.name
        try:
            self.assertTrue(model_has_mtp_tensors(tmp_path))
        finally:
            os.unlink(tmp_path)

    def test_gguf_with_a_long_vocabulary_is_read_from_its_tensor_list(self):
        """A 2 MB word list pushes the MTP key out of the quick look (Qwen4-35B-A3B): the tensors decide, so the
        key alone, as in a model whose MTP layer is a separate file, does not count."""
        from backend_service.inference._mtp import model_has_mtp_tensors
        from tests.test_chat_memory_cuda import write_gguf

        filler = {"general.description": "x" * (2 * 1024 * 1024), "llama.nextn_predict_layers": 1}
        with tempfile.TemporaryDirectory() as tmp:
            built_in, sidecar_only = Path(tmp) / "built-in.gguf", Path(tmp) / "sidecar-only.gguf"
            write_gguf(built_in, [("blk.0.attn_q.weight", [8, 8], 64), ("blk.1.nextn.eh_proj.weight", [8, 8], 64)], filler)
            write_gguf(sidecar_only, [("blk.0.attn_q.weight", [8, 8], 64)], filler)
            self.assertIs(model_has_mtp_tensors(str(built_in)), True)
            self.assertIs(model_has_mtp_tensors(str(sidecar_only)), False)

    def test_gguf_without_mtp_tensors(self):
        from backend_service.inference._mtp import model_has_mtp_tensors

        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as fh:
            fh.write(b"GGUF\x00" * 100 + b"token_embd.weight" + b"\x00" * 1000)
            tmp_path = fh.name
        try:
            self.assertFalse(model_has_mtp_tensors(tmp_path))
        finally:
            os.unlink(tmp_path)

    def test_safetensors_dedicated_mtp_shard(self):
        from backend_service.inference._mtp import model_has_mtp_tensors

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "mtp.safetensors").write_bytes(b"")
            self.assertTrue(model_has_mtp_tensors(tmp))

    def test_safetensors_index_with_mtp_keys(self):
        from backend_service.inference._mtp import model_has_mtp_tensors

        with tempfile.TemporaryDirectory() as tmp:
            index = {
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001.safetensors",
                    "mtp_heads.0.weight": "model-00002.safetensors",
                }
            }
            (Path(tmp) / "model.safetensors.index.json").write_text(json.dumps(index))
            self.assertTrue(model_has_mtp_tensors(tmp))

    def test_safetensors_index_with_top_level_mtp_keys(self):
        """FU-076: Qwen3.5 / Qwen3.6 ship the MTP head as *top-level*
        ``mtp.layers.*`` / ``mtp.fc.weight`` keys (no leading prefix). The
        nested ``.mtp.`` / ``model.mtp.`` hints missed these, so MTPLX was
        never selected for them and they silently routed to DFlash."""
        from backend_service.inference._mtp import model_has_mtp_tensors

        with tempfile.TemporaryDirectory() as tmp:
            index = {
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001.safetensors",
                    "mtp.layers.0.self_attn.q_proj.weight": "model-00002.safetensors",
                    "mtp.fc.weight": "model-00002.safetensors",
                }
            }
            (Path(tmp) / "model.safetensors.index.json").write_text(json.dumps(index))
            self.assertTrue(model_has_mtp_tensors(tmp))

    def test_safetensors_index_without_mtp_keys(self):
        from backend_service.inference._mtp import model_has_mtp_tensors

        with tempfile.TemporaryDirectory() as tmp:
            index = {
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001.safetensors",
                    "model.layers.0.self_attn.q_proj.weight": "model-00001.safetensors",
                }
            }
            (Path(tmp) / "model.safetensors.index.json").write_text(json.dumps(index))
            self.assertFalse(model_has_mtp_tensors(tmp))

    def test_strict_prefers_tensor_probe_over_name(self):
        from backend_service.inference._mtp import has_mtp_heads_strict

        with tempfile.TemporaryDirectory() as tmp:
            # Name says non-MTP but tensors say MTP — trust tensors.
            (Path(tmp) / "mtp.safetensors").write_bytes(b"")
            self.assertTrue(has_mtp_heads_strict("unknown/random-repo", tmp))

    def test_strict_falls_back_to_name_when_path_missing(self):
        from backend_service.inference._mtp import has_mtp_heads_strict

        self.assertTrue(has_mtp_heads_strict("Qwen/Qwen3.6-27B", None))
        self.assertFalse(has_mtp_heads_strict("unknown/random", None))


class GgufTargetDetectionTests(unittest.TestCase):
    def test_treats_huggingface_repo_id_as_non_local(self):
        self.assertFalse(_is_local_target("nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF"))

    def test_treats_absolute_and_relative_paths_as_local_candidates(self):
        self.assertTrue(_is_local_target("/tmp/model.gguf"))
        self.assertTrue(_is_local_target("./models/model.gguf"))

    def test_formats_startup_fallback_note_with_requested_strategy(self):
        self.assertEqual(
            _gguf_startup_fallback_note("RotorQuant"),
            "GGUF startup failed with RotorQuant cache, so ChaosEngineAI retried with the standard f16 KV cache.",
        )

    def test_hides_info_only_metal_startup_lines(self):
        logs = (
            "load_backend: loaded BLAS backend from /opt/homebrew/Cellar/ggml/0.9.11/libexec/libggml-blas.so\n"
            "ggml_metal_device_init: tensor API disabled for pre-M5 and pre-A19 devices\n"
            "ggml_metal_library_init: using embedded metal library"
        )
        self.assertEqual(
            _friendly_llama_error(logs),
            "llama.cpp exited during startup before reporting a specific error. "
            "The visible ggml/Metal lines are informational startup messages, not the cause. "
            "Retry with Native f16 or inspect the full server log for the real failure.",
        )

    def test_an_unknown_pre_tokenizer_says_to_update_llama_server(self):
        # B1424: Qwen 4 on a b13044 Homebrew llama-server stopped with this raw vocabulary log.
        logs = (
            "build: 13044 (1f8baae28) with Apple clang version 17.0.0 for arm64-apple-darwin25\n"
            "llama_model_load: error loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'"
        )
        message = _friendly_llama_error(logs)
        self.assertIn("('qwen4')", message)
        self.assertIn("build 13044", message)
        self.assertIn("brew upgrade llama.cpp", message)
        from backend_service.helpers.llama_cuda import LLAMA_CPP_TAG

        self.assertIn(LLAMA_CPP_TAG, message)
        self.assertNotIn("error loading model vocabulary", message)


class LlamaServerStatusTests(unittest.TestCase):
    """B1424: the status route says when the llama-server in use is older than the pinned llama.cpp tag."""

    def _status(self, build: str | None) -> dict:
        from backend_service.routes.setup import llama_server

        with mock.patch.object(llama_server, "_resolve_llama_server", return_value=Path("/x/llama-server")), \
                mock.patch.object(llama_server, "_version_string", return_value=(f"{build} (abc)", build)), \
                mock.patch.object(llama_server, "_supports_draft_mtp", return_value=True):
            return llama_server.llama_server_status()

    def test_an_older_build_is_outdated_with_a_message(self):
        from backend_service.helpers.llama_cuda import LLAMA_CPP_TAG

        pinned = int(LLAMA_CPP_TAG[1:])
        old = self._status(str(pinned - 505))
        self.assertTrue(old["outdated"])
        self.assertEqual(old["pinnedBuild"], pinned)
        self.assertIn(LLAMA_CPP_TAG, old["message"])
        same = self._status(str(pinned))
        self.assertFalse(same["outdated"])
        self.assertIsNone(same["message"])
        self.assertFalse(self._status(None)["outdated"])


class LlamaCppToolCallTests(unittest.TestCase):
    """llama-server parses tool calls itself and returns them structured with
    empty ``content``. The engine dropped them, so tool use on GGUF models
    returned an empty answer and never ran the tool."""

    def _engine(self) -> LlamaCppEngine:
        engine = LlamaCppEngine(LlamaCppCommandTests._capabilities(None))  # type: ignore[arg-type]
        engine.loaded_model = LoadedModelInfo(
            ref="LiquidAI/LFM3-1.7B-GGUF", name="LFM3", backend="llama.cpp", source="catalog",
            engine="llama.cpp", cacheStrategy="native", cacheBits=0, fp16Layers=0,
            fusedAttention=False, fitModelInMemory=True, contextTokens=4096, loadedAt="now",
        )
        engine.process = mock.Mock(poll=mock.Mock(return_value=None))
        engine.port = 1
        return engine

    def _generate(self, engine, response, **kwargs):
        sent = {}

        def fake_http(url, payload=None, timeout=None, headers=None):
            sent.update(payload or {})
            return response

        with mock.patch("backend_service.inference.llama_cpp_engine._http_json", side_effect=fake_http):
            result = engine.generate(system_prompt=None, max_tokens=64, temperature=0.1, **kwargs)
        return result, sent

    def test_structured_tool_calls_are_returned(self):
        response = {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
            {"id": "abc", "type": "function",
             "function": {"name": "calculator", "arguments": "{\"expression\":\"1234 * 5678\"}"}},
        ]}}]}
        result, _ = self._generate(self._engine(), response, prompt="compute", history=[], tools=[{"type": "function"}])
        self.assertEqual(result.tool_calls, [{
            "id": "abc", "type": "function",
            "function": {"name": "calculator", "arguments": "{\"expression\":\"1234 * 5678\"}"},
        }])

    def test_the_wait_covers_the_longest_reply_the_request_allows(self):
        """A non-streaming reply sends nothing until whole, so a fixed 120 s cut a long tool-loop reply off."""
        waits = []

        def fake_http(url, payload=None, timeout=None, headers=None):
            waits.append(timeout)
            return {"choices": [{"message": {"content": "ok"}}]}

        for max_tokens in (16, 2048, 1_000_000):
            engine = self._engine()
            with mock.patch("backend_service.inference.llama_cpp_engine._http_json", side_effect=fake_http):
                engine.generate(prompt="hi", history=[], system_prompt=None, max_tokens=max_tokens, temperature=0.1)
        self.assertEqual(waits, [120.0, 60.0 + 2048 * 0.5, 1800.0])

    def test_a_plain_reply_has_no_tool_calls(self):
        response = {"choices": [{"message": {"content": "Hello."}}]}
        result, _ = self._generate(self._engine(), response, prompt="hi", history=[])
        self.assertIsNone(result.tool_calls)
        self.assertEqual(result.text, "Hello.")

    def test_follow_up_keeps_the_call_and_result_structured(self):
        history = [
            {"role": "user", "text": "compute"},
            {"role": "assistant", "text": "", "tool_calls": [
                {"id": "abc", "type": "function", "function": {"name": "calculator", "arguments": "{}"}},
            ]},
            {"role": "tool", "text": "7006652", "tool_call_id": "abc", "name": "calculator"},
        ]
        response = {"choices": [{"message": {"content": "It is 7,006,652."}}]}
        _, sent = self._generate(self._engine(), response, prompt="", history=history)
        messages = sent["messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "tool"])  # no empty user turn
        self.assertEqual(messages[1]["tool_calls"][0]["id"], "abc")
        self.assertEqual(messages[2]["tool_call_id"], "abc")


class LlamaCppFallbackMetadataTests(unittest.TestCase):
    def _capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            pythonExecutable="/usr/bin/python3",
            mlxAvailable=False,
            mlxLmAvailable=False,
            mlxUsable=False,
            ggufAvailable=True,
            llamaServerPath="/usr/local/bin/llama-server",
        )

    def test_startup_fallback_falls_back_to_native_when_turbo_fails(self):
        """FU-030: fallback chain shrank from 3-level (requested → ChaosEngine
        → native) to 2-level (requested → native) after the ChaosEngine
        intermediate slot was removed."""
        engine = LlamaCppEngine(self._capabilities())

        fake_process = mock.Mock()
        fake_process.poll.return_value = None

        # 2 attempts: turboquant (fail on turbo binary) → native (succeed)
        with (
            mock.patch.object(engine, "_build_command", side_effect=[
                (["llama-server-turbo"], None, False, None),
                (["llama-server"], None, False, None),
            ]),
            mock.patch.object(engine, "_wait_for_server", side_effect=[
                RuntimeError("unknown architecture"),
                None,
            ]),
            mock.patch.object(engine, "_cleanup_process"),
            mock.patch("backend_service.inference.subprocess.Popen", return_value=fake_process),
        ):
            loaded = engine.load_model(
                model_ref="qwen",
                model_name="Qwen",
                canonical_repo=None,
                source="library",
                backend="llama.cpp",
                path=None,
                runtime_target="lmstudio-community/Qwen3.5-35B-A3B-GGUF",
                cache_strategy="turboquant",
                cache_bits=3,
                fp16_layers=4,
                fused_attention=False,
                fit_model_in_memory=True,
                context_tokens=8192,
            )

        self.assertEqual(loaded.cacheStrategy, "native")
        self.assertEqual(loaded.cacheBits, 0)
        self.assertEqual(loaded.fp16Layers, 0)

    def test_startup_legacy_rotorquant_id_coerces_to_turboquant(self):
        """FU-030: persisted ``rotorquant`` configs must run as ``turboquant``."""
        engine = LlamaCppEngine(self._capabilities())

        fake_process = mock.Mock()
        fake_process.poll.return_value = None

        with (
            mock.patch.object(engine, "_build_command", return_value=(["llama-server-turbo"], None, False, None)),
            mock.patch.object(engine, "_wait_for_server", return_value=None),
            mock.patch.object(engine, "_cleanup_process"),
            mock.patch("backend_service.inference.subprocess.Popen", return_value=fake_process),
        ):
            loaded = engine.load_model(
                model_ref="qwen",
                model_name="Qwen",
                canonical_repo=None,
                source="library",
                backend="llama.cpp",
                path=None,
                runtime_target="lmstudio-community/Qwen3.5-35B-A3B-GGUF",
                cache_strategy="rotorquant",
                cache_bits=3,
                fp16_layers=4,
                fused_attention=False,
                fit_model_in_memory=True,
                context_tokens=8192,
            )

        self.assertEqual(loaded.cacheStrategy, "turboquant")

    def test_loaded_model_reports_speculative_decoding_from_the_command(self):
        """Speed history skips speculative runs, so the flag must be accurate."""
        for command, expected in (
            (["llama-server", "--spec-type", "draft-dflash"], True),
            (["llama-server"], False),
        ):
            engine = LlamaCppEngine(self._capabilities())
            fake_process = mock.Mock()
            fake_process.poll.return_value = None
            with (
                mock.patch.object(engine, "_build_command", return_value=(command, None, False, None)),
                mock.patch.object(engine, "_wait_for_server", return_value=None),
                mock.patch.object(engine, "_cleanup_process"),
                mock.patch("backend_service.inference.subprocess.Popen", return_value=fake_process),
            ):
                loaded = engine.load_model(
                    model_ref="m", model_name="M", canonical_repo=None, source="library",
                    backend="llama.cpp", path=None, runtime_target="org/m-GGUF",
                    cache_strategy="native", cache_bits=0, fp16_layers=0, fused_attention=False,
                    fit_model_in_memory=True, context_tokens=4096, speculative_decoding=True,
                )
            self.assertEqual(loaded.speculativeDecoding, expected, command)

    def test_a_load_records_the_card_memory_its_server_took(self):
        """The drop in free VRAM across the start is what a later load can take back (the launch dialog's bar)."""
        engine = LlamaCppEngine(self._capabilities())
        fake_process = mock.Mock()
        fake_process.poll.return_value = None
        readings = [22.0, 16.5]
        with (
            mock.patch.object(engine, "_build_command", return_value=(["llama-server"], None, False, None)),
            mock.patch.object(engine, "_wait_for_server", return_value=None),
            mock.patch.object(engine, "_cleanup_process"),
            mock.patch("backend_service.inference.subprocess.Popen", return_value=fake_process),
            mock.patch(
                "backend_service.helpers.memory_gate.cuda_free_vram_gb",
                side_effect=lambda **_kw: readings.pop(0) if readings else None,
            ),
        ):
            engine.load_model(
                model_ref="m", model_name="M", canonical_repo=None, source="library",
                backend="llama.cpp", path=None, runtime_target="org/m-GGUF",
                cache_strategy="native", cache_bits=0, fp16_layers=0, fused_attention=False,
                fit_model_in_memory=True, context_tokens=4096,
            )
            self.assertEqual(engine.card_bytes, int(5.5 * 1024 ** 3))
            engine.unload_model()
        self.assertEqual(engine.card_bytes, 0)

    def test_successful_gguf_load_reports_fp16_layers_as_ignored(self):
        engine = LlamaCppEngine(self._capabilities())

        fake_process = mock.Mock()
        fake_process.poll.return_value = None

        with (
            mock.patch.object(engine, "_build_command", return_value=(["llama-server-turbo"], None, False, None)),
            mock.patch.object(engine, "_wait_for_server", return_value=None),
            mock.patch.object(engine, "_cleanup_process"),
            mock.patch("backend_service.inference.subprocess.Popen", return_value=fake_process),
        ):
            loaded = engine.load_model(
                model_ref="qwen",
                model_name="Qwen",
                canonical_repo=None,
                source="library",
                backend="llama.cpp",
                path=None,
                runtime_target="lmstudio-community/Qwen3.5-35B-A3B-GGUF",
                cache_strategy="turboquant",
                cache_bits=3,
                fp16_layers=4,
                fused_attention=False,
                fit_model_in_memory=True,
                context_tokens=8192,
            )

        self.assertEqual(loaded.cacheStrategy, "turboquant")
        self.assertEqual(loaded.cacheBits, 3)
        self.assertEqual(loaded.fp16Layers, 0)
        self.assertIn("TurboQ 3-bit 0+0 cache", loaded.runtimeNote)
        self.assertIn("ignores the FP16 layers setting", loaded.runtimeNote)


class ChatSystemPromptTests(unittest.TestCase):
    def test_user_system_prompt_passed_through(self):
        prompt = _compose_chat_system_prompt("Answer in one sentence.", "off")
        self.assertEqual(prompt, "Answer in one sentence.")

    def test_no_thinking_policy_injected(self):
        prompt = _compose_chat_system_prompt("Answer in one sentence.", "auto")
        self.assertEqual(prompt, "Answer in one sentence.")
        self.assertNotIn("Thinking mode", prompt)

    def test_empty_system_prompt(self):
        self.assertEqual(_compose_chat_system_prompt(None), "")
        self.assertEqual(_compose_chat_system_prompt(""), "")


class DummyEngine:
    engine_name = "dummy"
    engine_label = "Dummy runtime"

    _next_pid = 1000

    def __init__(self, label: str) -> None:
        self.label = label
        self.load_requests: list[dict[str, object]] = []
        self.unload_calls = 0
        self.pid = DummyEngine._next_pid
        DummyEngine._next_pid += 1

    def load_model(self, **kwargs: object) -> LoadedModelInfo:
        self.load_requests.append(dict(kwargs))
        return LoadedModelInfo(
            ref=str(kwargs["model_ref"]),
            name=str(kwargs["model_name"]),
            backend=str(kwargs["backend"]),
            source=str(kwargs["source"]),
            engine=self.engine_name,
            cacheStrategy=str(kwargs["cache_strategy"]),
            cacheBits=int(kwargs["cache_bits"]),
            fp16Layers=int(kwargs["fp16_layers"]),
            fusedAttention=bool(kwargs["fused_attention"]),
            fitModelInMemory=bool(kwargs["fit_model_in_memory"]),
            contextTokens=int(kwargs["context_tokens"]),
            loadedAt="now",
            path=kwargs.get("path") if isinstance(kwargs.get("path"), str) else None,
            runtimeTarget=kwargs.get("runtime_target") if isinstance(kwargs.get("runtime_target"), str) else None,
            runtimeNote=self.label,
        )

    def unload_model(self) -> None:
        self.unload_calls += 1

    def process_pid(self) -> int | None:
        return self.pid


class RuntimeControllerWarmPoolTests(unittest.TestCase):
    def _capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            pythonExecutable="/usr/bin/python3",
            mlxAvailable=False,
            mlxLmAvailable=False,
            mlxUsable=False,
            ggufAvailable=False,
        )

    def _controller(self) -> RuntimeController:
        with mock.patch("backend_service.inference.get_backend_capabilities", return_value=self._capabilities()):
            return RuntimeController()

    def _load(
        self,
        controller: RuntimeController,
        model_ref: str,
        *,
        context_tokens: int,
        keep_warm_previous: bool = True,
    ) -> LoadedModelInfo:
        return controller.load_model(
            model_ref=model_ref,
            model_name=model_ref,
            source="catalog",
            backend="mlx",
            path=None,
            runtime_target=model_ref,
            cache_strategy="native",
            cache_bits=0,
            fp16_layers=0,
            fused_attention=False,
            fit_model_in_memory=True,
            context_tokens=context_tokens,
            keep_warm_previous=keep_warm_previous,
        )

    def test_same_profile_reuses_warm_model(self):
        controller = self._controller()
        engine_a = DummyEngine("A-8k")
        engine_b = DummyEngine("B-8k")
        controller._select_engine = mock.Mock(side_effect=[engine_a, engine_b])

        self._load(controller, "model-a", context_tokens=8192)
        self._load(controller, "model-b", context_tokens=8192)
        loaded = self._load(controller, "model-a", context_tokens=8192)

        self.assertEqual(controller._select_engine.call_count, 2)
        self.assertIs(controller.engine, engine_a)
        self.assertEqual(loaded.contextTokens, 8192)
        self.assertEqual(engine_a.unload_calls, 0)

    def test_a_warm_model_whose_engine_ended_is_loaded_anew(self):
        """Before, the load handed back the dead engine and answered well, and the next status showed nothing loaded."""
        for ended_while in ("active", "parked"):
            with self.subTest(ended_while):
                controller = self._controller()
                controller.events = mock.Mock()
                dead, other, fresh = DummyEngine("A"), DummyEngine("B"), DummyEngine("A again")
                controller._select_engine = mock.Mock(side_effect=[dead, other, fresh])
                ended = {"active": False, "parked": False}
                dead.process = mock.Mock(poll=lambda: -9 if any(ended.values()) else None)

                self._load(controller, "model-a", context_tokens=8192)
                ended["active"] = ended_while == "active"
                self._load(controller, "model-b", context_tokens=8192)
                ended["parked"] = True
                loaded = self._load(controller, "model-a", context_tokens=8192)

                self.assertEqual((loaded.ref, loaded.runtimeNote), ("model-a", "A again"))
                self.assertIs(controller.engine, fresh)
                self.assertEqual(controller.status()["loadedModel"]["ref"], "model-a")
                self.assertEqual((dead.unload_calls, other.unload_calls), (1, 0))
                self.assertEqual([engine for engine, _info in controller._warm_pool.values()], [other])
                self.assertIn(mock.call("unloaded", message=mock.ANY, data={"reason": "error"}, **model_fields(loaded)),
                              controller.events.emit.call_args_list)

    def test_a_dropped_strategy_id_loads_and_reports_as_turboquant(self):
        controller = self._controller()
        controller._select_engine = mock.Mock(return_value=DummyEngine("A"))
        for legacy in ("chaosengine", "rotorquant"):
            loaded = controller.load_model(
                model_ref="model-a", model_name="model-a", source="catalog", backend="mlx", path=None,
                runtime_target="model-a", cache_strategy=legacy, cache_bits=3, fp16_layers=0, fused_attention=False,
                fit_model_in_memory=True, context_tokens=8192, keep_warm_previous=False,
            )
            self.assertEqual(loaded.cacheStrategy, "turboquant", legacy)

    def test_profile_change_does_not_reuse_stale_warm_model(self):
        controller = self._controller()
        engine_a_8k = DummyEngine("A-8k")
        engine_b = DummyEngine("B-8k")
        engine_a_1m = DummyEngine("A-1m")
        controller._select_engine = mock.Mock(side_effect=[engine_a_8k, engine_b, engine_a_1m])

        self._load(controller, "model-a", context_tokens=8192)
        self._load(controller, "model-b", context_tokens=8192)
        loaded = self._load(controller, "model-a", context_tokens=1_000_000)

        self.assertEqual(controller._select_engine.call_count, 3)
        self.assertIs(controller.engine, engine_a_1m)
        self.assertEqual(loaded.contextTokens, 1_000_000)
        self.assertEqual(len(engine_a_8k.load_requests), 1)
        self.assertEqual(len(engine_a_1m.load_requests), 1)

    def test_profile_change_unloads_same_model_instead_of_parking_duplicate(self):
        controller = self._controller()
        engine_a_8k = DummyEngine("A-8k")
        engine_a_1m = DummyEngine("A-1m")
        controller._select_engine = mock.Mock(side_effect=[engine_a_8k, engine_a_1m])

        self._load(controller, "model-a", context_tokens=8192)
        loaded = self._load(controller, "model-a", context_tokens=1_000_000)

        self.assertEqual(controller._select_engine.call_count, 2)
        self.assertIs(controller.engine, engine_a_1m)
        self.assertEqual(loaded.contextTokens, 1_000_000)
        self.assertEqual(engine_a_8k.unload_calls, 1)
        self.assertEqual(controller.warm_models(), [{**loaded.to_dict(), "warm": True, "active": True}])

    def test_warm_pool_hit_does_not_grow_beyond_capacity(self):
        controller = self._controller()
        engine_a = DummyEngine("A")
        engine_b = DummyEngine("B")
        engine_c = DummyEngine("C")
        controller._select_engine = mock.Mock(side_effect=[engine_a, engine_b, engine_c])

        self._load(controller, "model-a", context_tokens=8192)
        self._load(controller, "model-b", context_tokens=8192)
        self._load(controller, "model-c", context_tokens=8192)
        self._load(controller, "model-b", context_tokens=8192)

        self.assertLessEqual(len(controller._warm_pool), controller.MAX_WARM_MODELS)

    def test_exclusive_load_unloads_previous_model_instead_of_parking_it(self):
        controller = self._controller()
        engine_a = DummyEngine("A")
        engine_b = DummyEngine("B")
        controller._select_engine = mock.Mock(side_effect=[engine_a, engine_b])

        self._load(controller, "model-a", context_tokens=8192)
        loaded = self._load(
            controller,
            "model-b",
            context_tokens=8192,
            keep_warm_previous=False,
        )

        self.assertIs(controller.engine, engine_b)
        self.assertEqual(loaded.ref, "model-b")
        self.assertEqual(engine_a.unload_calls, 1)
        self.assertEqual(controller._warm_pool, {})

    def test_large_incoming_load_unloads_previous_model_instead_of_parking_it(self):
        controller = self._controller()
        engine_a = DummyEngine("A")
        engine_b = DummyEngine("B")
        controller._select_engine = mock.Mock(side_effect=[engine_a, engine_b])

        self._load(controller, "model-a", context_tokens=8192)
        with (
            mock.patch.object(RuntimeController, "_target_resident_bytes", return_value=20),
            mock.patch.object(controller, "_memory_budget_bytes", return_value=10),
        ):
            loaded = self._load(controller, "model-b", context_tokens=8192)

        self.assertIs(controller.engine, engine_b)
        self.assertEqual(loaded.ref, "model-b")
        self.assertEqual(engine_a.unload_calls, 1)
        self.assertEqual(controller._warm_pool, {})

    def test_loaded_models_are_not_counted_twice_against_free_memory(self):
        # 20 GB free after headroom, a 10 GB incoming model, a 25 GB model
        # being parked. The old check compared the parked model (25) with free
        # memory (20), which already excludes it, and unloaded it.
        controller = self._controller()
        engine_a = DummyEngine("A")
        engine_b = DummyEngine("B")
        controller._select_engine = mock.Mock(side_effect=[engine_a, engine_b])
        self._load(controller, "model-a", context_tokens=8192)
        with (
            mock.patch.object(RuntimeController, "_target_resident_bytes", return_value=10),
            mock.patch.object(RuntimeController, "_model_resident_bytes", return_value=25),
            mock.patch.object(controller, "_memory_budget_bytes", return_value=20),
        ):
            self._load(controller, "model-b", context_tokens=8192)
        self.assertEqual(engine_a.unload_calls, 0)
        self.assertEqual(len(controller._warm_pool), 1)

    def test_evicting_a_warm_model_counts_the_memory_it_frees(self):
        controller = self._controller()
        controller.MAX_WARM_MODELS = 3
        engines = [DummyEngine(name) for name in ("A", "B", "C")]
        controller._select_engine = mock.Mock(side_effect=engines)
        self._load(controller, "model-a", context_tokens=8192)
        self._load(controller, "model-b", context_tokens=8192)
        # A is warm, B active. C needs 20; 12 free; evicting A frees 10 -> 22: keep B.
        with (
            mock.patch.object(RuntimeController, "_target_resident_bytes", return_value=20),
            mock.patch.object(RuntimeController, "_model_resident_bytes", return_value=10),
            mock.patch.object(controller, "_memory_budget_bytes", return_value=12),
        ):
            self._load(controller, "model-c", context_tokens=8192)
        self.assertEqual(engines[0].unload_calls, 1)
        self.assertEqual(engines[1].unload_calls, 0)
        self.assertEqual(len(controller._warm_pool), 1)

    def test_reclaimable_card_memory_counts_the_active_and_warm_servers(self):
        controller = self._controller()
        controller.MAX_WARM_MODELS = 3
        engines = [DummyEngine(name) for name in ("A", "B")]
        controller._select_engine = mock.Mock(side_effect=engines)
        self._load(controller, "model-a", context_tokens=8192)
        self._load(controller, "model-b", context_tokens=8192)
        self.assertEqual(len(controller._warm_pool), 1)
        self.assertEqual(controller.reclaimable_card_bytes(), 0)
        engines[0].card_bytes, engines[1].card_bytes = 3 * 1024 ** 3, 5 * 1024 ** 3
        self.assertEqual(controller.reclaimable_card_bytes(), 8 * 1024 ** 3)

    def test_reclaimable_ram_counts_only_the_resident_set_of_a_server_on_the_card(self):
        controller = self._controller()
        controller.MAX_WARM_MODELS = 3
        engines = [DummyEngine(name) for name in ("A", "B")]
        controller._select_engine = mock.Mock(side_effect=engines)
        self._load(controller, "model-a", context_tokens=8192)
        self._load(controller, "model-b", context_tokens=8192)
        gib = 1024 ** 3
        rss = {id(engines[0]): 0, id(engines[1]): 2 * gib}
        with mock.patch.object(controller, "_engine_resident_bytes", side_effect=lambda engine: rss[id(engine)]),                 mock.patch.object(controller, "_model_resident_bytes", return_value=20 * gib),                 mock.patch.object(controller, "_in_use_bytes", return_value=60 * gib):
            # A has no process to read: its 20 GB file counts; B's measured 2 GB is what unloading it gives back.
            self.assertEqual(controller.reclaimable_ram_bytes(), 22 * gib)
            # Model B's server measured 18 GB on the card: its weights live there, so only its 2 GB resident set.
            engines[1].card_bytes = 18 * gib
            self.assertEqual(controller.reclaimable_ram_bytes(), 22 * gib)
            # A server on the card with nothing measured in RAM gives none back, not its file size.
            engines[0].card_bytes = 18 * gib
            self.assertEqual(controller.reclaimable_ram_bytes(), 2 * gib)

    def test_parking_over_a_warm_entry_with_the_same_key_unloads_that_entry(self):
        # B0066: a warm engine under the active model's key was overwritten when the active one was parked, which
        # left its server running, neither loaded nor warm (a 15 GB TensorFold server after the cache matrix).
        controller = self._controller()
        first, displaced, second = DummyEngine("A"), DummyEngine("W"), DummyEngine("B")
        controller._select_engine = mock.Mock(side_effect=[first, second])
        self._load(controller, "model-a", context_tokens=8192)
        key = controller._warm_pool_key_for_loaded(controller.loaded_model)
        controller._warm_pool[key] = (displaced, controller.loaded_model)
        self._load(controller, "model-b", context_tokens=8192)
        self.assertEqual(displaced.unload_calls, 1)
        self.assertEqual(first.unload_calls, 0)
        self.assertIs(controller._warm_pool[key][0], first)

    def test_an_engine_in_both_the_active_slot_and_the_warm_pool_counts_once(self):
        # B0229: a 15 GB chat model read as "about 30 GB" in the Video Studio heads-up.
        controller = self._controller()
        engine = DummyEngine("A")
        controller._select_engine = mock.Mock(return_value=engine)
        self._load(controller, "model-a", context_tokens=8192)
        controller._warm_pool["same"] = (controller.engine, controller.loaded_model)
        gib = 1024 ** 3
        with mock.patch.object(controller, "_engine_resident_bytes", return_value=15 * gib), \
                mock.patch.object(controller, "_in_use_bytes", return_value=60 * gib):
            self.assertEqual(controller.reclaimable_model_bytes(), 15 * gib)
            self.assertEqual(controller.reclaimable_ram_bytes(), 15 * gib)
            self.assertEqual(len(controller._resident_pairs()), 1)

    def test_reclaimable_memory_is_what_unloading_returns_never_more_than_in_use(self):
        # B-1: Qwen4 (33.6 GB GGUF) on llama.cpp on a 64 GB Mac held 21.8 GB resident; crediting the file size on top
        # of the free figure read 70.1 GB available. The measured set counts, and never more than memory in use.
        controller = self._controller()
        engine = DummyEngine("A")
        controller._select_engine = mock.Mock(return_value=engine)
        self._load(controller, "model-a", context_tokens=8192)
        gib = 1024 ** 3
        with mock.patch.object(controller, "_engine_resident_bytes", return_value=int(21.8 * gib)), \
                mock.patch.object(controller, "_model_resident_bytes", return_value=int(33.6 * gib)), \
                mock.patch.object(controller, "_in_use_bytes", return_value=int(27.5 * gib)):
            self.assertEqual(controller.reclaimable_model_bytes(), int(21.8 * gib))
            self.assertEqual(controller.reclaimable_ram_bytes(), int(21.8 * gib))
        with mock.patch.object(controller, "_engine_resident_bytes", return_value=0), \
                mock.patch.object(controller, "_model_resident_bytes", return_value=int(33.6 * gib)), \
                mock.patch.object(controller, "_in_use_bytes", return_value=int(27.5 * gib)):
            # No process to read: the file size, capped at what is in use.
            self.assertEqual(controller.reclaimable_model_bytes(), int(27.5 * gib))

    def test_engine_memory_sums_the_server_and_its_children_by_footprint_or_resident_set(self):
        # Splash: the server (0.3 GB) starts the engine, whose weights sit in Metal buffers (24 GB footprint, 1.6 GB RSS).
        from types import SimpleNamespace

        gib = 1024 ** 3

        resident = {1: int(0.3 * gib), 2: int(1.6 * gib)}
        footprints = {1: int(0.4 * gib), 2: 24 * gib}
        engine = SimpleNamespace(process_pid=lambda: 1)
        with mock.patch("psutil.Process", lambda pid: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=resident[pid]))), \
                mock.patch("backend_service.helpers.memory_gate.child_pids", {1: [2]}.get), \
                mock.patch("backend_service.helpers.memory_gate.process_footprint_bytes", side_effect=footprints.get):
            self.assertEqual(RuntimeController._engine_resident_bytes(engine), int(0.4 * gib) + 24 * gib)

    @staticmethod
    def _gpu_engine(label: str) -> DummyEngine:
        engine = DummyEngine(label)
        engine.uses_dedicated_vram = True
        return engine

    def _discrete_cuda(self, discrete: bool = True):
        return mock.patch("backend_service.inference.llama_cpp_engine._discrete_cuda_host", return_value=discrete)

    def test_discrete_cuda_unloads_the_gpu_model_instead_of_parking_it(self):
        controller = self._controller()
        engine_a, engine_b = self._gpu_engine("A"), self._gpu_engine("B")
        controller._select_engine = mock.Mock(side_effect=[engine_a, engine_b])
        with self._discrete_cuda():
            self._load(controller, "model-a", context_tokens=8192)
            self._load(controller, "model-b", context_tokens=8192)
        self.assertIs(controller.engine, engine_b)
        self.assertEqual(engine_a.unload_calls, 1)
        self.assertEqual(controller._warm_pool, {})

    def test_unified_memory_still_parks_the_gpu_model(self):
        controller = self._controller()
        engine_a, engine_b = self._gpu_engine("A"), self._gpu_engine("B")
        controller._select_engine = mock.Mock(side_effect=[engine_a, engine_b])
        with self._discrete_cuda(False):
            self._load(controller, "model-a", context_tokens=8192)
            self._load(controller, "model-b", context_tokens=8192)
        self.assertEqual(engine_a.unload_calls, 0)
        self.assertEqual(len(controller._warm_pool), 1)

    def test_discrete_cuda_evicts_warm_gpu_models_before_a_gpu_load(self):
        controller = self._controller()
        engine_a, engine_r, engine_b = self._gpu_engine("A"), DummyEngine("R"), self._gpu_engine("B")
        controller._select_engine = mock.Mock(side_effect=[engine_a, engine_r, engine_b])
        with self._discrete_cuda():
            self._load(controller, "model-a", context_tokens=8192)
            self._load(controller, "model-r", context_tokens=8192)  # needs no VRAM: A stays warm
            self.assertEqual(engine_a.unload_calls, 0)
            self._load(controller, "model-b", context_tokens=8192)
        self.assertEqual(engine_a.unload_calls, 1)
        self.assertEqual(engine_r.unload_calls, 0)
        self.assertEqual([info.ref for _engine, info in controller._warm_pool.values()], ["model-r"])

    def test_discrete_cuda_swap_back_to_a_warm_gpu_model_still_skips_the_reload(self):
        controller = self._controller()
        engine_a, engine_r = self._gpu_engine("A"), DummyEngine("R")
        controller._select_engine = mock.Mock(side_effect=[engine_a, engine_r])
        with self._discrete_cuda():
            self._load(controller, "model-a", context_tokens=8192)
            self._load(controller, "model-r", context_tokens=8192)
            self._load(controller, "model-a", context_tokens=8192)
        self.assertIs(controller.engine, engine_a)
        self.assertEqual(controller._select_engine.call_count, 2)
        self.assertEqual(len(engine_a.load_requests), 1)
        self.assertEqual(engine_a.unload_calls, 0)
        self.assertEqual([info.ref for _engine, info in controller._warm_pool.values()], ["model-r"])

    def test_clear_warm_pool_unloads_every_parked_engine(self):
        controller = self._controller()
        engine_a = DummyEngine("A")
        engine_b = DummyEngine("B")
        controller._select_engine = mock.Mock(side_effect=[engine_a, engine_b])

        self._load(controller, "model-a", context_tokens=8192)
        self._load(controller, "model-b", context_tokens=8192)
        cleared = controller.clear_warm_pool()

        self.assertEqual(cleared, 1)
        self.assertEqual(engine_a.unload_calls, 1)
        self.assertEqual(controller._warm_pool, {})


class RuntimeControllerOrphanWorkerTests(unittest.TestCase):
    def _capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            pythonExecutable="/usr/bin/python3",
            mlxAvailable=False,
            mlxLmAvailable=False,
            mlxUsable=False,
            ggufAvailable=False,
        )

    def _controller(self) -> RuntimeController:
        with mock.patch("backend_service.inference.get_backend_capabilities", return_value=self._capabilities()):
            return RuntimeController()

    def test_status_reports_recent_pruned_orphaned_workers(self):
        controller = self._controller()
        controller._tracked_process_pids = mock.Mock(return_value={101})

        # `create_time` needs to be older than the detection grace window,
        # otherwise orphans are deliberately skipped. Use an epoch value so
        # now - create_time is huge and positive.
        tracked = mock.Mock()
        tracked.pid = 101
        tracked.cmdline.return_value = ["python", "-m", "backend_service.mlx_worker", "serve"]
        tracked.name.return_value = "python"
        tracked.create_time.return_value = 0.0

        orphan = mock.Mock()
        orphan.pid = 202
        orphan.cmdline.return_value = ["python", "-m", "backend_service.mlx_worker", "serve"]
        orphan.name.return_value = "python"
        orphan.create_time.return_value = 0.0

        with mock.patch("backend_service.helpers.memory_gate.direct_child_pids", return_value=[101, 202]), \
                mock.patch("psutil.Process", side_effect={101: tracked, 202: orphan}.get):
            status = controller.status()

        tracked.terminate.assert_not_called()
        orphan.terminate.assert_called_once()
        self.assertEqual(status["recentOrphanedWorkers"][0]["pid"], 202)
        self.assertEqual(status["recentOrphanedWorkers"][0]["kind"], "mlx_worker")


class TurboBinaryRoutingTests(unittest.TestCase):
    """Tests for multi-binary (standard vs turbo) llama-server selection."""

    def _capabilities(self, *, turbo_path: str | None = None) -> BackendCapabilities:
        return BackendCapabilities(
            pythonExecutable="/usr/bin/python3",
            mlxAvailable=False,
            mlxLmAvailable=False,
            mlxUsable=False,
            ggufAvailable=True,
            llamaServerPath="/usr/local/bin/llama-server",
            llamaServerTurboPath=turbo_path,
        )

    def test_native_strategy_uses_standard_binary(self):
        engine = LlamaCppEngine(self._capabilities(turbo_path="/usr/local/bin/llama-server-turbo"))

        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", return_value=False),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_cache_types", return_value=frozenset({"f16", "q8_0", "q4_0"})),
        ):
            command, _, _, _mmproj = engine._build_command(
                path="/tmp/model.gguf",
                runtime_target=None,
                cache_strategy="native",
                cache_bits=0,
                context_tokens=8192,
                fit_enabled=True,
                is_fallback=False,
            )
        self.assertEqual(command[0], "/usr/local/bin/llama-server")

    def test_turboquant_uses_turbo_binary_when_available(self):
        engine = LlamaCppEngine(self._capabilities(turbo_path="/usr/local/bin/llama-server-turbo"))

        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", return_value=False),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_cache_types", return_value=frozenset({"f16", "q8_0", "turbo2", "turbo3", "turbo4"})),
        ):
            command, _, _, _mmproj = engine._build_command(
                path="/tmp/model.gguf",
                runtime_target=None,
                cache_strategy="turboquant",
                cache_bits=3,
                context_tokens=8192,
                fit_enabled=True,
                is_fallback=False,
            )
        self.assertEqual(command[0], "/usr/local/bin/llama-server-turbo")
        self.assertIn("turbo3", command)

    def test_turboquant_falls_back_to_f16_without_turbo_binary(self):
        engine = LlamaCppEngine(self._capabilities(turbo_path=None))

        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", return_value=False),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_cache_types", return_value=frozenset({"f16", "q8_0", "q4_0"})),
        ):
            command, runtime_note, _, _mmproj = engine._build_command(
                path="/tmp/model.gguf",
                runtime_target=None,
                cache_strategy="turboquant",
                cache_bits=3,
                context_tokens=8192,
                fit_enabled=True,
                is_fallback=False,
            )
        # Should fall back to standard binary with f16 cache
        self.assertEqual(command[0], "/usr/local/bin/llama-server")
        self.assertIn("f16", command)
        self.assertNotIn("turbo3", command)
        self.assertIn("llama-server-turbo", runtime_note)

    def test_turbo_only_binary_serves_all_strategies(self):
        """When only llama-server-turbo exists (no standard binary), it should
        serve as the binary for all strategies since it's a superset."""
        caps = BackendCapabilities(
            pythonExecutable="/usr/bin/python3",
            mlxAvailable=False,
            mlxLmAvailable=False,
            mlxUsable=False,
            ggufAvailable=True,
            llamaServerPath=None,
            llamaServerTurboPath="/usr/local/bin/llama-server-turbo",
        )
        engine = LlamaCppEngine(caps)

        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", return_value=False),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_cache_types", return_value=frozenset({"f16", "q8_0", "q4_0"})),
        ):
            command, _, _, _mmproj = engine._build_command(
                path="/tmp/model.gguf",
                runtime_target=None,
                cache_strategy="native",
                cache_bits=0,
                context_tokens=8192,
                fit_enabled=True,
                is_fallback=False,
            )
        self.assertEqual(command[0], "/usr/local/bin/llama-server-turbo")


class CacheTypeValidationTests(unittest.TestCase):
    """Tests for pre-validation of cache types against binary capabilities."""

    def test_llama_server_cache_types_parses_help_text(self):
        from backend_service.inference import _llama_server_cache_types, _CACHE_TYPE_CACHE

        help_text = (
            "-ctk,  --cache-type-k type\n"
            "                        allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1\n"
        )
        _CACHE_TYPE_CACHE.pop("/test/binary", None)

        with mock.patch("backend_service.inference.llama_cpp_engine._llama_server_help_text", return_value=help_text):
            types = _llama_server_cache_types("/test/binary")

        self.assertIn("q8_0", types)
        self.assertIn("q4_0", types)
        self.assertNotIn("iso3", types)
        _CACHE_TYPE_CACHE.pop("/test/binary", None)

    def test_cache_types_returns_standard_set_for_missing_binary(self):
        from backend_service.inference import _llama_server_cache_types, _STANDARD_CACHE_TYPES

        types = _llama_server_cache_types(None)
        self.assertEqual(types, _STANDARD_CACHE_TYPES)

    def test_cache_types_parses_turbo_help_text_multiline(self):
        """The turbo binary wraps allowed values across multiple lines."""
        from backend_service.inference import _llama_server_cache_types, _CACHE_TYPE_CACHE

        # Realistic multi-line output from llama-server-turbo --help
        turbo_help = (
            "-ctk,  --cache-type-k type              kv cache data type for k\n"
            "                                        allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1,\n"
            "                                        turbo2, turbo3, turbo4\n"
            "                                        (default: f16)\n"
        )
        _CACHE_TYPE_CACHE.pop("/test/turbo", None)

        with mock.patch("backend_service.inference.llama_cpp_engine._llama_server_help_text", return_value=turbo_help):
            types = _llama_server_cache_types("/test/turbo")

        self.assertIn("turbo3", types)
        self.assertIn("turbo4", types)
        self.assertIn("q8_0", types)  # still includes standard types
        _CACHE_TYPE_CACHE.pop("/test/turbo", None)

    def test_help_that_timed_out_is_not_cached(self):
        """A cold first --help that times out must not pin the standard set for good."""
        import subprocess as _sp
        from backend_service.inference import _llama_server_cache_types, _CACHE_TYPE_CACHE
        from backend_service.inference.llama_cpp_engine import _LLAMA_HELP_CACHE

        turbo_help = (
            "-ctk,  --cache-type-k type              kv cache data type for k\n"
            "                                        allowed values: f16, q8_0, turbo2, turbo3, turbo4\n"
        )
        ok = mock.Mock(stdout=turbo_help, stderr="")
        for key in ("/test/cold-turbo",):
            _CACHE_TYPE_CACHE.pop(key, None)
            _LLAMA_HELP_CACHE.pop(key, None)
        with mock.patch(
            "backend_service.inference.llama_cpp_engine.subprocess.run",
            side_effect=[_sp.TimeoutExpired("x", 8.0), ok],
        ):
            self.assertNotIn("turbo3", _llama_server_cache_types("/test/cold-turbo"))
            self.assertIn("turbo3", _llama_server_cache_types("/test/cold-turbo"))
        _CACHE_TYPE_CACHE.pop("/test/cold-turbo", None)
        _LLAMA_HELP_CACHE.pop("/test/cold-turbo", None)

    def test_build_command_prevalidation_catches_unsupported_type(self):
        """When cache type is unsupported by the binary, _build_command should
        fall back to f16 and set an informative runtime note."""
        caps = BackendCapabilities(
            pythonExecutable="/usr/bin/python3",
            mlxAvailable=False, mlxLmAvailable=False, mlxUsable=False,
            ggufAvailable=True,
            llamaServerPath="/usr/local/bin/llama-server",
            llamaServerTurboPath=None,
        )
        engine = LlamaCppEngine(caps)

        # Standard binary doesn't know about turbo3
        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", return_value=False),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_cache_types",
                       return_value=frozenset({"f16", "q8_0", "q4_0"})),
        ):
            command, note, _, _mmproj = engine._build_command(
                path="/tmp/model.gguf", runtime_target=None,
                cache_strategy="turboquant", cache_bits=3,
                context_tokens=8192, fit_enabled=True, is_fallback=False,
            )

        self.assertIn("f16", command)
        self.assertNotIn("turbo3", command)
        self.assertIn("llama-server-turbo", note)


if __name__ == "__main__":
    unittest.main()


class LlamaStreamReasoningTests(unittest.TestCase):
    """llama-server's parsed reasoning channel reaches the chat stream."""

    def _stream(self, deltas):
        engine = LlamaCppEngine(BackendCapabilities(
            pythonExecutable="python", mlxAvailable=False, mlxLmAvailable=False, mlxUsable=False,
            ggufAvailable=True, llamaServerPath="/bin/llama-server",
        ))
        engine.port = 1
        engine.process = mock.Mock(poll=mock.Mock(return_value=None))
        engine.loaded_model = LoadedModelInfo(
            ref="org/model", name="m", backend="llama.cpp", source="library", engine="llama.cpp",
            cacheStrategy="native", cacheBits=0, fp16Layers=0, fusedAttention=False,
            fitModelInMemory=True, contextTokens=4096, loadedAt="now",
        )
        lines = [f"data: {json.dumps({'choices': [{'delta': d}]})}\n".encode() for d in deltas]
        lines.append(b"data: [DONE]\n")
        response = mock.MagicMock()
        response.__iter__.return_value = iter(lines)
        with mock.patch("urllib.request.urlopen", return_value=response):
            return list(engine.stream_generate(
                prompt="hi", history=[], system_prompt=None, max_tokens=50, temperature=0.2,
            ))

    def test_reasoning_content_streams_then_closes_before_the_answer(self):
        chunks = self._stream([
            {"reasoning_content": "Plan the "}, {"reasoning_content": "greeting."},
            {"content": "Hello"}, {"content": " there."},
        ])
        self.assertEqual("".join(c.reasoning or "" for c in chunks), "Plan the greeting.")
        self.assertEqual("".join(c.text or "" for c in chunks), "Hello there.")
        done_at = next(i for i, c in enumerate(chunks) if c.reasoning_done)
        first_text = next(i for i, c in enumerate(chunks) if c.text)
        self.assertLess(done_at, first_text)
        # Two reasoning deltas plus the text pieces the filter emitted.
        self.assertGreaterEqual(chunks[-1].completion_tokens, 3)

    def test_reasoning_only_reply_still_counts_and_closes(self):
        chunks = self._stream([{"reasoning_content": "thinking"}, {"reasoning_content": " more"}])
        self.assertTrue(any(c.reasoning_done for c in chunks))
        self.assertEqual(chunks[-1].completion_tokens, 2)


class ModelWeightsBytesTests(unittest.TestCase):
    """A multi-quant GGUF folder counts as the one file that loads (warm pool, image/video gates)."""

    def test_gguf_folder_counts_the_loaded_quant_only(self) -> None:
        import tempfile
        from pathlib import Path

        from backend_service.inference.controller import _model_weights_bytes

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "models--acme--Model-GGUF" / "snapshots" / "abc"
            folder.mkdir(parents=True)
            (folder / "Model-BF16.gguf").write_bytes(b"x" * 480)
            (folder / "Model-Q4_K_M.gguf").write_bytes(b"x" * 150)
            self.assertEqual(_model_weights_bytes(str(folder)), 480)  # no catalog pin: the largest loads

    def test_a_folder_with_safetensors_is_sized_whole(self) -> None:
        import tempfile
        from pathlib import Path

        from backend_service.inference.controller import _model_weights_bytes

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "model"
            folder.mkdir()
            (folder / "model.safetensors").write_bytes(b"x" * 300)
            (folder / "extra.gguf").write_bytes(b"x" * 100)
            self.assertEqual(_model_weights_bytes(str(folder)), 400)


class MtpProbeOnHubFolderTests(unittest.TestCase):
    """The probe must see through a Hugging Face cache folder, not fall back to a name match."""

    def test_repo_folder_resolves_to_its_snapshot(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        from backend_service.inference._mtp import has_mtp_heads_strict, model_has_mtp_tensors

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "models--mlx-community--Qwen3-4B-bf16"
            snap = repo / "snapshots" / "abc"
            snap.mkdir(parents=True)
            (snap / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.layers.0.mlp.up_proj.weight": "a.safetensors"}}), encoding="utf-8"
            )
            self.assertIs(model_has_mtp_tensors(str(repo)), False)
            # a catalog name that carries MTP heads must not win over what is on disk
            self.assertFalse(has_mtp_heads_strict("Qwen/Qwen3.5-4B", str(repo)))

    def test_single_file_checkpoint_header_is_read(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        from backend_service.inference._mtp import model_has_mtp_tensors

        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            header = json.dumps({"mtp.fc.weight": {"dtype": "F16"}}).encode()
            (model / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header)
            self.assertIs(model_has_mtp_tensors(str(model)), True)


class CapabilityProbeRetryTests(unittest.TestCase):
    """A boot probe that fails once must not turn MLX off for the whole session."""

    def _run_worker(self, results, *, expected: bool = True):
        from unittest import mock

        from backend_service.inference import controller as controller_module
        from backend_service.inference.base import BackendCapabilities

        def caps(usable: bool) -> BackendCapabilities:
            return BackendCapabilities(
                pythonExecutable="python",
                mlxAvailable=usable,
                mlxLmAvailable=usable,
                mlxUsable=usable,
                mlxMessage=None,
                ggufAvailable=False,
                llamaCliPath=None,
                llamaServerPath=None,
                llamaServerTurboPath=None,
                converterAvailable=usable,
                vllmAvailable=False,
                vllmVersion=None,
            )

        probes = iter([caps(usable) for usable in results])
        calls: list[bool] = []

        def fake_probe(*, force: bool = False):
            calls.append(force)
            return next(probes)

        controller = controller_module.RuntimeController()
        with mock.patch.object(controller_module, "get_backend_capabilities", fake_probe), \
                mock.patch.object(controller_module, "_mlx_expected_on_this_host", lambda: expected), \
                mock.patch.object(controller_module, "_MLX_PROBE_RETRY_DELAY_SECONDS", 0.0):
            controller._capability_probe_worker()
        return controller.capabilities, calls

    def test_a_failed_first_probe_is_asked_again(self) -> None:
        capabilities, calls = self._run_worker([False, True])
        self.assertTrue(capabilities.mlxUsable)
        self.assertEqual(calls, [False, True])

    def test_a_usable_first_probe_is_not_repeated(self) -> None:
        capabilities, calls = self._run_worker([True])
        self.assertTrue(capabilities.mlxUsable)
        self.assertEqual(calls, [False])

    def test_retries_stop_after_two(self) -> None:
        capabilities, calls = self._run_worker([False, False, False])
        self.assertFalse(capabilities.mlxUsable)
        self.assertEqual(len(calls), 3)

    def test_a_check_that_hung_is_not_started_over(self) -> None:
        import backend_service.inference.controller as controller_module

        with mock.patch.object(controller_module, "_MLX_PROBE_GIVE_UP_SECONDS", -1.0):
            _capabilities, calls = self._run_worker([False, False, False])
        self.assertEqual(calls, [False])

    def test_no_retry_where_mlx_is_not_expected(self) -> None:
        capabilities, calls = self._run_worker([False], expected=False)
        self.assertFalse(capabilities.mlxUsable)
        self.assertEqual(calls, [False])


def _review_capabilities() -> BackendCapabilities:
    return BackendCapabilities(
        pythonExecutable="/usr/bin/python3", mlxAvailable=False, mlxLmAvailable=False, mlxUsable=False,
        ggufAvailable=True, llamaServerPath="/usr/local/bin/llama-server",
    )


_REVIEW_CACHE_TYPES = frozenset({"f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"})


class LlamaStartupReviewTests(unittest.TestCase):
    """llama-server startup: --fit gating and the f16 retry keeping Fit in memory."""

    def _build(self, supports) -> list[str]:
        engine = LlamaCppEngine(_review_capabilities())
        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", side_effect=supports),
        ):
            command, _note, _fell_back, _mmproj = engine._build_command(
                path="/tmp/model.gguf", runtime_target=None, cache_strategy="native", cache_bits=0,
                context_tokens=8192, fit_enabled=True, is_fallback=False,
            )
        return command

    def test_fit_is_passed_only_when_the_binary_lists_it(self):
        with_fit = self._build(lambda _binary, _option: True)
        self.assertEqual(with_fit[with_fit.index("--fit") + 1], "on")
        without_fit = self._build(lambda _binary, option: option != "--fit")
        self.assertNotIn("--fit", without_fit)

    def _load(self, *, fit: bool, wait_side_effect, abort_event=None, exit_code=None, **more):
        engine = LlamaCppEngine(_review_capabilities())
        engine.abort_event = abort_event
        process = mock.Mock()
        process.poll.return_value = exit_code
        process.pid = 4321
        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", return_value=True),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_cache_types",
                       return_value=_REVIEW_CACHE_TYPES),
            mock.patch.object(engine, "_wait_for_server", side_effect=wait_side_effect),
            mock.patch("backend_service.inference.subprocess.Popen", return_value=process) as popen,
            # The card reading around the start would count as another process start on a CUDA host.
            mock.patch("backend_service.helpers.memory_gate.cuda_free_vram_gb", return_value=None),
            # So would the free-memory reading for the prompt cache cap (--cache-ram, D0274) on a Mac.
            mock.patch("backend_service.helpers.memory_gate._macos_reclaimable_gb", return_value=None),
        ):
            kwargs = dict(
                model_ref="m", model_name="M", canonical_repo=None, source="library", backend="llama.cpp",
                path=None, runtime_target="org/m-GGUF", cache_strategy="native", cache_bits=8, fp16_layers=0,
                fused_attention=True, fit_model_in_memory=fit, context_tokens=8192,
            )
            try:
                loaded = engine.load_model(**{**kwargs, **more})
            except RuntimeError as exc:
                return engine, exc, popen
        return engine, loaded, popen

    def test_f16_retry_keeps_fit_in_memory_as_the_user_set_it(self):
        for fit in (True, False):
            _engine, loaded, popen = self._load(fit=fit, wait_side_effect=[RuntimeError("boom"), None])
            self.assertEqual(popen.call_count, 2)
            retry = popen.call_args_list[1].args[0]
            self.assertEqual(retry[retry.index("--cache-type-k") + 1], "f16")
            self.assertEqual(retry[retry.index("--fit") + 1], "on" if fit else "off")
            self.assertEqual(loaded.fitModelInMemory, fit)

    def test_a_model_that_does_not_start_with_its_draft_heads_starts_without_them(self):
        """llama-server stops on heads it cannot draft with; the model itself must still load (B1614)."""
        from tests.test_chat_memory_cuda import write_gguf

        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "model.gguf"
            write_gguf(model, [("blk.0.attn_q.weight", [8, 8], 64), ("blk.1.nextn.eh_proj.weight", [8, 8], 64)], {})
            free, heads = ("ngram-mod",), ("draft-mtp",)
            for bits, fails, starts in (
                (0, 1, [heads + ("f16",), free + ("f16",)]),
                (8, 2, [heads + ("q8_0",), heads + ("f16",), free + ("q8_0",)]),
                (8, 3, [heads + ("q8_0",), heads + ("f16",), free + ("q8_0",), free + ("f16",)]),
            ):
                with self.subTest(bits=bits, fails=fails):
                    _engine, loaded, popen = self._load(
                        fit=True, wait_side_effect=[RuntimeError(
                            "0.00.000.587 I srv  llama_server: initializing /Users/me/a b/m.gguf\n0.00.012.001 E srv  load: failed to create MTP context\nmore")] * fails + [None],
                        path=str(model), cache_bits=bits, speculative_decoding=True, exit_code=1)
                    commands = [call.args[0] for call in popen.call_args_list]
                    self.assertEqual([(c[c.index("--spec-type") + 1], c[c.index("--cache-type-k") + 1]) for c in commands], starts)
                    self.assertEqual(loaded.specDraft["type"], "ngram-mod")
                    self.assertEqual(loaded.cacheBits, bits if fails < 3 else 0)
                    self.assertIn("runs without them (srv  load: failed to create MTP context).", loaded.runtimeNote)
                    self.assertEqual("f16" in loaded.runtimeNote, fails == 3)  # that the cache fell back is said too
            for exit_code, starts in ((1, 2), (None, 1)):  # a server that never answered is not waited for twice
                _engine, result, popen = self._load(
                    fit=True, wait_side_effect=RuntimeError("out of memory"), path=str(model), cache_bits=0,
                    speculative_decoding=True, exit_code=exit_code)
                self.assertIn("out of memory", str(result))
                self.assertEqual(popen.call_count, starts)

    def test_the_note_names_the_fault_and_no_folder(self):
        from backend_service.inference.llama_cpp_engine import _fault_line

        log = "0.00.000.587 I srv  llama_server: initializing ...\n"
        for error, line in (
            ("llama.cpp ran out of memory loading this model. Try a smaller quantisation.",
             "llama.cpp ran out of memory loading this model. Try a smaller quantisation"),
            (log + "0.00.010.100 E llama_model_load: error loading model: /Users/me/my models/x.gguf is cut off",
             "llama_model_load: error loading model: x.gguf is cut off"),
            (log + "0.00.010.100 E load: cannot open 'C:\\Users\\me\\x.gguf'", "load: cannot open 'x.gguf'"),
            (log + "/build/src/llama-context.cpp:812: GGML_ASSERT(n_embd == 16) failed",
             "llama-context.cpp:812: GGML_ASSERT(n_embd == 16) failed"),
            (log + "0.00.000.600 I srv  load: /Users/me/x.gguf", ""),
            ("", ""),
        ):
            with self.subTest(error=error[-40:]):
                self.assertEqual(_fault_line(error), line)

    def test_cancel_stops_the_f16_retry(self):
        import threading

        abort = threading.Event()

        def killed_by_cancel():
            abort.set()  # the controller's cancel killed the server mid-start
            raise RuntimeError("llama.cpp server exited")

        engine, result, popen = self._load(fit=True, wait_side_effect=killed_by_cancel, abort_event=abort)
        self.assertIsInstance(result, RuntimeError)
        self.assertIn("cancelled", str(result))
        self.assertEqual(popen.call_count, 1)
        self.assertIsNone(engine.loaded_model)

    def test_cancel_after_the_server_came_up_stops_it(self):
        import threading

        abort = threading.Event()
        engine, result, popen = self._load(fit=True, wait_side_effect=lambda: abort.set(), abort_event=abort)
        self.assertIsInstance(result, RuntimeError)
        self.assertEqual(popen.call_count, 1)
        self.assertIsNone(engine.process)
        self.assertIsNone(engine.loaded_model)


class ControllerCancelledLoadTests(unittest.TestCase):
    def test_a_load_cancelled_as_the_engine_finishes_is_unloaded(self):
        with mock.patch("backend_service.inference.get_backend_capabilities", return_value=_review_capabilities()):
            controller = RuntimeController()
        engine = DummyEngine("A")
        original_load = engine.load_model

        def load_then_cancel(**kwargs):
            info = original_load(**kwargs)
            controller._load_aborted.set()
            return info

        engine.load_model = load_then_cancel
        controller._select_engine = mock.Mock(return_value=engine)
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            controller.load_model(
                model_ref="m", model_name="m", source="catalog", backend="auto", path=None, runtime_target="m",
                cache_strategy="native", cache_bits=0, fp16_layers=0, fused_attention=False,
                fit_model_in_memory=True, context_tokens=8192,
            )
        self.assertEqual(engine.unload_calls, 1)
        self.assertIsNone(controller.loaded_model)


class LlamaStreamTimeoutTests(unittest.TestCase):
    def _engine(self) -> LlamaCppEngine:
        engine = LlamaCppEngine(_review_capabilities())
        engine.port = 1
        engine.process = mock.Mock(poll=mock.Mock(return_value=None))
        engine.loaded_model = LoadedModelInfo(
            ref="org/model", name="m", backend="llama.cpp", source="library", engine="llama.cpp",
            cacheStrategy="native", cacheBits=0, fp16Layers=0, fusedAttention=False,
            fitModelInMemory=True, contextTokens=4096, loadedAt="now",
        )
        return engine

    def _stream(self, urlopen):
        with mock.patch("urllib.request.urlopen", urlopen):
            return list(self._engine().stream_generate(
                prompt="hi", history=[], system_prompt=None, max_tokens=50, temperature=0.2,
            ))

    def test_the_read_timeout_covers_long_prompt_processing(self):
        response = mock.MagicMock()
        response.__iter__.return_value = iter([b"data: [DONE]\n"])
        urlopen = mock.Mock(return_value=response)
        self._stream(urlopen)
        self.assertGreaterEqual(urlopen.call_args.kwargs["timeout"], 1800.0)

    def test_a_timeout_is_a_readable_error(self):
        import urllib.error

        stalled = mock.MagicMock()
        stalled.__iter__.side_effect = TimeoutError("timed out")
        for urlopen in (
            mock.Mock(side_effect=TimeoutError("timed out")),
            mock.Mock(side_effect=urllib.error.URLError(TimeoutError("timed out"))),
            mock.Mock(return_value=stalled),
        ):
            with self.assertRaisesRegex(RuntimeError, "sent nothing for 30 minutes"):
                self._stream(urlopen)


class LlamaServerApiKeyTests(unittest.TestCase):
    """llama-server gets a per-start key, no web UI, and every request the engine makes carries the key."""

    def _build(self, supports) -> tuple[LlamaCppEngine, list[str]]:
        engine = LlamaCppEngine(_review_capabilities())
        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", side_effect=supports),
        ):
            command, _note, _fell_back, _mmproj = engine._build_command(
                path="/tmp/model.gguf", runtime_target=None, cache_strategy="native", cache_bits=0,
                context_tokens=8192, fit_enabled=True, is_fallback=False,
            )
        return engine, command

    def test_key_goes_in_the_environment_when_the_binary_reads_it(self):
        engine, command = self._build(lambda _binary, _option: True)
        self.assertTrue(engine.api_key)
        self.assertNotIn(engine.api_key, command)
        self.assertNotIn("--api-key", command)
        self.assertIn("--no-webui", command)
        self.assertEqual(engine._child_env()["LLAMA_API_KEY"], engine.api_key)
        _engine2, _ = self._build(lambda _binary, _option: True)
        self.assertNotEqual(engine.api_key, _engine2.api_key)

    def test_key_goes_on_the_command_line_for_an_older_binary(self):
        engine, command = self._build(lambda _binary, option: option not in {"llama_api_key", "--no-webui"})
        self.assertEqual(command[command.index("--api-key") + 1], engine.api_key)
        self.assertNotIn("--no-webui", command)
        self.assertIsNone(engine._child_env())

    def test_no_key_when_the_binary_takes_none(self):
        engine, command = self._build(lambda _binary, option: option not in {"llama_api_key", "--api-key"})
        self.assertIsNone(engine.api_key)
        self.assertEqual(engine._auth_headers(), {})

    def test_load_passes_the_key_and_hides_it_from_the_activity_view(self):
        engine = LlamaCppEngine(_review_capabilities())
        process = mock.Mock()
        process.poll.return_value = None

        def supports(_binary, option):
            return option != "llama_api_key"

        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", side_effect=supports),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_cache_types",
                       return_value=_REVIEW_CACHE_TYPES),
            mock.patch.object(engine, "_wait_for_server", return_value=None),
            mock.patch("backend_service.inference.subprocess.Popen", return_value=process),
        ):
            engine.load_model(
                model_ref="m", model_name="M", canonical_repo=None, source="library", backend="llama.cpp",
                path=None, runtime_target="org/m-GGUF", cache_strategy="native", cache_bits=0, fp16_layers=0,
                fused_attention=False, fit_model_in_memory=True, context_tokens=8192,
            )
        self.assertIn("--api-key", engine.last_command)
        self.assertNotIn(engine.api_key, engine.last_command)

    def test_a_server_that_gets_ready_between_two_looks_is_seen_at_once(self):
        engine = LlamaCppEngine(_review_capabilities())
        engine.port = 1
        engine.process = mock.Mock(poll=mock.Mock(return_value=None))
        clock = types.SimpleNamespace(now=0.0, time=lambda: clock.now, sleep=lambda s: setattr(clock, "now", clock.now + s))

        def answer(_url, **_kwargs):
            if clock.now < 0.3:
                raise OSError("HTTP 503: loading model")
            return {}

        with mock.patch("backend_service.inference.llama_cpp_engine.time", clock), \
                mock.patch("backend_service.inference.llama_cpp_engine._http_json", side_effect=answer):
            engine._wait_for_server()
        self.assertLess(clock.now, 0.6)

    def test_every_request_sends_the_key(self):
        engine = LlamaCppEngine(_review_capabilities())
        engine.api_key = "k123"
        engine.port = 1
        engine.process = mock.Mock(poll=mock.Mock(return_value=None))
        engine.loaded_model = LoadedModelInfo(
            ref="org/model", name="m", backend="llama.cpp", source="library", engine="llama.cpp",
            cacheStrategy="native", cacheBits=0, fp16Layers=0, fusedAttention=False,
            fitModelInMemory=True, contextTokens=4096, loadedAt="now",
        )
        sent_headers = []

        def fake_urlopen(request, timeout=None):
            sent_headers.append(request.get_header("Authorization"))
            response = mock.MagicMock()
            response.__enter__.return_value = response
            if request.full_url.endswith("/v1/chat/completions") and b'"stream": true' in request.data:
                response.__iter__.return_value = iter([b"data: [DONE]\n"])
            else:
                response.read.return_value = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
            return response

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            engine._wait_for_server()
            engine.generate(prompt="hi", history=[], system_prompt=None, max_tokens=8, temperature=0.1)
            list(engine.stream_generate(prompt="hi", history=[], system_prompt=None, max_tokens=8, temperature=0.1))
        self.assertEqual(len(sent_headers), 4)  # /health, /v1/models, chat, streamed chat
        self.assertEqual(set(sent_headers), {"Bearer k123"})
