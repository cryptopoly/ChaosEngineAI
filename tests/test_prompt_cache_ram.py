"""llama-server's RAM prompt cache capped from free memory and counted by the memory check (D0274)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import backend_service.app  # noqa: F401 - loads the routes package before routes.cache (circular import)
from backend_service.helpers.prompt_cache import (
    PROMPT_CACHE_MAX_MIB,
    PROMPT_CACHE_MIN_MIB,
    prompt_cache_mib,
)
from backend_service.inference import llama_cpp_engine as engine_mod
from tests.test_chat_memory_cuda import write_gguf

GIB = 1024 ** 3
MIB = 1024 ** 2
HELP_WITH_CACHE_RAM = "--ctx-size N\n-cram, --cache-ram N   set the maximum cache size in MiB (default: 8192)"


class PromptCacheRuleTests(unittest.TestCase):
    def test_a_quarter_of_what_is_left_capped_at_llama_cpp_default(self):
        self.assertEqual(prompt_cache_mib(20 * GIB, 12 * GIB), 2048)
        self.assertEqual(prompt_cache_mib(60 * GIB, 4 * GIB), PROMPT_CACHE_MAX_MIB)

    def test_off_when_little_is_left(self):
        self.assertEqual(prompt_cache_mib(10 * GIB, 9.9 * GIB), 0)
        self.assertEqual(prompt_cache_mib(4 * GIB, 30 * GIB), 0)
        self.assertGreaterEqual(prompt_cache_mib(10 * GIB, 9 * GIB), PROMPT_CACHE_MIN_MIB)


class EngineFlagTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.gguf = str(Path(self.tmp.name) / "m.gguf")
        write_gguf(Path(self.gguf), [("token_embd.weight", [8, 1000], 4096), ("blk.0.ffn_up.weight", [8, 8], 1024)])

    def tearDown(self):
        self.tmp.cleanup()

    def _args(self, *, help_text=HELP_WITH_CACHE_RAM, free_gb=20.0, cuda=False):
        with mock.patch.object(engine_mod, "_llama_server_help_text", return_value=help_text.lower()), \
                mock.patch.object(engine_mod, "_discrete_cuda_host", return_value=cuda), \
                mock.patch("backend_service.helpers.memory_gate.available_memory_gb", return_value=free_gb):
            return engine_mod._prompt_cache_args("llama-server", self.gguf, 8192, ["--cache-type-k", "f16"])

    def test_passes_the_cap_from_free_memory(self):
        flag, value = self._args(free_gb=20.0)
        # The tiny file and its cache take a few KiB of the 20 GB.
        self.assertEqual(flag, "--cache-ram")
        self.assertAlmostEqual(int(value), prompt_cache_mib(20 * GIB, 0), delta=1)
        self.assertEqual(self._args(free_gb=60.0), ["--cache-ram", str(PROMPT_CACHE_MAX_MIB)])
        self.assertEqual(self._args(free_gb=0.5), ["--cache-ram", "0"])

    def test_a_binary_without_the_flag_is_never_given_it(self):
        self.assertEqual(self._args(help_text="--ctx-size N"), [])

    def test_build_command_carries_the_flag(self):
        from backend_service.inference.base import BackendCapabilities

        caps = mock.MagicMock(spec=BackendCapabilities)
        caps.llamaServerPath = "llama-server"
        caps.llamaServerTurboPath = None
        engine = engine_mod.LlamaCppEngine(caps)
        with mock.patch.object(engine_mod, "_llama_server_help_text", return_value=HELP_WITH_CACHE_RAM.lower()), \
                mock.patch.object(engine_mod, "_llama_server_cache_types", return_value=frozenset({"f16"})), \
                mock.patch.object(engine_mod, "nvidia_shared_memory", return_value=False), \
                mock.patch.object(engine_mod, "_discrete_cuda_host", return_value=False), \
                mock.patch("backend_service.helpers.memory_gate.available_memory_gb", return_value=40.0):
            command = engine._build_command(
                path=self.gguf, runtime_target=None, cache_strategy="native", cache_bits=0, context_tokens=8192,
                fit_enabled=True, is_fallback=False,
            )[0]
        self.assertEqual(command[command.index("--cache-ram") + 1], str(PROMPT_CACHE_MAX_MIB))


class MemoryCheckTests(unittest.TestCase):
    def _verdict(self, *, prompt_cache, free_gb=40.0, free_gpu=None, layout=None):
        from backend_service.routes.cache import _memory_verdict

        return _memory_verdict(
            weights_gb=20.0, cache_gb=2.0, context_tokens=8192, free_gb=free_gb, reclaimable_gb=0.0,
            free_gpu_gb=free_gpu, layout=layout, arch_source="gguf", prompt_cache=prompt_cache,
        )

    def test_a_llama_cpp_load_counts_the_prompt_cache(self):
        without = self._verdict(prompt_cache=False)
        with_cache = self._verdict(prompt_cache=True)
        expected = prompt_cache_mib(40 * GIB, without["neededGb"] * GIB) / 1024
        self.assertGreater(expected, 0)
        self.assertAlmostEqual(with_cache["promptCacheGb"], round(expected, 1))
        self.assertAlmostEqual(with_cache["neededGb"], round(without["neededGb"] + expected, 1), places=1)

    def test_on_a_card_the_prompt_cache_is_reported_beside_the_embeddings(self):
        from backend_service.helpers.gguf_layout import GgufLayout

        layout = GgufLayout(total_bytes=3 * GIB, gpu_bytes=2 * GIB, host_bytes=GIB, vocab=2000, tied_output=False)
        body = self._verdict(prompt_cache=True, free_gb=50.0, free_gpu=20.0, layout=layout)
        self.assertAlmostEqual(body["hostGb"], 1.0, places=1)
        self.assertEqual(body["promptCacheGb"], 8.0)

    def test_other_engines_count_none(self):
        self.assertEqual(self._verdict(prompt_cache=False)["promptCacheGb"], 0.0)


if __name__ == "__main__":
    unittest.main()
