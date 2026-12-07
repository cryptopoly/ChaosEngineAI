"""KV-cache sizing from a model's real attention layout (``helpers.model_arch``).

The configs below are trimmed copies of real ones (Kolibri 1, Qwen3.8-27B,
Qwen3-1.7B, DeepSeek-V3, Nemotron-H); the expected sizes were checked by hand.
"""
from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend_service.helpers.model_arch import (
    architecture_from_config,
    architecture_from_gguf_metadata,
    read_kv_architecture,
)

K32 = 32768

KOLIBRI = {
    "model_type": "kolibri1", "num_hidden_layers": 50, "num_attention_heads": 48,
    "num_key_value_heads": 4, "head_dim": 128, "hidden_size": 2560, "sliding_window": 513,
    "layer_types": (["sliding_attention"] * 4 + ["full_attention"]) * 10,
}
QWEN38 = {
    "model_type": "qwen3_5", "text_config": {
        "model_type": "qwen3_5_text", "num_hidden_layers": 64, "num_attention_heads": 24,
        "num_key_value_heads": 4, "head_dim": 256, "hidden_size": 5120, "full_attention_interval": 4,
    },
}
QWEN3_1_7B = {
    "model_type": "qwen3", "num_hidden_layers": 28, "num_attention_heads": 16,
    "num_key_value_heads": 8, "head_dim": 128, "hidden_size": 2048,
    "sliding_window": 32768, "use_sliding_window": False,
}
DEEPSEEK_V3 = {
    "model_type": "deepseek_v3", "num_hidden_layers": 61, "num_attention_heads": 128,
    "num_key_value_heads": 128, "hidden_size": 7168, "kv_lora_rank": 512, "qk_rope_head_dim": 64,
}
NEMOTRON_H = {
    "model_type": "nemotron_h", "num_hidden_layers": 8, "num_attention_heads": 32,
    "num_key_value_heads": 8, "head_dim": 128, "hidden_size": 4096, "hybrid_override_pattern": "M-M*M-M*",
}


class ConfigTests(unittest.TestCase):
    def test_kolibri_counts_only_full_layers_at_full_context(self):
        arch = architecture_from_config(KOLIBRI)
        self.assertEqual((arch.full_layers, arch.sliding_layers, arch.sliding_window), (10, 40, 513))
        per_layer = 4 * 256 * 2
        # A sliding layer holds the window plus llama.cpp's 512-token micro-batch, padded to 256: 1,280 tokens.
        self.assertEqual(arch.cache_bytes(K32), per_layer * (10 * K32 + 40 * 1280))

    def test_hybrid_interval_counts_one_layer_in_four(self):
        arch = architecture_from_config(QWEN38)
        self.assertEqual(arch.full_layers, 16)
        self.assertEqual(arch.cache_bytes(K32), 16 * 4 * 512 * 2 * K32)

    def test_unused_sliding_window_is_ignored(self):
        arch = architecture_from_config(QWEN3_1_7B)
        self.assertEqual((arch.full_layers, arch.sliding_layers), (28, 0))
        self.assertAlmostEqual(arch.cache_bytes(K32) / 1e9, 3.76, places=2)

    def test_mla_caches_one_latent_per_token(self):
        arch = architecture_from_config(DEEPSEEK_V3)
        self.assertEqual(arch.latent_dim, 576)
        self.assertEqual(arch.cache_bytes(K32), 61 * 576 * 2 * K32)

    def test_nemotron_h_counts_attention_marks(self):
        self.assertEqual(architecture_from_config(NEMOTRON_H).full_layers, 2)

    def test_mamba_has_no_kv_cache(self):
        arch = architecture_from_config({"model_type": "mamba", "num_hidden_layers": 64})
        self.assertEqual(arch.cache_bytes(K32), 0)

    def test_missing_fields_give_none(self):
        self.assertIsNone(architecture_from_config({"model_type": "x"}))


def _gguf_bytes(meta: dict) -> bytes:
    def s(text: str) -> bytes:
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, len(meta) + 1)
    # A tokenizer-like string array first, which the reader must skip.
    out += s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<IQ", 8, 2) + s("a") + s("bc")
    for key, value in meta.items():
        out += s(key)
        if isinstance(value, str):
            out += struct.pack("<I", 8) + s(value)
        elif isinstance(value, list):
            out += struct.pack("<I", 9) + struct.pack("<IQ", 4, len(value))
            out += b"".join(struct.pack("<I", v) for v in value)
        else:
            out += struct.pack("<I", 4) + struct.pack("<I", value)
    return out


class Gemma4ConfigTests(unittest.TestCase):
    # transformers' Gemma4TextConfig: head_dim / num_key_value_heads describe the sliding layers; the global layers
    # use global_head_dim (512) and num_global_key_value_heads.
    CONFIG = {
        "model_type": "gemma4", "text_config": {
            "model_type": "gemma4_text", "num_hidden_layers": 12, "num_attention_heads": 16,
            "num_key_value_heads": 8, "head_dim": 256, "hidden_size": 3840, "sliding_window": 1024,
            "global_head_dim": 512, "num_global_key_value_heads": 1, "attention_k_eq_v": True,
            "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 2,
        },
    }

    def test_global_layers_get_their_width_and_heads(self):
        arch = architecture_from_config(self.CONFIG)
        self.assertEqual((arch.full_layers, arch.sliding_layers), (2, 10))
        self.assertEqual((arch.kv_heads, arch.key_dim, arch.sliding_kv_heads, arch.sliding_key_dim), (1, 512, 8, 256))
        self.assertEqual(arch.cache_bytes(K32), 2 * 1024 * 2 * K32 + 10 * 8 * 512 * 2 * 1536)


class GgufTests(unittest.TestCase):
    def _read(self, meta: dict, name: str = "model-Q4_K_M.gguf"):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_bytes(_gguf_bytes(meta))
            return read_kv_architecture(path), read_kv_architecture(tmp)

    def test_plain_gqa_model(self):
        arch, from_dir = self._read({
            "general.architecture": "qwen3", "qwen3.block_count": 28, "qwen3.attention.head_count": 16,
            "qwen3.attention.head_count_kv": 8, "qwen3.attention.key_length": 128,
            "qwen3.attention.value_length": 128, "qwen3.embedding_length": 2048,
        })
        self.assertEqual(arch, from_dir)
        self.assertEqual(arch.source, "gguf")
        self.assertAlmostEqual(arch.cache_bytes(K32) / 1e9, 3.76, places=2)

    def test_per_layer_kv_heads_mark_recurrent_layers(self):
        arch, _ = self._read({
            "general.architecture": "nemotron_h", "nemotron_h.block_count": 4,
            "nemotron_h.attention.head_count": 32, "nemotron_h.attention.head_count_kv": [0, 8, 0, 0],
            "nemotron_h.attention.key_length": 128, "nemotron_h.embedding_length": 4096,
        })
        self.assertEqual(arch.full_layers, 1)

    def test_gemma3_window_layout_is_known(self):
        arch = architecture_from_gguf_metadata({
            "general.architecture": "gemma3", "gemma3.block_count": 12, "gemma3.attention.head_count": 8,
            "gemma3.attention.head_count_kv": 4, "gemma3.attention.key_length": 256,
            "gemma3.attention.sliding_window": 1024,
        })
        self.assertEqual((arch.full_layers, arch.sliding_layers), (2, 10))

    # google/gemma-4-12B-it-qat-q4_0-gguf: 48 layers, every sixth global with 1 KV head of 512, the sliding layers
    # 8 heads of 256 and a 1,024-token window. On an RTX 4090 (b12969) llama.cpp's cache grew 0.41 GB from 8K to
    # 32K tokens: 8 global layers x 1 head x (512 + 512) x 2 bytes per token. Counting 8 heads there said 3.0 GB.
    GEMMA4_12B = {
        "general.architecture": "gemma4", "gemma4.block_count": 48, "gemma4.embedding_length": 3840,
        "gemma4.attention.head_count": 16, "gemma4.attention.head_count_kv": ([8] * 5 + [1]) * 8,
        "gemma4.attention.key_length": 512, "gemma4.attention.value_length": 512,
        "gemma4.attention.key_length_swa": 256, "gemma4.attention.value_length_swa": 256,
        "gemma4.attention.sliding_window": 1024, "gemma4.attention.shared_kv_layers": 0,
        "gemma4.attention.sliding_window_pattern": ([True] * 5 + [False]) * 8,
    }

    def test_gemma4_global_layers_use_their_own_kv_heads(self):
        arch = architecture_from_gguf_metadata(self.GEMMA4_12B)
        self.assertEqual((arch.full_layers, arch.sliding_layers), (8, 40))
        self.assertEqual((arch.kv_heads, arch.sliding_kv_heads), (1, 8))
        grow = arch.cache_bytes(K32) - arch.cache_bytes(8192)
        self.assertEqual(grow, 8 * 1 * (512 + 512) * 2 * (K32 - 8192))
        # The 1,024-token window plus the 512-token micro-batch: 0.59 GiB, as llama.cpp b12969 allocates.
        self.assertEqual(arch.cache_bytes(8192), 8 * 1024 * 2 * 8192 + 40 * 8 * 512 * 2 * 1536)

    def test_sparse_attention_indexer_cache_counts(self):
        # Qwen4-35B-A3B (qwen4exp): llama.cpp b12969 allocated 160 MiB of keys and values plus a 40 MiB indexer
        # cache at 8,192 tokens over 10 full-attention layers of 40.
        arch, _ = self._read({
            "general.architecture": "qwen4exp", "qwen4exp.block_count": 40, "qwen4exp.attention.head_count": 16,
            "qwen4exp.attention.head_count_kv": 2, "qwen4exp.attention.key_length": 256,
            "qwen4exp.attention.value_length": 256, "qwen4exp.embedding_length": 2048,
            "qwen4exp.full_attention_interval": 4, "qwen4exp.attention.indexer.key_length": 128,
        })
        self.assertEqual(arch.full_layers, 10)
        self.assertEqual(arch.cache_bytes(8192), 200 * 1024 ** 2)

    def test_uniform_per_layer_heads_keep_one_count(self):
        meta = dict(self.GEMMA4_12B, **{"gemma4.attention.head_count_kv": [8] * 48})
        arch = architecture_from_gguf_metadata(meta)
        self.assertEqual((arch.kv_heads, arch.sliding_kv_heads), (8, 0))

    # The header of unsloth/Inkling-2-Mini-GGUF Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file (FU-542):
    # 24 physical layers, layers 6 to 17 run three times, every sixth layer global, 1,024-token window.
    INKLING2_LOOP = {
        "general.architecture": "inkling2_loop", "inkling2_loop.block_count": 24,
        "inkling2_loop.embedding_length": 2304, "inkling2_loop.attention.head_count": [24] * 24,
        "inkling2_loop.attention.head_count_kv": [8] * 24, "inkling2_loop.attention.key_length": 128,
        "inkling2_loop.attention.value_length": 128, "inkling2_loop.attention.sliding_window": 1024,
        "inkling2_loop.attention.sliding_window_pattern": ([1] * 5 + [0]) * 4,
        "inkling2_loop.expert_count": 128, "inkling2_loop.expert_used_count": 8,
        "inkling2_loop.expert_feed_forward_length": 1152,
        "inkling2_loop.loop.count": 3, "inkling2_loop.loop.start": 6, "inkling2_loop.loop.end": 18,
    }

    def test_looped_layers_keep_kv_per_pass(self):
        arch = architecture_from_gguf_metadata(self.INKLING2_LOOP)
        # 4 global + 20 sliding physical; the loop (2 global + 10 sliding) runs twice more: 8 + 40 = 48 logical.
        self.assertEqual((arch.full_layers, arch.sliding_layers), (8, 40))
        self.assertEqual(arch.num_layers, 24)
        per_token_layer = 8 * (128 + 128) * 2
        self.assertEqual(arch.cache_bytes(K32), per_token_layer * (8 * K32 + 40 * 1536))

    def test_loop_without_count_is_plain(self):
        meta = {k: v for k, v in self.INKLING2_LOOP.items() if ".loop." not in k}
        arch = architecture_from_gguf_metadata(meta)
        self.assertEqual((arch.full_layers, arch.sliding_layers), (4, 20))

    def test_not_a_gguf(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.gguf"
            path.write_bytes(b"nope")
            self.assertIsNone(read_kv_architecture(path))


class _RouteFixture(unittest.TestCase):
    """Backend with one model directory holding a Kolibri config; no tests of its own."""

    def setUp(self):
        from backend_service.app import create_app
        from backend_service.state import ChaosEngineState
        from tests.test_diagnostics_routes import FakeRuntime
        from tests.test_setup_routes import TEST_API_TOKEN, _fake_system_snapshot

        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.models = base / "models"
        (self.models / "kolibri").mkdir(parents=True)
        (self.models / "kolibri" / "config.json").write_text(json.dumps(KOLIBRI))
        self.outside = base / "outside"
        self.outside.mkdir()
        (self.outside / "config.json").write_text(json.dumps(KOLIBRI))
        state = ChaosEngineState(
            system_snapshot_provider=_fake_system_snapshot,
            library_provider=lambda: [],
            settings_path=base / "settings.json",
            benchmarks_path=base / "benchmarks.json",
            chat_sessions_path=base / "chats.json",
            library_cache_path=base / "library_cache.json",
        )
        state.runtime = FakeRuntime()
        state.settings["modelDirectories"] = [{"id": "m", "path": str(self.models), "enabled": True}]
        self.client = TestClient(create_app(state=state, api_token=TEST_API_TOKEN))
        self.client.headers.update({"Authorization": f"Bearer {TEST_API_TOKEN}"})

    def tearDown(self):
        self.tmp.cleanup()

    def _preview(self, **params):
        base = {"bits": 0, "num_layers": 80, "num_heads": 64, "num_kv_heads": 8, "hidden_size": 8192,
                "context_tokens": K32, "params_b": 78.1, "strategy": "native"}
        resp = self.client.get("/api/cache/preview", params={**base, **params})
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()


class PreviewRouteTests(_RouteFixture):
    def test_the_card_budget_names_what_a_loaded_chat_model_holds(self):
        from unittest import mock

        from backend_service.helpers.hardware_class import HardwareClass

        self.client.app.state.chaosengine.runtime.reclaimable_card_bytes = lambda: int(5.7 * 1024 ** 3)
        with (
            mock.patch("backend_service.helpers.hardware_class.host_hardware_class",
                       return_value=HardwareClass("cuda", "cuda-24", "", 64.0, 24.0)),
            mock.patch("backend_service.helpers.gpu.get_device_vram_total_gb", return_value=24.0),
            mock.patch("backend_service.helpers.memory_gate.cuda_free_vram_gb", return_value=17.5),
        ):
            memory = self._preview()["memory"]
        self.assertEqual(memory, {"kind": "vram", "limitGb": 24.0, "totalGb": 24.0, "freeGb": 17.5, "reclaimableGb": 5.7})

    def test_the_ram_budget_names_what_a_loaded_chat_model_holds(self):
        from unittest import mock

        from backend_service.helpers.hardware_class import HardwareClass

        self.client.app.state.chaosengine.runtime.reclaimable_ram_bytes = lambda: int(9.5 * 1024 ** 3)
        with mock.patch("backend_service.helpers.hardware_class.host_hardware_class",
                        return_value=HardwareClass("cpu", "cpu", "", 64.0, 51.2)):
            memory = self._preview()["memory"]
        self.assertEqual(memory["kind"], "ram")
        self.assertEqual(memory["reclaimableGb"], 9.5)

    def test_model_path_sizes_the_cache_from_the_config(self):
        guessed = self._preview()
        real = self._preview(model_path=str(self.models / "kolibri"))
        self.assertEqual(guessed["archSource"], "estimate")
        self.assertEqual(real["archSource"], "config")
        self.assertGreater(guessed["baselineCacheGb"], 9)
        self.assertLess(real["baselineCacheGb"], 0.8)

    def test_paths_outside_model_directories_are_not_read(self):
        self.assertEqual(self._preview(model_path=str(self.outside))["archSource"], "estimate")
        self.assertEqual(
            self._preview(model_path=str(self.models / ".." / "outside"))["archSource"], "estimate",
        )

    def test_compressed_strategy_keeps_its_ratio(self):
        real = self._preview(model_path=str(self.models / "kolibri"), bits=3, fp16_layers=0, strategy="turboquant")
        self.assertGreater(real["compressionRatio"], 4)
        self.assertLess(real["optimizedCacheGb"], real["baselineCacheGb"] / 4)

    def test_contexts_over_256k_are_accepted(self):
        self._preview(context_tokens=1_048_576)


if __name__ == "__main__":
    unittest.main()


class HubArchitectureTests(unittest.TestCase):
    """Models not downloaded yet: config from the Hub, base model for GGUF repos."""

    def setUp(self):
        from backend_service.helpers import model_arch

        self.model_arch = model_arch
        model_arch._HUB_CACHE.clear()

    def test_config_repo(self):
        from unittest import mock

        with mock.patch.object(self.model_arch, "_fetch_hub_config", return_value=QWEN3_1_7B), \
                mock.patch.object(self.model_arch, "_hub_base_models") as card:
            arch = self.model_arch.hub_kv_architecture("Qwen/Qwen3-1.7B")
        self.assertEqual(arch.source, "hub")
        self.assertEqual(arch.full_layers, 28)
        card.assert_not_called()  # the card is only read when the repo has no config

    def test_gguf_repo_uses_its_base_model(self):
        from unittest import mock

        configs = {"Qwen/Qwen3.8-27B": QWEN38}
        with mock.patch.object(self.model_arch, "_fetch_hub_config", side_effect=configs.get), \
                mock.patch.object(self.model_arch, "_hub_base_models", return_value=["Qwen/Qwen3.8-27B"]):
            arch = self.model_arch.hub_kv_architecture("someone/Qwen3.8-27B-GGUF")
        self.assertEqual(arch.full_layers, 16)

    def test_failures_are_cached(self):
        from unittest import mock

        with mock.patch.object(self.model_arch, "_fetch_hub_config", return_value=None) as fetch, \
                mock.patch.object(self.model_arch, "_hub_base_models", return_value=[]):
            self.assertIsNone(self.model_arch.hub_kv_architecture("gated/model"))
            self.assertIsNone(self.model_arch.hub_kv_architecture("gated/model"))
        self.assertEqual(fetch.call_count, 1)


class PreviewRouteHubTests(_RouteFixture):
    def test_repo_not_on_disk_is_read_from_the_hub(self):
        from unittest import mock

        from backend_service.helpers import model_arch

        model_arch._HUB_CACHE.clear()
        with mock.patch("backend_service.helpers.hf_cache_paths._hf_repo_snapshot_dir", return_value=None), \
                mock.patch.object(model_arch, "_fetch_hub_config", return_value=KOLIBRI), \
                mock.patch.object(model_arch, "_hub_base_models", return_value=[]):
            body = self._preview(model_repo="Aleph-Alpha/Kolibri-1")
        self.assertEqual(body["archSource"], "hub")
        self.assertLess(body["baselineCacheGb"], 0.8)

    def test_malformed_repo_ids_are_ignored(self):
        from unittest import mock

        from backend_service.helpers import model_arch

        with mock.patch.object(model_arch, "hub_kv_architecture") as hub:
            for bad in ("../etc", "a/b/c", "no-slash", "a/..", "/abs"):
                self.assertEqual(self._preview(model_repo=bad)["archSource"], "estimate")
        hub.assert_not_called()


class MemoryCheckRouteTests(_RouteFixture):
    """/api/models/memory-check: advisory verdict before a chat load."""

    def _check(
        self, *, free_gb: float, reclaimable_gb: float = 0.0, gpu_free_gb: float | None = None,
        reclaimable_card_gb: float = 0.0, **params,
    ):
        from types import SimpleNamespace
        from unittest import mock

        from backend_service.helpers.hardware_class import HardwareClass

        vm = SimpleNamespace(total=64 * 1024 ** 3, available=int(free_gb * 1024 ** 3))
        self.client.app.state.chaosengine.runtime.reclaimable_model_bytes = (
            lambda: int(reclaimable_gb * 1024 ** 3)
        )
        self.client.app.state.chaosengine.runtime.reclaimable_card_bytes = (
            lambda: int(reclaimable_card_gb * 1024 ** 3)
        )
        # The verdict depends on the host: one memory pool (a Mac) unless a discrete card's free memory is given.
        hardware = (
            HardwareClass("apple", "apple-64", "", 64.0, 48.0)
            if gpu_free_gb is None
            else HardwareClass("cuda", "cuda-24", "", 64.0, 24.0)
        )
        base = {"weights_gb": 33.0, "context_tokens": K32, "model_path": str(self.models / "kolibri")}
        with mock.patch("psutil.virtual_memory", return_value=vm), \
                mock.patch("backend_service.helpers.memory_gate._macos_reclaimable_gb", return_value=None), \
                mock.patch("backend_service.helpers.hardware_class.host_hardware_class", return_value=hardware), \
                mock.patch("backend_service.helpers.memory_gate.cuda_free_vram_gb", return_value=gpu_free_gb):
            resp = self.client.get("/api/models/memory-check", params={**base, **params})
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()

    def test_fits(self):
        body = self._check(free_gb=50)
        self.assertEqual(body["verdict"], "fits")
        self.assertEqual(body["archSource"], "config")
        self.assertIsNone(body["message"])

    def test_may_not_fit_explains_why(self):
        body = self._check(free_gb=20)
        self.assertEqual(body["verdict"], "may_not_fit")
        self.assertIn("needs about", body["message"])

    def test_memory_held_by_the_loaded_model_counts_as_available(self):
        self.assertEqual(self._check(free_gb=20, reclaimable_gb=30)["verdict"], "fits")

    def test_the_card_counts_what_a_loaded_chat_model_holds_there(self):
        small = {"weights_gb": 4.0, "context_tokens": 8192}
        self.assertEqual(self._check(free_gb=50, gpu_free_gb=2, **small)["verdict"], "may_not_fit")
        body = self._check(free_gb=50, gpu_free_gb=2, reclaimable_card_gb=18, **small)
        self.assertEqual((body["verdict"], body["reclaimableGpuGb"]), ("fits", 18.0))

    def test_a_loaded_models_file_size_is_not_card_memory(self):
        # A loaded 36 GB Qwen4 file was credited to the card whole, so anything "fit" while it was loaded.
        body = self._check(free_gb=50, gpu_free_gb=2, reclaimable_gb=36, weights_gb=4.0, context_tokens=8192)
        self.assertEqual(body["verdict"], "may_not_fit")

    def test_a_discrete_card_is_judged_on_its_own_memory(self):
        # 50 GB of free system RAM used to say "fits" for a 33 GB model on a 24 GB card; llama.cpp then runs the
        # layers that do not fit on the CPU.
        body = self._check(free_gb=50, gpu_free_gb=22)
        self.assertEqual((body["verdict"], body["memoryKind"]), ("may_not_fit", "gpu"))
        self.assertIn("GPU memory", body["message"])
        self.assertIn("CPU", body["message"])

    def test_a_small_model_fits_the_card(self):
        body = self._check(free_gb=50, gpu_free_gb=22, weights_gb=4.0, context_tokens=8192)
        self.assertEqual((body["verdict"], body["memoryKind"]), ("fits", "gpu"))

    def test_gguf_on_the_card_counts_only_what_llama_cpp_puts_there(self):
        from tests.test_chat_memory_cuda import write_gguf

        gguf = self.models / "bolt" / "bolt.gguf"
        gguf.parent.mkdir()
        # 1 GiB of input embeddings that stay in system memory and 2 GiB of layers.
        write_gguf(gguf, [
            ("token_embd.weight", [64, 2000], 1024 ** 3),
            ("output.weight", [64, 2000], 1024),
            ("blk.0.attn_q.weight", [64, 64], 2 * 1024 ** 3),
        ])
        body = self._check(free_gb=50, gpu_free_gb=5, weights_gb=3.0, context_tokens=256, num_layers=1, num_heads=1,
                           hidden_size=256, model_path=str(gguf))
        self.assertEqual(body["memoryKind"], "gpu")
        self.assertAlmostEqual(body["hostGb"], 1.0, places=1)
        self.assertLess(body["neededGb"], 3.0)
