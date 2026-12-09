"""The launch dialog's measured speed carries the settings it was measured at (context, KV type, speculative
decoding, vision projector, experts in RAM), and speculative decoding keeps llama.cpp's native q8_0 / q4_0 KV."""
import unittest

from backend_service.helpers.speed_history import measured_decode, record_settings
from backend_service.state.metrics import speculative_profile


def _run(tok_s, *, ctx=8192, bits=0, spec=False, vision=True, moe=None, when="2026-12-09 10:00:00", legacy=False):
    metrics = {"modelRef": "org/model", "tokS": tok_s, "cacheStrategy": "native", "completionTokens": 300,
               "backend": "llama.cpp", "generatedAt": when}
    if not legacy:
        metrics.update({"contextTokens": ctx, "cacheBits": bits, "speculativeDecoding": spec,
                        "visionEnabled": vision, "moeCpuLayers": moe})
    return {"messages": [{"metrics": metrics}]}


def _measure(sessions, current=None, has_projector=True):
    return measured_decode(sessions, [], model_path=None, model_repo="org/model", strategy="native",
                           current=current, has_projector=has_projector)


CURRENT_32K = {"contextTokens": 32768, "cacheBits": 0, "speculativeDecoding": False, "vision": False}


class MeasuredSettingsTests(unittest.TestCase):
    def test_a_measurement_at_other_settings_is_labelled_with_them(self):
        found = _measure([_run(126, moe=4), _run(128, moe=4)], CURRENT_32K)
        self.assertEqual(found["tokS"], 127)
        self.assertFalse(found["matches"])
        self.assertEqual(found["settings"], {"contextTokens": 8192, "cacheBits": 0, "speculativeDecoding": False,
                                             "vision": True, "moeCpuLayers": 4})

    def test_the_group_matching_the_current_settings_wins(self):
        sessions = [_run(126, when="2026-12-09 12:00:00"), _run(128, when="2026-12-09 12:00:01"),
                    _run(160, ctx=32768, vision=False, when="2026-12-08"), _run(164, ctx=32768, vision=False, when="2026-12-08")]
        found = _measure(sessions, CURRENT_32K)
        self.assertEqual(found["tokS"], 162)
        self.assertTrue(found["matches"])

    def test_runs_saved_before_the_settings_were_kept_are_settings_unknown(self):
        found = _measure([_run(120, legacy=True), _run(124, legacy=True)], CURRENT_32K)
        self.assertEqual(found["tokS"], 122)
        self.assertIsNone(found["settings"])
        self.assertFalse(found["matches"])

    def test_vision_cannot_differ_for_a_model_without_a_projector(self):
        sessions = [_run(160, ctx=32768, vision=None), _run(164, ctx=32768, vision=None)]
        self.assertTrue(_measure(sessions, CURRENT_32K, has_projector=False)["matches"])
        self.assertFalse(_measure(sessions, CURRENT_32K, has_projector=True)["matches"])

    def test_speculative_runs_count_now_that_they_are_labelled(self):
        found = _measure([_run(176, spec=True), _run(181, spec=True)], {**CURRENT_32K, "contextTokens": 8192,
                                                                         "speculativeDecoding": True, "vision": True})
        self.assertTrue(found["matches"])
        self.assertEqual(found["tokS"], 178.5)

    def test_a_benchmark_reads_its_bits_field(self):
        settings = record_settings({"contextTokens": 8192, "bits": 16, "speculativeDecoding": False})
        self.assertEqual(settings["cacheBits"], 0)
        self.assertIsNone(settings["vision"])


class SpeculativeKvTests(unittest.TestCase):
    def test_llama_cpp_keeps_its_native_kv_type_with_speculative_decoding(self):
        self.assertEqual(speculative_profile(speculative=True, cache_strategy="native", cache_bits=8, fp16_layers=4,
                                             backend="llama.cpp"), ("native", 8, 0))

    def test_other_engines_and_compressed_caches_fall_back_to_the_plain_native_cache(self):
        self.assertEqual(speculative_profile(speculative=True, cache_strategy="native", cache_bits=8, fp16_layers=0,
                                             backend="mlx"), ("native", 0, 0))
        self.assertEqual(speculative_profile(speculative=True, cache_strategy="turboquant", cache_bits=3,
                                             fp16_layers=0, backend="llama.cpp"), ("native", 0, 0))
        self.assertEqual(speculative_profile(speculative=False, cache_strategy="turboquant", cache_bits=3,
                                             fp16_layers=2, backend="mlx"), ("turboquant", 3, 2))


if __name__ == "__main__":
    unittest.main()
