"""Compare's applied summary names the drafting method llama.cpp ran, as the chat badge does (B-11)."""

import unittest

from backend_service.routes.compare import _speculative_kind


class SpeculativeKindTests(unittest.TestCase):
    def test_reads_the_method_from_the_load_note(self):
        cases = {
            "Speculative decoding active (draft-mtp with drafter mtp-Qwen3.8-27B.gguf).": "MTP",
            "Speculative decoding active (draft-dflash with drafter dflash-x.gguf).": "DFlash",
            "Speculative decoding active (ngram-mod: no draft model; speeds up repeats).": "N-gram drafts",
        }
        for note, label in cases.items():
            self.assertEqual(_speculative_kind(note), label, note)

    def test_a_note_naming_no_method_falls_back(self):
        self.assertIsNone(_speculative_kind("MLX with DFlash speculative decoding."))
        self.assertIsNone(_speculative_kind(None))


if __name__ == "__main__":
    unittest.main()
