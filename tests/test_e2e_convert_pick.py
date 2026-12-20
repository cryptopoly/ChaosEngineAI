"""Phase 211's conversion check picks a real language model, not a test fixture or an audio repo (S-3)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from e2e_phases.phase_21_benchmarks_conversion import convertible_source, history_full  # noqa: E402


class HistoryRoomTests(unittest.TestCase):
    """B1431: phase 211 makes no saved run while the history is full, so the owner's oldest run is never pushed out."""

    def test_room_left(self):
        self.assertIsNone(history_full(0, 48))
        self.assertIsNone(history_full(47, 48))

    def test_full_history_skips_with_a_reason(self):
        reason = history_full(48, 48)
        self.assertIn("48 of 48", reason or "")
        self.assertIn("push out the oldest", reason or "")


class ConvertibleSourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def _repo(self, name: str, config: dict | None) -> dict:
        snap = self.tmp / f"models--{name.replace('/', '--')}" / "snapshots" / "abc"
        snap.mkdir(parents=True)
        if config is not None:
            (snap / "config.json").write_text(json.dumps(config))
        return {"name": name, "path": str(snap.parents[1])}

    def test_a_causal_lm_in_the_hf_cache_is_picked(self):
        item = self._repo("Qwen/Qwen3.5-4B", {"architectures": ["Qwen3_5ForConditionalGeneration"]})
        self.assertTrue(convertible_source(item))

    def test_fixtures_and_audio_repos_are_left_out(self):
        fixture = self._repo("optimum-intel-internal-testing/tiny-random-lfm3", {"architectures": ["Lfm3ForCausalLM"]})
        audio = self._repo("stabilityai/stable-audio-open-small", None)
        self.assertFalse(convertible_source(fixture))
        self.assertFalse(convertible_source(audio))
