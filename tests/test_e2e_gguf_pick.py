"""The E2E checks that take "the smallest GGUF" skip a repo that holds only a drafter (FU-611, Windows gate 2026-11-23)."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_suite():
    spec = importlib.util.spec_from_file_location("e2e_suite_gguf_pick", SCRIPTS / "e2e_test_suite.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["e2e_suite_gguf_pick"] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


class HoldsModelGgufTests(unittest.TestCase):
    def setUp(self):
        self.suite = _load_suite()
        self.tmp = Path(tempfile.mkdtemp())

    def test_a_drafter_only_repo_is_not_a_model(self):
        snap = self.tmp / "models--unsloth--gemma-4-12B-it-GGUF" / "snapshots" / "abc"
        snap.mkdir(parents=True)
        (snap / "mtp-gemma-4-12b-it.gguf").write_bytes(b"GGUF")
        self.assertFalse(self.suite._holds_model_gguf(snap.parents[1]))
        self.assertFalse(self.suite._holds_model_gguf(snap / "mtp-gemma-4-12b-it.gguf"))

    def test_a_repo_with_the_model_beside_its_drafter_is_a_model(self):
        snap = self.tmp / "models--org--Qwen3-GGUF" / "snapshots" / "abc"
        snap.mkdir(parents=True)
        (snap / "mtp-qwen3.gguf").write_bytes(b"GGUF")
        (snap / "mmproj-qwen3.gguf").write_bytes(b"GGUF")
        (snap / "Qwen3-0.6B-Q8_0.gguf").write_bytes(b"GGUF")
        self.assertTrue(self.suite._holds_model_gguf(snap.parents[1]))
        self.assertTrue(self.suite._holds_model_gguf(snap / "Qwen3-0.6B-Q8_0.gguf"))


class ModelFoldersTests(unittest.TestCase):
    """A person who keeps their models on another drive: the suite looks where the app looks, not only in the cache."""

    def setUp(self):
        self.suite = _load_suite()
        self.tmp = Path(tempfile.mkdtemp())
        self.cache, self.drive, self.off = (self.tmp / name for name in ("cache", "drive", "off"))
        rows = [{"path": str(self.cache), "enabled": True}, {"path": str(self.drive), "enabled": True},
                {"path": str(self.off), "enabled": False}]
        self.suite._hf_cache_root = lambda: self.cache
        self.suite._cli_json = lambda *_argv, **_options: (0, {"settings": {"modelDirectories": rows}}, "")

    def model(self, root: Path, repo: str) -> Path:
        snapshot = root / f"models--{repo.replace('/', '--')}" / "snapshots" / "abc"
        snapshot.mkdir(parents=True)
        (snapshot / "Model-Q4_K_M.gguf").write_bytes(b"GGUF")
        return snapshot

    def test_models_in_an_added_folder_are_found_once_and_a_folder_switched_off_is_not_read(self):
        self.model(self.cache, "org/both")
        self.model(self.drive, "org/both")
        self.model(self.drive, "org/drive")
        self.model(self.off, "org/off")
        cap = self.suite.Capability()
        self.suite._read_added_folders()
        self.suite._scan_hf_cache(cap)
        self.assertEqual([ref for ref, _ in cap.local_gguf_files], ["org/both", "org/drive"])

    def test_the_snapshots_of_a_repository_come_from_the_folder_that_has_it(self):
        snapshot = self.model(self.drive, "org/drive")
        self.suite._read_added_folders()
        self.assertEqual(self.suite._snapshots("org/drive"), snapshot.parent)
        self.assertEqual(self.suite._snapshots("org/none").parents[1], self.cache)

    def test_a_backend_that_does_not_answer_leaves_the_cache(self):
        self.suite._cli_json = lambda *_argv, **_options: (1, None, "no backend")
        self.suite._read_added_folders()
        self.assertEqual(self.suite._hub_roots(), [self.cache])

    def test_the_lookup_of_a_drafter_knows_the_added_folders_and_leaves_no_trace(self):
        import os
        from unittest import mock

        self.suite._read_added_folders()
        seen = []
        with mock.patch("backend_service.helpers.text_gguf.resolve_pinned_drafter",
                        lambda _ref, _path: seen.append(os.environ["CHAOSENGINE_EXTRA_HUB_DIRS"]) or ("draft-dflash", "/d.gguf")):
            before = os.environ.get("CHAOSENGINE_EXTRA_HUB_DIRS")
            self.assertEqual(self.suite._drafter_for("org/m", "/m.gguf"), ("draft-dflash", "/d.gguf"))
        self.assertIn(str(self.drive), seen[0])
        self.assertNotIn(str(self.off), seen[0])
        self.assertEqual(os.environ.get("CHAOSENGINE_EXTRA_HUB_DIRS"), before)


def _gguf(path: Path, tensors: list[str]) -> Path:
    """A GGUF header with ``tensors`` (one dimension each) and no data, enough for the header read."""
    import struct

    def text(value: str) -> bytes:
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1)
    out += text("general.architecture") + struct.pack("<I", 8) + text("qwen3")
    for name in tensors:
        out += text(name) + struct.pack("<I", 1) + struct.pack("<Q", 8) + struct.pack("<IQ", 0, 0)
    path.write_bytes(out + b"\0" * 64)
    return path


class MtpHeadPickTests(unittest.TestCase):
    """B1433: the "GGUF MTP speculative" check takes a file with an MTP head in its own tensors, not one named for it."""

    def setUp(self):
        from backend_service.helpers import gguf_header

        gguf_header.clear_memory_cache()
        self.suite = _load_suite()
        self.tmp = Path(tempfile.mkdtemp())

    def test_a_file_named_mtp_without_the_head_is_not_taken(self):
        plain = _gguf(self.tmp / "Qwen3.6-35B-A3B-MTP-Q4_K_M.gguf", ["token_embd.weight", "blk.0.attn_q.weight"])
        self.assertFalse(self.suite._gguf_has_mtp_head(plain))

    def test_a_file_with_nextn_tensors_is_taken(self):
        head = _gguf(self.tmp / "Qwen3.6-35B-A3B-MTP-Q4_K_M.gguf",
                     ["token_embd.weight", "blk.0.attn_q.weight", "blk.1.nextn.eh_proj.weight"])
        self.assertTrue(self.suite._gguf_has_mtp_head(head))

    def test_a_drafter_file_and_a_folder_are_not_taken(self):
        drafter = _gguf(self.tmp / "mtp-qwen3.gguf", ["blk.0.nextn.eh_proj.weight"])
        self.assertFalse(self.suite._gguf_has_mtp_head(drafter))
        self.assertFalse(self.suite._gguf_has_mtp_head(self.tmp))


class MoeCheckBudgetTests(unittest.TestCase):
    def test_moe_answer_budget_leaves_room_for_reasoning(self):
        # S-1: the smallest MoE GGUF can be a reasoning model, which answered empty within 16 tokens.
        self.assertGreaterEqual(_load_suite().MOE_CHECK_MAX_TOKENS, 256)


if __name__ == "__main__":
    unittest.main()
