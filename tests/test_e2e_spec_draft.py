"""B0441: the phase 1 GGUF checks compare the drafter and draft length a load reports with the files on disk."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_suite():
    spec = importlib.util.spec_from_file_location("e2e_suite_spec_draft", SCRIPTS / "e2e_test_suite.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["e2e_suite_spec_draft"] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


class SpecDraftProblemTests(unittest.TestCase):
    def setUp(self):
        self.suite = _load_suite()
        self.snap = Path(tempfile.mkdtemp()) / "models--someone--X-GGUF" / "snapshots" / "rev"
        self.snap.mkdir(parents=True)
        self.model = self.snap / "X-Q4_K_M.gguf"
        self.model.write_bytes(b"GGUF" + b"\0" * 64)

    def problem(self, spec):
        return self.suite._spec_draft_problem("someone/X-GGUF", str(self.model), {"specDraft": spec})

    def test_a_block_drafter_beside_the_model_must_be_used_with_15(self):
        (self.snap / "dflash-X.gguf").write_bytes(b"GGUF")
        self.assertIsNone(self.problem({"type": "draft-dflash", "draftN": 15, "drafter": "dflash-X.gguf"}))
        self.assertIn("expected block drafter", self.problem({"type": "draft-mtp", "draftN": 2, "drafter": None}))

    def test_an_mtp_head_drafts_two(self):
        self.assertIsNone(self.problem({"type": "draft-mtp", "draftN": 2, "drafter": None}))
        self.assertIn("draft length of 2", self.problem({"type": "draft-mtp", "draftN": 3, "drafter": None}))

    def test_a_load_without_the_field_fails(self):
        self.assertIn("no specDraft", self.problem(None))


if __name__ == "__main__":
    unittest.main()
