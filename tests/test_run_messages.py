"""The line of a running picture, clip or track goes to the page as a key (``helpers.run_messages``)."""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

from backend_service.helpers.run_messages import MESSAGES, run_say
from backend_service.progress import ProgressTracker
from tests.test_said import page_texts

BACKEND = Path(__file__).resolve().parent.parent / "backend_service"
TRACKERS = ("IMAGE_PROGRESS", "VIDEO_PROGRESS", "MUSIC_PROGRESS")


def _text(node: ast.AST) -> list[str]:
    """What an expression can write, with 7 for every value in it; nothing for a line made elsewhere."""
    if isinstance(node, ast.Constant):
        return [node.value] if isinstance(node.value, str) and node.value else []
    if isinstance(node, ast.JoinedStr):
        return ["".join(part.value if isinstance(part, ast.Constant) else "7" for part in node.values)]
    if isinstance(node, ast.IfExp):
        return [*_text(node.body), *_text(node.orelse)]
    return []


def _written() -> dict[str, str]:
    """The lines the engines hand to the image, video and music trackers, with their place."""
    lines: dict[str, str] = {}
    for path in BACKEND.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        if not any(name in source for name in TRACKERS):
            continue
        for call in ast.walk(ast.parse(source)):
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)):
                continue
            if getattr(call.func.value, "id", "") in TRACKERS and call.func.attr in ("begin", "set_phase", "set_message"):
                given = [k.value for k in call.keywords if k.arg == "message"] or (call.args[:1] if call.func.attr == "set_message" else [])
                for text in (text for node in given for text in _text(node)):
                    lines[text] = f"{path.name}:{call.lineno}"
    return lines


class RunMessageTests(unittest.TestCase):
    maxDiff = None

    def test_the_page_has_the_same_words(self) -> None:
        self.assertEqual(page_texts("common", "runPhase"), MESSAGES)

    def test_every_line_of_the_engines_is_listed(self) -> None:
        lines = _written()
        self.assertGreater(len(lines), 20)
        for text, where in lines.items():
            if text.startswith("LTX refiner skipped"):
                continue  # carries the error of a library
            # A lip-sync line stands behind its take: "Take 7 of 7: Decoding video", or alone for one take.
            for line in ([text.removeprefix("7"), f"Take 7 of 7: {text.removeprefix('7')}"] if where.startswith("lipsync") else [text]):
                with self.subTest(where=where, line=line):
                    self.assertIsNotNone(run_say(line))

    def test_lines_kept_in_tables(self) -> None:
        from backend_service import music_runtime
        from backend_service.image_runtime.pipeline_helpers import diffuse_message

        class Two:
            batchSize = 2

        for line in (*music_runtime.PHASE_MESSAGES.values(), music_runtime.ACEMUSIC_LOAD_MESSAGE, diffuse_message(Two), "Loading model",
                     "Diffusing", "Decoding image", "Saving image", "Diffusing image", "Cancelling...", "Loading LTX-2.3 (take 1 of 3)"):
            with self.subTest(line=line):
                self.assertIsNotNone(run_say(line))

    def test_the_values_and_a_line_in_a_line(self) -> None:
        self.assertEqual(run_say("Loading FLUX.1 [dev]"), {"key": "loading", "name": "FLUX.1 [dev]"})
        self.assertEqual(run_say("Loading speridlabs/iris-3b"), {"key": "loading", "name": "speridlabs/iris-3b"})
        self.assertEqual(run_say("Loading GGUF transformer flux1-dev-Q4_K_S.gguf"), {"key": "loadingGguf", "file": "flux1-dev-Q4_K_S.gguf"})
        self.assertEqual(run_say("Diffusing 97 frames"), {"key": "diffusingFrames", "n": 97})
        self.assertEqual(run_say("Take 2 of 3: Decoding video"), {"key": "takeOf", "n": 2, "total": 3, "rest": {"key": "decodingVideo"}})
        self.assertEqual(run_say("Loading LTX-2.3 (take 1 of 3)"),
                         {"key": "withTake", "rest": {"key": "loading", "name": "LTX-2.3"}, "n": 1, "total": 3})

    def test_a_line_nobody_listed_stays_english(self) -> None:
        for line in ("", None, "Loading checkpoint shards: 50%", "Take 2 of 3: something new", "LTX refiner skipped (OSError: x)"):
            with self.subTest(line=line):
                self.assertIsNone(run_say(line))

    def test_the_snapshot_has_both(self) -> None:
        tracker = ProgressTracker(kind="image")
        self.assertIsNone(tracker.snapshot()["say"])
        tracker.begin(message="Preparing FLUX.1-dev")
        snapshot = tracker.snapshot()
        self.assertEqual((snapshot["message"], snapshot["say"]), ("Preparing FLUX.1-dev", {"key": "preparing", "name": "FLUX.1-dev"}))
        tracker.request_cancel()
        self.assertEqual(tracker.snapshot()["say"], {"key": "cancelling"})


if __name__ == "__main__":
    unittest.main()
