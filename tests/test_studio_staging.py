"""FU-231: the Storyboard tools are a separable part of the studio tool list."""

from __future__ import annotations

import unittest

from backend_service.tools.studio import studio_tools


class StoryboardStagingTests(unittest.TestCase):
    def test_the_tool_list_drops_only_the_storyboard_tools(self) -> None:
        every = {t.name for t in studio_tools(None)}
        core = {t.name for t in studio_tools(None, storyboard=False)}
        self.assertTrue(every - core)
        self.assertTrue(all(n.startswith("storyboard_") for n in every - core))
        self.assertIn("generate_image", core)
        self.assertEqual(len(every - core), 8)


if __name__ == "__main__":
    unittest.main()
