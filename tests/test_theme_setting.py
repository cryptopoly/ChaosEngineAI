"""Round trip of the `theme` appearance setting (D0269): dark by default, a choice persists, a bad value reads dark."""

import json
import tempfile
import unittest
from pathlib import Path

from backend_service.state import ChaosEngineState
from tests.test_backend_service import FakeRuntime, fake_library, fake_system_snapshot, make_test_client


class ThemeSettingTests(unittest.TestCase):
    def _client(self, settings_path: Path):
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=fake_library,
            settings_path=settings_path,
            benchmarks_path=settings_path.parent / "benchmark-history.json",
            chat_sessions_path=settings_path.parent / "chat-sessions.json",
        )
        state.runtime = FakeRuntime()
        return make_test_client(state)

    def test_dark_by_default_and_a_choice_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            client = self._client(path)
            self.assertEqual(client.get("/api/settings").json()["settings"]["theme"], "dark")
            light = client.patch("/api/settings", json={"theme": "light"}).json()["settings"]
            self.assertEqual(light["theme"], "light")
            self.assertEqual(json.loads(path.read_text())["theme"], "light")
            kept = client.patch("/api/settings", json={"preferredServerPort": 8898}).json()["settings"]
            self.assertEqual(kept["theme"], "light")
            again = self._client(path)
            self.assertEqual(again.get("/api/settings").json()["settings"]["theme"], "light")
            system = again.patch("/api/settings", json={"theme": "system"}).json()["settings"]
            self.assertEqual(system["theme"], "system")

    def test_an_existing_install_and_a_bad_value_read_dark(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text(json.dumps({"preferredServerPort": 8899}))
            self.assertEqual(self._client(path).get("/api/settings").json()["settings"]["theme"], "dark")
            path.write_text(json.dumps({"theme": "sepia"}))
            self.assertEqual(self._client(path).get("/api/settings").json()["settings"]["theme"], "dark")

    def test_an_unknown_theme_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = self._client(Path(tmp) / "settings.json")
            self.assertEqual(client.patch("/api/settings", json={"theme": "sepia"}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
