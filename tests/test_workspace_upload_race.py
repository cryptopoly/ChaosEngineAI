"""Two workspace document uploads at once both stay in the workspace's document list."""

import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import backend_service.app as app_module
from backend_service.helpers.workspaces import WorkspaceRegistry
from backend_service.state import documents


class _State:
    def _time_label(self):
        return "now"

    def add_log(self, *args, **kwargs):
        pass


class OverlappingWorkspaceUploadTests(unittest.TestCase):
    def setUp(self):
        root = Path(tempfile.mkdtemp())
        self.registry_path = root / "workspaces.json"
        self.workspaces_dir = root / "workspaces"
        for name, value in (("WORKSPACES_PATH", self.registry_path), ("WORKSPACES_DIR", self.workspaces_dir)):
            patcher = mock.patch.object(app_module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.workspace_id = WorkspaceRegistry(self.registry_path, self.workspaces_dir).create("Notes")["id"]

    def test_two_overlapping_uploads_keep_both_documents(self):
        # Both uploads are mid-extraction at the same moment, as two requests in the thread pool can be.
        both_extracting = threading.Barrier(2, timeout=5)

        def extract(path):
            both_extracting.wait()
            return f"text of {path.name}"

        errors: list[BaseException] = []

        def upload(name):
            try:
                documents.upload_workspace_document(_State(), workspace_id=self.workspace_id, filename=name,
                                                    data=b"hello")
            except BaseException as exc:  # noqa: BLE001 - reported by the assertion below
                errors.append(exc)

        with mock.patch.object(documents, "_extract_text_from_file", side_effect=extract):
            threads = [threading.Thread(target=upload, args=(name,)) for name in ("a.txt", "b.txt")]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(10)

        self.assertEqual(errors, [])
        docs = WorkspaceRegistry(self.registry_path, self.workspaces_dir).get(self.workspace_id)["documents"]
        self.assertEqual(sorted(doc["originalName"] for doc in docs), ["a.txt", "b.txt"])


if __name__ == "__main__":
    unittest.main()
