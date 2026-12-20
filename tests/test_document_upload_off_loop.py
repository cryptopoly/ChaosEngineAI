"""Document uploads extract and chunk text in a worker thread, so the event loop stays free."""

import asyncio
import unittest
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend_service.routes import chat as chat_routes
from backend_service.routes import workspaces as workspace_routes


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class _State:
    def __init__(self):
        self.on_loop: list[bool] = []

    def upload_document(self, session_id, original_name, raw_bytes):
        self.on_loop.append(_on_event_loop())
        return {"session": session_id, "name": original_name, "size": len(raw_bytes)}

    def upload_workspace_document(self, *, workspace_id, filename, data):
        self.on_loop.append(_on_event_loop())
        return {"workspace": workspace_id, "name": filename, "size": len(data)}


class DocumentUploadOffLoopTests(unittest.TestCase):
    def setUp(self):
        self.state = _State()
        app = FastAPI()
        app.include_router(chat_routes.router)
        app.include_router(workspace_routes.router)
        app.state.chaosengine = self.state
        self.client = TestClient(app)

    def test_chat_document_upload_runs_in_a_worker_thread(self):
        reply = self.client.post("/api/chat/sessions/s1/documents", files={"file": ("notes.txt", b"hello")})
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assertEqual(reply.json(), {"document": {"session": "s1", "name": "notes.txt", "size": 5}})
        self.assertEqual(self.state.on_loop, [False])

    def test_workspace_document_upload_runs_in_a_worker_thread(self):
        original = workspace_routes._get_registry
        workspace_routes._get_registry = lambda request: SimpleNamespace(get=lambda workspace_id: {"id": workspace_id})
        self.addCleanup(setattr, workspace_routes, "_get_registry", original)
        prefix = workspace_routes.router.prefix
        reply = self.client.post(f"{prefix}/w1/documents", files={"file": ("notes.txt", b"hello!")})
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assertEqual(reply.json(), {"document": {"workspace": "w1", "name": "notes.txt", "size": 6}})
        self.assertEqual(self.state.on_loop, [False])


if __name__ == "__main__":
    unittest.main()
