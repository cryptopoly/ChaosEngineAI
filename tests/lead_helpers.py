"""Shared set-up for tests of a project lead (D0230): a project in the throwaway store and its lead thread id."""

from backend_service import lead


def make_project(name="Film", **defaults):
    """A new project in the default store (point ``CHAOSENGINE_STORYBOARDS_DIR`` at a temp folder first)."""
    from backend_service.storyboard.store import default_store

    return default_store().create(name, defaults or None)


def lead_sid(project):
    return lead.session_id_for(project.id)


def lead_session(case, name="Film"):
    """A lead thread for a ``unittest.TestCase``: a project in a throwaway store (kept for the whole test) and its
    session as ``{"id": ...}``, the shape the chat routes return."""
    import os
    import tempfile
    from unittest import mock

    if not getattr(case, "_lead_store", None):
        tmp = tempfile.TemporaryDirectory()
        case.addCleanup(tmp.cleanup)
        env = mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": tmp.name})
        env.start()
        case.addCleanup(env.stop)
        case._lead_store = tmp.name
    project = make_project(name)
    return {"id": lead_sid(project), "projectId": project.id}


def saved_sessions(client):
    """Every saved thread, the lead's too (``/api/workspace`` lists only the chats)."""
    return list(client.app.state.chaosengine.chat_sessions)
