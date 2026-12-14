"""Keep going routes (FU-191): read a thread's run and stop it.

Under /api/, so only the app's own token reaches them. A run is started and carried on only from its project
(``routes/storyboard_lead.py``, D0230); these two stay so a run an older version left on a chat thread can be
read and stopped.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

router = APIRouter()


def _controller(request: Request) -> Any:
    from backend_service import keep_going

    return keep_going.for_state(request.app.state.chaosengine)


@router.get("/api/chat/keepgoing/{session_id}")
def keep_going_status(request: Request, session_id: str) -> dict[str, Any]:
    return {"run": _controller(request).status(session_id)}


@router.post("/api/chat/keepgoing/{session_id}/stop")
def keep_going_stop(request: Request, session_id: str) -> dict[str, Any]:
    controller = _controller(request)
    controller.stop(session_id, "user_stopped")
    return {"run": controller.status(session_id)}
