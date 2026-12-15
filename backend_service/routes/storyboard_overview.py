"""The Overview step's own route (studio flow, WP1): "Tidy it up for me" on the brief.

Kept apart from ``routes/storyboard.py`` (over its size cap); the store and error mapping are shared with it. The
answer is a suggestion only: the project changes when the owner presses Use this (``set_plan``).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter()


class TidyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brief: str | None = Field(None, max_length=4000)


@router.post("/api/storyboard/projects/{project_id}/brief/tidy")
def tidy_brief(request: Request, project_id: str, body: TidyRequest) -> dict[str, Any]:
    """``{"brief", "model", "seconds"}``: the brief tidied by the loaded chat model. 400 with no brief, 409 with no
    chat model loaded or one still answering, 502 for a reply that is not a brief."""
    from backend_service.routes import storyboard as shared
    from backend_service.storyboard import brief_writer

    project = shared._guard(shared.get_store().load, project_id)
    return shared._plan_guard(brief_writer.tidy, request.app.state.chaosengine, project, body.brief)
