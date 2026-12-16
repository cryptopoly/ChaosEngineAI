"""``/api/storyboard/projects/{id}/colour``: the colour finish before export (B1490). Read-only.

``GET .../colour`` lists each film shot's scene and the shot it is matched to; ``GET .../colour/frame`` answers one
JPEG of a shot before or after its colour finish. The settings themselves change through ``edit_project``
(``export.colour``), like every other export setting.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter()


@router.get("/api/storyboard/projects/{project_id}/colour")
def colour_overview(project_id: str) -> dict[str, Any]:
    from backend_service.routes.storyboard import _guard, get_store
    from backend_service.storyboard import colour_preview

    project = _guard(get_store().load, project_id)
    return {"projectId": project.id, "revision": project.revision, **colour_preview.overview(project)}


@router.get("/api/storyboard/projects/{project_id}/colour/frame")
def colour_frame(project_id: str, shot: str, which: Literal["before", "after"]) -> FileResponse:
    from backend_service.routes.storyboard import _guard, get_store
    from backend_service.storyboard import colour_preview

    store = get_store()
    project = _guard(store.load, project_id)
    path = _guard(colour_preview.frame, project, store.folder(project_id).resolve(), shot, which)  # 400 on PreviewError
    return FileResponse(path, media_type="image/jpeg")
