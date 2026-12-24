"""The Editor's routes (D0224): save a project as a variant, light preview copies of big clips, and file uploads.

- ``POST .../variant``: copy the project under a new name (``storyboard/variants.py``); the new project's payload.
- ``POST .../proxies``: each shot clip's preview copy state, queuing the copies still missing (``storyboard/proxy.py``).
- ``POST /api/storyboard/uploads/media``: raw bytes of a video, picture or sound dropped on the Editor where no file
  path is known (a browser); answers an ``upload:`` handle that ``add_media`` takes in place of a path. The type is
  read from the bytes and the size cap is enforced while the body arrives, as for picture uploads.
- ``POST /api/storyboard/uploads/check``: which of the files the Editor is about to add cannot be read, by place in
  the list; ``add_media`` itself takes all of its files or none.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from backend_service.storyboard.models import Line

router = APIRouter()


class VariantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Line = Field(min_length=1)


@router.post("/api/storyboard/projects/{project_id}/variant")
def save_variant(project_id: str, body: VariantRequest) -> dict[str, Any]:
    from backend_service.routes.storyboard import _guard, _payload, get_store
    from backend_service.storyboard.variants import duplicate

    return _payload(_guard(duplicate, get_store(), project_id, body.name.strip()))


@router.post("/api/storyboard/projects/{project_id}/proxies")
def preview_copies(project_id: str) -> dict[str, Any]:
    from backend_service.routes.storyboard import _guard, get_store
    from backend_service.storyboard.proxy import proxies

    store = get_store()
    project = _guard(store.load, project_id)
    return {"clips": _guard(proxies, project, store.folder(project_id))}


class CheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paths: list[Annotated[str, Field(max_length=4096)]] = Field(max_length=100)  # local paths or ``upload:`` handles


@router.post("/api/storyboard/uploads/check")
def check_media(body: CheckRequest) -> dict[str, Any]:
    from backend_service.storyboard.edit_ops import too_large, unreadable
    from backend_service.storyboard.media import MAX_MEDIA_BYTES

    bad = unreadable(body.paths)
    return {"unreadable": bad, "tooLarge": [i for i in bad if too_large(body.paths[i])], "maxBytes": MAX_MEDIA_BYTES}


@router.post("/api/storyboard/uploads/media")
async def upload_media(request: Request) -> dict[str, Any]:
    from backend_service.helpers.media_input import InputImageError
    from backend_service.mcp_bridge import files

    part = files.begin_upload()
    try:
        head, cap, size = b"", None, 0
        with part.open("wb") as handle:
            async for chunk in request.stream():
                size += len(chunk)
                if cap is None:
                    head += chunk[:64]
                    if len(head) >= 16:
                        cap = files.max_upload_bytes(files.sniff(head))
                if cap is not None and size > cap:
                    raise HTTPException(status_code=413, detail=f"The file is larger than {cap // (1024 * 1024)} MB. "
                                                                "Choose it with Add files instead.")
                handle.write(chunk)
        if cap is None:
            files.sniff(head)  # a tiny body: say what it is not
        return files.finish_upload(part)
    except InputImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        part.unlink(missing_ok=True)
