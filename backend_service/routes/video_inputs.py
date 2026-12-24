"""What Video Studio says about the files a clip starts from, before the run: the start picture's size and a small copy
of it (its shape beside the clip's), and how long the vocal of a lip-sync run is.

Paths are hostile input: each goes through the check its run makes (``media_input.resolve_input_image``,
``lipsync_runtime.resolve_audio``): resolved, a regular file of a known type, under the size cap.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter()

_PREVIEW_SIDE = 320


class InputFileRequest(BaseModel):
    path: str = Field(min_length=1, max_length=4096)


def _small_copy(path: Path) -> str:
    """The picture upright and at most ``_PREVIEW_SIDE`` a side, as a ``data:`` address."""
    from PIL import Image, ImageOps

    with Image.open(path) as opened:
        opened.draft("RGB", (_PREVIEW_SIDE * 2, _PREVIEW_SIDE * 2))  # a large JPEG is read at a fraction of its size
        image = ImageOps.exif_transpose(opened)
        small = image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB")
        small.thumbnail((_PREVIEW_SIDE, _PREVIEW_SIDE))
        out = io.BytesIO()
        small.save(out, format="WEBP", quality=80)
    return "data:image/webp;base64," + base64.b64encode(out.getvalue()).decode()


@router.post("/api/video/inputs/picture")
def start_picture(body: InputFileRequest) -> dict[str, Any]:
    from backend_service.helpers.media_input import InputImageError, image_size, resolve_input_image

    try:
        path = resolve_input_image(body.path)
    except InputImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    size = image_size(path)
    try:
        preview = _small_copy(path)
    except Exception:  # noqa: BLE001 - Pillow raises many types on a damaged file
        size = None
    if size is None:
        raise HTTPException(status_code=400, detail=f"Input image cannot be opened, the file is damaged or not a picture: {path.name}")
    return {"width": size[0], "height": size[1], "previewUrl": preview}


@router.post("/api/video/inputs/vocal")
def vocal_length(body: InputFileRequest) -> dict[str, Any]:
    from backend_service.lipsync_runtime import LipSyncError, resolve_audio, vocal_seconds

    try:
        return {"seconds": vocal_seconds(resolve_audio(body.path))}
    except LipSyncError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
