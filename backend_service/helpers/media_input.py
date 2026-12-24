"""Input images for generation (video start / end frames, image references).

Inputs are local files the backend user can read. The same checks apply wherever a path comes in
from a request or an agent: resolved, a regular file, an image extension, a size cap.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
MAX_INPUT_IMAGE_BYTES = 30 * 1024 * 1024


class InputImageError(ValueError):
    """A readable message for the user or agent."""


def resolve_input_image(raw: str, *, max_bytes: int | None = None) -> Path:
    """The real path of an input image, or ``InputImageError`` saying what is wrong."""
    text = str(raw or "").strip()
    if not text:
        raise InputImageError("The input image path is empty.")
    if text.startswith("upload:"):
        from backend_service.mcp_bridge.files import resolve_handle

        text = str(resolve_handle(text))
    try:
        path = Path(text).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise InputImageError(f"Input image not found: {text}") from exc
    if not path.is_file():
        raise InputImageError(f"Input image is not a file: {path}")
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise InputImageError(
            f"Input image must be PNG, JPEG or WebP, not '{path.suffix or 'no extension'}': {path.name}"
        )
    size = path.stat().st_size
    if size == 0:
        raise InputImageError(f"Input image is empty: {path.name}")
    limit = max_bytes or MAX_INPUT_IMAGE_BYTES
    if size > limit:
        raise InputImageError(f"Input image is larger than {limit // (1024 * 1024)} MB: {path.name}")
    return path


def _turned(image: Any) -> int:
    """The picture's EXIF orientation: 1 when it is stored upright, 5 to 8 when it lies on its side (phone photos)."""
    return image.getexif().get(0x0112) or 1


def image_size(path: Path) -> tuple[int, int] | None:
    """Width and height in pixels as the picture is seen, or None when Pillow cannot read the file."""
    try:
        from PIL import Image

        with Image.open(path) as image:
            width, height = image.size
            return (height, width) if _turned(image) in (5, 6, 7, 8) else (width, height)
    except Exception:
        return None


def _check_opens(path: Path) -> None:
    """Refuse a damaged picture: an engine would fail on it after its load, or draw as if there were none."""
    from PIL import Image

    try:
        with Image.open(path) as image:
            image.load()
    except Image.DecompressionBombError as exc:  # the picture is whole: Pillow opens none above twice its own mark
        most = 2 * Image.MAX_IMAGE_PIXELS // 1_000_000
        raise InputImageError(f"Input image has more than {most} million pixels: {path.name}") from exc
    except Exception as exc:  # noqa: BLE001 - Pillow raises many types on a damaged file
        raise InputImageError(f"Input image cannot be opened, the file is damaged or not a picture: {path.name}") from exc


@contextmanager
def upright_pictures(paths: list[str] | None) -> Iterator[list[str] | None]:
    """``paths`` for an engine: a picture that lies on its side comes as an upright copy, gone when the block ends.

    stable-diffusion.cpp reads the plain pixels and not the mark a phone leaves for the rotation. The user's file and
    the paths saved with the result stay as they are."""
    if not paths:
        yield paths
        return
    from PIL import Image, ImageOps

    with tempfile.TemporaryDirectory(prefix="chaosengine-upright-") as folder:
        ready = []
        for index, path in enumerate(paths):
            try:
                with Image.open(path) as image:
                    if _turned(image) != 1:
                        copy = Path(folder) / f"{index}.png"
                        turned = ImageOps.exif_transpose(image)
                        if not turned.mode.startswith("I"):  # 16-bit grey stays as it is: a conversion cuts it to white
                            turned = turned.convert("RGBA" if "A" in turned.getbands() else "RGB")
                        turned.save(copy)
                        path = str(copy)
            except Exception:  # noqa: BLE001 - the engine gets the picture as it is
                logging.getLogger(__name__).warning("Could not turn a reference picture upright", exc_info=True)
            ready.append(path)
        yield ready


def picture_input(variant: dict | None, kind: str) -> dict:
    """What pictures a catalogue row really takes on the engine that runs it: the one answer for every screen,
    tool and check (``kind`` is ``image`` or ``video``).

    ``use`` says what the pictures are for:

    * ``look``: reference pictures the model draws from, so a character keeps its look in a new scene (the mflux
      edit commands, the sd.cpp ``-r`` rows);
    * ``redraw``: one start picture the model draws over at a strength (mflux ``--image``); the result follows that
      picture's layout, so it does not carry a character into a new scene;
    * ``start``: a clip's first frame, with ``endFrame`` when the engine also follows a last frame and
      ``soundGuide`` when it can lip-sync the picture to a voice clip;
    * ``none``: words only. Every other engine would drop the picture silently.

    ``count`` is how many pictures one run takes (a start and an end frame count as two)."""
    out = {"use": "none", "count": 0, "endFrame": False, "soundGuide": False}
    if not variant:
        return out
    repo = str(variant.get("repo") or "")
    if kind == "video":
        from backend_service.lipsync_runtime import supports as lipsync_supports
        from backend_service.video_runtime.repos import image_input_support

        takes_start, takes_end = image_input_support(repo)
        if takes_start:
            out.update(use="start", count=2 if takes_end else 1, endFrame=bool(takes_end),
                       soundGuide=bool(lipsync_supports(variant)))
        return out
    engine = (variant.get("engine") or "").lower()
    if engine == "mflux":
        from backend_service.image_runtime.mflux_engine import mflux_family_for_repo, reference_image_limit as mflux_limit

        family = mflux_family_for_repo(repo)
        count = int(mflux_limit(repo))
        if family is not None and count > 0:
            out.update(use="look" if family.edit_command else "redraw", count=count)
    elif engine == "sdcpp":
        from backend_service.sdcpp_image_runtime import reference_image_limit as sdcpp_limit

        count = int(sdcpp_limit(repo))
        if count > 0:
            out.update(use="look", count=count)
    return out


def reference_image_limit(variant: dict | None) -> int:
    """How many pictures a catalogue image variant takes on its own engine (``picture_input``): 0 when none."""
    return int(picture_input(variant, "image")["count"])


def look_picture_limit(variant: dict | None) -> int:
    """How many pictures of a character or a style a still model can draw from; 0 for a model that takes none or
    only redraws one start picture."""
    answer = picture_input(variant, "image")
    return int(answer["count"]) if answer["use"] == "look" else 0


def start_frame_support(variant: dict | None) -> tuple[bool, bool]:
    """``(takes a start picture, also takes an end picture)`` for a video row, from ``picture_input``."""
    answer = picture_input(variant, "video")
    return answer["use"] == "start", bool(answer["endFrame"])


def checked_reference_images(raw_paths: list[str] | None, variant: dict) -> list[str]:
    """Resolve reference images for an image model, or raise ``InputImageError`` naming what works."""
    if not raw_paths:
        return []
    name = variant.get("name") or variant.get("id")
    limit = reference_image_limit(variant)
    if limit == 0:
        raise InputImageError(
            f"{name} cannot take a reference image. Use Ideogram 4.6 dev or FLUX 3 Klein on stable-diffusion.cpp, or FLUX.1, "
            "FLUX.2 Klein, Qwen Image 2.1 or FLUX 3 Klein on the mflux (MLX) engine."
        )
    if len(raw_paths) > limit:
        raise InputImageError(f"{name} takes {limit} reference image{'s' if limit != 1 else ''}; got {len(raw_paths)}.")
    paths = [resolve_input_image(raw) for raw in raw_paths]
    for path in paths:
        _check_opens(path)
    return [str(path) for path in paths]
