"""The picture behind a saved picture's ``previewUrl``: which file it is, and a smaller copy of it.

The outputs list used to carry every picture as base64 text, so 300 pictures made a 700 MB answer and a full
gallery could not load at all. It now carries an address (``/api/images/outputs/{id}/preview``), and a card fetches
its picture when it comes near the screen. The copy is a WebP at most ``size`` pixels a side, made on first use and
kept under the outputs folder's ``.cache/previews/``, which stays under ``CACHE_MAX_BYTES``: past that the oldest
copies go. A copy is named from the picture's path, size and date, so a changed file gets a new one.

``imagePath`` comes from a metadata file, which is user data: only a picture inside the outputs folder is sent.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import re
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

# A gallery card, and the large view (the Studio's result, the run dialog).
PREVIEW_SIZES = (640, 2048)
CACHE_MAX_BYTES = 512 * 1024 * 1024
# A picture that already fits the size asked for is sent as it is, up to this many bytes.
_WHOLE_FILE_MAX_BYTES = 16 * 1024 * 1024

PICTURE_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".svg": "image/svg+xml",
}

# Bytes known to be in each cache folder, so that every new copy does not mean listing the folder again.
_known_bytes: dict[Path, int] = {}


def cache_dir(image_outputs_dir: Path) -> Path:
    return image_outputs_dir / ".cache" / "previews"


def picture_file(payload: dict[str, Any], image_outputs_dir: Path) -> Path | None:
    """The saved picture as a resolved path, or None unless it is a picture inside the outputs folder.

    A moved outputs folder leaves the old path in the metadata, so the file of that name beside it counts too.
    """
    named = str(payload.get("imagePath") or "")
    if not named:
        return None
    candidates = [named]
    if payload.get("metadataPath"):
        candidates.append(str(Path(str(payload["metadataPath"])).parent / re.split(r"[\\/]", named)[-1]))
    for candidate in candidates:
        try:
            real = Path(candidate).resolve()
            if real.suffix.lower() in PICTURE_TYPES and real.is_relative_to(image_outputs_dir.resolve()) and real.is_file():
                return real
        except (OSError, RuntimeError, ValueError):  # ValueError: a null character in the path
            continue
    return None


def stored_picture(payload: dict[str, Any]) -> tuple[bytes, str] | None:
    """The picture an older entry holds in its metadata as a ``data:`` address: its bytes and type."""
    head, comma, body = str(payload.get("previewUrl") or "").strip().partition(",")
    kind = head[len("data:"):].split(";")[0].lower() if head.startswith("data:") else ""
    if not comma or kind not in PICTURE_TYPES.values():
        return None
    try:
        data = base64.b64decode(body, validate=True) if head.endswith(";base64") else urllib.parse.unquote_to_bytes(body)
    except (binascii.Error, ValueError):
        return None
    return (data, kind) if data else None


def preview(real: Path, image_outputs_dir: Path, size: int) -> tuple[Path | bytes, str] | None:
    """What to send for ``real`` at ``size``: a file (the picture itself, or its smaller copy) or, when the copy
    cannot be kept, its bytes; with the media type. None when the picture cannot be read."""
    kind = PICTURE_TYPES[real.suffix.lower()]
    if kind == "image/svg+xml":
        return real, kind
    try:
        copy = _copy_path(real, image_outputs_dir, size)
        if copy.is_file():
            return copy, "image/webp"
        data = _reduced(real, size)
    except Exception:  # noqa: BLE001 - Pillow raises many types on a damaged file
        return None
    if data is None:
        return real, kind
    part = copy.with_name(f"{copy.stem}.{uuid.uuid4().hex[:12]}.part")  # two requests can make the same copy at once
    try:
        copy.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(data)
        part.replace(copy)
        _stay_under_limit(copy.parent, len(data))
    except OSError:  # a full or read-only disk, or Windows refusing to replace a copy that is being sent
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
    return data, "image/webp"


def forget_previews(real: Path, image_outputs_dir: Path) -> None:
    """Remove the copies of a picture that is about to be deleted. Call before the picture goes."""
    for size in PREVIEW_SIZES:
        try:
            _copy_path(real, image_outputs_dir, size).unlink(missing_ok=True)
        except OSError:
            pass


def _copy_path(real: Path, image_outputs_dir: Path, size: int) -> Path:
    stat = real.stat()
    key = hashlib.sha256(f"{real}|{stat.st_size}|{stat.st_mtime_ns}|{size}".encode()).hexdigest()[:32]
    return cache_dir(image_outputs_dir) / f"{key}.webp"


def _reduced(real: Path, size: int) -> bytes | None:
    """A WebP copy at most ``size`` a side, or None when the picture fits already and can be sent as it is."""
    from PIL import Image  # lazy: only when a picture is asked for

    with Image.open(real) as image:
        if max(image.size) <= size and real.stat().st_size <= _WHOLE_FILE_MAX_BYTES:
            image.verify()
            return None
        mode = "RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB"
        # reduce() first: much quicker than a full-quality resize from 67 megapixels.
        small = image.convert(mode).reduce(max(1, max(image.size) // (size * 2)))
        small.thumbnail((size, size))
        out = io.BytesIO()
        small.save(out, format="WEBP", quality=82 if size < 1024 else 88)
        return out.getvalue()


def _stay_under_limit(folder: Path, added: int) -> None:
    """Drop the oldest copies once the folder passes ``CACHE_MAX_BYTES``, down to four fifths of it."""
    if folder in _known_bytes:
        _known_bytes[folder] += added
        if _known_bytes[folder] <= CACHE_MAX_BYTES:
            return
    copies = []
    for path in folder.iterdir():
        try:
            stat = path.stat()
        except OSError:
            continue
        copies.append((stat.st_mtime_ns, stat.st_size, path))
    total = sum(size for _, size, _ in copies)
    if total > CACHE_MAX_BYTES:
        for _, size, path in sorted(copies, key=lambda copy: copy[0]):
            if total <= CACHE_MAX_BYTES * 0.8:
                break
            try:
                path.unlink(missing_ok=True)
                total -= size
            except OSError:
                continue
    _known_bytes[folder] = total
