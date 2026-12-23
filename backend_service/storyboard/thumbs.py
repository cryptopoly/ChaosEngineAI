"""Small copies of project pictures for grids (the Cast cards, the picture picker, the Overview sheet).

A 4K still is tens of MB as a PNG; a grid of 24 of them would hold hundreds of MB in the window. A thumbnail
is the picture scaled so its short side is at most ``size`` pixels (never scaled up, so a small picture keeps
its real size and the "small picture" note stays true), saved as JPEG under the project's ``cache/thumbs/``
and named from the source path, its size and its modification time, so a changed file gets a new one.

Two requests can make the same new thumbnail at once (a grid and the viewer opened over it). Each writes its own
temporary file and moves it into place; one that cannot move it because the other finished first keeps that one.
"""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

from backend_service.storyboard.media import make_dir, writing

THUMB_SIZES = (128, 256, 512)


def thumbnail(folder: Path, real: Path, size: int) -> Path:
    """The thumbnail of ``real`` (a picture inside ``folder``), made on first use. Raises ``ValueError`` if the
    file is not a readable picture."""
    from PIL import Image, ImageOps  # lazy: only when a grid asks

    stat = real.stat()
    key = hashlib.sha256(f"{real.relative_to(folder.resolve())}|{stat.st_size}|{stat.st_mtime_ns}|{size}".encode()).hexdigest()[:32]
    out = folder / "cache" / "thumbs" / f"{key}.jpg"
    if out.is_file():
        return out
    make_dir(folder, "cache/thumbs")
    tmp = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:12]}.part")  # this writer's own
    try:
        with Image.open(real) as img:
            img = ImageOps.exif_transpose(img)
            short = min(img.size)
            if short > size:
                scale = size / short
                img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)
            with writing(folder):
                img.convert("RGB").save(tmp, "JPEG", quality=82)
        try:
            tmp.replace(out)
        except OSError:
            if not out.is_file():  # not another writer's finished thumbnail (Windows refuses to replace a served file)
                raise
    except OSError as exc:
        raise ValueError(f"Not a readable picture: {real.name}") from exc
    finally:
        tmp.unlink(missing_ok=True)
    return out
