"""The pictures sent in a chat, kept in its folder beside its documents (CHAT-01): they go with the chat and with a fork.
A message has their file names in ``images``, never the pictures: the thread is read and saved whole all the time."""

from __future__ import annotations

import base64
import binascii
import io
import re
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from backend_service.state.documents import session_docs_dir

PICTURE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp"}
_BEGINS = {b"\x89PNG\r\n\x1a\n": ".png", b"\xff\xd8\xff": ".jpg", b"GIF8": ".gif", b"BM": ".bmp"}
_NAME = re.compile(r"picture-[0-9a-f]{32}\.(?:png|jpg|gif|webp|bmp)")
MAX_BYTES = 10 * 1024 * 1024  # as the page allows
_AGAIN_SIDE = 1024  # the longest side of a picture that goes along with a later message


def _decoded(picture: str) -> tuple[bytes, str]:
    """A picture of a request as bytes, and the ending of its file. Refused when it is none, or too large."""
    try:
        data = b"" if len(picture) > MAX_BYTES * 3 // 2 else base64.b64decode(picture, validate=True)
    except (binascii.Error, ValueError):
        data = b""
    ending = next((ending for begins, ending in _BEGINS.items() if data.startswith(begins)), None)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        ending = ".webp"
    if ending is None or len(data) > MAX_BYTES:
        raise HTTPException(status_code=400, detail={
            "code": "badPicture",
            "message": "An attached picture cannot be used. It must be a PNG, JPEG, WebP, GIF or BMP picture of at most "
                       f"{MAX_BYTES // (1024 * 1024)} MB.",
        })
    return data, ending


def check_pictures(pictures: list[str] | None) -> None:
    for picture in pictures or ():
        _decoded(picture)


@contextmanager
def kept_pictures(state: Any, session_id: str, pictures: list[str] | None, again: list[str]) -> Iterator[list[str]]:
    """The names of a new message's pictures, whose files are there before the message is (written without the state
    lock), and go when the message does not get into the chat. ``again``: those of a message sent again, there already.
    When they cannot be written the chat goes on without them."""
    names: list[str] = []
    if not again:
        folder = session_docs_dir(state, session_id)
        try:
            for picture in pictures or ():
                data, ending = _decoded(picture)
                folder.mkdir(mode=0o700, parents=True, exist_ok=True)
                names.append(f"picture-{uuid.uuid4().hex}{ending}")
                (folder / names[-1]).write_bytes(data)
                (folder / names[-1]).chmod(0o600)
        except OSError as exc:
            forget_pictures(state, session_id, names)
            names = []
            state.add_log("chat", "error", f"The pictures of a message could not be kept in {folder}: {exc}")
    try:
        yield again or names
    except BaseException:
        forget_pictures(state, session_id, names)
        raise


def forget_pictures(state: Any, session_id: str, names: list[str] | None) -> None:
    for name in names or ():
        file = picture_file(state, session_id, name)
        if file is not None:
            file.unlink(missing_ok=True)


def picture_file(state: Any, session_id: str, name: Any) -> Path | None:
    """The file of a picture in this chat's folder. The name may come from a client: only one that this app gives."""
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        return None
    folder = session_docs_dir(state, session_id).resolve()
    file = (folder / name).resolve()
    return file if file.parent == folder and file.is_file() else None


def read_pictures(state: Any, session_id: str, *messages: dict[str, Any]) -> list[str]:
    """The pictures of these messages as an engine gets them. One whose file is gone is left out, and the log says so."""
    pictures = []
    for message in messages:
        for name in message.get("images") or []:
            file = picture_file(state, session_id, name)
            try:
                if file is None:
                    raise FileNotFoundError("its file is gone")
                pictures.append(base64.b64encode(file.read_bytes()).decode("ascii"))
            except OSError as exc:
                state.add_log("chat", "warning", f"A picture of a message was not sent to the model: {exc}")
    return pictures


def _smaller(picture: str) -> str:
    """``picture`` with at most ``_AGAIN_SIDE`` pixels a side. The copy is a JPEG, which every engine reads. What is clear
    in the picture gets the colour stored there, as in the engines, which do not know clear either."""
    from PIL import Image, ImageOps  # lazy: only for a chat with pictures

    with Image.open(io.BytesIO(base64.b64decode(picture))) as opened:
        fits = max(opened.size) <= _AGAIN_SIDE
        opened.draft(None, (2 * _AGAIN_SIDE, 2 * _AGAIN_SIDE))  # a JPEG need not be read at its full size
        opened.load()
        if fits:
            return picture
        small = ImageOps.exif_transpose(opened).convert("RGB")
        small.thumbnail((_AGAIN_SIDE, _AGAIN_SIDE))
        out = io.BytesIO()
        small.save(out, format="JPEG", quality=90)
        return base64.b64encode(out.getvalue()).decode("ascii")


def earlier_pictures(state: Any, session_id: str, messages: list[dict[str, Any]], *, new: list[str] = ()) -> list[str]:
    """The pictures of messages sent before, but for those that the ``new`` one has too, each as a smaller copy: in some
    models a photo at its full size is more than 10,000 tokens, which every later question would read again. One that
    cannot be read is left out, so that it does not end every later reply too."""
    pictures = []
    for picture in read_pictures(state, session_id, *messages):
        if picture in new:
            continue
        try:
            pictures.append(_smaller(picture))
        except Exception as exc:  # noqa: BLE001 - Pillow raises many types on a damaged file
            state.add_log("chat", "warning", f"A picture of a message was not sent to the model: {exc}")
    return pictures


def with_last_pictures(state: Any, session_id: str, messages: list[dict[str, Any]], loaded: Any,
                       new: list[str] | None) -> list[dict[str, Any]]:
    """``messages`` with the pictures in the last one that has some (``pictures``: none for a model that cannot see), so
    that a question about them can follow. Not when the ``new`` message has its own: some models take one picture only,
    and an engine that keeps no pictures reads them all again for every question."""
    if new:
        return messages
    at = next((n for n in range(len(messages) - 1, -1, -1) if messages[n].get("images")), None)
    if at is None:
        return messages
    pictures = earlier_pictures(state, session_id, [messages[at]]) if loaded.visionEnabled else []
    return [*messages[:at], {**messages[at], "pictures": pictures}, *messages[at + 1:]]


def copy_pictures(state: Any, from_id: str, to_id: str, messages: list[dict[str, Any]]) -> None:
    """The files of a fork's pictures. A message no longer names one that cannot be copied."""
    target = session_docs_dir(state, to_id)
    for message in messages:
        copied = []
        for name in message.get("images") or []:
            file = picture_file(state, from_id, name)
            try:
                if file is None:
                    raise FileNotFoundError("its file is gone")
                target.mkdir(mode=0o700, parents=True, exist_ok=True)
                shutil.copy2(file, target / name)
                copied.append(name)
            except OSError as exc:
                state.add_log("chat", "warning", f"The fork does not have a picture of a message: {exc}")
        if message.get("images"):
            message["images"] = copied
