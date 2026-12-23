"""Whether a program that was stopped had already written its picture to the end."""

from __future__ import annotations

from pathlib import Path

_START = b"\x89PNG\r\n\x1a\n"
_END = b"\x00\x00\x00\x00IEND\xaeB`\x82"  # the last chunk of every PNG: written last, so half a file has none


def is_whole_png(path: Path) -> bool:
    try:
        data = path.read_bytes()
    except OSError:
        return False
    return data.startswith(_START) and data.endswith(_END)
