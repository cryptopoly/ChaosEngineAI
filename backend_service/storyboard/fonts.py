"""The font families installed on this machine: the files burnt-in captions and the title and end cards use.

Reads the family name of every TrueType / OpenType file in the usual font folders of macOS, Windows and Linux
with Pillow (no network, nothing installed). The list is read once per process; a font installed while the
app runs shows after a restart. Families whose names start with "." are system-private on macOS and skipped.

``choose`` picks the family for a text: the first of the wanted ones, the usual fonts of the systems, then any
installed one that has every letter of it (Korean, Thai, Arabic, Hindi, Hebrew, Chinese...).
"""

from __future__ import annotations

import functools
import os
import re
import struct
import sys
import threading
import unicodedata
from pathlib import Path
from typing import NamedTuple

_SUFFIXES = {".ttf", ".otf", ".ttc"}
_MAX_FILES = 4000
_PLAIN_STYLES = {"Regular", "Roman", "Book", "Normal", "Plain", "W3"}
_CACHE: dict[str, str] | None = None
_LOCK = threading.Lock()


def font_dirs() -> list[Path]:
    home = Path.home()
    if sys.platform == "darwin":
        return [Path("/System/Library/Fonts"), Path("/System/Library/Fonts/Supplemental"), Path("/Library/Fonts"),
                home / "Library" / "Fonts"]
    if sys.platform.startswith("win"):
        windir = Path(os.environ.get("WINDIR", "C:\\Windows"))
        local = Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local")))
        return [windir / "Fonts", local / "Microsoft" / "Windows" / "Fonts"]
    return [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), home / ".local" / "share" / "fonts", home / ".fonts"]


def _scan(dirs: list[Path]) -> dict[str, str]:
    from PIL import ImageFont

    families: dict[str, str] = {}
    plain: set[str] = set()  # the families whose upright, normal weight was found: "Arial Bold Italic" sorts before "Arial"
    seen = 0
    for folder in dirs:
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in _SUFFIXES:
                continue
            seen += 1
            if seen > _MAX_FILES:
                return families
            try:
                family, style = ImageFont.truetype(str(path), 12).getname()
            except (OSError, ValueError):
                continue
            if not family or family.startswith(".") or family in plain:
                continue
            if style in _PLAIN_STYLES:
                plain.add(family)
            elif family in families:
                continue
            families[family] = str(path)
    return families


def installed_fonts(dirs: list[Path] | None = None) -> list[str]:
    """Family names, sorted without regard to case."""
    global _CACHE
    if dirs is not None:
        return sorted(_scan(dirs), key=str.casefold)
    with _LOCK:
        if _CACHE is None:
            _CACHE = _scan(font_dirs())
        return sorted(_CACHE, key=str.casefold)


def font_file(family: str) -> str | None:
    """The file of an installed family, for a caption burn-in that needs a path (None when unknown)."""
    installed_fonts()
    return (_CACHE or {}).get(family)


# Tried in this order after the wanted families; one that is not installed is passed over, so one list serves every
# system. Then any other installed family.
_USUAL = (
    "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "Apple SD Gothic Neo", "Malgun Gothic",
    "Thonburi", "Leelawadee UI", "Noto Sans Thai", "Kohinoor Devanagari", "Nirmala UI", "Noto Sans Devanagari",
    "Geeza Pro", "Segoe UI", "Noto Sans Arabic", "Arial Hebrew", "Noto Sans Hebrew", "Arial", "Tahoma",
    "Arial Unicode MS", "DejaVu Sans", "Noto Sans",
)
_PLAIN_NAME = re.compile(r"[A-Za-z0-9 ]{1,64}")  # the family names a caption style may carry (``captions._FONT``)
_NO_GLYPH = "\U0010ffff"  # never a character, so every font draws its "missing" sign for it


class Choice(NamedTuple):
    family: str
    file: str
    missing: str  # what no installed family has: it comes out as empty boxes. The rest is taken from the others


def _drawn(text: str) -> str:
    """Every character of ``text`` that leaves a mark, once, sorted (no spaces, joiners or direction marks)."""
    return "".join(sorted(c for c in set(text) if unicodedata.category(c)[0] not in "CZ" and not "\ufe00" <= c <= "\ufe0f"))


def _letters(text: str) -> str:
    return "".join(c for c in text if unicodedata.category(c)[0] in "LMN")


@functools.lru_cache(maxsize=8192)
def _lacks(path: str, drawn: str) -> str:
    """The characters of ``drawn`` this font file has no glyph for (all of them when it cannot be read)."""
    from PIL import ImageFont

    try:
        font = ImageFont.truetype(path, 24)
        none = font.getmask(_NO_GLYPH)
        box = (none.size, bytes(none))
        return "".join(c for c in drawn if ((mask := font.getmask(c)).size, bytes(mask)) == box)
    except (OSError, ValueError):
        return drawn


def lacks(path: str, text: str) -> str:
    return _lacks(path, _drawn(text))


@functools.lru_cache(maxsize=1)
def _inner_faces(paths: tuple[str, ...]) -> dict[str, str]:
    """The families inside these files that are not a file's first face: on Linux the Japanese, Korean and Chinese
    Noto Sans are one collection, listed as the Japanese one (its letters, drawn the Japanese way)."""
    from PIL import ImageFont

    found: dict[str, str] = {}
    for path in dict.fromkeys(p for p in paths if p.lower().endswith(".ttc")):
        try:
            for index in range(1, 100):
                found.setdefault(ImageFont.truetype(path, 12, index=index).getname()[0] or "", path)
        except (OSError, ValueError):  # no more faces
            pass
    return found


@functools.lru_cache(maxsize=256)
def _choose(drawn: str, wanted: tuple[str, ...]) -> Choice | None:
    installed = _CACHE or {}
    letters = _letters(drawn)
    inner = _inner_faces(tuple(installed.values())) if any(name not in installed for name in wanted) else {}
    order = dict.fromkeys([*wanted, *_USUAL, *sorted(installed, key=str.casefold)])
    best: tuple[str, str] | None = None
    fewest = 0
    for family in order:
        path = installed.get(family) or (inner.get(family) if family in wanted else None)
        if not path or not (family in wanted or _PLAIN_NAME.fullmatch(family)):
            continue
        lacking = len(_lacks(path, letters))
        if best is None or lacking < fewest:
            best, fewest = (family, path), lacking
        if not lacking:
            break
    if best is None:
        return None
    # A letter of a second script or a sign (an arrow, a note) is taken from another font when the text is drawn.
    missing = _lacks(best[1], drawn)
    for path in installed.values():
        if not missing:
            break
        missing = _lacks(path, missing)
    return Choice(*best, missing)


def choose(text: str, *wanted: str | None) -> Choice | None:
    """The installed family to draw ``text`` with: the first of ``wanted`` that has all its letters, else a usual or
    any other installed one that has; with none, the one that lacks the fewest. None when no font was found."""
    installed_fonts()
    return _choose(_drawn(text), tuple(name for name in wanted if name))


@functools.lru_cache(maxsize=64)
def line_height(path: str) -> float:
    """The height of a line in this font for a type size of 1, as libass sizes it (the ascent and descent Windows
    uses): the size it is given is a line's, not the letters'. 1.2 when the file does not say."""
    try:
        with open(path, "rb") as handle:
            def read(at: int, layout: str) -> tuple[int, ...]:
                handle.seek(at)
                return struct.unpack(layout, handle.read(struct.calcsize(layout)))

            start = read(12, ">I")[0] if read(0, ">4s")[0] == b"ttcf" else 0
            tables = {tag: at for tag, _, at, _ in (read(start + 12 + 16 * i, ">4sIII") for i in range(read(start + 4, ">H")[0]))}
            units = read(tables[b"head"] + 18, ">H")[0]
            up, down = read(tables[b"OS/2"] + 74, ">hh")
            return (up + down) / units if units and up + down > 0 else 1.2
    except (OSError, KeyError, struct.error):
        return 1.2
