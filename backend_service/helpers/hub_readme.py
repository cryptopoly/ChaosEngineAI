"""A model card as plain markdown.

Cards mix markdown with HTML (badge rows, link lists). The page renders no HTML at all, so the text and links
inside it are turned into markdown here and every tag is dropped; pictures become their alt text. Fenced and
inline code is left exactly as written.
"""
from __future__ import annotations

import re

_FRONT_MATTER_RE = re.compile(r"\A﻿?---[ \t]*\r?\n.*?\r?\n---[ \t]*(\r?\n|\Z)", re.DOTALL)
_CODE_RE = re.compile(r"(^[ \t]*(`{3,}|~{3,}).*?^[ \t]*\2[ \t]*$|`[^`\n]+`)", re.MULTILINE | re.DOTALL)
_COMMENT_RE = re.compile(r"<!--.*?(-->|\Z)", re.DOTALL)
_DROPPED_RE = re.compile(r"<(script|style|svg|iframe|noscript)\b.*?(</\1\s*>|\Z)", re.DOTALL | re.IGNORECASE)
_IMAGE_RE = re.compile(r"<img\b[^>]*?>", re.IGNORECASE)
_ALT_RE = re.compile(r"""\balt\s*=\s*("([^"]*)"|'([^']*)')""", re.IGNORECASE)
_ANCHOR_RE = re.compile(r"<a\b([^>]*)>(.*?)</a\s*>", re.DOTALL | re.IGNORECASE)
_HREF_RE = re.compile(r"""\bhref\s*=\s*("([^"]*)"|'([^']*)')""", re.IGNORECASE)
_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9-]*(\s[^<>]*)?/?>")
_BLOCK_OPEN_RE = re.compile(r"<(div|ul|ol|table|p|details|center|picture|video)\b", re.IGNORECASE)
_BLOCK_CLOSE_RE = re.compile(r"</(div|ul|ol|table|p|details|center|picture|video)\s*>", re.IGNORECASE)


def _alt(tag: str) -> str:
    found = _ALT_RE.search(tag)
    return (found.group(2) or found.group(3) or "").strip() if found else ""


def _anchor(match: re.Match[str]) -> str:
    inner = _IMAGE_RE.sub(lambda image: _alt(image.group(0)), match.group(2))
    label = " ".join(_TAG_RE.sub(" ", inner).split())
    found = _HREF_RE.search(match.group(1))
    href = (found.group(2) or found.group(3) or "").strip() if found else ""
    if not label:
        return ""
    if re.match(r"https?://", href, re.IGNORECASE) and not re.search(r"[\s()<>]", href):
        return f"[{label.replace('[', '(').replace(']', ')')}]({href}) "
    return f"{label} "


def _plain(text: str) -> str:
    """One stretch of markdown outside code, with its HTML turned into markdown."""
    text = _DROPPED_RE.sub("", _COMMENT_RE.sub("", text))
    text = _ANCHOR_RE.sub(_anchor, text)
    text = _IMAGE_RE.sub(lambda match: _alt(match.group(0)), text)
    lines: list[str] = []
    depth = 0
    for line in text.split("\n"):
        inside = depth > 0
        opened = len(_BLOCK_OPEN_RE.findall(line))
        depth = max(0, depth + opened - len(_BLOCK_CLOSE_RE.findall(line)))
        if not _TAG_RE.search(line):
            # Indented text inside an HTML block is not a code block.
            lines.append(line.lstrip() if inside else line)
            continue
        line = re.sub(r"<li\b[^>]*>", "\n- ", line, flags=re.IGNORECASE)
        line = re.sub(r"<h([1-6])\b[^>]*>", lambda m: "\n" + "#" * int(m.group(1)) + " ", line, flags=re.IGNORECASE)
        line = re.sub(r"<br\s*/?>|</(p|div|h[1-6]|tr|summary|details)\s*>", "\n", line, flags=re.IGNORECASE)
        line = re.sub(r"</t[dh]\s*>", " ", line, flags=re.IGNORECASE)
        lines.extend(part.strip() for part in _TAG_RE.sub("", line).split("\n"))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines))


def readme_markdown(text: str) -> str:
    text = _FRONT_MATTER_RE.sub("", text.replace("\r\n", "\n"))
    pieces: list[str] = []
    end = 0
    for match in _CODE_RE.finditer(text):
        pieces.append(_plain(text[end : match.start()]))
        pieces.append(match.group(0))
        end = match.end()
    pieces.append(_plain(text[end:]))
    return "".join(pieces).strip()
