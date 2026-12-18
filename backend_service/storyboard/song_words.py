"""Where each shot of a film cut to its song sits in the song, and the words sung under it (B1568).

A music video's shots are cut to the song, but the writer was given only their order, so the pictures drifted from the
lyrics (run 1: the whole lyric story was told by 1:30, then told again). The writer now gets, per shot, its time in
the song, the part of the song (intro, verse, chorus, bridge, outro, ``shot_templates._roles``) and the lyric lines
sung under it. The lines are the song's timed lyric captions (``lyrics.make``: by ear or from the sections) when there
are any, else the lyrics spread over the sung sections (``lyrics.by_sections``, no speech-to-text run here).

Times are song seconds. A shot's song time is its place on the planned timeline less where the song's clip starts
(the song at the film's start, as a cut plan lays it, reads the same).
"""

from __future__ import annotations

from typing import Any

MAX_LINES = 2  # lyric lines given per shot
MAX_LINE_CHARS = 90
MIN_OVERLAP = 0.3  # seconds a line must be sung inside a shot to count as under it


def clock(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d}"


def cues(project: Any) -> list[tuple[float, float, str]]:
    """The song's lyric lines as (start, end, text) in song seconds, in time order; [] with no song or no lyrics."""
    from backend_service.storyboard.lyrics import by_sections

    song = project.song
    if song is None:
        return []
    timed = [(float(c.start), float(c.end), c.text) for c in project.captions if song.clipId and c.clipId == song.clipId]
    if timed:
        return sorted(timed)
    if not song.lyrics:
        return []
    return [(float(c["start"]), float(c["end"]), str(c["text"])) for c in by_sections(song, list(song.lyrics))]


def sung(lines: list[tuple[float, float, str]], start: float, end: float) -> list[str]:
    """The lyric lines sung inside [start, end): at least ``MIN_OVERLAP`` seconds of them, or the whole line."""
    out = []
    for a, b, text in lines:
        overlap = min(b, end) - max(a, start)
        if overlap >= min(MIN_OVERLAP, (b - a) * 0.5) and overlap > 0:
            text = " ".join(text.split())
            out.append(text if len(text) <= MAX_LINE_CHARS else text[:MAX_LINE_CHARS].rsplit(" ", 1)[0] + "...")
    return out[:MAX_LINES]


def describe(start: float, end: float, part: str | None, words: list[str], has_lyrics: bool) -> str:
    """'0:29 to 0:33 in the song, verse, sung: "line" / "line"' (or 'no words sung')."""
    text = f"{clock(start)} to {clock(end)} in the song"
    if part:
        text += f", {part}"
    if words:
        text += ", sung: " + " / ".join(f'"{w}"' for w in words)
    elif has_lyrics:
        text += ", no words sung"
    return text


def _offset(project: Any) -> float:
    song = project.song
    clip = project.clip(song.clipId) if song is not None and song.clipId else None
    if clip is None or clip.start is None:
        return 0.0
    return float(clip.start) - float(clip.trimIn)


def _parts(project: Any) -> list[tuple[float, float, str]]:
    from backend_service.storyboard.shot_templates import _roles  # noqa: PLC2701 - the template's own reading

    sections = list(project.song.sections) if project.song is not None else []
    rows = [{"label": s.label, "energy": s.energy} for s in sections]
    return [(s.start, s.end, role) for s, role in zip(sections, _roles(rows))]


def for_shots(project: Any) -> dict[str, str]:
    """Shot id to its place in the song and the words sung under it, for every shot inside the song; {} when the film
    has no song."""
    from backend_service.storyboard.timeline import compute_timeline

    song = project.song
    if song is None:
        return {}
    lines = cues(project)
    parts = _parts(project)
    offset = _offset(project)
    out: dict[str, str] = {}
    for span in compute_timeline(project).shots:
        a, b = span.start - offset, span.end - offset
        if b <= 0 or a >= song.seconds:
            continue
        a, b = max(0.0, a), min(song.seconds, b)
        mid = (a + b) / 2
        part = next((role for s, e, role in parts if s <= mid < e), None)
        out[span.id] = describe(a, b, part, sung(lines, a, b), bool(lines))
    return out
