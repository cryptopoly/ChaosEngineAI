"""A film cut to its song, back to its song (B1581, B1582): the way back for a project whose writer put the song's
words into shots as spoken lines before the app refused them.

Such a project has lyric copies in ``Shot.lines``, often a voice clip for each, an ambience bed, and shots lengthened
past the beat cut to fit those "lines". ``lyric_lines`` finds the copies: a line whose words follow the song's lyrics
(most of its word pairs are in them); with no lyrics stored, every narrator line. A line typed by hand with other
words stays. The op ``song_lines_out`` takes the copies out with their voice clips and captions, takes the ambience
beds off, and puts back the cut lengths the route works out from the song (``cut_lengths``), in one Undo. A clip
already made longer than its shot is cut at the shot's end and is not counted as changed, so nothing is made again.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pydantic import Field

from backend_service.storyboard.models import Id, Project
from backend_service.storyboard.ops import OpError, _Args, _shot

MATCH = 0.6  # share of a line's word pairs found in the lyrics for it to be a lyric copy
SAME = 0.05  # seconds within which a shot's length is the cut plan's


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower().replace("’", "'").replace("'", ""))


def _pairs(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + 2]) for i in range(len(words) - 1)} if len(words) > 1 else {tuple(words)}


def sung(lyrics: list[str], text: str) -> bool:
    """The line's words follow the lyrics: at least ``MATCH`` of its word pairs are in them."""
    words = _words(text)
    if not words:
        return False
    known: set[tuple[str, ...]] = set()
    flat: list[str] = []
    for line in lyrics:
        flat += _words(line)
    known |= _pairs(flat) | {(w,) for w in flat}
    pairs = _pairs(words)
    return sum(1 for p in pairs if p in known) / len(pairs) >= MATCH


def lyric_lines(project: Project) -> dict[str, list[str]]:
    """``{shot id: [line id]}`` of the lines that copy the song's words (every narrator line when it has no lyrics)."""
    song = project.song
    if song is None:
        return {}
    out: dict[str, list[str]] = {}
    for shot in project.shots:
        ids = [line.id for line in shot.lines
               if (sung(song.lyrics, line.text) if song.lyrics else line.speaker is None)]
        if ids:
            out[shot.id] = ids
    return out


def beds(project: Project) -> list[str]:
    return [clip.id for clip in project.audio if clip.role == "ambience"]


def cut_lengths(project: Project, planned: list[dict[str, Any]], lyric: dict[str, list[str]]) -> dict[str, float]:
    """``{shot id: cut length}`` for the shots whose length moved off the song's cut plan (``planned``: the cut plan's
    shots). {} unless the plan has as many shots and every shot with no lyric line still has its planned length, so a
    project cut another way is never re-cut here."""
    shots = sorted(project.shots, key=lambda s: s.order)
    if not planned or len(planned) != len(shots):
        return {}
    out: dict[str, float] = {}
    for shot, plan in zip(shots, planned):
        want = round(float(plan["seconds"]), 3)
        if abs(float(shot.seconds) - want) <= SAME:
            continue
        if shot.id not in lyric or float(shot.seconds) < want:
            return {}
        out[shot.id] = want
    return out


class SongLinesOut(_Args):
    seconds: dict[Id, float] = Field(default_factory=dict, max_length=500)  # cut lengths put back (``cut_lengths``)


def song_lines_out(p: Project, folder: Path, a: SongLinesOut) -> None:
    from backend_service.storyboard import deps
    from backend_service.storyboard.plan_ops import set_seconds

    if p.song is None:
        raise OpError("This project has no song.")
    for shot_id, value in a.seconds.items():
        if not 0.5 <= value <= 60:
            raise OpError("A shot is 0.5 to 60 s long.")
        _shot(p, shot_id)
    fresh = {s.id for s in p.shots if s.active() is not None and s.active().basis == deps.fingerprint(p, s)}  # type: ignore[union-attr]
    lyric = lyric_lines(p)
    gone = set(beds(p))
    for shot in p.shots:
        ids = set(lyric.get(shot.id, ()))
        if ids:
            gone |= {line.clipId for line in shot.lines if line.id in ids and line.clipId}
            shot.lines = [line for line in shot.lines if line.id not in ids]
    if gone:
        p.audio = [clip for clip in p.audio if clip.id not in gone]
        p.captions = [c for c in p.captions if c.clipId not in gone]
    for shot_id, value in a.seconds.items():
        set_seconds(_shot(p, shot_id), round(float(value), 3))
    for shot in p.shots:  # a clip still as long as its shot is only cut shorter: not made again
        take = shot.active()
        if shot.id in fresh and take is not None and (not take.clip or (take.measuredSeconds or 0) >= shot.seconds - SAME):
            take.basis = deps.fingerprint(p, shot)


def summary(project: Project) -> dict[str, int]:
    """What ``song_lines_out`` would take out: ``lines`` (lyric copies), ``voices`` (their voice clips), ``beds``."""
    lyric = lyric_lines(project)
    voices = sum(1 for shot in project.shots for line in shot.lines
                 if line.id in set(lyric.get(shot.id, ())) and line.clipId and project.clip(line.clipId))
    return {"lines": sum(len(v) for v in lyric.values()), "voices": voices, "beds": len(beds(project))}


SONG_LINE_OPS = {"song_lines_out": (SongLinesOut, song_lines_out, True)}
