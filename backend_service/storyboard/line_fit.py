"""Spoken lines that fit their shots (B1525 run fix 5): a shot long enough for its lines, and no two lines at once.

Two pure moves, both read from the project only:

- ``lengths``: a shot whose lines need more time than it has (``LEAD_IN``, each line, ``GAP`` between them and
  ``TAIL`` after the last) is lengthened, up to the speech limit (``shot_checks.MAX_SPEECH_SHOT_SECONDS``, 8 s), and
  only while its clip is still to be made (a made clip has its own length; it is never stretched or slowed). A line
  already spoken counts its measured length, one still to speak an estimate from its words (``estimate_seconds``).
  Do the rest makes this move before the clips; the speech job makes it again with the real lengths.
- ``spaced``: the offsets that keep the lines in film order apart: a line that would start before the line before it
  has ended (plus ``GAP``) waits for it, even when that moves it into the next shot's time. A shot too short for its
  lines (its clip already made, or past 8 s) keeps the speech job's note.

This changes D0248's "no shot is stretched to fit its lines" default: overlapping lines were worse than a longer shot.

A film cut to its song (B1581) is never lengthened here: its shots are cut to the song's beats and the song carries
the words, so ``lengths`` gives nothing and a line typed by hand plays within its shot's own time.
"""

from __future__ import annotations

import math
import re
from typing import Any

from backend_service.storyboard.shot_checks import MAX_SPEECH_SHOT_SECONDS

LEAD_IN = 0.3  # seconds into the shot before its first line (the speech job's own)
GAP = 0.4  # seconds between two lines
TAIL = 0.3  # seconds after a shot's last line before the cut
WORDS_PER_SECOND = 2.6  # the speech voices' pace, a little slow on purpose (a long estimate only lengthens a shot)
PAUSE = 0.25  # seconds a sentence break adds
STEP = 0.5  # a lengthened shot is rounded up to half seconds


def estimate_seconds(text: str) -> float:
    words = len(re.findall(r"[\w'’-]+", text or ""))
    pauses = len(re.findall(r"[.!?;:,]\s+\S", text or ""))
    return round(words / WORDS_PER_SECOND + pauses * PAUSE + 0.2, 2)


def _line_seconds(project: Any, line: Any) -> float:
    clip = project.clip(line.clipId) if line.clipId else None
    if clip is not None and clip.source.measuredSeconds:
        return float(clip.source.measuredSeconds)
    return estimate_seconds(line.text)


def needed(project: Any, shot: Any) -> float:
    """The seconds a shot needs for its lines; 0 when it has none."""
    if not shot.lines:
        return 0.0
    spoken = sum(_line_seconds(project, line) for line in shot.lines)
    return LEAD_IN + spoken + GAP * (len(shot.lines) - 1) + TAIL


def _open(shot: Any, remaking: Any = ()) -> bool:
    """The shot's clip is still to be made (or about to be made again: ``remaking``), so its length can still change."""
    if shot.locked or shot.startFrom == "upload" or shot.holdStill:
        return False
    if shot.id in remaking:
        return True
    take = shot.active()
    return take is None or not take.clip


def song_driven(project: Any) -> bool:
    """The film has a song attached (B1581): the song sings the words and its beats set the shots' lengths."""
    return getattr(project, "song", None) is not None


def lengths(project: Any, remaking: Any = ()) -> dict[str, float]:
    """``{shot id: new seconds}`` for the open shots whose lines need more time, up to the speech limit. ``remaking``:
    ids of shots whose clip a batch is about to make again, which count as open. Nothing for a film cut to its song."""
    out: dict[str, float] = {}
    if song_driven(project):
        return out
    for shot in project.shots:
        want = needed(project, shot)
        if want <= shot.seconds + 0.05 or not _open(shot, remaking):
            continue
        seconds = min(MAX_SPEECH_SHOT_SECONDS, math.ceil(want / STEP) * STEP)
        if seconds > shot.seconds + 0.01:
            out[shot.id] = seconds
    return out


def spaced(project: Any) -> dict[str, float]:
    """``{audio clip id: new anchor offset}`` for the spoken lines that would start before the line before them ends
    (plus ``GAP``). Lines are taken in film order: by shot, then their order in the shot."""
    from backend_service.storyboard.clip_lines import carried
    from backend_service.storyboard.timeline import compute_timeline

    timeline = compute_timeline(project)
    out: dict[str, float] = {}
    last_end = -math.inf
    for shot in sorted(project.shots, key=lambda s: s.order):
        span = timeline.shot(shot.id)
        if span is None:
            continue
        for line in shot.lines:
            clip = project.clip(line.clipId) if line.clipId and not carried(shot, line) else None
            if clip is None or clip.anchor is None or clip.anchor.shotId != shot.id or clip.status == "missing":
                continue
            start = span.start + clip.anchor.offset
            if start < last_end + GAP - 1e-3:
                start = last_end + GAP
                out[clip.id] = round(start - span.start, 3)
            last_end = start + float(clip.source.measuredSeconds or 0.0)
    return out


OVER_SHOT = 0.5  # seconds a shot's lines may run into the next shot before it is worth saying


def late(project: Any, timeline: Any = None) -> dict[str, Any]:
    """The spoken lines that still do not fit (D0257): ``pastShot``, the ids of the shots whose lines end more than
    ``OVER_SHOT`` after the shot ends (in film order); ``pastEnd``, how many lines end after the film ends;
    ``cutSeconds``, how much speech the export cuts off at the end."""
    from backend_service.storyboard.clip_lines import carried
    from backend_service.storyboard.timeline import compute_timeline

    timeline = timeline or compute_timeline(project)
    past_shot: list[str] = []
    past_end, cut = 0, 0.0
    for shot in sorted(project.shots, key=lambda s: s.order):
        span = timeline.shot(shot.id)
        if span is None:
            continue
        over = False
        for line in shot.lines:
            clip = project.clip(line.clipId) if line.clipId and not carried(shot, line) else None
            if clip is None or clip.anchor is None or clip.anchor.shotId != shot.id or clip.status == "missing":
                continue
            start = span.start + clip.anchor.offset
            end = start + float(clip.source.measuredSeconds or 0.0)
            over = over or end > span.end + OVER_SHOT
            if end > timeline.total + 0.05:
                past_end += 1
                cut += end - max(start, timeline.total)
        if over:
            past_shot.append(shot.id)
    return {"pastShot": past_shot, "pastEnd": past_end, "cutSeconds": round(cut, 1)}
