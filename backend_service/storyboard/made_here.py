"""Whether anything in a film was generated (VID-06): only then does its export carry the mark "machine generated".

A file is noted when it is put into a project (``Take.generated``, ``AudioSource.generated``). It was made here when it
carries the app's own mark (``helpers/output_metadata``, ``helpers/audio_metadata``, ``voice_clone_safety``), or when it
lies in a library or gallery beside its record: ordinary speech, and music made with its AI tag off, have no mark."""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path

from backend_service.storyboard.models import Project

EDGE = 8 * 1024 * 1024  # the marks sit in a file's first or last part, however long the film in between is
_MARKS = (b"chaosengine:{", b"chaosengine\x00{")


def by_app(path: Path) -> bool:
    return carries_mark(path) or _has_record(path)


def carries_mark(path: Path) -> bool:
    try:
        stat = os.stat(path)
        return _marked(str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return False


@functools.lru_cache(maxsize=1024)
def _marked(path: str, _changed: int, size: int) -> bool:
    with open(path, "rb") as handle:
        data = handle.read(EDGE)
        if size > EDGE:
            handle.seek(max(EDGE, size - EDGE))
            data += handle.read(EDGE)
    return any(mark in data for mark in _MARKS)


def _has_record(path: Path) -> bool:
    """A picture or clip of the galleries, a track, a sound or speech; a recording of the person's own is no such thing."""
    try:
        record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(record, dict) and path.stem in (record.get("artifactId"), record.get("id")) and record.get("kind") != "transcript"


def in_film(project: Project, folder: Path) -> bool | None:
    """Something an export would write now was generated: a picture, a clip, a voice, music, a sound or the logo.
    None while no shot is ready, so there is nothing to say yet."""
    from backend_service.storyboard.timeline import compute_timeline, holds_still

    if project.has_cloned_voice():
        return True
    timeline = compute_timeline(project, ready_only=True)
    if not timeline.shots:
        return None
    for span in timeline.shots:
        shot = project.shot(span.id)
        take = shot.active()  # type: ignore[union-attr]
        file = take.still if holds_still(shot) else take.clip  # type: ignore[union-attr, arg-type]
        if take.origin != "upload" or (carries_mark(folder / file) if take.generated is None else take.generated):  # type: ignore[union-attr, operator]
            return True
    for span in timeline.audio:
        clip = project.clip(span.id)
        made = clip.source.generated  # type: ignore[union-attr]
        if made is None:  # not put in from a file: spoken lines and ambience beds; or put in before this was noted
            made = clip.kind == "voice" or clip.role == "ambience" or carries_mark(folder / clip.source.path)  # type: ignore[union-attr]
        if made:
            return True
    logo = project.brand.logo if project.export.showLogo else None
    return logo is not None and carries_mark(folder / logo.path)
