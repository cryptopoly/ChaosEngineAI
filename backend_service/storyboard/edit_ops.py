"""Editor ops (D0224): bring in the user's own files in one step, and split a shot in two.

Split out of ``ops`` like ``board_ops``; ``ops`` imports this module at its end and registers these ops in ``OPS``.

- ``add_media``: videos, pictures and music files in the order given, one step (one Undo). Each video becomes a shot
  with that clip as its take, each picture a shot that holds the picture on screen (``Shot.holdStill``) for
  ``pictureSeconds``, and each sound file a music clip placed after the music already there. The files are copied
  in (hard linked on the same disk) like every other import, so the user's own files are never changed.
- ``split_shot``: one shot becomes two at a point in its source (a picture: at a second of its length). The second
  shot copies the first (same take, same files) and comes in with a cut.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Annotated

from pydantic import Field

from backend_service.storyboard import media
from backend_service.storyboard.models import MAX_AUDIO, MAX_SHOTS, AudioClip, AudioSource, Id, Project, Shot, Take, Transition, new_id
from backend_service.storyboard.ops import (
    _STAGING,
    MUSIC_FADE_OUT,
    MUSIC_GAIN_DB,
    OpError,
    _Args,
    _generated,
    _import,
    _seconds,
    _shot,
    _source,
)
from backend_service.storyboard.timeline import MIN_SHOT_SECONDS, compute_timeline

MAX_FILES = 100
PICTURE_SECONDS = 3.0
_KINDS = {"image", "video", "audio"}


class AddMedia(_Args):
    paths: list[str] = Field(min_length=1, max_length=MAX_FILES)  # local paths or ``upload:`` handles, in film order
    index: int | None = Field(None, ge=0)  # where the new shots go; the end when absent
    pictureSeconds: float = Field(PICTURE_SECONDS, ge=0.5, le=60)
    # The file names behind ``upload:`` handles (a browser upload has no path), in the same order; titles only.
    names: list[Annotated[str, Field(max_length=255)] | None] | None = Field(None, max_length=MAX_FILES)


class SplitShot(_Args):
    shotId: Id
    at: float = Field(ge=0, le=3600)  # a second in the shot's source (a picture: a second of its length)


def _kind(folder: Path, raw: str) -> str | None:
    staging = getattr(_STAGING, "current", None)
    item = staging.files.get(raw) if staging is not None else None
    try:
        return media.kind_of(item.src if item is not None else _source(folder, raw, _KINDS))
    except media.MediaError as exc:
        raise OpError(str(exc)) from exc


def unreadable(paths: list[str]) -> list[int]:
    """The places in ``paths`` of the files that cannot be read as what they say they are (an empty or damaged video, a
    text named .png), so the Editor adds the others and names these (SF-08). Without the video tools only the first
    bytes and the size are looked at. Nothing is copied."""
    return [i for i, raw in enumerate(paths) if not _readable(raw)]


def too_large(raw: str) -> bool:
    """A local file over the size limit. An upload is stopped at its own limit while it arrives."""
    try:
        return Path(raw).expanduser().stat().st_size > media.MAX_MEDIA_BYTES
    except (OSError, RuntimeError, ValueError):
        return False


def _readable(raw: str) -> bool:
    from backend_service.storyboard import ffmpeg_bin

    try:
        path = media.resolve_source(raw, _KINDS)
        kind = media.kind_of(path)
        if kind == "image":
            from PIL import Image

            with Image.open(path) as picture:
                return min(picture.size) > 0
        return bool(ffmpeg_bin.probe(path)["has_video" if kind == "video" else "has_audio"])
    except (ffmpeg_bin.FfmpegMissing, subprocess.SubprocessError):
        return True  # not known here: the op decides
    except (OSError, ValueError):  # MediaError and "could not read" are ValueErrors; Pillow raises both
        return False


def _title(src_name: str) -> str:
    """A shot's title from a file name: its stem, one printable line, at most 80 characters."""
    stem = Path(src_name).stem
    return "".join(ch for ch in stem if ch.isprintable() and ch not in "\r\n\t").strip()[:80]


def _music_end(p: Project) -> float:
    """Where the music already on the project ends, in film seconds (0 with none)."""
    timeline = compute_timeline(p)
    ends = [span.end for span in timeline.audio if (clip := p.clip(span.id)) is not None and clip.kind == "music"]
    return max(ends, default=0.0)


def add_media(p: Project, folder: Path, a: AddMedia) -> None:
    kinds = [_kind(folder, raw) for raw in a.paths]
    shots_added = sum(1 for k in kinds if k in ("image", "video"))
    if len(p.shots) + shots_added > MAX_SHOTS:
        raise OpError(f"A project holds at most {MAX_SHOTS} shots.")
    if len(p.audio) + (len(kinds) - shots_added) > MAX_AUDIO:
        raise OpError(f"A project holds at most {MAX_AUDIO} sound clips.")
    index = len(p.shots) if a.index is None else min(a.index, len(p.shots))
    music_at = _music_end(p)
    names = list(a.names or [])
    for i, (raw, kind) in enumerate(zip(a.paths, kinds)):
        name = names[i] if i < len(names) and names[i] else None
        if kind == "audio":
            clip_id = new_id("a")
            rel, digest, src = _import(folder, raw, {"audio"}, f"media/audio/{clip_id}")
            seconds = _seconds(folder, rel)
            p.audio.append(AudioClip(
                id=clip_id, kind="music", start=round(music_at, 4), gainDb=MUSIC_GAIN_DB, duck=True,
                fadeOut=MUSIC_FADE_OUT,
                source=AudioSource(path=rel, hash=digest, measuredSeconds=seconds, generated=_generated(folder, rel),
                                   label=_title(name or src.name))))
            music_at += seconds or 0.0
            continue
        shot = Shot(id=new_id("s"), startFrom="upload", status="done")
        take = Take(id=new_id("t"), createdAt=time.time(), origin="upload")
        stem = f"media/{shot.id}/{take.id}"
        if kind == "image":
            take.still, digest, src = _import(folder, raw, {"image"}, f"{stem}/still")
            take.hashes = {"still": digest}
            shot.holdStill = True
            shot.seconds = a.pictureSeconds
        else:
            take.clip, digest, src = _import(folder, raw, {"video"}, f"{stem}/clip")
            take.hashes = {"clip": digest}
            take.measuredSeconds = _seconds(folder, take.clip)
            if take.measuredSeconds:
                shot.seconds = min(60.0, max(0.5, take.measuredSeconds))
        take.generated = _generated(folder, take.clip or take.still)  # type: ignore[arg-type]
        shot.title = _title(name or src.name)
        shot.takes = [take]
        shot.activeTake = take.id
        p.shots.insert(index, shot)
        index += 1


def split_shot(p: Project, folder: Path, a: SplitShot) -> None:
    shot = _shot(p, a.shotId)
    span = compute_timeline(p).shot(shot.id)
    if span is None or not span.ready:
        raise OpError(f"Shot {shot.id} has no clip or picture to split.")
    lo, hi = span.source_in + MIN_SHOT_SECONDS, span.source_out - MIN_SHOT_SECONDS
    if not lo < a.at < hi:
        raise OpError(f"Split inside the shot: between {span.source_in:.2f} s and {span.source_out:.2f} s of its source.")
    second = shot.model_copy(deep=True, update={"id": new_id("s"), "transition": Transition(), "kept": False})
    if shot.holdStill:
        if a.at < 0.5 or span.source_out - a.at < 0.5:
            raise OpError("Each part of a split picture lasts at least 0.5 s.")
        second.seconds = round(span.source_out - a.at, 4)
        shot.seconds = round(a.at, 4)
    else:
        second.trimIn = round(a.at, 4)
        second.trimOut = round(span.source_out, 4)  # where the first part ended (a made clip stays cut back)
        shot.trimOut = round(a.at, 4)
    second = Shot.model_validate(second.model_dump())  # validate the copy (ids, ranges) like any new shot
    p.shots.insert(p.shots.index(shot) + 1, second)


EDIT_OPS = {
    "add_media": (AddMedia, add_media, True),
    "split_shot": (SplitShot, split_shot, True),
}
EDIT_FILE_ARGS = {"add_media": (("paths", {"image", "video", "audio"}),)}
