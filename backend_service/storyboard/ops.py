"""Named edit operations on a project, shared by the HTTP routes and the agent tools.

Each op has a strict pydantic argument model and a function that changes the project in place; the store
runs it under the project lock with the caller's ``revision`` and records it in the history. Imports copy
the file into ``media/`` (hard link on the same disk) with a sha256 and a measured duration, so the
project never depends on a Studio output staying where it was. The copy, the hash and the probe run
before the lock is taken (``cache/incoming``); under the lock the op only renames the staged file into
place, and a refusal or a revision conflict removes whatever was staged or placed.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend_service.storyboard import audio_level, deps, made_here, media
from backend_service.storyboard.models import (
    SONG_SHOT_NATIVE_SOUND_DB,
    Anchor,
    AudioClip,
    AudioSource,
    Caption,
    Defaults,
    ExportSettings,
    Id,
    Line,
    MAX_CAPTIONS,
    Project,
    Prompt,
    Shot,
    Take,
    Transition,
    new_id,
)
from backend_service.storyboard.store import ProjectStore, StoreError


class OpError(StoreError):
    """A readable refusal of one op."""


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- argument models ----
class EditProject(_Args):
    name: Line | None = Field(None, min_length=1)
    defaults: dict[str, Any] | None = None
    export: dict[str, Any] | None = None


class ShotFields(_Args):
    title: Line | None = None
    stillPrompt: Prompt | None = None
    motionPrompt: Prompt | None = None
    referenceImages: list[Id] | None = Field(None, max_length=8)
    castOut: list[Id] | None = Field(None, max_length=50)  # inEveryShot characters this shot leaves out (B1309)
    startFrom: Literal["generate", "upload", "previous-shot", "text"] | None = None
    seconds: float | None = Field(None, ge=0.5, le=60)
    seed: int | None = Field(None, ge=0, le=2**31 - 1)
    trimIn: float | None = Field(None, ge=0, le=3600)
    trimOut: float | None = Field(None, ge=0, le=3600)
    speed: float | None = Field(None, ge=0.25, le=4.0)
    transition: Transition | None = None
    nativeSoundDb: float | None = Field(None, ge=-60, le=12)
    vocalStart: float | None = Field(None, ge=0, le=3600)  # lip sync: where in the vocal the clip starts (FU-373)
    vocalSinging: bool | None = None
    vocalTakes: int | None = Field(None, ge=1, le=4)
    lines: list[dict[str, Any]] | None = Field(None, max_length=6)  # spoken lines {speaker, text} (B1489, voice_ops)
    keepClipMusic: bool | None = None  # play the clip's own sound although music was found in it (B1491)


class AddShot(ShotFields):
    index: int | None = Field(None, ge=0)


class EditShot(ShotFields):
    shotId: Id


class ShotRef(_Args):
    shotId: Id


class Reorder(_Args):
    order: list[Id] = Field(max_length=500)


class Lock(_Args):
    shotId: Id
    locked: bool = True


class PickTake(_Args):
    shotId: Id
    takeId: Id


class MarkRedo(_Args):
    shotId: Id
    redo: bool = True


class SetKept(_Args):
    shotId: Id
    kept: bool = True


class ImportTake(_Args):
    shotId: Id
    clip: str | None = Field(None, max_length=4096)
    still: str | None = Field(None, max_length=4096)


class SetEndImage(_Args):
    shotId: Id
    image: str | None = Field(None, max_length=4096)  # an upload handle, an output file or a project file; empty clears it


class SetVocalClip(_Args):
    shotId: Id
    audio: str | None = Field(None, max_length=4096)  # a WAV or FLAC path, upload handle or project file; empty clears it


class Relink(_Args):
    id: Id
    path: str = Field(min_length=1, max_length=4096)


# The gain a new voice lane starts with when its file cannot be measured (FU-216). A measurable file gets the gain
# that brings its RMS to a target instead (audio_level, FU-218).
VOICE_GAIN_DB = audio_level.FALLBACK_GAIN_DB
# A new music bed starts 6 dB down so narration clears it even where the music is not ducked (FU-218: a quiet
# narration file could not reach 6 dB over the bed outside its window with any allowed voice gain). The export
# loudness step lifts a music-only film back to its target, so nothing gets quieter in the finished file.
MUSIC_GAIN_DB = -6.0
MUSIC_FADE_OUT = 2.0  # music fades out over the film's last two seconds when it runs past the end


class AudioFields(_Args):
    anchor: Anchor | None = None
    start: float | None = Field(None, ge=0, le=3600)
    trimIn: float | None = Field(None, ge=0, le=3600)
    trimOut: float | None = Field(None, ge=0, le=3600)
    gainDb: float | None = Field(None, ge=-60, le=12)
    fadeIn: float | None = Field(None, ge=0, le=60)
    fadeOut: float | None = Field(None, ge=0, le=60)
    duck: bool | None = None
    loop: bool | None = None
    label: Line | None = None


class AddAudio(AudioFields):
    kind: Literal["music", "sfx", "voice", "import"]
    path: str = Field(min_length=1, max_length=4096)
    clonedVoice: bool = False


class EditAudio(AudioFields):
    clipId: Id


class ClipRef(_Args):
    clipId: Id


class CueArg(_Args):
    start: float = Field(ge=0, le=36000)
    end: float = Field(ge=0, le=36000)
    text: str = Field(min_length=1, max_length=500)


class SetCaptions(_Args):
    """Replace the captions of one audio clip (``clipId``) or the timeline's own captions (no ``clipId``)."""

    clipId: Id | None = None
    cues: list[CueArg] = Field(max_length=500)


class AddCaption(_Args):
    start: float = Field(ge=0, le=36000)
    end: float = Field(ge=0, le=36000)
    text: str = Field(min_length=1, max_length=500)
    clipId: Id | None = None


class EditCaption(_Args):
    captionId: Id
    start: float | None = Field(None, ge=0, le=36000)
    end: float | None = Field(None, ge=0, le=36000)
    text: str | None = Field(None, min_length=1, max_length=500)


class CaptionRef(_Args):
    captionId: Id


# ---- helpers ----
def _shot(project: Project, shot_id: str) -> Shot:
    shot = project.shot(shot_id)
    if shot is None:
        # Every id, numbered in film order: Keep going names shots by number ("shot 7-10"), and a model that saw
        # only those numbers sent "7-10", "shot-7", "s7" as ids (2026-11-24). An error is never cut in Chat.
        ids = ", ".join(f"{n}={s.id}" for n, s in enumerate(sorted(project.shots, key=lambda s: s.order), start=1))
        raise OpError(f"Unknown shot '{shot_id}'. shot_id is a shot's id, not its number"
                      + (f"; this project's shots in order (number=id): {ids}." if ids else "; the project has no shots."))
    return shot


def _clip(project: Project, clip_id: str) -> AudioClip:
    clip = project.clip(clip_id)
    if clip is None:
        ids = ", ".join(f"{c.id} ({c.kind})" for c in project.audio)
        raise OpError(f"Unknown audio clip '{clip_id}'." + (f" This project's audio clips: {ids}." if ids
                                                            else " The project has no audio clips."))
    return clip


def _set_fields(target: BaseModel, args: BaseModel, skip: set[str]) -> None:
    for key in args.model_fields_set - skip:
        try:
            setattr(target, key, getattr(args, key))
        except ValidationError as exc:
            raise OpError(f"{key}: {exc.errors()[0]['msg']}") from exc


@dataclass
class _Staged:
    src: Path
    path: Path
    digest: str
    seconds: float | None
    generated: bool = False  # made by this app (``made_here``)
    level: audio_level.Level | None = None  # a new voice lane's file, measured before the lock (FU-218)


@dataclass
class _Staging:
    """Files an op will import, copied, hashed and measured before the project lock is taken."""

    files: dict[str, _Staged] = field(default_factory=dict)  # raw argument -> staged file not yet used
    placed: dict[str, _Staged] = field(default_factory=dict)  # project-relative path -> what was moved there

    def drop_unused(self) -> None:
        for item in self.files.values():
            item.path.unlink(missing_ok=True)
        self.files.clear()

    def undo(self, folder: Path) -> None:
        """The op or its commit failed: remove the staged files and those already moved into ``media/``."""
        self.drop_unused()
        for rel in self.placed:
            try:
                media.inside(folder, rel).unlink(missing_ok=True)
            except (media.MediaError, OSError):
                pass


_STAGING = threading.local()

# op -> (argument field, kinds it may be) for every file the op imports
_FILE_ARGS: dict[str, tuple[tuple[str, set[str]], ...]] = {
    "add_reference": (("image", {"image"}), ("images", {"image"})),
    "edit_reference": (("image", {"image"}), ("addImage", {"image"})),
    "import_take": (("still", {"image"}), ("clip", {"video"})),
    "set_end_image": (("image", {"image"}),),
    "set_vocal_clip": (("audio", {"audio"}),),
    "relink": (("path", {"image", "video", "audio"}),),
    "add_audio": (("path", {"audio", "video"}),),
}


def _stage(op: str, parsed: Any, folder: Path) -> _Staging:
    staging = _Staging()
    try:
        for name, allowed in _FILE_ARGS.get(op, ()):
            value = getattr(parsed, name, None)
            for raw in value if isinstance(value, list) else [value]:
                if raw and raw not in staging.files:
                    _stage_one(staging, folder, raw, allowed, measure=_starts_a_voice_lane(op, parsed))
    except media.MediaError as exc:
        staging.undo(folder)
        raise OpError(str(exc)) from exc
    except BaseException:
        staging.undo(folder)
        raise
    return staging


def _source(folder: Path, raw: str, allowed: set[str]) -> Path:
    """A file to import: a local path or ``upload:`` handle, or a ``media/`` path inside this project (a shot
    still used as a reference picture)."""
    if raw.startswith("media/"):
        return media.resolve_source(str(media.inside(folder, raw)), allowed)
    return media.resolve_source(raw, allowed)


def _starts_a_voice_lane(op: str, parsed: Any) -> bool:
    return op == "add_audio" and parsed.kind == "voice" and parsed.gainDb is None


def _stage_one(staging: "_Staging", folder: Path, raw: str, allowed: set[str], measure: bool = False) -> None:
    src = _source(folder, raw, allowed)
    path = media.stage(folder, src)
    staging.files[raw] = _Staged(src, path, "", None)
    staging.files[raw].digest = media.sha256_file(path)
    staging.files[raw].generated = made_here.by_app(src)
    if media.kind_of(src) in ("video", "audio"):
        staging.files[raw].seconds = media.probe_seconds(path)
    if measure:
        staging.files[raw].level = audio_level.measure(path)


def _import(folder: Path, raw: str, allowed: set[str], rel_stem: str) -> tuple[str, str, Path]:
    """Copy a source file in; returns (project-relative path, sha256, real source path)."""
    staging: _Staging | None = getattr(_STAGING, "current", None)
    item = staging.files.get(raw) if staging is not None else None
    try:
        if item is None:
            src = _source(folder, raw, allowed)
            rel = f"{rel_stem}{src.suffix.lower()}"
            return rel, media.ingest(folder, src, rel), src
        if media.kind_of(item.src) not in allowed:
            raise media.MediaError(f"'{item.src.suffix or 'no extension'}' is not a {' or '.join(sorted(allowed))} file: {item.src.name}")
        rel = f"{rel_stem}{item.src.suffix.lower()}"
        media.adopt(folder, item.path, rel)
        assert staging is not None
        del staging.files[raw]
        staging.placed[rel] = item
        return rel, item.digest, item.src
    except media.MediaError as exc:
        raise OpError(str(exc)) from exc


def _seconds(folder: Path, rel: str) -> float | None:
    staging: _Staging | None = getattr(_STAGING, "current", None)
    if staging is not None and rel in staging.placed:
        return staging.placed[rel].seconds
    return media.probe_seconds(media.inside(folder, rel))


def _generated(folder: Path, rel: str) -> bool:
    staging: _Staging | None = getattr(_STAGING, "current", None)
    if staging is not None and rel in staging.placed:
        return staging.placed[rel].generated
    return made_here.by_app(media.inside(folder, rel))


# ---- ops ----
def edit_project(p: Project, folder: Path, a: EditProject) -> None:
    if a.name is not None:
        p.name = a.name
    try:
        if a.defaults is not None:
            from backend_service.storyboard.formats import apply_aliases

            change = apply_aliases(a.defaults)
            merged = {**p.defaults.model_dump(), **change}
            if ({"exportPreset", "resolution"} & change.keys()) and not {"width", "height"} <= change.keys():
                merged.pop("width"), merged.pop("height")  # the new format decides the size
            p.defaults = Defaults.model_validate(merged)
        if a.export is not None:
            merged = {**p.export.model_dump(), **a.export}
            if isinstance(a.export.get("aiLabel"), dict):
                merged["aiLabel"] = {**p.export.aiLabel.model_dump(), **a.export["aiLabel"]}
            if isinstance(a.export.get("colour"), dict):
                merged["colour"] = {**p.export.colour.model_dump(), **a.export["colour"]}
            if isinstance(a.export.get("sound"), dict):
                merged["sound"] = {**p.export.sound.model_dump(), **a.export["sound"]}
            p.export = ExportSettings.model_validate(merged)
    except ValidationError as exc:
        first = exc.errors()[0]
        raise OpError(f"{'.'.join(str(x) for x in first['loc'])}: {first['msg']}") from exc


# The character and place ops live in ref_ops; imported here, after the helpers they use, and re-exported.
from backend_service.storyboard.ref_ops import (  # noqa: E402
    AddReference,
    EditReference,
    RemoveReference,
    add_reference,
    edit_reference,
    remove_reference,
)


def _check_refs(p: Project, ids: list[str] | None) -> None:
    for ref_id in ids or []:
        if p.reference(ref_id) is None:
            known = ", ".join(f"{r.id} ({r.name})" for r in p.references.all())
            raise OpError(f"Unknown reference '{ref_id}'. "
                          + (f"This project's references: {known}." if known else "Add it to the project references first."))


def _check_cast_out(p: Project, ids: list[str] | None) -> None:
    """``castOut`` names characters (B1309): a place or style is never in every shot, so it cannot be left out."""
    _check_refs(p, ids)
    characters = {r.id for r in p.references.characters}
    wrong = [i for i in ids or [] if i not in characters]
    if wrong:
        raise OpError(f"castOut lists characters only; '{wrong[0]}' is a place or style.")


def _tidy_cast(shot: Shot, a: ShotFields) -> None:
    from backend_service.storyboard.cast import tidy

    tidy(shot, cast_out_wins="castOut" in a.model_fields_set)


def _check_trims(shot: Shot, a: ShotFields) -> None:
    """A clip's start and end cannot cross (VID-14): the timeline would play the whole clip instead. Asked only when a
    trim is being set, so a clip crossed in an older project can still be edited."""
    from backend_service.storyboard.timeline import MIN_SHOT_SECONDS, holds_still

    if not {"trimIn", "trimOut"} & a.model_fields_set or holds_still(shot):
        return
    take = shot.active()
    ends = [s for s in (shot.trimOut, take.measuredSeconds if take is not None else None) if s is not None]
    if ends and min(ends) - shot.trimIn < MIN_SHOT_SECONDS:
        raise OpError(f"A clip has to start before it ends: a start at {shot.trimIn:g} s and an end at {min(ends):g} s "
                      "leave nothing of it.")


def add_shot(p: Project, folder: Path, a: AddShot) -> None:
    _check_refs(p, a.referenceImages)
    _check_cast_out(p, a.castOut)
    shot = Shot(id=new_id("s"))
    if p.song is not None:
        shot.nativeSoundDb = SONG_SHOT_NATIVE_SOUND_DB
    _set_fields(shot, a, {"index", "lines"})
    _check_trims(shot, a)
    _tidy_cast(shot, a)
    _lines(p, shot, a)
    index = len(p.shots) if a.index is None else min(a.index, len(p.shots))
    p.shots.insert(index, shot)


def edit_shot(p: Project, folder: Path, a: EditShot) -> None:
    _check_refs(p, a.referenceImages)
    _check_cast_out(p, a.castOut)
    shot = _shot(p, a.shotId)
    _set_fields(shot, a, {"shotId", "lines"})
    _check_trims(shot, a)
    _tidy_cast(shot, a)
    _lines(p, shot, a)


def _lines(p: Project, shot: Shot, a: ShotFields) -> None:
    if a.lines is None:
        return
    from backend_service.storyboard.voice_ops import LineArg, apply_lines

    try:
        parsed = [LineArg.model_validate(item) for item in a.lines]
    except ValidationError as exc:
        first = exc.errors()[0]
        raise OpError(f"lines: {'.'.join(str(x) for x in first['loc'])}: {first['msg']}") from exc
    apply_lines(p, shot, parsed)


def remove_shot(p: Project, folder: Path, a: ShotRef) -> None:
    from backend_service.storyboard.timeline import compute_timeline

    _shot(p, a.shotId)
    span = compute_timeline(p).shot(a.shotId)
    for clip in p.audio:  # anchored sound stays where it was in the film
        if clip.anchor is not None and clip.anchor.shotId == a.shotId:
            start = max(0.0, (span.start if span else 0.0) + clip.anchor.offset)
            clip.anchor = None
            clip.start = start
    index = next(i for i, s in enumerate(p.shots) if s.id == a.shotId)
    before = p.shots[index - 1].id if index > 0 else None
    for clip in p.audio:  # an ambience bed that ended with this shot now ends with the one before it (B1491)
        if clip.untilShot == a.shotId:
            clip.untilShot = before
    p.shots = [s for s in p.shots if s.id != a.shotId]  # media stays on disk for undo


def reorder(p: Project, folder: Path, a: Reorder) -> None:
    if sorted(a.order) != sorted(s.id for s in p.shots):
        raise OpError("order must list every shot id exactly once.")
    by_id = {s.id: s for s in p.shots}
    p.shots = [by_id[i] for i in a.order]


def lock(p: Project, folder: Path, a: Lock) -> None:
    _shot(p, a.shotId).locked = a.locked


def pick_take(p: Project, folder: Path, a: PickTake) -> None:
    shot = _shot(p, a.shotId)
    if shot.take(a.takeId) is None:
        takes = ", ".join(t.id for t in shot.takes)
        raise OpError(f"Shot {a.shotId} has no take '{a.takeId}'." + (f" Its takes: {takes}." if takes else " It has no takes."))
    shot.activeTake = a.takeId
    shot.status = "done"
    deps.note_pick(p, shot, shot.active())  # type: ignore[arg-type]
    owned = {t.id for t in shot.takes}  # the owner's own pick: the writer's mark on this shot goes
    if any(i in owned for i in p.flow.writerPicks):
        p.flow.writerPicks = [i for i in p.flow.writerPicks if i not in owned]


def mark_redo(p: Project, folder: Path, a: MarkRedo) -> None:
    _shot(p, a.shotId).redo = a.redo


def set_kept(p: Project, folder: Path, a: SetKept) -> None:
    """Choose a shot for the final pass (or take it out again)."""
    _shot(p, a.shotId).kept = a.kept


def import_take(p: Project, folder: Path, a: ImportTake) -> None:
    if not a.clip and not a.still:
        raise OpError("Give a clip, a still or both.")
    shot = _shot(p, a.shotId)
    take = Take(id=new_id("t"), createdAt=time.time(), origin="upload")
    stem = f"media/{shot.id}/{take.id}"
    if a.still:
        take.still, digest, _ = _import(folder, a.still, {"image"}, f"{stem}/still")
        take.hashes = {**take.hashes, "still": digest}
    if a.clip:
        take.clip, digest, _ = _import(folder, a.clip, {"video"}, f"{stem}/clip")
        take.hashes = {**take.hashes, "clip": digest}
        take.measuredSeconds = _seconds(folder, take.clip)
    take.generated = _generated(folder, take.clip or take.still)  # type: ignore[arg-type]
    shot.takes.append(take)
    shot.activeTake = take.id
    shot.status = "done"
    shot.redo = False


def set_end_image(p: Project, folder: Path, a: SetEndImage) -> None:
    """The picture a clip should end on (LTX-2 models take one; the others refuse a shot that has it)."""
    shot = _shot(p, a.shotId)
    if not a.image:
        shot.endImage = None
        return
    stamp = int(time.time() * 1000)
    shot.endImage, _digest, _src = _import(folder, a.image, {"image"}, f"media/{shot.id}/end-{stamp}")


def set_vocal_clip(p: Project, folder: Path, a: SetVocalClip) -> None:
    """The vocal a lip-sync clip follows (D-103): WAV or FLAC, copied into the shot's media; empty clears it."""
    shot = _shot(p, a.shotId)
    if not a.audio:
        shot.vocalClip = None
        shot.vocalStart = 0.0
        return
    from backend_service.lipsync_runtime import AUDIO_EXTENSIONS

    stamp = int(time.time() * 1000)
    rel, _digest, _src = _import(folder, a.audio, {"audio"}, f"media/{shot.id}/vocal-{stamp}")
    if Path(rel).suffix not in AUDIO_EXTENSIONS:
        raise OpError("A vocal clip is a WAV or FLAC file.")  # the op fails, so the copied file is removed again
    shot.vocalClip = rel


def relink(p: Project, folder: Path, a: Relink) -> None:
    shot, clip = p.shot(a.id), p.clip(a.id)
    if shot is None and clip is None:
        raise OpError(f"Unknown shot or audio clip '{a.id}'.")
    stamp = int(time.time() * 1000)
    if clip is not None:
        rel, digest, _ = _import(folder, a.path, {"audio", "video"}, f"media/audio/{clip.id}-{stamp}")
        clip.source = AudioSource(**{**clip.source.model_dump(), "path": rel, "hash": digest,
                                     "measuredSeconds": _seconds(folder, rel), "generated": _generated(folder, rel)})
        clip.status = "ok"
        return
    assert shot is not None
    take = shot.active()
    if take is None:
        raise OpError(f"Shot {a.id} has no take to relink; import one instead.")
    try:
        kind = media.kind_of(media.resolve_source(a.path, {"image", "video"}))
    except media.MediaError as exc:
        raise OpError(str(exc)) from exc
    stem = f"media/{shot.id}/{take.id}"
    if kind == "video":
        take.clip, digest, _ = _import(folder, a.path, {"video"}, f"{stem}/clip-{stamp}")
        take.hashes = {**take.hashes, "clip": digest}
        take.measuredSeconds = _seconds(folder, take.clip)
    else:
        take.still, digest, _ = _import(folder, a.path, {"image"}, f"{stem}/still-{stamp}")
        take.hashes = {**take.hashes, "still": digest}
    if kind == "video" or not take.clip:  # the file the film shows
        take.generated = _generated(folder, take.clip or take.still)  # type: ignore[arg-type]
    shot.status = "done"


def _position(clip_fields: AudioFields) -> None:
    if clip_fields.anchor is not None and clip_fields.start is not None:
        raise OpError("Give an anchor or a start, not both.")


def _voice_gain(folder: Path, rel: str) -> float:
    """The starting gain of a new voice lane, from the level measured while the file was staged (or now, when it was not)."""
    staging: _Staging | None = getattr(_STAGING, "current", None)
    if staging is not None and rel in staging.placed:
        return audio_level.gain_for(staging.placed[rel].level)
    return audio_level.voice_gain_db(media.inside(folder, rel))


def add_audio(p: Project, folder: Path, a: AddAudio) -> None:
    _position(a)
    if a.anchor is not None:
        _shot(p, a.anchor.shotId)
    clip_id = new_id("a")
    rel, digest, _ = _import(folder, a.path, {"audio", "video"}, f"media/audio/{clip_id}")
    from backend_service import voice_clone_safety  # noqa: PLC0415

    # A clip carrying the cloned-voice tag is always marked, whatever the caller said (D-28 / D-47).
    cloned = a.clonedVoice or bool((voice_clone_safety.read_wav_tag(folder / rel) or {}).get("clonedVoice"))
    source = AudioSource(path=rel, hash=digest, measuredSeconds=_seconds(folder, rel),
                         clonedVoice=cloned, generated=_generated(folder, rel), label=a.label or "")
    # A new music clip ducks under the narration unless the caller says duck: false (FU-212), and a new voice clip
    # starts louder by what its own level needs so the narration sits clearly over the ducked bed (FU-216, FU-218);
    # explicit values win and a clip that is already in a project keeps what it has.
    clip = AudioClip(id=clip_id, kind=a.kind, source=source, anchor=a.anchor,
                     start=a.start if a.anchor is None else None, duck=a.kind == "music",
                     # A quarter of a short sting, so it is never faded whole.
                     fadeOut=min(MUSIC_FADE_OUT, (source.measuredSeconds or 0.0) / 4) if a.kind == "music" else 0.0,
                     gainDb=_voice_gain(folder, rel) if a.kind == "voice" and a.gainDb is None
                     else MUSIC_GAIN_DB if a.kind == "music" and a.gainDb is None else 0.0)
    if clip.anchor is None and clip.start is None:
        clip.start = 0.0
    _set_fields(clip, a, {"kind", "path", "clonedVoice", "label", "anchor", "start"})
    p.audio.append(clip)


def edit_audio(p: Project, folder: Path, a: EditAudio) -> None:
    _position(a)
    clip = _clip(p, a.clipId)
    if a.anchor is not None:
        _shot(p, a.anchor.shotId)
        clip.start = None
        clip.anchor = a.anchor
    elif "start" in a.model_fields_set and a.start is not None:
        clip.anchor = None
        clip.start = a.start
    if a.label is not None:
        clip.source = AudioSource(**{**clip.source.model_dump(), "label": a.label})
    _set_fields(clip, a, {"clipId", "anchor", "start", "label"})


def remove_audio(p: Project, folder: Path, a: ClipRef) -> None:
    _clip(p, a.clipId)
    p.audio = [c for c in p.audio if c.id != a.clipId]
    p.captions = [c for c in p.captions if c.clipId != a.clipId]


def _caption(p: Project, caption_id: str) -> Caption:
    caption = next((c for c in p.captions if c.id == caption_id), None)
    if caption is None:
        ids = ", ".join(c.id for c in p.captions[:20]) + (f" and {len(p.captions) - 20} more" if len(p.captions) > 20 else "")
        raise OpError(f"Unknown caption '{caption_id}'." + (f" This project's captions: {ids}." if ids else " The project has no captions."))
    return caption


def _new_caption(p: Project, clip_id: str | None, start: float, end: float, text: str) -> Caption:
    if clip_id is not None:
        _clip(p, clip_id)
    try:
        return Caption(id=new_id("c"), clipId=clip_id, start=start, end=end, text=text)
    except ValidationError as exc:
        raise OpError(f"caption: {exc.errors()[0]['msg']}") from exc


def set_captions(p: Project, folder: Path, a: SetCaptions) -> None:
    fresh = [_new_caption(p, a.clipId, cue.start, cue.end, cue.text) for cue in a.cues]
    kept = [c for c in p.captions if c.clipId != a.clipId]
    if len(kept) + len(fresh) > MAX_CAPTIONS:
        raise OpError(f"At most {MAX_CAPTIONS} captions per film.")
    p.captions = kept + fresh


def add_caption(p: Project, folder: Path, a: AddCaption) -> None:
    if len(p.captions) >= MAX_CAPTIONS:
        raise OpError(f"At most {MAX_CAPTIONS} captions per film.")
    p.captions = [*p.captions, _new_caption(p, a.clipId, a.start, a.end, a.text)]


def edit_caption(p: Project, folder: Path, a: EditCaption) -> None:
    caption = _caption(p, a.captionId)
    changes = {k: getattr(a, k) for k in ("start", "end", "text") if getattr(a, k) is not None}
    try:
        updated = Caption(**{**caption.model_dump(), **changes})
    except ValidationError as exc:
        raise OpError(f"caption: {exc.errors()[0]['msg']}") from exc
    p.captions = [updated if c.id == a.captionId else c for c in p.captions]


def remove_caption(p: Project, folder: Path, a: CaptionRef) -> None:
    _caption(p, a.captionId)
    p.captions = [c for c in p.captions if c.id != a.captionId]


# name -> (argument model, change function, reversible)
OPS: dict[str, tuple[type[_Args], Callable[[Project, Path, Any], None], bool]] = {
    "edit_project": (EditProject, edit_project, True),
    "add_reference": (AddReference, add_reference, True),
    "edit_reference": (EditReference, edit_reference, True),
    "remove_reference": (RemoveReference, remove_reference, True),
    "add_shot": (AddShot, add_shot, True),
    "edit_shot": (EditShot, edit_shot, True),
    "remove_shot": (ShotRef, remove_shot, True),
    "reorder": (Reorder, reorder, True),
    "lock": (Lock, lock, True),
    "pick_take": (PickTake, pick_take, True),
    "mark_redo": (MarkRedo, mark_redo, True),
    "set_kept": (SetKept, set_kept, True),
    "import_take": (ImportTake, import_take, True),
    "set_end_image": (SetEndImage, set_end_image, True),
    "set_vocal_clip": (SetVocalClip, set_vocal_clip, True),
    "relink": (Relink, relink, False),
    "add_audio": (AddAudio, add_audio, True),
    "edit_audio": (EditAudio, edit_audio, True),
    "remove_audio": (ClipRef, remove_audio, True),
    "set_captions": (SetCaptions, set_captions, True),
    "add_caption": (AddCaption, add_caption, True),
    "edit_caption": (EditCaption, edit_caption, True),
    "remove_caption": (CaptionRef, remove_caption, True),
}


# The plan and brand ops (S8, S15) live in plan_ops; imported here, after the helpers they use, and registered.
from backend_service.storyboard.plan_ops import PLAN_OPS  # noqa: E402

OPS.update(PLAN_OPS)

# The song ops (S-M1) live in song_ops, registered the same way.
from backend_service.storyboard.song_ops import SONG_FILE_ARGS, SONG_OPS  # noqa: E402

OPS.update(SONG_OPS)
_FILE_ARGS.update(SONG_FILE_ARGS)

# The freestyle board ops (S-M2) live in board_ops, registered the same way.
from backend_service.storyboard.board_ops import BOARD_FILE_ARGS, BOARD_OPS  # noqa: E402

OPS.update(BOARD_OPS)
_FILE_ARGS.update(BOARD_FILE_ARGS)

# The Editor ops (D0224) live in edit_ops, registered the same way.
from backend_service.storyboard.edit_ops import EDIT_FILE_ARGS, EDIT_OPS  # noqa: E402

OPS.update(EDIT_OPS)
_FILE_ARGS.update(EDIT_FILE_ARGS)

# Discard (``remove_takes``, shot variations) lives in variations, registered the same way.
from backend_service.storyboard.variations import VARIATION_OPS  # noqa: E402

OPS.update(VARIATION_OPS)

# The step-flow ops (schema 4: candidates, the flow, clip sizes, Extend, a shot's cast, lengths) live in flow_ops.
from backend_service.storyboard.flow_ops import FLOW_OPS  # noqa: E402

OPS.update(FLOW_OPS)

# The Style and Cast step ops (WP3: suggested characters, a picture of your own as a candidate) live in cast_ops.
from backend_service.storyboard.cast_ops import CAST_FILE_ARGS, CAST_OPS  # noqa: E402

OPS.update(CAST_OPS)

# B1581: a song film's lyric lines, voices and ambience out, its cut lengths back (``song_lines``).
from backend_service.storyboard.song_lines import SONG_LINE_OPS  # noqa: E402

OPS.update(SONG_LINE_OPS)
_FILE_ARGS.update(CAST_FILE_ARGS)


def parse_args(op: str, args: dict[str, Any]) -> Any:
    if op not in OPS:
        raise OpError(f"Unknown op '{op}'. Ops: {', '.join(OPS)}.")
    try:
        return OPS[op][0].model_validate(args or {})
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(x) for x in first.get("loc", ()))
        raise OpError(f"{op}: {where + ': ' if where else ''}{first['msg']}") from exc


def run_op(store: ProjectStore, project_id: str, revision: int, op: str, args: dict[str, Any]) -> Project:
    """Validate the args, then apply the op under the project lock against ``revision``."""
    parsed = parse_args(op, args)
    _, change, reversible = OPS[op]
    if op not in _FILE_ARGS:
        return store.mutate(project_id, revision, lambda p, folder: change(p, folder, parsed), op, reversible)
    folder = store.folder(project_id)
    store.load(project_id)  # an unknown project is refused before anything is copied
    staging = _stage(op, parsed, folder)  # the slow copy, hash and probe: outside the lock
    _STAGING.current = staging
    try:
        project = store.mutate(project_id, revision, lambda p, f: change(p, f, parsed), op, reversible)
    except BaseException:
        staging.undo(folder)
        raise
    finally:
        _STAGING.current = None
    staging.drop_unused()
    return project

# The Timeline step's music take op (pick_score) lives in score_ops, registered the same way.
from backend_service.storyboard.score_ops import SCORE_FILE_ARGS, SCORE_OPS  # noqa: E402

OPS.update(SCORE_OPS)
_FILE_ARGS.update(SCORE_FILE_ARGS)

# One voice per character (B1489: a shot's spoken lines, the cast's voices) lives in voice_ops, registered the same way.
from backend_service.storyboard.voice_ops import VOICE_OPS  # noqa: E402

OPS.update(VOICE_OPS)
