"""The film's timeline from measured take durations, and the render plan the assembler consumes.

Pure functions. Each shot's length is its active take's measured seconds (planned seconds only when a
take was never measured; a generated take is cut to the shot's seconds, since its clip is made a few frames
long to fit the model's frame rule), cut to its in and out points (``trimIn`` / ``trimOut`` are positions in the
source, seconds) and divided by ``speed``. A crossfade into a shot overlaps the previous shot, so it
shortens the film by its length; it is clamped to half the shorter of the two shots. Audio anchored to
a shot starts at that shot's start plus the offset, so it follows the shot when earlier shots change
length. ``build_render_plan`` turns the timeline into the plain dict ``RenderPlan.from_dict`` reads,
with absolute paths and prompt-free provenance metadata (D-34 rules).
"""

from __future__ import annotations

import hashlib
import math
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from backend_service.storyboard.clip_lines import speech_spans
from backend_service.storyboard.clip_sound import native_db
from backend_service.storyboard.media import make_dir, writing
from backend_service.storyboard.models import Project, Shot

MIN_SHOT_SECONDS = 0.04
PREVIEW_SHORT_SIDE = 360


@dataclass
class ShotSpan:
    id: str
    start: float
    end: float
    duration: float
    source_in: float
    source_out: float
    transition_type: str
    transition_seconds: float
    measured: bool
    ready: bool


@dataclass
class AudioSpan:
    id: str
    start: float
    duration: float
    trim_in: float

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclass
class Timeline:
    total: float
    shots: list[ShotSpan] = field(default_factory=list)
    audio: list[AudioSpan] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    def shot(self, shot_id: str) -> ShotSpan | None:
        return next((s for s in self.shots if s.id == shot_id), None)

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for span in out["audio"]:
            span["end"] = round(span["start"] + span["duration"], 4)
        return out


def holds_still(shot: Shot) -> bool:
    """A picture shown for the shot's seconds (``Shot.holdStill``): its active take has a still and no clip."""
    take = shot.active()
    return shot.holdStill and take is not None and bool(take.still) and not take.clip


def shot_ready(shot: Shot) -> bool:
    take = shot.active()
    return take is not None and (bool(take.clip) or holds_still(shot)) and shot.status != "missing"


def _source_seconds(shot: Shot) -> tuple[float, bool]:
    if holds_still(shot):
        return float(shot.seconds), True  # a held picture lasts exactly its seconds
    take = shot.active()
    if take is not None and take.measuredSeconds:
        return float(take.measuredSeconds), True
    return float(shot.seconds), False


def _made(shot: Shot) -> bool:
    """The active take was generated here, so its clip was asked for the shot's seconds (rounded up to the model's
    frame rule). An imported clip keeps its own length."""
    take = shot.active()
    return take is not None and take.origin != "upload"


def compute_timeline(project: Project, ready_only: bool = False) -> Timeline:
    """Shot and audio positions in seconds. ``ready_only`` keeps only shots with a playable clip (the render)."""
    timeline = Timeline(total=0.0)
    prev: ShotSpan | None = None
    for shot in project.shots:
        ready = shot_ready(shot)
        if ready_only and not ready:
            timeline.problems.append(f"shot {shot.id} has no playable clip and is left out")
            continue
        length, measured = _source_seconds(shot)
        source_in = 0.0 if holds_still(shot) else min(shot.trimIn, length)
        if holds_still(shot):
            source_out = length  # a picture has no in and out points: its seconds set its length
        elif shot.trimOut is not None:
            source_out = min(shot.trimOut, length)
        elif measured and _made(shot):
            source_out = min(shot.seconds, length)  # a made clip covers the shot and is cut back to it (FU-210)
        else:
            source_out = length
        if source_out - source_in < MIN_SHOT_SECONDS:
            timeline.problems.append(f"shot {shot.id}: trims leave nothing; trims ignored")
            source_in, source_out = 0.0, length
        duration = (source_out - source_in) / shot.speed
        kind, seconds = "cut", 0.0
        if prev is not None and shot.transition.type == "crossfade" and shot.transition.seconds > 0:
            kind = "crossfade"
            limit = min(prev.duration, duration) / 2
            seconds = min(shot.transition.seconds, limit)
            if seconds < shot.transition.seconds:
                timeline.problems.append(f"shot {shot.id}: crossfade shortened to {seconds:.3f} s (half the shorter shot)")
        start = (prev.end - seconds) if prev is not None else 0.0
        span = ShotSpan(shot.id, start, start + duration, duration, source_in, source_out, kind, seconds, measured, ready)
        timeline.shots.append(span)
        prev = span
    timeline.total = prev.end if prev is not None else 0.0
    from backend_service.storyboard.clip_lines import said_in_clips

    said = said_in_clips(project)
    for clip in project.audio:
        if clip.id in said:
            continue  # D0260: the clip in use says this line itself; its older voice clip stays in the project, unheard
        if clip.status == "missing":
            timeline.problems.append(f"audio {clip.id} is missing its file and is left out")
            continue
        if clip.role == "ambience" and not project.export.sound.ambience:
            continue  # the ambience beds are off: a bed made earlier stays in the project, out of the mix
        if clip.anchor is not None:
            anchor = timeline.shot(clip.anchor.shotId)
            if anchor is None:
                timeline.problems.append(f"audio {clip.id} is anchored to shot {clip.anchor.shotId}, which is not in the film")
                continue
            start = anchor.start + clip.anchor.offset
        else:
            start = clip.start or 0.0
        trim_in = clip.trimIn
        if start < 0:
            trim_in, start = trim_in - start, 0.0
        length = clip.source.measuredSeconds
        until = timeline.shot(clip.untilShot) if clip.untilShot else None
        if until is not None:  # a scene's ambience bed (B1491): to the end of the scene's last shot, past it by its fade
            end = min(until.end + clip.fadeOut / 2, timeline.total)
            if not clip.loop and length is not None:
                end = min(end, start + length - trim_in)
            duration = end - start
        elif clip.loop or length is None:
            if length is None and not clip.loop:
                timeline.problems.append(f"audio {clip.id} was never measured; it plays to the end of the film")
            duration = timeline.total - start
        else:
            out = min(clip.trimOut, length) if clip.trimOut is not None else length
            duration = min(out - trim_in, timeline.total - start)
        if duration <= 0:
            timeline.problems.append(f"audio {clip.id} falls outside the film")
            continue
        timeline.audio.append(AudioSpan(clip.id, start, duration, trim_in))
    return timeline


def output_size(project: Project, preview: bool) -> tuple[int, int]:
    """Frame size for the export preset (a preset change reframes, it does not regenerate)."""
    from backend_service.storyboard.formats import reframe

    width, height = reframe(project.defaults.exportPreset, project.defaults.width, project.defaults.height)
    if preview:
        scale = PREVIEW_SHORT_SIDE / min(width, height)
        if scale < 1:
            width, height = width * scale, height * scale
    return int(round(width / 2) * 2), int(round(height / 2) * 2)


def upscale_target(project: Project, size: tuple[int, int]) -> list[int] | None:
    """The export 'Upscale' size ([width, height]), or None for 'Same size' or a choice no larger than the film."""
    from backend_service.storyboard.formats import upscale_size

    target = upscale_size(project.defaults.exportPreset, project.export.upscale, size)
    return list(target) if target else None


def _string_metadata(meta: dict[str, Any]) -> dict[str, str]:
    """The MP4 comment tag holds strings only: lists, booleans and numbers go in as compact JSON."""
    import json

    return {str(k): v if isinstance(v, str) else json.dumps(v, separators=(",", ":")) for k, v in meta.items()}


def provenance(project: Project, folder: Path) -> dict[str, Any]:
    """Prompt-free provenance for the MP4 comment tag, or {} when the tag is off (D-34) or nothing in the film was
    generated (VID-06)."""
    from backend_service.storyboard.made_here import in_film

    if not project.embed_tag() or not in_film(project, folder):
        return {}
    models = sorted({str(t.settings["model"]) for s in project.shots for t in [s.active()]
                     if t is not None and t.settings.get("model")})
    meta: dict[str, Any] = {
        "app": "ChaosEngineAI",
        "machineGenerated": True,
        "models": models,
        "project": hashlib.sha256(f"{project.id}:{project.name}".encode("utf-8")).hexdigest()[:16],
    }
    if project.has_cloned_voice():
        meta["clonedVoice"] = True
    try:
        from backend_service.helpers.system_hardware import _resolve_app_version

        meta["appVersion"] = _resolve_app_version()
    except Exception:
        pass
    return meta


def _db(value: float) -> float | str:
    return "-inf" if value == -math.inf else value


def layer_gain(project: Project, clip: Any) -> float:
    """The clip's own gain plus its layer's volume (B1491, ``Project.export.sound``): spoken voice, ambience beds,
    music. Other effects and imported sound keep their own gain."""
    sound = project.export.sound
    extra = (sound.dialogueDb if clip.kind == "voice" else sound.ambienceDb if clip.role == "ambience"
             else sound.musicDb if clip.kind == "music" else 0.0)
    return round(min(max(clip.gainDb + extra, -96.0), 24.0), 2)


# What Windows refuses in a file name (macOS and Linux refuse less), and the characters nobody sees.
_NOT_IN_A_NAME = re.compile('[<>:"/\\\\|?*\x00-\x1f\x7f-\x9f\u200b\u200e\u200f\u2028-\u202e\u2060-\u206f\ufeff\ud800-\udfff]')
_DEVICE_NAME = re.compile(r"(?:con|prn|aux|nul|com[0-9\u00b9\u00b2\u00b3]|lpt[0-9\u00b9\u00b2\u00b3])(?:\.|$)", re.IGNORECASE)


def _slug(name: str) -> str:
    """The film's name as the start of a file name: the letters of every script stay, spaces become one dash, and what
    a file system refuses goes (SF-17). It starts with a letter or a digit and is at most 40 characters, so with the
    date and an ending it stays under the 255 bytes a file name may have."""
    text = _NOT_IN_A_NAME.sub(" ", unicodedata.normalize("NFC", name))
    text = re.sub(r"[\s-]+", "-", text)
    start = next((i for i, c in enumerate(text) if c.isalnum()), len(text))
    stem = text[start:start + 40].rstrip("-. ")
    return f"film-{stem}" if _DEVICE_NAME.match(stem) else stem or "film"


def build_render_plan(project: Project, preview: bool, folder: Path | None = None) -> dict[str, Any]:
    """The plain-dict render plan. Paths are absolute and resolved inside ``folder`` (the project folder)."""
    from backend_service.storyboard.media import inside

    if folder is None:
        from backend_service.storyboard.store import default_store

        folder = default_store().folder(project.id)
    folder = folder.resolve()
    timeline = compute_timeline(project, ready_only=True)
    if not timeline.shots:
        raise ValueError("Nothing to render: no shot has a clip yet.")
    width, height = output_size(project, preview)
    shots: list[dict[str, Any]] = []
    for span in timeline.shots:
        shot = project.shot(span.id)
        take = shot.active()  # type: ignore[union-attr]
        still = holds_still(shot)  # type: ignore[arg-type]
        shots.append({
            "id": span.id,
            "video": str(inside(folder, take.still if still else take.clip)),  # type: ignore[union-attr, arg-type]
            "hash": take.hashes.get("still" if still else "clip", ""),  # type: ignore[union-attr]
            **({"still": True} if still else {}),
            "trim_in": round(span.source_in, 4),
            "trim_out": round(span.source_out, 4),
            "speed": project.shot(span.id).speed,  # type: ignore[union-attr]
            "native_sound_db": _db(native_db(project, shot)),  # type: ignore[arg-type]
            # D0260: where the clip says its own lines (seconds into the clip): music and ambience dip there
            **({"speech": [[a, b] for a, b in spans]} if (spans := speech_spans(shot)) else {}),  # type: ignore[arg-type]
            "transition_in": {"type": span.transition_type, "seconds": round(span.transition_seconds, 4)},
        })
    audio: list[dict[str, Any]] = []
    for span in timeline.audio:
        clip = project.clip(span.id)
        assert clip is not None
        entry = {
            "id": clip.id, "kind": clip.kind, "path": str(inside(folder, clip.source.path)),
            "start": round(span.start, 4), "duration": round(span.duration, 4), "trim_in": round(span.trim_in, 4),
            "gain_db": layer_gain(project, clip), "fade_in": clip.fadeIn, "fade_out": clip.fadeOut, "duck": clip.duck, "loop": clip.loop,
        }
        if clip.anchor is not None:  # placed by the assembler on its own frame-exact shot starts
            entry["anchor_shot"], entry["anchor_offset"] = clip.anchor.shotId, clip.anchor.offset
        audio.append(entry)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = "preview.mp4" if preview else f"{_slug(project.name)}-{stamp}.mp4"
    work_dir = folder / "cache" / "render"
    captions_srt, sidecar = None, None
    from backend_service.storyboard import captions as captions_module
    from backend_service.storyboard.cards import plan_entries

    brand = plan_entries(project, folder)
    if preview:  # the Mixer plays a preview against its own timeline, which has no cards; the logo stays
        brand["title_card"] = brand["end_card"] = None
    if brand["end_card"]:  # music that runs past the last shot plays on over the card, and fades out there
        for entry, span in zip(audio, timeline.audio):
            clip = project.clip(span.id)
            if clip.kind == "music" and span.start + span.duration >= timeline.total - 0.01:  # type: ignore[union-attr]
                cut = clip.trimOut - span.trim_in if clip.trimOut is not None and not clip.loop else math.inf  # type: ignore[union-attr]
                entry["duration"] = round(min(span.duration + brand["end_card"]["seconds"], max(cut, span.duration)), 4)
    # The title card goes in front of the film, so the captions start that much later (whole frames, like the card).
    lead = round(brand["title_card"]["seconds"] * project.defaults.fps) / project.defaults.fps if brand["title_card"] else 0.0
    cue_list = captions_module.cues(project, compute_timeline(project, ready_only=True))
    srt_text = captions_module.to_srt(captions_module.shifted(cue_list, lead))
    if srt_text and project.export.captionsBurn:
        make_dir(folder, "cache/render")
        captions_srt = work_dir / "captions.srt"
        with writing(folder):
            captions_srt.write_text(srt_text, encoding="utf-8")
    if srt_text and project.export.captionsSrt and not preview:
        sidecar = {"path": str(folder / "exports" / f"{Path(name).stem}.srt"), "text": srt_text}
    from backend_service.storyboard.colour import plan_entries as colour_entries

    colour = colour_entries(project, shots, preview)  # sets each shot's match_ref
    stems_base = None
    if project.export.stems and not preview and project.audio:
        stems_base = str(folder / "exports" / Path(name).stem)
    return {
        "width": width,
        "height": height,
        "fps": project.defaults.fps,
        "preview": preview,
        "loudness_lufs": project.export.loudnessLufs,
        "out_path": str(folder / "exports" / name),
        "work_dir": str(work_dir),
        "shots": shots,
        "audio": audio,
        "metadata": _string_metadata(provenance(project, folder)),
        "captions_srt": str(captions_srt) if captions_srt else None,
        "captions_style": captions_module.look_for(project, " ".join(c.text for c in cue_list)).as_dict() if captions_srt else None,
        "stems_base": stems_base,
        "upscale_to": None if preview else upscale_target(project, (width, height)),
        "upscale_method": project.export.upscaleMethod,
        **brand,
        "colour": colour,
        "native_gain_db": project.export.sound.clipDb,
        "duck_db": project.export.sound.duckDb,
        "sidecar_srt": sidecar,  # not read by RenderPlan: the render manager writes it once the film exists
        # not read by RenderPlan either: how the render manager names a shot that stops the export (VID-04)
        "shot_names": {s.id: {"number": n, "title": s.title} for n, s in enumerate(project.shots, 1)},
    }
