"""Speak a film's lines (B1489): each line with its speaker's voice, as a voice clip anchored to its shot.

``left`` lists the lines still to speak: never spoken, their clip removed or missing, or spoken with another voice
than their speaker has now (``cast_voices.voice_for``). ``start`` runs them as one job in a thread: it first gives the
cast members who have no voice one each (``cast_voices.pick``, one ``set_voices`` op), then speaks line by
line through the Voice Studio's speech (``voice_speak.speak``), each line in the shared heavy slot tagged with the job
id so ``cancel`` stops it. A spoken line replaces its old clip (and that clip's captions): the new clip sits on the
voice lane, anchored to the shot, ``LEAD_IN`` after the shot starts and ``GAP`` after the line before it, at the
gain its own level needs (``audio_level``), labelled with the speaker's name. Once all are spoken, a shot whose clip
is still to be made grows to fit its lines (up to 8 s) and a line that would overlap the one before it waits for it
(``line_fit``). Like a batch's takes it is not
undoable. The job takes its turn in the project's line with the batches and candidate pictures (``batch_turn``).

Only a character with a line a voice speaks gets a voice (D0260: a line the clip says needs none), and only one that
fits them (``cast_voices.fits``); one no voice fits is left without, and their lines unspoken with a note, rather than
read in a young voice (check 17 Dec, bug N). "Describe a voice" speaks from the character's voice words
(``clip_lines.voice_description``) with a seed of their own, so their lines sound alike.

A line in a cloned voice is spoken only for a caller who may clone (``voice_clone_safety``, B1649): asked before the job
starts, when its turn comes and before each such line, since the tick and the voices can change while it waits.
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend_service import voice_clone_safety as safety
from backend_service.storyboard import audio_level, batch_turn, cast_voices, clip_lines, line_fit, media
from backend_service.storyboard.models import Anchor, AudioClip, AudioSource, Project, Shot, SpokenLine, new_id

NO_FIT_NOTE = ("No voice here sounds like {name}, so {name}'s lines were left unspoken ({n}). Pick a voice for "
               "{name} on Cast, or keep the lines in the clip.")
LEAD_IN = line_fit.LEAD_IN  # seconds into the shot before its first line
GAP = line_fit.GAP  # seconds between two lines
KEEP_JOBS = 20

# (text, voice) -> {"wav": bytes, "durationS": float, "clonedVoice": bool}; "Describe a voice" also gets style= and seed=
Speaker = Callable[..., dict[str, Any]]
Voices = Callable[[], list[dict[str, Any]]]


class SpeakJob(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    projectId: str
    state: Literal["queued", "running", "done", "failed", "cancelled"] = "queued"
    total: int = 0
    spoken: list[str] = Field(default_factory=list)  # line ids spoken so far
    picked: dict[str, str] = Field(default_factory=dict)  # character id -> the voice given to them first
    notes: list[str] = Field(default_factory=list)
    error: str | None = None
    createdAt: float = 0.0
    finishedAt: float | None = None


def _clip_ok(project: Project, line: SpokenLine) -> bool:
    clip = project.clip(line.clipId) if line.clipId else None
    return clip is not None and clip.status != "missing"


def left(project: Project, fallback: str | None = None, shot_ids: list[str] | None = None) -> list[tuple[Shot, SpokenLine]]:
    """The lines still to speak, in film order. A speaker with no voice yet counts: speaking picks one first. A line
    the shot's clip says itself, or will say once it is made (D0260, ``clip_lines.in_clip``), is not spoken."""
    out = []
    for shot in sorted(project.shots, key=lambda s: s.order):
        if shot_ids is not None and shot.id not in shot_ids:
            continue
        for line in shot.lines:
            if clip_lines.in_clip(project, shot, line):
                continue
            voice = cast_voices.voice_for(project, line, fallback)
            if not _clip_ok(project, line) or (voice is not None and line.voiceUsed != voice) or (
                    line.speaker and project.reference(line.speaker) is not None
                    and not project.reference(line.speaker).voice):  # type: ignore[union-attr]
                out.append((shot, line))
    return out


def voiced_speakers(project: Project) -> set[str]:
    """The characters with a line a voice speaks (not one the clip says): the only ones a voice is picked for."""
    return {line.speaker for _shot, line in left(project) if line.speaker}


def no_fit(project: Project, voices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``[{refId, gender, age}]``: characters with a line a voice speaks, no voice, and none here that fits them."""
    only = voiced_speakers(project)
    return cast_voices.no_fit(project, voices, only) if only else []


def no_fit_lines(project: Project, voices: list[dict[str, Any]]) -> int:
    """How many lines left to speak are kept unspoken because no voice here fits their speaker."""
    unfit = {item["refId"] for item in no_fit(project, voices)}
    return sum(1 for _shot, line in left(project) if line.speaker in unfit) if unfit else 0


def line_count(project: Project) -> int:
    return sum(len(shot.lines) for shot in project.shots)


def in_clip_count(project: Project) -> int:
    """Lines the clips say themselves, or will once made (D0260)."""
    return sum(1 for shot in project.shots for line in shot.lines if clip_lines.in_clip(project, shot, line))


def default_voice() -> str:
    """The app's own default voice (Voice settings), used for the narrator when the film has no voice set."""
    from backend_service import voice_runtime, voice_speak

    voice = str(voice_runtime.load_settings().get("ttsVoice") or voice_runtime.DEFAULT_VOICE)
    return voice_runtime.DEFAULT_VOICE if voice.startswith(voice_speak.CLONE_PREFIX) else voice


def list_voices() -> list[dict[str, Any]]:
    from backend_service import voice_speak

    return voice_speak.list_voices(include_clones=False)


def can_speak(voices: Voices | None = None) -> str | None:
    """Why no line can be spoken here (no voice is ready), None when one can."""
    try:
        pool = cast_voices.usable((voices or list_voices)())
    except Exception as exc:  # noqa: BLE001 - the voice list could not be read: say so instead of failing the caller
        return f"The voices could not be read: {str(exc)[:200]}"
    return None if pool else "No voice is ready. Install one under Voice > Models."


def check_caller(project: Project, request: Any, permission_confirmed: bool = False,
                 shot_ids: list[str] | None = None) -> None:
    """``CloneRefused`` when a line left would be spoken in a cloned voice and the caller may not clone; ``ValueError``
    when they may but, not being the app's window, did not confirm the speaker's permission."""
    from backend_service.voice_clone import PERMISSION_REQUIRED

    for _shot, line in left(project, None, shot_ids):
        speaker = project.reference(line.speaker) if line.speaker else None
        if speaker is not None and not speaker.voice:
            continue  # is given a voice first, never a cloned one
        if safety.is_clone(cast_voices.voice_for(project, line)):
            safety.require_clone_allowed(request)
            if safety.request_origin(request) != "ui" and not permission_confirmed:
                raise ValueError(PERMISSION_REQUIRED)
            return


def _origin(request: Any) -> str:
    return safety.request_origin(request) if request is not None else "agent"


def real_speaker(job_id: str, label: str, request: Any = None, permission_confirmed: bool = False) -> Speaker:
    from backend_service import voice_speak
    from backend_service.helpers.job_queue import HEAVY_JOBS

    origin = _origin(request)

    def speak(text: str, voice: str, style: str = "", seed: int | None = None) -> dict[str, Any]:
        with HEAVY_JOBS.slot("voice", "ui", label, batch=job_id):
            return voice_speak.speak(text, voice, style=style, seed=seed, permission_confirmed=permission_confirmed,
                                     origin=origin)

    return speak


class _Run:
    def __init__(self, job: SpeakJob, store: Any, speaker: Speaker, voices: Voices, shot_ids: list[str] | None,
                 request: Any, permission_confirmed: bool) -> None:
        self.job, self.store, self.speaker, self.voices, self.shot_ids = job, store, speaker, voices, shot_ids
        self.request, self.permission_confirmed, self.origin = request, permission_confirmed, _origin(request)
        self.cancel_event = threading.Event()
        self.done = threading.Event()


JOBS: dict[str, _Run] = {}
_LOCK = threading.Lock()


def start(store: Any, project_id: str, shot_ids: list[str] | None = None, speaker: Speaker | None = None,
          voices: Voices | None = None, request: Any = None, permission_confirmed: bool = False) -> SpeakJob:
    """Queue the job and run it in a thread; returns it as queued. ``ValueError`` when nothing is left to speak or a
    job of this project is still going. ``speaker`` and ``voices`` replace the real speech and voice list (tests).
    ``request``: the call of whoever has the lines spoken (``check_caller``); without one no cloned voice speaks."""
    project = store.load(project_id)
    if any(r.job.projectId == project_id and not r.done.is_set() for r in list(JOBS.values())):
        raise ValueError("The lines of this film are being spoken already.")
    count = len(left(project, None, shot_ids))
    if not count:
        if in_clip_count(project) and shot_ids is None:
            raise ValueError("Every line is spoken already, or is said by its clip: the lines of the people in the "
                             "picture are made with the clips.")
        raise ValueError("Every line is spoken already." if line_count(project) else "No shot has a spoken line yet.")
    check_caller(project, request, permission_confirmed, shot_ids)
    job = SpeakJob(id=new_id("sj"), projectId=project_id, total=count, createdAt=time.time())
    speaker = speaker or real_speaker(job.id, f"{project.name}: spoken lines", request, permission_confirmed)
    run = _Run(job, store, speaker, voices or list_voices, shot_ids, request, permission_confirmed)
    with _LOCK:
        finished = [k for k, r in JOBS.items() if r.done.is_set()]
        for key in finished[:max(0, len(finished) - KEEP_JOBS)]:
            JOBS.pop(key, None)
        JOBS[job.id] = run
    queued = job.model_copy(deep=True)
    threading.Thread(target=_run, args=(run,), name=f"spoken-{job.id}", daemon=True).start()
    return queued


def get(job_id: str, project_id: str | None = None) -> SpeakJob | None:
    with _LOCK:
        run = JOBS.get(job_id)
    if run is None or (project_id is not None and run.job.projectId != project_id):
        return None
    return run.job


def of_project(project_id: str) -> list[SpeakJob]:
    with _LOCK:
        return [r.job for r in JOBS.values() if r.job.projectId == project_id]


def cancel(job_id: str) -> SpeakJob | None:
    with _LOCK:
        run = JOBS.get(job_id)
    if run is None:
        return None
    if not run.done.is_set():
        run.cancel_event.set()
        from backend_service.helpers.job_queue import HEAVY_JOBS

        HEAVY_JOBS.cancel_batch(job_id, None)
    return run.job


def wait(job_id: str, timeout: float = 10.0) -> bool:
    with _LOCK:
        run = JOBS.get(job_id)
    return run is not None and run.done.wait(timeout)


def _give_voices(run: _Run) -> None:
    """Every cast member with a line a voice speaks and no voice gets one that fits them (one Undo), before the first
    line is spoken, whichever shots this job speaks. A character whose lines the clips say gets none (check 17 Dec,
    bug N): a voice is picked for them once a line of theirs moves to a voice."""
    project = run.store.load(run.job.projectId)
    only = voiced_speakers(project)
    if not any(not r.voice and not r.is_empty() and r.id in only for r in project.references.characters):
        return
    picks = cast_voices.pick(project, run.voices(), only)
    if picks:
        from backend_service.storyboard.voice_ops import SetVoices, set_voices

        run.store.mutate(project.id, None, lambda p, f: set_voices(p, f, SetVoices(voices=picks)), "set_voices")
        run.job.picked = picks


def _offset(project: Project, shot: Shot, line: SpokenLine) -> float:
    """Seconds into the shot where ``line`` starts: after the lines before it that have a clip, ``GAP`` apart."""
    at = LEAD_IN
    for other in shot.lines:
        if other.id == line.id:
            break
        clip = project.clip(other.clipId) if other.clipId else None
        if clip is not None:
            at += float(clip.source.measuredSeconds or 0.0) + GAP
    return round(min(at, 3600.0), 3)


def _place(run: _Run, shot_id: str, line_id: str, text: str, voice: str, wav: Path, cloned: bool,
           seconds: float | None) -> bool:
    """Put the spoken file in the project as the line's clip. False when the line went or was reworded meanwhile."""
    gain = audio_level.voice_gain_db(wav)
    placed = {"ok": False}

    def change(p: Project, folder: Path) -> None:
        shot = p.shot(shot_id)
        line = next((ln for ln in shot.lines if ln.id == line_id), None) if shot is not None else None
        if shot is None or line is None or line.text != text:
            return
        old = line.clipId
        if old:
            p.audio = [a for a in p.audio if a.id != old]
            p.captions = [c for c in p.captions if c.clipId != old]
        clip_id = new_id("a")
        rel = f"media/audio/{clip_id}.wav"
        digest = media.ingest(folder, wav, rel)
        source = AudioSource(path=rel, hash=digest, measuredSeconds=seconds or media.probe_seconds(folder / rel),
                             clonedVoice=cloned, label=cast_voices.speaker_name(p, line)[:200])
        p.audio.append(AudioClip(id=clip_id, kind="voice", source=source,
                                 anchor=Anchor(shotId=shot.id, offset=_offset(p, shot, line)), gainDb=gain))
        line.clipId, line.voiceUsed = clip_id, voice
        placed["ok"] = True

    run.store.mutate(run.job.projectId, None, change, "speak_line", reversible=False)
    return placed["ok"]


def _speak_one(run: _Run, project: Project, shot: Shot, line: SpokenLine, voice: str) -> None:
    ref = project.reference(line.speaker) if line.speaker else None
    if voice == cast_voices.DESIGN_VOICE and ref is not None:
        # A voice from the character's own words, with a seed of their own so every line of theirs sounds alike.
        result = run.speaker(line.text, voice, style=clip_lines.voice_description(ref), seed=zlib.crc32(ref.id.encode()) % 2**31)
    else:
        result = run.speaker(line.text, voice)
    handle, name = tempfile.mkstemp(prefix="chaosengine-line-", suffix=".wav")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(result["wav"])
        seconds = result.get("durationS")
        if _place(run, shot.id, line.id, line.text, voice, Path(name), bool(result.get("clonedVoice")),
                  float(seconds) if isinstance(seconds, (int, float)) else None):
            run.job.spoken.append(line.id)
    finally:
        Path(name).unlink(missing_ok=True)


def _too_long(project: Project) -> list[str]:
    """Shots whose spoken lines run past the shot's end: the line plays over the next shot."""
    out = []
    for number, shot in enumerate(sorted(project.shots, key=lambda s: s.order), start=1):
        clip = next((project.clip(ln.clipId) for ln in reversed(shot.lines) if ln.clipId and project.clip(ln.clipId)), None)
        if clip is None:
            continue
        end = (clip.anchor.offset if clip.anchor else 0.0) + float(clip.source.measuredSeconds or 0.0)
        if end > shot.seconds + 0.05:
            out.append(f"Shot {number}'s lines run {end:.1f} s, longer than the shot ({shot.seconds:g} s).")
    return out


def _fit(run: _Run) -> None:
    """With the real lengths: shots whose clip is still to be made grow to fit their lines (up to 8 s), then lines
    that would overlap the line before them wait for it (``line_fit``). Not undoable, like the spoken clips."""

    def change(p: Project, _folder: Path) -> None:
        for shot_id, seconds in line_fit.lengths(p).items():
            shot = p.shot(shot_id)
            if shot is not None:
                shot.seconds = seconds
        for clip_id, offset in line_fit.spaced(p).items():
            clip = p.clip(clip_id)
            if clip is not None and clip.anchor is not None:
                clip.anchor.offset = offset

    project = run.store.load(run.job.projectId)
    if line_fit.lengths(project) or line_fit.spaced(project):
        run.store.mutate(run.job.projectId, None, change, "fit_lines", reversible=False)


def _run(run: _Run) -> None:
    from backend_service.progress import GenerationCancelled

    job = run.job
    try:
        if not batch_turn.join(job.projectId, job.id, run.cancel_event.is_set):
            job.state = "cancelled"
            return
        job.state = "running"
        check_caller(run.store.load(job.projectId), run.request, run.permission_confirmed, run.shot_ids)
        _give_voices(run)
        fallback = default_voice()
        project = run.store.load(job.projectId)
        unvoiced: dict[str, int] = {}
        for shot, line in left(project, fallback, run.shot_ids):
            if run.cancel_event.is_set():
                job.state = "cancelled"
                return
            current = run.store.load(job.projectId)
            speaker = current.reference(line.speaker) if line.speaker else None
            if speaker is not None and not speaker.voice:  # no voice here fits them: never the narrator's instead
                job.total = max(0, job.total - 1)
                name = cast_voices.speaker_name(current, line)
                unvoiced[name] = unvoiced.get(name, 0) + 1
                continue
            voice = cast_voices.voice_for(current, line, fallback)
            if not voice:
                continue
            if safety.is_clone(voice):
                safety.require_clone_allowed(run.request, run.origin)
            _speak_one(run, current, current.shot(shot.id) or shot, line, voice)
        _fit(run)
        job.notes = [*(NO_FIT_NOTE.format(name=name, n=n) for name, n in unvoiced.items()),
                     *_too_long(run.store.load(job.projectId))]
        job.state = "done"
    except GenerationCancelled:
        job.state = "cancelled"
    except Exception as exc:  # noqa: BLE001 - recorded on the job, the step shows it
        if run.cancel_event.is_set():
            job.state = "cancelled"
        else:
            detail = getattr(exc, "detail", None)
            if isinstance(detail, dict):
                detail = detail.get("message") or detail.get("localized")
            job.state, job.error = "failed", media.scrub(str(detail or exc) or type(exc).__name__)
    finally:
        job.finishedAt = time.time()
        batch_turn.part(job.projectId, job.id)
        run.done.set()
