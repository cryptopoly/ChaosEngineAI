"""Ambience beds (B1491): one bed of background sound per scene, under every cut of that scene, with no gap.

Scenes are the colour match's (``colour.scenes``): runs of shots that share a place reference. Each scene gets one
effects clip with the role ``ambience``: anchored to the scene's first shot, running until the end of its last shot
(``AudioClip.untilShot``), looped, ducked under the spoken lines, and faded in and out over ``FADE`` seconds that
straddle the cuts between scenes, so two beds crossfade there. The bed follows its shots when the cut changes.

Made with the project's sound model (``effects.chosen_model``, the Timeline's effects model) from a short description
the app writes of the place and its sounds (``describe``: the place's name and first sentence, else a place word from
the shots, then sound words such as room tone, rain or wind read from the place, the scene's shots and the brief),
asked for as a seamless loop. With no sound model here, or when the model made near-silence twice, the bed is cut from
the scene's own clip sound instead: the longest clip of the scene whose sound is not music. Every bed is made into a
loop with a crossfaded seam (numpy), so it never clicks where it repeats, after the quiet at its head and tail is cut
(``trim_quiet``: no dropout at the seam) and its loud short peaks are turned down (``limit_peaks``), and is levelled
from its steady level (the median of its half seconds) to ``TARGET_RMS_DB``, under the clips' own sound and the lines. A near-silent bed
(``QUIET_DB``) is never boosted: it is made again once, then left out with a note.

``start`` runs the beds left as one job in a thread, in the project's one-job line (``batch_turn``): first it measures
the clips' own sound that was never measured (``clip_sound``: level and music), then makes each bed. A sound render
holds the shared heavy slot as a project job, so the chat model steps aside for it when memory is short and comes
back afterwards (``helpers/chat_room.py``). A bed that no longer matches a scene (the shots or places changed) is
replaced. Like spoken lines, the beds are not undoable; each can be removed like any clip.
"""

from __future__ import annotations

import os
import re
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # numpy is not bundled for startup; imported where samples are handled
    import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from backend_service.storyboard import batch_turn, clip_sound, media
from backend_service.storyboard.models import Anchor, AudioClip, AudioSource, Project, Reference, new_id

FADE = 1.0  # seconds each bed fades in and out, centred on the cut between two scenes
TARGET_RMS_DB = -30.0  # under the clips' own sound (clip_sound.TARGET_RMS_DB) and the lines
MIN_SECONDS, MAX_SECONDS = 6.0, 30.0  # what is asked of the sound model; the bed loops for longer scenes
LOOP_RATE = 48000
SEAM = 0.5  # seconds of crossfade at a loop's seam
QUIET_DB = -50.0  # a bed whose steady level is under this is near-silence: made again once, else left out
TRIM_DB = 20.0  # head and tail windows this far under the steady level are cut before the loop is made
CREST_DB = 18.0  # peaks this far over the steady level are turned down, so no crack repeats on every loop
KEEP_JOBS = 20

# (caption, seconds) -> the made sound file
Maker = Callable[[str, float], Path]


@dataclass
class Scene:
    shot_ids: list[str]
    place: Reference | None
    seconds: float

    @property
    def first(self) -> str:
        return self.shot_ids[0]

    @property
    def last(self) -> str:
        return self.shot_ids[-1]


def scenes(project: Project) -> list[Scene]:
    """The film's scenes, in order, with their length on the timeline."""
    from backend_service.storyboard.colour import scenes as groups
    from backend_service.storyboard.timeline import compute_timeline

    timeline = compute_timeline(project)
    places = {r.id: r for r in project.references.places}
    out = []
    for ids in groups(project, [s.id for s in timeline.shots]):
        place = None
        for shot_id in ids:
            shot = project.shot(shot_id)
            place = next((places[r] for r in (shot.referenceImages if shot else []) if r in places), None)
            if place is not None:
                break
        first, last = timeline.shot(ids[0]), timeline.shot(ids[-1])
        out.append(Scene(ids, place, round((last.end - first.start) if first and last else 0.0, 3)))
    return out


def beds(project: Project) -> list[AudioClip]:
    return [a for a in project.audio if a.role == "ambience"]


def bed_for(project: Project, scene: Scene) -> AudioClip | None:
    return next((a for a in beds(project) if a.anchor is not None and a.anchor.shotId == scene.first
                 and a.untilShot == scene.last and a.status != "missing"), None)


def left(project: Project) -> list[Scene]:
    """The scenes with no bed yet (none when the beds are off or the film has no shots)."""
    if not project.export.sound.ambience:
        return []
    return [scene for scene in scenes(project) if scene.seconds > 0 and bed_for(project, scene) is None]


def _cut_words(text: str, limit: int) -> str:
    """``text`` cut to ``limit`` characters at a word, never mid-word."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text.rstrip(" ,;:.")
    cut = text[:limit + 1]
    return (cut[:cut.rfind(" ")] if " " in cut else text[:limit]).rstrip(" ,;:.")


def _first_sentence(text: str, limit: int) -> str:
    text = " ".join(text.split())
    for mark in (". ", "! ", "? "):
        if mark in text:
            text = text.split(mark, 1)[0]
    return _cut_words(text, limit)


# Sound words (B1525 run fix 6): what the place sounds like, read from its words, the scene's shots and the brief, so
# the sound model is asked for sound ("wind, rain") rather than handed a picture prompt ("Wide shot of ...").
_SOUNDS: tuple[tuple[str, str], ...] = (
    (r"\brain(?:y|ing|s)?\b|\bdrizzl", "rain"), (r"\bstorm", "a storm"), (r"\bthunder", "distant thunder"),
    (r"\bwind(?:y|s|swept)?\b|\bgale|\bbreeze|\bgust", "wind"),
    (r"\bsea\b|\bocean|\bwaves?\b|\bsurf\b|\bshore|\bbeach", "waves"),
    (r"\bharbou?r|\bpier\b|\bdock|\bquay|\bmarina", "water lapping"), (r"\bgulls?\b|\bseagulls?", "gulls"),
    (r"\bbirds?\b|\bbirdsong", "birdsong"), (r"\bforest|\bwoods\b|\bleaves", "leaves rustling"),
    (r"\briver|\bstream\b|\bcreek|\bwaterfall", "running water"),
    # A kitchen stove is not a fire: only a wood stove or a log burner crackles (re-run 17 Dec: "a crackling fire" in a
    # kitchen from a shot's "small black stove").
    (r"\bfire(?:place|side)?\b|\bwood ?stove|\bwood-burning|\blog burner|\bwood ?burner|\bhearth|\bcampfire",
     "a crackling fire"), (r"\bkettle", "a kettle"),
    (r"\bclock", "a ticking clock"), (r"\bfridge|\brefrigerator", "a fridge hum"),
    (r"\btraffic|\bstreets?\b|\bcity\b|\bavenue", "distant traffic"), (r"\btrains?\b|\brailway", "a passing train"),
    (r"\bfactory|\bmachines?\b|\bmachinery|\bengine room", "machinery hum"),
    (r"\bcrickets|\bsummer night", "crickets"),
)
_PLACES = ("kitchen", "bedroom", "living room", "bathroom", "office", "hallway", "corridor", "cabin", "church", "bar",
           "café", "cafe", "restaurant", "shop", "station", "street", "alley", "harbour", "harbor", "pier", "beach",
           "shore", "forest", "woods", "field", "garden", "park", "desert", "mountain", "lighthouse", "ship", "boat",
           "cave", "studio", "classroom", "hospital", "warehouse", "library", "room", "house", "city", "sea")
_INDOOR = re.compile(r"\b(?:kitchen|bedroom|living room|bathroom|office|hallway|corridor|cabin|church|bar|caf[eé]|"
                     r"restaurant|shop|classroom|hospital|warehouse|library|studio|room|house|indoors?|inside|"
                     r"interior)\b", re.I)


# Heard outdoors only: an indoor scene gets these only when the place's own words name them (re-run 17 Dec: "waves"
# in a kitchen from a brief that said "the sea is her home").
_OUTDOOR = {"waves", "water lapping", "gulls", "running water", "leaves rustling"}


def sound_words(*texts: str, most: int = 4) -> list[str]:
    """The sounds the words name, at most ``most``: the first text's first (in the order of ``_SOUNDS``), then the
    next text's, so the place's own sounds come before the brief's and the brief's before the shots'."""
    out: list[str] = []
    for text in texts:
        out += [phrase for pattern, phrase in _SOUNDS if phrase not in out and re.search(pattern, text or "", re.I)]
    return out[:most]


# A place named as where someone goes, comes from or thinks of is not where the scene is (check 17 Dec: "move to the
# city" in the brief gave a cottage kitchen "distant traffic"). The place noun may have one word before it.
_ELSEWHERE = (r"\b(?:to|towards?|into|from|of|about)\s+(?:(?:the|a|an|her|his|their|my|our|your)\s+)?(?:[\w'-]+\s+)?"
              r"{noun}\b")


def _nouns(text: str) -> set[str]:
    """The place nouns (``_PLACES``) the words name."""
    return {noun for noun in _PLACES if re.search(rf"\b{re.escape(noun)}\b", text or "", re.I)}


def brief_here(brief: str, here: set[str]) -> str:
    """The brief's words about the scene's place ``here`` (its place nouns): a sentence that names other places and
    not this one is about somewhere else and is left out, and in the rest a place named as where someone goes, comes
    from or thinks of ("move to the city", "dreams of the sea") is cut out. With no place known, only the second."""
    kept = []
    for sentence in re.split(r"(?<=[.!?;])\s+", brief or ""):
        named = _nouns(sentence)
        if named and here and not named & here:
            continue
        for noun in named - here:
            sentence = re.sub(_ELSEWHERE.format(noun=re.escape(noun)), " ", sentence, flags=re.I)
        kept.append(sentence)
    return " ".join(kept)


def _place_noun(*texts: str) -> str | None:
    for text in texts:
        found = [(m.start(), noun) for noun in _PLACES
                 for m in [re.search(rf"\b{re.escape(noun)}\b", text or "", re.I)] if m]
        if found:
            return min(found)[1]
    return None


def describe(project: Project, scene: Scene) -> str:
    """The words the sound model gets: a short description of the place and what it sounds like (from the place's
    words first, then the brief's words about that place (``brief_here``), then the scene's shots; an indoor scene
    hears no waves or gulls unless its place names them), then what to leave out. Never a picture prompt, never cut
    mid-word."""
    shots = [project.shot(i) for i in scene.shot_ids]
    seen = " ".join(f"{s.stillPrompt} {s.motionPrompt}" for s in shots if s is not None)
    brief = project.plan.brief or ""
    if scene.place is not None:
        name = scene.place.name.strip() or "the place"
        first = _first_sentence(scene.place.description, 90)
        where = f"{name}: {first}" if first else name
        about = f"{scene.place.name} {scene.place.description}"
        here = _nouns(about)
    else:
        noun = _place_noun(seen, brief)
        where = f"a {noun}" if noun else "a quiet place"
        about = noun or ""
        here = _nouns(seen) or ({noun} if noun else set())
    brief = brief_here(brief, here)
    indoor = bool(_INDOOR.search(f"{about} {seen if scene.place is None else ''}"))
    own = set(sound_words(about, most=len(_SOUNDS)))
    sounds = [w for w in sound_words(about, brief, seen, most=len(_SOUNDS))
              if not (indoor and w in _OUTDOOR and w not in own)][:4]
    if indoor:
        sounds = ["room tone", *sounds]
    elif not sounds:
        sounds = ["quiet open air"]
    text = f"Background ambience of {where}. Sounds: {', '.join(sounds)}"
    tail = ". A steady seamless loop, no music, no speech, no voices."
    return _cut_words(text, 300 - len(tail)) + tail


def label(scene: Scene) -> str:
    return (f"Ambience: {scene.place.name.strip()}" if scene.place is not None and scene.place.name.strip()
            else "Ambience")[:200]


def ask_seconds(scene: Scene, model_max: float | None) -> float:
    seconds = min(max(scene.seconds + FADE, MIN_SECONDS), MAX_SECONDS)
    if model_max:
        seconds = min(seconds, float(model_max))
    return round(seconds, 1)


# ---- where a bed comes from ----

def sound_model(project: Project) -> tuple[dict[str, Any] | None, str | None]:
    """(the sound model beds are made with now, or None; why none can run, when none can)."""
    from backend_service.storyboard import effects, score

    rows = score.model_rows(True)
    model, blocked = effects.chosen_model(project, rows)
    if model is not None:
        return model, None
    if project.defaults.soundModel == "none":
        return None, "This film is set to have no effects."
    return None, (blocked or {}).get("reason") or "No sound model is installed."


def source_shot(project: Project, scene: Scene) -> str | None:
    """The shot of the scene whose own sound a bed can be cut from: measured, not music, the longest."""
    best, best_len = None, 0.0
    for shot_id in scene.shot_ids:
        shot = project.shot(shot_id)
        take = shot.active() if shot else None
        if take is None or not take.clip or take.sound is None or take.sound.rmsDb is None or take.sound.music:
            continue
        seconds = float(take.measuredSeconds or 0.0)
        if seconds > best_len:
            best, best_len = shot_id, seconds
    return best if best_len >= 2.0 else None


def how(project: Project, model_check: Callable[[Project], tuple[Any, Any]] | None = None) -> tuple[str | None, str | None]:
    """(``"model"`` or ``"clips"``, None) for how the beds would be made now, or (None, why they cannot)."""
    model, reason = (model_check or sound_model)(project)
    if model is not None:
        return "model", None
    scenes_left = left(project)
    if scenes_left and any(source_shot(project, s) for s in scenes_left):
        return "clips", None
    measuring = bool(clip_sound.unmeasured(project))
    return ("clips", None) if measuring and scenes_left else (None, reason or "No sound to make the ambience from.")


def wanted(project: Project, model_check: Callable[[Project], tuple[Any, Any]] | None = None) -> tuple[int, str | None]:
    """(beds the sound step makes now, ``"model"`` or ``"clips"``): every scene left with a sound model here, else
    the scenes left that have a clip with usable sound of their own. (0, None) when there is nothing to make."""
    todo = left(project)
    if not todo:
        return 0, None
    model, _reason = (model_check or sound_model)(project)
    if model is not None:
        return len(todo), "model"
    count = sum(1 for scene in todo if source_shot(project, scene))
    return (count, "clips") if count else (0, None)


def trim_quiet(samples: np.ndarray, rate: int = LOOP_RATE) -> np.ndarray:
    """``samples`` without the quiet at its head and tail: the 50 ms windows more than ``TRIM_DB`` under the bed's
    steady level. A sound model's file often ends in a third of a second of near-silence, which a loop would repeat
    as a dropout at every seam (re-run 17 Dec: about 0.8 s at each repeat). At least a second is kept."""
    import numpy as np

    size = max(1, rate // 20)
    count = samples.size // size
    if count < 2:
        return samples
    windows = samples[:count * size].astype(np.float64).reshape(count, size)
    levels = np.sqrt(np.mean(np.square(windows), axis=1))
    floor = 10 ** ((steady_db(samples, rate) - TRIM_DB) / 20)
    loud = np.flatnonzero(levels >= floor)
    if loud.size == 0:
        return samples
    head, tail = int(loud[0]) * size, min(samples.size, (int(loud[-1]) + 1) * size)
    if tail - head < rate:
        return samples
    return samples[head:tail]


def limit_peaks(samples: np.ndarray, rate: int = LOOP_RATE) -> np.ndarray:
    """Turn down the short peaks that stand more than ``CREST_DB`` over the bed's steady level (a crack of the fire
    at 0 dBFS that would repeat on every loop), with a gain that eases in and out over 20 ms so nothing clicks."""
    import numpy as np

    level = 10 ** (steady_db(samples, rate) / 20)
    ceiling = level * 10 ** (CREST_DB / 20)
    size = max(1, rate // 100)  # 10 ms
    count = -(-samples.size // size)
    padded = np.zeros(count * size, dtype=np.float32)
    padded[:samples.size] = np.abs(samples)
    peaks = padded.reshape(count, size).max(axis=1)
    if ceiling <= 0 or not (peaks > ceiling).any():
        return samples.astype(np.float32)
    gain = np.minimum(1.0, ceiling / np.maximum(peaks, 1e-9))
    for shift in (1, 2):  # hold the lower gain a window either side
        gain = np.minimum(gain, np.minimum(np.roll(gain, shift), np.roll(gain, -shift)))
    centres = (np.arange(count) + 0.5) * size
    per_sample = np.interp(np.arange(samples.size), centres, gain).astype(np.float32)
    return (samples * per_sample).astype(np.float32)


def loop_from(samples: np.ndarray, rate: int = LOOP_RATE, seam: float = SEAM) -> np.ndarray:
    """A seamless loop: the tail crossfaded into the head, so playing it again and again has no click."""
    import numpy as np

    n = int(min(seam * rate, samples.size // 4))
    if n < 2:
        return samples.astype(np.float32)
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    body = samples[:samples.size - n].astype(np.float32).copy()
    body[:n] = samples[:n] * ramp + samples[samples.size - n:] * (1.0 - ramp)
    return body


def write_wav(path: Path, samples: np.ndarray, rate: int = LOOP_RATE) -> None:
    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm.tobytes())


def decode(path: Path, start: float = 0.0, end: float = 0.0) -> np.ndarray | None:
    """The file's sound as mono float samples at ``LOOP_RATE`` (from ``start`` to ``end`` when ``end`` is past it), or
    None when ffmpeg is missing or the file has no sound."""
    import subprocess

    import numpy as np

    exe = media.ffmpeg_exe()
    if not exe:
        return None
    cmd = [exe, "-hide_banner", "-nostdin", "-v", "error", "-protocol_whitelist", media.PROTOCOLS,
           *(["-ss", f"{start:.3f}"] if start > 0 else []), *(["-t", f"{end - start:.3f}"] if end > start else []),
           "-i", str(path), "-map", "0:a:0?", "-ac", "1", "-ar", str(LOOP_RATE), "-f", "f32le", "-"]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return np.frombuffer(result.stdout, dtype=np.float32) if result.returncode == 0 else None


def steady_db(samples: np.ndarray, rate: int = LOOP_RATE) -> float:
    """The bed's usual level: the median RMS of its half seconds, in dBFS. A click or two over near-silence does not
    lift it (the file-wide RMS of such a bed reads 20 dB louder than it sounds)."""
    import numpy as np

    size = rate // 2
    windows = [samples[i:i + size] for i in range(0, samples.size - size + 1, size)] or [samples]
    levels = [float(np.sqrt(np.mean(np.square(w, dtype=np.float64)))) for w in windows if w.size]
    level = float(np.median(levels)) if levels else 0.0
    return 20 * np.log10(level) if level > 0 else -120.0


def bed_from(samples: np.ndarray | None, out: Path) -> float | None:
    """Write ``samples`` to ``out`` as a loop with a crossfaded seam (no click where it repeats) and return its
    steady level; None when there is under a second of sound or it is near-silent (``QUIET_DB``): such a bed is not
    boosted into hiss and clicks, it is made again or left out."""
    if samples is None or samples.size < LOOP_RATE:
        return None
    level = steady_db(samples)
    if level < QUIET_DB:
        return None
    samples = trim_quiet(samples)
    write_wav(out, loop_from(limit_peaks(samples)))
    return steady_db(samples)


def cut_from_clip(folder: Path, project: Project, shot_id: str, out: Path) -> float | None:
    """Write the shot's own sound, within its in and out points, as a loop to ``out``; its steady level, or None when
    it cannot (no sound, under a second, near-silent)."""
    shot = project.shot(shot_id)
    take = shot.active() if shot else None
    if take is None or not take.clip:
        return None
    start = float(shot.trimIn)  # type: ignore[union-attr]
    end = float(shot.trimOut) if shot.trimOut is not None else float(take.measuredSeconds or 0.0)  # type: ignore[union-attr]
    return bed_from(decode(media.inside(folder, take.clip), start, end), out)


# ---- the job ----

class AmbienceJob(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    projectId: str
    state: Literal["queued", "running", "done", "failed", "cancelled"] = "queued"
    total: int = 0
    made: list[str] = Field(default_factory=list)  # the first shot id of each scene given a bed
    measured: int = 0  # clips whose own sound was measured
    source: Literal["model", "clips"] | None = None
    notes: list[str] = Field(default_factory=list)
    error: str | None = None
    createdAt: float = 0.0
    finishedAt: float | None = None


class _Run:
    def __init__(self, job: AmbienceJob, store: Any, maker: Maker | None) -> None:
        self.job, self.store, self.maker = job, store, maker
        self.cancel_event = threading.Event()
        self.done = threading.Event()


JOBS: dict[str, _Run] = {}
_LOCK = threading.Lock()


def real_maker(request: Any, project: Project, job_id: str) -> Maker | None:
    """Makes one bed with the project's sound model through the Music Studio's sounds code, as a project job (the
    heavy slot's ``storyboard`` source: the chat model steps aside for it when memory is short). None: no model."""
    model, _reason = sound_model(project)
    if model is None or request is None:
        return None

    def make(caption: str, seconds: float) -> Path:
        from backend_service import music_library
        from backend_service.helpers.job_queue import HEAVY_JOBS
        from backend_service.routes.music import SoundGenerateRequest, generate_sound_locked

        body = SoundGenerateRequest(modelId=model["id"], caption=caption, seconds=seconds, loop=True,
                                    title=f"Ambience for {project.name}"[:200])
        with HEAVY_JOBS.slot("music", "storyboard", f"{project.name}: ambience"[:60], batch=job_id):
            result = generate_sound_locked(request, body, source="storyboard")
        item = next((i for i in result.get("items") or [] if i), None)
        path = music_library.audio_path(item["id"]) if item else None
        if not path:
            raise RuntimeError("The sound model made no sound.")
        music_library.set_origin(item["id"], project_id=project.id, project_name=project.name)
        return Path(path)

    make.model_max = model.get("maxSeconds")  # type: ignore[attr-defined]
    return make


def start(store: Any, project_id: str, request: Any = None, maker: Maker | None = None,
          use_model: bool = True) -> AmbienceJob:
    """Queue the job and run it in a thread; returns it as queued. ``ValueError`` when the beds are off, every scene
    has its bed and every clip is measured, or a job of this project is still going. ``maker`` replaces the sound
    model (tests); ``use_model`` False cuts every bed from the clips' own sound."""
    project = store.load(project_id)
    if any(r.job.projectId == project_id and not r.done.is_set() for r in list(JOBS.values())):
        raise ValueError("The ambience of this film is being made already.")
    scenes_left = left(project)
    if not scenes_left and not clip_sound.unmeasured(project):
        raise ValueError("Every scene has its ambience already." if project.export.sound.ambience
                         else "The ambience beds are off for this film.")
    job = AmbienceJob(id=new_id("aj"), projectId=project_id, total=len(scenes_left), createdAt=time.time())
    if maker is None and use_model:
        maker = real_maker(request, project, job.id)
    job.source = "model" if maker is not None else "clips"
    run = _Run(job, store, maker)
    with _LOCK:
        finished = [k for k, r in JOBS.items() if r.done.is_set()]
        for key in finished[:max(0, len(finished) - KEEP_JOBS)]:
            JOBS.pop(key, None)
        JOBS[job.id] = run
    queued = job.model_copy(deep=True)
    threading.Thread(target=_run, args=(run,), name=f"ambience-{job.id}", daemon=True).start()
    return queued


def get(job_id: str, project_id: str | None = None) -> AmbienceJob | None:
    with _LOCK:
        run = JOBS.get(job_id)
    if run is None or (project_id is not None and run.job.projectId != project_id):
        return None
    return run.job


def of_project(project_id: str) -> list[AmbienceJob]:
    with _LOCK:
        return [r.job for r in JOBS.values() if r.job.projectId == project_id]


def running(project_id: str) -> bool:
    return any(j.state in ("queued", "running") for j in of_project(project_id))


def cancel(job_id: str) -> AmbienceJob | None:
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


def _measure(run: _Run) -> None:
    """Measure the clips' own sound never measured (older takes, clips brought in), one save for all."""
    project = run.store.load(run.job.projectId)
    todo = [(shot.id, take.id, take.clip) for shot, take in clip_sound.unmeasured(project)]
    if not todo:
        return
    folder = run.store.folder(project.id)
    sounds = {}
    for shot_id, take_id, rel in todo:
        if run.cancel_event.is_set():
            return
        try:
            sounds[(shot_id, take_id)] = (rel, clip_sound.measure(media.inside(folder, rel)))
        except Exception:  # noqa: BLE001 - a clip that cannot be read stays unmeasured
            continue

    def change(p: Project, _folder: Path) -> None:
        for (shot_id, take_id), (rel, sound) in sounds.items():
            shot = p.shot(shot_id)
            take = shot.take(take_id) if shot else None
            if take is not None and take.clip == rel:
                take.sound = sound

    run.store.mutate(project.id, None, change, "measure_clip_sound", reversible=False)
    run.job.measured = len(sounds)


def _place(run: _Run, scene: Scene, path: Path, level_db: float) -> bool:
    """Put the bed in the project for ``scene`` (replacing beds that no longer match a scene, and an older bed of
    this scene), at the gain that brings its steady level to ``TARGET_RMS_DB``. False when the scene changed
    meanwhile."""
    gain = min(max(TARGET_RMS_DB - level_db, -30.0), 12.0)
    placed = {"ok": False}

    def change(p: Project, folder: Path) -> None:
        now = {(s.first, s.last): s for s in scenes(p)}
        if (scene.first, scene.last) not in now:
            return
        keep = {(s.first, s.last) for s in now.values()}
        stale = {a.id for a in beds(p) if a.anchor is None or (a.anchor.shotId, a.untilShot) not in keep
                 or a.anchor.shotId == scene.first}
        p.audio = [a for a in p.audio if a.id not in stale]
        p.captions = [c for c in p.captions if c.clipId not in stale]
        clip_id = new_id("a")
        rel = f"media/audio/{clip_id}{path.suffix.lower() or '.wav'}"
        digest = media.ingest(folder, path, rel)
        first_in_film = bool(p.shots) and min(p.shots, key=lambda s: s.order).id == scene.first
        source = AudioSource(path=rel, hash=digest, measuredSeconds=media.probe_seconds(folder / rel), label=label(scene))
        p.audio.append(AudioClip(id=clip_id, kind="sfx", role="ambience", source=source,
                                 anchor=Anchor(shotId=scene.first, offset=0.0 if first_in_film else -FADE / 2),
                                 untilShot=scene.last, loop=True, duck=True, fadeIn=FADE, fadeOut=FADE,
                                 gainDb=round(gain, 1)))
        placed["ok"] = True

    run.store.mutate(run.job.projectId, None, change, "place_ambience", reversible=False)
    return placed["ok"]


def _make_one(run: _Run, project: Project, scene: Scene) -> bool:
    handle, name = tempfile.mkstemp(prefix="chaosengine-ambience-", suffix=".wav")
    os.close(handle)
    scratch = Path(name)
    try:
        if run.maker is not None:
            seconds = ask_seconds(scene, getattr(run.maker, "model_max", None))
            for _attempt in range(2):  # a near-silent bed is made once more, never boosted
                level = bed_from(decode(run.maker(describe(project, scene), seconds)), scratch)
                if level is not None:
                    return _place(run, scene, scratch, level)
                if run.cancel_event.is_set():
                    return False
            run.job.notes.append(f"{label(scene)}: the sound model made near-silence twice.")
        shot_id = source_shot(project, scene)
        if shot_id is None:
            if run.maker is None:
                run.job.notes.append(f"{label(scene)}: no clip of the scene has sound to make it from.")
            return False
        level = cut_from_clip(run.store.folder(project.id), project, shot_id, scratch)
        if level is None:
            run.job.notes.append(f"{label(scene)}: the clip's sound is too quiet or could not be read.")
            return False
        return _place(run, scene, scratch, level)
    finally:
        scratch.unlink(missing_ok=True)


def _run(run: _Run) -> None:
    from backend_service.progress import GenerationCancelled

    job = run.job
    try:
        if not batch_turn.join(job.projectId, job.id, run.cancel_event.is_set):
            job.state = "cancelled"
            return
        job.state = "running"
        _measure(run)
        for scene in left(run.store.load(job.projectId)):
            if run.cancel_event.is_set():
                job.state = "cancelled"
                return
            if _make_one(run, run.store.load(job.projectId), scene):
                job.made.append(scene.first)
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


def status(project: Project, model_check: Callable[[Project], tuple[Any, Any]] | None = None) -> dict[str, Any]:
    """What the Timeline's sound card shows: the scenes and their beds, how beds would be made, and the clips whose
    music is muted."""
    model, reason = (model_check or sound_model)(project)
    way, why = how(project, lambda _p: (model, reason))
    numbered = {s.id: n for n, s in enumerate(sorted(project.shots, key=lambda s: s.order), start=1)}
    rows = []
    for scene in scenes(project):
        bed = bed_for(project, scene)
        rows.append({"first": scene.first, "last": scene.last, "shots": [numbered.get(i) for i in scene.shot_ids],
                     "place": scene.place.name if scene.place is not None else None,
                     "seconds": scene.seconds, "bed": bed.id if bed else None})
    music = [{"shotId": s.id, "number": numbered.get(s.id), "notes": s.active().sound.heldNotes}  # type: ignore[union-attr]
             for s in project.shots if clip_sound.music_muted(s)]
    estimate = None
    if model is not None:
        from backend_service.storyboard import score

        todo = left(project)
        if todo:
            try:
                one = score.estimate(model["id"], ask_seconds(todo[0], model.get("maxSeconds")), 1, sound=True)
                estimate = {"seconds": round((one.get("seconds") or 0) * len(todo), 1) or None,
                            "basis": one.get("basis")}
            except Exception:  # noqa: BLE001 - no figure
                estimate = None
    jobs = sorted(of_project(project.id), key=lambda j: j.createdAt)
    return {"on": project.export.sound.ambience, "scenes": rows, "left": len(left(project)),
            "how": way, "reason": why, "model": {"id": model["id"], "name": model.get("name")} if model else None,
            "unmeasured": len(clip_sound.unmeasured(project)), "music": music, "estimate": estimate,
            "job": jobs[-1].model_dump() if jobs else None}
