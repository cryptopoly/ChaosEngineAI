"""Batch generation for a storyboard: the shots that need work, ordered by kind, one Cancel for all.

A batch makes every still first, then every clip, and calls the injected ``unload`` between the two kinds
so a Mac does not hold an image and a video model at once. Each run adds a NEW take per shot (never an
overwrite) and makes it active when the shot's last step finishes; the take records the fingerprint the
dependency check compares. Locked shots are skipped, and naming a locked shot directly is refused,
unless ``force``. The generators are injected callables, so tests run without a model:
``make_still(shot, project) -> path`` and ``make_clip(shot, project, start_image) -> path``; either may
return ``(path, info)`` where info can carry ``measuredSeconds`` and ``settings``. Progress and results
are written into ``project.batches`` so a restart shows what finished.

Passes (S6): a ``draft`` run hands the generators a copy of the project at the draft size, and its takes are
marked ``draft``. ``what="final"`` redoes only the shots marked ``kept`` that have no finished final take: the
still with the quality model (``final_image_model``) at the project size, then the clip from that still.

Redo one half (S11): ``what="redo-clip"`` makes a new take that keeps the active still and has a new clip;
``what="redo-still"`` makes a new take with a new still that keeps the old clip until it is remade (the clip records
the still it started from, so ``deps.clip_outdated`` marks the shot stale and the next Make remakes only the clip).
Both ask the makers for a new seed (the shot's own seed is left alone) and keep the pass of the take they redo.

Pause and resume (S-M1): ``pause`` stops the run after the step in progress; the record becomes ``paused`` and its
``queued`` results are the steps left. A record a dead process left running is made ``paused`` by the store's
reconcile. ``resume`` continues a paused record under its own id from those steps; a still made before the pause
still gets its clip in the same take (the done result keeps its ``takeId``). Progress counts the whole batch.

Variations (``variations.py``): ``what="more-stills"`` / ``"more-clips"`` make ``count`` new takes per shot that are
never made the take in use and leave the shot's status alone. Turns (``batch_turn.py``): a second batch of the same
project waits as ``queued`` until the first has ended. A step's measured seconds start when the heavy slot is held.

Lines said in the clip (D0260, ``clip_lines``): a clip asked to say its shot's lines (``make_clip``'s info
``speech``) is heard by ``hear`` (speech-to-text) and made once more with a new seed when it did not say them; the
closer of the two is kept and its take records what was asked and heard (``Take.speech``).

The picture check (D0234, ``look_check``): a made clip is looked at by ``look`` (the loaded chat model, when it sees
pictures) and its take records the verdict (``Take.look``). Advice only: a check that cannot run leaves it unchecked.
The clips still unchecked when the batch ends (the chat model stepped aside for its still) go to ``look_later``, which
checks them once the model is back; a cancelled batch hands over none.

Lines refit (D0257): right before its first clip, a batch grows the shots whose clip it makes to fit their spoken
lines (``line_fit.lengths``, up to 8 s), whoever started it, so lines written after an earlier fit are not cut off.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from backend_service.progress import GenerationCancelled
from backend_service.storyboard import batch_turn, clip_lines, clip_sound, deps, media, variations
from backend_service.storyboard.automatic import has_vocal, lip_syncs
from backend_service.storyboard.deps import clip_outdated
from backend_service.storyboard.failure import classify
from backend_service.storyboard.models import (MAX_BATCHES, MAX_TAKES, BatchRecord, BatchResult, ClipLook, ClipSpeech, Project,
                                               RunAnyway, Shot, Take, new_id)
from backend_service.storyboard.store import LIVE_BATCHES, ProjectStore, RevisionConflict, StoreError
from backend_service.storyboard.variations import VARIATIONS

GenResult = Any  # str | Path | tuple[str | Path, dict]
MakeStill = Callable[[Shot, Project], GenResult]
MakeClip = Callable[[Shot, Project, "Path | None"], GenResult]
# ``stillSeconds`` / ``clipSeconds``: how long making that still or clip took here (the estimate reads them).
# ``stillWidth`` ... ``clipFps``: the size each half was made at (``quality.py``; ``width`` / ``height`` are the last half's).
# ``stillClock`` / ``clipClock``: "slot" when that time started once the heavy slot was held (older times may include
# the wait in the queue; the estimate prefers these). ``stillRefs``: how many reference pictures the still was made with.
# ``stillSteps`` / ``clipSteps``: the steps that half really ran, left out when its engine did not say (``steps`` alone
# is the still's, from before each half had its own). ``clipTakes``: the lip-sync takes ``clipSeconds`` covers. None of
# these is in the fingerprint.
_SETTING_KEYS = ("model", "seed", "steps", "width", "height", "frames", "fps", "guidance", "stillSeconds", "clipSeconds",
                 "stillModel", "clipModel", "stillSeed", "clipSeed", "style", "cast", "castNote",
                 "stillWidth", "stillHeight", "clipWidth", "clipHeight", "clipFps", "stillClock", "clipClock", "stillRefs",
                 "stillSteps", "clipSteps", "clipTakes")
# What a clip-only take keeps of the still, the style and cast it went in with among them (B1512: deps.fingerprint).
_STILL_KEYS = ("stillModel", "stillSeed", "stillWidth", "stillHeight", "stillRefs", "stillSteps", "style", "cast", "castNote",
               *deps.STILL_NOTES)
KEEP_BATCHES = 20
_OPEN_STATES = ("queued", "running", "paused")  # a record still waiting, making or resumable: never pruned
BATCHES: dict[str, "Batch"] = {}
_BATCHES_LOCK = threading.Lock()


def keep_records(records: list[BatchRecord], project: Project | None = None) -> list[BatchRecord]:
    """The newest ``KEEP_BATCHES`` records, in order, plus every open one however old: a run waiting its turn or
    paused keeps its record when many runs end at once (B1504). Only ended records are dropped. Given the project, a
    paused record that needs no one (``batch_queue.superseded``: its shots gone, its source pictures discarded) counts
    as ended (B1512): the bar hides it and cannot cancel it, so it would pile up."""
    from backend_service.storyboard.batch_queue import superseded

    def is_open(r: BatchRecord) -> bool:
        return r.state in _OPEN_STATES and not (r.state == "paused" and project is not None and superseded(project, r))

    room = max(0, KEEP_BATCHES - sum(is_open(r) for r in records))
    ended = [r for r in records if not is_open(r)]
    drop = {id(r) for r in ended[:max(0, len(ended) - room)]}
    return [r for r in records if id(r) not in drop]


class BatchRefused(StoreError):
    pass


def _look_unless_stopped(look: Any, cancel: threading.Event, shot: Shot, project: Project, clip: Path) -> Any:
    """The picture check of a made clip (D0234, advice only), given up when Stop is pressed: the check waits on the
    chat model, which has no time limit, so it runs on its own thread and a Stop ends the wait (the clip goes
    unchecked). A broken check never costs the clip."""
    out: list[Any] = [None]

    def run() -> None:
        try:
            out[0] = look(shot, project, clip)
        except Exception:  # noqa: BLE001 - a broken check never costs the clip
            out[0] = None

    worker = threading.Thread(target=run, name="storyboard-look-check", daemon=True)
    worker.start()
    while worker.is_alive() and not cancel.is_set():
        worker.join(0.2)
    return None if worker.is_alive() else out[0]


TOO_MANY_RUNS = (f"This project already keeps {MAX_BATCHES} runs that are waiting or paused. "
                 "Resume or cancel some of them first.")
ROOM_NOTE = (f"Cancelled to make room for a new run: a project keeps at most {MAX_BATCHES} runs, and this was the "
             "oldest paused one.")


def make_room(records: list[BatchRecord], count: int) -> None:
    """Cancel the ``count`` oldest paused records (S5): only the newest paused run is offered to resume, so older
    ones would pile up unseen until a new run is refused. Their waiting steps say why."""
    now = time.time()
    for record in [r for r in records if r.state == "paused" and r.id not in LIVE_BATCHES][:max(0, count)]:
        record.state, record.finishedAt = "cancelled", now
        for result in record.results:
            if result.state in ("queued", "running"):
                result.state, result.error = "cancelled", ROOM_NOTE


REDO = ("redo-clip", "redo-still")
NOTHING_TO_REDO = ("Nothing to redo: no unlocked shot has a take with that half yet (or it is an upload). "
                   "To make shots that have no take, use what: still, clip or both.")
WHATS = ("still", "clip", "both", "final", *REDO, *VARIATIONS)
_CLIP_WHATS = ("clip", "both", "final", "redo-clip", "more-clips")  # a clip may start from a picture
__all__ = ["clip_outdated"]


def draft_size(width: int, height: int, min_side: int | None = None, multiple: int = 16) -> tuple[int, int]:
    """The size of a draft: half the project size on the model's size grid (``multiple``: 16 for pictures, the video
    model's own for clips) with the film's shape kept, at least 256 a side, never below the model's minimum short side
    and never above the project size. A 1280 x 720 film drafts at 640 x 368 on 16, 640 x 352 on 32 and 576 x 320 on
    64, each within the export's fill tolerance, where the old 640 x 384 (5:3) was shown with black bars."""
    from backend_service.helpers.generation_limits import _keep_shape, snap_to_multiple

    lo = max(256, multiple)
    factor = max(0.5, lo / min(width, height), (min_side or 0) / min(width, height))
    if factor >= 1.0:
        return width, height
    want_w, want_h = round(width * factor), round(height * factor)
    hi = max(width, height)
    snapped = (snap_to_multiple(want_w, multiple, lo=lo, hi=hi), snap_to_multiple(want_h, multiple, lo=lo, hi=hi))
    size = _keep_shape(want_w, want_h, snapped, multiple, lo, hi)
    return (width, height) if size[0] > width or size[1] > height else size


def needs_final(shot: Shot) -> bool:
    """A kept shot that has no finished final take yet (a final pass with no shot ids works on these)."""
    if not shot.kept or shot.startFrom == "upload" or shot.status == "missing":
        return False
    take = shot.active()
    finished = take is not None and take.renderPass == "final" and bool(take.clip)
    return not finished or shot.redo or shot.status in ("stale", "failed")


def needs_work(shot: Shot, what: str = "both") -> bool:
    """A shot a batch works on when no shot ids are given. A still-only take needs its clip (not for a stills batch)."""
    if what == "final":
        return needs_final(shot)
    if what in VARIATIONS:
        return variations.can_vary(shot, what)
    if shot.startFrom == "upload" or shot.status == "missing":
        return False
    if what in REDO:  # a take to redo half of; a new still needs a shot that makes one
        return shot.active() is not None and (what == "redo-clip" or shot.startFrom == "generate")
    if what != "still" and still_only(shot):
        return True
    if what == "still" and clip_outdated(shot) and not shot.redo:
        return False  # its still is the new one: only the clip is behind
    return shot.redo or shot.active() is None or shot.status in ("idle", "stale", "failed")


def still_only(shot: Shot) -> bool:
    """The active take has a still and no clip yet (an imported still, or a batch that made only stills)."""
    take = shot.active()
    return take is not None and bool(take.still) and not take.clip


def _split(result: GenResult) -> tuple[Path, dict[str, Any]]:
    if isinstance(result, tuple):
        return Path(result[0]), dict(result[1] or {})
    return Path(result), {}


def _clean_settings(raw: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in _SETTING_KEYS:
        value = raw.get(key)
        if isinstance(value, (bool, int, float)) or (isinstance(value, str) and "/" not in value and "\\" not in value):
            out[key] = value if not isinstance(value, str) else value[:200]
        elif isinstance(value, str) and key in ("model", "stillModel", "clipModel"):
            out[key] = value.replace("\\", "/")[:200]  # a repo id like org/name, never a folder
    return out


def _remove_frame(frame: Path) -> None:
    """Delete an extracted last frame and its folder when that folder is now empty (never anything else)."""
    try:
        frame.unlink(missing_ok=True)
        frame.parent.rmdir()
    except OSError:
        pass


def put_media(folder: Path, shot: Shot, take: Take, kind: str, path: Path, info: dict[str, Any]) -> None:
    """Copy a made still or clip into ``take`` with its hash, its settings and, for a clip, its length and the
    still it started from (``deps.clip_outdated``)."""
    src = media.resolve_source(str(path), {"image"} if kind == "still" else {"video"})
    rel = f"media/{shot.id}/{take.id}/{kind}{src.suffix.lower()}"
    digest = media.ingest(folder, src, rel)
    replaced = ("steps", "stillSteps") if kind == "still" else ("clipSteps", "clipTakes")  # never the count of the half this replaces
    settings = {**{k: v for k, v in take.settings.items() if k not in replaced}, **_clean_settings(info.get("settings") or {})}
    if kind == "still":
        take.still, take.hashes = rel, {**take.hashes, "still": digest}
    else:
        measured = info.get("measuredSeconds") or media.probe_seconds(media.inside(folder, rel))
        take.clip, take.hashes, take.measuredSeconds = rel, {**take.hashes, "clip": digest}, measured
        if take.still and "still" in take.hashes and shot.startFrom == "generate":
            settings["clipStill"] = take.hashes["still"]  # the still this clip started from (deps.clip_outdated)
        clip_sound.measure_take(folder, take)  # its level, and music in it (B1491); a read that fails measures nothing
        speech = info.get("speech")
        take.speech = speech if isinstance(speech, ClipSpeech) else None  # the lines it says itself (D0260)
        look = info.get("look")
        take.look = look if isinstance(look, ClipLook) else None  # the picture check of the clip (D0234)
    take.settings = settings
    take.generated = True  # also in a take that came with the person's own picture (VID-06)


def other_takes(folder: Path, shot: Shot, made: Take, info: dict[str, Any]) -> None:
    """B0606: the lip-sync takes the sync score did not keep (``otherClips``) join the shot as takes it does not use,
    each with the kept take's picture, so the takes strip offers them one click away. Never past ``MAX_TAKES``; a
    file that cannot be read is left in the Video Gallery only."""
    settings = {k: v for k, v in (info.get("settings") or {}).items() if k not in ("clipSeconds", "clipClock", "clipTakes")}
    for other in info.get("otherClips") or []:
        if len(shot.takes) >= MAX_TAKES:
            return
        take = Take(id=new_id("t"), createdAt=time.time(), origin="batch", renderPass=made.renderPass)
        take.still, take.hashes = made.still, ({"still": made.hashes["still"]} if "still" in made.hashes else {})
        take.settings = {k: v for k, v in made.settings.items() if k in _STILL_KEYS}
        seed = other.get("seed")
        try:
            put_media(folder, shot, take, "clip", Path(str(other["path"])),
                      {"settings": {**settings, "seed": seed, "clipSeed": seed}})
        except Exception:  # noqa: BLE001 - a missing or unreadable file stays a gallery clip
            continue
        shot.takes.append(take)


class Batch:
    def __init__(
        self,
        store: ProjectStore,
        project_id: str,
        what: str,
        make_still: MakeStill,
        make_clip: MakeClip,
        unload: Callable[[str], None] = lambda kind: None,
        last_frame: Callable[[Path], Path] | None = None,
        stop_running: Callable[[str], bool] | None = None,
        shot_ids: list[str] | None = None,
        force: bool = False,
        clip_image_refusal: Callable[[Project], str | None] | None = None,
        draft: bool | None = None,  # a variation reads None as "the size of what it varies"
        draft_sizes: dict[str, tuple[int, int]] | None = None,
        final_image_model: str | None = None,
        draft_image_model: str | None = None,
        count: int | None = None,
        take_id: str | None = None,
    ) -> None:
        if what not in WHATS:
            raise BatchRefused("what must be still, clip, both or final.")
        # Variations: ``count`` takes per shot, clips from ``take_id``'s picture; ``draft`` None follows the size rule.
        self.count, self.take_id, self.variation = variations.check_request(what, count, take_id, shot_ids), take_id, what in VARIATIONS
        self._sources: dict[str, str | None] = {}  # variations: shot id -> the take whose picture its clips start from
        self.numbering: tuple[int, int] | None = None  # variations: (this one, of how many) of the running step
        self.waiting = False  # in line behind another batch of this project (batch_turn)
        self._held: float | None = None  # monotonic time the running step got the heavy slot
        if draft and what in ("final", *REDO):
            raise BatchRefused("A final pass or a redo is not a draft (a redo keeps the pass of the take it redoes).")
        self.id = new_id("b")
        self.store, self.project_id, self.what = store, project_id, what
        self.make_still, self.make_clip, self.unload = make_still, make_clip, unload
        self.last_frame, self.stop_running = last_frame, stop_running
        self.shot_ids, self.force = shot_ids, force
        self.run_anyway: tuple[RunAnyway, ...] = ()  # the person's "Run anyway", this run only
        # Passes (S6): drafts are made at ``draft_sizes`` ({"still"|"clip": (w, h)}); a final pass uses the quality model.
        self.draft, self.draft_sizes, self.final_image_model = draft, dict(draft_sizes or {}), final_image_model
        self.draft_image_model = draft_image_model  # a draft still uses this (fast) model when set, else the project's
        self.render_pass = "draft" if draft else "final"
        self._shot_pass: dict[str, str] = {}  # redo kinds: shot id -> the pass of the take being redone
        # Why the project's video model cannot start a clip from an image (None when it can or is unknown).
        self.clip_image_refusal = clip_image_refusal
        self.clip_vocal_refusal: Callable[[Project], str | None] | None = None  # and why it cannot follow a vocal (SF-01)
        # D0260: speech-to-text on a made clip that was asked to say lines (``clip_lines.Hear``); None checks nothing.
        self.hear: clip_lines.Hear | None = None
        # D0234: a chat model that sees pictures looks at each made clip (``look_check.Look``); None checks nothing.
        self.look: Callable[[Shot, Project, Path], ClipLook | None] | None = None
        # B1476: given (store, project id, [(shot id, take id)]) of this batch's clips left unchecked, at its end.
        self.look_later: Callable[[ProjectStore, str, list[tuple[str, str]]], None] | None = None
        self._refusal: tuple[Any, tuple[str | None, str | None]] | None = None  # (video model, reasons) cache
        self.cancel_event = threading.Event()
        self.pause_event = threading.Event()
        self.done = threading.Event()
        self._prior = {"still": 0, "clip": 0}  # steps of each kind that ended before a resume (S-M1)
        self.steps: list[tuple[str, str]] = []  # (shot id, still|clip), stills first
        self._takes: dict[str, str] = {}  # shot id -> take made in this run
        self._began: float | None = None  # monotonic start of ``run``
        self._finished_steps: list[tuple[str, float]] = []  # (kind, seconds) of steps that made their output
        self._current: tuple[str, str, float] | None = None  # (shot id, kind, monotonic start) of the running step
        self._processed = 0  # steps that ended, made or not
        # The models a run would use, for the catalogue price of a step no earlier step has measured (FU-153).
        self._variants: tuple[dict[str, Any] | None, dict[str, Any] | None] = (None, None)
        self._draft_variant: dict[str, Any] | None = None  # the still model of a draft-size step when sizes mix
        self._prices: dict[tuple[str, str], tuple[float, str] | None] = {}  # (shot id, kind) -> (seconds, basis)

    # ---- planning ----
    def plan(self, project: Project) -> list[tuple[str, str, str | None]]:
        """(shot id, kind, skip reason) for every step, stills first."""
        if self.shot_ids is not None:
            unknown = [i for i in self.shot_ids if project.shot(i) is None]
            if unknown:
                ids = ", ".join(f"{n}={s.id}" for n, s in enumerate(sorted(project.shots, key=lambda s: s.order), start=1))
                raise BatchRefused(f"Unknown shot ids: {', '.join(unknown)}. This project's shots in order (number=id): {ids}.")
            locked = [i for i in self.shot_ids if project.shot(i).locked]  # type: ignore[union-attr]
            if locked and not self.force:
                raise BatchRefused(f"Shots {', '.join(locked)} are locked. Unlock them or pass force.")
            shots = [s for s in project.shots if s.id in set(self.shot_ids)]
        else:
            shots = [s for s in project.shots if needs_work(s, self.what) and (self.force or not s.locked)]
        if self.variation:
            return variations.plan(project, shots, self.what, self.count, self.take_id, lambda s: self._refused(project, s))
        if self.what == "final":
            return self._plan_final(project, shots)
        if self.what in REDO:
            return self._plan_redo(project, shots)
        stills, clips = [], []
        for shot in shots:
            # A clip that would ignore its still or its chain is refused, and its still is not made for nothing.
            blocked = self._refused(project, shot) if self.what in ("clip", "both") else None
            if self.what in ("still", "both"):
                if self.what == "both" and (still_only(shot) or clip_outdated(shot)) and not shot.redo:
                    pass  # its still is there: only the clip is missing (or behind), made from that still
                elif shot.startFrom == "generate":
                    stills.append((shot.id, "still", blocked))
                elif self.what == "still":
                    stills.append((shot.id, "still", f"starts from {shot.startFrom}; no still to make"))
            if self.what in ("clip", "both"):
                clips.append((shot.id, "clip", "upload shot; import a clip" if shot.startFrom == "upload" else blocked))
        return stills + clips

    def _plan_final(self, project: Project, shots: list[Shot]) -> list[tuple[str, str, str | None]]:
        """A new still for every kept shot that starts from one, then every clip (from the new still)."""
        stills, clips = [], []
        for shot in shots:
            if shot.startFrom == "upload":
                clips.append((shot.id, "clip", "upload shot; import a clip"))
                continue
            blocked = self._refused(project, shot)
            if shot.startFrom == "generate":
                stills.append((shot.id, "still", blocked))
            clips.append((shot.id, "clip", blocked))
        return stills + clips

    def _plan_redo(self, project: Project, shots: list[Shot]) -> list[tuple[str, str, str | None]]:
        """One step per shot: a new still (shots that start from one) or a new clip (from the active still)."""
        if self.what == "redo-still":
            # Named shots get the same rule as the form without ids: a redo needs a take to redo (FU-188 item 7).
            return [(s.id, "still", f"starts from {s.startFrom}; no still to make" if s.startFrom != "generate"
                     else None if s.active() is not None else "no take yet; make the shot first")
                    for s in shots]
        steps = []
        for shot in shots:
            take = shot.active()
            if shot.startFrom == "upload":
                reason = "upload shot; import a clip"
            elif shot.startFrom == "generate" and not (take and take.still):
                reason = "no still yet; make the shot first"
            else:
                reason = self._refused(project, shot)
            steps.append((shot.id, "clip", reason))
        return steps

    def _pass(self, shot_id: str | None) -> str:
        return self._shot_pass.get(shot_id or "", self.render_pass)

    def run_project(self, project: Project, kind: str, shot_id: str | None = None) -> Project:
        """The project the generators see for one step: the draft size for a draft (or a redo of a draft take), the
        quality model for a final pass. A copy; the stored project never changes."""
        changes: dict[str, Any] = {}
        if self._pass(shot_id) == "draft" and kind in self.draft_sizes:
            changes["width"], changes["height"] = self.draft_sizes[kind]
            if kind == "still" and self.draft_image_model:
                changes["imageModel"] = self.draft_image_model
        if self.what == "final" and kind == "still":
            changes["imageModel"] = self.final_image_model or project.defaults.finalImageModel or project.defaults.imageModel
        if not changes:
            return project
        return project.model_copy(update={"defaults": project.defaults.model_copy(update=changes)})

    def _refusals(self, project: Project) -> tuple[str | None, str | None]:
        """Why the project's video model cannot start a clip from a picture, and why it cannot follow a vocal."""
        sung = has_vocal(project)
        key = (project.defaults.videoModel, sung)
        if self._refusal is None or self._refusal[0] != key:
            self._refusal = (key, (self.clip_image_refusal(project) if self.clip_image_refusal else None,
                                   self.clip_vocal_refusal(project) if self.clip_vocal_refusal and sung else None))
        return self._refusal[1]

    def _refused(self, project: Project, shot: Shot) -> str | None:
        """Why no clip of this shot can be made with the project's video model; None when it can."""
        picture, vocal = self._refusals(project)
        return (picture if shot.startFrom in ("generate", "previous-shot") else None) or (vocal if lip_syncs(shot) else None)

    def start(self, expected_revision: int | None) -> Project:
        """Record the batch and mark its shots queued (revision-checked); then call ``run`` (or ``start_thread``)."""

        def change(p: Project, folder: Path) -> None:
            steps = self.plan(p)
            if not any(reason is None for _, _, reason in steps):
                refusals = self._refusals(p) if self.what in _CLIP_WHATS else ()
                refusal = next((reason for _, _, reason in steps if reason in refusals), None)
                if refusal:
                    raise BatchRefused(refusal)
                if self.variation:
                    raise BatchRefused(variations.nothing(self.what, steps))
                if self.what == "final":
                    raise BatchRefused("Nothing for a final pass: mark the shots to keep first (or every kept shot already has a final take).")
                if self.what in REDO:
                    raise BatchRefused(NOTHING_TO_REDO)
                raise BatchRefused("Nothing to generate: every shot is done, locked or an upload.")
            steps = variations.room(p, steps, self.variation)  # the 50 take limit, before anything is made
            results = [BatchResult(shotId=s, kind=k, state="skipped" if r else "queued", error=r) for s, k, r in steps]  # type: ignore[arg-type]
            self.steps = [(s, k) for s, k, r in steps if r is None]
            if self.variation:
                variations.prepare(self, p, results)
            for shot_id in {s for s, _ in self.steps} if not self.variation else ():
                shot = p.shot(shot_id)
                shot.status = "queued"  # type: ignore[union-attr]
                if self.what in REDO and shot.active() is not None:  # type: ignore[union-attr]
                    self._shot_pass[shot_id] = shot.active().renderPass  # type: ignore[union-attr]
            draft = all(r.draft for r in results if r.state == "queued") if self.variation else bool(self.draft)
            record = BatchRecord(id=self.id, what=self.what, force=self.force, draft=draft,  # type: ignore[arg-type]
                                 runAnyway=list(self.run_anyway),
                                 state="queued" if batch_turn.busy(self.project_id) else "running",
                                 createdAt=time.time(), results=results)
            kept = keep_records(p.batches + [record], p)
            if len(kept) > MAX_BATCHES:
                make_room(kept, len(kept) - MAX_BATCHES)
                kept = keep_records(kept, p)
            if len(kept) > MAX_BATCHES:
                raise BatchRefused(TOO_MANY_RUNS)
            p.batches = kept

        if self.what in _CLIP_WHATS:
            self._refusals(self.store.load(self.project_id))  # look the model up before taking the lock
        LIVE_BATCHES.add(self.id)
        try:
            project = self.store.mutate(self.project_id, expected_revision, change, "batch start", reversible=False)
        except (StoreError, RevisionConflict):
            LIVE_BATCHES.discard(self.id)
            raise
        except ValidationError as exc:  # B1512: never a raw error, and the id is free again
            LIVE_BATCHES.discard(self.id)
            raise StoreError(f"Cannot start this run: {exc.errors()[0]['msg']}") from exc
        with _BATCHES_LOCK:
            for old in [b for b in BATCHES.values() if b.done.is_set()][:-KEEP_BATCHES]:
                BATCHES.pop(old.id, None)
            BATCHES[self.id] = self
        return project

    def resume(self, batch_id: str, expected_revision: int | None) -> Project:
        """Take over the paused record ``batch_id`` and queue its remaining steps (revision-checked); then ``run``."""
        from backend_service.storyboard.batch_queue import resume_record

        return resume_record(self, batch_id, expected_revision)

    def pause(self) -> bool:
        """Stop after the step in progress; the record becomes ``paused`` with its remaining steps kept. A step that
        only waits behind another job leaves the queue at once and is one of those kept."""
        if self.done.is_set():
            return False
        self.pause_event.set()
        from backend_service.helpers.job_queue import HEAVY_JOBS

        HEAVY_JOBS.cancel_waiting(batch=self.id)
        return True

    @property
    def pausing(self) -> bool:
        """Paused, and not cancelled as well: a cancel ends the batch for good."""
        return self.pause_event.is_set() and not self.cancel_event.is_set()

    def start_thread(self) -> None:
        threading.Thread(target=self.run, name=f"storyboard-{self.id}", daemon=True).start()

    def cancel(self) -> bool:
        if self.done.is_set():
            return False
        self.cancel_event.set()
        from backend_service.helpers.job_queue import HEAVY_JOBS

        HEAVY_JOBS.cancel_batch(self.id, self.stop_running)
        return True

    # ---- running ----
    def _update(self, change: Callable[[Project, Path], None], op: str = "batch") -> Project:
        return self.store.mutate(self.project_id, None, change, op, reversible=False)

    def _result(self, p: Project, shot_id: str, kind: str) -> BatchResult | None:
        record = next((b for b in p.batches if b.id == self.id), None)
        if record is None:
            return None
        if self.variation:  # several steps share a shot and a kind: the running one, else the next one waiting
            return variations.result_for(record, shot_id, kind)
        return next((r for r in record.results if r.shotId == shot_id and r.kind == kind and r.state != "skipped"), None)

    def slot_held(self) -> None:
        """The running step holds the heavy slot: its clock starts now, not while it waited in the queue."""
        self._held = time.monotonic()
        if self._current is not None:
            self._current = (self._current[0], self._current[1], self._held)

    def _last_step(self, shot_id: str, kind: str) -> bool:
        return kind == "clip" or (shot_id, "clip") not in self.steps

    def use_models(self, image_variant: dict[str, Any] | None, video_variant: dict[str, Any] | None,
                   draft_image_variant: dict[str, Any] | None = None) -> None:
        """Name the models this run uses, so a step no earlier step has measured is priced from the catalogue.
        ``draft_image_variant``: the still model a draft-size step uses in a run whose shots differ in size (a
        variation run with no size asked)."""
        self._variants = (image_variant, video_variant)
        self._draft_variant = draft_image_variant
        self._prices.clear()

    def _catalog_price(self, shot_id: str, kind: str) -> tuple[float, str] | None:
        """(seconds, basis) for one step from ``estimate.estimate`` (this project's takes, else the catalogue scaled
        to the project's size and the shot's frames), or None when no model is known or it has no figure."""
        key = (shot_id, kind)
        if key not in self._prices:
            price = None
            image = self._variants[0]
            variant = self._variants[0 if kind == "still" else 1]
            if variant is not None:
                try:
                    from backend_service.storyboard.estimate import estimate

                    draft = self._pass(shot_id) == "draft"
                    if draft and self._draft_variant is not None:  # a draft-size step of a run whose sizes mix
                        image = self._draft_variant
                        variant = image if kind == "still" else variant
                    got = estimate(
                        self.store.load(self.project_id), self.store.folder(self.project_id), what=kind,
                        shot_ids=[shot_id], image_variant=image, video_variant=self._variants[1], missing=[],
                        render_pass="draft" if draft else "final", sizes=self.draft_sizes if draft else None,
                    )
                    if isinstance(got.get("seconds"), (int, float)) and got["seconds"] > 0:
                        price = (float(got["seconds"]), "clips" if got.get("basis") == "measured" else "catalog")
                except Exception:  # noqa: BLE001 - a price is a nicety; no price means elapsed time only
                    price = None
            self._prices[key] = price
        return self._prices[key]

    def progress(self) -> dict[str, Any]:
        """Where the run is, for ``job_status`` and the UI: "clip 2 of 4", elapsed, and time left
        (``batch_queue.live_progress``)."""
        from backend_service.storyboard.batch_queue import live_progress

        return live_progress(self)

    def run(self) -> None:
        state = "done"
        try:
            if not batch_turn.take(self):  # waits for the project's other batch; cancelled or paused meanwhile
                state = "cancelled" if self.cancel_event.is_set() else "paused"
                return
            self._began = time.monotonic()
            ran_still = False
            fitted = False
            for shot_id, kind in self.steps:
                if self.cancel_event.is_set():
                    state = "cancelled"
                    break
                if self.pause_event.is_set():
                    state = "paused"
                    break
                if kind == "clip" and ran_still:
                    self.unload("image")
                    ran_still = False
                if kind == "clip" and not fitted:
                    fitted = True
                    self._fit_lines()
                if kind == "still":
                    ran_still = True
                ok = self._step(shot_id, kind)
                self._processed += 1
                if not ok:
                    state = "paused" if self.pausing and self._held is None else "cancelled"
                    break
            if any(r.state == "failed" for r in self.record().results) and state == "done":
                state = "failed"
        finally:
            self._finish(state)
        if state != "cancelled":
            self._hand_over_unchecked()

    def _hand_over_unchecked(self) -> None:
        """The clips this batch made that have no picture check yet go to ``look_later`` (B1476). Never raises."""
        if self.look is None or self.look_later is None:
            return
        try:
            project = self.store.load(self.project_id)
            record = next((b for b in project.batches if b.id == self.id), None)
            pending = []
            for result in record.results if record is not None else ():
                shot = project.shot(result.shotId) if result.kind == "clip" and result.state == "done" else None
                take = shot.take(result.takeId) if shot is not None and result.takeId else None
                if take is not None and take.clip and take.look is None:
                    pending.append((shot.id, take.id))
            if pending:
                self.look_later(self.store, self.project_id, pending)
        except Exception:  # noqa: BLE001 - a check that cannot run leaves the clips unchecked
            pass

    def _fit_lines(self) -> None:
        """Grow the shots whose clip this batch makes to fit their spoken lines (D0257). Variations leave the shot's
        length alone: their takes are not the take in use."""
        if self.variation:
            return
        from backend_service.storyboard.line_fit import lengths

        remaking = {s for s, k in self.steps if k == "clip"}
        if not lengths(self.store.load(self.project_id), remaking):
            return

        def change(p: Project, _folder: Path) -> None:
            for shot_id, seconds in lengths(p, remaking).items():
                p.shot(shot_id).seconds = seconds  # type: ignore[union-attr]

        self._update(change, "fit_lines")

    def record(self) -> BatchRecord:
        project = self.store.load(self.project_id)
        found = next((b for b in project.batches if b.id == self.id), None)
        if found is None:
            raise StoreError("This batch is no longer in the project.")
        return found

    def _step(self, shot_id: str, kind: str) -> bool:
        """Run one step; False when the batch was cancelled."""

        def running(p: Project, folder: Path) -> None:
            shot, result = p.shot(shot_id), self._result(p, shot_id, kind)
            if shot is not None and not self.variation:
                shot.status = "running"
            if result is not None:
                result.state = "running"
            self.numbering = variations.numbering(next((b for b in p.batches if b.id == self.id), None), result)

        try:
            project = self._update(running)
            shot = project.shot(shot_id)
            if shot is None:
                raise StoreError("the shot was removed")
            if self.variation and len(shot.takes) >= MAX_TAKES:  # another run filled it since the start: before the render
                raise StoreError(variations.limit_text(project, shot))
            began = time.monotonic()
            self._current, self._held = (shot_id, kind, began), None
            # A redo or a variation asks for a new seed; the shot keeps its own (the fingerprint and the next Make use it).
            made_shot = shot.model_copy(update={"seed": None}) if self.what in REDO or self.variation else shot
            with batch_turn.step(self):
                if kind == "still":
                    path, info = _split(self.make_still(made_shot, self.run_project(project, kind, shot_id)))
                else:
                    start = self._start_image(project, shot)
                    try:
                        path, info = _split(self.make_clip(made_shot, self.run_project(project, kind, shot_id), start))
                        if isinstance(info.get("speech"), dict):
                            path, info = self._check_speech(made_shot, project, kind, shot_id, start, path, info)
                    finally:
                        if start is not None and shot.startFrom == "previous-shot":
                            _remove_frame(start)
            # The measured time of this step rides with the take; the estimate uses it for this model next time.
            # It starts when the heavy slot was held: the wait behind other jobs is not making time.
            took = time.monotonic() - (self._held or began)
            if kind == "clip" and self.look is not None and not self.cancel_event.is_set():
                look = _look_unless_stopped(self.look, self.cancel_event, made_shot, project, Path(path))
                if look is not None:
                    info = {**info, "look": look}
            made = dict(info.get("settings") or {})
            staged = None
            if kind == "still":  # B1508: a still larger than asked (a model's own smallest side) is shrunk to that size
                asked = self.run_project(project, kind, shot_id).defaults
                staged = media.fit_picture(self.store.folder(self.project_id), Path(path), asked.width, asked.height)
                if staged is not None:
                    path, made["width"], made["height"] = staged, asked.width, asked.height
            made[f"{kind}Seconds"] = round(took, 2)
            if self._held is not None:
                made[f"{kind}Clock"] = "slot"
            self._finished_steps.append((kind, took))
            if made.get("model"):
                made[f"{kind}Model"] = made["model"]
            if made.get("seed") is not None:
                made[f"{kind}Seed"] = made["seed"]
            for key in ("width", "height") + (("fps",) if kind == "clip" else ()):
                if made.get(key) is not None:
                    made[f"{kind}{key.capitalize()}"] = made[key]
            info = {**info, "settings": made}
            try:
                self._update(lambda p, folder: self._store_output(p, folder, shot_id, kind, path, info))
            finally:
                if staged is not None:
                    staged.unlink(missing_ok=True)  # the take holds its own link or copy
            self._current = None
            return True
        except GenerationCancelled:
            self._current = None
            if not (self.pausing and self._held is None):  # else it never began: a step left for the resume
                self._update(lambda p, folder: self._mark(p, shot_id, kind, "cancelled", None))
            return False
        except Exception as exc:  # noqa: BLE001 - recorded on the shot, the batch goes on
            self._current = None
            if self.cancel_event.is_set():
                # The studio reports a stopped run as an error of its own; the user cancelled, so the shot keeps its last take.
                self._update(lambda p, folder: self._mark(p, shot_id, kind, "cancelled", None))
                return False
            detail = getattr(exc, "detail", None)
            if isinstance(detail, dict):
                detail = detail.get("message") or detail.get("localized")
            message = media.scrub(detail or str(exc) or type(exc).__name__)
            code = classify(message, exc)  # audit change 5: a stable code beside the raw text
            self._update(lambda p, folder: self._mark(p, shot_id, kind, "failed", message, code))
            return not self.cancel_event.is_set()

    def _check_speech(self, shot: Shot, project: Project, kind: str, shot_id: str, start: Path | None, path: Path,
                      info: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
        """Hear the clip's lines (D0260). A clip that did not say them is made once more with a new seed and the
        closer of the two kept; either way ``info["speech"]`` becomes the take's record (``ClipSpeech``)."""
        import secrets

        asked = info["speech"]
        record = clip_lines.judge(asked, self._unless_paused(lambda: self.hear(path) if self.hear is not None else None))
        if record.ok is False and not self.cancel_event.is_set() and not self.pause_event.is_set():
            again = shot.model_copy(update={"seed": secrets.randbelow(2**31 - 1)})
            made = self._unless_paused(lambda: self.make_clip(again, self.run_project(project, kind, shot_id), start))
            if made is None:
                return path, {**info, "speech": record}
            path2, info2 = _split(made)
            second = clip_lines.judge(info2.get("speech") or asked, self._unless_paused(
                lambda: self.hear(path2) if self.hear else None), tries=2)
            if clip_lines.better(record, second):
                path, info, record = path2, info2, second
            else:
                record = record.model_copy(update={"tries": 2})
        return path, {**info, "speech": record}

    def _unless_paused(self, work: Callable[[], Any]) -> Any:
        """``work``'s result, or None when a pause took it out of the queue: the clip already made is kept."""
        try:
            return work()
        except GenerationCancelled:
            if not self.pausing:
                raise
            return None

    def _start_image(self, project: Project, shot: Shot) -> Path | None:
        folder = self.store.folder(self.project_id)
        if shot.startFrom == "text":
            return None  # the shot asked for no picture, even when an older take left a still behind
        if shot.startFrom == "previous-shot":
            prev = deps.previous_shot(project, shot)
            take = prev.active() if prev else None
            if take is None or not take.clip:
                raise StoreError("the previous shot has no clip to continue from")
            if self.last_frame is None:
                raise StoreError("no last-frame extractor is set up")
            return self.last_frame(media.inside(folder, take.clip))
        if not self.variation and shot.id in self._takes and shot.take(self._takes[shot.id]) is None:
            # B1507: the picture this run made for the shot was discarded before its clip: never fall back to the
            # older picture in use, which the owner did not ask a clip of.
            raise StoreError("the picture this run made for the shot was discarded, so no clip was made from it")
        take = variations.start_take(self, shot) if self.variation else shot.take(self._takes.get(shot.id)) or shot.active()
        if take is not None and take.still:
            return media.inside(folder, take.still)
        return None

    def _store_output(self, p: Project, folder: Path, shot_id: str, kind: str, path: Path, info: dict[str, Any]) -> None:
        if self.variation:
            return variations.store_output(self, p, folder, shot_id, kind, path, info)
        shot = p.shot(shot_id)
        if shot is None:
            return
        take = shot.take(self._takes.get(shot_id))
        if take is None and shot_id in self._takes:  # B1512: discarded while its clip rendered, as in _start_image
            raise StoreError("the picture this run made for the shot was discarded, so no clip was made from it")
        active = shot.active()
        render_pass = self._pass(shot_id)
        # A clip is always made from the active take's still, so it keeps that still's pass: a clip made after
        # "Make drafts" belongs to a draft take and Export still warns, whatever pass the clip batch itself is.
        from_still = take is None and kind == "clip" and active is not None and bool(active.still)
        if from_still and not active.clip:  # type: ignore[union-attr]
            take = active  # the clip completes the still-only take instead of starting a new one
            self._takes[shot_id] = take.id
        if take is None:
            take = Take(id=new_id("t"), createdAt=time.time(), origin="batch", renderPass=render_pass)  # type: ignore[arg-type]
            if from_still:
                old = shot.active()
                # The new clip goes with the still's size, not the pass of the old clip (a full still whose draft
                # clip made the take a draft gives a full take when its clip is made at the full size).
                from backend_service.storyboard.quality import half_size

                take.renderPass = "draft" if half_size(p, shot, old, "still") == "draft" else "final"  # type: ignore[arg-type]
                take.still, take.hashes = old.still, {"still": old.hashes["still"]} if "still" in old.hashes else {}  # type: ignore[union-attr]
                take.settings = {k: v for k, v in old.settings.items() if k in _STILL_KEYS}  # type: ignore[union-attr]
            elif kind == "still" and self.what == "redo-still" and active is not None and active.clip:
                # The old clip stays until it is remade; it records the still it came from, so the shot shows stale.
                take.clip, take.measuredSeconds, take.settings = active.clip, active.measuredSeconds, dict(active.settings)
                take.sound, take.speech, take.look = active.sound, active.speech, active.look
                take.hashes = {"clip": active.hashes["clip"]} if "clip" in active.hashes else {}
            shot.takes.append(take)
            self._takes[shot_id] = take.id
        if kind == "clip" and render_pass == "draft":
            take.renderPass = "draft"  # either half at the draft size makes the take a draft (as a variation's)
        put_media(folder, shot, take, kind, path, info)
        if kind == "still":
            deps.note_still(p, shot, take)
        if kind == "clip":
            other_takes(folder, shot, take, info)
        result = self._result(p, shot_id, kind)
        if result is not None:
            result.state, result.takeId = "done", take.id
        if self._last_step(shot_id, kind):
            shot.activeTake = take.id
            deps.stamp(p, shot, take)
            shot.status, shot.redo = "done", False
        else:
            shot.status = "queued"

    def _mark(self, p: Project, shot_id: str, kind: str, state: str, error: str | None, code: str | None = None) -> None:
        shot, result = p.shot(shot_id), self._result(p, shot_id, kind)
        if result is not None:
            result.state, result.error, result.code = state, error, code  # type: ignore[assignment]
        if shot is not None and not self.variation:
            shot.status = "failed" if state == "failed" else ("done" if shot.active() else "idle")

    def _finish(self, state: str) -> None:
        def change(p: Project, folder: Path) -> None:
            record = next((b for b in p.batches if b.id == self.id), None)
            if record is not None and state == "paused":
                record.state, record.pausedAt, record.pauseReason = "paused", time.time(), "user"
                for result in record.results:
                    if result.state == "running":
                        result.state = "queued"
            elif record is not None:
                record.state, record.finishedAt = state, time.time()  # type: ignore[assignment]
                for result in record.results:
                    if result.state in ("queued", "running"):
                        result.state = "cancelled"
            for shot_id in {s for s, _ in self.steps} if not self.variation else ():
                shot = p.shot(shot_id)
                if shot is not None and shot.status in ("queued", "running"):
                    shot.status = "done" if shot.active() else "idle"

        try:
            self._update(change, "batch end")
        finally:
            batch_turn.leave(self)
            LIVE_BATCHES.discard(self.id)
            self.done.set()


def get_batch(batch_id: str) -> Batch | None:
    with _BATCHES_LOCK:
        return BATCHES.get(batch_id)
