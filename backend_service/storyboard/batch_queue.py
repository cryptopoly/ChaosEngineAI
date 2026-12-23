"""The durable side of a storyboard batch (S-M1): resume a paused record, cancel one, and its batch bar data.

A batch record keeps one result per step; the ``queued`` ones of a ``paused`` record are the steps left. A record
gets there through ``Batch.pause`` (``pauseReason`` "user") or the store's reconcile after the app stopped while it
ran ("restart"). ``resume_record`` hands those steps to a fresh ``Batch`` under the record's own id, so the record,
its finished takes and its results stay one batch; ``paused_progress`` is what the batch bar shows meanwhile and
``live_progress`` what it shows while the batch runs.
Split out of ``batch`` to keep that module near its size cap; ``Batch.resume`` and ``Batch.progress`` call in here.

A variation batch (``variations.py``) holds several steps for one shot and kind and never makes the take in use, so
nothing here reads "this shot already has that half" for it: its waiting steps are always work left.
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from backend_service.storyboard import deps
from backend_service.storyboard.models import BatchRecord, BatchResult, Project
from backend_service.storyboard.store import CANNOT_RESUME_NOTE, LIVE_BATCHES, ProjectBusy, ProjectStore, StoreError

if TYPE_CHECKING:
    from backend_service.storyboard.batch import Batch

NOTHING_TO_RESUME = "Nothing left to resume: every remaining step's shot is gone, locked or made since. Cancel this batch."
LOCKED_SINCE = "locked since the pause; unlock it and make it again"
MADE_SINCE = "made or added since the pause"


def step_seconds(project: Project, result: BatchResult) -> float | None:
    """How long a finished step took, from the seconds its take recorded (``stillSeconds`` / ``clipSeconds``)."""
    shot = project.shot(result.shotId)
    take = shot.take(result.takeId) if shot is not None else None
    timed = _timed(take.settings or {}, result.kind) if take is not None else None
    return timed[0] if timed else None


def _timed(settings: dict[str, Any], kind: str) -> tuple[float, bool] | None:
    """(seconds, taken once the heavy slot was held) of one half of a take, or None when it recorded no time."""
    value = settings.get(f"{kind}Seconds")
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        return None
    return float(value), settings.get(f"{kind}Clock") == "slot"


def resume_record(batch: "Batch", batch_id: str, expected_revision: int | None) -> Project:
    """Make ``batch`` the run of the paused record ``batch_id``: its queued steps, the takes its stills started,
    and the counts and times of the steps that ended before, so progress covers the whole batch."""
    from backend_service.storyboard import variations
    from backend_service.storyboard.batch import _BATCHES_LOCK, _CLIP_WHATS, BATCHES, REDO, BatchRefused

    if batch_id in LIVE_BATCHES:
        raise ProjectBusy("This batch is already running.")

    def change(p: Project, folder: Path) -> None:
        record = next((b for b in p.batches if b.id == batch_id), None)
        if record is None:
            raise StoreError(f"Unknown batch '{batch_id}'.")
        if record.state != "paused":
            raise ProjectBusy(f"This batch is {record.state}, not paused; only a paused batch can resume.")
        steps: list[tuple[str, str]] = []
        if batch.variation:
            variations.resume_steps(batch, p, record)  # source takes that are gone, the take limit, sizes
        for result in record.results:
            shot = p.shot(result.shotId)
            if result.state == "done" and result.kind == "still" and result.takeId and shot is not None \
                    and (made := shot.take(result.takeId)) is not None and not _newer(shot, made):
                batch._takes[result.shotId] = result.takeId  # the clip completes the take this still started
            if result.state in ("done", "failed"):
                batch._prior[result.kind] += 1
                seconds = step_seconds(p, result)
                if seconds is not None:
                    batch._finished_steps.append((result.kind, seconds))
            if result.state != "queued":
                continue
            if shot is None:
                result.state, result.error = "cancelled", CANNOT_RESUME_NOTE
            elif shot.locked and not batch.force:
                result.state, result.error = "skipped", LOCKED_SINCE
            elif not batch.variation and shot.startFrom == "upload":
                result.state, result.error = "skipped", "upload shot; import a clip"
            elif not batch.variation and _made_since(p, record, result):
                result.state, result.error = "skipped", MADE_SINCE
            else:
                steps.append((result.shotId, result.kind))
        if not steps:
            raise BatchRefused(NOTHING_TO_RESUME)
        batch.steps = steps
        for shot_id in {s for s, _ in steps} if not batch.variation else ():  # a variation leaves the status alone
            shot = p.shot(shot_id)
            shot.status = "queued"  # type: ignore[union-attr]
            if batch.what in REDO and shot.active() is not None:  # type: ignore[union-attr]
                batch._shot_pass[shot_id] = shot.active().renderPass  # type: ignore[union-attr]
        record.runAnyway = list(batch.run_anyway)
        record.state, record.resumedAt, record.resumes = "running", time.time(), record.resumes + 1

    batch.id = batch_id
    if batch.what in _CLIP_WHATS:
        batch._image_refusal(batch.store.load(batch.project_id))  # look the model up before taking the lock
    LIVE_BATCHES.add(batch_id)
    try:
        project = batch.store.mutate(batch.project_id, expected_revision, change, "batch resume", reversible=False)
    except ValidationError as exc:  # B1512: never a raw error
        LIVE_BATCHES.discard(batch_id)
        raise StoreError(f"Cannot resume this run: {exc.errors()[0]['msg']}") from exc
    except BaseException:
        LIVE_BATCHES.discard(batch_id)
        raise
    with _BATCHES_LOCK:
        BATCHES[batch_id] = batch
    return project


def cancel_paused(store: ProjectStore, project_id: str, batch_id: str) -> bool:
    """Cancel a paused batch (no thread runs it): the record and its remaining steps become ``cancelled``."""

    def change(p: Project, folder: Path) -> None:
        record = next((b for b in p.batches if b.id == batch_id), None)
        if record is None:
            raise StoreError(f"Unknown batch '{batch_id}'.")
        if record.state != "paused":
            raise ProjectBusy(f"This batch is {record.state}; only a running or paused batch can be cancelled.")
        record.state, record.finishedAt = "cancelled", time.time()
        for result in record.results:
            if result.state in ("queued", "running"):
                result.state = "cancelled"

    if batch_id in LIVE_BATCHES:
        raise ProjectBusy("This batch is running; cancel its run.")
    store.mutate(project_id, None, change, "batch cancel", reversible=False)
    return True


def _newer(shot: Any, take: Any) -> bool:
    """The film uses a take of the shot that came after ``take``: one the person brought in or made meanwhile."""
    active = shot.active()
    return active is not None and active.id != take.id and active.createdAt > take.createdAt


def _made_since(project: Project, record: BatchRecord, step: BatchResult) -> bool:
    """The shot got what this waiting step would make after the batch was recorded: a later batch made it, or the take
    in the film came since and has it (the person's own clip needs no picture either). Not when that is to be made
    again (the shot changed since), nor when it is only a draft of what the batch makes at full size."""
    shot = project.shot(step.shotId)
    if shot is None or shot.redo or shot.status in ("stale", "failed"):
        return False
    from backend_service.storyboard.variations import VARIATIONS

    index = next((i for i, b in enumerate(project.batches) if b.id == record.id), len(project.batches))
    if any(r.state == "done" and r.shotId == step.shotId and r.kind == step.kind
           for b in project.batches[index + 1:] if b.what not in VARIATIONS and (record.draft or not b.draft)
           for r in b.results):
        return True
    take = shot.active()
    if take is None or take.createdAt <= record.createdAt or take.id in {r.takeId for r in record.results}:
        return False
    return (deps.brought_in(take, "clip")
            or bool(getattr(take, step.kind)) and (record.draft or take.renderPass == "final"))


def superseded(project: Project, record: BatchRecord) -> bool:
    """A paused record whose remaining steps need no one: each queued step's shot is gone, is an upload, or already
    has what the step would make (a later finished step of the same kind, or an active take with that half that is
    final, or any take for a draft batch). Such a record is not paused work to resume: the rail and the Storyboard
    show only a paused batch that still has something to make. A record with no queued step is superseded too.

    Variations are never "already made": a paused variation batch is superseded only when no waiting step has a
    shot left or the picture it starts from (``fromTake``, B1505), and a variation another batch made does not cover
    an ordinary batch's step."""
    from backend_service.storyboard.variations import VARIATIONS, still_varies

    for step in (r for r in record.results if r.state == "queued"):
        shot = project.shot(step.shotId)
        if shot is None or shot.startFrom == "upload" or shot.status == "missing":
            continue
        if record.what in VARIATIONS:
            if step.fromTake and (shot.take(step.fromTake) is None or not shot.take(step.fromTake).still):
                continue  # its source picture was discarded: resume would cancel it (B1505)
            if still_varies(project, shot, record.what, step.fromTake) is not None:
                continue  # the shot can no longer get it: resume would skip it (B1506)
            return False
        if _made_since(project, record, step):
            continue
        take = shot.active()
        if (take is not None and bool(getattr(take, step.kind)) and (record.draft or take.renderPass == "final")
                and not shot.redo and shot.status not in ("stale", "failed")):
            continue
        return False
    return True


def paused_progress(project: Project, record: BatchRecord) -> dict[str, Any]:
    """The batch bar data of a paused batch: steps finished and left, and the time left when there is a basis.

    Each remaining step is priced from the measured seconds of this batch's finished steps of its kind (basis
    ``clips``), else of this project's other takes of that kind (basis ``project``); with neither, no ``etaSeconds``.
    The times are picked as the estimate picks them (``estimate.clock_rule``): those taken once the heavy slot was
    held, by median; else only the shortest older one, which may include a wait in the queue."""
    from backend_service.storyboard.estimate import clock_rule
    counted = [r for r in record.results if r.state != "skipped"]
    finished = [r for r in counted if r.state in ("done", "failed")]
    left = [r for r in counted if r.state in ("queued", "running")]
    info: dict[str, Any] = {
        "paused": True, "pauseReason": record.pauseReason, "totalSteps": len(finished) + len(left),
        "step": len(finished), "remainingSteps": len(left),
        "remaining": {k: sum(1 for r in left if r.kind == k) for k in ("still", "clip")},
    }
    # kind -> (times taken with the slot held, older times)
    own: dict[str, tuple[list[float], list[float]]] = {"still": ([], []), "clip": ([], [])}
    for result in finished:
        shot = project.shot(result.shotId)
        take = shot.take(result.takeId) if shot is not None else None
        timed = _timed(take.settings or {}, result.kind) if take is not None else None
        if timed is not None:
            own[result.kind][0 if timed[1] else 1].append(timed[0])
    other: dict[str, tuple[list[float], list[float]]] = {"still": ([], []), "clip": ([], [])}
    for shot in project.shots:
        for take in shot.takes:
            for kind in ("still", "clip"):
                timed = _timed(take.settings or {}, kind)
                if timed is not None:
                    other[kind][0 if timed[1] else 1].append(timed[0])
    total, basis = 0.0, "clips"
    for result in left:
        rates = clock_rule(*own[result.kind]) or clock_rule(*other[result.kind])
        if not rates:
            return info  # no basis for this kind: steps only, no time left
        if not clock_rule(*own[result.kind]):
            basis = "project"
        total += statistics.median(rates)
    if left:
        info["etaSeconds"], info["etaBasis"] = round(total), basis
    return info


def live_progress(batch: "Batch") -> dict[str, Any]:
    """Where the run is, for ``job_status`` and the UI: "clip 2 of 4", elapsed, and time left.

    Each remaining step is priced at the average of the finished steps of the same kind in this run
    (basis ``clips``). A kind with no finished step yet (the first clip of a batch) is priced from the
    catalogue figure for that shot (basis ``catalog``) when the models are known (``use_models``); with
    neither there is no ``etaSeconds``, elapsed time only. The basis is ``catalog`` if any price used it.
    """
    steps, now = list(batch.steps), time.monotonic()
    current = batch._current
    finished = list(batch._finished_steps)
    prior = dict(batch._prior)
    info: dict[str, Any] = {"totalSteps": len(steps) + sum(prior.values())}
    if getattr(batch, "waiting", False):
        info["waiting"] = True  # behind another batch of this project
    if batch._began is not None:
        info["elapsedSeconds"] = round(now - batch._began, 1)
    done_by_kind = {k: sum(1 for kk, _ in finished if kk == k) for k in ("still", "clip")}
    total_by_kind = {k: sum(1 for _, kk in steps if kk == k) + prior[k] for k in ("still", "clip")}
    processed = min(batch._processed, len(steps))
    info["step"] = min(len(steps), processed + (1 if current else 0)) + sum(prior.values())
    if current is not None:
        kind = current[1]
        index = sum(1 for _, kk in steps[:processed] if kk == kind) + 1 + prior[kind]
        info["phase"] = f"{kind} {index} of {total_by_kind[kind]}"
        info["kind"], info["kindIndex"], info["kindTotal"], info["shotId"] = kind, index, total_by_kind[kind], current[0]
        info["stepElapsedSeconds"] = round(now - current[2], 1)
        inner = _inner_step(kind)
        if inner is not None:
            info["innerStep"], info["innerTotal"] = inner
    mean = {k: sum(sec for kk, sec in finished if kk == k) / done_by_kind[k] for k in ("still", "clip") if done_by_kind[k]}
    if mean:
        info["finishedSeconds"] = {k: round(v, 1) for k, v in mean.items()}
    remaining = steps[processed + (1 if current else 0):]
    left: float | None = 0.0
    basis = "clips"

    def price(shot_id: str, kind: str) -> float | None:
        nonlocal basis
        if kind in mean:
            return mean[kind]
        got = batch._catalog_price(shot_id, kind)
        if got is None:
            return None
        basis = "catalog" if got[1] == "catalog" or basis == "catalog" else "clips"
        return got[0]

    if current is not None:
        each = price(current[0], current[1])
        left = None if each is None else max(0.0, each - (now - current[2]))
    for shot_id, kind in remaining:
        each = price(shot_id, kind)
        if left is None or each is None:
            left = None
            break
        left += each
    if left is not None and (remaining or current is not None):
        info["etaSeconds"], info["etaBasis"] = round(left), basis
    return info


def _inner_step(kind: str) -> tuple[int, int] | None:
    """(step, total) of the denoise loop the running still or clip is in, from the shared progress tracker, else None.

    A still takes minutes on a big model and its batch step only moves when it ends; this is the part in between."""
    from backend_service.progress import IMAGE_PROGRESS, VIDEO_PROGRESS

    try:
        snap = (IMAGE_PROGRESS if kind == "still" else VIDEO_PROGRESS).snapshot()
    except Exception:  # noqa: BLE001 - a missing figure is fine, the bar then shows elapsed time only
        return None
    step, total = snap.get("step"), snap.get("totalSteps")
    if snap.get("active") and snap.get("phase") in ("diffusing", "compose") and isinstance(step, int) and isinstance(total, int) and total > 0:
        return min(step, total), total
    return None
