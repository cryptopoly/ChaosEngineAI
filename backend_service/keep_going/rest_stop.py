"""Stop and Carry on for "Do the rest for me" (ST-4): the app's own work of a run stops after the step being made,
and Carry on goes on from there.

Stop pauses every batch of the project (its steps left stay on the record, also across a restart) and drops what the
candidate pictures, the spoken lines and the ambience have not made yet: the next run makes only what is missing.
The picture, clip, line or bed being made now is finished and kept, and so is the music (one take). What only waits
behind another job leaves the queue at once.
"""

from __future__ import annotations

from typing import Any


def _batches(project_id: str) -> list[Any]:
    from backend_service.storyboard.batch import _BATCHES_LOCK, BATCHES

    with _BATCHES_LOCK:
        return [b for b in BATCHES.values() if b.project_id == project_id and not b.done.is_set()]


def _jobs(project_id: str) -> list[tuple[Any, Any]]:
    """(module, run) of the project's jobs that have not ended: candidate pictures, spoken lines, ambience."""
    from backend_service.storyboard import ambience, candidates, spoken

    out = []
    for module in (candidates, spoken, ambience):
        with module._LOCK:  # noqa: SLF001
            out += [(module, r) for r in module.JOBS.values() if r.job.projectId == project_id and not r.done.is_set()]
    return out


def halt(project_id: str) -> None:
    """Nothing new starts for the project after the step being made. Not a failure: the marks a failed step leaves
    are dropped, so Carry on makes what is left instead of saying it was stopped."""
    from backend_service.helpers.job_queue import HEAVY_JOBS
    from backend_service.keep_going import rest

    with rest._LOCK:  # noqa: SLF001
        for marks in (rest._BATCHES_STARTED, rest._LINES_STARTED, rest._AMBIENCE_STARTED):  # noqa: SLF001
            marks.pop(project_id, None)
        for key in [k for k in rest._STARTED if k[0] == project_id]:  # noqa: SLF001
            rest._STARTED.pop(key, None)  # noqa: SLF001
    for batch in _batches(project_id):
        batch.pause()
    for module, run in _jobs(project_id):
        module.cancel(run.job.id)
    HEAVY_JOBS.cancel_waiting(batch=rest.music_batch(project_id))


def ending(project_id: str) -> bool:
    """Something ``halt`` stopped is still being finished."""
    from backend_service.keep_going.rest import _music_running

    return (any(b.pause_event.is_set() for b in _batches(project_id))
            or any(run.cancel_event.is_set() for _module, run in _jobs(project_id)) or _music_running(project_id))


PICTURE_FIRST = "the picture changed since; it is made again first, then the clip"


def _leave_out_behind(store: Any, project_id: str, batch_id: str) -> None:
    """The clips left of the batch whose picture would be another one now are not made from the old one: the run makes
    the picture, then the clip."""
    from backend_service.storyboard.deps import picture_behind

    def behind(project: Any) -> list[Any]:
        record = next((b for b in project.batches if b.id == batch_id), None)
        results = record.results if record is not None and record.what in ("clip", "both") else []
        stills = {r.shotId: r for r in results if r.kind == "still"}
        out = []
        for step in results:
            shot, still = project.shot(step.shotId), stills.get(step.shotId)
            if step.kind != "clip" or step.state != "queued" or shot is None or still is not None and still.state == "queued":
                continue
            if picture_behind(project, shot, shot.take(still.takeId) if still is not None and still.takeId else None):
                out.append(step)
        return out

    def change(project: Any, _folder: Any) -> None:
        for step in behind(project):
            step.state, step.error = "skipped", PICTURE_FIRST

    if behind(store.load(project_id)):
        store.mutate(project_id, None, change, "batch resume", reversible=False)


def resume_paused(app_request: Any, store: Any, project_id: str, batch_id: str) -> None:
    """Carry on with the paused batch: its steps left only, never one that is made."""
    from backend_service.keep_going import rest
    from backend_service.routes.storyboard_long import resume_batch
    from backend_service.storyboard.batch import _CLIP_WHATS, BatchRefused
    from backend_service.storyboard.batch_queue import NOTHING_TO_RESUME, cancel_paused

    _leave_out_behind(store, project_id, batch_id)
    try:
        batch = resume_batch(app_request, project_id, batch_id, None)
    except BatchRefused as exc:
        if str(exc) != NOTHING_TO_RESUME:
            raise
        cancel_paused(store, project_id, batch_id)  # its shots are gone or locked: the run goes on without it
        return
    if batch.what in ("still", *_CLIP_WHATS):  # one that fails now stops the run, as one of a batch it started
        with rest._LOCK:  # noqa: SLF001
            rest._BATCHES_STARTED[project_id] = [batch_id]  # noqa: SLF001
