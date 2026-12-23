"""Whose turn it is: one storyboard batch per project runs at a time, and the step that is being made.

Turns: a second batch of the same project waits, as ``queued``, until the first has ended (done, cancelled or
paused), then runs whole. Two live batches used to hand the heavy queue back and forth step by step; with pictures
in one and clips in the other, the image and the video model were loaded again on every step. A batch joins the
line when its ``run`` begins and leaves it when it ends; Cancel and Pause reach a batch that is still waiting.

The running step: ``Batch._step`` names itself here for its thread, so the studio generators can say when the heavy
slot is held (``slot_held``: the step's measured seconds start then, not while it waits in the queue) and label
their job by the shot's number (``job_label``), without a change to the generators' call signature.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator

from backend_service.progress import GenerationCancelled

if TYPE_CHECKING:
    from backend_service.storyboard.batch import Batch
    from backend_service.storyboard.models import Project, Shot

_COND = threading.Condition()
_LINES: dict[str, list[str]] = {}  # project id -> batch ids in turn order; the first one runs
_STEP = threading.local()
POLL_SECONDS = 0.2


def busy(project_id: str) -> bool:
    """A batch of this project is running or waiting for its turn."""
    with _COND:
        return bool(_LINES.get(project_id))


def _set_state(batch: "Batch", state: str) -> None:
    def change(p: "Project", folder: Path) -> None:
        record = next((b for b in p.batches if b.id == batch.id), None)
        if record is not None and record.state in ("queued", "running"):
            record.state = state  # type: ignore[assignment]

    batch._update(change, "batch turn")


def take(batch: "Batch") -> bool:
    """Join the project's line and wait for the turn. False when the batch was cancelled or paused while waiting."""
    key = batch.project_id
    with _COND:
        line = _LINES.setdefault(key, [])
        line.append(batch.id)
        first = line[0] == batch.id
    if not first:
        batch.waiting = True
        try:
            _set_state(batch, "queued")
            with _COND:
                while _LINES.get(key, [batch.id])[0] != batch.id:
                    if batch.cancel_event.is_set() or batch.pause_event.is_set():
                        return False
                    _COND.wait(POLL_SECONDS)
        finally:
            batch.waiting = False
    if batch.cancel_event.is_set() or batch.pause_event.is_set():
        return False
    if batch.record().state == "queued":  # it was recorded, or made itself, waiting: now it runs
        _set_state(batch, "running")
    return True


def leave(batch: "Batch") -> None:
    with _COND:
        line = _LINES.get(batch.project_id, [])
        if batch.id in line:
            line.remove(batch.id)
        if not line:
            _LINES.pop(batch.project_id, None)
        _COND.notify_all()


def join(project_id: str, entry_id: str, stopped: Callable[[], bool]) -> bool:
    """Another kind of project job (candidate pictures, ``candidates.py``) takes its turn in the same line as the
    batches: it waits until it is first. False when ``stopped()`` turned true meanwhile. Always ``part`` after."""
    with _COND:
        _LINES.setdefault(project_id, []).append(entry_id)
        while _LINES.get(project_id, [entry_id])[0] != entry_id:
            if stopped():
                return False
            _COND.wait(POLL_SECONDS)
    return not stopped()


def part(project_id: str, entry_id: str) -> None:
    """The job of ``join`` leaves the line (done, failed or cancelled); the next one runs."""
    with _COND:
        line = _LINES.get(project_id, [])
        if entry_id in line:
            line.remove(entry_id)
        if not line:
            _LINES.pop(project_id, None)
        _COND.notify_all()


@contextmanager
def step(batch: "Batch") -> Iterator[None]:
    """Name ``batch`` as the one whose step this thread is making."""
    _STEP.batch = batch
    try:
        yield
    finally:
        _STEP.batch = None


def slot_held() -> None:
    """Called by a generator once it holds the heavy slot: the running step's clock starts now."""
    batch = getattr(_STEP, "batch", None)
    if batch is not None:
        batch.slot_held()


def job_label(project: "Project", shot: "Shot", kind: str) -> str:
    """The job queue's line for one step, asked for as it joins the queue: "Film name: shot 3, clip", or "... clip 2
    of 4" for a variation."""
    from backend_service.storyboard.variations import number

    batch: Any = getattr(_STEP, "batch", None)
    if batch is not None and batch.pausing:  # paused since the step began: it does not join the queue any more
        raise GenerationCancelled("paused before its turn")
    numbering = getattr(batch, "numbering", None)
    what = kind
    if numbering is not None:
        what = f"{'picture' if kind == 'still' else 'clip'} {numbering[0]} of {numbering[1]}"
    return f"{project.name}: shot {number(project, shot)}, {what}"
