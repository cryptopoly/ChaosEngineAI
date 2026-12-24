"""One queue for heavy generation work: image, video and voice file jobs, whoever asked.

The Studios and the agent bridge both take a slot here before they touch a model, so two heavy
jobs never run side by side (six images, five clips and browser renders at once crashed a Mac).
Slots are granted first come, first served. A waiting job can be cancelled; its caller then gets
``GenerationCancelled``. A page may give its run an id of its own (``runId``): Cancel with that id stops that run and no
other, and the progress answers say whose run is making and whose is waiting.

A slot is re-entrant for the job that holds it (FU-206): code that runs inside a held slot (an agent job's
runner, a Studio route) and asks for a slot again gets the one it already holds, instead of queueing behind
itself forever. The holder is known by context (``_HELD``, set where the slot is granted), so a nested call
needs no flag passed down. Waiting for a different ticket while holding the slot can never be granted, so it
raises ``HeavyJobDeadlock`` at once. A waiter blocked longer than ``WAIT_WARN_SECONDS`` is logged once and the
snapshot says whom it waits behind.
"""

from __future__ import annotations

import contextvars
import itertools
import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from backend_service.progress import GenerationCancelled

logger = logging.getLogger(__name__)

# A waiter blocked this long is logged once and marked in the snapshot ("waiting behind ...").
WAIT_WARN_SECONDS = 10 * 60


class HeavyJobDeadlock(RuntimeError):
    """A job that holds the heavy-job slot waited for another ticket, which could never start."""


@dataclass
class _Ticket:
    id: int
    kind: str
    source: str
    label: str
    queued_at: float = field(default_factory=time.time)
    started_at: float | None = None
    cancelled: bool = False
    batch: str | None = None  # a storyboard batch id: one Cancel for all of its tickets
    warned: bool = False  # the long-wait warning was logged
    stop_asked: bool = False  # Cancel reached this running ticket (a render held before its model starts reads it)
    run_id: str | None = None  # the page's own id for this run (IMG-02)

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "source": self.source,
            "label": self.label,
            "queuedAt": self.queued_at,
            "startedAt": self.started_at,
            "batch": self.batch,
        }


# The ticket the current context holds (granted by ``wait_turn``), for re-entrant slots. Job threads start with
# an empty context; ``asyncio.to_thread`` and similar copies carry it, which is the same job.
_HELD: contextvars.ContextVar[_Ticket | None] = contextvars.ContextVar("heavy_job_held", default=None)


def _minutes(seconds: float) -> int:
    return max(0, int(seconds // 60))


class HeavyJobQueue:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._waiting: list[_Ticket] = []
        self._running: _Ticket | None = None
        self._ids = itertools.count(1)
        self._start_listeners: list[Callable[[str], Any]] = []
        self.finished = 0  # jobs that ran and ended, however they ended: an open gallery reads its list again (B1463)

    def add_start_listener(self, listener: Callable[[str], Any]) -> None:
        """Call ``listener(kind)`` when a job starts (warm workers of other kinds then free their memory)."""
        self._start_listeners.append(listener)

    def held(self) -> _Ticket | None:
        """The running ticket of this queue that the current context holds, or None."""
        ticket = _HELD.get()
        with self._cond:
            return ticket if ticket is not None and self._running is ticket else None

    @contextmanager
    def slot(self, kind: str, source: str = "ui", label: str = "", batch: str | None = None,
             run_id: str | None = None) -> Iterator[_Ticket]:
        """Block until this job is first in line and nothing else runs; release on exit.

        Inside a slot this context already holds, it yields that ticket and leaves it held on exit (the outer
        holder releases it): one job never waits behind itself.
        """
        outer = self.held()
        if outer is not None:
            yield outer
            return
        ticket = self.enqueue(kind, source, label, batch, run_id)
        try:
            self.wait_turn(ticket)
            yield ticket
        finally:
            self.release(ticket)

    def enqueue(self, kind: str, source: str = "ui", label: str = "", batch: str | None = None,
                run_id: str | None = None) -> _Ticket:
        with self._cond:
            ticket = _Ticket(next(self._ids), kind, source, label, batch=batch, run_id=run_id)
            self._waiting.append(ticket)
            return ticket

    def wait_turn(self, ticket: _Ticket) -> None:
        holder = _HELD.get()
        with self._cond:
            while True:
                if ticket.cancelled:
                    raise GenerationCancelled("cancelled while waiting in the queue")
                if holder is not None and holder is self._running and holder is not ticket:
                    if ticket in self._waiting:
                        self._waiting.remove(ticket)
                        self._cond.notify_all()
                    raise HeavyJobDeadlock(
                        f"'{ticket.label or ticket.kind}' was asked for while '{holder.label or holder.kind}' holds the "
                        "heavy-job slot in the same job; it would wait forever, so it stopped. Report this as a bug."
                    )
                if self._running is None and self._waiting and self._waiting[0] is ticket:
                    self._waiting.pop(0)
                    ticket.started_at = time.time()
                    self._running = ticket
                    break
                self._warn_if_long(ticket)
                self._cond.wait(timeout=1.0)
        _HELD.set(ticket)
        for listener in list(self._start_listeners):  # outside the lock: a listener may stop a process
            try:
                listener(ticket.kind)
            except Exception:  # noqa: BLE001 - a listener never blocks the job
                pass

    def _warn_if_long(self, ticket: _Ticket) -> None:
        """Log once that a waiter is blocked past ``WAIT_WARN_SECONDS``. Called with the lock held."""
        if ticket.warned or time.time() - ticket.queued_at < WAIT_WARN_SECONDS:
            return
        ticket.warned = True
        logger.warning("Heavy job '%s' has waited %d min: %s", ticket.label or ticket.kind,
                       _minutes(time.time() - ticket.queued_at), self._behind_note() or "nothing runs")

    def _behind_note(self) -> str | None:
        """'waiting behind <label> (running M min)', or None when nothing runs. Called with the lock held."""
        running = self._running
        if running is None:
            return None
        since = running.started_at or running.queued_at
        return f"waiting behind {running.label or running.kind} (running {_minutes(time.time() - since)} min)"

    def release(self, ticket: _Ticket) -> None:
        if _HELD.get() is ticket:
            _HELD.set(None)
        with self._cond:
            if self._running is ticket:
                self._running = None
                self.finished += 1
            elif ticket in self._waiting:
                self._waiting.remove(ticket)
            self._cond.notify_all()

    def cancel_waiting(self, kind: str | None = None, ticket_id: int | None = None, source: str | None = None,
                       batch: str | None = None, run_id: str | None = None) -> int:
        """Cancel waiting jobs (all of a kind, one id, one source, one batch, or one run). A running job is not touched."""
        count = 0
        with self._cond:
            for ticket in list(self._waiting):
                if ticket_id is not None and ticket.id != ticket_id:
                    continue
                if kind is not None and ticket.kind != kind:
                    continue
                if source is not None and ticket.source != source:
                    continue
                if batch is not None and ticket.batch != batch:
                    continue
                if run_id is not None and ticket.run_id != run_id:
                    continue
                ticket.cancelled = True
                self._waiting.remove(ticket)
                count += 1
            self._cond.notify_all()
        return count

    def ask_stop(self, ticket: _Ticket | None) -> bool:
        """Mark the running ticket as cancelled by its owner. True when it is the one running."""
        with self._cond:
            if ticket is None or self._running is not ticket:
                return False
            ticket.stop_asked = True
            return True

    def running_source(self, kind: str) -> str | None:
        """Who owns the running job of this kind ("ui", "agent" or "storyboard"), or None when none of that kind runs."""
        with self._cond:
            running = self._running
            return running.source if running is not None and running.kind == kind else None

    def stop_wanted(self, kind: str) -> bool:
        """Whether Cancel reached the running job of this kind, also before its model started. Takes no lock: the
        progress tracker asks this while Cancel may hold the queue and wait for the tracker."""
        running = self._running
        return running is not None and running.kind == kind and running.stop_asked

    def cancel_studio(self, kind: str, stop_running: Callable[[], bool], run_id: str | None = None) -> bool:
        """What a Studio's Cancel button does: stop its own running job and drop its own waiting jobs, or with
        ``run_id`` that one run only, wherever it stands.

        An agent's job (running or waiting) is left alone; an agent cancels its own with ``cancel_job``.
        """
        if run_id is not None:
            with self._cond:  # held over the stop, as in ``cancel_batch``: the next job must not get it
                running = self._running
                if running is not None and (running.kind, running.source, running.run_id) == (kind, "ui", run_id):
                    running.stop_asked = True
                    stop_running()
                    return True
                # Under the same hold: a run that got its turn between the two looks was in neither.
                return self.cancel_waiting(kind, source="ui", run_id=run_id) > 0
        stopped = stop_running() if self.running_source(kind) in (None, "ui") else False
        return stopped or self.cancel_waiting(kind, source="ui") > 0

    def cancel_batch(self, batch_id: str, stop_running: Callable[[str], bool] | None = None) -> int:
        """Cancel every waiting ticket of one batch and, if its ticket runs, ask ``stop_running(kind)`` to stop it.

        Returns how many tickets were hit. Nothing outside the batch is touched: ``stop_running`` is called
        with the queue lock held, so the batch's ticket cannot be released and another job (a Studio job on
        the same global progress tracker) cannot start between the ownership check and the stop. It must
        be quick and must not call back into this queue from another thread it waits on (setting a cancel
        flag is all it does).
        """
        count = 0
        with self._cond:
            for ticket in list(self._waiting):
                if ticket.batch == batch_id:
                    ticket.cancelled = True
                    self._waiting.remove(ticket)
                    count += 1
            running = self._running if self._running is not None and self._running.batch == batch_id else None
            if running is not None:
                running.stop_asked = True
            if running is not None and stop_running is not None and stop_running(running.kind):
                count += 1
            self._cond.notify_all()
        return count

    def position(self, ticket: _Ticket) -> int:
        """0 when running, 1.. for waiting (1 = next), -1 when finished or cancelled."""
        with self._cond:
            if self._running is ticket:
                return 0
            if ticket in self._waiting:
                return self._waiting.index(ticket) + 1
            return -1

    def snapshot(self) -> dict[str, Any]:
        """The running ticket and the waiters; a waiter blocked past ``WAIT_WARN_SECONDS`` carries ``waitNote``."""
        now = time.time()
        with self._cond:
            waiting = []
            for ticket in self._waiting:
                row = ticket.describe()
                if now - ticket.queued_at >= WAIT_WARN_SECONDS:
                    row["waitNote"] = self._behind_note()
                waiting.append(row)
            return {"running": self._running.describe() if self._running else None, "waiting": waiting}

    def queue_state(self, kind: str) -> dict[str, Any]:
        """What the Studio of this kind shows: is its request waiting, where, and on whom."""
        with self._cond:
            for index, ticket in enumerate(self._waiting):
                if ticket.kind == kind and ticket.source == "ui":
                    ahead = ([self._running] if self._running else []) + self._waiting[:index]
                    return {
                        "waiting": True,
                        "position": index + 1,
                        "agentAhead": any(t.source == "agent" for t in ahead),
                        "runId": ticket.run_id,
                    }
        return {"waiting": False, "position": 0, "agentAhead": False, "runId": None}

    def run_state(self, kind: str) -> dict[str, Any]:
        """What a Studio's progress answer says besides the tracker: whose run is being made (``runId``, None for a run
        without one) and the ``queue``."""
        with self._cond:
            running = self._running
            return {"runId": running.run_id if running is not None and running.kind == kind else None,
                    "queue": self.queue_state(kind)}


HEAVY_JOBS = HeavyJobQueue()
