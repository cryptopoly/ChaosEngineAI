"""The Keep going run controller (FU-191): the app, not the model, decides whether a project lead goes on.

A run belongs to one lead thread (D0230: ``lead-{projectId}``). The app starts it with the project and the brief,
so it is ``running`` at once and its first step is the app's own message; ``armed`` (the next user message is
the brief) is the same machine started without them. After each Studio turn of a ``running`` run the controller reads how the turn ended and the saved
project, then either stops with a plain reason or sends the next nudge: a user-role message the app writes,
through the normal chat path. While a chat job still runs the run is ``waiting`` and nudges once it ends; it
never nudges while a turn, a wait or a plan card is in flight.

Stop reasons (``STOP_CODES``) are shown to the user and logged. The render grant (renders auto-approved for
this run, up to 12 hours) lives only in memory: an app restart drops it with the run's turn, and Resume asks
again. Runs are saved as JSON beside the settings, written atomically; a run that was active when the app
stopped comes back stopped with ``app_restart`` and a Resume button.

Locking: ``self._lock`` guards the run table and every run field. It is never held while a turn starts or the
chat state is read (the chat path calls in here without its own lock, so neither lock waits on the other).
A turn is started outside the lock with an abort event the chat turn checks, so a user message that arrives
while a nudge starts still wins.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from backend_service.keep_going.nudge import (
    UNREADABLE_PREFIX,
    TurnOutcome,
    asks_owner,
    claims_done,
    error_signature,
    finished_job_lines,
    last_tool_error,
    nudge_text,
    owner_refusal,
    plan_outcome,
    project_id_from,
    stall_cause,
    stall_stop,
    unfixed_errors,
    unreadable,
)
from backend_service.keep_going.adapters import View, adapter_for, step_of
from backend_service.keep_going.run import (  # noqa: F401 - re-exported for callers and tests
    ACTIVE,
    CONTEXT_FULL_SHARE,
    DEFAULT_CAP,
    DEFAULT_GRANT_HOURS,
    DEFAULT_STALL_MINUTES,
    FILE_VERSION,
    NO_PROGRESS_LIMIT,
    REPEATED_ERROR_LIMIT,
    TURN_FAILURE_LIMIT,
    Grant,
    Hooks,
    Run,
    TurnStartError,
    _FINISHED,
    _context_error,
    _finished_ids,
    _gpu_mode,
    _grant,
    _template,
    can_resume,
    clamp_cap,
    clamp_stall,
    reason_text,
)
from backend_service.model_events import redact

# Why a nudge is sent that is about the lead's last turn only; an app step in between makes it stale.
_STALE_WHYS = ("error", "unreadable", "no_call", "claimed", "cap")


class KeepGoing:
    def __init__(
        self,
        path: Path | None,
        hooks: Hooks,
        *,
        clock: Callable[[], float] = time.time,
        threaded: bool = True,
        poll_seconds: float = 2.0,
        adapters: Callable[[str], Any] = adapter_for,
        swap: Any = None,
    ) -> None:
        self.adapters = adapters
        self.swap = swap  # gpu_swap.AppSwap in the app; None turns the GPU swap off
        self.path = path
        self.hooks = hooks
        self.clock = clock
        self.threaded = threaded
        self.poll_seconds = poll_seconds
        self._lock = threading.RLock()
        self._runs: dict[str, Run] = {}
        self.aside: dict[str, Any] | None = None  # the chat model that is out for the app's own renders (``swap_run``)
        self.saved_aside: dict[str, Any] | None = None  # the same, for when the app is closed meanwhile
        self.wait_marks: dict[str, tuple[str, float]] = {}  # waiting runs: (jobs signature, when it changed)
        self._load()

    # -- persistence -------------------------------------------------------

    def _load(self) -> None:
        if self.path is None:
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        runs = data.get("runs") if isinstance(data, dict) else None
        aside = data.get("aside") if isinstance(data, dict) else None
        if isinstance(aside, dict) and isinstance(aside.get("fields"), dict):
            self.saved_aside = {"session": str(aside.get("session")), "fields": aside["fields"]}
        changed = False
        for sid, record in (runs or {}).items() if isinstance(runs, dict) else ():
            try:
                run = Run.from_record(record)
            except (TypeError, ValueError):
                continue
            if run.state in ACTIVE:
                # Nothing of a run survives a restart but its record: it waits for Resume (never restarts itself).
                run.state = "stopped"
                run.stop_code = "app_restart"
                run.stop_reason = reason_text("app_restart")
                run.stopped_at = self.clock()
                changed = True
            run.stop_detail, run.stop_reason = redact(run.stop_detail), redact(run.stop_reason)  # an older version's
            self._runs[str(sid)] = run
        if changed:
            self._save()

    def _save(self) -> None:
        if self.path is None:
            return
        from backend_service.storyboard.store import atomic_write

        payload = {"version": FILE_VERSION, "runs": {sid: run.record() for sid, run in self._runs.items()}}
        aside = self.aside or self.saved_aside
        if aside is not None:
            payload["aside"] = {"session": aside["session"], "fields": aside["fields"]}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(self.path, json.dumps(payload, indent=1, default=str).encode("utf-8"))
        except OSError as exc:
            self.hooks.log("warning", f"Keep going: could not save runs: {exc}")

    # -- reading -----------------------------------------------------------

    def get(self, session_id: str) -> Run | None:
        with self._lock:
            return self._runs.get(session_id)

    def status(self, session_id: str) -> dict[str, Any] | None:
        from backend_service.keep_going.status import run_status

        return run_status(self, session_id)

    def working_lead(self) -> str | None:
        """The lead thread whose run is going on now (running or waiting), or None."""
        from backend_service.lead import is_lead

        with self._lock:
            return next((sid for sid, run in self._runs.items()
                         if run.state in ("running", "waiting") and is_lead(sid)), None)

    def _claim_aside(self, session_id: str) -> None:
        """The app was closed while the chat model was out for a run's renders: it comes back when that run carries on.
        Another run starts with the model that is loaded."""
        aside, self.saved_aside = self.saved_aside, None
        if aside is not None and aside["session"] == session_id and self.swap is not None:
            from backend_service.keep_going.swap_run import keep_aside

            keep_aside(self, aside)

    # -- user actions ------------------------------------------------------

    def start(self, session_id: str, *, cap: Any = DEFAULT_CAP, grant_mode: str = "manual",
              hours: Any = DEFAULT_GRANT_HOURS, app_request: Any = None, gpu_mode: str = "auto",
              stall_minutes: Any = DEFAULT_STALL_MINUTES, project_id: str | None = None,
              goal: str | None = None, template: dict[str, Any] | None = None, adapter: str = "storyboard") -> Run:
        """Start a run. Idempotent: an active run is returned unchanged (a reloaded page or a double click never
        starts a second one). With ``project_id`` and ``goal`` (a project lead, D0230) the run is bound to its
        project and running at once, and its first step is sent now: nothing waits for a brief. ``adapter`` is the
        run's job ("rest": "Do the rest for me", ``rest.py``)."""
        turn = self.hooks.turn_running(session_id)
        last_user = self.hooks.last_user_text(session_id) if turn else None
        jobs = self.hooks.chat_jobs()
        with self._lock:
            run = self._runs.get(session_id)
            if run is not None and run.state in ACTIVE:
                return run
            now = self.clock()
            run = Run(id=f"kg-{uuid.uuid4().hex[:10]}", session_id=session_id, cap=clamp_cap(cap),
                      started_at=now, updated_at=now, gpu_mode=_gpu_mode(gpu_mode),
                      stall_minutes=clamp_stall(stall_minutes), adapter=adapter)
            run.grant = _grant(grant_mode, hours, now)
            run.app_request = app_request
            run.seen_jobs = _finished_ids(jobs)
            bound = bool(project_id and goal)
            if bound:
                run.state = "running"
                run.project_id, run.goal, run.template = project_id, str(goal), dict(template or {})
                run.nudge_why = "start"
            elif turn and last_user:
                # Turned on while the brief's own turn runs: that message is the goal, its end is the first check.
                run.state = "running"
                run.goal = last_user
                run.turn_pending = True
            self._runs[session_id] = run
            self._save()
        self._claim_aside(session_id)
        self.hooks.log("info", f"Keep going on for chat {session_id} ({run.id}, cap {run.cap}, "
                               f"renders {'auto-approved' if run.grant and run.grant.mode == 'auto' else 'manual'}).")
        if bound:
            self._schedule(session_id)
        return run

    def stop(self, session_id: str, code: str = "user_stopped", detail: str | None = None,
             *, cancel_turn: bool = True) -> Run | None:
        with self._lock:
            run = self._runs.get(session_id)
            if run is None or run.state not in ACTIVE:
                return run
            turn_pending = run.turn_pending
            self._stop_locked(run, code, detail)
            run.halting = turn_pending and code == "user_stopped"
        if cancel_turn and turn_pending and self.hooks.turn_running(session_id):
            self.hooks.cancel_turn(session_id)
        self._halt_stopped(run)
        return run

    def _halt_stopped(self, run: Run) -> None:
        """The owner stopped the run (ST-4): the app's own work for it (its adapter's ``halt``) ends after the step
        being made. Called again once a step or a turn that was under way ends: it may have started a batch since."""
        with self._lock:
            stopped = run.state == "stopped" and run.stop_code == "user_stopped"
        halt = getattr(self.adapters(run.adapter), "halt", None) if stopped and run.project_id else None
        if halt is not None:
            try:
                halt(run.project_id)
            except Exception as exc:  # noqa: BLE001 - the run is stopped all the same
                self.hooks.log("warning", f"Keep going: the work of chat {run.session_id} could not be stopped: {exc}")

    def auto_until(self, session_id: str) -> float | None:
        """Until when a going run's renders start without a card, read now: it may run out or be stopped mid-turn."""
        with self._lock:
            run = self._runs.get(session_id)
            if run is None or run.state not in ("running", "waiting") or run.grant is None:
                return None
            return run.grant.until if run.grant.live(self.clock()) else None

    def resume(self, session_id: str, *, grant_mode: str = "manual", hours: Any = DEFAULT_GRANT_HOURS,
               cap: Any = None, app_request: Any = None, stall_minutes: Any = None) -> Run:
        """Pick a stopped run up again: counters start over, the grant is asked again, and the next nudge
        rebuilds the context from the brief plus the saved project."""
        with self._lock:
            run = self._runs.get(session_id)
            if run is None:
                raise LookupError("No Keep going run for this chat.")
            if run.state in ACTIVE:
                return run
            if not can_resume(run):
                raise ValueError("This run cannot be carried on. Press Do the rest for me in its project.")
            now = self.clock()
            run.state = "running"
            run.cap = clamp_cap(cap) if cap is not None else run.cap
            run.stall_minutes = clamp_stall(stall_minutes) if stall_minutes is not None else run.stall_minutes
            run.nudges = 0
            run.no_progress = 0
            run.error_streaks = {}
            run.stall = []
            run.turn_failures = 0
            run.stop_code = run.stop_reason = run.stop_detail = None
            if run.stopped_at is not None:
                run.pauses = [*run.pauses, [run.stopped_at, now]][-100:]
            run.stopped_at = run.length_off = None
            run.resumes += 1
            run.updated_at = now
            run.grant = _grant(grant_mode, hours, now)
            run.kept_grant = None
            run.app_request = app_request or run.app_request
            run.abort = threading.Event()
            run.turn_pending = run.halting = False
            run.nudge_why = "resume"
            run.last_error = None  # from before the pause: the project's state below says what is missing now
            run.snapshot = None
            self._save()
        self._claim_aside(session_id)
        self.hooks.log("info", f"Keep going resumed for chat {session_id} ({run.id}).")
        self._schedule(session_id)
        return run

    # -- stall guard (FU-207) -----------------------------------------------

    def stall_seconds(self, session_id: str) -> float | None:
        """How long a waited job may show no progress in this chat's turn: None when no run drives the turn."""
        with self._lock:
            run = self._runs.get(session_id)
            if run is None or run.state != "running" or not run.turn_pending:
                return None
            return run.stall_minutes * 60.0

    def set_waiting(self, session_id: str, info: dict[str, Any] | None) -> None:
        """The job a turn of this chat's run waits on now (jobId, label, since), or None once the wait ends."""
        with self._lock:
            run = self._runs.get(session_id)
            if run is not None:
                run.waiting_on = info

    def job_stalled(self, session_id: str, label: str) -> None:
        """A waited job made no progress for the run's limit: stop the run and leave the job as it is. The turn
        ends through the run's abort event."""
        self.stop(session_id, "job_stalled", label, cancel_turn=False)

    def _waiting_stalled(self, session_id: str) -> bool:
        from backend_service.keep_going.stall import waiting_stalled

        return waiting_stalled(self, session_id)

    def forget(self, session_id: str) -> None:
        """The chat was deleted: stop its run and drop the record."""
        self.stop(session_id, "user_stopped")
        with self._lock:
            if self._runs.pop(session_id, None) is not None:
                self._save()

    # -- chat path hooks ---------------------------------------------------

    def on_user_turn(self, session_id: str, request_fields: dict[str, Any], prompt: str,
                     app_request: Any = None, plain: bool = False) -> float | None:
        """A message the user sent. An armed run takes it as the brief and starts; an active run stops (the
        user's message wins); a run that stopped to ask the owner goes on with this answer, on the same grant.
        ``plain`` marks a turn without the Studio tools, which never carries a run. Returns the time until which
        this turn's renders are auto-approved, or None."""
        from backend_service.lead import is_lead

        jobs = self.hooks.chat_jobs()
        studio = not plain and is_lead(session_id)
        with self._lock:
            run = self._runs.get(session_id)
            now = self.clock()
            if run is not None and run.state == "stopped" and run.stop_code == "asked_owner" and studio:
                kept, run.kept_grant = run.kept_grant, None
                run.grant = kept if kept is not None and (kept.mode == "manual" or kept.live(now)) else Grant("manual")
                run.state = "running"
                run.stop_code = run.stop_reason = run.stop_detail = run.stopped_at = None
                run.no_progress, run.stall, run.snapshot = 0, [], None
                run.app_request = app_request or run.app_request
                run.abort = threading.Event()
                run.turn_pending = True
                run.updated_at = now
                self._save()
                self.hooks.log("info", f"Keep going carries on in chat {session_id}: the owner answered.")
                return run.grant.until if run.grant.live(now) else None
            if run is None or run.state not in ACTIVE:
                return None
            if run.state == "armed":
                if not studio:
                    return None  # only a Studio turn can be the brief; the run stays armed
                run.seen_jobs = _finished_ids(jobs)
                run.state = "running"
                run.goal = prompt
                run.template = _template(request_fields)
                run.app_request = app_request
                run.turn_pending = True
                run.updated_at = now
                self._save()
                self.hooks.log("info", f"Keep going started in chat {session_id}: the brief is this message.")
                return run.grant.until if run.grant and run.grant.live(now) else None
            # A nudge turn that is starting or running ends through its abort event (set by the stop), not the
            # chat's cancel flag: the user's own turn clears that flag when it starts.
            self._stop_locked(run, "user_message", None)
        return None

    def on_tool_result(self, session_id: str, call: dict[str, Any]) -> None:
        """A tool of a run's turn answered: bind the run to the project it names as soon as one shows up, so the
        first turn's project is known even when that turn fails or is stopped (FU-197)."""
        with self._lock:
            run = self._runs.get(session_id)
            if run is None or run.state not in ("running", "waiting") or run.project_id:
                return
        found = project_id_from(TurnOutcome(session_id=session_id, assistant={"toolCalls": [call]}))
        if not found:
            return
        with self._lock:
            if run.project_id is None and run.state in ("running", "waiting"):
                run.project_id = found
                self._save()

    def on_chat_cancel(self, session_id: str) -> None:
        """Stop in the chat: the run ends too (the turn is already being cancelled)."""
        self.stop(session_id, "user_stopped", cancel_turn=False)

    def on_turn_finished(self, outcome: TurnOutcome) -> None:
        """A Studio turn of this chat ended (saved or failed). Decide: stop with a reason, wait, or nudge."""
        sid = outcome.session_id
        run_id = outcome.extra.get("runId")
        with self._lock:
            run = self._runs.get(sid)
            late = run is not None and run.halting
            if late:
                run.halting = False
        if late:  # stopped in this turn: a render its last call started stops too
            self._halt_stopped(run)
            return
        with self._lock:
            run = self._runs.get(sid)
            if run is None or run.state != "running" or not run.turn_pending:
                return
            if run_id is not None and run_id != run.id:
                return  # a turn of an older run
            run.turn_pending = False
            project_id = project_id_from(outcome) or run.project_id
        # Read the work outside the lock (disk); decide inside it.
        jobs = self.hooks.chat_jobs()
        view = self.adapters(run.adapter).read(goal=run.goal, project_id=project_id, outcome=outcome,
                                                last_reply=outcome.text, jobs=jobs, since=run.started_at,
                                                pauses=run.pauses)
        with self._lock:
            if run.state != "running":
                return
            run.project_id = view.project_id or project_id
            run.last_reply = outcome.text[-1500:]
            run.step = step_of(view)
            run.updated_at = self.clock()
            decision = self._decide(run, outcome, view, jobs)
            if decision is not None:
                code, detail = decision
                self._stop_locked(run, code, detail)
                return
            self._save()
        self._schedule(sid)

    # -- the decision ------------------------------------------------------

    def _decide(self, run: Run, outcome: TurnOutcome, view: View,
                jobs: list[Any]) -> tuple[str, str | None] | None:
        """Called with the lock held. A stop (code, detail), or None to go on (``run.nudge_why`` says why)."""
        if outcome.cancelled:
            return "user_stopped", None
        if outcome.error:
            if outcome.extra.get("modelMissing"):
                return "model_unavailable", outcome.error
            if _context_error(outcome.error):
                return "context_full", outcome.error
            run.turn_failures += 1
            if run.turn_failures >= TURN_FAILURE_LIMIT:
                return "turn_failed", outcome.error
            run.last_error = ["chat", redact(outcome.error)]
            run.nudge_why = "error"
            return None
        run.turn_failures = 0
        plan = plan_outcome(outcome)
        if plan is not None:
            return {"declined": "plan_declined", "edit": "plan_edit", "unanswered": "plan_unanswered"}[plan], None
        from backend_service.lead import is_lead

        if is_lead(run.session_id):  # D0230: the format and the models are the owner's, and so is an answer
            refused = owner_refusal(outcome)
            if refused is not None:
                return "needs_owner", f"{refused[0]}: {refused[1]}"
            question = asks_owner(outcome)
            if question is not None:
                return "asked_owner", question
        if outcome.context_tokens and outcome.prompt_tokens >= CONTEXT_FULL_SHARE * outcome.context_tokens:
            return "context_full", f"{outcome.prompt_tokens} of {outcome.context_tokens} tokens"
        # Errors the model left unfixed: one nudge with the text; the same one three times stops the run.
        errors = unfixed_errors(outcome)
        counts: dict[str, int] = {}
        for tool, text in errors:
            sig = error_signature(tool, text)
            # A call that could not be read is reported up to twice inside one turn: count it once per turn.
            counts[sig] = 1 if text.startswith(UNREADABLE_PREFIX) else counts.get(sig, 0) + 1
        run.error_streaks = {sig: run.error_streaks.get(sig, 0) + n for sig, n in counts.items()}
        for sig, streak in run.error_streaks.items():
            if streak >= REPEATED_ERROR_LIMIT:
                tool, _sep, text = sig.partition(":")
                if text.startswith(UNREADABLE_PREFIX):  # FU-198: say why nothing ran
                    return "calls_unreadable", f"{tool}: {text}"
                return "repeated_error", text if _sep else sig
        # Only the turn's last tool result is repeated in the nudge: an earlier error the model moved past is stale.
        last = last_tool_error(outcome)
        bad = unreadable(outcome)
        run.last_error = list(last) if last else None
        if run.deferred:
            run.nudge_why = "swap"  # renders kept for after the turn: they are the progress; they run next
            return None
        # Progress since the last nudge: a project edit, a take, audio, a render, a finished chat job.
        snapshot = {"work": view.signature, "jobs": _finished_ids(jobs)}
        # While the film's length is asked, only shots that came closer to it are progress (SF-13).
        off, was = view.extra.get("lengthOff"), run.length_off
        closest = was[0] if off is not None and was and was[1] == off[2] else None  # another length is measured anew
        away = closest is not None and off[0] >= closest
        if off is not None:
            run.length_off = [off[0] if closest is None else min(off[0], closest), off[2]]
        elif step_of(view) != "shots":
            run.length_off = None  # the length is right
        if run.nudges > 0 and run.snapshot is not None:
            if snapshot == run.snapshot or away:
                run.no_progress += 1
                run.stall.append("length" if snapshot != run.snapshot else stall_cause(outcome, bad, last, off is not None))
                if run.no_progress >= NO_PROGRESS_LIMIT:
                    return stall_stop(run.stall[-NO_PROGRESS_LIMIT:], NO_PROGRESS_LIMIT, bad, last, off[1] if off else None)
            elif off is None and step_of(view) == "shots" and run.stall[-1:] == ["length"]:
                pass  # words for a shot added while the length is asked: the next look at the length counts on
            else:
                run.no_progress = 0
                run.stall = []
        run.snapshot = snapshot
        running_job = any(getattr(j, "state", "") in ("queued", "running") for j in jobs)
        if view.complete and not running_job and last is None and bad is None:
            return view.complete, None
        if view.before_nudge is not None and view.before_nudge[0] != view.complete and not running_job:
            return view.before_nudge  # the adapter's own stop: a step of the app's that failed
        if run.nudges >= run.cap:
            return "cap_reached", None
        if run.grant is not None and run.grant.mode == "auto" and not run.grant.live(self.clock()):
            return "approval_expired", None
        if outcome.max_iterations:
            run.nudge_why = "cap"
        elif bad is not None:
            run.nudge_why = "unreadable"
            run.last_error = [bad[0] or "", bad[1]]
        elif last is not None:
            run.nudge_why = "error"
        elif claims_done(outcome.text):
            run.nudge_why = "claimed"
        elif not outcome.tool_calls and outcome.text.strip():
            run.nudge_why = "no_call"  # it described work (often "Queued: ...") and ran nothing
        else:
            run.nudge_why = "stopped"
        return None

    def _stop_locked(self, run: Run, code: str, detail: str | None) -> None:
        now = self.clock()
        run.state = "stopped"
        run.stop_code = code
        detail = redact(detail or "")  # shown on the run's card, saved and logged: no token or key in it
        run.stop_detail = detail[:600] or None
        run.stop_reason = reason_text(code, cap=run.cap, detail=detail, minutes=run.stall_minutes)
        run.stopped_at = run.updated_at = now
        # A question for the owner keeps its grant for their answer (D0230); every other stop ends it.
        run.kept_grant = run.grant if code == "asked_owner" else None
        run.last_grant = run.grant or run.last_grant
        run.grant = None  # the grant ends the moment the run stops
        run.waiting_on = None
        run.turn_pending = False
        run.deferred = []  # renders kept for a GPU swap that has not started are dropped with the run
        run.abort.set()
        self._save()
        self.hooks.log("info" if code in ("complete", "complete_no_project", "user_stopped", "user_message", "asked_owner")
                       else "warning", f"Keep going stopped in chat {run.session_id}: {run.stop_reason}")

    # -- nudging -----------------------------------------------------------

    def _start_failed(self, run: Run, code: str, detail: str) -> None:
        with self._lock:
            run.nudges = max(0, run.nudges - 1)  # nothing was sent
            run.turn_pending = False
            if run.state in ACTIVE:  # a user message may have stopped it meanwhile; keep that reason
                self._stop_locked(run, code, detail)

    def _schedule(self, session_id: str) -> None:
        if self.threaded:
            threading.Thread(target=self._dispatch, args=(session_id,), name=f"keep-going-{session_id}",
                             daemon=True).start()
        else:
            self._dispatch(session_id)

    def _blocked(self, session_id: str) -> str | None:
        """Why a nudge must wait now: a chat turn, a plan card or a chat job is in flight, or the app's own work of
        the run's adapter (candidate pictures for "Do the rest for me")."""
        if self.hooks.turn_running(session_id):
            return "turn"
        if self.hooks.pending_plans(session_id):
            return "plan"
        run = self.get(session_id)
        if self.making(run):
            return "job"
        away = getattr(self.hooks, "chat_away", lambda: False)
        if (self.aside is not None or away()) and not self._renders_next(run) and not self._nothing_left(run):
            return "job"  # B1462: the chat model is out for a render; it is back in a moment
        return None

    def making(self, run: Run | None) -> bool:
        """A chat job, or the app's own work of the run's adapter, is in progress."""
        if any(getattr(j, "state", "") in ("queued", "running") for j in self.hooks.chat_jobs()):
            return True
        busy = getattr(self.adapters(run.adapter), "busy", None) if run is not None else None
        return bool(busy is not None and busy(run.project_id))  # type: ignore[union-attr]

    def _nothing_left(self, run: Run | None) -> bool:
        """The adapter's plan has nothing left (its ``finished``): the run stops at once with its finished message
        instead of waiting for the chat model it no longer needs to come back (check 17 Dec: 2 min idle)."""
        check = getattr(self.adapters(run.adapter), "finished", None) if run is not None else None
        try:
            return bool(check is not None and check(run.project_id))  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001 - when in doubt, wait as before
            return False

    def _renders_next(self, run: Run | None) -> bool:
        """The run's next move is a render the app makes itself, with no writing first (the adapter's
        ``renders_next``): it goes on while the chat model is still out for the last render."""
        check = getattr(self.adapters(run.adapter), "renders_next", None) if run is not None else None
        picks = (True,) if self.aside is not None else ()
        try:
            return bool(check is not None and check(run.project_id, *picks))  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001 - when in doubt, wait for the chat model as before
            return False

    def renders_next(self) -> bool:
        """A waiting run goes on to a render of the app's own next (B1525 run fix 11): the chat model that stepped
        aside for the last render stays out for it (``helpers.chat_room`` asks before loading it again)."""
        with self._lock:
            runs = [r for r in self._runs.values() if r.state == "waiting"]
        return any(self._renders_next(run) for run in runs)

    def _dispatch(self, session_id: str) -> None:
        blocked = self._blocked(session_id)
        with self._lock:
            run = self._runs.get(session_id)
            if run is None or run.state not in ("running", "waiting") or run.turn_pending or run.dispatching:
                return
            if blocked:
                if run.state != "waiting":
                    run.state = "waiting"
                    self._save()
                start_watch = not run.waiting_thread and self.threaded
                if start_watch:
                    run.waiting_thread = True
            else:
                start_watch = False
        if blocked:
            if start_watch:
                threading.Thread(target=self._watch, args=(session_id,), name=f"keep-going-wait-{session_id}",
                                 daemon=True).start()
            return
        self._next(session_id)

    def _next(self, session_id: str) -> None:
        """Nothing in flight: run the renders kept for after the turn (GPU swap), else nudge."""
        with self._lock:
            run = self._runs.get(session_id)
            deferred = bool(run and run.deferred)
        if deferred:
            from backend_service.keep_going.swap_run import run_swap

            run_swap(self, session_id)
        else:
            self._send_nudge(session_id)

    def _app_step(self, session_id: str, run: Run, view: View) -> None:
        """Instead of a nudge: stop where the adapter says, or do the app's own step (``view.act``) and wait, as for a
        job, before the next read. Called with ``run.dispatching`` set."""
        from backend_service.keep_going.swap_run import _active, make_way

        error = None
        if view.before_nudge is None and view.act is not None:
            render = view.extra.get("render")
            if render is None and view.renders:  # the lead's run makes a clip again after the picture check
                render = ("storyboard_generate", {"project_id": run.project_id, "what": "redo-clip"})
            try:
                make_way(self, run, render)
                if _active(self, run):
                    view.act(run.app_request)
            except Exception as exc:  # noqa: BLE001 - a step that cannot be done stops the run and says why
                error = str(getattr(exc, "detail", None) or exc) or type(exc).__name__
        with self._lock:
            run.dispatching = False
            going = run.state in ("running", "waiting") and self._runs.get(session_id) is run
        if not going:
            self._halt_stopped(run)  # stopped while the step started
            return
        with self._lock:
            if run.state not in ("running", "waiting") or self._runs.get(session_id) is not run:
                return
            if view.before_nudge is not None:
                self._stop_locked(run, view.before_nudge[0], view.before_nudge[1])
                return
            if error is not None:
                self._stop_locked(run, "step_failed", error)
                return
            if view.act is not None and view.renders:
                run.nudges += 1  # a render the app started counts against the run's cap (D0281 default)
            if view.act is not None:
                # The app moved the project on since the lead's last turn: what that turn left (an error, a claim, no
                # call) is about a step that is over, and the next nudge must not ask about it (check 17 Dec: "Fix
                # that error first" about the style step's refused render, sent on the shots step).
                run.last_error = None
                if run.nudge_why in _STALE_WHYS:
                    run.nudge_why = "stopped"
            run.state = "waiting"
            run.updated_at = self.clock()
            start_watch = self.threaded and not run.waiting_thread
            if start_watch:
                run.waiting_thread = True
            self._save()
        if start_watch:
            threading.Thread(target=self._watch, args=(session_id,), name=f"keep-going-wait-{session_id}",
                             daemon=True).start()
        elif not self.threaded:
            self._dispatch(session_id)

    def defer_render(self, session_id: str, name: str, args: dict[str, Any]) -> bool:
        """Called in a run's turn for an approved render: True keeps it for after the turn, when the chat model is
        unloaded (the GPU swap rule says it does not fit beside it, or the run's mode is Always)."""
        with self._lock:
            run = self._runs.get(session_id)
            if self.swap is None or run is None or run.state != "running" or not run.turn_pending:
                return False
            mode, already = run.gpu_mode, bool(run.deferred)
        if mode == "auto" and not already and getattr(self.swap, "gate_makes_room", lambda: False)():
            # One route per render (B1462): on a host without a card of its own the memory gate unloads the chat
            # model for a render that needs its memory (``helpers.chat_room``), on the gate's own figures.
            return False
        # One swap for the whole reply: the rest of its renders wait with the first.
        if not already and not self.swap_choice(run, name, args):
            return False
        with self._lock:
            if run.state != "running":
                return False
            run.deferred.append((name, dict(args)))
        return True

    def swap_choice(self, run: Run, name: str, args: dict[str, Any]) -> bool:
        """The swap rule for one render, the lead's or the app's own: True unloads the chat model for it."""
        from backend_service.keep_going.gpu_swap import swap_decision

        ram = getattr(self.swap, "free_ram_gb", None)  # B1303: a CUDA host's system memory too
        choice = swap_decision(run.gpu_mode, job_gb=self.swap.job_gb(name, args), free_gb=self.swap.free_gb(),
                               chat_gb=self.swap.chat_gb(), free_ram_gb=ram() if ram else None,
                               chat_ram_gb=self.swap.chat_ram_gb() if ram else None, card_gb=self.swap.card_gb())
        self.hooks.log("info", f"Keep going GPU swap for {name} in chat {run.session_id}: "
                               f"{'unload the chat model' if choice.swap else 'no swap'} ({run.gpu_mode}, {choice.why}).")
        return choice.swap

    def poll_waiting(self) -> None:
        """One pass over waiting runs (the watcher thread's body; tests call it directly)."""
        from backend_service.keep_going.swap_run import bring_back

        bring_back(self)
        with self._lock:
            waiting = [sid for sid, r in self._runs.items() if r.state == "waiting"]
        for sid in waiting:
            if self._blocked(sid) is None:
                self._next(sid)
            else:
                self._waiting_stalled(sid)

    def _watch(self, session_id: str) -> None:
        try:
            while True:
                time.sleep(self.poll_seconds)
                with self._lock:
                    run = self._runs.get(session_id)
                    if run is None or run.state != "waiting":
                        return
                if self._blocked(session_id) is None:
                    self._next(session_id)
                    continue  # a nudge leaves the run running (the loop ends); an app step leaves it waiting again
                if self._waiting_stalled(session_id):
                    return
        finally:
            with self._lock:
                run = self._runs.get(session_id)
                if run is not None:
                    run.waiting_thread = False

    def _send_nudge(self, session_id: str) -> None:
        with self._lock:
            run = self._runs.get(session_id)
            if run is None or run.state not in ("running", "waiting") or run.turn_pending or run.dispatching:
                return
            now = self.clock()
            if run.grant is not None and run.grant.mode == "auto" and not run.grant.live(now):
                self._stop_locked(run, "approval_expired", None)
                return
            if run.nudges >= run.cap:
                self._stop_locked(run, "cap_reached", None)
                return
            run.dispatching = True
            run.state = "running"
            project_id, goal, why = run.project_id, run.goal, run.nudge_why
            last_error = tuple(run.last_error) if run.last_error else None
            seen = set(run.seen_jobs)
            renders_ok = run.grant is not None and run.grant.mode == "auto" and run.grant.live(now)
        # Gather outside the lock: the project on disk, finished jobs, whether the brief is still in the history.
        try:
            jobs = self.hooks.chat_jobs()
            view = self.adapters(run.adapter).read(goal=goal, project_id=project_id, outcome=None,
                                                    last_reply=run.last_reply, jobs=jobs, since=run.started_at,
                                                    renders_ok=renders_ok, pauses=run.pauses)
            include_goal = why == "start" or run.afresh or not self.hooks.goal_in_history(run)
        except Exception as exc:  # noqa: BLE001 - a failed read must not leave the run stuck in "dispatching"
            with self._lock:
                run.dispatching = False
                self._stop_locked(run, "turn_failed", f"could not read the run state: {exc}")
            return
        run.step = step_of(view)
        if view.before_nudge is not None or view.act is not None or view.wait:
            self._app_step(session_id, run, view)
            return
        finished = [j for j in jobs if getattr(j, "state", "") in _FINISHED and str(getattr(j, "id", "")) not in seen]
        with self._lock:
            if run.state != "running" or self._runs.get(session_id) is not run:
                run.dispatching = False
                return
            run.nudges += 1
            number = run.nudges
            run.seen_jobs = sorted(seen | set(_finished_ids(jobs)))[-200:]
            if run.snapshot is None:  # after a Resume: progress counts from here
                run.snapshot = {"work": view.signature, "jobs": _finished_ids(jobs)}
                off = view.extra.get("lengthOff")
                run.length_off = [off[0], off[2]] if off else None
            prompt = nudge_text(number=number, cap=run.cap, goal=goal, include_goal=include_goal,
                                summary=view.summary, next_step=view.next_step,
                                last_error=last_error, finished_jobs=finished_job_lines(finished), why=why,
                                assets=view.assets)
            run.turn_pending = True
            run.abort = threading.Event()
            auto_until = run.grant.until if run.grant and run.grant.live(self.clock()) else None
            run.updated_at = self.clock()
            self._save()
        self.hooks.log("info", f"Keep going nudge {number} of {run.cap} in chat {session_id} ({why}).")
        try:
            self.hooks.start_turn(run, prompt, auto_until)
        except TurnStartError as exc:
            self._start_failed(run, exc.code, exc.detail)
        except Exception as exc:  # noqa: BLE001 - never loop on a turn that cannot start
            self._start_failed(run, "turn_failed", f"{type(exc).__name__}: {exc}")
        finally:
            with self._lock:
                run.dispatching = False
