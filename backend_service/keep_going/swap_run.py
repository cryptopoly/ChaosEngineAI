"""The GPU swap sequence of a Keep going run (FU-191 phase 2): unload the chat model, run the renders kept from
the turn, wait for their jobs, load the same model again, then nudge.

The chat model is always loaded again once it was unloaded, also when the run is stopped while a render runs,
unless the same model is already back. A model that does not come back stops the run with
``gpu_reload_failed``; nothing is retried. Kept separate from the controller so its file stays readable.

The renders the app starts itself ("Do the rest": pictures, clips, lines, ambience, music) go by the same rule, but
the chat model stays out from one to the next (``make_way``): ``ctrl.aside`` says so, on disk too. It is loaded again
once (``bring_back``), when the run's next step needs it and also after an end, a Stop or a failure. On a computer
where the render's own memory gate makes room (``helpers/chat_room.py``) none of this happens.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from backend_service.model_events import redact

FINISHED = ("done", "failed", "cancelled", "interrupted")


def run_swap(ctrl: Any, session_id: str) -> None:
    with ctrl._lock:
        run = ctrl._runs.get(session_id)
        if run is None or run.state not in ("running", "waiting") or run.dispatching or not run.deferred:
            return
        run.dispatching = True
        run.state = "waiting"
        run.swap_phase = "unloading"
        calls = list(run.deferred)
        run.deferred = []
        app_request = run.app_request
        ctrl._save()
    swap = ctrl.swap
    fields: dict[str, Any] | None = None
    job_ids: list[str] = []
    errors: list[str] = []
    reload_error: str | None = None
    nudge = False
    try:
        fields = swap.unload(lambda: not _active(ctrl, run))
        ctrl.hooks.log("info", f"Keep going unloaded the chat model in chat {session_id} for {len(calls)} render(s).")
        _phase(ctrl, run, "rendering")
        for name, args in calls:
            if not _active(ctrl, run):
                break
            try:
                job_id, error = swap.start_render(app_request, name, args, run.project_id, session_id)
            except Exception as exc:  # noqa: BLE001 - a render that cannot start is reported, the model comes back
                job_id, error = None, f"{name} failed to start: {type(exc).__name__}: {exc}"
            if job_id:
                job_ids.append(job_id)
            if error:
                errors.append(f"{name}: {error}")
        ctrl._halt_stopped(run)  # stopped while a render started
        while job_ids and _active(ctrl, run):
            states = {str(getattr(j, "id", "")): getattr(j, "state", "") for j in ctrl.hooks.chat_jobs()}
            if all(states.get(j) in FINISHED or j not in states for j in job_ids):
                break
            time.sleep(ctrl.poll_seconds)
    except Exception as exc:  # noqa: BLE001 - told to the model in the next nudge; the run is never left with nothing scheduled
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        _phase(ctrl, run, "reloading")
        if fields is not None:
            try:
                swap.reload(fields)
                ctrl.hooks.log("info", f"Keep going loaded {fields.get('modelName')} again in chat {session_id}.")
            except Exception as exc:  # noqa: BLE001 - reported once as the stop reason, never retried
                reload_error = f"{fields.get('modelName') or fields.get('modelRef')}: {exc}"
        with ctrl._lock:
            run.dispatching = False
            run.swap_phase = None
            if reload_error is not None:
                if run.state in ("armed", "running", "waiting"):
                    ctrl._stop_locked(run, "gpu_reload_failed", reload_error)
            elif run.state not in ("running", "waiting"):
                ctrl._save()
            else:
                if errors:
                    run.last_error = ["render", redact(errors[-1])]
                run.state = "running"
                run.nudge_why = "swap_done"
                ctrl._save()
                nudge = True
    if nudge:
        ctrl._send_nudge(session_id)


def make_way(ctrl: Any, run: Any, render: tuple[str, dict[str, Any]] | None) -> None:
    """Before a render the app starts itself (``render``: its tool and arguments, for its price): the chat model leaves
    the card when the swap rule says so. One that is out already stays out, one that somebody is loading is waited for."""
    swap = ctrl.swap
    if swap is None or render is None:
        return
    while (ctrl.aside or {}).get("coming") and _active(ctrl, run):
        time.sleep(ctrl.poll_seconds)
    if getattr(swap, "gate_makes_room", lambda: False)():
        return
    swap.wait_for_load(lambda: not _active(ctrl, run))
    fields = swap.fields()
    if fields is None or not _active(ctrl, run) or not ctrl.swap_choice(run, *render):
        return
    _phase(ctrl, run, "unloading")
    _save_out(ctrl, {"session": run.session_id, "fields": fields})  # first: the app may be closed while it leaves
    try:
        fields = swap.unload(lambda: not _active(ctrl, run))
    except Exception as exc:  # noqa: BLE001 - the render runs beside it, or not at all when the run was stopped
        fields = None
        if _active(ctrl, run):
            ctrl.hooks.log("warning", f"Keep going could not unload the chat model in chat {run.session_id}: {exc}")
    finally:
        _phase(ctrl, run, None)
    if fields is not None:
        ctrl.hooks.log("info", f"Keep going unloaded the chat model in chat {run.session_id} for the app's own renders.")
        keep_aside(ctrl, {"session": run.session_id, "fields": fields})
    _save_out(ctrl, None)
    if fields is not None:
        make_way(ctrl, run, render)  # somebody may have begun to load a model meanwhile


def _save_out(ctrl: Any, aside: dict[str, Any] | None) -> None:
    with ctrl._lock:
        ctrl.saved_aside = aside
        ctrl._save()


def keep_aside(ctrl: Any, aside: dict[str, Any]) -> None:
    with ctrl._lock:
        ctrl.aside = aside
        ctrl._save()
    if ctrl.threaded:
        threading.Thread(target=_watch, args=(ctrl, aside), name="keep-going-writer", daemon=True).start()


def _watch(ctrl: Any, aside: dict[str, Any]) -> None:
    while ctrl.aside is aside:
        time.sleep(ctrl.poll_seconds)
        bring_back(ctrl)


def bring_back(ctrl: Any) -> None:
    """One look: the chat model is loaded again once nothing is being made and no run goes on to a render of the app's
    own. A model somebody loaded meanwhile is left as it is."""
    aside, swap = ctrl.aside, ctrl.swap
    if aside is None or aside.get("coming") or _at_work(ctrl):
        return
    if not swap.loaded() and (swap.busy() or ctrl.making(ctrl.get(aside["session"])) or ctrl.renders_next()):
        return
    with ctrl._lock:
        if ctrl.aside is not aside or _at_work(ctrl):
            return
        aside["coming"] = True
    name = aside["fields"].get("modelName") or aside["fields"].get("modelRef")
    error = None
    try:
        swap.reload(aside["fields"])
        ctrl.hooks.log("info", f"Keep going: a chat model is loaded again after the renders of chat {aside['session']}.")
    except Exception as exc:  # noqa: BLE001 - said once, never retried
        error = f"{name}: {exc}"
        ctrl.hooks.log("error", f"Keep going could not load the chat model again: {redact(error)}")
    with ctrl._lock:
        ctrl.aside = None
        ctrl._save()
        for run in ctrl._runs.values():
            if error is not None and run.state in ("running", "waiting"):
                ctrl._stop_locked(run, "gpu_reload_failed", error)


def _at_work(ctrl: Any) -> bool:
    """A run is taking a step right now: whether it renders next is not known until it waits again."""
    with ctrl._lock:
        return any(run.dispatching or run.state == "running" for run in ctrl._runs.values())


def _active(ctrl: Any, run: Any) -> bool:
    with ctrl._lock:
        return run.state in ("running", "waiting")


def _phase(ctrl: Any, run: Any, phase: str) -> None:
    with ctrl._lock:
        run.swap_phase = phase
