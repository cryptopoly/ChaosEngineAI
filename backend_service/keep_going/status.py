"""A Keep going run as the app reads it (FU-191): the saved record plus what is in flight now."""

from __future__ import annotations

from typing import Any

from backend_service.keep_going.run import can_resume


def run_status(controller: Any, session_id: str) -> dict[str, Any] | None:
    with controller._lock:  # noqa: SLF001 - the controller's own reader, kept apart for its size
        run = controller._runs.get(session_id)  # noqa: SLF001
        if run is None:
            return None
        view = run.record()
        grant = run.grant
        last = run.last_grant if view["state"] == "stopped" else None
        dispatching = run.dispatching
        swap_phase = run.swap_phase
        resumable = can_resume(run)
        waiting_on = dict(run.waiting_on) if run.waiting_on and view["state"] in ("running", "waiting") else None
    hooks = controller.hooks
    now = controller.clock()
    if waiting_on is not None:
        waiting_on["minutes"] = max(0, int((now - float(waiting_on.get("since") or now)) // 60))
    turn = hooks.turn_running(session_id)
    pending = hooks.pending_plans(session_id) if turn else 0
    if swap_phase:
        phase = "gpu_swap"
    elif view["state"] == "running":
        phase = ("awaiting_approval" if pending else "turn") if turn else ("nudging" if dispatching else "turn")
    elif view["state"] == "waiting":
        phase = "waiting_job"
    else:
        phase = view["state"]
    return {
        "runId": view["id"],
        "sessionId": session_id,
        "state": view["state"],
        "phase": phase,
        "nudges": view["nudges"],
        "cap": view["cap"],
        "goal": (view["goal"] or "")[:200],
        "projectId": view["project_id"],
        "startedAt": view["started_at"],
        "updatedAt": view["updated_at"],
        "noProgress": view["no_progress"],
        "stopCode": view["stop_code"],
        "stopReason": view["stop_reason"],
        "stopDetail": view["stop_detail"],
        "stoppedAt": view["stopped_at"],
        "step": view["step"],  # "Do the rest for me": where it stopped, so the page sees when that is done
        "resumable": resumable,
        "grant": None if grant is None else {
            "mode": grant.mode,
            "until": grant.until,
            "secondsLeft": max(0, int(grant.until - now)) if grant.until else None,
        },
        # How a stopped run worked, kept in memory only: None after a restart, and then Carry on asks.
        "lastGrant": None if last is None else {"mode": last.mode, "hours": last.hours},
        "gpuMode": view["gpu_mode"],
        "job": "rest" if view["adapter"] == "rest" else "lead",  # "Do the rest for me", or the lead's whole film
        "swapPhase": swap_phase,
        "stallMinutes": view["stall_minutes"],
        "waitingOn": waiting_on,
        "turnRunning": turn,
        "pendingPlans": pending,
        "messageCount": hooks.message_count(session_id),
    }
