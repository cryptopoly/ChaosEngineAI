"""One remake of a clip the picture check found spoiled, in the lead's Keep going run (D0234, B1476).

The check (``storyboard.look_check``) only advises, and it sometimes names a fault that is not there, so the app
remakes a flagged clip at most once by itself and never deletes one: a shot whose clip in use was checked and found
wrong gets one ``redo-clip`` batch (a new clip from the same picture, at the size of the take it redoes; the flagged
take stays among the shot's takes). A shot with two flagged takes, a locked shot, an uploaded clip, or a take already
sent for a remake in this process gets none, and nothing starts while a batch of the project is waiting or running.
A remake is a render, so the run takes this step only while its auto grant is live, and it counts against the run's
cap (D0281 default); in a manual run the label and its Remake clip button stay for the owner.
"""

from __future__ import annotations

import threading
from typing import Any, Callable

_LOCK = threading.Lock()
_SENT: set[str] = set()  # take ids a remake was started for (so a remake that failed is not tried again)
_STARTED: dict[str, list[str]] = {}  # project id -> the remake batches started for it


def due(project: Any) -> list[str]:
    """The ids of the shots whose clip in use the picture check found wrong and that get their one remake now."""
    if any(b.state in ("queued", "running") for b in project.batches):
        return []
    with _LOCK:
        sent = set(_SENT)
    out = []
    for shot in sorted(project.shots, key=lambda s: s.order):
        take = shot.active()
        if shot.locked or shot.startFrom == "upload" or take is None or not take.clip or take.origin == "upload":
            continue
        if take.look is None or take.look.ok or take.id in sent:
            continue
        if sum(1 for t in shot.takes if t.look is not None and not t.look.ok) > 1:
            continue  # remade once already and still flagged: the label stays, the owner decides
        out.append(shot.id)
    return out


def start(app_request: Any, store: Any, project_id: str, shot_ids: list[str],
          starter: Callable[..., Any] | None = None) -> None:
    """Start the remakes; a remake that cannot start is logged and left (the label stays), never stops the run."""
    project = store.load(project_id)
    takes = [s.activeTake for s in project.shots if s.id in shot_ids and s.activeTake]
    with _LOCK:
        _SENT.update(takes)
    if starter is None:
        from backend_service.routes.storyboard import start_batch as starter
    try:
        batch = starter(app_request, project_id, None, "redo-clip", shot_ids, False, False)
    except Exception as exc:  # noqa: BLE001 - the clips stay as they are, with their label
        try:
            app_request.app.state.chaosengine.add_log("storyboard", "warning",
                                                      f"The clip remake after the picture check did not start: {exc}")
        except Exception:  # noqa: BLE001
            pass
        return
    with _LOCK:
        _STARTED.setdefault(project_id, []).append(str(batch.id))


def step(store: Callable[[], Any], project: Any) -> Callable[[Any], None] | None:
    """The app's own remake step for the lead's run, or None when no shot is due."""
    shot_ids = due(project)
    if not shot_ids:
        return None
    return lambda req: start(req, store(), project.id, shot_ids)


def busy(project: Any) -> bool:
    """A remake this module started is still waiting or running."""
    with _LOCK:
        mine = set(_STARTED.get(project.id, ()))
    return any(b.id in mine and b.state in ("queued", "running") for b in project.batches)
