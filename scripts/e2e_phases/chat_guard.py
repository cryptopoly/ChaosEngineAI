"""Keeps an E2E run from costing the person their chat history (B-9).

The suite runs against the installed app and its real data. Its checks make chats, and the app keeps the newest
200, so one run pushed 42 of the owner's chats out of ``chat-sessions.json``. The backend keeps every chat in
memory until it restarts, so removing the run's chats before then writes the old ones back.

``start`` saves the whole chat list to the report folder (a backup to restore from if the backend restarts
mid-run) and notes which chats exist. ``finish`` deletes every chat that was not there at the start, saves those
chats to the report folder too (a chat the person made during the run can be restored from it), and checks that
every chat from the start is still listed. ``http(method, path)`` returns ``(status, raw bytes)``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

Http = Callable[..., tuple[int, bytes]]


def _sessions(http: Http) -> list[dict[str, Any]] | None:
    code, raw = http("GET", "/api/workspace", timeout=60.0)
    if code != 200:
        return None
    try:
        sessions = json.loads(raw.decode("utf-8")).get("chatSessions")
    except (ValueError, AttributeError):
        return None
    return [s for s in sessions if isinstance(s, dict) and s.get("id")] if isinstance(sessions, list) else None


def _write_private(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def start(http: Http, report_dir: Path, stamp: str) -> dict[str, Any] | None:
    """Back up the chat list and note its ids; None when the list cannot be read (the run then stops)."""
    sessions = _sessions(http)
    if sessions is None:
        return None
    backup = report_dir / f"chat-sessions-before-{stamp}.json"
    _write_private(backup, sessions)
    return {"ids": [s["id"] for s in sessions], "backup": str(backup), "stamp": stamp, "reportDir": str(report_dir)}


def finish(http: Http, guard: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Delete the chats the run made and check the earlier ones are all still there."""
    sessions = _sessions(http)
    if sessions is None:
        return "fail", f"could not read the chat list to remove the run's chats; backup: {guard['backup']}", {}
    before = set(guard["ids"])
    made = [s for s in sessions if s["id"] not in before]
    removed_file = None
    if made:
        removed_file = Path(guard["reportDir"]) / f"chat-sessions-made-by-run-{guard['stamp']}.json"
        _write_private(removed_file, made)
    failed = []
    for session in made:
        code, _raw = http("DELETE", f"/api/chat/sessions/{session['id']}", timeout=30.0)
        if code != 200:
            failed.append(f"{session['id']} (HTTP {code})")
    after = _sessions(http)
    missing = sorted(before - {s["id"] for s in after or []}) if after is not None else ["(list unreadable)"]
    detail = {"before": len(before), "removed": len(made) - len(failed), "backup": guard["backup"],
              "removedSaved": str(removed_file) if removed_file else None}
    if failed:
        return "fail", f"could not delete {len(failed)} chat(s) the run made: {', '.join(failed[:5])}", detail
    if missing:
        detail["missing"] = missing[:20]
        return "fail", f"{len(missing)} chat(s) from before the run are gone; restore from {guard['backup']}", detail
    return "pass", "", detail
