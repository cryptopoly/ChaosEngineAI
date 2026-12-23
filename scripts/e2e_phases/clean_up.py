"""A check that makes Studio projects deletes them again, or fails: one left behind would sit in a person's library."""

from __future__ import annotations

import functools
import json
import sys
import time
from typing import Any, Callable

TRIES = 5
WAIT_SECONDS = 1.0


def delete_project(suite: Any, project_id: str) -> str | None:
    """Delete a project at its current revision. None once it is gone, else a sentence saying it is still there."""
    path = f"/api/storyboard/projects/{project_id}"
    why = ""
    for attempt in range(TRIES):  # a run that was just cancelled can still save once, which moves the revision on
        if attempt:
            time.sleep(WAIT_SECONDS)
        try:
            code, raw = suite._voice_http("GET", path, timeout=30.0)
            if code == 200:
                revision = json.loads(raw.decode("utf-8"))["project"]["revision"]
                code, raw = suite._voice_http("DELETE", f"{path}?revision={revision}", timeout=30.0)
            if code in (200, 404):
                return None
            why = f"HTTP {code}"
        except Exception as exc:  # noqa: BLE001 - the backend went away: the project is still on disk
            why = f"{type(exc).__name__}: {exc}"
    return f"the test project {project_id} could not be deleted and is still in the library ({why})"


def removes_projects(run: Callable[[Any, list[str]], tuple[str, str, dict[str, Any]]]):
    """``run(suite, made)`` adds each project's id to ``made``; they are deleted when it ends, with a result, an
    error or Ctrl+C. A project that stays fails the check, after the check's own reason when it has one."""

    @functools.wraps(run)
    def check(suite: Any) -> tuple[str, str, dict[str, Any]]:
        made: list[str] = []
        try:
            status, reason, detail = run(suite, made)
        except Exception as exc:  # noqa: BLE001 - reported as the runner would, with what was left behind
            status, reason, detail = "fail", f"{type(exc).__name__}: {exc}", {}
        except BaseException:  # Ctrl+C: the run stops, after its projects are gone
            for why in filter(None, [delete_project(suite, project_id) for project_id in made]):
                print(why, file=sys.stderr)
            raise
        left = [why for why in (delete_project(suite, project_id) for project_id in made) if why]
        if left:
            return "fail", "; ".join(dict.fromkeys(([reason] if status == "fail" and reason else []) + left)), detail
        return status, reason, detail

    return check
