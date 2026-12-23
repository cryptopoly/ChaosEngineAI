"""Do the rest on a film that is made (full review ST-1, ST-3, ST-4 and ST-7) against a live backend, with nothing
rendered and no turn of a model.

``start`` (ST-1): the sample film, its takes given the fingerprint a batch records, with nothing left before Export.
Start names the models Automatic picks here (when any is installed) and answers that every step is done: no shot turns
stale, no batch starts and the film keeps its takes. A model really changed by hand still makes the shots stale, and
new words for one shot's picture put that picture first among the steps left, none of which asks for a chat model.

``stop`` (ST-3, ST-4, ST-7): a film whose own footage is gone, which needs only the app's own steps, so it starts with
no chat model: the run stops by itself, names the shot and makes nothing in its place. With the file back, Stop on the
run's own route ends it, nothing is being made after it, and Carry on picks the style and finishes, with the film's
takes as they were.

Both write into their own project's ``project.json`` or folder, so they are skipped when the backend's data folder is
not on this machine. Called from phase 7 of ``scripts/e2e_test_suite.py``; each returns ``(status, reason, detail)``.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from e2e_phases.clean_up import removes_projects
from e2e_phases.studio_flow import _Api, _own_pictures

WAIT_SECONDS = 60.0
NOT_HERE = "the backend's project folder is not on this machine (set CHAOSENGINE_STORYBOARDS_DIR as for the backend)"


def _folder(api: _Api) -> Path | None:
    root = os.environ.get("CHAOSENGINE_STORYBOARDS_DIR")
    if not root:
        code, body = api.call("GET", "/api/settings")
        data = ((body or {}).get("settings") or {}).get("dataDirectory") if code == 200 else None
        root = str(Path(os.path.expanduser(data)) / "storyboards") if data else ""
    folder = Path(root) / api.project["id"]
    return folder if root and (folder / "project.json").is_file() else None


def _reload(api: _Api) -> dict[str, Any]:
    code, body = api.call("GET", f"/api/storyboard/projects/{api.project['id']}")
    if code != 200:
        raise RuntimeError(f"project: HTTP {code}")
    api.project = body["project"]
    return api.project


def _film(api: _Api, name: str, made: list[str]) -> bool:
    """The sample film with no cast, music, ambience or lines to make. False when this build has no sample."""
    code, body = api.call("POST", "/api/storyboard/sample", {"name": name})
    if code != 200:
        return False
    api.project = body["project"]
    made.append(api.project["id"])
    api.op("set_flow", {"castSkipped": True})
    api.op("edit_project", {"defaults": {"musicModel": "none"}, "export": {"sound": {"ambience": False}}})
    return True


def _takes(project: dict[str, Any]) -> list[tuple[str, str]]:
    return [(s["activeTake"], s["status"]) for s in project["shots"]]


def _as_made_by_a_batch(folder: Path) -> None:
    """Give every take what a batch records with it: the fingerprint of what it was made from."""
    from backend_service.storyboard.deps import fingerprint
    from backend_service.storyboard.models import Project

    path = folder / "project.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    project = Project.model_validate(data)
    for shot, raw in zip(project.shots, data["shots"]):
        for take, record in zip(shot.takes, raw["takes"]):
            record["basis"] = fingerprint(project, shot, take)
    path.write_text(json.dumps(data), encoding="utf-8")


@removes_projects
def start(suite: Any, made: list[str]):
    api = _Api(suite)
    try:
        if not _film(api, "e2e start keeps the work", made):
            return "skip", "the sample film is not in this build", {}
        api.op("set_flow", {"styleSkipped": True})
        folder = _folder(api)
        if folder is None:
            return "skip", NOT_HERE, {}
        _as_made_by_a_batch(folder)
        before = _takes(_reload(api))
        base = f"/api/storyboard/projects/{api.project['id']}/lead"
        code, lead = api.call("GET", base)
        if code != 200 or ((lead or {}).get("rest") or {"current": "?"}).get("current") is not None:
            return "fail", f"every step of the made film should be done: HTTP {code} {(lead or {}).get('rest')}", {}
        code, answer = api.call("POST", f"{base}/start", {"grant": "auto", "hours": 1, "job": "rest"})
        if code == 200:  # it should not have: end the run first, since a project at work can't be deleted
            api.call("POST", f"{base}/stop")
            _run_until(api, base, _ended)
        after = _reload(api)
        named = {k: after["defaults"].get(k) for k in ("imageModel", "videoModel") if after["defaults"].get(k)}
        if code != 409 or "is done" not in str(answer):
            return "fail", f"Start on a finished film should say every step is done: HTTP {code} {answer}", {}
        if _takes(after) != before or after["batches"]:
            return "fail", f"Start changed what is made: {_takes(after)}, before {before}; batches {len(after['batches'])}", {}
        code, lead = api.call("GET", base)
        if ((lead or {}).get("rest") or {"current": "?"}).get("current") is not None:
            return "fail", f"after Start there should be nothing to make again: {(lead or {}).get('rest')}", {}
        api.op("edit_project", {"defaults": {"imageModel": "e2e/another-model"}})
        stale = [s["status"] for s in _reload(api)["shots"]]
        if set(stale) != {"stale"}:
            return "fail", f"another picture model should make the shots stale: {stale}", {}
        api.op("edit_project", {"defaults": {"imageModel": named.get("imageModel")}})
        shot = api.project["shots"][0]["id"]
        api.op("edit_shot", {"shotId": shot, "stillPrompt": "the same place in deep snow"})
        code, lead = api.call("GET", base)
        steps = {s["id"]: s for s in ((lead or {}).get("rest") or {"steps": []})["steps"] if s["state"] == "todo"}
        if (steps.get("pictures") or {}).get("shotIds") != [shot] or any(s.get("writes") for s in steps.values()):
            return "fail", f"new words for one picture should make that one again, with no chat model: {steps}", {}
        return "pass", "", {"named": named, "shots": len(before)}
    except RuntimeError as exc:
        return "fail", str(exc), {}


def _run_until(api: _Api, base: str, done: Any) -> dict[str, Any]:
    """The lead's snapshot once ``done(snapshot)`` holds, or the last one read."""
    end = time.monotonic() + WAIT_SECONDS
    while True:
        _, lead = api.call("GET", base)
        lead = lead or {}
        if done(lead) or time.monotonic() > end:
            return lead
        time.sleep(0.3)


def _ended(lead: dict[str, Any]) -> bool:
    return (lead.get("run") or {}).get("state") == "stopped" and not lead.get("finishing")


@removes_projects
def stop(suite: Any, made: list[str]):
    api = _Api(suite)
    try:
        if not _film(api, "e2e stop and carry on", made):
            return "skip", "the sample film is not in this build", {}
        folder = _folder(api)
        if folder is None:
            return "skip", NOT_HERE, {}
        # Shot 1 plays the owner's own footage: the sample's clip, brought in as an import would.
        shot = api.project["shots"][0]
        source = next(t for t in shot["takes"] if t["id"] == shot["activeTake"])
        api.op("import_take", {"shotId": shot["id"], "clip": source["clip"]})
        shot = api.project["shots"][0]
        clip = folder / next(t for t in shot["takes"] if t["id"] == shot["activeTake"])["clip"]
        base = f"/api/storyboard/projects/{api.project['id']}/lead"
        go = {"grant": "auto", "hours": 1, "job": "rest"}

        away = clip.with_name(clip.name + ".away")
        clip.rename(away)
        api.op("set_flow", {"styleSkipped": True})
        code, answer = api.call("POST", f"{base}/start", go)
        if code != 200:
            return "fail", f"a run of the app's own steps should start with no chat model: HTTP {code} {answer}", {}
        lead = _run_until(api, base, _ended)
        run = lead.get("run") or {}
        said = str(run.get("stopDetail") or run.get("stopReason"))
        if run.get("stopCode") != "step_failed" or "footage of shot 1 cannot be found" not in said:
            return "fail", f"a lost clip of the owner's own should stop the run and name the shot: {run.get('stopCode')} {said}", {}
        if _reload(api)["batches"]:
            return "fail", "the run made something in place of the owner's own footage", {}
        away.rename(clip)

        # The style is all that is left, from pictures already there.
        api.op("set_flow", {"styleSkipped": False})
        api.op("add_reference", {"kind": "style", "name": "Look", "description": "foggy blue dawn, soft light"})
        style_id = api.project["references"]["styles"][-1]["id"]
        _own_pictures(api, "styles", style_id, 1)
        before = _takes(api.project)
        code, answer = api.call("POST", f"{base}/start", go)
        if code != 200:
            return "fail", f"Carry on with the file back: HTTP {code} {answer}", {}
        code, _ = api.call("POST", f"{base}/stop")
        lead = _run_until(api, base, _ended)
        stopped = (lead.get("run") or {}).get("stopCode")
        if code != 200 or not _ended(lead) or (lead.get("rest") or {}).get("making"):
            return "fail", f"Stop: HTTP {code}, run {lead.get('run')}, still making {(lead.get('rest') or {}).get('making')}", {}
        if stopped == "user_stopped":  # else the run was done before Stop arrived
            code, answer = api.call("POST", f"{base}/start", go)
            if code not in (200, 409):  # 409: the pick was made while it stopped, so every step is done
                return "fail", f"Carry on after Stop: HTTP {code} {answer}", {}
            lead = _run_until(api, base, _ended)
        after = _reload(api)
        if not api.ref("styles", style_id).get("picked") or (lead.get("rest") or {}).get("current") is not None:
            return "fail", f"Carry on should pick the style and finish: {lead.get('rest')}, run {lead.get('run')}", {}
        if _takes(after) != before or after["batches"]:
            return "fail", f"the finished shots were touched: {_takes(after)}, before {before}", {}
        return "pass", "", {"stopped": stopped, "lostFootage": said[:120]}
    except RuntimeError as exc:
        return "fail", str(exc), {}
