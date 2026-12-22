"""E2E phase 10: Storyboard core. ``suite`` is the suite module (helpers, result types, capability probe)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any


def run(cap: Any, suite: Any) -> Any:
    """Storyboard core: project, shots, edits, revisions, takes, bundle round trip, hostile input. No model runs."""
    import io
    import tempfile
    import urllib.parse
    import zipfile

    phase = suite.PhaseResult(phase=10, name="Storyboard")
    if not cap.backend_reachable:
        phase.status = "skip"
        phase.checks.append(suite.CheckResult("phase 10", "skip", reason="backend not reachable"))
        return phase

    def _call(method: str, path: str, payload: Any = None, raw: bytes | None = None) -> tuple[int, Any]:
        body = raw if raw is not None else (json.dumps(payload).encode("utf-8") if payload is not None else None)
        kind = "application/zip" if raw is not None else ("application/json" if body else None)
        code, data = suite._voice_http(method, f"/api/storyboard{path}", body=body, content_type=kind, timeout=60.0)
        try:
            return code, json.loads(data.decode("utf-8")) if data.strip() else None
        except ValueError:
            return code, data

    code, _ = _call("GET", "/projects")
    if code == 404:
        phase.status = "skip"
        phase.checks.append(suite.CheckResult("phase 10", "skip", reason="storyboard not present in this build"))
        return phase
    state: dict[str, Any] = {"cleanup": []}
    tmp = tempfile.TemporaryDirectory()

    def _op(op: str, args: dict[str, Any], want: int = 200) -> Any:
        code, body = _call("POST", f"/projects/{state['id']}/ops", {"revision": state["rev"], "op": op, "args": args})
        if code != want:
            raise RuntimeError(f"{op}: HTTP {code} {str(body)[:160]}")
        if code == 200:
            state["rev"] = body["project"]["revision"]
        return body

    def _create():
        code, body = _call("POST", "/projects", {"name": "E2E mini film"})
        if code != 200:
            return "fail", f"create: HTTP {code} {str(body)[:160]}", {}
        state["id"], state["rev"] = body["project"]["id"], body["project"]["revision"]
        state["cleanup"].append(state["id"])
        return "pass", "", {"projectId": state["id"]}

    def _shots():
        for index in range(3):
            body = _op("add_shot", {"title": f"shot {index + 1}", "stillPrompt": "a lighthouse", "seconds": 3})
        state["shots"] = [s["id"] for s in body["project"]["shots"]]
        body = _op("edit_shot", {"shotId": state["shots"][1], "startFrom": "previous-shot", "trimIn": 0.5})
        if abs(body["timeline"]["total"] - 8.5) > 1e-6:
            return "fail", f"timeline total {body['timeline']['total']}, wanted 8.5", {}
        current = state["rev"]
        state["rev"] = current - 1  # a writer that missed the last change
        conflict = _op("lock", {"shotId": state["shots"][0]}, want=409)
        state["rev"] = current
        if conflict["detail"]["revision"] != state["rev"]:
            return "fail", "the 409 did not carry the current revision", {}
        return "pass", "", {"shots": len(state["shots"])}

    def _takes():
        sid = state["shots"][0]
        takes = []
        for name in ("a.mp4", "b.mp4"):
            path = Path(tmp.name) / name
            path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + name.encode() * 64)
            body = _op("import_take", {"shotId": sid, "clip": str(path)})
            takes.append(body["project"]["shots"][0]["activeTake"])
        body = _op("pick_take", {"shotId": sid, "takeId": takes[0]})
        if body["project"]["shots"][0]["activeTake"] != takes[0]:
            return "fail", "pick_take did not switch the active take", {}
        code, body = _call("POST", f"/projects/{state['id']}/undo", {"revision": state["rev"]})
        if code != 200 or body["project"]["shots"][0]["activeTake"] != takes[1]:
            return "fail", f"undo of pick_take: HTTP {code}", {}
        state["rev"] = body["project"]["revision"]
        return "pass", "", {"takes": len(takes)}

    def _cast():
        # D-65: a character holds up to four pictures; the UI sends them through the picture upload route.
        png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
        handles = []
        for _ in range(2):
            code, body = _call("POST", "/uploads", raw=png)
            if code != 200 or not str(body.get("handle", "")).startswith("upload:"):
                return "fail", f"picture upload: HTTP {code} {str(body)[:160]}", {}
            handles.append(body["handle"])
        code, _ = _call("POST", "/uploads", raw=b"not a picture at all, just text")
        if code != 400:
            return "fail", f"a non-picture upload answered HTTP {code}, wanted 400", {}
        body = _op("add_reference", {"kind": "character", "name": "Keeper", "images": handles})
        ref = body["project"]["references"]["characters"][0]
        if len(ref["images"]) != 2:
            return "fail", f"the character has {len(ref['images'])} pictures, wanted 2", {}
        body = _op("edit_reference", {"refId": ref["id"], "removeImage": 0})
        if len(body["project"]["references"]["characters"][0]["images"]) != 1:
            return "fail", "removeImage did not drop the picture", {}
        return "pass", "", {"pictures": 2}

    def _text_only():
        # A shot can ask for no picture at all (a text-to-video clip, on any video model): its start mode is
        # accepted, it needs no still, and the estimate counts one clip and no still for it.
        body = _op("add_shot", {"title": "text only", "motionPrompt": "waves on rocks", "seconds": 2})
        sid = body["project"]["shots"][-1]["id"]
        body = _op("edit_shot", {"shotId": sid, "startFrom": "text"})
        shot = next(s for s in body["project"]["shots"] if s["id"] == sid)
        if shot["startFrom"] != "text":
            return "fail", f"startFrom is {shot['startFrom']!r}, wanted 'text'", {}
        _op("edit_shot", {"shotId": sid, "startFrom": "no-such-mode"}, want=400)
        code, est = _call("POST", f"/projects/{state['id']}/estimate", {"what": "still", "shotIds": [sid]})
        if code != 200 or est.get("stills") != 0:
            return "fail", f"a still estimate for a text-only shot counted {est.get('stills') if isinstance(est, dict) else est!r} stills", {}
        return "pass", "", {"shot": sid}

    def _end_frame():
        # A shot can end on a picture (LTX-2 models take one); the op used to be missing, so no project could have one.
        body = _op("add_shot", {"title": "end frame", "motionPrompt": "the beam turns", "seconds": 2})
        sid = body["project"]["shots"][-1]["id"]
        picture = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSlAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
        code, data = suite._voice_http("POST", "/api/storyboard/uploads", body=picture, content_type="application/octet-stream", timeout=30.0)
        handle = (json.loads(data.decode("utf-8")) if code == 200 else {}).get("handle")
        if not handle:
            return "fail", f"picture upload: HTTP {code}", {}
        body = _op("set_end_image", {"shotId": sid, "image": handle})
        shot = next(s for s in body["project"]["shots"] if s["id"] == sid)
        if not str(shot.get("endImage") or "").startswith(f"media/{sid}/end-"):
            return "fail", f"endImage is {shot.get('endImage')!r}", {}
        body = _op("set_end_image", {"shotId": sid})
        shot = next(s for s in body["project"]["shots"] if s["id"] == sid)
        if shot.get("endImage") is not None:
            return "fail", "an empty image did not clear the end frame", {}
        return "pass", "", {"shot": sid}

    def _estimate():
        # D-65 phase 3: an estimate answers even without a model (it then names what is missing).
        code, body = _call("POST", f"/projects/{state['id']}/estimate", {"what": "both"})
        if code != 200 or not isinstance(body, dict):
            return "fail", f"estimate: HTTP {code} {str(body)[:160]}", {}
        if not {"seconds", "peakGb", "diskMb", "basis", "missing", "stills", "clips"} <= body.keys():
            return "fail", f"estimate is missing fields: {sorted(body)}", {}
        if body["seconds"] is None and not body["missing"] and body["stills"] + body["clips"] > 0:
            return "fail", "no time and nothing named as missing", {}
        return "pass", "", {"seconds": body["seconds"], "basis": body["basis"]}

    def _variations():
        # Shot variations: count and take rules, the estimate times the count, Discard and Undo (no model runs).
        from e2e_phases.shot_variations import check

        return check(_call, Path(tmp.name))

    def _bundle():
        code, body = _call("POST", f"/projects/{state['id']}/bundle")
        if code != 200:
            return "fail", f"bundle export: HTTP {code} {str(body)[:160]}", {}
        code, raw = suite._voice_http("GET", f"/api/storyboard/projects/{state['id']}/files?path={urllib.parse.quote(body['file'])}")
        if code != 200 or len(raw) != body["bytes"]:
            return "fail", f"bundle fetch: HTTP {code}", {}
        code, imported = _call("POST", "/import", raw=raw)
        if code != 200 or imported["project"]["id"] == state["id"]:
            return "fail", f"bundle import: HTTP {code} {str(imported)[:160]}", {}
        state["cleanup"].append(imported["project"]["id"])
        if [s["status"] for s in imported["project"]["shots"]][0] != "done":
            return "fail", "the imported take did not come back", {}
        return "pass", "", {"bytes": len(raw)}

    def _hostile():
        cases = {
            "absolute path": {"schemaVersion": 1, "revision": 1, "id": "0123456789abcdef", "name": "x",
                              "audio": [{"id": "a_1", "kind": "voice", "source": {"path": "/etc/passwd"}, "start": 0}]},
            "newer format": {"schemaVersion": 999, "revision": 1, "id": "0123456789abcdef", "name": "x"},
        }
        for label, project in cases.items():
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as zf:
                zf.writestr("project.json", json.dumps(project))
            code, body = _call("POST", "/import", raw=buffer.getvalue())
            if code != 400:
                return "fail", f"{label}: HTTP {code}, wanted 400", {}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            zf.writestr("project.json", json.dumps(cases["newer format"]))
            zf.writestr("../../evil.txt", "x")
        code, _ = _call("POST", "/import", raw=buffer.getvalue())
        if code != 400:
            return "fail", f"zip-slip entry: HTTP {code}, wanted 400", {}
        return "pass", "", {}

    try:
        for name, fn in [
            ("create a project", _create),
            ("add and edit shots; a stale revision answers 409", _shots),
            ("import two takes, pick one, undo", _takes),
            ("a character with two uploaded pictures, then one removed", _cast),
            ("a text-only shot is accepted, needs no still and a bad start mode is refused", _text_only),
            ("a shot takes an end frame and loses it again", _end_frame),
            ("the batch estimate answers, naming any missing model", _estimate),
            ("Storyboard: shot variations", _variations),
            ("export a .chaosfilm bundle and import it again", _bundle),
            ("a hostile project.json or bundle is refused", _hostile),
        ]:
            if "id" not in state and name != "create a project":
                phase.checks.append(suite.CheckResult(name, "skip", reason="no project"))
                continue
            phase.checks.append(suite._check(name, fn))
    finally:
        for project_id in state["cleanup"]:
            code, body = _call("GET", f"/projects/{project_id}")
            if code == 200:
                suite._voice_http("DELETE", f"/api/storyboard/projects/{project_id}?revision={body['project']['revision']}")
        tmp.cleanup()
    fails = [c for c in phase.checks if c.status == "fail"]
    phase.status = "fail" if fails else ("skip" if all(c.status == "skip" for c in phase.checks) else "pass")
    return phase
