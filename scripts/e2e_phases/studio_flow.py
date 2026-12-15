"""The Studio flow's Style and Cast steps against a live backend (D0242, WP2 and WP3), with nothing rendered.

``candidates`` checks the candidate-pictures job routes: a request with no words is refused, a job for a reference
with words either queues (an image model is installed) and can be cancelled, or is refused with a reason (none is);
pictures of one's own land as candidates under ``media/refs/<refId>/``, a pick puts the picked picture first in the
reference's images, and Clear the others keeps only the pick.

``picks`` checks the Cast side: ``add_characters`` adds the writer's characters in one undoable step with one lead,
and a character's own pictures and pick work the same as the style's, with the picked picture first in its
images (the picture later stills take as a reference).

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``candidates(suite)`` and ``picks(suite)``; each returns
``(status, reason, detail)``.
"""

from __future__ import annotations

import base64
import json
from typing import Any

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


class _Api:
    def __init__(self, suite: Any) -> None:
        self.suite = suite
        self.project: dict[str, Any] = {}

    def call(self, method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        code, raw = self.suite._voice_http(method, path, body=body, content_type="application/json" if body else None, timeout=30.0)
        try:
            return code, json.loads(raw.decode("utf-8")) if raw.strip() else None
        except ValueError:
            return code, None

    def upload(self) -> str:
        code, raw = self.suite._voice_http("POST", "/api/storyboard/uploads", body=PNG, content_type="application/octet-stream", timeout=30.0)
        if code != 200:
            raise RuntimeError(f"upload: HTTP {code}")
        return json.loads(raw.decode("utf-8"))["handle"]

    def create(self, name: str) -> str:
        code, created = self.call("POST", "/api/storyboard/projects", {"name": name, "defaults": {}})
        if code != 200:
            raise RuntimeError(f"could not make a project: HTTP {code}")
        self.project = created["project"]
        return self.project["id"]

    def op(self, op: str, args: dict[str, Any]) -> Any:
        pid = self.project["id"]
        code, body = self.call("POST", f"/api/storyboard/projects/{pid}/ops", {"revision": self.project["revision"], "op": op, "args": args})
        if code != 200:
            raise RuntimeError(f"{op}: HTTP {code} {body}")
        self.project = body["project"]
        return body

    def step(self, which: str) -> None:
        pid = self.project["id"]
        code, body = self.call("POST", f"/api/storyboard/projects/{pid}/{which}", {"revision": self.project["revision"]})
        if code != 200:
            raise RuntimeError(f"{which}: HTTP {code} {body}")
        self.project = body["project"]

    def ref(self, group: str, ref_id: str) -> dict[str, Any]:
        return next(r for r in self.project["references"][group] if r["id"] == ref_id)

    def delete(self) -> None:
        if self.project:
            self.call("DELETE", f"/api/storyboard/projects/{self.project['id']}")


def _own_pictures(api: _Api, group: str, ref_id: str, n: int) -> list[str]:
    for _ in range(n):
        api.op("add_own_candidate", {"refId": ref_id, "source": api.upload()})
    ref = api.ref(group, ref_id)
    return [c["id"] for c in ref["candidates"]]


def candidates(suite: Any):
    api = _Api(suite)
    try:
        pid = api.create("e2e flow candidates")
        api.op("add_reference", {"kind": "style", "name": ""})
        style = api.project["references"]["styles"][0]["id"]
        base = f"/api/storyboard/projects/{pid}/candidates"
        code, _ = api.call("POST", base, {"refId": style, "count": 2})
        if code == 404:
            return "skip", "candidate pictures are not in this build", {}
        if code != 400:
            return "fail", f"a style with no words was not refused (HTTP {code})", {}
        api.op("edit_reference", {"refId": style, "description": "carved wood puppets, amber light"})
        code, job = api.call("POST", base, {"refId": style, "count": 2})
        queued = None
        if code == 200:
            queued = (job or {}).get("job") or {}
            if queued.get("count") != 2 or queued.get("state") not in ("queued", "running"):
                return "fail", f"the queued job: {queued}", {}
            code, stopped = api.call("POST", f"{base}/{queued['id']}/cancel")
            if code != 200:
                return "fail", f"cancel: HTTP {code} {stopped}", {}
        elif code != 400:
            return "fail", f"a job with no picture model answered HTTP {code}", {}
        ids = _own_pictures(api, "styles", style, 2)
        if len(ids) < 2 or not all(c["path"].startswith(f"media/refs/{style}/") for c in api.ref("styles", style)["candidates"]):
            return "fail", f"own pictures did not land as candidates: {api.ref('styles', style)['candidates']}", {}
        api.op("pick_candidate", {"refId": style, "candidateId": ids[1]})
        ref = api.ref("styles", style)
        picked_path = next(c["path"] for c in ref["candidates"] if c["id"] == ids[1])
        if ref["picked"] != ids[1] or ref["images"][0]["path"] != picked_path:
            return "fail", f"the pick is not the reference's first picture: {ref}", {}
        api.op("discard_candidates", {"refId": style})
        ref = api.ref("styles", style)
        if [c["id"] for c in ref["candidates"]] != [ids[1]] or ref["picked"] != ids[1]:
            return "fail", f"Clear the others kept {ref['candidates']}", {}
        return "pass", "", {"queued": bool(queued), "candidates": len(ids)}
    finally:
        api.delete()


def picks(suite: Any):
    api = _Api(suite)
    try:
        api.create("e2e flow cast")
        api.op("add_characters", {"characters": [
            {"name": "Elara", "description": "young elf, green eyes", "inEveryShot": True},
            {"name": "Borin", "description": "old dwarf smith", "inEveryShot": False},
        ]})
        chars = api.project["references"]["characters"]
        if [c["name"] for c in chars] != ["Elara", "Borin"]:
            return "fail", f"add_characters made {chars}", {}
        api.step("undo")
        if api.project["references"]["characters"]:
            return "fail", "Undo did not take both characters back in one step", {}
        api.step("redo")
        elara = api.project["references"]["characters"][0]["id"]
        api.op("add_reference", {"kind": "style", "name": ""})
        style = api.project["references"]["styles"][0]["id"]
        style_pick = _own_pictures(api, "styles", style, 1)[0]
        api.op("pick_candidate", {"refId": style, "candidateId": style_pick})
        elara_pick = _own_pictures(api, "characters", elara, 2)[0]
        api.op("pick_candidate", {"refId": elara, "candidateId": elara_pick})
        ref = api.ref("characters", elara)
        if ref["images"][0]["path"] != f"media/refs/{elara}/{elara_pick}.png":
            return "fail", f"the character's pick is not its first picture: {ref['images']}", {}
        return "pass", "", {"characters": 2, "stylePicked": style_pick, "characterPicked": elara_pick}
    finally:
        api.delete()
