"""Studio flow, Export (WP7) against a live backend, with no model and nothing rendered: an empty project's check
stops the export with "no shots", the sample film's check answers its three groups and its quality block (the
draft-size shots behind "Make N at full size"), Make N at full size's first step (``set_clip_size`` to full for those
shots) saves and Undo puts the sizes back, the full-size estimate for those shots answers with a basis, and the
film's length (``guide.length``) counts only what the export writes: a shot added with no clip is left out of
``made`` but counted in ``planned``. The guide reads the spoken lines against the film (``guide.lines``, D0257): the
sample has none, so none runs late.

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)``; returns ``(status, reason, detail)``.
"""

from __future__ import annotations

import json
from typing import Any


def check(suite: Any):
    def api(method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        code, raw = suite._voice_http(method, path, body=body, content_type="application/json" if body else None, timeout=30.0)
        try:
            return code, json.loads(raw.decode("utf-8")) if raw.strip() else None
        except ValueError:
            return code, None

    made: list[str] = []
    try:
        code, empty = api("POST", "/api/storyboard/projects", {"name": "e2e flow export empty"})
        if code != 200:
            return "fail", f"could not make a project: HTTP {code}", {}
        made.append(empty["project"]["id"])
        stops = [item.get("code") for item in ((empty.get("guide") or {}).get("readiness") or {}).get("stops") or []]
        if "no-shots" not in stops:
            return "fail", f"an empty project's check does not stop on no shots: {stops}", {}
        code, sample = api("POST", "/api/storyboard/sample", {"name": "e2e flow export"})
        if code != 200:
            return "fail", f"could not install the sample film: HTTP {code} {sample}", {}
        project, guide = sample["project"], sample.get("guide") or {}
        made.append(project["id"])
        readiness = guide.get("readiness") or {}
        if not all(isinstance(readiness.get(group), list) for group in ("stops", "worthFixing", "forInfo")):
            return "fail", f"the sample film's check has no groups: {readiness}", {}
        quality = guide.get("quality") or {}
        if "draftShots" not in quality or "draftSize" not in quality:
            return "fail", f"the quality block has no draft shots or size: {list(quality)}", {}
        if guide.get("lines") != {"pastShot": [], "pastEnd": 0, "cutSeconds": 0.0}:
            return "fail", f"the guide should read the spoken lines against the film (none late): {guide.get('lines')}", {}
        ids = [shot["id"] for shot in project["shots"]]
        base = f"/api/storyboard/projects/{project['id']}"

        def clip_size(revision: int, size: str) -> tuple[int, Any]:
            return api("POST", f"{base}/ops", {"revision": revision, "op": "set_clip_size", "args": {"size": size, "shotIds": ids}})

        # The sample's clips may already be full size: make them drafts first, so the step to full is a real change.
        code, drafted = clip_size(project["revision"], "draft")
        if code != 200 or any(shot.get("clipSize") != "draft" for shot in drafted["project"]["shots"]):
            return "fail", f"set_clip_size draft: HTTP {code}", {}
        code, out = clip_size(drafted["project"]["revision"], "full")
        if code != 200 or any(shot.get("clipSize") != "full" for shot in out["project"]["shots"]):
            return "fail", f"set_clip_size full: HTTP {code}", {}
        code, back = api("POST", f"{base}/undo", {"revision": out["project"]["revision"]})
        if code != 200 or any(shot.get("clipSize") != "draft" for shot in back["project"]["shots"]):
            return "fail", f"Undo did not put the clip sizes back: HTTP {code} {back if code != 200 else ''}", {}
        code, est = api("POST", f"{base}/estimate", {"what": "clip", "shotIds": ids, "draft": False})
        if code != 200 or (est or {}).get("basis") not in ("measured", "estimated", None):
            return "fail", f"full-size estimate: HTTP {code} {est}", {}
        code, added = api("POST", f"{base}/ops", {"revision": back["project"]["revision"], "op": "add_shot",
                                                  "args": {"stillPrompt": "a shot with no clip", "seconds": 6}})
        if code != 200:
            return "fail", f"add_shot: HTTP {code}", {}
        length = (added.get("guide") or {}).get("length") or {}
        new_id = added["project"]["shots"][-1]["id"]
        planned = round(sum(float(shot["seconds"]) for shot in added["project"]["shots"]), 1)
        if new_id not in (length.get("leftOut") or []) or length.get("planned") != planned or not length.get("made", 0) < planned:
            return "fail", f"the film's length does not count only what the export writes: {length}", {}
        return "pass", "", {"drafts": len(quality.get("draftShots") or []), "stops": readiness.get("stops"), "length": length}
    finally:
        for pid in made:
            api("DELETE", f"/api/storyboard/projects/{pid}")
