"""Shot list checks (B1488) against a live backend, with no model and nothing rendered: a shot list with a run of
equal lengths, the same person at the same size twice, a long shot, readable text, a fight and a hand-over reads
those six notes from ``GET .../shot-checks``; each fix (``set_lengths``, ``edit_shot``) clears its note; "Keep as
is" (``set_flow`` ``checksKept``) hides one and ``?kept=true`` still lists it, marked.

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

    code, created = api("POST", "/api/storyboard/projects", {"name": "e2e shot checks", "defaults": {}})
    project = ((created or {}).get("project") or {}) if isinstance(created, dict) else {}
    pid = project.get("id")
    if code != 200 or not pid:
        return "fail", f"could not make a project: HTTP {code}", {}
    base = f"/api/storyboard/projects/{pid}"
    state = {"revision": project.get("revision"), "payload": created}

    def op(name: str, args: dict[str, Any]) -> tuple[int, Any]:
        code, payload = api("POST", f"{base}/ops", {"revision": state["revision"], "op": name, "args": args})
        if code == 200:
            state["revision"], state["payload"] = payload["project"]["revision"], payload
        return code, payload

    def notes(kept: bool = False) -> list[dict[str, Any]]:
        code, body = api("GET", f"{base}/shot-checks" + ("?kept=true" if kept else ""))
        if code != 200:
            raise RuntimeError(f"shot-checks: HTTP {code} {body}")
        return body["notes"]

    try:
        code, payload = op("add_reference", {"kind": "character", "name": "Mia", "description": "a keeper"})
        if code != 200:
            return "fail", f"add_reference: HTTP {code}", {}
        mia = payload["project"]["references"]["characters"][0]["id"]
        rows = [("Close-up of Mia at the window", 4), ("A close-up of Mia, eyes wet", 4), ("The harbour at dawn", 4),
                ("Mia reads a handwritten letter", 3), ("Two knights fight on the bridge", 2.5),
                ("Tom hands the brass key to Mia", 3.5), ("A wide shot of the sea", 9)]
        shots = [{"title": f"Shot {n}", "stillPrompt": still, "motionPrompt": "", "seconds": seconds,
                  "referenceImages": [mia] if n <= 2 else []} for n, (still, seconds) in enumerate(rows, 1)]
        code, payload = op("apply_plan", {"mode": "replace", "shots": shots})
        if code != 200:
            return "fail", f"apply_plan: HTTP {code}", {}
        ids = [s["id"] for s in payload["project"]["shots"]]
        found = [(n["code"], ids.index(n["at"]) + 1) for n in notes()]
        want = [("equal-run", 1), ("same-size", 2), ("text", 4), ("fight", 5), ("hand-over", 6), ("long", 7)]
        if found != want:
            return "fail", f"notes {found}, expected {want}", {}
        by = {n["code"]: n for n in notes()}
        for code_name, name, args in (("equal-run", "set_lengths", {"seconds": by["equal-run"]["fix"]["seconds"]}),
                                      ("long", "set_lengths", {"seconds": by["long"]["fix"]["seconds"]}),
                                      ("same-size", "edit_shot", {"shotId": by["same-size"]["fix"]["shotId"],
                                                                  "stillPrompt": by["same-size"]["fix"]["stillPrompt"]})):
            code, _ = op(name, args)
            if code != 200 or code_name in {n["code"] for n in notes()}:
                return "fail", f"the {code_name} fix did not clear its note: HTTP {code}", {}
        if by["fight"]["fix"]["kind"] != "rewrite" or "No fight" not in by["fight"]["fix"]["ask"]:
            return "fail", f"the fight note asks the writer for no fight: {by['fight']['fix']}", {}
        code, _ = op("set_flow", {"checksKept": [by["text"]["key"]]})
        left = [n["code"] for n in notes()]
        marked = {n["code"]: n["kept"] for n in notes(kept=True)}
        if code != 200 or left != ["fight", "hand-over"] or marked.get("text") is not True:
            return "fail", f"Keep as is: HTTP {code}, left {left}, kept {marked}", {}
        return "pass", "", {"notes": want}
    except RuntimeError as exc:
        return "fail", str(exc), {}
    finally:
        code, _ = api("DELETE", f"{base}?revision={state['revision']}")
        if code == 409:
            _, latest = api("GET", base)
            api("DELETE", f"{base}?revision={((latest or {}).get('project') or {}).get('revision')}")
