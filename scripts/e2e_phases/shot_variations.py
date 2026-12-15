"""Phase 10 check "Storyboard: shot variations": more pictures and more clips of a shot, as takes to pick from.

No model runs: every request here is either refused before a batch exists, or only priced. Through the backend's
API, on a throw-away project with two shots (the first holds two imported pictures, the second none):

- a count of 3 is refused (400, "1, 2 or 4"); a count on a batch that is not a variation is refused;
- more clips on the shot with no picture is refused with the plain sentence that names the shot;
- a take id that is not the shot's is refused;
- the estimate for 4 is four times the estimate for 1 (steps always; seconds when a model is installed, else the
  missing model is named; disk for pictures, which the project has), and it carries ``count`` and ``refusal``;
- ``remove_takes`` refuses the take in use, removes the other one, and Undo brings it back in its place.

Should a request that must be refused start a batch instead, the check cancels it and fails. The project is deleted.

Called from ``phase_10`` in ``scripts/e2e_test_suite.py`` as ``check(call, tmp)``, where ``call(method, path,
payload)`` talks to ``/api/storyboard`` and ``tmp`` is a folder the backend can read. ``tests/test_e2e_shot_variations.py``
runs it against an in-process app.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

NO_PICTURE = "has no picture yet"
COUNTS = "1, 2 or 4"


def check(call: Callable[..., tuple[int, Any]], tmp: Path) -> tuple[str, str, dict[str, Any]]:
    from e2e_phases.phase_20 import png

    code, body = call("POST", "/projects", {"name": "E2E shot variations"})
    if code != 200:
        return "fail", f"create: HTTP {code} {str(body)[:160]}", {}
    pid = body["project"]["id"]
    state = {"rev": body["project"]["revision"]}

    def op(name: str, args: dict[str, Any], want: int = 200) -> Any:
        code, out = call("POST", f"/projects/{pid}/ops", {"revision": state["rev"], "op": name, "args": args})
        if code != want:
            raise RuntimeError(f"{name}: HTTP {code}, wanted {want}: {str(out)[:200]}")
        if code == 200:
            state["rev"] = out["project"]["revision"]
        return out

    def refused(payload: dict[str, Any], words: str) -> str | None:
        """None when ``POST .../batches`` answers 400 with ``words``; else what went wrong (a started batch is cancelled)."""
        code, out = call("POST", f"/projects/{pid}/batches", {"revision": state["rev"], **payload})
        if code == 200 and isinstance(out, dict) and out.get("batchId"):
            call("POST", f"/projects/{pid}/batches/{out['batchId']}/cancel")
            return f"{payload} started a batch instead of being refused"
        detail = str(out.get("detail") if isinstance(out, dict) else out)
        if code != 400 or words not in detail:
            return f"{payload}: HTTP {code} {detail[:200]!r}, wanted 400 with {words!r}"
        return None

    try:
        for index in range(2):
            out = op("add_shot", {"title": f"shot {index + 1}", "stillPrompt": "a lighthouse", "seconds": 3})
        first, second = (s["id"] for s in out["project"]["shots"])
        for name, colour in (("a.png", (200, 30, 30)), ("b.png", (30, 30, 200))):
            path = Path(tmp) / f"variations-{name}"
            path.write_bytes(png(32, 32, [colour]))
            out = op("import_take", {"shotId": first, "still": str(path)})
        takes = [t["id"] for t in out["project"]["shots"][0]["takes"]]
        in_use = out["project"]["shots"][0]["activeTake"]
        if len(takes) != 2 or in_use != takes[1]:
            return "fail", f"the two imported takes read {takes}, in use {in_use}", {}

        for payload, words in (
            ({"what": "more-clips", "shotIds": [first], "count": 3}, COUNTS),
            ({"what": "more-stills", "shotIds": [first], "count": 8}, COUNTS),
            ({"what": "still", "shotIds": [first], "count": 2}, "more-stills or more-clips"),
            ({"what": "more-clips", "shotIds": [second], "count": 2}, f"Shot 2 {NO_PICTURE}"),
            ({"what": "more-clips", "shotIds": [first], "takeId": "t_00000000"}, "Shot 1 has no take"),
            ({"what": "more-clips", "shotIds": [first, second], "takeId": takes[0]}, "one shot"),
        ):
            problem = refused(payload, words)
            if problem:
                return "fail", problem, {}

        detail: dict[str, Any] = {}
        for what, kind in (("more-clips", "clips"), ("more-stills", "stills")):
            got = []
            for count in (1, 4):
                code, est = call("POST", f"/projects/{pid}/estimate", {"what": what, "shotIds": [first], "count": count})
                if code != 200 or not isinstance(est, dict):
                    return "fail", f"estimate {what} x{count}: HTTP {code} {str(est)[:160]}", {}
                got.append(est)
            one, four = got
            if (one[kind], four[kind], four.get("count")) != (1, 4, 4) or four.get("refusal") is not None:
                return "fail", f"{what}: steps {one[kind]} and {four[kind]}, count {four.get('count')}, refusal {four.get('refusal')!r}", {}
            if one["seconds"] is None:
                if not four["missing"]:
                    return "fail", f"{what}: no time and no model named as missing", {}
            elif four["seconds"] is None or abs(four["seconds"] - 4 * one["seconds"]) > max(0.25, 0.02 * four["seconds"]):
                return "fail", f"{what}: {one['seconds']} s for 1 but {four['seconds']} s for 4", {}
            if one["diskMb"] is not None and abs((four["diskMb"] or 0) - 4 * one["diskMb"]) > 0.03:
                return "fail", f"{what}: disk {one['diskMb']} MB for 1 but {four['diskMb']} MB for 4", {}
            detail[what] = {"seconds": [one["seconds"], four["seconds"]], "missing": four["missing"]}
        code, est = call("POST", f"/projects/{pid}/estimate", {"what": "more-clips", "shotIds": [second], "count": 2})
        if code != 200 or est.get("clips") != 0 or NO_PICTURE not in str(est.get("refusal")):
            return "fail", f"the estimate for a shot with no picture: HTTP {code} {str(est)[:200]}", {}
        code, est = call("POST", f"/projects/{pid}/estimate", {"what": "more-clips", "shotIds": [first], "count": 3})
        if code != 400:
            return "fail", f"an estimate for 3 answered HTTP {code}, wanted 400", {}

        out = op("remove_takes", {"shotId": first, "takeIds": [in_use]}, want=400)
        if "film uses that take" not in str(out.get("detail")):
            return "fail", f"discarding the take in use: {str(out)[:200]}", {}
        out = op("remove_takes", {"shotId": first, "takeIds": [takes[0]]})
        left = [t["id"] for t in out["project"]["shots"][0]["takes"]]
        if left != [takes[1]] or out["project"]["shots"][0]["activeTake"] != in_use:
            return "fail", f"after the discard the takes read {left}", {}
        code, out = call("POST", f"/projects/{pid}/undo", {"revision": state["rev"]})
        back = [t["id"] for t in out["project"]["shots"][0]["takes"]] if code == 200 else None
        if back != takes:
            return "fail", f"Undo of the discard: HTTP {code}, takes {back}, wanted {takes}", {}
        state["rev"] = out["project"]["revision"]
        if out["project"]["batches"]:
            return "fail", "a refused request left a batch on the project", {}
        return "pass", "", detail
    finally:
        code, body = call("GET", f"/projects/{pid}")
        if code == 200:
            call("DELETE", f"/projects/{pid}?revision={body['project']['revision']}")
