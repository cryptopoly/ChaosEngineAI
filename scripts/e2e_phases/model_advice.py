"""E2E check for model advice: what the running backend tells the model pickers.

Every image and video row says what pictures it takes, in the form the screens read; a job has at most one best and
one faster pick, each a row that runs on this computer, never a territory-limited one nor one whose engine is missing
and cannot be installed from the app (M1); a row whose engine is missing says so, and the pick with it, and a picture
asked of it is refused with the reason (no model runs); a pick whose licence
limits commercial use names it; and the still-models list a film reads carries the same answer per row. The
function takes the suite module ``h`` and returns ``(status, reason, detail)``; it makes nothing.
"""

from __future__ import annotations

from typing import Any

from e2e_phases.rtx4090_pass import _call, _detail

_USES = {"image": {"none", "look", "redraw"}, "video": {"none", "start"}}


def _refused_without_its_engine(h: Any, row: dict[str, Any]) -> str | None:
    """What is wrong with the answer to a picture asked of a row whose engine is missing, or None."""
    code, body = _call(h, "POST", "/api/images/generate", {
        "modelId": row.get("id"), "prompt": "A red cube on a table", "width": 512, "height": 512, "steps": 1,
    }, timeout=60.0)
    name = str(row["engineMissing"].get("name"))
    # 503 is the memory gate, which answers first on a full computer.
    if code == 503 or (code == 409 and name in _detail(body)):
        return None
    return f"{row.get('id')} needs {name}, which is missing, but Generate answered HTTP {code}: {_detail(body)[:200]}"


def _step_presets_wrong(row: dict[str, Any]) -> bool:
    """Whether the row leaves the steps or guidance it runs unsaid, or its quality presets do not follow its own count."""
    presets = row.get("stepPresets") or {}
    counts = [presets.get(name) or 0 for name in ("fast", "balanced", "quality")]
    return not (row.get("cfgOverride") and counts[1] and counts[1] == row.get("defaultSteps") and counts == sorted(counts) and counts[0] > 0)


def advice_and_picture_inputs(h: Any) -> tuple[str, str, dict[str, Any]]:
    picks: dict[str, str] = {}
    without_engine: dict[str, dict[str, Any]] = {}
    for kind, route in (("image", "/api/images/catalog"), ("video", "/api/video/catalog"), ("music", "/api/music/catalog")):
        code, body = _call(h, "GET", route, timeout=60.0)
        if code != 200 or not isinstance(body, dict):
            return "fail", f"{route}: HTTP {code}", {}
        seen: set[tuple[str, str]] = set()
        for family in body.get("families") or []:
            for row in family.get("variants") or []:
                if kind in _USES:
                    takes = row.get("pictureInput") or {}
                    if takes.get("use") not in _USES[kind]:
                        return "fail", f"{row.get('id')} does not say what pictures it takes", {}
                    if (takes["use"] == "none") != (int(takes.get("count") or 0) == 0):
                        return "fail", f"{row.get('id')}: the picture count disagrees with the use", {}
                    if kind == "image" and int(row.get("maxReferenceImages") or 0) != int(takes["count"]):
                        return "fail", f"{row.get('id')}: the Studio's picture limit disagrees with the advice", {}
                    if kind == "video" and bool(row.get("acceptsImageInput")) != (takes["use"] == "start"):
                        return "fail", f"{row.get('id')}: the start picture flag disagrees with the advice", {}
                gap = row.get("engineMissing")
                if kind in _USES:
                    if _step_presets_wrong(row):
                        return "fail", f"{row.get('id')}: the quality presets do not follow the model's own steps and guidance", {}
                    if "engineMissing" not in row:
                        return "fail", f"{row.get('id')} does not say whether its engine is installed", {}
                    if gap and not (str(gap.get("name") or "") and str(gap.get("message") or "")):
                        return "fail", f"{row.get('id')}: the missing engine is not named", {}
                    if kind == "image" and gap and not row.get("territoryGate"):
                        without_engine.setdefault(str(gap["name"]), row)
                for pick in row.get("advice") or []:
                    if gap and not gap.get("installable"):
                        return "fail", f"{row.get('id')} is recommended, but its engine ({gap.get('name')}) cannot be installed here", {}
                    if kind in _USES and pick.get("engineMissing") != gap:
                        return "fail", f"{row.get('id')}: the pick does not say its engine is missing", {}
                    key = (str(pick.get("job")), str(pick.get("pick")))
                    if key in seen:
                        return "fail", f"two {key[1]} picks for {key[0]}", {}
                    seen.add(key)
                    fit = row.get("fit") or {}
                    # A gated row is judged as the machine would run it: the pick does not wait for a token.
                    if (fit.get("machineStatus") or fit.get("status")) not in ("fits", "tight"):
                        return "fail", f"{row.get('id')} is recommended for {key[0]} but does not run here", {}
                    if row.get("territoryGate"):
                        return "fail", f"{row.get('id')} is territory-limited and recommended", {}
                    if not str(pick.get("reason") or "").strip():
                        return "fail", f"{row.get('id')} is recommended with no reason", {}
                    commercial = (row.get("licence") or {}).get("commercial")
                    if commercial in ("no", "limited") and not pick.get("licence"):
                        return "fail", f"{row.get('id')}: the pick does not name its licence", {}
                    if key[0] == "pictures-look" and (row.get("pictureInput") or {}).get("use") != "look":
                        return "fail", f"{row.get('id')} is recommended for a character's look but takes no such pictures", {}
                    if key[0] == "clip-from-picture" and (row.get("pictureInput") or {}).get("use") != "start":
                        return "fail", f"{row.get('id')} is recommended for clips from a picture but takes none", {}
                    picks[f"{key[0]}/{key[1]}"] = str(row.get("id"))
        for job, which in seen:
            if which == "faster" and (job, "best") not in seen:
                return "fail", f"{job} has a faster pick and no best one", {}
    for row in without_engine.values():
        problem = _refused_without_its_engine(h, row)
        if problem:
            return "fail", problem, {}
    # Voice Studio: the marks rest on the app's own defaults, so every one says its evidence is thin.
    code, body = _call(h, "GET", "/api/voice/models", timeout=60.0)
    if code != 200 or not isinstance(body, dict):
        return "fail", f"/api/voice/models: HTTP {code}", {}
    voice_seen: set[str] = set()
    for row in body.get("models") or []:
        for pick in row.get("advice") or []:
            if not pick.get("thin"):
                return "fail", f"{row.get('key')} is recommended for {pick.get('job')} as if a ranking covered it", {}
            if pick.get("pick") == "best" and pick.get("job") in voice_seen:
                return "fail", f"two best picks for {pick.get('job')}", {}
            voice_seen.add(str(pick.get("job")))
            picks[f"{pick.get('job')}/{pick.get('pick')}"] = str(row.get("key"))
    # The chat model recommended to lead a film: one at most, one that uses tools and that this computer can run.
    code, body = _call(h, "GET", "/api/models/search?q=", timeout=60.0)
    if code != 200 or not isinstance(body, dict):
        return "fail", f"/api/models/search: HTTP {code}", {}
    leads = [row for family in body.get("results") or [] for row in family.get("variants") or []
             if any(pick.get("job") == "film-lead" for pick in row.get("advice") or [])]
    if len(leads) > 1:
        return "fail", "two chat models are recommended to lead a film", {}
    for row in leads:
        if "tool-use" not in (row.get("capabilities") or []):
            return "fail", f"{row.get('id')} is recommended to lead a film but is not marked as using tools", {}
        if (row.get("fit") or {}).get("status") not in {"fits", "tight"}:
            return "fail", f"{row.get('id')} is recommended to lead a film but does not fit this computer", {}
        picks["film-lead/best"] = str(row.get("id"))
    code, body = _call(h, "GET", "/api/storyboard/still-models?cast=true", timeout=60.0)
    if code != 200 or not isinstance(body, dict):
        return "fail", f"/api/storyboard/still-models: HTTP {code}", {}
    rows = {str(row.get("id")): row for row in body.get("models") or []}
    for row in rows.values():
        if (row.get("pictureInput") or {}).get("use") not in _USES["image"]:
            return "fail", f"still model {row.get('id')} does not say what pictures it takes", {}
    keeps = [model for model, row in rows.items() if row["pictureInput"]["use"] == "look"]
    if keeps and rows.get(str(body.get("fast")), {}).get("pictureInput", {}).get("use") != "look":
        return "fail", "a model that keeps a character's look is installed, but Automatic for a film with a cast picks another", {}
    return "pass", "", {"picks": picks, "stillModelsThatKeepALook": len(keeps), "enginesMissing": sorted(without_engine)}
