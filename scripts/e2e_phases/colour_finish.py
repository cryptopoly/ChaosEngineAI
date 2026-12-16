"""Phase 16 check: colour matching and the film's finish (B1490). No model runs.

Runs after phase 16's export of three generated clips of different hues (made with colour matching at its default
strength and fine grain, so that export already went through the per-shot LUT and the grain). Here: the overview
matches shots 2 and 3 to shot 1, a shot's "after" frame moves toward shot 1's colour, and a shot set to not match
has no reference.
"""

from __future__ import annotations

import io
import urllib.parse
from typing import Any, Callable


def _lab_mean(raw: bytes) -> Any:
    import numpy as np
    from PIL import Image

    from backend_service.storyboard.colour import srgb_to_lab

    with Image.open(io.BytesIO(raw)) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.float64).reshape(-1, 3) / 255.0
    return srgb_to_lab(rgb).mean(axis=0)


def check(h: Any, call: Callable[..., tuple[int, Any]], op: Callable[[str, dict[str, Any]], Any],
          state: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    project_id = state["id"]
    code, overview = call("GET", f"/projects/{project_id}/colour")
    if code != 200:
        return "fail", f"colour overview: HTTP {code} {str(overview)[:160]}", {}
    shots = overview["shots"]
    first = shots[0]["id"]
    if len(shots) != 3 or shots[0]["reference"] is not None or {s["reference"] for s in shots[1:]} != {first}:
        return "fail", f"unexpected references {shots}", {}

    def frame(shot_id: str, which: str) -> bytes:
        query = urllib.parse.urlencode({"shot": shot_id, "which": which})
        code, raw = h._voice_http("GET", f"/api/storyboard/projects/{project_id}/colour/frame?{query}", timeout=120.0)
        if code != 200 or not raw.startswith(b"\xff\xd8"):
            raise RuntimeError(f"{which} frame of {shot_id}: HTTP {code} {raw[:120]!r}")
        return raw

    target = shots[1]["id"]
    ref = _lab_mean(frame(first, "before"))
    before = _lab_mean(frame(target, "before"))
    after = _lab_mean(frame(target, "after"))
    gap_before = float(abs(ref[1:] - before[1:]).sum())  # a and b: the hue difference
    gap_after = float(abs(ref[1:] - after[1:]).sum())
    if not gap_after < gap_before:
        return "fail", f"the after frame did not move toward shot 1: {gap_before:.2f} -> {gap_after:.2f}", {}
    op("edit_project", {"export": {"colour": {"shotsOff": [target]}}})
    code, overview = call("GET", f"/projects/{project_id}/colour")
    if code != 200 or next(s for s in overview["shots"] if s["id"] == target)["reference"] is not None:
        return "fail", f"a shot set to not match still has a reference: {overview}", {}
    op("edit_project", {"export": {"colour": {"shotsOff": []}}})
    return "pass", "", {"abGapBefore": round(gap_before, 2), "abGapAfter": round(gap_after, 2)}
