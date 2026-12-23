"""The colour finish shown before it is exported (B1490): which shots are matched to which, and one frame of a shot
as it is and as the export will show it (its match, the look and the grain), made by ffmpeg with the same LUT the
render applies. Frames are small JPEGs under the project's ``cache/colour/``, named by what changes them.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from pathlib import Path
from typing import Any

from backend_service.storyboard import colour, ffmpeg_bin
from backend_service.storyboard.media import make_dir, writing
from backend_service.storyboard.models import Project
from backend_service.storyboard.render_plan import RenderPlan, ShotInput

FRAME_WIDTH = 480


class PreviewError(ValueError):
    """The shot is not in the film or its frame could not be read; the message is for the user."""


def overview(project: Project) -> dict[str, Any]:
    """Each film shot's scene (1-based) and reference shot (None: not matched), in film order."""
    from backend_service.storyboard.timeline import compute_timeline

    ids = [span.id for span in compute_timeline(project, ready_only=True).shots]
    refs = colour.references(project, ids)
    rows = []
    for number, group in enumerate(colour.scenes(project, ids), start=1):
        for shot_id in group:
            rows.append({"id": shot_id, "scene": number, "sceneFirst": shot_id == group[0], "reference": refs[shot_id],
                         "off": shot_id in project.export.colour.shotsOff,
                         "chosen": project.export.colour.shotRefs.get(shot_id)})
    return {"shots": rows, "scenes": len(colour.scenes(project, ids))}


def _plan(project: Project, folder: Path) -> RenderPlan:
    from backend_service.storyboard.timeline import build_render_plan

    data = build_render_plan(project, preview=False, folder=folder)
    data.pop("sidecar_srt", None)
    data["captions_srt"] = data["captions_style"] = None
    out_dir = make_dir(folder, "cache/colour")
    data["out_path"] = str(out_dir / "unused.mp4")  # nothing is rendered; the plan only resolves the shots
    return RenderPlan.from_dict(data)


def frame(project: Project, folder: Path, shot_id: str, which: str) -> Path:
    """A JPEG of the middle of ``shot_id``'s clip: ``before`` as it is, ``after`` with its colour finish."""
    if which not in ("before", "after"):
        raise PreviewError("which is before or after")
    try:
        plan = _plan(project, folder)
    except ValueError as exc:
        raise PreviewError(str(exc)) from exc
    shot: ShotInput | None = next((s for s in plan.shots if s.id == shot_id), None)
    if shot is None:
        raise PreviewError("This shot is not in the film yet.")
    at = 0.0 if shot.still else (shot.trim_in + (shot.trim_out if shot.trim_out is not None else shot.trim_in + 1)) / 2
    exe = ffmpeg_bin.ffmpeg_exe()
    filters = ffmpeg_bin.ffmpeg_filters()
    part = colour.shot_key_part(shot, plan) if which == "after" and "lut3d" in filters else []
    grain = plan.colour.grain if which == "after" and plan.colour and "noise" in filters else 0
    key = hashlib.sha256(json.dumps([colour.COLOUR_VERSION, shot.hash, round(at, 3), part, grain, FRAME_WIDTH])
                         .encode()).hexdigest()[:32]
    out_dir = folder / "cache" / "colour"
    out = out_dir / f"{key}.jpg"
    if out.is_file():
        return out
    make_dir(folder, "cache/colour")
    chain = [f"scale={FRAME_WIDTH}:-2:flags=lanczos"]
    mine = uuid.uuid4().hex[:12]  # two requests for one frame at once (a page's effect runs twice) write their own files
    lut = out_dir / f"{key}.{mine}.cube"
    if part:
        finisher = colour.Finisher(plan, make_dir(folder, "cache/render"), exe, folder)
        with writing(folder):
            cube = colour.cube_text(finisher.move_for(shot), plan.colour.look)  # type: ignore[union-attr]
            make_dir(folder, "cache/colour")  # the clips' colours took a while: is the project still there?
            lut.write_text(cube, encoding="utf-8")
        chain.insert(0, f"lut3d=file={lut.name}:interp=tetrahedral")
    if grain:
        chain.append(colour.grain_filter(grain).replace(":c0f=t", ""))  # one frame: still grain
    tmp = out.with_name(f"{key}.{mine}.part.jpg")
    pre = [] if shot.still else ["-ss", f"{at:.3f}"]
    result = subprocess.run([exe, "-v", "error", "-nostdin", "-y", "-protocol_whitelist", ffmpeg_bin.PROTOCOLS, *pre,
                             "-i", shot.video, "-frames:v", "1", "-vf", ",".join(chain), "-q:v", "3", tmp.name],
                            cwd=str(out_dir), capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    try:
        if result.returncode != 0 or not tmp.is_file():
            raise PreviewError("Could not read a frame of this shot.")
        try:
            tmp.replace(out)
        except OSError:
            if not out.is_file():  # not the other request's finished frame (Windows refuses to replace a served file)
                raise
    finally:
        tmp.unlink(missing_ok=True)
        lut.unlink(missing_ok=True)
    return out
