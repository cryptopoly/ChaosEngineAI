"""The real still and clip generators a storyboard batch uses, wired to the Studio code paths.

They build requests the way the agent tools do (``mcp_bridge.tools`` model pick, the row's own steps and guidance,
the model's frame rule) and call the shared ``_generate_image_locked`` / ``_generate_video_locked`` inside
a heavy-queue slot with source ``storyboard`` and the batch id, so a Studio Cancel never touches a batch
and the batch's own Cancel reaches its running and waiting tickets. Heavy imports stay inside the calls.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from backend_service.helpers.step_presets import fast_steps
from backend_service.lipsync_takes import take_count
from backend_service.storyboard import batch_turn, media
from backend_service.storyboard.automatic import film_model_id, lip_sync_refusal
from backend_service.storyboard.ffmpeg_bin import PROTOCOLS
from backend_service.storyboard.models import Project, Shot


MAX_REFERENCE_PATHS = 4  # what the image request takes
# With reference pictures, a still copied a cast picture's standing pose and the style picture's border (run of
# 2026-12-15): the pictures are for who and what look, the words for the pose and the frame.
REFERENCE_NOTE = ("The reference pictures show only how the people and the look appear: pose them as written here, "
                  "not as in their pictures, and draw no border.")


def reference_paths(project: Project, shot: Shot, folder: Path, limit: int = MAX_REFERENCE_PATHS) -> list[str]:
    """The pictures of the references a shot uses (its effective cast included, characters first), first picture of
    each reference first, at most ``limit`` (four)."""
    from backend_service.storyboard.cast import effective_references

    characters = {r.id for r in project.references.characters}
    ids = sorted(effective_references(project, shot), key=lambda i: i not in characters)  # stable: characters first
    refs = [r for r in (project.reference(i) for i in ids) if r is not None]
    limit = min(limit, MAX_REFERENCE_PATHS)
    paths: list[str] = []
    for rank in range(max((len(r.images) for r in refs), default=0)):
        for ref in refs:
            if rank < len(ref.images) and len(paths) < limit:
                paths.append(str(media.inside(folder, ref.images[rank].path)))
    return paths


def still_references(project: Project, shot: Shot, folder: Path, variant: dict[str, Any] | None,
                     prompt: str) -> tuple[list[str], str, str, str, str]:
    """(reference paths, prompt, cast mode, cast note, style mode) for one still: the shot's effective cast goes in as
    words always and as pictures when the still model takes them (B1309), then the project's style (S15). The batch
    and its estimate (``estimate.still_refs``) read the same pictures."""
    from backend_service.storyboard import cast
    from backend_service.storyboard.style import apply_to_still, picture_slots

    slots = picture_slots(variant)
    paths, prompt, cast_mode, cast_note = cast.apply_to_still(project, shot, reference_paths(project, shot, folder, slots),
                                                              slots, prompt)
    paths, prompt, style_mode = apply_to_still(project, shot, folder, variant, paths, prompt)
    if paths and REFERENCE_NOTE not in prompt:
        prompt = f"{prompt.rstrip()} {REFERENCE_NOTE}".strip()
    return paths, prompt, cast_mode, cast_note, style_mode


def _variant(request: Any, kind: str, model: str | None) -> dict[str, Any]:
    from backend_service.mcp_bridge.tools import ToolError, _pick_variant, make_context

    try:
        return _pick_variant(make_context(request), kind, model)
    except ToolError as exc:
        raise RuntimeError(str(exc)) from exc


def _run_anyway(batch_id: str, kind: str, fields: dict[str, Any], seconds: float = 0.0) -> bool:
    """Whether the "Run anyway" the batch was started or resumed with (``BatchRequest.runAnyway``) is for this request: the
    film may have another model, size or shot length since."""
    from backend_service.storyboard.batch import BATCHES

    return any(yes.covers(kind, fields["modelId"], fields["width"], fields["height"], seconds)
               for yes in getattr(BATCHES.get(batch_id), "run_anyway", ()))


def _is_draft(batch_id: str, shot_id: str) -> bool:
    """Whether the running batch makes this shot in the draft pass (a redo keeps the pass of the take it redoes)."""
    from backend_service.storyboard.batch import BATCHES

    batch = BATCHES.get(batch_id)
    return batch is not None and batch._pass(shot_id) == "draft"


def _readable(exc: Exception) -> RuntimeError:
    detail = getattr(exc, "detail", None)  # HTTPException from the shared route code
    if isinstance(detail, dict):  # the localized envelope (i18n.localized_detail): its text, not the dict (B1464)
        detail = detail.get("message") or detail.get("localized")
    return RuntimeError(str(detail or exc))


def studio_generators(request: Any, batch_id: str, folder: Path) -> dict[str, Callable[..., Any]]:
    from backend_service.helpers.job_queue import HEAVY_JOBS
    from backend_service.progress import IMAGE_PROGRESS, VIDEO_PROGRESS

    def make_still(shot: Shot, project: Project) -> tuple[str, dict[str, Any]]:
        from fastapi import HTTPException

        from backend_service.models import ImageGenerationRequest
        from backend_service.helpers.provenance import provenance
        from backend_service.routes.images import _generate_image_locked

        prompt = shot.stillPrompt or shot.title
        if not prompt:
            raise RuntimeError("the shot has no still prompt")
        variant = _variant(request, "image", film_model_id(request, project, "image"))
        fields: dict[str, Any] = {"modelId": variant["id"], "prompt": prompt,
                                  "width": project.defaults.width, "height": project.defaults.height}
        if shot.seed is not None:
            fields["seed"] = shot.seed
        paths, prompt, cast_mode, cast_note, style_mode = still_references(project, shot, folder, variant, prompt)
        fields["prompt"] = prompt[:4000]  # the request's limit: a long shot prompt plus the cast and style words
        if paths:
            fields["referenceImagePaths"] = paths
        if _run_anyway(batch_id, "image", fields):
            fields["runAnyway"] = True
        body = ImageGenerationRequest(**fields)
        try:
            with HEAVY_JOBS.slot("image", "storyboard", batch_turn.job_label(project, shot, "still"), batch=batch_id), \
                    provenance(project.id, project.name, shot.id):
                batch_turn.slot_held()  # the step's measured time starts here, not while it waited in the queue
                result = _generate_image_locked(request, body)
        except HTTPException as exc:
            raise _readable(exc) from exc
        art = result["artifacts"][0]
        if str(art.get("imagePath") or "").lower().endswith(".svg"):
            # The image runtime fell back to its placeholder picture (the engine could not run): say so, instead of
            # the media check's later "'.svg' is not a image file".
            note = str(art.get("runtimeNote") or "").strip()
            name = variant.get("name") or variant.get("id")
            raise RuntimeError(f"{name} could not run here, so no still was made." + (f" {note}" if note else ""))
        info = {"model": art.get("modelName") or variant.get("name"), "seed": art.get("seed"),
                "steps": art.get("steps"), "stillSteps": art.get("steps"), "stillRefs": len(paths),
                "width": art.get("width"), "height": art.get("height")}
        if style_mode != "none":
            info["style"] = style_mode  # S15: the project's style went in as reference pictures or as words
        if cast_mode != "none":
            info["cast"] = cast_mode  # B1309: the shot's characters went in as pictures and words, or as words only
        if cast_note:
            info["castNote"] = cast_note.replace("/", " ").replace("\\", " ")
        return str(art["imagePath"]), {"settings": info}

    def make_clip(shot: Shot, project: Project, still: Path | None) -> tuple[str, dict[str, Any]]:
        from fastapi import HTTPException

        from backend_service.helpers.generation_limits import shot_clip_frames
        from backend_service.models import VideoGenerationRequest
        from backend_service.helpers.media_input import start_frame_support
        from backend_service.helpers.provenance import provenance
        from backend_service.routes.video import _generate_video_locked

        from backend_service.storyboard import clip_lines
        from backend_service.storyboard.style import apply_scene_sound, apply_to_motion, makes_sound

        prompt = shot.motionPrompt or shot.stillPrompt or shot.title
        if not prompt:
            raise RuntimeError("the shot has no motion prompt")
        prompt = apply_to_motion(project, shot, prompt)
        variant = _variant(request, "video", film_model_id(request, project, "video"))
        said: list[Any] = []
        if makes_sound(variant):  # D0260: the clip says the lines of the people in the picture itself
            prompt, said = clip_lines.with_lines(project, shot, prompt)
        if not said:
            prompt = apply_scene_sound(shot, variant, prompt)
        fps = project.defaults.fps
        repo = str(variant.get("repo") or "")
        # The clip must cover the whole shot and is trimmed back to it (the timeline caps a made take at the shot's
        # seconds). Rounding the frames down made every clip a few frames short: a 15 s cut came out 13.5 s (S-P)
        # and three 4 s LTX shots at 24 fps made an 11.1 s film (89 frames each, FU-210).
        frames = shot_clip_frames(repo, shot.seconds, fps)
        fields: dict[str, Any] = {"modelId": variant["id"], "prompt": prompt, "numFrames": frames, "fps": fps,
                                  "width": project.defaults.width, "height": project.defaults.height}
        takes_start, takes_end = start_frame_support(variant)
        if shot.vocalClip:  # lip sync (D-103): the clip follows the shot's vocal and starts from its still
            from backend_service.lipsync_runtime import supports

            if not supports(variant):
                raise RuntimeError(lip_sync_refusal(request, project, variant))
            if still is None or shot.endImage:
                raise RuntimeError("A lip-sync shot starts from a still and has no end frame.")
            fields["audioPath"] = str(media.inside(folder, shot.vocalClip))
            fields["audioStartSeconds"] = shot.vocalStart  # FU-373
            if shot.vocalSinging:
                fields["lipSyncSinging"] = True
            if shot.vocalTakes is not None:
                fields["lipSyncTakes"] = shot.vocalTakes
            if shot.trimOut is not None and frames / fps > shot.trimOut + 1e-6:  # FU-609: the film cuts this off
                fields["lipSyncTailSeconds"] = round(min(8.0, frames / fps - shot.trimOut), 3)
        if shot.startFrom == "text":
            pass  # text-to-video by the shot's own choice: no picture goes in, on any model
        elif takes_start:
            if still is not None:
                fields["startImagePath"] = str(still)
            if shot.endImage and takes_end:
                fields["endImagePath"] = str(media.inside(folder, shot.endImage))
            elif shot.endImage:
                raise RuntimeError(f"{variant.get('name') or 'This video model'} follows only a start image; "
                                   "remove this shot's end frame or pick an LTX-2 model or MiniMax H3.")
        elif still is not None or shot.startFrom in ("generate", "previous-shot"):
            raise RuntimeError(_no_image_input(variant))  # never a silent text-to-video for a shot that asked for an image
        if shot.seed is not None:
            fields["seed"] = shot.seed
        # Steps and guidance are left out, so the row's own run (``helpers.step_presets``). Only a draft clip asks for
        # fewer: it is a quick look, while a picture stays in the film and lip sync has its own settings.
        quick = fast_steps(variant) if _is_draft(batch_id, shot.id) and not shot.vocalClip else None
        if quick is not None:
            fields["steps"] = quick
        if _run_anyway(batch_id, "video", fields, shot.seconds):
            fields["runAnyway"] = True
        body = VideoGenerationRequest(**fields)
        try:
            with HEAVY_JOBS.slot("video", "storyboard", batch_turn.job_label(project, shot, "clip"), batch=batch_id), \
                    provenance(project.id, project.name, shot.id):
                batch_turn.slot_held()
                result = _generate_video_locked(request, body)
        except HTTPException as exc:
            raise _readable(exc) from exc
        art = result["artifact"]
        n, rate = art.get("numFrames") or frames, art.get("fps") or fps
        info = {"model": art.get("modelName") or variant.get("name"), "seed": art.get("seed"),
                "clipSteps": art.get("steps"), "frames": n, "fps": rate, "width": art.get("width"), "height": art.get("height")}
        if shot.vocalClip:  # its time covers them all (``estimate``)
            info["clipTakes"] = take_count(shot.vocalTakes, shot.vocalSinging)
        out = {"settings": info, "measuredSeconds": round(n / rate, 4) if rate else None}
        others = [{"path": str(a["videoPath"]), "seed": a.get("seed")}
                  for a in result.get("otherArtifacts") or [] if isinstance(a, dict) and a.get("videoPath")]
        if others:
            out["otherClips"] = others  # B0606: the lip-sync takes the score did not keep, as takes not in use
        if said:
            out["speech"] = clip_lines.asked(said)
        return str(art["videoPath"]), out

    def clip_image_refusal(project: Project) -> str | None:
        from backend_service.helpers.media_input import start_frame_support

        try:
            variant = _variant(request, "video", film_model_id(request, project, "video"))
        except RuntimeError:
            return None  # no model yet: the clip step fails with the readable pick error
        return None if start_frame_support(variant)[0] else _no_image_input(variant)

    def clip_vocal_refusal(project: Project) -> str | None:
        try:
            variant = _variant(request, "video", film_model_id(request, project, "video"))
        except RuntimeError:
            return None  # as above
        return lip_sync_refusal(request, project, variant)

    def unload(kind: str) -> None:
        state = request.app.state.chaosengine
        try:
            if kind == "image":
                state.image_runtime.unload()
            elif kind == "video":
                state.video_runtime.unload()
        except Exception as exc:  # noqa: BLE001 - freeing memory is best effort
            state.add_log("storyboard", "warning", f"Could not unload the {kind} model: {type(exc).__name__}")

    def stop_running(kind: str) -> bool:
        tracker = {"image": IMAGE_PROGRESS, "video": VIDEO_PROGRESS}.get(kind)
        return bool(tracker and tracker.request_cancel())

    from backend_service.storyboard.clip_lines import studio_hear
    from backend_service.storyboard.look_check import studio_look, studio_look_later

    return {"make_still": make_still, "make_clip": make_clip, "unload": unload,
            "hear_clip": studio_hear(batch_id, "Film clip: checking its spoken lines"),
            "look_clip": studio_look(request), "look_later": studio_look_later(request),
            "last_frame": last_frame, "stop_running": stop_running, "clip_image_refusal": clip_image_refusal,
            "clip_vocal_refusal": clip_vocal_refusal}


def _no_image_input(variant: dict[str, Any]) -> str:
    return (f"{variant.get('name') or variant.get('id') or 'This video model'} cannot start a clip from an image, so it "
            "would ignore this shot's still or the previous shot. Pick LTX-2.3, LTX-2.5, Wan 2.2 TI2V 5B, Kandinsky 6.0 Lite or MiniMax H3 "
            "(the models with acceptsImageInput) as the project's video model, or import a clip.")


def last_frame(clip: Path) -> Path:
    """The clip's final frame as a PNG in a new temp folder (bundled ffmpeg), for ``startFrom: previous-shot``.

    The batch removes the PNG and the folder once the clip that starts from it is made.
    """
    exe = media.ffmpeg_exe()
    if not exe:
        raise RuntimeError("the bundled ffmpeg is not available")
    out = Path(tempfile.mkdtemp(prefix="chaosengine-frame-")) / f"{clip.parent.name}-last.png"
    result = subprocess.run([exe, "-hide_banner", "-nostdin", "-loglevel", "error", "-protocol_whitelist", PROTOCOLS,
                             "-sseof", "-1", "-i", str(clip),
                             "-update", "1", "-frames:v", "1000", "-y", str(out)], capture_output=True, timeout=120)
    if result.returncode != 0 or not out.is_file():
        shutil.rmtree(out.parent, ignore_errors=True)
        raise RuntimeError("could not read the previous clip's last frame")
    return out
