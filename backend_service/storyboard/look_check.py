"""The picture check of a finished clip (D0234, B1476): the loaded chat model, when it sees pictures, looks at eight
frames of every new clip and says whether it can go in the film.

The frames are taken evenly through the clip with the bundled ffmpeg, 640 px wide, and sent with the shot's words and a
short list of the faults a clip model makes (a look that changes halfway, a body that melts, a jump, a frozen picture,
a cut to another place, a flash frame). The answer is JSON; the take records it as ``ClipLook``. Tested with Qwen4 on
one good and six spoiled clips: the right verdict 14 times in 14, about 2.5 s each, but it sometimes names a fault that
is not there, so the check only advises: a label on the shot, and one remake by the app in the lead's Keep going run
(``keep_going.look_remake``). It never deletes, never loops and never blocks: no chat model, one that cannot see
pictures, a model busy with a plan, no ffmpeg, an unreadable clip or reply, or any error leaves the take unchecked.

A batch that also makes a still can unload the chat model for it (``helpers.chat_room``), and the model comes back only
once the batch has ended, so its clips found no model to look at them. Those clips are checked after the batch, once
the model is loaded again (``check_later``), on a thread of their own that nothing waits for.
"""

from __future__ import annotations

import base64
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from backend_service.storyboard import media
from backend_service.storyboard.ffmpeg_bin import PROTOCOLS
from backend_service.storyboard.models import ClipLook, Project, Shot

FRAMES = 8
FRAME_WIDTH = 640
MAX_TOKENS = 400
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "usable": {"type": "boolean"},
        "score": {"type": "integer", "minimum": 0, "maximum": 10},
        "fault": {"type": "string"},
    },
    "required": ["usable", "score", "fault"],
}
SYSTEM = ("You check the clips of a film for faults a video model makes. You see frames, in order, from one clip. "
          "Answer only with the JSON asked for.")

LATER_WAIT_SECONDS = 30 * 60.0  # how long the clips of a batch wait for the chat model to come back and be free
LATER_POLL_SECONDS = 1.0

Look = Callable[[Shot, Project, Path], "ClipLook | None"]


def prompt_for(shot: Shot, frames: int) -> str:
    words = " ".join(part.strip() for part in (shot.stillPrompt, shot.motionPrompt) if part and part.strip())
    return (f"These {frames} pictures are frames 1 to {frames}, in order and evenly spaced, of one clip of a film. "
            f"The shot should show: {words or shot.title or 'a scene'}\n"
            "Can this clip go in the film? It cannot when a person or a thing changes its look or colour partway, a "
            "body or face melts or bends out of shape, the picture jumps back and forth or freezes, it cuts to "
            "another place, or one frame flashes dark or bright. Name only a fault you can see in these frames, with "
            "its frame numbers; do not guess at what frames cannot show (sound, motion between frames). "
            'Answer as {"usable": true or false, "score": 0 to 10, "fault": "the main fault in a few words, '
            'empty when usable"}.')


def frames_of(clip: Path, count: int = FRAMES, width: int = FRAME_WIDTH) -> list[str]:
    """``count`` frames evenly through the clip as base64 JPEG, ``width`` px wide; fewer (or none) when ffmpeg is
    missing or a frame cannot be read."""
    exe = media.ffmpeg_exe()
    seconds = media.probe_seconds(clip) if exe else None
    if not exe or not seconds or seconds <= 0:
        return []
    out: list[str] = []
    for index in range(count):
        at = (index + 0.5) * seconds / count
        try:
            result = subprocess.run([exe, "-hide_banner", "-nostdin", "-loglevel", "error", "-protocol_whitelist",
                                     PROTOCOLS, "-ss", f"{at:.3f}", "-i", str(clip), "-frames:v", "1",
                                     "-vf", f"scale={width}:-2", "-q:v", "4", "-f", "image2pipe", "-vcodec", "mjpeg",
                                     "-"], capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode == 0 and result.stdout:
            out.append(base64.b64encode(result.stdout).decode("ascii"))
    return out


def verdict(reply: dict[str, Any], model: str, frames: int) -> ClipLook | None:
    """The take's record from the model's JSON, or None when the reply says nothing usable."""
    usable = reply.get("usable")
    if not isinstance(usable, bool):
        return None
    score = reply.get("score")
    score = max(0, min(10, int(score))) if isinstance(score, (int, float)) and not isinstance(score, bool) else None
    fault = "" if usable else " ".join(str(reply.get("fault") or "").split())[:300]
    return ClipLook(ok=usable, score=score, fault=fault, model=model[:200], frames=frames)


def check(state: Any, project: Project, shot: Shot, clip: Path,
          frames: Callable[[Path], list[str]] = frames_of) -> ClipLook | None:
    """The look of one finished clip, or None when it could not be checked here (never raises)."""
    from backend_service.storyboard import planner

    try:
        model = planner.chat_model(state)
        if model is None or not model["vision"]:
            return None  # D0234: off when the chat model cannot see pictures
        if getattr(state, "active_requests", 0):
            return None  # a chat reply is being written: the clip stays unchecked rather than queue behind it
        pictures = frames(clip)  # before the model is held: ffmpeg never keeps the plan writer waiting
        if len(pictures) < 2:
            return None
        if not planner._BUSY.acquire(blocking=False):
            return None  # the model is writing a plan: this clip stays unchecked rather than wait
        try:
            result = state.runtime.generate(prompt=prompt_for(shot, len(pictures)), history=[], system_prompt=SYSTEM,
                                            max_tokens=MAX_TOKENS, temperature=0.2, images=pictures, json_schema=SCHEMA)
        finally:
            planner._BUSY.release()
        look = verdict(planner.parse_reply(result.text), str(model["name"] or ""), len(pictures))
        if look is not None:
            state.add_log("storyboard", "info" if look.ok else "warning",
                          f"Picture check of {project.name}, shot {shot.title or shot.id}: "
                          + ("looks fine" if look.ok else f"looks wrong ({look.fault or 'no reason given'})"))
        return look
    except Exception:  # noqa: BLE001 - a check that cannot run leaves the clip unchecked; the film goes on
        return None


def studio_look(request: Any) -> Look:
    """The check wired to the app's loaded chat model, for a batch (``Batch.look``)."""

    def look(shot: Shot, project: Project, clip: Path) -> ClipLook | None:
        state = getattr(getattr(getattr(request, "app", None), "state", None), "chaosengine", None)
        return check(state, project, shot, clip) if state is not None else None

    return look


def check_later(state: Any, store: Any, project_id: str, pending: list[tuple[str, str]], *,
                check_one: Callable[[Any, Project, Shot, Path], "ClipLook | None"] = check,
                wait_seconds: float = LATER_WAIT_SECONDS, poll_seconds: float = LATER_POLL_SECONDS) -> int:
    """Check the clips of ``pending`` ((shot id, take id) of a batch's takes with no ``look``) once the chat model
    that stepped aside for a render is back and no reply or plan is being written; how many takes got a record.
    A take discarded, remade or already checked meanwhile is left alone; a model that does not come back within
    ``wait_seconds``, or any failure, leaves the clips unchecked (never raises)."""
    from backend_service.helpers import chat_room
    from backend_service.storyboard import planner

    deadline = time.monotonic() + wait_seconds
    try:
        while chat_room.away(state) or getattr(state, "active_requests", 0) or planner._BUSY.locked():
            if time.monotonic() >= deadline:
                return 0
            time.sleep(poll_seconds)
    except Exception:  # noqa: BLE001
        return 0
    recorded = 0
    for shot_id, take_id in pending:
        try:
            project = store.load(project_id)
            shot = project.shot(shot_id)
            take = shot.take(take_id) if shot is not None else None
            if take is None or not take.clip or take.look is not None:
                continue
            clip = take.clip
            look = check_one(state, project, shot, media.inside(store.folder(project_id), clip))
            if look is None:
                continue

            def change(p: Project, _folder: Path, look: ClipLook = look, clip: str = clip) -> None:
                found = p.shot(shot_id)
                target = found.take(take_id) if found is not None else None
                if target is not None and target.clip == clip and target.look is None:
                    target.look = look

            store.mutate(project_id, None, change, "look check", reversible=False)
            recorded += 1
        except Exception:  # noqa: BLE001 - a check that cannot run leaves the clip unchecked
            continue
    return recorded


def studio_look_later(request: Any) -> Callable[[Any, str, list[tuple[str, str]]], None]:
    """For a batch that ended with unchecked clips (``Batch.look_later``): when the chat model is away for a render
    and will be loaded again, check them then. Otherwise (no model, one that is not coming back) they stay unchecked."""

    def later(store: Any, project_id: str, pending: list[tuple[str, str]]) -> None:
        from backend_service.helpers import chat_room

        state = getattr(getattr(getattr(request, "app", None), "state", None), "chaosengine", None)
        if state is None or not pending or not chat_room.away(state):
            return
        threading.Thread(target=check_later, args=(state, store, project_id, list(pending)),
                         name="storyboard-look-later", daemon=True).start()

    return later
