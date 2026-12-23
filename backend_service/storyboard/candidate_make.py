"""How one candidate picture of a style, character or place is made (WP2): the prompt, the size, the model and the
reference pictures, and the real maker that calls the shared image route inside a heavy-queue slot.

A style candidate is a still of the film in that look, at the film's shape, full bleed (a border drawn into it was
copied into every picture made from it). A character is a full-length neutral reference (a tall 9:16 portrait, so the
whole standing figure fits: 3:4 cut it at the thighs) and a place an empty view (the film's shape); both are made with the picked style picture as a reference picture when the
picture model draws from reference pictures (``media_input.look_picture_limit``), and with the style's words always.
The model is the film's picture model: the project's own, else the Automatic pick for a film with a cast (a model
that keeps a look from pictures), since every candidate picked becomes a reference picture for the shots.
"""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any, Callable

from backend_service.storyboard import media
from backend_service.storyboard.models import Project, Reference, RunAnyway

LONG_SIDE = 1024  # candidates are reference pictures: big enough to read a face, quick to make
CHARACTER_SIZE = (640, 1152)  # 9:16 on the 64 grid, about the area of the 768 x 1024 it replaced
MAX_SEED = 2_147_483_647  # what the image request takes
PROMPT_MAX = 4000

# (prompt, reference paths, seed, width, height) -> (made file, info with "model", "seed")
Maker = Callable[[str, list[str], int, int, int], tuple[str, dict[str, Any]]]

STYLE_TAIL = ("One still from the film in this look, filling the whole picture to its edges. No border, no frame, "
              "no rounded corners, no film edges, no text, no logos.")
# A neutral reference: the whole figure, standing still, on a plain background, so the shots take the face, build and
# clothes from it and their own pose from their words. The framing goes first: the end of a long prompt weighs least.
CHARACTER_HEAD = "Full-length picture of one person, the whole body from head to feet in the frame, shoes visible"
CHARACTER_TAIL = ("Standing upright in a neutral pose, arms relaxed at the sides, facing the camera, space above the "
                  "head and below the feet, on a plain light grey background, even light. No border, no text, no logos.")
# B1567: a character that is not a person is pictured as what it is ("one person ... shoes visible" made a green
# velociraptor rapper a green-skinned man in trainers). Worded by its kind (``kinds.kind_of``), never "person".
BEING_TAIL = ("In a neutral pose, facing the camera, space above the head and below the feet, on a plain light grey "
              "background, even light. No border, no text, no logos.")
OBJECT_TAIL = "Centred, on a plain light grey background, even light. No border, no text, no logos."
KIND_HEADS = {
    "creature": "Full-length picture of one {word}, not a human: its whole body from head to feet in the frame",
    "robot": "Full-length picture of one {word}, a machine, not a human: its whole body from head to feet in the frame",
    "animal": "Full-length picture of one {word}, a real animal, not a human: its whole body in the frame",
    "object": "Picture of one {word}, the whole thing in the frame",
}
PLACE_TAIL = "An establishing view of this place, empty of people. No text, no logos."
FOLLOW_PICTURE = ("Made in the look of the reference picture: the same materials, light, colours and film grain, "
                  "but not its framing or border.")


def seeds(count: int, taken: set[int] | None = None) -> list[int]:
    """``count`` different seeds, none already used by this reference's candidates."""
    taken = set(taken or ())
    out: list[int] = []
    while len(out) < count:
        seed = secrets.randbelow(MAX_SEED) + 1
        if seed not in taken:
            taken.add(seed)
            out.append(seed)
    return out


def size(project: Project, kind: str) -> tuple[int, int]:
    """A tall 9:16 portrait for a character (``CHARACTER_SIZE``); the film's shape otherwise, the long side
    ``LONG_SIDE``, multiples of 64."""
    if kind == "character":
        return CHARACTER_SIZE
    w, h = max(1, project.defaults.width), max(1, project.defaults.height)
    scale = LONG_SIDE / max(w, h)
    return max(256, round(w * scale / 64) * 64), max(256, round(h * scale / 64) * 64)


def prompt_for(project: Project, ref: Reference, kind: str, words: str, with_picture: bool) -> str:
    """What the picture model is asked for: the reference's words, what kind of picture, and the style."""
    from backend_service.storyboard.style import style_words, styles_in_use

    words = " ".join(words.split()).rstrip(".")
    if kind == "style":
        return f"{words}. {STYLE_TAIL}"[:PROMPT_MAX]
    name = ref.name.strip()
    head = f"{name}: {words}" if name and not words.lower().startswith(name.lower()) else words
    parts = character_parts(ref.name, words, head) if kind == "character" else [f"{head}.", PLACE_TAIL]
    if with_picture:
        parts.append(FOLLOW_PICTURE)
    style = style_words(project, styles_in_use(project))
    if style:
        parts.append(style)
    return " ".join(parts)[:PROMPT_MAX]


def character_parts(name: str, words: str, head: str) -> list[str]:
    """The framing (first: the end of a long prompt weighs least), who, and the pose, worded by the character's kind."""
    from backend_service.storyboard.kinds import kind_of, kind_word

    kind = kind_of(name, words)
    if kind == "person":
        return [f"{CHARACTER_HEAD}. {head}.", CHARACTER_TAIL]
    framing = KIND_HEADS[kind].format(word=kind_word(name, words) or kind)
    return [f"{framing}. {head}.", OBJECT_TAIL if kind == "object" else BEING_TAIL]


def style_reference(project: Project, folder: Path, slots: int) -> list[str]:
    """The picked style picture (``media/`` path) a character or place is made with, when the model takes one and the
    file is there. The first style with a picture, as ``candidates.style_pictures`` reads it."""
    from backend_service.storyboard.candidates import style_pictures

    if slots <= 0:
        return []
    out = []
    for rel in style_pictures(project)[:slots]:
        try:
            media.inside(folder, rel)
        except media.MediaError:
            continue
        out.append(rel)
    return out


def model_id(request: Any, project: Project, asked: str | None) -> str | None:
    """The model asked for, else the film's own picture model, else Automatic's pick for a film with a cast."""
    if asked:
        return asked
    if project.defaults.imageModel:
        return project.defaults.imageModel
    try:
        from backend_service.mcp_bridge import models as bridge_models

        picked = bridge_models.film_model(request.app.state.chaosengine, "image", cast=True)
    except Exception:  # noqa: BLE001 - no advice: the usual default applies
        return None
    return str(picked["id"]) if picked else None


def variant_for(request: Any, model: str | None) -> dict[str, Any]:
    from backend_service.storyboard.generators import _variant

    return _variant(request, "image", model)


def real_maker(request: Any, project: Project, job_id: str, label: str, variant: dict[str, Any],
               folder: Path, run_anyway: RunAnyway | None = None) -> Maker:
    """The maker a job uses: one picture through ``_generate_image_locked``, in a heavy slot named after the job, so
    the job's Cancel reaches it (``HEAVY_JOBS.cancel_batch``) and one heavy job runs at a time. ``run_anyway``: the
    person's yes, sent with the pictures it names."""

    def make(prompt: str, refs: list[str], seed: int, width: int, height: int) -> tuple[str, dict[str, Any]]:
        from fastapi import HTTPException

        from backend_service.helpers.job_queue import HEAVY_JOBS
        from backend_service.helpers.provenance import provenance
        from backend_service.mcp_bridge.tools import _recommended
        from backend_service.models import ImageGenerationRequest
        from backend_service.routes.images import _generate_image_locked
        from backend_service.storyboard.generators import _readable

        settings = _recommended(variant)
        fields: dict[str, Any] = {"modelId": variant["id"], "prompt": prompt, "width": width, "height": height,
                                  "seed": seed}
        for key in ("steps", "guidance"):
            if settings.get(key) is not None:
                fields[key] = settings[key]
        if refs:
            fields["referenceImagePaths"] = [str(media.inside(folder, rel)) for rel in refs]
        if run_anyway is not None and run_anyway.covers("image", str(variant["id"]), width, height):
            fields["runAnyway"] = True
        body = ImageGenerationRequest(**fields)
        try:
            with HEAVY_JOBS.slot("image", "storyboard", label, batch=job_id), provenance(project.id, project.name):
                held = _clock()
                result = _generate_image_locked(request, body)
        except HTTPException as exc:
            raise _readable(exc) from exc
        art = result["artifacts"][0]
        if str(art.get("imagePath") or "").lower().endswith(".svg"):
            name = variant.get("name") or variant.get("id")
            raise RuntimeError(f"{name} could not run here, so no picture was made.")
        return str(art["imagePath"]), {"model": art.get("modelName") or variant.get("name"),
                                       "seed": art.get("seed", seed), "held": held, "seconds": work_seconds(art)}

    return make


def work_seconds(artifact: dict[str, Any]) -> float | None:
    """The time the picture itself took, without loading the model (``timings``: total less load): a first picture's
    clock also ran through the model load and the chat model stepping aside, which priced the next ones 2x over."""
    timings = artifact.get("timings") or {}
    total, load = timings.get("totalSeconds"), timings.get("loadSeconds") or 0.0
    if not isinstance(total, (int, float)) or not isinstance(load, (int, float)) or total <= 0:
        return None
    work = float(total) - float(load)
    return round(work, 2) if work > 0 else None


def _clock() -> float:
    import time

    return time.monotonic()
