"""Step-flow ops (schema 4): pick or clear a style or character candidate, where the owner is in the steps, each
shot's clip size, and the Shots step's edits that had no op (extend a shot, set who is in it, set every length at
once for "Spread N s over the shots").

Split out of ``ops`` to keep that module small; ``ops`` imports this module at its end and registers these ops in
``OPS``. Every op is one Undo, except ``set_flow`` (where the owner is, and what they skipped), which is not part of
the undo history: ``flow`` is not a diffed key. Making candidates is not an op: it is a request
(``candidates.py``) whose pictures are added without an undo entry, like a batch's takes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from backend_service.storyboard.models import (
    MAX_CHECKS_KEPT,
    MAX_SHOTS,
    CheckKey,
    FlowStep,
    Id,
    Line,
    Project,
    Prompt,
    RefImage,
    Reference,
    Shot,
    MAX_REF_IMAGES,
    new_id,
)
from backend_service.storyboard.ops import OpError, _Args, _shot


class PickCandidate(_Args):
    """Use this candidate as the reference's picture (it goes first in ``images``); ``candidateId`` None un-picks."""

    refId: Id
    candidateId: Id | None = None


class DiscardCandidates(_Args):
    """Take candidates out ("Clear the others"). ``candidateIds`` None: every candidate but the picked one."""

    refId: Id
    candidateIds: list[Id] | None = Field(None, max_length=100)


class SetFlow(_Args):
    step: FlowStep | None = None
    styleSkipped: bool | None = None
    castSkipped: bool | None = None
    checksKept: list[CheckKey] | None = Field(None, max_length=MAX_CHECKS_KEPT)  # shot list checks kept as they are

    @model_validator(mode="after")
    def _something(self) -> "SetFlow":
        if not self.model_fields_set:
            raise ValueError("Give step, styleSkipped, castSkipped or checksKept.")
        return self


class SetClipSize(_Args):
    """The size each shot's clip is made at; ``shotIds`` None: every shot."""

    size: Literal["draft", "full"]
    shotIds: list[Id] | None = Field(None, max_length=MAX_SHOTS)


class ExtendShot(_Args):
    """A new shot right after ``shotId`` that starts from its last frame (``startFrom: previous-shot``), with the same
    cast and clip size. ``seconds`` None: the same length as the shot it extends."""

    shotId: Id
    seconds: float | None = Field(None, ge=0.5, le=60)
    title: Line | None = None
    motionPrompt: Prompt | None = None


class SetShotCast(_Args):
    """Who is in a shot: the characters ticked. Places and styles the shot ticks are kept; an in-every-shot character
    left off the list is left out of this shot (``castOut``)."""

    shotId: Id
    characters: list[Id] = Field(max_length=50)


class SetLengths(_Args):
    """Many shots' lengths in one step (the Shots step's "Spread N s over the shots"), one Undo."""

    seconds: dict[Id, float] = Field(min_length=1, max_length=MAX_SHOTS)

    @model_validator(mode="after")
    def _bounds(self) -> "SetLengths":
        for value in self.seconds.values():
            if not 0.5 <= value <= 60:
                raise ValueError("A shot is 0.5 to 60 s long.")
        return self


def _ref(p: Project, ref_id: str) -> Reference:
    ref = p.reference(ref_id)
    if ref is None:
        raise OpError(f"Unknown reference '{ref_id}'.")
    return ref


def _is_style(p: Project, ref: Reference) -> bool:
    return any(r.id == ref.id for r in p.references.styles)


def pick_candidate(p: Project, folder: Path, a: PickCandidate) -> None:
    from backend_service.storyboard.ref_ops import read_palette

    ref = _ref(p, a.refId)
    new = ref.candidate(a.candidateId) if a.candidateId else None
    if a.candidateId and new is None:
        raise OpError(f"This reference has no candidate '{a.candidateId}'.")
    old = ref.candidate(ref.picked)
    images = [img for img in ref.images if old is None or img.path != old.path]
    if new is not None:
        images = [RefImage(path=new.path, hash=new.hash)] + [img for img in images if img.path != new.path]
    ref.images = images[:MAX_REF_IMAGES]
    ref.picked = new.id if new is not None else None
    if _is_style(p, ref):
        ref.palette = read_palette(folder, ref)
    owned = {c.id for c in ref.candidates}  # the owner's own pick: the writer's mark on this reference goes
    if any(i in owned for i in p.flow.writerPicks):
        p.flow.writerPicks = [i for i in p.flow.writerPicks if i not in owned]


def writer_pick(p: Project, folder: Path, ref_id: str, candidate_id: str) -> None:
    """"Do the rest for me" picks this candidate (the first one) and marks it "Writer's pick" (``flow.writerPicks``)."""
    pick_candidate(p, folder, PickCandidate(refId=ref_id, candidateId=candidate_id))
    p.flow.writerPicks = [*p.flow.writerPicks, candidate_id][-2000:]


def discard_candidates(p: Project, folder: Path, a: DiscardCandidates) -> None:
    """The files stay in the project folder, so Undo brings the candidates back whole."""
    ref = _ref(p, a.refId)
    if a.candidateIds is None:
        drop = {c.id for c in ref.candidates if c.id != ref.picked}
    else:
        unknown = [i for i in a.candidateIds if ref.candidate(i) is None]
        if unknown:
            raise OpError(f"This reference has no candidate '{unknown[0]}'.")
        if ref.picked in a.candidateIds:
            raise OpError("That picture is the one in use. Pick another first, then clear this one.")
        drop = set(a.candidateIds)
    ref.candidates = [c for c in ref.candidates if c.id not in drop]


def set_flow(p: Project, folder: Path, a: SetFlow) -> None:
    for name in a.model_fields_set:
        value = getattr(a, name)
        if name != "step" and value is None:
            continue
        setattr(p.flow, name, value)


def set_clip_size(p: Project, folder: Path, a: SetClipSize) -> None:
    ids = [s.id for s in p.shots] if a.shotIds is None else a.shotIds
    for shot_id in ids:
        _shot(p, shot_id).clipSize = a.size


def extend_shot(p: Project, folder: Path, a: ExtendShot) -> None:
    source = _shot(p, a.shotId)
    shot = Shot(id=new_id("s"), startFrom="previous-shot", seconds=a.seconds or source.seconds,
                title=a.title if a.title is not None else (f"{source.title} (more)"[:200] if source.title.strip() else ""),
                motionPrompt=a.motionPrompt if a.motionPrompt is not None else "",
                referenceImages=list(source.referenceImages), castOut=list(source.castOut),
                nativeSoundDb=source.nativeSoundDb, clipSize=source.clipSize)
    p.shots.insert(p.shots.index(source) + 1, shot)


def set_shot_cast(p: Project, folder: Path, a: SetShotCast) -> None:
    shot = _shot(p, a.shotId)
    characters = {r.id: r for r in p.references.characters}
    wrong = [i for i in a.characters if i not in characters]
    if wrong:
        raise OpError(f"'{wrong[0]}' is not a character of this project.")
    wanted = list(dict.fromkeys(a.characters))
    others = [i for i in shot.referenceImages if i not in characters]
    ticked = [i for i in wanted if not characters[i].inEveryShot]
    if len(others) + len(ticked) > 8:
        raise OpError("A shot uses up to 8 references.")
    shot.referenceImages = others + ticked
    shot.castOut = [r.id for r in p.references.characters if r.inEveryShot and r.id not in wanted]


def set_lengths(p: Project, folder: Path, a: SetLengths) -> None:
    for shot_id in a.seconds:
        _shot(p, shot_id)
    from backend_service.storyboard.plan_ops import set_seconds

    for shot_id, value in a.seconds.items():
        set_seconds(_shot(p, shot_id), round(float(value), 2))


FLOW_OPS = {
    "pick_candidate": (PickCandidate, pick_candidate, True),
    "discard_candidates": (DiscardCandidates, discard_candidates, True),
    "set_flow": (SetFlow, set_flow, False),
    "set_clip_size": (SetClipSize, set_clip_size, True),
    "extend_shot": (ExtendShot, extend_shot, True),
    "set_shot_cast": (SetShotCast, set_shot_cast, True),
    "set_lengths": (SetLengths, set_lengths, True),
}
