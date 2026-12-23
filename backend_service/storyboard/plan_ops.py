"""Plan and brand ops (S8, S15): the brief, a planned set of shots in one step, a batch of changes from the
direction chat, the chat log itself, and how shots use the film's style (``set_brand``; the logo and caption
look of the old brand kit are no longer set, and a project that has them keeps them unused).

Split out of ``ops`` to keep that module small; ``ops`` imports this module at its end and registers these
ops in ``OPS``. Every change a person can undo is one op, so a whole proposed plan, or every change the
direction chat proposed, goes in and comes out with one Undo. The chat log is kept with the project but is
not part of the undo history (``planChat`` is not a diffed key), so an Undo never deletes what was said.
"""

from __future__ import annotations

import secrets
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from backend_service.storyboard.models import (
    SONG_SHOT_NATIVE_SOUND_DB,
    MAX_PLAN_CHAT,
    MAX_SHOTS,
    Brand,
    Id,
    Line,
    PlanMessage,
    Project,
    Proposal,
    Prompt,
    Shot,
    new_id,
)
from backend_service.storyboard.ops import OpError, _Args, _shot

MAX_PLANNED_SHOTS = 12


class SetPlan(_Args):
    brief: Prompt | None = None
    filmSeconds: float | None = Field(None, ge=5, le=600)
    clearFilmSeconds: bool = False
    template: Literal["auto", "none", "trailer", "dialogue", "music-video"] | None = None  # B1492


class PlannedShot(_Args):
    title: Line = ""
    stillPrompt: Prompt = ""
    motionPrompt: Prompt = ""
    seconds: float = Field(4.0, ge=0.5, le=60)
    referenceImages: list[Id] = Field(default_factory=list, max_length=8)
    castOut: list[Id] = Field(default_factory=list, max_length=50)  # inEveryShot characters left out (B1309)
    trimOut: float | None = Field(None, ge=0, le=3600)  # a cut plan ends the clip on the music (S-M1)
    lines: list[dict[str, Any]] = Field(default_factory=list, max_length=6)  # {speaker, text} (B1489, voice_ops)


class ApplyPlan(_Args):
    """``replace``: the planned shots take the place of every shot (they stay in Undo); ``append``: they go
    after the shots already there. Up to ``MAX_SHOTS``: a cut plan from a song (S-M1) has one shot per cut."""

    mode: Literal["replace", "append"] = "append"
    shots: list[PlannedShot] = Field(min_length=1, max_length=MAX_SHOTS)


class ShotChange(_Args):
    shotId: Id
    title: Line | None = None
    stillPrompt: Prompt | None = None
    motionPrompt: Prompt | None = None
    seconds: float | None = Field(None, ge=0.5, le=60)
    referenceImages: list[Id] | None = Field(None, max_length=8)  # the shot's cast, as the planner named it (B1309)
    castOut: list[Id] | None = Field(None, max_length=50)


class AddedShot(PlannedShot):
    after: Id | None = None  # the shot it follows; None puts it first


class PlanChanges(_Args):
    edits: list[ShotChange] = Field(default_factory=list, max_length=MAX_SHOTS)
    add: list[AddedShot] = Field(default_factory=list, max_length=MAX_PLANNED_SHOTS)
    remove: list[Id] = Field(default_factory=list, max_length=MAX_SHOTS)

    @model_validator(mode="after")
    def _something(self) -> "PlanChanges":
        if not (self.edits or self.add or self.remove):
            raise ValueError("Give at least one change.")
        return self


class AddPlanMessage(_Args):
    role: Literal["user", "assistant"]
    text: Prompt = Field(min_length=1)


class ClearPlanChat(_Args):
    pass


class KeepProposal(_Args):
    proposal: Proposal


class DropProposal(_Args):
    pass


class StartUndoHere(_Args):
    """The last step of making a project (its brief, a template's shots): Undo never goes back past it."""


class SetBrand(_Args):
    styleUse: Literal["auto", "words", "off"] | None = None


def _check_refs(p: Project, ids: list[str]) -> None:
    for ref_id in ids:
        if p.reference(ref_id) is None:
            raise OpError(f"Unknown reference '{ref_id}'.")


def _check_cast(p: Project, refs: list[str] | None, cast_out: list[str] | None) -> None:
    from backend_service.storyboard.ops import _check_cast_out

    _check_refs(p, refs or [])
    _check_cast_out(p, cast_out)


def _new_shot(p: Project, planned: PlannedShot) -> Shot:
    """A planned shot; every ``inEveryShot`` character is in it unless the plan lists it in ``castOut`` (B1309)."""
    from backend_service.storyboard.cast import tidy

    _check_cast(p, planned.referenceImages, planned.castOut)
    shot = Shot(id=new_id("s"), title=planned.title, stillPrompt=planned.stillPrompt, motionPrompt=planned.motionPrompt,
                seconds=planned.seconds, referenceImages=list(planned.referenceImages), castOut=list(planned.castOut),
                trimOut=planned.trimOut, nativeSoundDb=SONG_SHOT_NATIVE_SOUND_DB if p.song is not None else 0.0)
    tidy(shot, cast_out_wins=False)
    if planned.lines:
        from backend_service.storyboard.ops import ShotFields, _lines

        _lines(p, shot, ShotFields(lines=planned.lines))
    return shot


def set_plan(p: Project, folder: Path, a: SetPlan) -> None:
    changes = {}
    if a.brief is not None:
        changes["brief"] = a.brief
    if a.filmSeconds is not None:
        changes["filmSeconds"] = a.filmSeconds
    elif a.clearFilmSeconds:
        changes["filmSeconds"] = None
    if a.template is not None:
        changes["template"] = a.template
    if changes:
        p.plan = p.plan.model_copy(update=changes)


def _brief_cards(p: Project) -> None:
    """Turn on the title cards the brief asks for ("climax at the end with the title", "an end card"), with the
    brief's quoted title when it is not the project's name. The shot list never draws a title (its stills hold no
    text), so without this a planned film lost the end title its brief asked for (2026-12-15). Never turns one off, and
    turns none on while the only title is a description ("A 20 second trailer", ST-15): Overview and Export ask for a
    title then (``guide.title_ask``)."""
    from backend_service.keep_going.project_state import brief_title, wants_cards
    from backend_service.storyboard.brief_name import is_title

    cards = wants_cards(p.plan.brief)
    title = brief_title(p.plan.brief)
    if title is None and not is_title(p.name, p.plan.brief):
        return
    named = title if title and title.casefold() != p.name.strip().casefold() else None
    for card, text in (("titleCard", "titleText"), ("endCard", "endText")):
        if card in cards and not getattr(p.export, card):
            setattr(p.export, card, True)
            if named and not getattr(p.export, text):
                setattr(p.export, text, named[:200])


def apply_plan(p: Project, folder: Path, a: ApplyPlan) -> None:
    _brief_cards(p)
    fresh = [_new_shot(p, planned) for planned in a.shots]
    if a.mode == "replace":
        locked = [i + 1 for i, s in enumerate(p.shots) if s.locked]
        if locked:
            raise OpError(f"Shot {', '.join(map(str, locked))} is locked. Unlock it or add the plan after the shots.")
        if any(c.anchor is not None for c in p.audio):
            from backend_service.storyboard.ops import ShotRef, remove_shot

            for shot in list(p.shots):  # anchored sound keeps its place in the film, as a shot removal does
                remove_shot(p, folder, ShotRef(shotId=shot.id))
        p.shots = fresh
        p.proposal = None
        return
    if len(p.shots) + len(fresh) > MAX_SHOTS:
        raise OpError(f"A project holds up to {MAX_SHOTS} shots.")
    p.shots = [*p.shots, *fresh]
    p.proposal = None


def set_seconds(shot: Any, value: float) -> None:
    """A shot's new length, with its out point when that cut the clip at the old length (a cut plan's ``trimOut``):
    the clip is then cut at the new length too, never left at the old one (B1573: 17 shots were made 2.5 s long and
    kept a 3.6 s out point)."""
    old = float(shot.seconds)
    if shot.trimOut is not None and not shot.trimIn and abs(float(shot.trimOut) - old) < 1e-3:
        shot.trimOut = round(float(value), 3)
    shot.seconds = value


def plan_changes(p: Project, folder: Path, a: PlanChanges) -> None:
    """Edits, removals and additions in one step; every shot named must exist and none may be locked."""
    for change in a.edits:
        shot = _shot(p, change.shotId)
        if shot.locked:
            raise OpError(f"Shot '{shot.title or shot.id}' is locked.")
        for key in ("title", "stillPrompt", "motionPrompt"):
            value = getattr(change, key)
            if value is not None:
                setattr(shot, key, value)
        if change.seconds is not None:
            set_seconds(shot, change.seconds)
        if change.referenceImages is not None or change.castOut is not None:
            from backend_service.storyboard.cast import tidy

            _check_cast(p, change.referenceImages, change.castOut)
            if change.referenceImages is not None:
                shot.referenceImages = list(change.referenceImages)
            if change.castOut is not None:
                shot.castOut = list(change.castOut)
            tidy(shot, cast_out_wins=change.castOut is not None)
    for shot_id in a.remove:
        if _shot(p, shot_id).locked:
            raise OpError(f"Shot '{shot_id}' is locked.")
    if a.remove:
        from backend_service.storyboard.ops import ShotRef, remove_shot

        for shot_id in dict.fromkeys(a.remove):
            remove_shot(p, folder, ShotRef(shotId=shot_id))
    for added in a.add:
        if added.after is not None and p.shot(added.after) is None:
            raise OpError(f"Unknown shot '{added.after}'.")
    if len(p.shots) + len(a.add) > MAX_SHOTS:
        raise OpError(f"A project holds up to {MAX_SHOTS} shots.")
    added_ids: set[str] = set()
    for added in a.add:  # in order, so two shots after the same one keep their order
        shot = _new_shot(p, added)
        index = 0 if added.after is None else [s.id for s in p.shots].index(added.after) + 1
        while index < len(p.shots) and p.shots[index].id in added_ids:
            index += 1
        p.shots.insert(index, shot)
        added_ids.add(shot.id)


def add_plan_message(p: Project, folder: Path, a: AddPlanMessage) -> None:
    message = PlanMessage(id=f"m_{secrets.token_hex(4)}", role=a.role, text=a.text, at=time.time())
    p.planChat = [*p.planChat, message][-MAX_PLAN_CHAT:]


def clear_plan_chat(p: Project, folder: Path, a: ClearPlanChat) -> None:
    p.planChat = []


def keep_proposal(p: Project, folder: Path, a: KeepProposal) -> None:
    p.proposal = a.proposal


def drop_proposal(p: Project, folder: Path, a: DropProposal) -> None:
    p.proposal = None


def start_undo_here(p: Project, folder: Path, a: StartUndoHere) -> None:
    p.undoStack = []
    p.redoStack = []


def set_brand(p: Project, folder: Path, a: SetBrand) -> None:
    brand = p.brand.model_dump()
    if a.styleUse is not None:
        brand["styleUse"] = a.styleUse
    p.brand = Brand.model_validate(brand)


# name -> (argument model, change function, reversible); merged into ops.OPS
PLAN_OPS = {
    "set_plan": (SetPlan, set_plan, True),
    "apply_plan": (ApplyPlan, apply_plan, True),
    "plan_changes": (PlanChanges, plan_changes, True),
    "add_plan_message": (AddPlanMessage, add_plan_message, False),
    "clear_plan_chat": (ClearPlanChat, clear_plan_chat, False),
    "keep_proposal": (KeepProposal, keep_proposal, False),
    "drop_proposal": (DropProposal, drop_proposal, False),
    "start_undo_here": (StartUndoHere, start_undo_here, False),
    "set_brand": (SetBrand, set_brand, True),
}
