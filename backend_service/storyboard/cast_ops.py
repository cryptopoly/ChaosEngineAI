"""Style and Cast step ops (WP3): add the characters the writer suggested in one step, and add a picture of your own
as a candidate.

``add_characters`` is one Undo for the whole list ("Suggest characters from the brief"); at most one of them is in
every shot, and only when the cast has no such character yet. ``add_own_candidate`` copies a picture (a local path,
an ``upload:`` handle or a ``media/`` path of this project) under ``media/refs/<refId>/`` as a candidate, like a
made one (no model, no seed); like every candidate it is not undoable, and it is picked like any other. ``ops``
registers both.
"""

from __future__ import annotations

import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from backend_service.storyboard.models import MAX_CANDIDATES, Candidate, Id, Line, Project, Prompt, Reference, new_id
from backend_service.storyboard.ops import OpError, _Args, _import


class SuggestedCharacter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Line
    description: Prompt = ""
    inEveryShot: bool = False
    voiceDescription: Line | None = None  # how they sound in a clip (D0260), when the writer gave it


class AddCharacters(_Args):
    characters: list[SuggestedCharacter] = Field(min_length=1, max_length=12)
    # The Shots step's "Add them to the cast" (design review M1): each new character is ticked in the shots whose words
    # name them, so the shots that named a person not in the cast now use that person's picture.
    tickNamed: bool = False


class AddOwnCandidate(_Args):
    refId: Id
    source: str = Field(min_length=1, max_length=4096)


def add_characters(p: Project, folder: Path, a: AddCharacters) -> None:
    if len(p.references.characters) + len(a.characters) > 50:
        raise OpError("A project holds up to 50 characters.")
    lead_taken = any(r.inEveryShot for r in p.references.characters)
    for item in a.characters:
        every = item.inEveryShot and not lead_taken
        lead_taken = lead_taken or every
        ref = Reference(id=new_id("r"), name=item.name, description=item.description, inEveryShot=every,
                        voiceDescription=" ".join((item.voiceDescription or "").split()) or None)
        p.references.characters.append(ref)
        if a.tickNamed and not every:
            _tick_named(p, ref)


def _tick_named(p: Project, ref: Reference) -> None:
    """Tick ``ref`` in every shot whose words name it (whole word, any case), where the shot has room (8 at most)."""
    from backend_service.storyboard.planner import mentioned

    for shot in p.shots:
        raw = {"title": shot.title, "stillPrompt": shot.stillPrompt, "motionPrompt": shot.motionPrompt}
        if ref.id in mentioned(p, raw) and ref.id not in shot.referenceImages and len(shot.referenceImages) < 8:
            shot.referenceImages.append(ref.id)
            shot.castOut = [i for i in shot.castOut if i != ref.id]


def add_own_candidate(p: Project, folder: Path, a: AddOwnCandidate) -> None:
    ref = p.reference(a.refId)
    if ref is None:
        raise OpError(f"Unknown reference '{a.refId}'.")
    if len(ref.candidates) >= MAX_CANDIDATES:
        raise OpError(f"This one already has {MAX_CANDIDATES} pictures. Clear the others first.")
    cid = new_id("c")
    rel, digest, _ = _import(folder, a.source, {"image"}, f"media/refs/{ref.id}/{cid}")
    ref.candidates.append(Candidate(id=cid, path=rel, hash=digest, createdAt=time.time()))


CAST_OPS = {
    "add_characters": (AddCharacters, add_characters, True),
    "add_own_candidate": (AddOwnCandidate, add_own_candidate, False),
}
CAST_FILE_ARGS = {"add_own_candidate": (("source", {"image"}),)}
