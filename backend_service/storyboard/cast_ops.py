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


class AddCharacters(_Args):
    characters: list[SuggestedCharacter] = Field(min_length=1, max_length=12)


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
        p.references.characters.append(Reference(id=new_id("r"), name=item.name, description=item.description,
                                                 inEveryShot=every))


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
