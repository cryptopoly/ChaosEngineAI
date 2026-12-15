"""Candidate pictures for a style, character or place (schema 4, the Style and Cast steps): the request and its job.

``POST /api/storyboard/projects/{id}/candidates`` with ``{revision, refId, count, prompt, model}`` asks for ``count``
pictures (1 to 10) of one reference, made from ``prompt`` (else the reference's own ``prompt``, else its
description) with ``model`` (else the project's picture model). A character or place is made with the picked style
picture as a reference picture. ``check`` validates the request against the project and returns the job's shape
(``CandidateJob``); ``start`` runs it. Each picture made is added to ``Reference.candidates`` with an op that is not
undoable (like a batch's takes), under ``media/refs/<refId>/``. The generator is WP2's: until it lands, ``start``
raises ``NotBuilt`` and the route answers 501 with the job it would have run.
"""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend_service.storyboard.models import MAX_CANDIDATES, Id, Line, Project, Prompt, new_id

MAX_A_GO = 10
DEFAULT_COUNT = 4


class NotBuilt(Exception):
    """The candidate generator is not built yet (WP2)."""


class CandidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision: int | None = None
    refId: Id
    count: int = Field(DEFAULT_COUNT, ge=1, le=MAX_A_GO)
    prompt: Prompt | None = None
    model: Line | None = None


class CandidateJob(BaseModel):
    """One candidate request, queued. ``made`` lists the candidate ids added so far (in ``Reference.candidates``)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    projectId: str
    refId: str
    kind: Literal["character", "place", "style"]
    count: int
    prompt: str
    model: str | None = None
    references: list[str] = Field(default_factory=list)  # media/ paths given to the model as reference pictures
    state: Literal["queued", "running", "done", "failed", "cancelled"] = "queued"
    made: list[str] = Field(default_factory=list)
    error: str | None = None
    createdAt: float = 0.0
    finishedAt: float | None = None


def kind_of(project: Project, ref_id: str) -> Literal["character", "place", "style"] | None:
    refs = project.references
    for kind, group in (("character", refs.characters), ("place", refs.places), ("style", refs.styles)):
        if any(r.id == ref_id for r in group):
            return kind  # type: ignore[return-value]
    return None


def style_pictures(project: Project) -> list[str]:
    """The picture of the style in use (the first style with a picture), given to character and place candidates."""
    for style in project.references.styles:
        if style.images:
            return [style.images[0].path]
    return []


def check(project: Project, body: CandidateRequest) -> CandidateJob:
    """The job for ``body``, or a ``ValueError`` that says what is wrong (the route answers 400)."""
    kind = kind_of(project, body.refId)
    ref = project.reference(body.refId)
    if kind is None or ref is None:
        raise ValueError(f"Unknown reference '{body.refId}'.")
    prompt = " ".join((body.prompt if body.prompt is not None else (ref.prompt or ref.description)).split())
    if not prompt:
        raise ValueError("Write a few words first: the pictures are made from them.")
    room = MAX_CANDIDATES - len(ref.candidates)
    if body.count > room:
        raise ValueError(f"This one keeps up to {MAX_CANDIDATES} pictures and has {len(ref.candidates)}. "
                         "Clear the others first." if room > 0 else
                         f"This one already has {MAX_CANDIDATES} pictures. Clear the others first.")
    return CandidateJob(id=new_id("cj"), projectId=project.id, refId=ref.id, kind=kind, count=body.count,
                        prompt=prompt, model=body.model or project.defaults.imageModel,
                        references=[] if kind == "style" else style_pictures(project), createdAt=time.time())


def start(request: Any, job: CandidateJob) -> CandidateJob:
    """Run the job in the background and return it (state ``queued``). WP2 builds this."""
    raise NotBuilt("Making candidate pictures is not built yet.")
