"""Candidate pictures for a style, character or place (schema 4, the Style and Cast steps): the request and its job.

``POST /api/storyboard/projects/{id}/candidates`` with ``{revision, refId, count, prompt, model}`` asks for ``count``
pictures (1 to 10) of one reference, made from ``prompt`` (else the reference's own ``prompt``, else its
description) with ``model`` (else the film's picture model, ``candidate_make.model_id``). A character or place is
made with the picked style picture as a reference picture when the model takes one. ``check`` validates the request
against the project and returns the job's shape (``CandidateJob``); ``start`` runs it in a thread.

The job takes its turn in the project's line with the batches (``batch_turn.join``: one storyboard job of a project at
a time) and each picture holds the shared heavy slot (one heavy job in the app at a time), tagged with the job id, so
``cancel`` stops the running picture and the waiting ones. Every picture gets its own seed, new for this reference,
and is added to ``Reference.candidates`` with a change that is not undoable (like a batch's takes), its file under
``media/refs/<refId>/``, with the model, the seed, the seconds it took once the slot was held and the reference
pictures it was made with. ``estimate`` prices a job: this project's candidates made with the same model, else the
catalogue time at the candidate size, each with its reference pictures counted.
"""

from __future__ import annotations

import statistics
import threading
import time
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend_service.helpers.said import said, say_of
from backend_service.storyboard import batch_turn, candidate_make, media
from backend_service.storyboard.models import MAX_CANDIDATES, Candidate, Id, Line, Project, Prompt, RunAnyway, new_id

MAX_A_GO = 10
DEFAULT_COUNT = 4


KEEP_JOBS = 50  # finished jobs kept for the status route

# The note of a job (``said``); the page words it from ``castNote``.
SENTENCES = {"styleInWords": "{model} takes no reference pictures, so the style went in as words only."}


class CandidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision: int | None = None
    refId: Id
    count: int = Field(DEFAULT_COUNT, ge=1, le=MAX_A_GO)
    prompt: Prompt | None = None
    model: Line | None = None
    runAnyway: RunAnyway | None = None  # the person's yes to a picture model that is probably too large, for this job only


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
    errorSay: dict[str, Any] | None = None  # a refusal for lack of memory as a key and figures (``memory_gate.say``)
    createdAt: float = 0.0
    finishedAt: float | None = None
    # WP2 additions: the model's name, a note when the style went in as words only, the size, the price, the start.
    modelName: str | None = None
    note: str | None = None
    noteSay: dict[str, Any] | None = None  # the note as a key and its values (``castNote`` texts)
    width: int | None = None
    height: int | None = None
    estimate: dict[str, Any] | None = None  # {seconds, perPicture, basis: "measured" | "estimated"}
    startedAt: float | None = None
    runAnyway: RunAnyway | None = None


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
                        prompt=prompt, model=body.model or project.defaults.imageModel, runAnyway=body.runAnyway,
                        references=[] if kind == "style" else style_pictures(project), createdAt=time.time())


class _Run:
    def __init__(self, job: CandidateJob, maker: candidate_make.Maker, prompt: str, store: Any) -> None:
        self.job, self.maker, self.prompt, self.store = job, maker, prompt, store
        self.cancel_event = threading.Event()
        self.done = threading.Event()


JOBS: dict[str, _Run] = {}
_LOCK = threading.Lock()


def measured_ratios(project: Project, variant: dict[str, Any] | None, name: str | None = None) -> list[float]:
    """For each of this project's candidates made with this model: its seconds over the catalogue's time at its size
    with its reference pictures counted (``estimate.reference_factor``), so a figure for any size and any number of
    references is that time there times the median. Empty when the row has no catalogue time."""
    from backend_service.helpers.time_estimate import curve_seconds
    from backend_service.storyboard.estimate import reference_factor

    name = name or (variant or {}).get("name")
    out: list[float] = []
    for ref in project.references.all():
        kind = kind_of(project, ref.id)
        for c in ref.candidates:
            if not (c.seconds and name and c.model == name and kind):
                continue
            there = curve_seconds(variant, "image", *candidate_make.size(project, kind))
            if there:
                out.append(float(c.seconds) / (there * reference_factor(len(c.references))))
    return out


def estimate(project: Project, variant: dict[str, Any] | None, count: int, width: int, height: int,
             model_name: str | None = None, refs: int = 0) -> dict[str, Any] | None:
    """The time for ``count`` candidates made with ``refs`` reference pictures: this project's candidates made with
    this model (measured), scaled to this size and number of references, else the catalogue figure at this size
    (estimated); None when neither is known. A reference picture adds about a picture's time (``reference_factor``)."""
    from backend_service.helpers.time_estimate import curve_seconds, variant_seconds
    from backend_service.storyboard.estimate import reference_factor

    name = model_name or (variant or {}).get("name")
    here = curve_seconds(variant, "image", width, height)
    ratios = measured_ratios(project, variant, name) if here else []
    times = [c.seconds / reference_factor(len(c.references)) for r in project.references.all() for c in r.candidates
             if c.seconds and name and c.model == name]
    if ratios and here:
        per, basis = float(statistics.median(ratios)) * here, "measured"
    elif times:
        per, basis = float(statistics.median(times)), "measured"
    elif here and variant_seconds(variant, "image", width, height):
        per, basis = float(here), "estimated"
    else:
        return None
    per *= reference_factor(refs)
    return {"seconds": round(per * count, 1), "perPicture": round(per, 1), "basis": basis}


class NoPictureModel(ValueError):
    """No picture model can run for the job (``plan``); its text is meant for an agent, never shown as it is."""


NO_MODEL_SENTENCE = "No image model is installed. Install one under Images > Models to make pictures."


def plan(request: Any, project: Project, folder: Path, job: CandidateJob) -> tuple[CandidateJob, dict[str, Any], str]:
    """The job with its model, size, reference pictures and price filled in, the model's row and the prompt sent.
    ``ValueError`` when no picture model can run."""
    from backend_service.helpers.media_input import look_picture_limit

    ref = project.reference(job.refId)
    assert ref is not None
    try:
        variant = candidate_make.variant_for(request, candidate_make.model_id(request, project, job.model))
    except RuntimeError as exc:
        raise NoPictureModel(str(exc)) from exc
    width, height = candidate_make.size(project, job.kind)
    refs: list[str] = []
    note = None
    if job.kind != "style":
        refs = candidate_make.style_reference(project, folder, min(1, look_picture_limit(variant)))
        if not refs and style_pictures(project):
            note = said(SENTENCES, "styleInWords", model=variant.get("name") or "This picture model")
    prompt = candidate_make.prompt_for(project, ref, job.kind, job.prompt, bool(refs))
    job = job.model_copy(update={"model": str(variant["id"]), "modelName": variant.get("name"), "references": refs,
                                 "note": note, "noteSay": say_of(note), "width": width, "height": height,
                                 "estimate": estimate(project, variant, job.count, width, height, refs=len(refs))})
    return job, variant, prompt


def price(request: Any, project: Project, ref_id: str, count: int, model: str | None = None) -> dict[str, Any]:
    """What a job of ``count`` pictures of ``ref_id`` would use and take, before any words are written: ``{model,
    modelName, width, height, references, note, noteSay, estimate, missing, waiting}``; ``missing`` names a picture model to
    install when none can run, or says why the one on the disk is not used (``waiting``: ``waiting_model``).
    ``ValueError`` for an unknown reference."""
    from backend_service.mcp_bridge.models import waiting_model, waiting_sentence
    from backend_service.storyboard.store import default_store

    kind = kind_of(project, ref_id)
    if kind is None:
        raise ValueError(f"Unknown reference '{ref_id}'.")
    job = CandidateJob(id="cj_price", projectId=project.id, refId=ref_id, kind=kind, count=max(1, min(MAX_A_GO, count)),
                       prompt="", model=model)
    try:
        job, _, _ = plan(request, project, default_store().folder(project.id), job)
    except NoPictureModel:
        # Like the batch estimate: no picture model is an answer, not an error (a plain sentence in ``missing``).
        waiting = waiting_model(request.app.state.chaosengine, "image", candidate_make.model_id(request, project, model))
        reason = waiting_sentence(waiting) if waiting else NO_MODEL_SENTENCE
        return {"count": job.count, "model": None, "modelName": None, "width": None, "height": None, "references": [],
                "note": None, "noteSay": None, "estimate": None, "missing": [reason], "waiting": waiting}
    return {**job.model_dump(mode="json", include={"model", "modelName", "width", "height", "references", "note",
                                                   "noteSay", "estimate", "count"}), "missing": []}


def start(request: Any, job: CandidateJob, maker: candidate_make.Maker | None = None) -> CandidateJob:
    """Queue the job and run it in a thread; returns it (state ``queued``). ``maker`` replaces the real picture
    maker (tests)."""
    from backend_service.storyboard.store import default_store

    store = default_store()
    project = store.load(job.projectId)
    folder = store.folder(job.projectId)
    job, variant, prompt = plan(request, project, folder, job)
    if maker is None:
        label = f"{project.name}: {_name(project, job)} pictures"
        maker = candidate_make.real_maker(request, project, job.id, label, variant, folder, job.runAnyway)
    run = _Run(job, maker, prompt, store)
    with _LOCK:
        finished = [k for k, r in JOBS.items() if r.done.is_set()]
        for key in finished[:max(0, len(finished) - KEEP_JOBS)]:
            JOBS.pop(key, None)
        JOBS[job.id] = run
    queued = job.model_copy(deep=True)  # as it was queued; the running job changes in its thread
    threading.Thread(target=_run, args=(run,), name=f"candidates-{job.id}", daemon=True).start()
    return queued


def _name(project: Project, job: CandidateJob) -> str:
    ref = project.reference(job.refId)
    return (ref.name.strip() if ref is not None else "") or {"style": "style", "character": "character",
                                                              "place": "place"}[job.kind]


def get(job_id: str, project_id: str | None = None) -> CandidateJob | None:
    with _LOCK:
        run = JOBS.get(job_id)
    if run is None or (project_id is not None and run.job.projectId != project_id):
        return None
    return run.job


def of_project(project_id: str) -> list[CandidateJob]:
    """This project's jobs, oldest first (the Style and Cast steps find a running one again after a reload)."""
    with _LOCK:
        return [r.job for r in JOBS.values() if r.job.projectId == project_id]


def cancel(job_id: str, stop_running: Callable[[str], bool] | None = None) -> CandidateJob | None:
    """Stop the job: its waiting picture leaves the queue and the running one is asked to stop. The pictures made
    before stay. None for an unknown job."""
    with _LOCK:
        run = JOBS.get(job_id)
    if run is None:
        return None
    if not run.done.is_set():
        run.cancel_event.set()
        from backend_service.helpers.job_queue import HEAVY_JOBS

        HEAVY_JOBS.cancel_batch(job_id, stop_running)
    return run.job


def wait(job_id: str, timeout: float = 10.0) -> bool:
    """Wait for a job to end (tests)."""
    with _LOCK:
        run = JOBS.get(job_id)
    return run is not None and run.done.wait(timeout)


def _store_picture(run: _Run, path: str, seed: int, model: str | None, seconds: float) -> str:
    from backend_service.storyboard.store import StoreError

    job, cid = run.job, new_id("c")

    def change(p: Project, folder: Path) -> None:
        ref = p.reference(job.refId)
        if ref is None:
            raise StoreError("The reference was removed, so its pictures were not kept.")
        if len(ref.candidates) >= MAX_CANDIDATES:
            raise StoreError(f"This one already has {MAX_CANDIDATES} pictures. Clear the others first.")
        src = media.resolve_source(path, {"image"})
        rel = f"media/refs/{ref.id}/{cid}{src.suffix.lower()}"
        digest = media.ingest(folder, src, rel)
        ref.candidates.append(Candidate(id=cid, path=rel, hash=digest, seed=seed, model=model,
                                        seconds=round(min(seconds, 3600.0), 2), createdAt=time.time(),
                                        references=list(job.references)))
        ref.prompt = job.prompt

    run.store.mutate(job.projectId, None, change, "add_candidate", reversible=False)
    return cid


def _run(run: _Run) -> None:
    from backend_service.progress import GenerationCancelled

    job = run.job
    try:
        if not batch_turn.join(job.projectId, job.id, run.cancel_event.is_set):
            job.state = "cancelled"
            return
        job.state, job.startedAt = "running", time.time()
        ref = run.store.load(job.projectId).reference(job.refId)
        taken = {c.seed for c in (ref.candidates if ref is not None else []) if c.seed is not None}
        for seed in candidate_make.seeds(job.count, taken):
            if run.cancel_event.is_set():
                job.state = "cancelled"
                return
            began = time.monotonic()
            path, info = run.maker(run.prompt, list(job.references), seed, job.width or 1024, job.height or 1024)
            took = info.get("seconds") or time.monotonic() - float(info.get("held") or began)  # without a model load
            used = info.get("seed")
            job.made.append(_store_picture(run, path, int(used) if isinstance(used, int) else seed,
                                           info.get("model") or job.modelName, took))
        job.state = "done"
    except GenerationCancelled:
        job.state = "cancelled"
    except Exception as exc:  # noqa: BLE001 - recorded on the job, the step shows it
        if run.cancel_event.is_set():
            job.state = "cancelled"
        else:
            detail = getattr(exc, "detail", None)
            if isinstance(detail, dict):
                job.errorSay = detail.get("say")
                detail = detail.get("message") or detail.get("localized")
            job.state, job.error = "failed", media.scrub(str(detail or exc) or type(exc).__name__)
    finally:
        job.finishedAt = time.time()
        batch_turn.part(job.projectId, job.id)
        run.done.set()
