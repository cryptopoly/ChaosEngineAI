"""``/api/storyboard``: projects, edit ops, undo / redo, batches, renders, bundles and project files.

Every route that changes a project takes the ``revision`` the caller last saw; a stale one answers 409
with the current revision and project, so the UI and an agent can edit at once. Generation and renders
run in background threads and are polled. Files are served only from inside a project (``media/`` and
``exports/``). The agent tools call the same helpers (``start_batch``, ``start_render``).
"""

from __future__ import annotations

import functools
import re
import secrets
import zipfile
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from backend_service.storyboard import store as store_module
from backend_service.storyboard.automatic import film_model_id, has_cast
from backend_service.storyboard.models import Line, RunAnyway, dump
from backend_service.voice_clone_safety import CloneRefused, check_film_voices, film_edits_for

router = APIRouter()
# A film is named after its project, in any script ("灯台", "สวัสดี", "Zoë's Song"): it starts with a letter or digit and
# holds nothing a file system refuses (``timeline._slug``); no separators.
_EXPORT_NAME_RE = re.compile(r'^[^\W_][^<>:"/\\|?*\x00-\x1f\x7f]{0,120}$')


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateProject(_Body):
    name: Line = Field(min_length=1)
    defaults: dict[str, Any] | None = None
    editor: bool = False  # made from "Edit my own files": opens on the Editor tab (D0224)


class OpRequest(_Body):
    revision: int
    op: str = Field(max_length=40)
    args: dict[str, Any] = Field(default_factory=dict)


class RevisionOnly(_Body):
    revision: int


class BatchRequest(_Body):
    revision: int | None  # null: for the project as it is now (a start asked again after the run in front saved)
    what: Literal["still", "clip", "both", "final", "redo-clip", "redo-still", "more-stills", "more-clips"] = "both"
    shotIds: list[str] | None = Field(None, max_length=500)
    force: bool = False
    # Make drafts: the fast still model at a smaller size (not with final). Variations: None follows the size rule.
    draft: bool | None = None
    count: int | None = None  # variations: 1, 2 or 4 a shot (checked in ``variations.check_request``, a 400 that says so)
    takeId: str | None = Field(None, max_length=64)  # more-clips, one shot: the take whose picture the clips start from
    runAnyway: list[RunAnyway] = Field(default_factory=list, max_length=2)  # the person's yes, for this run only


class RenderRequest(_Body):
    revision: int
    preview: bool = True
    notify: bool = True  # a system banner when a long export ends


class CaptionsRequest(_Body):
    revision: int
    clipIds: list[str] | None = Field(None, max_length=200)
    language: str = Field("", max_length=16)


class PlannedShots(_Body):
    """Shots not written yet (Do the rest's dialog): ``shots`` of ``seconds`` each, every picture made with ``refs``
    reference pictures (at most what the picture model takes)."""
    shots: int = Field(ge=1, le=60)
    seconds: float = Field(ge=0.5, le=60)
    refs: int = Field(0, ge=0, le=8)


class EstimateRequest(_Body):
    what: Literal["still", "clip", "both", "final", "redo-clip", "redo-still", "more-stills", "more-clips"] = "both"
    shotIds: list[str] | None = Field(None, max_length=500)
    draft: bool | None = None
    count: int | None = None
    takeId: str | None = Field(None, max_length=64)
    planned: PlannedShots | None = None  # priced in place of shotIds: the film's shots before they are written
    referencesMade: bool = False  # price the pictures as made after the style and cast pictures still to make


class ImportRequest(_Body):
    path: str = Field(min_length=1, max_length=4096)


def get_store() -> store_module.ProjectStore:
    return store_module.default_store()


def _payload(project: Any) -> dict[str, Any]:
    """The project, its timeline and the guide block (quality, lip-sync coverage, failures, export readiness and the
    stage rail; ``storyboard/guide.py``)."""
    from backend_service.storyboard import guide
    from backend_service.storyboard.timeline import compute_timeline

    timeline = compute_timeline(project)
    store = get_store()
    return {"project": dump(project), "timeline": timeline.as_dict(),
            "guide": guide.build(project, timeline, store.folder(project.id)),
            # What Undo and Redo would replay, for their labels (STUDIO-14).
            "stackOps": store.stack_ops(project)}


def _http(exc: Exception) -> HTTPException:
    from backend_service.storyboard.media import MediaError
    from backend_service.storyboard.ffmpeg_bin import FfmpegMissing
    from backend_service.storyboard.render_adapter import RenderBusy

    if isinstance(exc, FfmpegMissing):
        return HTTPException(status_code=409, detail={"code": exc.action, "message": str(exc)})
    if isinstance(exc, store_module.RevisionConflict):
        return HTTPException(status_code=409, detail={"message": str(exc), "revision": exc.current.revision,
                                                      "project": dump(exc.current)})
    if isinstance(exc, store_module.ProjectNotFound):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, (RenderBusy, store_module.ProjectBusy)):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, CloneRefused):
        return HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, (store_module.StoreError, MediaError, ValueError)):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, OSError) and getattr(exc, "winerror", None) in (3, 206):
        # Windows stops a path at 260 characters unless long paths are on (WinError 3 and 206): say so, not a 500.
        return HTTPException(status_code=400, detail=(
            "The path to the project folder is too long for Windows (over 260 characters). Move the data folder "
            "closer to the drive root in Settings > Storage, or turn on Windows long paths."))
    raise exc


def _guard(fn: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - mapped to a readable status, others re-raised
        raise _http(exc) from exc


def _edit(request: Request, fn: Any, *args: Any) -> Any:
    """``_guard`` for an edit that can name a voice: the lock on cloned voices is told who asks (B1649)."""
    with film_edits_for(request):
        return _guard(fn, *args)


# ---- shared with the agent tools ----
def import_film(store: store_module.ProjectStore, src: Path) -> Any:
    """``bundle.import_bundle``, with the lock on cloned voices asked before anything is unpacked (B1649)."""
    from backend_service.storyboard import bundle

    film = None
    try:
        with zipfile.ZipFile(src) as zf, zf.open(store_module.PROJECT_FILE) as handle:
            film = store_module.parse_project(handle.read(store_module.MAX_PROJECT_BYTES + 1))
    except Exception:  # noqa: BLE001 - not a film: import_bundle reads the same bytes and says what is wrong
        pass
    if film is not None:
        check_film_voices({}, dump(film))
    return bundle.import_bundle(store, src)


def start_batch(request: Request, project_id: str, revision: int | None, what: str,
                shot_ids: list[str] | None, force: bool, draft: bool | None = False,
                count: int | None = None, take_id: str | None = None, run_anyway: Sequence[RunAnyway] = ()) -> Any:
    draft = draft if what.startswith("more-") else bool(draft)  # only a variation reads None (the size rule)
    batch = build_batch(request, project_id, what, shot_ids, force, draft, count, take_id, run_anyway=run_anyway)
    batch.start(revision)
    batch.start_thread()
    return batch


def build_batch(request: Request, project_id: str, what: str, shot_ids: list[str] | None, force: bool,
                draft: bool | None = False, count: int | None = None, take_id: str | None = None,
                batch_id: str | None = None, run_anyway: Sequence[RunAnyway] = ()) -> Any:
    """A batch wired to the studio generators and priced for the project's models, not yet started (``start`` for a
    new batch, ``resume`` for a paused one: ``batch_id`` is the paused record's id, which the generators tag their
    heavy-queue tickets with, so the batch's Cancel finds them)."""
    from backend_service.storyboard.batch import Batch
    from backend_service.storyboard.generators import studio_generators

    store = get_store()
    folder = store.folder(project_id)
    project = store.load(project_id)
    image, _ = _project_variant(request, "image", film_model_id(request, project, "image"))
    video, _ = _project_variant(request, "video", film_model_id(request, project, "video"))
    final_image = None
    if what == "final":
        final_image, why = _project_variant(request, "image", _final_model(request, project))
        if final_image is None:
            raise store_module.StoreError(why or "No image model is installed for the final pass.")
    draft_image = _draft_variant(request, project, image)
    batch = Batch(store, project_id, what, make_still=lambda s, p: None, make_clip=lambda s, p, i: None,
                  shot_ids=shot_ids, force=force, draft=draft, count=count, take_id=take_id,
                  draft_image_model=str(draft_image["id"]) if draft_image and draft_image is not image else None,
                  # A redo keeps the pass of the take it redoes, so a draft take is redone at the draft size.
                  draft_sizes=_draft_sizes(project, draft_image, video) if draft or what.startswith(("redo-", "more-")) else None,
                  final_image_model=str(final_image["id"]) if final_image else None)
    batch.run_anyway = tuple(run_anyway)
    if batch_id is not None:
        batch.id = batch_id
    wiring = studio_generators(request, batch.id, folder)
    batch.make_still, batch.make_clip = wiring["make_still"], wiring["make_clip"]
    batch.unload, batch.last_frame, batch.stop_running = wiring["unload"], wiring["last_frame"], wiring["stop_running"]
    batch.clip_image_refusal, batch.clip_vocal_refusal = wiring.get("clip_image_refusal"), wiring.get("clip_vocal_refusal")
    batch.hear = wiring.get("hear_clip")
    batch.look = wiring.get("look_clip")  # D0234: the picture check of each made clip
    batch.look_later = wiring.get("look_later")  # B1476: the clips made while the chat model was away, after the batch
    # Name the project's models so the first step of each kind shows a time left before any step has finished.
    # A draft batch prices its stills with the draft (fast) model, not the project's slow one (S-N).
    models = [final_image or (draft_image if draft and draft_image else image), video]
    if batch.variation and draft is None:  # each shot at the size of what it varies: a draft still, the draft model
        models.append(draft_image)
    batch.use_models(*models)
    return batch


def start_render(project_id: str, revision: int | None, preview: bool, notify: bool = False) -> Any:
    from backend_service.storyboard.render_adapter import RENDERS
    from backend_service.storyboard.timeline import build_render_plan

    store = get_store()
    project = store.load(project_id)
    if revision is not None and project.revision != revision:
        raise store_module.RevisionConflict(project)
    plan = build_render_plan(project, preview, store.folder(project_id))
    from backend_service.storyboard import ffmpeg_bin
    from backend_service.storyboard.guide import film_key, film_length

    length = film_length(project)  # B1548: what this export writes, kept with it
    plan["film"] = {"filmKey": film_key(project), "filmSeconds": length["made"],
                    "shotCount": len(project.shots) - len(length["leftOut"])}

    ffmpeg_bin.ffmpeg_exe()  # FfmpegMissing now, so the app can offer the install before a job exists
    if plan.get("upscale_method") == "fast" and plan.get("upscale_to"):
        from backend_service.video_upscale import addon

        if not addon.installed():  # refuse before a job exists, naming the install step
            raise store_module.StoreError(addon.NOT_INSTALLED + " Or set the export's upscale method to Lanczos.")
    return RENDERS.start(project_id, plan, notify)


def _batch_info(project_id: str, batch_id: str) -> dict[str, Any]:
    project = get_store().load(project_id)
    record = next((b for b in project.batches if b.id == batch_id), None)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Unknown batch '{batch_id}'.")
    from backend_service.storyboard.failure import result_failure

    info: dict[str, Any] = {"batch": record.model_dump(mode="json"), "revision": project.revision,
                            # audit change 5: each failed step as a code, a sentence, an action and the raw text
                            "failures": [result_failure(r) for r in record.results if r.state == "failed"]}
    from backend_service.storyboard.batch import get_batch

    live = get_batch(batch_id)
    if live is not None and not live.done.is_set():
        info["progress"] = live.progress()  # "clip 2 of 4", elapsed, and time left from the clips made so far
    elif record.state == "paused":
        from backend_service.storyboard.batch_queue import paused_progress

        info["progress"] = paused_progress(project, record)  # steps left and the time they would take (S-M1)
    return info


# ---- projects ----
@router.get("/api/storyboard/projects")
def list_projects() -> dict[str, Any]:
    return {"projects": get_store().list()}


@router.post("/api/storyboard/projects")
def create_project(request: Request, body: CreateProject) -> dict[str, Any]:
    return _payload(_edit(request, get_store().create, body.name, body.defaults, body.editor))


@router.get("/api/storyboard/projects/{project_id}")
def get_project(project_id: str) -> dict[str, Any]:
    return _payload(_guard(get_store().load, project_id))


@router.get("/api/storyboard/projects/{project_id}/guide")
def get_guide(project_id: str) -> dict[str, Any]:
    """Read-only: the guide block alone (quality, lip-sync coverage, failures, export readiness, stages)."""
    from backend_service.storyboard import guide

    store = get_store()
    project = _guard(store.load, project_id)
    return {"projectId": project.id, "revision": project.revision,
            "guide": guide.build(project, folder=store.folder(project_id))}


@router.delete("/api/storyboard/projects/{project_id}")
def delete_project(request: Request, project_id: str, revision: int) -> dict[str, Any]:
    result = _guard(get_store().delete, project_id, revision)
    from backend_service.lead import service as lead_service

    lead_service.forget(request.app.state.chaosengine, project_id)  # D0230: the lead thread goes with its project
    return result


@router.post("/api/storyboard/projects/{project_id}/ops")
def run_op(request: Request, project_id: str, body: OpRequest) -> dict[str, Any]:
    from backend_service.storyboard.ops import run_op as apply

    return _payload(_edit(request, apply, get_store(), project_id, body.revision, body.op, body.args))


@router.post("/api/storyboard/projects/{project_id}/undo")
def undo(request: Request, project_id: str, body: RevisionOnly) -> dict[str, Any]:
    return _payload(_edit(request, get_store().undo, project_id, body.revision))


@router.post("/api/storyboard/projects/{project_id}/redo")
def redo(request: Request, project_id: str, body: RevisionOnly) -> dict[str, Any]:
    return _payload(_edit(request, get_store().redo, project_id, body.revision))


# ---- batches ----
@router.post("/api/storyboard/projects/{project_id}/batches")
def create_batch(request: Request, project_id: str, body: BatchRequest) -> dict[str, Any]:
    batch = _guard(start_batch, request, project_id, body.revision, body.what, body.shotIds, body.force, body.draft,
                   body.count, body.takeId, body.runAnyway)
    return {"batchId": batch.id, **_batch_info(project_id, batch.id)}


def _project_variant(request: Request, kind: str, model: str | None) -> tuple[dict[str, Any] | None, str | None]:
    """The model a batch would use for ``kind`` (the project's own, else the default), or a plain sentence why none."""
    from backend_service.mcp_bridge import models as bridge_models
    from backend_service.mcp_bridge.tools import ToolError, _pick_variant, make_context

    area = "Images" if kind == "image" else "Video"
    state = request.app.state.chaosengine
    picked = bridge_models.default_model(state, kind) if model is None else None
    if model is None and picked is None:
        waiting = bridge_models.nothing_automatic(state, kind)
        if waiting:
            return None, waiting
        return None, f"No {kind} model is installed. Install one under {area} > Models to see an estimate."
    try:
        # The pick just made goes in, so the catalogue and the memory are not read again to make it a second time.
        return _pick_variant(make_context(request), kind, model or str((picked or {}).get("id") or "") or None), None
    except ToolError:
        waiting = bridge_models.waiting_model(state, kind, model)
        if waiting:
            return None, (f"The project's {kind} model, {waiting['name']}, cannot run{'' if waiting.get('absent') else ' yet'}. "
                          f"{bridge_models.waiting_reason(waiting)}")
        return None, f"The project's {kind} model ({model}) is not installed. Install it under {area} > Models, or pick another in Project settings."


def _final_model(request: Request, project: Any) -> str | None:
    """The still model of the final pass: the project's own choice, else the best-quality installed one. For a film
    with a cast that is the best installed model that keeps a character's look, when there is one, so the final
    pass does not lose the cast's pictures."""
    if project.defaults.finalImageModel:
        return project.defaults.finalImageModel
    from backend_service.mcp_bridge import models as bridge_models

    state = request.app.state.chaosengine
    if has_cast(project):
        try:
            look = bridge_models.film_model(state, "image", cast=True)
        except Exception:  # noqa: BLE001 - the advice is a better default; a lookup problem keeps the usual one
            look = None
        if look and look.get("pictureUse") == "look":
            return str(look["id"])
    picked = bridge_models.quality_model(state, "image")
    return str(picked["id"]) if picked else project.defaults.imageModel  # nothing else here: the film's own, if named


def _draft_variant(request: Request, project: Any, image: dict[str, Any] | None) -> dict[str, Any] | None:
    """The still model for drafts: the fastest installed one when it beats the project's model at this size,
    else the project's own. A draft is for speed; the final pass uses the quality model."""
    from backend_service.helpers.time_estimate import curve_seconds
    from backend_service.mcp_bridge import models as bridge_models

    from backend_service.lead.guard import LEAD_PROJECT

    state = request.app.state.chaosengine
    if state is None or LEAD_PROJECT.get() == project.id:
        return image  # D0230: a lead's drafts are made with the project's own model (none when it is not installed)
    try:
        fast = bridge_models.default_model(state, "image")
    except Exception:  # noqa: BLE001 - the catalogue pick is a speed-up; any lookup problem keeps the project's model
        return image
    if not fast or str(fast["id"]) == str(project.defaults.imageModel):
        return image
    fast_variant = _project_variant(request, "image", str(fast["id"]))[0]
    if fast_variant is None:
        return image
    if has_cast(project) and image is not None:
        from backend_service.storyboard.style import picture_slots

        if picture_slots(image) > 0 and picture_slots(fast_variant) == 0:
            return image  # a draft keeps the cast's pictures: the quicker model would take them as words only
    w, h = project.defaults.width, project.defaults.height
    fast_s = curve_seconds(fast_variant, "image", w, h)
    own_s = curve_seconds(image, "image", w, h) if image is not None else None
    if fast_s is not None and (image is None or (own_s is not None and fast_s < own_s)):
        return fast_variant
    return image  # a time that is not known for either model changes nothing


def _min_side(variant: dict[str, Any] | None) -> int | None:
    value = (variant or {}).get("minSide")
    return int(value) if isinstance(value, (int, float)) and value > 0 else None


def _draft_sizes(project: Any, image: dict[str, Any] | None, video: dict[str, Any] | None) -> dict[str, tuple[int, int]]:
    """The draft size of stills and clips, each kept at or above its model's smallest usable side and on its grid."""
    from backend_service.helpers.generation_limits import video_size_multiple
    from backend_service.storyboard.batch import draft_size

    w, h = project.defaults.width, project.defaults.height
    grid = video_size_multiple(str((video or {}).get("repo") or ""))
    clip_min = _min_side({"minSide": (video or {}).get("draftMinSide")}) or _min_side(video)
    return {"still": draft_size(w, h, _min_side(image)), "clip": draft_size(w, h, clip_min, grid)}


def _reads_catalogue_once(handler: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(handler)
    def run(*args: Any, **kwargs: Any) -> Any:
        from backend_service.mcp_bridge.models import one_catalogue

        with one_catalogue():
            return handler(*args, **kwargs)

    return run


@router.get("/api/storyboard/still-models")
@_reads_catalogue_once
def still_models(request: Request, width: int = Query(1280, ge=64, le=4096),
                 height: int = Query(720, ge=64, le=4096), cast: bool = Query(False)) -> dict[str, Any]:
    """The installed still models with the catalogue time per still at this size, and which one Automatic picks
    for Make and drafts (``fast``, the fastest) and for the final pass (``quality``). One rule with the agent.
    In a film ``fast`` is the best installed model that keeps a character's look, when one is installed and
    ranked for pictures (``fastKeepsLook``); ``cast`` asks for a film with a cast, where the final pass uses it
    too. Each row says what pictures it takes (``pictureInput``)."""
    from backend_service.helpers.images import _find_image_variant
    from backend_service.helpers.media_input import picture_input
    from backend_service.helpers.time_estimate import variant_seconds
    from backend_service.mcp_bridge import models as bridge_models

    state = request.app.state.chaosengine
    rows = []
    # The too large ones too (``fit``: ``wont-fit``): a person may choose one, Automatic never does.
    for row in [*bridge_models.installed_models(state, "image"), *bridge_models.too_large_models(state, "image")]:
        variant = _find_image_variant(str(row["id"])) or {}
        rows.append({"id": row["id"], "name": row["name"], "fit": row.get("fit"),
                     "territoryRestricted": bool(row.get("territoryRestricted")),
                     "pictureInput": picture_input(variant, "image"),
                     "secondsPerStill": variant_seconds(variant, "image", width, height)})
    fast, quality = bridge_models.default_model(state, "image"), bridge_models.quality_model(state, "image")
    try:
        look = bridge_models.film_model(state, "image", cast=cast)
    except Exception:  # noqa: BLE001 - the advice is a better default; a lookup problem keeps the usual picks
        look = None
    keeps = bool(look and look.get("pictureUse") == "look")
    if keeps:
        fast = look
        if cast:
            quality = look
    return {"models": rows, "fast": fast["id"] if fast else None, "quality": quality["id"] if quality else None,
            "fastKeepsLook": keeps,
            "width": width, "height": height}


def _planned(request: Request, project: Any, planned: PlannedShots) -> tuple[Any, list[str], int]:
    """A copy of the project whose shots are the planned ones (with no takes), their ids, and the reference pictures
    each planned picture is priced with (capped at what the film's picture model takes)."""
    from backend_service.storyboard.models import Shot
    from backend_service.storyboard.style import picture_slots

    copy = project.model_copy(deep=True)
    copy.shots = [Shot(id=f"planned{n}", order=n, title="planned", stillPrompt="planned", seconds=planned.seconds)
                  for n in range(planned.shots)]
    image = _project_variant(request, "image", film_model_id(request, project, "image"))[0]
    return copy, [s.id for s in copy.shots], min(planned.refs, picture_slots(image))


@router.post("/api/storyboard/projects/{project_id}/estimate")
@_reads_catalogue_once
def estimate_batch(request: Request, project_id: str, body: EstimateRequest) -> dict[str, Any]:
    """Time, peak memory and disk for a batch of shots (what Make would run), from this project's measured takes
    or the catalog. Never fails for a missing model: ``missing`` says what to install.

    ``passes`` (S6) adds both passes for the same shots: ``draft`` (fast model, draft size; ``seconds`` is the
    stills, ``clipSeconds`` the optional clips) and ``final`` (the kept shots with the quality model, plus clips)."""
    from backend_service.storyboard.estimate import estimate, passes, plan_steps

    store = get_store()
    project = _guard(store.load, project_id)
    planned_refs = None
    if body.planned is not None and body.what in ("still", "clip", "both"):
        project, ids, planned_refs = _planned(request, project, body.planned)
        body = body.model_copy(update={"shotIds": ids})
    variation = body.what.startswith("more-")
    steps = [] if variation else plan_steps(project, body.what, body.shotIds)
    missing: list[str] = []
    image, why_image = _project_variant(request, "image", film_model_id(request, project, "image"))
    video, why_video = _project_variant(request, "video", film_model_id(request, project, "video"))
    final_image = _project_variant(request, "image", _final_model(request, project))[0]
    if any(kind == "still" for _, kind in steps):
        missing += [why_image] if why_image else []
    if any(kind == "clip" for _, kind in steps):
        missing += [why_video] if why_video else []
    folder = store.folder(project_id)
    draft_image = _draft_variant(request, project, image)
    sizes = _draft_sizes(project, draft_image, video)
    # A redo is made in the pass of the takes it redoes: priced as a draft when every one of them is a draft.
    redone = [shot.active() for shot, _ in steps] if body.what.startswith("redo-") else []
    draft = body.draft or (bool(redone) and all(t is not None and t.renderPass == "draft" for t in redone))
    if variation:  # priced per shot at the size the size rule picks, every step ``count`` times (variations.py)
        from backend_service.storyboard import variations

        out = _guard(variations.estimate, project, folder, what=body.what, shot_ids=body.shotIds, count=body.count,
                     take_id=body.takeId, draft=body.draft, image=image, draft_image=draft_image, video=video,
                     sizes=sizes, why_image=why_image, why_video=why_video)
    else:
        out = estimate(project, folder, what=body.what, shot_ids=body.shotIds,
                       image_variant=final_image if body.what == "final" else (draft_image if draft else image),
                       video_variant=video, missing=missing,
                       render_pass="draft" if draft else "final", sizes=sizes if draft else None,
                       planned_refs=planned_refs, references_made=body.referencesMade)
    out["passes"] = passes(project, folder, shot_ids=body.shotIds if body.what in ("still", "clip", "both") else None,
                           draft_variant=draft_image, final_variant=final_image, video_variant=video, draft_sizes=sizes)
    # "Make all unlocked" (a new take of every unlocked shot at the film's size), so its button can say its time.
    unlocked = [shot.id for shot in project.shots if not shot.locked]
    every = estimate(project, folder, what="both", shot_ids=unlocked, image_variant=image, video_variant=video,
                     missing=[], hardware=None) if unlocked and not variation else None
    if every is not None:
        every.pop("missing", None)
        every["width"], every["height"] = project.defaults.width, project.defaults.height
        out["passes"]["all"] = every
    # B1462: "chat-unloads" when the batch fits only without the chat model, which then steps aside for it.
    from backend_service.helpers.chat_room import verdict

    out["room"] = verdict(request.app.state.chaosengine, out.get("peakGb"))
    out["waiting"] = _waiting(request, project, image=bool(why_image), video=bool(why_video))
    # Beside each sentence of ``missing``: the kind no model at all is installed for, so the screens say it themselves.
    none = {why: kind for kind, why in (("image", why_image), ("video", why_video))
            if why and kind not in out["waiting"] and film_model_id(request, project, kind) is None}
    out["noModel"] = [none.get(line) for line in out["missing"]]
    out["tooLarge"] = _too_large(request, image=project.defaults.imageModel and image, video=project.defaults.videoModel and video)
    return out


def _waiting(request: Request, project: Any, **unusable: bool) -> dict[str, Any]:
    """Per kind no model is used for, the one on the disk or chosen for the film and why (``waiting_model``), for the
    screens to say so."""
    from backend_service.mcp_bridge.models import waiting_model

    found = {kind: waiting_model(request.app.state.chaosengine, kind, film_model_id(request, project, kind))
             for kind, off in unusable.items() if off}
    return {kind: waiting for kind, waiting in found.items() if waiting}


def _too_large(request: Request, **chosen: dict[str, Any] | None) -> dict[str, Any]:
    """Per kind, ``{needGb, usableGb}`` of a model chosen for the film that is probably too large here: it is used, and the
    screens say so."""
    from backend_service.mcp_bridge.models import too_large_model

    found = {kind: too_large_model(request.app.state.chaosengine, kind, variant["id"]) for kind, variant in chosen.items() if variant}
    return {kind: figures for kind, figures in found.items() if figures}


@router.get("/api/storyboard/projects/{project_id}/batches/{batch_id}")
def batch_status(project_id: str, batch_id: str) -> dict[str, Any]:
    return _guard(_batch_info, project_id, batch_id)


@router.post("/api/storyboard/projects/{project_id}/batches/{batch_id}/cancel")
def cancel_batch(project_id: str, batch_id: str) -> dict[str, Any]:
    from backend_service.storyboard.batch import get_batch

    batch = get_batch(batch_id)
    if batch is None or batch.project_id != project_id or batch.done.is_set():
        from backend_service.storyboard.batch_queue import cancel_paused

        project = _guard(get_store().load, project_id)
        record = next((b for b in project.batches if b.id == batch_id), None)
        if record is None or record.state != "paused":
            if batch is not None and batch.project_id == project_id:
                return {"cancelled": False}  # it already ended
            raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' is not running or paused.")
        return {"cancelled": _guard(cancel_paused, get_store(), project_id, batch_id)}  # a paused batch (S-M1)
    return {"cancelled": batch.cancel()}


# ---- renders ----
@router.post("/api/storyboard/projects/{project_id}/render")
def render(project_id: str, body: RenderRequest) -> dict[str, Any]:
    return {"render": _guard(start_render, project_id, body.revision, body.preview, body.notify).describe()}


@router.get("/api/storyboard/projects/{project_id}/render")
def render_status(project_id: str) -> dict[str, Any]:
    from backend_service.storyboard.render_adapter import RENDERS

    folder = _guard(get_store().folder, project_id)
    job = RENDERS.status(folder.name, folder)
    # The Mixer loads exports/preview.mp4 only when there is one, so a project never rendered asks for nothing (S-O).
    return {"render": job.describe() if job else None, "hasPreview": (folder / "exports" / "preview.mp4").is_file()}


@router.post("/api/storyboard/projects/{project_id}/render/cancel")
def cancel_render(project_id: str) -> dict[str, Any]:
    from backend_service.storyboard.render_adapter import RENDERS

    return {"cancelled": RENDERS.cancel(project_id)}


# ---- captions, timeline export ----
@router.post("/api/storyboard/projects/{project_id}/captions/generate")
def generate_captions(project_id: str, body: CaptionsRequest) -> dict[str, Any]:
    """Transcribe the voice clips (or the named ones) and store the result as captions."""
    from backend_service.storyboard import captions

    try:
        project, notes = _guard(captions.generate, get_store(), project_id, body.revision, body.clipIds, body.language)
    except RuntimeError as exc:  # no voice runtime, no speech model, a worker that died: its own words (SF-04)
        from backend_service.voice_errors import classify

        raise HTTPException(status_code=503, detail={"code": classify(exc).code, "message": str(exc)}) from exc
    return {**_payload(project), "notes": notes}


@router.post("/api/storyboard/projects/{project_id}/captions/export")
def export_captions(project_id: str) -> dict[str, Any]:
    """Write the captions as an .srt in the project's ``exports/`` folder."""
    from backend_service.storyboard import captions
    from backend_service.storyboard.timeline import compute_timeline

    store = get_store()
    project = _guard(store.load, project_id)
    timeline = compute_timeline(project, ready_only=True)
    items = captions.cues(project, timeline)
    if not items:
        if project.captions:
            raise HTTPException(status_code=400, detail=(
                f"The captions start after the film ends ({timeline.total:.1f} s). Make the clips under them first."))
        raise HTTPException(status_code=400, detail="There are no captions to export.")
    path = _guard(captions.write_srt, project, store.folder(project_id), items)
    return {"file": f"exports/{path.name}", "cues": len(items)}


@router.post("/api/storyboard/projects/{project_id}/otio")
def export_otio(project_id: str) -> dict[str, Any]:
    """Write the cut as an OpenTimelineIO (.otio) file in ``exports/``, for Resolve, Premiere and other editors."""
    from backend_service.storyboard import otio_export

    store = get_store()
    project = _guard(store.load, project_id)
    path, warnings = _guard(otio_export.write_otio, project, store.folder(project_id))
    return {"file": f"exports/{path.name}", "warnings": warnings}


# ---- bundles ----
@router.post("/api/storyboard/projects/{project_id}/bundle")
def export_bundle(project_id: str) -> dict[str, Any]:
    from backend_service.storyboard.bundle import export_bundle as export

    path = _guard(export, get_store(), project_id)
    return {"file": f"exports/{path.name}", "bytes": path.stat().st_size}


@router.post("/api/storyboard/import")
async def import_bundle(request: Request) -> dict[str, Any]:
    """A ``.chaosfilm`` bundle: JSON ``{"path": ...}`` for a local file, or the raw zip bytes in the body."""
    import anyio

    from backend_service.storyboard import bundle

    store = get_store()
    if request.headers.get("content-type", "").startswith("application/json"):
        try:
            body = ImportRequest.model_validate(await request.json())
        except ValueError as exc:  # bad JSON or the wrong shape (a pydantic ValidationError is a ValueError)
            raise HTTPException(status_code=400, detail='Send {"path": "<a .chaosfilm file>"} or the bundle bytes.') from exc
        try:
            src = Path(body.path).expanduser().resolve(strict=True)
        except (OSError, RuntimeError):
            raise HTTPException(status_code=400, detail="Bundle not found.") from None
        if not src.is_file() or src.suffix.lower() not in (bundle.BUNDLE_SUFFIX, ".zip"):
            raise HTTPException(status_code=400, detail="Give a .chaosfilm file.")
        project = await anyio.to_thread.run_sync(lambda: _edit(request, import_film, store, src))
        return _payload(project)
    store.root.mkdir(parents=True, exist_ok=True)
    tmp = store.root / f".incoming-{secrets.token_hex(6)}.chaosfilm"
    try:
        size = 0
        with tmp.open("wb") as out:
            async for chunk in request.stream():
                size += len(chunk)
                if size > bundle.MAX_TOTAL_BYTES:
                    raise HTTPException(status_code=413, detail="The bundle is too large.")
                out.write(chunk)
        project = await anyio.to_thread.run_sync(lambda: _edit(request, import_film, store, tmp))
        return _payload(project)
    finally:
        tmp.unlink(missing_ok=True)


@router.post("/api/storyboard/uploads")
async def upload_picture(request: Request) -> dict[str, Any]:
    """Raw picture bytes (a file the user chose, dropped or pasted on a Cast card); returns an ``upload:`` handle
    that ``add_reference`` / ``edit_reference`` take in place of a path. The type comes from the bytes (PNG,
    JPEG or WebP only) and the size cap is enforced while the body arrives; the file waits in the inbox, which
    is pruned after a day, until an op copies it into the project.
    """
    from backend_service.helpers.media_input import IMAGE_EXTENSIONS, InputImageError
    from backend_service.mcp_bridge import files

    part = files.begin_upload()
    try:
        head, cap, size = b"", None, 0
        with part.open("wb") as handle:
            async for chunk in request.stream():
                size += len(chunk)
                if cap is None:
                    head += chunk[:64]
                    if len(head) >= 16:
                        kind = files.sniff(head)
                        if kind not in IMAGE_EXTENSIONS:
                            raise HTTPException(status_code=400, detail="Give a PNG, JPEG or WebP picture.")
                        cap = files.max_upload_bytes(kind)
                if cap is not None and size > cap:
                    raise HTTPException(status_code=413, detail=f"The picture is larger than {cap // (1024 * 1024)} MB.")
                handle.write(chunk)
        if cap is None:
            raise HTTPException(status_code=400, detail="Give a PNG, JPEG or WebP picture.")
        return files.finish_upload(part)
    except InputImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        part.unlink(missing_ok=True)


# ---- files ----
def project_file(project_id: str, rel: str) -> Path:
    """A file inside one project (``media/...``, ``exports/<name>`` or an Editor preview copy), or 404."""
    from backend_service.storyboard.media import MediaError, inside
    from backend_service.storyboard.proxy import PROXY_DIR, PROXY_NAME_RE

    folder = _guard(get_store().folder, project_id)
    try:
        if rel.startswith(f"{PROXY_DIR}/"):
            name = rel[len(PROXY_DIR) + 1:]
            if not PROXY_NAME_RE.match(name):
                raise MediaError("bad preview copy name")
            real = (folder / PROXY_DIR / name).resolve(strict=True)
            if not real.is_relative_to(folder.resolve()) or not real.is_file():
                raise MediaError("outside")
            return real
        if rel.startswith("exports/"):
            name = rel[len("exports/"):]
            if not _EXPORT_NAME_RE.match(name):
                raise MediaError("bad export name")
            real = (folder / "exports" / name).resolve(strict=True)
            if not real.is_relative_to(folder.resolve()) or not real.is_file():
                raise MediaError("outside")
            return real
        return inside(folder, rel)
    except (MediaError, OSError):
        raise HTTPException(status_code=404, detail="Not a file of this project.") from None


@router.get("/api/storyboard/projects/{project_id}/files")
def get_file(project_id: str, path: str, thumb: int | None = None) -> FileResponse:
    """A project file; with ``thumb`` (128, 256 or 512) a picture comes back as a small JPEG for grids."""
    real = project_file(project_id, path)
    if thumb is not None:
        from backend_service.storyboard import thumbs
        from backend_service.storyboard.media import kind_of

        if thumb not in thumbs.THUMB_SIZES:
            raise HTTPException(status_code=400, detail=f"thumb is one of {', '.join(map(str, thumbs.THUMB_SIZES))}.")
        if kind_of(real) == "image":
            try:
                small = thumbs.thumbnail(get_store().folder(project_id).resolve(), real, thumb)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return FileResponse(small, media_type="image/jpeg")
    return FileResponse(real, filename=real.name)


@router.get("/api/storyboard/projects/{project_id}/peaks")
def get_peaks(project_id: str, path: str, buckets: int = Query(400, ge=32, le=4000)) -> dict[str, Any]:
    """Waveform peaks (0 to 1) and the length of one project file's audio, cached under ``cache/peaks/``."""
    from backend_service.storyboard import peaks

    real = project_file(project_id, path)
    folder = _guard(get_store().folder, project_id)
    try:
        return peaks.peaks_for(folder, real, buckets)
    except peaks.PeaksError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:  # ffmpeg is missing (409 with the install code) or failed to run (503)
        from backend_service.storyboard.ffmpeg_bin import FfmpegMissing

        if isinstance(exc, FfmpegMissing):
            raise _http(exc) from exc
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ---- the bundled sample film (S12) ----
class SampleRequest(_Body):
    name: Line | None = None  # the project's name in the user's language; the bundled name when absent


@router.get("/api/storyboard/sample")
def sample_info() -> dict[str, Any]:
    """Whether this install carries the sample film, and what the "Try the sample project" card says about it."""
    from backend_service.storyboard import sample

    return sample.info()


@router.get("/api/storyboard/sample/poster")
def sample_poster() -> FileResponse:
    """The sample's first still, for its card."""
    from backend_service.storyboard import sample

    try:
        return FileResponse(sample.poster_path())
    except store_module.StoreError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/storyboard/sample")
def install_sample(body: SampleRequest) -> dict[str, Any]:
    """Copy the sample film into the storyboards folder as an ordinary new project and return it."""
    from backend_service.storyboard import sample

    return _payload(_guard(sample.install, get_store(), body.name or None))

# ---- plan and style (S8, S15) ----
class _Turn(_Body):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=4000)


class ProposeRequest(_Body):
    brief: str = Field("", max_length=4000)
    filmSeconds: float | None = Field(None, ge=5, le=600)
    shots: int | None = Field(None, ge=1, le=30)  # planner.PLAN_MAX_SHOTS; a short film may have 1 to 3


class FillRequest(_Body):
    """The proposed shots as the card shows them, to be filled to the asked length (``planner.fill``)."""

    shots: list[dict[str, Any]] = Field(min_length=1, max_length=34)  # models.MAX_PROPOSED_SHOTS
    filmSeconds: float | None = Field(None, ge=5, le=600)


class ReworkRequest(_Body):
    shotId: str = Field(min_length=1, max_length=64)
    message: str = Field("", max_length=2000)
    history: list[_Turn] = Field(default_factory=list, max_length=24)


class DirectRequest(_Body):
    message: str = Field(min_length=1, max_length=2000)


def _plan_http(exc: Exception) -> HTTPException:
    from backend_service.storyboard.planner import PlanError

    if isinstance(exc, PlanError):
        status = 409 if exc.code in ("no-model", "busy") else 400 if exc.code == "no-brief" else 502
        return HTTPException(status_code=status, detail={"code": exc.code, "message": str(exc)})
    return _http(exc)


def _plan_guard(fn: Any, *args: Any) -> Any:
    try:
        return fn(*args)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - mapped to a readable status, others re-raised
        raise _plan_http(exc) from exc


def _record_chat(project_id: str, role: str, text: str) -> Any:
    """Add one line to the direction chat against the newest revision (the chat is not part of Undo)."""
    from backend_service.storyboard.ops import run_op as apply

    store = get_store()
    for _ in range(3):  # an edit landing meanwhile moves the revision; the chat line still belongs at the end
        try:
            return apply(store, project_id, store.load(project_id).revision, "add_plan_message", {"role": role, "text": text[:4000]})
        except store_module.RevisionConflict:
            continue
    raise store_module.StoreError("The project kept changing; the chat line was not saved.")


@router.get("/api/storyboard/projects/{project_id}/plan/status")
def plan_status(request: Request, project_id: str) -> dict[str, Any]:
    """The loaded chat model (or null), how the project's style reaches its still model, and the longest shot this
    computer renders at the film's size (``shotCap``: the Shots step's length fit)."""
    from backend_service.lead.ready import longest_clip
    from backend_service.storyboard import cast, planner, style

    project = _guard(get_store().load, project_id)
    variant, why = _project_variant(request, "image", film_model_id(request, project, "image"))
    return {
        "chatModel": planner.chat_model(request.app.state.chaosengine),
        "shotCap": planner.shot_cap(longest_clip(request, project)),
        "cast": {"mode": cast.cast_mode(project, variant)},  # B1309: how every-shot characters reach the still model
        "style": {
            "mode": style.style_mode(project, variant),
            "stillModel": (variant or {}).get("name"),
            "pictureSlots": style.picture_slots(variant),
            "words": style.style_words(project),
            "problem": why,
        },
    }


@router.post("/api/storyboard/projects/{project_id}/plan/propose")
def plan_propose(request: Request, project_id: str, body: ProposeRequest) -> dict[str, Any]:
    """Shots the chat model proposes for the brief; nothing is written until the user applies them (``apply_plan``)."""
    from backend_service.lead.ready import longest_clip
    from backend_service.storyboard import planner

    store = get_store()
    project = _guard(store.load, project_id)
    brief = body.brief or project.plan.brief
    seconds = body.filmSeconds if body.filmSeconds is not None else project.plan.filmSeconds
    from backend_service.storyboard import shot_templates

    template = shot_templates.chosen(project)
    if template in shot_templates.TEMPLATES and not body.shots:  # B1492: the writer fills in the template's slots
        from backend_service.storyboard import planner_template

        return _plan_guard(planner_template.propose, request.app.state.chaosengine, project, store.folder(project_id),
                           brief, seconds, template, longest_clip(request, project))
    return _plan_guard(planner.propose, request.app.state.chaosengine, project, store.folder(project_id), brief,
                       seconds, body.shots, longest_clip(request, project))


@router.get("/api/storyboard/projects/{project_id}/shot-templates")
def shot_templates_of(request: Request, project_id: str) -> dict[str, Any]:
    """The shot list templates (B1492) for this film: the owner's pick, the suggestion, the one in force with its
    shots (beat, size, who, speech, peak, seconds) at the film's length, and each template's shot count."""
    from backend_service.lead.ready import longest_clip
    from backend_service.storyboard import shot_templates

    project = _guard(get_store().load, project_id)
    return shot_templates.describe(project, project.plan.filmSeconds, longest_clip(request, project))


@router.post("/api/storyboard/projects/{project_id}/plan/fill")
def plan_fill(request: Request, project_id: str, body: FillRequest) -> dict[str, Any]:
    """The proposed shots lengthened within the shot cap, then more shots from the chat model, until they reach the
    asked length (or the most one proposal holds). Nothing is written: the card keeps the new list."""
    from backend_service.lead.ready import longest_clip
    from backend_service.storyboard import planner
    from backend_service.storyboard.plan_ops import PlannedShot

    store = get_store()
    project = _guard(store.load, project_id)
    target = body.filmSeconds or project.plan.filmSeconds
    if not target:
        raise HTTPException(status_code=400, detail={"code": "no-length", "message": "Choose a length for the film first."})
    try:
        shots = [PlannedShot.model_validate(shot).model_dump(exclude_none=True) for shot in body.shots]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    longest = longest_clip(request, project)
    cap = min(longest, planner.PLAN_SHOT_SECONDS) if longest else planner.PLAN_SHOT_SECONDS
    speech = min(longest, planner.PLAN_SPEECH_SECONDS) if longest else planner.PLAN_SPEECH_SECONDS
    shots = [{**shot, "seconds": min(float(shot["seconds"]), max(cap, speech) if shot.get("lines") else cap)}
             for shot in shots]
    filled, done = _plan_guard(planner.fill, request.app.state.chaosengine, project, store.folder(project_id), shots,
                               float(target), cap)
    request.app.state.chaosengine.add_log("storyboard", "info", f"Plan for {project.name} filled to {done['total']:g} "
                                          f"of {round(target)} s, shots up to {cap:g} s")
    return {"shots": filled, "filled": done, "shotCap": cap, "capReason": "memory" if cap < planner.PLAN_SHOT_SECONDS else "model",
            "maxShots": planner.PLAN_MAX_SHOTS}


@router.post("/api/storyboard/projects/{project_id}/plan/rework")
def plan_rework(request: Request, project_id: str, body: ReworkRequest) -> dict[str, Any]:
    """A new prompt for one shot and why; the user applies it with ``edit_shot``."""
    from backend_service.storyboard import planner

    store = get_store()
    project = _guard(store.load, project_id)
    shot = project.shot(body.shotId)
    if shot is None:
        raise HTTPException(status_code=404, detail=f"Unknown shot '{body.shotId}'.")
    history = [turn.model_dump() for turn in body.history]
    return _plan_guard(planner.rework, request.app.state.chaosengine, project, store.folder(project_id), shot,
                       body.message, history)


@router.post("/api/storyboard/projects/{project_id}/plan/direct")
def plan_direct(request: Request, project_id: str, body: DirectRequest) -> dict[str, Any]:
    """One turn of the direction chat: both lines are kept with the project; the proposed changes are returned
    for the user to apply with ``plan_changes``."""
    from backend_service.storyboard import planner

    store = get_store()
    project = _guard(store.load, project_id)
    answer = _plan_guard(planner.direct, request.app.state.chaosengine, project, store.folder(project_id), body.message)
    _guard(_record_chat, project_id, "user", body.message)
    saved = _guard(_record_chat, project_id, "assistant", answer["reply"])
    return {**answer, **_payload(saved)}
