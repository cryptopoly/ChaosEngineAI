"""The film's music, made inside the project: whether the brief wants it, how long, in what words, the takes and the
one picked for the film.

A film gets one instrumental as long as the film plus ``FILM_SPARE_SECONDS`` (generated music stops a little early;
the spare runs past the last shot and fades out where the film ends). The Timeline step makes 1, 2 or 4 takes in one
run with the project's music model (``Defaults.musicModel``; None is Automatic, the best music model that can run
here; ``"none"`` is a film with no music). Takes are Music Library tracks stamped with the project's id, so they are
listed here and stay in the library. Picking a take puts it on the music lane at 0 with the ordinary music fade and
takes the previously picked take off, in one Undo step (``score_ops.pick_score``). ``make`` with ``place`` (the stage
rail's "Make the score") makes one take and picks it at once.

Times are honest: measured from this computer's own runs of the same model (Music Library ``jobSeconds``), else the
catalogue's estimate, and said to be which.
"""

from __future__ import annotations

import hashlib
import re
import statistics
import threading
import time
from pathlib import Path
from typing import Any

from backend_service.keep_going.project_state import FILM_SPARE_SECONDS, _MUSIC_WORDS, _NO_MUSIC_WORDS, _SENTENCES, says_no_music
from backend_service.storyboard.models import Project

CAPTION_LIMIT = 512  # what a music request takes
TAKE_COUNTS = (1, 2, 4)
MAX_TAKES_LISTED = 40
WRITE_LIMIT = 400  # the writer's words stay well inside a request's caption


def has_score(project: Project) -> bool:
    return project.song is not None or any(a.kind == "music" and a.status == "ok" for a in project.audio)


def wants_score(project: Project) -> bool:
    """A film planned from a brief gets a score unless the brief says it has no music."""
    brief = project.plan.brief
    return bool(brief.strip()) and not says_no_music(brief)


def film_seconds(project: Project) -> float:
    return sum(float(s.seconds) for s in project.shots) or float(project.plan.filmSeconds or 0)


def score_seconds(project: Project) -> int:
    return int(max(10, min(600, round(film_seconds(project)) + FILM_SPARE_SECONDS)))


def score_caption(brief: str) -> str:
    """The brief's sentences about music (not the ones that say "no music"), else the brief itself as the mood."""
    asks = [s.strip() for s in _SENTENCES.findall(brief or "") if _MUSIC_WORDS.search(s) and not _NO_MUSIC_WORDS.search(s)]
    text = " ".join(asks) if asks else f"Instrumental film score for: {' '.join((brief or '').split())}"
    text = re.sub(r"\s+", " ", text).strip()
    return text[:CAPTION_LIMIT].rstrip()


# ---- models ----
def model_rows(sound: bool) -> list[dict[str, Any]]:
    """Every catalogue row of one kind (music, or sound effects) with whether it can run here now and why not."""
    from backend_service.catalog.music_models import music_variants
    from backend_service.music_runtime import is_sound, readiness_error

    rows = []
    for variant in music_variants():
        if is_sound(variant) != sound:
            continue
        try:
            reason = readiness_error(variant)
        except Exception as exc:  # noqa: BLE001 - an unreadable pack reads as not ready, with the reason
            reason = str(exc)
        licence = variant.get("licence") or {}
        rows.append({"id": str(variant["id"]), "name": variant.get("name"), "ready": reason is None, "reason": reason,
                     "minSeconds": variant.get("minSeconds"), "maxSeconds": variant.get("maxSeconds"),
                     # a licence that asks for its name on the screen where its music is made (ACE Music)
                     "attribution": licence.get("attribution"), "attributionUrl": licence.get("attributionUrl")})
    return rows


def _automatic(state: Any) -> dict[str, Any] | None:
    from backend_service.mcp_bridge import models as bridge_models

    try:
        model = bridge_models.music_model(state, instrumental=True)
    except Exception:  # noqa: BLE001 - unknown: the step says no model
        model = None
    return {"id": str(model["id"]), "name": model.get("name")} if model else None


def chosen_model(state: Any, project: Project, rows: list[dict[str, Any]] | None = None) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """(the model the music is made with now, or None; the chosen row when it cannot run, else None)."""
    pick = project.defaults.musicModel
    if pick == "none":
        return None, None
    if pick:
        row = next((r for r in (rows if rows is not None else model_rows(False)) if r["id"] == pick), None)
        if row is not None and row["ready"]:
            return {"id": row["id"], "name": row["name"]}, None
        if row is not None:
            return None, row
    return _automatic(state), None


# ---- takes ----
_DIGESTS: dict[tuple[str, int, int], str] = {}
_DIGEST_LOCK = threading.Lock()


def file_digest(path: Path) -> str | None:
    """The file's sha256 (what a project's audio clip records), cached by path, size and modified time."""
    try:
        info = path.stat()
    except OSError:
        return None
    key = (str(path), info.st_size, info.st_mtime_ns)
    with _DIGEST_LOCK:
        if key in _DIGESTS:
            return _DIGESTS[key]
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    with _DIGEST_LOCK:
        _DIGESTS[key] = digest.hexdigest()
    return _DIGESTS[key]


def library_takes(project_id: str) -> list[dict[str, Any]]:
    """This project's music takes in the Music Library, oldest first (take 1, 2, ...)."""
    from backend_service import music_library

    items = [m for m in music_library.list_items() if m.get("projectId") == project_id and m.get("kind", "track") == "track"]
    items.sort(key=lambda m: (int(m.get("createdAt") or 0), int(m.get("variation") or 0), str(m.get("id"))))
    return items[-MAX_TAKES_LISTED:]


def take_hashes(project_id: str) -> dict[str, str]:
    """{file sha256: library id} of this project's takes."""
    from backend_service import music_library

    out: dict[str, str] = {}
    for item in library_takes(project_id):
        path = music_library.audio_path(item["id"])
        digest = file_digest(path) if path else None
        if digest:
            out[digest] = item["id"]
    return out


def takes(project: Project) -> list[dict[str, Any]]:
    """The takes as the Timeline lists them, each marked ``onLane`` when it is the film's music now."""
    from backend_service import music_library

    lane = {a.source.hash for a in project.audio if a.kind == "music" and a.status == "ok" and a.source.hash}
    out = []
    for item in library_takes(project.id):
        path = music_library.audio_path(item["id"])
        digest = file_digest(path) if path else None
        out.append({"id": item["id"], "title": item.get("title"), "caption": item.get("caption") or "",
                    "seconds": item.get("durationS"), "jobSeconds": item.get("jobSeconds"), "model": item.get("model"),
                    "modelName": item.get("modelName"), "seed": item.get("seed"), "createdAt": item.get("createdAt"),
                    "onLane": bool(digest and digest in lane), "missing": path is None})
    return out


def stamp_project(items: list[dict[str, Any]], project: Project) -> None:
    """Mark library items as this project's (``projectId`` / ``projectName``), so its takes can be listed."""
    from backend_service import music_library

    for item in items:
        music_library.set_origin(item["id"], project_id=project.id, project_name=project.name)


# ---- times ----
def measured_runs(model_id: str, kind: str) -> list[tuple[float, float, int]]:
    """This computer's own runs of a model, from the Music Library: (seconds the run took, seconds of audio it made,
    items it made). Items of one run share ``jobSeconds`` and were saved within a few seconds."""
    from backend_service import music_library

    runs: dict[tuple[float, int], list[float]] = {}
    for item in music_library.list_items():
        job, made = item.get("jobSeconds"), item.get("durationS")
        if item.get("model") != model_id or item.get("kind", "track") != kind or not job or not made:
            continue
        key = (round(float(job), 2), int(item.get("createdAt") or 0) // 30)
        runs.setdefault(key, []).append(float(made))
    return [(job, sum(lengths), len(lengths)) for (job, _), lengths in runs.items() if sum(lengths) > 0]


def estimate(model_id: str, seconds: float, count: int, sound: bool) -> dict[str, Any]:
    """How long ``count`` takes of ``seconds`` will take: ``{seconds, coldSeconds, basis: measured|estimated, runs}``, an
    estimate with its ``lane`` (mlx, cuda, cpu).
    Measured from this computer's runs of the same model; the catalogue's figure otherwise (made elsewhere, so
    estimated). ``coldSeconds`` is the model's load time, included once in ``seconds`` when it is not loaded."""
    from backend_service import music_runtime
    from backend_service.helpers.music import find_music_variant

    variant = find_music_variant(model_id)
    try:
        warm = variant is not None and music_runtime.loaded_model(variant) == variant.get("engineModel")
    except Exception:  # noqa: BLE001
        warm = False
    try:
        catalogue = music_runtime.estimate_run(model_id, seconds, count, warm=warm)
    except Exception:  # noqa: BLE001 - a row with no figures: no time to show
        catalogue = {"seconds": None, "coldStartSeconds": 0.0}
    cold = round(float(catalogue.get("coldStartSeconds") or 0.0), 1)
    runs = measured_runs(model_id, "sound" if sound else "track")
    if runs:
        per = statistics.median(job / n for job, _, n in runs) if sound else statistics.median(job / made for job, made, _ in runs)
        total = per * count if sound else per * seconds * count
        return {"seconds": round(total + cold, 1), "coldSeconds": cold, "basis": "measured", "runs": len(runs)}
    return {"seconds": catalogue.get("seconds"), "coldSeconds": cold, "basis": "estimated", "runs": 0, "lane": catalogue.get("lane")}


# ---- the status the step shows ----
def status(state: Any, project: Project) -> dict[str, Any]:
    """What the music would be made with: ``model`` (the music model that can run now, or None), ``seconds``,
    ``caption``; when none can run, ``needed`` (the chosen or recommended one) and ``reason``. Also ``choice`` (the
    project's music model: None Automatic, "none", or an id), ``models`` (every music row and whether it can run),
    ``takes`` and ``estimate`` (one take)."""
    from backend_service.keep_going.project_state import no_music_model
    from backend_service.mcp_bridge import models as bridge_models

    rows = model_rows(False)
    model, blocked = chosen_model(state, project, rows)
    seconds = score_seconds(project)
    out: dict[str, Any] = {"wanted": wants_score(project), "made": has_score(project), "seconds": seconds,
                           "filmSeconds": round(film_seconds(project), 1), "spareSeconds": FILM_SPARE_SECONDS,
                           "caption": score_caption(project.plan.brief), "model": model, "needed": None, "reason": None,
                           "choice": project.defaults.musicModel, "models": rows, "takes": takes(project),
                           "estimate": estimate(model["id"], seconds, 1, sound=False) if model else None}
    if model is None and project.defaults.musicModel != "none":
        if blocked is not None:
            out["needed"] = {"id": blocked["id"], "name": blocked["name"], "installed": False}
            out["reason"] = blocked["reason"]
        else:
            try:
                pick = bridge_models.score_advice(state)
            except Exception:  # noqa: BLE001
                pick = None
            out["needed"] = {"id": str(pick["id"]), "name": pick.get("name"), "installed": bool(pick.get("installed"))} if pick else None
            out["reason"] = no_music_model() or "No music model is installed."
    return out


# ---- making takes, picking one ----
def _no_model(info: dict[str, Any]) -> Exception:
    from fastapi import HTTPException

    if info.get("choice") == "none":
        return HTTPException(status_code=409, detail={"code": "no-music", "message": "This film is set to have no music."})
    needed = (info["needed"] or {}).get("name")
    return HTTPException(status_code=409, detail={"code": "no-music-model", "message": (
        f"No music model can run here ({info['reason']}). Get {needed} under Music > Models." if needed
        else f"No music model can run here ({info['reason']})."), "needed": info["needed"]})


def make(request: Any, project_id: str, count: int = 1, caption: str | None = None, model_id: str | None = None,
         place: bool = True) -> dict[str, Any]:
    """Make ``count`` takes (one run) and, with ``place``, put the first on the music lane. Returns
    ``{"project": the saved project, "made": [library ids]}``."""
    from fastapi import HTTPException

    from backend_service.helpers.job_queue import HEAVY_JOBS
    from backend_service.routes import storyboard as routes
    from backend_service.routes.music import GenerationCancelled, MusicGenerateRequest, generate_music_locked

    if count not in TAKE_COUNTS:
        raise HTTPException(status_code=422, detail="count must be 1, 2 or 4.")
    project = routes.get_store().load(project_id)
    state = request.app.state.chaosengine
    info = status(state, project)
    model = info["model"]
    if model_id:
        row = next((r for r in info["models"] if r["id"] == model_id), None)
        if row is None:
            raise HTTPException(status_code=400, detail=f"Unknown music model '{model_id}'.")
        if not row["ready"]:
            raise HTTPException(status_code=409, detail={"code": "no-music-model", "message": row["reason"],
                                                         "needed": {"id": row["id"], "name": row["name"], "installed": False}})
        model = {"id": row["id"], "name": row["name"]}
    if model is None:
        raise _no_model(info)
    words = " ".join((caption or "").split())[:CAPTION_LIMIT] or info["caption"]
    body = MusicGenerateRequest(modelId=model["id"], caption=words, instrumental=True, seconds=info["seconds"],
                                variations=count, title=f"{project.name} score"[:200])
    try:
        with HEAVY_JOBS.slot("music", "ui", f"Score for {project.name}"[:60]):
            result = generate_music_locked(request, body, source="storyboard")
    except GenerationCancelled:
        raise HTTPException(status_code=409, detail="cancelled") from None
    items = [i for i in (result.get("items") or []) if i]
    if not items:
        raise HTTPException(status_code=502, detail="The music model made no track.")
    stamp_project(items, project)
    state.add_log("storyboard", "info", f"Score for {project.name}: {count} x {info['seconds']} s with {model['name']}")
    made = [str(i["id"]) for i in items]
    if place:
        from backend_service import music_library

        path = music_library.audio_path(made[0])
        if path is None:
            raise HTTPException(status_code=502, detail="The music model made no track.")
        project = put(project_id, path, str(items[0].get("title") or "")[:200], None)
    else:
        project = routes.get_store().load(project_id)
    return {"project": project, "made": made}


def pick(project_id: str, item_id: str | None, revision: int | None) -> Project:
    """Put take ``item_id`` on the music lane in place of the take there now (None: take the take off). One Undo
    step. ``revision`` None applies it to the newest project (an edit landing meanwhile does not stop it)."""
    from backend_service import music_library
    from backend_service.storyboard import store as store_module

    if item_id is None:
        return put(project_id, None, "", revision)
    item = music_library.get(item_id)
    if item is None or item.get("projectId") != project_id:
        raise store_module.StoreError(f"Take '{item_id}' is not one of this project's music takes.")
    path = music_library.audio_path(item_id)
    if path is None:
        raise store_module.StoreError("The take's file is gone from the Music Library.")
    return put(project_id, path, str(item.get("title") or "")[:200], revision)


def put(project_id: str, path: Path | None, label: str, revision: int | None) -> Project:
    """``pick_score`` with the music clips of this project's takes as the ones it replaces."""
    from backend_service.routes import storyboard as routes
    from backend_service.storyboard import store as store_module
    from backend_service.storyboard.ops import run_op

    store = routes.get_store()
    hashes = take_hashes(project_id)

    def args(project: Project) -> dict[str, Any]:
        replace = [a.id for a in project.audio if a.kind == "music" and a.source.hash in hashes]
        return {"path": str(path) if path else None, "replace": replace, "label": label}

    if revision is not None:
        return run_op(store, project_id, revision, "pick_score", args(store.load(project_id)))
    for _ in range(3):
        current = store.load(project_id)
        try:
            return run_op(store, project_id, current.revision, "pick_score", args(current))
        except store_module.RevisionConflict:
            continue
    raise store_module.StoreError("The project kept changing; the take was not put in. It is in the Music Library.")


# ---- the writer ----
WRITE_SYSTEM = (
    "You write the words a text-to-music model is given for a short film's score. Write 2 to 4 sentences: the "
    "instruments, the mood, the tempo, where the music builds and how it ends, with times such as 0:20 taken from the "
    "film's length. Instrumental only: no singing, no lyrics, no vocals. No film titles, no names of composers, "
    "bands or other films. Answer with JSON only, no other text."
)
WRITE_SCHEMA = {"type": "object", "properties": {"words": {"type": "string"}}, "required": ["words"]}


def write(state: Any, project: Project) -> dict[str, Any]:
    """The music in words, written by the loaded chat model from the brief, the film's length and its shots.
    Returns ``{words, model, seconds}``; ``planner.PlanError`` when no chat model is loaded or it gave no words."""
    from backend_service.storyboard import planner

    if not project.plan.brief.strip() and not project.shots:
        raise planner.PlanError("Write a brief first: the music is written from it.", "no-brief")
    model = planner.chat_model(state)
    if model is None:
        raise planner.PlanError("No chat model is loaded. Load one to write with it.", "no-model")
    film = round(film_seconds(project))
    prompt = (f"{planner.context(project)}\n\n{planner.shots_text(project)}\n\n"
              f"The music runs {score_seconds(project)} s: the film's {film} s, then {FILM_SPARE_SECONDS} s more that "
              f"fades out after the last shot. Write the music for the whole film, at most {WRITE_LIMIT} characters. "
              'Answer as {"words": "..."}.')
    if not planner._BUSY.acquire(blocking=False):
        raise planner.PlanError("The model is still answering the last request.", "busy")
    started = time.perf_counter()
    try:
        state.add_log("storyboard", "info", f"Writing the music with {model['name']} for {project.name}")
        try:
            result = state.runtime.generate(prompt=prompt, history=[], system_prompt=WRITE_SYSTEM, max_tokens=1200,
                                            temperature=0.7, images=None, json_schema=WRITE_SCHEMA)
        except RuntimeError as exc:
            raise planner.PlanError(f"The chat model could not answer: {exc}", "model-error") from exc
    finally:
        planner._BUSY.release()
    words = " ".join(str(planner.parse_reply(result.text).get("words") or "").split())
    if not words:
        raise planner.PlanError("The model wrote no music words. Try again.", "bad-reply")
    if len(words) > WRITE_LIMIT:
        cut = words[:WRITE_LIMIT]
        words = cut[: cut.rfind(". ") + 1] if ". " in cut else cut.rstrip()
    return {"words": words, "model": model["name"], "seconds": round(time.perf_counter() - started, 1)}
