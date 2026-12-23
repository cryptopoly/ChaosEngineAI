"""Long projects (S-M1): pause and resume a batch, attach a song, a cut plan from it, and lyric captions.

Kept apart from ``routes/storyboard.py`` (over its size cap); the store, ops, error mapping and batch wiring are
shared with it. A paused batch keeps its remaining steps across a restart and resumes under its own id. A song is
analysed before the project lock is taken and stored with the ordinary ``set_song`` op, so Undo takes it off; the
cut plan only proposes shots (``apply_plan`` applies them); lyric captions are ``set_captions`` on the song's clip.
The agent tools call the helpers here (``attach_song``, ``cut_plan``, ``resume_batch``).
"""

from __future__ import annotations

from typing import Any, Literal, Sequence

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend_service.storyboard.models import RunAnyway

router = APIRouter()


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResumeRequest(_Body):
    revision: int
    runAnyway: list[RunAnyway] = Field(default_factory=list, max_length=2)  # beside the yes the run was started with


class SongRequest(_Body):
    revision: int
    libraryId: str | None = Field(None, max_length=40)
    path: str | None = Field(None, min_length=1, max_length=4096)
    title: str | None = Field(None, max_length=200)
    addToMixer: bool = True
    # B1569: the lyrics, one line a line (tags such as [verse] dropped), for a song attached by path as for one from
    # the Music library; given with a library song they replace the library's.
    lyrics: str | None = Field(None, max_length=20000)

    @model_validator(mode="after")
    def _one_source(self) -> "SongRequest":
        if (self.libraryId is None) == (self.path is None):
            raise ValueError("Give libraryId or path (one of them).")
        return self


class CutPlanRequest(_Body):
    maxShotSeconds: float | None = Field(None, ge=0.5, le=60)
    minShotSeconds: float = Field(2.0, ge=0.5, le=30)
    keepPrompts: bool = True
    lengthSeconds: float | None = Field(None, ge=1, le=3600)  # cut only the song's first seconds (a short ad)


class SongVocalsRequest(_Body):
    revision: int
    stemPath: str | None = Field(None, min_length=1, max_length=4096)  # the song's vocal stem; None slices the song
    singing: bool = True
    leadIn: float = Field(0.4, ge=0, le=1)
    tail: float = Field(0.5, ge=0, le=1)  # room after each phrase (FU-609), cut off again by trimOut


class LyricCaptionsRequest(_Body):
    revision: int
    timing: Literal["auto", "sections", "speech"] = "auto"
    language: str = Field("", max_length=16)


def _shared() -> Any:
    from backend_service.routes import storyboard as shared

    return shared


# ---- shared with the agent tools ----
def resume_batch(request: Request, project_id: str, batch_id: str, revision: int | None,
                 run_anyway: Sequence[RunAnyway] = ()) -> Any:
    """Continue the paused batch ``batch_id`` from its remaining steps, with the same wiring as a new batch. It keeps the
    "Run anyway" it was started with, or takes a new one of the same kind."""
    from backend_service.storyboard.store import StoreError

    shared = _shared()
    project = shared.get_store().load(project_id)
    record = next((b for b in project.batches if b.id == batch_id), None)
    if record is None:
        raise StoreError(f"Unknown batch '{batch_id}'.")
    batch = shared.build_batch(request, project_id, record.what, None, record.force, record.draft, batch_id=batch_id,
                               run_anyway=list({yes.kind: yes for yes in (*record.runAnyway, *run_anyway)}.values()))
    batch.resume(batch_id, revision)
    batch.start_thread()
    return batch


def attach_song(project_id: str, revision: int, library_id: str | None, path: str | None, title: str | None,
                add_to_mixer: bool = True, lyrics_text: str | None = None) -> tuple[Any, dict[str, Any]]:
    """Check and analyse the song (no lock held), then store it with ``set_song``. Returns (project, analysis)."""
    from backend_service.storyboard import song
    from backend_service.storyboard.ops import run_op

    store = _shared().get_store()
    store.load(project_id)  # an unknown project is refused before the slow part
    lyrics: list[str] = []
    hint = None
    if library_id is not None:
        source, meta = song.library_source(library_id)
        name = title or str(meta.get("title") or "")
        lyrics = song.lyric_lines(str(meta.get("lyrics") or ""))
        bpm = meta.get("bpm")
        hint = float(bpm) if isinstance(bpm, (int, float)) and not isinstance(bpm, bool) and 30 <= bpm <= 400 else None
    else:
        source = song.check_source(str(path))
        name = title or source.stem
    if lyrics_text is not None and lyrics_text.strip():
        lyrics = song.lyric_lines(lyrics_text)
    found = song.analyse(source, hint)
    args = {"path": str(source), "title": " ".join(name.split())[:200], "seconds": found["seconds"], "bpm": found["bpm"],
            "beats": found["beats"], "sections": found["sections"], "lyrics": lyrics, "libraryId": library_id,
            "note": found["note"], "addToMixer": add_to_mixer}
    project = run_op(store, project_id, revision, "set_song", args)
    analysis = {"seconds": found["seconds"], "bpm": found["bpm"], "beats": len(found["beats"]),
                "sections": found["sections"], "rough": found["rough"], "note": found["note"]}
    return project, analysis


def cut_plan(request: Request, project_id: str, max_shot_seconds: float | None = None, min_shot_seconds: float = 2.0,
             keep_prompts: bool = True, length_seconds: float | None = None) -> dict[str, Any]:
    """Shots cut to the song, capped by the project's video model clip length; nothing is written."""
    from backend_service.storyboard import cutplan

    shared = _shared()
    project = shared.get_store().load(project_id)
    variant, _ = shared._project_variant(request, "video", shared.film_model_id(request, project, "video"))
    cap, source = cutplan.clip_seconds_for(variant, project.defaults.fps, max_shot_seconds)
    # No length asked: the film's length from the Plan tab (its Length chips), so "30 s" and a long song give a 30 s cut.
    length = length_seconds if length_seconds is not None else project.plan.filmSeconds
    plan = cutplan.plan_cuts(project, cap, min_shot_seconds, keep_prompts, length)
    return {**plan, "clipSeconds": round(cap, 3), "clipSecondsSource": source,
            "videoModel": (variant or {}).get("name")}


def song_vocals(project_id: str, revision: int, stem_path: str | None, singing: bool = True,
                lead_in: float = 0.4, tail: float = 0.5) -> tuple[Any, dict[str, Any]]:
    """Song to lip-sync shots (FU-371): slice the vocal stem (or the song) at the shots and attach each slice in one
    op. With a stem the cuts between sung shots move to phrase starts (FU-607) and each slice runs on past its phrase
    (FU-609). Returns (project, summary). The slices are cut before the project lock is taken."""
    import tempfile
    import time
    from pathlib import Path

    from backend_service import lipsync_runtime
    from backend_service.storyboard import coverage as coverage_module
    from backend_service.storyboard import media, song
    from backend_service.storyboard import song_vocals as sv
    from backend_service.storyboard.ops import run_op

    store = _shared().get_store()
    project = store.load(project_id)
    if project.song is None:
        raise ValueError("This project has no song. Attach one first (Song > Attach).")
    if stem_path:
        source = song.check_source(stem_path)
        voiced = sv.voiced_frames(song.decode(source), song.SAMPLE_RATE)
    else:
        source, voiced = media.inside(store.folder(project_id), project.song.path), None
    plan = sv.plan_vocals(project, voiced, lead_in, tail)
    source_kind = "stem" if stem_path else "song"
    summary = {"source": source_kind, "attached": len(plan["items"]), "skipped": plan["skipped"],
               "snapped": plan["snapped"]}
    # Audit change 3: the run's per-shot record goes on the song in the same op, so the table outlives this answer.
    record = coverage_module.record(plan, source_kind, time.time())
    if not plan["items"]:
        project = run_op(store, project_id, revision, "set_shot_vocals", {"coverage": record})
        return project, {**summary, "coverage": coverage_module.coverage(project)}
    with tempfile.TemporaryDirectory(prefix="chaosengine-vocals-") as tmp:
        items = []
        for item in plan["items"]:
            dst = Path(tmp) / f"{item['shotId']}.wav"
            try:
                shown = item["lead"] + item["length"]
                lipsync_runtime.prepare_audio(source, dst, item["songStart"], shown + item["tail"],
                                              keep=None if item["natural"] else shown)
            except lipsync_runtime.LipSyncError as exc:
                raise ValueError(str(exc)) from exc
            items.append({"shotId": item["shotId"], "audio": str(dst), "lead": item["lead"], "length": item["length"],
                          "tail": item["tail"], "singing": singing})
        project = run_op(store, project_id, revision, "set_shot_vocals", {"items": items, "coverage": record})
    return project, {**summary, "coverage": coverage_module.coverage(project)}


# ---- routes ----
@router.post("/api/storyboard/projects/{project_id}/batches/{batch_id}/pause")
def pause_batch(project_id: str, batch_id: str) -> dict[str, Any]:
    """Stop the run after the step in progress; the batch becomes ``paused`` with its remaining steps kept."""
    from backend_service.storyboard.batch import get_batch

    batch = get_batch(batch_id)
    if batch is None or batch.project_id != project_id or batch.done.is_set():
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' is not running.")
    return {"pausing": batch.pause()}


@router.post("/api/storyboard/projects/{project_id}/batches/{batch_id}/resume")
def resume(request: Request, project_id: str, batch_id: str, body: ResumeRequest) -> dict[str, Any]:
    shared = _shared()
    batch = shared._guard(resume_batch, request, project_id, batch_id, body.revision, body.runAnyway)
    return {"batchId": batch.id, **shared._batch_info(project_id, batch.id)}


@router.post("/api/storyboard/projects/{project_id}/song")
def attach(project_id: str, body: SongRequest) -> dict[str, Any]:
    """Attach a song from the Music library or a file, analyse it and (by default) put it on the mixer."""
    shared = _shared()
    project, analysis = shared._guard(attach_song, project_id, body.revision, body.libraryId, body.path, body.title,
                                      body.addToMixer, body.lyrics)
    return {**shared._payload(project), "analysis": analysis}


@router.post("/api/storyboard/projects/{project_id}/cut-plan")
def propose_cut_plan(request: Request, project_id: str, body: CutPlanRequest) -> dict[str, Any]:
    """Shots from the song's sections and beats, in the Plan tab's shape; apply with ``apply_plan`` (replace)."""
    shared = _shared()
    return shared._guard(cut_plan, request, project_id, body.maxShotSeconds, body.minShotSeconds, body.keepPrompts,
                         body.lengthSeconds)


class SongLinesOutRequest(_Body):
    revision: int


def song_lines_out(request: Request, project_id: str, revision: int) -> tuple[Any, dict[str, Any]]:
    """B1581: the song's words out of the shots' spoken lines, with their voices and the ambience beds, and the
    lengths line fit stretched put back to the song's cut, in one op. Returns (project, what was done)."""
    from backend_service.storyboard import cutplan, song_lines
    from backend_service.storyboard.ops import run_op

    shared = _shared()
    store = shared.get_store()
    project = store.load(project_id)
    lyric = song_lines.lyric_lines(project)
    found = song_lines.summary(project)
    seconds: dict[str, float] = {}
    if project.song is not None:
        # The cut was made with the video model's clip length, or a length asked on the Song step: the model's
        # first, then the usual ones; the first plan that matches every unstretched shot gives the lengths back.
        variant, _ = shared._project_variant(request, "video", shared.film_model_id(request, project, "video"))
        model_cap, _ = cutplan.clip_seconds_for(variant, project.defaults.fps, None)
        for cap in dict.fromkeys([model_cap, cutplan.DEFAULT_CLIP_SECONDS, 3.0, 5.0, 6.0, 8.0, 10.0]):
            try:
                planned = cutplan.plan_cuts(project, cap, length_seconds=project.plan.filmSeconds)["shots"]
            except cutplan.CutPlanError:
                continue
            seconds = song_lines.cut_lengths(project, planned, lyric)
            if seconds:
                break
    project = run_op(store, project_id, revision, "song_lines_out", {"seconds": seconds})
    return project, {**found, "lengths": len(seconds), "total": round(sum(s.seconds for s in project.shots), 3)}


@router.post("/api/storyboard/projects/{project_id}/song/lines-out")
def lines_out(request: Request, project_id: str, body: SongLinesOutRequest) -> dict[str, Any]:
    """B1581: take the song's words out of the spoken lines and put the song's cut back (one Undo)."""
    shared = _shared()
    project, done = shared._guard(song_lines_out, request, project_id, body.revision)
    return {**shared._payload(project), "linesOut": done}


@router.post("/api/storyboard/projects/{project_id}/song/vocals")
def attach_song_vocals(project_id: str, body: SongVocalsRequest) -> dict[str, Any]:
    """Give each shot its slice of the song's vocal for lip sync (a stem if given), sung, with a 0.4 s lead-in."""
    shared = _shared()
    project, summary = shared._guard(song_vocals, project_id, body.revision, body.stemPath, body.singing, body.leadIn,
                                     body.tail)
    return {**shared._payload(project), "vocals": summary}


@router.get("/api/storyboard/lyrics/speech")
def lyrics_speech() -> dict[str, Any]:
    """Whether lyric captions can be timed by speech-to-text on this machine, and why not."""
    from backend_service.storyboard import lyrics

    ready, reason = lyrics.speech_status()
    return {"ready": ready, "reason": reason}


@router.post("/api/storyboard/projects/{project_id}/lyrics/transcribe")
def lyric_transcribe(project_id: str, body: LyricCaptionsRequest) -> dict[str, Any]:
    """B1569: the song's lyrics written down by the installed speech-to-text, a first draft to correct, timed as
    captions on its mixer clip from what was heard."""
    from backend_service.storyboard import lyrics

    shared = _shared()
    try:
        project, notes = shared._guard(lyrics.transcribe, shared.get_store(), project_id, body.revision, body.language)
    except HTTPException as exc:
        cause = exc.__cause__
        if isinstance(cause, lyrics.LyricsError) and cause.code:
            raise HTTPException(status_code=409, detail={"code": cause.code, "message": str(cause)}) from cause
        raise
    return {**shared._payload(project), "timing": "speech", "notes": notes}


@router.post("/api/storyboard/projects/{project_id}/lyrics/captions")
def lyric_captions(project_id: str, body: LyricCaptionsRequest) -> dict[str, Any]:
    """Time the song's lyrics as captions on its mixer clip (sections, or speech-to-text when installed)."""
    from backend_service.storyboard import lyrics

    shared = _shared()
    try:
        project, used, notes = shared._guard(lyrics.make, shared.get_store(), project_id, body.revision, body.timing,
                                             body.language)
    except HTTPException as exc:
        cause = exc.__cause__
        if isinstance(cause, lyrics.LyricsError) and cause.code:
            raise HTTPException(status_code=409, detail={"code": cause.code, "message": str(cause)}) from cause
        raise
    return {**shared._payload(project), "timing": used, "notes": notes}


class ScoreRequest(_Body):
    """Make takes of the film's music. An empty body is the stage rail's "Make the score": one take, put in at once."""

    count: Literal[1, 2, 4] = 1
    caption: str | None = Field(None, max_length=512)
    modelId: str | None = Field(None, max_length=128)
    place: bool = True


class ScorePickRequest(_Body):
    itemId: str | None = Field(None, pattern=r"^\d+_[0-9a-f]{8}$")  # None: take the music take off the lane
    revision: int | None = None


class EffectRequest(_Body):
    caption: str = Field(min_length=1, max_length=300)
    seconds: float = Field(4.0, ge=1, le=120)
    at: float = Field(0.0, ge=0, le=3600)
    modelId: str | None = Field(None, max_length=128)


@router.get("/api/storyboard/projects/{project_id}/score")
def score_status(request: Request, project_id: str) -> dict[str, Any]:
    """The film's music: the model it is made with (or the one needed), the models, length, words, takes and time."""
    from backend_service.storyboard import score

    shared = _shared()
    project = shared._guard(shared.get_store().load, project_id)
    return score.status(request.app.state.chaosengine, project)


@router.post("/api/storyboard/projects/{project_id}/score")
def make_score(request: Request, project_id: str, body: ScoreRequest | None = None) -> dict[str, Any]:
    """Make 1, 2 or 4 takes of the film's music (they wait for the music); with ``place`` the first goes on the
    music lane (one Undo step). Answers the project payload and ``made`` (the takes' library ids)."""
    from backend_service.storyboard import score

    body = body or ScoreRequest()
    shared = _shared()
    out = shared._guard(score.make, request, project_id, body.count, body.caption, body.modelId, body.place)
    return {**shared._payload(out["project"]), "made": out["made"]}


@router.post("/api/storyboard/projects/{project_id}/score/pick")
def pick_score(project_id: str, body: ScorePickRequest) -> dict[str, Any]:
    """Put a take on the music lane in place of the one there (``itemId`` None takes it off). One Undo step."""
    from backend_service.storyboard import score

    shared = _shared()
    return shared._payload(shared._guard(score.pick, project_id, body.itemId, body.revision))


@router.post("/api/storyboard/projects/{project_id}/score/write")
def write_score(request: Request, project_id: str) -> dict[str, Any]:
    """The music in words from the brief, the length and the shots, by the loaded chat model. Changes nothing."""
    from backend_service.storyboard import score

    shared = _shared()
    project = shared._guard(shared.get_store().load, project_id)
    return shared._plan_guard(score.write, request.app.state.chaosengine, project)


@router.get("/api/storyboard/projects/{project_id}/effects")
def effects_status(request: Request, project_id: str, seconds: float = 4.0) -> dict[str, Any]:
    """The effects model (or the one needed), the sound models, and the time one effect of ``seconds`` takes."""
    from backend_service.storyboard import effects

    shared = _shared()
    project = shared._guard(shared.get_store().load, project_id)
    return effects.status(request.app.state.chaosengine, project, max(1.0, min(120.0, seconds)))


@router.post("/api/storyboard/projects/{project_id}/effects")
def make_effect(request: Request, project_id: str, body: EffectRequest) -> dict[str, Any]:
    """Make one described sound and put it on the effects lane at ``at`` (one Undo step). Waits for the sound."""
    from backend_service.storyboard import effects

    shared = _shared()
    return shared._payload(shared._guard(effects.make, request, project_id, body.caption, body.seconds, body.at, body.modelId))
