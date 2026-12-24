"""Music API routes: catalog, runtime, estimate, progress, cancel, preload, unload and generate.

Routes are plain ``def`` so FastAPI runs them in its thread pool; the model runs in the music worker.
``generate`` takes a ``HEAVY_JOBS`` slot (kind ``music``) before the memory gate, reports progress on
``MUSIC_PROGRESS`` and saves every track into the Music Library. A Studio Cancel stops the running job
only when it is the Studio's own. Library, install and download routes are in ``routes/music_library.py``.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend_service.catalog.music_models import sound_max_seconds
from backend_service.helpers.render_need import CUDA_HOST_PEAK_GB  # noqa: F401 - kept importable from here
from backend_service.i18n import localized_detail
from backend_service.models import RunCancelRequest, RunId
from backend_service.progress import MUSIC_PROGRESS, GenerationCancelled

router = APIRouter()

_NOTES = ("C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B")
KEYS = tuple(f"{note} {mode}" for note in _NOTES for mode in ("major", "minor"))
MAX_SEED = 2**31 - 1


class MusicGenerateRequest(BaseModel):
    """Text to music. Cover, repaint and reference audio are not exposed yet (unknown fields are refused)."""

    model_config = ConfigDict(extra="forbid")

    modelId: str | None = Field(default=None, max_length=128)
    caption: str = Field(min_length=1, max_length=512)
    lyrics: str = Field(default="", max_length=4096)
    instrumental: bool = False
    seconds: float = Field(default=60, ge=10, le=600)
    variations: Literal[1, 2, 4] = 1
    bpm: int | None = Field(default=None, ge=30, le=300)
    key: str | None = Field(default=None, max_length=16)
    timeSignature: Literal[2, 3, 4, 6] | None = None
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)
    vocalLanguage: str | None = Field(default=None, pattern=r"^([a-z]{2}|yue|unknown)$")
    task: Literal["text2music"] = "text2music"
    title: str | None = Field(default=None, max_length=200)
    runId: RunId | None = None

    @field_validator("key")
    @classmethod
    def _known_key(cls, value: str | None) -> str | None:
        if value in (None, ""):
            return None
        if value not in KEYS:
            raise ValueError("key must be a note and mode such as 'A minor' or 'F# major'")
        return value

    @model_validator(mode="after")
    def _lyrics_or_instrumental(self) -> "MusicGenerateRequest":
        if not self.caption.strip():
            raise ValueError("Describe the music (caption is empty).")
        if not self.instrumental and not self.lyrics.strip():
            raise ValueError("Add lyrics, or switch Instrumental on.")
        return self


def _check_request_steps(model_id: str | None, steps: int | None, sound_default: bool) -> None:
    """Steps against the chosen row's own range, at the request edge (a 422 names the range). An unknown
    model is left to the route, which answers 400."""
    if steps is None:
        return
    from backend_service.catalog.music_models import music_variants
    from backend_service.music_runtime import check_steps, is_sound

    if model_id:
        from backend_service.helpers.music import find_music_variant

        variant = find_music_variant(model_id)
    else:
        variant = next((v for v in music_variants() if is_sound(v)), None) if sound_default else None
    if variant is not None:
        check_steps(variant, steps)


class SoundGenerateRequest(BaseModel):
    """Text to sound effect: a short clip, optionally made into a seamless loop.

    ``seconds`` is held to the widest sound model here; the chosen model's own range is checked once it is known."""

    model_config = ConfigDict(extra="forbid")

    modelId: str | None = Field(default=None, max_length=128)
    caption: str = Field(min_length=1, max_length=300)
    seconds: float = Field(default=5, ge=1, le=sound_max_seconds())
    loop: bool = False
    variations: Literal[1, 2, 4] = 1
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)
    # Diffusion steps; the chosen row's own range is checked below. Missing = the row's default.
    steps: int | None = Field(default=None, ge=1, le=1000)
    title: str | None = Field(default=None, max_length=200)
    runId: RunId | None = None

    @model_validator(mode="after")
    def _described(self) -> "SoundGenerateRequest":
        if not self.caption.strip():
            raise ValueError("Describe the sound (caption is empty).")
        _check_request_steps(self.modelId, self.steps, sound_default=True)
        return self


class MusicModelRequest(BaseModel):
    modelId: str | None = Field(default=None, max_length=128)


class MusicEstimateRequest(BaseModel):
    modelId: str | None = Field(default=None, max_length=128)
    seconds: float = Field(default=60, ge=1, le=600)
    variations: Literal[1, 2, 4] = 1
    steps: int | None = Field(default=None, ge=1, le=1000)
    # Priced with the cold start even when the model is loaded now: other renders run first and take its memory.
    cold: bool = False

    @model_validator(mode="after")
    def _steps_in_range(self) -> "MusicEstimateRequest":
        _check_request_steps(self.modelId, self.steps, sound_default=False)
        return self


def _variant_or_400(model_id: str | None, *, sung_lyrics: bool = False) -> dict[str, Any]:
    from backend_service.music_runtime import resolve_variant

    try:
        return resolve_variant(model_id, sung_lyrics=sung_lyrics)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Catalog, runtime, estimate, progress
# ---------------------------------------------------------------------------

@router.get("/api/music/catalog")
def music_catalog(request: Request) -> dict[str, Any]:
    from backend_service.helpers.music import music_model_payloads

    return {"families": music_model_payloads()}


@router.get("/api/music/runtime")
def music_runtime_status(request: Request) -> dict[str, Any]:
    from backend_service.music_runtime import capabilities

    return {"runtime": capabilities()}


def estimate_total_gb(hardware: Any) -> float:
    """The memory the strip's peak is compared with: "Peak 8.6 GB of 24 GB".

    On the CUDA lane the peak is VRAM (``estimates.cuda``), so the total is the card's memory, not system RAM
    (a 24 GB card in a 64 GB PC read "Peak 8.6 GB of 63.8 GB"). A GPU that shares system memory, and every other
    host, keeps the system total.
    """
    from backend_service import music_env

    if music_env.lane() == "cuda" and hardware.kind == "cuda" and not hardware.unified:
        return round(hardware.usable_gb, 1)
    return round(hardware.total_gb, 1)


@router.post("/api/music/estimate")
def music_estimate(request: Request, body: MusicEstimateRequest) -> dict[str, Any]:
    """The run estimate strip: time, peak memory, disk, basis, fit, and whether the queue is busy."""
    from backend_service.helpers.hardware_class import host_hardware_class
    from backend_service.helpers.job_queue import HEAVY_JOBS
    from backend_service.helpers.music_fit import music_fit
    from backend_service.music_runtime import estimate_run, loaded_model

    variant = _variant_or_400(body.modelId)
    if not float(variant.get("minSeconds") or 10) <= body.seconds <= float(variant.get("maxSeconds") or 600):
        raise HTTPException(status_code=400, detail=f"{variant['name']} makes {variant.get('minSeconds')} to "
                                                    f"{variant.get('maxSeconds')} seconds.")
    warm = not body.cold and loaded_model(variant) == variant["engineModel"]
    hardware = host_hardware_class()
    return {
        "estimate": estimate_run(variant["id"], body.seconds, body.variations, warm=warm, steps=body.steps),
        "fit": music_fit(variant, hardware),
        "totalGb": estimate_total_gb(hardware),
        "queue": HEAVY_JOBS.snapshot(),
    }


@router.get("/api/music/progress")
def music_progress() -> dict[str, Any]:
    from backend_service.helpers.job_queue import HEAVY_JOBS

    return {"progress": {**MUSIC_PROGRESS.snapshot(), **HEAVY_JOBS.run_state("music")}}


@router.post("/api/music/cancel")
def cancel_music(request: Request, body: RunCancelRequest | None = None) -> dict[str, Any]:
    """Stop the Studio's own running job (worker cancel, then a kill after 3 s) and its waiting jobs, or with a
    ``runId`` only that run."""
    from backend_service.helpers.job_queue import HEAVY_JOBS

    signalled = HEAVY_JOBS.cancel_studio("music", MUSIC_PROGRESS.request_cancel, body.runId if body else None)
    if signalled:
        request.app.state.chaosengine.add_log("music", "info", "Cancel signal sent to the running music job.")
    return {"cancelled": signalled}


# ---------------------------------------------------------------------------
# Load and unload
# ---------------------------------------------------------------------------

def _chat_aside(state: Any) -> None:
    """The chat model makes way for the XL model and, where the chat room applies (not on a graphics card of its
    own), is loaded again once the render is over, so the writer is back for Studio Projects (B1525 run fix 12)."""
    from backend_service.helpers.chat_room import for_state

    room = for_state(state)
    if not (room.applies() and room.set_aside()):
        state.runtime.unload_model("render")


def _unload_other_heavy(request: Request, why: str, chat: bool = True) -> list[str]:
    """Free chat, image and video models before the XL model (it needs 47 GB on a 64 GB Mac). With ``chat`` False
    the chat model is left to the memory gate's chat room (``helpers/chat_room.py``), which unloads it only when the
    music would not fit beside it, never during a reply, and loads it again afterwards."""
    state = request.app.state.chaosengine
    freed: list[str] = []
    for label, unload in (
        ("image", lambda: state.image_runtime.unload()),
        ("video", lambda: state.video_runtime.unload()),
        *((("chat", lambda: _chat_aside(state)),) if chat else ()),
    ):
        try:
            unload()
            freed.append(label)
        except Exception as exc:  # noqa: BLE001 - logged; the gate decides afterwards
            state.add_log("music", "warning", f"Could not unload the {label} model before {why}: {exc}")
    state.add_log("music", "info", f"Unloaded other models before {why}.")
    return freed


def _worker_http_error(exc: Exception) -> HTTPException:
    from backend_service.music_client import MusicWorkerError
    from backend_service.music_runtime import MusicNotReady

    if isinstance(exc, MusicNotReady):
        # With extras (the weight copy) the detail is the usual {message, ...} envelope, so the client
        # still shows the message and can read ``needsCopy`` (D-100).
        detail: Any = {"message": str(exc), **exc.fields} if exc.fields else str(exc)
        return HTTPException(status_code=409, detail=detail)
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, MusicWorkerError):
        return HTTPException(status_code=503, detail=f"Music generation failed: {exc}")
    return HTTPException(status_code=500, detail=f"Music generation failed: {type(exc).__name__}: {exc}")


@router.post("/api/music/preload")
def preload_music(request: Request, body: MusicModelRequest) -> dict[str, Any]:
    from backend_service.helpers.job_queue import HEAVY_JOBS
    from backend_service.music_runtime import capabilities, load

    variant = _variant_or_400(body.modelId)
    with HEAVY_JOBS.slot("music", "ui", f"load {variant['name']}"):
        if variant.get("unloadsOthers"):
            _unload_other_heavy(request, f"loading {variant['name']}")
        try:
            loaded = load(variant["id"])
        except Exception as exc:  # noqa: BLE001 - mapped to 400 / 409 / 503
            raise _worker_http_error(exc) from exc
    request.app.state.chaosengine.add_activity("Music model loaded", variant["name"])
    return {"loaded": loaded, "runtime": capabilities()}


@router.post("/api/music/unload")
def unload_music(request: Request) -> dict[str, Any]:
    from backend_service.music_runtime import MusicBusy, capabilities, unload

    try:
        result = unload()
    except MusicBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if result["stopped"]:
        request.app.state.chaosengine.add_activity(
            "Music model unloaded", "Music worker stopped", detail_key="activityText.musicWorkerStopped"
        )
    return {**result, "runtime": capabilities()}


# ---------------------------------------------------------------------------
# Generate
# ---------------------------------------------------------------------------

@router.post("/api/music/generate")
def generate_music(request: Request, body: MusicGenerateRequest) -> dict[str, Any]:
    from backend_service.helpers.job_queue import HEAVY_JOBS

    label = body.title or body.caption[:60]
    try:
        with HEAVY_JOBS.slot("music", "ui", label, run_id=body.runId):
            return generate_music_locked(request, body, source="ui")
    except GenerationCancelled:
        raise HTTPException(status_code=409, detail="cancelled") from None


def _music_memory_refusal(state: Any, variant: dict[str, Any], lane: str | None,
                          sound: bool = False, source: str | None = None) -> dict[str, Any] | None:
    """The music gate for a song or a sound. A project's or an agent's render gets the memory the chat model
    holds unless both fit comfortably (B1462). A broken memory read never blocks work."""
    from backend_service import music_runtime
    from backend_service.helpers.chat_room import make_room
    from backend_service.helpers.memory_gate import credited, gate_music_generation, snapshot_memory_signals
    from backend_service.helpers.render_need import music_terms

    def refused(credit_gb: float = 0.0) -> dict[str, Any] | None:
        resident = music_runtime.loaded_model(variant) == variant["engineModel"]
        return gate_music_generation(*credited(*snapshot_memory_signals(), credit_gb),
                                     **music_terms(variant, lane=lane, resident=resident, sound=sound))

    try:
        refusal = refused()
    except Exception as exc:  # noqa: BLE001
        state.add_log("music", "warning", f"Memory gate skipped: {exc}")
        return None
    if make_room(state, refused, source):
        refusal = refused()
    return refusal


def generate_music_locked(request: Request, body: MusicGenerateRequest, source: str = "ui") -> dict[str, Any]:
    """The model run; the caller holds the ``HEAVY_JOBS`` slot (the Studio route or an agent job)."""
    from backend_service import music_runtime
    from backend_service.music_client import MusicCancelled

    state = request.app.state.chaosengine
    variant = _variant_or_400(body.modelId, sung_lyrics=not body.instrumental and bool(body.lyrics.strip()))
    if music_runtime.is_sound(variant):
        raise HTTPException(status_code=400, detail=f"{variant['name']} makes sound effects. Use the Sounds mode.")
    try:
        music_runtime.check_text_length(variant, body.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    not_ready = music_runtime.readiness_error(variant)
    if not_ready:
        raise HTTPException(status_code=409, detail=not_ready)
    from backend_service.helpers.chat_room import SOURCES, for_state

    # A project's or an agent's music leaves the chat model to the chat room, as its pictures and clips do (B1462); on
    # a graphics card of its own the chat room does not apply, and the chat model is freed as before.
    if variant.get("unloadsOthers"):
        leave_chat = source in SOURCES and for_state(state).applies()
        _unload_other_heavy(request, f"making music with {variant['name']}", chat=not leave_chat)
    refusal = _music_memory_refusal(state, variant, music_runtime.music_env.lane(),
                                    source=source if source in SOURCES else None)
    if refusal is not None:
        state.add_log("music", "warning", f"Memory gate refused music: {refusal['code']}")
        raise HTTPException(status_code=503, detail={**localized_detail(request, refusal["message"]), "say": refusal["say"]})

    fields = {**body.model_dump(exclude={"runId"}), "model": variant["id"], "source": source}
    MUSIC_PROGRESS.begin(run_label=f"{int(body.seconds)} s · {variant['name']}", total_steps=8,
                         phase="encode", message="Starting")
    try:
        result = music_runtime.generate(fields, progress=MUSIC_PROGRESS, cancel_check=MUSIC_PROGRESS.is_cancelled)
    except MusicCancelled:
        state.add_log("music", "info", f"Music generation cancelled ({variant['name']}).")
        raise GenerationCancelled("cancelled") from None
    except Exception as exc:  # noqa: BLE001 - mapped to 400 / 409 / 503 / 500
        state.add_log("music", "error", f"Music generation failed: {type(exc).__name__}: {exc}")
        raise _worker_http_error(exc) from exc
    finally:
        MUSIC_PROGRESS.finish()
    state.add_log("music", "info", f"Made {len(result['items'])} track(s) with {variant['name']} in {result['seconds']} s.")
    state.add_activity("Music generated", f"{variant['name']} · {int(body.seconds)} s")
    return result


# ---------------------------------------------------------------------------
# Sounds (Stable Audio Open, Stable Audio 3)
# ---------------------------------------------------------------------------

def _sound_variant_or_400(model_id: str | None) -> dict[str, Any]:
    """The requested sound row, or the catalog's default sound row; a music row is refused."""
    from backend_service.catalog.music_models import music_variants
    from backend_service.music_runtime import is_sound

    if not model_id:
        found = next((v for v in music_variants() if is_sound(v)), None)
        if found is None:
            raise HTTPException(status_code=400, detail="No sound model in the catalog.")
        return found
    variant = _variant_or_400(model_id)
    if not is_sound(variant):
        raise HTTPException(status_code=400, detail=f"{variant['name']} makes music. Use the Music mode.")
    return variant


def check_sound_seconds(variant: dict[str, Any], seconds: float) -> None:
    """A 400 naming the model's own range when the clip is longer (or shorter) than that model makes."""
    low, high = float(variant.get("minSeconds") or 1), float(variant.get("maxSeconds") or sound_max_seconds())
    if not low <= seconds <= high:
        raise HTTPException(status_code=400, detail=f"{variant['name']} makes sounds of {low:g} to {high:g} seconds.")


@router.post("/api/music/sound/generate")
def generate_sound(request: Request, body: SoundGenerateRequest) -> dict[str, Any]:
    from backend_service.helpers.job_queue import HEAVY_JOBS

    label = body.title or body.caption[:60]
    try:
        with HEAVY_JOBS.slot("music", "ui", label, run_id=body.runId):
            return generate_sound_locked(request, body, source="ui")
    except GenerationCancelled:
        raise HTTPException(status_code=409, detail="cancelled") from None


def generate_sound_locked(request: Request, body: SoundGenerateRequest, source: str = "ui") -> dict[str, Any]:
    """The sound run; the caller holds the ``HEAVY_JOBS`` slot (the Studio route or an agent job)."""
    from backend_service import music_runtime
    from backend_service.music_client import MusicCancelled

    state = request.app.state.chaosengine
    variant = _sound_variant_or_400(body.modelId)
    check_sound_seconds(variant, body.seconds)
    not_ready = music_runtime.readiness_error(variant)
    if not_ready:
        raise HTTPException(status_code=409, detail=not_ready)
    from backend_service.helpers.chat_room import SOURCES

    # A project's or an agent's sound leaves the chat model to the chat room, as its music does (B1462, B1491).
    refusal = _music_memory_refusal(state, variant, music_runtime.music_sound_env.lane(), sound=True,
                                    source=source if source in SOURCES else None)
    if refusal is not None:
        state.add_log("music", "warning", f"Memory gate refused a sound: {refusal['code']}")
        raise HTTPException(status_code=503, detail={**localized_detail(request, refusal["message"]), "say": refusal["say"]})

    fields = {**body.model_dump(exclude={"runId"}), "model": variant["id"], "source": source}
    MUSIC_PROGRESS.begin(run_label=f"{body.seconds:g} s sound · {variant['name']}",
                         total_steps=int(body.steps or (variant.get("defaultSettings") or {}).get("steps") or 8),
                         phase="encode", message="Starting")
    try:
        result = music_runtime.generate_sound(fields, progress=MUSIC_PROGRESS, cancel_check=MUSIC_PROGRESS.is_cancelled)
    except MusicCancelled:
        state.add_log("music", "info", f"Sound generation cancelled ({variant['name']}).")
        raise GenerationCancelled("cancelled") from None
    except Exception as exc:  # noqa: BLE001 - mapped to 400 / 409 / 503 / 500
        state.add_log("music", "error", f"Sound generation failed: {type(exc).__name__}: {exc}")
        raise _worker_http_error(exc) from exc
    finally:
        MUSIC_PROGRESS.finish()
    state.add_log("music", "info", f"Made {len(result['items'])} sound(s) with {variant['name']} in {result['seconds']} s.")
    state.add_activity("Sound generated", f"{variant['name']} · {body.seconds:g} s")
    return result
