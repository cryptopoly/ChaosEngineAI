"""Music runtime: settings, run estimates, load / unload, and one generation into the Music Library.

The model never loads in the backend: ``music_env`` builds the venv, ``music_worker`` runs in it,
``music_client`` talks to it. This module decides which catalog row a request uses, checks the pack and
weights are ready, mirrors the weights into the checkpoints layout, maps the worker's stages onto the
``MUSIC_PROGRESS`` phases (load, encode, compose, decode, save), tags each FLAC (D-34 switch
``musicEmbedTag``) and moves it into the library. An ACE Music row runs the same way on its own pack and
service (``music_acemusic_env``, ``music_acemusic_client``). ``estimate_run`` reads only the catalog row's
``estimates`` table.
"""

from __future__ import annotations

import json
import random
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

from backend_service import music_acemusic_env, music_env, music_sound_env, music_weight_copy
from backend_service.helpers.music import host_cuda_figures, is_acemusic
from backend_service.helpers.persistence import write_json_atomic

# Worker stage -> progress phase the Music Studio shows.
STAGE_PHASES = {"load": "load", "encode": "encode", "diffusion": "compose", "decode": "decode", "write": "save"}
PHASE_MESSAGES = {
    "load": "Loading the model",
    "encode": "Reading the prompt",
    "compose": "Composing",
    "decode": "Decoding audio",
    "save": "Saving",
}
LOAD_TIMEOUT_S = 300.0
ACEMUSIC_LOAD_MESSAGE = "Loading the model. The first start prepares it for this GPU, which takes 2 to 20 minutes."
MAX_SEED = 2**31 - 1

DEFAULT_SETTINGS: dict[str, Any] = {"idleUnloadMinutes": 10, "outputDirectory": ""}
_SETTINGS_LOCK = threading.Lock()


class MusicNotReady(RuntimeError):
    """The pack, the weights or a required pack is missing (HTTP 409 with the fix in the message).

    ``fields`` carries machine-readable extras (the weight-copy facts: ``needsCopy``, ``fileCount``,
    ``totalBytes``, ``source``, ``target``) that the route puts next to the message.
    """

    def __init__(self, message: str, fields: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.fields: dict[str, Any] = dict(fields or {})


# ---------------------------------------------------------------------------
# Settings (``<music data>/settings.json``) and the D-34 switch (app settings)
# ---------------------------------------------------------------------------

def _settings_path() -> Path:
    return music_env.MUSIC_DATA_DIR / "settings.json"


def load_settings() -> dict[str, Any]:
    settings = dict(DEFAULT_SETTINGS)
    try:
        stored = json.loads(_settings_path().read_text(encoding="utf-8"))
        if isinstance(stored, dict):
            settings.update({k: v for k, v in stored.items() if k in DEFAULT_SETTINGS})
    except (OSError, ValueError):
        pass
    return settings


def save_settings(patch: dict[str, Any]) -> dict[str, Any]:
    with _SETTINGS_LOCK:
        settings = load_settings()
        settings.update({k: v for k, v in patch.items() if k in DEFAULT_SETTINGS and v is not None})
        write_json_atomic(_settings_path(), settings)
    from backend_service.music_client import get_worker

    from backend_service.music_client import get_sound_worker

    from backend_service.music_acemusic_client import get_service

    for worker in (get_worker(), get_sound_worker(), get_service()):
        worker.idle_minutes = float(settings["idleUnloadMinutes"])
    return settings


def embed_tag_enabled() -> bool:
    """D-34: the machine-generated tag is on unless the user switched ``musicEmbedTag`` off."""
    try:
        from backend_service import app as app_module

        return bool(app_module._load_settings(app_module.SETTINGS_PATH).get("musicEmbedTag", True))
    except Exception:  # noqa: BLE001 - an unreadable settings file keeps the default (on)
        return True


# ---------------------------------------------------------------------------
# Catalog rows and estimates
# ---------------------------------------------------------------------------

def resolve_variant(model_id: str | None, *, sung_lyrics: bool = False) -> dict[str, Any]:
    """The row for ``model_id``; with none, the default: ACE Music V1 Flash for a song with lyrics
    (``sung_lyrics``) when it can run now, else ACE-Step 1.5 turbo (D0284)."""
    from backend_service.helpers.music import LYRIC_SONG_VARIANT_ID, default_music_variant, find_music_variant

    if not model_id:
        if sung_lyrics:
            lyric = find_music_variant(LYRIC_SONG_VARIANT_ID)
            if lyric is not None and readiness_error(lyric) is None:
                return lyric
        return default_music_variant()
    variant = find_music_variant(model_id)
    if variant is None:
        raise ValueError(f"Unknown music model '{model_id}'.")
    return variant


def _wall_seconds(points: list[list[float]], seconds: float) -> float:
    """Linear interpolation over ``(audio seconds, wall seconds)``; proportional outside the table."""
    table = sorted((float(a), float(w)) for a, w in points)
    if seconds <= table[0][0]:
        return table[0][1] * seconds / table[0][0]
    for (a0, w0), (a1, w1) in zip(table, table[1:]):
        if seconds <= a1:
            return w0 + (w1 - w0) * (seconds - a0) / (a1 - a0)
    (a0, w0), (a1, w1) = table[-2], table[-1]
    return w1 + (w1 - w0) / (a1 - a0) * (seconds - a1)


def steps_options(variant: dict[str, Any]) -> dict[str, Any] | None:
    """The row's ``stepsOptions`` (``min``, ``max``, ``presets``), or ``None`` when steps are not a setting."""
    return variant.get("stepsOptions") or None


def default_steps(variant: dict[str, Any]) -> int | None:
    value = (variant.get("defaultSettings") or {}).get("steps")
    return int(value) if value else None


def check_steps(variant: dict[str, Any], steps: int | None) -> int | None:
    """``steps`` inside the row's range (``ValueError`` naming the range otherwise); ``None`` stays ``None``."""
    if steps is None:
        return None
    options = steps_options(variant)
    if not options:
        raise ValueError(f"{variant['name']} does not have a steps setting.")
    low, high = int(options["min"]), int(options["max"])
    if not low <= int(steps) <= high:
        raise ValueError(f"{variant['name']} takes {low} to {high} steps.")
    return int(steps)


def estimate_run(model: str | None, seconds: float, variations: int = 1, warm: bool = True,
                 steps: int | None = None) -> dict[str, Any]:
    """Time, peak memory and disk for one run, from the row's ``estimates`` table only.

    On a row with ``stepsOptions`` the denoising part of the measured time scales with ``steps`` over the steps it
    was measured at (the row's default); cold start and the VAE decode do not. A non-default step count turns the
    basis into ``estimated`` (``basisNote`` says from what).
    """
    variant = resolve_variant(model)
    est = variant["estimates"]
    cuda = host_cuda_figures(variant) if music_env.lane() == "cuda" else {}
    if cuda.get("wallSecondsAt"):
        est = {**est, **cuda}  # measured on an NVIDIA GPU: its own times, peak (VRAM) and cold start
    count = max(1, int(variations))
    # A fixed-window row (Stable Audio) works on its whole window whatever length is asked: full cost always.
    length = max(float(a) for a, _ in est["wallSecondsAt"]) if est.get("fixedWindow") else float(seconds)
    per_clip = _wall_seconds(est["wallSecondsAt"], length)
    basis = est.get("basis", "estimated")
    note = None
    measured_steps = default_steps(variant)
    chosen = int(steps) if steps is not None else None
    if chosen is not None and steps_options(variant) and measured_steps and chosen != measured_steps:
        fixed = min(float(est.get("vaeSecondsPerAudioSecond") or 0.0) * length, 0.5 * per_clip)
        per_clip = fixed + (per_clip - fixed) * chosen / measured_steps
        basis, note = "estimated", f"Estimated from the measured run at {measured_steps} steps."
    wall = per_clip * count
    cold = 0.0 if warm else float(est.get("coldStartSeconds") or 0.0)
    return {
        "model": variant["id"],
        "seconds": round(wall + cold, 1),
        "coldStartSeconds": round(cold, 1),
        "warm": warm,
        "peakGb": est.get("peakGb"),
        "idleGb": est.get("idleGb"),
        "writesMb": round(float(est.get("outputMbPerMinute") or 0.0) * float(seconds) / 60.0 * count, 1),
        "modelDiskGb": est.get("diskGb"),
        "basis": basis,
        "basisNote": note,
        "steps": chosen if chosen is not None else measured_steps,
        "measuredOn": est.get("measuredOn"),
        "lane": music_env.lane(),
    }


# ---------------------------------------------------------------------------
# Readiness, load, unload
# ---------------------------------------------------------------------------

def is_sound(variant: dict[str, Any]) -> bool:
    """A sound-effects row (Stable Audio Open or Stable Audio 3): its own pack, worker and library kind."""
    return variant.get("kind") == "sound"


def _worker_for(variant: dict[str, Any]) -> Any:
    from backend_service.music_acemusic_client import get_service
    from backend_service.music_client import get_sound_worker, get_worker

    if is_acemusic(variant):
        return get_service()
    return get_sound_worker() if is_sound(variant) else get_worker()


def _load_timeout(variant: dict[str, Any]) -> float:
    from backend_service.music_acemusic_client import LOAD_TIMEOUT_S as acemusic_timeout

    return acemusic_timeout if is_acemusic(variant) else LOAD_TIMEOUT_S


def _load_message(variant: dict[str, Any]) -> str:
    return ACEMUSIC_LOAD_MESSAGE if is_acemusic(variant) and music_env.lane() == "cuda" else PHASE_MESSAGES["load"]


def readiness_error(variant: dict[str, Any]) -> str | None:
    """The plain reason this row cannot run now, with the fix; ``None`` when it can."""
    from backend_service.helpers.music import find_music_variant, weights_source

    if is_sound(variant):
        reason = music_sound_env.lane_unavailable_reason()
        if reason:
            return reason
        if not music_sound_env.is_installed():
            return "The sounds pack is not installed. Install it from Music and Audio > Models."
        if weights_source(variant) is None:
            return (f"{variant['name']} is not downloaded yet ({variant['sizeGb']:.1f} GB). Accept its licence on "
                    "Hugging Face, then download it from Music and Audio > Models.")
        if not music_sound_env.text_encoder_ready(variant):
            return f"{variant['name']} is missing its text encoder. Download the model again from Music and Audio > Models."
        return None
    if is_acemusic(variant):
        reason = music_acemusic_env.lane_unavailable_reason()
        if reason:
            return reason
        if not music_acemusic_env.is_installed():
            return "The ACE Music pack is not installed. Install it from Music and Audio > Models."
        if weights_source(variant) is None:
            return f"{variant['name']} is not downloaded yet ({variant['sizeGb']:.1f} GB). Download it from Music and Audio > Models."
        return None
    reason = music_env.lane_unavailable_reason()
    if reason:
        return reason
    if not music_env.is_installed():
        return "The music pack is not installed. Install it from Music and Audio > Models."
    if weights_source(variant) is None:
        return f"{variant['name']} is not downloaded yet ({variant['sizeGb']:.1f} GB). Download it from Music and Audio > Models."
    for repo in variant.get("requires") or []:
        needed = find_music_variant(repo)
        if needed is not None and weights_source(needed) is None:
            return f"{variant['name']} also needs {needed['name']}. Download it from Music and Audio > Models."
    return None


def _prepare(variant: dict[str, Any]) -> None:
    from backend_service.catalog.music_models import music_variants

    error = readiness_error(variant)
    if error:
        raise MusicNotReady(error)
    if is_acemusic(variant):
        free_idle_worker(None, variant["name"], keep="acemusic")
        return
    if music_weight_copy.is_running():
        raise MusicNotReady("The music model files are still being copied. Wait for the copy to finish.")
    try:
        music_env.prepare_checkpoints(music_variants())
    except music_env.WeightCopyNotice as exc:
        raise MusicNotReady(str(exc), exc.fields) from exc
    if is_sound(variant):
        if not music_sound_env.prepare_text_encoder(variant):
            raise MusicNotReady(f"{variant['name']} could not set up its text encoder. Download the model again.")
        free_idle_worker(None, variant["name"], keep="sound")
    else:
        free_idle_worker(None, variant["name"], keep="music")


def worker_status(variant: dict[str, Any] | None = None) -> dict[str, Any] | None:
    from backend_service.music_client import get_worker

    return (_worker_for(variant) if variant else get_worker()).status()


def _status_for_job(worker: Any) -> dict[str, Any] | None:
    """The worker's status at the start of a job. The job holds the one heavy slot, so a worker that does not answer
    is stuck, not busy with another job: it is stopped, and the job's load starts a fresh one."""
    status = worker.status()
    if status is None:
        worker.stop()
    return status


def loaded_model(variant: dict[str, Any] | None = None) -> str | None:
    status = worker_status(variant)
    return str(status["model"]) if status and status.get("model") else None


def load(model_id: str | None) -> dict[str, Any]:
    variant = resolve_variant(model_id)
    _prepare(variant)
    worker = _worker_for(variant)
    with worker.job():  # busy while its process still starts
        reply = worker.request("load", timeout=_load_timeout(variant), engine=variant["engine"],
                               model=variant["engineModel"], lm=None)
    return {"model": variant["id"], "engineModel": variant["engineModel"], "loadSeconds": reply.get("load_s"),
            "footprintGb": reply.get("footprint_gb"), "stepHook": reply.get("step_hook"), "device": reply.get("device")}


class MusicBusy(RuntimeError):
    """Unload was asked while a model load or a generation runs (the caller should cancel first)."""


def unload() -> dict[str, Any]:
    """Stop the worker: process exit frees all of its memory (an in-process unload leaves about 1 GB).

    Refused with ``MusicBusy`` while a load or a generation runs: killing the worker then would end that
    job as a failure, not a cancel.
    """
    from backend_service.music_client import get_sound_worker, get_worker

    from backend_service.music_acemusic_client import get_service

    workers = (get_worker(), get_sound_worker(), get_service())
    if any(worker.busy() for worker in workers):
        raise MusicBusy("Music or a sound is being made, or a model is loading. Cancel it first, then unload.")
    stopped = [worker.stop_if_idle() for worker in workers]  # a job can start while another worker is being stopped
    return {"stopped": any(stopped)}


def free_idle_worker(state: Any = None, why: str = "another job", keep: str | None = None) -> bool:
    """Stop idle music, sounds and ACE Music workers so another job gets the memory (``keep`` names one to leave running)."""
    from backend_service import music_acemusic_client, music_client

    stopped = False
    for name, worker in (("music", music_client._WORKER), ("sound", music_client._SOUND_WORKER),
                         ("acemusic", music_acemusic_client._SERVICE)):
        if name == keep or worker is None or not worker.stop_if_idle():
            continue
        stopped = True
        if state is not None:
            state.add_log("music", "info", f"Stopped the idle {name} worker to free memory for {why}.")
    return stopped


def capabilities() -> dict[str, Any]:
    from backend_service.music_acemusic_client import get_service
    from backend_service.music_client import get_sound_worker, get_worker

    worker = get_worker()
    sound_worker = get_sound_worker()
    sound_status = sound_worker.status() if sound_worker.running() else None
    status = worker.status() if worker.running() else None
    service = get_service()
    service_status = service.status() if service.running() else None
    return {
        "acemusic": {
            "lane": music_acemusic_env.lane(),
            "unavailableReason": music_acemusic_env.lane_unavailable_reason(),
            "unavailableCode": music_acemusic_env.lane_unavailable_code(),
            "installed": music_acemusic_env.is_installed(),
            "engine": "acemusic",
            "engineVersion": music_acemusic_env.ENGINE_VERSION,
            "workerRunning": service.running(),
            "loadedModel": (service_status or {}).get("model"),
            "busy": (service_status or {}).get("busy"),
            "footprintGb": (service_status or {}).get("footprint_gb"),
            "install": music_acemusic_env.job_status(),
        },
        "sound": {
            "lane": music_sound_env.lane(),
            "unavailableReason": music_sound_env.lane_unavailable_reason(),
            "unavailableCode": music_sound_env.lane_unavailable_code(),
            "installed": music_sound_env.is_installed(),
            "engine": "stableaudio",
            "engineVersion": music_sound_env.ENGINE_VERSION,
            "workerRunning": sound_worker.running(),
            "loadedModel": (sound_status or {}).get("model"),
            "busy": (sound_status or {}).get("busy"),
            "footprintGb": (sound_status or {}).get("footprint_gb"),
            "install": music_sound_env.job_status(),
        },
        "lane": music_env.lane(),
        "unavailableReason": music_env.lane_unavailable_reason(),
        "unavailableCode": music_env.lane_unavailable_code(),
        "installed": music_env.is_installed(),
        "engine": "acestep",
        "engineVersion": music_env.ENGINE_VERSION,
        "engineRef": music_env.ACE_REF,
        "workerPid": worker.pid,
        "workerRunning": worker.running(),
        "loadedModel": (status or {}).get("model"),
        "busy": (status or {}).get("busy"),
        "footprintGb": (status or {}).get("footprint_gb"),
        "idleUnloadMinutes": worker.idle_minutes,
        "embedTag": embed_tag_enabled(),
        "libraryDir": str(music_env.library_dir()),
        "settings": load_settings(),
        "install": music_env.job_status(),
    }


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def _encoder_label(variant: dict[str, Any]) -> str:
    from backend_service.helpers.system_hardware import _resolve_app_version

    if is_sound(variant):
        return f"ChaosEngineAI {_resolve_app_version()} / {variant['name']} ({music_sound_env.engine_version(variant)})"
    if is_acemusic(variant):
        return f"ChaosEngineAI {_resolve_app_version()} / {variant['name']} ({music_acemusic_env.ENGINE_VERSION})"
    return f"ChaosEngineAI {_resolve_app_version()} / ACE-Step 1.5 ({music_env.ENGINE_VERSION}, {variant['engineModel']})"


def _item_title(request: dict[str, Any], index: int) -> str | None:
    """The person's title for a track or sound ("(2)" and so on when several variations are made), or None."""
    title = " ".join(str(request.get("title") or "").split()) or None
    if title and int(request.get("variations") or 1) > 1:
        title = f"{title} ({index + 1})"
    return title


def _save_track(track: dict[str, Any], index: int, variant: dict[str, Any], request: dict[str, Any],
                reply: dict[str, Any], tag: bool) -> dict[str, Any]:
    from backend_service import music_library
    from backend_service.helpers.audio_metadata import embed_flac_tags
    from backend_service.helpers.system_hardware import _resolve_app_version

    path = Path(str(track["path"]))
    title = _item_title(request, index)
    tagged = False
    if tag or title:
        tagged = embed_flac_tags(path, None if not tag else {
            "appVersion": _resolve_app_version(),
            "model": variant["id"],
            "modelName": variant["name"],
            "engine": music_acemusic_env.ENGINE_VERSION if is_acemusic(variant) else f"acestep {music_env.ENGINE_VERSION}",
            "seed": track.get("seed"),
            "durationSeconds": track.get("duration_s"),
            "bpm": request.get("bpm"),
            "key": request.get("key"),
            "prompt": request.get("caption"),
            "instrumental": bool(request.get("instrumental")),
            "variation": index + 1 if int(request.get("variations") or 1) > 1 else None,
        }, _encoder_label(variant), title) and tag
    return music_library.create({
        "exportDir": load_settings().get("outputDirectory"),
        "title": title,
        "caption": request.get("caption"),
        "lyrics": "" if request.get("instrumental") else request.get("lyrics"),
        "model": variant["id"],
        "modelName": variant["name"],
        "engine": variant["engine"],
        "licence": licence_note(variant) if is_acemusic(variant) else None,
        "seed": track.get("seed"),
        "durationS": track.get("duration_s"),
        "sampleRate": track.get("sample_rate"),
        "channels": track.get("channels"),
        "bpm": request.get("bpm"),
        "key": request.get("key"),
        "instrumental": bool(request.get("instrumental")),
        "variation": index + 1,
        "jobSeconds": reply.get("seconds"),
        "peakFootprintGb": reply.get("peak_footprint_gb"),
        "source": request.get("source") or "ui",
        "tagged": tagged,
    }, path, ".flac")


def check_text_length(variant: dict[str, Any], request: dict[str, Any]) -> None:
    """A row with ``textMax`` takes that many characters in the description and the lyrics together."""
    limit = int(variant.get("textMax") or 0)
    lyrics = "" if request.get("instrumental") else str(request.get("lyrics") or "")
    if limit and len(str(request.get("caption") or "")) + len(lyrics) > limit:
        raise ValueError(f"{variant['name']} reads at most {limit} characters in the description and lyrics together. "
                         "Shorten one of them.")


def _save_all(save: Callable[..., dict[str, Any]], variant: dict[str, Any], request: dict[str, Any],
              reply: dict[str, Any], tag: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The library items of a finished run, and the tracks the library could not take, which are kept to be saved again.
    A film or an agent works with the items, so with none at all it gets the error."""
    from backend_service.music_library import TrackNotSaved

    items: list[dict[str, Any]] = []
    unsaved: list[dict[str, Any]] = []
    failed: TrackNotSaved | None = None
    for index, track in enumerate(reply.get("tracks") or []):
        try:
            items.append(save(track, index, variant, request, reply, tag))
        except TrackNotSaved as exc:
            unsaved.append(exc.item)
            failed = exc
    if failed and not items and (request.get("source") or "ui") != "ui":
        raise failed
    return items, unsaved


def generate(
    request: dict[str, Any],
    *,
    progress: Any = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run one text-to-music request; returns the saved library items, the seed and the timings.

    ``request`` keys: model, caption, lyrics, instrumental, seconds, variations, bpm, key, seed,
    vocalLanguage (of the lyrics, when known), timeSignature, title, source. ``progress`` is a ``ProgressTracker``.
    """
    from backend_service import music_library
    from backend_service.music_client import generate_timeout_s, stall_limits

    variant = resolve_variant(request.get("model"))
    if is_sound(variant):
        raise ValueError(f"{variant['name']} makes sound effects. Use the Sounds mode, not the music request.")
    check_text_length(variant, request)
    _prepare(variant)
    worker = _worker_for(variant)
    seed = request.get("seed")
    seed = int(seed) if seed is not None else random.randint(0, MAX_SEED)
    seconds = float(request["seconds"])
    variations = int(request.get("variations") or 1)

    def on_event(event: dict[str, Any]) -> None:
        if progress is None:
            return
        if event.get("event") == "stage":
            phase = STAGE_PHASES.get(str(event.get("stage")), str(event.get("stage")))
            progress.set_phase(phase, PHASE_MESSAGES.get(phase, ""))
        elif event.get("event") == "step":
            progress.set_step(int(event.get("step") or 0), int(event.get("total") or 0))
        elif event.get("event") == "device" and event.get("device") == "cpu":
            progress.set_warning("cpu-fallback" if event.get("fallback") else "cpu")

    with worker.job():
        status = _status_for_job(worker)
        if not status or status.get("model") != variant["engineModel"]:
            if progress is not None:
                progress.set_phase("load", _load_message(variant))
            worker.request("load", timeout=_load_timeout(variant), cancel_check=cancel_check, engine=variant["engine"],
                           model=variant["engineModel"], lm=None)
        job = f"mus_{uuid.uuid4().hex[:12]}"
        out_dir = music_env.tmp_dir() / job
        defaults = variant.get("defaultSettings") or {}
        try:
            reply = worker.request(
                "generate",
                timeout=generate_timeout_s(seconds, variations, variant["id"]),
                stall_limits=stall_limits(seconds, variations, variant["id"]),
                on_event=on_event,
                cancel_check=cancel_check,
                job=job,
                engine=variant["engine"],
                model=variant["engineModel"],
                task="text2music",
                caption=request.get("caption") or "",
                lyrics="[Instrumental]" if request.get("instrumental") else (request.get("lyrics") or ""),
                instrumental=bool(request.get("instrumental")),
                vocal_language=request.get("vocalLanguage") or "unknown",  # ACE-Step's own default
                seconds=seconds,
                bpm=request.get("bpm"),
                key=request.get("key"),
                time_signature=request.get("timeSignature"),
                seed=seed,
                variations=variations,
                steps=int(defaults.get("steps") or 8),
                shift=float(defaults.get("shift") or 3.0),
                planner=False,
                write_score=bool(defaults.get("writeScore")),  # ACE Music only: the score before the song
                src_audio=None,
                reference_audio=None,
                cover_strength=None,
                repaint=None,
                out_dir=str(out_dir.resolve()),
                format="flac24",
                normalize_peak_db=defaults.get("normalizePeakDb", -1.0),
            )
            if progress is not None:
                progress.set_phase("save", PHASE_MESSAGES["save"])
            tag = embed_tag_enabled()
            items, unsaved = _save_all(_save_track, variant, request, reply, tag)
        finally:
            music_library.clear_run_folder(out_dir)
    return {
        "items": items,
        "unsaved": unsaved,
        "seed": seed,
        "jobId": job,
        "model": variant["id"],
        "seconds": reply.get("seconds"),
        "timings": reply.get("timings") or {},
        "peakFootprintGb": reply.get("peak_footprint_gb"),
    }


# ---------------------------------------------------------------------------
# Sound effects (Stable Audio Open): same worker protocol, its own worker and library kind
# ---------------------------------------------------------------------------

def licence_note(variant: dict[str, Any]) -> str:
    """The one line written into a sound's tags and library item: licence name and the attribution."""
    licence = variant.get("licence") or {}
    attribution = licence.get("attribution")
    return f"{licence.get('name', 'Unknown licence')}" + (f"; {attribution}" if attribution else "")


def _save_sound(track: dict[str, Any], index: int, variant: dict[str, Any], request: dict[str, Any],
                reply: dict[str, Any], tag: bool) -> dict[str, Any]:
    from backend_service import music_library
    from backend_service.helpers.audio_metadata import embed_flac_tags
    from backend_service.helpers.system_hardware import _resolve_app_version

    path = Path(str(track["path"]))
    count = int(request.get("variations") or 1)
    reply_steps = request.get("steps") or default_steps(variant)
    title = _item_title(request, index)
    tagged = False
    if tag or title:
        tagged = embed_flac_tags(path, None if not tag else {
            "appVersion": _resolve_app_version(),
            "kind": "sound",
            "model": variant["id"],
            "modelName": variant["name"],
            "engine": music_sound_env.engine_version(variant),
            "seed": track.get("seed"),
            "steps": reply_steps,
            "durationSeconds": track.get("duration_s"),
            "prompt": request.get("caption"),
            "loop": bool(request.get("loop")),
            "licence": licence_note(variant),
            "variation": index + 1 if count > 1 else None,
        }, _encoder_label(variant), title) and tag
    return music_library.create({
        "exportDir": load_settings().get("outputDirectory"),
        "kind": "sound",
        "title": title,
        "caption": request.get("caption"),
        "model": variant["id"],
        "modelName": variant["name"],
        "engine": "stableaudio",
        "seed": track.get("seed"),
        "steps": reply_steps,
        "durationS": track.get("duration_s"),
        "sampleRate": track.get("sample_rate"),
        "channels": track.get("channels"),
        "loop": bool(request.get("loop")),
        "licence": licence_note(variant),
        "variation": index + 1,
        "jobSeconds": reply.get("seconds"),
        "peakFootprintGb": reply.get("peak_footprint_gb"),
        "source": request.get("source") or "ui",
        "tagged": tagged,
    }, path, ".flac")


def generate_sound(
    request: dict[str, Any],
    *,
    progress: Any = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run one text-to-sound request; returns the saved library items, the seed and the timings.

    ``request`` keys: model, caption, seconds, loop, variations, seed, title, source.
    """
    from backend_service import music_library
    from backend_service.music_client import generate_timeout_s, get_sound_worker, stall_limits

    variant = resolve_variant(request.get("model"))
    if not is_sound(variant):
        raise ValueError(f"{variant['name']} makes music. Use the Music mode, not the sound request.")
    _prepare(variant)
    worker = get_sound_worker()
    seed = request.get("seed")
    seed = int(seed) if seed is not None else random.randint(0, MAX_SEED)
    seconds = float(request["seconds"])
    variations = int(request.get("variations") or 1)
    defaults = variant.get("defaultSettings") or {}
    steps = check_steps(variant, request.get("steps")) or int(defaults.get("steps") or 8)
    request = {**request, "steps": steps}

    def on_event(event: dict[str, Any]) -> None:
        if progress is None:
            return
        if event.get("event") == "stage":
            phase = STAGE_PHASES.get(str(event.get("stage")), str(event.get("stage")))
            progress.set_phase(phase, PHASE_MESSAGES.get(phase, ""))
        elif event.get("event") == "step":
            progress.set_step(int(event.get("step") or 0), int(event.get("total") or 0))

    with worker.job():
        status = _status_for_job(worker)
        if not status or status.get("model") != variant["engineModel"]:
            if progress is not None:
                progress.set_phase("load", PHASE_MESSAGES["load"])
            worker.request("load", timeout=LOAD_TIMEOUT_S, cancel_check=cancel_check, engine=variant["engine"],
                           model=variant["engineModel"], lm=None)
        job = f"snd_{uuid.uuid4().hex[:12]}"
        out_dir = music_env.tmp_dir() / job
        try:
            reply = worker.request(
                "generate",
                timeout=generate_timeout_s(seconds, variations, variant["id"], steps),
                stall_limits=stall_limits(seconds, variations, variant["id"], steps),
                on_event=on_event,
                cancel_check=cancel_check,
                job=job,
                engine=variant["engine"],
                model=variant["engineModel"],
                task="text2sound",
                caption=request.get("caption") or "",
                seconds=seconds,
                loop=bool(request.get("loop")),
                seed=seed,
                variations=variations,
                steps=steps,
                cfg_scale=float(defaults.get("cfgScale") or 1.0),
                sampler=str(defaults.get("sampler") or "pingpong"),
                out_dir=str(out_dir.resolve()),
                format="flac24",
                normalize_peak_db=defaults.get("normalizePeakDb", -1.0),
            )
            if progress is not None:
                progress.set_phase("save", PHASE_MESSAGES["save"])
            tag = embed_tag_enabled()
            items, unsaved = _save_all(_save_sound, variant, request, reply, tag)
        finally:
            music_library.clear_run_folder(out_dir)
    return {
        "items": items,
        "unsaved": unsaved,
        "seed": seed,
        "jobId": job,
        "model": variant["id"],
        "seconds": reply.get("seconds"),
        "timings": reply.get("timings") or {},
        "peakFootprintGb": reply.get("peak_footprint_gb"),
    }
