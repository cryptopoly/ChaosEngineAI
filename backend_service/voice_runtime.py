"""Voice I/O: model catalogs, capabilities and settings, plus calls into the worker.

The speech models never load in the backend process. ``voice_env`` builds
the voice venv, ``voice_worker`` runs in it, ``voice_client`` talks to it;
this module decides which model and voice a request uses on this machine.
"""

from __future__ import annotations

import json
import platform
import threading
from pathlib import Path
from typing import Any

from backend_service import voice_env
from backend_service.helpers.persistence import write_json_atomic


def _platform() -> str:
    system = platform.system()
    if system == "Darwin":
        return "apple_silicon" if platform.machine() in ("arm64", "aarch64") else "macos_x86"
    if system == "Windows":
        return "windows"
    return "linux"


# ---------------------------------------------------------------------------
# Speech-to-text catalog
# ---------------------------------------------------------------------------

# One logical model per row, with a weight source per backend: mlx-whisper
# reads MLX safetensors, faster-whisper CTranslate2 conversions, parakeet-mlx
# its own MLX port. CTranslate2 sources are the repos faster-whisper itself
# maps its size names to (``faster_whisper.utils._MODELS``, 1.2.1). ``licence`` is the weights' licence (Whisper's are
# OpenAI's MIT weights; the conversions keep it); a GPU row's own ``gpu.licence`` says the same for its source.
_STT_MODELS: list[dict[str, Any]] = [
    {
        "key": "parakeet-tdt-v3",
        "licence": "CC-BY-4.0",
        "name": "Parakeet TDT 0.6B v3",
        "languages": "25 European languages",
        "default": True,
        "translate": False,
        # NVIDIA weights (CC-BY-4.0), MLX port by mlx-community.
        "sources": {"parakeet-mlx": ("mlx-community/parakeet-tdt-0.6b-v3", 2.5)},
    },
    {
        # NVIDIA's cache-aware streaming FastConformer-RNNT with language-ID
        # prompting (2026-10-23, OpenMDW-1.1 weights); MLX port and 8-bit
        # conversion by mlx-community, run through mlx-audio.
        "key": "nemotron-3.5-asr",
        "licence": "OpenMDW-1.1",
        "name": "Nemotron 3.5 ASR 0.6B",
        "languages": "40 languages, automatic detection",
        "default": False,
        "translate": False,
        "sources": {"nemotron-asr-mlx": ("mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit", 0.76)},
    },
    {
        # Cohere's open model of 2026-12-04 (Apache-2.0, 14 languages, word timings of its own). On the Mac the 8-bit
        # conversions by mlx-community run through mlx-audio 0.6.10 (not yet run on a Mac).
        "key": "cohere-transcribe-2.0",
        "licence": "Apache-2.0",
        "name": "Cohere Transcribe 2",
        "languages": "14 languages, automatic detection",
        "default": False,
        "translate": False,
        "sources": {"cohere-asr-mlx": ("mlx-community/cohere-transcribe-2.0-8bit", 2.57)},
    },
    {
        "key": "cohere-transcribe-2.0-nano",
        "licence": "Apache-2.0",
        "name": "Cohere Transcribe 2 Nano",
        "languages": "14 languages, automatic detection",
        "default": False,
        "translate": False,
        "sources": {"cohere-asr-mlx": ("mlx-community/cohere-transcribe-2.0-nano-8bit", 0.56)},
    },
    {
        "key": "whisper-large-v3-turbo",
        "licence": "MIT",
        "name": "Whisper Large v3 Turbo",
        "languages": "99 languages",
        "default": True,
        # The turbo fine-tune was not trained to translate: it answers in
        # the spoken language.
        "translate": False,
        "sources": {
            "mlx-whisper": ("mlx-community/whisper-large-v3-turbo-q4", 0.46),
            "faster-whisper": ("mobiuslabsgmbh/faster-whisper-large-v3-turbo", 1.6),
        },
        "aliases": ("large-v3-turbo", "turbo"),
    },
    {
        "key": "whisper-small",
        "licence": "MIT",
        "name": "Whisper Small",
        "languages": "99 languages",
        "default": False,
        "translate": True,
        "sources": {
            "mlx-whisper": ("mlx-community/whisper-small-mlx", 0.48),
            "faster-whisper": ("Systran/faster-whisper-small", 0.48),
        },
        "aliases": ("small",),
    },
    {
        "key": "whisper-base",
        "licence": "MIT",
        "name": "Whisper Base",
        "languages": "99 languages",
        "default": False,
        "translate": True,
        "sources": {
            "mlx-whisper": ("mlx-community/whisper-base-mlx", 0.14),
            "faster-whisper": ("Systran/faster-whisper-base", 0.15),
        },
        "aliases": ("base",),
    },
]


def _merge_gpu_rows() -> None:
    """Speech-to-text on an NVIDIA GPU (``catalog.voice_stt_cuda``): Qwen3-ASR first, a GPU source for Parakeet and
    Nemotron ASR, Granite Speech and Nemotron Transcribe last."""
    from backend_service.catalog import voice_stt_cuda as gpu  # noqa: PLC0415

    for entry in _STT_MODELS:
        extra = gpu.GPU_STT_SOURCES.get(entry["key"])
        if extra is not None:
            entry["sources"][gpu.BACKEND] = extra["source"]
            entry["gpu"] = extra["gpu"]
    _STT_MODELS[:0] = [row for row in gpu.GPU_STT_MODELS if row["key"].startswith("qwen3-asr")]
    _STT_MODELS.extend(row for row in gpu.GPU_STT_MODELS if not row["key"].startswith("qwen3-asr"))


_merge_gpu_rows()
GPU_BACKEND = "transformers-asr"


class UnknownSttModelError(ValueError):
    """The requested STT model id isn't in the catalog (HTTP 400)."""


def _lane_backends() -> tuple[str, ...]:
    if voice_env.lane() == "mlx":
        return ("parakeet-mlx", "nemotron-asr-mlx", "cohere-asr-mlx", "mlx-whisper")
    from backend_service import voice_env_asr  # noqa: PLC0415

    # The GPU models first when the speech-to-text GPU add-on is in; faster-whisper always (Whisper, and the fallback).
    return (GPU_BACKEND, "faster-whisper") if voice_env_asr.stt_gpu_ready() else ("faster-whisper",)


def _gpu_row(entry: dict[str, Any], repo: str) -> dict[str, Any]:
    """What ``voice_gpu`` checks for a GPU source: the row's name and its memory and compute needs."""
    gpu = entry.get("gpu") or {}
    return {"name": entry["name"], "repo": repo, "minVramGb": gpu.get("minVramGb"), "minComputeCap": gpu.get("minComputeCap")}


def stt_repo_allow_patterns(repo: str) -> list[str] | None:
    """The files a GPU speech-to-text row downloads from its repo (not the .nemo archive, GGUF or pictures beside
    them), else None (the whole repo, as before)."""
    for entry in _STT_MODELS:
        source = entry["sources"].get(GPU_BACKEND)
        if source is not None and source[0] == repo and entry.get("gpu", {}).get("files"):
            return [*entry["gpu"]["files"], "README.md", "LICENSE*"]
    from backend_service.catalog import voice_stt_cuda as gpu  # noqa: PLC0415

    if repo == gpu.ALIGNER["repo"]:
        return [*gpu.ALIGNER["files"], "README.md", "LICENSE*"]
    return None


def stt_repo_revision(repo: str) -> str | None:
    """The pinned Hub revision of a GPU dictation repo (a row's or the forced aligner's), else None (FU-271)."""
    from backend_service.catalog import voice_stt_cuda as gpu  # noqa: PLC0415

    if repo == gpu.ALIGNER["repo"]:
        return str(gpu.ALIGNER["revision"])
    for entry in _STT_MODELS:
        source = entry["sources"].get(GPU_BACKEND)
        if source is not None and source[0] == repo and entry.get("gpu", {}).get("revision"):
            return str(entry["gpu"]["revision"])
    return None


def aligner_snapshot() -> Path | None:
    """The downloaded forced aligner (word timings for the audio-LLM rows), or None."""
    from backend_service.catalog import voice_stt_cuda as gpu  # noqa: PLC0415

    return _hf_snapshot_path(gpu.ALIGNER["repo"])


def aligner_row() -> dict[str, Any] | None:
    """The forced aligner as the Speech to text panel's "Word timings" download (D-101), while the GPU dictation
    models are offered on this machine (the speech-to-text GPU add-on is in); None elsewhere."""
    if GPU_BACKEND not in _lane_backends():
        return None
    from backend_service.catalog import voice_stt_cuda as gpu  # noqa: PLC0415

    aligner = gpu.ALIGNER
    return {
        "key": aligner["key"],
        "id": aligner["repo"],
        "name": aligner["name"],
        "sizeGb": aligner["sizeGb"],
        "licence": aligner["licence"],
        "vramGb": aligner["vramGb"],
        "installed": aligner_snapshot() is not None,
    }


def _hf_snapshot_path(repo_id: str) -> Path | None:
    from backend_service.helpers.hf_cache_paths import _hf_repo_cache_dir, _hf_repo_snapshot_dir  # noqa: PLC0415

    pinned = stt_repo_revision(repo_id)  # a GPU row runs its pinned files when they are there, else what was downloaded
    if pinned:
        candidate = _hf_repo_cache_dir(repo_id) / "snapshots" / pinned
        if candidate.is_dir():
            return candidate
    return _hf_repo_snapshot_dir(repo_id)


def list_stt_models() -> list[dict[str, Any]]:
    """STT rows this machine can run: one per logical model, first backend that has it."""
    installed = voice_env.is_installed()
    rows: list[dict[str, Any]] = []
    for entry in _STT_MODELS:
        for backend in _lane_backends():
            source = entry["sources"].get(backend)
            if source is None:
                continue
            repo, size_gb = source
            row = {
                "id": repo,
                "key": entry["key"],
                "name": entry["name"],
                "languages": entry["languages"],
                "sizeGb": size_gb,
                "installed": _hf_snapshot_path(repo) is not None,
                "default": False,
                "translate": entry["translate"],
                "backend": backend,
                "backendInstalled": installed,
                "licence": entry.get("licence"),
            }
            if backend == GPU_BACKEND:
                from backend_service import voice_gpu  # noqa: PLC0415
                from backend_service.catalog import voice_stt_cuda as gpu_catalog  # noqa: PLC0415

                gpu = entry["gpu"]
                aligner = gpu_catalog.ALIGNER
                row.update(licence=gpu["licence"], note=gpu.get("note"), minVramGb=gpu["minVramGb"],
                           vramBasis="measured" if gpu.get("vramMeasured", True) else "estimate",
                           # Word timings need the forced aligner (the audio LLMs); Nemotron ASR only prefers it.
                           needsAligner=gpu["family"] in aligner["families"] and gpu["family"] not in aligner["optionalFor"],
                           gpuFacts=voice_gpu.facts(_gpu_row(entry, repo)))
            rows.append(row)
            break
    defaults = {e["key"] for e in _STT_MODELS if e["default"]}
    # A GPU row is the default only once it is downloaded and fits this GPU; until then Whisper stays the default.
    chosen = next(
        (r for r in rows if r["key"] in defaults
         and (r["backend"] != GPU_BACKEND or (r["installed"] and not r.get("gpuFacts")))),
        None,
    )
    if chosen is not None:
        chosen["default"] = True
    return rows


def resolve_stt_model(model_id: str | None) -> tuple[str, str]:
    """Map a catalog id, key, size alias or empty (default) onto ``(backend, repo)``.

    Anything else is refused: the id reaches loaders that also accept local
    paths, so it must never be free-form.
    """
    rows = list_stt_models()
    requested = (model_id or "").strip()
    if not requested:
        chosen = next((r for r in rows if r["default"]), rows[0] if rows else None)
        if chosen is None:
            raise RuntimeError("No speech-to-text model is available on this machine.")
        return chosen["backend"], chosen["id"]
    entry = next(
        (
            e for e in _STT_MODELS
            if requested == e["key"]
            or requested in e.get("aliases", ())
            or any(requested == src[0] for src in e["sources"].values())
        ),
        None,
    )
    if entry is None:
        raise UnknownSttModelError(f"Unknown speech-to-text model '{requested}'.")
    for backend in _lane_backends():
        source = entry["sources"].get(backend)
        if source is not None:
            return backend, source[0]
    # Parakeet on a machine without MLX: fall back to the default Whisper.
    return resolve_stt_model("")


# ---------------------------------------------------------------------------
# Text-to-speech voices (Kokoro v1.0)
# ---------------------------------------------------------------------------

_KOKORO_VOICES = (
    "af_heart af_alloy af_aoede af_bella af_jessica af_kore af_nicole af_nova af_river af_sarah af_sky "
    "am_adam am_echo am_eric am_fenrir am_liam am_michael am_onyx am_puck am_santa "
    "bf_alice bf_emma bf_isabella bf_lily bm_daniel bm_fable bm_george bm_lewis "
    "ef_dora em_alex em_santa ff_siwis hf_alpha hf_beta hm_omega hm_psi if_sara im_nicola "
    "jf_alpha jf_gongitsune jf_nezumi jf_tebukuro jm_kumo pf_dora pm_alex pm_santa "
    "zf_xiaobei zf_xiaoni zf_xiaoxiao zf_xiaoyi zm_yunjian zm_yunxi zm_yunxia zm_yunyang"
).split()

_LANGUAGES = {
    "a": ("en-US", "English (US)"),
    "b": ("en-GB", "English (UK)"),
    "e": ("es", "Spanish"),
    "f": ("fr", "French"),
    "h": ("hi", "Hindi"),
    "i": ("it", "Italian"),
    "j": ("ja", "Japanese"),
    "p": ("pt-BR", "Portuguese (Brazil)"),
    "z": ("zh", "Chinese (Mandarin)"),
}

DEFAULT_VOICE = "af_heart"
KOKORO_MISSING = "The Kokoro quick voices are not installed. Tick them under Voice > Models > Voice setup > Choose parts."

# Overall grades from the model author's VOICES.md (hexgrad/Kokoro-82M, checked 2026-11-08). Spanish and Portuguese
# voices are ungraded there and stay None. The Speak screen shortlists by these (D-67).
_KOKORO_GRADES = {
    "af_heart": "A", "af_alloy": "C", "af_aoede": "C+", "af_bella": "A-", "af_jessica": "D", "af_kore": "C+",
    "af_nicole": "B-", "af_nova": "C", "af_river": "D", "af_sarah": "C+", "af_sky": "C-",
    "am_adam": "F+", "am_echo": "D", "am_eric": "D", "am_fenrir": "C+", "am_liam": "D", "am_michael": "C+",
    "am_onyx": "D", "am_puck": "C+", "am_santa": "D-",
    "bf_alice": "D", "bf_emma": "B-", "bf_isabella": "C", "bf_lily": "D",
    "bm_daniel": "D", "bm_fable": "C", "bm_george": "C", "bm_lewis": "D+",
    "jf_alpha": "C+", "jf_gongitsune": "C", "jf_nezumi": "C-", "jf_tebukuro": "C", "jm_kumo": "C-",
    "zf_xiaobei": "D", "zf_xiaoni": "D", "zf_xiaoxiao": "D", "zf_xiaoyi": "D",
    "zm_yunjian": "D", "zm_yunxi": "D", "zm_yunxia": "D", "zm_yunyang": "D",
    "ff_siwis": "B-", "hf_alpha": "C", "hf_beta": "C", "hm_omega": "C", "hm_psi": "C", "if_sara": "C", "im_nicola": "C",
}


def _voice_addon(prefix: str) -> str | None:
    """The voice pack add-on a language needs on this lane, or None."""
    return "chinese" if prefix == "z" and voice_env.lane() == "mlx" else None


def _voice_never_available(prefix: str) -> bool:
    """Japanese can never be used on the MLX lane (its dictionary is not offered), unlike Chinese, which has an add-on."""
    return prefix == "j" and voice_env.lane() == "mlx"


def _voice_language_ready(prefix: str) -> bool:
    """mlx-audio needs extra front-ends for Japanese and Chinese."""
    if voice_env.lane() != "mlx":
        return True
    if prefix == "z":
        return "chinese" in voice_env.installed_extras()
    return prefix != "j"  # Japanese needs a 0.8 GB dictionary; not offered yet


def list_tts_voices() -> list[dict[str, Any]]:
    voices = []
    for voice_id in _KOKORO_VOICES:
        prefix, gender, name = voice_id[0], voice_id[1], voice_id[3:]
        language, language_label = _LANGUAGES[prefix]
        voices.append({
            "id": voice_id,
            "name": name.replace("_", " ").title(),
            "gender": "female" if gender == "f" else "male",
            "language": language,
            "languageLabel": language_label,
            "available": _voice_language_ready(prefix),
            "grade": _KOKORO_GRADES.get(voice_id),
            # "chinese" when the Mandarin add-on unlocks it; ``neverAvailable`` when nothing can on this lane.
            "addon": _voice_addon(prefix),
            "neverAvailable": _voice_never_available(prefix),
        })
    return voices


# ---------------------------------------------------------------------------
# Settings (``~/.chaosengine/voice/settings.json``)
# ---------------------------------------------------------------------------

DEFAULT_SETTINGS: dict[str, Any] = {
    "sttModel": "",
    "language": "",
    # Chat read-aloud: any voice ``voice_speak.list_voices`` returns that may read aloud (D-72); Kokoro by default.
    "ttsVoice": DEFAULT_VOICE,
    # Voice calls: "" means the chat voice; cloned voices are refused here (routes/voice.py, voice_chat).
    "callVoice": "",
    # What reads when the chosen chat or call voice cannot speak (D-75): any installed voice allowed for that use (a
    # cloned one only for read-aloud), "" for none. Kokoro's af_heart counts only while Kokoro is installed.
    "fallbackVoice": DEFAULT_VOICE,
    # The voice last used on the Speak screen, kept apart from the chat voice; "" until Speak has run once.
    "speakVoice": "",
    "speed": 1.0,
    "autoSend": False,
    "autoRead": False,
    # Conversation mode: silence that ends a turn, and whether speaking over
    # the model interrupts it.
    "vadSilenceMs": 700,
    "bargeIn": True,
    "idleUnloadMinutes": 10,
    # Cloned voices for programs on another computer that use the app's own token. It has no switch; agents go by the
    # tick box in Agent access instead, and unticking that clears this too (voice_clone_safety, D0311).
    "allowAgentCloning": False,
}
_SETTINGS_LOCK = threading.Lock()


def _settings_path() -> Path:
    return voice_env.VOICE_DATA_DIR / "settings.json"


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
    from backend_service.voice_client import set_speech_idle_minutes  # noqa: PLC0415

    set_speech_idle_minutes(float(settings["idleUnloadMinutes"]))
    return settings


# ---------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------

def _speech_model_ready() -> bool:
    from backend_service import voice_speak  # noqa: PLC0415

    return voice_speak.natural_voice_installed()


def get_voice_capabilities() -> dict[str, Any]:
    from backend_service import voice_env_asr  # noqa: PLC0415
    from backend_service.voice_client import worker_pid  # noqa: PLC0415

    installed = voice_env.is_installed()
    tts_data = voice_env.tts_data_installed() if installed else False
    marker = voice_env.read_marker() or {}
    lane = voice_env.lane()
    problem = voice_env.pack_problem()
    return {
        "platform": _platform(),
        "lane": lane,
        "installed": installed,
        "sttAvailable": installed,
        # Some voice can read aloud: Kokoro, or a downloaded speech model (Kokoro is optional, D-75).
        "ttsAvailable": installed and (tts_data or _speech_model_ready()),
        "ttsModelInstalled": tts_data,
        "vadAvailable": voice_env.vad_installed() if installed else False,
        "speakersAvailable": voice_env.diarize_installed() if installed else False,
        "updateAvailable": (problem is not None or bool(voice_env.missing_features())
                            or voice_env_asr.stt_gpu_outdated()),
        # What is wrong with the installed runtime, when the update puts it right; else None.
        "problem": {"code": "torch-too-new", "version": voice_env.torch_too_new(), "message": problem} if problem else None,
        "sttBackend": " + ".join(_lane_backends()) if installed else None,
        "ttsBackend": voice_env.tts_source()[0] if installed else None,
        "cuda": bool(marker.get("cuda")),
        "nvidiaGpu": voice_env.has_nvidia_gpu(),
        "extras": [
            {"id": name, "label": label, "installed": name in voice_env.installed_extras()}
            for name, (lanes, _specs, label) in voice_env.EXTRAS.items()
            if lane in lanes and (name not in ("speech-gpu", "stt-gpu") or voice_env.speech_gpu_supported()[0])
        ],
        "installedAt": marker.get("installedAt") if installed else None,
        "workerPid": worker_pid(),
        "install": voice_env.job_status(),
    }


# ---------------------------------------------------------------------------
# Work
# ---------------------------------------------------------------------------

def transcribe_file(
    path: Path,
    model_id: str | None,
    language: str | None = None,
    *,
    task: str = "transcribe",
    words: bool = False,
    speakers: bool = False,
    speaker_count: int = 0,
) -> dict[str, Any]:
    """Transcribe a file; ``speakers`` adds a speaker number to each segment.

    ``task`` "translate" gives English text (Whisper models only).
    """
    from backend_service.voice_client import stt_worker_for  # noqa: PLC0415
    from backend_service.voice_transcript import assign_speakers  # noqa: PLC0415

    backend, repo = resolve_stt_model(model_id)
    if task == "translate" and not _can_translate(repo):
        raise ValueError("This model cannot translate. Choose Whisper Small or Whisper Base.")
    if speakers and not voice_env.diarize_installed():
        raise RuntimeError("Speaker labels need a voice runtime update. Update it from Voice > Models.")
    if backend == "cohere-asr-mlx" and "cohere-asr" in voice_env.missing_features():
        raise RuntimeError("Cohere Transcribe 2 needs a voice runtime update. Update it from Voice > Models.")
    snapshot = _hf_snapshot_path(repo)
    family = _check_gpu_source(backend, repo, snapshot)
    notes: list[str] = []
    # A GPU row's word timings come from the model (Parakeet, Nemotron ASR) or from the forced aligner once it is
    # downloaded (the audio LLMs). With speaker labels the speaker turns are found first and each turn is transcribed
    # on its own, so every segment belongs to one speaker.
    turns: dict[str, Any] | None = None
    spans: list[list[float]] | None = None
    aligner: Path | None = None
    needs_aligner = False
    if family is not None:
        if words:
            from backend_service.catalog import voice_stt_cuda as gpu_catalog  # noqa: PLC0415

            uses_aligner = family in gpu_catalog.ALIGNER["families"]
            needs_aligner = uses_aligner and family not in gpu_catalog.ALIGNER["optionalFor"]
            aligner = aligner_snapshot() if uses_aligner else None
        if speakers:
            turns = diarize_file(path, speaker_count)
            spans = speaker_spans(turns["turns"])

    def run(language_code: str | None) -> dict[str, Any]:
        return stt_worker_for(backend).request(
            "transcribe",
            timeout=1800.0,
            backend=backend,
            family=family,
            source=str(snapshot or repo),
            path=str(path),
            language=language_code,
            task=task,
            # Speaker labels split segments at word boundaries (a GPU row transcribes each speaker turn instead).
            words=words if family is not None else (words or speakers),
            spans=spans,
            alignerSource=str(aligner) if aligner is not None else None,
        )

    language = language or None
    try:
        reply = run(language)
    except Exception as exc:  # noqa: BLE001 - only a rejected language is retried
        if not language or "unsupported language" not in str(exc).lower():
            raise
        notes.append(f"This model does not know the language '{language}', so it detected the language instead.")
        language = None
        reply = run(None)
    if language and not str(reply.get("text", "")).strip():
        # A language setting that does not match the audio can return nothing at all.
        retry = run(None)
        if str(retry.get("text", "")).strip():
            notes.append(f"No speech was recognised as '{language}', so the language was detected instead.")
            reply = retry
    if not str(reply.get("text", "")).strip():
        notes.append("No speech was recognised in this audio.")
    elif family is not None and words and not reply.get("wordTimings"):
        notes.append(_no_word_timings_note("aligner-missing" if needs_aligner and aligner is None
                                           else reply.get("wordsUnavailable")))
    segments = reply.get("segments", [])
    seconds = float(reply.get("seconds") or 0.0)
    if speakers:
        turns = turns or diarize_file(path, speaker_count)
        seconds += float(turns.pop("seconds", 0.0))
        segments = assign_speakers(segments, turns["turns"], reply.get("language") or language)
        if not words:
            segments = [{k: v for k, v in s.items() if k != "words"} for s in segments]
    return {
        "text": reply.get("text", ""),
        "language": reply.get("language"),
        "segments": segments,
        "durationS": reply.get("durationS"),
        "model": repo,
        "task": task,
        "seconds": round(seconds, 3),
        "note": " ".join(notes) or None,
    }


def _no_word_timings_note(reason: Any) -> str:
    """Why a GPU row gave segment times only when word timings were asked for (the Whisper models always give words)."""
    if reason == "aligner-missing":
        from backend_service.catalog import voice_stt_cuda as gpu  # noqa: PLC0415

        aligner = gpu.ALIGNER
        return (f"Word timings for this model need the forced aligner {aligner['repo']} ({aligner['sizeGb']} GB, "
                f"{aligner['licence']}): download it under Voice > Models > Speech to text > Word timings, or use a "
                "Whisper model. Segment times are given.")
    if reason == "language":
        return "The forced aligner does not speak this language, so only segment times are given; Whisper gives word timings."
    return "Word timings could not be worked out for this audio, so only segment times are given; Whisper gives word timings."


def speaker_spans(turns: list[dict[str, Any]]) -> list[list[float]]:
    """``[[start, end], ...]`` seconds: one span per run of turns by the same speaker (a short gap stays inside it)."""
    spans: list[list[float]] = []
    last = None
    for turn in sorted(turns, key=lambda t: t["start"]):
        if spans and turn["speaker"] == last:
            spans[-1][1] = max(spans[-1][1], float(turn["end"]))
        else:
            spans.append([float(turn["start"]), float(turn["end"])])
        last = turn["speaker"]
    return spans


def _check_gpu_source(backend: str, repo: str, snapshot: Path | None) -> str | None:
    """The model family of a GPU row, after checking it can run: downloaded (the ASR worker is offline and never
    fetches 2 to 68 GB inside a request) and within this GPU's memory and compute. None for other backends."""
    if backend != GPU_BACKEND:
        return None
    from backend_service import voice_gpu  # noqa: PLC0415

    entry = next(e for e in _STT_MODELS if e["sources"].get(GPU_BACKEND, ("",))[0] == repo)
    if snapshot is None:
        raise RuntimeError(f"{entry['name']} is not downloaded. Download it under Voice > Models > Speech to text.")
    problem = voice_gpu.problem(_gpu_row(entry, repo))
    if problem:
        raise RuntimeError(problem)
    return str(entry["gpu"]["family"])


def _can_translate(repo: str) -> bool:
    return any(
        entry["translate"] and any(repo == source[0] for source in entry["sources"].values()) for entry in _STT_MODELS
    )


def diarize_file(path: Path, speaker_count: int = 0) -> dict[str, Any]:
    """Speaker turns for a file (``{"turns": [...], "seconds": ...}``)."""
    from backend_service.voice_client import get_worker  # noqa: PLC0415

    models = voice_env.diarize_model_paths()
    if models is None:
        raise RuntimeError("Speaker labels need a voice runtime update. Update it from Voice > Models.")
    reply = get_worker().request(
        "diarize",
        timeout=1800.0,
        path=str(path),
        segmentation=str(models["segmentation"]),
        embedding=str(models["embedding"]),
        speakers=max(0, int(speaker_count)),
    )
    return {"turns": reply.get("turns", []), "seconds": reply.get("seconds", 0.0)}


def encode_mp3(source: Path, target: Path, comment: str | None = None) -> None:
    """``comment`` (a cloned voice's AI tag) goes into the MP3's ID3 comment."""
    from backend_service.voice_client import get_worker  # noqa: PLC0415

    get_worker().request("encode", timeout=600.0, path=str(source), out=str(target), format="mp3", comment=comment)


def synthesize(text: str, voice: str, speed: float) -> tuple[bytes, float]:
    """WAV bytes and audio length for one piece of text."""
    import base64

    from backend_service.voice_client import VoiceWorkerError, get_worker  # noqa: PLC0415

    known = {v["id"]: v for v in list_tts_voices()}
    if voice not in known:
        raise ValueError(f"Unknown voice '{voice}'.")
    if not known[voice]["available"]:
        raise ValueError(f"{known[voice]['languageLabel']} voices need an extra install on this machine.")
    if not voice_env.tts_data_installed():
        raise RuntimeError(KOKORO_MISSING)
    # mlx-audio works out the model type from the repo name, so it gets the
    # repo id (resolved from the local cache), not the snapshot folder.
    engine, source = voice_env.tts_source()
    extra = {"companions": folders} if (folders := voice_env.tts_library_folders()) else {}
    try:
        reply = get_worker().request("synthesize", timeout=300.0, engine=engine, source=source, text=text, voice=voice,
                                     speed=speed, **extra)
    except VoiceWorkerError as exc:
        # Only the English voices need PyTorch: their front-end is spaCy (American "a", British "b").
        if voice[:1] in ("a", "b") and (problem := voice_env.pack_problem()):
            raise VoiceWorkerError(f"{problem} ({exc})") from exc
        raise
    return base64.b64decode(reply["wavB64"]), float(reply.get("durationS") or 0.0)


def detect_speech(session: str, pcm_b64: str, reset: bool = False) -> list[float]:
    """Silero VAD speech probabilities for 16 kHz PCM16 audio (base64)."""
    from backend_service.voice_client import get_vad_worker  # noqa: PLC0415

    path = voice_env.vad_model_path()
    if path is None or not voice_env.vad_installed():
        raise RuntimeError("Conversation mode needs a voice runtime update. Update it from Voice > Models.")
    reply = get_vad_worker().request("vad", timeout=30.0, path=str(path), session=session, pcm=pcm_b64, reset=reset)
    return [float(p) for p in reply.get("probs", [])]
