"""What a restart of the backend would end: replies, model loads, renders and other heavy jobs, Studio Projects' own
runs, tests, conversions, downloads and installs (SC-11). Read only: it looks at the record each of them keeps, waits
for nothing and starts nothing. A record that cannot be read is named in ``unchecked``, so the page asks instead of
taking it for idle. Work that a restart only repeats or resumes by itself (preview copies, a library scan, a kept lead
message) is not listed. ``tests/test_running_work.py`` holds every thread and child process the backend starts against
this list: a new one has to be added here or named there with its reason."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable, Iterable, Iterator
from types import ModuleType
from typing import Any

_SETUP = "backend_service.routes.setup."
# Install id -> the module and the job record it keeps, read from the module every time (some replace it at each start).
INSTALL_JOBS: dict[str, tuple[str, str]] = {
    "gpuRuntime": (_SETUP + "gpu_bundle", "_GPU_BUNDLE_JOB"),
    "PyTorch": (_SETUP + "torch_upgrade", "_UPGRADE_JOB"),
    "FFmpeg": (_SETUP + "ffmpeg", "_JOB"),
    "llama.cpp (CUDA)": (_SETUP + "llama_cuda", "_JOB"),
    "mflux": (_SETUP + "mflux", "_JOB"),
    "MTPLX": (_SETUP + "mtplx", "_JOB"),
    "Splash": (_SETUP + "splash", "_JOB"),
    "stable-diffusion.cpp": (_SETUP + "sdcpp", "_JOB"),
    "TensorFold": (_SETUP + "tensorfold_native", "_JOB"),
    "TensorFold (Python)": (_SETUP + "tensorfold", "_JOB"),
    "vLLM": (_SETUP + "vllm_venv", "_JOB"),
    "vLLM (WSL)": (_SETUP + "vllm_wsl", "_JOB"),
    "LTX-2 MLX": (_SETUP + "ltx2", "_JOB"),
    "mlx-video (Wan)": (_SETUP + "wan_install", "_WAN_INSTALL_JOB"),
    "embeddingModel": (_SETUP + "embedding_model", "_EMBEDDING_JOB"),
    "lipSyncScore": (_SETUP + "lipsync_score", "_JOB"),
    "videoUpscale": (_SETUP + "video_upscale", "_JOB"),
    "FlashVSR+": ("backend_service.video_upscale.quality_addon", "_JOB"),
    "voice": ("backend_service.voice_env", "_JOB"),
    "music": ("backend_service.music_env", "_JOB"),
    "ACE Music": ("backend_service.music_acemusic_env", "_JOB"),
    "sounds": ("backend_service.music_sound_env", "_JOB"),
    "modelMove": ("backend_service.helpers.model_move", "JOB"),
}

_ENDED = ("idle", "done", "error", "failed", "cancelled")


def _loaded(name: str) -> ModuleType | None:
    """The module when something has loaded it. None: nothing did, so nothing of it runs. A module that is gone (moved
    or renamed) raises: its work could be running under another name."""
    module = sys.modules.get(name)
    if module is None and importlib.util.find_spec(name) is None:
        raise LookupError(f"{name} does not exist")
    return module


def _install_runs(module: str, attribute: str) -> bool:
    loaded = _loaded(module)
    if loaded is None:
        return False
    job = getattr(loaded, attribute).to_dict()
    return bool(job.get("running", job["phase"] not in _ENDED and not job.get("done")))


def _other_installs() -> Iterator[str]:
    system = _loaded(_SETUP + "system_install")
    if system is not None:
        yield from (name for name, job in list(system._JOBS.items()) if job.status == "running")
    copy = _loaded("backend_service.music_weight_copy")
    if copy is not None and copy.is_running():
        yield "musicCopy"


def _package_install() -> Iterator[str]:
    """A single package installs inside its request and keeps no record: its pip is a child of this process."""
    import psutil

    for child in psutil.Process().children(recursive=True):
        try:
            words = child.cmdline()
        except psutil.Error:
            continue
        if "pip" in words and "install" in words:
            yield "pythonPackage"
            return


def _downloads(state: Any) -> Iterator[str]:
    yield from (str(item.get("repo") or "") for item in state.download_status() if item.get("state") == "downloading")
    clone = _loaded("backend_service.voice_clone")
    if clone is not None:
        from backend_service.catalog.voice_models import voice_model

        for key, job in list(clone._DOWNLOADS.items()):
            if job.get("state") == "downloading":
                yield voice_model(key)["name"]
    kokoro = _loaded("backend_service.voice_kokoro_onnx")
    if kokoro is not None and kokoro.download_status()["state"] == "downloading":
        yield "Kokoro"


def _job(kind: str, label: str = "", step: int = 0, total: int = 0) -> dict[str, Any]:
    return {"kind": kind, "label": label, "step": step, "totalSteps": total}


def _heavy_jobs() -> Iterator[dict[str, Any]]:
    from backend_service.helpers.job_queue import HEAVY_JOBS
    from backend_service.progress import BENCHMARK_PROGRESS, CONVERSION_PROGRESS, IMAGE_PROGRESS, MUSIC_PROGRESS, VIDEO_PROGRESS

    running = HEAVY_JOBS.snapshot()["running"]
    # A step of a Studio Projects run: ``_project_jobs`` names the run.
    named = {running["kind"]} if running and running["batch"] else set()
    for tracker in (IMAGE_PROGRESS, VIDEO_PROGRESS, MUSIC_PROGRESS, BENCHMARK_PROGRESS, CONVERSION_PROGRESS):
        snap = tracker.snapshot()
        if snap.get("active") and snap["kind"] not in named:
            named.add(snap["kind"])
            yield _job(snap["kind"], snap.get("runLabel") or snap.get("message") or "", snap.get("step", 0), snap.get("totalSteps", 0))
    if running and running["kind"] not in named:
        yield _job(running["kind"], running["label"])


def _project_jobs() -> Iterator[dict[str, Any]]:
    """Studio Projects' runs. Each holds the shared slot only while it makes one thing; the run goes on between them."""
    films = _loaded("backend_service.storyboard.render_adapter")
    film = films.RENDERS.current if films is not None else None
    if film is not None and not film.done.is_set():
        yield _job("filmExport", f"{film.out_path.name}, {round(film.fraction * 100)}%")
    batches = _loaded("backend_service.storyboard.batch")
    for batch in list(batches.BATCHES.values()) if batches is not None else ():
        if not batch.done.is_set():
            yield _job("shots", "", min(batch._processed + 1, len(batch.steps)), len(batch.steps))
    for kind, name, made, total in (("castPictures", "candidates", "made", "count"), ("spokenLines", "spoken", "spoken", "total"),
                                    ("ambience", "ambience", "made", "total")):
        module = _loaded(f"backend_service.storyboard.{name}")
        for run in list(module.JOBS.values()) if module is not None else ():
            if not run.done.is_set():
                of = getattr(run.job, total)
                yield _job(kind, "", min(len(getattr(run.job, made)) + 1, of), of)


def _chat_jobs(state: Any) -> Iterator[dict[str, Any]]:
    """A model being loaded, and the Keep going runs: one is still going in the pause between two of its turns."""
    loading, runtime = getattr(state, "_loading_state", None), getattr(state, "runtime", None)
    if loading is not None or getattr(runtime, "_inflight_load_key", None) is not None:
        yield _job("load", (loading or {}).get("modelName") or "")
    controller = getattr(state, "_keep_going", None)
    if controller is not None:
        from backend_service.keep_going.run import ACTIVE

        for run in list(controller._runs.values()):
            if run.state in ACTIVE:
                yield _job("keepGoing", " ".join((run.goal or "").split())[:80])


def running_work(state: Any) -> dict[str, Any]:
    from backend_service.helpers.chat_room import in_use
    from backend_service.helpers.job_queue import HEAVY_JOBS

    unchecked: list[str] = []

    def read(name: str, found: Callable[[], Iterable[Any]]) -> list[Any]:
        """What ``found`` gives up to a record it cannot read, which is named in ``unchecked`` and never taken for idle."""
        items: list[Any] = []
        try:
            for item in found():
                items.append(item)
        except Exception:  # noqa: BLE001
            unchecked.append(name)
        return items

    installs = []
    for name, (module, attribute) in INSTALL_JOBS.items():
        installs += read(name, lambda: [name] if _install_runs(module, attribute) else [])
    installs += read("installs", _other_installs)
    return {
        "replies": max(int(state.active_requests), int(in_use())),
        "jobs": read("chat", lambda: _chat_jobs(state)) + read("jobs", _heavy_jobs) + read("projects", _project_jobs),
        "waiting": sum(not ticket["batch"] for ticket in HEAVY_JOBS.snapshot()["waiting"]),
        "downloads": read("downloads", lambda: _downloads(state)),
        "installs": installs or read("pip", _package_install),
        "unchecked": unchecked,
    }
