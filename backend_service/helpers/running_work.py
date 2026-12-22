"""What a restart of the backend would end: replies, renders and other heavy jobs, tests, conversions, downloads and
installs (SC-11). Read only: it looks at the record each of them keeps, waits for nothing and starts nothing. An error
is not swallowed, so the page that asks can say that it does not know."""

from __future__ import annotations

import sys
from typing import Any

_SETUP = "backend_service.routes.setup."
# Install id -> the module and the job record it keeps. A module nobody has loaded has no install running.
INSTALL_JOBS: dict[str, tuple[str, str]] = {
    "gpuRuntime": (_SETUP + "gpu_bundle", "_GPU_BUNDLE_JOB"),
    "PyTorch": (_SETUP + "torch_upgrade", "_UPGRADE_JOB"),
    "FFmpeg": (_SETUP + "ffmpeg", "_JOB"),
    "llama.cpp (CUDA)": (_SETUP + "llama_cuda", "_JOB"),
    "mflux": (_SETUP + "mflux", "_JOB"),
    "MTPLX": (_SETUP + "mtplx", "_JOB"),
    "Splash": (_SETUP + "splash", "_JOB"),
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
    "modelMove": ("backend_service.routes.storage", "_MOVE_JOB"),
}


def _installs() -> list[str]:
    running = []
    for name, (module, attribute) in INSTALL_JOBS.items():
        loaded = sys.modules.get(module)
        if loaded is None:
            continue
        job = getattr(loaded, attribute).to_dict()
        if job.get("running", job["phase"] != "idle" and not job.get("done")):
            running.append(name)
    system = sys.modules.get(_SETUP + "system_install")
    if system is not None:
        running += [name for name, job in list(system._JOBS.items()) if job.status == "running"]
    return running or _package_install()


def _package_install() -> list[str]:
    """A single package installs inside its request and keeps no record: its pip is a child of this process."""
    import psutil

    for child in psutil.Process().children(recursive=True):
        try:
            words = child.cmdline()
        except psutil.Error:
            continue
        if "pip" in words and "install" in words:
            return ["pythonPackage"]
    return []


def _jobs() -> tuple[list[dict[str, Any]], int]:
    """The work in progress, and how many jobs wait behind it."""
    from backend_service.helpers.job_queue import HEAVY_JOBS
    from backend_service.progress import BENCHMARK_PROGRESS, CONVERSION_PROGRESS, IMAGE_PROGRESS, MUSIC_PROGRESS, VIDEO_PROGRESS

    jobs = []
    for tracker in (IMAGE_PROGRESS, VIDEO_PROGRESS, MUSIC_PROGRESS, BENCHMARK_PROGRESS, CONVERSION_PROGRESS):
        snap = tracker.snapshot()
        if snap.get("active"):
            jobs.append({"kind": snap["kind"], "label": snap.get("runLabel") or snap.get("message") or "",
                         "step": snap.get("step", 0), "totalSteps": snap.get("totalSteps", 0)})
    queue = HEAVY_JOBS.snapshot()
    running = queue["running"]
    if running and running["kind"] not in {job["kind"] for job in jobs}:
        jobs.append({"kind": running["kind"], "label": running["label"], "step": 0, "totalSteps": 0})
    return jobs, len(queue["waiting"])


def running_work(state: Any) -> dict[str, Any]:
    from backend_service.helpers.chat_room import in_use

    jobs, waiting = _jobs()
    return {
        "replies": max(int(state.active_requests), int(in_use())),
        "jobs": jobs,
        "waiting": waiting,
        "downloads": [str(item.get("repo") or "") for item in state.download_status() if item.get("state") == "downloading"],
        "installs": _installs(),
    }
