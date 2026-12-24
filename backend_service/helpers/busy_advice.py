"""Tell the user when the machine is busy before they start a chat or load a model.

A heavy job (image, video, music, voice, Storyboard batch) already holds the GPU and a large share
of memory. Chat is not in the heavy-job queue, so it starts anyway; it then shares the GPU and every
token is slower. This module turns the running jobs, the footprint of the model about to be used and
the memory figures into one of three verdicts:

* ``ok``     nothing running and the model fits.
* ``slower`` a job is running: the work will share the GPU and be slower, but it fits.
* ``risky``  the estimated combined peak is over 90% of RAM: the message says what to unload or wait for.

A chat model loaded now is not counted when the model asked about replaces it (``reclaimable_gb``): loading
unloads it first. Image, video and audio models and other apps stay, so they count.

It never refuses. Hard refusals stay with ``memory_gate``. The combined peak is an estimate: the
larger of memory in use now and the running jobs' own peaks, plus the new model's footprint.
"""

from __future__ import annotations

from typing import Any

from backend_service.helpers.said import beside, said

RISKY_SHARE = 0.9

# Peak memory of a running job when the job row carries no figure of its own (``peakGb``). Rough
# catalog medians for Apple Silicon; only used when it is larger than what the machine already uses.
DEFAULT_JOB_PEAK_GB = {"image": 12.0, "video": 24.0, "music": 10.0, "voice": 4.0}

# The sentences (``said``); the page words them from ``busyText``. Heavy jobs run one at a time, so only the sentences
# about one job are here: the plural ones below are for a caller that names several, and go out in English alone.
SENTENCES = {
    "slower": "The machine is busy: {job} is running and uses about {used:.1f} GB of {total:.1f} GB RAM. "
              "Chat shares the GPU with the job, so expect slower tokens until it finishes.",
    "riskyJob": "{peak}: a {job} is running. Wait for it to finish or cancel it, "
                "or unload a model you are not using, before continuing.",
    "risky": "{peak}. Unload a model you are not using or close other apps before continuing.",
    "peak": "Estimated peak {gb:.1f} GB of {total:.1f} GB RAM",
    "peakWithModel": "Estimated peak {gb:.1f} GB of {total:.1f} GB RAM ({model:.1f} GB for this model plus {rest:.1f} GB "
                     "in use by other apps and models that stay loaded)",
    "jobNamed": '{job} "{label}"',
    "jobFrom": "{job} ({source})",
    "image": "image job",
    "video": "video job",
    "music": "music job",
    "voice": "voice job",
    "ui": "Studio",
    "agent": "agent",
    "storyboard": "Storyboard",
}
_KINDS = ("image", "video", "music", "voice")
_SOURCES = ("ui", "agent", "storyboard")


def _one(value: float) -> str:
    return f"{value:.1f}"


def describe_job(job: dict[str, Any]) -> str:
    """'video job "Harbour: s2 clip" (Storyboard)'."""
    kind, source = str(job.get("kind") or "heavy"), str(job.get("source") or "")
    label = str(job.get("label") or "").strip()
    text = said(SENTENCES, kind) if kind in _KINDS else f"{kind} job"
    if label:
        text = said(SENTENCES, "jobNamed", job=text, label=label)
    if source:
        text = said(SENTENCES, "jobFrom", job=text, source=said(SENTENCES, source) if source in _SOURCES else source)
    return text


def job_peak_gb(job: dict[str, Any]) -> float:
    value = job.get("peakGb")
    if isinstance(value, (int, float)) and value > 0:
        return float(value)
    return DEFAULT_JOB_PEAK_GB.get(str(job.get("kind") or ""), 8.0)


def busy_advice(
    running_jobs: list[dict[str, Any]],
    chat_model_footprint_gb: float | None,
    total_gb: float,
    available_gb: float,
    reclaimable_gb: float = 0.0,
) -> dict[str, Any]:
    """The verdict for starting chat work now. ``chat_model_footprint_gb`` is 0 or None for a resident model;
    ``reclaimable_gb`` is the memory of the chat models a new load unloads first, left out of what is in use."""
    footprint = float(chat_model_footprint_gb) if chat_model_footprint_gb and chat_model_footprint_gb > 0 else 0.0
    reclaim = max(0.0, float(reclaimable_gb or 0.0)) if footprint else 0.0
    in_use = max(0.0, total_gb - available_gb - reclaim) if total_gb > 0 else 0.0
    job_peaks = sum(job_peak_gb(job) for job in running_jobs)
    combined = footprint + max(in_use, job_peaks)
    jobs = [{"kind": j.get("kind"), "label": j.get("label") or "", "source": j.get("source") or ""} for j in running_jobs]
    base: dict[str, Any] = {
        "jobs": jobs,
        "combinedPeakGb": round(combined, 1),
        "totalGb": round(total_gb, 1),
        "availableGb": round(available_gb, 1),
        "footprintGb": round(footprint, 1),
        "reclaimableGb": round(reclaim, 1),
    }
    one = describe_job(running_jobs[0]) if len(running_jobs) == 1 else None
    named = one or " and ".join(describe_job(j) for j in running_jobs)
    risky = total_gb > 0 and combined > RISKY_SHARE * total_gb
    if risky:
        lead = (
            said(SENTENCES, "peakWithModel", gb=combined, total=total_gb, model=footprint, rest=combined - footprint)
            if footprint
            else said(SENTENCES, "peak", gb=combined, total=total_gb)
        )
        if one:
            advice = said(SENTENCES, "riskyJob", peak=lead, job=one)
        elif running_jobs:
            advice = (
                f"{lead}: {named} are running. Wait for it to finish or cancel it, "
                "or unload a model you are not using, before continuing."
            )
        else:
            advice = said(SENTENCES, "risky", peak=lead)
        return {"level": "risky", "message": advice, **beside(advice), **base}
    if running_jobs:
        used = max(in_use, job_peaks)
        message = said(SENTENCES, "slower", job=one, used=used, total=total_gb) if one else (
            f"The machine is busy: {named} are running and uses about {_one(used)} GB of {_one(total_gb)} GB RAM. "
            "Chat shares the GPU with the jobs, so expect slower tokens until it finishes."
        )
        return {"level": "slower", "message": message, **beside(message), **base}
    return {"level": "ok", "message": "", **base}


def running_jobs_now() -> list[dict[str, Any]]:
    """The running heavy job, if any (read-only; waiting jobs do not use memory yet)."""
    from backend_service.helpers.job_queue import HEAVY_JOBS

    running = HEAVY_JOBS.snapshot().get("running")
    return [running] if running else []


def current_advice(chat_model_footprint_gb: float | None = None, reclaimable_gb: float = 0.0) -> dict[str, Any] | None:
    """Advice from the live queue and memory; None when it cannot be read. Never raises."""
    try:
        import psutil

        from backend_service.helpers.memory_gate import available_memory_gb

        memory = psutil.virtual_memory()
        total_gb = memory.total / (1024 ** 3)
        available = available_memory_gb(memory.total, memory.available)
        return busy_advice(running_jobs_now(), chat_model_footprint_gb, total_gb, available, reclaimable_gb)
    except Exception:  # noqa: BLE001 - advice must never block a chat
        return None
