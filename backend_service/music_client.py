"""Backend side of the music worker: ``warm_worker_client.WarmWorker`` with the music packs and time limits.

One worker per backend, and one for sounds. ``status`` and ``cancel`` reach the worker while a ``generate``
is running. A request that does not answer in time kills the worker (``generate``:
the model's own run estimate times ``SAFETY_FACTOR`` plus its cold start, so a slower Mac or the XL model is
not cut off). A stall watchdog kills sooner when no stage or step event has come for the current stage's
limit (``stall_limits``; generous for VAE decode, which sends none). Cancel is two-step: the cancel flag first, and if the
job has not ended 3 s later (it is in VAE decode, which has no hook) the worker is killed. The worker is
stopped after ``idle_minutes`` without use, which frees all of its memory.
"""

from __future__ import annotations

import atexit
import contextlib
import threading
from pathlib import Path
from typing import Any, Iterator

from backend_service import music_env
from backend_service.warm_worker_client import WarmWorker, WarmWorkerCancelled, WarmWorkerError

_WORKER_SCRIPT = Path(__file__).with_name("music_worker.py")
HARD_CANCEL_AFTER_S = 3.0


class MusicWorkerError(WarmWorkerError):
    """The worker failed a request, timed out or could not start."""


class MusicCancelled(WarmWorkerCancelled):
    """The job was cancelled (cooperatively or by stopping the worker)."""


SAFETY_FACTOR = 4.0  # the estimates come from an M4 Max; a slower Mac may take several times as long
_BASE_S = 30.0
# ACE Music's estimate is its makers' figure for an M5 Max; an M2 took 19 times that, 5 s per second of song. Its own
# rule (``music_acemusic_client.STALL_S`` without an event) ends a song that hangs, so the total only has to be generous.
ACEMUSIC_S_PER_AUDIO_S = 20.0
STALL_DEFAULT_S = 180.0  # load, encode, diffusion steps and write all send events well inside this


def _estimate(model: str | None, seconds: float, variations: int, steps: int | None = None) -> tuple[float, float, dict[str, Any]]:
    """(warm wall seconds, cold-start seconds, the catalog row)."""
    from backend_service.music_runtime import estimate_run, resolve_variant

    run = estimate_run(model, seconds, variations, warm=False, steps=steps)
    return run["seconds"] - run["coldStartSeconds"], run["coldStartSeconds"], resolve_variant(model)


def generate_timeout_s(seconds: float, variations: int, model: str | None = None, steps: int | None = None) -> float:
    """How long a ``generate`` may take in all before the worker is killed: estimate x safety + cold start."""
    from backend_service.helpers.music import is_acemusic

    warm, cold, variant = _estimate(model, seconds, variations, steps)
    work = SAFETY_FACTOR * warm
    if is_acemusic(variant):
        work = max(work, ACEMUSIC_S_PER_AUDIO_S * float(seconds) * max(1, int(variations)))
    return round(_BASE_S + work + cold, 1)


def stall_limits(seconds: float, variations: int, model: str | None = None, steps: int | None = None) -> dict[str, float]:
    """Seconds without any event before a ``generate`` counts as stuck, per stage.

    ``load`` covers a model load inside the job (and the time before the first event); ``decode`` is the
    VAE decode, which sends no events and grows with the audio length; every other stage sends events.
    """
    _, cold, variant = _estimate(model, seconds, variations, steps)
    decode = float(variant["estimates"].get("vaeSecondsPerAudioSecond") or 0.1) * float(seconds) * max(1, int(variations))
    return {
        "load": round(max(STALL_DEFAULT_S, SAFETY_FACTOR * cold + 60.0), 1),
        "decode": round(max(STALL_DEFAULT_S, SAFETY_FACTOR * decode + 60.0), 1),
        "default": STALL_DEFAULT_S,
    }


class MusicWorker(WarmWorker):
    """One worker process. ``pack`` is the module that owns its venv (``music_env`` by default, or
    ``music_sound_env`` for the sounds worker): it provides ``is_installed``, ``venv_python`` and ``worker_env``."""

    error = MusicWorkerError
    cancelled = MusicCancelled

    def __init__(self, pack: Any = music_env, log_name: str = "worker.log", label: str = "music") -> None:
        self._pack = pack
        super().__init__(
            name=label,
            kind="music",
            command=lambda: [str(pack.venv_python()), str(_WORKER_SCRIPT)],
            env=lambda: pack.worker_env(),
            log_path=music_env.MUSIC_DATA_DIR / log_name,
            hard_cancel_after_s=HARD_CANCEL_AFTER_S,
            cwd=music_env.MUSIC_DATA_DIR,
            keep_warm_policy=False,  # ``music_runtime.free_idle_worker`` frees it for other work
        )

    def _ensure_started(self) -> None:
        if not self.running() and not self._pack.is_installed():
            raise MusicWorkerError(f"The {self.name} pack is not installed. Install it from Music and Audio > Models.")
        super()._ensure_started()

    @contextlib.contextmanager
    def job(self) -> Iterator[None]:
        """Busy from a job's load to its end, so nothing stops the worker between the two requests."""
        with self._pending_lock:
            self._heavy += 1
        try:
            yield
        finally:
            with self._pending_lock:
                self._heavy -= 1


_WORKER: MusicWorker | None = None
_WORKER_LOCK = threading.Lock()


def get_worker() -> MusicWorker:
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is None:
            _WORKER = MusicWorker()
            atexit.register(_WORKER.stop)
        return _WORKER


_SOUND_WORKER: MusicWorker | None = None


def get_sound_worker() -> MusicWorker:
    """The sounds worker: the same worker script in the sounds venv (``music_sound_env``)."""
    global _SOUND_WORKER
    with _WORKER_LOCK:
        if _SOUND_WORKER is None:
            from backend_service import music_sound_env

            _SOUND_WORKER = MusicWorker(pack=music_sound_env, log_name="sound-worker.log", label="sounds")
            atexit.register(_SOUND_WORKER.stop)
        return _SOUND_WORKER
