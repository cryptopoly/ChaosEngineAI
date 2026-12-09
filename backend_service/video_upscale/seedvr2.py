"""SeedVR2 3B on a Mac (a row of the fast add-on's list, engine ``seedvr2-mlx``): the backend's side of a job.

``pipeline.run_job`` plans the segments, keeps the manifest, checks every segment's frame count and muxes the original
sound, as for every tier. Only the runner differs: ``runner()`` turns each ``pipeline.segment_request`` into a worker
request (``worker_request``) and sends it to ``seedvr2_worker.py``, which runs in the image tool's own Python
(``~/.chaosengine/mflux-venv``, mflux 0.24 carries the model) with the model loaded and reuses
``quality_worker.process_segment`` for the ffmpeg decode and encode. The model works one frame at a time at the
result's short side, so a segment needs no warm-up frames and no padding to a grid.
"""

from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

from backend_service.catalog.video_upscale_models import find_model
from backend_service.video_upscale import addon, pipeline

MODEL_ID = "seedvr2-3b-mlx"
MIN_SIDE = 64
# Frames held as 8-bit pictures at the result's size while a segment runs: 200 at 1280 x 1024.
SEGMENT_PIXEL_BUDGET = 200 * 1280 * 1024
MIN_SEGMENT_FRAMES = 8
_SEGMENT_TIMEOUT_S = 12 * 3600.0
_WORKER_STALL_S = 900.0  # the first load (7 GB) sends no step, and one frame at 4K takes 15 s or more
_WORKER_HARD_CANCEL_S = 30.0
_WORKER_LOG = Path.home() / ".chaosengine" / "logs" / "video-upscale-seedvr2-worker.log"
_WORKER_SCRIPT = Path(__file__).resolve().with_name("seedvr2_worker.py")


def segment_frames(width: int, height: int, fps: str, seconds: float = pipeline.SEGMENT_SECONDS) -> int:
    by_pixels = SEGMENT_PIXEL_BUDGET // max(1, int(width) * int(height))
    by_time = max(1, round(seconds * pipeline.fps_value(fps)))
    return max(1, min(by_time, max(MIN_SEGMENT_FRAMES, by_pixels)))


def worker_request(req: dict[str, Any]) -> dict[str, Any]:
    width, height = int(req["width"]), int(req["height"])
    if min(width, height) < MIN_SIDE:
        raise ValueError(f"SeedVR2 needs at least {MIN_SIDE} pixels on each side of the result.")
    row = find_model(MODEL_ID) or {}
    decode = pipeline.decode_command(req)
    encode = pipeline.encode_command(req, (width, height), Path(req["output"]))
    return {"decode": decode, "encode": encode, "warmup": 0, "frames": int(req["frames"]), "last": bool(req["last"]),
            "src_width": int(req["src_width"]), "src_height": int(req["src_height"]), "width": width,
            "height": height, "pad_width": width, "pad_height": height, "fps": str(req["fps"]),
            "output": str(req["output"]), "weights": str(addon.weights_folder(row)) if row else ""}


_WORKER: Any = None
_WORKER_LOCK = threading.Lock()


def _worker_env() -> dict[str, str]:
    from backend_service.inference._utils import _isolated_child_env  # noqa: PLC0415

    return _isolated_child_env({"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})


def worker_command() -> list[str]:
    return [str(addon.mflux_python()), "-I", str(_WORKER_SCRIPT)]


def worker() -> Any:
    global _WORKER
    from backend_service.warm_worker_client import WarmWorker  # noqa: PLC0415

    with _WORKER_LOCK:
        if _WORKER is None:
            _WORKER = WarmWorker(name="video-upscale-seedvr2", kind="upscale", command=worker_command, env=_worker_env,
                                 log_path=_WORKER_LOG, hard_cancel_after_s=_WORKER_HARD_CANCEL_S)
        return _WORKER


def release_worker(reason: str = "unloaded") -> bool:
    """Stop the worker if it idles (it holds about 18 GB between jobs)."""
    return _WORKER.stop_if_idle(reason) if _WORKER is not None else False


def runner(send: Callable[..., dict[str, Any]] | None = None) -> Callable[..., dict[str, Any]]:
    """A ``pipeline.run_job`` runner for SeedVR2. ``send`` replaces the warm worker's ``request`` (tests)."""
    from backend_service.warm_worker_client import WarmWorkerCancelled, WarmWorkerError  # noqa: PLC0415

    def run(req: dict[str, Any], on_frames: Callable[[int], None], is_cancelled: Callable[[], bool]) -> dict[str, Any]:
        def on_event(event: dict[str, Any]) -> None:
            if event.get("event") == "step":
                on_frames(int(event.get("step") or 0))

        call = send or worker().request
        try:
            return call("generate", timeout=_SEGMENT_TIMEOUT_S, stall_s=_WORKER_STALL_S, on_event=on_event,
                        cancel_check=is_cancelled, job=f"us-{uuid.uuid4().hex[:12]}", **worker_request(req))
        except WarmWorkerCancelled as exc:
            raise pipeline.Cancelled("cancelled") from exc
        except WarmWorkerError as exc:
            raise RuntimeError(f"SeedVR2 failed: {exc}") from exc

    return run
