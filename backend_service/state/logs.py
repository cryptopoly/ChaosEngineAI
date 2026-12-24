"""Log + activity buffers for ChaosEngineState.

Extracted from the monolithic ``state.py`` as part of the v0.8.0 refactor.
The public surface (``state.logs``, ``state.activity``, ``state.add_log``,
``state.subscribe_logs``, ``state.unsubscribe_logs``, ``state.add_activity``)
is preserved by the facade in ``state/__init__.py``.

Two ring buffers:
- ``logs`` — system / runtime / chat / server entries; max 120, polled by
  ``GET /api/server/logs/stream`` for the in-app log panel.
- ``activity`` — user-visible event ticker for the dashboard widget; max 60,
  shorter and curated for "what happened recently".

Subscribers register a ``queue.Queue`` via ``subscribe_logs()`` and get
every new log entry pushed to it. The streaming SSE endpoint owns the
queue's lifecycle and unsubscribes in its ``finally`` clause; ``put_nowait``
silently drops entries on a full queue rather than blocking the writer.
"""

from __future__ import annotations

import queue as _queue_mod
import time
from collections import deque
from typing import Any


# The titles the Dashboard shows in the app's language: English -> key in ``activityText`` of the ``dashboard`` texts.
# A call of ``add_activity`` needs no ``title_key`` for these; a new title gets a line here (tests/test_activity_texts.py).
ACTIVITY_TITLES = {
    "Model loaded": "modelLoaded",
    "Model unloaded": "modelUnloaded",
    "Warm model unloaded": "warmModelUnloaded",
    "Model converted": "modelConverted",
    "Model not loaded again": "modelNotLoadedAgain",
    "Benchmark completed": "benchmarkCompleted",
    "Chat session created": "chatCreated",
    "Chat session forked": "chatForked",
    "Thread updated": "threadUpdated",
    "Chat completion": "chatCompletion",
    "Settings updated": "settingsUpdated",
    "Image model loaded": "imageModelLoaded",
    "Image model unloaded": "imageModelUnloaded",
    "Video model loaded": "videoModelLoaded",
    "Video model unloaded": "videoModelUnloaded",
    "Music model loaded": "musicModelLoaded",
    "Music model unloaded": "musicModelUnloaded",
    "Music generated": "musicGenerated",
    "Sound generated": "soundGenerated",
    "Image generated": "imageGenerated",
    "Image upscaled": "imageUpscaled",
    "Video generated": "videoGenerated",
    "Lip-sync clip generated": "lipsyncGenerated",
    "Music model files copied": "musicFilesCopied",
}


def _time_label() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class LogManager:
    """Owns the two ring buffers + subscriber list."""

    def __init__(self, *, log_capacity: int = 120, activity_capacity: int = 60) -> None:
        self.logs: deque[dict[str, Any]] = deque(maxlen=log_capacity)
        self.activity: deque[dict[str, Any]] = deque(maxlen=activity_capacity)
        self._subscribers: list[_queue_mod.Queue] = []

    def add_log(self, source: str, level: str, message: str) -> None:
        entry = {
            "ts": _time_label(),
            "source": source,
            "level": level,
            "message": message,
        }
        self.logs.appendleft(entry)
        for q in self._subscribers:
            try:
                q.put_nowait(entry)
            except _queue_mod.Full:
                pass

    def subscribe(self) -> _queue_mod.Queue:
        q: _queue_mod.Queue = _queue_mod.Queue(maxsize=200)
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: _queue_mod.Queue) -> None:
        try:
            self._subscribers.remove(q)
        except ValueError:
            pass

    def add_activity(
        self,
        title: str,
        detail: str,
        *,
        title_key: str | None = None,
        detail_key: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Push an entry onto the dashboard activity ring.

        ``title`` + ``detail`` carry the canonical English copy and remain
        the fallback when no i18n metadata is available. ``title_key`` /
        ``detail_key`` are dot-paths inside the frontend ``dashboard``
        namespace (e.g. ``"activity.libraryScan.title"``). ``payload`` is
        the ICU MessageFormat variable bag (e.g. ``{"count": 34}``). The
        frontend dashboard widget uses the keys + payload when present
        and falls back to ``title`` / ``detail`` otherwise.
        """
        entry: dict[str, Any] = {
            "time": "Now",
            # Seconds since the epoch, so the Dashboard can say "2 min ago" (SHELL-17).
            "at": time.time(),
            "title": title,
            "detail": detail,
        }
        if not title_key and title in ACTIVITY_TITLES:
            title_key = f"activityText.{ACTIVITY_TITLES[title]}"
        if title_key:
            entry["titleKey"] = title_key
        if detail_key:
            entry["detailKey"] = detail_key
        if payload:
            entry["payload"] = payload
        self.activity.appendleft(entry)
