"""Hugging Face release date, likes and downloads for the model rows ("Most popular" pick, row details).

Reads go through ``hub_api.hub_get``, so the Hub's rate limit is honoured. The numbers come from the public model API, are kept in ``<dataDir>/hf-stats.json`` with the date they were
fetched, and are refreshed at most once a day by a background thread. Nothing here ever waits on the network:
``load_stats`` only reads the file, and with no file (offline, first run) the rows simply carry no numbers and
the pick is not offered.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

STATS_FILENAME = "hf-stats.json"
STALE_AFTER_SECONDS = 24 * 3600
_FIELDS = ("likes", "downloads", "downloadsAllTime")
_MIN_RETRY_SECONDS = 600.0
_MAX_CONSECUTIVE_FAILURES = 3
_refresh_lock = threading.Lock()
_last_attempt = 0.0


def default_path() -> Path:
    from backend_service.app import DATA_LOCATION

    return DATA_LOCATION.data_dir / STATS_FILENAME


def load_stats(path: Path | None = None) -> dict[str, Any]:
    """``{"fetchedAt": iso | None, "repos": {repo: {likes, downloads, downloadsAllTime}}}``; never raises."""
    try:
        raw = json.loads((path or default_path()).read_text(encoding="utf-8"))
        repos = raw.get("repos")
        if isinstance(repos, dict):
            return {"fetchedAt": raw.get("fetchedAt"), "repos": repos, "unavailable": list(raw.get("unavailable") or [])}
    except Exception:
        pass
    return {"fetchedAt": None, "repos": {}}


def fetch_repo_stats(repo: str, timeout: float = 6.0) -> dict[str, Any] | None:
    """One repo's counters and release date (``createdAt``) from the Hub, or None when it cannot be read."""
    from backend_service.helpers.hub_api import HUB_URL, HubError, hub_get

    query = "expand[]=likes&expand[]=downloads&expand[]=downloadsAllTime&expand[]=createdAt"
    url = f"{HUB_URL}/api/models/{urllib.parse.quote(repo, safe='/')}?{query}"
    try:
        body, _ = hub_get(url, ttl=STALE_AFTER_SECONDS, timeout=timeout, max_bytes=1_000_000)
        data = json.loads(body.decode("utf-8"))
    except (HubError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    result: dict[str, Any] = {field: int(data.get(field) or 0) for field in _FIELDS}
    created = data.get("createdAt")
    if isinstance(created, str) and created:
        result["createdAt"] = created
    return result


def catalog_repos() -> list[str]:
    """Every Hugging Face repo the chat, image, video, music and voice catalogues list, once each."""
    from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
    from backend_service.catalog.music_models import MUSIC_MODEL_FAMILIES
    from backend_service.catalog.text_models import MODEL_FAMILIES
    from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES
    from backend_service.catalog.voice_models import VOICE_MODELS

    rows = [v for families in (MODEL_FAMILIES, IMAGE_MODEL_FAMILIES, VIDEO_MODEL_FAMILIES, MUSIC_MODEL_FAMILIES)
            for family in families for v in family.get("variants", [])]
    rows += list(VOICE_MODELS)
    return sorted({str(row.get("repo")) for row in rows if row.get("repo") and "/" in str(row.get("repo"))})


def _is_fresh(stats: dict[str, Any], repos: list[str], now: datetime) -> bool:
    try:
        age = (now - datetime.fromisoformat(str(stats["fetchedAt"]))).total_seconds()
    except Exception:
        return False
    known = set(stats["repos"]) | set(stats.get("unavailable") or [])
    return age < STALE_AFTER_SECONDS and all(repo in known for repo in repos)


def refresh_stats(
    repos: list[str],
    path: Path | None = None,
    *,
    fetch: Callable[[str], dict[str, int] | None] = fetch_repo_stats,
    now: datetime | None = None,
) -> bool:
    """Fetch ``repos`` and merge them into the file. Returns False when nothing could be fetched."""
    from backend_service.helpers import hub_api

    target = path or default_path()
    stats = load_stats(target)
    fetched: dict[str, Any] = {}
    failed: list[str] = []
    streak = 0
    for repo in repos:
        if hub_api.blocked_seconds() > 0:
            break  # the Hub asked for a pause: keep what we have, the rest comes on a later refresh
        values = fetch(repo)
        if values is None:
            failed.append(repo)
            streak += 1
            if streak >= _MAX_CONSECUTIVE_FAILURES:
                break  # offline or refusing: do not wait on every remaining repo
            continue
        streak = 0
        fetched[repo] = values
    if not fetched:
        return False
    stats["repos"].update(fetched)
    # A repo the Hub answered for no one (renamed, private) is not asked again until the next day's refresh.
    stats["unavailable"] = [repo for repo in failed if repo not in stats["repos"]] if streak == 0 else stats.get("unavailable", [])
    stats["fetchedAt"] = (now or datetime.now(timezone.utc)).isoformat()
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(stats), encoding="utf-8")
    temp.replace(target)
    return True


def refresh_in_background(repos: list[str], path: Path | None = None) -> bool:
    """Start a daemon thread that refreshes stale stats. Returns True when a thread was started.

    Skipped when the file is fresh, when the Hub is switched off (``HF_HUB_OFFLINE``) or when a refresh is
    already running.
    """
    repos = [repo for repo in dict.fromkeys(repos) if repo]
    if not repos or os.environ.get("HF_HUB_OFFLINE") == "1" or "PYTEST_CURRENT_TEST" in os.environ:
        return False
    target = path or default_path()
    global _last_attempt
    if _is_fresh(load_stats(target), repos, datetime.now(timezone.utc)):
        return False
    if time.monotonic() - _last_attempt < _MIN_RETRY_SECONDS and _last_attempt:
        return False
    if not _refresh_lock.acquire(blocking=False):
        return False

    _last_attempt = time.monotonic()

    def run() -> None:
        try:
            refresh_stats(repos, target)
        except Exception:
            logger.debug("Hugging Face stats refresh failed", exc_info=True)
        finally:
            _refresh_lock.release()

    threading.Thread(target=run, name="hf-stats-refresh", daemon=True).start()
    return True
