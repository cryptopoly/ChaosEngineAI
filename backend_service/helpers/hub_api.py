"""Reads from the Hugging Face Hub for model search: one place for the HTTP call, a short cache, and the rate limit.

Anonymous callers get 500 API calls per five minutes, so every answer is kept for a while, a 429 (or an exhausted
``ratelimit`` header) stops further calls until the window resets, and a request that cannot be made raises
``HubError`` with a kind the page can explain (offline, rate limited, not found, gated).
"""
from __future__ import annotations

import re
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from typing import Any

from backend_service.helpers.hub_http import ssl_context

HUB_URL = "https://huggingface.co"
_USER_AGENT = "ChaosEngineAI"
_MAX_CACHE_ENTRIES = 256
_DEFAULT_BLOCK_SECONDS = 60.0

_lock = threading.Lock()
_cache: "OrderedDict[str, tuple[float, bytes, str]]" = OrderedDict()
_blocked_until = 0.0


class HubError(RuntimeError):
    """A Hub read that did not happen. ``kind``: offline, rate_limited, not_found, gated or error."""

    def __init__(self, kind: str, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after


def clear_cache() -> None:
    global _blocked_until
    with _lock:
        _cache.clear()
        _blocked_until = 0.0


def blocked_seconds() -> float:
    """Seconds the Hub has asked this app to wait (a 429 or an exhausted ``ratelimit`` header); 0 when free."""
    with _lock:
        return max(0.0, _blocked_until - time.monotonic())


def _rate_limited(seconds: float) -> HubError:
    wait = max(1, int(round(seconds)))
    return HubError(
        "rate_limited",
        f"Hugging Face is limiting requests from this computer. Try again in {wait} seconds, "
        "or add a Hugging Face token in Settings.",
        retry_after=float(wait),
    )


def _reset_seconds(headers: Any) -> float | None:
    """Seconds until the window resets, when the ``ratelimit`` header says no calls are left."""
    value = str(headers.get("ratelimit") or "") if headers is not None else ""
    remaining = re.search(r"\br=(\d+)", value)
    reset = re.search(r"\bt=(\d+)", value)
    if remaining and int(remaining.group(1)) == 0 and reset:
        return float(reset.group(1))
    return None


def _token() -> str:
    from backend_service.helpers.huggingface import _hf_token_value

    return _hf_token_value()


def hub_get(url: str, *, ttl: float, timeout: float = 10.0, max_bytes: int = 20_000_000) -> tuple[bytes, str]:
    """``(body, Link header)`` of ``url``. A cached answer younger than ``ttl`` is returned without a request;
    an older one is returned instead of an error when the Hub cannot be reached."""
    global _blocked_until
    token = _token()
    key = f"{'token' if token else 'anonymous'} {url}"
    now = time.monotonic()
    with _lock:
        cached = _cache.get(key)
        blocked = _blocked_until - now
    if cached is not None and now - cached[0] < ttl:
        return cached[1], cached[2]
    try:
        if blocked > 0:
            raise _rate_limited(blocked)
        headers = {"User-Agent": _USER_AGENT}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout, context=ssl_context()) as response:
                body = response.read(max_bytes)
                link = str(response.headers.get("Link") or "")
                wait = _reset_seconds(response.headers)
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                retry = str(exc.headers.get("Retry-After") or "") if exc.headers else ""
                wait = float(retry) if retry.isdigit() else (_reset_seconds(exc.headers) or _DEFAULT_BLOCK_SECONDS)
                with _lock:
                    _blocked_until = time.monotonic() + wait
                raise _rate_limited(wait) from exc
            if exc.code in (401, 403):
                raise HubError(
                    "gated",
                    "Hugging Face did not give access to this repository. It may be private, gated or renamed; "
                    "a Hugging Face token in Settings opens gated ones.",
                ) from exc
            if exc.code == 404:
                raise HubError("not_found", "Hugging Face has no such repository or file.") from exc
            raise HubError("error", f"Hugging Face answered with HTTP {exc.code}.") from exc
        except (OSError, ValueError) as exc:
            raise HubError("offline", "Hugging Face cannot be reached. Check the internet connection.") from exc
    except HubError as exc:
        if cached is not None and exc.kind in {"offline", "rate_limited", "error"}:
            return cached[1], cached[2]
        raise
    with _lock:
        if wait:
            _blocked_until = time.monotonic() + wait
        _cache[key] = (time.monotonic(), body, link)
        _cache.move_to_end(key)
        while len(_cache) > _MAX_CACHE_ENTRIES:
            _cache.popitem(last=False)
    return body, link
