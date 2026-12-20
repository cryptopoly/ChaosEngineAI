"""This machine's own measured decode speed for a model, from past runs.

Every chat reply records tok/s with the model's ref, path and launch
settings, and so does every benchmark run. When enough of them exist for the
model and cache strategy being previewed, their median is a better number
than any estimate.
"""
from __future__ import annotations

from statistics import median
from typing import Any, Iterable

# Short replies are dominated by per-request overhead; ignore them.
_MIN_COMPLETION_TOKENS = 32
_MIN_SAMPLES = 2
_MAX_SAMPLES = 20


def _samples(chat_sessions: Iterable[dict[str, Any]], benchmark_runs: Iterable[dict[str, Any]]):
    for session in chat_sessions or []:
        for message in session.get("messages") or []:
            metrics = message.get("metrics")
            if isinstance(metrics, dict):
                yield metrics.get("generatedAt") or "", metrics
    for run in benchmark_runs or []:
        if isinstance(run, dict):
            yield run.get("measuredAt") or "", run


_IDENTITY_FIELDS = ("modelPath", "modelRef", "canonicalRepo", "path")


def _plain_decode_speed(record: dict[str, Any], strategy: str) -> float | None:
    """The record's tok/s when it is a real plain-decode run with ``strategy`` and a long enough reply."""
    if record.get("backend") in (None, "mock"):
        return None
    if record.get("speculativeDecoding"):
        return None  # a draft model changes the speed; the preview is for plain decode
    if (record.get("cacheStrategy") or "native") != strategy:
        return None
    tok_s = record.get("tokS")
    if not isinstance(tok_s, (int, float)) or tok_s <= 0:
        return None
    if int(record.get("completionTokens") or 0) < _MIN_COMPLETION_TOKENS:
        return None
    return float(tok_s)


def _median_of_recent(matched: list[tuple[str, float]]) -> float | None:
    if len(matched) < _MIN_SAMPLES:
        return None
    matched = sorted(matched, key=lambda item: item[0], reverse=True)
    return round(median(tok for _, tok in matched[:_MAX_SAMPLES]), 1)


def measured_decode_tok_s(
    chat_sessions: Iterable[dict[str, Any]],
    benchmark_runs: Iterable[dict[str, Any]],
    *,
    model_path: str | None,
    model_repo: str | None,
    strategy: str,
) -> float | None:
    """Median tok/s of recent real runs of this model with ``strategy``, or None."""
    keys = {k for k in (model_path, model_repo) if k}
    if not keys:
        return None
    matched: list[tuple[str, float]] = []
    for when, record in _samples(chat_sessions, benchmark_runs):
        if not keys & {record.get(field) for field in _IDENTITY_FIELDS}:
            continue
        tok_s = _plain_decode_speed(record, strategy)
        if tok_s is not None:
            matched.append((str(when), tok_s))
    return _median_of_recent(matched)


def decode_speed_by_model(
    chat_sessions: Iterable[dict[str, Any]],
    benchmark_runs: Iterable[dict[str, Any]],
    *,
    strategy: str,
) -> dict[str, float]:
    """``measured_decode_tok_s`` for every model at once, keyed by each name a run was recorded under.

    One pass over the history, for callers that ask about a whole catalogue: asking per model reads every
    message of every chat once per model.
    """
    by_key: dict[str, list[tuple[str, float]]] = {}
    for when, record in _samples(chat_sessions, benchmark_runs):
        tok_s = _plain_decode_speed(record, strategy)
        if tok_s is None:
            continue
        for key in {record.get(field) for field in _IDENTITY_FIELDS}:
            if key and isinstance(key, str):
                by_key.setdefault(key, []).append((str(when), tok_s))
    speeds: dict[str, float] = {}
    for key, matched in by_key.items():
        value = _median_of_recent(matched)
        if value is not None:
            speeds[key] = value
    return speeds


def _record_bits(record: dict[str, Any]) -> int | None:
    """The KV bits a record ran with: ``cacheBits`` (chat replies), else a benchmark's ``bits`` (16 is f16)."""
    bits = record.get("cacheBits")
    if isinstance(bits, (int, float)):
        return int(bits)
    bits = record.get("bits")
    if isinstance(bits, (int, float)):
        return 0 if int(bits) >= 16 else int(bits)
    return None


def record_settings(record: dict[str, Any]) -> dict[str, Any] | None:
    """The launch settings a speed was measured at, or None for a record saved before they were kept."""
    context = record.get("contextTokens")
    if not isinstance(context, (int, float)) or context <= 0:
        return None
    vision = record.get("visionEnabled")
    moe = record.get("moeCpuLayers")
    return {
        "contextTokens": int(context),
        "cacheBits": _record_bits(record),
        "speculativeDecoding": bool(record.get("speculativeDecoding")),
        # None: the record predates the Vision setting (the projector then loaded whenever it was on disk).
        "vision": vision if isinstance(vision, bool) else None,
        "moeCpuLayers": int(moe) if isinstance(moe, (int, float)) else None,
    }


def _settings_key(settings: dict[str, Any] | None) -> tuple | None:
    if settings is None:
        return None
    return (settings["contextTokens"], settings["cacheBits"], settings["speculativeDecoding"], settings["vision"])


def measured_decode(
    chat_sessions: Iterable[dict[str, Any]],
    benchmark_runs: Iterable[dict[str, Any]],
    *,
    model_path: str | None,
    model_repo: str | None,
    strategy: str,
    current: dict[str, Any] | None = None,
    has_projector: bool = True,
) -> dict[str, Any] | None:
    """This machine's measured decode speed for the model with ``strategy``, with the settings it was measured at.

    Runs are grouped by their settings (context, KV bits, speculative decoding, vision projector). The group that
    matches ``current`` wins when it has enough runs; otherwise the most recent group with enough runs, so the
    number is always one set of settings' median and the label can say which. Returns ``{"tokS", "settings",
    "matches"}``: ``settings`` None when the runs predate the settings being kept ("settings unknown"), ``matches``
    True only when every setting equals ``current``. None when there are too few runs. Without a vision projector
    (``has_projector`` False) Vision cannot change anything, so every run counts as Vision off.
    """
    keys = {k for k in (model_path, model_repo) if k}
    if not keys:
        return None
    groups: dict[tuple | None, list[tuple[str, float, dict[str, Any] | None]]] = {}
    for when, record in _samples(chat_sessions, benchmark_runs):
        if record.get("backend") in (None, "mock"):
            continue
        if (record.get("cacheStrategy") or "native") != strategy:
            continue
        if not keys & {record.get("modelPath"), record.get("modelRef"), record.get("canonicalRepo"), record.get("path")}:
            continue
        tok_s = record.get("tokS")
        if not isinstance(tok_s, (int, float)) or tok_s <= 0:
            continue
        if int(record.get("completionTokens") or 0) < _MIN_COMPLETION_TOKENS:
            continue
        settings = record_settings(record)
        if settings is not None and not has_projector:
            settings["vision"] = False
        groups.setdefault(_settings_key(settings), []).append((str(when), float(tok_s), settings))
    usable = {key: runs for key, runs in groups.items() if len(runs) >= _MIN_SAMPLES}
    if not usable:
        return None
    current_key = _settings_key(current) if current else None
    if current_key in usable:
        chosen_key = current_key
    else:
        chosen_key = max(usable, key=lambda key: max(when for when, _, _ in usable[key]))
    runs = sorted(usable[chosen_key], key=lambda item: item[0], reverse=True)[:_MAX_SAMPLES]
    # The newest run's settings; experts in RAM is shown when it knew them and does not split the groups.
    settings = runs[0][2]
    return {
        "tokS": round(median(tok for _, tok, _ in runs), 1),
        "settings": settings,
        "matches": chosen_key is not None and chosen_key == current_key,
    }
