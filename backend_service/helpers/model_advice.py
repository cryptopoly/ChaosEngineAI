"""The recommended model for a job on one computer, from the catalogue's quality ranks (``catalog.advice``).

The pick is the best-ranked model that fits comfortably (fit ``fits``, judged on the whole machine, so with the
chat model unloaded). It depends on the machine only: never on what is open or free now, on a saved Hugging Face
token, or on whether live Hub data arrived. When nothing ranked fits comfortably, the best-ranked model that is a tight fit is picked and
marked ``tight``; when the pick fits but a better-ranked model is a tight fit, the pick names it (``better``). A rank with
no independent comparison (``thin``) never replaces a better-ranked model that is a tight fit (``_choose``).
One rank is one model in several builds, best quality first. A build that is a tight fit gives way to a later one that
fits comfortably, unless it is also the quicker of the two by times known for this kind of computer: then it is the
pick, marked ``tight`` (``_quicker_build``). Giving up quality buys room or speed; here it would cost both quality and
time (Qwen-Image-2.1 on a 64 GB Mac: 8-bit 340 s a picture, 4-bit 520 s). A time that is not known changes nothing.
A ``faster`` pick is added when a lower-ranked model that fits takes a third of the time or
less, by times known for this kind of computer only. A model limited to some territories is picked only once the user confirmed its licence statement (D0287), and a licence that limits or forbids commercial use is
named with the pick. Nothing here names a model: the ranks are data.

When no ranked model runs here, the newest model that can do the job and runs is picked instead, marked ``thin`` with
a line that says there is no ranking for it (``_stand_in``): a job has no pick only when nothing can do it.

A model whose engine is missing and cannot be installed from the app is never picked; one whose engine the app
installs is, and the pick carries what is missing (``engineMissing``, from ``helpers.engine_presence``).

Rows are the catalogue payload dicts the screens already get (``fit``, ``availableLocally`` or ``installed``, the
time figures), so the advice always agrees with the fit badge beside it.
"""

from __future__ import annotations

from typing import Any, Iterable

from backend_service.catalog.advice import ADVICE_JOBS, UNRANKED, UNRANKED_ABLE, UNRANKED_NEWEST
from backend_service.helpers.fit import _release_key

FASTER_FACTOR = 3.0  # a faster pick must take at most a third of the best pick's time


def jobs_for(kind: str) -> list[str]:
    return [job for job, spec in ADVICE_JOBS.items() if spec["kind"] == kind]


def _installed(row: dict[str, Any]) -> bool:
    if "installed" in row:
        return bool(row["installed"])
    return bool(row.get("availableLocally")) and not row.get("missingRequires")


def _timed_off_nvidia(row: dict[str, Any]) -> bool:
    """Whether the row's catalogue time (``estimatedGenerationSeconds``) was taken on a computer without an NVIDIA
    card: only the engines that run natively there carry such a figure (mflux and the other MLX engines, and
    stable-diffusion.cpp rows not marked as measured on a card, or with the card's own figure beside it). A torch
    pipeline's figure is an NVIDIA one, so it says nothing about a Mac; a Mac figure says nothing about a card, which has
    ``estimatedGenerationSecondsCuda``."""
    engine = str(row.get("engine") or "").lower()
    runtime = str(row.get("runtime") or "").lower()
    if engine == "mflux" or "mlx" in runtime:
        return True
    return engine == "sdcpp" and (bool(row.get("estimatedGenerationSecondsCuda")) or row.get("footprintMeasuredOn") != "cuda")


def _seconds(row: dict[str, Any], hardware_kind: str | None) -> float | None:
    estimates = row.get("estimates")
    if isinstance(estimates, dict):  # music and sounds: seconds of work per 10 s of audio
        value = estimates.get("secondsPer10sAudio")
    else:
        from backend_service.helpers.time_estimate import catalog_seconds_for_host

        if hardware_kind is None:
            from backend_service.helpers.hardware_class import host_hardware_class

            hardware_kind = host_hardware_class().kind
        if hardware_kind != "cuda" and not _timed_off_nvidia(row):
            return None  # the row's figure comes from an NVIDIA card: no time is known for this computer
        if hardware_kind == "cuda" and not row.get("estimatedGenerationSecondsCuda") and _timed_off_nvidia(row):
            return None  # the row's only figure was taken without an NVIDIA card: none is known for this one (B1486)
        value = catalog_seconds_for_host(row, hardware_kind)
    return float(value) if isinstance(value, (int, float)) and value > 0 else None


def _status(row: dict[str, Any]) -> str:
    """The row's fit on this machine. A row held back only until its terms are accepted (``machineStatus``) is
    judged as the machine would run it, so the pick is the same with or without a token and whatever is open."""
    fit = row.get("fit") or {}
    return str(fit.get("machineStatus") or fit.get("status") or "")


def _pick(row: dict[str, Any], rank: dict[str, Any], job: str, which: str, hardware_kind: str | None) -> dict[str, Any]:
    licence = row.get("licence") if isinstance(row.get("licence"), dict) else None
    limited = licence is not None and licence.get("commercial") in ("no", "limited")
    return {
        "job": job,
        "pick": which,
        "id": row.get("id"),
        "name": row.get("name"),
        "reason": rank["reason"],
        "thin": bool(rank.get("thin")),
        "tight": _status(row) == "tight",
        "slow": bool((row.get("fit") or {}).get("slow")),  # without a graphics card, in most of the memory
        "installed": _installed(row),
        "sizeGb": row.get("sizeGb"),
        "gated": bool((licence or {}).get("gated")),
        "engineMissing": row.get("engineMissing"),
        "seconds": _seconds(row, hardware_kind),
        # Named only when the licence limits use: "no" forbids commercial use, "limited" allows it on conditions.
        "licence": {"name": licence.get("name"), "commercial": licence.get("commercial")} if limited else None,
    }


def _allowed(row: dict[str, Any]) -> bool:
    """A row whose engine is missing and cannot be installed from the app is never picked (M1). A territory-limited
    row is picked only once the user confirmed its licence statement (D0287); others always."""
    from backend_service.helpers.engine_presence import cannot_be_installed

    if cannot_be_installed(row):
        return False
    if not row.get("territoryGate"):
        return True
    from backend_service.licence_gate import variant_visible

    return variant_visible(row)


def _usable(rows: dict[str, dict[str, Any]], rank: dict[str, Any], status: str, installed_only: bool) -> dict[str, Any] | None:
    """The pack of this rank to use: an installed one first, else the first listed, among those with ``status``."""
    found = [
        rows[model] for model in rank["models"]
        if model in rows and _status(rows[model]) == status and _allowed(rows[model])
        and (not installed_only or _installed(rows[model]))
    ]
    return next((row for row in found if _installed(row)), found[0] if found else None)


def _choose(spec: dict[str, Any], rows: dict[str, dict[str, Any]], installed_only: bool) -> tuple[int, dict[str, Any]] | None:
    """The rank to pick and its pack: the first with a comfortable fit, else the first with a tight one.

    A ``thin`` rank never takes the place of a better-ranked model that is a tight fit: comfort may cost a step in quality
    only where votes say how large the step is, or where the job asks for comfort (``comfortFirst``). (A model that loads a larger setting on a larger card is tight there and
    comfortable on a smaller one: without this the larger card got the model ranked below it.)"""
    ranks = spec["ranks"]
    order, statuses = range(len(ranks)), ("fits", "tight")
    tries = [(i, s) for i in order for s in statuses] if spec.get("rankFirst") else [(i, s) for s in statuses for i in order]
    for index, status in tries:
        row = _usable(rows, ranks[index], status, installed_only)
        if row is None:
            continue
        comfort_costs = status == "fits" and ranks[index].get("thin") and not spec.get("comfortFirst")
        for ahead in range(index if comfort_costs else 0):
            tight = _usable(rows, ranks[ahead], "tight", installed_only)
            if tight is not None:
                return ahead, tight
        return index, row
    return None


def _quicker_build(fitting: dict[str, Any], rows: dict[str, dict[str, Any]], rank: dict[str, Any],
                   installed_only: bool, hardware_kind: str | None) -> dict[str, Any]:
    """The first build listed before ``fitting`` in its rank that is a tight fit and quicker here, else ``fitting``.
    An installed build gives way to an installed one only. The builds of one rank are timed at one size."""
    seconds = _seconds(fitting, hardware_kind)
    if not seconds:
        return fitting
    for model in rank["models"]:
        row = rows.get(model)
        if row is fitting:
            break
        if row is None or _status(row) != "tight" or not _allowed(row):
            continue
        if (installed_only or _installed(fitting)) and not _installed(row):
            continue
        if (_seconds(row, hardware_kind) or seconds) < seconds:
            return row
    return fitting


def _can(job: str, row: dict[str, Any]) -> bool:
    """Whether a catalogue row can do the job at all, read from what the row says it takes and makes."""
    takes = (row.get("pictureInput") or {}).get("use")
    makes = row.get("makes") or []
    return {
        "pictures-look": takes == "look",
        "clip-from-picture": takes == "start",
        "song": "songs" in makes,
        "instrumental": "instrumental" in makes,
        "sound": "sfx" in makes,
    }.get(job, True)


def _model(row: dict[str, Any]) -> Any:
    """What the row is a build of: one repository is one model, whichever file of it or speed LoRA a row takes."""
    return row.get("repo") or row.get("id")


def _stand_in(job: str, rows: dict[str, dict[str, Any]], installed_only: bool, hardware_kind: str | None) -> dict[str, Any] | None:
    """The pick when no ranked model runs here: a row that can do the job and runs, in the order of the job's
    ``fallback`` ranks first, then an installed one, then the newest model. That comes before a comfortable fit, so more
    memory never gives an older model, and clips from words and from a picture go to one model where it does both. Of one
    model's builds: comfortable before tight, the first released before a later one, the larger file before a smaller."""
    runs = [row for row in rows.values() if _can(job, row) and _status(row) in ("fits", "tight") and _allowed(row)]
    able = [row for row in runs if not installed_only or _installed(row)]
    if not able:
        return None
    fallback = ADVICE_JOBS[job].get("fallback")
    if fallback:
        found = _choose(ADVICE_JOBS[fallback["job"]], {str(row.get("id")): row for row in able}, installed_only)
        if found is not None:
            return _pick(found[1], {"reason": fallback["reason"], "thin": True}, job, "best", hardware_kind)
    # A model is as old as its first build: a later file of it makes it no newer.
    released: dict[Any, tuple[int, int]] = {}
    for row in rows.values():
        released[_model(row)] = min(_release_key(row), released.get(_model(row), _release_key(row)))
    pick = min(able, key=lambda row: (not _installed(row), *(-part for part in released[_model(row)]),
                                      _status(row) != "fits", _release_key(row), -float(row.get("sizeGb") or 0)))
    if len({_model(row) for row in runs}) == 1:
        reason = UNRANKED
    else:
        newest = max(released[_model(row)] for row in runs)
        reason = UNRANKED_NEWEST if released[_model(pick)] == newest > (0, 0) else UNRANKED_ABLE
    return _pick(pick, {"reason": reason, "thin": True}, job, "best", hardware_kind)


def recommend(job: str, variants: Iterable[dict[str, Any]], *, installed_only: bool = False,
              hardware_kind: str | None = None) -> dict[str, Any]:
    """``{"best": pick or None, "faster": pick or None}`` for ``job`` among these catalogue rows.

    ``installed_only`` keeps to what is on disk (a film's Automatic never downloads)."""
    rows = {str(row.get("id")): row for row in variants}
    ranks = ADVICE_JOBS[job]["ranks"]
    found = _choose(ADVICE_JOBS[job], rows, installed_only)
    if found is None:
        stand_in = ADVICE_JOBS[job].get("standIn", True)
        return {"best": _stand_in(job, rows, installed_only, hardware_kind) if stand_in else None, "faster": None}
    best_index, best_row = found
    fits = _status(best_row) == "fits"
    if fits:
        best_row = _quicker_build(best_row, rows, ranks[best_index], installed_only, hardware_kind)
    best = _pick(best_row, ranks[best_index], job, "best", hardware_kind)
    if fits:
        # "Fits" comes first, but a better-ranked model that is only a tight fit here is named beside the pick.
        tight = next((row for row in (_usable(rows, rank, "tight", installed_only) for rank in ranks[:best_index])
                      if row is not None), None)
        best["better"] = {"id": tight.get("id"), "name": tight.get("name")} if tight is not None else None
    faster = None
    if best["seconds"]:
        for rank in ranks[best_index + 1:]:
            row = _usable(rows, rank, "fits", installed_only)
            seconds = _seconds(row, hardware_kind) if row is not None else None
            if row is not None and seconds and seconds * FASTER_FACTOR <= best["seconds"]:
                faster = _pick(row, rank, job, "faster", hardware_kind)
                break
    return {"best": best, "faster": faster}


def _variants(families: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [variant for family in families for variant in family.get("variants") or []]


def advice_for(kind: str, families: list[dict[str, Any]], hardware_kind: str | None = None) -> dict[str, Any]:
    """The picks of every job of ``kind`` (``image``, ``video`` or ``music``) among these catalogue families."""
    variants = _variants(families)
    return {job: recommend(job, variants, hardware_kind=hardware_kind) for job in jobs_for(kind)}


def annotate_advice(families: list[dict[str, Any]], kind: str, hardware_kind: str | None = None) -> list[dict[str, Any]]:
    """Mark the recommended rows: ``variant["advice"]`` lists the jobs a row is the best or the faster pick for.
    Mutates the payload dicts (built per request) and returns the list. Never raises."""
    try:
        by_id = {str(variant.get("id")): variant for variant in _variants(families)}
        for picks in advice_for(kind, families, hardware_kind).values():
            for pick in (picks["best"], picks["faster"]):
                if pick is not None and str(pick["id"]) in by_id:
                    by_id[str(pick["id"])].setdefault("advice", []).append(pick)
    except Exception:  # noqa: BLE001 - advice is an extra; a catalogue list never fails for it
        import logging

        logging.getLogger(__name__).warning("Could not work out model advice for the %s catalog", kind, exc_info=True)
    return families


def annotate_keyed(rows: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    """As ``annotate_advice`` for the speech (``voice``) and speech to text (``stt``) rows, which are known by
    ``key``. Speech rows carry their ``fit`` already; a speech to text row runs here unless it lists why this GPU
    cannot run it (``gpuFacts``). Never raises."""
    try:
        views = []
        for row in rows:
            view = {**row, "id": row.get("key")}
            if kind == "stt":
                view.update(fit={"status": "unknown" if row.get("gpuFacts") else "fits"}, estimates={}, licence=None)
            views.append(view)
        by_key = {str(row.get("key")): row for row in rows}
        for job in jobs_for(kind):
            picks = recommend(job, views)
            for pick in (picks["best"], picks["faster"]):
                if pick is not None and str(pick["id"]) in by_key:
                    by_key[str(pick["id"])].setdefault("advice", []).append(pick)
    except Exception:  # noqa: BLE001 - advice is an extra; a model list never fails for it
        import logging

        logging.getLogger(__name__).warning("Could not work out model advice for the %s models", kind, exc_info=True)
    return rows


def picks_for_hardware(hardware: Any, missing: Iterable[str] = ()) -> dict[str, dict[str, Any]]:
    """Every job's picks on a given machine class, from the catalogue alone (nothing counted as installed):
    what a new install of that size would be told, with the engines in ``missing`` not there. Used by the tests and
    the evidence notes."""
    import copy

    from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
    from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES
    from backend_service.helpers.engine_presence import mark_missing_engines
    from backend_service.helpers.fit import annotate_fit
    from backend_service.helpers.media_input import picture_input
    from backend_service.helpers.music import music_model_payloads

    out: dict[str, dict[str, Any]] = {}
    for kind, source in (("image", IMAGE_MODEL_FAMILIES), ("video", VIDEO_MODEL_FAMILIES)):
        families = annotate_fit(mark_missing_engines(copy.deepcopy(source), set(missing)), kind, hardware)
        for variant in _variants(families):  # as the payloads carry it: what a stand-in can do is read from it
            variant["pictureInput"] = picture_input(variant, kind)
        out.update(advice_for(kind, families, hardware.kind))
    out.update(advice_for("music", music_model_payloads(hardware), hardware.kind))
    return out
