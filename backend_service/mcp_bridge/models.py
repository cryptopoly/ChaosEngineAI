"""Installed and recommended models for the bridge tools. Read only; no downloads."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

KINDS = ("image", "video", "voice", "stt", "music")
STILL_RANK_SIZE = (1280, 720)  # the storyboard default size (720p, 16:9)
_TEXT_TASK = {"image": "txt2img", "video": "txt2video", "music": "txt2music"}
_READ: ContextVar[dict[tuple[int, str], list[dict[str, Any]]] | None] = ContextVar("catalogue_read", default=None)


@contextmanager
def one_catalogue() -> Iterator[None]:
    """Inside the block the families of a kind are built once: one answer asks for them many times."""
    token = _READ.set({})
    try:
        yield
    finally:
        _READ.reset(token)


def _families(state: Any, kind: str) -> list[dict[str, Any]]:
    """Catalog families of a generating kind with ``fit``, which the payload builders attach; any other kind is an
    error, never video. No live Hub metadata: nothing here reads it, and on a cold start its requests held the
    lead's ready check for seconds."""
    read = _READ.get()
    if read is None:
        return _build_families(state, kind)
    key = (id(state), kind)
    if key not in read:
        read[key] = _build_families(state, kind)
    return read[key]


def _build_families(state: Any, kind: str) -> list[dict[str, Any]]:
    if kind == "image":
        from backend_service.helpers.images import _image_model_payloads

        return _image_model_payloads(state._library(), live=False)
    if kind == "video":
        from backend_service.helpers.video import _video_model_payloads

        return _video_model_payloads(state._library(), live=False)
    if kind == "music":
        from backend_service.helpers.music import music_model_payloads

        return music_model_payloads()
    raise ValueError(f"Unknown model kind '{kind}'.")


def _text_to_media(variant: dict[str, Any], kind: str) -> bool:
    """v1 tools start from a prompt only; skip models that need an input image or audio."""
    tasks = [str(t) for t in variant.get("taskSupport") or []]
    return not tasks or _TEXT_TASK[kind] in tasks


def _music_row(variant: dict[str, Any]) -> dict[str, Any]:
    fit = variant.get("fit") or {}
    licence = variant.get("licence") or {}
    estimates = variant.get("estimates") or {}
    return {
        "id": variant.get("id"),
        "name": variant.get("name"),
        "sizeGb": variant.get("sizeGb"),
        "installed": bool(variant.get("availableLocally") and not variant.get("missingRequires")),
        "packInstalled": bool(variant.get("packInstalled")),
        "fit": fit.get("status"),
        "fitReason": fit.get("reason"),
        "makes": variant.get("makes"),
        "maxSeconds": variant.get("maxSeconds"),
        "secondsPer10sAudio": estimates.get("secondsPer10sAudio"),
        "peakGb": estimates.get("peakGb"),
        "licence": licence.get("name"),
        "commercial": licence.get("commercial"),
        "gated": bool(licence.get("gated")),
        "nonCommercial": licence.get("commercial") == "no",
        "note": variant.get("note"),
    }


def _licence_hints(family: dict[str, Any], variant: dict[str, Any]) -> dict[str, Any]:
    """Gated and non-commercial, from the variant's licence object (as ``_music_row`` reads it); a row with none
    falls back to the family badges and the variant note."""
    licence = variant.get("licence")
    if isinstance(licence, dict) and licence:
        hints = {
            "gated": bool(licence.get("gated")),
            "nonCommercial": licence.get("commercial") == "no",
        }
    else:
        text = f"{variant.get('note') or ''} {family.get('description') or ''}".lower()
        badges = [str(b).lower() for b in family.get("badges") or []]
        hints = {
            "gated": "gated" in badges or "gated" in text,
            "nonCommercial": "non-commercial" in text or "noncommercial" in text,
        }
    if variant.get("territoryGate"):
        # Listed only after the user confirmed a licence statement (D-76); the agent must not offer it elsewhere.
        hints["territoryRestricted"] = True
    return hints


def _row(family: dict[str, Any], variant: dict[str, Any], kind: str) -> dict[str, Any]:
    fit = variant.get("fit") or {}
    installed = bool(variant.get("availableLocally"))
    row: dict[str, Any] = {
        "id": variant.get("id"),
        "name": variant.get("name"),
        "family": family.get("name"),
        # Not on the disk: the download, every part together. ``studio_gate`` reads the weights of a downloaded one.
        "sizeGb": (None if installed else variant.get("downloadGb")) or variant.get("sizeGb"),
        "installed": installed,
        "fit": fit.get("status"),
        "fitReason": fit.get("reason"),
        "recommendedResolution": variant.get("recommendedResolution"),
        "estimatedSeconds": variant.get("estimatedGenerationSeconds"),
        "maxSide": variant.get("maxSide"),
        "note": variant.get("note"),
        **_licence_hints(family, variant),
    }
    if kind == "image":
        from backend_service.helpers.time_estimate import variant_seconds
        from backend_service.helpers.media_input import picture_input

        # The catalogue time for one still at the storyboard default size, the figure the default pick ranks by (S2).
        row["secondsPerStill"] = variant_seconds(variant, "image", *STILL_RANK_SIZE)

        pictures = picture_input(variant, "image")
        row["acceptsImageInput"] = pictures["count"] > 0
        row["maxReferenceImages"] = pictures["count"]
        row["pictureUse"] = pictures["use"]  # "look" keeps a character from pictures, "redraw" draws over one
    if kind == "video":
        from backend_service.helpers.generation_limits import align_video_frames

        repo = str(variant.get("repo") or "")
        probe, _ = align_video_frames(repo, 97)
        row["frameRule"] = (
            "Frame counts are rounded down to a valid value (for example 97 becomes "
            f"{probe}). Pass seconds and the tool converts."
            if probe != 97
            else "Any frame count works."
        )
        row["defaultSeconds"] = variant.get("defaultDurationSeconds")
        from backend_service.helpers.media_input import picture_input

        pictures = picture_input(variant, "video")
        row["acceptsImageInput"], row["acceptsEndImage"] = pictures["use"] == "start", pictures["endFrame"]
        row["lipSync"] = pictures["soundGuide"]  # make_lipsync_shot takes this row
    return row


def engine_missing(variant: dict[str, Any]) -> str | None:
    """Why a downloaded image or video row cannot run here (its engine is not installed), or None when it can.

    The weights are on disk but the run would fail, so Automatic and the agent must not pick the row
    (``helpers.engine_presence``). The Models tab still shows the weights as installed."""
    from backend_service.helpers.engine_presence import missing_engine

    gap = missing_engine(variant)
    return gap["message"] if gap else None


def waiting_model(state: Any, kind: str, model: str | None = None) -> dict[str, Any] | None:
    """Why no model of this kind is used although one is on the disk, or why the one named ``model`` is not: ``{id,
    name}`` with one of the first two, or both, or with ``absent``:

    * ``engineMissing``: the row's engine is not installed;
    * ``tooLarge`` (``{needGb, usableGb}``): it is probably too large for this computer, so Automatic leaves it out.
      The person can still choose it for the film, and then it is used (``too_large_model``). With ``overTotal`` it
      takes more than all the memory there is and cannot run whoever chose it, so its engine is not mentioned;
    * ``absent``: the one named is not on the disk: ``not-offered`` when the catalogue has no such model on this computer
      (any more), else ``not-installed``.

    Of the one named ``model``, or without a name of the one nearest to running: one that only waits for its engine,
    then the least of the too large ones, then the least of those with both. None when there is none. Every film screen
    and agent answer that says so takes its reason from here."""
    from backend_service.helpers.engine_presence import missing_engine

    if kind not in ("image", "video", "music"):
        return None
    found: list[tuple[tuple[int, bool, float], dict[str, Any]]] = []
    known: dict[str, Any] | None = None
    for family in _families(state, kind):
        for variant in family.get("variants") or []:
            if model is not None and variant.get("id") != model:
                continue
            known = variant
            if not _on_disk(variant):
                continue
            gap, large, over = missing_engine(variant), _is_too_large(variant), _is_over_total(variant)
            if over:
                gap = None
            elif not gap and (not large or model is not None or not _text_to_media(variant, kind)):
                continue  # it can be used: by Automatic, or because the person named it
            waiting = {"id": variant.get("id"), "name": str(variant.get("name") or variant.get("id"))}
            if gap:
                waiting["engineMissing"] = gap
            if large:
                waiting["tooLarge"] = _figures(variant)
            need = _figures(variant)["needGb"] if large else 0
            found.append(((large + (large and bool(gap)) + 2 * over, need is None, need or 0), waiting))
    if found:
        return min(found, key=lambda entry: entry[0])[1]
    if model is None or (known is not None and _on_disk(known)):
        return None
    if known is None:  # the catalogue's name went with it: what follows the maker in the id says which model it was
        return {"id": model, "name": str(model).rsplit("/", 1)[-1], "absent": "not-offered"}
    return {"id": model, "name": str(known.get("name") or model), "absent": "not-installed"}


def _on_disk(variant: dict[str, Any]) -> bool:
    return bool(variant.get("availableLocally")) and not variant.get("missingRequires")


def _is_too_large(variant: dict[str, Any]) -> bool:
    return (variant.get("fit") or {}).get("status") == "wont-fit"


def _is_over_total(variant: dict[str, Any]) -> bool:
    return bool((variant.get("fit") or {}).get("overTotal"))


def _figures(variant: dict[str, Any]) -> dict[str, Any]:
    fit = variant.get("fit") or {}
    return {"needGb": fit.get("needGb"), "usableGb": fit.get("usableGb"), **({"overTotal": True} if fit.get("overTotal") else {})}


def too_large_model(state: Any, kind: str, model: str | None) -> dict[str, Any] | None:
    """``{needGb, usableGb}`` of the downloaded row with this id when it is probably too large for this computer; None for
    every other."""
    if not model or kind not in ("image", "video", "music"):
        return None
    return next((_figures(v) for _, v in _downloaded_variants(state, kind) if str(v.get("id")) == str(model)), None)


def waiting_reason(waiting: dict[str, Any]) -> str:
    """What follows "<name> is downloaded." for a ``waiting_model``: what it lacks first, then its size. For one that is
    not on the disk, what follows its name."""
    if waiting.get("absent"):
        return ("It is no longer offered on this computer. Choose another one for the film." if waiting["absent"] == "not-offered"
                else "It is not installed. Install it, or choose another one for the film.")
    engine = str(waiting["engineMissing"]["message"]) if waiting.get("engineMissing") else ""
    large = waiting.get("tooLarge")
    if not large:
        return engine
    need, usable = large["needGb"], large["usableGb"]
    if large.get("overTotal"):
        return f"It takes about {need:g} GB, more than all the memory of this computer, so it cannot run here."
    figures = f": it takes about {need:g} GB, and a model can use about {usable:g} GB here" if need and usable else ""
    if figures and need <= usable:  # it only just fits (``fit.TIGHT_MAX_SHARE``): the two figures alone would say it does (SF-14)
        figures = (f": it takes about {need:g} GB of the {usable:g} GB a model can use here, which leaves too little for the "
                   "rest of the work")
    return (f"{engine + ' ' if engine else ''}It is {'also ' if engine else ''}probably too large for this computer{figures}. "
            "Automatic leaves it out, but you can choose it yourself anyway.")


def waiting_sentence(waiting: dict[str, Any]) -> str:
    """A ``waiting_model`` by name, with the reason."""
    subject = f"This film uses {waiting['name']}" if waiting.get("absent") else f"{waiting['name']} is downloaded"
    return f"{subject}. {waiting_reason(waiting)}"


def nothing_automatic(state: Any, kind: str) -> str | None:
    """What to say when Automatic has no model to take although one is on the disk (``waiting_model``)."""
    waiting = waiting_model(state, kind)
    if waiting is None:
        return None
    lead = f"No {kind} model can run yet" if waiting.get("engineMissing") else f"No {kind} model here fits this computer well"
    return f"{lead}. {waiting_sentence(waiting)}"


def downloaded_without_engine(state: Any, kind: str, model: str) -> tuple[str, str] | None:
    """``(name, reason)`` of the row named ``model`` when it is on the disk and cannot be used, for a sentence."""
    waiting = waiting_model(state, kind, model)
    return (waiting["name"], waiting_reason(waiting)) if waiting and not waiting.get("absent") else None


def _downloaded_variants(state: Any, kind: str, too_large: bool = True) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """``(family, variant)`` for every row of the kind on the disk whose engine is present: the ones probably too large
    for this computer (not one larger than all its memory, which cannot run), or with ``too_large`` false the others."""
    return [
        (family, variant)
        for family in _families(state, kind)
        for variant in family.get("variants") or []
        if _on_disk(variant)
        and engine_missing(variant) is None
        and _text_to_media(variant, kind)
        and _is_too_large(variant) is too_large
        and not _is_over_total(variant)
    ]


def _installed_variants(state: Any, kind: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """``(family, variant)`` for every image or video row that can run now: on disk, engine present, fits."""
    return _downloaded_variants(state, kind, too_large=False)


def too_large_models(state: Any, kind: str) -> list[dict[str, Any]]:
    """The downloaded models that are probably too large for this computer. Nothing picks one of these for the person; one
    they name is used, and the check before the run decides with the memory that is free."""
    if kind not in ("image", "video", "music"):
        return []
    return [_music_row(variant) if kind == "music" else _row(family, variant, kind)
            for family, variant in _downloaded_variants(state, kind)]


def named_model(state: Any, kind: str, model: str) -> dict[str, Any] | None:
    """The downloaded model with this id, also one ``installed_models`` leaves out for its size."""
    rows = installed_models(state, kind)
    return next((r for r in rows if str(r.get("id")) == str(model)), None) or next(
        (r for r in too_large_models(state, kind) if str(r.get("id")) == str(model)), None)


def installed_models(state: Any, kind: str) -> list[dict[str, Any]]:
    if kind not in KINDS:
        raise ValueError(f"Unknown model kind '{kind}'.")
    if kind == "music":
        return [
            _music_row(variant)
            for family in _families(state, kind)
            for variant in family.get("variants") or []
            if variant.get("availableLocally") and not variant.get("missingRequires")
            and _text_to_media(variant, kind)
            and (variant.get("fit") or {}).get("status") != "wont-fit"
        ]
    if kind in ("image", "video"):
        return [_row(family, variant, kind) for family, variant in _installed_variants(state, kind)]
    from backend_service import voice_runtime

    if kind == "stt":
        return [m for m in voice_runtime.list_stt_models() if m.get("installed")]
    # kind == "voice": Kokoro when its quick voices are installed (an add-on since D-75)
    from backend_service import voice_env

    if not voice_env.kokoro_installed():
        return []
    return [
        {"id": "kokoro", "name": "Kokoro", "voices": len([v for v in voice_runtime.list_tts_voices() if v["available"]])}
    ]


def list_voices() -> list[dict[str, Any]]:
    from backend_service import voice_speak

    # Cloned voices have their own tools (list_cloned_voices, speak_cloned).
    return [
        {"id": v["id"], "name": v["name"], "gender": v["gender"], "language": v["languageLabel"], "kind": v["kind"]}
        for v in voice_speak.list_voices(include_clones=False)
        if v.get("available")
    ]


def recommend(state: Any, kind: str, limit: int = 3) -> dict[str, Any]:
    """The models to get, those not on the disk. For pictures and clips they are the Studios' own picks
    (``helpers.model_advice``): the best for each job in the Studios' order, then the faster ones."""
    if kind == "voice":
        return {
            "kind": kind,
            "models": [],
            "note": "Speech uses the built-in voice engine. The person installs it in ChaosEngineAI under Voice > Models > Voice setup.",
        }
    if kind == "stt":
        from backend_service import voice_runtime

        rows = [m for m in voice_runtime.list_stt_models() if not m.get("installed")]
        return {"kind": kind, "models": rows[:limit]}
    if kind == "music":
        rows = [
            _music_row(v) for family in _families(state, kind) for v in family.get("variants") or []
            if not v.get("availableLocally") and (v.get("fit") or {}).get("status") in ("fits", "tight")
        ]
        rows.sort(key=lambda r: (r["fit"] != "fits", r["sizeGb"] or 0))
        return {
            "kind": kind,
            "models": rows[:limit],
            "howToGet": "Ask the user to open ChaosEngineAI > Music and Audio > Models, install the music pack and "
            "download a model.",
        }
    if kind not in ("image", "video"):
        raise ValueError(f"Unknown model kind '{kind}'.")
    from backend_service.helpers.model_advice import advice_for

    families = _families(state, kind)
    by_id = {v.get("id"): (family, v) for family in families for v in family.get("variants") or [] if _text_to_media(v, kind)}
    jobs = advice_for(kind, families).values()
    rows: dict[str, dict[str, Any]] = {}
    installed: list[str] = []
    for pick in [job[which] for which in ("best", "faster") for job in jobs]:
        if pick is None or pick["id"] not in by_id:
            continue
        family, variant = by_id[pick["id"]]
        if variant.get("availableLocally"):
            installed.append(str(variant.get("name")))
        elif pick["id"] not in rows:
            rows[pick["id"]] = {**_row(family, variant, kind), "why": pick["reason"]}
            if variant.get("engineMissing"):
                rows[pick["id"]]["needsEngine"] = variant["engineMissing"]["message"]
    out = {
        "kind": kind,
        "models": list(rows.values())[:limit],
        "howToGet": f"Ask the user to open {'Images' if kind == 'image' else 'Video'} > Models in ChaosEngineAI and download one. Gated models need "
        "the licence accepted on Hugging Face first.",
    }
    if installed:
        out["note"] = f"Recommended for this computer and installed already: {', '.join(dict.fromkeys(installed))}."
    elif not rows:
        smallest = _least_memory(by_id.values())
        if smallest is not None:
            gap = smallest[1].get("engineMissing")
            out["smallest"] = {**_row(*smallest, kind), **({"needsEngine": gap["message"]} if gap else {})}
        out["note"] = _nothing_recommended(kind, smallest and smallest[1])
    return out


def _least_memory(rows: Iterable[tuple[dict[str, Any], dict[str, Any]]]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """The row that asks for the least memory among those whose engine is here or can be installed and that may run at all:
    the one the Studios name when they recommend none (``emptyPick`` in ``openingModel.ts``)."""
    usable = [(family, variant) for family, variant in rows
              if (variant.get("fit") or {}).get("needGb") is not None and not _is_over_total(variant)
              and (not variant.get("engineMissing") or variant["engineMissing"]["installable"])]
    return min(usable, key=lambda row: row[1]["fit"]["needGb"], default=None)


def _nothing_recommended(kind: str, smallest: dict[str, Any] | None) -> str:
    if smallest is None:
        return f"No {kind} model can run on this computer: each needs more memory than it has. Tell the user."
    figures = _figures(smallest)
    note = (f"No {kind} model is recommended for this computer. {smallest.get('name')} asks for the least memory: about "
            f"{figures['needGb']:g} GB, and a model can use about {figures['usableGb']:g} GB here.")
    if _is_too_large(smallest):
        note += (f" It may still run, slowly, or fail: the user can {'' if smallest.get('availableLocally') else 'download it and '}"
                 f"try it in the {kind.capitalize()} Studio, after ticking Run anyway there. You cannot tick it for them.")
    return note


def _candidates(state: Any, kind: str) -> list[dict[str, Any]]:
    # Never pick a territory-limited model (D-76) on the agent's behalf; it must be named explicitly.
    rows = [r for r in installed_models(state, kind) if not r.get("territoryRestricted")]
    return [r for r in rows if r.get("fit") == "fits"] or rows


def quality_model(state: Any, kind: str) -> dict[str, Any] | None:
    """The installed model in the catalogue's best-fit order (newest, largest that fits): the quality choice."""
    rows = _candidates(state, kind)
    return rows[0] if rows else None


def default_model(state: Any, kind: str) -> dict[str, Any] | None:
    """The installed model to use when none is named (the agent, a storyboard set to Automatic).

    Images (S2): the fastest by catalogue time per still among those that fit, so a first run shows results in
    seconds; rows with no figure come last, in catalogue order. Other kinds: the catalogue's best fit."""
    rows = _candidates(state, kind)
    if kind == "image":
        # A time that is not known for this kind of computer: the one taken elsewhere still orders the models by speed.
        from backend_service.helpers.images import _find_image_variant
        from backend_service.helpers.time_estimate import curve_seconds

        order = {r["id"]: r.get("secondsPerStill") or curve_seconds(_find_image_variant(str(r["id"])), "image", *STILL_RANK_SIZE)
                 for r in rows}
        if any(order.values()):  # min keeps the first of equal times
            return min(rows, key=lambda r: order[r["id"]] or float("inf"))
    return rows[0] if rows else None


def _music_advice(state: Any, job: str, ready_only: bool) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """The advice's pick among the models ``make_music`` can use (the sounds lane is another tool), and those rows."""
    from backend_service.helpers.model_advice import recommend
    from backend_service.helpers.music import find_music_variant
    from backend_service.music_runtime import readiness_error

    rows = [v for f in _families(state, "music") for v in f.get("variants") or [] if _text_to_media(v, "music")]
    if ready_only:
        rows = [v for v in rows if readiness_error(find_music_variant(str(v["id"])) or v) is None]
    return recommend(job, rows, installed_only=ready_only)["best"], rows


def music_model(state: Any, instrumental: bool = False) -> dict[str, Any] | None:
    """The music model to use when none is named: the best-ranked one that can run now (weights and its pack in
    place). None when none can."""
    best, rows = _music_advice(state, "instrumental" if instrumental else "song", True)
    return next((_music_row(v) for v in rows if best and str(v["id"]) == str(best["id"])), None)


def score_advice(state: Any) -> dict[str, Any] | None:
    """The recommended model for a film's score on this computer, installed or not: one the project lead can use."""
    return _music_advice(state, "instrumental", False)[0]


def film_model(state: Any, kind: str, cast: bool = False) -> dict[str, Any] | None:
    """The installed model a film set to Automatic uses, chosen by the catalogue's advice (``helpers.model_advice``)
    instead of by speed.

    Stills: a film's shots share people and places, so the best-ranked installed model that keeps a character's
    look from pictures, else any installed one that does. A film with no cast yet (``cast`` false) gets that model
    only when it is also ranked for pictures from words, so a film with no people is not handed a model nothing
    vouches for; otherwise it keeps the usual default. Clips: the best-ranked installed model that starts from a
    picture (a shot's clip starts from its still), else any installed one that does. With none of those, the usual
    default (``default_model``). Nothing is downloaded."""
    job = {"image": "pictures-look", "video": "clip-from-picture"}.get(kind)
    if job is None:
        return default_model(state, kind)
    from backend_service.catalog.advice import ranked_ids
    from backend_service.helpers.media_input import picture_input
    from backend_service.helpers.model_advice import recommend

    from backend_service.licence_gate import variant_visible

    # A territory-limited row only once its licence statement is confirmed (D0287).
    rows = [(f, v) for f, v in _installed_variants(state, kind) if variant_visible(v)]
    best = recommend(job, [v for _, v in rows], installed_only=True)["best"]
    if kind == "image" and not cast and (best is None or str(best["id"]) not in ranked_ids("pictures")):
        return default_model(state, kind)
    use = "look" if kind == "image" else "start"
    able = [(f, v) for f, v in rows if picture_input(v, kind)["use"] == use]
    able.sort(key=lambda pair: (pair[1].get("fit") or {}).get("status") != "fits")  # stable: catalogue order within
    for family, variant in rows if best else able:
        if not best or str(variant.get("id")) == str(best["id"]):
            return _row(family, variant, kind)
    return default_model(state, kind)
