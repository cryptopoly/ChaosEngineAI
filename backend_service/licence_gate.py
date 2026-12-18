"""Territory-limited model licences: the user's own statement, recorded, and checked everywhere a row is reached.

Some weights may only be used outside certain territories (MiniMax H3: not in the EU, the UK, the Republic of
Korea or the USA, D-76). The app never guesses where the user is (no network lookup): the user ticks a sentence in
the app's window and that tick is the record. The user picks one of two statements, each of which also accepts the
licence and its Acceptable Use Policy: the territory statement, or that they hold MiniMax's written authorisation
(D0099, 2026-12-18). Until then a gated row is hidden from every list and refused by every route that downloads,
loads or runs it, for the app's UI and for agents alike. Only the UI route can confirm (an agent token, ``/mcp`` or
another machine is refused), and no agent tool confirms. Each user is responsible for following the licence.

``H3_RELEASED`` is the release switch: while it is False the rows stay hidden and nothing can be confirmed, whatever
is on disk. It is on since 2026-12-18 (D0099).

The record (key, time, app version, the exact sentence shown, which statement) lives in ``licence-gate.json``
beside ``settings.json``; every confirm and withdraw is also appended to ``licence-gate-audit.jsonl`` there.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Iterable

# The release switch (D0099: on since 2026-12-18; each user is responsible for following the licence).
H3_RELEASED = True

# The two statements a user may confirm, by id. Either one also accepts the licence and its Acceptable Use Policy.
STATEMENT_TERRITORY = "territory"
STATEMENT_AUTHORISATION = "authorisation"

_LOCK = threading.Lock()

H3_KEY = "minimax-h3"
H3_LICENCE_URL = (
    "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/0919fb684102ef115126612f3fbb84d1027e7317/LICENSE"
)

# The live licence page: the Acceptable Use Policy can change after the pinned revision, so the screen links both.
H3_LIVE_LICENCE_URL = "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE"

H3_NOTICE = (
    "ChaosEngineAI does not include or distribute MiniMax H3. You download it from Hugging Face yourself, and "
    "you are the licensee. If you let other people generate with it (for example through remote connections or "
    "the agent bridge), you are offering a hosted service and the licence's duties for services (sections V.2 "
    "and V.5) apply to you. MiniMax may update its Acceptable Use Policy; read the current licence on Hugging Face."
)

TERRITORY_MODELS: dict[str, dict[str, Any]] = {
    H3_KEY: {
        "key": H3_KEY,
        "name": "MiniMax H3",
        "kinds": ["video"],
        "excludedTerritories": ["European Union", "United Kingdom", "Republic of Korea", "United States"],
        "licenceName": "MiniMax H3 Community License",
        "licenceUrl": H3_LICENCE_URL,
        "liveLicenceUrl": H3_LIVE_LICENCE_URL,
        "summaryLines": [
            "Licensed only outside the European Union, the United Kingdom, the Republic of Korea and the United "
            "States. Using the model or what it makes in those places is not allowed.",
            "Free to use, including commercially, until your products earn more than US$20 million a year; above "
            "that you need written permission from MiniMax.",
            "A commercial product that uses it must show \"MiniMax H3\" in its interface.",
            "You may not use the model or its videos to improve another AI model.",
            "Use must follow MiniMax's acceptable use policy (for example: no impersonation without consent, label "
            "machine-made content you publish, no military use).",
            "MiniMax can give written authorisation beyond these terms. If you hold one, confirm that statement "
            "instead of the territory statement.",
        ],
        "confirmSentence": (
            "I am not in the European Union, the United Kingdom, the Republic of Korea or the United States, and I "
            "will not use this model or what it makes there. I accept the MiniMax H3 Community License, including "
            "its Acceptable Use Policy, and I am responsible for following it."
        ),
        "authorisationSentence": (
            "I have written authorisation from MiniMax that covers my use of MiniMax H3, and I will use this model "
            "and what it makes only as that authorisation allows. I accept the MiniMax H3 Community License, "
            "including its Acceptable Use Policy, and I am responsible for following it."
        ),
        "note": (
            H3_NOTICE + " It runs on the stable-diffusion.cpp runtime (sd), which release builds may not include. "
            "Not tested by the maintainers."
        ),
    },
}

# MiniMax-H3-Image (released 2026-11-03) has its own licence: the same territories, but MiniMax's written
# authorization above US$1 million a year or for any hosted service (section IV.1). It also needs the MiniMax H3
# text encoder, so its tick accepts both licences. Read at revision 8ced600 on 2026-12-02.
H3_IMAGE_KEY = "minimax-h3-image"
H3_IMAGE_LICENCE_URL = (
    "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/LICENSE"
)
H3_IMAGE_LIVE_LICENCE_URL = "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE"

H3_IMAGE_NOTICE = (
    "ChaosEngineAI does not include or distribute MiniMax-H3-Image or the MiniMax H3 text encoder it uses. You "
    "download them from Hugging Face yourself, and you are the licensee. Letting other people generate with it (for "
    "example through remote connections or the agent bridge) is a hosted service: the MiniMax-H3-Image licence needs "
    "MiniMax's prior written authorization for that (section IV.1), and its duties for services (sections V.2 and "
    "V.5) apply to you. MiniMax may update its Acceptable Use Policy; read the current licence on Hugging Face."
)

TERRITORY_MODELS[H3_IMAGE_KEY] = {
    "key": H3_IMAGE_KEY,
    "name": "MiniMax-H3-Image",
    "kinds": ["image"],
    "excludedTerritories": ["European Union", "United Kingdom", "Republic of Korea", "United States"],
    "licenceName": "MiniMax-H3-Image Community License",
    "licenceUrl": H3_IMAGE_LICENCE_URL,
    "liveLicenceUrl": H3_IMAGE_LIVE_LICENCE_URL,
    "summaryLines": [
        "Licensed only outside the European Union, the United Kingdom, the Republic of Korea and the United "
        "States. Using the model or what it makes in those places is not allowed.",
        "Free to use, including commercially, until you and your affiliates earn more than US$1 million a year; "
        "above that, or to offer it as a hosted service to anyone else, you need written permission from MiniMax.",
        "A commercial product that uses it must show \"MiniMax-H3-Image\" in its interface.",
        "You may not use the model or its images to improve another AI model.",
        "It uses the MiniMax H3 text encoder, which comes under the MiniMax H3 Community License with the same "
        "territory limits.",
        "Use must follow MiniMax's acceptable use policy (for example: no impersonation without consent, label "
        "machine-made content you publish, no military use).",
        "MiniMax can give written authorisation beyond these terms. If you hold one, confirm that statement instead "
        "of the territory statement.",
    ],
    "confirmSentence": (
        "I am not in the European Union, the United Kingdom, the Republic of Korea or the United States, and I "
        "will not use this model or what it makes there. I accept the MiniMax-H3-Image Community License and its "
        "Acceptable Use Policy, and the MiniMax H3 Community License for the text encoder it uses, and I am "
        "responsible for following them."
    ),
    "authorisationSentence": (
        "I have written authorisation from MiniMax that covers my use of MiniMax-H3-Image and the MiniMax H3 text "
        "encoder it uses, and I will use this model and what it makes only as that authorisation allows. I accept the "
        "MiniMax-H3-Image Community License and its Acceptable Use Policy, and the MiniMax H3 Community License for "
        "the text encoder it uses, and I am responsible for following them."
    ),
    "note": (
        H3_IMAGE_NOTICE + " It runs on the stable-diffusion.cpp runtime (sd), which release builds may not include. "
        "Not tested by the maintainers."
    ),
}

_RELEASED: dict[str, Any] = {H3_KEY: lambda: H3_RELEASED, H3_IMAGE_KEY: lambda: H3_RELEASED}


class LicenceGateError(Exception):
    """A gated model was reached without a confirmation (or before release). Routes map it to HTTP 403."""

    status_code = 403

    def __init__(self, key: str, message: str) -> None:
        super().__init__(message)
        self.key = key
        self.message = message


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _data_dir() -> Path:
    from backend_service.app import SETTINGS_DIR  # noqa: PLC0415 - the app module is loaded when this runs

    return Path(SETTINGS_DIR)


def _path() -> Path:
    return _data_dir() / "licence-gate.json"


def _audit_path() -> Path:
    return _data_dir() / "licence-gate-audit.jsonl"


def _read() -> dict[str, Any]:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(data: dict[str, Any]) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _audit(event: str, **fields: Any) -> None:
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event, **fields}
    try:
        path = _audit_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

def is_released(key: str) -> bool:
    check = _RELEASED.get(key)
    return bool(check and check())


def record(key: str) -> dict[str, Any] | None:
    entry = _read().get(key)
    return entry if isinstance(entry, dict) else None


def statements(key: str) -> dict[str, str]:
    """The statements the screen offers for ``key``, by id: the territory statement and the written-authorisation one."""
    model = TERRITORY_MODELS[key]
    return {STATEMENT_TERRITORY: model["confirmSentence"], STATEMENT_AUTHORISATION: model["authorisationSentence"]}


def statement_for(key: str, sentence: str | None) -> str | None:
    """Which statement ``sentence`` is, word for word, or None (an older or changed sentence)."""
    return next((sid for sid, text in statements(key).items() if text == sentence), None)


def is_confirmed(key: str) -> bool:
    """True only when the key is released and the user confirmed one of the sentences shown now. A record made before
    the authorisation statement existed (no ``statement`` field, the current territory sentence) still counts."""
    if key not in TERRITORY_MODELS or not is_released(key):
        return False
    entry = record(key)
    return bool(entry and statement_for(key, entry.get("sentence")))


def refusal_message(key: str) -> str:
    model = TERRITORY_MODELS.get(key) or {"name": key}
    if not is_released(key):
        return f"{model['name']} is not available in this version of ChaosEngineAI."
    page = "Image" if "image" in model.get("kinds", []) else "Video"
    return (
        f"{model['name']} is limited by territory. Confirm one of its licence statements in ChaosEngineAI "
        f"({page} > Models > Models with territory limits > Review) before downloading or running it."
    )


def require(key: str) -> None:
    """Raise ``LicenceGateError`` (HTTP 403) unless ``key`` is released and confirmed."""
    if not is_confirmed(key):
        raise LicenceGateError(key, refusal_message(key))


def confirm(key: str, *, sentence: str, app_version: str | None = None) -> dict[str, Any]:
    """Store the user's statement. ``sentence`` must be one of the exact sentences the screen showed; the record and
    the audit line say which one (``territory`` or ``authorisation``)."""
    model = TERRITORY_MODELS.get(key)
    if model is None:
        raise KeyError(key)
    if not is_released(key):
        raise LicenceGateError(key, refusal_message(key))
    statement = statement_for(key, sentence)
    if statement is None:
        raise ValueError("The statement does not match the one this version shows. Reopen the screen and tick again.")
    entry = {
        "key": key,
        "confirmedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "appVersion": app_version or "unknown",
        "statement": statement,
        "sentence": sentence,
        "licenceUrl": model["licenceUrl"],
    }
    with _LOCK:
        data = _read()
        data[key] = entry
        _write(data)
    _audit("confirm", key=key, appVersion=entry["appVersion"], statement=statement, sentence=sentence)
    return entry


def withdraw(key: str) -> None:
    if key not in TERRITORY_MODELS:
        raise KeyError(key)
    with _LOCK:
        data = _read()
        had = data.pop(key, None) is not None
        _write(data)
    if had:
        _audit("withdraw", key=key)


def status() -> dict[str, Any]:
    """What the Models pages read: one entry per released territory model (nothing while unreleased)."""
    models = []
    for key, model in TERRITORY_MODELS.items():
        if not is_released(key):
            continue
        entry = record(key) if is_confirmed(key) else None
        models.append({
            **model,
            "confirmed": entry is not None,
            "confirmedAt": entry.get("confirmedAt") if entry else None,
            "statement": statement_for(key, entry.get("sentence")) if entry else None,
        })
    return {"models": models}


# ---------------------------------------------------------------------------
# Catalog rows
# ---------------------------------------------------------------------------

def row_key(variant: dict[str, Any]) -> str | None:
    key = variant.get("territoryGate")
    return str(key) if key else None


def variant_visible(variant: dict[str, Any]) -> bool:
    key = row_key(variant)
    return key is None or is_confirmed(key)


def require_variant(variant: dict[str, Any] | None) -> None:
    key = row_key(variant or {})
    if key:
        require(key)


def filter_families(families: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Drop hidden gated rows (and families left empty). Returns the families and the keys of released models
    whose rows were hidden, so the page can show one neutral notice."""
    kept: list[dict[str, Any]] = []
    hidden: list[str] = []
    for family in families:
        variants = list(family.get("variants") or [])
        visible = [v for v in variants if variant_visible(v)]
        for variant in variants:
            key = row_key(variant)
            if key and not variant_visible(variant) and is_released(key) and key not in hidden:
                hidden.append(key)
        if len(visible) == len(variants):
            kept.append(family)
        elif visible:
            kept.append({**family, "variants": visible})
    return kept, hidden


def _catalog_rows() -> Iterable[dict[str, Any]]:
    from backend_service.catalog import IMAGE_MODEL_FAMILIES, VIDEO_MODEL_FAMILIES  # noqa: PLC0415

    for family in (*IMAGE_MODEL_FAMILIES, *VIDEO_MODEL_FAMILIES):
        yield from family.get("variants") or []


def key_for_repo(repo: str | None) -> str | None:
    """The gate key of any catalog row that downloads ``repo`` (its own repo, GGUF repo or a companion)."""
    if not repo:
        return None
    gated = [(row_key(variant), variant) for variant in _catalog_rows() if row_key(variant)]
    for key, variant in gated:
        repos = {str(variant.get(name) or "") for name in ("repo", "ggufRepo", "textEncoderRepo")}
        repos.update(str(c.get("repo") or "") for c in variant.get("downloadCompanions") or [])
        if repo in repos:
            return key
    # A repo only reached as an sd.cpp companion file (the MiniMax-H3-Image VAE). Checked after every row's own
    # repos, so the H3 text encoder repo keeps the video row's key.
    for key, variant in gated:
        if repo in {str(source.get("repo") or "") for source in (variant.get("sdcppAux") or {}).values()}:
            return key
    return None


def key_for_model_id(model_id: str | None) -> str | None:
    """The gate key of the catalog row whose id is ``model_id`` (None for an ungated or unknown row)."""
    if not model_id:
        return None
    for variant in _catalog_rows():
        if variant.get("id") == model_id:
            return row_key(variant)
    return None


def require_repo(repo: str | None) -> None:
    key = key_for_repo(repo)
    if key:
        require(key)
