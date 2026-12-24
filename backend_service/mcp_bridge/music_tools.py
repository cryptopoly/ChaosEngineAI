"""The ``make_music`` agent tool: a song or instrumental into the Music and Audio Library, as a job.

It runs the same request model and generation code as ``/api/music/generate`` on the shared heavy-job
queue (kind ``music``, source ``agent``); ``wait_for_job`` returns the FLAC paths with a ``download``
link, and ``cancel_job`` stops a running job through the worker. The description is short on purpose.
"""

from __future__ import annotations

import contextlib
from typing import Any, Callable, Iterator

from fastapi import HTTPException

from backend_service.mcp_bridge.jobs import STORE
from backend_service.mcp_bridge.tools import ToolError, _PROJECT_PROPS, _obj, _submitted, project_scope

MUSIC_TOOLS: list[dict[str, Any]] = [
    {
        "name": "make_music",
        "description": "Make: start a music job (returns a job id): a song with lyrics, or instrumental=true. 10 to 600 s, "
        "FLAC into the Music and Audio Library. Cancellable while running.",
        "inputSchema": _obj(
            {
                "caption": {"type": "string", "minLength": 1, "maxLength": 512, "description": "Style: genre, instruments, mood, voice."},
                "lyrics": {"type": "string", "maxLength": 4096, "description": "Lyrics with [verse] / [chorus] tags. Needed unless instrumental."},
                "instrumental": {"type": "boolean"},
                "seconds": {"type": "number", "minimum": 10, "maximum": 600},
                "bpm": {"type": "integer", "minimum": 30, "maximum": 300},
                "key": {"type": "string", "maxLength": 16, "description": "For example 'A minor' or 'F# major'."},
                "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647},
                "variations": {"type": "integer", "minimum": 1, "maximum": 4, "description": "1, 2 or 4 takes with seeds seed, seed+1, ..."},
                "model": {"type": "string", "description": "Model id from list_models kind music. Default: the best one that can run now."},
                **_PROJECT_PROPS,
            },
            ["caption"],
        ),
    },
]


def film_track_seconds(project_id: Any, seconds: float) -> float:
    """``seconds``, or more when an instrumental of that length was meant to cover the whole film ``project_id``."""
    if not project_id:
        return seconds
    from backend_service.keep_going.project_state import FILM_SPARE_SECONDS

    try:
        from backend_service.routes.storyboard import get_store

        film = sum(float(shot.seconds) for shot in get_store().load(str(project_id)).shots)
    except Exception:  # noqa: BLE001 - an unknown project: the length stays as asked
        return seconds
    return min(600.0, film + FILM_SPARE_SECONDS) if film * 0.8 <= seconds < film + FILM_SPARE_SECONDS else seconds


def make_music(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    from pydantic import ValidationError

    from backend_service import music_runtime
    from backend_service.mcp_bridge import models as bridge_models
    from backend_service.routes.music import MusicGenerateRequest, generate_music_locked

    if int(args.get("variations", 1)) not in (1, 2, 4):
        raise ToolError("variations must be 1, 2 or 4.")
    state = ctx.app.state.chaosengine
    model = args.get("model")
    if model and bridge_models.named_model(state, "music", str(model)) is None:
        unusable = bridge_models.downloaded_without_engine(state, "music", str(model))
        if unusable:
            raise ToolError(f"{unusable[0]} is downloaded. {unusable[1]}")
        installed = {str(r["id"]) for r in bridge_models.installed_models(state, "music")}
        raise ToolError(f"'{model}' is not an installed music model. Installed: {', '.join(sorted(installed)) or 'none'}.")
    if not model:  # the plan card names the same one; with none ready, the default's own reason is the error below
        model = (bridge_models.music_model(state, bool(args.get("instrumental"))) or {}).get("id")
        too_large = None if model else bridge_models.nothing_automatic(state, "music")
        if too_large:
            raise ToolError(too_large)
    try:
        variant = music_runtime.resolve_variant(model)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    not_ready = music_runtime.readiness_error(variant)
    if not_ready:
        raise ToolError(not_ready)
    fields: dict[str, Any] = {"modelId": variant["id"], "caption": args["caption"]}
    for name, key in (("lyrics", "lyrics"), ("instrumental", "instrumental"), ("seconds", "seconds"),
                      ("bpm", "bpm"), ("key", "key"), ("seed", "seed"), ("variations", "variations")):
        if name in args:
            fields[key] = args[name]
    if fields.get("instrumental") and "seconds" in fields:
        fields["seconds"] = film_track_seconds(args.get("project_id"), fields["seconds"])
    try:
        body = MusicGenerateRequest(**fields)
    except ValidationError as exc:
        raise ToolError(f"Invalid music request: {exc.errors()[0]['msg']}") from exc
    request = ctx.request
    scope = project_scope(args)

    def run() -> tuple[dict[str, Any], list[str]]:
        from backend_service import music_library

        with scope, agent_safe_refusals():
            result = generate_music_locked(request, body, source="agent")
        tracks = []
        for item in result["items"]:
            path = music_library.audio_path(item["id"])
            tracks.append({"id": item["id"], "path": str(path) if path else None, "seed": item.get("seed"),
                           "durationSeconds": item.get("durationS"), "title": item.get("title")})
        output = {
            "path": tracks[0]["path"] if tracks else None,
            "tracks": tracks,
            "seed": result.get("seed"),
            "model": variant["name"],
            "seconds": result.get("seconds"),
        }
        notes = ["More takes than the first are in tracks[]; each has its own path."] if len(tracks) > 1 else []
        return output, notes

    label = f"{int(body.seconds)} s {'instrumental' if body.instrumental else 'song'}"
    per_10s = (variant.get("estimates") or {}).get("secondsPer10sAudio")
    estimate = round(body.seconds / 10 * per_10s) if per_10s else None
    return _submitted(STORE.submit("music", label, run, estimate_seconds=estimate))


@contextlib.contextmanager
def agent_safe_refusals() -> Iterator[None]:
    """Give an agent the weight-copy refusal without the folders and drives it names (FU-534).

    The app's Music screen still gets the full notice, with its ``source`` / ``target`` fields, from the route.
    """
    try:
        yield
    except HTTPException as exc:
        detail = exc.detail
        if isinstance(detail, dict) and detail.get("needsCopy"):
            size_gb = float(detail.get("totalBytes") or 0) / 1024 ** 3
            raise RuntimeError(
                f"Setting up the music model needs {int(detail.get('fileCount') or 0)} weight file(s) copied "
                f"({size_gb:.1f} GB more disk), because this computer did not allow a link to the downloaded files. "
                "Ask the user to open Music in the app and copy them, then try again."
            ) from None
        raise


MUSIC_HANDLERS: dict[str, Callable[[Any, dict[str, Any]], dict[str, Any]]] = {"make_music": make_music}
