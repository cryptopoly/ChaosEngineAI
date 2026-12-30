"""Storyboard agent tools, grouped by verb (D-30): project, shot, audio, generate, render.

They run the same store, ops, batch and render code as ``/api/storyboard``. Edits carry the project's
``revision``; a stale one is a readable error with the current number. ``storyboard_generate`` and
``storyboard_render`` return a job id for ``wait_for_job``; a finished render carries its ``path`` and
``download``. Export answers name the file and its ``download``, never a local path (the UI routes keep paths).
Descriptions are short on purpose: each one costs an agent tokens on every call.
"""

from __future__ import annotations

from typing import Any, Callable

from backend_service.mcp_bridge.jobs import STORE, JobFailed, _readable
from backend_service.mcp_bridge.tools import ToolError, _obj, _submitted
from backend_service.mcp_bridge.storyboard_guidance import lanes, parse_size, render_warnings, settings_info

_PID = {"type": "string", "description": "Project id."}
_REV = {"type": "integer", "minimum": 1, "description": "Project revision you last saw (from get)."}
_FIELDS = {"type": "object", "description": "Fields to set, as in the project JSON."}

STORYBOARD_TOOLS: list[dict[str, Any]] = [
    {
        "name": "storyboard_project",
        "description": "Edit: film projects. create(name, size or aspect+resolution, fps, image_model, video_model, voice), "
        "list, get, edit(same, or fields), undo, redo, delete, export, import, add_ref/edit_ref/remove_ref (cast), plan, brand.",
        "inputSchema": _obj({
            "action": {"type": "string", "enum": ["create", "list", "get", "edit", "undo", "redo", "delete", "export", "import",
                                                  "add_ref", "edit_ref", "remove_ref", "plan", "brand"]},
            "kind": {"type": "string", "enum": ["character", "place", "style"],
                     "description": "add_ref. character, place: keeps a face or place the same across shots. style: the look of "
                     "the whole film (pictures, words, palette read from them)."},
            "ref_id": {"type": "string", "maxLength": 64, "description": "edit_ref, remove_ref. Shots use it in fields.referenceImages."},
            "description": {"type": "string", "maxLength": 4000, "description": "add_ref, edit_ref: what it looks like."},
            "images": {"type": "array", "maxItems": 4, "items": {"type": "string", "maxLength": 4096},
                       "description": "add_ref: up to 4 pictures (upload: handles, output files, or a take's media/ still). Make one "
                       "hero picture first with generate_image and pass its output path. Shots then list the ref id in "
                       "fields.referenceImages and leave seed unset."},
            "add_image": {"type": "string", "maxLength": 4096, "description": "edit_ref: one more picture (4 at most)."},
            "in_every_shot": {"type": "boolean", "description": "add_ref, edit_ref (character): in every shot, no need to list it "
                              "in referenceImages; a shot leaves it out with fields.castOut."},
            "remove_image": {"type": "integer", "minimum": 0, "maximum": 3, "description": "edit_ref: position of a picture to drop."},
            "palette": {"type": "array", "maxItems": 8, "items": {"type": "string", "maxLength": 7},
                        "description": "edit_ref on a style: its colours, trimmed."},
            "brief": {"type": "string", "maxLength": 4000, "description": "plan: the idea of the film."},
            "film_seconds": {"type": "number", "minimum": 0, "maximum": 600, "description": "plan: target length (5 to 600); 0 clears."},
            "style_use": {"type": "string", "enum": ["auto", "words", "off"], "description": "brand: how shots take the style."},
            "project_id": _PID, "revision": _REV,
            "name": {"type": "string", "minLength": 1, "maxLength": 200,
                     "description": "create: the project's name. add_ref (required), edit_ref: the cast entry's name."},
            "fields": {**_FIELDS, "description": "edit: fields as in the project JSON. defaults{width, height, fps, imageModel, "
                       "finalImageModel, videoModel, voice, exportPreset, resolution}; export{captionsBurn (draw captions into "
                       "the picture), captionsSrt, titleCard, endCard (the film's name; titleText, endText), stems, upscale, "
                       "loudnessLufs}."},
            "size": {"type": "string", "maxLength": 16, "description": "create, edit: exact film size WIDTHxHEIGHT, e.g. 1024x576 "
                     "(even, 64 to 4096; sets the aspect too). Multiples of 64 need no resize for LTX clips."},
            "aspect": {"type": "string", "enum": ["16:9", "9:16", "1:1", "4:5", "3:4"],
                       "description": "Aspect ratio (default 16:9). 9:16 stories, short videos; 4:5 portrait post, "
                       "3:4 taller; 1:1 square post."},
            "shape": {"type": "string", "enum": ["16:9", "9:16", "1:1", "4:5", "3:4"], "description": "Old name for aspect."},
            "resolution": {"type": "string", "enum": ["480p", "720p", "1080p", "1440p", "2160p"],
                           "description": "Size from the aspect: 720p (default) at 16:9 is 1280x720. size overrides it."},
            "fps": {"type": "integer", "minimum": 24, "maximum": 60, "description": "24 (default), 25, 30, 48, 50 or 60."},
            "image_model": {"type": "string", "maxLength": 200,
                            "description": "create, edit: image model id for stills (list_models image). Unset: the fastest installed."},
            "video_model": {"type": "string", "maxLength": 200,
                            "description": "create, edit: video model id for clips (list_models video). Unset: the best installed fit."},
            "voice": {"type": "string", "maxLength": 200,
                      "description": "create, edit: the film's narrator voice id (list_voices). edit_ref (character): the "
                      "voice all their lines are spoken with; empty: picked for them."},
            "upscale": {"type": "string", "enum": ["none", "1440p", "2160p"], "description": "Export upscale; none keeps the project size."},
            "upscale_method": {"type": "string", "enum": ["lanczos", "fast"],
                               "description": "How the export upscales: lanczos (default) or fast (AI, per shot; needs the "
                               "video upscale add-on from Video > Upscale)."},
            "path": {"type": "string", "description": "Path of a .chaosfilm file in a storyboard exports folder (import)."},
            "file": {"type": "string", "description": "Bundle file name an export returned, with its project_id (import)."},
        }, ["action"]),
    },
    {
        "name": "storyboard_shot",
        "description": "Edit: shots. add(fields), edit(shot_id, fields), remove, reorder(order), lock, unlock, "
        "pick_take(take_id), redo (mark for next run), import(clip or still), "
        "end_image(LTX-2), vocal(WAV/FLAC to lip-sync); path or none.",
        "inputSchema": _obj({
            "action": {"type": "string", "enum": ["add", "edit", "remove", "reorder", "lock", "unlock", "pick_take", "redo", "import", "end_image", "vocal"]},
            "project_id": _PID, "revision": _REV,
            "shot_id": {"type": "string"}, "take_id": {"type": "string"},
            "fields": {**_FIELDS, "description": "title, stillPrompt, motionPrompt, startFrom (generate|upload|previous-shot|text), "
                       "seconds, referenceImages (cast ids), castOut (locked characters to skip), "
                       "seed (unset with referenceImages), trimIn, trimOut, speed, transition{type,seconds}, "
                       "nativeSoundDb, index, vocalStart, vocalSinging, vocalTakes."},
            "lines": {"type": "array", "maxItems": 6, "items": {"type": "object", "properties": {
                "speaker": {"type": "string", "maxLength": 200}, "text": {"type": "string", "maxLength": 500}},
                "required": ["text"]},
                "description": "add, edit: words said aloud in the shot, one or two short lines. speaker: a cast name, "
                "empty for the narrator; a name not in the cast goes to the narrator. The app speaks each with its "
                "speaker's own voice. None in a film cut to its song: the song sings the words."},
            "order": {"type": "array", "items": {"type": "string"}, "maxItems": 500},
            "path": {"type": "string", "description": "upload: handle, or a file in the app's output folders (import, end_image, vocal)."},
        }, ["action", "project_id", "revision"]),
    },
    {
        "name": "storyboard_audio",
        "description": "Edit: audio lanes. add(kind, path or library_id, fields), edit(clip_id, fields), remove(clip_id). "
        "A made sound plays only once added. Anchor to a shot with fields.anchor {shotId, offset}.",
        "inputSchema": _obj({
            "action": {"type": "string", "enum": ["add", "edit", "remove"]},
            "project_id": _PID, "revision": _REV, "clip_id": {"type": "string"},
            "kind": {"type": "string", "enum": ["music", "sfx", "voice", "import"]},
            "path": {"type": "string", "description": "add: the output path speak, make_music (tracks[0].path) or make_sound "
                     "returned, an upload: handle, or a file in the app's output folders."},
            "library_id": {"type": "string", "maxLength": 40, "description": "add: a Music and Audio Library track id (make_music tracks[].id) "
                           "instead of path."},
            "fields": {**_FIELDS, "description": "anchor{shotId,offset} or start, trimIn, trimOut, gainDb (leave it unset on a voice: the app measures the file and sets 0 to +12 dB so it sits over the music; "
                       "a value you give wins, 0 too), fadeIn, fadeOut, duck (music ducks under voice unless duck=false), loop, label."},
        }, ["action", "project_id", "revision"]),
    },
    {
        "name": "storyboard_generate",
        "description": "Make: new takes: all stills, then all clips. Default: shots that need work, skipping locked. "
        "Returns a job id for wait_for_job.",
        "inputSchema": _obj({
            "project_id": _PID, "revision": _REV,
            "shot_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 500},
            "what": {"type": "string", "enum": ["still", "clip", "both", "final", "redo-clip", "redo-still",
                                                "more-stills", "more-clips"],
                     "description": "final: redo only the shots marked Keep for final, with the quality image model. "
                     "redo-clip: new clip from the current still; redo-still: new still, old clip kept until remade. "
                     "more-stills / more-clips: count extra takes to pick from, only when the user asks; "
                     "the take in use stays."},
            "draft": {"type": "boolean", "description": "Make drafts: the fast image model at a smaller size. Not for "
                      "clip or both: each shot's clip size (Draft or Full size, set on Clips) decides its clip, and "
                      "pictures are made at full size."},
            "count": {"type": "integer", "description": "Variations a shot: 1, 2 or 4."},
            "take_id": {"type": "string", "maxLength": 64, "description": "more-clips, one shot: the take whose still "
                        "the clips start from (default: the take in use)."},
            "force": {"type": "boolean", "description": "Also run locked shots."},
        }, ["project_id", "revision"]),
    },
    {
        "name": "storyboard_batch",
        "description": "Make: a generate batch. status, pause (stops after the step in progress; a restart also pauses), "
        "resume(revision; a job id like generate), cancel.",
        "inputSchema": _obj({
            "action": {"type": "string", "enum": ["status", "pause", "resume", "cancel"]},
            "project_id": _PID, "revision": _REV,
            "batch_id": {"type": "string", "maxLength": 64, "description": "From generate's output or the project's batches."},
        }, ["action", "project_id", "batch_id"]),
    },
    {
        "name": "storyboard_song",
        "description": "Edit: the song a music video is cut to. attach(library_id or path), get, edit(lyrics, sections, bpm, "
        "title), remove, cut_plan(seconds; apply replaces shots), lyric_captions(timing), vocals(lip-sync slices).",
        "inputSchema": _obj({
            "action": {"type": "string", "enum": ["attach", "get", "edit", "remove", "cut_plan", "lyric_captions", "vocals"]},
            "project_id": _PID, "revision": _REV,
            "library_id": {"type": "string", "maxLength": 40, "description": "attach: a Music and Audio Library track id."},
            "path": {"type": "string", "description": "attach, vocals: upload: handle or a file in the app's output folders. "
                     "vocals without path slices the song itself (a stem follows better)."},
            "title": {"type": "string", "maxLength": 200},
            "lyrics": {"type": "array", "maxItems": 500, "items": {"type": "string", "maxLength": 200},
                       "description": "attach, edit: one caption line each."},
            "sections": {"type": "array", "maxItems": 200, "items": {"type": "object"},
                         "description": "edit: [{start, end, label}] seconds."},
            "bpm": {"type": "number", "minimum": 0, "maximum": 400, "description": "edit: 0 clears."},
            "max_shot_seconds": {"type": "number", "minimum": 0.5, "maximum": 60, "description": "cut_plan: lower cap."},
            "seconds": {"type": "number", "minimum": 1, "maximum": 3600,
                        "description": "cut_plan: the film's length (a 30 s ad: 30); only the song's first seconds are cut."},
            "apply": {"type": "boolean", "description": "cut_plan: replace the shots with the plan (one undo)."},
            "timing": {"type": "string", "enum": ["auto", "sections", "speech"],
                       "description": "lyric_captions: speech needs speech-to-text installed."},
            "language": {"type": "string", "maxLength": 16},
        }, ["action", "project_id"]),
    },
    {
        "name": "storyboard_render",
        "description": "Make: render the film to MP4 (preview by default). Returns a job id and warnings; the output has the file, "
        "path, download, warnings and extras (captions, stems). A failed render resumes when called again.",
        "inputSchema": _obj({"project_id": _PID, "revision": _REV,
                             "preview": {"type": "boolean", "description": "true (default) makes a small fast draft, not the finished "
                                         "film; pass preview: false for the final MP4."},
                             "notify": {"type": "boolean", "description": "Show a system banner on this computer when it ends."}},
                            ["project_id", "revision"]),
    },
    {
        "name": "storyboard_captions",
        "description": "Edit: captions. generate(clip_ids, language; transcribes voice clips, a job), export_srt (download), "
        "set(clip_id, cues), add(start, end, text), edit(caption_id), remove(caption_id).",
        "inputSchema": _obj({
            "action": {"type": "string", "enum": ["generate", "export_srt", "set", "add", "edit", "remove"]},
            "project_id": _PID, "revision": _REV,
            "clip_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 200, "description": "generate: voice clips (default all)."},
            "language": {"type": "string", "maxLength": 16},
            "clip_id": {"type": "string", "description": "set, add: the audio clip the captions belong to (none: the timeline's own)."},
            "caption_id": {"type": "string", "maxLength": 64},
            "cues": {"type": "array", "maxItems": 500, "items": {"type": "object"}, "description": "set: [{start, end, text}] seconds."},
            "start": {"type": "number", "minimum": 0}, "end": {"type": "number", "minimum": 0},
            "text": {"type": "string", "minLength": 1, "maxLength": 500},
        }, ["action", "project_id"]),
    },
    {
        "name": "storyboard_export_otio",
        "description": "Make: write the cut as an OpenTimelineIO file for Resolve or Premiere. Returns the file, download and warnings.",
        "inputSchema": _obj({"project_id": _PID}, ["project_id"]),
    },
]


def _store() -> Any:
    from backend_service.routes.storyboard import get_store

    return get_store()


def _need(args: dict[str, Any], *names: str) -> None:
    missing = [n for n in names if n not in args]
    if missing:
        raise ToolError(f"This action needs {', '.join(missing)}.")


def _summary(project: Any, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    from backend_service.storyboard.timeline import compute_timeline

    timeline = compute_timeline(project)
    spans = {s.id: s for s in timeline.shots}
    starts = {a.id: round(a.start, 3) for a in timeline.audio}
    return {
        "projectId": project.id,
        "revision": project.revision,
        "seconds": round(timeline.total, 3),
        "shots": [{"id": s.id, "title": s.title, "status": s.status, "locked": s.locked, "activeTake": s.activeTake,
                   "takes": len(s.takes), "seconds": round(spans[s.id].duration, 3) if s.id in spans else None}
                  for s in project.shots],
        "audio": [{"id": a.id, "kind": a.kind, "status": a.status, "start": starts.get(a.id)} for a in project.audio],
        "cast": [{"id": r.id, "kind": kind, "name": r.name, "pictures": len(r.images), **({"inEveryShot": True} if r.inEveryShot else {})}
                 for kind, refs in (("character", project.references.characters), ("place", project.references.places),
                                    ("style", project.references.styles))
                 for r in refs],
        **(extra or {}),
    }


def _run(fn: Callable[[], Any]) -> Any:
    from backend_service.storyboard.media import MediaError
    from backend_service.storyboard.render_adapter import RenderBusy
    from backend_service.storyboard.store import ProjectNotFound, RevisionConflict, StoreError

    try:
        return fn()
    except RevisionConflict as exc:
        raise ToolError(f"The project is at revision {exc.current.revision} now. Call storyboard_project get and retry.") from exc
    except ProjectNotFound as exc:
        raise ToolError(f"{exc} {_project_id_hint(str(exc))}") from exc
    except (StoreError, MediaError, RenderBusy, ValueError) as exc:
        raise ToolError(str(exc)) from exc


def _project_id_hint(message: str) -> str:
    """How to fix a project name passed as project_id (S-P: chat models of every size sent the name first, and a
    1.7B model never recovered): the id of the project with that name, or where ids come from."""
    import re

    asked = re.search(r"'(.*)'", message)
    name = asked.group(1).strip().casefold() if asked else ""
    rows = [r for r in _store().list() if str(r.get("name", "")).strip().casefold() == name] if name else []
    if len(rows) == 1:
        return f"project_id is the project's id, not its name: '{rows[0]['name']}' has the id {rows[0]['id']}."
    return "project_id is the id from storyboard_project list, not the project's name."


def _op(args: dict[str, Any], op: str, op_args: dict[str, Any]) -> Any:
    from backend_service.storyboard.ops import run_op

    return _run(lambda: run_op(_store(), str(args["project_id"]), int(args["revision"]), op, op_args))


_OUTSIDE = ("Agents can import only an upload: handle or a file inside the app's own output folders (images, videos, "
            "voice and music libraries, storyboard exports). Send other files with upload_file or POST /api/agent/uploads "
            "and pass the handle.")


def _agent_source(raw: Any) -> str:
    """An agent-named input: an ``upload:`` handle, or a file inside ``output_roots()``; anything else is refused.

    The HTTP routes (the user at the UI) may import from any path; an agent may not, or a later export would
    hand it a copy of any media file on the machine.
    """
    from backend_service.mcp_bridge.files import HANDLE_PREFIX, fetchable

    text = str(raw or "").strip()
    if text.startswith(HANDLE_PREFIX):
        return text
    real = fetchable(text) if text else None
    if real is None:
        raise ToolError(_OUTSIDE)
    return str(real)


def _cast_source(raw: Any) -> str:
    """A cast picture: what ``_agent_source`` allows, or a still of this project by its ``media/`` path (from get),
    which the op keeps inside the project folder."""
    text = str(raw or "").strip()
    if text.startswith("media/"):
        return text
    return _agent_source(text)


def _added(before: Any, after: Any, attr: str) -> str | None:
    old = {x.id for x in getattr(before, attr)}
    return next((x.id for x in getattr(after, attr) if x.id not in old), None)


# Top-level arguments that set a project default, and the project field each one sets.
_DEFAULT_ARGS = {"aspect": "aspect", "shape": "shape", "resolution": "resolution", "fps": "fps",
                 "image_model": "imageModel", "video_model": "videoModel", "voice": "voice"}


def _format_fields(args: dict[str, Any]) -> dict[str, Any]:
    """``fields`` with the top-level format and model arguments (size, aspect, shape, resolution, fps, image_model,
    video_model, voice, upscale) folded in. An exact ``size`` sets width and height, and the aspect when none is given."""
    fields = dict(args.get("fields") or {})
    defaults = dict(fields.get("defaults") or {})
    for key, field in _DEFAULT_ARGS.items():
        if args.get(key) is not None:
            defaults[field] = args[key]
    if args.get("size") is not None:
        width, height = parse_size(args["size"])
        from backend_service.storyboard.formats import aspect_for_size, is_portrait

        shape = aspect_for_size(width, height)
        asked = defaults.get("aspect", defaults.get("shape"))
        if asked is not None and asked != shape:
            # A taller size takes any of the portrait aspects (9:16, 4:5, 3:4); the export reframes to the one asked.
            if not (width < height and isinstance(asked, str) and is_portrait(asked)):
                raise ToolError(f"size {width}x{height} does not fit aspect {asked}; leave aspect out and size sets it.")
            shape = asked
        defaults.pop("shape", None)
        defaults.update(width=width, height=height, aspect=shape)
    if defaults:
        fields["defaults"] = defaults
    if args.get("upscale") is not None:
        fields["export"] = {**(fields.get("export") or {}), "upscale": args["upscale"]}
    if args.get("upscale_method") is not None:
        fields["export"] = {**(fields.get("export") or {}), "upscaleMethod": args["upscale_method"]}
    return fields


def _plan_args(args: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "brief" in args:
        out["brief"] = str(args["brief"] or "")
    if "film_seconds" in args:
        if not args["film_seconds"]:
            out["clearFilmSeconds"] = True
        else:
            out["filmSeconds"] = args["film_seconds"]
    if not out:
        raise ToolError("plan needs brief or film_seconds.")
    return out


def _brand_args(args: dict[str, Any]) -> dict[str, Any]:
    """set_brand arguments from the tool's: how shots take the film's style."""
    if args.get("style_use") is None:
        raise ToolError("brand needs style_use.")
    return {"styleUse": args["style_use"]}


def storyboard_project(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    from backend_service.mcp_bridge.jobs import CURRENT_OWNER
    from backend_service.tools.studio import CHAT_OWNER
    from backend_service.voice_clone_safety import film_edits_for

    # The lock on cloned voices is told who edits (B1649). Chat and a film's lead call this inside the app with the
    # person's own request, so they are told apart by the owner their tools set.
    with film_edits_for(getattr(ctx, "request", None), by_writer=CURRENT_OWNER.get() == CHAT_OWNER):
        return _project_action(ctx, args)


def _project_action(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    from backend_service.mcp_bridge.files import download_info
    from backend_service.routes.storyboard import import_film
    from backend_service.storyboard import bundle
    from backend_service.storyboard.models import dump
    from backend_service.storyboard.timeline import compute_timeline

    action, store = args["action"], _store()
    if action == "list":
        return {"projects": store.list()}
    if action == "create":
        _need(args, "name")
        fields = _format_fields(args)
        created = _run(lambda: store.create(str(args["name"]), fields.get("defaults")))
        if fields.get("export"):
            created = _op({"project_id": created.id, "revision": created.revision}, "edit_project", {"export": fields["export"]})
        return _summary(created, settings_info(ctx, created, True))
    if action == "import":
        from pathlib import Path

        if "file" in args:  # a bundle an earlier export made: that project's exports/<file>
            _need(args, "project_id")
            name = str(args["file"])
            exports = _run(lambda: store.folder(str(args["project_id"]))) / "exports"
            if Path(name).name != name or not name.endswith(bundle.BUNDLE_SUFFIX) or not (exports / name).is_file():
                raise ToolError(f"'{name[:80]}' is not an export of that project. Use the file name storyboard_project export returned.")
            src = exports / name
        else:
            _need(args, "path")
            if str(args["path"]).startswith("upload:"):
                raise ToolError("A .chaosfilm bundle cannot be uploaded; import one from a storyboard exports folder.")
            src = Path(_agent_source(args["path"]))
        return _summary(_run(lambda: import_film(store, src)))
    _need(args, "project_id")
    pid = str(args["project_id"])
    if action == "get":
        project = _run(lambda: store.load(pid))
        # The shot ids come first: a chat's tool result is cut at about 1800 characters, and a project with a song
        # puts its beats and sections ahead of the shots, so a model that read only `get` never saw a shot id
        # (found by the one-go music video run, 2026-11-24).
        ordered = sorted(project.shots, key=lambda s: s.order)
        shots = [{"id": s.id, "title": s.title, "seconds": round(float(s.seconds), 2), "status": s.status,
                  "hasStillPrompt": bool(s.stillPrompt.strip())} for s in ordered]
        # shotIds holds every id in film order (shot 1 first): Chat cuts a list of objects at 12, a list of ids at 100.
        return {"projectId": project.id, "revision": project.revision, "shotIds": [s.id for s in ordered], "shots": shots,
                "project": dump(project), "timeline": compute_timeline(project).as_dict()}
    if action == "export":
        path = _run(lambda: bundle.export_bundle(store, pid))
        return {"file": path.name, "download": download_info(path)}  # no local path for the agent
    _need(args, "revision")
    rev = int(args["revision"])
    if action == "edit":
        fields = _format_fields(args)
        edited = _op(args, "edit_project", fields)
        return _summary(edited, settings_info(ctx, edited, False) if {"defaults", "export"} & fields.keys() else None)
    if action == "add_ref":
        _need(args, "kind")
        name = " ".join(str(args.get("name") or "").split())
        if not name:
            raise ToolError("add_ref needs a name (the character, place or style as shots refer to it).")
        op_args = {"kind": args["kind"], "name": name, "description": str(args.get("description") or ""),
                   "images": [_cast_source(x) for x in args.get("images") or []]}
        if args.get("in_every_shot"):
            op_args["inEveryShot"] = True
        before = _run(lambda: store.load(pid))
        after = _op(args, "add_reference", op_args)
        added = next((r.id for r in after.references.all() if before.reference(r.id) is None), None)
        extra: dict[str, Any] = {"refId": added, "next": (f"Every shot has '{added}' unless its fields.castOut lists it; "
                                 if op_args.get("inEveryShot") else f"Shots keep it when fields.referenceImages lists '{added}'; ")
                                 + "leave seed unset on them."}
        if not op_args["images"] and args["kind"] != "style":
            extra["warning"] = (f"This {args['kind']} has no picture, so shots cannot keep the likeness. Make one with "
                                f"generate_image, then edit_ref add_image with its output path.")
        return _summary(after, extra)
    if action in ("edit_ref", "remove_ref"):
        _need(args, "ref_id")
        if action == "remove_ref":
            return _summary(_op(args, "remove_reference", {"refId": args["ref_id"]}))
        changes: dict[str, Any] = {k: args[k] for k in ("name", "description") if k in args}
        if args.get("add_image"):
            changes["addImage"] = _cast_source(args["add_image"])
        if "remove_image" in args:
            changes["removeImage"] = args["remove_image"]
        if "palette" in args:
            changes["palette"] = list(args["palette"] or [])
        if "in_every_shot" in args:
            changes["inEveryShot"] = bool(args["in_every_shot"])
        if "voice" in args:
            changes["voice"] = str(args["voice"] or "")
        return _summary(_op(args, "edit_reference", {"refId": args["ref_id"], **changes}))
    if action == "plan":
        return _summary(_op(args, "set_plan", _plan_args(args)))
    if action == "brand":
        return _summary(_op(args, "set_brand", _brand_args(args)))
    if action == "undo":
        return _summary(_run(lambda: store.undo(pid, rev)))
    if action == "redo":
        return _summary(_run(lambda: store.redo(pid, rev)))
    deleted = _run(lambda: store.delete(pid, rev))
    from backend_service.lead import service as lead_service

    lead_service.forget(ctx.app.state.chaosengine, pid)  # D0230: the lead thread goes with its project
    return deleted


def _cast_speakers(project_id: str, fields: dict[str, Any]) -> dict[str, Any]:
    """A line whose speaker is not in the cast goes to the Narrator, with a note, instead of being refused: the lead
    then never adds a cast member just to say a line (re-run 17 Dec: a "Passerby" in a music video)."""
    lines = fields.get("lines")
    if not isinstance(lines, list) or not lines:
        return {}
    from backend_service.storyboard.cast_voices import resolve_speaker

    project = _run(lambda: _store().load(project_id))
    moved: list[str] = []
    out = []
    for line in lines:
        line = dict(line) if isinstance(line, dict) else {"text": str(line)}
        name = " ".join(str(line.get("speaker") or "").split())
        if name and name.lower() not in ("narrator", "voice-over", "voiceover", "none") \
                and resolve_speaker(project, name) is None:
            line["speaker"] = ""
            if name not in moved:
                moved.append(name)
        out.append(line)
    fields["lines"] = out
    if not moved:
        return {}
    return {"note": f"Not in the cast: {', '.join(moved[:6])}. Their lines go to the Narrator. "
                    "Give a line to a cast member by name, or leave the speaker empty for the Narrator."}


def _song_lines(project_id: str, fields: dict[str, Any]) -> dict[str, Any]:
    """B1581: a film cut to its song takes no spoken lines from an agent: the song sings the words, and a lyric copied
    into ``lines`` was spoken over the song by a voice and stretched the beat cut. The lines are dropped, with a note;
    the owner can still type a line on the Shots step."""
    if not fields.get("lines"):
        return {}
    project = _run(lambda: _store().load(project_id))
    if project.song is None:
        return {}
    fields.pop("lines")
    return {"note": "The film is cut to its song and the song sings the words, so shots take no spoken lines here: "
                    "the lines were left out. Write only what is seen."}


def _drop_unshown(pid: str, shot_id: str | None, fields: dict[str, Any]) -> None:
    """While Do the rest writes the film: a tick its writer adds for a character the shot's words do not show goes
    (``cast.ticked_unshown``, B1699), and the run then leaves that character out of the shot. A tick the shot has
    already stays: the owner may have made it."""
    from backend_service.lead.guard import in_rest_run
    from backend_service.storyboard.cast import ticked_unshown

    ticks = fields.get("referenceImages")
    if not isinstance(ticks, list) or not in_rest_run(pid):
        return
    project = _run(lambda: _store().load(pid))
    shot = project.shot(shot_id) if shot_id else None
    words = {key: fields.get(key) or getattr(shot, key, "") or "" for key in ("title", "stillPrompt", "motionPrompt")}
    if not str(words["stillPrompt"]).strip():
        return
    had = shot.referenceImages if shot else []
    gone = ticked_unshown(project, [i for i in ticks if i not in had], " ".join(map(str, words.values())))
    fields["referenceImages"] = [i for i in ticks if i not in gone]


def storyboard_shot(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    action = args["action"]
    fields = dict(args.get("fields") or {})
    if action in ("add", "edit"):
        _drop_unshown(str(args["project_id"]), str(args.get("shot_id") or "") or None, fields)
    if "lines" in args:  # B1489: also accepted as fields.lines
        fields["lines"] = list(args["lines"] or [])
    note = (_song_lines(str(args["project_id"]), fields) or _cast_speakers(str(args["project_id"]), fields)
            if action in ("add", "edit") else {})
    if action == "add":
        before = _run(lambda: _store().load(str(args["project_id"])))
        after = _op(args, "add_shot", fields)
        return _summary(after, {"shotId": _added(before, after, "shots"), **note})
    if action == "reorder":
        _need(args, "order")
        return _summary(_op(args, "reorder", {"order": list(args["order"])}))
    _need(args, "shot_id")
    shot = {"shotId": args["shot_id"]}
    if action == "edit":
        return _summary(_op(args, "edit_shot", {**fields, **shot}), note or None)
    if action == "remove":
        return _summary(_op(args, "remove_shot", shot))
    if action in ("lock", "unlock"):
        return _summary(_op(args, "lock", {**shot, "locked": action == "lock"}))
    if action == "pick_take":
        _need(args, "take_id")
        return _summary(_op(args, "pick_take", {**shot, "takeId": args["take_id"]}))
    if action == "redo":
        return _summary(_op(args, "mark_redo", {**shot, "redo": True}))
    if action == "end_image":
        # No path clears it; a path is an upload handle or a file in the output folders, like any agent input.
        path = str(args.get("path") or "").strip()
        return _summary(_op(args, "set_end_image", {**shot, "image": _cast_source(path) if path else None}))
    if action == "vocal":  # lip sync (D-103): the next clip of this shot follows this vocal
        path = str(args.get("path") or "").strip()
        return _summary(_op(args, "set_vocal_clip", {**shot, "audio": _cast_source(path) if path else None}))
    _need(args, "path")
    from backend_service.storyboard.media import IMAGE_EXTS

    source = _agent_source(args["path"])
    if source.startswith("upload:"):
        from backend_service.helpers.media_input import InputImageError
        from backend_service.mcp_bridge.files import UPLOAD_EXTENSIONS, resolve_handle

        try:
            is_image = resolve_handle(source, UPLOAD_EXTENSIONS).suffix in IMAGE_EXTS
        except InputImageError as exc:
            raise ToolError(str(exc)) from exc
    else:
        is_image = any(source.lower().endswith(e) for e in IMAGE_EXTS)
    return _summary(_op(args, "import_take", {**shot, ("still" if is_image else "clip"): source}))


def _library_audio(item_id: str) -> str:
    """The audio file of a Music and Audio Library track, checked like any agent input."""
    from backend_service import music_library

    path = music_library.audio_path(item_id) if music_library.is_valid_id(item_id) else None
    if path is None:
        raise ToolError(f"No Music and Audio Library track '{item_id[:40]}'. Use the id make_music or music_library list returned.")
    return _agent_source(str(path))


def storyboard_audio(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    action = args["action"]
    fields = dict(args.get("fields") or {})
    if action == "add":
        _need(args, "kind")
        if ("path" in args) == ("library_id" in args):
            raise ToolError("add needs path (the output path speak, make_music or make_sound returned) or library_id "
                            "(a Music and Audio Library track id), one of them.")
        source = _library_audio(str(args["library_id"])) if "library_id" in args else _agent_source(args["path"])
        before = _run(lambda: _store().load(str(args["project_id"])))
        after = _op(args, "add_audio", {**fields, "kind": args["kind"], "path": source})
        return _summary(after, {"clipId": _added(before, after, "audio"), "lanes": lanes(after)})
    _need(args, "clip_id")
    if action == "edit":
        return _summary(_op(args, "edit_audio", {**fields, "clipId": args["clip_id"]}))
    return _summary(_op(args, "remove_audio", {"clipId": args["clip_id"]}))


def _refuse_blank_still_prompts(pid: str, what: str, shot_ids: Any) -> None:
    """A still made from a blank stillPrompt is drawn from the shot's title alone ("A 1"): ten generic pictures
    that the run then keeps. The model must write the prompts first (found by the one-go music video run, 2026-11-24)."""
    if what not in ("still", "both", "redo-still", "final", "more-stills"):
        return
    project = _run(lambda: _store().load(pid))
    wanted = set(shot_ids) if shot_ids else None
    blank = [n for n, shot in enumerate(sorted(project.shots, key=lambda s: s.order), start=1)
             if (wanted is None or shot.id in wanted) and shot.startFrom == "generate" and not shot.stillPrompt.strip()]
    if blank:
        from backend_service.keep_going.project_state import _numbers

        raise ToolError(f"Shot {_numbers(blank)} has no stillPrompt, so its picture would be drawn from the title alone. "
                        "Write each shot's stillPrompt (and motionPrompt) with storyboard_shot edit, then generate.")


PICTURES_FIRST = ("{shots} no picture yet, so a clip would be made from words alone and would not use the cast or "
                  "style pictures: faces and places would change. Make the stills first: storyboard_generate what "
                  '"still" with shot_ids {ids}, wait_for_job, then make the clips.')


def _refuse_clips_without_pictures(pid: str, what: str, shot_ids: Any, force: bool) -> None:
    """A clip batch never starts for a shot that should start from its own picture and has none (B1525 fix D): the
    lead said the stills were done and asked for clips, and seven clips came from words alone, ignoring the cast."""
    if what != "clip":
        return
    from backend_service.storyboard.batch import needs_work
    from backend_service.storyboard.stages import clip_needs_picture

    project = _run(lambda: _store().load(pid))
    wanted = set(shot_ids) if shot_ids else None
    ordered = sorted(project.shots, key=lambda s: s.order)
    lacking = [(n, shot.id) for n, shot in enumerate(ordered, start=1)
               if (shot.id in wanted if wanted is not None else needs_work(shot, what) and (force or not shot.locked))
               and clip_needs_picture(project, shot)]
    if lacking:
        import json

        from backend_service.keep_going.project_state import _numbers

        numbers = _numbers([n for n, _ in lacking])
        raise ToolError(PICTURES_FIRST.format(shots=f"Shot {numbers} has" if len(lacking) == 1 else f"Shots {numbers} have",
                                              ids=json.dumps([i for _, i in lacking])))


def _refuse_missing_models(ctx: Any, pid: str, args: dict[str, Any]) -> None:
    """AA-09: a run whose picture or clip model is not here is refused at once, as generate_image is, instead of
    failing shot by shot. ``start_batch`` checks the final pass's own picture model."""
    from backend_service.mcp_bridge import models as bridge_models
    from backend_service.mcp_bridge.tools import _pick_variant
    from backend_service.storyboard.automatic import film_model_id
    from backend_service.storyboard.batch import Batch

    what, project = str(args.get("what", "both")), _run(lambda: _store().load(pid))
    steps = _run(lambda: Batch(_store(), pid, what, lambda s, p: "", lambda s, p, i: "", shot_ids=args.get("shot_ids"),
                               force=bool(args.get("force")), count=args.get("count"), take_id=args.get("take_id")).plan(project))
    needed = {kind for _, kind, skipped in steps if not skipped}
    if "still" in needed and what != "final":
        draft = bool(args.get("draft", what.startswith("more-")))  # drafts may use a quicker model than the film's own
        if not (draft and bridge_models.default_model(ctx.request.app.state.chaosengine, "image")):
            _pick_variant(ctx, "image", film_model_id(ctx.request, project, "image"))
    if "clip" in needed:
        _pick_variant(ctx, "video", film_model_id(ctx.request, project, "video"))


def storyboard_generate(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    from backend_service.routes.storyboard import start_batch

    pid, what = str(args["project_id"]), str(args.get("what", "both"))
    _refuse_blank_still_prompts(pid, what, args.get("shot_ids"))
    _refuse_clips_without_pictures(pid, what, args.get("shot_ids"), bool(args.get("force")))
    _refuse_missing_models(ctx, pid, args)
    shot_ids = list(args["shot_ids"]) if "shot_ids" in args else None
    force = bool(args.get("force"))
    # count and take_id belong to variations: a call with them goes to the batch as it is, which refuses it.
    runs = None if "count" in args or "take_id" in args else _clip_size_runs(pid, what, shot_ids, force)
    if runs is not None:
        batches: list[Any] = []
        for n, (run_what, ids, draft) in enumerate(runs):
            # The first run is checked against the lead's revision; the next ones wait their turn behind it.
            revision = int(args["revision"]) if n == 0 else None
            batches.append(_run(lambda w=run_what, i=ids, d=draft, r=revision: start_batch(ctx.request, pid, r, w, i, force, d)))
        return _batch_job(batches[0], pid) if len(batches) == 1 else _batches_job(batches, pid)
    # A variation without ``draft`` is made at the size of what it varies; the other kinds read it as false.
    draft = args.get("draft") if what.startswith("more-") and isinstance(args.get("draft"), bool) else \
        (None if what.startswith("more-") else bool(args.get("draft")))
    batch = _run(lambda: start_batch(ctx.request, pid, int(args["revision"]), what, shot_ids, force,
                                     draft, args.get("count"), args.get("take_id")))

    return _batch_job(batch, pid)


def _clip_size_runs(pid: str, what: str, shot_ids: list[str] | None,
                    force: bool) -> list[tuple[str, list[str] | None, bool]] | None:
    """The runs a clip or both call starts so each shot's clip size (``Shot.clipSize``, Draft or Full size on Clips)
    is kept, as the step bar's ``batchRuns`` does: the draft-size shots get the pictures they lack (full size), then
    their clips at the draft size; the full-size shots one run at full size. ``(what, shot ids, draft)`` in order;
    None for the other kinds (their ``draft`` is the call's own)."""
    if what not in ("clip", "both"):
        return None
    from backend_service.storyboard.batch import needs_work

    project = _store().load(pid)
    if shot_ids is not None:
        wanted = set(shot_ids)
        shots = [s for s in project.shots if s.id in wanted]
    else:
        shots = [s for s in project.shots if needs_work(s, what) and (force or not s.locked)]
    small = [s for s in shots if s.clipSize == "draft"]
    full = [s.id for s in shots if s.clipSize != "draft"]
    if not small:
        return [(what, shot_ids, False)]
    if not full and what == "clip":
        return [("clip", shot_ids, True)]
    runs: list[tuple[str, list[str] | None, bool]] = []
    lacking = [s.id for s in small if s.startFrom == "generate" and not (s.active() is not None and s.active().still)]
    if what == "both" and lacking:
        runs.append(("still", lacking, False))
    runs.append(("clip", [s.id for s in small], True))
    if full:
        runs.append((what, full, False))
    return runs


def _batches_job(batches: list[Any], pid: str) -> dict[str, Any]:
    """One job for ``wait_for_job`` over the runs of one call, in order: it ends when the last one ends."""

    def run() -> tuple[dict[str, Any], list[str]]:
        results: list[Any] = []
        states: list[str] = []
        for batch in batches:
            batch.done.wait()
            record = batch.record()
            states.append(record.state)
            results += record.results
        worst = next((s for s in ("failed", "cancelled", "paused") if s in states), states[-1] if states else "done")
        return _batch_end({"batchIds": [b.id for b in batches], "batchId": batches[0].id, "state": worst, "projectId": pid}, results)

    def cancel() -> bool:
        return any([b.cancel() for b in batches])

    def progress() -> dict[str, Any]:
        live = next((b for b in batches if not b.done.is_set()), batches[-1])
        return live.progress()

    return _submitted(STORE.submit("storyboard", f"storyboard {batches[0].id}", run, cancel=cancel, progress=progress))


def _result_note(result: Any) -> str:
    """One batch step for Chat; a failed one leads with the plain sentence and its code (audit change 5)."""
    if result.state == "failed":
        from backend_service.storyboard.failure import result_failure

        failed = result_failure(result)
        return f"{result.shotId} {result.kind}: failed ({failed['code']}) - {failed['message']} Raw: {result.error or ''}"
    return f"{result.shotId} {result.kind}: {result.state}{' - ' + result.error if result.error else ''}"


def _batch_end(output: dict[str, Any], results: list[Any]) -> tuple[dict[str, Any], list[str]]:
    """What the job of a run says at its end. With some shots made the job is done and ``output.state`` says
    "failed"; with every shot it tried failed the job itself is (AA-09: an agent goes by the job's state)."""
    # Failed and skipped steps first: Chat shows only the first three notes of a job.
    notes = [_result_note(r) for r in sorted(results, key=lambda r: r.state == "done")]
    made = {(r.shotId, r.kind) for r in results if r.state == "done"}  # one variation of a shot may fail beside others
    failed = {r.shotId for r in results if r.state == "failed" and (r.shotId, r.kind) not in made}
    if output["state"] == "failed" and failed == {r.shotId for r in results if r.state != "skipped"}:
        raise JobFailed(f"Every shot failed. {next(_result_note(r) for r in results if r.state == 'failed')}", output, notes)
    return output, notes


def _batch_job(batch: Any, pid: str) -> dict[str, Any]:
    """A job for ``wait_for_job`` that ends when the batch run ends (done, failed, cancelled or paused)."""

    def run() -> tuple[dict[str, Any], list[str]]:
        batch.done.wait()
        record = batch.record()
        return _batch_end({"batchId": batch.id, "state": record.state, "projectId": pid}, record.results)

    return _submitted(STORE.submit("storyboard", f"storyboard {batch.id}", run, cancel=batch.cancel,
                                 progress=batch.progress))


def storyboard_batch(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    from backend_service.routes.storyboard import _batch_info
    from backend_service.routes.storyboard_long import resume_batch
    from backend_service.storyboard.batch import get_batch
    from backend_service.storyboard.batch_queue import cancel_paused

    action, pid, bid = args["action"], str(args["project_id"]), str(args["batch_id"])

    def info() -> dict[str, Any]:
        try:
            return _batch_info(pid, bid)
        except Exception as exc:  # noqa: BLE001 - the route's 404 as a tool error
            raise ToolError(_readable(exc)) from exc

    if action == "status":
        return info()
    live = get_batch(bid)
    running = live is not None and live.project_id == pid and not live.done.is_set()
    if action == "pause":
        if not running:
            raise ToolError("That batch is not running.")
        return {"pausing": live.pause(), "batchId": bid}  # type: ignore[union-attr]
    if action == "cancel":
        if running:
            return {"cancelled": live.cancel(), "batchId": bid}  # type: ignore[union-attr]
        return {"cancelled": _run(lambda: cancel_paused(_store(), pid, bid)), "batchId": bid}
    _need(args, "revision")
    batch = _run(lambda: resume_batch(ctx.request, pid, bid, int(args["revision"])))
    return _batch_job(batch, pid)


def _song_edit(args: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "title" in args:
        out["title"] = " ".join(str(args["title"] or "").split())[:200]
    if "lyrics" in args:
        out["lyrics"] = [" ".join(str(x).split())[:200] for x in args["lyrics"] or [] if str(x).strip()]
    if "sections" in args:
        out["sections"] = list(args["sections"] or [])
    if "bpm" in args:
        if args["bpm"]:
            out["bpm"] = args["bpm"]
        else:
            out["clearBpm"] = True
    if not out:
        raise ToolError("edit needs lyrics, sections, bpm or title.")
    return out


def storyboard_song(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    from backend_service.routes import storyboard_long
    from backend_service.storyboard import lyrics

    action, pid, store = args["action"], str(args["project_id"]), _store()
    if action == "get":
        project = _run(lambda: store.load(pid))
        song = project.song.model_dump(mode="json") if project.song else None
        if song is not None:
            song["beats"] = len(song["beats"])  # the count; the list is long and an agent rarely needs it
        return {"projectId": pid, "revision": project.revision, "song": song}
    if action == "cut_plan":
        plan = _run(lambda: storyboard_long.cut_plan(ctx.request, pid, args.get("max_shot_seconds"),
                                                    length_seconds=args.get("seconds")))
        if not args.get("apply"):
            return plan
        _need(args, "revision")
        applied = _op(args, "apply_plan", {"mode": "replace", "shots": plan["shots"]})
        return _summary(applied, {"note": plan["note"], "clipSeconds": plan["clipSeconds"]})
    _need(args, "revision")
    rev = int(args["revision"])
    if action == "attach":
        library_id = args.get("library_id")
        if (library_id is None) == ("path" not in args):
            raise ToolError("attach needs library_id or path (one of them).")
        path = None if library_id is not None else _agent_source(args["path"])
        lines = args.get("lyrics")
        text = "\n".join(str(x) for x in lines) if isinstance(lines, list) and lines else None
        project, analysis = _run(lambda: storyboard_long.attach_song(pid, rev, library_id, path, args.get("title"),
                                                                    lyrics_text=text))
        return _summary(project, {"song": analysis})
    if action == "edit":
        return _summary(_op(args, "edit_song", _song_edit(args)))
    if action == "remove":
        return _summary(_op(args, "clear_song", {}))
    if action == "vocals":  # FU-371: each shot gets its slice of the vocal, sung, with a 0.4 s lead-in
        stem = _agent_source(args["path"]) if args.get("path") else None
        project, vocals = _run(lambda: storyboard_long.song_vocals(pid, rev, stem))
        return _summary(project, {"vocals": vocals})
    timing, language = str(args.get("timing") or "auto"), str(args.get("language") or "")

    def run() -> tuple[dict[str, Any], list[str]]:
        project, used, notes = lyrics.make(store, pid, rev, timing, language)
        return {"projectId": pid, "revision": project.revision, "timing": used, "captions": len(project.captions)}, notes

    try:
        project = store.load(pid)
        if timing == "speech" and not lyrics.speech_status()[0]:
            raise ToolError(lyrics.speech_status()[1] or "Speech-to-text is not available.")
        if project.song is None or not project.song.lyrics:
            raise ToolError("The project needs a song with lyrics first (storyboard_song attach, then edit lyrics).")
    except ToolError:
        raise
    except Exception as exc:  # noqa: BLE001 - a missing project as a tool error
        raise ToolError(str(exc)) from exc
    return _submitted(STORE.submit("voice", f"lyrics {pid}", run))


def _extras(pid: str, files: list[str]) -> list[dict[str, Any]]:
    """Files a render wrote next to the film (captions, stems): name plus download, never a local path."""
    from backend_service.mcp_bridge.files import download_info

    folder = _store().folder(pid)
    return [{"file": rel, "download": download_info(folder / rel)} for rel in files if (folder / rel).is_file()]


def storyboard_render(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    from backend_service.routes.storyboard import start_render
    from backend_service.storyboard.render_adapter import RENDERS

    from backend_service.mcp_bridge.jobs import CURRENT_OWNER
    from backend_service.tools.studio import CHAT_OWNER

    pid = str(args["project_id"])
    preview = bool(args.get("preview", True))
    # Chat's model talks to the user at this computer: it is told to say the path word for word (it once made one
    # up, FU-209).
    local = CURRENT_OWNER.get() == CHAT_OWNER
    before = render_warnings(_run(lambda: _store().load(pid)), preview)
    job = _run(lambda: start_render(pid, int(args["revision"]), preview, bool(args.get("notify", False))))

    def run() -> tuple[dict[str, Any], list[str]]:
        job.done.wait()
        if job.state == "cancelled":
            from backend_service.progress import GenerationCancelled

            raise GenerationCancelled("render cancelled")
        if job.state != "done":
            info = job.describe()
            resume = (f" {info['shotsReady']} of {info['shotsTotal']} shots are rendered; call storyboard_render again to resume."
                      if info.get("resumable") else "")
            raise RuntimeError((job.error or f"render {job.state}") + resume)
        path = str(job.out_path.resolve())  # the job store adds the download for it
        output: dict[str, Any] = {"path": path, "file": job.out_path.name, "preview": job.preview, "projectId": pid,
                                  "extras": _extras(pid, job.extras)}
        warnings = [*before, *job.warnings]
        if warnings:
            output["warnings"] = warnings
        if not local:
            return output, warnings
        return output, [f"The film is saved at {path}. Tell the user this exact path.", *warnings]

    def progress() -> dict[str, Any]:
        import time

        fraction = float(job.fraction or 0.0)
        info: dict[str, Any] = {"phase": job.message or "rendering", "step": round(fraction * 100), "totalSteps": 100}
        elapsed = time.time() - float(job.started_at or time.time())
        if fraction >= 0.15 and elapsed > 0:  # the pace so far; earlier than that the guess is noise
            info["etaSeconds"], info["etaBasis"] = round(elapsed / fraction * (1 - fraction)), "steps"
        return info

    submitted = _submitted(STORE.submit("storyboard", f"render {pid}", run, cancel=lambda: RENDERS.cancel(pid), progress=progress))
    return {**submitted, "warnings": before} if before else submitted


def storyboard_captions(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    from backend_service.mcp_bridge.files import download_info
    from backend_service.storyboard import captions
    from backend_service.storyboard.timeline import compute_timeline

    action, pid, store = args["action"], str(args["project_id"]), _store()
    if action == "export_srt":
        project = _run(lambda: store.load(pid))
        items = captions.cues(project, compute_timeline(project, ready_only=True))
        if not items:
            raise ToolError("There are no captions to export. Call storyboard_captions generate first.")
        path = _run(lambda: captions.write_srt(project, store.folder(pid), items))
        return {"file": path.name, "cues": len(items), "download": download_info(path)}
    _need(args, "revision")
    rev = int(args["revision"])
    clip = {"clipId": args["clip_id"]} if "clip_id" in args else {}
    if action == "generate":
        language, clip_ids = str(args.get("language") or ""), list(args["clip_ids"]) if "clip_ids" in args else None
        if clip_ids:  # an unknown id fails now, with the valid ones, not later as a failed job (FU-209)
            project = _run(lambda: store.load(pid))
            _run(lambda: captions.check_clip_ids(project, clip_ids))

        def run() -> tuple[dict[str, Any], list[str]]:
            project, notes = captions.generate(store, pid, rev, clip_ids, language)
            return {"projectId": pid, "revision": project.revision, "captions": len(project.captions)}, list(notes)

        return _submitted(STORE.submit("voice", f"captions {pid}", run))
    if action == "set":
        _need(args, "cues")
        return _summary(_op(args, "set_captions", {"cues": list(args["cues"]), **clip}))
    if action == "add":
        _need(args, "start", "end", "text")
        return _summary(_op(args, "add_caption", {k: args[k] for k in ("start", "end", "text")} | clip))
    _need(args, "caption_id")
    if action == "edit":
        changes = {k: args[k] for k in ("start", "end", "text") if k in args}
        return _summary(_op(args, "edit_caption", {"captionId": args["caption_id"], **changes}))
    return _summary(_op(args, "remove_caption", {"captionId": args["caption_id"]}))


def storyboard_export_otio(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
    from backend_service.mcp_bridge.files import download_info
    from backend_service.storyboard import otio_export

    pid, store = str(args["project_id"]), _store()
    project = _run(lambda: store.load(pid))
    path, warnings = _run(lambda: otio_export.write_otio(project, store.folder(pid)))
    return {"file": path.name, "download": download_info(path), "warnings": warnings}


STORYBOARD_HANDLERS: dict[str, Callable[[Any, dict[str, Any]], dict[str, Any]]] = {
    "storyboard_project": storyboard_project,
    "storyboard_shot": storyboard_shot,
    "storyboard_audio": storyboard_audio,
    "storyboard_generate": storyboard_generate,
    "storyboard_batch": storyboard_batch,
    "storyboard_song": storyboard_song,
    "storyboard_render": storyboard_render,
    "storyboard_captions": storyboard_captions,
    "storyboard_export_otio": storyboard_export_otio,
}
