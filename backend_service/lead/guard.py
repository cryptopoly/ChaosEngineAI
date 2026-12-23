"""What a lead's tool calls may not do (D0230): the format and the models are the owner's.

``LeadGuard`` is asked before a Studio tool runs in a lead thread, and before a render is put on a plan card. It
refuses: another project (made, listed, imported or named), a change to the film's size, shape, frame rate, models
or export size, Undo and Redo (they could take back an edit the owner made), and a single render with a model
that is not the project's. ``pin`` fills in the project's model where a render names none, so "the fastest
installed" is never picked behind the owner's back. While Do the rest drives the thread it also refuses a call out
of the flow's order, and a plain render (image, clip, speech, sound) the step does not use (``rest.order_refusal``). Each refusal tells the model to say what does not fit and
stop; ``owner`` on a refusal ("format" or "model") is what pauses the run with a question for the owner.
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass
from typing import Any, Callable

# The project a lead's tool call is running for, read where a batch picks its models (``routes.storyboard``).
LEAD_PROJECT: contextvars.ContextVar[str | None] = contextvars.ContextVar("lead_project", default=None)
# The projects whose lead Do the rest drives, by the last call checked (each is checked right before it runs).
_IN_REST_RUN: set[str] = set()


def in_rest_run(project_id: str) -> bool:
    """This is a tool call of the project's lead while Do the rest drives it: what it changes is the app's own work,
    not the owner's (D0303, ``storyboard.deps.kept_fresh``)."""
    return LEAD_PROJECT.get() == project_id and project_id in _IN_REST_RUN

SAY_AND_STOP = "Say what does not fit in one sentence and stop: the owner decides."
ONE_PROJECT = "You lead one project, id {pid}. {what} Work on project {pid} only."
FORMAT_REFUSED = ("The film's size, shape, frame rate and models are the owner's and you may not change them "
                  "({what}). " + SAY_AND_STOP)
TYPE_REFUSED = "'{arg}' must be {kind}, so this was not run. Send it again in the shape the tool asks for."
MODEL_MISSING = ("The {kind} model this film is made with, or the engine it runs on, is not installed, and no other model "
                 "may be used instead. Ask the owner, in one sentence, to install what is missing or to pick another "
                 "model in Project settings, then stop.")
MODEL_REFUSED = ("This film is made with {own}, the owner's choice, so '{asked}' cannot be used. Leave model out "
                 "or use {own}. If {own} does not fit, " + SAY_AND_STOP[0].lower() + SAY_AND_STOP[1:])
UNDO_REFUSED = "Undo and Redo are the owner's. Make the edit you want with storyboard_project edit or storyboard_shot."
REST_RENDER_REFUSED = ("Do the rest stops before Export: the owner checks the film and renders it. Do not render; do the "
                       "next step that is missing, or say in one line that the steps are done.")

# storyboard_project actions a lead never gets (on top of the ones no chat gets).
DROPPED_ACTIONS = frozenset({"create", "list", "import", "undo", "redo"})
# Top-level storyboard_project arguments that set the format or a model.
_FORMAT_ARGS = ("size", "aspect", "shape", "resolution", "fps", "image_model", "video_model", "upscale", "upscale_method")
# fields.defaults keys that are the format or a model (voice is not).
_FORMAT_DEFAULTS = frozenset({"width", "height", "fps", "imageModel", "finalImageModel", "videoModel", "exportPreset",
                              "resolution", "aspect", "shape"})
_FORMAT_EXPORT = frozenset({"upscale", "upscaleMethod"})
_RENDER_KIND = {"generate_image": "image", "generate_video": "video"}
# Single renders outside a project's flow: held to the step while Do the rest is on (``rest.order_refusal``).
_RENDER_TOOLS = ("generate_image", "generate_video", "speak", "make_music", "make_sound")


@dataclass
class Refusal:
    text: str
    owner: str | None = None  # "format" or "model": the run pauses and the app asks the owner


class LeadGuard:
    """The rules for one lead thread. ``models(kind)`` gives the ids the project renders with (image: the stills
    model and the final-pass one; video: the clips model), resolved by the same picker a batch uses."""

    def __init__(self, project_id: str, models: Callable[[str], list[str]] | None = None,
                 before_export: Callable[[], bool] | None = None,
                 rest_step: Callable[[], str | None] | None = None) -> None:
        self.project_id = project_id
        self._models = models or (lambda kind: [])
        # True while "Do the rest for me" drives this thread: it stops before Export, so the film is not rendered.
        self._before_export = before_export or (lambda: False)
        # The step "Do the rest for me" is on (None when it does not drive this thread): it keeps the flow's order.
        self._rest_step = rest_step or (lambda: None)

    def pin(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """``args`` with the project's model named when a single render leaves it out."""
        kind = _RENDER_KIND.get(name)
        if kind is None or args.get("model"):
            return args
        own = self._models(kind)
        return {**args, "model": own[0]} if own else args

    def check(self, name: str, args: dict[str, Any]) -> Refusal | None:
        pid = self.project_id
        step = self._rest_step() if name.startswith("storyboard_") or name in _RENDER_TOOLS else None
        (_IN_REST_RUN.discard if step is None else _IN_REST_RUN.add)(pid)
        wrong = _wrong_type(args)
        if wrong is not None:
            return Refusal(TYPE_REFUSED.format(arg=wrong[0], kind=wrong[1]))
        action = str(args.get("action") or "") if name == "storyboard_project" else ""
        if action in ("create", "import"):
            return Refusal(ONE_PROJECT.format(pid=pid, what="The project exists, so do not make another."))
        if action == "list":
            return Refusal(ONE_PROJECT.format(pid=pid, what="Other projects are not yours to read."))
        if action in ("undo", "redo"):
            return Refusal(UNDO_REFUSED)
        if name == "storyboard_render" and self._before_export():
            return Refusal(REST_RENDER_REFUSED)
        asked = args.get("project_id")  # on a single render it files the result under that project
        if asked is not None and asked != pid:
            return Refusal(ONE_PROJECT.format(pid=pid, what=f"Project '{asked[:70]}' is not yours."))
        if name in ("storyboard_generate", "storyboard_shot", *_RENDER_TOOLS):
            from backend_service.keep_going.rest import order_refusal

            out_of_order = order_refusal(step, name, args, pid)
            if out_of_order:
                return Refusal(out_of_order)
        changed = _format_changes(args) if action == "edit" else []
        if changed:
            return Refusal(FORMAT_REFUSED.format(what=", ".join(changed)), owner="format")
        kind = _RENDER_KIND.get(name)
        if kind is not None:
            own = self._models(kind)
            if not own:
                return Refusal(MODEL_MISSING.format(kind=kind), owner="model")
            if args.get("model") and str(args["model"]) not in own:
                return Refusal(MODEL_REFUSED.format(own=own[0], asked=str(args["model"])[:80]), owner="model")
        return None


def _wrong_type(args: dict[str, Any]) -> tuple[str, str] | None:
    """(argument, what it must be) for the first argument the rules look into that is not of the type they expect.
    It is refused, never passed on: a later step may still read it (a list of pairs becomes a dict)."""
    for key in ("action", "project_id", "model"):
        if args.get(key) is not None and not isinstance(args[key], str):
            return key, "a string"
    fields = args.get("fields")
    if fields is not None and not isinstance(fields, dict):
        return "fields", "an object"
    for key in ("defaults", "export"):
        if fields and fields.get(key) is not None and not isinstance(fields[key], dict):
            return f"fields.{key}", "an object"
    return None


def _format_changes(args: dict[str, Any]) -> list[str]:
    """The format and model settings a storyboard_project edit tries to set, by the name the model used."""
    changed = [key for key in _FORMAT_ARGS if args.get(key) is not None]
    fields = args.get("fields") or {}  # objects, checked by _wrong_type
    changed += [f"defaults.{key}" for key in fields.get("defaults") or {} if key in _FORMAT_DEFAULTS]
    changed += [f"export.{key}" for key in fields.get("export") or {} if key in _FORMAT_EXPORT]
    return changed


def project_models(app_request: Any, project_id: str) -> Callable[[str], list[str]]:
    """``models(kind)`` for a project: the ids its batches render with now, read fresh on every call. Empty when the
    project's own model is not installed: the final-pass one does not stand in for it."""

    def models(kind: str) -> list[str]:
        from backend_service.routes.storyboard import _final_model, _project_variant, get_store
        from backend_service.storyboard.automatic import film_model_id

        try:
            project = get_store().load(project_id)
        except Exception:  # noqa: BLE001 - a project that cannot be read pins nothing; the tool reports it
            return []
        d = project.defaults
        asked = ([film_model_id(app_request, project, "image"), _final_model(app_request, project)] if kind == "image"
                 else [film_model_id(app_request, project, "video")])
        out: list[str] = []
        for model in asked[:1] + [m for m in asked[1:] if m]:
            variant = _project_variant(app_request, kind, model)[0]
            if variant is None and model == asked[0]:
                return []
            if variant is not None and str(variant["id"]) not in out:
                out.append(str(variant["id"]))
        return out

    return models
