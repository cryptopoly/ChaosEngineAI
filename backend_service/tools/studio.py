"""Studio tools for the project lead (D-60, D0230): the agent bridge's studio tools, offered to the chat model in
process.

In a project's lead thread ``studio_registry`` returns a registry with the usual chat
tools plus a chosen subset of the bridge's tools (images, video, speech, music, sounds, Storyboard, the
job tools). Each call runs the bridge's own handler with a chat context: the scopes are fixed to
``read`` and ``generate`` (no ``files``, no ``download``, no ``clone``), jobs go on the same job store and
heavy-job queue with owner ``chat``, and results are trimmed (paths and short summaries, no base64, no
download links) so small models keep their context. Renders need the user's approval first; that gate
lives in ``studio_gate`` and runs in the agent loop, not here. A lead's calls are held to its own project, its
format and its models by ``lead.guard.LeadGuard``. A plain chat thread never gets these tools.
"""

from __future__ import annotations

import copy
import json
import threading
from typing import Any, Callable

from backend_service.tools import BaseTool, StructuredToolOutput, ToolRegistry
from backend_service.tools.studio_tiers import SINGLE_RENDERS, TierHolder, apply_tier, current, variant_for

# What the chat model may do. Never "files" (download links, uploads, exports), "download" or "clone".
CHAT_SCOPES = frozenset({"read", "generate"})
# Job owner for the shared job store; the per-owner unfinished-job cap applies to Chat as one owner.
CHAT_OWNER = "chat"
# How long one wait_for_job blocks in Chat (the external /mcp tool stays at 60 s). A 4-clip LTX storyboard takes
# about 25 minutes on an M4 Max, so 30 minutes lets a normal batch finish inside one call; a longer job gets
# a "still running" answer and the model calls again (a repeat wait on a job costs no tool-use iteration).
# It matches the 30-minute limit the plan card already uses for a user's answer.
CHAT_WAIT_CAP_SECONDS = 30 * 60
_WAIT_SLICE_SECONDS = 0.5

# The bridge tools Chat gets, in the order the model sees them. Left out on purpose: recommend_models and
# upload_file / transcribe (paths and uploads), storyboard_export_otio (a download), the cloned-voice tools.
STUDIO_TOOL_NAMES = (
    "system_status",
    "list_models",
    "list_voices",
    "generate_image",
    "generate_video",
    "speak",
    "make_music",
    "make_sound",
    "wait_for_job",
    "job_status",
    "list_jobs",
    "cancel_job",
    "storyboard_project",
    "storyboard_shot",
    "storyboard_audio",
    "storyboard_generate",
    "storyboard_batch",
    "storyboard_render",
    "storyboard_captions",
    "storyboard_song",
    "music_library",
)

# Actions taken out of a grouped tool's enum for Chat: file moves need the files scope, and deletes are
# permanent, so the user does those in the app.
_DROPPED_ACTIONS = {
    "storyboard_project": {"export", "import", "delete"},
    "storyboard_batch": {"pause"},  # the batch bar has Pause; a lead resumes what a restart cut off, or drops it
    "storyboard_captions": {"export_srt"},
    # Timing lyrics by speech runs a job with no plan card in Chat; the user does that in the app.
    "storyboard_song": {"lyric_captions"},
    "music_library": {"delete"},
}
# Arguments taken out of a schema for Chat (base64 previews cost a small model its whole context).
_DROPPED_ARGS = {"generate_image": {"include_preview"}, "wait_for_job": {"timeout_seconds"}}
# Input-image arguments: in Chat they must be app outputs or upload: handles, never any file on the disk.
_INPUT_IMAGE_ARGS = {"generate_image": ("reference_images",), "generate_video": ("start_image", "end_image")}
_WAIT_NOTE = (
    "Read: waits until the job finishes (up to 30 minutes) and shows progress to the user meanwhile. "
    "Call it once per job; if it says still running, call it again."
)
_INPUT_NOTE = " Input images: only files the app made (output folders) or upload: handles."
# Job tools that name a job: Chat only sees and acts on the jobs it started.
_OWN_JOB_TOOLS = {"job_status", "wait_for_job", "cancel_job"}
# Keys removed from every result before the model sees it.
_STRIPPED_KEYS = {"previewBase64", "download", "data_base64"}
_MAX_RESULT_CHARS = 1800
_MAX_LIST_ITEMS = 12
# A list of short strings is a list of ids (shot ids, model ids, voice ids): kept whole up to this many, since an id
# the model never sees is one it guesses (a 30-shot film showed only 12 shot ids, 2026-11-24).
_MAX_ID_ITEMS = 100
_ID_CHARS = 64
# Keys that say what the model acts on next. They lead the answer so the cut at _MAX_RESULT_CHARS never takes them
# (a job's notes came before its output and error; an added shot's id came after the whole shot list).
_FIRST_KEYS = ("error", "next", "jobId", "state", "projectId", "revision", "shotId", "clipId", "refId", "batchId",
               "path", "file", "ids", "warning", "output")

def _bridge() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from backend_service.mcp_bridge.tools import HANDLERS, TOOLS

    return TOOLS, HANDLERS


def chat_schema(tool: dict[str, Any], lead: bool = False) -> dict[str, Any]:
    """The bridge schema with Chat's dropped actions and arguments removed; a lead also loses the actions that
    make, list or import a project and Undo / Redo (``lead.guard``)."""
    schema = copy.deepcopy(tool["inputSchema"])
    props = schema.get("properties", {})
    for arg in _DROPPED_ARGS.get(tool["name"], ()):
        props.pop(arg, None)
    dropped = set(_DROPPED_ACTIONS.get(tool["name"], ()))
    if lead and tool["name"] == "storyboard_project":
        from backend_service.lead.guard import DROPPED_ACTIONS

        dropped |= DROPPED_ACTIONS
    if dropped and "action" in props:
        props["action"]["enum"] = [a for a in props["action"]["enum"] if a not in dropped]
    return schema


def needs_approval(name: str, args: dict[str, Any] | None = None) -> bool:
    """True for a call that renders (starts a job): image, video, speech, music, sound, storyboard generate/render."""
    from backend_service.mcp_bridge.scopes import starts_job

    return starts_job(name, args or {})


_STORYBOARD_RENDERS = ("storyboard_generate", "storyboard_batch", "storyboard_render")
# S1 (FU-179): the storyboard renders Chat started and that may still run, by what they make, so a repeat of the
# same request returns that job instead of asking the user to approve the same render again.
_ACTIVE_RENDERS: dict[tuple[Any, ...], str] = {}
_ACTIVE_LOCK = threading.Lock()


def render_signature(name: str, args: dict[str, Any]) -> tuple[Any, ...] | None:
    """What a storyboard render makes (project, kind, shots, force; the batch it resumes; or project and preview).
    None for other tools."""
    if name == "storyboard_generate":
        shots = args.get("shot_ids")
        return (name, str(args.get("project_id")), str(args.get("what") or "both"),
                tuple(sorted(str(s) for s in shots)) if isinstance(shots, list) else None, bool(args.get("force")))
    if name == "storyboard_batch" and args.get("action") == "resume":
        return (name, str(args.get("project_id")), str(args.get("batch_id")))
    if name == "storyboard_render":
        return (name, str(args.get("project_id")), bool(args.get("preview", True)))
    return None


def running_render(name: str, args: dict[str, Any]) -> Any | None:
    """The unfinished Chat job that makes exactly this storyboard render, or None."""
    from backend_service.mcp_bridge.jobs import FINISHED, STORE

    signature = render_signature(name, args)
    if signature is None:
        return None
    with _ACTIVE_LOCK:
        job_id = _ACTIVE_RENDERS.get(signature)
    job = STORE.get(job_id) if job_id else None
    if job is None or job.state in FINISHED:
        with _ACTIVE_LOCK:
            if _ACTIVE_RENDERS.get(signature) == job_id:
                _ACTIVE_RENDERS.pop(signature, None)
        return None
    return job


def _remember_render(name: str, args: dict[str, Any], payload: Any) -> None:
    signature = render_signature(name, args)
    if signature is not None and isinstance(payload, dict) and payload.get("jobId"):
        with _ACTIVE_LOCK:
            _ACTIVE_RENDERS[signature] = str(payload["jobId"])


def _stale_text(revision: int) -> str:
    return f"The project is at revision {revision} now. Call storyboard_project get and retry."


def _storyboard_problem(name: str, args: dict[str, Any], check_revision: bool) -> str | None:
    """Why a storyboard generate or render would be refused before it starts (the handler's own checks), or None."""
    from backend_service.routes.storyboard import get_store
    from backend_service.storyboard.batch import Batch, BatchRefused
    from backend_service.storyboard.store import StoreError

    store = get_store()
    try:
        project = store.load(str(args["project_id"]))
    except StoreError as exc:
        return str(exc)
    if check_revision and project.revision != int(args["revision"]):
        return _stale_text(project.revision)
    if name != "storyboard_generate":
        return None
    try:
        batch = Batch(store, project.id, str(args.get("what") or "both"), make_still=lambda s, p: None,
                      make_clip=lambda s, p, i: None, shot_ids=list(args["shot_ids"]) if "shot_ids" in args else None,
                      force=bool(args.get("force")), draft=bool(args.get("draft")))
        steps = batch.plan(project)
    except BatchRefused as exc:
        return str(exc)
    if not any(reason is None for _, _, reason in steps):
        from backend_service.storyboard.batch import NOTHING_TO_REDO, REDO

        return NOTHING_TO_REDO if batch.what in REDO else "Nothing to generate: every shot is done, locked or an upload."
    return None


def precheck(name: str, args: dict[str, Any], *, check_revision: bool = True) -> str | None:
    """Why a render call would be refused before it starts, or None. The gate asks this before it shows a plan
    card, so the user is never asked to approve a call that cannot run (S1, FU-179): the model reads the reason
    and fixes the call first. Same checks and words as ``StudioTool.execute_structured`` and the handlers."""
    from backend_service.mcp_bridge.jobs import STORE, JobLimitError
    from backend_service.mcp_bridge.scopes import required_scope
    from backend_service.mcp_bridge.tools import validate

    tools, _ = _bridge()
    tool = next((t for t in tools if t["name"] == name), None)
    if tool is None or name not in STUDIO_TOOL_NAMES:
        return None
    problem = validate(chat_schema(tool), args)
    if problem:
        return f"Invalid input for {name}: {problem}."
    if required_scope(name, args) not in CHAT_SCOPES:
        return f"Chat cannot use {name} with these arguments. Ask the user to do it in the app."
    refused = _chat_input_problem(name, args)
    if refused:
        return refused
    try:
        STORE.check_capacity(CHAT_OWNER)
    except JobLimitError as exc:
        return str(exc)
    if name in _STORYBOARD_RENDERS:
        try:
            return _storyboard_problem(name, args, check_revision)
        except Exception:  # noqa: BLE001 - when the check itself fails, the card shows and the handler decides
            return None
    return None


def guard_answer(guard: Any, name: str, args: dict[str, Any]) -> StructuredToolOutput | None:
    """The refusal for a call a lead may not make (``lead.guard``), or None. ``ownerOnly`` on it ("format" or
    "model") pauses the lead's run with a question for the owner."""
    refusal = guard.check(name, args) if guard is not None else None
    if refusal is None:
        return None
    data: dict[str, Any] = {"tool": name, "error": refusal.text}
    if refusal.owner:
        data["ownerOnly"] = refusal.owner
    return StructuredToolOutput(text=f"Error: {refusal.text}", render_as="studio", data=data)


def ready_answer(name: str, args: dict[str, Any], *, check_revision: bool = True) -> StructuredToolOutput | None:
    """The answer for a render call that needs no plan card: the reason it cannot run, or the job already making
    exactly this storyboard render. None when the call needs the user's approval."""
    job = running_render(name, args)  # first: the running batch has moved the revision on
    if job is not None:
        return already_running(name, job)
    problem = precheck(name, args, check_revision=check_revision)
    if problem:
        return StructuredToolOutput(text=f"Error: {problem}", render_as="studio", data={"tool": name, "error": problem})
    return None


def already_running(name: str, job: Any) -> StructuredToolOutput:
    """The answer for a repeat of a storyboard render that is running: that job, not a new one."""
    info = trim_result({**job.describe(), "next": f"This render is already running as {job.id}, so it was not "
                                                  "started again. Call wait_for_job with this jobId."})
    return StructuredToolOutput(text=_text(info), render_as="studio", data={"tool": name, "alreadyRunning": True, **info})


# B1525 fix K: a lead told that its render starts when the reply ends called wait_for_job 148 more times in the same
# turn, holding the 28 GB writer for 190 s. After that first answer, a wait in the same turn returns at once with a
# firm stop, and the third ends the turn for the model (``endTurn``), so the writer steps aside for the render.
WAITS_IN_A_TURN = 3
WAIT_AGAIN_TEXT = ("Stop waiting: this render cannot start until your reply ends, so a wait here never finishes. Do "
                   "not call wait_for_job again. End your turn now; the app tells you when the job is done.")
WAIT_ENDED_TEXT = ("The app ended this turn so the render can start. It tells you when the job is done.")


class TurnWaits:
    """How many times this chat turn's waits were answered with "the render starts when your reply ends"."""

    def __init__(self) -> None:
        self.told = 0


class TurnRevisions:
    """Project revisions this chat turn's own edits made. A storyboard generate or render that names a revision
    older than the project's is moved to the current one when every change in between was this turn's own edit:
    the model added a shot and asked for the stills in one reply, both with the revision it last saw (S1)."""

    def __init__(self) -> None:
        self._own: dict[str, set[int]] = {}

    def record(self, payload: Any) -> None:
        if isinstance(payload, dict) and payload.get("projectId") and isinstance(payload.get("revision"), int):
            self._own.setdefault(str(payload["projectId"]), set()).add(int(payload["revision"]))

    def rebase(self, args: dict[str, Any]) -> None:
        from backend_service.routes.storyboard import get_store

        pid, asked = str(args.get("project_id")), args.get("revision")
        own = self._own.get(pid)
        if not own or not isinstance(asked, int):
            return
        try:
            current = get_store().load(pid).revision
        except Exception:  # noqa: BLE001 - the handler reports a bad project
            return
        if asked < current and all(r in own for r in range(asked + 1, current + 1)):
            args["revision"] = current


def _trim(value: Any, depth: int = 0) -> Any:
    if isinstance(value, dict):
        return {k: _trim(v, depth + 1) for k, v in value.items() if k not in _STRIPPED_KEYS and v is not None}
    if isinstance(value, list):
        ids = all(isinstance(v, str) and len(v) <= _ID_CHARS for v in value)
        cap = _MAX_ID_ITEMS if ids else _MAX_LIST_ITEMS
        items = [_trim(v, depth + 1) for v in value[:cap]]
        if len(value) > cap:
            items.append(f"... {len(value) - cap} more")
        return items
    if isinstance(value, str) and len(value) > 400:
        return value[:400] + "..."
    return value


def trim_result(payload: Any) -> dict[str, Any]:
    """A short copy of a tool answer: no base64, no download links, lists cut to 12 (id lists to 100), long strings
    cut, and the keys the model acts on next (error, ids, state, output) first, notes last."""
    trimmed = _trim(payload) if isinstance(payload, dict) else {"result": _trim(payload)}
    if isinstance(trimmed.get("notes"), list):
        trimmed["notes"] = trimmed["notes"][:3]
    first = {k: trimmed[k] for k in _FIRST_KEYS if k in trimmed}
    rest = {k: v for k, v in trimmed.items() if k not in first and k != "notes"}
    return {**first, **rest, **({"notes": trimmed["notes"]} if "notes" in trimmed else {})}


def _text(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, separators=(",", ":"), default=str)
    return text if len(text) <= _MAX_RESULT_CHARS else text[:_MAX_RESULT_CHARS] + "...(cut)"


class StudioTool(BaseTool):
    """One bridge tool, run in process with Chat's scopes and job owner."""

    def __init__(self, tool: dict[str, Any], handler: Any, app_request: Any,
                 is_cancelled: Callable[[], bool] | None = None, revisions: TurnRevisions | None = None,
                 defer: Callable[[str, dict[str, Any]], StructuredToolOutput | None] | None = None,
                 watch: Any = None, tier: Any = "standard", guard: Any = None,
                 waits: TurnWaits | None = None, thread: str | None = None) -> None:
        self._tool = tool
        # The chat this tool runs for (B1496): its jobs carry it, and another chat's jobs are not this one's.
        self._thread = thread
        self._waits = waits or TurnWaits()  # one per chat turn, shared by its tools
        # The project lead's rules (D0230, ``lead.guard.LeadGuard``): one project, the owner's format and models.
        self._guard = guard
        # The chat's quality tier (FU-241): a single image or clip never runs above it.
        self._tier = tier
        # Keep going's stall guard (FU-207, ``keep_going.stall.TurnWatch``): ends a wait on a job without progress.
        self._watch = watch
        # Keep going's "free GPU memory while rendering" (FU-191): an approved render may be kept for after the
        # turn; ``defer`` returns the answer for the model then, or None to run it now.
        self._defer = defer
        self._revisions = revisions or TurnRevisions()
        self._is_cancelled = is_cancelled or (lambda: False)
        self._handler = handler
        self._request = app_request
        self._schema = chat_schema(tool, lead=guard is not None)

    @property
    def name(self) -> str:
        return str(self._tool["name"])

    @property
    def description(self) -> str:
        if self.name == "wait_for_job":
            return _WAIT_NOTE
        note = _INPUT_NOTE if self.name in _INPUT_IMAGE_ARGS else ""
        return str(self._tool["description"]) + note

    @property
    def provenance(self) -> str:
        return "studio"

    def parameters_schema(self) -> dict[str, Any]:
        return self._schema

    def execute(self, **kwargs: Any) -> str:
        return self.execute_structured(**kwargs).text

    # -- long waits (wait_for_job) -----------------------------------------

    def long_running(self, arguments: dict[str, Any]) -> bool:
        return self.name == "wait_for_job"

    def budget_key(self, arguments: dict[str, Any]) -> str | None:
        return str(arguments.get("job_id") or "") or None if self.name == "wait_for_job" else None

    def live_progress(self, arguments: dict[str, Any]) -> dict[str, Any] | None:
        """The job as the card shows it while the wait blocks (state, progress with elapsed and time left)."""
        from backend_service.mcp_bridge.jobs import STORE

        job = STORE.get(str(arguments.get("job_id") or ""))
        return None if job is None else {"tool": self.name, "waiting": True, **trim_result(job.describe())}

    def _wait(self, args: dict[str, Any]) -> StructuredToolOutput:
        """Block until the job is done, the user cancels the chat turn, or the cap passes."""
        import time

        from backend_service.mcp_bridge.jobs import STORE

        job = STORE.get(str(args["job_id"]))
        if self._waits.told:  # already told in this turn: answer at once, and end the turn at the cap
            self._waits.told += 1
            again: dict[str, Any] = {"afterReply": True, "next": WAIT_AGAIN_TEXT}
            if self._waits.told >= WAITS_IN_A_TURN:
                again.update(next=WAIT_ENDED_TEXT, endTurn=True)
            info = trim_result({**job.describe(), **again, "waitedSeconds": 0.0})
            return StructuredToolOutput(text=_text(info), render_as="studio", data={"tool": self.name, **info})
        started = time.monotonic()
        cancelled = stalled = after_reply = False
        try:
            while not job.done.wait(_WAIT_SLICE_SECONDS):
                if self._after_reply():
                    after_reply = True
                    break
                if self._watch is not None and self._watch.stalled(job):
                    stalled = True
                    break
                if self._is_cancelled():
                    cancelled = True
                    break
                if time.monotonic() - started >= CHAT_WAIT_CAP_SECONDS:
                    break
        finally:
            if self._watch is not None:
                self._watch.finish()
        extra: dict[str, Any] = {}
        if stalled:
            extra["stalled"] = True
            extra["next"] = (f"Keep going stopped. {self._watch.reason} The job was left as it is. Tell the user, "
                             "then end your turn.")
        elif after_reply:
            from backend_service.helpers.chat_room import WAIT_TEXT

            extra["afterReply"] = True
            extra["next"] = WAIT_TEXT
            self._waits.told += 1
        elif cancelled:
            extra["next"] = "The user stopped the chat. The job keeps running; do not call wait_for_job again unless asked."
        elif not job.done.is_set():
            extra["next"] = "Still running after 30 minutes. Call wait_for_job again to keep waiting."
        extra["waitedSeconds"] = round(time.monotonic() - started, 1)
        info = trim_result({**job.describe(), **extra})  # "next" leads, so the cut never takes it
        return StructuredToolOutput(text=_text(info), render_as="studio", data={"tool": self.name, **info})

    def _after_reply(self) -> bool:
        """B1462: a render is held until this reply ends (the chat model is unloaded for it then), so waiting for
        any job here would wait on ourselves."""
        try:
            from backend_service.helpers.chat_room import waiting_for_reply
            from backend_service.mcp_bridge.tools import _state, make_context

            return waiting_for_reply(_state(make_context(self._request)))
        except Exception:  # noqa: BLE001 - a wait is never broken by this check
            return False

    def _gpu_full(self, args: dict[str, Any]) -> str | None:
        """Why this render cannot run beside the chat model on this card, or None."""
        try:
            from backend_service.keep_going.gpu_swap import chat_fills_gpu_message
            from backend_service.mcp_bridge.tools import _state, make_context

            return chat_fills_gpu_message(_state(make_context(self._request)), self.name, args)
        except Exception:  # noqa: BLE001 - a memory read never blocks a render
            return None

    def execute_structured(self, **kwargs: Any) -> StructuredToolOutput:
        from backend_service.mcp_bridge.jobs import CURRENT_OWNER, CURRENT_THREAD, STORE, JobLimitError
        from backend_service.mcp_bridge.scopes import required_scope
        from backend_service.mcp_bridge.tools import ToolError, make_context, validate

        args = dict(kwargs)
        if self.name == "wait_for_job":
            args.pop("timeout_seconds", None)  # Chat always waits for the job (up to the cap)
        if self._guard is not None:
            args = self._guard.pin(self.name, args)
            refusal = guard_answer(self._guard, self.name, args)
            if refusal is not None:  # before the schema check: the reason, not "action must be one of"
                return refusal
        problem = validate(self._schema, args)
        if problem:
            return self._error(f"Invalid input for {self.name}: {problem}.")
        scope = required_scope(self.name, args)
        if scope not in CHAT_SCOPES:
            return self._error(f"Chat cannot use {self.name} with these arguments. Ask the user to do it in the app.")
        refused = _chat_input_problem(self.name, args) or _foreign_job_problem(self.name, args, self._thread)
        if refused:
            return self._error(refused)
        tier_notes: list[str] = []
        if self.name in SINGLE_RENDERS and not (isinstance(self._tier, TierHolder) and self._tier.exempts(args)):
            from backend_service.mcp_bridge.tools import _state

            try:
                args, tier_notes = apply_tier(current(self._tier), self.name, args,
                                              variant_for(self.name, args.get("model"), _state(make_context(self._request))))
            except Exception:  # noqa: BLE001 - a tier never blocks a render; without the app state the call runs as asked
                tier_notes = []
        if self._defer is not None and needs_approval(self.name, args):
            kept = self._defer(self.name, args)
            if kept is not None:
                return kept
        full = self._gpu_full(args) if needs_approval(self.name, args) else None
        if full:
            return self._error(full)
        from backend_service.lead.guard import LEAD_PROJECT

        token = CURRENT_OWNER.set(CHAT_OWNER)
        thread_token = CURRENT_THREAD.set(self._thread)
        lead_token = LEAD_PROJECT.set(self._guard.project_id if self._guard is not None else None)
        try:
            if needs_approval(self.name, args):
                STORE.check_capacity()
            if self.name == "wait_for_job":
                return self._wait(args)
            if self.name in _STORYBOARD_RENDERS:
                already = running_render(self.name, args)
                if already is not None:  # an identical call earlier in this reply started it a moment ago
                    return already_running(self.name, already)
                self._revisions.rebase(args)
            if self.name == "list_jobs":
                payload = _own_jobs(args, self._thread)
            else:
                payload = self._handler(make_context(self._request), args)
            if self.name.startswith("storyboard_"):
                self._revisions.record(payload)
            _remember_render(self.name, args, payload)
        except (ToolError, JobLimitError) as exc:
            return self._error(str(exc))
        except Exception as exc:  # noqa: BLE001 - a tool bug is a readable answer, never a dead chat
            return self._error(f"{self.name} failed: {type(exc).__name__}: {exc}")
        finally:
            LEAD_PROJECT.reset(lead_token)
            CURRENT_THREAD.reset(thread_token)
            CURRENT_OWNER.reset(token)
        if tier_notes and isinstance(payload, dict):
            payload = {**payload, "qualityNotes": tier_notes}
        trimmed = trim_result(payload)
        return StructuredToolOutput(text=_text(trimmed), render_as="studio", data={"tool": self.name, **trimmed})

    def _error(self, message: str) -> StructuredToolOutput:
        return StructuredToolOutput(text=f"Error: {message}", render_as="studio", data={"tool": self.name, "error": message})


def chat_input_allowed(value: Any) -> bool:
    """An upload: handle, or a file inside the app's output folders (resolved, then a parent-prefix check)."""
    from backend_service.mcp_bridge.files import HANDLE_PREFIX, fetchable

    text = str(value or "").strip()
    return bool(text) and (text.startswith(HANDLE_PREFIX) or fetchable(text) is not None)


def _chat_input_problem(name: str, args: dict[str, Any]) -> str | None:
    for arg in _INPUT_IMAGE_ARGS.get(name, ()):
        raw = args.get(arg)
        values = raw if isinstance(raw, list) else ([raw] if raw else [])
        for value in values:
            if not chat_input_allowed(value):
                return (f"{arg} '{value}' is not allowed in Chat: use an image the app made (its path from a "
                        "finished job) or an upload: handle.")
    return None


def _is_own_job(job: Any, thread: str | None) -> bool:
    """A Chat job of this chat. A job without a chat (made before jobs carried one) and a tool without one (a
    render Keep going starts after the turn) are not told apart."""
    if job.owner != CHAT_OWNER:
        return False
    job_thread = getattr(job, "thread", None)
    return thread is None or job_thread is None or job_thread == thread


def _foreign_job_problem(name: str, args: dict[str, Any], thread: str | None = None) -> str | None:
    if name not in _OWN_JOB_TOOLS:
        return None
    from backend_service.mcp_bridge.jobs import STORE

    job = STORE.get(str(args.get("job_id") or ""))
    if job is None or not _is_own_job(job, thread):
        return f"Unknown job '{args.get('job_id')}'. Chat only sees the jobs it started; call list_jobs."
    return None


def _own_jobs(args: dict[str, Any], thread: str | None = None) -> dict[str, Any]:
    from backend_service.mcp_bridge.jobs import MAX_KEPT, STORE

    jobs = [j for j in STORE.list(args.get("state"), MAX_KEPT) if _is_own_job(j, thread)]
    return {"jobs": [_job_row(j) for j in jobs[: int(args.get("limit", 20))]]}


def _job_row(job: Any) -> dict[str, Any]:
    """One job of list_jobs, short: a whole describe() (notes, progress, output) let only two or three jobs past the
    cut, and list_jobs is how the model finds a lost job id. job_status has the rest."""
    row: dict[str, Any] = {"jobId": job.id, "kind": job.kind, "label": job.label, "state": job.state}
    if job.error:
        row["error"] = job.error
    output = job.output if isinstance(job.output, dict) else {}
    if output.get("path") or output.get("file"):
        row["path"] = output.get("path") or output.get("file")
    return row


def studio_tools(app_request: Any, is_cancelled: Callable[[], bool] | None = None,
                 defer: Callable[[str, dict[str, Any]], StructuredToolOutput | None] | None = None,
                 watch: Any = None, storyboard: bool = True, tier: str = "standard",
                 guard: Any = None, thread: str | None = None) -> list[StudioTool]:
    tools, handlers = _bridge()
    by_name = {t["name"]: t for t in tools}
    revisions = TurnRevisions()  # one per chat turn, shared by its storyboard tools
    waits = TurnWaits()
    return [StudioTool(by_name[n], handlers[n], app_request, is_cancelled, revisions, defer, watch, tier, guard, waits,
                       thread)
            for n in STUDIO_TOOL_NAMES if n in by_name and n in handlers and (storyboard or not n.startswith("storyboard_"))]


def studio_registry(app_request: Any, base: ToolRegistry, available: list[str] | None,
                    is_cancelled: Callable[[], bool] | None = None,
                    defer: Callable[[str, dict[str, Any]], StructuredToolOutput | None] | None = None,
                    watch: Any = None, storyboard: bool = True, tier: str = "standard",
                    guard: Any = None, thread: str | None = None) -> ToolRegistry:
    """The chat tools (``available`` of ``base``, all when None) plus the studio tools (without the Storyboard
    ones when ``storyboard`` is off)."""
    registry = ToolRegistry()
    for tool in base.list_tools():
        if available is None or tool.name in available:
            registry.register(tool)
    for tool in studio_tools(app_request, is_cancelled, defer, watch, storyboard, tier, guard, thread):
        registry.register(tool)
    return registry
