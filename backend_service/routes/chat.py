from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request, UploadFile, File
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from backend_service.helpers import image_preview
from backend_service.i18n import localized_detail
from backend_service.models import (
    AddVariantRequest,
    DelveMessageRequest,
    CreateSessionRequest,
    ForkSessionRequest,
    UpdateSessionRequest,
    GenerateRequest,
)
from backend_service.state import chat_pictures
from backend_service.tools import registry as tool_registry

router = APIRouter()


@router.post("/api/chat/sessions")
def create_session(request: Request, body: CreateSessionRequest) -> dict[str, Any]:
    state = request.app.state.chaosengine
    session = state.create_session(title=body.title)
    return {"session": session}


@router.get("/api/chat/sessions/{session_id}")
def get_session(request: Request, session_id: str) -> dict[str, Any]:
    """One chat with all its messages."""
    return {"session": request.app.state.chaosengine.chat_session(session_id)}


class ChatSearchRequest(BaseModel):
    words: str = Field(max_length=1000)


@router.post("/api/chat/search")
def search_chats(request: Request, body: ChatSearchRequest) -> dict[str, Any]:
    """The ids of the chats with these words in the title, a message or its reasoning. A POST, so the words do not
    end up in the server's log of addresses."""
    return {"ids": request.app.state.chaosengine.search_chats(body.words)}


@router.post("/api/chat/sessions/{session_id}/delve/{message_index}")
def delve_message(
    request: Request, session_id: str, message_index: int, body: DelveMessageRequest | None = None,
) -> dict[str, Any]:
    """Phase 3.6: re-process an assistant message with a critique pass.

    The currently-loaded model re-reads the answer with a reviewer's
    framing and produces a Critique / Revised answer pair. The result
    attaches as a ``Delve critique`` variant on the message so the
    frontend's existing variant card surfaces it without bespoke UI.
    """
    state = request.app.state.chaosengine
    try:
        session = state.delve_message(
            session_id=session_id,
            message_index=message_index,
            message_id=body.messageId if body else None,
        )
    except ValueError as exc:
        # FU-042: wrap with the localized envelope so the React error
        # parser can surface a translated message when the catalog has
        # one, falling back to the raw English ``str(exc)`` otherwise.
        raise HTTPException(
            status_code=400,
            detail=localized_detail(request, str(exc)),
        ) from exc
    return {"session": session}


@router.post("/api/chat/sessions/{session_id}/variants")
def add_message_variant(request: Request, session_id: str, body: AddVariantRequest) -> dict[str, Any]:
    """Phase 2.5: generate a sibling variant of an assistant message
    using a different model. Returns the updated session payload so
    the frontend can swap its local copy in one round-trip."""
    state = request.app.state.chaosengine
    try:
        session = state.add_message_variant(
            session_id=session_id,
            message_index=body.messageIndex,
            message_id=body.messageId,
            model_ref=body.modelRef,
            model_name=body.modelName,
            canonical_repo=body.canonicalRepo,
            source=body.source,
            path=body.path,
            backend=body.backend,
            max_tokens=body.maxTokens,
            temperature=body.temperature,
        )
    except ValueError as exc:
        # FU-042: wrap with the localized envelope so the React error
        # parser can surface a translated message when the catalog has
        # one, falling back to the raw English ``str(exc)`` otherwise.
        raise HTTPException(
            status_code=400,
            detail=localized_detail(request, str(exc)),
        ) from exc
    return {"session": session}


@router.post("/api/chat/sessions/{session_id}/fork")
def fork_session(request: Request, session_id: str, body: ForkSessionRequest) -> dict[str, Any]:
    """Phase 2.4: fork an existing thread at a chosen message.

    Returns the freshly-created session payload (same shape as
    create_session) plus the parent linkage on its
    `parentSessionId` / `forkedAtMessageIndex` fields. Frontend
    swaps the active chat to the new fork and lets the user
    continue divergently.
    """
    state = request.app.state.chaosengine
    try:
        session = state.fork_session(
            source_session_id=session_id,
            fork_at_message_index=body.forkAtMessageIndex,
            message_id=body.messageId,
            title=body.title,
        )
    except ValueError as exc:
        # FU-042: wrap with the localized envelope so the React error
        # parser can surface a translated message when the catalog has
        # one, falling back to the raw English ``str(exc)`` otherwise.
        raise HTTPException(
            status_code=400,
            detail=localized_detail(request, str(exc)),
        ) from exc
    return {"session": session}


@router.patch("/api/chat/sessions/{session_id}")
def update_session(request: Request, session_id: str, body: UpdateSessionRequest) -> dict[str, Any]:
    state = request.app.state.chaosengine
    session = state.update_session(session_id, body)
    return {"session": session}


@router.delete("/api/chat/sessions/{session_id}")
def delete_session(request: Request, session_id: str) -> dict[str, Any]:
    state = request.app.state.chaosengine
    result = state.delete_session(session_id)
    from backend_service import keep_going

    keep_going.for_state(state).forget(session_id)  # FU-191: a deleted chat takes its Keep going run with it
    return result


@router.post("/api/chat/generate")
def generate(request: Request, body: GenerateRequest) -> dict[str, Any]:
    state = request.app.state.chaosengine
    return state.generate(body)


@router.post("/api/chat/generate/stream")
def generate_stream(request: Request, body: GenerateRequest):
    state = request.app.state.chaosengine
    return state.generate_stream(body, app_request=request)


@router.post("/api/chat/generate/{session_id}/cancel")
def cancel_generate(request: Request, session_id: str) -> dict[str, Any]:
    """Mark an in-flight chat generation for cancellation.

    The streaming loop checks this flag between events and stops gracefully,
    persisting whatever output has accumulated. Returning is fast — the
    actual stream termination happens on the client's open SSE connection.
    """
    state = request.app.state.chaosengine
    from backend_service import keep_going

    keep_going.on_chat_cancel(state, session_id)  # FU-191: Stop in the chat also ends a Keep going run
    return state.request_cancel_chat(session_id)


@router.get("/api/chat/sessions/{session_id}/images/{name}")
def session_picture(request: Request, session_id: str, name: str, size: int | None = None) -> Response:
    """A picture sent in this chat, by the name in its message: whole, or at most ``size`` pixels a side."""
    file = chat_pictures.picture_file(request.app.state.chaosengine, session_id, name)
    if file is None:
        raise HTTPException(status_code=404, detail="This chat has no such picture.")
    shown: tuple[Path | bytes, str] | None = file, chat_pictures.PICTURE_TYPES[file.suffix]
    if size is not None and file.suffix in image_preview.PICTURE_TYPES:
        if size not in image_preview.PREVIEW_SIZES:
            raise HTTPException(status_code=400, detail=f"size is one of {', '.join(map(str, image_preview.PREVIEW_SIZES))}.")
        shown = image_preview.preview(file, file.parent, size)
    if shown is None:
        raise HTTPException(status_code=404, detail="This picture cannot be read.")
    body, kind = shown
    headers = {"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=86400"}
    if isinstance(body, Path):
        return FileResponse(body, media_type=kind, headers=headers)
    return Response(body, media_type=kind, headers=headers)


@router.get("/api/chat/sessions/{session_id}/documents")
def list_session_documents(request: Request, session_id: str) -> dict[str, Any]:
    state = request.app.state.chaosengine
    return {"documents": state.list_documents(session_id)}


@router.post("/api/chat/sessions/{session_id}/documents")
async def upload_session_document(request: Request, session_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    state = request.app.state.chaosengine
    raw = await file.read()
    # Text extraction (a PDF can take seconds) and chunking run in a worker thread, not on the event loop,
    # where they held up every other request, the health poll included.
    document = await run_in_threadpool(state.upload_document, session_id, file.filename or "document", raw)
    return {"document": document}


@router.delete("/api/chat/sessions/{session_id}/documents/{doc_id}")
def delete_session_document(request: Request, session_id: str, doc_id: str) -> dict[str, Any]:
    state = request.app.state.chaosengine
    return state.delete_document(session_id, doc_id)


@router.get("/api/tools")
def list_tools() -> dict[str, Any]:
    """List all available agent tools with their schemas.

    Each entry carries a `provenance` field, ``"builtin"`` for the in-tree
    tools (web search, calculator, file reader, code executor).
    """
    tools = tool_registry.list_tools()
    return {
        "tools": [
            {
                "name": t.name,
                "description": t.description,
                "schema": t.openai_schema(),
                "provenance": getattr(t, "provenance", "builtin"),
            }
            for t in tools
        ],
    }


# ---------------------------------------------------------------------------
# D-60: studio tools in Chat. The plan card's decision, and the job cards' status, cancel and media.
# These sit under /api/, so only the app's own token reaches them (never an agent token).
# ---------------------------------------------------------------------------


class StudioPlanDecision(BaseModel):
    decisions: dict[str, Literal["approve", "deny"]] = Field(default_factory=dict)
    edit: bool = False  # "Edit by chat": decline everything, the model asks what to change
    alwaysAllow: bool = False  # "Always allow renders in this chat"
    tier: Literal["draft", "standard", "final"] | None = None  # quality picked on the card (FU-241)
    keepTier: bool = False  # "use for the rest of this chat"
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)  # Expert fields per call id (FU-241)


@router.post("/api/chat/studio/plans/{plan_id}/decision")
def decide_studio_plan(request: Request, plan_id: str, body: StudioPlanDecision) -> dict[str, Any]:
    from backend_service.tools.studio_gate import clean_overrides, decide, pending_plan

    overrides: dict[str, dict[str, Any]] = {}
    if body.overrides and not body.edit:
        waiting = pending_plan(plan_id)
        if waiting is not None:
            try:
                overrides = clean_overrides(waiting, body.overrides, request.app.state.chaosengine)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from None
    plan = decide(plan_id, dict(body.decisions), edit=body.edit, always_allow=body.alwaysAllow, tier=body.tier,
                  keep_tier=body.keepTier, overrides=overrides)
    if plan is None:
        raise HTTPException(status_code=404, detail=localized_detail(
            request, "This plan is no longer waiting (answered, cancelled or timed out)."))
    return {"planId": plan.id, "decisions": plan.decisions, "edit": plan.edit, "alwaysAllow": plan.always_allow}


@router.get("/api/chat/studio/sessions/{session_id}/turn")
def studio_turn(session_id: str) -> dict[str, Any]:
    """S-J: whether a chat's studio turn is still running and the plan cards it waits on. A reloaded window
    asks this for a thread whose last message has no reply yet, shows the cards again and waits for the reply.
    ``partial`` is the reply so far (text, reasoning, tool calls) while it runs (FU-208)."""
    from backend_service.tools.studio_gate import pending_for_session, turn_running
    from backend_service.tools.studio_live import partial

    running = turn_running(session_id)
    return {"sessionId": session_id, "running": running, "plans": pending_for_session(session_id),
            "partial": partial(session_id) if running else None}


def _chat_job(request: Request, job_id: str) -> Any:
    from backend_service.mcp_bridge.jobs import STORE
    from backend_service.tools.studio import CHAT_OWNER

    job = STORE.get(job_id)
    if job is None or job.owner != CHAT_OWNER:
        raise HTTPException(status_code=404, detail=localized_detail(request, "Unknown chat job."))
    return job


@router.get("/api/chat/studio/jobs/{job_id}")
def studio_job_status(request: Request, job_id: str) -> dict[str, Any]:
    from backend_service.tools.studio import trim_result

    return {"job": trim_result(_chat_job(request, job_id).describe())}


@router.post("/api/chat/studio/jobs/{job_id}/cancel")
def cancel_studio_job(request: Request, job_id: str) -> dict[str, Any]:
    from backend_service.mcp_bridge.jobs import STORE
    from backend_service.tools.studio import trim_result

    job = _chat_job(request, job_id)
    return {"cancelRequested": STORE.cancel(job), "job": trim_result(job.describe())}


@router.get("/api/chat/studio/jobs/{job_id}/media")
def studio_job_media(request: Request, job_id: str, track: int = 0) -> FileResponse:
    """The file a finished chat job made: its own output path, and only inside the app's output folders."""
    from backend_service.mcp_bridge.files import fetchable

    job = _chat_job(request, job_id)
    output = job.output or {}
    paths = [t.get("path") for t in output.get("tracks") or [] if isinstance(t, dict)] or [output.get("path")]
    real = fetchable(str(paths[track])) if job.state == "done" and 0 <= track < len(paths) and paths[track] else None
    if real is None:
        raise HTTPException(status_code=404, detail=localized_detail(request, "This job has no file to show."))
    return FileResponse(real)


@router.get("/api/chat/studio/tiers")
def studio_tiers(request: Request) -> dict[str, Any]:
    """Draft, Standard and Final for every installed image and video model: size, fps, steps and a time each."""
    from backend_service.tools.studio_tiers import DEFAULT_TIER, TIERS, tiers_table

    return {"default": DEFAULT_TIER, "tiers": list(TIERS), "models": tiers_table(request.app.state.chaosengine)}


class StudioPriceRequest(BaseModel):
    tool: Literal["generate_image", "generate_video"]
    arguments: dict[str, Any] = Field(default_factory=dict)


@router.post("/api/chat/studio/price")
def price_studio_render(request: Request, body: StudioPriceRequest) -> dict[str, Any]:
    """Size, frames, fps, steps and a time for a single render as typed under Expert on the plan card."""
    from backend_service.tools.studio_gate import price_call

    return price_call(body.tool, dict(body.arguments), request.app.state.chaosengine)
