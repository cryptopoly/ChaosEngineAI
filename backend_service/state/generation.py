"""Chat generation entrypoints for ``ChaosEngineState``.

Two helpers lifted out of ``state/__init__.py``:

* ``generate`` — synchronous chat completion. Resolves the effective
  runtime profile (request → session → launch_preferences cascade),
  reloads the model when the profile changed, runs RAG retrieval,
  invokes either the agent loop (when ``enableTools``) or the plain
  ``runtime.generate``, and returns the session + assistant message
  + runtime status payload routes hand back to the UI.
* ``generate_stream`` — SSE streaming version. Same profile cascade
  + RAG injection, then yields ``phase`` / ``token`` /
  ``reasoning`` / ``toolCallStart`` / ``toolCallResult`` / ``done``
  events. Ships with five guards (memory pre-flight, output-length
  runaway, repetition / loop, tok/s floor, in-stream panic + thermal)
  that abort or surface warnings without wedging the UI.

Both take the ``ChaosEngineState`` instance as the first argument so
the class methods stay 1-line wrappers.

Extracted as part of the v0.8.0 Phase 1a-11 refactor.
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException

from backend_service.helpers.request_guards import RequestNotUsable
from backend_service.inference.base import GenerationResult
from backend_service.state.metrics import speculative_profile
from backend_service.models import GenerateRequest, LoadModelRequest
from backend_service.state.replies import (
    Failure,
    ReplyCount,
    StreamingReply as StreamingResponse,
    error_text,
    on_own_thread,
    reply_failure,
    with_unanswered_joined,
)
from backend_service.state._helpers import (
    _build_history_with_reasoning,
    _owner_only,
    _build_sampler_overrides,
    _compose_chat_system_prompt,
    _history_token_budget,
    tool_block_tokens,
)


if TYPE_CHECKING:
    from backend_service.state import ChaosEngineState



def _refuse_while_chat_model_away(state: Any) -> None:
    """B1462: the chat model stepped aside for a render and comes back when it ends. Loading it now would put it
    next to the render it made room for, so the message is refused with the reason."""
    from backend_service.helpers.chat_room import AWAY_TEXT, away

    if away(state):
        raise HTTPException(status_code=409, detail=AWAY_TEXT)


def _refuse_swap_under_lead(state: Any, session_id: str | None) -> None:
    """D0230: a chat message never swaps the model out from under a project lead that is working with it."""
    from backend_service import keep_going, lead

    if state.runtime.loaded_model is None or lead.is_lead(session_id):
        return
    working = keep_going.for_state(state).working_lead()
    if working is not None:
        raise HTTPException(status_code=409, detail=(
            f"A project lead is working with {state.runtime.loaded_model.name}, so another model cannot be loaded "
            "now. Stop the lead in its project, or send this message with the model that is loaded."))


def _load_for_chat(state: Any, request: LoadModelRequest, session_id: str | None = None) -> None:
    """Load the model a chat message names; a load that fails answers with its reason, as ``/api/models/load`` does.

    Without this a refused load (MLX on Windows, a folder without weights) reached the client as a bare
    "Internal Server Error" with no reason.
    """
    from backend_service.state.lifecycle import ModelNotDownloaded

    _refuse_while_chat_model_away(state)
    _refuse_swap_under_lead(state, session_id)
    try:
        state.load_model(request)
    except (HTTPException, RequestNotUsable):
        raise
    except ModelNotDownloaded as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        detail = str(exc) or "Unknown error during model loading."
        state.add_log("runtime", "error", f"Load failed for {request.modelRef}: {detail}")
        raise HTTPException(status_code=500, detail=detail) from exc


@contextmanager
def _keep_going_start_guard(state: Any, session_id: str | None, user_turn: bool):
    """A user message can start a Keep going run (it is the brief). If the turn then cannot start because the model
    will not load, the run stops with that reason instead of staying "running" with no turn behind it."""
    try:
        yield
    except Exception as exc:
        if user_turn and session_id:
            from backend_service import keep_going as _keep_going

            detail = str(getattr(exc, "detail", None) or exc) or "The model did not load."
            outcome = _keep_going.TurnOutcome(
                session_id=session_id, error=detail, extra={"runId": None, "modelMissing": True})
            # The controller is never called while the state lock is held (its own lock is taken first elsewhere),
            # and this runs inside that lock: tell it from a thread that starts as the error leaves the lock.
            threading.Thread(target=_keep_going.on_turn_finished, args=(state, outcome), daemon=True,
                             name="keep-going-start-failed").start()
        raise


def _answer_lead_with_reason(state: Any, session: dict[str, Any], prompt: str, reason: str) -> None:
    """What an owner wrote to their project lead got no answer (state lock held): the reason is the reply, since that
    thread always alternates. In a plain chat the message stays as it is, without a reply."""
    messages = session["messages"]
    if not messages or messages[-1].get("role") != "user" or messages[-1].get("text") != prompt:
        return
    messages.append({"role": "assistant", "text": f"(No answer: {reason})", "metrics": None,
                     "createdAt": int(time.time() * 1000)})


def _own_reply_index(messages: list[dict[str, Any]], user_message: dict[str, Any]) -> int:
    """Where a turn's reply goes: right after its own message, found by its words when the client has sent the thread
    back meanwhile (a deleted message), else at the end."""
    own = next((n for n, m in enumerate(messages) if m is user_message), None)
    if own is None:
        own = next((n for n in reversed(range(len(messages)))
                    if messages[n].get("role") == "user" and messages[n].get("text") == user_message["text"]), None)
    return len(messages) if own is None else own + 1


def _apply_canonical_hint(state: Any, hint: str | None) -> None:
    """Record a client's repo hint on the loaded model only when the model's own path agrees (L-16)."""
    loaded = state.runtime.loaded_model
    if not hint or loaded is None:
        return
    checked = state._resolve_canonical_repo(model_ref=loaded.ref, path=loaded.path, canonical_repo=hint)
    if checked and loaded.canonicalRepo != checked:
        loaded.canonicalRepo = checked

def _backend_hint(state: Any, model_ref: str | None, backend: str | None) -> str | None:
    """The engine a turn runs on: the loaded model's when it is the one asked for, else the request's backend."""
    loaded = state.runtime.loaded_model
    if loaded is not None and model_ref and loaded.ref == model_ref:
        return getattr(loaded, "engine", None) or backend
    return backend


def _desired_vision(state: Any, request: GenerateRequest, launch_preferences: dict[str, Any]) -> bool:
    """The Vision setting a reload for this turn keeps: the request's, else the loaded model's, else the saved one."""
    if request.vision is not None:
        return bool(request.vision)
    loaded = state.runtime.loaded_model
    if loaded is not None and getattr(loaded, "visionAvailable", False) is True:
        return getattr(loaded, "vision", False) is True
    return bool(launch_preferences.get("vision", False))


VISION_OFF_DETAIL = (
    "This model reads images only with Vision on, and it was loaded with Vision off. "
    "Reload it with Vision on (launch settings) and send the image again."
)


def _refuse_images_without_vision(state: Any, request: GenerateRequest) -> None:
    """Images for a GGUF loaded without its projector are refused, not dropped: the reply would ignore them."""
    loaded = state.runtime.loaded_model
    if (
        request.images
        and loaded is not None
        and getattr(loaded, "visionAvailable", False) is True
        and not loaded.visionEnabled
    ):
        raise HTTPException(status_code=409, detail=VISION_OFF_DETAIL)


def generate(state: ChaosEngineState, request: GenerateRequest) -> dict[str, Any]:
    with ReplyCount(state) as counted:
        return _generate(state, request, counted)


def _generate(state: ChaosEngineState, request: GenerateRequest, counted: ReplyCount) -> dict[str, Any]:
    # FU-194: a message sent here stops an active Keep going run, as on the streaming path. This path has no
    # Studio tools, so it never carries a run on.
    from backend_service import keep_going as _keep_going

    _keep_going.on_user_turn(state, request.sessionId, request.model_dump(exclude_none=True), request.prompt,
                             plain=True)
    with state._lock:
        session = state._ensure_session(request.sessionId, request.title)
        launch_preferences = state._launch_preferences()
        effective_model_ref = request.modelRef or session.get("modelRef")
        effective_model_name = request.modelName or session.get("model")
        effective_canonical_repo = request.canonicalRepo or session.get("canonicalRepo")
        effective_source = request.source or session.get("modelSource") or "catalog"
        effective_path = request.path if request.path is not None else session.get("modelPath")
        effective_backend = request.backend or session.get("modelBackend") or "auto"
        effective_thinking_mode = request.thinkingMode or session.get("thinkingMode") or "off"
        desired_cache_strategy = (
            request.cacheStrategy if request.cacheStrategy is not None
            else session.get("cacheStrategy") or launch_preferences["cacheStrategy"]
        )
        desired_cache_bits = (
            request.cacheBits if request.cacheBits is not None
            else session.get("cacheBits") if session.get("cacheBits") is not None
            else launch_preferences["cacheBits"]
        )
        desired_fp16_layers = (
            request.fp16Layers if request.fp16Layers is not None
            else session.get("fp16Layers") if session.get("fp16Layers") is not None
            else launch_preferences["fp16Layers"]
        )
        desired_fused_attention = (
            request.fusedAttention if request.fusedAttention is not None
            else session.get("fusedAttention") if session.get("fusedAttention") is not None
            else launch_preferences["fusedAttention"]
        )
        desired_fit_model = (
            request.fitModelInMemory if request.fitModelInMemory is not None
            else session.get("fitModelInMemory") if session.get("fitModelInMemory") is not None
            else launch_preferences["fitModelInMemory"]
        )
        desired_context_tokens = (
            request.contextTokens if request.contextTokens is not None
            else session.get("contextTokens") if session.get("contextTokens") is not None
            else launch_preferences["contextTokens"]
        )
        desired_speculative_decoding = (
            request.speculativeDecoding if request.speculativeDecoding is not None
            else session.get("speculativeDecoding") if session.get("speculativeDecoding") is not None
            else launch_preferences.get("speculativeDecoding", False)
        )
        desired_tree_budget = (
            request.treeBudget if request.treeBudget is not None
            else session.get("treeBudget") if session.get("treeBudget") is not None
            else launch_preferences.get("treeBudget", 0)
        )
        requested_runtime = state._requested_runtime_metrics_fields(
            cache_strategy=str(desired_cache_strategy),
            cache_bits=int(desired_cache_bits),
            fp16_layers=int(desired_fp16_layers),
            fit_model_in_memory=bool(desired_fit_model),
            speculative_decoding=bool(desired_speculative_decoding),
            tree_budget=int(desired_tree_budget),
        )
        effective_cache_strategy, effective_cache_bits, effective_fp16_layers = speculative_profile(
            speculative=bool(desired_speculative_decoding), cache_strategy=str(desired_cache_strategy),
            cache_bits=int(desired_cache_bits), fp16_layers=int(desired_fp16_layers),
            backend=_backend_hint(state, effective_model_ref, effective_backend),
        )

        should_reload_model = state._should_reload_for_profile(
            model_ref=effective_model_ref,
            cache_bits=effective_cache_bits,
            fp16_layers=effective_fp16_layers,
            fused_attention=desired_fused_attention,
            cache_strategy=effective_cache_strategy,
            fit_model_in_memory=desired_fit_model,
            context_tokens=desired_context_tokens,
            speculative_decoding=desired_speculative_decoding,
            tree_budget=desired_tree_budget,
        )

        if effective_model_ref and should_reload_model:
            _load_for_chat(
                state,
                LoadModelRequest(
                    modelRef=effective_model_ref,
                    modelName=effective_model_name,
                    canonicalRepo=effective_canonical_repo,
                    source=effective_source,
                    backend=effective_backend,
                    path=effective_path,
                    cacheStrategy=desired_cache_strategy,
                    cacheBits=desired_cache_bits,
                    fp16Layers=desired_fp16_layers,
                    fusedAttention=desired_fused_attention,
                    fitModelInMemory=desired_fit_model,
                    contextTokens=desired_context_tokens,
                    speculativeDecoding=desired_speculative_decoding,
                    treeBudget=desired_tree_budget,
                    vision=_desired_vision(state, request, launch_preferences),
                )
            )

        if state.runtime.loaded_model is None:
            raise HTTPException(status_code=409, detail="Load a model before sending prompts.")
        _refuse_images_without_vision(state, request)

        _apply_canonical_hint(state, effective_canonical_repo)

        thread, engine_prompt = with_unanswered_joined(session["messages"], request.prompt)
        history = _build_history_with_reasoning(
            thread,
            # Don't replay prior <think> reasoning — upstream chat templates
            # (Qwen3 / DeepSeek-R1) strip it, and re-feeding it bloats the
            # prompt every turn. token_budget windows the oldest turns out so
            # a long chat can't silently overflow the context.
            preserve_reasoning=False,
            token_budget=_history_token_budget(
                context_tokens=desired_context_tokens,
                max_tokens=request.maxTokens,
                system_prompt=request.systemPrompt,
                prompt=request.prompt,
                tool_tokens=tool_block_tokens(None, request.availableTools) if request.enableTools else 0,
            ),
        )
        session["messages"].append({"role": "user", "text": request.prompt, "metrics": None, "createdAt": int(time.time() * 1000)})
        session["updatedAt"] = state._time_label()
        # Phase 2.12: if `oneTurnOverride` is set, skip persisting the
        # active runtime's model identity onto the session so the
        # session default (the previously-loaded model) sticks for
        # the next plain message. Other session metadata (cache
        # strategy, context, thinking mode) still updates so the
        # picked model's runtime profile is reflected on this turn.
        if not getattr(request, "oneTurnOverride", False):
            session["model"] = state.runtime.loaded_model.name
            session["modelRef"] = state.runtime.loaded_model.ref
            session["canonicalRepo"] = state.runtime.loaded_model.canonicalRepo
            session["modelSource"] = state.runtime.loaded_model.source
            session["modelPath"] = state.runtime.loaded_model.path
            session["modelBackend"] = state.runtime.loaded_model.backend
        if not request.voiceTurn:  # a voice call's Thinking Off is for that turn only
            session["thinkingMode"] = effective_thinking_mode
        session["cacheLabel"] = state._cache_label(
            cache_strategy=str(state.runtime.loaded_model.cacheStrategy),
            bits=int(state.runtime.loaded_model.cacheBits),
            fp16_layers=int(state.runtime.loaded_model.fp16Layers),
        )
        session["cacheStrategy"] = state.runtime.loaded_model.cacheStrategy
        session["cacheBits"] = state.runtime.loaded_model.cacheBits
        session["fp16Layers"] = state.runtime.loaded_model.fp16Layers
        session["fusedAttention"] = state.runtime.loaded_model.fusedAttention
        session["fitModelInMemory"] = state.runtime.loaded_model.fitModelInMemory
        session["contextTokens"] = state.runtime.loaded_model.contextTokens
        session["speculativeDecoding"] = state.runtime.loaded_model.speculativeDecoding
        session["dflashDraftModel"] = state.runtime.loaded_model.dflashDraftModel
        session["treeBudget"] = state.runtime.loaded_model.treeBudget
        if session["title"] == "New chat":
            requested_title = str(request.title or "").strip()
            session["title"] = (
                requested_title
                if requested_title and requested_title != "New chat"
                else state._auto_session_title(request.prompt, exclude_session_id=session["id"])
            )
        model_tag = state.runtime.loaded_model.name if state.runtime.loaded_model else "unknown"
        msg_count = len(history) + 1
        state.add_log("chat", "info", f"[{model_tag}] Running chat completion on conversation with {msg_count} messages.")
        state.add_log("chat", "info", f"[{model_tag}] Generating response...")
        counted.begin()
        effective_system_prompt = _compose_chat_system_prompt(request.systemPrompt, effective_thinking_mode)
        doc_context, rag_citations = state._retrieve_session_context(session["id"], request.prompt)
        if doc_context:
            rag_preamble = (
                "You have access to the following document context retrieved from the user's uploaded files. "
                "Use it to answer their questions when relevant.\n\n--- DOCUMENT CONTEXT ---\n"
                + doc_context
                + "\n--- END CONTEXT ---"
            )
            effective_system_prompt = (rag_preamble + "\n\n" + effective_system_prompt).strip()
            state.add_log("chat", "info", f"[{model_tag}] Injected {len(doc_context)} chars of document context.")

    gen_start = time.perf_counter()
    try:
        if request.enableTools:
            from backend_service.agent import run_agent_loop
            agent_result = run_agent_loop(
                generate_fn=state.runtime.generate,
                prompt=engine_prompt,
                history=history,
                system_prompt=effective_system_prompt,
                max_tokens=request.maxTokens,
                temperature=request.temperature,
                images=request.images,
                available_tools=request.availableTools,
            )
            # A real GenerationResult, so ``assistant_metrics_payload`` can call
            # ``to_metrics()``; a bare stand-in object made every non-streaming
            # request with tools enabled answer 500.
            result = GenerationResult(
                text=agent_result.text,
                finishReason="stop",
                promptTokens=agent_result.total_prompt_tokens,
                completionTokens=agent_result.total_completion_tokens,
                totalTokens=agent_result.total_prompt_tokens + agent_result.total_completion_tokens,
                tokS=0.0,
                responseSeconds=0.0,
                runtimeNote=f"Agent loop: {agent_result.iterations} iterations, {len(agent_result.tool_calls)} tool calls",
            )
            tool_call_payloads = [
                {
                    "id": tc.tool_call_id,
                    "name": tc.tool_name,
                    "arguments": tc.arguments,
                    "result": tc.result,
                    "elapsed": tc.elapsed_seconds,
                    "startedAt": getattr(tc, "started_at", None),
                    # Phase 2.8: forward structured output hint +
                    # data through to the frontend `ToolCallInfo`.
                    # When `render_as` is None the frontend falls
                    # back to the legacy collapsible-JSON view.
                    "renderAs": tc.render_as,
                    "data": tc.data,
                }
                for tc in agent_result.tool_calls
            ]
        else:
            result = state.runtime.generate(
                prompt=engine_prompt,
                history=history,
                system_prompt=effective_system_prompt,
                max_tokens=request.maxTokens,
                temperature=request.temperature,
                images=request.images,
                thinking_mode=effective_thinking_mode,
                samplers=_build_sampler_overrides(request),
                reasoning_effort=request.reasoningEffort,
                json_schema=request.jsonSchema,
            )
            tool_call_payloads = []
    except Exception as exc:  # not only RuntimeError: an engine can also lose its connection or answer nonsense
        failure = reply_failure(state, exc)
        with state._lock:
            if (session["messages"]
                    and session["messages"][-1].get("role") == "user"
                    and session["messages"][-1].get("text") == request.prompt):
                session["messages"].pop()
                session["updatedAt"] = state._time_label()
                state._persist_sessions()
            state.add_log("chat", "error", f"[{model_tag}] Generation failed: {failure.text}")
        raise HTTPException(status_code=400 if isinstance(exc, RequestNotUsable) else 500,
                            detail=failure.text) from exc

    gen_elapsed = round(time.perf_counter() - gen_start, 2)
    with state._lock:
        counted.end()
        state.requests_served += 1
        metrics = state._assistant_metrics_payload(result, requested_runtime=requested_runtime)
        if tool_call_payloads:
            metrics["toolCalls"] = tool_call_payloads
        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "text": result.text,
            "metrics": metrics,
            "createdAt": int(time.time() * 1000),
        }
        if tool_call_payloads:
            assistant_message["toolCalls"] = tool_call_payloads
        if rag_citations:
            assistant_message["citations"] = rag_citations
        session["messages"].append(assistant_message)
        session["updatedAt"] = state._time_label()
        state._promote_session(session)
        state.add_log(
            "chat", "info",
            f"[{model_tag}] Finished response -- {result.completionTokens} tokens in {gen_elapsed}s "
            f"({result.tokS} tok/s, {result.promptTokens} prompt tokens).",
        )
        state.add_activity("Chat completion", session["title"])
        state._persist_sessions()

        from backend_service.helpers.busy_advice import current_advice

        return {
            "session": session,
            "assistant": assistant_message,
            "runtime": state.runtime.status(active_requests=state.active_requests, requests_served=state.requests_served),
            "advice": current_advice(),
        }


def _keep_going_defer(state: ChaosEngineState, session_id: str) -> Any:
    def defer(name: str, args: dict[str, Any]) -> Any:
        from backend_service import keep_going

        return keep_going.defer_render(state, session_id, name, args)

    return defer


def _keep_going_grant(state: ChaosEngineState, session_id: str) -> Any:
    def until() -> float | None:
        from backend_service import keep_going

        try:
            return keep_going.for_state(state).auto_until(session_id)
        except Exception:  # noqa: BLE001 - without it the turn asks first, as it did
            return None

    return until


def _keep_going_watch(state: ChaosEngineState, session_id: str) -> Any:
    from backend_service import keep_going
    from backend_service.keep_going.stall import TurnWatch

    return TurnWatch(keep_going.for_state(state), session_id)


def generate_stream(state: ChaosEngineState, request: GenerateRequest, app_request: Any = None, *,
                    keep_going: dict[str, Any] | None = None, background: bool = False):
    """SSE streaming version of generate(). Returns a StreamingResponse.

    ``app_request`` (the route's Request) is what the studio tools run with in a project lead's thread (D0230:
    the session id ``lead-{projectId}`` turns them on; a request cannot, so Chat never has them).
    ``keep_going`` marks a Keep going nudge (FU-191: run id, nudge number, cap, abort event, approval end);
    ``background`` runs a Studio turn on its thread without a response to relay (returns None).
    """
    counted = ReplyCount(state)
    try:
        return _start_stream(state, request, counted, app_request, keep_going, background)
    except BaseException:  # the turn never started; from its start on, its own thread lowers the count
        counted.end()
        raise


def _start_stream(state: ChaosEngineState, request: GenerateRequest, counted: ReplyCount, app_request: Any,
                  keep_going: dict[str, Any] | None, background: bool):
    from backend_service import lead as _lead

    lead_project = None
    lead_pid = _lead.project_id_of(request.sessionId) if app_request is not None else None
    if lead_pid is not None:
        from backend_service.routes.storyboard import get_store

        try:
            lead_project = get_store().load(lead_pid)
        except Exception as exc:  # noqa: BLE001 - a lead without its project has nothing to work on
            raise HTTPException(status_code=409, detail=f"This lead's project cannot be read: {exc}") from exc
        # The lead works with the chat model that is loaded, at its own launch settings: it never swaps it.
        from backend_service.keep_going.gpu_swap import launch_fields

        own = launch_fields(state.runtime.loaded_model) or {}
        request = request.model_copy(update={k: v for k, v in own.items()
                                             if v is not None and k in type(request).model_fields})
    # FU-191: a message the user sent stops an active Keep going run, or carries on one that asked a question.
    # Called before the state lock: the controller never waits on it while holding its own.
    if keep_going is None:
        from backend_service import keep_going as _keep_going

        kg_auto_until = _keep_going.on_user_turn(
            state, request.sessionId, request.model_dump(exclude_none=True), request.prompt, app_request)
    else:
        kg_auto_until = keep_going.get("autoUntil")
    kg_abort = keep_going.get("abort") if keep_going is not None else None
    with state._lock:
        session = state._ensure_session(request.sessionId, request.title)
        launch_preferences = state._launch_preferences()
        effective_model_ref = request.modelRef or session.get("modelRef")
        effective_model_name = request.modelName or session.get("model")
        effective_canonical_repo = request.canonicalRepo or session.get("canonicalRepo")
        effective_source = request.source or session.get("modelSource") or "catalog"
        effective_path = request.path if request.path is not None else session.get("modelPath")
        effective_backend = request.backend or session.get("modelBackend") or "auto"
        effective_thinking_mode = request.thinkingMode or session.get("thinkingMode") or "off"
        desired_cache_strategy = (
            request.cacheStrategy if request.cacheStrategy is not None
            else session.get("cacheStrategy") or launch_preferences["cacheStrategy"]
        )
        desired_cache_bits = (
            request.cacheBits if request.cacheBits is not None
            else session.get("cacheBits") if session.get("cacheBits") is not None
            else launch_preferences["cacheBits"]
        )
        desired_fp16_layers = (
            request.fp16Layers if request.fp16Layers is not None
            else session.get("fp16Layers") if session.get("fp16Layers") is not None
            else launch_preferences["fp16Layers"]
        )
        desired_fused_attention = (
            request.fusedAttention if request.fusedAttention is not None
            else session.get("fusedAttention") if session.get("fusedAttention") is not None
            else launch_preferences["fusedAttention"]
        )
        desired_fit_model = (
            request.fitModelInMemory if request.fitModelInMemory is not None
            else session.get("fitModelInMemory") if session.get("fitModelInMemory") is not None
            else launch_preferences["fitModelInMemory"]
        )
        desired_context_tokens = (
            request.contextTokens if request.contextTokens is not None
            else session.get("contextTokens") if session.get("contextTokens") is not None
            else launch_preferences["contextTokens"]
        )
        desired_speculative_decoding = (
            request.speculativeDecoding if request.speculativeDecoding is not None
            else session.get("speculativeDecoding") if session.get("speculativeDecoding") is not None
            else launch_preferences.get("speculativeDecoding", False)
        )
        desired_tree_budget = (
            request.treeBudget if request.treeBudget is not None
            else session.get("treeBudget") if session.get("treeBudget") is not None
            else launch_preferences.get("treeBudget", 0)
        )
        requested_runtime = state._requested_runtime_metrics_fields(
            cache_strategy=str(desired_cache_strategy),
            cache_bits=int(desired_cache_bits),
            fp16_layers=int(desired_fp16_layers),
            fit_model_in_memory=bool(desired_fit_model),
            speculative_decoding=bool(desired_speculative_decoding),
            tree_budget=int(desired_tree_budget),
        )
        effective_cache_strategy, effective_cache_bits, effective_fp16_layers = speculative_profile(
            speculative=bool(desired_speculative_decoding), cache_strategy=str(desired_cache_strategy),
            cache_bits=int(desired_cache_bits), fp16_layers=int(desired_fp16_layers),
            backend=_backend_hint(state, effective_model_ref, effective_backend),
        )

        should_reload = state._should_reload_for_profile(
            model_ref=effective_model_ref, cache_bits=effective_cache_bits,
            fp16_layers=effective_fp16_layers, fused_attention=desired_fused_attention,
            cache_strategy=effective_cache_strategy, fit_model_in_memory=desired_fit_model,
            context_tokens=desired_context_tokens,
            speculative_decoding=desired_speculative_decoding,
            tree_budget=desired_tree_budget,
        )
        if lead_pid is not None and state.runtime.loaded_model is not None:
            should_reload = False  # D0230: the lead works with the chat model that is loaded, and never swaps it
        with _keep_going_start_guard(state, request.sessionId, keep_going is None):
            if effective_model_ref and should_reload:
                _load_for_chat(state, session_id=request.sessionId, request=LoadModelRequest(
                    modelRef=effective_model_ref, modelName=effective_model_name,
                    canonicalRepo=effective_canonical_repo,
                    source=effective_source, backend=effective_backend, path=effective_path,
                    cacheStrategy=desired_cache_strategy, cacheBits=desired_cache_bits,
                    fp16Layers=desired_fp16_layers,
                    fusedAttention=desired_fused_attention,
                    fitModelInMemory=desired_fit_model, contextTokens=desired_context_tokens,
                    speculativeDecoding=desired_speculative_decoding,
                    treeBudget=desired_tree_budget,
                    vision=_desired_vision(state, request, launch_preferences),
                ))

            if state.runtime.loaded_model is None:
                raise HTTPException(status_code=409, detail="Load a model before sending prompts.")
            _refuse_images_without_vision(state, request)

        _apply_canonical_hint(state, effective_canonical_repo)

        afresh = keep_going is not None and keep_going.get("afresh")
        # Kept so the window can be cut again once the turn's tools and full system prompt are known (B0231).
        history_messages, engine_prompt = with_unanswered_joined(
            _owner_only(session["messages"]) if afresh else session["messages"], request.prompt)
        history = _build_history_with_reasoning(
            history_messages,
            # Don't replay prior <think> reasoning — upstream chat templates
            # (Qwen3 / DeepSeek-R1) strip it, and re-feeding it bloats the
            # prompt every turn. token_budget windows the oldest turns out so
            # a long chat can't silently overflow the context.
            preserve_reasoning=False,
            token_budget=_history_token_budget(
                context_tokens=desired_context_tokens,
                max_tokens=request.maxTokens,
                system_prompt=request.systemPrompt,
                prompt=request.prompt,
            ),
        )
        user_message: dict[str, Any] = {"role": "user", "text": request.prompt, "metrics": None,
                                        "createdAt": int(time.time() * 1000)}
        if keep_going is not None:  # shown in the thread as the app's message, not the user's
            user_message["keepGoing"] = {"runId": keep_going.get("runId"), "nudge": keep_going.get("nudge"),
                                         "cap": keep_going.get("cap"), "why": keep_going.get("why")}
        session["messages"].append(user_message)
        session["updatedAt"] = state._time_label()
        # Phase 2.12: if `oneTurnOverride` is set, skip persisting the
        # active runtime's model identity onto the session so the
        # session default (the previously-loaded model) sticks for
        # the next plain message. Other session metadata (cache
        # strategy, context, thinking mode) still updates so the
        # picked model's runtime profile is reflected on this turn.
        if not getattr(request, "oneTurnOverride", False):
            session["model"] = state.runtime.loaded_model.name
            session["modelRef"] = state.runtime.loaded_model.ref
            session["canonicalRepo"] = state.runtime.loaded_model.canonicalRepo
            session["modelSource"] = state.runtime.loaded_model.source
            session["modelPath"] = state.runtime.loaded_model.path
            session["modelBackend"] = state.runtime.loaded_model.backend
        if not request.voiceTurn:  # a voice call's Thinking Off is for that turn only
            session["thinkingMode"] = effective_thinking_mode
        session["cacheLabel"] = state._cache_label(
            cache_strategy=str(state.runtime.loaded_model.cacheStrategy),
            bits=int(state.runtime.loaded_model.cacheBits),
            fp16_layers=int(state.runtime.loaded_model.fp16Layers),
        )
        session["cacheStrategy"] = state.runtime.loaded_model.cacheStrategy
        session["cacheBits"] = state.runtime.loaded_model.cacheBits
        session["fp16Layers"] = state.runtime.loaded_model.fp16Layers
        session["fusedAttention"] = state.runtime.loaded_model.fusedAttention
        session["fitModelInMemory"] = state.runtime.loaded_model.fitModelInMemory
        session["contextTokens"] = state.runtime.loaded_model.contextTokens
        session["speculativeDecoding"] = state.runtime.loaded_model.speculativeDecoding
        session["dflashDraftModel"] = state.runtime.loaded_model.dflashDraftModel
        session["treeBudget"] = state.runtime.loaded_model.treeBudget
        if session["title"] == "New chat":
            requested_title = str(request.title or "").strip()
            session["title"] = (
                requested_title
                if requested_title and requested_title != "New chat"
                else state._auto_session_title(request.prompt, exclude_session_id=session["id"])
            )
        # Saved now, not when the reply ends: a reload while the turn runs (or waits on a plan card) lists the
        # thread by its first message, not "New chat".
        state._persist_sessions()
        model_tag = state.runtime.loaded_model.name
        state.add_log("chat", "info", f"[{model_tag}] Streaming response...")
        counted.begin()
        # Hotfix (2026-05-01 v2): vision input has no working path
        # on either runtime today. The MLX worker subprocess never
        # wired images, and `_resolve_gguf_path` strips mmproj
        # projector files so llama-server never gets `--mmproj`.
        # Until mmproj wiring lands (Phase 2.6+ work), the
        # `visionEnabled` flag on LoadedModelInfo stays False on
        # every load and we strip + warn loudly here. The capability
        # resolver also demotes vision via this same flag so the
        # composer hides the attach button — this branch is the
        # belt-and-braces for legacy clients that bypass the gate.
        if request.images and not state.runtime.loaded_model.visionEnabled:
            engine_label = state.runtime.loaded_model.engine or "current"
            state.add_log(
                "chat", "warning",
                f"[{model_tag}] Stripped {len(request.images)} attached "
                f"image(s): the {engine_label} runtime has no mmproj "
                "vision projector wired up, so images would be silently "
                "dropped and the model would hallucinate. Vision support "
                "lands with the mmproj loader.",
            )
            request.images = None
        effective_system_prompt = _compose_chat_system_prompt(request.systemPrompt, effective_thinking_mode)
        doc_context, stream_rag_citations = state._retrieve_session_context(session["id"], request.prompt)
        if doc_context:
            rag_preamble = (
                "You have access to the following document context retrieved from the user's uploaded files. "
                "Use it to answer their questions when relevant.\n\n--- DOCUMENT CONTEXT ---\n"
                + doc_context
                + "\n--- END CONTEXT ---"
            )
            effective_system_prompt = (rag_preamble + "\n\n" + effective_system_prompt).strip()
            state.add_log("chat", "info", f"[{model_tag}] Injected {len(doc_context)} chars of document context.")

    chaosengine = state
    owner_to_lead = lead_project is not None and keep_going is None
    enable_tools = request.enableTools
    available_tools = request.availableTools
    gen_start = time.perf_counter()
    session_id_for_cancel = session["id"]
    # This turn's own stop: set when its window is gone, or when Stop was asked and a newer turn of this chat takes over
    # the chat's cancel flag before this one has seen it.
    stop = threading.Event()
    with state._lock:
        turn_stops = state.__dict__.setdefault("_chat_turn_stops", {})
        previous = turn_stops.get(session_id_for_cancel)
        if previous is not None and chaosengine.is_chat_cancel_requested(session_id_for_cancel):
            previous.set()
        turn_stops[session_id_for_cancel] = stop
        # Reset any stale cancellation flag from a prior turn so this fresh
        # generation isn't aborted before it starts.
        chaosengine.clear_chat_cancel(session_id_for_cancel)

    def _forget_stop() -> None:
        with state._lock:
            if turn_stops.get(session_id_for_cancel) is stop:  # else the flag is a newer turn's
                del turn_stops[session_id_for_cancel]
                chaosengine.clear_chat_cancel(session_id_for_cancel)

    def _cancel_requested() -> bool:
        # Stop in the app, or (a Keep going nudge) the run ended meanwhile: the user's new message wins.
        return (stop.is_set() or bool(kg_abort and kg_abort.is_set())
                or (turn_stops.get(session_id_for_cancel) is stop
                    and chaosengine.is_chat_cancel_requested(session_id_for_cancel)))

    # D-60, D0230: studio tools for a project lead's turn, with the approve-the-plan gate and the lead's rules.
    studio_registry = None
    studio_gate = None
    if lead_project is not None:
        from backend_service.lead.guard import LeadGuard, project_models
        from backend_service.tools import registry as _base_registry
        from backend_service.tools.studio import studio_registry as _studio_registry

        lead_guard = LeadGuard(lead_project.id, project_models(app_request, lead_project.id),
                               before_export=lambda: _lead.rest_run(chaosengine, session_id_for_cancel),
                               rest_step=lambda: _lead.rest_step(chaosengine, session_id_for_cancel, lead_project.id))
        from backend_service.tools.studio_tiers import DEFAULT_TIER, tier_from_text
        from backend_service.tools.studio_gate import StudioGate

        from backend_service.tools.studio_tiers import TierHolder

        # The message's own words win, then the tier the user kept for this chat on a card, then Standard.
        chat_tier = TierHolder((tier_from_text(request.prompt) if keep_going is None else None)
                               or (getattr(chaosengine, "chat_tiers", None) or {}).get(session_id_for_cancel)
                               or DEFAULT_TIER)
        studio_registry = _studio_registry(
            app_request, _base_registry, available_tools if enable_tools else [],
            # Stop in the chat ends a wait_for_job at once (the job itself keeps running).
            is_cancelled=_cancel_requested,
            # FU-191: a Keep going run may keep a heavy render for after the turn, with the chat model unloaded.
            defer=_keep_going_defer(chaosengine, session_id_for_cancel),
            # FU-207: a wait on a job without progress stops the run (only while a run drives this turn).
            watch=_keep_going_watch(chaosengine, session_id_for_cancel),
            # FU-241: the quality the message names ("a quick draft", "final quality"), else Standard.
            tier=chat_tier,
            guard=lead_guard,
            # B1496: this chat's jobs only, for job_status, wait_for_job, cancel_job and list_jobs.
            thread=session_id_for_cancel,
        )
        studio_gate = StudioGate(
            session_id_for_cancel,
            tier=chat_tier,
            # Only the run's grant approves renders without a card, until it expires (FU-191).
            auto_approve=kg_auto_until is not None,
            auto_until=kg_auto_until,
            grant_now=_keep_going_grant(chaosengine, session_id_for_cancel),
            is_cancelled=_cancel_requested,
            state=chaosengine,
            guard=lead_guard,
        )
        lead_hint = _lead.lead_text(lead_project, rest=_lead.rest_run(chaosengine, session_id_for_cancel))
        effective_system_prompt = f"{effective_system_prompt}\n\n{lead_hint}" if effective_system_prompt else lead_hint
        enable_tools = True
        available_tools = None
    chat_registry = studio_registry
    if request.skills:  # D-62: the enabled skills' names in the prompt, their text through load_skill
        from backend_service.skills.chat import with_chat_skills

        effective_system_prompt, chat_registry = with_chat_skills(
            effective_system_prompt, studio_registry, available_tools if enable_tools else [])
        if chat_registry is not None:
            enable_tools = True
            available_tools = None

    if enable_tools:
        # B0231: the tool block (about 15,800 characters for the Studio tools) and the lead's or skills' text in the
        # system prompt take context too; the window above only knew the user's system prompt.
        history = _build_history_with_reasoning(
            history_messages,
            preserve_reasoning=False,
            token_budget=_history_token_budget(
                context_tokens=desired_context_tokens,
                max_tokens=request.maxTokens,
                system_prompt=effective_system_prompt,
                prompt=request.prompt,
                tool_tokens=tool_block_tokens(chat_registry, available_tools),
            ),
        )

    if background and studio_gate is None:
        raise HTTPException(status_code=400, detail="A background turn needs the studio tools.")

    # How this turn ended, for Keep going (FU-191): filled in by _sse_stream, read when the turn is over.
    turn_result: dict[str, Any] = {"error": None, "cancelled": False, "assistant": None, "prompt_tokens": 0,
                                   "max_iterations": False}

    def _keep_unanswered(reason: str) -> None:
        """The turn gave no answer (state lock held): the message stays in the thread and is saved."""
        if owner_to_lead:
            _answer_lead_with_reason(chaosengine, session, request.prompt, reason)
        counted.end()
        session["updatedAt"] = chaosengine._time_label()
        chaosengine._promote_session(session)
        chaosengine._persist_sessions()

    def _sse_stream():
        full_text = ""
        full_reasoning = ""
        final_chunk = None
        engine_stream: Any = None
        failure: Failure | None = None
        agent_tool_calls: list[dict[str, Any]] = []
        agent_completion_tokens = 0  # the agent loop's last reply, for the context chip (no final_chunk there)
        cancelled = False
        # Phase 2.0: track prompt-eval → generating phase transition so the
        # client can render an explicit "Processing prompt..." indicator
        # instead of a blank flashing cursor while the model is still
        # ingesting the prompt. The OpenAI-compat streaming endpoint
        # exposes nothing until the first decoded token, so phase here is
        # binary (prompt_eval | generating) plus a TTFT measurement on
        # transition.
        phase_first_output_seen = False
        ttft_seconds: float | None = None

        # Phase 2.0.5-B: pre-flight memory gate. Refuse the generation
        # before it starts when the host is already memory-starved, so
        # the user gets an actionable error instead of a silent OOM /
        # swap-thrash that wedges the laptop. The gate is conservative
        # — it does not predict working-set size, just bails when the
        # available-memory floor or pressure ceiling is breached.
        try:
            from backend_service.helpers.memory_gate import (
                gate_chat_generation,
                snapshot_memory_signals,
            )

            available_gb, pressure_percent = snapshot_memory_signals()
            refusal = gate_chat_generation(available_gb, pressure_percent)
            if refusal is not None:
                chaosengine.add_log(
                    "chat", "warning",
                    f"[{model_tag}] Memory gate refused generation: "
                    f"{refusal['code']} (avail={available_gb:.1f} GB, "
                    f"pressure={pressure_percent:.0f}%).",
                )
                with chaosengine._lock:
                    _keep_unanswered(refusal["message"])
                turn_result["error"] = refusal["message"]
                yield f"data: {json.dumps({'error': refusal['message']})}\n\n"
                return
        except Exception as exc:
            # Gate failure must not block legitimate generations. Log and
            # continue — better to risk a possible OOM than to refuse
            # everything when psutil glitches.
            chaosengine.add_log(
                "chat", "warning",
                f"[{model_tag}] Memory gate skipped due to error: {exc}",
            )

        # The machine is busy (a heavy job runs) or about to run short of memory: say so once, before
        # the first token. Advice only; the gate above is the one that refuses.
        from backend_service.helpers.busy_advice import current_advice

        advice = current_advice()
        if advice is not None and advice["level"] != "ok":
            yield f"data: {json.dumps({'advice': advice})}\n\n"

        yield f"data: {json.dumps({'phase': 'prompt_eval'})}\n\n"

        # Phase 2.0.5-D: output-length runaway guard. Abort the generation
        # if accumulated visible text exceeds the user's max_tokens budget
        # by 1.5×, which catches decoder loops that ignore the EOS token
        # (a known failure mode on certain quantised models). Char count
        # is a fast proxy — average ~4 chars per token across English +
        # markdown code, so the threshold is `max_tokens * 6` chars.
        runaway_char_budget = max(2000, int(request.maxTokens) * 6)
        runaway_triggered = False
        runaway_loop_reason: str | None = None

        # Phase 2.0.5-F: per-stream repetition / reasoning-loop guard for
        # the llama.cpp path. The MLX worker has run this guard inside the
        # subprocess for a while; the llama-server REST stream had no
        # equivalent and a runaway model could decode tokens indefinitely
        # against a paused UI. Same RunawayGuard module both paths use.
        from backend_service.runaway_guard import RunawayGuard as _RunawayGuard

        llama_path_guard = _RunawayGuard()

        # Phase 2.0.5-C: tok/s floor monitor. After the model has
        # produced output for a 30-second window, check the rolling
        # decode rate. Falling below 0.3 tok/s for that long usually
        # means thermal throttle, GPU stall, or a corrupted model
        # state — none of which recovers on its own. Abort with a
        # diagnostic so the user can switch model / cool down /
        # restart the worker.
        TOKS_FLOOR_WINDOW_S = 30.0
        TOKS_FLOOR_MIN = 0.3
        window_started_at: float | None = None
        window_tokens = 0
        stall_triggered = False

        # Phase 2.0.5-G: in-stream panic monitor. While a generation
        # is in flight, sample memory every PANIC_SAMPLE_INTERVAL_S
        # and emit a `panic` SSE event when free RAM crosses the
        # critical floor or pressure goes critical. The front-end
        # renders a non-blocking banner offering Cancel / Unload
        # warm / Continue. Generation is NOT auto-cancelled here —
        # that's the user's call. The stricter pre-flight gate
        # (Phase 2.0.5-B) blocks tight starts, this catches mid-
        # flight degradation as KV cache or other activity grows.
        PANIC_SAMPLE_INTERVAL_S = 5.0
        PANIC_AVAILABLE_FLOOR_GB = 0.5
        PANIC_PRESSURE_CEILING = 96.0
        last_panic_sample_at: float | None = None
        panic_emitted = False
        # Phase 2.0.5-I: thermal pressure watch. `pmset -g therm` on
        # macOS reports warning levels when CPU/GPU is throttling.
        # We surface the first transition to "critical" via a SSE
        # event so the user sees why decode just slowed. Linux /
        # Windows: read returns None and this watch is a no-op.
        thermal_warning_emitted = False

        def _maybe_emit_generating_phase() -> str:
            nonlocal phase_first_output_seen, ttft_seconds
            if phase_first_output_seen:
                return ""
            phase_first_output_seen = True
            ttft_seconds = round(time.perf_counter() - gen_start, 3)
            return f"data: {json.dumps({'phase': 'generating', 'ttftSeconds': ttft_seconds})}\n\n"

        # Token coalescing: batch visible token frames so a fast decoder
        # doesn't pay a json.dumps + SSE frame per token. Flush on size, a
        # short time window, any non-token event, or stream end. Disabled
        # when per-token logprobs are requested (they must stay 1:1 aligned).
        _COALESCE_CHARS = 24
        _COALESCE_SECS = 0.05
        _coalesce_tokens = not (request.logprobs and int(request.logprobs) > 0)
        _tok: dict[str, Any] = {"buf": [], "chars": 0, "started": 0.0}

        def _flush_tokens() -> str:
            if not _tok["buf"]:
                return ""
            merged = "".join(_tok["buf"])
            _tok["buf"] = []
            _tok["chars"] = 0
            _tok["started"] = 0.0
            return f"data: {json.dumps({'token': merged})}\n\n"

        try:
            if enable_tools:
                from backend_service.agent import run_agent_loop_streaming
                engine_stream = run_agent_loop_streaming(
                    generate_fn=chaosengine.runtime.generate,
                    stream_generate_fn=chaosengine.runtime.stream_generate,
                    prompt=engine_prompt, history=history,
                    system_prompt=effective_system_prompt,
                    max_tokens=request.maxTokens, temperature=request.temperature,
                    images=request.images,
                    available_tools=available_tools,
                    **({"tool_registry": chat_registry, "gate": studio_gate, "max_iterations": 30}
                       if chat_registry is not None else {}),
                    # D0230: a lead turn that hits the step limit just ends; the controller sends the next step.
                    **({"limit_notice": False} if studio_gate is not None else {}),
                )
                for event in engine_stream:
                    if _cancel_requested():
                        cancelled = True
                        break
                    if "token" in event:
                        phase_event = _maybe_emit_generating_phase()
                        if phase_event:
                            yield phase_event
                        full_text += event["token"]
                        if _coalesce_tokens:
                            if not _tok["buf"]:
                                _tok["started"] = time.perf_counter()
                            _tok["buf"].append(event["token"])
                            _tok["chars"] += len(event["token"])
                            if (
                                _tok["chars"] >= _COALESCE_CHARS
                                or time.perf_counter() - _tok["started"] >= _COALESCE_SECS
                            ):
                                _f = _flush_tokens()
                                if _f:
                                    yield _f
                        else:
                            yield f"data: {json.dumps({'token': event['token']})}\n\n"
                        if len(full_text) > runaway_char_budget:
                            runaway_triggered = True
                            cancelled = True
                            break
                    elif "tool_call_start" in event:
                        phase_event = _maybe_emit_generating_phase()
                        if phase_event:
                            yield phase_event
                        _f = _flush_tokens()
                        if _f:
                            yield _f
                        yield f"data: {json.dumps({'toolCallStart': event['tool_call_start']})}\n\n"
                    elif "tool_call_result" in event:
                        _f = _flush_tokens()
                        if _f:
                            yield _f
                        agent_tool_calls.append(event["tool_call_result"])
                        if studio_gate is not None:  # Keep going binds the run's project as soon as it shows up
                            from backend_service import keep_going as _keep_going

                            _keep_going.on_tool_result(chaosengine, session_id_for_cancel, event["tool_call_result"])
                        yield f"data: {json.dumps({'toolCallResult': event['tool_call_result']})}\n\n"
                    elif "tool_call_progress" in event:
                        yield f"data: {json.dumps({'toolCallProgress': event['tool_call_progress']})}\n\n"
                    elif "studio_plan" in event:
                        # Leave prompt_eval: the app's 60 s prefill watchdog must not cancel a plan the user is reading.
                        phase_event = _maybe_emit_generating_phase()
                        if phase_event:
                            yield phase_event
                        _f = _flush_tokens()
                        if _f:
                            yield _f
                        yield f"data: {json.dumps({'studioPlan': event['studio_plan']})}\n\n"
                    elif "studio_plan_resolved" in event:
                        yield f"data: {json.dumps({'studioPlanResolved': event['studio_plan_resolved']})}\n\n"
                    elif event.get("keepalive"):
                        yield ": keepalive\n\n"  # SSE comment: keeps the stream open while the plan waits
                    elif event.get("done"):
                        # Agent loop finished — handled below
                        turn_result["prompt_tokens"] = int(event.get("prompt_tokens") or 0)
                        agent_completion_tokens = int(event.get("completion_tokens") or 0)
                        turn_result["max_iterations"] = bool(event.get("max_iterations_reached"))
            else:
                engine_stream = chaosengine.runtime.stream_generate(
                    prompt=engine_prompt, history=history,
                    system_prompt=effective_system_prompt,
                    max_tokens=request.maxTokens, temperature=request.temperature,
                    images=request.images,
                    thinking_mode=effective_thinking_mode,
                    samplers=_build_sampler_overrides(request),
                    reasoning_effort=request.reasoningEffort,
                    json_schema=request.jsonSchema,
                )
                for chunk in engine_stream:
                    if _cancel_requested():
                        cancelled = True
                        break
                    if chunk.reasoning:
                        phase_event = _maybe_emit_generating_phase()
                        if phase_event:
                            yield phase_event
                        _f = _flush_tokens()
                        if _f:
                            yield _f
                        full_reasoning += chunk.reasoning
                        yield f"data: {json.dumps({'reasoning': chunk.reasoning})}\n\n"
                    if chunk.reasoning_done:
                        _f = _flush_tokens()
                        if _f:
                            yield _f
                        yield f"data: {json.dumps({'reasoningDone': True})}\n\n"
                    if chunk.text:
                        phase_event = _maybe_emit_generating_phase()
                        if phase_event:
                            yield phase_event
                        full_text += chunk.text
                        if _coalesce_tokens:
                            if not _tok["buf"]:
                                _tok["started"] = time.perf_counter()
                            _tok["buf"].append(chunk.text)
                            _tok["chars"] += len(chunk.text)
                            if (
                                _tok["chars"] >= _COALESCE_CHARS
                                or time.perf_counter() - _tok["started"] >= _COALESCE_SECS
                            ):
                                _f = _flush_tokens()
                                if _f:
                                    yield _f
                        else:
                            yield f"data: {json.dumps({'token': chunk.text})}\n\n"
                        # Phase 3.3: forward per-token logprobs when
                        # the inference layer captured them.
                        if chunk.token_logprobs:
                            yield f"data: {json.dumps({'tokenLogprobs': chunk.token_logprobs})}\n\n"
                        if len(full_text) > runaway_char_budget:
                            runaway_triggered = True
                            cancelled = True
                            break
                        # Phase 2.0.5-F: feed loop / repetition guard.
                        try:
                            llama_path_guard.feed(chunk.text)
                        except RuntimeError as guard_exc:
                            runaway_triggered = True
                            runaway_loop_reason = str(guard_exc)
                            cancelled = True
                            break
                        # Phase 2.0.5-C: tok/s floor sampling. Each
                        # chunk roughly maps to one token from the
                        # SSE stream; chunk count is a workable proxy.
                        now = time.perf_counter()
                        if window_started_at is None:
                            window_started_at = now
                            window_tokens = 0
                        window_tokens += 1
                        if now - window_started_at >= TOKS_FLOOR_WINDOW_S:
                            rate = window_tokens / max(1e-6, now - window_started_at)
                            if rate < TOKS_FLOOR_MIN:
                                stall_triggered = True
                                cancelled = True
                                runaway_loop_reason = (
                                    f"Decode stalled at {rate:.2f} tok/s "
                                    f"for {TOKS_FLOOR_WINDOW_S:.0f}s — "
                                    "likely thermal throttle, GPU stall, "
                                    "or worker deadlock. Aborting."
                                )
                                break
                            window_started_at = now
                            window_tokens = 0
                        # Phase 2.0.5-G + I: panic + thermal monitors.
                        # Sampled at PANIC_SAMPLE_INTERVAL_S together to
                        # keep subprocess / psutil cost bounded. Each
                        # emits at most once per turn.
                        if (
                            (not panic_emitted or not thermal_warning_emitted)
                            and (
                                last_panic_sample_at is None
                                or now - last_panic_sample_at >= PANIC_SAMPLE_INTERVAL_S
                            )
                        ):
                            last_panic_sample_at = now
                            if not panic_emitted:
                                try:
                                    from backend_service.helpers.memory_gate import (
                                        snapshot_memory_signals as _panic_snapshot,
                                    )
                                    p_avail, p_pressure = _panic_snapshot()
                                    if (
                                        p_avail < PANIC_AVAILABLE_FLOOR_GB
                                        or p_pressure > PANIC_PRESSURE_CEILING
                                    ):
                                        panic_emitted = True
                                        chaosengine.add_log(
                                            "chat", "warning",
                                            f"[{model_tag}] Panic: avail="
                                            f"{p_avail:.1f} GB, "
                                            f"pressure={p_pressure:.0f}%.",
                                        )
                                        _f = _flush_tokens()
                                        if _f:
                                            yield _f
                                        yield (
                                            "data: "
                                            + json.dumps({
                                                "panic": True,
                                                "availableGb": p_avail,
                                                "pressurePercent": p_pressure,
                                                "message": (
                                                    "System memory critical mid-"
                                                    "generation. Consider cancelling "
                                                    "this turn or unloading warm "
                                                    "models before retrying."
                                                ),
                                            })
                                            + "\n\n"
                                        )
                                except Exception as panic_exc:
                                    chaosengine.add_log(
                                        "chat", "warning",
                                        f"[{model_tag}] Panic sample skipped: {panic_exc}",
                                    )
                            if not thermal_warning_emitted:
                                try:
                                    from backend_service.helpers.thermal import (
                                        read_thermal_state,
                                    )
                                    thermal_state = read_thermal_state()
                                    if thermal_state == "critical":
                                        thermal_warning_emitted = True
                                        chaosengine.add_log(
                                            "chat", "warning",
                                            f"[{model_tag}] Thermal warning: critical.",
                                        )
                                        _f = _flush_tokens()
                                        if _f:
                                            yield _f
                                        yield (
                                            "data: "
                                            + json.dumps({
                                                "thermalWarning": True,
                                                "state": thermal_state,
                                                "message": (
                                                    "System is thermally throttling. "
                                                    "Decode speed will drop until the "
                                                    "machine cools. Consider pausing "
                                                    "and retrying after a cooldown."
                                                ),
                                            })
                                            + "\n\n"
                                        )
                                except Exception as thermal_exc:
                                    chaosengine.add_log(
                                        "chat", "warning",
                                        f"[{model_tag}] Thermal sample skipped: {thermal_exc}",
                                    )
                    if chunk.done:
                        final_chunk = chunk
        except Exception as exc:  # not only RuntimeError: an engine can also lose its connection or answer nonsense
            if _cancel_requested():  # stopped while it waited for the engine, or the model was unloaded after Stop
                cancelled = True
            else:
                failure = reply_failure(chaosengine, exc)
                turn_result["error"] = failure.text
                chaosengine.add_log("chat", "error", f"[{model_tag}] Streaming failed: {failure.text}")
        finally:
            _forget_stop()

        # Flush any tokens still buffered by the coalescer before the
        # terminal done / cancelled / error events (covers normal end + all breaks).
        _f = _flush_tokens()
        if _f:
            yield _f

        # What there is of a reply is kept however it ended, marked as cut when it is not whole (BC-01, BC-02).
        cut: dict[str, Any] | None = None
        if failure is not None:
            cut = {"reason": "failed", "detail": failure.text}
        elif stall_triggered:
            cut = {"reason": "failed", "detail": runaway_loop_reason}
        elif runaway_triggered:
            cut = {"reason": "runaway"}
        elif cancelled:
            cut = {"reason": "stopped"}
        has_reply = bool(full_text or full_reasoning or agent_tool_calls
                         or (studio_gate is not None and studio_gate.resolved))
        if failure is not None and not has_reply:
            with chaosengine._lock:
                _keep_unanswered(failure.text)
                error_payload = {**failure.frame(), "session": session, "runtime": chaosengine.runtime.status(
                    active_requests=chaosengine.active_requests,
                    requests_served=chaosengine.requests_served,
                )}
            yield f"data: {json.dumps(error_payload)}\n\n"
            return

        if cancelled:
            yield f"data: {json.dumps({'cancelled': True})}\n\n"
            if runaway_loop_reason is not None:
                chaosengine.add_log(
                    "chat", "warning",
                    f"[{model_tag}] {runaway_loop_reason} "
                    f"(after {len(full_text)} chars).",
                )
            elif runaway_triggered:
                chaosengine.add_log(
                    "chat", "warning",
                    f"[{model_tag}] Output runaway guard tripped at "
                    f"{len(full_text)} chars (budget {runaway_char_budget}); "
                    "stream aborted to prevent decoder loop.",
                )
            else:
                chaosengine.add_log("chat", "info", f"[{model_tag}] Generation cancelled by user.")

        gen_elapsed = round(time.perf_counter() - gen_start, 2)
        with chaosengine._lock:
            counted.end()
            chaosengine.requests_served += 1

            tok_s = final_chunk.tok_s if final_chunk else 0
            prompt_tokens = final_chunk.prompt_tokens if final_chunk else 0
            completion_tokens = final_chunk.completion_tokens if final_chunk else 0
            if (not tok_s or tok_s == 0) and completion_tokens > 0 and gen_elapsed > 0:
                tok_s = round(completion_tokens / gen_elapsed, 1)

            metrics = chaosengine._stream_assistant_metrics_payload(
                final_chunk=final_chunk,
                tok_s=tok_s,
                response_seconds=gen_elapsed,
                requested_runtime=requested_runtime,
                ttft_seconds=ttft_seconds,
            )
            agent_prompt_tokens = int(turn_result["prompt_tokens"] or 0)
            if final_chunk is None and (agent_prompt_tokens or agent_completion_tokens):
                # An agent turn has no final chunk: its last reply's counts feed the Context N% chip.
                metrics["promptTokens"] = agent_prompt_tokens
                metrics["completionTokens"] = agent_completion_tokens
                metrics["totalTokens"] = agent_prompt_tokens + agent_completion_tokens
            if agent_tool_calls:
                metrics["toolCalls"] = agent_tool_calls

            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "text": full_text,
                "metrics": metrics,
                "createdAt": int(time.time() * 1000),
            }
            if full_reasoning:
                assistant_message["reasoning"] = full_reasoning
            if agent_tool_calls:
                assistant_message["toolCalls"] = agent_tool_calls
            if studio_gate is not None and studio_gate.resolved:
                assistant_message["studioPlans"] = studio_gate.resolved
            if stream_rag_citations:
                assistant_message["citations"] = stream_rag_citations
            if cut is not None:
                assistant_message["cut"] = cut
            # Right after its own message: a newer one may have arrived while this turn was still stopping, and it
            # keeps its own reply. Stopped before anything was written: the message stays without a reply, as in the
            # window that stopped it (a project lead's thread always alternates, so there it is kept).
            if has_reply or not cancelled or studio_gate is not None:
                session["messages"].insert(_own_reply_index(session["messages"], user_message), assistant_message)
            session["updatedAt"] = chaosengine._time_label()
            chaosengine._promote_session(session)
            if failure is None:
                chaosengine.add_log(
                    "chat", "info",
                    f"[{model_tag}] Finished streaming -- {completion_tokens} tokens in {gen_elapsed}s ({tok_s} tok/s).",
                )
            chaosengine._persist_sessions()

            done_payload = {
                **(failure.frame() if failure is not None else {"done": True}),
                "session": session,
                "assistant": assistant_message,
                "runtime": chaosengine.runtime.status(
                    active_requests=chaosengine.active_requests,
                    requests_served=chaosengine.requests_served,
                ),
            }
            if cancelled:
                done_payload["cancelled"] = True
            turn_result["assistant"] = assistant_message
            turn_result["cancelled"] = cancelled and not runaway_triggered and not stall_triggered
        yield f"data: {json.dumps(done_payload)}\n\n"
        # Closed last: an engine may take a while to let go of a stopped reply, and the text above is saved by then.
        if hasattr(engine_stream, "close"):
            engine_stream.close()

    # The turn runs on its own thread and the response only relays its frames, so however the response ends, the turn
    # saves its reply and lowers the count itself (BC-01). A closed plain chat stream stops the turn. With studio tools
    # the turn goes on (S-J, a window reload): a plan card that waits is listed for the reloaded window
    # (GET /api/chat/studio/sessions/{id}/turn) and can still be answered, and the reply is saved to the thread when it
    # ends. Stop in the app cancels it as before; an unanswered card still gives up after the gate's 30 minutes.
    from backend_service.tools import studio_live
    from backend_service.tools.studio_gate import turn_ended, turn_started

    is_studio = studio_gate is not None
    # FU-208: the reply so far, for a window that does not relay this turn (a nudge, a reloaded window).
    live = studio_live.begin(session_id_for_cancel)

    def _turn_frames():
        try:
            for frame in _sse_stream():
                live.feed(frame)
                yield frame
        except Exception as exc:  # noqa: BLE001 - the relay must always end
            chaosengine.add_log("chat", "error", f"[{model_tag}] Chat turn failed: {error_text(exc)}")
            turn_result["error"] = turn_result["error"] or error_text(exc)
            yield f"data: {json.dumps({'error': error_text(exc)})}\n\n"
        finally:
            counted.end()
            _forget_stop()
            turn_ended(session_id_for_cancel)
            studio_live.end(session_id_for_cancel, live)

    def _turn_finished() -> None:
        """Tell Keep going how this Studio turn ended (it decides whether to nudge again)."""
        from backend_service import keep_going as _keep_going

        loaded = chaosengine.runtime.loaded_model
        error = turn_result["error"]
        _keep_going.on_turn_finished(chaosengine, _keep_going.TurnOutcome(
            session_id=session_id_for_cancel,
            assistant=turn_result["assistant"],
            cancelled=bool(turn_result["cancelled"]),
            error=error,
            prompt_tokens=int(turn_result["prompt_tokens"] or 0),
            context_tokens=int(getattr(loaded, "contextTokens", 0) or 0),
            max_iterations=bool(turn_result["max_iterations"]),
            nudge=keep_going is not None,
            extra={"runId": keep_going.get("runId") if keep_going else None,
                   "modelMissing": bool(error) and loaded is None},
        ))

    gone = threading.Event() if is_studio else stop
    if background:
        gone.set()  # a Keep going nudge: nobody relays this turn's frames
    turn_started(session_id_for_cancel)
    frames = on_own_thread(_turn_frames(), name=f"chat-turn-{session_id_for_cancel}", gone=gone,
                           stopped=_cancel_requested, finished=_turn_finished if is_studio else None)
    if background:
        return None
    return StreamingResponse(
        frames,
        gone=gone,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )
