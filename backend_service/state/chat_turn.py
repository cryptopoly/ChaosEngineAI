"""The steps a chat message takes whether its reply is streamed or not: the model and the launch settings it runs with,
what the model gets of the chat and its documents, and what of the turn is written to the chat."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException

from backend_service.helpers.request_guards import RequestNotUsable
from backend_service.models import GenerateRequest, LoadModelRequest
from backend_service.reasoning_split import split_at_unopened_close
from backend_service.state._helpers import _compose_chat_system_prompt
from backend_service.state.chat_documents import documents_for
from backend_service.state.chat_pictures import earlier_pictures, read_pictures
from backend_service.state.metrics import speculative_profile
from backend_service.state.replies import SentThread
from backend_service.state.turns import message_to_send_again


@dataclass
class LaunchProfile:
    """The model and the launch settings of one turn: the request's own, else the chat's, else the saved ones."""

    launch_preferences: dict[str, Any]
    model_ref: str | None
    model_name: str | None
    canonical_repo: str | None
    source: str
    path: str | None
    backend: str
    thinking_mode: str
    cache_strategy: str
    cache_bits: int
    fp16_layers: int
    fused_attention: bool
    fit_model: bool
    context_tokens: int
    speculative_decoding: bool
    tree_budget: int
    requested_runtime: dict[str, Any]  # the settings as they were asked for, for the reply's metrics
    should_reload: bool


def launch_profile(state: Any, request: GenerateRequest, session: dict[str, Any]) -> LaunchProfile:
    """What this turn runs with, and whether the model has to be loaded (again) for it (state lock held)."""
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
    return LaunchProfile(
        launch_preferences=launch_preferences, model_ref=effective_model_ref, model_name=effective_model_name,
        canonical_repo=effective_canonical_repo, source=effective_source, path=effective_path,
        backend=effective_backend, thinking_mode=effective_thinking_mode, cache_strategy=desired_cache_strategy,
        cache_bits=desired_cache_bits, fp16_layers=desired_fp16_layers, fused_attention=desired_fused_attention,
        fit_model=desired_fit_model, context_tokens=desired_context_tokens,
        speculative_decoding=desired_speculative_decoding, tree_budget=desired_tree_budget,
        requested_runtime=requested_runtime, should_reload=should_reload,
    )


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
            f"Do the rest is working with {state.runtime.loaded_model.name}, so another model cannot be loaded "
            "now. Stop it in its project, or send this message with the model that is loaded."))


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


def model_for_turn(state: Any, request: GenerateRequest, profile: LaunchProfile, session_id: str | None = None) -> Any:
    """The loaded model this turn runs on, loaded first when its profile asks for that (without the state lock: a load
    takes minutes)."""
    if profile.model_ref and profile.should_reload:
        _load_for_chat(state, session_id=session_id, request=LoadModelRequest(
            modelRef=profile.model_ref, modelName=profile.model_name,
            canonicalRepo=profile.canonical_repo,
            source=profile.source, backend=profile.backend, path=profile.path,
            cacheStrategy=profile.cache_strategy, cacheBits=profile.cache_bits,
            fp16Layers=profile.fp16_layers,
            fusedAttention=profile.fused_attention,
            fitModelInMemory=profile.fit_model, contextTokens=profile.context_tokens,
            speculativeDecoding=profile.speculative_decoding,
            treeBudget=profile.tree_budget,
            vision=_desired_vision(state, request, profile.launch_preferences),
        ))

    loaded = state.runtime.loaded_model
    if loaded is None:
        raise HTTPException(status_code=409, detail="Load a model before sending prompts.")
    _refuse_images_without_vision(state, request)
    # The model may have a smaller context than this turn asks for (a client that names none, a model that takes no
    # more), or a larger one: what it gets of the chat goes by the smaller.
    profile.context_tokens = min(int(profile.context_tokens), int(loaded.contextTokens or profile.context_tokens))
    return loaded


def memory_refusal(state: Any, model_tag: str) -> str | None:
    """Why no reply may start now, or None (which it nearly always is)."""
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
    except Exception as exc:
        # Gate failure must not block legitimate generations. Log and
        # continue — better to risk a possible OOM than to refuse
        # everything when psutil glitches.
        state.add_log(
            "chat", "warning",
            f"[{model_tag}] Memory gate skipped due to error: {exc}",
        )
        return None
    if refusal is None:
        return None
    state.add_log(
        "chat", "warning",
        f"[{model_tag}] Memory gate refused generation: "
        f"{refusal['code']} (avail={available_gb:.1f} GB, "
        f"pressure={pressure_percent:.0f}%).",
    )
    return refusal["message"]


def _still_there(state: Any, session: dict[str, Any]) -> dict[str, Any]:
    """``session`` after slow work outside the state lock (now held again), refused when the chat was deleted meanwhile."""
    if not any(item is session for item in state.chat_sessions):
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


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


def with_pictures_sent_again(state: Any, request: GenerateRequest) -> tuple[GenerateRequest, list[str]]:
    """A Retry names its message and not the pictures in it: the request with them, and their names (CHAT-01)."""
    message = None if request.images else message_to_send_again(state, request.sessionId, request.replaces)
    names = list((message or {}).get("images") or [])
    if not names:
        return request, []
    return request.model_copy(update={"images": read_pictures(state, str(request.sessionId), message)}), names


def pictures_for(state: Any, request: GenerateRequest, session: dict[str, Any], sent: SentThread,
                 loaded: Any) -> list[str] | None:
    """The message's pictures, after those of the messages without an answer that go along with it. Each one once."""
    new = request.images or []
    before = earlier_pictures(state, session["id"], sent.unanswered, new=new) if loaded.visionEnabled else []
    return [*dict.fromkeys(before), *new] if before else request.images


def log_unseen_images(state: Any, request: GenerateRequest, loaded: Any, model_tag: str) -> None:
    """Pictures for a model that cannot see. They stay in the request: the runtime and the engines leave them out and say
    so in the reply's note (``guard_chat_request``), which a request without them would not get. A reply with tools has
    no such note yet, only the log line: the agent loop keeps no notes of its steps. The app offers no
    picture button for such a model, so they come from another client or an older window."""
    if request.images and not loaded.visionEnabled:
        state.add_log(
            "chat", "warning",
            f"[{model_tag}] Left out {len(request.images)} attached image(s): this model cannot see images, "
            f"as the {loaded.engine or 'current'} engine runs it.",
        )


def note_turn_in_session(state: Any, request: GenerateRequest, session: dict[str, Any], loaded: Any,
                         profile: LaunchProfile) -> None:
    """The chat takes over the model and the settings of this turn, and a title from its first message (state lock
    held)."""
    session["updatedAt"] = state._time_label()
    # Phase 2.12: if `oneTurnOverride` is set, skip persisting the
    # active runtime's model identity onto the session so the
    # session default (the previously-loaded model) sticks for
    # the next plain message. Other session metadata (cache
    # strategy, context, thinking mode) still updates so the
    # picked model's runtime profile is reflected on this turn.
    if not getattr(request, "oneTurnOverride", False):
        session["model"] = loaded.name
        session["modelRef"] = loaded.ref
        session["canonicalRepo"] = loaded.canonicalRepo
        session["modelSource"] = loaded.source
        session["modelPath"] = loaded.path
        session["modelBackend"] = loaded.backend
    if not request.voiceTurn:  # a voice call's Thinking Off is for that turn only
        session["thinkingMode"] = profile.thinking_mode
    session["cacheLabel"] = state._cache_label(
        cache_strategy=str(loaded.cacheStrategy),
        bits=int(loaded.cacheBits),
        fp16_layers=int(loaded.fp16Layers),
    )
    session["cacheStrategy"] = loaded.cacheStrategy
    session["cacheBits"] = loaded.cacheBits
    session["fp16Layers"] = loaded.fp16Layers
    session["fusedAttention"] = loaded.fusedAttention
    session["fitModelInMemory"] = loaded.fitModelInMemory
    session["contextTokens"] = loaded.contextTokens
    session["speculativeDecoding"] = loaded.speculativeDecoding
    session["dflashDraftModel"] = loaded.dflashDraftModel
    session["treeBudget"] = loaded.treeBudget
    if session["title"] == "New chat":
        requested_title = str(request.title or "").strip()
        session["title"] = (
            requested_title
            if requested_title and requested_title != "New chat"
            else state._auto_session_title(request.prompt, exclude_session_id=session["id"])
        )


def system_prompt_with_documents(state: Any, request: GenerateRequest, session: dict[str, Any], profile: LaunchProfile,
                                 model_tag: str) -> tuple[str, list[dict[str, Any]]]:
    """The system prompt with what the chat's documents give the model before it, and where that stands in them
    (without the state lock: this reads files, and the search may run a model)."""
    effective_system_prompt = _compose_chat_system_prompt(request.systemPrompt, profile.thinking_mode)
    doc_context, citations = documents_for(state, session["id"], request.prompt, profile.context_tokens)
    if doc_context:
        effective_system_prompt = f"{doc_context}\n\n{effective_system_prompt}".strip()
        state.add_log("chat", "info", f"[{model_tag}] Injected {len(doc_context)} chars of document context.")
    return effective_system_prompt, citations


def reply_message(text: str, metrics: dict[str, Any], *, reasoning: str = "", thinking: bool = False,
                  tool_calls: list[dict[str, Any]] | None = None, studio_plans: list[dict[str, Any]] | None = None,
                  citations: list[dict[str, Any]] | None = None, cut: dict[str, Any] | None = None) -> dict[str, Any]:
    """A reply as the chat keeps it. ``cut``: why it is not whole. ``thinking``: thoughts that the model closed without
    opening them are kept with its others."""
    thoughts, text = split_at_unopened_close(text)
    if thinking and thoughts:
        reasoning = f"{reasoning}\n\n{thoughts}".strip()
    message: dict[str, Any] = {
        "role": "assistant",
        "text": text,
        "metrics": metrics,
        "createdAt": int(time.time() * 1000),
    }
    if reasoning:
        message["reasoning"] = reasoning
    if tool_calls:
        message["toolCalls"] = metrics["toolCalls"] = tool_calls
    if studio_plans:
        message["studioPlans"] = studio_plans
    if citations:
        message["citations"] = citations
    if cut is not None:
        message["cut"] = cut
    return message
