"""Chat session lifecycle for ``ChaosEngineState``.

Helpers lifted out of ``state/__init__.py`` covering the
full session-and-message lifecycle:

* ``default_session_model`` — populate a new session's runtime profile
  from the loaded model, falling back to the first non-broken library
  entry, then to the catalog default chat variant.
* ``promote_session`` — move a session to the top of the recency list.
* ``persist_sessions`` — write the session list to disk; ``unsaved_notice``
  tells the user when that fails, and ``still_unsaved`` for as long as it does.
* ``unique_session_title`` + ``auto_session_title`` +
  ``normalize_auto_generated_session_titles`` — title disambiguation
  helpers (``Foo`` / ``Foo (2)`` / ``Foo (3)``…).
* ``ensure_session`` — fetch existing session or create a new one
  with the default runtime profile.
* ``create_session`` — public CRUD entrypoint for the API.
* ``chat_session`` and ``search_chats`` — one chat with its messages, and
  a search in all of them, for a window that lists chats without theirs.
* ``add_message_variant`` (Phase 2.5) — generate a sibling variant
  of an assistant message against a different (already loaded) model.
* ``delve_message`` (Phase 3.6) — re-process an assistant message
  with a critique system prompt, attached as a variant.
* ``fork_session`` (Phase 2.4) — branch a thread at a specific
  message; the fork carries the parent's runtime profile + linkage.
* ``update_session`` — apply a settings/title patch.
* ``delete_session`` — remove from the list + persist, with its documents.

All take the ``ChaosEngineState`` instance as the first argument so
the class methods stay 1-3 line wrappers.

Extracted as part of the v0.8.0 Phase 1a-9 refactor.
"""

from __future__ import annotations

import copy
import shutil
import time
import uuid
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException

from backend_service.helpers.persistence import _default_chat_variant
from backend_service.models import UpdateSessionRequest
from backend_service.reasoning_split import split_at_unopened_close
from backend_service.state._helpers import (
    _compose_chat_system_prompt,
    _legacy_title_from_prompt,
    _title_from_prompt,
    _title_variant_pattern,
)
from backend_service.state.chat_documents import documents_for
from backend_service.state.chat_pictures import copy_pictures, read_pictures, with_last_pictures
from backend_service.state.documents import copy_session_documents, session_docs_dir
from backend_service.state.replies import ReplyCount, SentThread, reply_failure
from backend_service.state.turns import delete_message, give_message_ids, named_place, restore_message


if TYPE_CHECKING:
    from backend_service.state import ChaosEngineState


def default_session_model(state: ChaosEngineState) -> dict[str, Any]:
    # A load in flight replaces whatever is loaded now, so its model comes first.
    loading = state._loading_state
    if loading is not None and loading.get("sessionModel"):
        return dict(loading["sessionModel"])

    model_info = state.runtime.loaded_model
    launch_preferences = state._launch_preferences()
    if model_info is not None:
        return {
            "model": model_info.name,
            "modelRef": model_info.ref,
            "canonicalRepo": model_info.canonicalRepo,
            "modelSource": model_info.source,
            "modelPath": model_info.path,
            "modelBackend": model_info.backend,
            "cacheLabel": state._cache_label(
                cache_strategy=str(model_info.cacheStrategy),
                bits=int(model_info.cacheBits),
                fp16_layers=int(model_info.fp16Layers),
            ),
            "cacheStrategy": model_info.cacheStrategy,
            "cacheBits": model_info.cacheBits,
            "fp16Layers": model_info.fp16Layers,
            "fusedAttention": model_info.fusedAttention,
            "fitModelInMemory": model_info.fitModelInMemory,
            "contextTokens": model_info.contextTokens,
            "speculativeDecoding": model_info.speculativeDecoding,
            "dflashDraftModel": model_info.dflashDraftModel,
            "treeBudget": model_info.treeBudget,
        }

    # No model is currently loaded. Prefer a model the user actually has
    # downloaded over a catalog default — surfacing a catalog-only entry
    # (e.g. nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF) just produces a
    # confusing "Failed to load … isn't downloaded on this machine"
    # error when the user clicks Load.
    for entry in state._library():
        entry_type = entry.get("modelType")
        if entry_type and entry_type != "text":
            continue
        if entry.get("broken"):
            continue
        return {
            "model": entry["name"],
            "modelRef": entry["name"],
            "canonicalRepo": entry.get("canonicalRepo") or entry.get("repo"),
            "modelSource": "library",
            "modelPath": entry["path"],
            "modelBackend": entry.get("backend", "auto"),
            "cacheLabel": state._cache_label(
                cache_strategy=str(launch_preferences["cacheStrategy"]),
                bits=int(launch_preferences["cacheBits"]),
                fp16_layers=int(launch_preferences["fp16Layers"]),
            ),
            "cacheStrategy": launch_preferences["cacheStrategy"],
            "cacheBits": launch_preferences["cacheBits"],
            "fp16Layers": launch_preferences["fp16Layers"],
            "fusedAttention": launch_preferences["fusedAttention"],
            "fitModelInMemory": launch_preferences["fitModelInMemory"],
            "contextTokens": launch_preferences["contextTokens"],
            "speculativeDecoding": launch_preferences.get("speculativeDecoding", False),
            "dflashDraftModel": None,
            "treeBudget": launch_preferences.get("treeBudget", 0),
        }

    default_variant = _default_chat_variant()
    return {
        "model": default_variant["name"],
        "modelRef": default_variant["id"],
        "canonicalRepo": str(default_variant.get("repo") or "").strip() or None,
        "modelSource": "catalog",
        "modelPath": None,
        "modelBackend": default_variant.get("backend", "auto"),
        "cacheLabel": state._cache_label(
            cache_strategy=str(launch_preferences["cacheStrategy"]),
            bits=int(launch_preferences["cacheBits"]),
            fp16_layers=int(launch_preferences["fp16Layers"]),
        ),
        "cacheStrategy": launch_preferences["cacheStrategy"],
        "cacheBits": launch_preferences["cacheBits"],
        "fp16Layers": launch_preferences["fp16Layers"],
        "fusedAttention": launch_preferences["fusedAttention"],
        "fitModelInMemory": launch_preferences["fitModelInMemory"],
        "contextTokens": launch_preferences["contextTokens"],
        "speculativeDecoding": launch_preferences.get("speculativeDecoding", False),
        "dflashDraftModel": None,
        "treeBudget": launch_preferences.get("treeBudget", 0),
    }


def promote_session(state: ChaosEngineState, session: dict[str, Any]) -> None:
    if not any(item is session for item in state.chat_sessions):
        return  # deleted while its reply was being written: it stays deleted
    state.chat_sessions = [
        session,
        *[item for item in state.chat_sessions if item["id"] != session["id"]],
    ]


SAVE_AGAIN_SECONDS = 20.0


def persist_sessions(state: ChaosEngineState) -> None:
    from backend_service.app import _save_chat_sessions

    state._chats_save_tried = time.monotonic()
    give_message_ids(state.chat_sessions)
    failed_before = getattr(state, "_chats_unsaved", False)
    try:
        _save_chat_sessions(state.chat_sessions, state._chat_sessions_path)
        if give_message_ids(state.chat_sessions):  # the save has just joined chats from a file that was locked
            _save_chat_sessions(state.chat_sessions, state._chat_sessions_path)
    except OSError as exc:  # a full disk, most likely: the chat goes on, and the user hears of it once
        give_message_ids(state.chat_sessions)
        if not failed_before:
            state._chats_unsaved = state._chats_unsaved_untold = True
            state.add_log("chat", "error", f"Chats cannot be saved to {state._chat_sessions_path}: {exc}. Changes since "
                                           "then are lost when the app closes, unless a later save works.")
        return
    if failed_before:
        state._chats_unsaved = state._chats_unsaved_untold = False
        state.add_log("chat", "info", "Chats are saved again.")


def unsaved_notice(state: ChaosEngineState) -> dict[str, bool]:
    """``{"notSaved": True}`` for the next reply's last event when chats cannot be saved, once until that changes."""
    untold = getattr(state, "_chats_unsaved_untold", False)
    state._chats_unsaved_untold = False
    return {"notSaved": True} if untold else {}


def still_unsaved(state: ChaosEngineState) -> bool:
    """Whether chats cannot be saved, for the notice that stands in the window until they can (CHAT-02). The save is
    tried again now and then: who frees some space and closes the app has nothing to send first."""
    if not getattr(state, "_chats_unsaved", False):
        return False
    if time.monotonic() - state._chats_save_tried >= SAVE_AGAIN_SECONDS and state._lock.acquire(blocking=False):
        try:
            persist_sessions(state)
        finally:
            state._lock.release()
    return state._chats_unsaved


def unique_session_title(
    state: ChaosEngineState,
    base_title: str,
    *,
    exclude_session_id: str | None = None,
) -> str:
    base = base_title.strip() or "New chat"
    if base == "New chat":
        return base

    pattern = _title_variant_pattern(base)
    highest_suffix = 0
    for session in state.chat_sessions:
        if exclude_session_id and session.get("id") == exclude_session_id:
            continue
        title = str(session.get("title") or "").strip()
        match = pattern.match(title)
        if not match:
            continue
        suffix = match.group(1)
        highest_suffix = max(highest_suffix, int(suffix) if suffix else 1)

    if highest_suffix == 0:
        return base
    return f"{base} ({highest_suffix + 1})"


def auto_session_title(
    state: ChaosEngineState,
    prompt: str | None,
    *,
    exclude_session_id: str | None = None,
) -> str:
    return unique_session_title(
        state,
        _title_from_prompt(prompt),
        exclude_session_id=exclude_session_id,
    )


def normalize_auto_generated_session_titles(state: ChaosEngineState) -> bool:
    seen_counts: dict[str, int] = {}
    changed = False

    for session in state.chat_sessions:
        messages = session.get("messages") if isinstance(session.get("messages"), list) else []
        first_user_message = next(
            (
                message.get("text")
                for message in messages
                if isinstance(message, dict) and message.get("role") == "user"
            ),
            None,
        )
        base_title = _title_from_prompt(first_user_message)
        legacy_base_title = _legacy_title_from_prompt(first_user_message)
        if base_title == "New chat":
            continue

        current_title = str(session.get("title") or "").strip()
        matches_current_title = _title_variant_pattern(base_title).match(current_title)
        matches_legacy_title = (
            legacy_base_title != base_title
            and _title_variant_pattern(legacy_base_title).match(current_title)
        )
        if not matches_current_title and not matches_legacy_title:
            continue

        seen_counts[base_title] = seen_counts.get(base_title, 0) + 1
        next_index = seen_counts[base_title]
        normalized_title = base_title if next_index == 1 else f"{base_title} ({next_index})"
        if current_title != normalized_title:
            session["title"] = normalized_title
            changed = True

    return changed


def ensure_session(
    state: ChaosEngineState,
    session_id: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    if session_id:
        for session in state.chat_sessions:
            if session["id"] == session_id:
                return session

    model_defaults = default_session_model(state)
    session = {
        "id": session_id or f"session-{uuid.uuid4().hex[:8]}",
        "title": title or "New chat",
        "updatedAt": state._time_label(),
        "pinned": False,
        "thinkingMode": "off",
        **model_defaults,
        "messages": [],
    }
    state.chat_sessions.insert(0, session)
    state.add_activity("Chat session created", session["title"])
    persist_sessions(state)
    return session


def create_session(state: ChaosEngineState, title: str | None = None) -> dict[str, Any]:
    with state._lock:
        return ensure_session(state, title=title)


def chat_session(state: ChaosEngineState, session_id: str) -> dict[str, Any]:
    """A chat with its messages, for a window that has only its row of the list."""
    from backend_service.lead import visible

    with state._lock:
        session = next((s for s in visible(state.chat_sessions) if s.get("id") == session_id), None)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        return state._page_answers.chat(session)


def search_chats(state: ChaosEngineState, words: str) -> list[str]:
    """The ids of the chats with ``words`` in the title, a message or its reasoning, whatever the case."""
    from backend_service.lead import visible

    wanted = words.strip().lower()

    def has_it(session: dict[str, Any]) -> bool:
        if wanted in str(session.get("title") or "").lower():
            return True
        return any(
            wanted in str(message.get(field) or "").lower()
            for message in list(session.get("messages") or [])
            for field in ("text", "reasoning")
        )

    return [s["id"] for s in visible(list(state.chat_sessions)) if has_it(s)] if wanted else []


def _reply_and_its_prompt(
    state: ChaosEngineState, session_id: str, message_index: int, message_id: str | None, *, only_for: str, not_first: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """The chat, its reply ``message_id`` (without one: at ``message_index``), the message before that and the turns before both (state lock held)."""
    session = next((s for s in state.chat_sessions if s.get("id") == session_id), None)
    if session is None:
        raise ValueError(f"Session not found: {session_id}")
    messages = session.get("messages") or []
    message_index = named_place(messages, message_id, message_index)
    if message_index < 0 or message_index >= len(messages):
        raise ValueError(
            f"message_index {message_index} out of range "
            f"(session has {len(messages)} messages)"
        )
    target = messages[message_index]
    if target.get("role") != "assistant":
        raise ValueError(f"{only_for} (message {message_index} role: {target.get('role')})")
    if message_index == 0:
        raise ValueError(not_first)
    return session, target, messages[message_index - 1], messages[: message_index - 1]


def _write_variant(
    state: ChaosEngineState,
    session: dict[str, Any],
    target: dict[str, Any],
    *,
    what: str,
    model_ref: str,
    model_name: str,
    sent: SentThread,
    more_metrics: dict[str, Any] | None = None,
    **ask: Any,
) -> dict[str, Any]:
    """Have the loaded model answer ``sent`` and keep the answer as a variant of ``target``. The state lock is taken only
    for the second part (BC-07), so the chat may have changed by then. Returns a copy of the chat."""
    started_at = time.perf_counter()
    try:
        result = sent.asking(state.runtime.generate)(prompt=sent.prompt, history=sent.history, **ask)
    except Exception as exc:  # not only RuntimeError: an engine can also lose its connection or answer nonsense
        failure = reply_failure(state, exc)
        state.add_log("chat", "error", f"{what} generation failed: {failure.text}")
        raise ValueError(failure.text if failure.stopped_model else f"{what} generation failed: {failure.text}") from exc
    elapsed = round(time.perf_counter() - started_at, 2)

    metrics = state._stream_assistant_metrics_payload(
        final_chunk=type("Chunk", (), {
            "finish_reason": result.finishReason,
            "prompt_tokens": result.promptTokens,
            "completion_tokens": result.completionTokens,
            "tok_s": result.tokS,
            "runtime_note": result.runtimeNote,
            "dflash_acceptance_rate": getattr(result, "dflashAcceptanceRate", None),
        })(),
        tok_s=result.tokS,
        response_seconds=elapsed,
    )
    metrics.update({"model": model_name, "modelRef": model_ref, **(more_metrics or {})})
    sent.note_in(metrics)
    with state._lock:
        kept_on = next((m for m in session.get("messages") or [] if m.get("id") == target.get("id")), None)
        if kept_on is None or not any(s is session for s in state.chat_sessions):
            raise ValueError("The reply this belongs to is no longer in this chat.")
        kept_on["variants"] = [*(kept_on.get("variants") or []), {
            "modelRef": model_ref,
            "modelName": model_name,
            "text": split_at_unopened_close(result.text)[1],
            "metrics": metrics,
            "generatedAt": state._time_label(),
        }]
        session["updatedAt"] = state._time_label()
        persist_sessions(state)
        return copy.deepcopy(session)


def add_message_variant(
    state: ChaosEngineState,
    session_id: str,
    message_index: int,
    model_ref: str,
    model_name: str,
    canonical_repo: str | None,
    source: str,
    path: str | None,
    backend: str,
    max_tokens: int,
    temperature: float,
    message_id: str | None = None,
) -> dict[str, Any]:
    """Phase 2.5: generate a sibling variant of an assistant message.

    Truncates the session's message list to the user message that
    produced the target assistant turn (i.e. messages[0..index-1]
    plus the user prompt at index-1), then runs a non-streaming
    generation against the override model. The result is attached
    to ``messages[message_index].variants`` so the frontend can
    render it side-by-side with the original answer.

    The override model must already be loaded as the current
    runtime — callers should load it before
    invoking compare. Raising on misalignment keeps
    the contract simple: variant generation never reloads the
    runtime under the user.

    Returns the updated session dict so the frontend can replace
    its local copy in one round-trip.
    """
    with ReplyCount(state) as counted:
        with state._lock:
            session, target, user_msg, earlier = _reply_and_its_prompt(
                state, session_id, message_index, message_id,
                only_for="Variants can only be added to assistant messages",
                not_first="Cannot add a variant to the first message — no prompt available",
            )
            if user_msg.get("role") != "user":
                raise ValueError(
                    f"Variant prompt must come from the user message before it, got role {user_msg.get('role')}"
                )
            loaded = state.runtime.loaded_model
            if loaded is None:
                raise ValueError("Load the override model before requesting a variant")
            # Sanity check the runtime is the requested model. We don't
            # auto-reload because the user explicitly wants to compare
            # against an already-warm choice.
            if loaded.ref != model_ref and loaded.runtimeTarget != model_ref:
                raise ValueError(
                    f"Loaded runtime is {loaded.ref}, but variant requested {model_ref}. "
                    "Load that model first, then retry."
                )
            counted.begin()  # for no chat: a Retry in this one need not wait for it, and nobody can stop it

        # The other model gets the documents and pictures of the chat as the first one did.
        prompt = str(user_msg.get("text") or "")
        from_documents, _places = documents_for(state, session_id, prompt, loaded.contextTokens)
        system_prompt = f"{from_documents}\n\n{_compose_chat_system_prompt(None)}".strip()
        pictures = read_pictures(state, session_id, user_msg) or None
        earlier = with_last_pictures(state, session_id, earlier, loaded, pictures)
        sent = SentThread(earlier, prompt, context_tokens=loaded.contextTokens, max_tokens=max_tokens,
                          system_prompt=system_prompt)
        return _write_variant(
            state, session, target,
            what="Variant",
            model_ref=model_ref,
            model_name=model_name,
            more_metrics={"canonicalRepo": canonical_repo, "modelSource": source, "modelPath": path, "backend": backend},
            sent=sent,
            images=pictures,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )


def delve_message(
    state: ChaosEngineState,
    session_id: str,
    message_index: int,
    max_tokens: int = 1024,
    temperature: float = 0.5,
    message_id: str | None = None,
) -> dict[str, Any]:
    """Phase 3.6: re-process an assistant message with a critique system
    prompt and attach the result as a variant.

    The Delve pass asks the currently-loaded model to read the prior
    answer with a critic's eye and surface anything wrong / missing
    / misleading, then propose a corrected response. Attached as a
    ``modelName: "Delve critique"`` variant so the frontend's
    existing variant rendering surfaces it under the original turn.

    Like add_message_variant, requires the model to already be
    loaded (no auto-reload).
    """
    # Build the critique-mode system prompt. We deliberately ask
    # for both critique + improved answer in one pass so the
    # variant card renders something the user can drop straight
    # back into the thread if they like the result.
    critique_system = (
        "You are a careful reviewer. Read the prior assistant answer with a "
        "critic's eye. First, list any factual errors, missing context, or "
        "misleading claims under a 'Critique:' heading. Then, under a 'Revised "
        "answer:' heading, write a corrected response that fixes the issues "
        "you identified. Be concise."
    )
    with ReplyCount(state) as counted:
        with state._lock:
            session, target, user_msg, earlier = _reply_and_its_prompt(
                state, session_id, message_index, message_id,
                only_for="Delve only works on assistant messages",
                not_first="Cannot delve on the first message — no prompt available",
            )
            loaded = state.runtime.loaded_model
            if loaded is None:
                raise ValueError("Load a model before requesting a Delve pass")
            counted.begin()  # for no chat: a Retry in this one need not wait for it, and nobody can stop it
            answer = {"role": "assistant", "text": target.get("text")}

        # The user prompt + original answer are the context, then
        # ask the model to delve into it.
        from_documents, _places = documents_for(
            state, session_id, str(user_msg.get("text") or ""), loaded.contextTokens)
        critique_system = f"{from_documents}\n\n{critique_system}".strip()
        pictures = read_pictures(state, session_id, user_msg) or None
        earlier = with_last_pictures(state, session_id, earlier, loaded, pictures)
        sent = SentThread(
            [*earlier, user_msg, answer],
            "Apply the Critique / Revised answer treatment to the assistant's previous response.",
            context_tokens=loaded.contextTokens, max_tokens=max_tokens, system_prompt=critique_system)
        return _write_variant(
            state, session, target,
            what="Delve",
            model_ref=loaded.ref,
            model_name="Delve critique",
            sent=sent,
            images=pictures,
            system_prompt=critique_system,
            max_tokens=max_tokens,
            temperature=temperature,
        )


def fork_session(
    state: ChaosEngineState,
    source_session_id: str,
    fork_at_message_index: int,
    title: str | None = None,
    message_id: str | None = None,
) -> dict[str, Any]:
    """Phase 2.4: branch a thread at a specific message.

    Creates a new session containing a deep copy of the source's
    messages up to (and including) `fork_at_message_index`, plus
    the source's runtime profile (model, cache, thinking mode) so
    the fork resumes exactly where the user diverged. The new
    session carries `parentSessionId` and `forkedAtMessageIndex`
    metadata so the sidebar can render a relationship hint and
    future features (compare-vs-parent, merge) have the linkage.
    It gets its own copy of the attached documents and pictures, so
    deleting one in either chat leaves the other's alone.

    Raises ``ValueError`` when the source session doesn't exist
    or the fork index is out of range.
    """
    with state._lock:
        source = next(
            (s for s in state.chat_sessions if s.get("id") == source_session_id),
            None,
        )
        if source is None:
            raise ValueError(f"Source session not found: {source_session_id}")
        messages = source.get("messages") or []
        fork_at_message_index = named_place(messages, message_id, fork_at_message_index)
        if fork_at_message_index < 0 or fork_at_message_index >= len(messages):
            raise ValueError(
                f"fork_at_message_index {fork_at_message_index} out of range "
                f"(session has {len(messages)} messages)"
            )

        fork_title = title or f"{source.get('title', 'Chat')} (fork)"
        new_id = f"session-{uuid.uuid4().hex[:8]}"
        new_session: dict[str, Any] = {
            "id": new_id,
            "title": fork_title,
            "updatedAt": state._time_label(),
            "pinned": False,
            # Carry the runtime profile so the fork resumes on the
            # same model + cache config as the parent.
            "model": source.get("model"),
            "modelRef": source.get("modelRef"),
            "canonicalRepo": source.get("canonicalRepo"),
            "modelSource": source.get("modelSource"),
            "modelPath": source.get("modelPath"),
            "modelBackend": source.get("modelBackend"),
            "thinkingMode": source.get("thinkingMode") or "off",
            "cacheLabel": source.get("cacheLabel"),
            "cacheStrategy": source.get("cacheStrategy"),
            "cacheBits": source.get("cacheBits"),
            "fp16Layers": source.get("fp16Layers"),
            "fusedAttention": source.get("fusedAttention"),
            "fitModelInMemory": source.get("fitModelInMemory"),
            "contextTokens": source.get("contextTokens"),
            "speculativeDecoding": source.get("speculativeDecoding"),
            "dflashDraftModel": source.get("dflashDraftModel"),
            "treeBudget": source.get("treeBudget"),
            # Branching linkage so the UI can render the
            # parent-child relationship and so future features
            # (diff, merge) have the tie.
            "parentSessionId": source_session_id,
            "forkedAtMessageIndex": fork_at_message_index,
            "messages": copy.deepcopy(messages[: fork_at_message_index + 1]),
        }
        documents = copy.deepcopy(source.get("documents") or [])
    if documents:  # copied without the lock: they may be 200 MB
        new_session["documents"] = copy_session_documents(state, source_session_id, new_id, documents)
    copy_pictures(state, source_session_id, new_id, new_session["messages"])
    with state._lock:
        state.chat_sessions.insert(0, new_session)
        state.add_activity(
            "Chat session forked",
            f"{source.get('title', 'Chat')} → {fork_title}",
        )
        persist_sessions(state)
        return new_session


def update_session(
    state: ChaosEngineState, session_id: str, request: UpdateSessionRequest
) -> dict[str, Any]:
    with state._lock:
        session = next((s for s in state.chat_sessions if s.get("id") == session_id), None)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        fields_set = getattr(request, "model_fields_set", set())
        if request.title is not None and request.title.strip():
            session["title"] = request.title.strip()
        if request.model is not None:
            session["model"] = request.model
        if "modelRef" in fields_set:
            session["modelRef"] = request.modelRef
        if "canonicalRepo" in fields_set:
            session["canonicalRepo"] = request.canonicalRepo
        if "modelSource" in fields_set:
            session["modelSource"] = request.modelSource
        if "modelPath" in fields_set:
            session["modelPath"] = request.modelPath
        if "modelBackend" in fields_set:
            session["modelBackend"] = request.modelBackend
        if "thinkingMode" in fields_set:
            session["thinkingMode"] = request.thinkingMode
        if "pinned" in fields_set:
            session["pinned"] = request.pinned
        if "cacheStrategy" in fields_set:
            session["cacheStrategy"] = request.cacheStrategy
        if "cacheBits" in fields_set:
            session["cacheBits"] = request.cacheBits
        if "fp16Layers" in fields_set:
            session["fp16Layers"] = request.fp16Layers
        if "fusedAttention" in fields_set:
            session["fusedAttention"] = request.fusedAttention
        if "fitModelInMemory" in fields_set:
            session["fitModelInMemory"] = request.fitModelInMemory
        if "contextTokens" in fields_set:
            session["contextTokens"] = request.contextTokens
        if "speculativeDecoding" in fields_set:
            session["speculativeDecoding"] = request.speculativeDecoding
        if "treeBudget" in fields_set:
            session["treeBudget"] = request.treeBudget
        if "dflashDraftModel" in fields_set:
            session["dflashDraftModel"] = request.dflashDraftModel
        if "workspaceId" in fields_set:
            # Phase 3.7: empty string clears the assignment.
            session["workspaceId"] = request.workspaceId or None
        if request.messages is not None:
            session["messages"] = request.messages
        if request.deleteMessage is not None:
            delete_message(state, session, request.deleteMessage)
        undo = getattr(request, "restoreMessage", None)
        if undo is not None:
            restore_message(state, session, undo.message, undo.before)
        session["updatedAt"] = state._time_label()
        promote_session(state, session)
        state.add_activity("Thread updated", session["title"])
        persist_sessions(state)
        return copy.deepcopy(session)  # the thread may change while this one is sent


def delete_session(state: ChaosEngineState, session_id: str) -> dict[str, Any]:
    with state._lock:
        target = next((s for s in state.chat_sessions if s.get("id") == session_id), None)
        if not target:
            raise HTTPException(status_code=404, detail="Session not found.")
        state.chat_sessions = [s for s in state.chat_sessions if s.get("id") != session_id]
        state.add_log("chat", "info", f"Session deleted: {target.get('title', session_id)}")
        persist_sessions(state)
    # The files the user attached to the chat, and the text taken from them.
    folder = session_docs_dir(state, session_id)
    if folder.is_dir():
        try:
            shutil.rmtree(folder)
        except OSError as exc:
            state.add_log("chat", "warning", f"The documents of a deleted chat are still in {folder}: {exc}")
    return {"deleted": session_id}
