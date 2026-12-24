"""OpenAI-compatible API surface for ``ChaosEngineState``.

Three endpoints lifted out of ``state/__init__.py``:

* ``openai_models`` — ``/v1/models`` shape; lists the loaded model so
  external scripts can probe before calling completions.
* ``openai_embeddings`` — ``/v1/embeddings`` (Phase 2.13) routed
  through the bundled GGUF embedding client.
* ``openai_chat_completion`` — ``/v1/chat/completions`` with both
  streaming and non-streaming branches. Auto-loads the requested
  model when none is loaded; maps OpenAI's sampler + response_format
  envelopes into the runtime sampler dict + JSON-schema constrained
  decode path.

All three take the ``ChaosEngineState`` instance as their first
argument. The class methods become thin wrappers.

Extracted as part of the v0.8.0 Phase 1a-6 refactor.
"""

from __future__ import annotations

import base64
import json
import re
import struct
import threading
import time
import types
import uuid
from pathlib import PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException

from backend_service.helpers.request_guards import RequestNotUsable
from backend_service.inference._reply_stop import ReplyStopped, stop_asked
from backend_service.models import (
    LoadModelRequest,
    OpenAIChatCompletionRequest,
    OpenAIEmbeddingsRequest,
)
from backend_service.reasoning_split import split_at_unopened_close
from backend_service.state.chat_turn import VISION_OFF_DETAIL, _refuse_while_chat_model_away
from backend_service.state.replies import (
    STILL_WORKING_SECONDS,
    ReplyCount,
    StreamingReply,
    on_own_thread,
    reply_failure,
)


if TYPE_CHECKING:
    from backend_service.state import ChaosEngineState


def openai_models(state: ChaosEngineState) -> dict[str, Any]:
    runtime = state.runtime.status(
        active_requests=state.active_requests,
        requests_served=state.requests_served,
    )
    loaded = runtime["loadedModel"]
    if loaded is None:
        return {"object": "list", "data": []}
    # Once, and by a name that says nothing about this computer's folders (AA-15).
    ref = str(loaded["ref"])
    is_path = ref.startswith("~") or PurePosixPath(ref).is_absolute() or PureWindowsPath(ref).is_absolute()
    return {"object": "list", "data": [{
        "id": loaded["name"] if is_path else ref,
        "object": "model",
        "created": int(time.time()),
        "owned_by": "chaosengine",
    }]}


def openai_embeddings(
    state: ChaosEngineState, request: OpenAIEmbeddingsRequest
) -> dict[str, Any]:
    """Phase 2.13: OpenAI-compatible embeddings endpoint.

    Routes through the bundled GGUF embedding model (Phase 2.6).
    Returns a 503 when no embedding client is available; returns
    the OpenAI-shaped response shape on success so external
    scripts can drop us in for OpenAI without code changes.
    """
    inputs = [request.input] if isinstance(request.input, str) else list(request.input)
    if not all(isinstance(text, str) for text in inputs):
        raise HTTPException(
            status_code=400,
            detail="This server embeds text, not token numbers: send `input` as a string or a list of strings.",
        )

    from backend_service.app import DOCUMENTS_DIR
    from backend_service.rag import resolve_embedding_client
    from backend_service.rag.embedding_client import EmbeddingClientUnavailable

    client = resolve_embedding_client(DOCUMENTS_DIR.parent)
    if client is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "No embedding model is configured. Set CHAOSENGINE_EMBEDDING_MODEL "
                "or drop a *.gguf into <dataDir>/embeddings/."
            ),
        )

    if not inputs:
        raise HTTPException(
            status_code=400,
            detail="`input` must be a non-empty string or list of strings.",
        )

    try:
        vectors = client.embed_batch(inputs)
    except EmbeddingClientUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # Truncate per OpenAI's `dimensions` parameter when set. We don't
    # re-normalise after truncation; the bundled model is already
    # L2-normalised end-to-end, so cosine similarity stays well-defined.
    if request.dimensions is not None:
        vectors = [vec[: request.dimensions] for vec in vectors]
    if request.encoding_format == "base64":  # what the official client asks for by itself (AA-04)
        vectors = [base64.b64encode(struct.pack(f"<{len(vec)}f", *vec)).decode("ascii") for vec in vectors]

    prompt_tokens = sum(max(1, len(text.split())) for text in inputs)
    return {
        "object": "list",
        "data": [
            {
                "object": "embedding",
                "embedding": vec,
                "index": idx,
            }
            for idx, vec in enumerate(vectors)
        ],
        "model": request.model or "chaosengine-embed",
        "usage": {
            "prompt_tokens": prompt_tokens,
            "total_tokens": prompt_tokens,
        },
    }


class ModelNotFound(HTTPException):
    """D0163: the request named a model that is neither loaded nor one the app knows how to load."""

    def __init__(self, model: str) -> None:
        super().__init__(
            status_code=404,
            detail=f"The model '{model}' does not exist on this machine. List the served models at /v1/models.",
        )
        self.model = model

    def openai_body(self) -> dict[str, Any]:
        return {"error": {"message": self.detail, "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}


LOADED_MODEL_ALIAS = "current-model"


def _model_keys(value: Any) -> set[str]:
    """Case-folded forms a client may use for a model name (a trailing ``:latest`` tag is dropped)."""
    text = str(value or "").strip().casefold()
    if not text:
        return set()
    keys = {text}
    if text.endswith(":latest"):
        keys.add(text[: -len(":latest")])
    return keys


def names_known_model(state: ChaosEngineState, model: str | None) -> bool:
    """Whether ``model`` is served now (active or warm) or is a library or catalogue model the app can load.

    An empty name means the loaded model, as before.
    """
    wanted = _model_keys(model)
    if not wanted:
        return True
    runtime = state.runtime
    warm_models = getattr(runtime, "warm_models", None)
    resident = warm_models() if callable(warm_models) else []
    loaded = runtime.loaded_model
    if loaded is not None:
        resident = [*resident, {key: getattr(loaded, key, None) for key in ("ref", "runtimeTarget", "path", "name")}]
    for info in resident:
        for key in ("ref", "runtimeTarget", "path", "name"):
            if wanted & _model_keys(info.get(key)):
                return True
    # The one that is loading now, which a person may have picked from a folder outside the library.
    coming = (getattr(state, "_loading_state", None) or {}).get("sessionModel") or {}
    if any(wanted & _model_keys(coming.get(key)) for key in ("model", "modelRef", "modelPath")):
        return True
    raw = str(model).strip()
    if state._find_catalog_entry(raw) is not None or state._find_library_entry(None, raw) is not None:
        return True
    for entry in state._library():
        for key in ("name", "path", "repo", "canonicalRepo", "ref", "id"):
            if wanted & _model_keys(entry.get(key)):
                return True
    return False


def _reply_tool_calls(result: Any, tools: list[dict[str, Any]] | None) -> tuple[list[dict[str, Any]], str]:
    """The reply's tool calls in OpenAI form, and the text left for ``content``.

    llama-server reads calls with the model's own template and returns them structured with empty text;
    the MLX path returns them written in the text. Both were dropped here before, so a client that sent
    ``tools`` got an empty reply. Text calls are read as the app's own agent loop reads them.
    """
    if not tools:
        return [], result.text
    if getattr(result, "tool_calls", None):
        # Splash and TensorFold also append the calls' ``<tool_call>`` text form for the agent loop; a client
        # reads them from ``tool_calls``, so the text form is taken out of ``content``.
        from backend_service.agent_parse import _strip_tool_call_xml

        return list(result.tool_calls), _strip_tool_call_xml(result.text)
    names = {
        str(name) for tool in tools if isinstance(tool, dict) and (name := (tool.get("function") or {}).get("name"))
    }
    if not result.text or not names:
        return [], result.text
    from backend_service.agent_parse import _strip_tool_call_xml, read_calls

    calls, _beside = read_calls(result.text, names, result.finishReason == "length")
    if not calls:
        return [], result.text
    return calls, _strip_tool_call_xml(result.text)


# Where a tool call written in the text begins (``agent_parse`` reads them), and the end of a text that may become one.
_CALL_BEGINS = re.compile(r'<tool_call|<\|tool_call_start\|>|<function=|\{\s*"name"\s*:', re.IGNORECASE)
_MAY_BEGIN = re.compile(r'(?:<\|?[a-z_]{0,15}\|?|\{\s*(?:"[a-z]{0,4}"?\s*)?)$', re.IGNORECASE)


class _TextBesideCalls:
    """The text of a streamed reply to a request with tools. A call may be written in it (the MLX path), so it is held
    and sent once the calls are known (FU-258). ``flows``: the engine gives its calls apart from the text, so only what
    looks like the beginning of a call is held (AA-14)."""

    def __init__(self, flows: bool) -> None:
        self._flows = flows
        self._all: list[str] = []
        self._held = ""

    def feed(self, text: str) -> str:
        """What can be sent now."""
        self._all.append(text)
        if not self._flows:
            return ""
        self._held += text
        begins = _CALL_BEGINS.search(self._held) or _MAY_BEGIN.search(self._held)
        ready = self._held[:begins.start()] if begins else self._held
        self._held = self._held[len(ready):]
        return ready

    def finish(self, tool_calls: Any, finish: str, tools: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
        """The calls, and the text that is still to be sent."""
        def read(text: str) -> tuple[list[dict[str, Any]], str]:
            return _reply_tool_calls(types.SimpleNamespace(text=text, tool_calls=tool_calls, finishReason=finish), tools)

        whole = "".join(self._all)
        calls, visible = read(self._held if self._flows else whole)
        if self._flows and not calls:
            calls = read(whole)[0]  # a call that only its end gives away has been sent as text by now
        return calls, visible


def _offered_tools(
    request: OpenAIChatCompletionRequest, engine: str | None
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """The tools this request offers, and the ``tool_choice`` when it is more than the usual "auto" (AA-13).

    Only llama.cpp can be made to call a tool or not to; its older versions know no named function, so that one is
    offered alone. The other engines get the same tools without the wish, and none for "none"."""
    tools, choice = request.tools, request.tool_choice
    if not tools or choice in (None, "auto", {"type": "auto"}):
        return tools, None
    function = choice.get("function") if isinstance(choice, dict) else None
    if isinstance(function, dict) and function.get("name"):
        name = str(function["name"])
        tools = [tool for tool in tools if (tool.get("function") or {}).get("name") == name]
        if not tools:
            raise HTTPException(status_code=400, detail=f"`tool_choice` names {name[:60]!r}, which is not one of the `tools`.")
        choice = "required"
    elif choice not in ("none", "required"):
        raise HTTPException(status_code=400, detail=(
            '`tool_choice` must be "auto", "none", "required" or {"type": "function", "function": {"name": "..."}}.'))
    if engine == "llama.cpp":
        return tools, choice
    return (None if choice == "none" else tools), None


def _reply_schema(request: OpenAIChatCompletionRequest, tools: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """The JSON schema of ``response_format``. JSON mode (``json_object``) is a schema that takes any object, as on the
    native API; beside tools it stays the hint it was, for a schema would keep the model from calling them."""
    wanted = request.response_format or {}
    if wanted.get("type") == "json_object":
        return None if tools else {"type": "object"}
    schema = (wanted.get("json_schema") or {}) if wanted.get("type") == "json_schema" else {}
    return schema["schema"] if isinstance(schema.get("schema"), dict) else None


def _picture(part: dict[str, Any]) -> str:
    """The base64 data of an ``image_url`` part. Only a picture inside the request is used: this server never fetches an
    address a request names."""
    value = part.get("image_url")
    url = value.get("url") if isinstance(value, dict) else value
    head, _, data = url.partition(";base64,") if isinstance(url, str) else ("", "", "")
    try:
        if head.startswith("data:") and base64.b64decode(data):
            return data
    except ValueError:
        pass
    raise HTTPException(status_code=400, detail=(
        "A picture must be in the request itself, as `data:image/png;base64,...` in `image_url.url`. This server does "
        "not fetch pictures from an address."))


def _refuse_unseen_pictures(answering: Any) -> None:
    """On the API a picture the model cannot see is an error: there is no note in the reply to say it was left out."""
    if getattr(answering, "visionEnabled", True):
        return
    raise HTTPException(status_code=400, detail=(
        VISION_OFF_DETAIL if getattr(answering, "visionAvailable", False) is True else
        f"{answering.name} cannot read images. Send the messages without pictures, or load a model that reads them."))


# A request that needs a model takes its turn (AA-17). To the runtime the newest load wins, which is right for a person
# who picks another model; two programs that ask at the same moment ended each other's loads.
_AUTOMATIC_LOAD = threading.Lock()


def _go_on() -> None:
    """Give up when the client has gone (AA-11): neither a load nor an answer is for anybody then."""
    if stop_asked():
        raise ReplyStopped("The client left before its answer was begun.")


def _wait_for_load(state: ChaosEngineState) -> bool:
    """Wait while a model loads, whoever asked for it. True when the runtime was at it, so a load that is gone
    afterwards was stopped; one refused before that (a broken file) leaves nothing behind."""
    seen = False
    while getattr(state, "_loading_state", None) is not None:
        seen = seen or _load_begun(state)
        _go_on()
        time.sleep(0.1)
    return seen


def _load_begun(state: ChaosEngineState) -> bool:
    return getattr(state.runtime, "_latest_load_key", "") is not None


def _answers_beside_a_load(state: ChaosEngineState, model: str | None) -> bool:
    """``model`` is kept warm and is not the active one, which a load replaces: it can answer whatever loads."""
    wanted, warm_models = _model_keys(model), getattr(state.runtime, "warm_models", None)
    if not wanted or state.runtime.loaded_model is None or not callable(warm_models):
        return False
    named = [info.get("active") for info in warm_models()
             if any(wanted & _model_keys(info.get(key)) for key in ("ref", "runtimeTarget", "path", "name"))]
    return bool(named) and not any(active is not False for active in named)


def _have_a_model(state: ChaosEngineState, model: str | None) -> None:
    """Return with a model loaded: the one that is, the one that is loading now, or ``model``, loaded here. The state
    lock is not held for any of it, and Stop or an unload ends the load and those that wait for it."""
    runtime = state.runtime
    if _answers_beside_a_load(state, model):
        return
    waited = _wait_for_load(state)
    if runtime.loaded_model is not None:
        return
    _refuse_while_chat_model_away(state)
    if not model:
        raise HTTPException(status_code=409, detail="Load a model before calling /v1/chat/completions.")
    preferences = state._launch_preferences()
    wanted = LoadModelRequest(
        modelRef=model,
        modelName=model,
        canonicalRepo=state._resolve_canonical_repo(model_ref=model, path=None, canonical_repo=None),
        source="openai",
        backend="auto",
        cacheStrategy=preferences["cacheStrategy"],
        cacheBits=preferences["cacheBits"],
        fp16Layers=preferences["fp16Layers"],
        fusedAttention=preferences["fusedAttention"],
        fitModelInMemory=preferences["fitModelInMemory"],
        contextTokens=preferences["contextTokens"],
        vision=bool(preferences.get("vision", False)),
    )
    if not _AUTOMATIC_LOAD.acquire(blocking=False):
        waited = waited or _load_begun(state)
        while not _AUTOMATIC_LOAD.acquire(timeout=0.25):
            waited = waited or _load_begun(state)
            _go_on()
    try:
        while True:
            waited = _wait_for_load(state) or waited
            _go_on()
            if runtime.loaded_model is not None:
                return
            _refuse_while_chat_model_away(state)
            if waited and not _load_begun(state):  # stopped or unloaded meanwhile
                raise HTTPException(status_code=409, detail="Model load cancelled.")
            state.add_log("server", "info", f"[{model}] Auto-loading model for /v1/chat/completions...")
            try:
                state.load_model(wanted)
                return
            except RuntimeError as exc:
                # A model that is not on this machine (or fails to load) is the caller's 409, not a bare 500. A load that
                # gave way to one a person started is neither: that model answers.
                if getattr(state, "_loading_state", None) is None and runtime.loaded_model is None:
                    raise HTTPException(status_code=409, detail=str(exc)) from exc
    finally:
        _AUTOMATIC_LOAD.release()


def openai_chat_completion(
    state: ChaosEngineState, request: OpenAIChatCompletionRequest
) -> dict[str, Any] | StreamingReply:
    counted = ReplyCount(state)
    try:
        return _chat_completion(state, request, counted)
    except BaseException:  # a stream that started lowers the count itself when it ends
        counted.end()
        raise


def _chat_completion(
    state: ChaosEngineState, request: OpenAIChatCompletionRequest, counted: ReplyCount
) -> dict[str, Any] | StreamingReply:
    if not request.messages:
        raise HTTPException(status_code=400, detail="At least one message is required.")
    if _model_keys(request.model) & {LOADED_MODEL_ALIAS}:
        # The Settings integration snippets name this when no model is loaded: it means the loaded one, like no name.
        request = request.model_copy(update={"model": None})

    last_user: dict[str, Any] | None = None
    other_images: list[str] = []  # in a tool result, say: these go with the last user message
    history: list[dict[str, Any]] = []
    instructions: list[str] = []  # every system and developer message, in order (AA-07)
    for message in request.messages:
        images: list[str] = []
        if isinstance(message.content, list):
            text_parts = []
            for part in message.content:
                if isinstance(part, dict):
                    if part.get("type") == "text":
                        text_parts.append(str(part.get("text", "")))
                    elif part.get("type") == "image_url":
                        images.append(_picture(part))
            content = " ".join(text_parts) if text_parts else ""
        else:
            content = str(message.content) if message.content is not None else ""

        if message.role != "user":
            other_images.extend(images)
        if message.role in ("system", "developer"):
            instructions.append(content)
        elif message.role == "user":
            last_user = {"role": "user", "text": content, **({"images": images} if images else {})}
            history.append(last_user)
        elif message.role == "assistant":
            if message.tool_calls:
                history.append({"role": "assistant", "text": content, "tool_calls": message.tool_calls})
            else:
                history.append({"role": "assistant", "text": content})
        elif message.role == "tool":
            history.append({"role": "tool", "text": content, "tool_call_id": message.tool_call_id})
        else:
            raise HTTPException(status_code=400, detail=(
                f"The message role {message.role[:40]!r} is not known. Use system, developer, user, assistant or tool."))

    system_prompt = "\n\n".join(filter(None, instructions)) if instructions else None
    if last_user is None:
        raise HTTPException(status_code=400, detail="A user message is required.")

    # The turn to answer is the last one. A conversation that ends with a tool result keeps every turn as history
    # and sends an empty prompt, which the engines turn into no extra user turn (B1337). So does one that ends with a
    # picture and no words: with an empty prompt the engines put pictures on the user turn before.
    has_pictures = bool(other_images) or any(turn.get("images") for turn in history)
    prompt = ""
    only_picture = bool(last_user.get("images")) and not last_user["text"] and any(
        turn["role"] == "user" and turn is not last_user for turn in history)
    # The pictures of the last user message go beside the prompt; those of earlier ones stay in their turn (AA-06).
    last_user_images = [*(() if only_picture else last_user.pop("images", ())), *other_images]
    if history[-1] is last_user and not only_picture:
        prompt, history = last_user["text"], history[:-1]

    msg_count = len(request.messages)

    # Counted before the model loads, so that no render unloads it in between; the state lock is not held for the load.
    counted.begin()
    if not names_known_model(state, request.model):
        raise ModelNotFound(str(request.model).strip())
    _have_a_model(state, request.model)
    _go_on()
    try:
        target_engine, target_info = state.runtime.get_engine_for_request(request.model)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if has_pictures:
        _refuse_unseen_pictures(target_info)

    model_ref = target_info.ref
    model_tag = target_info.name
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    state.add_log(
        "server", "info",
        f"[{model_tag}] Running chat completion on conversation with {msg_count} messages.",
    )

    # Phase 2.13: build a sampler dict from OpenAI-shaped fields. The
    # runtime accepts the same llama-server key names so we map field
    # → key here once and pass the dict to both stream + non-stream
    # paths. None values drop out so they don't override server
    # defaults.
    oai_samplers: dict[str, Any] = {}
    if request.top_p is not None:
        oai_samplers["top_p"] = request.top_p
    if request.top_k is not None:
        oai_samplers["top_k"] = request.top_k
    if request.frequency_penalty is not None:
        oai_samplers["frequency_penalty"] = request.frequency_penalty
    if request.presence_penalty is not None:
        oai_samplers["presence_penalty"] = request.presence_penalty
    if request.seed is not None:
        oai_samplers["seed"] = request.seed
    if request.stop is not None:
        oai_samplers["stop"] = request.stop if isinstance(request.stop, list) else [request.stop]
    # Parity with the native chat route's sampler set: min_p, repeat_penalty,
    # and mirostat were silently dropped on the /v1 path. llama-server takes
    # these key names natively; the MLX worker consumes min_p + repeat_penalty.
    if request.min_p is not None:
        oai_samplers["min_p"] = request.min_p
    if request.repeat_penalty is not None:
        oai_samplers["repeat_penalty"] = request.repeat_penalty
    if request.mirostat is not None:
        oai_samplers["mirostat"] = request.mirostat
    if request.mirostat_tau is not None:
        oai_samplers["mirostat_tau"] = request.mirostat_tau
    if request.mirostat_eta is not None:
        oai_samplers["mirostat_eta"] = request.mirostat_eta

    engine_name = getattr(target_info, "engine", None)
    tools, tool_choice = _offered_tools(request, engine_name)
    schema = _reply_schema(request, None if tool_choice == "none" else tools)
    if schema and tools and engine_name == "llama.cpp":
        if tool_choice != "none":
            raise HTTPException(status_code=400, detail=(
                "llama.cpp cannot offer tools together with a JSON schema. Send either `tools` or a `response_format` "
                "with a schema."))
        tools = tool_choice = None
    asked: dict[str, Any] = {
        "prompt": prompt,
        "history": history,
        "system_prompt": system_prompt,
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "images": last_user_images or None,
        "tools": tools,
        "engine": target_engine,
        "samplers": oai_samplers or None,
        "json_schema": schema,
        **({"tool_choice": tool_choice} if tool_choice else {}),
    }
    if tool_choice == "none":
        tools = None  # what the reply says is text, whatever it looks like

    if request.stream:
        gone = threading.Event()  # the client closed the stream: stop writing for it

        def _stream_chunks():
            stream_start = time.perf_counter()
            with state._lock:
                state.add_log("server", "info", f"[{model_tag}] Streaming response...")
            token_count = 0
            prompt_tokens = 0
            beside = _TextBesideCalls(flows=engine_name == "llama.cpp")

            def _sse_delta(delta: dict[str, Any]) -> str:
                return "data: " + json.dumps({
                    "id": completion_id, "object": "chat.completion.chunk", "created": created, "model": model_ref,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }) + "\n\n"

            try:
                first = True
                for chunk in state.runtime.stream_generate(**asked):
                    if gone.is_set():
                        break
                    if chunk.reasoning:
                        yield _sse_delta({"reasoning_content": chunk.reasoning})
                    text = chunk.text
                    if text:
                        token_count += 1
                        if tools:
                            text = beside.feed(text)
                    if text:
                        delta = {"content": text}
                        if first:
                            delta["role"] = "assistant"
                            first = False
                        sse_chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_ref,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(sse_chunk)}\n\n"
                    if chunk.done:
                        if hasattr(chunk, "prompt_tokens") and chunk.prompt_tokens:
                            prompt_tokens = chunk.prompt_tokens
                        if hasattr(chunk, "completion_tokens") and chunk.completion_tokens:
                            token_count = chunk.completion_tokens
                        finish = chunk.finish_reason or "stop"
                        if tools:
                            calls, visible = beside.finish(chunk.tool_calls, finish, tools)
                            if visible:
                                yield _sse_delta({**({"role": "assistant"} if first else {}), "content": visible})
                            if calls:
                                yield _sse_delta({"tool_calls": [{"index": i, **call} for i, call in enumerate(calls)]})
                                finish = "tool_calls"
                        done_chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_ref,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": finish,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(done_chunk)}\n\n"
                        if isinstance(request.stream_options, dict) and request.stream_options.get("include_usage"):
                            yield "data: " + json.dumps({
                                "id": completion_id, "object": "chat.completion.chunk", "created": created,
                                "model": model_ref, "choices": [],
                                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": token_count,
                                          "total_tokens": prompt_tokens + token_count},
                            }) + "\n\n"
                yield "data: [DONE]\n\n"
            except Exception as exc:  # not only RuntimeError: an engine can also lose its connection
                if not gone.is_set():
                    failure = reply_failure(state, exc)
                    with state._lock:
                        state.add_log("server", "error", f"[{model_tag}] Streaming failed: {failure.text}")
                    # OpenAI's own shape; no [DONE] after it, so no client takes the reply for a finished one (BC-16).
                    bad_request = isinstance(exc, RequestNotUsable)
                    error = {"message": failure.text, "type": "invalid_request_error" if bad_request else "server_error",
                             "param": None, "code": None}
                    yield f"data: {json.dumps({'error': error})}\n\n"
            finally:
                elapsed = round(time.perf_counter() - stream_start, 2)
                tok_s = round(token_count / elapsed, 1) if elapsed > 0 else 0
                with state._lock:
                    counted.end()
                    state.requests_served += 1
                    state.add_log(
                        "server", "info",
                        f"[{model_tag}] Finished streaming response -- {token_count} tokens in {elapsed}s "
                        f"({tok_s} tok/s{f', {prompt_tokens} prompt tokens' if prompt_tokens else ''}).",
                    )

        return StreamingReply(
            on_own_thread(_stream_chunks(), name=f"api-reply-{completion_id}", gone=gone, stopped=gone.is_set,
                          still_working=STILL_WORKING_SECONDS),
            gone=gone,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    with state._lock:
        state.add_log("server", "info", f"[{model_tag}] Generating response...")
    gen_start = time.perf_counter()
    try:
        result = state.runtime.generate(**asked)
    except ReplyStopped:
        state.add_log("server", "info", f"[{model_tag}] The client left, so its response was stopped.")
        raise
    except Exception as exc:  # not only RuntimeError: an engine can also lose its connection
        failure = reply_failure(state, exc)
        with state._lock:
            state.add_log("server", "error", f"[{model_tag}] Generation failed: {failure.text}")
        raise HTTPException(status_code=400 if isinstance(exc, RequestNotUsable) else 500,
                            detail=failure.text) from exc

    gen_elapsed = round(time.perf_counter() - gen_start, 2)
    finish_reason = result.finishReason
    calls, visible = _reply_tool_calls(result, tools)
    message: dict[str, Any] = {"role": "assistant", "content": split_at_unopened_close(visible)[1]}
    if calls:
        message = {"role": "assistant", "content": visible or None, "tool_calls": calls}
        finish_reason = "tool_calls"
    with state._lock:
        counted.end()
        state.requests_served += 1
        state.add_log(
            "server", "info",
            f"[{model_tag}] Finished response -- {result.completionTokens} tokens in {gen_elapsed}s "
            f"({result.tokS} tok/s, {result.promptTokens} prompt tokens).",
        )

        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model_ref,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": message,
                }
            ],
            "usage": {
                "prompt_tokens": result.promptTokens,
                "completion_tokens": result.completionTokens,
                "total_tokens": result.totalTokens,
            },
        }
