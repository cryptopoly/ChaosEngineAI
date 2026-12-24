"""Native model-server API shim (#3).

A large slice of the local-AI tool ecosystem (web chat UIs, editor
extensions, automation tools, note-taking plugins, …) can connect to a
model server that speaks a *native* HTTP shape (``/api/chat``,
``/api/generate``, ``/api/tags``), not OpenAI's ``/v1``. This module
serves those native endpoints on the same backend so those tools work
against ChaosEngineAI with zero code on their side — point the app's
model server host at our base URL.

Implementation strategy: translate each native request into the existing
``OpenAIChatCompletionRequest`` / ``OpenAIEmbeddingsRequest`` and reuse
``state.openai_chat_completion`` / ``state.openai_embeddings`` so all of
the auto-load, engine-resolution, sampler, tool, and JSON-schema logic is
inherited unchanged. The only native-API-specific work is wire-format
translation:

* OpenAI streams **SSE** (``data: {json}\\n\\n`` … ``data: [DONE]``).
* The native API streams **NDJSON** (one JSON object per line, terminated by an
  object with ``"done": true``).

Because we *produce* the SSE in ``state/openai_compat.py``, parsing it
back is deterministic.

Auth: these routes sit under ``/api`` and inherit the same bearer-token
middleware as ``/v1`` (the Server tab's "Require API token" toggle gates
both), so no per-route auth handling is needed here.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ValidationError

from backend_service.models import (
    OpenAIChatCompletionRequest,
    OpenAIEmbeddingsRequest,
    OpenAIMessage,
)
from backend_service.routes._while_wanted import while_wanted
from backend_service.state.replies import StreamingReply

router = APIRouter()


# --------------------------------------------------------------------------
# Request bodies (only the fields we consume; native-API clients send more).
# --------------------------------------------------------------------------


class OllamaChatRequest(BaseModel):
    model: str | None = None
    messages: list[dict[str, Any]] = []
    stream: bool = True  # the native API defaults to streaming
    options: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    format: Any = None  # "json" or a JSON-schema object
    keep_alive: Any = None


class OllamaGenerateRequest(BaseModel):
    model: str | None = None
    prompt: str = ""
    system: str | None = None
    images: list[str] | None = None
    stream: bool = True
    options: dict[str, Any] | None = None
    format: Any = None
    keep_alive: Any = None


class OllamaEmbeddingsRequest(BaseModel):
    # Legacy /api/embeddings — single prompt, returns {"embedding": [...]}.
    model: str | None = None
    prompt: str = ""


class OllamaEmbedRequest(BaseModel):
    # New /api/embed — single string or list, returns {"embeddings": [[...]]}.
    model: str | None = None
    input: str | list[str] = ""


class OllamaShowRequest(BaseModel):
    model: str | None = None
    name: str | None = None


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _now_rfc3339() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_to_response_format(fmt: Any) -> dict[str, Any] | None:
    """Map the native API's ``format`` onto OpenAI's ``response_format`` envelope.

    ``"json"`` → a permissive object schema; a dict → used verbatim as the
    JSON schema. Both light up the existing constrained-decode path.
    """
    if fmt == "json":
        return {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}
    if isinstance(fmt, dict) and fmt:
        return {"type": "json_schema", "json_schema": {"schema": fmt}}
    return None


def _openai_messages(messages: list[dict[str, Any]]) -> list[OpenAIMessage]:
    """The native API's messages as OpenAI ones: ``images`` (bare base64) become picture parts, and tool calls and
    their results, which carry no ids there, get ids that pair them in order."""
    out: list[OpenAIMessage] = []
    waiting: list[tuple[str, str]] = []  # (id, name) of the calls that have no result yet
    for n, message in enumerate(messages):
        role = str(message.get("role", "user"))
        content: Any = message.get("content", "")
        fields: dict[str, Any] = {}
        if message.get("images"):
            content = [{"type": "text", "text": str(content or "")}] + [
                {"type": "image_url", "image_url": {
                    "url": image if str(image).startswith("data:") else f"data:image/png;base64,{image}"}}
                for image in message["images"]
            ]
        if role == "assistant" and message.get("tool_calls"):
            calls = []
            for k, call in enumerate(message["tool_calls"]):
                function = call.get("function") or {}
                arguments = function.get("arguments")
                calls.append({"id": str(call.get("id") or f"call_{n}_{k}"), "type": "function", "function": {
                    "name": str(function.get("name") or ""),
                    "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments or {}),
                }})
            fields["tool_calls"] = calls
            waiting = [(call["id"], call["function"]["name"]) for call in calls]
        elif role == "tool":
            name = message.get("tool_name") or message.get("name")
            answered = next((w for w in waiting if name and w[1] == name), waiting[0] if waiting else None)
            if answered is not None:
                waiting.remove(answered)
            fields["tool_call_id"] = message.get("tool_call_id") or (answered[0] if answered else None)
        out.append(OpenAIMessage(role=role, content=content, **fields))
    return out


def _native_tool_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI tool calls in the native shape: the arguments are an object, not JSON in a string."""
    out = []
    for call in calls:
        function = call.get("function") or {}
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {"raw": arguments}
        out.append({"function": {"name": function.get("name", ""), "arguments": arguments or {}}})
    return out


def _done_reason(finish_reason: str | None) -> str:
    return "stop" if finish_reason in (None, "tool_calls") else finish_reason  # it has no reason of its own for calls


def _option(options: dict[str, Any], name: str, kind: type) -> Any:
    try:
        return kind(options[name])
    except (TypeError, ValueError, OverflowError):
        raise HTTPException(
            status_code=400, detail=f"The option {name} must be a number, not {repr(options[name])[:40]}.") from None


def _build_openai_request(
    *,
    model: str | None,
    messages: list[dict[str, Any]],
    stream: bool,
    options: dict[str, Any] | None,
    tools: list[dict[str, Any]] | None,
    fmt: Any,
) -> OpenAIChatCompletionRequest:
    """Translate a native-API chat body into an OpenAIChatCompletionRequest.

    Only options that are present are forwarded; everything else falls
    through to the request model's defaults so we never override a runtime
    default with a guess.
    """
    opts = options or {}
    try:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": _openai_messages(messages),
            "stream": stream,
        }
    except (AttributeError, TypeError, ValueError):
        raise HTTPException(status_code=400, detail=(
            "The messages do not have the expected form: `images` is a list of base64 texts, and each of `tool_calls` "
            "has a `function` with `name` and `arguments`.")) from None
    if "temperature" in opts and opts["temperature"] is not None:
        kwargs["temperature"] = _option(opts, "temperature", float)
    if "num_predict" in opts and opts["num_predict"] is not None:
        # The native API's -1/-2 mean "unbounded"; the OpenAI model requires a
        # positive int, so only forward sensible positive caps.
        try:
            n = int(opts["num_predict"])
            if n > 0:
                kwargs["max_tokens"] = n
        except (TypeError, ValueError, OverflowError):
            pass
    if opts.get("top_p") is not None:
        kwargs["top_p"] = _option(opts, "top_p", float)
    if opts.get("top_k") is not None:
        kwargs["top_k"] = _option(opts, "top_k", int)
    if opts.get("seed") is not None:
        kwargs["seed"] = _option(opts, "seed", int)
    if opts.get("stop") is not None:
        kwargs["stop"] = opts["stop"]
    if tools:
        kwargs["tools"] = tools
    rf = _format_to_response_format(fmt)
    if rf is not None:
        kwargs["response_format"] = rf
    try:
        return OpenAIChatCompletionRequest(**kwargs)
    except ValidationError as exc:  # an option outside its range (AA-16)
        first = exc.errors()[0]
        raise HTTPException(status_code=400, detail=f"{first['loc'][0]}: {first['msg']}.") from None


async def _iter_sse_events(body_iterator) -> Any:
    """Yield decoded SSE payload strings from an OpenAI StreamingResponse.

    Buffers across chunks and splits on the ``\\n\\n`` event boundary so
    we're robust to whatever chunking / bytes-vs-str the underlying
    response uses. Yields the part after ``data: `` for each event.
    """
    buffer = ""
    async for raw in body_iterator:
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", errors="replace")
        buffer += raw
        while "\n\n" in buffer:
            event, buffer = buffer.split("\n\n", 1)
            for line in event.splitlines():
                line = line.strip()
                if line.startswith("data:"):
                    yield line[len("data:"):].strip()


def _ollama_stream(openai_response: StreamingReply, *, model: str, mode: str) -> StreamingReply:
    """Wrap an OpenAI SSE StreamingResponse as native-API NDJSON. Each line names the model that answers, which may be
    another than the one asked for; ``model`` is only for a reply that does not say.

    ``mode`` is ``"chat"`` (emit ``message.content`` deltas) or
    ``"generate"`` (emit ``response`` deltas).
    """

    def line(content: str, **extra: Any) -> str:
        body = {"model": model, "created_at": _now_rfc3339(), "done": False}
        if mode == "chat":
            calls = extra.pop("tool_calls", None)
            body["message"] = {"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})}
        else:
            body["response"] = content
        return json.dumps({**body, **extra}) + "\n"

    async def ndjson():
        nonlocal model
        finish_reason = "stop"
        async for payload in _iter_sse_events(openai_response.body_iterator):
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if obj.get("error"):  # no "done" line after it: the reply is not whole
                yield json.dumps({"error": str(obj["error"].get("message") or "The reply failed.")}) + "\n"
                return
            model = obj.get("model") or model
            choice = (obj.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
            if delta.get("content"):
                yield line(delta["content"])
            if delta.get("tool_calls"):
                yield line("", tool_calls=_native_tool_calls(delta["tool_calls"]))
        yield line("", done=True, done_reason=_done_reason(finish_reason), **({} if mode == "chat" else {"context": []}))

    return StreamingReply(ndjson(), gone=openai_response.gone, media_type="application/x-ndjson")


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------


@router.get("/api/version")
def ollama_version() -> dict[str, Any]:
    from backend_service.helpers.system_hardware import _resolve_app_version  # noqa: PLC0415

    return {"version": _resolve_app_version()}


@router.get("/api/tags")
def ollama_tags(request: Request) -> dict[str, Any]:
    """List available models in the native ``/api/tags`` shape."""
    state = request.app.state.chaosengine
    models = state.openai_models().get("data", [])
    now = _now_rfc3339()
    return {
        "models": [
            {
                "name": m["id"],
                "model": m["id"],
                "modified_at": now,
                "size": 0,
                "digest": "",
                "details": {
                    "family": "",
                    "parameter_size": "",
                    "quantization_level": "",
                },
            }
            for m in models
        ]
    }


@router.post("/api/show")
def ollama_show(request: Request, body: OllamaShowRequest) -> dict[str, Any]:
    """Minimal ``/api/show`` — enough fields for clients that probe before chatting."""
    name = body.model or body.name or ""
    return {
        "license": "",
        "modelfile": "",
        "parameters": "",
        "template": "",
        "details": {"family": "", "parameter_size": "", "quantization_level": ""},
        "model_info": {},
        "modified_at": _now_rfc3339(),
        "model": name,
    }


@router.post("/api/chat")
async def ollama_chat(request: Request, body: OllamaChatRequest):
    return await while_wanted(request, lambda: _chat(request.app.state.chaosengine, body))


def _chat(state: Any, body: OllamaChatRequest) -> dict[str, Any] | StreamingReply:
    oai_req = _build_openai_request(
        model=body.model,
        messages=body.messages,
        stream=body.stream,
        options=body.options,
        tools=body.tools,
        fmt=body.format,
    )
    result = state.openai_chat_completion(oai_req)
    model_label = body.model or "chaosengine"
    if isinstance(result, StreamingReply):
        return _ollama_stream(result, model=model_label, mode="chat")
    # Non-streaming dict → single native chat object.
    choice = (result.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = result.get("usage") or {}
    return {
        "model": result.get("model", model_label),
        "created_at": _now_rfc3339(),
        "message": {
            "role": "assistant",
            "content": msg.get("content") or "",
            **({"tool_calls": _native_tool_calls(msg["tool_calls"])} if msg.get("tool_calls") else {}),
        },
        "done": True,
        "done_reason": _done_reason(choice.get("finish_reason")),
        "prompt_eval_count": usage.get("prompt_tokens", 0),
        "eval_count": usage.get("completion_tokens", 0),
    }


@router.post("/api/generate")
async def ollama_generate(request: Request, body: OllamaGenerateRequest):
    return await while_wanted(request, lambda: _generate(request.app.state.chaosengine, body))


def _generate(state: Any, body: OllamaGenerateRequest) -> dict[str, Any] | StreamingReply:
    messages: list[dict[str, Any]] = []
    if body.system:
        messages.append({"role": "system", "content": body.system})
    messages.append({"role": "user", "content": body.prompt, "images": body.images})
    oai_req = _build_openai_request(
        model=body.model,
        messages=messages,
        stream=body.stream,
        options=body.options,
        tools=None,
        fmt=body.format,
    )
    result = state.openai_chat_completion(oai_req)
    model_label = body.model or "chaosengine"
    if isinstance(result, StreamingReply):
        return _ollama_stream(result, model=model_label, mode="generate")
    choice = (result.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = result.get("usage") or {}
    return {
        "model": result.get("model", model_label),
        "created_at": _now_rfc3339(),
        "response": msg.get("content", ""),
        "done": True,
        "done_reason": choice.get("finish_reason", "stop"),
        "context": [],
        "prompt_eval_count": usage.get("prompt_tokens", 0),
        "eval_count": usage.get("completion_tokens", 0),
    }


@router.post("/api/embeddings")
def ollama_embeddings(request: Request, body: OllamaEmbeddingsRequest) -> dict[str, Any]:
    """Legacy single-prompt embeddings → ``{"embedding": [...]}``."""
    state = request.app.state.chaosengine
    result = state.openai_embeddings(OpenAIEmbeddingsRequest(model=body.model, input=body.prompt))
    data = result.get("data") or []
    if not data:
        raise HTTPException(status_code=500, detail="embedding produced no vector")
    return {"embedding": data[0]["embedding"]}


@router.post("/api/embed")
def ollama_embed(request: Request, body: OllamaEmbedRequest) -> dict[str, Any]:
    """New batch embeddings → ``{"model", "embeddings": [[...], ...]}``."""
    state = request.app.state.chaosengine
    result = state.openai_embeddings(OpenAIEmbeddingsRequest(model=body.model, input=body.input))
    data = result.get("data") or []
    return {
        "model": body.model or "chaosengine-embed",
        "embeddings": [row["embedding"] for row in data],
    }
