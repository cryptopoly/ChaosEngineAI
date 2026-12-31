"""What the two vLLM server engines share: ``vllm_wsl_engine`` (Windows) and ``vllm_venv_engine`` (Linux).

Both start vLLM's OpenAI server from ``~/.chaosengine/vllm-venv`` and proxy ``/v1/chat/completions``. This module
holds the process handle, the readiness poll, the chat request and its stream parsing, the share of the card a
load may reserve, and the DFlash ``--speculative-config``. How the server is started, its request headers and the
form of its messages are each engine's own (``_request_headers``, ``_chat_messages``).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from backend_service.helpers.stop_on_cancel import stop_process
from backend_service.inference._constants import (
    DEFAULT_LLAMA_TIMEOUT_SECONDS,
    STREAM_READ_TIMEOUT_SECONDS,
    non_stream_timeout_seconds,
)
from backend_service.inference._ended_engine import EngineLost
from backend_service.inference._server_reply import CONNECTION_ERRORS, ReplyStream, connection_failure
from backend_service.inference._server_start import ended_while_starting
from backend_service.inference._utils import (
    _http_json,
    _normalize_message_content,
    _read_log_with_root_cause,
    _read_text_tail,
)
from backend_service.inference.base import (
    BackendCapabilities,
    BaseInferenceEngine,
    GenerationResult,
    LoadedModelInfo,
    StreamChunk,
)
from backend_service.reasoning_split import ThinkingTokenFilter, strip_thinking_tokens

# ---------------------------------------------------------------------------
# GPU memory share
#
# vLLM reserves ``--gpu-memory-utilization`` x total VRAM up front (weights plus the KV-cache pool) and defaults
# to 0.92, so a 1.1 GiB model took 23.6 of 24 GB and left nothing for the desktop or a second model. The share is
# sized to the model instead: its weights x 1.3 plus 4 GiB for the KV cache and activations (at least 6 GiB),
# never above the cap, and never more than what is free beside other apps. ``CHAOSENGINE_VLLM_GPU_SHARE`` (0 to 1)
# overrides the lot.
# ---------------------------------------------------------------------------

_KV_HEADROOM_BYTES = 4 * 1024**3
_MIN_BUDGET_BYTES = 6 * 1024**3
_FREE_MARGIN_BYTES = 1536 * 1024 * 1024
_WEIGHT_FILE_SUFFIXES = (".safetensors", ".bin", ".pt", ".gguf")
# Samplers vLLM takes under the name the app uses.
_PASSTHROUGH_SAMPLERS = ("top_p", "top_k", "min_p", "seed", "frequency_penalty", "presence_penalty")


def gpu_free_total_bytes() -> tuple[int, int] | None:
    """Free and total memory of GPU 0 from the driver's ``nvidia-smi`` (``None`` when unreadable)."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if result.returncode != 0:
            return None
        free_mib, total_mib = (int(part.strip()) for part in result.stdout.splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return free_mib * 1024**2, total_mib * 1024**2


def local_weight_bytes(path: str | None) -> int:
    """Bytes of weight files in a local model folder; 0 for a repo id or a folder that is not there."""
    if not path:
        return 0
    try:
        folder = Path(path).expanduser()
        if not folder.is_dir():
            return 0
        return sum(
            entry.stat().st_size
            for entry in folder.iterdir()
            if entry.is_file() and entry.suffix.lower() in _WEIGHT_FILE_SUFFIXES
        )
    except OSError:
        return 0


def reserved_bytes(weight_bytes: int, kv_bytes: int = 0) -> int:
    """The pool vLLM reserves for a model of ``weight_bytes`` before the cap and the free memory trim it: weights x 1.3
    plus the KV allowance, at least 6 GiB. The chat memory estimate counts it for a vLLM row (B1414)."""
    return max(int(weight_bytes * 1.3) + max(_KV_HEADROOM_BYTES, kv_bytes), _MIN_BUDGET_BYTES)


def memory_share(
    read_sizes: Callable[[], tuple[int, int] | None],
    weight_bytes: int,
    *,
    cap: float,
    kv_bytes: int = 0,
) -> float:
    """The ``--gpu-memory-utilization`` for one load (see the note above); ``kv_bytes`` raises the KV allowance."""
    override = os.environ.get("CHAOSENGINE_VLLM_GPU_SHARE", "").strip()
    if override:
        try:
            value = float(override)
        except ValueError:
            value = 0.0
        if 0.0 < value <= 1.0:
            return value
    sizes = read_sizes()
    if sizes is None:
        return cap
    free, total = sizes
    if total <= 0:
        return cap
    share = cap
    if weight_bytes > 0:
        share = min(share, reserved_bytes(weight_bytes, kv_bytes) / total)
    # vLLM refuses to start when its share is more than the free memory.
    share = min(share, (free - _FREE_MARGIN_BYTES) / total)
    return round(max(share, 0.05), 3)


def dflash_speculative_config(
    *,
    vllm_version: str | None,
    canonical_repo: str | None,
    path: str | None,
    model_ref: str,
    where: str = "",
) -> tuple[dict[str, Any] | None, str]:
    """vLLM ``--speculative-config`` for a DFlash drafter, as the in-process lane builds it, plus a note.

    Needs vLLM >= ``VLLM_DFLASH_MIN_VERSION`` in the environment that serves it and a drafter registered for the
    target. ``where`` names that environment in the note (`` in WSL``).
    """
    from dflash import VLLM_DFLASH_MIN_VERSION, _version_tuple, get_draft_model

    parsed = _version_tuple(vllm_version or "")
    if parsed is None or parsed < VLLM_DFLASH_MIN_VERSION:
        need = ".".join(str(part) for part in VLLM_DFLASH_MIN_VERSION)
        return None, f"DFlash needs vLLM {need} or newer{where} (found {vllm_version or 'unknown'})."
    from backend_service.model_resolution import resolve_dflash_target_ref
    from backend_service.vllm_engine import _dflash_num_speculative_tokens

    target = resolve_dflash_target_ref(canonical_repo=canonical_repo, path=path, model_ref=model_ref) or model_ref
    draft_model = get_draft_model(target, allow_dflash2=True)
    if not draft_model:
        return None, f"DFlash unavailable for '{target}': no compatible draft model is registered."
    # No ``--trust-remote-code`` for the drafter (FU-532). vLLM (0.35, 0.36) builds the draft's ModelConfig with the
    # target's ``trust_remote_code`` (v1/worker/gpu/spec_decode/speculator_config.py), and runs the DFlash
    # drafters natively: ``DFlashDraftModel`` and ``DFlash2DraftModel`` are in its own registry
    # (model_executor/models/registry.py, _SPECULATIVE_DECODING_MODELS), whose class is used before any
    # ``auto_map``; their ``model_type`` is ``qwen3``, which Transformers reads without remote code. So the
    # ``auto_map`` some z-lab drafters carry (``dflash.DFlashDraftModel``) is never needed or run.
    config: dict[str, Any] = {"method": "dflash", "model": draft_model}
    draft_tokens = _dflash_num_speculative_tokens(draft_model)
    if draft_tokens:
        config["num_speculative_tokens"] = draft_tokens
    return config, f"DFlash speculative decoding active (draft: {draft_model})."


class VllmServerEngine(BaseInferenceEngine):
    """A vLLM OpenAI server we started, proxied over HTTP on 127.0.0.1. Subclasses provide ``load_model``."""

    uses_dedicated_vram = True
    # How the server is named in messages, and how long a start may take.
    server_label = "vLLM"
    load_timeout_seconds = DEFAULT_LLAMA_TIMEOUT_SECONDS

    def __init__(self, capabilities: BackendCapabilities) -> None:
        self.capabilities = capabilities
        self.loaded_model: LoadedModelInfo | None = None
        self.process: subprocess.Popen[str] | None = None
        self.port: int | None = None
        self.log_path: Path | None = None
        self.log_handle: Any = None

    # ------------------------------------------------------------------
    # What an engine may change
    # ------------------------------------------------------------------

    def _request_headers(self) -> dict[str, str]:
        """Headers every request carries (an API key)."""
        return {}

    def _request_json(
        self, path: str, *, payload: dict[str, Any] | None = None, timeout: float,
    ) -> dict[str, Any]:
        return _http_json(self._server_url(path), payload=payload, timeout=timeout, headers=self._request_headers())

    def _while_starting(self) -> None:
        """Called once per readiness poll (progress, bookkeeping)."""

    def _chat_messages(
        self, prompt: str, history: list[dict[str, Any]], system_prompt: str | None,
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        for message in history:
            role = message.get("role")
            if role not in {"system", "user", "assistant", "tool"}:
                continue
            messages.append({
                "role": role,
                "content": _normalize_message_content(message.get("text", "")),
            })
        if prompt or not (history and history[-1].get("role") == "tool"):
            messages.append({"role": "user", "content": prompt})
        return messages

    def _chat_payload(
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
        stream: bool,
        tools: list[dict[str, Any]] | None,
        thinking_mode: str | None,
        samplers: dict[str, Any] | None,
        json_schema: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """The request body."""
        assert self.loaded_model is not None
        payload: dict[str, Any] = {
            "model": self.loaded_model.ref,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
            # The template still shows the model its tools and the agent loop reads the call from the text; the
            # default ("auto") is refused unless the server was started with a parser for this one family.
            payload["tool_choice"] = "none"
        if stream:
            # Without it the stream carries no token counts and the reply shows 0 tok/s (B1456).
            payload["stream_options"] = {"include_usage": True}
        samplers = samplers or {}
        for key in _PASSTHROUGH_SAMPLERS:
            if samplers.get(key) is not None:
                payload[key] = samplers[key]
        if samplers.get("repeat_penalty") is not None:
            payload["repetition_penalty"] = samplers["repeat_penalty"]
        if thinking_mode is not None:
            # Unknown template variables are ignored by the template.
            payload["chat_template_kwargs"] = {"enable_thinking": thinking_mode != "off"}
        if json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": json_schema},
            }
        return payload

    def _open_chat(self, payload: dict[str, Any]) -> Any:
        """POST a chat request and return the open response (its events are read line by line)."""
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream", **self._request_headers()}
        request = urllib.request.Request(
            self._server_url("/v1/chat/completions"),
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        # Each socket read may wait this long: the first token only comes once the whole prompt is read.
        return urllib.request.urlopen(request, timeout=STREAM_READ_TIMEOUT_SECONDS)

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        # The whole reply comes at once, so the wait grows with its length.
        timeout = non_stream_timeout_seconds(payload.get("max_tokens"))
        return self._request_json("/v1/chat/completions", payload=payload, timeout=timeout)

    # ------------------------------------------------------------------
    # Process
    # ------------------------------------------------------------------

    def _server_url(self, path: str) -> str:
        if self.port is None:
            raise RuntimeError(f"The {self.server_label} server is not running.")
        return f"http://127.0.0.1:{self.port}{path}"

    def _cleanup_process(self) -> None:
        # Tearing down a big model's CUDA tensors can take a few seconds.
        stop_process(self.process, wait_s=10)
        self.process = None
        self.port = None
        if self.log_handle is not None:
            try:
                self.log_handle.close()
            except OSError:
                pass
        self.log_handle = None

    def process_pid(self) -> int | None:
        if self.process is None or self.process.poll() is not None:
            return None
        return int(self.process.pid)

    def _wait_for_server(self) -> None:
        """Poll ``/v1/models`` until vLLM accepts requests, or the subprocess dies.

        vLLM's startup is slow (~30-90 s for a 7B model on cold cache,
        ~10-30 s for tiny models) because it builds CUDA-graph caches
        + warms KV blocks. We give it ``load_timeout_seconds`` and
        surface the captured log if it dies before becoming ready.

        Probes ``/v1/models`` rather than ``/health`` — vLLM's
        ``/health`` returns 200 with an empty body, which trips
        ``_http_json``'s ``json.loads`` (caught live during the FU-056
        Phase 8 follow-up test). ``/v1/models`` returns the loaded
        model list as JSON so the JSON parse succeeds.
        """
        deadline = time.time() + self.load_timeout_seconds
        last_error = f"{self.server_label} did not become ready."
        while time.time() < deadline:
            if ended_while_starting(self):
                logs = _read_log_with_root_cause(self.log_path)
                raise RuntimeError(logs or f"{self.server_label} exited during startup.")
            try:
                self._request_json("/v1/models", timeout=2.0)
                return
            except Exception as exc:  # noqa: BLE001 — best-effort poll
                last_error = str(exc)
            self._while_starting()
            time.sleep(1.0)
        logs = _read_log_with_root_cause(self.log_path)
        raise RuntimeError(logs if logs else last_error)

    def unload_model(self) -> None:
        self._cleanup_process()
        self.loaded_model = None

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    def _require_server(self) -> None:
        if self.loaded_model is None:
            raise RuntimeError("No model is loaded.")
        if self.process is None or self.process.poll() is not None:
            raise EngineLost(f"{self.server_label} is not running. Load the model again.", _read_text_tail(self.log_path))

    def generate(
        self,
        *,
        prompt: str,
        history: list[dict[str, Any]],
        system_prompt: str | None,
        max_tokens: int,
        temperature: float,
        images: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        thinking_mode: str | None = None,
        samplers: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> GenerationResult:
        self._require_server()
        assert self.loaded_model is not None
        messages = self._chat_messages(prompt, history, system_prompt)
        started_at = time.perf_counter()
        payload = self._chat_payload(
            messages=messages, max_tokens=max_tokens, temperature=temperature, stream=False, tools=tools,
            thinking_mode=thinking_mode, samplers=samplers, json_schema=json_schema,
        )
        try:
            response = self._post_chat(payload)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(detail or str(exc)) from exc
        except CONNECTION_ERRORS as exc:
            raise connection_failure(exc, self.server_label, streaming=False) from exc

        elapsed = max(time.perf_counter() - started_at, 1e-6)
        choice = (response.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = response.get("usage") or {}
        completion_tokens = int(usage.get("completion_tokens") or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        # vLLM's server leaves ``<think>...</think>`` inside ``content`` unless a reasoning parser is
        # configured; drop it from the reply the way the llama.cpp lane does.
        text = strip_thinking_tokens(str(message.get("content") or ""))

        return GenerationResult(
            text=text,
            finishReason=str(choice.get("finish_reason") or "stop"),
            promptTokens=prompt_tokens,
            completionTokens=completion_tokens,
            totalTokens=int(usage.get("total_tokens") or (prompt_tokens + completion_tokens)),
            tokS=round(completion_tokens / elapsed, 1) if completion_tokens else 0.0,
            responseSeconds=round(elapsed, 2),
            runtimeNote=self.loaded_model.runtimeNote,
        )

    def stream_generate(
        self,
        *,
        prompt: str,
        history: list[dict[str, Any]],
        system_prompt: str | None,
        max_tokens: int,
        temperature: float,
        images: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        thinking_mode: str | None = None,
        samplers: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]:
        self._require_server()
        messages = self._chat_messages(prompt, history, system_prompt)
        payload = self._chat_payload(
            messages=messages, max_tokens=max_tokens, temperature=temperature, stream=True, tools=tools,
            thinking_mode=thinking_mode, samplers=samplers, json_schema=json_schema,
        )
        try:
            resp = self._open_chat(payload)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(detail or str(exc)) from exc
        except CONNECTION_ERRORS as exc:
            raise connection_failure(exc, self.server_label, streaming=True) from exc

        finish_reason = "stop"
        prompt_tokens = 0
        completion_tokens = 0
        started_at = time.perf_counter()
        # Split ``<think>`` blocks into the reasoning channel, as the llama.cpp lane does.
        think_filter = ThinkingTokenFilter(detect_raw_reasoning=(thinking_mode or "off") != "off")

        stream = ReplyStream(resp, self.server_label)

        with resp:
            for chunk in stream:
                # With ``stream_options.include_usage`` the counts come last, in a chunk without choices.
                usage = chunk.get("usage") or {}
                if usage:
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta") or {}
                # A server started with a reasoning parser sends the block as its own field.
                server_reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if server_reasoning:
                    yield StreamChunk(reasoning=str(server_reasoning))
                text_delta = delta.get("content")
                if text_delta:
                    split = think_filter.feed(str(text_delta))
                    if split.reasoning:
                        yield StreamChunk(reasoning=split.reasoning)
                    if split.reasoning_done:
                        yield StreamChunk(reasoning_done=True)
                    if split.text:
                        yield StreamChunk(text=split.text)
                # vLLM emits ``finish_reason`` on the last delta only.
                fr = choice.get("finish_reason")
                if fr:
                    finish_reason = str(fr)

        flushed = think_filter.flush()
        if flushed.reasoning:
            yield StreamChunk(reasoning=flushed.reasoning)
        if flushed.reasoning_done:
            yield StreamChunk(reasoning_done=True)
        if flushed.text:
            yield StreamChunk(text=flushed.text)
        stream.check()

        elapsed = max(time.perf_counter() - started_at, 1e-6)
        yield StreamChunk(
            done=True,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            tok_s=round(completion_tokens / elapsed, 1) if completion_tokens else 0.0,
            runtime_note=self.loaded_model.runtimeNote if self.loaded_model else None,
        )
