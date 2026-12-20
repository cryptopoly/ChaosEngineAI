"""MTPLX inference engine.

Spawns the MTPLX server (``mtplx quickstart --model <path> --port N
--mtp --depth N --yes``) from its isolated venv at
``~/.chaosengine/mtplx-venv/`` as a subprocess, then proxies
``/v1/chat/completions`` through it — the same pattern used by
``LlamaCppEngine`` for llama-server. A pack made for MTPLX is started without
``--depth``, so its own measured draft length applies.

We use ``quickstart`` not ``start`` because the latter walks the user
through an interactive onboarding flow and, on first run, pops MTPLX's
own web UI in a browser tab. ``quickstart`` is the server-only entry
point: pure HTTP, no UI, no prompts.

MTPLX provides native in-model MTP speculative decoding for Apple Silicon;
its forked mlx lives in the isolated venv so it never conflicts with the main
``.venv``'s upstream mlx.

Fallback contract: ``load_model`` raises ``RuntimeError`` on any startup
failure.  The ``RuntimeController`` catches that and falls back to the
standard ``MlxEngine``, except for packs only MTPLX reads (``is_mtplx_only``).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from backend_service.inference._constants import (
    DEFAULT_LLAMA_TIMEOUT_SECONDS,
    STREAM_READ_TIMEOUT_SECONDS,
    WORKSPACE_ROOT,
    non_stream_timeout_seconds,
)
from backend_service.inference._utils import (
    _append_runtime_note,
    _find_open_port,
    _http_json,
    _isolated_child_env,
    _normalize_message_content,
    _now_label,
    _read_text_tail,
)
from backend_service.inference.base import (
    BackendCapabilities,
    BaseInferenceEngine,
    GenerationResult,
    LoadedModelInfo,
    RepeatedLineGuard,
    StreamChunk,
)
from backend_service.reasoning_split import (
    ThinkingTokenFilter,
    strip_thinking_tokens as _strip_thinking_tokens,
)

_MTPLX_VENV = Path.home() / ".chaosengine" / "mtplx-venv"

# MTPLX 3 downloads a pack's DFlash 2 draft model on its first start, before it loads the
# weights, so a start that logs this line gets the longer limit.
_DRAFTER_FETCH_MARKER = "fetching block drafter"
_DRAFTER_FETCH_LIMIT_SECONDS = 1800.0


class MtplxEngine(BaseInferenceEngine):
    engine_name = "mtplx"
    engine_label = "MTPLX (MTP speculative decoding)"

    def __init__(self, capabilities: BackendCapabilities) -> None:
        self.capabilities = capabilities
        self.loaded_model: LoadedModelInfo | None = None
        self.process: subprocess.Popen[str] | None = None
        self.port: int | None = None
        self.log_path: Path | None = None
        self.log_handle: Any = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _server_url(self, path: str) -> str:
        if self.port is None:
            raise RuntimeError("MTPLX server is not running.")
        return f"http://127.0.0.1:{self.port}{path}"

    def _mtplx_bin(self) -> str:
        """Path to the mtplx executable in the isolated venv."""
        candidate = _MTPLX_VENV / "bin" / "mtplx"
        if candidate.exists():
            return str(candidate)
        # Fall back to capabilities-resolved python path's sibling
        if self.capabilities.mtplxPythonPath:
            sibling = Path(self.capabilities.mtplxPythonPath).parent / "mtplx"
            if sibling.exists():
                return str(sibling)
        raise RuntimeError(
            "MTPLX is not installed. Install it from the Setup tab."
        )

    def _cleanup_process(self) -> None:
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.terminate()
            except (ProcessLookupError, OSError):
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    self.process.kill()
                except (ProcessLookupError, OSError):
                    pass
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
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
        deadline = time.time() + DEFAULT_LLAMA_TIMEOUT_SECONDS
        fetching = False
        last_error = "MTPLX server did not become ready."
        while time.time() < deadline:
            if not fetching and _DRAFTER_FETCH_MARKER in (_read_text_tail(self.log_path) or ""):
                fetching = True
                deadline = time.time() + _DRAFTER_FETCH_LIMIT_SECONDS
            if self.process is not None and self.process.poll() is not None:
                logs = _read_text_tail(self.log_path)
                raise RuntimeError(logs or "MTPLX server exited during startup.")
            try:
                _http_json(self._server_url("/health"), timeout=2.0)
                return
            except Exception as exc:
                last_error = str(exc)
            time.sleep(1.0)
        logs = _read_text_tail(self.log_path)
        raise RuntimeError(logs if logs else last_error)

    def _drafting_label(self, draft_depth: int | None) -> str:
        """What the running server drafts with, from its own ``/health`` report."""
        try:
            health = _http_json(self._server_url("/health"), timeout=5.0)
        except Exception:
            health = {}
        runtime = health.get("smode_runtime") if isinstance(health, dict) else None
        if isinstance(runtime, dict) and runtime.get("speculation_active") == "block-drafter":
            return "DFlash 2 block drafting"
        return f"MTP speculative decoding, draft tokens: {draft_depth}" if draft_depth else "MTP speculative decoding"

    # ------------------------------------------------------------------
    # BaseInferenceEngine interface
    # ------------------------------------------------------------------

    def load_model(
        self,
        *,
        model_ref: str,
        model_name: str,
        canonical_repo: str | None,
        source: str,
        backend: str,
        path: str | None,
        runtime_target: str | None,
        cache_strategy: str,
        cache_bits: int,
        fp16_layers: int,
        fused_attention: bool,
        fit_model_in_memory: bool,
        context_tokens: int,
        speculative_decoding: bool = True,
        tree_budget: int = 0,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> LoadedModelInfo:
        if not self.capabilities.mtplxAvailable:
            raise RuntimeError("MTPLX is not installed. Install it from the Setup tab.")

        self.unload_model()

        mtplx_bin = self._mtplx_bin()
        self.port = _find_open_port()

        # Prefer an explicit local path. FU-078: ``path`` is often None and
        # ``runtime_target`` is frequently the *repo id* (e.g.
        # ``Qwen/Qwen3.5-4B``), not a filesystem path. Handing MTPLX a bare
        # repo id is fatal — its ``quickstart`` looks the id up in its own
        # registry/cache (not the HF hub cache) and dies with "model is not
        # available locally. Run: mtplx pull". So whenever the candidate
        # isn't an existing local directory, resolve the already-downloaded
        # HF snapshot dir ourselves (no network: local_files_only) so MTPLX
        # loads the same weights the rest of the app uses.
        model_arg = path or runtime_target or model_ref
        if not (model_arg and Path(model_arg).exists()):
            try:
                from backend_service.helpers.hf_local import local_snapshot_path

                model_arg = local_snapshot_path(model_ref)
            except Exception:
                # Not in the HF cache — let MTPLX surface its own
                # "not available locally" error via the repo id.
                model_arg = model_ref

        # Use ``quickstart`` not ``start``. The ``start`` subcommand defaults
        # to MTPLX's interactive onboarding which on first run picks the
        # ``web`` surface and pops a browser window pointed at the MTPLX UI
        # — surprising for users who only asked ChaosEngineAI to load a
        # model. ``quickstart`` is the server-only path: no UI, no browser,
        # no onboarding prompts, just the OpenAI-compatible /v1 endpoint.
        # ``--yes`` short-circuits any remaining safety prompt; ``--mtp``
        # explicitly enables the MTP head + speculative path; ``--depth``
        # passes through the draft-token count from our MTP_MODEL_MAP so
        # the user actually gets the spec-dec acceleration instead of N=1
        # behaviour with HTTP-proxy overhead masking the win.
        from backend_service.inference._mtp import get_mtp_draft_n, is_mtplx_pack

        # A pack made for MTPLX carries its own measured draft length, which an
        # explicit ``--depth`` would override.
        draft_depth = (
            None if is_mtplx_pack(canonical_repo, model_ref, model_arg)
            else get_mtp_draft_n(canonical_repo or model_ref) or 3
        )
        # No ``--profile``: since MTPLX 2.x the per-model default is the
        # fast path (Turbo — NAX verify kernels + compiled verify — for the
        # quantized 27B / 9B flagships, Sustained elsewhere). The
        # ``performance-cold --max`` Burst mode we used to force is now
        # upstream's legacy short-context benchmark mode and pins the fans
        # at 100 %; it also bypassed Turbo, where the 2.12 decode gains are.
        command = [
            mtplx_bin,
            "quickstart",
            "--model", model_arg,
            "--port", str(self.port),
            "--host", "127.0.0.1",
            "--mtp" if speculative_decoding else "--no-mtp",
            "--yes",
        ]
        if speculative_decoding and draft_depth is not None:
            command += ["--depth", str(draft_depth)]

        temp_log = tempfile.NamedTemporaryFile(
            prefix="chaosengine-mtplx-", suffix=".log", delete=False
        )
        temp_log.close()
        self.log_path = Path(temp_log.name)
        self.log_handle = self.log_path.open("a", encoding="utf-8")

        # The packaged app exports PYTHONHOME / PYTHONPATH / DYLD_* for its
        # embedded runtime; the venv's interpreter must not inherit them.
        self.process = subprocess.Popen(
            command,
            cwd=str(WORKSPACE_ROOT),
            stdout=self.log_handle,
            stderr=self.log_handle,
            text=True,
            env=_isolated_child_env(),
        )

        try:
            self._wait_for_server()
        except RuntimeError:
            self._cleanup_process()
            raise

        # MTPLX's NOTICE (Apache-2.0 §4(d)) requires an in-product
        # "Powered by MTPLX" credit; the runtime note is shown with the
        # loaded model.
        runtime_note = (
            f"MTPLX: {self._drafting_label(draft_depth) if speculative_decoding else 'no drafting'} "
            f"({model_name}). "
            "Powered by MTPLX — https://github.com/youssofal/MTPLX"
        )

        self.loaded_model = LoadedModelInfo(
            ref=model_ref,
            name=model_name,
            canonicalRepo=canonical_repo,
            backend=backend,
            source=source,
            engine=self.engine_name,
            cacheStrategy=cache_strategy,
            cacheBits=0,
            fp16Layers=0,
            fusedAttention=False,
            fitModelInMemory=fit_model_in_memory,
            contextTokens=context_tokens,
            loadedAt=_now_label(),
            path=path,
            runtimeTarget=runtime_target or path,
            runtimeNote=runtime_note,
            speculativeDecoding=speculative_decoding,
        )
        return self.loaded_model

    def unload_model(self) -> None:
        self._cleanup_process()
        self.loaded_model = None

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
        if self.loaded_model is None:
            raise RuntimeError("No model is loaded.")
        if self.process is None or self.process.poll() is not None:
            logs = _read_text_tail(self.log_path)
            raise RuntimeError(logs or "The MTPLX server is not running.")

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        for message in history:
            role = message.get("role")
            if role not in {"system", "user", "assistant", "tool"}:
                continue
            messages.append({"role": role, "content": _normalize_message_content(message.get("text", ""))})
        if prompt or not (history and history[-1].get("role") == "tool"):
            messages.append({"role": "user", "content": prompt})

        started_at = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self.loaded_model.ref,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        try:
            response = _http_json(
                self._server_url("/v1/chat/completions"),
                payload=payload,
                # The whole reply comes at once, so the wait grows with its length.
                timeout=non_stream_timeout_seconds(max_tokens),
            )
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(detail or str(exc)) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(str(exc.reason)) from exc

        elapsed = max(time.perf_counter() - started_at, 1e-6)
        choice = (response.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = response.get("usage") or {}
        completion_tokens = int(usage.get("completion_tokens") or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        text = _strip_thinking_tokens(str(message.get("content") or ""))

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
        if self.loaded_model is None:
            raise RuntimeError("No model is loaded.")
        if self.process is None or self.process.poll() is not None:
            logs = _read_text_tail(self.log_path)
            raise RuntimeError(logs or "The MTPLX server is not running.")

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        for message in history:
            role = message.get("role")
            if role not in {"system", "user", "assistant", "tool"}:
                continue
            messages.append({"role": role, "content": _normalize_message_content(message.get("text", ""))})
        if prompt or not (history and history[-1].get("role") == "tool"):
            messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.loaded_model.ref,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools
        if (thinking_mode or "off") == "off":
            # Qwen3.5+/3.6 chat templates think by default; honour the
            # user's "off" instead of spending the budget on hidden
            # reasoning (MTPLX forwards chat_template_kwargs to the template).
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        url = self._server_url("/v1/chat/completions")
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        request = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            resp = urllib.request.urlopen(request, timeout=STREAM_READ_TIMEOUT_SECONDS)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(detail or str(exc)) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(str(exc.reason)) from exc

        finish_reason = "stop"
        prompt_tokens = 0
        completion_tokens = 0
        stream_start = time.perf_counter()
        first_token_time: float | None = None
        runtime_note = self.loaded_model.runtimeNote
        think_filter = ThinkingTokenFilter(detect_raw_reasoning=(thinking_mode or "off") != "off")
        runaway_guard = RepeatedLineGuard()
        reasoning_open = False

        try:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data: "):
                    continue
                payload_str = line[len("data: "):]
                if payload_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue
                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                # FU-079: MTPLX's reasoning parser (qwen3 by default) moves
                # the <think> block out of ``content`` into
                # ``reasoning_content``. Reading only ``content`` dropped it,
                # so a thinking model that spent its budget reasoning
                # produced an empty reply despite real tok/s.
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if reasoning:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    completion_tokens += 1
                    reasoning_open = True
                    yield StreamChunk(reasoning=str(reasoning))
                content = delta.get("content")
                if content and reasoning_open:
                    reasoning_open = False
                    yield StreamChunk(reasoning_done=True)
                if content:
                    split = think_filter.feed(str(content))
                    if split.reasoning:
                        yield StreamChunk(reasoning=split.reasoning)
                    if split.reasoning_done:
                        yield StreamChunk(reasoning_done=True)
                    if split.text:
                        runaway_guard.feed(split.text)
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                        completion_tokens += 1
                        yield StreamChunk(text=split.text)
                fr = choice.get("finish_reason")
                if fr:
                    finish_reason = fr
                usage = chunk.get("usage")
                if usage:
                    prompt_tokens = int(usage.get("prompt_tokens") or 0)
                    completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
            if reasoning_open:
                yield StreamChunk(reasoning_done=True)
            flushed = think_filter.flush()
            if flushed.reasoning:
                yield StreamChunk(reasoning=flushed.reasoning)
            if flushed.reasoning_done:
                yield StreamChunk(reasoning_done=True)
            if flushed.text:
                runaway_guard.feed(flushed.text)
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                yield StreamChunk(text=flushed.text)
            runaway_guard.flush()
        except RuntimeError as exc:
            runtime_note = _append_runtime_note(runtime_note, str(exc))
            finish_reason = "stop"
        finally:
            resp.close()

        end_time = time.perf_counter()
        gen_elapsed = max(end_time - (first_token_time or stream_start), 1e-6)
        tok_s = round(completion_tokens / gen_elapsed, 1) if completion_tokens > 0 else 0.0

        yield StreamChunk(
            done=True,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            tok_s=tok_s,
            runtime_note=runtime_note,
        )
