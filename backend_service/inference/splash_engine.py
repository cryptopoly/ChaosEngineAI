"""Splash engine (Mac only): a pinned ``splash serve`` we spawn and proxy (D0219).

Splash's server speaks the OpenAI chat API on 127.0.0.1, so request building,
streaming and tool calls come from ``TensorFoldEngine`` unchanged. What differs:

* the server is the release's own Python running ``install/launcher.py serve``
  on a local GGUF (``--model-dir``), with the family's DFlash 2 draft when one is
  downloaded (``--draft-model``, ``--offline``); without one Splash fetches it;
* readiness is ``/ready`` (``/health`` answers before the model is loaded);
* the engine's own ``device-check`` gates every load (M3 or newer, macOS 26.4+).

A startup failure falls back to llama.cpp in the controller, so a refusal never
leaves the model unloadable.
"""

from __future__ import annotations

import os
import secrets
import subprocess
import tempfile
import time
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil

from backend_service.inference import _splash
from backend_service.inference._utils import _append_runtime_note, _find_open_port, _isolated_child_env, _now_label
from backend_service.inference.base import BackendCapabilities, LoadedModelInfo
from backend_service.inference.tensorfold_engine import (
    _COLD_START_NOTE,
    _HEALTH_POLL_SECONDS,
    MLX_LOAD_TIMEOUT_SECONDS,
    TensorFoldEngine,
    _emit_progress,
    _http_json,
    _latest_server_line,
)

_NOT_INSTALLED = "Splash is not installed. Install it from the launch settings or the Setup tab."


def _descendants(process: Any) -> list[psutil.Process]:
    """The processes a running server started, read before it is told to stop."""
    if process is None:
        return []
    try:
        return psutil.Process(process.pid).children(recursive=True)
    except psutil.Error:
        return []


class SplashEngine(TensorFoldEngine):
    engine_name = "splash"
    engine_label = "Splash (DFlash 2, Mac)"

    def __init__(self, capabilities: BackendCapabilities) -> None:
        super().__init__(capabilities)

    def _server_url(self, path: str) -> str:
        if self.port is None:
            raise RuntimeError("The Splash server is not running.")
        return f"http://127.0.0.1:{self.port}{path}"

    _served_name: str | None = None

    def _open(self, payload: dict[str, Any], *, stream: bool) -> Any:
        # Splash answers only to the name it was started with; thinking off is ``reasoning_effort: none`` there.
        payload = {**payload, "model": self._served_name}
        if payload.get("chat_template_kwargs") == {"enable_thinking": False} and not payload.get("reasoning_effort"):
            payload["reasoning_effort"] = "none"
        return super()._open(payload, stream=stream)

    def _draft_counters(self) -> tuple[int, int] | None:
        """Splash's running totals (accepted draft tokens, verify rounds) from ``/status``, or None (B1427).

        Its replies carry no per-reply draft figures, so the engine reads the totals around each reply.
        """
        try:
            status = _http_json(self._server_url("/status"), timeout=2.0, headers=self._auth_headers())
            accepted = status["metrics"]["accepted_draft_tokens"]
            rounds = status["scheduler"]["decode_batches"]
        except Exception:
            return None
        if not all(isinstance(value, int) and not isinstance(value, bool) for value in (accepted, rounds)):
            return None
        return accepted, rounds

    @staticmethod
    def _reply_acceptance(before: tuple[int, int] | None, after: tuple[int, int] | None) -> float | None:
        """Average draft tokens accepted per verify round in one reply: the unit ``dflashAcceptanceRate`` carries."""
        if before is None or after is None:
            return None
        accepted, rounds = after[0] - before[0], after[1] - before[1]
        if rounds <= 0 or accepted < 0:
            return None
        return round(accepted / rounds, 2)

    def generate(self, **kwargs: Any) -> Any:
        before = self._draft_counters()
        result = super().generate(**kwargs)
        if result.dflashAcceptanceRate is None:
            result.dflashAcceptanceRate = self._reply_acceptance(before, self._draft_counters())
        return result

    def stream_generate(self, **kwargs: Any) -> Any:
        before = self._draft_counters()
        for chunk in super().stream_generate(**kwargs):
            if chunk.done and chunk.dflash_acceptance_rate is None:
                chunk.dflash_acceptance_rate = self._reply_acceptance(before, self._draft_counters())
            yield chunk

    def _cleanup_process(self) -> None:
        # The server owns the engine process, which holds the model's memory: stop it too, so it never outlives the server.
        engines = _descendants(self.process)
        super()._cleanup_process()
        self._served_name = None
        for engine in engines:
            try:
                engine.kill()
            except psutil.Error:
                pass

    def _tensorfold_bin(self) -> str:  # not used: Splash starts from its release folder
        raise RuntimeError(_NOT_INSTALLED)

    def _wait_for_server(
        self,
        model_name: str,
        progress_callback: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        """Poll ``/ready``: Splash answers ``/health`` as soon as its HTTP server is up."""
        deadline = time.monotonic() + MLX_LOAD_TIMEOUT_SECONDS
        last_line: str | None = None
        _emit_progress(progress_callback, "loading", None, f"Starting Splash. {_COLD_START_NOTE}")
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                raise self._startup_failure("Splash stopped while loading: ")
            try:
                reply = _http_json(self._server_url("/ready"), timeout=2.0, headers=self._auth_headers())
                if isinstance(reply, dict) and reply.get("status") == "ready":
                    return
            except urllib.error.HTTPError as exc:
                # 503 until the model is loaded: matched by the status code, since Splash changes its texts (B1539).
                if exc.code != 503:
                    raise self._startup_failure(f"Splash answered HTTP {exc.code} while loading: ") from exc
            except (OSError, ValueError):  # not listening yet, or a reply cut short
                pass
            line = _latest_server_line(self.log_path)
            if line and line != last_line:
                last_line = line
                _emit_progress(progress_callback, "loading", None, f"{line[:140]} · {_COLD_START_NOTE}")
            time.sleep(_HEALTH_POLL_SECONDS)
        raise self._startup_failure(
            f"Splash did not finish loading {model_name} within {int(MLX_LOAD_TIMEOUT_SECONDS // 60)} minutes. "
        )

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
        self.unload_model()
        root = _splash.find_release()
        if root is None:
            raise RuntimeError(_NOT_INSTALLED)
        refusal = _splash.device_check(root)
        if refusal:
            raise RuntimeError(refusal)

        model_file = _splash.gguf_file(runtime_target) or _splash.gguf_file(path)
        if model_file is None:
            raise RuntimeError(
                f"Splash serves a local GGUF file and none was found for {model_name}. Download the GGUF first."
            )
        family = _splash.match_family(canonical_repo, model_ref, str(model_file))
        if family is None:
            raise RuntimeError(f"Splash does not serve {model_name}; its families are the Qwen4, Qwen3.8, Qwen3.6, "
                               "Qwen3.5-122B, Flint and Inkling-2-Mini checkpoints.")
        draft_dir = _splash.find_local_draft(family, model_file)
        mmproj = _splash.find_mmproj(model_file)

        self.port = _find_open_port()
        self._api_key = secrets.token_urlsafe(32)
        self._served_name = f"local/{model_file.stem}"
        command = _splash.build_serve_command(
            root,
            model_file,
            port=self.port,
            served_name=self._served_name,
            api_key=self._api_key,
            context=int(context_tokens or 0) or None,
            draft_dir=draft_dir,
            mmproj=mmproj,
        )

        temp_log = tempfile.NamedTemporaryFile(prefix="chaosengine-splash-", suffix=".log", delete=False)
        temp_log.close()
        self.log_path = Path(temp_log.name)
        self.log_handle = self.log_path.open("a", encoding="utf-8")
        data = _splash.data_dir()
        data.mkdir(parents=True, exist_ok=True)
        env = _isolated_child_env({"SPLASH_DATA_DIR": str(data)})
        if draft_dir is not None:
            env["HF_HUB_OFFLINE"] = "1"
        _emit_progress(progress_callback, "starting", None, f"Starting Splash for {model_name}")
        try:
            self.process = subprocess.Popen(
                command,
                cwd=str(data),
                env=env,
                stdout=self.log_handle,
                stderr=self.log_handle,
                text=True,
                # No session of its own: quitting the app stops the backend's whole process group, and the server and
                # its engine must go with it (B1469).
            )
        except OSError as exc:
            self._cleanup_process()
            raise RuntimeError(f"Splash could not be started: {exc}") from exc
        try:
            self._wait_for_server(model_name, progress_callback)
        except BaseException:
            self._cleanup_process()
            raise

        self._vision = mmproj is not None
        self._grammar = True  # Splash takes JSON Schema output itself
        self._image_note = None if self._vision else "Splash was started text-only (no vision projector beside the GGUF)."

        if draft_dir is not None:
            draft_label: str | None = _splash.draft_label(draft_dir)
            note = f"Splash DFlash 2 speculative decoding with draft model {draft_label}."
        else:
            note = "Splash DFlash 2 speculative decoding with the draft it downloaded for this family."
            draft_label = f"{family.name} DFlash 2"
        note = _append_runtime_note(
            note, "Replies can differ slightly from llama.cpp's at the same settings (Splash's own kernels)."
        )
        _emit_progress(progress_callback, "ready", 100.0, "Splash ready")

        self.loaded_model = LoadedModelInfo(
            ref=model_ref,
            name=model_name,
            canonicalRepo=canonical_repo,
            backend=backend,
            source=source,
            engine=self.engine_name,
            cacheStrategy="native",
            cacheBits=0,
            fp16Layers=0,
            fusedAttention=False,
            fitModelInMemory=fit_model_in_memory,
            contextTokens=context_tokens,
            loadedAt=_now_label(),
            path=path,
            runtimeTarget=runtime_target or str(model_file),
            runtimeNote=note,
            speculativeDecoding=True,
            dflashDraftModel=draft_label,
            visionEnabled=self._vision,
        )
        return self.loaded_model
