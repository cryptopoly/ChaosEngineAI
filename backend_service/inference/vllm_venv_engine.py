"""vLLM on native Linux: a ``vllm serve`` started from vLLM's own environment and proxied over HTTP.

The environment is ``~/.chaosengine/vllm-venv`` (``backend_service/vllm_venv.py``), so vLLM's torch and
huggingface-hub never meet the GPU runtime's. The server listens on 127.0.0.1 on a free port and answers only to a
key made for that start, passed in the environment because a command line is readable by every local user.
Readiness, chat and streaming are ``VllmServerEngine``, shared with the Windows WSL bridge.

The engine keeps the name ``vllm``: for the rest of the app it is the same lane as the older in-process
``VLLMEngine``, which still serves a vLLM found in the backend's own Python when this environment is not installed,
and TriAttention, whose patches only work inside the backend's process.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend_service.catalog.capabilities import trusts_remote_code
from backend_service import vllm_venv
from backend_service.helpers.request_guards import RequestNotUsable
from backend_service.inference._constants import DEFAULT_LLAMA_TIMEOUT_SECONDS, MLX_LOAD_TIMEOUT_SECONDS
from backend_service.inference._utils import _find_open_port, _now_label, _read_text_tail
from backend_service.inference._vllm_server import (
    VllmServerEngine,
    dflash_speculative_config,
    gpu_free_total_bytes,
    local_weight_bytes,
    memory_share,
)
from backend_service.inference.base import LoadedModelInfo
from backend_service.vllm_engine import _DESKTOP_MAX_NUM_SEQS, _VLLM_DEFAULT_GPU_UTILIZATION, VLLMEngine

# Samplers vLLM takes under the name the app uses.
_PASSTHROUGH_SAMPLERS = ("top_p", "top_k", "min_p", "seed", "frequency_penalty", "presence_penalty")
_LOG_NOISE = re.compile(r"^\S*\s*(?:\([^)]*\)\s*)?(?:INFO|WARNING)\s+[\d:\s-]*(?:\[[^\]]*\]\s*)?")


def kv_cache_bytes(folder: str | None, context_tokens: int) -> int:
    """KV cache for one full context, from the model's ``config.json``; 0 when it cannot be read.

    A hybrid model's recurrent layers keep less than this, so it only ever errs on the side of room.
    """
    if not folder:
        return 0
    try:
        config = json.loads((Path(folder).expanduser() / "config.json").read_text(encoding="utf-8"))
        config = config.get("text_config") or config
        heads = int(config["num_attention_heads"])
        kv_heads = int(config.get("num_key_value_heads") or heads)
        head_dim = int(config.get("head_dim") or int(config["hidden_size"]) // heads)
        return 2 * 2 * int(config["num_hidden_layers"]) * kv_heads * head_dim * max(int(context_tokens), 0)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ZeroDivisionError):
        return 0


def request_error(exc: urllib.error.HTTPError, context_tokens: int) -> RuntimeError:
    """vLLM's JSON error body as a message; one the person can fix (a 400) is answered as 400, not 500."""
    body = exc.read().decode("utf-8", errors="ignore")
    try:
        error = json.loads(body)["error"]
        message, param = str(error["message"]), error.get("param")
    except (ValueError, KeyError, TypeError, AttributeError):
        message, param = body or str(exc), None
    if exc.code != 400:
        return RuntimeError(message)
    if param == "input_tokens":
        message = (
            f"The conversation is longer than the loaded context ({context_tokens:,} tokens). "
            "Load the model with a larger context, or start a new chat."
        )
    return RequestNotUsable(message)


def _has_nvcc() -> bool:
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    return (
        shutil.which("nvcc") is not None
        or (bool(cuda_home) and (Path(str(cuda_home)) / "bin" / "nvcc").exists())
        or Path("/usr/local/cuda/bin/nvcc").exists()
    )


def build_serve_command(
    *,
    model: str,
    served_name: str,
    port: int,
    context_tokens: int,
    gpu_share: float,
    speculative_config: dict[str, Any] | None = None,
    trust_remote_code: bool = False,
) -> list[str]:
    """The ``vllm serve`` argv (list form: no shell, nothing to quote).

    Run as a module: the ``vllm`` script's first line holds the venv's path, which breaks on a space in it.
    """
    command = [
        str(vllm_venv.venv_python()), "-m", "vllm.entrypoints.cli.main", "serve", model,
        # Chat requests name the model by its ref; from a folder vLLM would serve it under the path.
        "--served-model-name", served_name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--max-model-len", str(context_tokens),
        "--max-num-seqs", str(_DESKTOP_MAX_NUM_SEQS),
        "--gpu-memory-utilization", f"{gpu_share:g}",
    ]
    if trust_remote_code:  # only catalog rows that need it run the repo's own Python (FU-532)
        command.append("--trust-remote-code")
    if speculative_config:
        command += ["--speculative-config", json.dumps(speculative_config, separators=(",", ":"))]
    return command


class VllmVenvEngine(VllmServerEngine):
    engine_name = "vllm"
    engine_label = "vLLM"
    load_timeout_seconds = MLX_LOAD_TIMEOUT_SECONDS

    _api_key: str | None = None
    _progress: Callable[[dict[str, Any]], None] | None = None
    # The server runs its engine in child processes; kept by psutil handle so one that outlives it can be stopped.
    _children: dict[int, Any] | None = None
    _context_tokens: int = 0

    # ------------------------------------------------------------------
    # Process
    # ------------------------------------------------------------------

    def _request_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

    def _server_env(self) -> dict[str, str]:
        extra = {
            "VLLM_API_KEY": str(self._api_key),
            # vLLM reports hardware and model details to its project unless told not to.
            "VLLM_NO_USAGE_STATS": "1",
        }
        if "VLLM_USE_FLASHINFER_SAMPLER" not in os.environ and not _has_nvcc():
            # That sampler compiles its kernel with nvcc at load; vLLM's own one needs nothing.
            extra["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        return vllm_venv.child_env(extra)

    def _note_children(self) -> None:
        if self.process is None or self._children is None:
            return
        try:
            import psutil

            for child in psutil.Process(self.process.pid).children(recursive=True):
                self._children.setdefault(child.pid, child)
        except Exception:  # noqa: BLE001 - the server is gone: what was noted before is what is left
            pass

    def _cleanup_process(self) -> None:
        self._note_children()
        super()._cleanup_process()
        children = list((self._children or {}).values())
        self._children = None
        self._api_key = None
        if children:
            import psutil

            # vLLM stops its own children on a normal exit; a killed server leaves the one holding the GPU.
            _gone, alive = psutil.wait_procs(children, timeout=3)
            for child in alive:
                try:
                    child.kill()
                except psutil.Error:
                    pass
            psutil.wait_procs(alive, timeout=5)

    def _while_starting(self) -> None:
        self._note_children()
        if self._progress is None:
            return
        last = _read_text_tail(self.log_path, limit=1).strip()
        line = _LOG_NOISE.sub("", last)[:140]
        self._progress({"phase": "loading", "percent": None, "message": line or "Starting vLLM..."})

    # ------------------------------------------------------------------
    # Load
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
        speculative_decoding: bool = False,
        tree_budget: int = 0,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> LoadedModelInfo:
        version = vllm_venv.installed_version()
        if version is None:
            raise RuntimeError("vLLM is not installed. Install it under Settings > Accelerators.")
        self.unload_model()

        target = runtime_target or path or model_ref
        share = memory_share(
            gpu_free_total_bytes,
            local_weight_bytes(target),
            cap=_VLLM_DEFAULT_GPU_UTILIZATION,
            kv_bytes=kv_cache_bytes(target, context_tokens),
        )
        notes = [f"vLLM {version} in its own environment.", f"GPU memory share {share:.0%}."]
        if cache_strategy != "native":
            from cache_compression import registry

            strategy = registry.get(cache_strategy)
            notes.append(
                f"{strategy.name if strategy else cache_strategy} does not run in vLLM's own environment, "
                "so this model runs without cache compression."
            )
        spec_config: dict[str, Any] | None = None
        if speculative_decoding:
            spec_config, spec_note = dflash_speculative_config(
                vllm_version=version, canonical_repo=canonical_repo, path=path, model_ref=model_ref,
            )
            notes.append(spec_note)

        self.port = _find_open_port()
        self._api_key = secrets.token_urlsafe(32)
        self._children = {}
        self._progress = progress_callback
        command = build_serve_command(
            model=str(Path(target).expanduser()) if Path(target).expanduser().is_dir() else target,
            served_name=model_ref,
            port=self.port,
            context_tokens=context_tokens,
            gpu_share=share,
            speculative_config=spec_config,
            trust_remote_code=trusts_remote_code(model_ref, canonical_repo),
        )
        if progress_callback:
            progress_callback({"phase": "loading", "percent": 10.0, "message": f"Starting vLLM for {model_name}..."})

        temp_log = tempfile.NamedTemporaryFile(prefix="chaosengine-vllm-", suffix=".log", delete=False)
        temp_log.close()
        self.log_path = Path(temp_log.name)
        self.log_handle = self.log_path.open("a", encoding="utf-8")
        try:
            # The backend's own process group, so the server also ends when the app's does.
            self.process = subprocess.Popen(
                command,
                cwd=str(vllm_venv.venv_dir()),
                env=self._server_env(),
                stdin=subprocess.DEVNULL,
                stdout=self.log_handle,
                stderr=self.log_handle,
                text=True,
            )
            self._wait_for_server()
        except OSError as exc:
            self._cleanup_process()
            raise RuntimeError(f"vLLM could not be started: {exc}") from exc
        except BaseException:
            self._cleanup_process()
            raise
        finally:
            self._progress = None

        self._context_tokens = int(context_tokens or 0)
        if progress_callback:
            progress_callback({"phase": "ready", "percent": 100.0, "message": "vLLM model ready."})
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
            fusedAttention=fused_attention,
            fitModelInMemory=fit_model_in_memory,
            contextTokens=context_tokens,
            loadedAt=_now_label(),
            path=path,
            runtimeTarget=target,
            runtimeNote=" ".join(notes),
            speculativeDecoding=spec_config is not None,
            dflashDraftModel=spec_config["model"] if spec_config else None,
            treeBudget=0,
        )
        return self.loaded_model

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    def _chat_messages(
        self, prompt: str, history: list[dict[str, Any]], system_prompt: str | None,
    ) -> list[dict[str, Any]]:
        # A tool result goes in as text, as on the in-process lane: templates disagree on a ``tool`` message.
        return list(VLLMEngine._build_messages(prompt, history, system_prompt))

    def _open_chat(self, payload: dict[str, Any]) -> Any:
        try:
            return super()._open_chat(payload)
        except urllib.error.HTTPError as exc:
            raise request_error(exc, self._context_tokens) from exc

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        # The whole reply comes at once, so the wait grows with its length (as on the llama.cpp lane).
        timeout = min(max(DEFAULT_LLAMA_TIMEOUT_SECONDS, 60.0 + payload["max_tokens"] * 0.5), 1800.0)
        try:
            return self._request_json("/v1/chat/completions", payload=payload, timeout=timeout)
        except urllib.error.HTTPError as exc:
            raise request_error(exc, self._context_tokens) from exc

    def _chat_payload(self, **request: Any) -> dict[str, Any]:
        payload = super()._chat_payload(**request)
        if self._context_tokens:
            # vLLM shortens a reply to the room the prompt leaves, but refuses a limit above the whole context.
            payload["max_tokens"] = min(payload["max_tokens"], self._context_tokens)
        samplers = request["samplers"] or {}
        for key in _PASSTHROUGH_SAMPLERS:
            if samplers.get(key) is not None:
                payload[key] = samplers[key]
        if samplers.get("repeat_penalty") is not None:
            payload["repetition_penalty"] = samplers["repeat_penalty"]
        if request["thinking_mode"] is not None:
            # Unknown template variables are ignored by the template.
            payload["chat_template_kwargs"] = {"enable_thinking": request["thinking_mode"] != "off"}
        if request["json_schema"]:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": request["json_schema"]},
            }
        if payload.get("tools"):
            # The template still shows the model its tools and the agent loop reads the call from the text; the
            # default ("auto") is refused unless the server was started with a parser for this one family.
            payload["tool_choice"] = "none"
        if payload["stream"]:
            payload["stream_options"] = {"include_usage": True}
        return payload
