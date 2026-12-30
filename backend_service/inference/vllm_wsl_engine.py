"""vLLM-in-WSL inference engine (FU-056 Phase 8 follow-up).

vLLM ships no native Windows wheels. Windows users with the WSL2
bridge installed (Phase 8 foundation) get vLLM access through this
engine: it spawns vLLM's OpenAI-compatible HTTP server inside the
WSL Ubuntu venv, then proxies ``/v1/chat/completions`` from the
Windows-side backend.

Architecturally identical to ``MtplxEngine`` (subprocess + HTTP
proxy + ``_wait_for_server`` poll loop) but the command prefix is
``wsl -- ~/.chaosengine/vllm-venv/bin/python -m
vllm.entrypoints.openai.api_server`` instead of the host-native
mtplx binary.

WSL2 networking lets the Windows side reach the WSL listener on
``127.0.0.1:<port>`` transparently — the loopback adapter inside
WSL is mirrored to the Windows host's loopback by default. No
port forwarding needed.

Path translation: a model loaded from a Windows-side directory
(e.g. ``C:\\Users\\me\\AI_Models\\Qwen3-7B``) needs to be
addressed as ``/mnt/c/Users/me/AI_Models/Qwen3-7B`` when vLLM
runs inside WSL. HF repo ids (``Qwen/Qwen3.5-7B``) pass through
unchanged — vLLM downloads them into the WSL HF cache. The Windows
HF cache is reachable via ``/mnt/c/...`` but its NTFS-on-/mnt/c
performance is ~10× slower than the WSL ext4 home; we deliberately
let vLLM keep its own HF cache inside WSL.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
import tempfile
import urllib.request  # noqa: F401 - the stream is opened in ``_vllm_server``; tests patch it through this module
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend_service.catalog.capabilities import trusts_remote_code
from backend_service.inference._constants import WORKSPACE_ROOT
from backend_service.inference._utils import _find_open_port, _http_json, _now_label
from backend_service.inference._vllm_server import (
    VllmServerEngine,
    dflash_speculative_config,
    memory_share,
)
from backend_service.inference._vllm_server import gpu_free_total_bytes as _gpu_free_total_bytes
from backend_service.inference._vllm_server import local_weight_bytes as _local_weight_bytes
from backend_service.inference.base import LoadedModelInfo


# Same path the Phase 8 install endpoint writes into. Centralised
# here so the engine + the installer never drift out of sync.
_WSL_VLLM_VENV_PATH = "~/.chaosengine/vllm-venv"


def windows_path_to_wsl(path: str) -> str:
    """Translate a Windows-style path to its WSL ``/mnt/<drive>`` form.

    ``C:\\Users\\me\\AI_Models\\Qwen3-7B`` →
    ``/mnt/c/Users/me/AI_Models/Qwen3-7B``.

    Pass-throughs:
      - Already-WSL paths (start with ``/``): returned unchanged.
      - Forward-slash Windows paths (``C:/Users/...``): handled
        symmetrically to backslash form.
      - Non-path strings (HF repo ids, URLs, model names): returned
        unchanged. The detector is conservative — only translate
        strings that look like absolute Windows paths.
    """
    if not path:
        return path
    # Already a POSIX path; the user passed a WSL-native string.
    if path.startswith("/"):
        return path
    # Windows drive-letter pattern: ``X:\foo`` or ``X:/foo``. We don't
    # translate UNC paths (``\\server\share``) — those are rare for
    # local models and vLLM wouldn't load from them inside WSL anyway.
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", path)
    if not match:
        return path
    drive = match.group(1).lower()
    tail = match.group(2).replace("\\", "/")
    return f"/mnt/{drive}/{tail}"


# The bridge never reserves more of the card than this: the Windows desktop draws on it too (see ``memory_share``).
_WSL_GPU_SHARE_CAP = 0.85


def gpu_memory_utilization(weight_bytes: int = 0) -> float:
    """The ``--gpu-memory-utilization`` share for one load."""
    return memory_share(_gpu_free_total_bytes, weight_bytes, cap=_WSL_GPU_SHARE_CAP)


def _dflash_speculative_config(
    *,
    wsl_vllm_version: str | None,
    canonical_repo: str | None,
    path: str | None,
    model_ref: str,
) -> tuple[dict[str, Any] | None, str]:
    """The DFlash ``--speculative-config`` for the vLLM inside WSL, plus a note."""
    return dflash_speculative_config(
        vllm_version=wsl_vllm_version, canonical_repo=canonical_repo, path=path, model_ref=model_ref, where=" in WSL",
    )


class VllmWslEngine(VllmServerEngine):
    """vLLM running inside the WSL isolated venv, proxied via HTTP.

    Spawn shape: ``wsl --exec bash -c "<venv>/bin/python -m
    vllm.entrypoints.openai.api_server --model X --host 127.0.0.1
    --port N"``. The HTTP side (readiness, chat, streaming) is
    ``VllmServerEngine``, shared with the native Linux engine.
    """

    engine_name = "vllm-wsl"
    engine_label = "vLLM (WSL bridge)"
    server_label = "vLLM (WSL)"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _request_json(
        self, path: str, *, payload: dict[str, Any] | None = None, timeout: float,
    ) -> dict[str, Any]:
        return _http_json(self._server_url(path), payload=payload, timeout=timeout)

    def _build_wsl_command(
        self,
        *,
        model_arg: str,
        port: int,
        max_model_len: int,
        served_model_name: str | None = None,
        gpu_memory_utilization: float | None = None,
        speculative_config: dict[str, Any] | None = None,
        trust_remote_code: bool = False,
    ) -> list[str]:
        """Compose the ``wsl --exec bash -c "<inner cmd>"`` argv.

        We wrap the python invocation in ``bash -c`` so we can prepend
        the venv's ``bin/`` to ``PATH``. This matters because vLLM's
        runtime path (notably flashinfer) JIT-builds CUDA sampling
        kernels with ``ninja``, which lives at
        ``~/.chaosengine/vllm-venv/bin/ninja`` after the install.
        Without the venv bin on PATH the JIT build crashes with
        ``FileNotFoundError: 'ninja'`` mid-startup — caught live on the
        FU-056 Phase 8 follow-up live test against opt-125m.

        Arguments are ``shlex.quote``-escaped so a model path with
        spaces / quotes can't break the bash parse.
        """
        bin_path = f"{_WSL_VLLM_VENV_PATH}/bin"
        # Inside double quotes bash leaves ``~`` alone, so the PATH entry must name ``$HOME``: a literal ``~`` entry
        # is found by bash's own lookup but not by a child's ``execvp`` (vLLM's ninja call), FU-533.
        path_bin = "$HOME" + bin_path[1:]
        # PATH assignment is double-quoted — WSL2 interopts the Windows
        # PATH into bash, and that PATH contains paths with spaces
        # (e.g. ``/mnt/c/Program Files/NVIDIA...``). Without the quotes
        # bash word-splits the expanded ``$PATH`` and crashes with
        # ``export: 'Files/NVIDIA': not a valid identifier``.
        #
        # ``VLLM_USE_FLASHINFER_SAMPLER=0`` is the bypass for the vLLM 0.21+
        # flashinfer JIT path that otherwise crashes mid-startup with
        # ``FileNotFoundError: 'ninja'`` (the JIT subprocess can't see venv
        # bin on PATH through vLLM's multiprocessing fork chain); it is
        # still a live variable in vLLM 0.34. ``VLLM_ATTENTION_BACKEND=
        # TORCH_SDPA`` used to sit beside it, but vLLM 0.34 no longer has
        # that variable (it logs "Unknown vLLM environment variable" and
        # ignores it; ``TORCH_SDPA`` is only a ViT tag there now), so it was
        # dropped. The backend is picked with ``--attention-backend``.
        #
        # ``--host 127.0.0.1`` keeps vLLM bound to loopback — WSL2
        # mirrors loopback to the Windows host so the Windows backend
        # reaches the listener without any port-forward setup, and the
        # model never leaks to the LAN.
        #
        # ``--max-model-len`` is vLLM's context cap; the model card's
        # default is often too large for available VRAM.
        #
        # ``--trust-remote-code`` only for a catalog row marked ``trustRemoteCode`` (FU-532): the repo's
        # Python runs inside WSL, which reaches the Windows profile through ``/mnt/c``.
        #
        # ``--enforce-eager`` skips CUDA-graph compilation. Loses some
        # perf on long generations but avoids the second JIT path that
        # would otherwise need a system ``nvcc``.
        # ``--served-model-name`` keeps the name chat requests use (the model ref) valid when vLLM was started from a
        # local folder: vLLM otherwise serves the model under the folder path and answers 404 "model does not exist"
        # (RTX 4090, 2026-11-19).
        served = f"--served-model-name {shlex.quote(served_model_name)} " if served_model_name else ""
        # ``--gpu-memory-utilization``: the share of VRAM vLLM may reserve (see ``gpu_memory_utilization``).
        extra = ""
        if gpu_memory_utilization is not None:
            extra += f"--gpu-memory-utilization {gpu_memory_utilization:g} "
        if speculative_config:
            # DFlash targets are hybrid models (Gated DeltaNet) that reserve a state block per sequence:
            # vLLM's server default of 256 sequences left a 27B on a 24 GB card with room for about 30,
            # so the native lane runs 8 (``_DESKTOP_MAX_NUM_SEQS``) and the bridge does too.
            extra += (
                f"--speculative-config {shlex.quote(json.dumps(speculative_config, separators=(',', ':')))} "
                "--max-num-seqs 8 "
            )
        inner = (
            f'export PATH="{path_bin}:$PATH" && '
            'export VLLM_USE_FLASHINFER_SAMPLER=0 && '
            f"{bin_path}/python -m vllm.entrypoints.openai.api_server "
            f"--model {shlex.quote(model_arg)} "
            f"{served}"
            f"{extra}"
            f"--host 127.0.0.1 "
            f"--port {port} "
            f"--max-model-len {max_model_len} "
            f"{'--trust-remote-code ' if trust_remote_code else ''}"
            f"--enforce-eager"
        )
        # ``--exec`` runs bash directly. ``wsl -- bash -c`` hands the command line to the distro's default shell first,
        # which expands ``$(...)``, backticks and ``$VAR`` even inside the ``shlex.quote`` single quotes (they sit in
        # its double quotes), so a model ref or path naming ``$(...)`` ran as a command (security review 2026-11-20).
        return ["wsl", "--exec", "bash", "-c", inner]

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
        speculative_decoding: bool = False,
        tree_budget: int = 0,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> LoadedModelInfo:
        if sys.platform != "win32":
            raise RuntimeError(
                "vLLM WSL bridge is Windows-only. Use the native vLLM "
                "engine on Linux."
            )
        if not self.capabilities.wslVllmAvailable:
            raise RuntimeError(
                "vLLM isn't installed in WSL. Install it under "
                "Settings > Accelerators > WSL2 vLLM bridge."
            )

        self.unload_model()

        self.port = _find_open_port()

        # Pick the most precise model reference available:
        #   1. local path (translated to /mnt/c/... if Windows-style)
        #   2. runtime_target (catalog override)
        #   3. canonical HF repo (vLLM downloads to its WSL HF cache)
        #   4. model_ref (last resort — usually equal to #3)
        if path:
            from backend_service.inference.conversion import _resolve_local_model_dir

            # A Hugging Face cache folder holds its config.json one level down, in the snapshot vLLM has to be given.
            model_arg = windows_path_to_wsl(_resolve_local_model_dir(path))
        elif runtime_target:
            model_arg = windows_path_to_wsl(runtime_target)
        else:
            model_arg = canonical_repo or model_ref

        gpu_share = gpu_memory_utilization(_local_weight_bytes(path or runtime_target))

        # DFlash over the bridge: the same ``speculative_config`` the native lane passes to ``LLM(...)``,
        # given to the OpenAI server as ``--speculative-config`` (vLLM >= 0.28).
        spec_config: dict[str, Any] | None = None
        spec_note = ""
        if speculative_decoding:
            try:
                spec_config, spec_note = _dflash_speculative_config(
                    wsl_vllm_version=self.capabilities.wslVllmVersion,
                    canonical_repo=canonical_repo,
                    path=path,
                    model_ref=model_ref,
                )
            except ImportError:
                spec_note = "DFlash is not available in this build."

        command = self._build_wsl_command(
            model_arg=model_arg,
            port=self.port,
            max_model_len=context_tokens,
            served_model_name=model_ref,
            gpu_memory_utilization=gpu_share,
            speculative_config=spec_config,
            trust_remote_code=trusts_remote_code(model_ref, canonical_repo),
        )

        if progress_callback:
            progress_callback({
                "phase": "loading",
                "percent": 10.0,
                "message": f"Spawning vLLM in WSL for {model_name}...",
            })

        temp_log = tempfile.NamedTemporaryFile(
            prefix="chaosengine-vllm-wsl-", suffix=".log", delete=False
        )
        temp_log.close()
        self.log_path = Path(temp_log.name)
        self.log_handle = self.log_path.open("a", encoding="utf-8")

        self.process = subprocess.Popen(
            command,
            cwd=str(WORKSPACE_ROOT),
            stdout=self.log_handle,
            stderr=self.log_handle,
            text=True,
        )

        try:
            self._wait_for_server()
        except RuntimeError:
            self._cleanup_process()
            raise

        runtime_note = (
            f"vLLM running inside WSL ({self.capabilities.wslDistroName or 'Ubuntu'}) "
            f"venv at {_WSL_VLLM_VENV_PATH}."
        )
        if self.capabilities.wslVllmVersion:
            runtime_note = (
                f"vLLM {self.capabilities.wslVllmVersion} running inside WSL "
                f"({self.capabilities.wslDistroName or 'Ubuntu'})."
            )
        runtime_note += f" GPU memory share {gpu_share:.0%}."
        if spec_note:
            runtime_note += " " + spec_note

        if progress_callback:
            progress_callback({
                "phase": "ready",
                "percent": 100.0,
                "message": "vLLM (WSL) ready.",
            })

        self.loaded_model = LoadedModelInfo(
            ref=model_ref,
            name=model_name,
            canonicalRepo=canonical_repo,
            backend=backend,
            source=source,
            engine=self.engine_name,
            cacheStrategy=cache_strategy,
            cacheBits=cache_bits,
            fp16Layers=fp16_layers,
            fusedAttention=fused_attention,
            fitModelInMemory=fit_model_in_memory,
            contextTokens=context_tokens,
            loadedAt=_now_label(),
            path=path,
            runtimeTarget=model_arg,
            runtimeNote=runtime_note,
            speculativeDecoding=spec_config is not None,
        )
        return self.loaded_model
