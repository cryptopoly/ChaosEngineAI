"""Backend capability probe + cache.

Probes MLX (via subprocess so torch / mlx import cost lands in a child
process), llama-server availability, and vLLM importability. The result
is cached for ``CAPABILITY_CACHE_TTL_SECONDS`` so the FastAPI capability
endpoint stays cheap.

Extracted from ``inference/__init__.py`` as part of the v0.8.0 refactor.
"""

from __future__ import annotations

import re
import time
from threading import RLock
from typing import Any

from pathlib import Path

from backend_service.inference._constants import CAPABILITY_CACHE_TTL_SECONDS
from backend_service.inference.accelerators import (
    dflash_cuda_available,
    dflash_cuda_version,
    dflash_cuda_via_wsl,
    dflash_mlx_available,
    dflash_mlx_version,
    kvpress_available,
    kvpress_version,
    nunchaku_available,
    nunchaku_version,
    sageattention_available,
    sageattention_version,
    triattention_available,
    triattention_version,
    wsl2_available,
    wsl_cuda_available,
    wsl_default_distro,
    wsl_vllm_available,
    wsl_vllm_version,
)
from backend_service.inference.base import BackendCapabilities
from backend_service.inference.binaries import (
    _json_subprocess,
    _resolve_llama_cli,
    _resolve_llama_server,
    _resolve_llama_server_turbo,
    _resolve_mlx_python,
)


_MTPLX_VENV = Path.home() / ".chaosengine" / "mtplx-venv"
_MTPLX_VERSION_FILE = Path.home() / ".chaosengine" / "bin" / "mtplx.version"
_TENSORFOLD_VENV = Path.home() / ".chaosengine" / "tensorfold-venv"
_TENSORFOLD_VERSION_FILE = Path.home() / ".chaosengine" / "bin" / "tensorfold.version"

_capability_cache: tuple[float, BackendCapabilities] | None = None
_capability_lock = RLock()


# MtplxEngine targets MTPLX 3.0.1 (the install script's floor). An older venv cannot
# load the Qwen4 packs, and 3.0.0 has shader crashes on M1 to M4, so it is reported
# as needing an update.
MTPLX_MIN_VERSION: tuple[int, int, int] = (3, 1, 0)


def _parse_version(text: str) -> tuple[int, int, int] | None:
    parts = re.match(r"\s*(\d+)\.(\d+)(?:\.(\d+))?", text or "")
    if parts is None:
        return None
    return (int(parts.group(1)), int(parts.group(2)), int(parts.group(3) or 0))


def mtplx_outdated() -> bool:
    """True when an MTPLX venv exists but is older than ``MTPLX_MIN_VERSION``.

    The version file's first line is the version ``install-mtplx.sh`` wrote. An
    unreadable or unparsable file is not called outdated (nothing to compare).
    """
    python = _MTPLX_VENV / "bin" / "python"
    if not (_MTPLX_VERSION_FILE.exists() and python.exists()):
        return False
    try:
        first = _MTPLX_VERSION_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    except (OSError, IndexError):
        return False
    version = _parse_version(first)
    return version is not None and version < MTPLX_MIN_VERSION


def _detect_mtplx() -> tuple[bool, str | None]:
    """Return (available, python_path) for the MTPLX isolated venv.

    Cheap file-existence check — no subprocess spawn.  The version file is
    written by install-mtplx.sh on clean install; its presence together with
    the venv python binary is sufficient to confirm a usable install, as long
    as it is not older than ``MTPLX_MIN_VERSION`` (then the Setup install
    button rebuilds it).
    """
    python = _MTPLX_VENV / "bin" / "python"
    if _MTPLX_VERSION_FILE.exists() and python.exists() and not mtplx_outdated():
        return True, str(python)
    return False, None


def _detect_tensorfold() -> tuple[bool, str | None, str | None]:
    """Return (available, python_path, version) for the TensorFold venv.

    Same cheap file-existence contract as ``_detect_mtplx``: the version file
    is written by ``install-tensorfold.sh`` only after its import and CLI
    checks passed, so version file + venv python + the ``tensorfold`` script
    together confirm a usable install without spawning anything.
    """
    python = _TENSORFOLD_VENV / "bin" / "python"
    script = _TENSORFOLD_VENV / "bin" / "tensorfold"
    if not (_TENSORFOLD_VERSION_FILE.exists() and python.exists() and script.exists()):
        return False, None, None
    version: str | None = None
    try:
        lines = _TENSORFOLD_VERSION_FILE.read_text(encoding="utf-8").strip().splitlines()
        version = lines[0].strip() if lines and lines[0].strip() else None
    except OSError:
        version = None
    return True, str(python), version


def _detect_tensorfold_native() -> tuple[bool, str | None, str | None]:
    """(available, binary path, version) for the TensorFold 1.x native binary.

    A file check against the install record (no subprocess); the capability gate
    runs the binary's own ``capabilities --json`` at load time.
    """
    from backend_service.inference import _tensorfold_native as native

    binary = native.find_binary()
    if binary is None:
        return False, None, None
    record = native.read_install_record() or {}
    version = record.get("version") if isinstance(record.get("version"), str) else None
    return True, str(binary), version


def _detect_tensorfold_extras() -> tuple[str, ...]:
    """The optional extras recorded for the TensorFold install (a file read)."""
    from backend_service.inference._tensorfold import read_install_extras

    return read_install_extras(_TENSORFOLD_VERSION_FILE)


def _detect_splash() -> tuple[bool, str | None, str | None]:
    """(available, release folder, version) for Splash: a file check, no subprocess."""
    from backend_service.inference import _splash

    root = _splash.find_release()
    if root is None:
        return False, None, None
    record = _splash.read_install_record() or {}
    version = record.get("version") if isinstance(record.get("version"), str) else None
    return True, str(root), version


def _native_capability_fields() -> dict[str, object]:
    available, path, version = _detect_tensorfold_native()
    splash_ok, splash_path, splash_version = _detect_splash()
    return {
        "tensorfoldNativeAvailable": available,
        "tensorfoldNativePath": path,
        "tensorfoldNativeVersion": version,
        "splashAvailable": splash_ok,
        "splashPath": splash_path,
        "splashVersion": splash_version,
    }


def _initial_backend_capabilities() -> BackendCapabilities:
    """Cheap capability placeholder used while the real probe runs.

    The full probe imports/spawns MLX and checks vLLM, which can add seconds
    to cold start. These path checks are safe enough for initial UI rendering;
    load_model() still refreshes capabilities synchronously before selecting
    an engine.
    """
    python_executable = _resolve_mlx_python()
    llama_server_path = _resolve_llama_server()
    llama_server_turbo_path = _resolve_llama_server_turbo()
    llama_cli_path = _resolve_llama_cli()
    mtplx_available, mtplx_python = _detect_mtplx()
    tensorfold_available, tensorfold_python, tensorfold_version = _detect_tensorfold()
    # FU-056 Phase 1: prime accelerator flags during the placeholder phase
    # too. The probes are cheap (single ``find_spec`` per package, no
    # imports) so the UI gets accurate "Install" vs "Installed" state on
    # first render without waiting for the full MLX subprocess probe.
    return BackendCapabilities(
        pythonExecutable=python_executable,
        mlxAvailable=False,
        mlxLmAvailable=False,
        mlxUsable=False,
        mlxMessage="Native backend detection is still running.",
        ggufAvailable=bool(llama_server_path) or bool(llama_server_turbo_path),
        llamaCliPath=llama_cli_path,
        llamaServerPath=llama_server_path,
        llamaServerTurboPath=llama_server_turbo_path,
        converterAvailable=False,
        vllmAvailable=False,
        vllmVersion=None,
        mtplxAvailable=mtplx_available,
        mtplxPythonPath=mtplx_python,
        tensorfoldAvailable=tensorfold_available,
        tensorfoldPythonPath=tensorfold_python,
        tensorfoldVersion=tensorfold_version,
        tensorfoldExtras=_detect_tensorfold_extras() if tensorfold_available else (),
        **_native_capability_fields(),
        nunchakuAvailable=nunchaku_available(),
        nunchakuVersion=nunchaku_version(),
        sageattentionAvailable=sageattention_available(),
        sageattentionVersion=sageattention_version(),
        dflashMlxAvailable=dflash_mlx_available(),
        dflashMlxVersion=dflash_mlx_version(),
        dflashCudaAvailable=dflash_cuda_available(),
        dflashCudaVersion=dflash_cuda_version(),
        triattentionAvailable=triattention_available(),
        triattentionVersion=triattention_version(),
        kvpressAvailable=kvpress_available(),
        kvpressVersion=kvpress_version(),
        wsl2Available=wsl2_available(),
        # FU-056 Phase 8: WSL-detail probes deferred to the full probe
        # below. They shell out to ``wsl --`` subprocesses which can
        # take 5-8 s each on a cold service start — too slow for the
        # placeholder path that primes the first UI render.
        probing=True,
    )


# FU-068: cold ``mlx_lm + mlx + mlx_vlm`` import keeps creeping: 12.0 s (orig), 12.4 s (2026-05-25 v0.9.3), 17.5 s
# solo (2026-06-02), and about 31 s under a sustained E2E run (concurrent model loads and thermal throttle), which
# blew both a 20 s and a 30 s ceiling. 45 s clears that with headroom and still surfaces a wedged worker; a check that
# ran past it gets one longer try, usually quicker because the files are in memory by then.
_MLX_PROBE_TIMEOUTS_SECONDS = (45.0, 90.0)


def _ask_mlx(python_executable: str) -> tuple[int, dict[str, Any] | None, str]:
    """Run the MLX check. Its exit code, its answer (None when it gave none) and its error text.

    No answer means it was killed, timed out or lost its output. That says nothing about MLX, and the result is kept
    for the whole session, so it is asked once more before MLX is reported as missing. A kill can show as any exit
    code: 0 when something else collected the process first, 1 on Windows.
    """
    for timeout in _MLX_PROBE_TIMEOUTS_SECONDS:
        code, payload, message = _json_subprocess(
            [python_executable, "-m", "backend_service.mlx_worker", "probe"], timeout=timeout
        )
        if payload is not None:
            break
    if payload is None and code == -1 and "timed out" in message:
        message = "The MLX check did not finish in time. Loading an MLX model tries it again"
    return code, payload, message


def _probe_native_backends() -> BackendCapabilities:
    python_executable = _resolve_mlx_python()
    llama_server_path = _resolve_llama_server()
    llama_server_turbo_path = _resolve_llama_server_turbo()
    llama_cli_path = _resolve_llama_cli()

    code, payload, message = _ask_mlx(python_executable)
    payload_missing = payload is None
    if payload is None:
        payload = {}

    mlx_available = bool(payload.get("mlxAvailable", False))
    mlx_lm_available = bool(payload.get("mlxLmAvailable", False))
    mlx_usable = bool(payload.get("mlxUsable", False) and code == 0)
    probe_message = payload.get("message")
    if probe_message is None and code != 0:
        probe_message = message or f"probe exited with code {code}"
    elif probe_message is None and payload_missing:
        probe_message = "The MLX probe returned no readable result."

    from backend_service import vllm_venv
    from backend_service.vllm_engine import _vllm_importable, _vllm_version

    # vLLM in its own environment is read from files; only without it is a copy in this Python tried (an import).
    venv_vllm = vllm_venv.installed_version()

    mtplx_available, mtplx_python = _detect_mtplx()
    tensorfold_available, tensorfold_python, tensorfold_version = _detect_tensorfold()

    # FU-047: detect whether the resolved llama-server advertises
    # --spec-type (PR #22673 merged 2026-05-16). Probe the standard
    # binary first, fall back to the turbo fork. Either is sufficient
    # because the same flag was implemented in both upstream branches.
    gguf_mtp_available = False
    if llama_server_path or llama_server_turbo_path:
        from backend_service.inference.llama_cpp_engine import _llama_server_supports
        gguf_mtp_available = bool(
            (llama_server_path and _llama_server_supports(llama_server_path, "--spec-type"))
            or (llama_server_turbo_path and _llama_server_supports(llama_server_turbo_path, "--spec-type"))
        )

    # FU-056 Phase 8: WSL2 + vLLM-bridge probes. ``wsl2_available`` is
    # cheap (``wsl --status`` returns in <100ms on warm LxssManager);
    # the three detail probes shell out via ``wsl --`` and can take a
    # few seconds on a cold service start, so they're gated behind the
    # ``wsl2_active`` short-circuit to avoid paying that cost on hosts
    # that have no WSL at all.
    wsl2_active = wsl2_available()
    wsl_distro = wsl_default_distro() if wsl2_active else None
    wsl_cuda = wsl_cuda_available() if wsl2_active else False
    wsl_vllm = wsl_vllm_available() if wsl2_active else False
    wsl_vllm_ver = wsl_vllm_version() if wsl2_active and wsl_vllm else None
    # DFlash is served over the bridge by the vLLM inside WSL (``--speculative-config``), so a Windows host
    # with a new enough WSL vLLM has the lane although its own Python has no vLLM.
    dflash_via_wsl = dflash_cuda_via_wsl(wsl_vllm_ver)

    return BackendCapabilities(
        pythonExecutable=python_executable,
        mlxAvailable=mlx_available,
        mlxLmAvailable=mlx_lm_available,
        mlxUsable=mlx_usable,
        mlxVersion=payload.get("mlxVersion"),
        mlxLmVersion=payload.get("mlxLmVersion"),
        mlxMessage=probe_message,
        ggufAvailable=bool(llama_server_path) or bool(llama_server_turbo_path),
        llamaCliPath=llama_cli_path,
        llamaServerPath=llama_server_path,
        llamaServerTurboPath=llama_server_turbo_path,
        converterAvailable=mlx_usable,
        vllmAvailable=venv_vllm is not None or _vllm_importable(),
        vllmVersion=venv_vllm or _vllm_version(),
        vllmVenvAvailable=venv_vllm is not None,
        mtplxAvailable=mtplx_available,
        mtplxPythonPath=mtplx_python,
        tensorfoldAvailable=tensorfold_available,
        tensorfoldPythonPath=tensorfold_python,
        tensorfoldVersion=tensorfold_version,
        tensorfoldExtras=_detect_tensorfold_extras() if tensorfold_available else (),
        **_native_capability_fields(),
        ggufMtpAvailable=gguf_mtp_available,
        # FU-056 Phase 1: per-accelerator import + version probes.
        nunchakuAvailable=nunchaku_available(),
        nunchakuVersion=nunchaku_version(),
        sageattentionAvailable=sageattention_available(),
        sageattentionVersion=sageattention_version(),
        dflashMlxAvailable=dflash_mlx_available(),
        dflashMlxVersion=dflash_mlx_version(),
        dflashCudaAvailable=dflash_cuda_available() or dflash_via_wsl,
        dflashCudaVersion=dflash_cuda_version() or (wsl_vllm_ver if dflash_via_wsl else None),
        triattentionAvailable=triattention_available(),
        triattentionVersion=triattention_version(),
        kvpressAvailable=kvpress_available(),
        kvpressVersion=kvpress_version(),
        # FU-056 Phase 8 WSL bridge state (see note above).
        wsl2Available=wsl2_active,
        wslDistroName=wsl_distro,
        wslCudaAvailable=wsl_cuda,
        wslVllmAvailable=wsl_vllm,
        wslVllmVersion=wsl_vllm_ver,
    )


def get_backend_capabilities(*, force: bool = False) -> BackendCapabilities:
    global _capability_cache
    with _capability_lock:
        now = time.time()
        if not force and _capability_cache is not None:
            cached_at, cached = _capability_cache
            if (now - cached_at) < CAPABILITY_CACHE_TTL_SECONDS:
                return cached

        capabilities = _probe_native_backends()
        _capability_cache = (now, capabilities)
        return capabilities


def refresh_install_detection() -> None:
    """Re-read the cheap install probes into the cached capabilities.

    The MTPLX and TensorFold probes are file-existence checks, so an install
    job can make the running backend see its result immediately instead of
    waiting out ``CAPABILITY_CACHE_TTL_SECONDS`` (or paying for the slow
    full native-backend re-probe). The cached object is shared with the
    ``RuntimeController``, so updating it in place reaches both.
    """
    with _capability_lock:
        if _capability_cache is None:
            return
        _cached_at, capabilities = _capability_cache
        # An installed CUDA llama-server wins over the bundled one (binaries._resolve_llama_server).
        capabilities.llamaServerPath = _resolve_llama_server() or capabilities.llamaServerPath
        # With no bundled server (a source checkout) GGUF was off until a restart, though the install said it was on.
        capabilities.ggufAvailable = bool(capabilities.llamaServerPath) or bool(capabilities.llamaServerTurboPath)
        if capabilities.ggufAvailable:  # the new server may take --spec-type where there was none before
            from backend_service.inference.llama_cpp_engine import _llama_server_supports
            capabilities.ggufMtpAvailable = any(
                path and _llama_server_supports(path, "--spec-type")
                for path in (capabilities.llamaServerPath, capabilities.llamaServerTurboPath)
            )
        capabilities.mtplxAvailable, capabilities.mtplxPythonPath = _detect_mtplx()
        (
            capabilities.tensorfoldAvailable,
            capabilities.tensorfoldPythonPath,
            capabilities.tensorfoldVersion,
        ) = _detect_tensorfold()
        capabilities.tensorfoldExtras = (
            _detect_tensorfold_extras() if capabilities.tensorfoldAvailable else ()
        )
        (
            capabilities.tensorfoldNativeAvailable,
            capabilities.tensorfoldNativePath,
            capabilities.tensorfoldNativeVersion,
        ) = _detect_tensorfold_native()
        capabilities.splashAvailable, capabilities.splashPath, capabilities.splashVersion = _detect_splash()
