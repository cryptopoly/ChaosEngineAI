from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from backend_service.helpers.homebrew_path import with_homebrew_path
from backend_service.i18n import localized_detail

from backend_service.routes.setup import system_install
from backend_service.routes.setup._gpu_pins import constraint_flags, pinned_names
from backend_service.routes.setup._install_helpers import (
    _CUDA_TORCH_INDEXES,
    _all_attempts_lack_wheel,
    _cleanup_mlx_video_shadow_metadata,
    _extras_site_packages,
    _find_installed_torch_version,
    _is_cuda_torch_version,
    _purge_broken_distributions,
    _purge_stale_torch_from_extras,
    _read_python_version,
    _run_pip_install,
    _site_packages_for,
    _write_mlx_constraint,
    _write_torch_constraint,
)
from backend_service.runtime_paths import invalidate_import_caches

router = APIRouter()

_INSTALLABLE_PIP_PACKAGES: dict[str, str] = {
    "turboquant": "turboquant",
    "turboquant-mlx": "turboquant-mlx-full",
    # Not published on PyPI — install from git. Pairs with mlx_lm on macOS
    # or vllm on Linux/CUDA (see the cache_compression.triattention adapter).
    # Same commit as the pyproject ``[triattention]`` extras (FU-031) —
    # unpinned HEAD made in-app installs non-reproducible.
    "triattention": "triattention @ git+https://github.com/WeianMao/triattention.git@ee5e2f853489fa8139ec3ad75e4f1ef2e11e6ce8",
    # No ``"vllm"`` entry: its torch and huggingface-hub replaced the GPU
    # runtime's in this shared folder. On Linux it has its own environment
    # (``vllm_venv.py``); ``install_pip_package`` starts that job for it.
    "mlx": "mlx",
    "mlx-lm": "mlx-lm",
    # PyPI build is stale at 0.1.0; the up-to-date code lives on GitHub.
    # The upstream removed all tags in April 2026, so we pin to a specific
    # commit on main instead — v0.1.4 no longer resolves and fresh clones
    # failed with "pathspec 'v0.1.4' did not match any file(s) known to
    # git". Bump the pin when we validate a newer main SHA. Must match the
    # pyproject / stage-runtime pin (FU-033 check covers this file too):
    # it lagged on f825ffb (v0.1.4.1, no ``resolve_target_ops``) so an
    # in-app install silently disabled DFlash — the FU-075 symptom.
    "dflash-mlx": "dflash-mlx @ git+https://github.com/bstnxbt/dflash-mlx.git@9ca002898b48e14c9727dec17299f497e8467870",
    # FU-091: no ``"dflash"`` entry. PyPI ``dflash`` (z-lab's DFlash 2
    # research package) installs a top-level ``dflash`` module that
    # collides with our in-repo ``dflash/`` registry, pins tqdm /
    # datasets / requests to exact versions in the shared extras dir,
    # and isn't what serves DFlash on CUDA anyway — vLLM >=0.28 does
    # (``speculative_config={"method": "dflash"}``). See
    # ``_MANUAL_INSTALL_MESSAGES["dflash"]``.
    # Video output encoding — diffusers can produce frames without these,
    # but exporting mp4/gif requires imageio + the ffmpeg plugin. The Video
    # Studio surfaces a one-click installer when they're missing.
    "imageio": "imageio",
    "imageio-ffmpeg": "imageio-ffmpeg",
    # Pipeline-specific tokenizer / text-encoder packages. Diffusers itself
    # imports without them, but individual video pipelines need one or more
    # at preload / generate time:
    #   - tiktoken: LTX-Video's T5 tokenizer ships in tiktoken format.
    #   - sentencepiece: Wan (UMT5-XXL), HunyuanVideo, CogVideoX, Mochi (T5).
    #   - protobuf: SentencePiece tokenizers HF loads.
    #   - ftfy: prompt-text preprocessing several pipelines use.
    "tiktoken": "tiktoken",
    "sentencepiece": "sentencepiece",
    "protobuf": "protobuf",
    "ftfy": "ftfy",
    # huggingface_hub imports PyYAML at module load. A partially-extracted
    # wheel in the user-local extras dir ships error.py / __init__.py that
    # don't agree on submodule layout, surfacing as
    # ``ModuleNotFoundError: No module named 'yaml.error'`` when the download
    # subprocess imports snapshot_download. Exposing pyyaml as an installable
    # package lets users repair this without reinstalling the whole bundle.
    "pyyaml": "pyyaml",
    # Core image / video runtime packages. Installed together via the
    # one-click button in Image Studio / Video Studio when the probe
    # reports the real engine as unavailable. Each is also individually
    # installable so we can retry a single failed package without redoing
    # the whole set.
    #
    # We deliberately do not pin versions here — the backend ships with
    # ``pyproject.toml`` extras that constrain them, and a bare ``pip
    # install diffusers`` resolves compatibly with whatever torch the user
    # already has. For a coordinated install of all of these, the Studio
    # calls this endpoint once per package in order so a single failure
    # doesn't abort the whole sequence.
    "diffusers": "diffusers",
    "torch": "torch",
    "accelerate": "accelerate",
    "huggingface_hub": "huggingface_hub",
    "pillow": "pillow",
    # NF4 quantization for FLUX.1 Dev on consumer GPUs. Without this, the
    # 12B FLUX transformer fits in bf16 only on ≥32 GB VRAM cards; with
    # NF4 it drops to ~7 GB and runs comfortably on 4090-class hardware.
    # Windows wheels have shipped cleanly since 0.43.
    "bitsandbytes": "bitsandbytes",
    # GGUF transformer loading for FLUX, SD3, LTX-Video, HunyuanVideo, Wan.
    # Unlike bitsandbytes, gguf is pure-python + CPU-side — it works on
    # Apple Silicon and Windows without CUDA, so we ship it as the
    # cross-platform quantization option for image and video DiTs.
    "gguf": "gguf",
    # TorchAO int8 weight-only quantization. Works on CUDA and MPS — the
    # Apple Silicon FLUX path has no bitsandbytes (CUDA-only) equivalent,
    # so int8wo is how we drop the 12B transformer from ~24 GB bf16 to
    # ~12 GB on M-series Macs. Roughly half the memory saving of NF4
    # but twice the platform reach.
    "torchao": "torchao",
    # SageAttention (FU-016) is deliberately NOT here: the ``==2.2.0`` pin
    # it used never resolved — PyPI tops out at the Triton-only 1.0.6
    # (2024-11), which diffusers' ``sage`` backend rejects, and SA2 ships
    # only as a CUDA source build. Routed to ``_MANUAL_INSTALL_MESSAGES``
    # so the button explains the build instead of failing inside pip.
    # FU-023 Nunchaku / SVDQuant is deliberately NOT here: PyPI's
    # ``nunchaku`` is an unrelated piecewise-linear-segmentation library
    # (the FU-059 "version reset" was that other project). The SVDQuant
    # package ships torch/CUDA/Python-specific wheels from its GitHub
    # releases only, so it gets a manual-install message instead — see
    # ``_MANUAL_INSTALL_MESSAGES``.
    # FU-027 NVIDIA/kvpress — KV cache compression toolkit (Apache 2.0,
    # 26 releases as of v0.5.3 / 2026-04-09). HF transformers + multi-GPU
    # Accelerate hookups. CUDA-side complement to TurboQuant on Apple
    # Silicon. Hooks land separately under cache_compression/kvpress.py
    # — installable here so the Setup tab can pre-stage the wheel before
    # the integration code goes live.
    "kvpress": "kvpress>=0.5.3",
    # mflux is NOT installable here: it pins mlx >=0.32 and torch >=2.13, which
    # would replace the mlx the rest of the app runs on. It installs into its
    # own venv through ``routes/setup/mflux.py`` — see ``_MANUAL_INSTALL_MESSAGES``.
    # Apple Silicon MLX video runtime (Blaizzy/mlx-video, MIT). Subprocess
    # wrapper in backend_service.mlx_video_runtime routes Wan2.1/2.2/LTX-2
    #
    # IMPORTANT: install from git, not PyPI. The PyPI package named
    # ``mlx-video`` is an unrelated 0.1.0 utilities package (just `load`,
    # `normalize`, `resize`, `to_float`) — does NOT ship the LTX-2 / Wan
    # / HunyuanVideo generation entry points. Blaizzy's repo lives only
    # on GitHub; pin by branch so we pick up new model entries without
    # needing a PyPI release every time.
    # to native MLX kernels instead of diffusers+MPS. The capability probe
    # gates this package on Apple Silicon — installer hides it elsewhere.
    # See FU-009 in the private project backlog.
    "mlx-video": "mlx-video @ git+https://github.com/Blaizzy/mlx-video.git",
    # Voice / STT backends
    "mlx-whisper": "mlx-whisper",
    "faster-whisper": "faster-whisper",
    # Parakeet TDT on Apple Silicon (senstella/parakeet-mlx, Apache-2.0).
    # Floor at the release whose from_pretrained / transcribe surface
    # voice_runtime targets.
    "parakeet-mlx": "parakeet-mlx>=0.5.2",
    # Voice / TTS backends. mlx-audio's Kokoro pipeline requires misaki
    # (G2P text processing) but doesn't declare it — and swallows the
    # ImportError at generate time, yielding empty output. The voice
    # install flow installs both.
    "mlx-audio": "mlx-audio",
    "misaki": "misaki[en]",
    # Japanese voice (jf_*) G2P chain. Deliberately NOT ``misaki[ja]`` —
    # that extra pulls the full ``unidic`` package, which ships without
    # dictionary data (needs a separate 500 MB ``python -m unidic
    # download``), and fugashi prefers it over unidic-lite whenever both
    # are importable — silently breaking Japanese TTS. The individual
    # pieces with unidic-lite (bundled dictionary) work out of the box.
    "fugashi": "fugashi",
    "jaconv": "jaconv",
    "mojimoji": "mojimoji",
    "pyopenjtalk": "pyopenjtalk",
    "unidic-lite": "unidic-lite",
    "kokoro-onnx": "kokoro-onnx",
}

_MANUAL_INSTALL_MESSAGES: dict[str, str] = {
    "mflux": (
        "mflux installs into its own environment because it needs a newer mlx "
        "and torch than the app. Use Install in the Image Studio, or run "
        "'chaosengine-cli mflux-install'."
    ),
    "dflash": (
        "DFlash on CUDA runs inside vLLM 0.28 or newer — there is nothing "
        "separate to install. Install vLLM under Settings > Accelerators "
        "(in WSL on Windows), then enable speculative decoding when "
        "loading a model that has a DFlash draft."
    ),
    "vllm": "vLLM installs into its own environment on Linux only, with an NVIDIA GPU. It has no macOS build.",
    "nunchaku": (
        "Nunchaku (SVDQuant) is not installable from PyPI — the PyPI package "
        "named 'nunchaku' is an unrelated project. Download the wheel that "
        "matches your torch, CUDA and Python versions from the Nunchaku "
        "GitHub releases page and install it with: {python} -m pip install "
        "<path-to-wheel>"
    ),
    "sageattention": (
        "SageAttention 2 is not published on PyPI (PyPI only has the older "
        "1.0.x line, which the diffusers 'sage' backend does not accept). "
        "Build it from the SageAttention GitHub repository with the CUDA "
        "toolkit installed: {python} -m pip install --no-build-isolation "
        "<path-to-SageAttention-checkout>"
    ),
}

def _workspace_root() -> Path:
    from backend_service.app import WORKSPACE_ROOT
    return WORKSPACE_ROOT




def _installable_system_packages(python_executable: str) -> dict[str, list[str]]:
    # LongLive's install runs a multi-minute clone + pip install + weight
    # download, so it needs the longer 10-minute system-install timeout
    # rather than the 5-minute pip path. We invoke it as a Python module
    # rather than a shell script so Windows hosts don't need Git Bash.
    # The installer itself rejects macOS (CUDA-only).
    scripts = _workspace_root() / "scripts"
    # Windows cannot start a .sh file: it has its own PowerShell port of the builder.
    turbo = (
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(scripts / "build-llama-turbo.ps1")]
        if sys.platform == "win32"
        else ["bash", str(scripts / "build-llama-turbo.sh")]
    )
    return {
        "llama.cpp": ["brew", "install", "llama.cpp"],
        "llama-server-turbo": turbo,
        "longlive": [python_executable, "-m", "backend_service.longlive_installer"],
    }


# Extra requirements installed with a package. mlx-video requires "mlx-vlm"
# with no bound at all; the floor keeps an older mlx-vlm out. The upper end
# needs no pin here: every overlay install carries the mlx constraint file
# (_write_mlx_constraint), so the resolver picks the newest mlx-vlm that runs
# on the app's own mlx series (0.6.4 on mlx 0.31, 0.7.x on 0.32). A fixed
# "mlx<0.32" pin here broke the install once the app moved to mlx 0.32.
_COMPANION_PINS: dict[str, tuple[str, ...]] = {
    "mlx-video": ("mlx-vlm>=0.6.3",),
}


# Packages installed WITHOUT their dependencies. ``pip install --target`` ignores what the app already runs on,
# so kvpress (``torch>=2.3``) pulled PyPI's CPU-only torch 2.15 (1.1 GB) and transformers 5.2 into the extras
# folder, on top of the CUDA torch the GPU runtime keeps there and out of step with torchvision (found on the
# RTX 4090, 2026-11-19). These packages use the torch, transformers and accelerate the app already has.
# TriAttention lists an unpinned torch, triton, transformers and huggingface-hub (B1455); its MLX lane imports only
# mlx and numpy and its vLLM lane what vLLM brings, so it needs none of them from pip either.
_NO_DEPS_PACKAGES = frozenset({"kvpress", "triattention"})


# Packages pip cannot install on native Windows: tried on the RTX 4090 (2026-11-19), ``vllm`` stopped in 13 s on
# the 260-character path limit while unpacking its sdist (it has no Windows build), and ``triattention`` in 58 s on
# "No matching distribution found for triton". The button says so at once instead of running a pip that cannot work.
_WINDOWS_UNSUPPORTED: dict[str, str] = {
    "vllm": (
        "vLLM has no Windows build, so it cannot be installed here. Use \"Install vLLM in WSL\" under the "
        "Boost Pack (needs WSL2 and an NVIDIA driver), or run ChaosEngineAI on Linux."
    ),
    "triattention": (
        "TriAttention needs triton, which has no Windows build, so it cannot be installed on native Windows. "
        "Use it on Linux, or inside WSL2."
    ),
}


# Packages that only run on a Mac (MLX): skipped elsewhere, with this note as the output.
_MAC_ONLY_PACKAGES: dict[str, str] = {
    "turboquant-mlx": (
        "Skipped: turboquant-mlx-full runs on MLX (Apple Silicon) only. On this platform TurboQuant uses the "
        "llama-server-turbo binary."
    ),
}


class InstallPackageRequest(BaseModel):
    package: str


@router.post("/api/setup/install-package")
def install_pip_package(request: Request, body: InstallPackageRequest) -> dict[str, Any]:
    """Install a whitelisted pip package into the backend's Python environment."""
    state = request.app.state.chaosengine
    if sys.platform == "win32" and body.package in _WINDOWS_UNSUPPORTED:
        raise HTTPException(status_code=400, detail=localized_detail(request, _WINDOWS_UNSUPPORTED[body.package]))
    if body.package in _MAC_ONLY_PACKAGES and sys.platform != "darwin":
        # TurboQuant on Windows and Linux is the llama-server-turbo binary alone: the MLX package has nothing to
        # run on, so the step is skipped rather than run as a pip install that cannot help (D0167).
        return {"ok": True, "output": _MAC_ONLY_PACKAGES[body.package], "capabilities": state.runtime.capabilities.to_dict()}
    if body.package == "vllm" and sys.platform == "linux":
        # Its own environment and a long download: a background job, which the caller polls (``statusPath``).
        job = start_install_vllm(request)
        return {"ok": True, "output": job["message"], "capabilities": state.runtime.capabilities.to_dict(),
                "job": job, "statusPath": "/api/setup/install-vllm/status"}
    pip_name = _INSTALLABLE_PIP_PACKAGES.get(body.package)
    if pip_name is None:
        manual_message = _MANUAL_INSTALL_MESSAGES.get(body.package)
        if manual_message is not None:
            raise HTTPException(
                status_code=400,
                detail=localized_detail(
                    request,
                    manual_message.format(python=state.runtime.capabilities.pythonExecutable),
                ),
            )
        raise HTTPException(
            status_code=400,
            detail=localized_detail(
                request,
                f"Package '{body.package}' is not in the allowed install list.",
            ),
        )

    python = state.runtime.capabilities.pythonExecutable
    # Persist installs to the user-writable extras dir (mirrors GPU bundle).
    # Without --target, packaged builds install into the embedded Python's
    # site-packages inside the .app bundle, which gets reset on every app
    # rebuild/upgrade — users were losing mlx-video / triattention / etc.
    # between sessions. Tauri shell injects the same dir on PYTHONPATH, so
    # imports resolve at sidecar boot.
    extras_dir = _extras_site_packages()
    cmd = [python, "-m", "pip", "install", "--disable-pip-version-check", "--upgrade"]
    if extras_dir is not None:
        extras_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--target", str(extras_dir)])
    # ``mlx-video`` users may already have the unrelated PyPI 0.1.0
    # package on disk from before we switched to the git spec —
    # ``--upgrade`` won't always reach for a git URL when an existing
    # version is present in --target. ``--force-reinstall`` guarantees
    # the git source replaces whatever name-collides on disk.
    if body.package == "mlx-video":
        cmd.append("--force-reinstall")
    # Whatever the package, the overlay must stay on the app's mlx series.
    mlx_constraint = _write_mlx_constraint(extras_dir) if extras_dir is not None else None
    if mlx_constraint is not None:
        cmd.extend(["-c", str(mlx_constraint)])
    # A single retried package stays on the version the GPU runtime was tested with.
    if body.package in pinned_names():
        cmd.extend(constraint_flags("%d.%d.%d" % sys.version_info[:3]))
    if body.package in _NO_DEPS_PACKAGES:
        cmd.append("--no-deps")
    cmd.append(pip_name)
    cmd.extend(_COMPANION_PINS.get(body.package, ()))
    state.add_log("server", "info", f"Installing pip package: {' '.join(cmd)}")
    cleaned_mlx_metadata: list[str] = []
    if body.package == "mlx-video" and extras_dir is not None:
        cleaned_mlx_metadata.extend(_cleanup_mlx_video_shadow_metadata(extras_dir))
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=with_homebrew_path())
        output = (result.stdout + "\n" + result.stderr).strip()
        ok = result.returncode == 0
    except subprocess.TimeoutExpired:
        output = "Installation timed out after 5 minutes."
        ok = False
    except OSError as exc:
        output = str(exc)
        ok = False

    if body.package == "mlx-video" and extras_dir is not None:
        cleaned_mlx_metadata.extend(_cleanup_mlx_video_shadow_metadata(extras_dir))
        if cleaned_mlx_metadata:
            unique = sorted(set(cleaned_mlx_metadata))
            output = (
                f"{output}\n\nCleaned stale mlx-video metadata: "
                f"{', '.join(unique)}"
            ).strip()

    # The extras folder may not have existed when the backend started (a first install on a fresh profile): put it on
    # sys.path now so the probe below, and the next import, see the package without a restart.
    from backend_service.runtime_paths import ensure_extras_on_sys_path

    ensure_extras_on_sys_path()
    invalidate_import_caches()

    # Re-probe capabilities after install
    state.runtime.refresh_capabilities(force=True)
    caps = state.runtime.capabilities.to_dict()
    state.add_log(
        "server", "info" if ok else "error",
        f"pip install {pip_name}: {'succeeded' if ok else 'failed'}",
    )
    return {"ok": ok, "output": output, "capabilities": caps}


def _system_install_command(request: Request, package: str) -> list[str]:
    state = request.app.state.chaosengine
    cmd = _installable_system_packages(state.runtime.capabilities.pythonExecutable).get(package)
    if cmd is None:
        raise HTTPException(
            status_code=400,
            detail=localized_detail(
                request,
                f"System package '{package}' is not in the allowed install list.",
            ),
        )
    return cmd


def _start_system_install(request: Request, package: str) -> system_install.SystemInstallJob:
    """Start (or join) the background install of a whitelisted system package (``system_install``)."""
    state = request.app.state.chaosengine
    cmd = _system_install_command(request, package)
    running = system_install.get_job(package)
    if running is None or running.status != "running":
        state.add_log("server", "info", f"Installing system package: {' '.join(cmd)}")

    def finished(job: system_install.SystemInstallJob) -> None:
        state.runtime.refresh_capabilities(force=True)
        state.add_log(
            "server", "info" if job.status == "success" else "error",
            f"System install {package}: {'succeeded' if job.status == 'success' else job.status}",
        )

    return system_install.start_job(package, cmd, on_finish=finished)


@router.post("/api/setup/install-system-package")
def install_system_package(request: Request, body: InstallPackageRequest) -> dict[str, Any]:
    """Install a whitelisted system package (e.g. llama.cpp via brew) and wait for it.

    Runs the same background job as ``system-install/start`` (no time limit: a CUDA build of llama-server-turbo
    takes well over 10 minutes); the UI uses start + status to show the output live.
    """
    job = _start_system_install(request, body.package)
    job.done.wait()
    state = request.app.state.chaosengine
    return {"ok": job.status == "success", "output": job.output(), "capabilities": state.runtime.capabilities.to_dict()}


@router.post("/api/setup/system-install/start")
def start_system_install(request: Request, body: InstallPackageRequest) -> dict[str, Any]:
    """Start a system-package install in the background; poll ``system-install/status`` for its output."""
    return _start_system_install(request, body.package).to_dict()


@router.get("/api/setup/system-install/status")
def system_install_status(request: Request, package: str) -> dict[str, Any]:
    """The newest install job of ``package``: status, current step, elapsed time and the output so far."""
    _system_install_command(request, package)
    job = system_install.get_job(package)
    if job is None:
        return {"package": package, "status": "idle", "ok": False, "done": True, "step": None, "output": "",
                "lineCount": 0, "startedAt": None, "finishedAt": None, "elapsedSeconds": 0, "returncode": None,
                "command": []}
    payload = job.to_dict()
    if job.done.is_set():
        payload["capabilities"] = request.app.state.chaosengine.runtime.capabilities.to_dict()
    return payload


@router.post("/api/setup/system-install/cancel")
def cancel_system_install(request: Request, body: InstallPackageRequest) -> dict[str, Any]:
    """Stop a running system-package install (its whole process group)."""
    _system_install_command(request, body.package)
    job = system_install.cancel_job(body.package)
    return job.to_dict() if job is not None else {"package": body.package, "status": "idle", "done": True}


@router.post("/api/setup/refresh-capabilities")
def refresh_capabilities_endpoint(request: Request) -> dict[str, Any]:
    """Force re-probe all backend capabilities."""
    state = request.app.state.chaosengine
    caps = state.runtime.refresh_capabilities(force=True)
    return {"capabilities": caps.to_dict()}



# ------------------------------------------------------------------
# Heavy installer endpoints — extracted to focused submodules
# ------------------------------------------------------------------
#
# Each installer is either a synchronous endpoint that runs a few short
# pip calls (``cuda_torch``, ``turbo``) or a single-job background pattern
# (``gpu_bundle``, ``longlive``, ``wan_install``: POST kicks off a daemon
# thread, GET polls status, frontend renders attempt rows via
# ``InstallLogPanel``). They live in dedicated submodules to keep this
# file focused; sub-routers are included on ``router`` at the bottom
# of the file.
#
#   * ``setup/cuda_torch.py`` — recovery installer that walks the
#     PyTorch CUDA download indexes (cu124 → nightly cu128).
#   * ``setup/gpu_bundle.py`` — one-click "Install GPU support" flow:
#     torch + diffusers + transformers + video runtime deps.
#   * ``setup/longlive.py`` — clone + venv + pip requirements +
#     ~8 GB weights download. Uses its own job-state singleton.
#   * ``setup/turbo.py`` — llama-server-turbo update-check.
#   * ``setup/wan_install.py`` — download raw HF Wan checkpoint +
#     convert weights to MLX. Same pattern, separate job state.
#
# The history of why these can't ride on
# ``/api/setup/install-system-package`` (blocking 600s subprocess
# timeout vs. a 10-20 minute install) lives in the docstrings of the
# extracted modules.



from backend_service.routes.setup.cuda_torch import router as _cuda_torch_router
from backend_service.routes.setup.embedding_model import router as _embedding_model_router
from backend_service.routes.setup.ffmpeg import router as _ffmpeg_router
from backend_service.routes.setup.gpu_bundle import (
    _GPU_BUNDLE_JOB,
    _GpuBundleJobState,
    _free_bytes,
    _install_torch_walking_indexes,
    _looks_like_dll_lock,
)
from backend_service.routes.setup.gpu_bundle import router as _gpu_bundle_router
from backend_service.routes.setup.llama_server import router as _llama_server_router
from backend_service.routes.setup.longlive import router as _longlive_router
from backend_service.routes.setup.mflux import router as _mflux_router
from backend_service.routes.setup.ltx2 import router as _ltx2_router
from backend_service.routes.setup.llama_cuda import router as _llama_cuda_router
from backend_service.routes.setup.lipsync_score import router as _lipsync_score_router
from backend_service.routes.setup.mtplx import router as _mtplx_router
from backend_service.routes.setup.tensorfold import router as _tensorfold_router
from backend_service.routes.setup.tensorfold_native import router as _tensorfold_native_router
from backend_service.routes.setup.splash import router as _splash_router
from backend_service.routes.setup.torch_upgrade import router as _torch_upgrade_router
from backend_service.routes.setup.turbo import router as _turbo_router
from backend_service.routes.setup.video_upscale import router as _video_upscale_router
from backend_service.routes.setup.video_upscale_quality import router as _video_upscale_quality_router
from backend_service.routes.setup.vllm_venv import router as _vllm_venv_router
from backend_service.routes.setup.vllm_venv import start_install_vllm
from backend_service.routes.setup.vllm_wsl import router as _vllm_wsl_router
from backend_service.routes.setup.wan_install import router as _wan_install_router

router.include_router(_cuda_torch_router)
router.include_router(_embedding_model_router)
router.include_router(_ffmpeg_router)
router.include_router(_gpu_bundle_router)
router.include_router(_llama_server_router)
router.include_router(_longlive_router)
router.include_router(_mflux_router)
router.include_router(_ltx2_router)
router.include_router(_llama_cuda_router)
router.include_router(_lipsync_score_router)
router.include_router(_mtplx_router)
router.include_router(_tensorfold_router)
router.include_router(_tensorfold_native_router)
router.include_router(_splash_router)
router.include_router(_torch_upgrade_router)
router.include_router(_turbo_router)
router.include_router(_video_upscale_router)
router.include_router(_video_upscale_quality_router)
router.include_router(_vllm_venv_router)
router.include_router(_vllm_wsl_router)
router.include_router(_wan_install_router)
