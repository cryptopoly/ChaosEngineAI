"""The sounds pack: the isolated venv Stable Audio Open and Stable Audio 3 run in, the job that builds it, the weights layout.

Sound effects (D-27) run in a venv of their own (``~/.chaosengine/sound-venv``, ``CHAOSENGINE_SOUND_VENV``),
never in the music venv or the backend: ``stable-audio-tools`` and the music engine pin different libraries,
and keeping the Stability code and weights apart keeps the licence notice honest. Same recipe as the music
pack in ``music_env``: plain pip from the backend's own Python (3.11 or 3.12) from ``sound_requirements.txt``,
then the pinned ``stable-audio-tools`` release with ``--no-deps`` (its own metadata asks for Python 3.10 and
exact old pins, so its dependencies are listed in the requirements file instead), then, on the CUDA lane only,
the MIT ``stable-audio-3`` library at a pinned commit, also ``--no-deps`` (every library it imports is already in
the requirements file: torch 2.7.1, transformers >= 5.8; its rows are CUDA-only, so the Mac lane skips it, FU-493). The same ``music_worker`` runs in that venv with the
Stable Audio engine file selected by environment. On Apple Silicon it runs on PyTorch on the Apple GPU (MPS);
on an NVIDIA GPU (FU-274) the requirements install with the PyTorch CUDA index, so ``torch==2.7.1`` resolves to
``2.7.1+cu128``, and attention falls back to PyTorch SDPA (no flash-attn wheel is assumed). The model and its
text encoder are mirrored from the Hub cache into ``<music data>/checkpoints`` (the worker may only read inside
the music data folder).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

from backend_service import music_env
from backend_service.helpers.pack_install_job import PackInstallJob, reported_versions

SOUND_VENV_DIR = Path(os.environ.get("CHAOSENGINE_SOUND_VENV") or Path.home() / ".chaosengine" / "sound-venv")
SAT_VERSION = "0.0.20"
ENGINE_VERSION = f"stable-audio-tools {SAT_VERSION}"
# Stable Audio 3 (MIT library, not on PyPI): installed from the pinned commit's archive, no git needed.
SA3_REPO = "https://github.com/Stability-AI/stable-audio-3"
SA3_REF = "4007b6f2987bcb760626c2b4ae3e3541753984e9"
# pip checks the archive against this digest (``#sha256=``); recompute it with the commit on a bump (FU-531).
SA3_ARCHIVE_SHA256 = "e49f190ab2cfc06e77bc395b8b793a2e9285046fab688ecb3d16b9fed696d54c"
SA3_ARCHIVE = f"{SA3_REPO}/archive/{SA3_REF}.zip#sha256={SA3_ARCHIVE_SHA256}"
SA3_ENGINE_VERSION = f"stable-audio-3 {SA3_REF[:7]}"
REQUIREMENTS = Path(__file__).with_name("sound_requirements.txt")
ENGINE_FILE = Path(__file__).with_name("music_worker_stableaudio.py")
_SCHEMA = 2  # 2: the pack also holds stable-audio-3, and records its lane
_MIN_FREE_GB = 6.0
_MIN_FREE_GB_CUDA = 10.0  # the CUDA torch wheels alone are about 3.5 GB

_VERIFY_CODE = (
    "import json, sys, torch, soundfile, transformers, stable_audio_tools\n"
    "from stable_audio_tools.inference.generation import generate_diffusion_cond\n"
    "from stable_audio_tools.models.factory import create_model_from_config\n"
    "import stable_audio_tools.models.diffusion  # the model-building imports (pytorch_lightning) only load here\n"
    "print(json.dumps({'torch': torch.__version__, 'transformers': transformers.__version__, "
    "'mps': bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available()), "
    "'cuda': torch.version.cuda if torch.cuda.is_available() else None, "
    "'python': '.'.join(map(str, sys.version_info[:3]))}))\n"
)
# The CUDA lane also holds Stable Audio 3 (its rows are CUDA-only, FU-493: the Mac lane never installs or imports
# it, so a failure there cannot break Stable Audio Open on a Mac) and needs a CUDA torch that sees the GPU (a CPU
# wheel would be a silent, very slow fallback).
_VERIFY_CODE_CUDA = _VERIFY_CODE.replace(
    "print(json.dumps(",
    "from stable_audio_3.loading_utils import load_diffusion_cond\n"
    "from transformers import T5GemmaEncoderModel\n"
    "assert torch.cuda.is_available(), 'torch ' + torch.__version__ + ' sees no CUDA GPU'\n"
    "print(json.dumps(",
    1,
)


def _with_sa3() -> bool:
    """Stable Audio 3 is part of the pack on the CUDA lane only (its rows are ``platforms: ["cuda"]``)."""
    return lane() == "cuda"


def _sa3_marker() -> str | None:
    """What the marker's ``sa3`` field holds for this lane: the pinned commit on CUDA, nothing on the Mac."""
    return SA3_REF if _with_sa3() else None


def lane() -> str:
    """``mps`` on Apple Silicon, ``cuda`` where music runs on an NVIDIA GPU (FU-274), else ``unsupported``."""
    here = music_env.lane()
    return {"mlx": "mps", "cuda": "cuda"}.get(here, "unsupported")


def lane_unavailable_reason() -> str | None:
    """``None`` where sounds run; on any other host the same sentence as music."""
    return None if lane() != "unsupported" else music_env.lane_unavailable_reason()


def lane_unavailable_code() -> str | None:
    return None if lane() != "unsupported" else music_env.lane_unavailable_code()


def engine_version(variant: dict[str, Any] | None = None) -> str:
    """The library a sound row runs on, as written into its tags and library item."""
    if variant is not None and variant.get("engineLibrary") == "stable-audio-3":
        return SA3_ENGINE_VERSION
    return ENGINE_VERSION


def _marker_path() -> Path:
    return music_env.MUSIC_DATA_DIR / "sound-pack.json"


def venv_python() -> Path:
    if os.name == "nt":
        return SOUND_VENV_DIR / "Scripts" / "python.exe"
    return SOUND_VENV_DIR / "bin" / "python"


def read_marker() -> dict[str, Any] | None:
    try:
        data = json.loads(_marker_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def is_installed() -> bool:
    """A verified pack for this release, built for this venv folder, whose Python still exists."""
    marker = read_marker()
    return bool(
        marker
        and marker.get("schema") == _SCHEMA
        and marker.get("version") == SAT_VERSION
        and marker.get("sa3") == _sa3_marker()
        and marker.get("venv") == str(SOUND_VENV_DIR)
        and marker.get("lane") == lane()
        and venv_python().exists()
    )


def worker_env() -> dict[str, str]:
    """Environment for the sound worker and the install commands."""
    from backend_service.inference._utils import _isolated_child_env

    return _isolated_child_env({
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1",
        "PYTORCH_ENABLE_MPS_FALLBACK": "1",
        "CHAOSENGINE_MUSIC_DATA": str(music_env.MUSIC_DATA_DIR),
        "CHAOSENGINE_MUSIC_ENGINE_MODULE": str(ENGINE_FILE),
        "CHAOSENGINE_MUSIC_ENGINE_VERSION": ENGINE_VERSION,
    })


# ---------------------------------------------------------------------------
# Weights layout
# ---------------------------------------------------------------------------

def model_dir(variant: dict[str, Any]) -> Path:
    return music_env.checkpoints_dir() / str(variant["checkpointSubdir"])


def text_encoder_dir(variant: dict[str, Any]) -> Path:
    return music_env.checkpoints_dir() / str(variant["textEncoder"]["checkpointSubdir"])


# A Stable Audio 3 row carries its T5Gemma encoder inside its own repo (a weight folder), so it has no
# ``textEncoder`` companion: the functions below then answer True.

def _encoder_snapshot(variant: dict[str, Any]) -> Path | None:
    """A cache snapshot of the text encoder holding every file it needs (the pinned revision first)."""
    from backend_service.helpers.hf_cache_paths import _hf_repo_cache_dir

    spec = variant["textEncoder"]
    snapshots = _hf_repo_cache_dir(str(spec["repo"])) / "snapshots"
    names = [str(spec["revision"])] + sorted(p.name for p in snapshots.glob("*") if p.name != spec["revision"]) \
        if snapshots.is_dir() else []
    for name in names:
        folder = snapshots / name
        if folder.is_dir() and all((folder / f).exists() for f in spec["files"]):
            return folder
    return None


def text_encoder_ready(variant: dict[str, Any]) -> bool:
    """The T5 text encoder is in the layout already, or in the Hub cache (mirrored on first use)."""
    if not variant.get("textEncoder"):
        return True
    folder = text_encoder_dir(variant)
    if all((folder / f).exists() for f in variant["textEncoder"]["files"]):
        return True
    return _encoder_snapshot(variant) is not None


def prepare_text_encoder(variant: dict[str, Any]) -> bool:
    """Mirror the text encoder into the layout; returns True when it is complete there afterwards."""
    if not variant.get("textEncoder"):
        return True
    snapshot = _encoder_snapshot(variant)
    if snapshot is not None:
        music_env.mirror_tree(snapshot, text_encoder_dir(variant))
    folder = text_encoder_dir(variant)
    return all((folder / f).exists() for f in variant["textEncoder"]["files"])


# ---------------------------------------------------------------------------
# Install job
# ---------------------------------------------------------------------------

class _Job(PackInstallJob):
    PHASES = {
        "preflight": "Checking this machine",
        "creating-venv": "Creating the sounds environment",
        "installing": "Installing sound packages",
        "installing-engine": "Installing Stable Audio tools and Stable Audio 3",
        "verifying": "Checking the install",
    }


_JOB = _Job()
_JOB_LOCK = threading.Lock()


def job_status() -> dict[str, Any]:
    return _JOB.to_dict()


def start_install() -> dict[str, Any]:
    with _JOB_LOCK:
        if not _JOB.running:
            _JOB.start(_run_install)
        return _JOB.to_dict()


def cancel_install() -> dict[str, Any]:
    return _JOB.stop()


def _run(command: list[str]) -> str:
    return _JOB.run(command, worker_env())


def requirements_command() -> list[str]:
    """The pip command for the pinned requirements; the CUDA lane adds the PyTorch CUDA index (``+cu128`` torch)."""
    command = [str(venv_python()), "-m", "pip", "install", "-r", str(REQUIREMENTS)]
    if lane() == "cuda":
        command += ["--extra-index-url", music_env.CUDA_TORCH_INDEX]
    return command


def _verify() -> dict[str, Any]:
    code = _VERIFY_CODE_CUDA if lane() == "cuda" else _VERIFY_CODE
    return reported_versions(_run([str(venv_python()), "-I", "-c", code]), "sounds pack")


def _write_marker(versions: dict[str, Any]) -> None:
    music_env.MUSIC_DATA_DIR.mkdir(parents=True, exist_ok=True)
    _marker_path().write_text(json.dumps({
        "schema": _SCHEMA,
        "version": SAT_VERSION,
        "sa3": _sa3_marker(),
        "venv": str(SOUND_VENV_DIR),
        "lane": lane(),
        "python": ".".join(map(str, sys.version_info[:3])),
        "installedAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **{k: str(v) for k, v in versions.items()},
    }), encoding="utf-8")


def _run_install() -> None:
    with _JOB.steps():
        reason = lane_unavailable_reason()
        if reason:
            raise RuntimeError(reason)
        if not music_env._python_supported():  # noqa: SLF001 - same Python rule as the music pack
            raise RuntimeError("The sounds pack needs Python 3.11 or 3.12; the backend runs on "
                               f"{sys.version_info[0]}.{sys.version_info[1]}.")
        for folder in (music_env.checkpoints_dir(), music_env.library_dir(), music_env.tmp_dir()):
            folder.mkdir(parents=True, exist_ok=True)
        marker = read_marker()
        # An environment built for another pin (or with no marker at all) still imports, so only skip pip when the
        # marker names this one (FU-646).
        current = marker is not None and (marker.get("version"), marker.get("sa3")) == (SAT_VERSION, _sa3_marker())
        if venv_python().exists() and current:
            _JOB.enter("verifying")
            try:
                _write_marker(_verify())
                _JOB.finish("Sounds pack ready.")
                return
            except RuntimeError:
                _JOB.log.append("The existing sounds environment is incomplete; installing.")
        free_gb = shutil.disk_usage(music_env.MUSIC_DATA_DIR).free / 1e9
        need_gb = _MIN_FREE_GB_CUDA if lane() == "cuda" else _MIN_FREE_GB
        if free_gb < need_gb:
            raise RuntimeError(f"Only {free_gb:.1f} GB free; the sounds pack needs about {need_gb:.0f} GB.")

        _JOB.enter("creating-venv")
        if SOUND_VENV_DIR.exists() and not venv_python().exists() and any(SOUND_VENV_DIR.iterdir()):
            if not (SOUND_VENV_DIR / "pyvenv.cfg").is_file():
                raise RuntimeError(f"{SOUND_VENV_DIR} is not empty and is not a Python environment, so it was left "
                                   "alone. Point CHAOSENGINE_SOUND_VENV at a new or empty folder.")
            shutil.rmtree(SOUND_VENV_DIR, ignore_errors=True)
        if not venv_python().exists():
            from backend_service.voice_env import _base_python

            _run([_base_python(), "-m", "venv", str(SOUND_VENV_DIR)])
        _run([str(venv_python()), "-m", "pip", "install", "--upgrade", "--quiet", "pip"])

        _JOB.enter("installing")
        _run(requirements_command())

        _JOB.enter("installing-engine")
        _run([str(venv_python()), "-m", "pip", "install", "--no-deps", "--ignore-requires-python",
              f"stable-audio-tools=={SAT_VERSION}"])
        if _with_sa3():
            _run([str(venv_python()), "-m", "pip", "install", "--no-deps", "--force-reinstall",
                  f"stable-audio-3 @ {SA3_ARCHIVE}"])

        _JOB.enter("verifying")
        _write_marker(_verify())
        _JOB.finish("Sounds pack installed.")
